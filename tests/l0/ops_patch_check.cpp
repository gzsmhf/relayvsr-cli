// T3.5 验收：patch_embedding（gather + FP32 GEMM）与 unpatchify 对拍。
//
// 用法：ops_patch_check <dump_dir>
//   dump 由 tools/parity_dump.py --case patch 生成。
//
// patch_embedding 在 comfy 里是 `Conv3d(48→3072, k=(1,2,2), s=(1,2,2))`，FP32 计算。
// 核与步长相同 ⇒ 无重叠 ⇒ 等价于「patchify 成 patch 序列 + GEMM」；这里用 cuBLASLt FP32 GEMM
// 代替 cuDNN conv，累加顺序不同，所以判据是 FP32 精度而不是 bit-exact。
// unpatchify 是纯重排，必须 bit-exact。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[patch] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint16_t bits(__nv_bfloat16 v) {
  std::uint16_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

struct Err {
  double max_abs = 0, mean_abs = 0, max_rel = 0;
  std::size_t exact = 0, total = 0;
};

Err compare_f32(const std::vector<float>& got, const float* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] == ref[i]) ++e.exact;
    const double d = std::fabs(double(got[i]) - double(ref[i]));
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    // 只对有意义的元素统计相对误差：patch_y 的 absmean ≈ 0.23，接近 0 的值会让 max_rel 爆掉
    if (std::fabs(double(ref[i])) > 1e-2) e.max_rel = std::max(e.max_rel, d / std::fabs(double(ref[i])));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

Err compare_bf16(const std::vector<__nv_bfloat16>& got, const __nv_bfloat16* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
    if (bits(got[i]) == bits(ref[i])) ++e.exact;
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    if (std::fabs(b) > 1e-3) e.max_rel = std::max(e.max_rel, d / std::fabs(b));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

template <class T>
struct DeviceBuf {
  T* ptr = nullptr;
  explicit DeviceBuf(std::size_t count) {
    if (count > 0) CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  }
  ~DeviceBuf() noexcept {
    if (ptr) cudaFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};

void upload(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_patch_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  // --- patch_embedding ---
  const auto& x = dump.at("patch_x");
  const auto& w = dump.at("patch_w");
  const auto& b = dump.at("patch_b");
  const auto& y_ref = dump.at("patch_y");

  const int n = static_cast<int>(x.shape[0]), c = static_cast<int>(x.shape[1]);
  const int t = static_cast<int>(x.shape[2]), h = static_cast<int>(x.shape[3]), ww = static_cast<int>(x.shape[4]);
  const int rows = n * t * (h / 2) * (ww / 2);
  const int in_f = c * 4, out_f = static_cast<int>(w.shape[0]);
  check(y_ref.numel() == std::size_t(rows) * out_f, "patch_y element count == rows * out_features");
  check(w.shape[1] == in_f, "flattened weight is [out, in*4]");

  DeviceBuf<float> d_x(x.numel()), d_p(std::size_t(rows) * in_f), d_w(w.numel()), d_b(b.numel()),
      d_y(y_ref.numel());
  upload(x.data.data(), d_x.ptr, x.numel() * sizeof(float), stream);
  upload(w.data.data(), d_w.ptr, w.numel() * sizeof(float), stream);
  upload(b.data.data(), d_b.ptr, b.numel() * sizeof(float), stream);

  relay::ops::patchify(d_x.ptr, d_p.ptr, n, c, t, h, ww, stream);
  relay::ops::patch_embed_gemm(d_p.ptr, d_w.ptr, d_b.ptr, d_y.ptr, rows, in_f, out_f, stream);

  std::vector<float> y_got(y_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(y_got.data(), d_y.ptr, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const Err ey = compare_f32(y_got, y_ref.as<float>());
  std::printf("[patch] patch_embed : max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu (%.2f%%)\n",
              ey.max_abs, ey.mean_abs, ey.max_rel, ey.exact, ey.total,
              100.0 * double(ey.exact) / double(ey.total));
  check(ey.max_rel <= 1e-5, "patch_embedding: max_rel <= 1e-5 (FP32 GEMM vs cuDNN conv)");
  check(ey.max_abs <= 1e-4, "patch_embedding: max_abs <= 1e-4");

  // --- unpatchify ---
  const auto& ux = dump.at("unpatch_x");
  const auto& uy_ref = dump.at("unpatch_y");
  const int f = static_cast<int>(uy_ref.shape[2]);
  const int hp = static_cast<int>(uy_ref.shape[3]) / 2, wp = static_cast<int>(uy_ref.shape[4]) / 2;
  check(ux.numel() == std::size_t(n) * f * hp * wp * c * 4, "unpatch_x element count == b*f*hp*wp*c*4");

  DeviceBuf<__nv_bfloat16> d_ux(ux.numel()), d_uy(uy_ref.numel());
  upload(ux.data.data(), d_ux.ptr, ux.numel() * sizeof(__nv_bfloat16), stream);
  relay::ops::unpatchify(d_ux.ptr, d_uy.ptr, n, c, f, hp, wp, stream);

  std::vector<__nv_bfloat16> uy_got(uy_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(uy_got.data(), d_uy.ptr, uy_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const Err eu = compare_bf16(uy_got, uy_ref.as<__nv_bfloat16>());
  std::printf("[patch] unpatchify  : max_abs=%.3e exact=%zu/%zu (%.2f%%)\n", eu.max_abs, eu.exact, eu.total,
              100.0 * double(eu.exact) / double(eu.total));
  check(eu.exact == eu.total, "unpatchify: bit-exact");

  // --- 往返：patchify → unpatchify 回到原布局 ---
  {
    DeviceBuf<float> d_rt(x.numel());
    relay::ops::unpatchify(d_ux.ptr, d_uy.ptr, n, c, f, hp, wp, stream);
    std::vector<__nv_bfloat16> rt(uy_ref.numel());
    CUDA_CHECK(cudaMemcpyAsync(rt.data(), d_uy.ptr, rt.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check(std::memcmp(rt.data(), uy_ref.as<__nv_bfloat16>(), rt.size() * sizeof(__nv_bfloat16)) == 0,
          "unpatchify is deterministic across runs");
  }

  // --- 错误路径 ---
  {
    bool threw = false;
    try {
      relay::ops::patchify(d_x.ptr, d_p.ptr, n, c, t, 7, ww, stream);  // odd h
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "patchify rejects odd h");

    threw = false;
    try {
      relay::ops::patch_embed_gemm(d_p.ptr, d_w.ptr, d_b.ptr, d_y.ptr, 0, in_f, out_f, stream);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "patch_embed_gemm rejects zero rows");
  }

  std::printf("[patch] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
