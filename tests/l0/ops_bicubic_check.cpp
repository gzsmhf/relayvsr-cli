// T3.2 验收：bicubic 上采样与 F.interpolate(mode="bicubic", align_corners=False) 对拍。
//
// 用法：ops_bicubic_check <dump_dir>
//   dump 由 tools/parity_dump.py --case bicubic 生成。
//
// 容差说明（docs/PARITY.md 第 5 节）：
//   两侧都是 BF16 输出、内部 FP32 累加，差异只来自累加顺序——预期绝大多数元素
//   bit-exact，少数落在 BF16 舍入边界上的元素差 1 ULP。BF16 在 |v| ∈ [1,2) 的
//   ULP 是 2^-7 ≈ 0.0078，所以判据取 max_abs ≤ 2 ULP ≈ 0.016。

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
  std::printf("[bicubic] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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

Err compare_bf16(const std::vector<__nv_bfloat16>& got, const __nv_bfloat16* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]);
    const double b = __bfloat162float(ref[i]);
    if (bits(got[i]) == bits(ref[i])) ++e.exact;
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    if (std::fabs(b) > 1e-3) e.max_rel = std::max(e.max_rel, d / std::fabs(b));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

Err compare_f32(const std::vector<__nv_bfloat16>& got, const float* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]);
    const double b = ref[i];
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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_bicubic_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  const auto& x = dump.at("bicubic_x_bf16");
  const auto& y_bf16 = dump.at("bicubic_y_bf16");
  const auto& y_f32 = dump.at("bicubic_y_f32");

  const int n = static_cast<int>(x.shape[0]), c = static_cast<int>(x.shape[1]);
  const int h = static_cast<int>(x.shape[2]), w = static_cast<int>(x.shape[3]);
  const int out_h = static_cast<int>(y_bf16.shape[2]), out_w = static_cast<int>(y_bf16.shape[3]);
  check(out_h == h * 2 && out_w == w * 2, "2x upscale output shape");
  check(y_bf16.numel() == y_f32.numel(), "bf16 and f32 references have the same element count");

  tela::gpu::Stream stream = tela::gpu::Stream::create();
  DeviceBuf<__nv_bfloat16> d_x(x.numel()), d_y(y_bf16.numel());
  CUDA_CHECK(cudaMemcpyAsync(d_x.ptr, x.data.data(), x.numel() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                             stream));
  relay::ops::bicubic_upsample(d_x.ptr, d_y.ptr, n, c, h, w, out_h, out_w, stream);

  std::vector<__nv_bfloat16> got(y_bf16.numel());
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_y.ptr, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const Err e_bf16 = compare_bf16(got, y_bf16.as<__nv_bfloat16>());
  const Err e_f32 = compare_f32(got, y_f32.as<float>());

  std::printf("[bicubic] in=[%d,%d,%d,%d] out=[%d,%d,%d,%d] elems=%zu\n", n, c, h, w, n, c, out_h, out_w,
              got.size());
  std::printf("[bicubic] vs torch bf16 : max_abs=%.6f mean_abs=%.3e max_rel=%.6f bit-exact=%zu/%zu (%.2f%%)\n",
              e_bf16.max_abs, e_bf16.mean_abs, e_bf16.max_rel, e_bf16.exact, e_bf16.total,
              100.0 * double(e_bf16.exact) / double(e_bf16.total));
  std::printf("[bicubic] vs torch f32  : max_abs=%.6f mean_abs=%.3e max_rel=%.6f\n", e_f32.max_abs,
              e_f32.mean_abs, e_f32.max_rel);

  // --- 验收 ---
  check(e_bf16.max_abs <= 0.016, "vs torch bf16: max_abs <= 2 BF16 ULP (0.016)");
  check(e_bf16.max_rel <= 0.01, "vs torch bf16: max_rel <= 1%");
  check(e_bf16.exact * 100 >= e_bf16.total * 99, "vs torch bf16: >= 99% elements bit-exact");
  // y_f32 是用未量化的 FP32 输入算的，差异来自「BF16 输入量化」经 bicubic 权重的放大，
  // 与本实现无关（对拍目标是同样用 BF16 输入的 y_bf16）。这里只确认损失量级可控。
  check(e_f32.max_abs <= 0.02, "vs torch f32: max_abs <= 0.02 (BF16 input quantisation, informational)");

  // --- 错误路径 ---
  {
    bool threw = false;
    try {
      relay::ops::bicubic_upsample(d_x.ptr, d_y.ptr, 0, c, h, w, out_h, out_w, stream);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "bicubic_upsample rejects non-positive n");
  }

  std::printf("[bicubic] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
