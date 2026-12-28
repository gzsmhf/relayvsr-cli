// T3.3 验收：3D RoPE 频率表与 apply_rope1 与 comfy 的 EmbedND / _apply_rope1 对拍。
//
// 用法：ops_rope_check <dump_dir>
//   dump 由 tools/parity_dump.py --case rope 生成（优先用 comfy 的真实实现导出）。
//
// 覆盖两套 axes：DiT [44,42,42] / head_dim 128，Flash [16,24,24] / head_dim 64。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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
  std::printf("[rope] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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
    const double a = got[i], b = ref[i];
    if (got[i] == ref[i]) ++e.exact;
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    if (std::fabs(b) > 1e-6) e.max_rel = std::max(e.max_rel, d / std::fabs(b));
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

void run_case(const relay_test::Dump& dump, const std::string& tag, int head_dim, std::array<int, 3> axes,
              cudaStream_t stream) {
  const auto& ids = dump.at("rope_" + tag + "_ids");
  const auto& freqs_ref = dump.at("rope_" + tag + "_freqs");
  const auto& x = dump.at("rope_" + tag + "_x");
  const auto& y_ref = dump.at("rope_" + tag + "_y");

  const int s = static_cast<int>(ids.shape[0]);
  const int b = static_cast<int>(x.shape[0]);
  const int n = static_cast<int>(x.shape[2]);
  const int d = static_cast<int>(x.shape[3]);
  check(d == head_dim, tag + ": head_dim matches axes");
  check(freqs_ref.numel() == std::size_t(s) * (head_dim / 2) * 4, tag + ": freqs shape is [s, d/2, 2, 2]");

  // --- rope_freqs ---
  DeviceBuf<float> d_ids(ids.numel()), d_freqs(freqs_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(d_ids.ptr, ids.data.data(), ids.numel() * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  relay::ops::rope_freqs(d_ids.ptr, d_freqs.ptr, s, head_dim, axes, 10000.f, stream);

  std::vector<float> freqs(freqs_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(freqs.data(), d_freqs.ptr, freqs.size() * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const Err ef = compare_f32(freqs, freqs_ref.as<float>());
  std::printf("[rope] %-6s freqs  : max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu\n", tag.c_str(),
              ef.max_abs, ef.mean_abs, ef.max_rel, ef.exact, ef.total);
  check(ef.max_abs <= 1e-6, tag + " rope_freqs: max_abs <= 1e-6 (FP32 few ULP)");
  check(ef.max_rel <= 1e-5, tag + " rope_freqs: max_rel <= 1e-5");

  // --- apply_rope1（原地） ---
  DeviceBuf<__nv_bfloat16> d_x(x.numel());
  CUDA_CHECK(cudaMemcpyAsync(d_x.ptr, x.data.data(), x.numel() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                             stream));
  relay::ops::apply_rope1(d_x.ptr, d_freqs.ptr, b, s, n, d, stream);

  std::vector<__nv_bfloat16> y(x.numel());
  CUDA_CHECK(cudaMemcpyAsync(y.data(), d_x.ptr, y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const Err ey = compare_bf16(y, y_ref.as<__nv_bfloat16>());
  std::printf("[rope] %-6s apply  : max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu (%.2f%%)\n",
              tag.c_str(), ey.max_abs, ey.mean_abs, ey.max_rel, ey.exact, ey.total,
              100.0 * double(ey.exact) / double(ey.total));
  check(ey.max_abs <= 0.016, tag + " apply_rope1: max_abs <= 2 BF16 ULP (0.016)");
  check(ey.exact * 100 >= ey.total * 99, tag + " apply_rope1: >= 99% bit-exact");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_rope_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  run_case(dump, "dit", 128, {44, 42, 42}, stream);
  run_case(dump, "flash", 64, {16, 24, 24}, stream);

  // --- 错误路径 ---
  {
    DeviceBuf<float> d(64);
    DeviceBuf<__nv_bfloat16> dx(64);
    bool threw = false;
    try {
      relay::ops::rope_freqs(d.ptr, d.ptr, 4, 128, {44, 42, 41}, 10000.f, stream);  // sum != head_dim
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "rope_freqs rejects axes_dim sum != head_dim");

    threw = false;
    try {
      relay::ops::apply_rope1(dx.ptr, d.ptr, 1, 4, 2, 7, stream);  // odd d
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "apply_rope1 rejects odd head_dim");
  }

  std::printf("[rope] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
