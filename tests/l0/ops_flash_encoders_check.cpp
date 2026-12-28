// T3.7 验收：lr_encoder / condition_encoder 逐层对拍。
//
// 用法：ops_flash_encoders_check <dump_dir>
//   dump 由 tools/parity_dump.py --case flash_encoders 生成。
//
// 全程 BF16（本实现把 Flash 的 F32 权重转成 BF16，见 T2.3）。
// Flash 的 RMSNorm eps 是 **1e-5**（model_vsr.py:289），不是 lq_proj_in 的 1e-6。
//
// 布局：conv3x3_s2_gather 的输入与 patch_embed_gemm 的输出都是 **token-major** [n*hw, c]，
// 所以只有第一层需要从 NCHW 转一次 token-major；后续层直接串起来。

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
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[flash-enc] %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint16_t bits(__nv_bfloat16 v) {
  std::uint16_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

struct Err {
  double max_abs = 0, mean_abs = 0, max_rel = 0;
  double ref_absmax = 0;  // 参考值的峰值，用来把绝对误差换算成相对值域
  std::size_t exact = 0, total = 0;
};

Err compare_bf16(const std::vector<__nv_bfloat16>& got, const __nv_bfloat16* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
    if (bits(got[i]) == bits(ref[i])) ++e.exact;
    e.ref_absmax = std::max(e.ref_absmax, std::fabs(b));
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    if (std::fabs(b) > 0.1) e.max_rel = std::max(e.max_rel, d / std::fabs(b));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

void report(const char* label, const Err& e) {
  std::printf("[flash-enc] %-14s max_abs=%.3e (%.3f%% of peak %.2f) mean_abs=%.3e exact=%zu/%zu (%.2f%%)\n",
              label, e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs,
              e.exact, e.total, 100.0 * double(e.exact) / double(e.total));
}

// 判据：绝对误差不超过参考值峰值的 2%（BF16 累积误差 + 归一化放大的合理上界）
bool within_peak(const Err& e) { return e.max_abs <= 0.02 * e.ref_absmax; }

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
  DeviceBuf(DeviceBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (ptr) cudaFree(ptr);
    ptr = std::exchange(o.ptr, nullptr);
    return *this;
  }
};

std::vector<__nv_bfloat16> download(const __nv_bfloat16* dev, std::size_t count, cudaStream_t stream) {
  std::vector<__nv_bfloat16> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

void upload(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

// token-major [n*hw, o] → NCHW [n, o, hw]（与 dump 的 conv 输出布局对齐）
std::vector<__nv_bfloat16> to_nchw(const std::vector<__nv_bfloat16>& mine, int n, int o, int hw) {
  std::vector<__nv_bfloat16> out(mine.size());
  for (int ni = 0; ni < n; ++ni) {
    for (int oi = 0; oi < o; ++oi) {
      for (int r = 0; r < hw; ++r) {
        out[(std::size_t(ni) * o + oi) * hw + r] = mine[(std::size_t(ni) * hw + r) * o + oi];
      }
    }
  }
  return out;
}

// 一层 Conv2d(3×3, s2, p1)：gather + GEMM + SiLU
int conv3x3_s2_silu(const __nv_bfloat16* in, __nv_bfloat16* patches, __nv_bfloat16* out, const __nv_bfloat16* w,
                    const __nv_bfloat16* b, int n, int c, int o, int h, int ww, cudaStream_t stream) {
  const int hw = relay::ops::conv3x3_s2_gather_bf16(in, patches, n, c, h, ww, stream);
  relay::ops::patch_embed_gemm_bf16(patches, w, b, out, n * hw, c * 9, o, stream);
  relay::ops::silu_bf16(out, std::size_t(n) * hw * o, stream);
  return hw;
}

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[flash-enc] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_flash_encoders_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  constexpr float k_eps = 1e-5f;

  auto up = [&](const char* name) {
    const auto& t = dump.at(name);
    DeviceBuf<__nv_bfloat16> buf(t.numel());
    upload(t.data.data(), buf.ptr, t.numel() * sizeof(__nv_bfloat16), stream);
    return buf;
  };

  // ================= lr_encoder =================
  {
    const auto& lr = dump.at("lr_x");  // [1, 3, 32, 48] NCHW
    const int n = static_cast<int>(lr.shape[0]), c = static_cast<int>(lr.shape[1]);
    const int h = static_cast<int>(lr.shape[2]), w = static_cast<int>(lr.shape[3]);

    DeviceBuf<__nv_bfloat16> d_lr(lr.numel()), d_tok(lr.numel());
    upload(lr.data.data(), d_lr.ptr, lr.numel() * sizeof(__nv_bfloat16), stream);
    relay::ops::transpose_to_tokens_bf16(d_lr.ptr, d_tok.ptr, n, c, h * w, stream);

    const auto kw0 = up("lr_w_layers_0"), b0 = up("lr_b_layers_0");
    const auto kw2 = up("lr_w_layers_2"), b2 = up("lr_b_layers_2");
    const auto kw4 = up("lr_w_layers_4"), b4 = up("lr_b_layers_4");
    const auto kw6 = up("lr_w_layers_6"), b6 = up("lr_b_layers_6");
    const auto nw = up("lr_norm_w");

    // patch 缓冲必须覆盖**各层最大值**：第 2 层是 n*8*12*64*9 = 55296，远大于第 1 层的 10368
    const int ph2 = (h - 1) / 2 + 1, pw2 = (w - 1) / 2 + 1;
    const int ph4 = (ph2 - 1) / 2 + 1, pw4 = (pw2 - 1) / 2 + 1;
    const int ph8 = (ph4 - 1) / 2 + 1, pw8 = (pw4 - 1) / 2 + 1;
    const std::size_t patch_bytes = std::max({std::size_t(n) * ph2 * pw2 * 3 * 9,
                                              std::size_t(n) * ph4 * pw4 * 64 * 9,
                                              std::size_t(n) * ph8 * pw8 * 128 * 9});
    DeviceBuf<__nv_bfloat16> d_patches(patch_bytes);
    DeviceBuf<__nv_bfloat16> d_x1(std::size_t(n) * ph2 * pw2 * 64);

    const int hw1 = conv3x3_s2_silu(d_tok.ptr, d_patches.ptr, d_x1.ptr, kw0.ptr, b0.ptr, n, 3, 64, h, w, stream);
    {
      const auto& ref = dump.at("lr_l0");
      const Err e = compare_bf16(to_nchw(download(d_x1.ptr, ref.numel(), stream), n, 64, hw1), ref.as<__nv_bfloat16>());
      report("lr layers.0", e);
      check(within_peak(e), "lr layers.0 (3->64): max_abs <= 2% of ref peak");
    }

    const int h2 = (h - 1) / 2 + 1, w2 = (w - 1) / 2 + 1;
    DeviceBuf<__nv_bfloat16> d_x2(std::size_t(n) * ((h2 - 1) / 2 + 1) * ((w2 - 1) / 2 + 1) * 128);
    const int hw2 = conv3x3_s2_silu(d_x1.ptr, d_patches.ptr, d_x2.ptr, kw2.ptr, b2.ptr, n, 64, 128, h2, w2, stream);
    {
      const auto& ref = dump.at("lr_l2");
      const Err e = compare_bf16(to_nchw(download(d_x2.ptr, ref.numel(), stream), n, 128, hw2), ref.as<__nv_bfloat16>());
      report("lr layers.2", e);
      check(within_peak(e), "lr layers.2 (64->128): max_abs <= 2% of ref peak");
    }

    const int h4 = (h2 - 1) / 2 + 1, w4 = (w2 - 1) / 2 + 1;
    DeviceBuf<__nv_bfloat16> d_x3(std::size_t(n) * ((h4 - 1) / 2 + 1) * ((w4 - 1) / 2 + 1) * 128);
    const int hw4 = conv3x3_s2_silu(d_x2.ptr, d_patches.ptr, d_x3.ptr, kw4.ptr, b4.ptr, n, 128, 128, h4, w4, stream);
    {
      const auto& ref = dump.at("lr_l4");
      const Err e = compare_bf16(to_nchw(download(d_x3.ptr, ref.numel(), stream), n, 128, hw4), ref.as<__nv_bfloat16>());
      report("lr layers.4", e);
      check(within_peak(e), "lr layers.4 (128->128): max_abs <= 2% of ref peak");
    }

    // layers.6 是 1×1，输入已经是 token-major，直接 GEMM（不需 transpose）
    DeviceBuf<__nv_bfloat16> d_x4(std::size_t(n) * hw4 * 512);
    relay::ops::patch_embed_gemm_bf16(d_x3.ptr, kw6.ptr, b6.ptr, d_x4.ptr, n * hw4, 128, 512, stream);
    {
      const auto& ref = dump.at("lr_l6");
      const Err e = compare_bf16(to_nchw(download(d_x4.ptr, ref.numel(), stream), n, 512, hw4), ref.as<__nv_bfloat16>());
      report("lr layers.6", e);
      check(within_peak(e), "lr layers.6 (128->512, 1x1): max_abs <= 2% of ref peak");
    }

    relay::ops::rms_norm_bf16(d_x4.ptr, nw.ptr, n * hw4, 512, k_eps, stream);
    {
      const auto& ref = dump.at("lr_y");
      const Err e = compare_bf16(download(d_x4.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("lr norm (eps", e);
      check(within_peak(e), "lr_encoder RMSNorm(512, eps=1e-5): max_abs <= 2% of ref peak");
    }
  }

  // ================= condition_encoder =================
  {
    const auto& lat = dump.at("cond_x");  // [1, 48, 4, 6] NCHW
    const int n = static_cast<int>(lat.shape[0]), c = static_cast<int>(lat.shape[1]);
    const int h = static_cast<int>(lat.shape[2]), w = static_cast<int>(lat.shape[3]);
    const int hw = h * w;

    const auto pw = up("cond_w"), pb = up("cond_b"), pn = up("cond_norm_w");
    DeviceBuf<__nv_bfloat16> d_lat(lat.numel()), d_tok(lat.numel()), d_out(std::size_t(n) * hw * 512);
    upload(lat.data.data(), d_lat.ptr, lat.numel() * sizeof(__nv_bfloat16), stream);

    relay::ops::conv1x1_tokens_bf16(d_lat.ptr, pw.ptr, pb.ptr, d_out.ptr, d_tok.ptr, n, c, 512, h, w, stream);
    {
      const auto& ref = dump.at("cond_proj");
      const Err e = compare_bf16(to_nchw(download(d_out.ptr, ref.numel(), stream), n, 512, hw), ref.as<__nv_bfloat16>());
      report("cond proj", e);
      check(within_peak(e), "condition projection (48->512, 1x1): max_abs <= 2% of ref peak");
    }

    relay::ops::rms_norm_bf16(d_out.ptr, pn.ptr, n * hw, 512, k_eps, stream);
    {
      const auto& ref = dump.at("cond_y");
      const Err e = compare_bf16(download(d_out.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("cond norm", e);
      check(within_peak(e), "condition_encoder RMSNorm(512, eps=1e-5): max_abs <= 2% of ref peak");
    }
  }

  // --- 错误路径 ---
  {
    DeviceBuf<__nv_bfloat16> d(64);
    bool threw = false;
    try {
      relay::ops::silu_bf16(d.ptr, 0, stream);
    } catch (const std::exception&) {
      threw = true;
    }
    check(!threw, "silu_bf16 accepts count == 0 (no-op)");

    threw = false;
    try {
      relay::ops::rms_norm_bf16(d.ptr, d.ptr, 0, 512, k_eps, stream);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "rms_norm_bf16 rejects rows == 0");
  }

  std::printf("[flash-enc] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
