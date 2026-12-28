// T3.6 验收：lq_proj_in 整段算子链逐段对拍。
//
// 用法：ops_lq_proj_check <dump_dir>
//   dump 由 tools/parity_dump.py --case lq_proj 生成。
//
// comfy 全程 FP32；每一步都与参考比对，便于定位。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[lq] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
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
    // 只对有意义的元素统计相对误差：输出 absmean ≈ 0.2~0.9，接近 0 的值会让 max_rel 爆掉
    if (std::fabs(double(ref[i])) > 0.1) e.max_rel = std::max(e.max_rel, d / std::fabs(double(ref[i])));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

void report(const char* label, const Err& e) {
  std::printf("[lq] %-16s max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu (%.2f%%)\n", label, e.max_abs,
              e.mean_abs, e.max_rel, e.exact, e.total, 100.0 * double(e.exact) / double(e.total));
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

std::vector<float> download(const float* dev, std::size_t count, cudaStream_t stream) {
  std::vector<float> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

void upload(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

// 本实现的 conv2 输出是 [n*hw, o]（GEMM 的 row-major），参考是 [n, o, hw]
std::vector<float> to_nchw(const std::vector<float>& mine, int n, int o, int hw) {
  std::vector<float> out(mine.size());
  for (int ni = 0; ni < n; ++ni) {
    for (int oi = 0; oi < o; ++oi) {
      for (int r = 0; r < hw; ++r) out[(std::size_t(ni) * o + oi) * hw + r] = mine[(std::size_t(ni) * hw + r) * o + oi];
    }
  }
  return out;
}

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[lq] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_lq_proj_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  const auto& video = dump.at("lq_video");  // [b, c, f, h, w]
  const int b = static_cast<int>(video.shape[0]), c = static_cast<int>(video.shape[1]);
  const int f = static_cast<int>(video.shape[2]);
  const int h = static_cast<int>(video.shape[3]), w = static_cast<int>(video.shape[4]);
  const int n = b * f;

  // 权重
  const auto& conv1_w = dump.at("lq_conv1_w");
  const auto& conv1_b = dump.at("lq_conv1_b");
  const auto& norm1_w = dump.at("lq_norm1_w");
  const auto& conv2_w = dump.at("lq_conv2_w");
  const auto& conv2_b = dump.at("lq_conv2_b");
  const auto& norm2_w = dump.at("lq_norm2_w");
  const auto& linear_w = dump.at("lq_linear_w");
  const auto& linear_b = dump.at("lq_linear_b");

  DeviceBuf<float> d_c1w(conv1_w.numel()), d_c1b(conv1_b.numel()), d_n1w(norm1_w.numel());
  DeviceBuf<float> d_c2w(conv2_w.numel()), d_c2b(conv2_b.numel()), d_n2w(norm2_w.numel());
  DeviceBuf<float> d_lw(linear_w.numel()), d_lb(linear_b.numel());
  upload(conv1_w.data.data(), d_c1w.ptr, conv1_w.numel() * sizeof(float), stream);
  upload(conv1_b.data.data(), d_c1b.ptr, conv1_b.numel() * sizeof(float), stream);
  upload(norm1_w.data.data(), d_n1w.ptr, norm1_w.numel() * sizeof(float), stream);
  upload(conv2_w.data.data(), d_c2w.ptr, conv2_w.numel() * sizeof(float), stream);
  upload(conv2_b.data.data(), d_c2b.ptr, conv2_b.numel() * sizeof(float), stream);
  upload(norm2_w.data.data(), d_n2w.ptr, norm2_w.numel() * sizeof(float), stream);
  upload(linear_w.data.data(), d_lw.ptr, linear_w.numel() * sizeof(float), stream);
  upload(linear_b.data.data(), d_lb.ptr, linear_b.numel() * sizeof(float), stream);

  // --- 1. movedim(2,1).reshape(b*f, c, h, w)：host 端重排 ---
  std::vector<float> x0(std::size_t(n) * c * h * w);
  const float* v = video.as<float>();
  for (int bi = 0; bi < b; ++bi) {
    for (int fi = 0; fi < f; ++fi) {
      for (int ci = 0; ci < c; ++ci) {
        for (int y = 0; y < h; ++y) {
          for (int xx = 0; xx < w; ++xx) {
            x0[((std::size_t(bi) * f + fi) * c + ci) * h * w + std::size_t(y) * w + xx] =
                v[((std::size_t(bi) * c + ci) * f + fi) * h * w + std::size_t(y) * w + xx];
          }
        }
      }
    }
  }
  DeviceBuf<float> d_x0(x0.size());
  upload(x0.data(), d_x0.ptr, x0.size() * sizeof(float), stream);

  // --- 2. pixel_unshuffle(8) ---
  const int hu = h / 8, wu = w / 8;
  DeviceBuf<float> d_x1(std::size_t(n) * 192 * hu * wu);
  relay::ops::pixel_unshuffle(d_x0.ptr, d_x1.ptr, n, c, h, w, 8, stream);
  {
    const auto& ref = dump.at("lq_unshuffled");
    const Err e = compare_f32(download(d_x1.ptr, ref.numel(), stream), ref.as<float>());
    report("pixel_unshuffle", e);
    check(e.exact == e.total, "pixel_unshuffle(8): bit-exact");
  }

  // --- 3. conv1(1×1) → token-major [n*hu*wu, 768] ---
  const int hw1 = hu * wu;
  const int rows1 = n * hw1;
  DeviceBuf<float> d_tok(std::size_t(rows1) * 192);
  DeviceBuf<float> d_x2(std::size_t(rows1) * 768);
  relay::ops::conv1x1_tokens(d_x1.ptr, d_c1w.ptr, d_c1b.ptr, d_x2.ptr, d_tok.ptr, n, 192, 768, hu, wu, stream);
  {
    const auto& ref = dump.at("lq_conv1_out");  // [n, 768, hu, wu]
    const Err e = compare_f32(to_nchw(download(d_x2.ptr, ref.numel(), stream), n, 768, hw1), ref.as<float>());
    report("conv1x1", e);
    check(e.max_abs <= 1e-4, "conv1(1x1): max_abs <= 1e-4 (FP32 GEMM vs cuDNN)");
  }

  // --- 4. RMSNorm(768) + SiLU ---
  relay::ops::rms_norm_silu(d_x2.ptr, d_n1w.ptr, rows1, 768, 1e-6f, stream);
  {
    const auto& ref = dump.at("lq_norm1_out");
    const Err e = compare_f32(to_nchw(download(d_x2.ptr, ref.numel(), stream), n, 768, hw1), ref.as<float>());
    report("norm1+silu", e);
    check(e.max_abs <= 1e-4, "norm1 + silu: max_abs <= 1e-4");
  }

  // --- 5. conv2(3×3, s2, p1) = gather + GEMM ---
  const int out_h = (hu - 1) / 2 + 1, out_w = (wu - 1) / 2 + 1;
  const int hw2 = out_h * out_w;
  const int rows2 = n * hw2;
  DeviceBuf<float> d_patches(std::size_t(rows2) * 768 * 9);
  const int got_hw = relay::ops::conv3x3_s2_gather(d_x2.ptr, d_patches.ptr, n, 768, hu, wu, stream);
  check(got_hw == hw2, "conv3x3_s2_gather returns out_h * out_w");

  DeviceBuf<float> d_x3(std::size_t(rows2) * 3072);
  relay::ops::patch_embed_gemm(d_patches.ptr, d_c2w.ptr, d_c2b.ptr, d_x3.ptr, rows2, 768 * 9, 3072, stream);
  {
    const auto& ref = dump.at("lq_conv2_out");
    const Err e = compare_f32(to_nchw(download(d_x3.ptr, ref.numel(), stream), n, 3072, hw2), ref.as<float>());
    report("conv2", e);
    check(e.max_abs <= 1e-4, "conv2(3x3 s2 p1): max_abs <= 1e-4");
  }

  // --- 6. RMSNorm(3072) + SiLU ---
  relay::ops::rms_norm_silu(d_x3.ptr, d_n2w.ptr, rows2, 3072, 1e-6f, stream);
  {
    const auto& ref = dump.at("lq_norm2_out");
    const Err e = compare_f32(download(d_x3.ptr, ref.numel(), stream), ref.as<float>());
    report("norm2+silu", e);
    check(e.max_abs <= 1e-4, "norm2 + silu: max_abs <= 1e-4");
  }

  // --- 7. linear ---
  DeviceBuf<float> d_y(std::size_t(rows2) * 3072);
  relay::ops::patch_embed_gemm(d_x3.ptr, d_lw.ptr, d_lb.ptr, d_y.ptr, rows2, 3072, 3072, stream);
  {
    const auto& ref = dump.at("lq_y");
    const Err e = compare_f32(download(d_y.ptr, ref.numel(), stream), ref.as<float>());
    report("linear (end)", e);
    check(e.max_abs <= 1e-4, "linear: max_abs <= 1e-4");
  }

  // --- 错误路径 ---
  {
    bool threw = false;
    try {
      relay::ops::conv3x3_s2_gather(d_x2.ptr, d_patches.ptr, 0, 768, hu, wu, stream);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "conv3x3_s2_gather rejects n == 0");

    threw = false;
    try {
      relay::ops::rms_norm_silu(d_x2.ptr, d_n1w.ptr, rows1, 0, 1e-6f, stream);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "rms_norm_silu rejects cols == 0");
  }

  std::printf("[lq] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
