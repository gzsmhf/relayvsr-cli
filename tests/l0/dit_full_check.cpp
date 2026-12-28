// T6.4 验收：Wan DiT 整网前向（patch_embedding + lq_proj_in + 30 blocks + head + unpatchify）。
//
// 用法：dit_full_check <dump_dir> <dit_ckpt>
//   dump 由 tools/parity_dump.py --case dit_full 生成（model_options={"dtype": bfloat16} 的真实权重）：
//     dm_one  : frames=2（默认常量 → 单 chunk，无 cache）；lq 输入 90×150 → 裁剪/replicate pad 到 96×160
//     dm_multi: frames=14（覆盖 chunk_tokens=360 → chunks 6,6,2，30 层 cache 跨 chunk）
//   latent 24×20 空间网格（patch grid 6×10，tokens=60），context 用权重内置 positive_conditioning。
//
// 判据（PARITY.md）：同一噪声、同一 dtype 整网 latent PSNR ≥ 40 dB（以参考 latent 峰值归一化），
// 另报告 max_abs / mean_abs / exact；max_abs ≤ 20% peak 作为发散护栏。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/dit_weights.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[dit-full] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint16_t bits(__nv_bfloat16 v) {
  std::uint16_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

struct Err {
  double max_abs = 0, mean_abs = 0, mse = 0, ref_absmax = 0, psnr = 0;
  std::size_t exact = 0, total = 0;
};

Err compare_bf16(const std::vector<__nv_bfloat16>& got, const __nv_bfloat16* ref) {
  Err e;
  e.total = got.size();
  double sum_abs = 0, sum_sq = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
    if (bits(got[i]) == bits(ref[i])) ++e.exact;
    e.ref_absmax = std::max(e.ref_absmax, std::fabs(b));
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum_abs += d;
    sum_sq += d * d;
  }
  e.mean_abs = sum_abs / double(got.size());
  e.mse = sum_sq / double(got.size());
  e.psnr = 10.0 * std::log10((e.ref_absmax * e.ref_absmax) / std::max(e.mse, 1e-30));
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
  DeviceBuf(DeviceBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (ptr) cudaFree(ptr);
    ptr = std::exchange(o.ptr, nullptr);
    return *this;
  }
};

template <class T>
std::vector<T> download(const T* dev, std::size_t count, cudaStream_t stream) {
  std::vector<T> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

void upload(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[dit-full] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: dit_full_check <dump_dir> <dit_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::DitConfig cfg = relay::load_dit_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::DitWeights> weights = relay::load_dit_weights(file, cfg, stream);

  const auto& ctx_ref = dump.at("dm_context");
  const auto& t_ref = dump.at("dm_timestep");
  check(ctx_ref.numel() == std::size_t(cfg.text_len) * cfg.text_dim, "dm_context numel");
  check(t_ref.numel() == 1, "dm_timestep numel == 1");
  DeviceBuf<__nv_bfloat16> dctx(ctx_ref.numel());
  DeviceBuf<float> dt(t_ref.numel());
  upload(ctx_ref.data.data(), dctx.ptr, ctx_ref.numel() * sizeof(__nv_bfloat16), stream);
  upload(t_ref.data.data(), dt.ptr, t_ref.numel() * sizeof(float), stream);

  // 诊断：lq_frame_to_nchw_bf16 的裁剪 + replicate pad 与 PyTorch F.pad 逐元素一致
  {
    const auto& lq_ref = dump.at("dm_one_lq");
    DeviceBuf<__nv_bfloat16> dlq(lq_ref.numel()), dpad(3 * 96 * 160);
    upload(lq_ref.data.data(), dlq.ptr, lq_ref.numel() * sizeof(__nv_bfloat16), stream);
    relay::ops::lq_frame_to_nchw_bf16(dlq.ptr, dpad.ptr, 0, 0, 2, 90, 150, 96, 160, stream);
    const auto got = download(dpad.ptr, 3 * 96 * 160, stream);
    const __nv_bfloat16* src = lq_ref.as<__nv_bfloat16>();
    std::size_t mism = 0;
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < 96; ++y) {
        for (int x = 0; x < 160; ++x) {
          const std::size_t oi = (std::size_t(c) * 96 + y) * 160 + x;
          const int sy = std::min(y, 89), sx = std::min(x, 149);
          const std::size_t si = ((std::size_t(c) * 2 + 0) * 90 + sy) * 150 + sx;
          if (bits(got[oi]) != bits(src[si])) ++mism;
        }
      }
    }
    check(mism == 0, "lq_frame_to_nchw_bf16: 90x150 → 96x160 replicate pad bit-exact");
  }

  auto run_case = [&](const char* tag, int frames, int lq_h, int lq_w, int chunk_tokens, bool expect_cache,
                      const std::vector<std::tuple<int, int, bool>>& want_chunks) {
    const std::string pfx(tag);
    const auto& x_ref = dump.at(pfx + "_x");
    const auto& lq_ref = dump.at(pfx + "_lq");
    const auto& out_ref = dump.at(pfx + "_out");
    constexpr int b = 1, lat_h = 12, lat_w = 20;
    const std::size_t xnum = std::size_t(b) * cfg.in_channels * frames * lat_h * lat_w;
    const std::size_t lqnum = std::size_t(b) * 3 * frames * lq_h * lq_w;
    check(x_ref.numel() == xnum && out_ref.numel() == xnum, pfx + "_x/out numel match");
    check(lq_ref.numel() == lqnum, pfx + "_lq numel match");

    relay::DitModelRunner runner(*weights, b, frames, lat_h, lat_w, chunk_tokens, relay::kDitCacheKeyframes);
    const auto& chunks = runner.chunks();
    bool plan_ok = chunks.size() == want_chunks.size();
    for (std::size_t i = 0; plan_ok && i < chunks.size(); ++i) {
      plan_ok = chunks[i].start == std::get<0>(want_chunks[i]) &&
                chunks[i].frames == std::get<1>(want_chunks[i]) && chunks[i].store == std::get<2>(want_chunks[i]);
    }
    check(plan_ok, pfx + ": chunk plan matches");
    check(runner.uses_cache() == expect_cache, pfx + ": uses_cache matches");

    DeviceBuf<__nv_bfloat16> dx(x_ref.numel()), dlq(lq_ref.numel()), dout(out_ref.numel());
    upload(x_ref.data.data(), dx.ptr, x_ref.numel() * sizeof(__nv_bfloat16), stream);
    upload(lq_ref.data.data(), dlq.ptr, lq_ref.numel() * sizeof(__nv_bfloat16), stream);
    runner.forward(dout.ptr, dx.ptr, dlq.ptr, lq_h, lq_w, dt.ptr, dctx.ptr, stream);
    if (dump.has(pfx + "_hidden30")) {
      const auto& h_ref = dump.at(pfx + "_hidden30");
      const auto h_got = download(runner.debug_hidden(), h_ref.numel(), stream);
      const Err he = compare_bf16(h_got, h_ref.as<__nv_bfloat16>());
      std::printf("[dit-full] %-8s hidden30 max_abs=%.4f (%.2f%% peak %.2f) mean_abs=%.5f PSNR=%.2f dB "
                  "exact=%.2f%%\n",
                  tag, he.max_abs, 100.0 * he.max_abs / std::max(he.ref_absmax, 1e-9), he.ref_absmax, he.mean_abs,
                  he.psnr, 100.0 * double(he.exact) / double(he.total));
    }
    const auto got = download(dout.ptr, out_ref.numel(), stream);
    const Err e = compare_bf16(got, out_ref.as<__nv_bfloat16>());
    std::printf("[dit-full] %-8s max_abs=%.4f (%.2f%% peak %.2f) mean_abs=%.5f PSNR=%.2f dB exact=%zu/%zu "
                "(%.2f%%)\n",
                tag, e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs, e.psnr,
                e.exact, e.total, 100.0 * double(e.exact) / double(e.total));
    {
      const __nv_bfloat16* ref_ptr = out_ref.as<__nv_bfloat16>();
      const std::size_t hw = std::size_t(lat_h) * lat_w;
      for (int f = 0; f < frames; ++f) {
        double sum = 0, sq = 0, mx = 0;
        std::size_t cnt = 0;
        for (int bi = 0; bi < b; ++bi) {
          for (int c = 0; c < cfg.out_channels; ++c) {
            const std::size_t base = ((std::size_t(bi) * cfg.out_channels + c) * frames + f) * hw;
            for (std::size_t i = 0; i < hw; ++i) {
              const double d = std::fabs(__bfloat162float(got[base + i]) - __bfloat162float(ref_ptr[base + i]));
              sum += d;
              sq += d * d;
              mx = std::max(mx, d);
              ++cnt;
            }
          }
        }
        std::printf("[dit-full]   %-8s f%-2d mean=%.4f max=%.4f rmse=%.4f\n", tag, f, sum / double(cnt), mx,
                    std::sqrt(sq / double(cnt)));
      }
    }
    check(e.psnr >= 40.0, pfx + ": latent PSNR >= 40 dB (same dtype)");
    check(e.max_abs <= 0.20 * e.ref_absmax, pfx + ": latent max_abs <= 20% peak (sanity)");
  };

  run_case("dm_one", 2, 90, 150, relay::kDitChunkTokens, false, {{0, 2, false}});
  run_case("dm_multi", 14, 96, 160, 360, true, {{0, 6, true}, {6, 6, true}, {12, 2, false}});

  std::printf("[dit-full] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
