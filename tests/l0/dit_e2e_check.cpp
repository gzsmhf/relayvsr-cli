// T6.5 验收：Wan DiT 端到端对拍（真实 720p / 18 关键帧 / 默认 10+8 两 chunk）。
//
// 用法：dit_e2e_check <dump_dir> <dit_ckpt>
//   dump 由 tools/parity_dump.py --case dit_e2e 生成（ComfyUI model_options bf16 + 真实权重）：
//     de_x       [1,48,18,84,152]   固定 seed 噪声（与参考同一张量）
//     de_lq      [1,3,18,672,1216]  golden 输入视频 18 个关键帧 → [-1,1] BF16
//     de_context [1,512,4096]       positive_conditioning
//     de_timestep[1]                1000
//     de_out     [1,48,18,84,152]   ComfyUI _forward 输出 latent（chunks 0,10,true / 10,8,false）
//
// 判据（PARITY.md）：同 dtype 整网 latent PSNR ≥ 40 dB（PSNR=10log10(ref_absmax²/MSE)），
// 另报 max_abs / mean_abs / 逐帧 PSNR、耗时与显存。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/dit_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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
  std::printf("[dit-e2e] %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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
    std::printf("[dit-e2e] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: dit_e2e_check <dump_dir> <dit_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::DitConfig cfg = relay::load_dit_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::DitWeights> weights = relay::load_dit_weights(file, cfg, stream);

  constexpr int b = 1, frames = 18, in_ch = 48, lat_h = 84, lat_w = 152;
  constexpr int lq_h = 672, lq_w = 1216;
  const auto& x_ref = dump.at("de_x");
  const auto& lq_ref = dump.at("de_lq");
  const auto& ctx_ref = dump.at("de_context");
  const auto& t_ref = dump.at("de_timestep");
  const auto& out_ref = dump.at("de_out");
  const std::size_t xnum = std::size_t(b) * in_ch * frames * lat_h * lat_w;
  const std::size_t lqnum = std::size_t(b) * 3 * frames * lq_h * lq_w;
  check(x_ref.numel() == xnum && out_ref.numel() == xnum, "de_x/de_out numel match 1x48x18x84x152");
  check(lq_ref.numel() == lqnum, "de_lq numel match 1x3x18x672x1216");
  check(ctx_ref.numel() == std::size_t(cfg.text_len) * cfg.text_dim && t_ref.numel() == 1,
        "de_context / de_timestep shapes");

  std::size_t free0 = 0, total0 = 0;
  cudaMemGetInfo(&free0, &total0);
  std::printf("[dit-e2e] GPU before runner: free %.1f / %.1f MiB\n", free0 / 1048576.0, total0 / 1048576.0);

  relay::DitModelRunner runner(*weights, b, frames, lat_h, lat_w);
  const auto& chunks = runner.chunks();
  const std::vector<std::tuple<int, int, bool>> want = {{0, 10, true}, {10, 8, false}};
  bool plan_ok = chunks.size() == want.size();
  for (std::size_t i = 0; plan_ok && i < chunks.size(); ++i) {
    plan_ok = chunks[i].start == std::get<0>(want[i]) && chunks[i].frames == std::get<1>(want[i]) &&
              chunks[i].store == std::get<2>(want[i]);
  }
  check(plan_ok && runner.uses_cache(), "DitModelRunner: default plan is (0,10,T),(10,8,F) with cache");

  std::size_t free1 = 0, total1 = 0;
  cudaMemGetInfo(&free1, &total1);
  std::printf("[dit-e2e] GPU after runner alloc: free %.1f / %.1f MiB (used delta %.1f MiB)\n",
              free1 / 1048576.0, total1 / 1048576.0, double(free0 - free1) / 1048576.0);

  DeviceBuf<__nv_bfloat16> dx(x_ref.numel()), dlq(lq_ref.numel()), dctx(ctx_ref.numel()), dout(out_ref.numel());
  DeviceBuf<float> dt(t_ref.numel());
  upload(x_ref.data.data(), dx.ptr, x_ref.numel() * sizeof(__nv_bfloat16), stream);
  upload(lq_ref.data.data(), dlq.ptr, lq_ref.numel() * sizeof(__nv_bfloat16), stream);
  upload(ctx_ref.data.data(), dctx.ptr, ctx_ref.numel() * sizeof(__nv_bfloat16), stream);
  upload(t_ref.data.data(), dt.ptr, t_ref.numel() * sizeof(float), stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  CUDA_CHECK(cudaEventRecord(ev0, stream));
  const auto t0 = std::chrono::steady_clock::now();
  runner.forward(dout.ptr, dx.ptr, dlq.ptr, lq_h, lq_w, dt.ptr, dctx.ptr, stream);
  CUDA_CHECK(cudaEventRecord(ev1, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1));
  const auto t1 = std::chrono::steady_clock::now();
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  std::printf("[dit-e2e] forward: CUDA event %.1f ms, wall %.2f s\n", ms,
              std::chrono::duration<double>(t1 - t0).count());

  std::size_t free2 = 0, total2 = 0;
  cudaMemGetInfo(&free2, &total2);
  std::printf("[dit-e2e] GPU after forward: free %.1f / %.1f MiB (peak workspace delta %.1f MiB)\n",
              free2 / 1048576.0, total2 / 1048576.0, double(free0 - free2) / 1048576.0);

  const auto got = download(dout.ptr, out_ref.numel(), stream);
  const Err e = compare_bf16(got, out_ref.as<__nv_bfloat16>());
  std::printf("[dit-e2e] latent max_abs=%.4f (%.2f%% peak %.3f) mean_abs=%.5f PSNR=%.2f dB exact=%zu/%zu "
              "(%.2f%%)\n",
              e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs, e.psnr,
              e.exact, e.total, 100.0 * double(e.exact) / double(e.total));
  check(e.psnr >= 40.0, "latent PSNR >= 40 dB (same dtype)");
  check(e.max_abs <= 0.20 * e.ref_absmax, "latent max_abs <= 20% peak (sanity)");

  std::printf("[dit-e2e] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
