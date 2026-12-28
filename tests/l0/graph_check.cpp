// T8.1 验收：CUDA Graph 接入（DiT 单 chunk 路径 + Flash 逐帧路径）。
//
// 用法：graph_check <dit_full_dump> <flash_decode_dump> <dit_ckpt> <flash_ckpt>
//   1) DiT 单 chunk（dm_one，2 帧）：graph off 基线与 graph on 第二次（capture）与第三次（replay）输出逐位一致；
//      graph_entries()==1、last_graph_replays()>0、perf 无 cuda_graph_error 回退。
//   2) DiT 多 chunk（dm_multi，chunk_tokens=360）：不进 graph（graph_entries()==0），输出与 graph off 一致。
//   3) Flash decode_stream（fd，31 帧 2 窗口）：graph off 基线与 graph on（含 capture/replay）输出逐字节一致；
//      last_graph_replays() > 0、graph_entries() > 0。
//   4) graph disabled 开关有效（set_graph_enabled(false) 不产生 graph entries）。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/dit_weights.h"
#include "models/relayvsr/flash.h"
#include "models/relayvsr/flash_weights.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[graph] %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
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
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<__nv_bfloat16> download_bf16(const __nv_bfloat16* dev, std::size_t count, cudaStream_t stream) {
  std::vector<__nv_bfloat16> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[graph] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 5) {
    std::printf("usage: graph_check <dit_full_dump> <flash_decode_dump> <dit_ckpt> <flash_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dit_dump(argv[1]);
  const relay_test::Dump fd_dump(argv[2]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  tela::perf::state().reset();

  // ---- DiT ----
  {
    const tela::Safetensors file(argv[3]);
    const relay::DitConfig cfg = relay::load_dit_config(file);
    const std::unique_ptr<relay::DitWeights> weights = relay::load_dit_weights(file, cfg, stream);
    const auto& ctx_ref = dit_dump.at("dm_context");
    const auto& t_ref = dit_dump.at("dm_timestep");
    DeviceBuf<__nv_bfloat16> dctx(ctx_ref.numel());
    DeviceBuf<float> dt(t_ref.numel());
    upload(ctx_ref.data.data(), dctx.ptr, ctx_ref.numel() * sizeof(__nv_bfloat16), stream);
    upload(t_ref.data.data(), dt.ptr, t_ref.numel() * sizeof(float), stream);

    constexpr int b = 1, frames = 2, lat_h = 12, lat_w = 20, lq_h = 90, lq_w = 150;
    const auto& x_ref = dit_dump.at("dm_one_x");
    const auto& lq_ref = dit_dump.at("dm_one_lq");
    const std::size_t xnum = x_ref.numel();
    DeviceBuf<__nv_bfloat16> dx(xnum), dlq(lq_ref.numel()), dout(xnum);
    upload(x_ref.data.data(), dx.ptr, xnum * sizeof(__nv_bfloat16), stream);
    upload(lq_ref.data.data(), dlq.ptr, lq_ref.numel() * sizeof(__nv_bfloat16), stream);

    // baseline: graph off
    relay::DitModelRunner runner(*weights, b, frames, lat_h, lat_w);
    check(runner.chunks().size() == 1, "dit dm_one: single chunk");
    runner.set_graph_enabled(false);
    runner.forward(dout.ptr, dx.ptr, dlq.ptr, lq_h, lq_w, dt.ptr, dctx.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto base = download_bf16(dout.ptr, xnum, stream);
    check(runner.graph_entries() == 0, "dit graph disabled: no entries");

    // graph on: call 1 warmup, call 2 capture, call 3 replay
    runner.set_graph_enabled(true);
    std::vector<__nv_bfloat16> outs[3];
    for (int i = 0; i < 3; ++i) {
      runner.forward(dout.ptr, dx.ptr, dlq.ptr, lq_h, lq_w, dt.ptr, dctx.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      outs[i] = download_bf16(dout.ptr, xnum, stream);
    }
    check(runner.graph_entries() == 1, "dit graph on: 1 captured entry");
    check(runner.last_graph_replays() >= 1, "dit graph on: replay hit on 3rd call");
    check(outs[0] == base, "dit warmup output == graph-off baseline (bit-exact)");
    check(outs[1] == base, "dit capture output == graph-off baseline (bit-exact)");
    check(outs[2] == base, "dit replay output == graph-off baseline (bit-exact)");
    const tela::perf::Snapshot snap = tela::perf::state().snapshot();
    std::printf("[graph] dit perf cuda_graph=%s\n", tela::perf::state().cuda_graph_summary().c_str());
    check(snap.note_count("cuda_graph_error") == 0, "dit graph: no capture fallback");

    // 多 chunk 不进 graph
    constexpr int mf = 14;
    const auto& mx = dit_dump.at("dm_multi_x");
    const auto& mlq = dit_dump.at("dm_multi_lq");
    DeviceBuf<__nv_bfloat16> mdx(mx.numel()), mdlq(mlq.numel()), mdout(mx.numel());
    upload(mx.data.data(), mdx.ptr, mx.numel() * sizeof(__nv_bfloat16), stream);
    upload(mlq.data.data(), mdlq.ptr, mlq.numel() * sizeof(__nv_bfloat16), stream);
    relay::DitModelRunner mrunner(*weights, b, mf, lat_h, lat_w, 360, relay::kDitCacheKeyframes);
    check(mrunner.chunks().size() == 3, "dit dm_multi: 3 chunks");
    mrunner.forward(mdout.ptr, mdx.ptr, mdlq.ptr, 96, 160, dt.ptr, dctx.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto mbase = download_bf16(mdout.ptr, mx.numel(), stream);
    mrunner.forward(mdout.ptr, mdx.ptr, mdlq.ptr, 96, 160, dt.ptr, dctx.ptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto m2 = download_bf16(mdout.ptr, mx.numel(), stream);
    check(mrunner.graph_entries() == 0, "dit multi-chunk: no graph entries");
    check(mbase == m2, "dit multi-chunk: two runs bit-exact");
  }

  // ---- Flash ----
  {
    const tela::Safetensors file(argv[4]);
    const relay::FlashConfig cfg = relay::load_flash_config(file);
    const std::unique_ptr<relay::FlashWeights> weights = relay::load_flash_weights(file, cfg, stream);
    constexpr int b = 1, h = 16, w = 24, lq_h = 120, lq_w = 184, frames = 31, nk = 3;
    constexpr int out_h = lq_h * 2, out_w = lq_w * 2;
    const auto& latent = fd_dump.at("fd_latent");
    const auto& lq = fd_dump.at("fd_lq");
    const std::size_t lat_numel = std::size_t(b) * cfg.latent_channels * nk * h * w;
    const std::size_t lq_numel = std::size_t(frames) * lq_h * lq_w * 3;
    const std::size_t rgb_numel = std::size_t(frames) * out_h * out_w * 3;
    DeviceBuf<__nv_bfloat16> dlat(lat_numel);
    DeviceBuf<float> dlq(lq_numel);
    DeviceBuf<std::uint8_t> rgb(rgb_numel);
    upload(latent.data.data(), dlat.ptr, lat_numel * sizeof(__nv_bfloat16), stream);
    upload(lq.data.data(), dlq.ptr, lq_numel * sizeof(float), stream);

    relay::FlashDecoder dec(*weights, b, h, w);
    const int dec_h = h * cfg.pixel_shuffle, dec_w = w * cfg.pixel_shuffle;
    auto run_stream = [&] {
      dec.decode_stream(
          dlat.ptr, nk, [&](int f) { return dlq.ptr + std::size_t(f) * lq_h * lq_w * 3; }, frames, lq_h, lq_w, 1.0f,
          [&](int f, const __nv_bfloat16* decoded) {
            relay::ops::decoded_bf16_to_rgb24_u8(decoded, rgb.ptr + std::size_t(f) * out_h * out_w * 3, b, dec_h,
                                                  dec_w, out_h, out_w, stream);
          },
          stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<std::uint8_t> out(rgb_numel);
      CUDA_CHECK(cudaMemcpyAsync(out.data(), rgb.ptr, rgb_numel, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return out;
    };

    dec.set_graph_enabled(false);
    const auto base = run_stream();
    check(dec.graph_entries() == 0, "flash graph disabled: no entries");

    dec.set_graph_enabled(true);
    const auto first = run_stream();  // warmup (first frame) + capture + replay 混合
    const int cap_entries = dec.graph_entries();
    const int replays_after_first = dec.last_graph_replays();
    const auto second = run_stream();  // 全部命中 replay
    const int replays_second = dec.last_graph_replays();
    std::printf("[graph] flash entries=%d replays(first run)=%d replays(second run)=%d\n", cap_entries,
                replays_after_first, replays_second);
    check(cap_entries > 0, "flash graph on: captured entries > 0");
    check(replays_after_first > 0, "flash first run: replays > 0");
    check(replays_second > 0, "flash second run: replays > 0");
    check(first == base, "flash graph run 1 RGB24 == graph-off baseline (bit-exact)");
    check(second == base, "flash graph run 2 RGB24 == graph-off baseline (bit-exact)");
    const tela::perf::Snapshot snap = tela::perf::state().snapshot();
    std::printf("[graph] flash perf cuda_graph=%s\n", tela::perf::state().cuda_graph_summary().c_str());
    check(snap.note_count("cuda_graph_error") == 0, "flash graph: no capture fallback");
  }

  std::printf("[graph] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
