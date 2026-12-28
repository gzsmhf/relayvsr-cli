// T6.3 验收：Wan DiT chunk 分块调度（plan_dit_chunks + DitChunkedBlocks）。
//
// 用法：dit_chunk_check <dump_dir> <dit_ckpt>
//   A) 默认常量（32768 / 7）的纯规划用例：chunk=max(1,32768//tokens)；
//      frames <= chunk+7 时一次跑完（chunk=frames，store=false）；否则按 chunk 切分，store=end<frames。
//   B) dump 由 tools/parity_dump.py --case dit_chunks 生成（真实 int8 权重 blocks[0..1]）：
//      小尺寸覆盖调度代码路径（chunk_tokens=240, cache_keyframes=7, h=6,w=10,tokens=60）：
//        - multi: frames=14 → 4,4,4,2（多 chunk，每层 cache 跨 chunk；含尾 chunk 2 帧 < 最大 4 帧）
//        - single: frames=10 → 10 <= 4+7 → 单次跑完（无 cache）
//      对拍 blocks[0..1] 链式输出（2 层 = 10 个 int8 线性；判据 3% peak，沿用 T6.1 block out 上限）。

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
  std::printf("[dit-chunk] %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

using Chunk = std::tuple<int, int, bool>;

std::string show(const std::vector<relay::DitChunk>& got) {
  std::string s;
  for (const auto& c : got) {
    if (!s.empty()) s += ", ";
    s += "(" + std::to_string(c.start) + "," + std::to_string(c.frames) + "," + (c.store ? "T" : "F") + ")";
  }
  return "[" + s + "]";
}

bool same(const std::vector<relay::DitChunk>& got, const std::vector<Chunk>& want) {
  if (got.size() != want.size()) return false;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i].start != std::get<0>(want[i]) || got[i].frames != std::get<1>(want[i]) ||
        got[i].store != std::get<2>(want[i])) {
      return false;
    }
  }
  return true;
}

void check_plan(const std::string& label, int frames, int tokens, const std::vector<Chunk>& want,
                int chunk_tokens = relay::kDitChunkTokens, int cache_keyframes = relay::kDitCacheKeyframes) {
  const auto got = relay::plan_dit_chunks(frames, tokens, chunk_tokens, cache_keyframes);
  const bool ok = same(got, want);
  std::printf("[dit-chunk] plan %-28s frames=%d tokens=%d -> %s %s\n", label.c_str(), frames, tokens,
              show(got).c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint16_t bits(__nv_bfloat16 v) {
  std::uint16_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

struct Err {
  double max_abs = 0, mean_abs = 0, ref_absmax = 0;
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

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[dit-chunk] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: dit_chunk_check <dump_dir> <dit_ckpt>\n");
    return 2;
  }

  std::printf("[dit-chunk] ---- A) plan_dit_chunks (defaults 32768 / 7) ----\n");
  // 720p 真实网格 tokens=3192：raw chunk=10，cache_keyframes=7。
  check_plan("720p 18kf (multi)", 18, 3192, {{0, 10, true}, {10, 8, false}});
  check_plan("720p 17kf (threshold)", 17, 3192, {{0, 17, false}});
  check_plan("720p 1kf", 1, 3192, {{0, 1, false}});
  // tokens > 32768：raw chunk=1；frames<=1+7=8 时一次跑完（chunk=frames）。
  check_plan("tokens 40000, 8kf single", 8, 40000, {{0, 8, false}});
  check_plan("tokens 40000, 9kf multi", 9, 40000,
             {{0, 1, true}, {1, 1, true}, {2, 1, true}, {3, 1, true}, {4, 1, true}, {5, 1, true}, {6, 1, true},
              {7, 1, true}, {8, 1, false}});
  // tokens=60：raw chunk=546；554>553 → 2 chunks；553<=553 → 单次。
  check_plan("tokens 60, 554kf multi", 554, 60, {{0, 546, true}, {546, 8, false}});
  check_plan("tokens 60, 553kf single", 553, 60, {{0, 553, false}});
  check_plan("tokens 1000, 100kf", 100, 1000,
             {{0, 32, true}, {32, 32, true}, {64, 32, true}, {96, 4, false}});
  // 覆盖参数（与 dit_chunks dump 一致）。
  check_plan("override multi", 14, 60, {{0, 4, true}, {4, 4, true}, {8, 4, true}, {12, 2, false}}, 240, 7);
  check_plan("override single", 10, 60, {{0, 10, false}}, 240, 7);

  auto throws_bad = [](auto&& fn) {
    try {
      fn();
      return false;
    } catch (const std::invalid_argument&) {
      return true;
    }
  };
  check(throws_bad([] { relay::plan_dit_chunks(0, 60); }), "plan invalid: frames=0 throws");
  check(throws_bad([] { relay::plan_dit_chunks(4, 0); }), "plan invalid: tokens=0 throws");
  check(throws_bad([] { relay::plan_dit_chunks(4, 60, 240, -1); }), "plan invalid: cache_keyframes<0 throws");

  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::DitConfig cfg = relay::load_dit_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::DitWeights> weights = relay::load_dit_weights(file, cfg, stream);

  constexpr int h = 6, w = 10, tokens = h * w;
  const int dim = cfg.dim();
  check(dim == 3072 && weights->blocks.size() >= 2, "weights loaded: dim 3072, >=2 blocks");

  // 只取前 2 层做调度对拍（指针指向已加载的 5GB 权重，不复制数据）。
  relay::DitWeights subset;
  subset.cfg = weights->cfg;
  subset.blocks.assign(weights->blocks.begin(), weights->blocks.begin() + 2);

  const auto& e0_ref = dump.at("dch_e0");
  const auto& ctx_ref = dump.at("dch_context");
  check(e0_ref.numel() == 6 * dim && ctx_ref.numel() == std::size_t(cfg.text_len) * dim,
        "dch_e0/dch_context numel");
  DeviceBuf<__nv_bfloat16> de0(6 * dim), dctx(ctx_ref.numel());
  upload(e0_ref.data.data(), de0.ptr, e0_ref.numel() * sizeof(__nv_bfloat16), stream);
  upload(ctx_ref.data.data(), dctx.ptr, ctx_ref.numel() * sizeof(__nv_bfloat16), stream);

  auto run_sequence = [&](const char* tag, relay::DitChunkedBlocks& sched, int chunk_count, bool single) {
    std::size_t max_tokens = 0;
    for (const auto& c : sched.chunks()) max_tokens = std::max(max_tokens, std::size_t(c.frames) * tokens);
    DeviceBuf<__nv_bfloat16> dx(max_tokens * dim);
    DeviceBuf<float> dfreq(max_tokens * (cfg.attention_head_dim / 2) * 4);
    for (int ci = 0; ci < chunk_count; ++ci) {
      const std::string prefix = single ? std::string(tag) : std::string(tag) + std::to_string(ci);
      const auto& x_ref = dump.at(prefix + "_x");
      const auto& f_ref = dump.at(prefix + "_freqs");
      const auto& out_ref = dump.at(prefix + "_out");
      const std::size_t num = std::size_t(sched.chunks()[ci].frames) * tokens * dim;
      if (x_ref.numel() != num || out_ref.numel() != num ||
          f_ref.numel() != std::size_t(sched.chunks()[ci].frames) * tokens * (cfg.attention_head_dim / 2) * 4) {
        check(false, prefix + ": dump shape matches chunk");
        continue;
      }
      upload(x_ref.data.data(), dx.ptr, x_ref.numel() * sizeof(__nv_bfloat16), stream);
      upload(f_ref.data.data(), dfreq.ptr, f_ref.numel() * sizeof(float), stream);
      sched.run_chunk(ci, dx.ptr, de0.ptr, dfreq.ptr, dctx.ptr, stream);
      const auto got = download(dx.ptr, num, stream);
      const Err e = compare_bf16(got, out_ref.as<__nv_bfloat16>());
      std::printf("[dit-chunk] %-12s max_abs=%.3e (%.3f%% of peak %.2f) mean_abs=%.3e exact=%zu/%zu\n",
                  prefix.c_str(), e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax,
                  e.mean_abs, e.exact, e.total);
      check(e.max_abs <= 0.03 * e.ref_absmax, prefix + ": two-block chunk out max_abs <= 3% peak");
    }
  };

  std::printf("[dit-chunk] ---- B) multi-chunk sequence (blocks[0..1], override 240 / 7) ----\n");
  {
    relay::DitChunkedBlocks sched(subset, 1, 14, h, w, 240, 7);
    const std::vector<Chunk> want = {{0, 4, true}, {4, 4, true}, {8, 4, true}, {12, 2, false}};
    const auto& chunks = sched.chunks();
    std::printf("[dit-chunk] sched chunks: %s uses_cache=%d blocks=%d\n", show(chunks).c_str(),
                sched.uses_cache() ? 1 : 0, sched.num_blocks());
    check(same(chunks, want), "DitChunkedBlocks multi: chunks == (0,4,T),(4,4,T),(8,4,T),(12,2,F)");
    check(sched.uses_cache() && sched.num_blocks() == 2, "DitChunkedBlocks multi: uses cache, 2 blocks");
    run_sequence("dch", sched, 4, false);
  }

  std::printf("[dit-chunk] ---- C) single-pass (blocks[0..1], override 240 / 7, frames=10) ----\n");
  {
    relay::DitChunkedBlocks sched(subset, 1, 10, h, w, 240, 7);
    const std::vector<Chunk> want = {{0, 10, false}};
    const auto& chunks = sched.chunks();
    std::printf("[dit-chunk] sched chunks: %s uses_cache=%d blocks=%d\n", show(chunks).c_str(),
                sched.uses_cache() ? 1 : 0, sched.num_blocks());
    check(same(chunks, want), "DitChunkedBlocks single: chunks == (0,10,F)");
    check(!sched.uses_cache(), "DitChunkedBlocks single: no cache allocated");
    run_sequence("dch_one", sched, 1, true);
  }

  // 默认常量下的单次跑完路径（不做数值对拍，确认构造与 plan 一致）。
  {
    relay::DitChunkedBlocks sched(subset, 1, 3, h, w);
    const std::vector<Chunk> want = {{0, 3, false}};
    check(same(sched.chunks(), want) && !sched.uses_cache(),
          "DitChunkedBlocks defaults: small frames single-pass, no cache");
  }

  std::printf("[dit-chunk] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
