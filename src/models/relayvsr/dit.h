#pragma once

#include "core/arena.h"
#include "models/common/graph.h"
#include "models/relayvsr/dit_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace relay {

class DitKvCache;

// 上游 `model_vsr.py:21-28` 的 DiT chunk 常量。
constexpr int kDitChunkTokens = 32768;   // RELAY_WAN_CHUNK_TOKENS
constexpr int kDitCacheKeyframes = 7;    // RELAY_WAN_CACHE_KEYFRAMES

// 一个 chunk 的调度描述（`model_vsr.py:114-162` 的 forward_orig 循环）。
//   start / frames : 本 chunk 首个关键帧的全局下标与帧数（grid_sizes[0]）
//   store          : end < total_frames（后面还有 chunk 才写 cache）
struct DitChunk {
  int start = 0;
  int frames = 0;
  bool store = false;
};

// 纯调度规划（不分配显存）：
//   chunk = max(1, chunk_tokens / tokens_per_frame)
//   if frames <= chunk + cache_keyframes: chunk = frames
//   for start in range(0, frames, chunk): end = min(start+chunk, frames), store = end < frames
// 默认常量与上游一致；chunk_tokens/cache_keyframes 可覆盖（小尺寸对拍用来低成本覆盖多 chunk 路径）。
std::vector<DitChunk> plan_dit_chunks(int frames, int tokens_per_frame,
                                      int chunk_tokens = kDitChunkTokens,
                                      int cache_keyframes = kDitCacheKeyframes);

// Wan DiT 单层 block 的工作空间 + 前向（`RelayVSRAttentionBlock.forward`）。
//
// 一个对象绑定 (batch, frames, height, width)；`forward(block_index, ...)` 跑一层。
// 传入 cache 时支持跨 chunk 的 K/V cache（T6.2，语义见 cache.h）：
//   start = 本 chunk 首个关键帧的全局下标，store = 后面还有 chunk（写 cache）。
// cache == nullptr 时退化为单 chunk（T6.1）：start 必须为 0、store 必须为 false。
//
// 布局约定（与 comfy 一致）：
//   x        [batch, s, dim]       s = frames*height*width，token 顺序 (frame, y, x)
//   e0       [batch, 6, dim]       time_projection 的输出（block 内再加 self.modulation）
//   freqs    [s, head_dim/2, 2, 2] FP32  RoPE（token 维与 x 一致；batch 共用）
//   context  [batch, text_len, dim]
//
// 单层语义（modulate(x, norm, shift, scale) = norm(x) * (1+scale) + shift）：
//   e_k   = e0[..,k,:] + modulation[k,:]            (BF16, k=0..5)
//   xn    = modulate(x, norm1, e_0, e_1)            LayerNorm 无 affine, eps
//   sa    = o(window_attention(RoPE(rmsnorm(q(xn))), RoPE(rmsnorm(k(xn))), v(xn)))
//   x    += sa * e_2
//   x    += cross_attn(norm3(x), context)           norm3 = LayerNorm 带 affine；全注意力 over context
//   xn2   = modulate(x, norm2, e_3, e_4)
//   x    += ffn(xn2) * e_5                          ffn = [Linear(dim→ffn), GELU(tanh), Linear(ffn→dim)]
//
// 窗口注意力：window = spatial_window_size (22,40)，temporal_context_frames = 4，clamp=true。
class DitBlockRunner {
 public:
  DitBlockRunner(const DitWeights& weights, int batch, int frames, int height, int width);
  ~DitBlockRunner();
  DitBlockRunner(const DitBlockRunner&) = delete;
  DitBlockRunner& operator=(const DitBlockRunner&) = delete;

  int batch() const noexcept { return batch_; }
  int frames() const noexcept { return frames_; }
  int height() const noexcept { return height_; }
  int width() const noexcept { return width_; }
  int tokens() const noexcept { return tokens_; }  // frames*height*width（每 batch）

  // block_index: 0..blocks.size()-1；x 原地更新（与 comfy 的 in-place 语义一致）。
  // cache/start/store 见类注释；start 单位是全局关键帧下标（与 model_vsr.py 的 forward_orig 一致）。
  // 本对象按构造时的 frames 分配最大工作空间；本次跑 frames 帧（<= 构造 frames）。
  void forward(int block_index, __nv_bfloat16* x, const __nv_bfloat16* e0, const float* freqs,
               const __nv_bfloat16* context, cudaStream_t stream, DitKvCache* cache = nullptr, int start = 0,
               bool store = false);

  // 动态帧数版本（1 <= frames <= 构造 frames）：内部所有数组按构造最大帧数分配，本次只处理前 frames 帧。
  void forward_chunk(int block_index, int frames, __nv_bfloat16* x, const __nv_bfloat16* e0, const float* freqs,
                     const __nv_bfloat16* context, cudaStream_t stream, DitKvCache* cache, int start, bool store);

  // 调试/对拍用：最近一次 forward 的中间缓冲（最后一个 batch 的内容）。
  const __nv_bfloat16* debug_xn() const noexcept { return xn_; }
  const __nv_bfloat16* debug_q() const noexcept { return q_; }
  const __nv_bfloat16* debug_k() const noexcept { return k_; }
  const __nv_bfloat16* debug_v() const noexcept { return v_; }
  const __nv_bfloat16* debug_attn_out() const noexcept { return attn_out_; }
  const __nv_bfloat16* debug_sa_o() const noexcept { return sa_o_; }
  const __nv_bfloat16* debug_n3() const noexcept { return n3_; }
  const __nv_bfloat16* debug_ca_q() const noexcept { return ca_q_; }
  const __nv_bfloat16* debug_ca_out() const noexcept { return ca_out_; }
  const __nv_bfloat16* debug_ca_o() const noexcept { return ca_o_; }
  const __nv_bfloat16* debug_xn2() const noexcept { return xn2_; }
  const __nv_bfloat16* debug_ff_up() const noexcept { return ff_up_; }
  const __nv_bfloat16* debug_ff_out() const noexcept { return ff_out_; }

 private:
  const DitWeights& w_;
  int batch_ = 0, frames_ = 0, height_ = 0, width_ = 0, tokens_ = 0;
  tela::Arena arena_;

  __nv_bfloat16* xn_ = nullptr;        // [tokens, dim]
  __nv_bfloat16* q_ = nullptr;         // [tokens, dim]  自注意力 q（RoPE 后）
  __nv_bfloat16* k_ = nullptr;         // [tokens, dim]
  __nv_bfloat16* v_ = nullptr;         // [tokens, dim]
  __nv_bfloat16* attn_out_ = nullptr;  // [tokens, dim]  window attention 输出（o 投影前）
  __nv_bfloat16* sa_o_ = nullptr;      // [tokens, dim]  self_attn 的 o 投影输出
  __nv_bfloat16* n3_ = nullptr;        // [tokens, dim]  norm3(x)
  __nv_bfloat16* ca_q_ = nullptr;      // [tokens, dim]  cross-attn q（rmsnorm 后）
  __nv_bfloat16* ca_out_ = nullptr;    // [tokens, dim]  cross-attn 输出（o 投影前）
  __nv_bfloat16* ca_o_ = nullptr;      // [tokens, dim]  cross-attn o 投影输出
  __nv_bfloat16* xn2_ = nullptr;       // [tokens, dim]  modulate2(x)（ffn 输入）
  __nv_bfloat16* ff_up_ = nullptr;     // [tokens, ffn_dim]
  __nv_bfloat16* ff_out_ = nullptr;    // [tokens, dim]  ffn 输出（gate 前）
  __nv_bfloat16* ca_k_ = nullptr;      // [text_len, dim]
  __nv_bfloat16* ca_v_ = nullptr;      // [text_len, dim]
  __nv_bfloat16* emod_bf16_ = nullptr; // [6, dim]  e0 + modulation（BF16）
  float* emod_ = nullptr;              // [6, dim]  上面转 float
  void* scratch_ = nullptr;            // int8 激活量化的 scratch
  std::size_t scratch_bytes_ = 0;
  tela::Arena join_arena_;             // 有 cache 时的 K/V 拼接缓冲 [past + frames, tokens, dim]
  __nv_bfloat16* k_join_ = nullptr;
  __nv_bfloat16* v_join_ = nullptr;
};

// Wan DiT 的 chunk 分块调度器（T6.3）。
//
// 对齐 `RelayVSRWanModel.forward_orig` 的循环骨架（不含 lq_proj/patch_embed/head/unpatchify）：
//   plan_dit_chunks() 得到 chunks；多 chunk 时为每个 block 分配一块 K/V cache（单 chunk 不分配）；
//   调用方按 chunk 顺序准备该 chunk 的 hidden（[batch, frames*tokens, dim]）与 freqs 切片，
//   调 run_chunk(chunk_index, hidden, e0, freqs, context, stream) 顺序跑全部 block。
// 工作空间按最大 chunk 帧数只分配一份（runner 内部 forward_chunk 支持更短的尾 chunk）。
class DitChunkedBlocks {
 public:
  DitChunkedBlocks(const DitWeights& weights, int batch, int frames, int height, int width,
                   int chunk_tokens = kDitChunkTokens, int cache_keyframes = kDitCacheKeyframes);
  ~DitChunkedBlocks();
  DitChunkedBlocks(const DitChunkedBlocks&) = delete;
  DitChunkedBlocks& operator=(const DitChunkedBlocks&) = delete;

  int batch() const noexcept { return batch_; }
  int frames() const noexcept { return frames_; }
  int height() const noexcept { return height_; }
  int width() const noexcept { return width_; }
  int tokens_per_frame() const noexcept { return height_ * width_; }
  const std::vector<DitChunk>& chunks() const noexcept { return chunks_; }
  bool uses_cache() const noexcept { return !caches_.empty(); }
  int num_blocks() const noexcept { return static_cast<int>(w_.blocks.size()); }

  // 按顺序处理第 chunk_index 个 chunk：hidden 原地经全部 block 更新。
  //   hidden [batch, chunk.frames * height * width, dim] BF16
  //   freqs  [chunk.frames * height * width, head_dim/2, 2, 2] FP32（已按全局 token 切片）
  //   e0 [batch, 6, dim]；context [batch, text_len, dim]
  void run_chunk(int chunk_index, __nv_bfloat16* hidden, const __nv_bfloat16* e0, const float* freqs,
                 const __nv_bfloat16* context, cudaStream_t stream);

 private:
  const DitWeights& w_;
  int batch_ = 0, frames_ = 0, height_ = 0, width_ = 0, tokens_per_frame_ = 0;
  std::vector<DitChunk> chunks_;
  std::unique_ptr<DitBlockRunner> runner_;              // 最大 chunk 帧数的工作空间
  std::vector<std::unique_ptr<DitKvCache>> caches_;     // 多 chunk 时每个 block 一块；单 chunk 为空
};

// Wan 关键帧 DiT 整网前向（T6.4）：`RelayVSRWanModel._forward` + `forward_orig` 的完整等价物。
//
// 输入输出（BF16，与 ComfyUI `model_options={"dtype": bfloat16}` 同口径）：
//   x         [batch, in_channels, total_frames, latent_h, latent_w]
//   lq_pixels [batch, 3, total_frames, lq_h, lq_w]（[-1,1]；空间按上游裁剪 + replicate pad 到
//             latent_h*latent_stride × latent_w*latent_stride）
//   timestep  [batch] FP32 设备指针（采样时 sigma=1 → 1000）
//   context   [batch, text_len, text_dim]（权重内置 positive_conditioning 也是这个形状）
//   out       [batch, out_channels, total_frames, latent_h, latent_w]（原地写满）
//
// 链路：
//   time_embedding(sinusoidal(t)) → e（head 用）+ e0=time_projection(SiLU(e))（30 层用）
//   text_embedding(context) → context_emb
//   每 chunk：hidden = patch_embedding(x_chunk) [FP32→BF16] + lq_proj_in(lq_chunk) [BF16]
//            → DitChunkedBlocks（30 层，多 chunk 时每层 cache）→ Head → unpatchify → out[start:end]
// 约束：cfg.patch_size 必须为 [1,2,2]，latent_h/latent_w 为偶数（真实 latent_size 恒为偶数）。
class DitModelRunner {
 public:
  DitModelRunner(const DitWeights& weights, int batch, int total_frames, int latent_height, int latent_width,
                 int chunk_tokens = kDitChunkTokens, int cache_keyframes = kDitCacheKeyframes);
  ~DitModelRunner();
  DitModelRunner(const DitModelRunner&) = delete;
  DitModelRunner& operator=(const DitModelRunner&) = delete;

  int batch() const noexcept { return batch_; }
  int total_frames() const noexcept { return total_frames_; }
  int latent_height() const noexcept { return latent_h_; }
  int latent_width() const noexcept { return latent_w_; }
  const std::vector<DitChunk>& chunks() const noexcept { return blocks_->chunks(); }
  bool uses_cache() const noexcept { return blocks_->uses_cache(); }
  // 调试/对拍：最近一次 forward 的最后一个 chunk 的 post-block hidden（[batch, cf*tokens, dim]）
  const __nv_bfloat16* debug_hidden() const noexcept { return hidden_; }

  void forward(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* lq_pixels, int lq_h, int lq_w,
               const float* timestep, const __nv_bfloat16* context, cudaStream_t stream);

  // CUDA Graph（T8.1）：单 chunk 路径（chunks().size()==1）可被 capture 成一张 graph，
  // 后续同形状同指针的 forward 只做一次 replay；多 chunk 路径（含 cache）不进 graph。
  // 每个形状第一次 forward 做 warmup 普通执行，第二次起 capture 并立即 replay，之后命中 replay。
  void set_graph_enabled(bool enabled) noexcept { graph_enabled_ = enabled; }
  bool graph_enabled() const noexcept { return graph_enabled_; }
  void clear_graph_cache() noexcept { graph_cache_.clear(); }
  int graph_entries() const noexcept { return static_cast<int>(graph_cache_.entries.size()); }
  int last_graph_replays() const noexcept { return last_graph_replays_; }

 private:
  struct GraphShape {
    int batch = 0, total_frames = 0, latent_h = 0, latent_w = 0, lq_h = 0, lq_w = 0;
    bool operator==(const GraphShape&) const = default;
  };
  struct GraphKey {
    GraphShape shape{};
    std::uintptr_t out_ptr = 0, x_ptr = 0, lq_ptr = 0, timestep_ptr = 0, context_ptr = 0;
    std::uintptr_t arena_ptr = 0;
    std::size_t arena_bytes = 0;
    cudaStream_t stream = nullptr;
    bool operator==(const GraphKey&) const = default;
  };
  void forward_impl(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* lq_pixels, int lq_h, int lq_w,
                    const float* timestep, const __nv_bfloat16* context, cudaStream_t stream);

  const DitWeights& w_;
  int batch_ = 0, total_frames_ = 0, latent_h_ = 0, latent_w_ = 0;
  int tok_h_ = 0, tok_w_ = 0, tokens_per_frame_ = 0, dim_ = 0;
  int latent_stride_ = 0, lq_h_pad_ = 0, lq_w_pad_ = 0;
  int patch_in_ = 0, patch_area_ = 0;
  std::unique_ptr<DitChunkedBlocks> blocks_;
  tela::Arena arena_;
  bool weights_ready_ = false;
  bool rope_ready_ = false;

  // patch_embedding 的 FP32 权重（comfy 固定 FP32）+ time/text/rope
  float* patch_w_f32_ = nullptr;
  float* patch_b_f32_ = nullptr;
  float* time_sin_ = nullptr;
  __nv_bfloat16* time_in_ = nullptr;
  __nv_bfloat16* time_mid_ = nullptr;
  __nv_bfloat16* time_e_ = nullptr;
  __nv_bfloat16* time_proj_in_ = nullptr;
  __nv_bfloat16* e0_ = nullptr;
  __nv_bfloat16* ctx_tmp_ = nullptr;
  __nv_bfloat16* ctx_out_ = nullptr;
  float* rope_ids_ = nullptr;
  float* freqs_ = nullptr;

  // per-chunk 工作区（按最大 chunk 帧数分配）
  __nv_bfloat16* hidden_ = nullptr;
  __nv_bfloat16* x_slice_ = nullptr;
  float* x_f32_ = nullptr;
  float* patches_f32_ = nullptr;
  float* patch_y_f32_ = nullptr;
  std::size_t patch_tile_rows_ = 0;

  // lq_proj_in 逐帧（BF16）工作区
  __nv_bfloat16* lq_in_ = nullptr;
  __nv_bfloat16* lq_unshuf_ = nullptr;
  __nv_bfloat16* lq_ws_ = nullptr;
  __nv_bfloat16* lq_y1_ = nullptr;
  __nv_bfloat16* lq_patches_ = nullptr;
  __nv_bfloat16* lq_y2_ = nullptr;
  __nv_bfloat16* lq_out_ = nullptr;

  // head / unpatchify
  __nv_bfloat16* head_shift_bf_ = nullptr;
  __nv_bfloat16* head_scale_bf_ = nullptr;
  float* head_shift_f32_ = nullptr;
  float* head_scale_f32_ = nullptr;
  __nv_bfloat16* head_mod_ = nullptr;
  __nv_bfloat16* head_out_ = nullptr;
  __nv_bfloat16* chunk_out_ = nullptr;
  std::size_t head_tile_rows_ = 0;

  bool graph_enabled_ = true;
  int last_graph_replays_ = 0;
  tela::model::GraphCache<GraphKey, std::monostate, 4, GraphShape, 8> graph_cache_;
};

}  // namespace relay
