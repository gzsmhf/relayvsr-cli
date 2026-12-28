#pragma once

#include "core/arena.h"
#include "models/common/graph.h"
#include "models/relayvsr/flash_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace relay {

// 一个 block 的 KV（`RelayFlashAttention.condition()` / `video()` 返回的 kv）：
//   k: [batch, 1, height, width, kv_groups, head_dim]
//   v: 同形。
//   - condition 返回的 k 已经做过 RoPE（t=0 的 freqs）；
//   - video/history 返回的 k 是 key_norm 之后**未旋转**的（下一帧用 freqs_past 现旋转）。
struct FlashKV {
  __nv_bfloat16* k = nullptr;
  __nv_bfloat16* v = nullptr;
};

// 一个 block-stack 长度的 KV 存储（depth 个 FlashKV），拥有自己的 Arena。
// condition 的 start / end 与逐帧 history 都装在这种对象里，可同时存在多份。
struct FlashKVSet {
  std::vector<FlashKV> layers;
  tela::Arena arena;
};

// RelayVSR Flash 逐帧解码器（`model_vsr.py` 的 RelayFlash）。
//
// 语义：
//   prepare_condition(latent, freqs)   condition 路径（T5.1，见 flash.cpp 顶部注释）
//   decode_frame(lr, freqs, freqs_past, cond_start, cond_end, history, next_history)
//       x = lr_encoder(lr) + video_type_embedding
//       for block, cond, past in zip(blocks, condition, history):
//           x, kv = block.video(x, freqs, freqs_past, h, w, cond, past)
//       （spatial_head / residual / bicubic 在 T5.3 里接）
//
// token 维是 [b, h, w] 行主序；`[tokens, dim]` 与 `[b, 1, h, w, num_heads, head_dim]` 同一块内存。
// 常量来自 FlashConfig：eps=1e-5，num_heads=8，kv_groups=2，head_dim=64，
// condition_self_window_size / start_condition_window_size / end_condition_window_size / video_window_size。
class FlashDecoder {
 public:
  // 权重必须比本对象活得久。latent 的空间尺寸 (height, width) 与 batch 在此固定。
  FlashDecoder(const FlashWeights& weights, int batch, int height, int width);
  ~FlashDecoder();
  FlashDecoder(const FlashDecoder&) = delete;
  FlashDecoder& operator=(const FlashDecoder&) = delete;

  int batch() const noexcept { return batch_; }
  int height() const noexcept { return height_; }
  int width() const noexcept { return width_; }
  int tokens() const noexcept { return tokens_; }  // batch * height * width

  // 分配一组 depth 层的 KV 存储（尺寸与本对象绑定）。
  FlashKVSet make_kv_set() const;

  // 只跑 condition_encoder（含 type embedding），结果留在 residual()。对拍/调试用。
  // latent: [batch, latent_channels, height, width] BF16（NCHW）
  void encode_condition(const __nv_bfloat16* latent, cudaStream_t stream);

  // latent 同上；freqs: [height*width, head_dim/2, 2, 2] FP32（grid_rope(t=0) 的结果）。
  // out 的 layers 长度需为 depth（= blocks.size()）；block_limit >= 0 时只跑前 block_limit 个 block。
  void prepare_condition(const __nv_bfloat16* latent, const float* freqs, FlashKVSet& out,
                         cudaStream_t stream, int block_limit = -1);

  // 只跑 lr_encoder + video_type_embedding，结果留在 residual()。对拍/调试用。
  // lr: [batch, 3, height * latent_stride, width * latent_stride] BF16（NCHW）
  void encode_lr(const __nv_bfloat16* lr, cudaStream_t stream);

  // 解码一帧（block 栈，spatial_head 之前）：
  //   lr            [batch, 3, height*latent_stride, width*latent_stride] BF16
  //   freqs         grid_rope(0) 的 freqs [height*width, head_dim/2, 2, 2] FP32
  //   freqs_past    grid_rope(-1) 的 freqs，同上
  //   cond_start/end prepare_condition 的两份结果（depth 层）
  //   history       上一帧的 next_history；首帧传 nullptr（则没有 past 平面，Tk = 3）
  //   next_history  写入本帧的 history（未旋转 k + v）；不得与 history 是同一个对象
  // 结束后 residual() 是本帧 block 栈的输出 x [tokens, dim]。
  void decode_frame(const __nv_bfloat16* lr, const float* freqs, const float* freqs_past,
                    const FlashKVSet& cond_start, const FlashKVSet& cond_end, const FlashKVSet* history,
                    FlashKVSet& next_history, cudaStream_t stream);

  // 把 block 栈的输出 x 变成最终帧（T5.3，model_vsr.py:329-333 的 decode_frame 尾巴）：
  //   residual = pixel_shuffle(residual_projection(spatial_head(x)), pixel_shuffle) * detail
  //   out      = bicubic(lr, upscale_factor) + residual
  //   x    [tokens, dim] BF16（decode_frame 后的 residual()）；与 lr 的 batch 一致
  //   lr   [batch, 3, height*latent_stride, width*latent_stride] BF16
  //   out  [batch, 3, height*pixel_shuffle, width*pixel_shuffle] BF16（= lr 的 2× 尺寸）
  //   detail：残差缩放（解码器 detail 参数；1.0 表示不缩放）
  void finish_frame(const __nv_bfloat16* x, const __nv_bfloat16* lr, float detail, __nv_bfloat16* out,
                    cudaStream_t stream);

  // 完整解码（`model_vsr.py` 的 RelayFlash.decode）：窗口 / 帧循环 + 帧收集。
  //   latent [batch, latent_channels, n_keyframes, height, width] BF16
  //   lq     [frames, lq_height, lq_width, 3] FP32 in [0,1]（IMAGE：逐帧 HWC）
  //   out    [batch, 3, frames, lq_height * upscale_factor, lq_width * upscale_factor] FP32 in [0,1]
  // 行为：
  //   keyframes = range(0, frames-1, 15) + [frames-1]；
  //   窗口 (keyframes[w], keyframes[w+1])（只有 1 个 keyframe 时窗口是 (kf[0], kf[0])）；
  //   每窗口 start = 上一窗口的 end，end = prepare_condition(kf[min(w+1, n-1)])；
  //   history 在窗口内逐帧传递、换窗口重置；window > 0 时跳过窗口首帧（与上一窗口共享）；
  //   lr：lq*2-1 → bf16 → replicate pad 到 (height*latent_stride, width*latent_stride)；
  //   out：decoded 左上裁剪到 (lq_h, lq_w)*upscale → (v+1)/2 → clamp[0,1] → FP32。
  // 校验 n_keyframes == len(relay_keyframes(frames))、height/width 与 relay_latent_size 一致，
  // 失败抛 std::invalid_argument（对应 comfy 的 decode_output_shape ValueError）。
  void decode(const __nv_bfloat16* latent, int n_keyframes, const float* lq, int frames, int lq_height, int lq_width,
              float detail, float* out, cudaStream_t stream);

  // 流式解码（T8.2）：与 decode 完全相同的窗口/帧循环，但每算完一帧就调用
  //   sink(frame, decoded_bf16)
  // 而不是把整段 FP32 输出留在显存。decoded_bf16 是内部缓冲（[batch, 3, h*pixel_shuffle, w*pixel_shuffle]
  // BF16，crop 前的完整 decoded 帧），下一次 sink 调用前会被覆写；sink 若需跨帧保留必须自行拷贝。
  // sink 在调用线程内同步执行，允许在其中同步 stream / 读回设备内存。
  // lq_frame(frame) 返回该帧 lq 的设备指针 [lq_height, lq_width, 3] FP32；同一 stream 上同步拷贝即可，
  // 不需要把整段 lq 常驻显存。
  using FrameSink = std::function<void(int frame, const __nv_bfloat16* decoded_bf16)>;
  using LqFrameFn = std::function<const float*(int frame)>;
  void decode_stream(const __nv_bfloat16* latent, int n_keyframes, const LqFrameFn& lq_frame, int frames,
                     int lq_height, int lq_width, float detail, const FrameSink& sink, cudaStream_t stream);

  // 流式解码的显存需求（T8.2 显存规划用）：固定工作区（含 4 份 KV set 与 lr）字节数。
  // 与 decode() 相比，省掉的是调用方整段 [b,3,F,out_h,out_w] FP32 输出与整段 lq FP32。
  std::size_t fixed_workspace_bytes() const noexcept { return arena_.capacity(); }

  // CUDA Graph（T8.1）：decode_stream 的逐帧路径（lr_encoder + 10 层 video block + history + sink）
  // 可被 capture 成一张 graph，后续同形状帧只做一次 replay（省掉逐帧几十次 kernel launch）。
  // graph_mode=false 关闭 capture（默认开启；capture 失败自动回退到普通执行并记 perf off 原因）。
  // 每帧会做一次 warmup 普通执行（不进 graph），同形状帧第二帧起 replay；条件切换/窗口边界
  // 仍由 decode_stream 的 host 循环处理，不进 graph。
  void set_graph_enabled(bool enabled) noexcept { graph_enabled_ = enabled; }
  bool graph_enabled() const noexcept { return graph_enabled_; }
  void clear_graph_cache() noexcept;
  // 已 capture 的 graph 数量 / 最近一次 decode_stream 的 replay 次数（调试/验收用）
  int graph_entries() const noexcept;
  int last_graph_replays() const noexcept { return last_graph_replays_; }

  // 当前 residual 流 [tokens, dim]（最后一个编码/解码步骤的输出 x）。
  const __nv_bfloat16* residual() const noexcept { return x_; }

  // 调试/对拍用：跑完最后一个 block 后各内部缓冲的内容（布局见 flash.cpp）。
  //   debug_q()      : 该 block 的 q（RoPE 之后，[tokens, dim]）
  //   debug_norm()   : ffn_norm(x)（[tokens, dim]）
  //   debug_attn()   : down 输出（[tokens, dim]）
  //   debug_gate_up(): gate_up_proj(ffn_norm) 输出（[tokens, 2*hidden_dim]）
  //   debug_swiglu() : swiglu 输出（[tokens, hidden_dim]）
  const __nv_bfloat16* debug_q() const noexcept { return q_; }
  const __nv_bfloat16* debug_norm() const noexcept { return n_; }
  const __nv_bfloat16* debug_attn() const noexcept { return a_; }
  const __nv_bfloat16* debug_gate_up() const noexcept { return gu_; }
  const __nv_bfloat16* debug_swiglu() const noexcept { return ff_; }

 private:
  // 逐帧 graph key：形状 + 会进 graph 的所有缓冲指针（weights / freqs / cond / history / sink 目标）。
  struct GraphShape {
    int batch = 0, height = 0, width = 0, lq_height = 0, lq_width = 0;
    bool has_past = false;
    bool emit = false;
    bool operator==(const GraphShape&) const = default;
  };
  struct GraphKey {
    GraphShape shape{};
    std::uintptr_t lr_ptr = 0, freqs_ptr = 0, freqs_past_ptr = 0;
    std::uintptr_t cond_start_kv_ptr = 0, cond_end_kv_ptr = 0;
    std::uintptr_t hist_in_kv_ptr = 0, hist_out_kv_ptr = 0;
    bool has_past = false;
    std::uint32_t detail_bits = 0;
    cudaStream_t stream = nullptr;
    bool operator==(const GraphKey&) const = default;
  };
  void run_condition_block(int index, const float* freqs, __nv_bfloat16* k, __nv_bfloat16* v,
                           cudaStream_t stream);
  void run_video_block(int index, const float* freqs, const float* freqs_past, const FlashKV& cond_start,
                       const FlashKV& cond_end, const FlashKV* past, FlashKV& next_kv, cudaStream_t stream);
  void post_attention(const FlashBlock& b, cudaStream_t stream);

  const FlashWeights& w_;
  int batch_ = 0, height_ = 0, width_ = 0, tokens_ = 0;
  tela::Arena arena_;

  __nv_bfloat16* x_ = nullptr;    // [tokens, dim]   residual 流
  __nv_bfloat16* n_ = nullptr;    // [tokens, dim]   norm 之后 / 临时
  __nv_bfloat16* q_ = nullptr;    // [tokens, dim]
  __nv_bfloat16* a_ = nullptr;    // [tokens, dim]   attention 输出 / out_proj / down 输出
  __nv_bfloat16* gu_ = nullptr;   // [tokens, 2*hidden_dim]
  __nv_bfloat16* ff_ = nullptr;   // [tokens, hidden_dim]
  __nv_bfloat16* keys_ = nullptr;   // [4, tokens, kv_groups*head_dim]  video 路径的 key 平面
  __nv_bfloat16* values_ = nullptr; // [4, tokens, kv_groups*head_dim]
  __nv_bfloat16* lr_tok_ = nullptr; // [batch * lr_h * lr_w, 3]
  __nv_bfloat16* f0_ = nullptr;     // lr_encoder 第 1 层输出 [batch*h1*w1, ch0]
  __nv_bfloat16* f1_ = nullptr;     // 第 2 层输出 [batch*h2*w2, ch1]
  __nv_bfloat16* f2_ = nullptr;     // 第 3 层输出 [batch*h3*w3, ch2]
  __nv_bfloat16* patches_ = nullptr;  // conv3x3 gather 的 patch 缓冲（按各层最大值分配）
  __nv_bfloat16* head_ = nullptr;     // [tokens, spatial_head_dim]   spatial_head 输出
  __nv_bfloat16* proj_ = nullptr;     // [tokens, residual_out]       residual_projection 输出（token-major）
  __nv_bfloat16* resh_ = nullptr;     // [batch, residual_out, hw]    转回 channel-major
  __nv_bfloat16* pix_ = nullptr;      // [batch, 3, h*16, w*16]       pixel_shuffle 后的残差
  __nv_bfloat16* lr_ = nullptr;       // [batch, 3, lr_h, lr_w]       decode() 里 pad 后的 lr（bf16）
  __nv_bfloat16* frame_ = nullptr;    // [batch, 3, h*16, w*16]       finish_frame 的输出帧（bf16，crop 前）
  __nv_bfloat16* kslice_ = nullptr;   // [batch, latent_channels, hw] 第 k 个 keyframe 的紧致拷贝

  bool graph_enabled_ = true;
  int last_graph_replays_ = 0;
  tela::model::GraphCache<GraphKey, std::monostate, 16, GraphShape, 8> graph_cache_;
};

}  // namespace relay
