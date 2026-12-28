#include "models/relayvsr/flash.h"

#include "core/check.h"
#include "core/perf.h"
#include "models/relayvsr/ops.h"
#include "models/relayvsr/window_attn.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace relay {
namespace {

constexpr std::size_t k_align = 256;

std::size_t align_up(std::size_t bytes) { return (bytes + k_align - 1) / k_align * k_align; }

std::size_t bf16_bytes(std::size_t count) { return count * sizeof(__nv_bfloat16); }

// conv3x3 stride 2 padding 1 的输出边长
int conv_out(int in) { return (in - 1) / 2 + 1; }

// Conv2d(3×3, s2, p1) → SiLU（输入/输出都是 token-major [n*h*w, c]）
int conv3x3_s2_silu(const __nv_bfloat16* in, __nv_bfloat16* patches, __nv_bfloat16* out,
                    const __nv_bfloat16* weight, const __nv_bfloat16* bias, int n, int c, int o, int h, int w,
                    cudaStream_t stream) {
  const int hw = relay::ops::conv3x3_s2_gather_bf16(in, patches, n, c, h, w, stream);
  relay::ops::patch_embed_gemm_bf16(patches, weight, bias, out, n * hw, c * 9, o, stream);
  relay::ops::silu_bf16(out, std::size_t(n) * hw * o, stream);
  return hw;
}

}  // namespace

FlashDecoder::FlashDecoder(const FlashWeights& weights, int batch, int height, int width)
    : w_(weights), batch_(batch), height_(height), width_(width) {
  if (batch <= 0 || height <= 0 || width <= 0) {
    throw std::invalid_argument("FlashDecoder: batch/height/width must be positive");
  }
  const FlashConfig& cfg = w_.cfg;
  if (static_cast<int>(w_.blocks.size()) != cfg.depth) {
    throw std::invalid_argument("FlashDecoder: weights.blocks.size() != cfg.depth");
  }

  tokens_ = batch * height * width;
  const std::size_t t = static_cast<std::size_t>(tokens_);
  const std::size_t dim = static_cast<std::size_t>(cfg.dim);
  const std::size_t kvdim = static_cast<std::size_t>(cfg.kv_groups) * static_cast<std::size_t>(cfg.head_dim);
  const std::size_t hidden = static_cast<std::size_t>(cfg.hidden_dim);

  // lr_encoder 的几何：lr = (height*latent_stride, width*latent_stride)，3 次 stride 2 后回到 (height, width)
  const int ls = cfg.latent_stride();
  const int lr_h = height_ * ls, lr_w = width_ * ls;
  const int h1 = conv_out(lr_h), w1 = conv_out(lr_w);
  const int h2 = conv_out(h1), w2 = conv_out(w1);
  const int h3 = conv_out(h2), w3 = conv_out(w2);
  if (h3 != height_ || w3 != width_) {
    throw std::invalid_argument("FlashDecoder: lr_encoder geometry does not land on (height, width)");
  }
  const int c0 = cfg.lr_encoder_channels[0], c1 = cfg.lr_encoder_channels[1], c2 = cfg.lr_encoder_channels[2];
  const std::size_t bt = static_cast<std::size_t>(batch);
  const std::size_t patch_max = std::max({bt * h1 * w1 * 3 * 9, bt * h2 * w2 * static_cast<std::size_t>(c0) * 9,
                                          bt * h3 * w3 * static_cast<std::size_t>(c1) * 9});

  // 所有缓冲排进一块 Arena（256 B 对齐）
  std::size_t off = 0;
  auto alloc = [&](std::size_t count) {
    const std::size_t at = align_up(off);
    off = at + bf16_bytes(count);
    return at;
  };
  const std::size_t ox = alloc(t * dim);
  const std::size_t on = alloc(t * dim);
  const std::size_t oq = alloc(t * dim);
  const std::size_t oa = alloc(t * dim);
  const std::size_t ogu = alloc(t * 2 * hidden);
  const std::size_t off_ = alloc(t * hidden);
  const std::size_t okeys = alloc(4 * t * kvdim);
  const std::size_t ovals = alloc(4 * t * kvdim);
  const std::size_t olrtok = alloc(bt * lr_h * lr_w * 3);
  const std::size_t of0 = alloc(bt * h1 * w1 * c0);
  const std::size_t of1 = alloc(bt * h2 * w2 * c1);
  const std::size_t of2 = alloc(bt * h3 * w3 * c2);
  const std::size_t opatch = alloc(patch_max);
  const std::size_t ohead = alloc(t * static_cast<std::size_t>(cfg.spatial_head_dim));
  const std::size_t oproj = alloc(t * static_cast<std::size_t>(cfg.residual_out));
  const std::size_t oresh = alloc(t * static_cast<std::size_t>(cfg.residual_out));
  const std::size_t opix = alloc(bt * 3 * static_cast<std::size_t>(height_ * cfg.pixel_shuffle) *
                                 static_cast<std::size_t>(width_ * cfg.pixel_shuffle));
  const std::size_t olr = alloc(bt * 3 * static_cast<std::size_t>(lr_h) * lr_w);
  const std::size_t oframe = alloc(bt * 3 * static_cast<std::size_t>(height_ * cfg.pixel_shuffle) *
                                   static_cast<std::size_t>(width_ * cfg.pixel_shuffle));
  const std::size_t okslice = alloc(bt * static_cast<std::size_t>(cfg.latent_channels) * t);
  arena_.resize(align_up(off));

  auto at = [&](std::size_t o) { return reinterpret_cast<__nv_bfloat16*>(arena_.at(o)); };
  x_ = at(ox);
  n_ = at(on);
  q_ = at(oq);
  a_ = at(oa);
  gu_ = at(ogu);
  ff_ = at(off_);
  keys_ = at(okeys);
  values_ = at(ovals);
  lr_tok_ = at(olrtok);
  f0_ = at(of0);
  f1_ = at(of1);
  f2_ = at(of2);
  patches_ = at(opatch);
  head_ = at(ohead);
  proj_ = at(oproj);
  resh_ = at(oresh);
  pix_ = at(opix);
  lr_ = at(olr);
  frame_ = at(oframe);
  kslice_ = at(okslice);
}

FlashDecoder::~FlashDecoder() = default;

FlashKVSet FlashDecoder::make_kv_set() const {
  const FlashConfig& cfg = w_.cfg;
  const int depth = cfg.depth;
  const std::size_t t = static_cast<std::size_t>(tokens_);
  const std::size_t kvdim = static_cast<std::size_t>(cfg.kv_groups) * static_cast<std::size_t>(cfg.head_dim);
  FlashKVSet set;
  set.layers.resize(static_cast<std::size_t>(depth));
  std::vector<std::size_t> ok(static_cast<std::size_t>(depth)), ov(static_cast<std::size_t>(depth));
  std::size_t off = 0;
  for (int i = 0; i < depth; ++i) {
    ok[static_cast<std::size_t>(i)] = align_up(off);
    off = ok[static_cast<std::size_t>(i)] + bf16_bytes(t * kvdim);
    ov[static_cast<std::size_t>(i)] = align_up(off);
    off = ov[static_cast<std::size_t>(i)] + bf16_bytes(t * kvdim);
  }
  set.arena.resize(align_up(off));
  for (int i = 0; i < depth; ++i) {
    set.layers[static_cast<std::size_t>(i)].k = reinterpret_cast<__nv_bfloat16*>(set.arena.at(ok[static_cast<std::size_t>(i)]));
    set.layers[static_cast<std::size_t>(i)].v = reinterpret_cast<__nv_bfloat16*>(set.arena.at(ov[static_cast<std::size_t>(i)]));
  }
  return set;
}

void FlashDecoder::encode_condition(const __nv_bfloat16* latent, cudaStream_t stream) {
  const FlashConfig& cfg = w_.cfg;
  // Conv1x1(latent_channels → dim) → flatten+transpose（token-major）→ RMSNorm(dim) → + condition_type_embedding
  relay::ops::conv1x1_tokens_bf16(latent, w_.cond_proj_weight, w_.cond_proj_bias, x_, n_, batch_,
                                  cfg.latent_channels, cfg.dim, height_, width_, stream);
  relay::ops::rms_norm_bf16(x_, w_.cond_norm, tokens_, cfg.dim, cfg.eps, stream);
  relay::ops::add_row_bias_bf16(x_, w_.cond_type_embedding, tokens_, cfg.dim, stream);
}

void FlashDecoder::encode_lr(const __nv_bfloat16* lr, cudaStream_t stream) {
  const FlashConfig& cfg = w_.cfg;
  const int ls = cfg.latent_stride();
  const int lr_h = height_ * ls, lr_w = width_ * ls;
  const int h1 = conv_out(lr_h), w1 = conv_out(lr_w);
  const int h2 = conv_out(h1), w2 = conv_out(w1);
  const int c0 = cfg.lr_encoder_channels[0], c1 = cfg.lr_encoder_channels[1], c2 = cfg.lr_encoder_channels[2];

  // NCHW → token-major，然后 3 层 Conv3x3 s2 + SiLU（token-major），最后 1×1 → RMSNorm → + video_type_embedding
  relay::ops::transpose_to_tokens_bf16(lr, lr_tok_, batch_, 3, lr_h * lr_w, stream);
  conv3x3_s2_silu(lr_tok_, patches_, f0_, w_.lr_conv0_weight, w_.lr_conv0_bias, batch_, 3, c0, lr_h, lr_w, stream);
  conv3x3_s2_silu(f0_, patches_, f1_, w_.lr_conv2_weight, w_.lr_conv2_bias, batch_, c0, c1, h1, w1, stream);
  conv3x3_s2_silu(f1_, patches_, f2_, w_.lr_conv4_weight, w_.lr_conv4_bias, batch_, c1, c2, h2, w2, stream);
  relay::ops::patch_embed_gemm_bf16(f2_, w_.lr_conv6_weight, w_.lr_conv6_bias, x_, tokens_, c2, cfg.dim, stream);
  relay::ops::rms_norm_bf16(x_, w_.lr_norm, tokens_, cfg.dim, cfg.eps, stream);
  relay::ops::add_row_bias_bf16(x_, w_.video_type_embedding, tokens_, cfg.dim, stream);
}

// attention 之后半段（condition / video 共用）：x += output(a); x += down(swiglu(gate_up(ffn_norm(x))))
void FlashDecoder::post_attention(const FlashBlock& b, cudaStream_t stream) {
  const FlashConfig& cfg = w_.cfg;
  const int dim = cfg.dim, hidden = cfg.hidden_dim;
  const std::size_t t = static_cast<std::size_t>(tokens_);

  relay::ops::patch_embed_gemm_bf16(a_, b.out_weight, b.out_bias, n_, tokens_, dim, dim, stream);
  relay::ops::add_bf16(x_, n_, t * dim, stream);

  CUDA_CHECK(cudaMemcpyAsync(n_, x_, t * dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  relay::ops::rms_norm_bf16(n_, b.ffn_norm, tokens_, dim, cfg.eps, stream);
  relay::ops::patch_embed_gemm_bf16(n_, b.gate_up_weight, nullptr, gu_, tokens_, dim, 2 * hidden, stream);
  relay::ops::swiglu_bf16(gu_, ff_, tokens_, hidden, stream);
  relay::ops::patch_embed_gemm_bf16(ff_, b.down_weight, nullptr, a_, tokens_, hidden, dim, stream);
  relay::ops::add_bf16(x_, a_, t * dim, stream);
}

void FlashDecoder::run_condition_block(int index, const float* freqs, __nv_bfloat16* k, __nv_bfloat16* v,
                                       cudaStream_t stream) {
  const FlashConfig& cfg = w_.cfg;
  const FlashBlock& b = w_.blocks[static_cast<std::size_t>(index)];
  const int dim = cfg.dim;
  const int hd = cfg.head_dim;
  const int nh = cfg.num_heads;
  const int kvh = cfg.kv_groups;
  const int kvdim = kvh * hd;
  const int hw = height_ * width_;
  const std::size_t t = static_cast<std::size_t>(tokens_);

  // xn = attention_norm(x)
  CUDA_CHECK(cudaMemcpyAsync(n_, x_, t * dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  relay::ops::rms_norm_bf16(n_, b.attn_norm, tokens_, dim, cfg.eps, stream);

  // q = RoPE(query(xn))
  relay::ops::patch_embed_gemm_bf16(n_, b.q_weight, b.q_bias, q_, tokens_, dim, dim, stream);
  relay::ops::apply_rope1(q_, freqs, batch_, hw, nh, hd, stream);

  // k = RoPE(key_norm(condition_key(xn)))
  relay::ops::patch_embed_gemm_bf16(n_, b.cond_k_weight, b.cond_k_bias, k, tokens_, dim, kvdim, stream);
  relay::ops::rms_norm_bf16(k, b.key_norm, tokens_ * kvh, hd, cfg.eps, stream);
  relay::ops::apply_rope1(k, freqs, batch_, hw, kvh, hd, stream);

  // v = value_norm(condition_value(xn))
  relay::ops::patch_embed_gemm_bf16(n_, b.cond_v_weight, b.cond_v_bias, v, tokens_, dim, kvdim, stream);
  relay::ops::rms_norm_bf16(v, b.value_norm, tokens_ * kvh, hd, cfg.eps, stream);

  // a = window_attention(q, k, v, condition_self_window_size, clamp=False)
  relay::window_attn::WindowAttnParams p;
  p.batch = batch_;
  p.tq = 1;
  p.tk = 1;
  p.h = height_;
  p.w = width_;
  p.num_heads = nh;
  p.kv_heads = kvh;
  p.head_dim = hd;
  p.temporal_window = 0;  // None → 全部平面（= tk = 1）
  p.clamp = false;
  p.scale = 0.f;
  p.window_count = 1;
  p.window_hw[0][0] = cfg.condition_self_window_size[0];
  p.window_hw[0][1] = cfg.condition_self_window_size[1];
  relay::window_attn::window_attention_tiled(q_, k, v, a_, p, stream);

  post_attention(b, stream);
}

void FlashDecoder::run_video_block(int index, const float* freqs, const float* freqs_past,
                                   const FlashKV& cond_start, const FlashKV& cond_end, const FlashKV* past,
                                   FlashKV& next_kv, cudaStream_t stream) {
  const FlashConfig& cfg = w_.cfg;
  const FlashBlock& b = w_.blocks[static_cast<std::size_t>(index)];
  const int dim = cfg.dim;
  const int hd = cfg.head_dim;
  const int nh = cfg.num_heads;
  const int kvh = cfg.kv_groups;
  const int kvdim = kvh * hd;
  const int hw = height_ * width_;
  const std::size_t t = static_cast<std::size_t>(tokens_);
  const std::size_t plane = t * static_cast<std::size_t>(kvdim);

  // xn = attention_norm(x)
  CUDA_CHECK(cudaMemcpyAsync(n_, x_, t * dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  relay::ops::rms_norm_bf16(n_, b.attn_norm, tokens_, dim, cfg.eps, stream);

  // q = RoPE(query(xn))
  relay::ops::patch_embed_gemm_bf16(n_, b.q_weight, b.q_bias, q_, tokens_, dim, dim, stream);
  relay::ops::apply_rope1(q_, freqs, batch_, hw, nh, hd, stream);

  // k = key_norm(key(xn))   ← 不旋转，写进 next_history
  relay::ops::patch_embed_gemm_bf16(n_, b.k_weight, b.k_bias, next_kv.k, tokens_, dim, kvdim, stream);
  relay::ops::rms_norm_bf16(next_kv.k, b.key_norm, tokens_ * kvh, hd, cfg.eps, stream);

  // v = value_norm(value(xn))   ← 写进 next_history
  relay::ops::patch_embed_gemm_bf16(n_, b.v_weight, b.v_bias, next_kv.v, tokens_, dim, kvdim, stream);
  relay::ops::rms_norm_bf16(next_kv.v, b.value_norm, tokens_ * kvh, hd, cfg.eps, stream);

  // keys/values 平面：[cond_start, cond_end, (past), cur]；cond 的 k 已经旋转过
  CUDA_CHECK(cudaMemcpyAsync(keys_ + 0 * plane, cond_start.k, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(values_ + 0 * plane, cond_start.v, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(keys_ + 1 * plane, cond_end.k, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(values_ + 1 * plane, cond_end.v, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));

  int nkeys = 3;
  int cur = 2;
  if (past != nullptr) {
    // history 存的是未旋转的 k，用时用 freqs_past（t=-1）现旋转
    CUDA_CHECK(cudaMemcpyAsync(keys_ + 2 * plane, past->k, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    relay::ops::apply_rope1(keys_ + 2 * plane, freqs_past, batch_, hw, kvh, hd, stream);
    CUDA_CHECK(cudaMemcpyAsync(values_ + 2 * plane, past->v, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    nkeys = 4;
    cur = 3;
  }
  CUDA_CHECK(cudaMemcpyAsync(keys_ + cur * plane, next_kv.k, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  relay::ops::apply_rope1(keys_ + cur * plane, freqs, batch_, hw, kvh, hd, stream);
  CUDA_CHECK(cudaMemcpyAsync(values_ + cur * plane, next_kv.v, plane * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));

  relay::window_attn::WindowAttnParams p;
  p.batch = batch_;
  p.tq = 1;
  p.tk = nkeys;
  p.h = height_;
  p.w = width_;
  p.num_heads = nh;
  p.kv_heads = kvh;
  p.head_dim = hd;
  p.temporal_window = 0;  // None → 全部平面
  p.clamp = false;
  p.scale = 0.f;
  p.window_count = nkeys;
  p.window_hw[0][0] = cfg.start_condition_window_size[0];
  p.window_hw[0][1] = cfg.start_condition_window_size[1];
  p.window_hw[1][0] = cfg.end_condition_window_size[0];
  p.window_hw[1][1] = cfg.end_condition_window_size[1];
  for (int j = 2; j < nkeys; ++j) {
    p.window_hw[j][0] = cfg.video_window_size[0];
    p.window_hw[j][1] = cfg.video_window_size[1];
  }
  relay::window_attn::window_attention_tiled(q_, keys_, values_, a_, p, stream);

  post_attention(b, stream);
}

void FlashDecoder::prepare_condition(const __nv_bfloat16* latent, const float* freqs, FlashKVSet& out,
                                     cudaStream_t stream, int block_limit) {
  const int total = static_cast<int>(w_.blocks.size());
  if (static_cast<int>(out.layers.size()) != total) {
    throw std::invalid_argument("FlashDecoder::prepare_condition: KV set layer count != depth");
  }
  encode_condition(latent, stream);
  const int limit = block_limit < 0 ? total : (block_limit < total ? block_limit : total);
  for (int i = 0; i < limit; ++i) {
    FlashKV& kv = out.layers[static_cast<std::size_t>(i)];
    run_condition_block(i, freqs, kv.k, kv.v, stream);
  }
}

void FlashDecoder::finish_frame(const __nv_bfloat16* x, const __nv_bfloat16* lr, float detail, __nv_bfloat16* out,
                                cudaStream_t stream) {
  const FlashConfig& cfg = w_.cfg;
  const int dim = cfg.dim;
  const int shd = cfg.spatial_head_dim;
  const int rout = cfg.residual_out;
  const int r = cfg.pixel_shuffle;
  const int h = height_, w = width_;
  const std::size_t t = static_cast<std::size_t>(tokens_);
  const int out_h = h * r, out_w = w * r;
  const int lr_h = h * cfg.latent_stride(), lr_w = w * cfg.latent_stride();
  if (lr_h * cfg.upscale_factor != out_h || lr_w * cfg.upscale_factor != out_w) {
    throw std::invalid_argument("FlashDecoder::finish_frame: pixel_shuffle output != bicubic(lr, upscale) size");
  }
  if (rout != 3 * r * r) {
    throw std::invalid_argument("FlashDecoder::finish_frame: residual_out != 3 * pixel_shuffle^2");
  }

  // spatial_head = Linear(dim → spatial_head_dim) + SiLU
  relay::ops::patch_embed_gemm_bf16(x, w_.spatial_head_weight, w_.spatial_head_bias, head_, tokens_, dim, shd, stream);
  relay::ops::silu_bf16(head_, t * static_cast<std::size_t>(shd), stream);
  // residual_projection = Linear(spatial_head_dim → residual_out)
  relay::ops::patch_embed_gemm_bf16(head_, w_.residual_weight, w_.residual_bias, proj_, tokens_, shd, rout, stream);
  // [b, hw, 768] → [b, 768, h, w] → pixel_shuffle(16) → [b, 3, h*16, w*16]
  relay::ops::transpose_from_tokens_bf16(proj_, resh_, batch_, rout, h * w, stream);
  relay::ops::pixel_shuffle(resh_, pix_, batch_, rout / (r * r), h, w, r, stream);
  if (detail != 1.f) {
    relay::ops::scale_bf16(pix_, std::size_t(batch_) * 3 * out_h * out_w, detail, stream);
  }
  // out = bicubic(lr, 2×) + residual
  relay::ops::bicubic_upsample(lr, out, batch_, 3, lr_h, lr_w, out_h, out_w, stream);
  relay::ops::add_bf16(out, pix_, std::size_t(batch_) * 3 * out_h * out_w, stream);
}

void FlashDecoder::decode_frame(const __nv_bfloat16* lr, const float* freqs, const float* freqs_past,
                                const FlashKVSet& cond_start, const FlashKVSet& cond_end, const FlashKVSet* history,
                                FlashKVSet& next_history, cudaStream_t stream) {
  const int depth = static_cast<int>(w_.blocks.size());
  if (static_cast<int>(cond_start.layers.size()) != depth || static_cast<int>(cond_end.layers.size()) != depth ||
      static_cast<int>(next_history.layers.size()) != depth) {
    throw std::invalid_argument("FlashDecoder::decode_frame: KV set layer count != depth");
  }
  if (history != nullptr && (static_cast<int>(history->layers.size()) != depth || history == &next_history)) {
    throw std::invalid_argument("FlashDecoder::decode_frame: bad history set");
  }
  encode_lr(lr, stream);
  for (int i = 0; i < depth; ++i) {
    run_video_block(i, freqs, freqs_past, cond_start.layers[static_cast<std::size_t>(i)],
                    cond_end.layers[static_cast<std::size_t>(i)],
                    history != nullptr ? &history->layers[static_cast<std::size_t>(i)] : nullptr,
                    next_history.layers[static_cast<std::size_t>(i)], stream);
  }
}


// ---------------------------------------------------------------------------
// 完整解码：窗口 / 帧循环 + 帧收集（model_vsr.py 的 RelayFlash.decode）
// ---------------------------------------------------------------------------
namespace {

constexpr int k_keyframe_interval = 15;

// relay_keyframes(frames) = list(range(0, frames - 1, 15)) + [frames - 1]
std::vector<int> relay_keyframes(int frames) {
  std::vector<int> kf;
  for (int i = 0; i < frames - 1; i += k_keyframe_interval) kf.push_back(i);
  kf.push_back(frames - 1);
  return kf;
}

// relay_latent_size(h, w, latent_stride): ceil(x / (2*stride)) * 2
int relay_latent_dim(int lq, int latent_stride) {
  const int stride = latent_stride * 2;
  return (lq + stride - 1) / stride * 2;
}

}  // namespace

void FlashDecoder::decode(const __nv_bfloat16* latent, int n_keyframes, const float* lq, int frames, int lq_height,
                          int lq_width, float detail, float* out, cudaStream_t stream) {
  if (!lq) throw std::invalid_argument("FlashDecoder::decode: null lq");
  if (!out) throw std::invalid_argument("FlashDecoder::decode: null out");
  const FlashConfig& cfg = w_.cfg;
  const int b = batch_;
  const int dec_h = height_ * cfg.pixel_shuffle, dec_w = width_ * cfg.pixel_shuffle;
  const int out_h = lq_height * cfg.upscale_factor, out_w = lq_width * cfg.upscale_factor;
  const std::size_t frame_elems = std::size_t(lq_height) * lq_width * 3;
  decode_stream(
      latent, n_keyframes,
      [&](int frame) { return lq + std::size_t(frame) * frame_elems; }, frames, lq_height, lq_width, detail,
      [&](int frame, const __nv_bfloat16* decoded) {
        relay::ops::write_frame_f32(decoded, out, b, dec_h, dec_w, out_h, out_w,
                                    std::size_t(frame) * out_h * out_w, std::size_t(frames) * out_h * out_w,
                                    std::size_t(3) * frames * out_h * out_w, stream);
      },
      stream);
}

void FlashDecoder::clear_graph_cache() noexcept { graph_cache_.clear(); }

int FlashDecoder::graph_entries() const noexcept { return static_cast<int>(graph_cache_.entries.size()); }

void FlashDecoder::decode_stream(const __nv_bfloat16* latent, int n_keyframes, const LqFrameFn& lq_frame, int frames,
                                 int lq_height, int lq_width, float detail, const FrameSink& sink,
                                 cudaStream_t stream) {
  if (!sink) throw std::invalid_argument("FlashDecoder::decode_stream: empty sink");
  last_graph_replays_ = 0;
  if (!lq_frame) throw std::invalid_argument("FlashDecoder::decode_stream: empty lq_frame");
  const FlashConfig& cfg = w_.cfg;
  const int b = batch_;
  const int h = height_, w = width_;
  const int stride = cfg.latent_stride();
  const int up = cfg.upscale_factor;
  const int pad_h = h * stride, pad_w = w * stride;
  const int dec_h = h * cfg.pixel_shuffle, dec_w = w * cfg.pixel_shuffle;
  const int out_h = lq_height * up, out_w = lq_width * up;
  if (frames <= 0 || lq_height <= 0 || lq_width <= 0) {
    throw std::invalid_argument("FlashDecoder::decode_stream: frames/lq_height/lq_width must be positive");
  }
  if (lq_height > pad_h || lq_width > pad_w) {
    throw std::invalid_argument(
        "FlashDecoder::decode_stream: lq larger than (height*latent_stride, width*latent_stride)");
  }
  const std::vector<int> kf = relay_keyframes(frames);
  if (n_keyframes != static_cast<int>(kf.size())) {
    throw std::invalid_argument("FlashDecoder::decode_stream: n_keyframes != len(relay_keyframes(frames))");
  }
  if (relay_latent_dim(lq_height, stride) != h || relay_latent_dim(lq_width, stride) != w) {
    throw std::invalid_argument("FlashDecoder::decode_stream: latent (height, width) != relay_latent_size(lq)");
  }
  if (dec_h < out_h || dec_w < out_w) {
    throw std::invalid_argument("FlashDecoder::decode_stream: decoded frame smaller than output crop");
  }
  tela::perf::state().record_fusion("swiglu", true);

  const int s = h * w;
  const int hd = cfg.head_dim;

  tela::Arena tmp;
  std::size_t off = 0;
  auto alloc_bytes = [&](std::size_t bytes) {
    const std::size_t at = (off + k_align - 1) / k_align * k_align;
    off = at + bytes;
    return at;
  };
  const std::size_t oids0 = alloc_bytes(std::size_t(s) * 3 * sizeof(float));
  const std::size_t oids1 = alloc_bytes(std::size_t(s) * 3 * sizeof(float));
  const std::size_t ofreq = alloc_bytes(std::size_t(s) * (hd / 2) * 4 * sizeof(float));
  const std::size_t ofreqp = alloc_bytes(std::size_t(s) * (hd / 2) * 4 * sizeof(float));
  tmp.resize((off + k_align - 1) / k_align * k_align);
  float* ids0 = reinterpret_cast<float*>(tmp.at(oids0));
  float* ids1 = reinterpret_cast<float*>(tmp.at(oids1));
  float* freqs = reinterpret_cast<float*>(tmp.at(ofreq));
  float* freqs_past = reinterpret_cast<float*>(tmp.at(ofreqp));

  std::vector<float> hids(static_cast<std::size_t>(s) * 3);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const std::size_t i = std::size_t(y) * w + x;
      hids[i * 3 + 1] = static_cast<float>(y);
      hids[i * 3 + 2] = static_cast<float>(x);
    }
  }
  std::vector<float> hids_past = hids;
  for (int i = 0; i < s; ++i) hids_past[std::size_t(i) * 3] = -1.f;
  CUDA_CHECK(cudaMemcpyAsync(ids0, hids.data(), hids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ids1, hids_past.data(), hids_past.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  relay::ops::rope_freqs(ids0, freqs, s, hd, cfg.rope_axes(), cfg.rope_theta, stream);
  relay::ops::rope_freqs(ids1, freqs_past, s, hd, cfg.rope_axes(), cfg.rope_theta, stream);

  FlashKVSet cond_a = make_kv_set();
  FlashKVSet cond_b = make_kv_set();
  FlashKVSet hist_a = make_kv_set();
  FlashKVSet hist_b = make_kv_set();

  auto slice_prepare = [&](int k, FlashKVSet& dst) {
    relay::ops::slice_keyframe_bf16(latent, kslice_, b, cfg.latent_channels, n_keyframes, k, s, stream);
    prepare_condition(kslice_, freqs, dst, stream);
  };

  slice_prepare(0, cond_a);

  const std::size_t nk = kf.size();
  const std::size_t nwin = nk > 1 ? nk - 1 : 1;
  for (std::size_t wi = 0; wi < nwin; ++wi) {
    const int first = kf[wi];
    const int last = nk > 1 ? kf[wi + 1] : kf[0];
    const int end_idx = static_cast<int>(wi + 1 < nk ? wi + 1 : nk - 1);
    slice_prepare(end_idx, cond_b);

    const FlashKVSet* hist = nullptr;
    bool toggle = false;
    for (int frame = first; frame <= last; ++frame) {
      const float* lq_ptr = lq_frame(frame);
      if (!lq_ptr) throw std::invalid_argument("FlashDecoder::decode_stream: lq_frame returned null");
      relay::ops::lr_prepare_bf16(lq_ptr, lr_, b, lq_height, lq_width, pad_h, pad_w, stream);

      FlashKVSet& nh = toggle ? hist_a : hist_b;
      const bool emit = (wi == 0 || frame > first);
      auto exec_frame = [&] {
        decode_frame(lr_, freqs, freqs_past, cond_a, cond_b, hist, nh, stream);
        if (emit) finish_frame(residual(), lr_, detail, frame_, stream);
      };
      if (graph_enabled_ && stream != nullptr) {
        const GraphShape shape{b, h, w, lq_height, lq_width, hist != nullptr, emit};
        if (!graph_cache_.is_warmed(shape)) {
          exec_frame();
          graph_cache_.mark_warmed(shape);
        } else {
          std::uint32_t detail_bits = 0;
          std::memcpy(&detail_bits, &detail, sizeof(detail_bits));
          const GraphKey gkey{shape,
                              reinterpret_cast<std::uintptr_t>(lr_),
                              reinterpret_cast<std::uintptr_t>(freqs),
                              reinterpret_cast<std::uintptr_t>(freqs_past),
                              reinterpret_cast<std::uintptr_t>(cond_a.layers[0].k),
                              reinterpret_cast<std::uintptr_t>(cond_b.layers[0].k),
                              reinterpret_cast<std::uintptr_t>(hist != nullptr ? hist->layers[0].k : nullptr),
                              reinterpret_cast<std::uintptr_t>(nh.layers[0].k),
                              hist != nullptr,
                              detail_bits,
                              stream};
          const tela::model::GraphCaptureResult cap =
              tela::model::capture_or_replay(graph_cache_, gkey, stream, exec_frame, true);
          if (cap.status == tela::model::GraphReplay::fallback) {
            tela::perf::state().note("cuda_graph_error", cap.error ? cap.error : "capture_failed");
            exec_frame();
          } else if (cap.status == tela::model::GraphReplay::hit) {
            ++last_graph_replays_;
          }
        }
      } else {
        exec_frame();
      }
      if (emit) sink(frame, frame_);
      hist = &nh;
      toggle = !toggle;
    }
    std::swap(cond_a, cond_b);
  }
}

}  // namespace relay
