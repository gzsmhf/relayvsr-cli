#include "models/relayvsr/dit.h"

#include "core/check.h"
#include "core/perf.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/relayvsr/cache.h"
#include "models/relayvsr/ops.h"
#include "models/relayvsr/window_attn.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace relay {
namespace {

constexpr std::size_t k_align = 256;

std::size_t align_up(std::size_t bytes) { return (bytes + k_align - 1) / k_align * k_align; }

std::size_t bf16_bytes(std::size_t count) { return count * sizeof(__nv_bfloat16); }

// int8 convrot 线性：tela 的 int8 路径（量化激活 + int8 GEMM）。
// T1.2 已确认 tela 的旋转等价于 comfy 的 256 点 Hadamard（convrot_groupsize=256）。
void int8_linear(const tela::linear::Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int rows, void* scratch,
                 cudaStream_t stream) {
  const tela::linear::Coded coded =
      tela::linear::int8::quantize(tela::linear::Input::plain, x, rows, w.cols, scratch, stream);
  tela::linear::int8::multiply(coded, w, y, stream);
}

}  // namespace

DitBlockRunner::DitBlockRunner(const DitWeights& weights, int batch, int frames, int height, int width)
    : w_(weights), batch_(batch), frames_(frames), height_(height), width_(width) {
  if (batch <= 0 || frames <= 0 || height <= 0 || width <= 0) {
    throw std::invalid_argument("DitBlock: batch/frames/height/width must be positive");
  }
  const DitConfig& cfg = w_.cfg;
  if (w_.blocks.empty()) throw std::invalid_argument("DitBlock: no blocks");
  tokens_ = frames * height * width;
  const std::size_t t = static_cast<std::size_t>(tokens_);
  const std::size_t dim = static_cast<std::size_t>(cfg.dim());
  const std::size_t ff = static_cast<std::size_t>(cfg.ffn_dim);
  const std::size_t text_len = static_cast<std::size_t>(cfg.text_len);

  std::size_t off = 0;
  auto alloc = [&](std::size_t count) {
    const std::size_t at = align_up(off);
    off = at + bf16_bytes(count);
    return at;
  };
  const std::size_t oxn = alloc(t * dim);
  const std::size_t oq = alloc(t * dim);
  const std::size_t ok = alloc(t * dim);
  const std::size_t ov = alloc(t * dim);
  const std::size_t oattn = alloc(t * dim);
  const std::size_t osa_o = alloc(t * dim);
  const std::size_t on3 = alloc(t * dim);
  const std::size_t oca_q = alloc(t * dim);
  const std::size_t oca_out = alloc(t * dim);
  const std::size_t oca_o = alloc(t * dim);
  const std::size_t oxn2 = alloc(t * dim);
  const std::size_t off_up = alloc(t * ff);
  const std::size_t off_out = alloc(t * dim);
  const std::size_t oca_k = alloc(text_len * dim);
  const std::size_t oca_v = alloc(text_len * dim);
  const std::size_t oemod_bf16 = alloc(6 * dim);
  const std::size_t oemod = align_up(off);
  off = oemod + 6 * dim * sizeof(float);
  const std::size_t oscratch = align_up(off);

  const std::size_t bytes_rows_dim = tela::linear::int8::coded_bytes(tela::linear::Input::plain, tokens_,
                                                                      static_cast<int>(dim));
  const std::size_t bytes_rows_ff =
      tela::linear::int8::coded_bytes(tela::linear::Input::plain, tokens_, static_cast<int>(ff));
  const std::size_t bytes_text_dim =
      tela::linear::int8::coded_bytes(tela::linear::Input::plain, static_cast<int>(text_len), static_cast<int>(dim));
  scratch_bytes_ = std::max({bytes_rows_dim, bytes_rows_ff, bytes_text_dim});
  off = oscratch + scratch_bytes_;

  arena_.resize(align_up(off));
  auto at = [&](std::size_t o) { return reinterpret_cast<__nv_bfloat16*>(arena_.at(o)); };
  xn_ = at(oxn);
  q_ = at(oq);
  k_ = at(ok);
  v_ = at(ov);
  attn_out_ = at(oattn);
  sa_o_ = at(osa_o);
  n3_ = at(on3);
  ca_q_ = at(oca_q);
  ca_out_ = at(oca_out);
  ca_o_ = at(oca_o);
  xn2_ = at(oxn2);
  ff_up_ = at(off_up);
  ff_out_ = at(off_out);
  ca_k_ = at(oca_k);
  ca_v_ = at(oca_v);
  emod_bf16_ = at(oemod_bf16);
  emod_ = reinterpret_cast<float*>(arena_.at(oemod));
  scratch_ = arena_.at(oscratch);
}

DitBlockRunner::~DitBlockRunner() = default;

void DitBlockRunner::forward(int block_index, __nv_bfloat16* x, const __nv_bfloat16* e0, const float* freqs,
                             const __nv_bfloat16* context, cudaStream_t stream, DitKvCache* cache, int start,
                             bool store) {
  forward_chunk(block_index, frames_, x, e0, freqs, context, stream, cache, start, store);
}

void DitBlockRunner::forward_chunk(int block_index, int frames, __nv_bfloat16* x, const __nv_bfloat16* e0,
                                   const float* freqs, const __nv_bfloat16* context, cudaStream_t stream,
                                   DitKvCache* cache, int start, bool store) {
  const DitConfig& cfg = w_.cfg;
  if (block_index < 0 || block_index >= static_cast<int>(w_.blocks.size())) {
    throw std::invalid_argument("DitBlockRunner::forward: block_index out of range");
  }
  const DitBlock& b = w_.blocks[static_cast<std::size_t>(block_index)];
  const int dim = cfg.dim();
  const int nh = cfg.num_attention_heads;
  const int hd = cfg.attention_head_dim;
  const int ff = cfg.ffn_dim;
  const float eps = cfg.eps;
  const int cache_capacity = cfg.temporal_context_frames - 1;
  if (start < 0) throw std::invalid_argument("DitBlockRunner::forward: start must be >= 0");
  if (cache == nullptr) {
    if (start != 0 || store) {
      throw std::invalid_argument("DitBlockRunner::forward: start/store require a DitKvCache");
    }
  } else {
    if (cache->batch() != batch_ || cache->height() != height_ || cache->width() != width_ ||
        cache->num_heads() != nh || cache->head_dim() != hd || cache->capacity() != cache_capacity) {
      throw std::invalid_argument("DitBlockRunner::forward: cache geometry does not match the runner");
    }
  }
  const int past = cache != nullptr ? std::min(start, cache_capacity) : 0;
  if (frames <= 0 || frames > frames_) {
    throw std::invalid_argument("DitBlockRunner::forward_chunk: frames out of range (1..capacity)");
  }
  const int tokens = frames * height_ * width_;
  const std::size_t t = static_cast<std::size_t>(tokens);
  const std::size_t text_len = static_cast<std::size_t>(cfg.text_len);
  const bool eager_modulate = std::size_t(batch_) * t * static_cast<std::size_t>(dim) < 16u * 1024u * 1024u;

  // 有 past 时 K/V 要拼成 [past + frames, h, w, nh, hd]；首次使用一次分配到位（之后不再 resize）。
  const std::size_t frame_tokens = std::size_t(height_) * static_cast<std::size_t>(width_);
  const std::size_t frame_elems = frame_tokens * static_cast<std::size_t>(dim);
  if (past > 0 && k_join_ == nullptr) {
    const std::size_t join_elems = std::size_t(cache_capacity + frames_) * frame_elems;
    join_arena_.resize(align_up(2 * bf16_bytes(join_elems)));
    k_join_ = reinterpret_cast<__nv_bfloat16*>(join_arena_.at(0));
    v_join_ = reinterpret_cast<__nv_bfloat16*>(join_arena_.at(align_up(bf16_bytes(join_elems))));
  }

  for (int bi = 0; bi < batch_; ++bi) {
    __nv_bfloat16* xb = x + std::size_t(bi) * t * dim;
    const __nv_bfloat16* e0b = e0 + std::size_t(bi) * 6 * dim;
    const __nv_bfloat16* ctxb = context + std::size_t(bi) * text_len * dim;

    // e_k = e0[k] + modulation[k]（BF16），另转一份 float 给 modulate / gate 用
    for (int k = 0; k < 6; ++k) {
      CUDA_CHECK(cudaMemcpyAsync(emod_bf16_ + std::size_t(k) * dim, e0b + std::size_t(k) * dim, dim * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
      ops::add_bf16(emod_bf16_ + std::size_t(k) * dim, b.modulation + std::size_t(k) * dim, dim, stream);
      tela::norm::bf16_to_f32(emod_bf16_ + std::size_t(k) * dim, emod_ + std::size_t(k) * dim, dim, stream);
    }

    // xn = modulate(x, norm1, e0, e1)（LayerNorm 无 affine）
    if (eager_modulate) {
      ops::modulate_bf16_eager(xb, eps, emod_bf16_ + 0 * dim, emod_bf16_ + 1 * dim, tokens, dim, xn_, stream);
    } else {
      tela::norm::layer_ada_broadcast(xb, nullptr, eps, emod_ + 0 * dim, emod_ + 1 * dim, tokens, dim, xn_, stream);
    }

    // self attention: q/k 带 across-head RMSNorm + RoPE；v 无
    int8_linear(b.self_q, xn_, q_, tokens, scratch_, stream);
    tela::norm::rms_norm(q_, b.self_norm_q, tokens, dim, eps, q_, stream);
    ops::apply_rope1(q_, freqs, 1, tokens, nh, hd, stream);

    int8_linear(b.self_k, xn_, k_, tokens, scratch_, stream);
    tela::norm::rms_norm(k_, b.self_norm_k, tokens, dim, eps, k_, stream);
    ops::apply_rope1(k_, freqs, 1, tokens, nh, hd, stream);

    int8_linear(b.self_v, xn_, v_, tokens, scratch_, stream);

    // cache 的前 past 帧反量化后拼到当前 K/V 前（`model_vsr.py:80-82`）。
    const __nv_bfloat16* k_attn = k_;
    const __nv_bfloat16* v_attn = v_;
    int tk = frames;
    if (past > 0) {
      cache->dequantize_past(bi, past, k_join_, v_join_, stream);
      const std::size_t past_elems = std::size_t(past) * frame_elems;
      const std::size_t cur_bytes = t * static_cast<std::size_t>(dim) * sizeof(__nv_bfloat16);
      CUDA_CHECK(cudaMemcpyAsync(k_join_ + past_elems, k_, cur_bytes, cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(v_join_ + past_elems, v_, cur_bytes, cudaMemcpyDeviceToDevice, stream));
      k_attn = k_join_;
      v_attn = v_join_;
      tk = past + frames;
    }

    window_attn::WindowAttnParams wp;
    wp.batch = 1;
    wp.tq = frames;
    wp.tk = tk;
    wp.h = height_;
    wp.w = width_;
    wp.num_heads = nh;
    wp.kv_heads = nh;
    wp.head_dim = hd;
    wp.temporal_window = cfg.temporal_context_frames;
    wp.clamp = true;
    wp.scale = 0.f;
    wp.window_count = 1;
    wp.window_hw[0][0] = cfg.spatial_window_size[0];
    wp.window_hw[0][1] = cfg.spatial_window_size[1];
    window_attn::window_attention_tiled(q_, k_attn, v_attn, attn_out_, wp, stream);

    // 写回 cache（在注意力之后，与 upstream 顺序一致）。
    if (store) cache->store(bi, frames, past, k_, v_, stream);

    int8_linear(b.self_o, attn_out_, sa_o_, tokens, scratch_, stream);
    // x += sa_o * e2
    tela::norm::gate_broadcast(xb, sa_o_, emod_ + 2 * dim, tokens, dim, stream);

    // x += cross_attn(norm3(x), context)
    if (cfg.cross_attn_norm) {
      tela::norm::layer_norm(xb, b.norm3_weight, b.norm3_bias, tokens, dim, eps, n3_, stream);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(n3_, xb, t * dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    int8_linear(b.cross_q, n3_, ca_q_, tokens, scratch_, stream);
    tela::norm::rms_norm(ca_q_, b.cross_norm_q, tokens, dim, eps, ca_q_, stream);

    int8_linear(b.cross_k, ctxb, ca_k_, static_cast<int>(text_len), scratch_, stream);
    tela::norm::rms_norm(ca_k_, b.cross_norm_k, static_cast<int>(text_len), dim, eps, ca_k_, stream);

    int8_linear(b.cross_v, ctxb, ca_v_, static_cast<int>(text_len), scratch_, stream);

    {
      // 全注意力 over context：tela 的 dense flash attention（mask=full）
      tela::flash::Args fa;
      fa.q = ca_q_;
      fa.k = ca_k_;
      fa.v = ca_v_;
      fa.row_stride = dim;
      fa.head_stride = hd;
      fa.rows = tokens;
      fa.q_heads = nh;
      fa.kv_heads = nh;
      fa.head_dim = hd;
      fa.kv_rows = static_cast<int>(text_len);
      fa.kv_row_stride = dim;
      fa.kv_head_stride = hd;
      fa.mask = tela::flash::Mask::full;
      fa.dtype = tela::flash::Dtype::bf16;
      fa.out = ca_out_;
      tela::flash::attend(fa, stream);
    }

    int8_linear(b.cross_o, ca_out_, ca_o_, tokens, scratch_, stream);
    tela::norm::add_inplace(xb, ca_o_, t * dim, stream);

    // ffn: xn2 = modulate(x, norm2, e3, e4); up → gelu_tanh → down; x += out * e5
    if (eager_modulate) {
      ops::modulate_bf16_eager(xb, eps, emod_bf16_ + 3 * dim, emod_bf16_ + 4 * dim, tokens, dim, xn2_, stream);
    } else {
      tela::norm::layer_ada_broadcast(xb, nullptr, eps, emod_ + 3 * dim, emod_ + 4 * dim, tokens, dim, xn2_, stream);
    }
    int8_linear(b.ffn_up, xn2_, ff_up_, tokens, scratch_, stream);
    tela::norm::gelu_tanh(ff_up_, t * static_cast<std::size_t>(ff), stream);
    int8_linear(b.ffn_down, ff_up_, ff_out_, tokens, scratch_, stream);
    tela::norm::gate_broadcast(xb, ff_out_, emod_ + 5 * dim, tokens, dim, stream);
  }
}


std::vector<DitChunk> plan_dit_chunks(int frames, int tokens_per_frame, int chunk_tokens, int cache_keyframes) {
  if (frames <= 0 || tokens_per_frame <= 0 || chunk_tokens <= 0 || cache_keyframes < 0) {
    throw std::invalid_argument("plan_dit_chunks: frames/tokens_per_frame/chunk_tokens must be > 0, "
                                "cache_keyframes must be >= 0");
  }
  int chunk = std::max(1, chunk_tokens / tokens_per_frame);
  if (frames <= chunk + cache_keyframes) chunk = frames;
  std::vector<DitChunk> out;
  for (int start = 0; start < frames; start += chunk) {
    const int len = std::min(chunk, frames - start);
    out.push_back(DitChunk{start, len, start + len < frames});
  }
  return out;
}

DitChunkedBlocks::DitChunkedBlocks(const DitWeights& weights, int batch, int frames, int height, int width,
                                   int chunk_tokens, int cache_keyframes)
    : w_(weights), batch_(batch), frames_(frames), height_(height), width_(width) {
  if (batch <= 0 || frames <= 0 || height <= 0 || width <= 0) {
    throw std::invalid_argument("DitChunkedBlocks: batch/frames/height/width must be positive");
  }
  if (w_.blocks.empty()) throw std::invalid_argument("DitChunkedBlocks: no blocks");
  tokens_per_frame_ = height_ * width_;
  chunks_ = plan_dit_chunks(frames_, tokens_per_frame_, chunk_tokens, cache_keyframes);
  int max_frames = 0;
  for (const DitChunk& c : chunks_) max_frames = std::max(max_frames, c.frames);
  runner_ = std::make_unique<DitBlockRunner>(w_, batch_, max_frames, height_, width_);
  if (chunks_.size() > 1) {
    const DitConfig& cfg = w_.cfg;
    const int capacity = cfg.temporal_context_frames - 1;
    if (capacity <= 0) {
      throw std::invalid_argument("DitChunkedBlocks: temporal_context_frames must be >= 2 when cache is used");
    }
    caches_.reserve(w_.blocks.size());
    for (std::size_t i = 0; i < w_.blocks.size(); ++i) {
      caches_.push_back(std::make_unique<DitKvCache>(batch_, height_, width_, cfg.num_attention_heads,
                                                     cfg.attention_head_dim, capacity));
    }
  }
}

DitChunkedBlocks::~DitChunkedBlocks() = default;

void DitChunkedBlocks::run_chunk(int chunk_index, __nv_bfloat16* hidden, const __nv_bfloat16* e0,
                                 const float* freqs, const __nv_bfloat16* context, cudaStream_t stream) {
  if (chunk_index < 0 || chunk_index >= static_cast<int>(chunks_.size())) {
    throw std::invalid_argument("DitChunkedBlocks::run_chunk: chunk_index out of range");
  }
  const DitChunk& chunk = chunks_[static_cast<std::size_t>(chunk_index)];
  for (std::size_t i = 0; i < w_.blocks.size(); ++i) {
    DitKvCache* cache = caches_.empty() ? nullptr : caches_[i].get();
    runner_->forward_chunk(static_cast<int>(i), chunk.frames, hidden, e0, freqs, context, stream, cache,
                           chunk.start, chunk.store);
  }
}

DitModelRunner::DitModelRunner(const DitWeights& weights, int batch, int total_frames, int latent_height,
                               int latent_width, int chunk_tokens, int cache_keyframes)
    : w_(weights), batch_(batch), total_frames_(total_frames), latent_h_(latent_height), latent_w_(latent_width) {
  if (batch <= 0 || total_frames <= 0 || latent_h_ <= 0 || latent_w_ <= 0) {
    throw std::invalid_argument("DitModelRunner: batch/frames/latent dims must be positive");
  }
  const DitConfig& cfg = w_.cfg;
  if (cfg.patch_size[0] != 1 || cfg.patch_size[1] != 2 || cfg.patch_size[2] != 2) {
    throw std::invalid_argument("DitModelRunner: only patch_size [1,2,2] is supported");
  }
  if (latent_h_ % 2 != 0 || latent_w_ % 2 != 0) {
    throw std::invalid_argument("DitModelRunner: latent height/width must be even (patch h/w = 2)");
  }
  dim_ = cfg.dim();
  tok_h_ = latent_h_ / 2;
  tok_w_ = latent_w_ / 2;
  tokens_per_frame_ = tok_h_ * tok_w_;
  latent_stride_ = cfg.latent_stride();
  lq_h_pad_ = latent_h_ * latent_stride_;
  lq_w_pad_ = latent_w_ * latent_stride_;
  patch_area_ = cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2];
  patch_in_ = cfg.in_channels * patch_area_;
  blocks_ = std::make_unique<DitChunkedBlocks>(w_, batch_, total_frames_, tok_h_, tok_w_, chunk_tokens, cache_keyframes);

  int max_chunk_frames = 0;
  for (const DitChunk& c : blocks_->chunks()) max_chunk_frames = std::max(max_chunk_frames, c.frames);
  const std::size_t max_batch_rows = std::size_t(batch_) * max_chunk_frames * tokens_per_frame_;
  const std::size_t max_chunk_rows = std::size_t(max_chunk_frames) * tokens_per_frame_;
  patch_tile_rows_ = std::min<std::size_t>(max_batch_rows, 2048);
  head_tile_rows_ = std::min<std::size_t>(max_chunk_rows, 2048);
  const std::size_t total_tokens = std::size_t(total_frames_) * tokens_per_frame_;
  const std::size_t x_slice_count = std::size_t(batch_) * cfg.in_channels * max_chunk_frames * latent_h_ * latent_w_;
  const std::size_t lq_in_count = std::size_t(3) * lq_h_pad_ * lq_w_pad_;
  const std::size_t latent_cells = std::size_t(latent_h_) * latent_w_;

  std::size_t off = 0;
  auto A = [&](std::size_t count, std::size_t elem) {
    const std::size_t at = align_up(off);
    off = at + count * elem;
    return at;
  };
  const std::size_t opatch_w = A(std::size_t(dim_) * patch_in_, sizeof(float));
  const std::size_t opatch_b = A(static_cast<std::size_t>(dim_), sizeof(float));
  const std::size_t otime_sin = A(std::size_t(batch_) * cfg.freq_dim, sizeof(float));
  const std::size_t otime_in = A(std::size_t(batch_) * cfg.freq_dim, sizeof(__nv_bfloat16));
  const std::size_t otime_mid = A(std::size_t(batch_) * dim_, sizeof(__nv_bfloat16));
  const std::size_t otime_e = A(std::size_t(batch_) * dim_, sizeof(__nv_bfloat16));
  const std::size_t otime_pin = A(std::size_t(batch_) * dim_, sizeof(__nv_bfloat16));
  const std::size_t oe0 = A(std::size_t(batch_) * 6 * dim_, sizeof(__nv_bfloat16));
  const std::size_t octx_tmp = A(std::size_t(batch_) * cfg.text_len * dim_, sizeof(__nv_bfloat16));
  const std::size_t octx_out = A(std::size_t(batch_) * cfg.text_len * dim_, sizeof(__nv_bfloat16));
  const std::size_t orope_ids = A(total_tokens * 3, sizeof(float));
  const std::size_t ofreqs = A(total_tokens * (cfg.attention_head_dim / 2) * 4, sizeof(float));
  const std::size_t ohidden = A(max_batch_rows * dim_, sizeof(__nv_bfloat16));
  const std::size_t ox_slice = A(x_slice_count, sizeof(__nv_bfloat16));
  const std::size_t ox_f32 = A(x_slice_count, sizeof(float));
  const std::size_t opatches = A(max_batch_rows * patch_in_, sizeof(float));
  const std::size_t opatch_y = A(patch_tile_rows_ * dim_, sizeof(float));
  const std::size_t olq_in = A(lq_in_count, sizeof(__nv_bfloat16));
  const std::size_t olq_unshuf = A(lq_in_count, sizeof(__nv_bfloat16));
  const std::size_t olq_ws = A(latent_cells * 192, sizeof(__nv_bfloat16));
  const std::size_t olq_y1 = A(latent_cells * 768, sizeof(__nv_bfloat16));
  const std::size_t olq_patches = A(std::size_t(tokens_per_frame_) * 768 * 9, sizeof(__nv_bfloat16));
  const std::size_t olq_y2 = A(std::size_t(tokens_per_frame_) * dim_, sizeof(__nv_bfloat16));
  const std::size_t olq_out = A(std::size_t(tokens_per_frame_) * dim_, sizeof(__nv_bfloat16));
  const std::size_t oh_shift_bf = A(std::size_t(batch_) * dim_, sizeof(__nv_bfloat16));
  const std::size_t oh_scale_bf = A(std::size_t(batch_) * dim_, sizeof(__nv_bfloat16));
  const std::size_t oh_shift_f32 = A(std::size_t(batch_) * dim_, sizeof(float));
  const std::size_t oh_scale_f32 = A(std::size_t(batch_) * dim_, sizeof(float));
  const std::size_t oh_mod = A(head_tile_rows_ * dim_, sizeof(__nv_bfloat16));
  const std::size_t oh_out = A(max_batch_rows * cfg.head_out_dim(), sizeof(__nv_bfloat16));
  const std::size_t ochunk_out =
      A(std::size_t(batch_) * cfg.out_channels * max_chunk_frames * latent_h_ * latent_w_, sizeof(__nv_bfloat16));
  arena_.resize(align_up(off));

  auto B = [&](std::size_t o) { return reinterpret_cast<__nv_bfloat16*>(arena_.at(o)); };
  auto F = [&](std::size_t o) { return reinterpret_cast<float*>(arena_.at(o)); };
  patch_w_f32_ = F(opatch_w);
  patch_b_f32_ = F(opatch_b);
  time_sin_ = F(otime_sin);
  time_in_ = B(otime_in);
  time_mid_ = B(otime_mid);
  time_e_ = B(otime_e);
  time_proj_in_ = B(otime_pin);
  e0_ = B(oe0);
  ctx_tmp_ = B(octx_tmp);
  ctx_out_ = B(octx_out);
  rope_ids_ = F(orope_ids);
  freqs_ = F(ofreqs);
  hidden_ = B(ohidden);
  x_slice_ = B(ox_slice);
  x_f32_ = F(ox_f32);
  patches_f32_ = F(opatches);
  patch_y_f32_ = F(opatch_y);
  lq_in_ = B(olq_in);
  lq_unshuf_ = B(olq_unshuf);
  lq_ws_ = B(olq_ws);
  lq_y1_ = B(olq_y1);
  lq_patches_ = B(olq_patches);
  lq_y2_ = B(olq_y2);
  lq_out_ = B(olq_out);
  head_shift_bf_ = B(oh_shift_bf);
  head_scale_bf_ = B(oh_scale_bf);
  head_shift_f32_ = F(oh_shift_f32);
  head_scale_f32_ = F(oh_scale_f32);
  head_mod_ = B(oh_mod);
  head_out_ = B(oh_out);
  chunk_out_ = B(ochunk_out);
}

DitModelRunner::~DitModelRunner() = default;

void DitModelRunner::forward(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* lq_pixels, int lq_h,
                             int lq_w, const float* timestep, const __nv_bfloat16* context, cudaStream_t stream) {
  if (!out || !x || !lq_pixels || !timestep || !context || lq_h <= 0 || lq_w <= 0) {
    throw std::invalid_argument("DitModelRunner::forward: null pointer or non-positive lq dims");
  }
  last_graph_replays_ = 0;
  tela::perf::state().record_fusion("modulate", true);
  tela::perf::state().record_fusion("lq_norm_silu", false, tela::perf::OffReason{"bf16_unfused", false});
  const bool single_chunk = blocks_->chunks().size() == 1;
  if (graph_enabled_ && single_chunk && stream != nullptr) {
    const GraphShape shape{batch_, total_frames_, latent_h_, latent_w_, lq_h, lq_w};
    if (!graph_cache_.is_warmed(shape)) {
      forward_impl(out, x, lq_pixels, lq_h, lq_w, timestep, context, stream);
      graph_cache_.mark_warmed(shape);
      return;
    }
    const GraphKey gkey{shape,
                        reinterpret_cast<std::uintptr_t>(out),
                        reinterpret_cast<std::uintptr_t>(x),
                        reinterpret_cast<std::uintptr_t>(lq_pixels),
                        reinterpret_cast<std::uintptr_t>(timestep),
                        reinterpret_cast<std::uintptr_t>(context),
                        reinterpret_cast<std::uintptr_t>(arena_.at(0)),
                        arena_.capacity(),
                        stream};
    const tela::model::GraphCaptureResult cap = tela::model::capture_or_replay(
        graph_cache_, gkey, stream,
        [&] { forward_impl(out, x, lq_pixels, lq_h, lq_w, timestep, context, stream); }, true);
    if (cap.status == tela::model::GraphReplay::fallback) {
      tela::perf::state().note("cuda_graph_error", cap.error ? cap.error : "capture_failed");
      forward_impl(out, x, lq_pixels, lq_h, lq_w, timestep, context, stream);
    } else if (cap.status == tela::model::GraphReplay::hit) {
      ++last_graph_replays_;
    }
    return;
  }
  forward_impl(out, x, lq_pixels, lq_h, lq_w, timestep, context, stream);
}

void DitModelRunner::forward_impl(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* lq_pixels,
                                  int lq_h, int lq_w, const float* timestep, const __nv_bfloat16* context,
                                  cudaStream_t stream) {
  const DitConfig& cfg = w_.cfg;
  const int in_ch = cfg.in_channels;
  const int out_ch = cfg.out_channels;
  const int text_len = cfg.text_len;
  const int freq_dim = cfg.freq_dim;
  const int hd = cfg.attention_head_dim;
  const float eps = cfg.eps;
  const std::size_t batch_dim = std::size_t(batch_) * dim_;

  if (!weights_ready_) {
    tela::norm::bf16_to_f32(w_.patch_embed_weight, patch_w_f32_, std::size_t(dim_) * patch_in_, stream);
    tela::norm::bf16_to_f32(w_.patch_embed_bias, patch_b_f32_, dim_, stream);
    weights_ready_ = true;
  }
  if (!rope_ready_) {
    std::vector<float> ids(std::size_t(total_frames_) * tokens_per_frame_ * 3);
    std::size_t idx = 0;
    for (int f = 0; f < total_frames_; ++f) {
      for (int y = 0; y < tok_h_; ++y) {
        for (int xw = 0; xw < tok_w_; ++xw) {
          ids[idx * 3 + 0] = static_cast<float>(f);
          ids[idx * 3 + 1] = static_cast<float>(y);
          ids[idx * 3 + 2] = static_cast<float>(xw);
          ++idx;
        }
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(rope_ids_, ids.data(), ids.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    tela::gpu::sync_setup(stream);
    ops::rope_freqs(rope_ids_, freqs_, static_cast<int>(ids.size() / 3), hd, cfg.rope_axes(), 10000.f, stream);
    rope_ready_ = true;
  }

  // time_embedding(sinusoidal(t)) → time_e（head 用）；e0 = time_projection(silu(time_e))
  ops::sinusoidal_embedding_1d(timestep, time_sin_, batch_, freq_dim, stream);
  tela::norm::f32_to_bf16(time_sin_, time_in_, std::size_t(batch_) * freq_dim, stream);
  ops::patch_embed_gemm_bf16(time_in_, w_.time_embed0_weight, w_.time_embed0_bias, time_mid_, batch_, freq_dim,
                             dim_, stream);
  tela::norm::silu(time_mid_, batch_dim, stream);
  ops::patch_embed_gemm_bf16(time_mid_, w_.time_embed2_weight, w_.time_embed2_bias, time_e_, batch_, dim_, dim_,
                             stream);
  CUDA_CHECK(cudaMemcpyAsync(time_proj_in_, time_e_, batch_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                             stream));
  tela::norm::silu(time_proj_in_, batch_dim, stream);
  ops::patch_embed_gemm_bf16(time_proj_in_, w_.time_proj_weight, w_.time_proj_bias, e0_, batch_, dim_, 6 * dim_,
                             stream);

  // text_embedding(context): Linear → GELU(tanh) → Linear
  ops::patch_embed_gemm_bf16(context, w_.text_embed0_weight, w_.text_embed0_bias, ctx_tmp_,
                             batch_ * text_len, cfg.text_dim, dim_, stream);
  tela::norm::gelu_tanh(ctx_tmp_, std::size_t(batch_) * text_len * dim_, stream);
  ops::patch_embed_gemm_bf16(ctx_tmp_, w_.text_embed2_weight, w_.text_embed2_bias, ctx_out_,
                             batch_ * text_len, dim_, dim_, stream);

  // head modulation：head_shift/scale = head.modulation[0/1] + time_e（BF16 加）
  for (int bi = 0; bi < batch_; ++bi) {
    __nv_bfloat16* hs = head_shift_bf_ + std::size_t(bi) * dim_;
    __nv_bfloat16* hc = head_scale_bf_ + std::size_t(bi) * dim_;
    const __nv_bfloat16* te = time_e_ + std::size_t(bi) * dim_;
    CUDA_CHECK(cudaMemcpyAsync(hs, te, std::size_t(dim_) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    ops::add_bf16(hs, w_.head_modulation, dim_, stream);
    CUDA_CHECK(cudaMemcpyAsync(hc, te, std::size_t(dim_) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    ops::add_bf16(hc, w_.head_modulation + dim_, dim_, stream);
    tela::norm::bf16_to_f32(hs, head_shift_f32_ + std::size_t(bi) * dim_, dim_, stream);
    tela::norm::bf16_to_f32(hc, head_scale_f32_ + std::size_t(bi) * dim_, dim_, stream);
  }

  const std::size_t lat_hw = std::size_t(latent_h_) * latent_w_;
  const std::size_t freq_row_floats = std::size_t(hd) / 2 * 4;
  const int head_dim_out = cfg.head_out_dim();
  const int num_chunks = static_cast<int>(blocks_->chunks().size());
  for (int ci = 0; ci < num_chunks; ++ci) {
    const DitChunk& chunk = blocks_->chunks()[static_cast<std::size_t>(ci)];
    const int cf = chunk.frames;
    const std::size_t chunk_rows_b = std::size_t(cf) * tokens_per_frame_;
    const std::size_t chunk_rows = std::size_t(batch_) * chunk_rows_b;

    // patch_embedding：FP32（cuBLASLt）→ BF16 hidden；tile 化 GEMM 控制显存
    for (int bi = 0; bi < batch_; ++bi) {
      for (int c = 0; c < in_ch; ++c) {
        const __nv_bfloat16* src =
            x + ((std::size_t(bi) * in_ch + c) * total_frames_ + chunk.start) * lat_hw;
        __nv_bfloat16* dst = x_slice_ + (std::size_t(bi) * in_ch + c) * cf * lat_hw;
        CUDA_CHECK(cudaMemcpyAsync(dst, src, std::size_t(cf) * lat_hw * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
    const std::size_t cur_x_count = std::size_t(batch_) * in_ch * cf * lat_hw;
    tela::norm::bf16_to_f32(x_slice_, x_f32_, cur_x_count, stream);
    ops::patchify(x_f32_, patches_f32_, batch_, in_ch, cf, latent_h_, latent_w_, stream);
    for (std::size_t r0 = 0; r0 < chunk_rows; r0 += patch_tile_rows_) {
      const std::size_t m = std::min(patch_tile_rows_, chunk_rows - r0);
      ops::patch_embed_gemm(patches_f32_ + r0 * static_cast<std::size_t>(patch_in_), patch_w_f32_, patch_b_f32_,
                            patch_y_f32_, static_cast<int>(m), patch_in_, dim_, stream);
      tela::norm::f32_to_bf16(patch_y_f32_, hidden_ + r0 * static_cast<std::size_t>(dim_), m * std::size_t(dim_),
                              stream);
    }

    // lq_proj_in：逐帧 BF16（与 ComfyUI bf16 推理一致）→ hidden += lq_out
    const int hw1 = latent_h_ * latent_w_;
    for (int bi = 0; bi < batch_; ++bi) {
      for (int fi = 0; fi < cf; ++fi) {
        ops::lq_frame_to_nchw_bf16(lq_pixels, lq_in_, bi, chunk.start + fi, total_frames_, lq_h, lq_w, lq_h_pad_,
                                   lq_w_pad_, stream);
        ops::pixel_unshuffle(lq_in_, lq_unshuf_, 1, 3, lq_h_pad_, lq_w_pad_, 8, stream);
        ops::conv1x1_tokens_bf16(lq_unshuf_, w_.lq_conv1_weight, w_.lq_conv1_bias, lq_y1_, lq_ws_, 1, 192, 768,
                                 latent_h_, latent_w_, stream);
        ops::rms_norm_bf16(lq_y1_, w_.lq_norm1_weight, hw1, 768, 1e-6f, stream);
        ops::silu_bf16(lq_y1_, std::size_t(hw1) * 768, stream);
        const int hw2 = ops::conv3x3_s2_gather_bf16(lq_y1_, lq_patches_, 1, 768, latent_h_, latent_w_, stream);
        ops::patch_embed_gemm_bf16(lq_patches_, w_.lq_conv2_weight, w_.lq_conv2_bias, lq_y2_, hw2, 768 * 9, dim_,
                                   stream);
        ops::rms_norm_bf16(lq_y2_, w_.lq_norm2_weight, hw2, dim_, 1e-6f, stream);
        ops::silu_bf16(lq_y2_, std::size_t(hw2) * dim_, stream);
        ops::patch_embed_gemm_bf16(lq_y2_, w_.lq_linear_weight, w_.lq_linear_bias, lq_out_, hw2, dim_, dim_,
                                   stream);
        __nv_bfloat16* hdst =
            hidden_ + (std::size_t(bi) * chunk_rows_b + std::size_t(fi) * tokens_per_frame_) * dim_;
        ops::add_bf16(hdst, lq_out_, std::size_t(tokens_per_frame_) * dim_, stream);
      }
    }

    const float* chunk_freqs = freqs_ + std::size_t(chunk.start) * tokens_per_frame_ * freq_row_floats;
    blocks_->run_chunk(ci, hidden_, e0_, chunk_freqs, ctx_out_, stream);

    // Head + unpatchify → out[start:end]
    const bool eager_head =
        std::size_t(batch_) * chunk_rows_b * static_cast<std::size_t>(dim_) < 16u * 1024u * 1024u;
    for (int bi = 0; bi < batch_; ++bi) {
      const __nv_bfloat16* xb = hidden_ + std::size_t(bi) * chunk_rows_b * dim_;
      for (std::size_t r0 = 0; r0 < chunk_rows_b; r0 += head_tile_rows_) {
        const std::size_t m = std::min(head_tile_rows_, chunk_rows_b - r0);
        if (eager_head) {
          ops::modulate_bf16_eager(xb + r0 * static_cast<std::size_t>(dim_), eps,
                                   head_shift_bf_ + std::size_t(bi) * dim_,
                                   head_scale_bf_ + std::size_t(bi) * dim_, static_cast<int>(m), dim_, head_mod_,
                                   stream);
        } else {
          tela::norm::layer_ada_broadcast(xb + r0 * static_cast<std::size_t>(dim_), nullptr, eps,
                                          head_shift_f32_ + std::size_t(bi) * dim_,
                                          head_scale_f32_ + std::size_t(bi) * dim_, static_cast<int>(m), dim_,
                                          head_mod_, stream);
        }
        ops::patch_embed_gemm_bf16(head_mod_, w_.head_weight, w_.head_bias,
                                   head_out_ + (std::size_t(bi) * chunk_rows_b + r0) * head_dim_out,
                                   static_cast<int>(m), dim_, head_dim_out, stream);
      }
    }
    ops::unpatchify(head_out_, chunk_out_, batch_, out_ch, cf, tok_h_, tok_w_, stream);
    for (int bi = 0; bi < batch_; ++bi) {
      for (int c = 0; c < out_ch; ++c) {
        const __nv_bfloat16* src = chunk_out_ + (std::size_t(bi) * out_ch + c) * cf * lat_hw;
        __nv_bfloat16* dst = out + ((std::size_t(bi) * out_ch + c) * total_frames_ + chunk.start) * lat_hw;
        CUDA_CHECK(cudaMemcpyAsync(dst, src, std::size_t(cf) * lat_hw * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
  }
}

}  // namespace relay
