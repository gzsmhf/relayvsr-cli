#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/relayvsr/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace relay {

// 一个 Wan block 的全部权重。
//
// 8 个 int8 线性层用 tela::linear::Weight（codes / per-channel scale / bias），
// 其余是 BF16 设备指针。维度一律来自 DitConfig，不在此处写死。
struct DitBlock {
  tela::linear::Weight self_q{}, self_k{}, self_v{}, self_o{};
  tela::linear::Weight cross_q{}, cross_k{}, cross_v{}, cross_o{};
  tela::linear::Weight ffn_up{};    // ffn.0：[ffn_dim, dim]
  tela::linear::Weight ffn_down{};  // ffn.2：[dim, ffn_dim]

  const __nv_bfloat16* self_norm_q = nullptr;
  const __nv_bfloat16* self_norm_k = nullptr;
  const __nv_bfloat16* cross_norm_q = nullptr;
  const __nv_bfloat16* cross_norm_k = nullptr;
  const __nv_bfloat16* norm3_weight = nullptr;  // cross_attn_norm
  const __nv_bfloat16* norm3_bias = nullptr;
  const __nv_bfloat16* modulation = nullptr;  // [1, 6, dim]
};

// RelayVSR Wan 关键帧 DiT 的全部权重，常驻一块 Arena。
//
// 5.16 GB 一次性驻留（12 GB 卡够用），不需要 tela 的 block 流式驻留。
struct DitWeights {
  DitConfig cfg;
  std::vector<DitBlock> blocks;

  // 顶层 BF16 权重
  const __nv_bfloat16* patch_embed_weight = nullptr;  // [dim, in, pt, ph, pw]
  const __nv_bfloat16* patch_embed_bias = nullptr;
  const __nv_bfloat16* lq_conv1_weight = nullptr;  // [h1, 3*(4*upscale)^2, 1, 1]
  const __nv_bfloat16* lq_conv1_bias = nullptr;
  const __nv_bfloat16* lq_conv2_weight = nullptr;  // [h2, h1, 3, 3]
  const __nv_bfloat16* lq_conv2_bias = nullptr;
  const __nv_bfloat16* lq_linear_weight = nullptr;  // [dim, h2]
  const __nv_bfloat16* lq_linear_bias = nullptr;
  const __nv_bfloat16* lq_norm1_weight = nullptr;  // [h1]
  const __nv_bfloat16* lq_norm2_weight = nullptr;  // [h2]
  const __nv_bfloat16* text_embed0_weight = nullptr;  // [dim, text_dim]
  const __nv_bfloat16* text_embed0_bias = nullptr;
  const __nv_bfloat16* text_embed2_weight = nullptr;  // [dim, dim]
  const __nv_bfloat16* text_embed2_bias = nullptr;
  const __nv_bfloat16* time_embed0_weight = nullptr;  // [dim, freq_dim]
  const __nv_bfloat16* time_embed0_bias = nullptr;
  const __nv_bfloat16* time_embed2_weight = nullptr;  // [dim, dim]
  const __nv_bfloat16* time_embed2_bias = nullptr;
  const __nv_bfloat16* time_proj_weight = nullptr;  // [6*dim, dim]
  const __nv_bfloat16* time_proj_bias = nullptr;
  const __nv_bfloat16* positive_conditioning = nullptr;  // [text_len, text_dim]
  const __nv_bfloat16* head_weight = nullptr;  // [head_out_dim, dim]
  const __nv_bfloat16* head_bias = nullptr;
  const __nv_bfloat16* head_modulation = nullptr;  // [1, 2, dim]

  tela::Arena arena;
  std::size_t payload_bytes = 0;  // 上传张量的原始字节数（不含对齐填充）
  std::size_t arena_bytes = 0;    // 实际占用显存（含对齐填充）
  int mapped_tensors = 0;         // 上传显存的张量数
  int skipped_tensors = 0;        // comfy_quant 等只校验、不上传的张量数
};

// 加载并校验全部张量。
//
// 校验内容：每个张量的 dtype 与 shape、`comfy_quant` 逐字节等于
// `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`、
// `weight_scale` 为 F32 `[N,1]`、以及「文件里的每个张量都被映射或显式忽略」。
// 任何不一致抛 std::runtime_error。
std::unique_ptr<DitWeights> load_dit_weights(const tela::Safetensors& file, const DitConfig& cfg, cudaStream_t stream);

}  // namespace relay
