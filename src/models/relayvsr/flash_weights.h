#pragma once

#include "core/arena.h"
#include "core/safetensors.h"
#include "models/relayvsr/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace relay {

// 一个 Flash block 的全部权重（全部 BF16 设备指针）。
//
// 键/值/条件键/条件值四组投影的输出是 `kv_groups * head_dim`，
// query/output 是 `dim`；FFN 的 gate_up 是 `2 * hidden_dim` 合并投影。
struct FlashBlock {
  const __nv_bfloat16* q_weight = nullptr;  // [dim, dim]
  const __nv_bfloat16* q_bias = nullptr;
  const __nv_bfloat16* k_weight = nullptr;  // [kv_groups * head_dim, dim]
  const __nv_bfloat16* k_bias = nullptr;
  const __nv_bfloat16* v_weight = nullptr;
  const __nv_bfloat16* v_bias = nullptr;
  const __nv_bfloat16* cond_k_weight = nullptr;
  const __nv_bfloat16* cond_k_bias = nullptr;
  const __nv_bfloat16* cond_v_weight = nullptr;
  const __nv_bfloat16* cond_v_bias = nullptr;
  const __nv_bfloat16* key_norm = nullptr;  // [head_dim]
  const __nv_bfloat16* value_norm = nullptr;  // [head_dim]
  const __nv_bfloat16* out_weight = nullptr;  // [dim, dim]
  const __nv_bfloat16* out_bias = nullptr;
  const __nv_bfloat16* attn_norm = nullptr;  // [dim]
  const __nv_bfloat16* gate_up_weight = nullptr;  // [2 * hidden_dim, dim]
  const __nv_bfloat16* down_weight = nullptr;  // [dim, hidden_dim]
  const __nv_bfloat16* ffn_norm = nullptr;  // [dim]
};

// F32 → BF16 转换的精度损失（逐元素统计，所有张量合并）。
struct CastStats {
  double max_abs = 0;  // max |f32 - bf16|
  double max_rel = 0;  // max |f32 - bf16| / max(|f32|, tiny)
  double mean_rel = 0;  // 所有元素的平均相对误差
  std::size_t elements = 0;
};

// RelayVSR Flash 逐帧解码器的全部权重，常驻一块 Arena。
//
// 权重文件是 F32（127.8 MB），运行时统一转 BF16（与 tela 的 nn 层一致；
// BF16 动态范围同 F32，不会像 FP16 那样溢出）。`condition_rgb_projection.*`
// 在 ComfyUI 的 RelayFlash 里没有对应模块，**显式忽略**。
struct FlashWeights {
  FlashConfig cfg;
  std::vector<FlashBlock> blocks;

  // lr_encoder：nn.Sequential(Conv, SiLU, Conv, SiLU, Conv, SiLU, Conv) 的 4 个 conv
  const __nv_bfloat16* lr_conv0_weight = nullptr;  // [c0, 3, 3, 3]  stride 2
  const __nv_bfloat16* lr_conv0_bias = nullptr;
  const __nv_bfloat16* lr_conv2_weight = nullptr;  // [c1, c0, 3, 3]  stride 2
  const __nv_bfloat16* lr_conv2_bias = nullptr;
  const __nv_bfloat16* lr_conv4_weight = nullptr;  // [c2, c1, 3, 3]  stride = latent_stride / 4
  const __nv_bfloat16* lr_conv4_bias = nullptr;
  const __nv_bfloat16* lr_conv6_weight = nullptr;  // [dim, c2, 1, 1]
  const __nv_bfloat16* lr_conv6_bias = nullptr;
  const __nv_bfloat16* lr_norm = nullptr;  // [dim]

  // condition_encoder + 类型嵌入
  const __nv_bfloat16* cond_proj_weight = nullptr;  // [dim, latent_channels, 1, 1]
  const __nv_bfloat16* cond_proj_bias = nullptr;
  const __nv_bfloat16* cond_norm = nullptr;  // [dim]
  const __nv_bfloat16* cond_type_embedding = nullptr;  // [1, 1, dim]
  const __nv_bfloat16* video_type_embedding = nullptr;  // [1, 1, dim]

  // 输出头
  const __nv_bfloat16* spatial_head_weight = nullptr;  // [spatial_head_dim, dim]
  const __nv_bfloat16* spatial_head_bias = nullptr;
  const __nv_bfloat16* residual_weight = nullptr;  // [residual_out, spatial_head_dim]
  const __nv_bfloat16* residual_bias = nullptr;

  tela::Arena arena;
  std::size_t source_bytes = 0;  // 文件里的 F32 字节数
  std::size_t device_bytes = 0;  // 显存里的 BF16 字节数
  int mapped_tensors = 0;
  int ignored_tensors = 0;  // condition_rgb_projection.*
  CastStats cast{};
};

// 加载、校验并把 F32 权重转成 BF16 上传。
//
// 校验内容：每个张量 dtype 为 F32 且 shape 与 FlashConfig 一致、
// `condition_rgb_projection.*` 被显式忽略、以及「文件里的每个张量都被映射或忽略」。
// 任何不一致抛 std::runtime_error。
std::unique_ptr<FlashWeights> load_flash_weights(const tela::Safetensors& file, const FlashConfig& cfg,
                                                 cudaStream_t stream);

}  // namespace relay
