#pragma once

#include "core/safetensors.h"

#include <array>
#include <string>

namespace relay {

// RelayVSR Wan 关键帧 DiT 的结构参数。
//
// 单一事实源是权重 metadata 的 `config` JSON；`text_len` 权重里没有，
// 从 `positive_conditioning` 的 shape 推导。所有维度都从 checkpoint 读出，
// 代码里不写死任何模型维度。
struct DitConfig {
  // --- metadata `config` ---
  std::array<int, 3> patch_size{};
  int num_attention_heads = 0;
  int attention_head_dim = 0;
  int in_channels = 0;
  int out_channels = 0;
  int text_dim = 0;
  int freq_dim = 0;
  int ffn_dim = 0;
  int num_layers = 0;
  bool cross_attn_norm = false;
  std::string qk_norm;
  float eps = 0.f;
  int rope_max_seq_len = 0;
  int lq_proj_hidden_dim1 = 0;
  int lq_proj_hidden_dim2 = 0;
  std::array<int, 2> spatial_window_size{};
  int temporal_context_frames = 0;
  int upscale_factor = 0;

  // --- 从张量 shape 推导 ---
  int text_len = 0;

  // --- 派生量 ---
  constexpr int dim() const noexcept { return num_attention_heads * attention_head_dim; }
  constexpr int latent_stride() const noexcept { return 16 / upscale_factor; }
  constexpr int head_out_dim() const noexcept {
    return patch_size[0] * patch_size[1] * patch_size[2] * out_channels;
  }
  // comfy/ldm/wan/model.py:654-693: axes_dim = [d - 4*(d//6), 2*(d//6), 2*(d//6)]
  std::array<int, 3> rope_axes() const noexcept;
};

// 解析并用张量 shape 交叉校验；任何不一致都抛 std::runtime_error。
DitConfig load_dit_config(const tela::Safetensors& file);

// RelayVSR Flash 逐帧解码器的结构参数。
//
// metadata `config` 只给 upscale_factor 与窗口尺寸；层数/维度/头数等结构
// 全部从张量 shape 推导（与 tela Config::load(Safetensors) 同一手法）。
struct FlashConfig {
  // --- metadata `config` ---
  int upscale_factor = 0;
  std::string condition_mode;
  std::string temporal_rope_policy;
  std::array<int, 2> video_window_size{};
  std::array<int, 2> start_condition_window_size{};
  std::array<int, 2> end_condition_window_size{};
  std::array<int, 2> condition_self_window_size{};

  // --- 从张量 shape 推导 ---
  int dim = 0;
  int depth = 0;
  int head_dim = 0;
  int num_heads = 0;
  int kv_groups = 0;
  int hidden_dim = 0;
  int latent_channels = 0;
  int spatial_head_dim = 0;
  int residual_out = 0;
  std::array<int, 4> lr_encoder_channels{};  // 4 个 conv 的 out_channels（layers.{0,2,4,6}）

  // --- 权重里不存在、来自 comfy/ldm/wan/model_vsr.py:289-300 的构造常量 ---
  static constexpr float eps = 1e-5f;
  static constexpr float rope_theta = 10000.f;
  static constexpr int pixel_shuffle = 16;

  constexpr int latent_stride() const noexcept { return 16 / upscale_factor; }
  std::array<int, 3> rope_axes() const noexcept;
};

FlashConfig load_flash_config(const tela::Safetensors& file);

}  // namespace relay
