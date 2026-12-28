#include "models/relayvsr/config.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace relay {
namespace {

using json = nlohmann::json;
using Shape = std::vector<std::int64_t>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("relay config: " + what); }

std::string shape_text(const Shape& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i) out += ", ";
    out += std::to_string(shape[i]);
  }
  return out + "]";
}

json parse_metadata_config(const tela::Safetensors& file) {
  const auto& meta = file.metadata();
  const auto it = meta.find("config");
  if (it == meta.end()) fail(file.path().string() + ": metadata has no 'config'");
  try {
    return json::parse(it->second);
  } catch (const json::exception& e) {
    fail(file.path().string() + ": metadata 'config' is not valid JSON (" + e.what() + ")");
  }
}

const json& require(const json& node, const char* key, const std::string& where) {
  const auto it = node.find(key);
  if (it == node.end()) fail(where + ": missing field '" + key + "'");
  return *it;
}

int require_int(const json& node, const char* key, const std::string& where) {
  const json& v = require(node, key, where);
  if (!v.is_number_integer()) fail(where + ": field '" + key + "' is not an integer");
  return v.get<int>();
}

float require_float(const json& node, const char* key, const std::string& where) {
  const json& v = require(node, key, where);
  if (!v.is_number()) fail(where + ": field '" + key + "' is not a number");
  return v.get<float>();
}

bool require_bool(const json& node, const char* key, const std::string& where) {
  const json& v = require(node, key, where);
  if (!v.is_boolean()) fail(where + ": field '" + key + "' is not a boolean");
  return v.get<bool>();
}

std::string require_string(const json& node, const char* key, const std::string& where) {
  const json& v = require(node, key, where);
  if (!v.is_string()) fail(where + ": field '" + key + "' is not a string");
  return v.get<std::string>();
}

template <std::size_t N>
std::array<int, N> require_int_array(const json& node, const char* key, const std::string& where) {
  const json& v = require(node, key, where);
  if (!v.is_array() || v.size() != N) {
    fail(where + ": field '" + key + "' must be an array of " + std::to_string(N) + " integers");
  }
  std::array<int, N> out{};
  for (std::size_t i = 0; i < N; ++i) {
    if (!v[i].is_number_integer()) fail(where + ": field '" + key + "' has a non-integer entry");
    out[i] = v[i].get<int>();
  }
  return out;
}

const Shape& shape_of(const tela::Safetensors& file, const std::string& name) {
  if (!file.has(name)) fail(file.path().string() + ": missing tensor '" + name + "'");
  return file.at(name).shape;
}

void expect_shape(const tela::Safetensors& file, const std::string& name, const Shape& want) {
  const Shape& got = shape_of(file, name);
  if (got != want) {
    fail(file.path().string() + ": " + name + " has shape " + shape_text(got) + ", config implies " +
         shape_text(want));
  }
}

void expect_positive(const std::string& where, const char* key, int value) {
  if (value <= 0) fail(where + ": field '" + key + "' must be positive, got " + std::to_string(value));
}

}  // namespace

std::array<int, 3> DitConfig::rope_axes() const noexcept {
  const int d = attention_head_dim;
  const int sixth = d / 6;
  return {d - 4 * sixth, 2 * sixth, 2 * sixth};
}

std::array<int, 3> FlashConfig::rope_axes() const noexcept { return {16, 24, 24}; }

DitConfig load_dit_config(const tela::Safetensors& file) {
  const std::string where = file.path().string() + " (dit config)";
  const json cfg = parse_metadata_config(file);

  DitConfig c;
  c.patch_size = require_int_array<3>(cfg, "patch_size", where);
  c.num_attention_heads = require_int(cfg, "num_attention_heads", where);
  c.attention_head_dim = require_int(cfg, "attention_head_dim", where);
  c.in_channels = require_int(cfg, "in_channels", where);
  c.out_channels = require_int(cfg, "out_channels", where);
  c.text_dim = require_int(cfg, "text_dim", where);
  c.freq_dim = require_int(cfg, "freq_dim", where);
  c.ffn_dim = require_int(cfg, "ffn_dim", where);
  c.num_layers = require_int(cfg, "num_layers", where);
  c.cross_attn_norm = require_bool(cfg, "cross_attn_norm", where);
  c.qk_norm = require_string(cfg, "qk_norm", where);
  c.eps = require_float(cfg, "eps", where);
  c.rope_max_seq_len = require_int(cfg, "rope_max_seq_len", where);
  c.lq_proj_hidden_dim1 = require_int(cfg, "lq_proj_hidden_dim1", where);
  c.lq_proj_hidden_dim2 = require_int(cfg, "lq_proj_hidden_dim2", where);
  c.spatial_window_size = require_int_array<2>(cfg, "spatial_window_size", where);
  c.temporal_context_frames = require_int(cfg, "temporal_context_frames", where);
  c.upscale_factor = require_int(cfg, "upscale_factor", where);

  expect_positive(where, "num_attention_heads", c.num_attention_heads);
  expect_positive(where, "attention_head_dim", c.attention_head_dim);
  expect_positive(where, "num_layers", c.num_layers);
  expect_positive(where, "upscale_factor", c.upscale_factor);
  if (16 % c.upscale_factor != 0) {
    fail(where + ": upscale_factor " + std::to_string(c.upscale_factor) + " does not divide 16");
  }
  if (c.qk_norm != "rms_norm_across_heads") {
    fail(where + ": unsupported qk_norm '" + c.qk_norm + "' (only rms_norm_across_heads is implemented)");
  }

  // text_len 不在 metadata 里，从 positive_conditioning 的 shape 推导
  const Shape& pc = shape_of(file, "positive_conditioning");
  if (pc.size() != 2 || pc[1] != c.text_dim) {
    fail(where + ": positive_conditioning has shape " + shape_text(pc) + ", expected [text_len, " +
         std::to_string(c.text_dim) + "]");
  }
  c.text_len = static_cast<int>(pc[0]);

  // --- 用张量 shape 交叉校验 metadata ---
  const int dim = c.dim();
  expect_shape(file, "patch_embedding.weight",
               {dim, c.in_channels, c.patch_size[0], c.patch_size[1], c.patch_size[2]});
  expect_shape(file, "head.head.weight", {c.head_out_dim(), dim});
  expect_shape(file, "head.modulation", {1, 2, dim});
  expect_shape(file, "text_embedding.0.weight", {dim, c.text_dim});
  expect_shape(file, "text_embedding.2.weight", {dim, dim});
  expect_shape(file, "time_embedding.0.weight", {dim, c.freq_dim});
  expect_shape(file, "time_embedding.2.weight", {dim, dim});
  expect_shape(file, "time_projection.1.weight", {6 * dim, dim});

  const int unshuffle = 4 * c.upscale_factor;
  expect_shape(file, "lq_proj_in.conv1.weight", {c.lq_proj_hidden_dim1, 3 * unshuffle * unshuffle, 1, 1});
  expect_shape(file, "lq_proj_in.conv2.weight", {c.lq_proj_hidden_dim2, c.lq_proj_hidden_dim1, 3, 3});
  expect_shape(file, "lq_proj_in.linear.weight", {dim, c.lq_proj_hidden_dim2});
  expect_shape(file, "lq_proj_in.norm1.weight", {c.lq_proj_hidden_dim1});
  expect_shape(file, "lq_proj_in.norm2.weight", {c.lq_proj_hidden_dim2});

  for (const char* proj : {"q", "k", "v", "o"}) {
    expect_shape(file, std::string("blocks.0.self_attn.") + proj + ".weight", {dim, dim});
    expect_shape(file, std::string("blocks.0.cross_attn.") + proj + ".weight", {dim, dim});
  }
  expect_shape(file, "blocks.0.self_attn.norm_q.weight", {dim});
  expect_shape(file, "blocks.0.self_attn.norm_k.weight", {dim});
  expect_shape(file, "blocks.0.ffn.0.weight", {c.ffn_dim, dim});
  expect_shape(file, "blocks.0.ffn.2.weight", {dim, c.ffn_dim});
  expect_shape(file, "blocks.0.modulation", {1, 6, dim});
  if (c.cross_attn_norm) {
    expect_shape(file, "blocks.0.norm3.weight", {dim});
    expect_shape(file, "blocks.0.norm3.bias", {dim});
  } else if (file.has("blocks.0.norm3.weight")) {
    fail(where + ": cross_attn_norm is false but blocks.0.norm3.weight exists");
  }

  for (int i = 0; i < c.num_layers; ++i) {
    const std::string stem = "blocks." + std::to_string(i) + ".";
    if (!file.has(stem + "modulation")) {
      fail(where + ": num_layers is " + std::to_string(c.num_layers) + " but " + stem + "modulation is missing");
    }
  }
  if (file.has("blocks." + std::to_string(c.num_layers) + ".modulation")) {
    fail(where + ": tensor blocks." + std::to_string(c.num_layers) + ".modulation exists beyond num_layers");
  }

  const auto axes = c.rope_axes();
  if (axes[0] + axes[1] + axes[2] != c.attention_head_dim) {
    fail(where + ": rope axes " + std::to_string(axes[0]) + "/" + std::to_string(axes[1]) + "/" +
         std::to_string(axes[2]) + " do not sum to head_dim " + std::to_string(c.attention_head_dim));
  }
  return c;
}

FlashConfig load_flash_config(const tela::Safetensors& file) {
  const std::string where = file.path().string() + " (flash config)";
  const json cfg = parse_metadata_config(file);

  FlashConfig c;
  c.upscale_factor = require_int(cfg, "upscale_factor", where);
  c.condition_mode = require_string(cfg, "condition_mode", where);
  c.temporal_rope_policy = require_string(cfg, "temporal_rope_policy", where);
  const json& sa = require(cfg, "spatial_attention", where);
  const std::string sa_where = where + ".spatial_attention";
  c.video_window_size = require_int_array<2>(sa, "video_window_size", sa_where);
  c.start_condition_window_size = require_int_array<2>(sa, "start_condition_window_size", sa_where);
  c.end_condition_window_size = require_int_array<2>(sa, "end_condition_window_size", sa_where);
  c.condition_self_window_size = require_int_array<2>(sa, "condition_self_window_size", sa_where);

  expect_positive(where, "upscale_factor", c.upscale_factor);
  if (16 % c.upscale_factor != 0) {
    fail(where + ": upscale_factor " + std::to_string(c.upscale_factor) + " does not divide 16");
  }

  // --- 结构参数全部从张量 shape 推导 ---
  const std::string blk = "backbone.blocks.0.";
  const Shape& q = shape_of(file, blk + "attention.query.weight");
  const Shape& key_norm = shape_of(file, blk + "attention.key_norm.weight");
  const Shape& key = shape_of(file, blk + "attention.key.weight");
  const Shape& down = shape_of(file, blk + "feed_forward.down.weight");
  const Shape& cond = shape_of(file, "condition_encoder.projection.weight");
  const Shape& spatial = shape_of(file, "spatial_head.0.weight");
  const Shape& residual = shape_of(file, "residual_projection.weight");

  if (q.size() != 2 || q[0] != q[1]) fail(where + ": " + blk + "attention.query.weight must be square, got " + shape_text(q));
  if (key_norm.size() != 1) fail(where + ": " + blk + "attention.key_norm.weight must be 1-D");
  if (key.size() != 2 || key[1] != q[0]) fail(where + ": " + blk + "attention.key.weight must be [kv, dim]");
  if (down.size() != 2 || down[0] != q[0]) fail(where + ": " + blk + "feed_forward.down.weight must be [dim, hidden]");
  if (cond.size() != 4 || cond[0] != q[0] || cond[2] != 1 || cond[3] != 1) {
    fail(where + ": condition_encoder.projection.weight must be [dim, latent_channels, 1, 1]");
  }
  if (spatial.size() != 2 || spatial[1] != q[0]) fail(where + ": spatial_head.0.weight must be [spatial_head_dim, dim]");
  if (residual.size() != 2 || residual[1] != spatial[0]) {
    fail(where + ": residual_projection.weight must be [residual_out, spatial_head_dim]");
  }

  c.dim = static_cast<int>(q[0]);
  c.head_dim = static_cast<int>(key_norm[0]);
  c.hidden_dim = static_cast<int>(down[1]);
  c.latent_channels = static_cast<int>(cond[1]);
  c.spatial_head_dim = static_cast<int>(spatial[0]);
  c.residual_out = static_cast<int>(residual[0]);

  if (c.dim % c.head_dim != 0) fail(where + ": dim is not a multiple of head_dim");
  if (key[0] % c.head_dim != 0) fail(where + ": key output is not a multiple of head_dim");
  c.num_heads = c.dim / c.head_dim;
  c.kv_groups = static_cast<int>(key[0]) / c.head_dim;
  if (c.num_heads % c.kv_groups != 0) fail(where + ": num_heads is not a multiple of kv_groups");

  int depth = 0;
  while (file.has("backbone.blocks." + std::to_string(depth) + ".attention.query.weight")) ++depth;
  if (depth == 0) fail(where + ": no backbone.blocks.*.attention.query.weight tensors found");
  c.depth = depth;

  // --- 交叉校验 ---
  expect_shape(file, blk + "attention.value.weight", {c.kv_groups * c.head_dim, c.dim});
  expect_shape(file, blk + "attention.condition_key.weight", {c.kv_groups * c.head_dim, c.dim});
  expect_shape(file, blk + "attention.condition_value.weight", {c.kv_groups * c.head_dim, c.dim});
  expect_shape(file, blk + "attention.value_norm.weight", {c.head_dim});
  expect_shape(file, blk + "attention.output.weight", {c.dim, c.dim});
  expect_shape(file, blk + "attention_norm.weight", {c.dim});
  expect_shape(file, blk + "feed_forward_norm.weight", {c.dim});
  expect_shape(file, blk + "feed_forward.gate_up_proj.weight", {2 * c.hidden_dim, c.dim});
  expect_shape(file, "condition_encoder.norm.weight", {c.dim});
  expect_shape(file, "lr_encoder.norm.weight", {c.dim});
  expect_shape(file, "video_type_embedding", {1, 1, c.dim});
  expect_shape(file, "condition_type_embedding", {1, 1, c.dim});
  // lr_encoder 是 nn.Sequential(Conv, SiLU, Conv, SiLU, Conv, SiLU, Conv)，
  // 所以 conv 落在 layers.{0,2,4,6}。只校验「输入 3 通道（RGB）」与「层间首尾相接」，
  // 具体通道数由权重 shape 决定，不写死。
  const Shape& lr0 = shape_of(file, "lr_encoder.layers.0.weight");
  const Shape& lr2 = shape_of(file, "lr_encoder.layers.2.weight");
  const Shape& lr4 = shape_of(file, "lr_encoder.layers.4.weight");
  const Shape& lr6 = shape_of(file, "lr_encoder.layers.6.weight");
  if (lr0.size() != 4 || lr0[1] != 3) fail(where + ": lr_encoder.layers.0.weight must be [c, 3, 3, 3] (RGB input)");
  if (lr2.size() != 4 || lr2[1] != lr0[0]) fail(where + ": lr_encoder.layers.2 input must match layers.0 output");
  if (lr4.size() != 4 || lr4[1] != lr2[0]) fail(where + ": lr_encoder.layers.4 input must match layers.2 output");
  if (lr6.size() != 4 || lr6[1] != lr4[0] || lr6[0] != c.dim) {
    fail(where + ": lr_encoder.layers.6 must map layers.4 output to dim " + std::to_string(c.dim));
  }
  c.lr_encoder_channels = {static_cast<int>(lr0[0]), static_cast<int>(lr2[0]), static_cast<int>(lr4[0]),
                           static_cast<int>(lr6[0])};

  if (c.residual_out != 3 * FlashConfig::pixel_shuffle * FlashConfig::pixel_shuffle) {
    fail(where + ": residual_out " + std::to_string(c.residual_out) + " != 3 * " +
         std::to_string(FlashConfig::pixel_shuffle) + "^2");
  }
  const auto axes = c.rope_axes();
  if (axes[0] + axes[1] + axes[2] != c.head_dim) {
    fail(where + ": rope axes do not sum to head_dim " + std::to_string(c.head_dim));
  }
  return c;
}

}  // namespace relay
