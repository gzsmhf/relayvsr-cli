#include "models/relayvsr/flash_weights.h"

#include "core/bump.h"
#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace relay {
namespace {

using tela::Bump;
using tela::Dtype;
using tela::Safetensors;
using tela::TensorView;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("relay flash_weights: " + what); }

struct Entry {
  std::string name;
  const TensorView* view = nullptr;
  std::size_t count = 0;   // 元素数
  std::size_t offset = 0;  // Arena 里的字节偏移（BF16，256 对齐）
};

// 与 DiT 的两遍加载同构；区别是这里要在 host 端把 F32 转成 BF16，
// 所以上传阶段每个张量走 read_into → 转换 → H2D。
class Loader {
 public:
  Loader(const Safetensors& file, const FlashConfig& cfg) : file_(file), cfg_(cfg) {}

  void collect() {
    const int dim = cfg_.dim;
    const int kv = cfg_.kv_groups * cfg_.head_dim;
    const int hid = cfg_.hidden_dim;
    const auto& ch = cfg_.lr_encoder_channels;

    add("lr_encoder.layers.0.weight", {ch[0], 3, 3, 3});
    add("lr_encoder.layers.0.bias", {ch[0]});
    add("lr_encoder.layers.2.weight", {ch[1], ch[0], 3, 3});
    add("lr_encoder.layers.2.bias", {ch[1]});
    add("lr_encoder.layers.4.weight", {ch[2], ch[1], 3, 3});
    add("lr_encoder.layers.4.bias", {ch[2]});
    add("lr_encoder.layers.6.weight", {dim, ch[2], 1, 1});
    add("lr_encoder.layers.6.bias", {dim});
    add("lr_encoder.norm.weight", {dim});

    add("condition_encoder.projection.weight", {dim, cfg_.latent_channels, 1, 1});
    add("condition_encoder.projection.bias", {dim});
    add("condition_encoder.norm.weight", {dim});
    add("condition_type_embedding", {1, 1, dim});
    add("video_type_embedding", {1, 1, dim});

    add("spatial_head.0.weight", {cfg_.spatial_head_dim, dim});
    add("spatial_head.0.bias", {cfg_.spatial_head_dim});
    add("residual_projection.weight", {cfg_.residual_out, cfg_.spatial_head_dim});
    add("residual_projection.bias", {cfg_.residual_out});

    for (int i = 0; i < cfg_.depth; ++i) {
      const std::string stem = "backbone.blocks." + std::to_string(i) + ".";
      add(stem + "attention.query.weight", {dim, dim});
      add(stem + "attention.query.bias", {dim});
      add(stem + "attention.key.weight", {kv, dim});
      add(stem + "attention.key.bias", {kv});
      add(stem + "attention.value.weight", {kv, dim});
      add(stem + "attention.value.bias", {kv});
      add(stem + "attention.condition_key.weight", {kv, dim});
      add(stem + "attention.condition_key.bias", {kv});
      add(stem + "attention.condition_value.weight", {kv, dim});
      add(stem + "attention.condition_value.bias", {kv});
      add(stem + "attention.key_norm.weight", {cfg_.head_dim});
      add(stem + "attention.value_norm.weight", {cfg_.head_dim});
      add(stem + "attention.output.weight", {dim, dim});
      add(stem + "attention.output.bias", {dim});
      add(stem + "attention_norm.weight", {dim});
      add(stem + "feed_forward.gate_up_proj.weight", {2 * hid, dim});
      add(stem + "feed_forward.down.weight", {dim, hid});
      add(stem + "feed_forward_norm.weight", {dim});
    }

    // ComfyUI 的 RelayFlash.__init__ 里没有 condition_rgb_projection，显式忽略
    ignore("condition_rgb_projection.weight");
    ignore("condition_rgb_projection.bias");

    for (const std::string& name : file_.names()) {
      if (!consumed_.count(name)) fail("tensor is neither mapped nor ignored: " + name);
    }
  }

  std::size_t place() {
    Bump bump = Bump::measure();
    source_bytes_ = 0;
    for (Entry& e : entries_) {
      const std::size_t dev_bytes = e.count * sizeof(__nv_bfloat16);
      bump.alloc<std::byte>(dev_bytes, 256);
      e.offset = bump.offset - dev_bytes;
      source_bytes_ += e.view->bytes;
    }
    return bump.bytes(256);
  }

  void upload(tela::Arena& arena, std::size_t arena_bytes, cudaStream_t stream) {
    arena.resize(arena_bytes);
    base_ = arena.at(0);

    std::size_t max_count = 0;
    for (const Entry& e : entries_) max_count = std::max(max_count, e.count);
    std::vector<float> f32(max_count);
    std::vector<__nv_bfloat16> bf16(max_count);

    double rel_sum = 0;
    for (const Entry& e : entries_) {
      tela::read_into(file_, e.name, f32.data(), e.count);
      for (std::size_t i = 0; i < e.count; ++i) {
        const float v = f32[i];
        const __nv_bfloat16 h = __float2bfloat16_rn(v);
        bf16[i] = h;
        const double d = std::fabs(double(v) - double(__bfloat162float(h)));
        stats_.max_abs = std::max(stats_.max_abs, d);
        const double rel = d / std::max(std::fabs(double(v)), 1e-30);
        stats_.max_rel = std::max(stats_.max_rel, rel);
        rel_sum += rel;
      }
      stats_.elements += e.count;
      CUDA_CHECK(cudaMemcpyAsync(base_ + e.offset, bf16.data(), e.count * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
    }
    tela::gpu::sync_setup(stream);
    if (stats_.elements > 0) stats_.mean_rel = rel_sum / double(stats_.elements);
  }

  void bind(FlashWeights& w) const {
    w.cfg = cfg_;
    w.blocks.resize(static_cast<std::size_t>(cfg_.depth));

    w.lr_conv0_weight = ptr("lr_encoder.layers.0.weight");
    w.lr_conv0_bias = ptr("lr_encoder.layers.0.bias");
    w.lr_conv2_weight = ptr("lr_encoder.layers.2.weight");
    w.lr_conv2_bias = ptr("lr_encoder.layers.2.bias");
    w.lr_conv4_weight = ptr("lr_encoder.layers.4.weight");
    w.lr_conv4_bias = ptr("lr_encoder.layers.4.bias");
    w.lr_conv6_weight = ptr("lr_encoder.layers.6.weight");
    w.lr_conv6_bias = ptr("lr_encoder.layers.6.bias");
    w.lr_norm = ptr("lr_encoder.norm.weight");

    w.cond_proj_weight = ptr("condition_encoder.projection.weight");
    w.cond_proj_bias = ptr("condition_encoder.projection.bias");
    w.cond_norm = ptr("condition_encoder.norm.weight");
    w.cond_type_embedding = ptr("condition_type_embedding");
    w.video_type_embedding = ptr("video_type_embedding");

    w.spatial_head_weight = ptr("spatial_head.0.weight");
    w.spatial_head_bias = ptr("spatial_head.0.bias");
    w.residual_weight = ptr("residual_projection.weight");
    w.residual_bias = ptr("residual_projection.bias");

    for (int i = 0; i < cfg_.depth; ++i) {
      const std::string stem = "backbone.blocks." + std::to_string(i) + ".";
      FlashBlock& b = w.blocks[static_cast<std::size_t>(i)];
      b.q_weight = ptr(stem + "attention.query.weight");
      b.q_bias = ptr(stem + "attention.query.bias");
      b.k_weight = ptr(stem + "attention.key.weight");
      b.k_bias = ptr(stem + "attention.key.bias");
      b.v_weight = ptr(stem + "attention.value.weight");
      b.v_bias = ptr(stem + "attention.value.bias");
      b.cond_k_weight = ptr(stem + "attention.condition_key.weight");
      b.cond_k_bias = ptr(stem + "attention.condition_key.bias");
      b.cond_v_weight = ptr(stem + "attention.condition_value.weight");
      b.cond_v_bias = ptr(stem + "attention.condition_value.bias");
      b.key_norm = ptr(stem + "attention.key_norm.weight");
      b.value_norm = ptr(stem + "attention.value_norm.weight");
      b.out_weight = ptr(stem + "attention.output.weight");
      b.out_bias = ptr(stem + "attention.output.bias");
      b.attn_norm = ptr(stem + "attention_norm.weight");
      b.gate_up_weight = ptr(stem + "feed_forward.gate_up_proj.weight");
      b.down_weight = ptr(stem + "feed_forward.down.weight");
      b.ffn_norm = ptr(stem + "feed_forward_norm.weight");
    }

    w.source_bytes = source_bytes_;
    w.device_bytes = w.arena.capacity();
    w.mapped_tensors = static_cast<int>(entries_.size());
    w.ignored_tensors = static_cast<int>(consumed_.size() - entries_.size());
    w.cast = stats_;
  }

 private:
  void mark(const std::string& name) {
    if (!consumed_.insert(name).second) fail("tensor mapped twice: " + name);
  }

  void add(const std::string& name, std::initializer_list<std::int64_t> shape) {
    mark(name);
    const TensorView& view = tela::expect_tensor(file_, name, Dtype::f32, shape);
    std::size_t count = 1;
    for (const std::int64_t d : view.shape) count *= static_cast<std::size_t>(d);
    index_.emplace(name, entries_.size());
    entries_.push_back({name, &view, count, 0});
  }

  void ignore(const std::string& name) {
    if (!file_.has(name)) fail("expected tensor to ignore is missing: " + name);
    mark(name);
  }

  const __nv_bfloat16* ptr(const std::string& name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) fail("internal: no entry for " + name);
    return reinterpret_cast<const __nv_bfloat16*>(base_ + entries_[it->second].offset);
  }

  const Safetensors& file_;
  const FlashConfig& cfg_;
  std::vector<Entry> entries_;
  std::unordered_map<std::string, std::size_t> index_;
  std::unordered_set<std::string> consumed_;
  std::byte* base_ = nullptr;
  std::size_t source_bytes_ = 0;
  CastStats stats_{};
};

}  // namespace

std::unique_ptr<FlashWeights> load_flash_weights(const Safetensors& file, const FlashConfig& cfg,
                                                 cudaStream_t stream) {
  Loader loader(file, cfg);
  loader.collect();
  const std::size_t arena_bytes = loader.place();

  auto weights = std::make_unique<FlashWeights>();
  loader.upload(weights->arena, arena_bytes, stream);
  loader.bind(*weights);
  return weights;
}

}  // namespace relay
