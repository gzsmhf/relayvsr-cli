#include "models/relayvsr/dit_weights.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/pinned_uploader.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace relay {
namespace {

using tela::Bump;
using tela::DevCopy;
using tela::Dtype;
using tela::Safetensors;
using tela::TensorView;

// 与 comfy 生态逐字节一致；tela 的 models/h3/dit_weights.cpp:34 用同一个串。
constexpr std::string_view k_quant_text =
    R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("relay dit_weights: " + what); }

struct Entry {
  const TensorView* view = nullptr;
  std::size_t offset = 0;  // 在 Arena 里的字节偏移（256 对齐）
};

// 两遍加载：第一遍只校验并算偏移（不碰显存），第二遍分配 Arena 并批量上传。
class Loader {
 public:
  Loader(const Safetensors& file, const DitConfig& cfg) : file_(file), cfg_(cfg) {}

  void collect() {
    const int dim = cfg_.dim();
    const int h1 = cfg_.lq_proj_hidden_dim1;
    const int h2 = cfg_.lq_proj_hidden_dim2;
    const int unshuffle = 4 * cfg_.upscale_factor;

    add_bf16("patch_embedding.weight",
             {dim, cfg_.in_channels, cfg_.patch_size[0], cfg_.patch_size[1], cfg_.patch_size[2]});
    add_bf16("patch_embedding.bias", {dim});

    add_bf16("lq_proj_in.conv1.weight", {h1, 3 * unshuffle * unshuffle, 1, 1});
    add_bf16("lq_proj_in.conv1.bias", {h1});
    add_bf16("lq_proj_in.conv2.weight", {h2, h1, 3, 3});
    add_bf16("lq_proj_in.conv2.bias", {h2});
    add_bf16("lq_proj_in.linear.weight", {dim, h2});
    add_bf16("lq_proj_in.linear.bias", {dim});
    add_bf16("lq_proj_in.norm1.weight", {h1});
    add_bf16("lq_proj_in.norm2.weight", {h2});

    add_bf16("text_embedding.0.weight", {dim, cfg_.text_dim});
    add_bf16("text_embedding.0.bias", {dim});
    add_bf16("text_embedding.2.weight", {dim, dim});
    add_bf16("text_embedding.2.bias", {dim});

    add_bf16("time_embedding.0.weight", {dim, cfg_.freq_dim});
    add_bf16("time_embedding.0.bias", {dim});
    add_bf16("time_embedding.2.weight", {dim, dim});
    add_bf16("time_embedding.2.bias", {dim});
    add_bf16("time_projection.1.weight", {6 * dim, dim});
    add_bf16("time_projection.1.bias", {6 * dim});

    add_bf16("positive_conditioning", {cfg_.text_len, cfg_.text_dim});

    add_bf16("head.head.weight", {cfg_.head_out_dim(), dim});
    add_bf16("head.head.bias", {cfg_.head_out_dim()});
    add_bf16("head.modulation", {1, 2, dim});

    for (int i = 0; i < cfg_.num_layers; ++i) {
      const std::string stem = "blocks." + std::to_string(i) + ".";
      for (const char* proj : {"q", "k", "v", "o"}) {
        add_quant_linear(stem + "self_attn." + proj, dim, dim);
        add_quant_linear(stem + "cross_attn." + proj, dim, dim);
      }
      add_quant_linear(stem + "ffn.0", cfg_.ffn_dim, dim);
      add_quant_linear(stem + "ffn.2", dim, cfg_.ffn_dim);

      add_bf16(stem + "self_attn.norm_q.weight", {dim});
      add_bf16(stem + "self_attn.norm_k.weight", {dim});
      add_bf16(stem + "cross_attn.norm_q.weight", {dim});
      add_bf16(stem + "cross_attn.norm_k.weight", {dim});
      add_bf16(stem + "modulation", {1, 6, dim});
      if (cfg_.cross_attn_norm) {
        add_bf16(stem + "norm3.weight", {dim});
        add_bf16(stem + "norm3.bias", {dim});
      }
    }

    // 文件里的每个张量都必须被映射或显式忽略，否则说明有遗漏
    for (const std::string& name : file_.names()) {
      if (!consumed_.count(name)) fail("tensor is neither mapped nor ignored: " + name);
    }
  }

  std::size_t place() {
    Bump bump = Bump::measure();
    for (Entry& e : entries_) {
      bump.alloc<std::byte>(e.view->bytes, 256);
      e.offset = bump.offset - e.view->bytes;
    }
    payload_bytes_ = 0;
    for (const Entry& e : entries_) payload_bytes_ += e.view->bytes;
    return bump.bytes(256);
  }

  void upload(tela::Arena& arena, std::size_t arena_bytes, cudaStream_t stream) {
    arena.resize(arena_bytes);
    base_ = arena.at(0);

    std::vector<DevCopy> copies;
    copies.reserve(entries_.size());
    for (const Entry& e : entries_) copies.push_back({base_ + e.offset, file_.slice(*e.view)});

    tela::PinnedUploader uploader("relay_dit_weights");
    uploader.upload_batch(copies, stream);
    uploader.drain();
  }

  void bind(DitWeights& w) const {
    w.cfg = cfg_;
    w.blocks.resize(static_cast<std::size_t>(cfg_.num_layers));

    w.patch_embed_weight = ptr<__nv_bfloat16>("patch_embedding.weight");
    w.patch_embed_bias = ptr<__nv_bfloat16>("patch_embedding.bias");
    w.lq_conv1_weight = ptr<__nv_bfloat16>("lq_proj_in.conv1.weight");
    w.lq_conv1_bias = ptr<__nv_bfloat16>("lq_proj_in.conv1.bias");
    w.lq_conv2_weight = ptr<__nv_bfloat16>("lq_proj_in.conv2.weight");
    w.lq_conv2_bias = ptr<__nv_bfloat16>("lq_proj_in.conv2.bias");
    w.lq_linear_weight = ptr<__nv_bfloat16>("lq_proj_in.linear.weight");
    w.lq_linear_bias = ptr<__nv_bfloat16>("lq_proj_in.linear.bias");
    w.lq_norm1_weight = ptr<__nv_bfloat16>("lq_proj_in.norm1.weight");
    w.lq_norm2_weight = ptr<__nv_bfloat16>("lq_proj_in.norm2.weight");
    w.text_embed0_weight = ptr<__nv_bfloat16>("text_embedding.0.weight");
    w.text_embed0_bias = ptr<__nv_bfloat16>("text_embedding.0.bias");
    w.text_embed2_weight = ptr<__nv_bfloat16>("text_embedding.2.weight");
    w.text_embed2_bias = ptr<__nv_bfloat16>("text_embedding.2.bias");
    w.time_embed0_weight = ptr<__nv_bfloat16>("time_embedding.0.weight");
    w.time_embed0_bias = ptr<__nv_bfloat16>("time_embedding.0.bias");
    w.time_embed2_weight = ptr<__nv_bfloat16>("time_embedding.2.weight");
    w.time_embed2_bias = ptr<__nv_bfloat16>("time_embedding.2.bias");
    w.time_proj_weight = ptr<__nv_bfloat16>("time_projection.1.weight");
    w.time_proj_bias = ptr<__nv_bfloat16>("time_projection.1.bias");
    w.positive_conditioning = ptr<__nv_bfloat16>("positive_conditioning");
    w.head_weight = ptr<__nv_bfloat16>("head.head.weight");
    w.head_bias = ptr<__nv_bfloat16>("head.head.bias");
    w.head_modulation = ptr<__nv_bfloat16>("head.modulation");

    const int dim = cfg_.dim();
    for (int i = 0; i < cfg_.num_layers; ++i) {
      const std::string stem = "blocks." + std::to_string(i) + ".";
      DitBlock& b = w.blocks[static_cast<std::size_t>(i)];
      bind_quant(b.self_q, stem + "self_attn.q", dim, dim);
      bind_quant(b.self_k, stem + "self_attn.k", dim, dim);
      bind_quant(b.self_v, stem + "self_attn.v", dim, dim);
      bind_quant(b.self_o, stem + "self_attn.o", dim, dim);
      bind_quant(b.cross_q, stem + "cross_attn.q", dim, dim);
      bind_quant(b.cross_k, stem + "cross_attn.k", dim, dim);
      bind_quant(b.cross_v, stem + "cross_attn.v", dim, dim);
      bind_quant(b.cross_o, stem + "cross_attn.o", dim, dim);
      bind_quant(b.ffn_up, stem + "ffn.0", cfg_.ffn_dim, dim);
      bind_quant(b.ffn_down, stem + "ffn.2", dim, cfg_.ffn_dim);

      b.self_norm_q = ptr<__nv_bfloat16>(stem + "self_attn.norm_q.weight");
      b.self_norm_k = ptr<__nv_bfloat16>(stem + "self_attn.norm_k.weight");
      b.cross_norm_q = ptr<__nv_bfloat16>(stem + "cross_attn.norm_q.weight");
      b.cross_norm_k = ptr<__nv_bfloat16>(stem + "cross_attn.norm_k.weight");
      b.modulation = ptr<__nv_bfloat16>(stem + "modulation");
      if (cfg_.cross_attn_norm) {
        b.norm3_weight = ptr<__nv_bfloat16>(stem + "norm3.weight");
        b.norm3_bias = ptr<__nv_bfloat16>(stem + "norm3.bias");
      }
    }

    w.payload_bytes = payload_bytes_;
    w.arena_bytes = w.arena.capacity();
    w.mapped_tensors = static_cast<int>(entries_.size());
    w.skipped_tensors = static_cast<int>(consumed_.size() - entries_.size());
  }

 private:
  void mark(const std::string& name) {
    if (!consumed_.insert(name).second) fail("tensor mapped twice: " + name);
  }

  void add(const std::string& name, const TensorView& view) {
    mark(name);
    index_.emplace(name, entries_.size());
    entries_.push_back({&view, 0});
  }

  const TensorView& add_bf16(const std::string& name, std::initializer_list<std::int64_t> shape) {
    const TensorView& view = tela::expect_tensor(file_, name, Dtype::bf16, shape);
    add(name, view);
    return view;
  }

  void add_quant_linear(const std::string& stem, int rows, int cols) {
    const TensorView& weight = tela::expect_tensor(file_, stem + ".weight", Dtype::i8, {rows, cols});
    const TensorView& scale = tela::expect_tensor(file_, stem + ".weight_scale", Dtype::f32, {rows, 1});
    const TensorView& bias = tela::expect_tensor(file_, stem + ".bias", Dtype::bf16, {rows});

    const TensorView& quant = file_.at(stem + ".comfy_quant");
    if (quant.dtype != Dtype::u8) fail(stem + ".comfy_quant is not U8");
    const std::string_view text(reinterpret_cast<const char*>(quant.data), quant.bytes);
    if (text != k_quant_text) {
      fail(stem + ".comfy_quant is \"" + std::string(text) + "\", expected \"" + std::string(k_quant_text) + "\"");
    }
    mark(stem + ".comfy_quant");

    add(stem + ".weight", weight);
    add(stem + ".weight_scale", scale);
    add(stem + ".bias", bias);
  }

  void bind_quant(tela::linear::Weight& w, const std::string& stem, int rows, int cols) const {
    w.codes = const_cast<void*>(static_cast<const void*>(ptr<std::int8_t>(stem + ".weight")));
    w.scale = const_cast<float*>(ptr<float>(stem + ".weight_scale"));
    w.bias = ptr<__nv_bfloat16>(stem + ".bias");
    w.rows = rows;
    w.cols = cols;
  }

  template <class T>
  T* ptr(const std::string& name) const {
    const auto it = index_.find(name);
    if (it == index_.end()) fail("internal: no entry for " + name);
    return reinterpret_cast<T*>(base_ + entries_[it->second].offset);
  }

  const Safetensors& file_;
  const DitConfig& cfg_;
  std::vector<Entry> entries_;
  std::unordered_map<std::string, std::size_t> index_;
  std::unordered_set<std::string> consumed_;
  std::byte* base_ = nullptr;
  std::size_t payload_bytes_ = 0;
};

}  // namespace

std::unique_ptr<DitWeights> load_dit_weights(const Safetensors& file, const DitConfig& cfg, cudaStream_t stream) {
  Loader loader(file, cfg);
  loader.collect();

  const std::size_t arena_bytes = loader.place();

  auto weights = std::make_unique<DitWeights>();
  loader.upload(weights->arena, arena_bytes, stream);
  loader.bind(*weights);
  return weights;
}

}  // namespace relay
