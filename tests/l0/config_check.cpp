// T2.1 验收：两个权重的 config 解析 + 缺字段/类型错误报错。
//
// 用法：config_check <dit_ckpt> <flash_ckpt>

#include "core/safetensors.h"
#include "models/relayvsr/config.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[config] %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

void expect_throws(const char* what, const std::function<void()>& fn, const std::string& needle) {
  try {
    fn();
    check(false, std::string(what) + " (expected throw)");
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    const bool hit = msg.find(needle) != std::string::npos;
    std::printf("[config] %-58s %s\n", what, hit ? "ok" : "FAIL");
    if (!hit) {
      ++failures;
      std::printf("         message: %s\n         expected to contain: %s\n", msg.c_str(), needle.c_str());
    }
  }
}

std::string json_escape(const std::string& text) {
  std::string out;
  for (const char ch : text) {
    if (ch == '"') out += "\\\"";
    else if (ch == '\\') out += "\\\\";
    else if (ch == '\n') out += "\\n";
    else out += ch;
  }
  return out;
}

// 最小的 safetensors：8 字节 header 长度 + JSON header + 4 字节数据。
void write_mini_safetensors(const std::filesystem::path& path, const std::string& config_json, bool with_config) {
  std::string header = "{\"__metadata__\": {";
  if (with_config) header += "\"config\": \"" + json_escape(config_json) + "\"";
  header += "}, \"x\": {\"dtype\": \"F32\", \"shape\": [1], \"data_offsets\": [0, 4]}}";

  const std::uint64_t size = header.size();
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(&size), sizeof(size));
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  const float one = 1.f;
  out.write(reinterpret_cast<const char*>(&one), sizeof(one));
}

std::string dit_config_json(bool drop_layers, bool bad_eps) {
  std::string json = "{\"patch_size\": [1, 2, 2], \"num_attention_heads\": 24, \"attention_head_dim\": 128, ";
  json += "\"in_channels\": 48, \"out_channels\": 48, \"text_dim\": 4096, \"freq_dim\": 256, ";
  json += "\"ffn_dim\": 14336, ";
  if (!drop_layers) json += "\"num_layers\": 30, ";
  json += "\"cross_attn_norm\": true, \"qk_norm\": \"rms_norm_across_heads\", ";
  json += bad_eps ? "\"eps\": \"not-a-number\", " : "\"eps\": 1e-06, ";
  json += "\"rope_max_seq_len\": 1024, \"lq_proj_hidden_dim1\": 768, \"lq_proj_hidden_dim2\": 3072, ";
  json += "\"spatial_window_size\": [22, 40], \"temporal_context_frames\": 4, \"upscale_factor\": 2}";
  return json;
}

void print_dit(const relay::DitConfig& c) {
  std::printf("[config] --- DitConfig ---\n");
  std::printf("  patch_size=[%d,%d,%d] heads=%d head_dim=%d dim=%d\n", c.patch_size[0], c.patch_size[1],
              c.patch_size[2], c.num_attention_heads, c.attention_head_dim, c.dim());
  std::printf("  in_channels=%d out_channels=%d head_out_dim=%d\n", c.in_channels, c.out_channels, c.head_out_dim());
  std::printf("  text_dim=%d text_len=%d freq_dim=%d ffn_dim=%d num_layers=%d\n", c.text_dim, c.text_len,
              c.freq_dim, c.ffn_dim, c.num_layers);
  std::printf("  cross_attn_norm=%d qk_norm=%s eps=%g rope_max_seq_len=%d\n", c.cross_attn_norm ? 1 : 0,
              c.qk_norm.c_str(), static_cast<double>(c.eps), c.rope_max_seq_len);
  std::printf("  lq_proj_hidden=[%d,%d] window=[%d,%d] temporal_ctx=%d upscale=%d latent_stride=%d\n",
              c.lq_proj_hidden_dim1, c.lq_proj_hidden_dim2, c.spatial_window_size[0], c.spatial_window_size[1],
              c.temporal_context_frames, c.upscale_factor, c.latent_stride());
  const auto axes = c.rope_axes();
  std::printf("  rope_axes=[%d,%d,%d]\n", axes[0], axes[1], axes[2]);
}

void print_flash(const relay::FlashConfig& c) {
  std::printf("[config] --- FlashConfig ---\n");
  std::printf("  upscale=%d latent_stride=%d condition_mode=%s rope_policy=%s\n", c.upscale_factor,
              c.latent_stride(), c.condition_mode.c_str(), c.temporal_rope_policy.c_str());
  std::printf("  dim=%d depth=%d head_dim=%d num_heads=%d kv_groups=%d hidden_dim=%d\n", c.dim, c.depth,
              c.head_dim, c.num_heads, c.kv_groups, c.hidden_dim);
  std::printf("  latent_channels=%d spatial_head_dim=%d residual_out=%d eps=%g\n", c.latent_channels,
              c.spatial_head_dim, c.residual_out, static_cast<double>(relay::FlashConfig::eps));
  std::printf("  lr_encoder_channels=[%d,%d,%d,%d]\n", c.lr_encoder_channels[0], c.lr_encoder_channels[1],
              c.lr_encoder_channels[2], c.lr_encoder_channels[3]);
  std::printf("  window video=[%d,%d] start=[%d,%d] end=[%d,%d] self=[%d,%d]\n", c.video_window_size[0],
              c.video_window_size[1], c.start_condition_window_size[0], c.start_condition_window_size[1],
              c.end_condition_window_size[0], c.end_condition_window_size[1], c.condition_self_window_size[0],
              c.condition_self_window_size[1]);
  const auto axes = c.rope_axes();
  std::printf("  rope_axes=[%d,%d,%d]\n", axes[0], axes[1], axes[2]);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: config_check <dit_ckpt> <flash_ckpt>\n");
    return 2;
  }

  // --- 真实权重 ---
  try {
    const tela::Safetensors dit(argv[1]);
    const relay::DitConfig c = relay::load_dit_config(dit);
    print_dit(c);
    check(c.dim() == 3072, "dit dim == 3072");
    check(c.text_len == 512, "dit text_len == 512");
    check(c.num_layers == 30, "dit num_layers == 30");
    check(c.latent_stride() == 8, "dit latent_stride == 8");
    check(c.head_out_dim() == 192, "dit head_out_dim == 192");
    const auto axes = c.rope_axes();
    check(axes[0] == 44 && axes[1] == 42 && axes[2] == 42, "dit rope_axes == [44,42,42]");
  } catch (const std::exception& e) {
    std::printf("[config] dit load threw: %s\n", e.what());
    ++failures;
  }

  try {
    const tela::Safetensors flash(argv[2]);
    const relay::FlashConfig c = relay::load_flash_config(flash);
    print_flash(c);
    check(c.dim == 512 && c.depth == 10, "flash dim == 512 && depth == 10");
    check(c.head_dim == 64 && c.num_heads == 8 && c.kv_groups == 2, "flash head_dim/heads/kv_groups");
    check(c.hidden_dim == 1408, "flash hidden_dim == 1408");
    check(c.latent_channels == 48, "flash latent_channels == 48");
    check(c.spatial_head_dim == 1024 && c.residual_out == 768, "flash spatial_head_dim/residual_out");
    check(c.lr_encoder_channels[0] == 64 && c.lr_encoder_channels[3] == 512, "flash lr_encoder_channels");
    check(c.latent_stride() == 8, "flash latent_stride == 8");
  } catch (const std::exception& e) {
    std::printf("[config] flash load threw: %s\n", e.what());
    ++failures;
  }

  // --- 错误路径 ---
  const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "relay_config_check.safetensors";

  write_mini_safetensors(tmp, dit_config_json(false, false), true);
  expect_throws(
      "missing tensor is reported",
      [&] {
        const tela::Safetensors f(tmp);
        relay::load_dit_config(f);
      },
      "missing tensor");

  write_mini_safetensors(tmp, dit_config_json(true, false), true);
  expect_throws(
      "missing config field is reported",
      [&] {
        const tela::Safetensors f(tmp);
        relay::load_dit_config(f);
      },
      "num_layers");

  write_mini_safetensors(tmp, dit_config_json(false, true), true);
  expect_throws(
      "wrong field type is reported",
      [&] {
        const tela::Safetensors f(tmp);
        relay::load_dit_config(f);
      },
      "eps");

  write_mini_safetensors(tmp, "{not json", true);
  expect_throws(
      "invalid config JSON is reported",
      [&] {
        const tela::Safetensors f(tmp);
        relay::load_dit_config(f);
      },
      "not valid JSON");

  write_mini_safetensors(tmp, "", false);
  expect_throws(
      "absent config metadata is reported",
      [&] {
        const tela::Safetensors f(tmp);
        relay::load_dit_config(f);
      },
      "no 'config'");

  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  std::printf("[config] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
