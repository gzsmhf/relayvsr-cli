#include "core/os.h"
#include "core/parse.h"
#include "models/relayvsr/pipeline.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

namespace fs = std::filesystem;

constexpr const char* kUsageLine =
    "usage: relayvsr --video <input.mp4> --out <output.mp4> [options]\n"
    "       relayvsr --batch <jobs.json> [options]";

constexpr const char* kHelpText =
    "RelayVSR 2x video upscaler (Wan DiT + Flash decoder)\n"
    "\n"
    "usage: relayvsr --video <input.mp4> --out <output.mp4> [options]\n"
    "       relayvsr --batch <jobs.json> [options]\n"
    "\n"
    "Reads an mp4, upscales it 2x with the RelayVSR model, and writes an mp4 that\n"
    "keeps the original frame rate and audio track.\n"
    "\n"
    "Required:\n"
    "  --video <path>      input video (single-clip mode)\n"
    "  --out <path>        output mp4 (single-clip mode)\n"
    "  --batch <path>      JSON batch manifest; mutually exclusive with --video/--out.\n"
    "                      Object with \"jobs\": [{\"video\":..., \"out\":...}, ...];\n"
    "                      optional detail/seed/frames/noise_file at top level or per job.\n"
    "                      Models are loaded once and kept resident for all jobs.\n"
    "\n"
    "Options:\n"
    "  --detail <0..1>     residual detail scale (default 1.0)\n"
    "  --frames <N>        process only the first N frames (default: all)\n"
    "  --seed <uint64>     deterministic noise seed (default 0)\n"
    "  --noise-file <path> raw FP32 N(0,1) noise tensor (overrides --seed)\n"
    "  --dit <path>        DiT checkpoint (default: $RELAY_DIT_CKPT, else\n"
    "                      $COMFYUI_ROOT/models/diffusion_models/\n"
    "                      relayvsr_x2_lightx2v_int8_convrot.safetensors)\n"
    "  --flash <path>      Flash checkpoint (default: $RELAY_FLASH_CKPT, else\n"
    "                      $COMFYUI_ROOT/models/vae/relayvsr_flash_vae_x2_fp32.safetensors)\n"
    "  --stop-on-error     batch mode: stop after the first failed job (default: continue)\n"
    "  --help, -h          show this help and exit\n";

class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct BatchJob {
  fs::path video;
  fs::path output;
  relay::PipelineOptions options;
};

struct CliOptions {
  bool help = false;
  bool batch_mode = false;
  bool stop_on_error = false;
  fs::path batch_manifest;
  fs::path video;
  fs::path output;
  fs::path dit;
  fs::path flash;
  float detail = 1.0f;
  std::uint64_t seed = 0;
  int frames = 0;  // 0 = all frames
  fs::path noise_file;
  std::vector<BatchJob> jobs;
};

bool starts_with(std::string_view text, std::string_view prefix) {
  return text.size() >= prefix.size() && text.substr(0, prefix.size()) == prefix;
}

fs::path env_path(const char* name) {
  const std::string raw = tela::os::env_var(name);
  const std::string_view trimmed = tela::parse::trim(raw);
  if (trimmed.empty()) return {};
  return tela::parse::path_from_utf8(trimmed);
}

fs::path default_dit_path() {
  if (const fs::path from_env = env_path("RELAY_DIT_CKPT"); !from_env.empty()) return from_env;
  const fs::path root = env_path("COMFYUI_ROOT");
  if (root.empty()) return {};
  return root / "models" / "diffusion_models" / "relayvsr_x2_lightx2v_int8_convrot.safetensors";
}

fs::path default_flash_path() {
  if (const fs::path from_env = env_path("RELAY_FLASH_CKPT"); !from_env.empty()) return from_env;
  const fs::path root = env_path("COMFYUI_ROOT");
  if (root.empty()) return {};
  return root / "models" / "vae" / "relayvsr_flash_vae_x2_fp32.safetensors";
}

float parse_detail(const std::string& text) {
  double value = 0.0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value, std::chars_format::general);
  if (ec != std::errc() || ptr != end || !std::isfinite(value) || value < 0.0 || value > 1.0) {
    throw UsageError("invalid value for --detail: '" + text + "' (expected a number in [0, 1])");
  }
  return static_cast<float>(value);
}
int parse_frames(const std::string& text) {
  if (text.empty() || text[0] == '-') {
    throw UsageError("invalid value for --frames: '" + text + "' (expected a positive integer)");
  }
  std::uint64_t value = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value, 10);
  if (ec != std::errc() || ptr != end || value == 0 || value > std::uint64_t(std::numeric_limits<int>::max())) {
    throw UsageError("invalid value for --frames: '" + text + "' (expected a positive integer)");
  }
  return static_cast<int>(value);
}

std::uint64_t parse_seed(const std::string& text) {
  if (text.empty() || text[0] == '-') {
    throw UsageError("invalid value for --seed: '" + text + "' (expected an unsigned 64-bit integer)");
  }
  std::uint64_t value = 0;
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value, 10);
  if (ec != std::errc() || ptr != end) {
    throw UsageError("invalid value for --seed: '" + text + "' (expected an unsigned 64-bit integer)");
  }
  return value;
}

using json = nlohmann::json;

fs::path resolve_manifest_path(const fs::path& base, const std::string& raw) {
  fs::path path = tela::parse::path_from_utf8(raw);
  if (path.is_relative()) path = base / path;
  return path.lexically_normal();
}

std::string manifest_label(const fs::path& manifest) {
  return "batch manifest " + tela::parse::utf8_from_path(manifest);
}

[[noreturn]] void fail_manifest(const fs::path& manifest, const std::string& message) {
  throw UsageError(manifest_label(manifest) + ": " + message);
}

void reject_unknown_keys(const json& object, const fs::path& manifest,
                         std::initializer_list<const char*> allowed, const std::string& where) {
  for (auto it = object.begin(); it != object.end(); ++it) {
    bool known = false;
    for (const char* key : allowed) {
      if (it.key() == key) {
        known = true;
        break;
      }
    }
    if (!known) fail_manifest(manifest, where + ": unknown field '" + it.key() + "'");
  }
}

float json_detail(const json& value, const fs::path& manifest, const std::string& where) {
  if (!value.is_number()) fail_manifest(manifest, where + ": expected a number in [0, 1]");
  const double d = value.get<double>();
  if (!std::isfinite(d) || d < 0.0 || d > 1.0) fail_manifest(manifest, where + ": expected a number in [0, 1]");
  return static_cast<float>(d);
}

int json_frames(const json& value, const fs::path& manifest, const std::string& where) {
  if (!value.is_number_integer()) fail_manifest(manifest, where + ": expected an integer >= 0");
  std::uint64_t v = 0;
  if (value.is_number_unsigned()) {
    v = value.get<std::uint64_t>();
  } else {
    const std::int64_t s = value.get<std::int64_t>();
    if (s < 0) fail_manifest(manifest, where + ": expected an integer >= 0");
    v = static_cast<std::uint64_t>(s);
  }
  if (v > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    fail_manifest(manifest, where + ": integer out of range");
  return static_cast<int>(v);
}

std::uint64_t json_seed(const json& value, const fs::path& manifest, const std::string& where) {
  if (!value.is_number_integer()) fail_manifest(manifest, where + ": expected an unsigned 64-bit integer");
  if (value.is_number_unsigned()) return value.get<std::uint64_t>();
  const std::int64_t s = value.get<std::int64_t>();
  if (s < 0) fail_manifest(manifest, where + ": expected an unsigned 64-bit integer");
  return static_cast<std::uint64_t>(s);
}

std::string json_string(const json& value, const fs::path& manifest, const std::string& where) {
  if (!value.is_string()) fail_manifest(manifest, where + ": expected a non-empty string");
  const std::string text = value.get<std::string>();
  if (text.empty()) fail_manifest(manifest, where + ": expected a non-empty string");
  return text;
}

struct ManifestDefaults {
  bool has_detail = false;
  float detail = 1.0f;
  bool has_seed = false;
  std::uint64_t seed = 0;
  bool has_frames = false;
  int frames = 0;
  bool has_noise = false;
  fs::path noise_file;
};

void parse_batch_manifest(CliOptions& opts, bool cli_detail, bool cli_seed, bool cli_frames, bool cli_noise) {
  const fs::path manifest = fs::absolute(opts.batch_manifest).lexically_normal();
  const fs::path base = manifest.parent_path();
  std::ifstream in(manifest, std::ios::binary);
  if (!in) fail_manifest(manifest, "cannot open file");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  json root;
  try {
    root = json::parse(text);
  } catch (const json::exception& e) {
    fail_manifest(manifest, std::string("invalid JSON: ") + e.what());
  }
  if (!root.is_object()) fail_manifest(manifest, "top-level value must be an object");
  reject_unknown_keys(root, manifest, {"jobs", "detail", "seed", "frames", "noise_file"}, "top-level");

  ManifestDefaults defs;
  if (root.contains("detail")) {
    defs.has_detail = true;
    defs.detail = json_detail(root.at("detail"), manifest, "detail");
  }
  if (root.contains("seed")) {
    defs.has_seed = true;
    defs.seed = json_seed(root.at("seed"), manifest, "seed");
  }
  if (root.contains("frames")) {
    defs.has_frames = true;
    defs.frames = json_frames(root.at("frames"), manifest, "frames");
  }
  if (root.contains("noise_file")) {
    defs.has_noise = true;
    defs.noise_file = resolve_manifest_path(base, json_string(root.at("noise_file"), manifest, "noise_file"));
  }

  const auto jobs_it = root.find("jobs");
  if (jobs_it == root.end()) fail_manifest(manifest, "missing required field 'jobs'");
  if (!jobs_it->is_array() || jobs_it->empty()) fail_manifest(manifest, "\"jobs\" must be a non-empty array");

  for (std::size_t i = 0; i < jobs_it->size(); ++i) {
    const std::string where = "jobs[" + std::to_string(i) + "]";
    const json& item = (*jobs_it)[i];
    if (!item.is_object()) fail_manifest(manifest, where + ": expected an object");
    reject_unknown_keys(item, manifest, {"video", "out", "detail", "seed", "frames", "noise_file"}, where);
    if (!item.contains("video")) fail_manifest(manifest, where + ": missing field 'video'");
    if (!item.contains("out")) fail_manifest(manifest, where + ": missing field 'out'");

    BatchJob job;
    job.video = resolve_manifest_path(base, json_string(item.at("video"), manifest, where + ".video"));
    job.output = resolve_manifest_path(base, json_string(item.at("out"), manifest, where + ".out"));
    job.options.detail = cli_detail ? opts.detail : (defs.has_detail ? defs.detail : 1.0f);
    job.options.seed = cli_seed ? opts.seed : (defs.has_seed ? defs.seed : 0);
    job.options.max_frames = cli_frames ? opts.frames : (defs.has_frames ? defs.frames : 0);
    if (item.contains("detail"))
      job.options.detail = json_detail(item.at("detail"), manifest, where + ".detail");
    if (item.contains("seed")) job.options.seed = json_seed(item.at("seed"), manifest, where + ".seed");
    if (item.contains("frames")) job.options.max_frames = json_frames(item.at("frames"), manifest, where + ".frames");
    if (item.contains("noise_file")) {
      job.options.noise_file =
          resolve_manifest_path(base, json_string(item.at("noise_file"), manifest, where + ".noise_file"));
    } else if (cli_noise) {
      job.options.noise_file = opts.noise_file;
    } else if (defs.has_noise) {
      job.options.noise_file = defs.noise_file;
    }
    opts.jobs.push_back(std::move(job));
  }
}

CliOptions parse_cli(const std::vector<std::string>& argv) {
  CliOptions opts;
  bool has_video = false, has_out = false, has_detail = false, has_frames = false, has_seed = false;
  bool has_dit = false, has_flash = false, has_noise = false;
  bool has_batch = false, has_stop = false;

  auto require_value = [&](const std::string& name, bool has_inline, const std::string& inline_value,
                           std::size_t& i) -> std::string {
    std::string value;
    if (has_inline) {
      value = inline_value;
    } else {
      if (i + 1 >= argv.size() || starts_with(argv[i + 1], "--")) {
        throw UsageError("option '" + name + "' requires a value");
      }
      value = argv[++i];
    }
    if (value.empty()) throw UsageError("option '" + name + "' requires a non-empty value");
    return value;
  };

  for (std::size_t i = 1; i < argv.size(); ++i) {
    const std::string& arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      opts.help = true;
      return opts;
    }
    if (!starts_with(arg, "--")) {
      if (!arg.empty() && arg[0] == '-') throw UsageError("unknown option '" + arg + "'");
      throw UsageError("unexpected positional argument '" + arg + "'");
    }

    const std::size_t eq = arg.find('=');
    const std::string name = eq == std::string::npos ? arg : arg.substr(0, eq);
    const bool has_inline = eq != std::string::npos;
    const std::string inline_value = has_inline ? arg.substr(eq + 1) : std::string();

    auto mark_once = [&](const char* option, bool& seen) {
      if (seen) throw UsageError("option '" + std::string(option) + "' specified more than once");
      seen = true;
    };

    if (name == "--video") {
      mark_once("--video", has_video);
      opts.video = tela::parse::path_from_utf8(require_value(name, has_inline, inline_value, i));
    } else if (name == "--out") {
      mark_once("--out", has_out);
      opts.output = tela::parse::path_from_utf8(require_value(name, has_inline, inline_value, i));
    } else if (name == "--detail") {
      mark_once("--detail", has_detail);
      opts.detail = parse_detail(require_value(name, has_inline, inline_value, i));
    } else if (name == "--frames") {
      mark_once("--frames", has_frames);
      opts.frames = parse_frames(require_value(name, has_inline, inline_value, i));
    } else if (name == "--seed") {
      mark_once("--seed", has_seed);
      opts.seed = parse_seed(require_value(name, has_inline, inline_value, i));
    } else if (name == "--noise-file") {
      mark_once("--noise-file", has_noise);
      opts.noise_file = tela::parse::path_from_utf8(require_value(name, has_inline, inline_value, i));
    } else if (name == "--dit") {
      mark_once("--dit", has_dit);
      opts.dit = tela::parse::path_from_utf8(require_value(name, has_inline, inline_value, i));
    } else if (name == "--flash") {
      mark_once("--flash", has_flash);
      opts.flash = tela::parse::path_from_utf8(require_value(name, has_inline, inline_value, i));
    } else if (name == "--batch") {
      mark_once("--batch", has_batch);
      opts.batch_manifest = tela::parse::path_from_utf8(require_value(name, has_inline, inline_value, i));
    } else if (name == "--stop-on-error") {
      if (has_inline) throw UsageError("option '--stop-on-error' does not take a value");
      mark_once("--stop-on-error", has_stop);
      opts.stop_on_error = true;
    } else {
      throw UsageError("unknown option '" + name + "'");
    }
  }

  if (has_batch) {
    opts.batch_mode = true;
    if (has_video || has_out) throw UsageError("--batch cannot be combined with --video or --out");
    if (!has_dit) opts.dit = default_dit_path();
    if (!has_flash) opts.flash = default_flash_path();
    parse_batch_manifest(opts, has_detail, has_seed, has_frames, has_noise);
    return opts;
  }
  if (has_stop) throw UsageError("option '--stop-on-error' requires --batch");
  if (!has_video && !has_out) throw UsageError("missing required options: --video and --out");
  if (!has_video) throw UsageError("missing required option '--video'");
  if (!has_out) throw UsageError("missing required option '--out'");
  if (!has_dit) opts.dit = default_dit_path();
  if (!has_flash) opts.flash = default_flash_path();
  return opts;
}

std::string path_utf8(const fs::path& path) { return tela::parse::utf8_from_path(path); }

void check_file(const fs::path& path, const char* role, const char* override_hint) {
  if (path.empty()) {
    std::string message = std::string(role) + " not specified";
    if (override_hint != nullptr) message += std::string(" (") + override_hint + ")";
    throw std::runtime_error(message);
  }
  if (fs::exists(path)) return;
  std::string message = std::string(role) + " not found: " + path_utf8(path);
  if (override_hint != nullptr) message += std::string(" (") + override_hint + ")";
  throw std::runtime_error(message);
}

void print_clip_result(const relay::PipelineStats& stats, const fs::path& output) {
  std::printf("[relayvsr] %d frame(s): %dx%d -> %dx%d, fps %d/%d, keyframes %d\n", stats.output_frames,
              stats.input_width, stats.input_height, stats.output_width, stats.output_height, stats.fps_num,
              stats.fps_den, stats.keyframes);
  std::printf("[relayvsr] timings: read %.1f ms, stage A %.1f ms, stage B %.1f ms (decode+write %.1f ms), write %.1f ms\n",
              stats.read_ms, stats.stage_a_ms, stats.stage_b_ms, stats.decode_ms, stats.write_ms);
  if (stats.peak_vram_bytes > 0)
    std::printf("[relayvsr] peak vram (sampled): %.1f MiB\n", double(stats.peak_vram_bytes) / 1048576.0);
  std::printf("[relayvsr] wrote %s\n", path_utf8(output).c_str());
}

int run_cli(const CliOptions& opts) {
  check_file(opts.video, "input video", nullptr);
  check_file(opts.dit, "DiT checkpoint", "use --dit, RELAY_DIT_CKPT, or COMFYUI_ROOT");
  check_file(opts.flash, "Flash checkpoint", "use --flash, RELAY_FLASH_CKPT, or COMFYUI_ROOT");
  if (!opts.noise_file.empty()) check_file(opts.noise_file, "noise file", nullptr);

  relay::PipelineOptions pipeline_opts;
  pipeline_opts.detail = opts.detail;
  pipeline_opts.seed = opts.seed;
  pipeline_opts.max_frames = opts.frames;
  pipeline_opts.noise_file = opts.noise_file;
  const relay::PipelineStats stats =
      relay::run_pipeline(opts.video, opts.output, opts.dit, opts.flash, pipeline_opts);
  print_clip_result(stats, opts.output);
  return 0;
}

int run_batch_cli(const CliOptions& opts) {
  check_file(opts.dit, "DiT checkpoint", "use --dit, RELAY_DIT_CKPT, or COMFYUI_ROOT");
  check_file(opts.flash, "Flash checkpoint", "use --flash, RELAY_FLASH_CKPT, or COMFYUI_ROOT");
  if (!opts.noise_file.empty()) check_file(opts.noise_file, "noise file", nullptr);

  const std::size_t total = opts.jobs.size();
  std::size_t ok = 0;
  std::size_t failed = 0;
  std::unique_ptr<relay::PipelineSession> session;

  for (std::size_t i = 0; i < total; ++i) {
    const BatchJob& job = opts.jobs[i];
    try {
      check_file(job.video, "input video", nullptr);
      if (!job.options.noise_file.empty()) check_file(job.options.noise_file, "noise file", nullptr);

      if (!session) {
        try {
          session = std::make_unique<relay::PipelineSession>(opts.dit, opts.flash);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "relayvsr: error: model load failed: %s\n", e.what());
          return 1;
        }
        std::printf("[relay:batch] models_loaded dit_load_ms=%.1f flash_load_ms=%.1f dit_mib=%.1f flash_mib=%.1f\n",
                    session->dit_load_ms(), session->flash_load_ms(),
                    double(session->dit_weight_bytes()) / 1048576.0,
                    double(session->flash_weight_bytes()) / 1048576.0);
        std::fflush(stdout);
      }

      std::printf("[relay:batch] job=%zu/%zu status=running video=%s out=%s\n", i + 1, total,
                  path_utf8(job.video).c_str(), path_utf8(job.output).c_str());
      std::fflush(stdout);
      const relay::PipelineStats stats = session->run(job.video, job.output, job.options);
      print_clip_result(stats, job.output);
      std::printf("[relay:batch] job=%zu/%zu status=ok total_ms=%.1f\n", i + 1, total, stats.total_ms);
      std::fflush(stdout);
      ++ok;
    } catch (const std::exception& e) {
      ++failed;
      std::fprintf(stderr, "[relay:batch] job=%zu/%zu status=failed error=%s\n", i + 1, total, e.what());
      if (opts.stop_on_error) break;
    } catch (...) {
      ++failed;
      std::fprintf(stderr, "[relay:batch] job=%zu/%zu status=failed error=unknown failure\n", i + 1, total);
      if (opts.stop_on_error) break;
    }
  }

  const std::size_t not_run = total - ok - failed;
  std::printf("[relay:batch] summary jobs=%zu ok=%zu failed=%zu not_run=%zu\n", total, ok, failed, not_run);
  std::fflush(stdout);
  return (failed == 0 && ok == total) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> args = tela::os::command_line_args(argc, argv);
  CliOptions opts;
  try {
    opts = parse_cli(args);
  } catch (const UsageError& e) {
    std::fprintf(stderr, "relayvsr: error: %s\n", e.what());
    std::fprintf(stderr, "%s\n", kUsageLine);
    std::fprintf(stderr, "Try 'relayvsr --help' for more information.\n");
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "relayvsr: error: %s\n", e.what());
    return 1;
  }

  if (opts.help) {
    std::fputs(kHelpText, stdout);
    return 0;
  }

  try {
    return opts.batch_mode ? run_batch_cli(opts) : run_cli(opts);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "relayvsr: error: %s\n", e.what());
    return 1;
  } catch (...) {
    std::fprintf(stderr, "relayvsr: error: unknown failure\n");
    return 1;
  }
}
