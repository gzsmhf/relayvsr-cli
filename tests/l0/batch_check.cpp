// T9.1 验收：单进程 batch（模型常驻）CLI 行为、结果一致性与失败隔离。
//
// 用法：batch_check <dit_ckpt> <flash_ckpt> <work_dir>

#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[batch] %-68s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

std::size_t count_occurrences(const std::string& text, const std::string& needle) {
  std::size_t count = 0;
  for (std::size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos; pos += needle.size()) ++count;
  return count;
}

struct RunResult {
  int exit_code = -1;
  std::string output;
};

fs::path cli_exe() {
  return tela::os::executable_dir() / (tela::os::k_is_windows ? "relayvsr.exe" : "relayvsr");
}

RunResult run_cli(const std::vector<std::string>& args) {
  std::vector<std::string> cmd;
  cmd.push_back(tela::parse::utf8_from_path(cli_exe()));
  cmd.insert(cmd.end(), args.begin(), args.end());
  tela::os::Process process(cmd, false, true, true);
  const std::vector<std::uint8_t> raw = process.read_all();
  RunResult result;
  result.exit_code = process.finish();
  result.output.assign(raw.begin(), raw.end());
  return result;
}

RunResult expect_usage(const std::string& name, const std::vector<std::string>& args,
                       const std::vector<std::string>& expected) {
  const RunResult r = run_cli(args);
  check(r.exit_code == 2, name + ": exit code 2");
  check(contains(r.output, "relayvsr: error:"), name + ": error prefix");
  for (const std::string& text : expected) check(contains(r.output, text), name + ": mentions '" + text + "'");
  if (r.exit_code != 2) std::printf("[batch]   output: %s\n", r.output.c_str());
  return r;
}

std::string ffmpeg_bin() {
  for (const char* name : {"TELA_FFMPEG", "RELAY_FFMPEG"}) {
    const std::string value = tela::os::env_var(name);
    if (!value.empty()) return value;
  }
  return "ffmpeg";
}

void run_ffmpeg(const std::vector<std::string>& args) {
  std::vector<std::string> cmd(1, ffmpeg_bin());
  cmd.insert(cmd.end(), args.begin(), args.end());
  tela::os::Process process(cmd, false, true, true);
  const std::vector<std::uint8_t> raw = process.read_all();
  const int rc = process.finish();
  if (rc != 0) {
    throw std::runtime_error("ffmpeg failed (status " + std::to_string(rc) + "): " +
                             std::string(raw.begin(), raw.end()));
  }
}

void make_clip(const fs::path& path, int width, int height, const char* duration, bool with_audio) {
  std::vector<std::string> args = {"-v", "error", "-y", "-f", "lavfi", "-i",
                                   "testsrc2=size=" + std::to_string(width) + "x" + std::to_string(height) +
                                       ":rate=24:duration=" + duration};
  if (with_audio) {
    args.insert(args.end(), {"-f", "lavfi", "-i",
                             std::string("sine=frequency=440:sample_rate=32000:duration=") + duration});
  }
  args.insert(args.end(), {"-c:v", "libx264", "-pix_fmt", "yuv420p"});
  if (with_audio) args.insert(args.end(), {"-c:a", "aac", "-ac", "2", "-b:a", "64k", "-shortest"});
  args.push_back(tela::parse::utf8_from_path(path));
  run_ffmpeg(args);
}

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + tela::parse::utf8_from_path(path));
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::vector<char> read_bytes(const fs::path& path) {
  const std::string text = read_text(path);
  return std::vector<char>(text.begin(), text.end());
}

void write_json(const fs::path& path, const json& value) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + tela::parse::utf8_from_path(path));
  out << value.dump(2);
}

std::string path_arg(const fs::path& path) { return tela::parse::utf8_from_path(path); }

}  // namespace

int run(const std::vector<std::string>& args);

int main(int argc, char** argv) {
  try {
    return run(tela::os::command_line_args(argc, argv));
  } catch (const std::exception& e) {
    std::printf("[batch] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(const std::vector<std::string>& args) {
  if (args.size() < 4) {
    std::printf("usage: batch_check <dit_ckpt> <flash_ckpt> <work_dir>\n");
    return 2;
  }
  const std::string dit = args[1];
  const std::string flash = args[2];
  const fs::path work = tela::parse::path_from_utf8(args[3]);
  fs::create_directories(work);
  check(fs::exists(cli_exe()), "relayvsr executable exists next to batch_check");

  // 1) help 列出 batch 选项。
  {
    const RunResult r = run_cli({"--help"});
    check(r.exit_code == 0, "help: exit code 0");
    check(contains(r.output, "--batch <path>") && contains(r.output, "--stop-on-error"),
          "help: lists --batch and --stop-on-error");
  }

  // 2) 解析期错误（exit 2），不加载模型。
  {
    const fs::path missing = work / "no_such_manifest.json";
    const fs::path invalid = work / "invalid.json";
    {
      std::ofstream out(invalid, std::ios::binary);
      out << "{ not json";
    }
    const fs::path empty_jobs = work / "empty_jobs.json";
    write_json(empty_jobs, json{{"jobs", json::array()}});
    const fs::path missing_out = work / "missing_out.json";
    write_json(missing_out, json{{"jobs", json::array({json{{"video", "a.mp4"}}})}});
    const fs::path unknown = work / "unknown_field.json";
    write_json(unknown, json{{"jobs", json::array({json{{"video", "a.mp4"}, {"out", "x.mp4"}, {"bogus", 1}}})}});
    const fs::path bad_detail = work / "bad_detail.json";
    write_json(bad_detail,
               json{{"detail", 1.5}, {"jobs", json::array({json{{"video", "a.mp4"}, {"out", "x.mp4"}}})}});
    const fs::path bad_frames = work / "bad_frames.json";
    write_json(bad_frames,
               json{{"jobs", json::array({json{{"video", "a.mp4"}, {"out", "x.mp4"}, {"frames", -1}}})}});

    expect_usage("batch + --video", {"--batch", path_arg(missing), "--video", "a.mp4", "--out", "x.mp4"},
                 {"cannot be combined with --video or --out"});
    expect_usage("--stop-on-error without --batch", {"--video", "a.mp4", "--out", "x.mp4", "--stop-on-error"},
                 {"requires --batch"});
    expect_usage("missing manifest", {"--batch", path_arg(missing)}, {"cannot open file"});
    expect_usage("invalid manifest JSON", {"--batch", path_arg(invalid)}, {"invalid JSON"});
    expect_usage("empty jobs", {"--batch", path_arg(empty_jobs)}, {"non-empty array"});
    expect_usage("job missing out", {"--batch", path_arg(missing_out)}, {"missing field 'out'"});
    expect_usage("unknown job field", {"--batch", path_arg(unknown)}, {"unknown field 'bogus'"});
    expect_usage("bad manifest detail", {"--batch", path_arg(bad_detail)}, {"number in [0, 1]"});
    expect_usage("bad job frames", {"--batch", path_arg(bad_frames)}, {"integer >= 0"});
  }

  // 3) 两片不同分辨率/帧数的真实 batch 运行，输出必须与单视频模式逐字节一致。
  const fs::path a = work / "a.mp4";
  const fs::path b = work / "b.mp4";
  make_clip(a, 96, 64, "0.21", true);
  make_clip(b, 64, 48, "0.17", false);
  const std::string a_s = path_arg(a);
  const std::string b_s = path_arg(b);

  const fs::path single_a = work / "single_a.mp4";
  const fs::path single_b = work / "single_b.mp4";
  {
    const RunResult ra = run_cli({"--video", a_s, "--out", path_arg(single_a), "--detail", "0.5", "--seed", "42",
                                  "--frames", "3", "--dit", dit, "--flash", flash});
    check(ra.exit_code == 0, "single A: exit code 0");
    const RunResult rb = run_cli({"--video", b_s, "--out", path_arg(single_b), "--detail", "0.25", "--seed", "5",
                                  "--frames", "2", "--dit", dit, "--flash", flash});
    check(rb.exit_code == 0, "single B: exit code 0");
    if (ra.exit_code != 0) std::printf("[batch]   output: %s\n", ra.output.c_str());
    if (rb.exit_code != 0) std::printf("[batch]   output: %s\n", rb.output.c_str());
  }

  const fs::path manifest = work / "jobs.json";
  write_json(manifest,
             json{{"detail", 0.25},
                  {"seed", 5},
                  {"frames", 2},
                  {"jobs", json::array({json{{"video", "a.mp4"},
                                             {"out", "batch_out/a.mp4"},
                                             {"detail", 0.5},
                                             {"seed", 42},
                                             {"frames", 3}},
                                        json{{"video", "b.mp4"}, {"out", "batch_out/b.mp4"}}})}});
  const fs::path batch_a = work / "batch_out" / "a.mp4";
  const fs::path batch_b = work / "batch_out" / "b.mp4";
  {
    const RunResult r = run_cli({"--batch", path_arg(manifest), "--dit", dit, "--flash", flash});
    check(r.exit_code == 0, "batch 2 clips: exit code 0");
    check(count_occurrences(r.output, "[relay:batch] models_loaded") == 1,
          "batch 2 clips: models_loaded printed exactly once");
    check(count_occurrences(r.output, "[relay:perf]") == 2, "batch 2 clips: two [relay:perf] lines");
    check(contains(r.output, "job=1/2 status=ok") && contains(r.output, "job=2/2 status=ok"),
          "batch 2 clips: both jobs report ok");
    check(contains(r.output, "[relay:batch] summary jobs=2 ok=2 failed=0 not_run=0"),
          "batch 2 clips: summary ok=2");
    if (r.exit_code != 0) std::printf("[batch]   output: %s\n", r.output.c_str());
  }
  check(fs::exists(batch_a) && fs::exists(batch_b), "batch 2 clips: both outputs exist");
  if (fs::exists(batch_a) && fs::exists(single_a)) {
    const auto lhs = read_bytes(batch_a);
    const auto rhs = read_bytes(single_a);
    check(lhs == rhs, "batch job A output byte-identical to single-clip mode (job overrides)");
  }
  if (fs::exists(batch_b) && fs::exists(single_b)) {
    const auto lhs = read_bytes(batch_b);
    const auto rhs = read_bytes(single_b);
    check(lhs == rhs, "batch job B output byte-identical to single-clip mode (manifest defaults)");
  }
  if (fs::exists(batch_a)) {
    const relay::media::Clip out = relay::media::read_clip(batch_a);
    check(out.count == 3 && out.width == 192 && out.height == 128, "batch job A: 3 frames at 192x128");
    check(out.has_audio && out.audio_codec == "aac", "batch job A: audio preserved");
  } else {
    check(false, "batch job A output exists");
  }
  if (fs::exists(batch_b)) {
    const relay::media::Clip out = relay::media::read_clip(batch_b);
    check(out.count == 2 && out.width == 128 && out.height == 96, "batch job B: 2 frames at 128x96");
    check(!out.has_audio, "batch job B: continues without audio");
  } else {
    check(false, "batch job B output exists");
  }

  // 4) 失败隔离：默认继续下一片；--stop-on-error 立即停止。
  {
    const fs::path continue_manifest = work / "continue_jobs.json";
    write_json(continue_manifest,
               json{{"detail", 0.25},
                    {"seed", 5},
                    {"jobs", json::array({json{{"video", "missing_input.mp4"}, {"out", "batch_out/missing.mp4"}},
                                          json{{"video", "b.mp4"},
                                               {"out", "batch_out/b_continue.mp4"},
                                               {"frames", 2}}})}});
    const RunResult r = run_cli({"--batch", path_arg(continue_manifest), "--dit", dit, "--flash", flash});
    check(r.exit_code == 1, "continue-on-error: exit code 1");
    check(contains(r.output, "job=1/2 status=failed") && contains(r.output, "job=2/2 status=ok"),
          "continue-on-error: job 1 fails, job 2 still runs");
    check(contains(r.output, "[relay:batch] summary jobs=2 ok=1 failed=1 not_run=0"),
          "continue-on-error: summary ok=1 failed=1");
    check(count_occurrences(r.output, "[relay:batch] models_loaded") == 1,
          "continue-on-error: models loaded once for the runnable job");
    check(fs::exists(work / "batch_out" / "b_continue.mp4"), "continue-on-error: job 2 output exists");
    if (r.exit_code != 1) std::printf("[batch]   output: %s\n", r.output.c_str());
  }
  {
    const fs::path stop_manifest = work / "stop_jobs.json";
    write_json(stop_manifest,
               json{{"jobs", json::array({json{{"video", "missing_input.mp4"}, {"out", "batch_out/missing2.mp4"}},
                                          json{{"video", "b.mp4"}, {"out", "batch_out/b_stop.mp4"}}})}});
    const RunResult r = run_cli(
        {"--batch", path_arg(stop_manifest), "--stop-on-error", "--dit", dit, "--flash", flash});
    check(r.exit_code == 1, "stop-on-error: exit code 1");
    check(contains(r.output, "job=1/2 status=failed") && contains(r.output, "not_run=1"),
          "stop-on-error: stops before job 2");
    check(!contains(r.output, "models_loaded"), "stop-on-error: no model loaded before first failure");
    check(!fs::exists(work / "batch_out" / "b_stop.mp4"), "stop-on-error: job 2 output not created");
    if (r.exit_code != 1) std::printf("[batch]   output: %s\n", r.output.c_str());
  }

  std::printf("[batch] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
