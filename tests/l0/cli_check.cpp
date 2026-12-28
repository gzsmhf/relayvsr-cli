// T7.3 验收：relayvsr CLI 的参数校验、错误信息与真实运行。
//
// 用法：cli_check <dit_ckpt> <flash_ckpt> <work_dir>
//   通过子进程调用 build/relayvsr（由 tela::os::executable_dir 定位），验证：
//     - --help / -h
//     - 必填项、未知选项、缺值、重复选项、非法 detail/frames/seed 的退出码与错误文本
//     - 缺失输入 / 模型权重时的运行期错误信息
//     - 合法 --video/--out/--detail/--frames/--seed 的完整运行（2 帧、2×、保留 fps/音轨）

#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[cli] %-66s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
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

RunResult run_cli_expect_usage(const std::string& name, const std::vector<std::string>& args,
                               const std::vector<std::string>& expected) {
  const RunResult r = run_cli(args);
  check(r.exit_code == 2, name + ": exit code 2");
  check(contains(r.output, "relayvsr: error:"), name + ": error prefix on stderr");
  check(contains(r.output, "usage: relayvsr"), name + ": usage hint");
  for (const std::string& text : expected) check(contains(r.output, text), name + ": mentions '" + text + "'");
  if (r.exit_code != 2 || !contains(r.output, "relayvsr: error:"))
    std::printf("[cli]   output: %s\n", r.output.c_str());
  return r;
}

RunResult run_cli_expect_runtime(const std::string& name, const std::vector<std::string>& args,
                                 const std::vector<std::string>& expected) {
  const RunResult r = run_cli(args);
  check(r.exit_code == 1, name + ": exit code 1");
  check(contains(r.output, "relayvsr: error:"), name + ": error prefix on stderr");
  for (const std::string& text : expected) check(contains(r.output, text), name + ": mentions '" + text + "'");
  if (r.exit_code != 1 || !contains(r.output, "relayvsr: error:"))
    std::printf("[cli]   output: %s\n", r.output.c_str());
  return r;
}

std::string ffmpeg_bin() {
  for (const char* name : {"TELA_FFMPEG", "RELAY_FFMPEG"}) {
    const std::string value = tela::os::env_var(name);
    if (!value.empty()) return value;
  }
  return "ffmpeg";
}

void make_fixture(const fs::path& input) {
  const std::vector<std::string> args = {ffmpeg_bin(),
                                         "-v",
                                         "error",
                                         "-y",
                                         "-f",
                                         "lavfi",
                                         "-i",
                                         "testsrc2=size=96x64:rate=24:duration=0.25",
                                         "-f",
                                         "lavfi",
                                         "-i",
                                         "sine=frequency=440:sample_rate=32000:duration=0.25",
                                         "-c:v",
                                         "libx264",
                                         "-pix_fmt",
                                         "yuv420p",
                                         "-c:a",
                                         "aac",
                                         "-ac",
                                         "2",
                                         "-b:a",
                                         "64k",
                                         "-shortest",
                                         tela::parse::utf8_from_path(input)};
  tela::os::Process process(args, false, true, true);
  const std::vector<std::uint8_t> raw = process.read_all();
  const int rc = process.finish();
  if (rc != 0) {
    throw std::runtime_error("fixture ffmpeg failed (status " + std::to_string(rc) + "): " +
                             std::string(raw.begin(), raw.end()));
  }
}

}  // namespace

int run(const std::vector<std::string>& args);

int main(int argc, char** argv) {
  try {
    return run(tela::os::command_line_args(argc, argv));
  } catch (const std::exception& e) {
    std::printf("[cli] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(const std::vector<std::string>& args) {
  if (args.size() < 4) {
    std::printf("usage: cli_check <dit_ckpt> <flash_ckpt> <work_dir>\n");
    return 2;
  }
  const std::string dit = args[1];
  const std::string flash = args[2];
  const fs::path work = tela::parse::path_from_utf8(args[3]);
  fs::create_directories(work);

  const fs::path exe = cli_exe();
  check(fs::exists(exe), "relayvsr executable exists next to cli_check");

  // 1) help / -h
  {
    for (const char* flag : {"--help", "-h"}) {
      const RunResult r = run_cli({flag});
      check(r.exit_code == 0, std::string(flag) + ": exit code 0");
      check(contains(r.output, "usage: relayvsr --video"), std::string(flag) + ": usage line");
      for (const char* opt : {"--video", "--out", "--detail", "--frames", "--seed", "--noise-file", "--dit", "--flash"}) {
        check(contains(r.output, opt), std::string(flag) + ": lists " + opt);
      }
      check(!contains(r.output, "relayvsr: error:"), std::string(flag) + ": no error text");
    }
  }

  const fs::path input = work / "cli_input.mp4";
  const fs::path output = work / "cli_output.mp4";
  const std::string in_s = tela::parse::utf8_from_path(input);
  const std::string out_s = tela::parse::utf8_from_path(output);

  // 2) 用法错误（解析期，exit 2）
  run_cli_expect_usage("no arguments", {}, {"missing required options", "--video", "--out"});
  run_cli_expect_usage("missing --out", {"--video", in_s}, {"missing required option '--out'"});
  run_cli_expect_usage("missing --video", {"--out", out_s}, {"missing required option '--video'"});
  run_cli_expect_usage("unknown option", {"--bogus"}, {"unknown option '--bogus'"});
  run_cli_expect_usage("unexpected positional", {"input.mp4"}, {"unexpected positional argument 'input.mp4'"});
  run_cli_expect_usage("missing value", {"--video"}, {"option '--video' requires a value"});
  run_cli_expect_usage("empty inline value", {"--video="}, {"option '--video' requires a non-empty value"});
  run_cli_expect_usage("missing value before option", {"--video", "--out", out_s},
                       {"option '--video' requires a value"});
  run_cli_expect_usage("duplicate option",
                       {"--video", in_s, "--out", out_s, "--detail", "0.5", "--detail", "0.6"},
                       {"option '--detail' specified more than once"});

  for (const char* bad : {"abc", "1.5", "-0.01", "nan", "0.5x"}) {
    run_cli_expect_usage(std::string("invalid --detail ") + bad,
                         {"--video", in_s, "--out", out_s, "--detail", bad},
                         {std::string("invalid value for --detail: '") + bad + "'"});
  }
  for (const char* bad : {"0", "-1", "1.5", "abc", "99999999999999999999"}) {
    run_cli_expect_usage(std::string("invalid --frames ") + bad,
                         {"--video", in_s, "--out", out_s, "--frames", bad},
                         {std::string("invalid value for --frames: '") + bad + "'"});
  }
  for (const char* bad : {"-1", "abc", "18446744073709551616"}) {
    run_cli_expect_usage(std::string("invalid --seed ") + bad,
                         {"--video", in_s, "--out", out_s, "--seed", bad},
                         {std::string("invalid value for --seed: '") + bad + "'"});
  }

  // 3) 运行期错误（exit 1）
  make_fixture(input);
  const fs::path missing_input = work / "does_not_exist.mp4";
  run_cli_expect_runtime("missing input video",
                         {"--video", tela::parse::utf8_from_path(missing_input), "--out", out_s, "--dit", dit,
                          "--flash", flash},
                         {"input video not found", "does_not_exist.mp4"});
  const fs::path missing_dit = work / "missing_dit.safetensors";
  run_cli_expect_runtime("missing DiT checkpoint",
                         {"--video", in_s, "--out", out_s, "--dit", tela::parse::utf8_from_path(missing_dit),
                          "--flash", flash},
                         {"DiT checkpoint not found", "missing_dit.safetensors", "RELAY_DIT_CKPT"});
  const fs::path missing_flash = work / "missing_flash.safetensors";
  run_cli_expect_runtime("missing Flash checkpoint",
                         {"--video", in_s, "--out", out_s, "--dit", dit, "--flash",
                          tela::parse::utf8_from_path(missing_flash)},
                         {"Flash checkpoint not found", "missing_flash.safetensors", "RELAY_FLASH_CKPT"});
  const fs::path missing_noise = work / "missing_noise.bin";
  run_cli_expect_runtime("missing noise file",
                         {"--video", in_s, "--out", out_s, "--noise-file", tela::parse::utf8_from_path(missing_noise),
                          "--dit", dit, "--flash", flash},
                         {"noise file not found", "missing_noise.bin"});

  // 4) 合法参数完整运行：--video / --out / --detail / --frames / --seed 全部走通。
  const fs::path output_cli = work / "cli_output.mp4";
  const std::string out_cli_s = tela::parse::utf8_from_path(output_cli);
  const RunResult ok =
      run_cli({"--video", in_s, "--out", out_cli_s, "--detail", "0.5", "--frames", "2", "--seed", "42", "--dit",
               dit, "--flash", flash});
  check(ok.exit_code == 0, "valid run: exit code 0");
  check(contains(ok.output, "2 frame(s): 96x64 -> 192x128"), "valid run: prints 2 frames and 2x size");
  check(contains(ok.output, "wrote "), "valid run: prints output path");
  if (ok.exit_code != 0) std::printf("[cli]   output: %s\n", ok.output.c_str());

  if (fs::exists(output_cli)) {
    const relay::media::Clip out = relay::media::read_clip(output_cli);
    check(out.count == 2 && out.width == 192 && out.height == 128, "valid run: output 2 frames at 192x128");
    check(out.fps_num == 24 && out.fps_den == 1, "valid run: output fps preserved (24/1)");
    check(out.has_audio && out.audio_codec == "aac" && out.audio_rate == 32000 && out.audio_channels == 2,
          "valid run: audio preserved (aac 32k stereo)");
  } else {
    check(false, "valid run: output file exists");
  }

  // 5) --flag=value 形式也接受（与上条同一解析路径）；6 帧覆盖 CUDA Graph capture/replay。
  {
    const RunResult r = run_cli({"--video=" + in_s, "--out=" + out_cli_s, "--frames=6", "--detail=1", "--seed=0",
                                 "--dit=" + dit, "--flash=" + flash});
    check(r.exit_code == 0, "--opt=value form: exit code 0");
    const std::size_t first_perf = r.output.find("[relay:perf]");
    const std::size_t last_perf = r.output.rfind("[relay:perf]");
    check(first_perf != std::string::npos && first_perf == last_perf, "telemetry: exactly one [relay:perf] line");
    check(contains(r.output, "[relay:perf] cuda_graph=ON("), "telemetry: cuda_graph=ON with nodes/replays");
    check(contains(r.output, " modulate=ON") && contains(r.output, " swiglu=ON") &&
              contains(r.output, " rgb24_output=ON") &&
              contains(r.output, " lq_norm_silu=OFF(bf16_unfused)"),
          "telemetry: fusion statuses listed");
    check(contains(r.output, " fallback=none"), "telemetry: fallback=none on clean run");
    check(contains(r.output, "read=") && contains(r.output, "dit=") && contains(r.output, "vae=") &&
              contains(r.output, "decode=") && contains(r.output, "total=") && contains(r.output, "peak_vram="),
          "telemetry: stage timings and peak_vram fields");
    if (r.exit_code != 0) std::printf("[cli]   output: %s\n", r.output.c_str());
  }

  // 6) 中文/非 ASCII 路径：输入、输出（含新建目录与空格）、以及权重路径都要走 UTF-8 → wide。
  {
    const fs::path cn_dir = work / tela::parse::path_from_utf8("中文目录");
    fs::create_directories(cn_dir);
    const fs::path cn_in = cn_dir / tela::parse::path_from_utf8("输入视频.mp4");
    const fs::path cn_out = cn_dir / tela::parse::path_from_utf8("输出 目录") / tela::parse::path_from_utf8("输出视频.mp4");
    fs::copy_file(input, cn_in, fs::copy_options::overwrite_existing);
    const RunResult r = run_cli({"--video", tela::parse::utf8_from_path(cn_in), "--out",
                                 tela::parse::utf8_from_path(cn_out), "--frames", "2", "--seed", "7", "--dit", dit,
                                 "--flash", flash});
    check(r.exit_code == 0, "non-ASCII paths: exit code 0");
    check(contains(r.output, "wrote ") && contains(r.output, "输出视频.mp4"), "non-ASCII paths: UTF-8 path echoed");
    if (r.exit_code != 0) std::printf("[cli]   output: %s\n", r.output.c_str());
    if (fs::exists(cn_out)) {
      const relay::media::Clip out = relay::media::read_clip(cn_out);
      check(out.count == 2 && out.width == 192 && out.height == 128, "non-ASCII paths: output 2 frames at 192x128");
      check(out.has_audio && out.audio_codec == "aac", "non-ASCII paths: audio preserved");
    } else {
      check(false, "non-ASCII paths: output file exists");
    }
    const fs::path cn_missing = cn_dir / tela::parse::path_from_utf8("不存在.mp4");
    const RunResult miss = run_cli({"--video", tela::parse::utf8_from_path(cn_missing), "--out",
                                    tela::parse::utf8_from_path(cn_out), "--dit", dit, "--flash", flash});
    check(miss.exit_code == 1 && contains(miss.output, "不存在.mp4"), "non-ASCII paths: missing input error echoes path");
  }

  std::printf("[cli] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
