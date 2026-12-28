// T7.2 验收：视频 I/O + 整链（mp4 → Stage A DiT/euler → Stage B Flash → mp4）。
//
// 用法：pipeline_video_check <dit_ckpt> <flash_ckpt> <work_dir>
//   自动用 ffmpeg lavfi 生成 96x64 / 30000/1001 fps / 5 帧 / AAC 32 kHz 立体声的小样本，
//   验证 read/probe/write（含原音轨复制、原始 fps、截短）以及 run_pipeline：
//   输出帧数不变、分辨率 = 2× 输入、fps/音轨与输入一致。

#include "core/check.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"
#include "models/relayvsr/pipeline.h"

#include <algorithm>
#include <cmath>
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
  std::printf("[video-io] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::string ffmpeg_bin() {
  for (const char* name : {"TELA_FFMPEG", "RELAY_FFMPEG"}) {
    const std::string value = tela::os::env_var(name);
    if (!value.empty()) return value;
  }
  return "ffmpeg";
}

std::vector<std::uint8_t> capture(const std::vector<std::string>& args) {
  tela::os::Process process(args, false, true, true);
  std::vector<std::uint8_t> out = process.read_all();
  const int rc = process.finish();
  if (rc != 0) {
    std::string err;
    if (!out.empty()) {
      const std::string_view text(reinterpret_cast<const char*>(out.data()), out.size());
      err = std::string(tela::parse::trim(text));
    }
    throw std::runtime_error(args.front() + " failed (status " + std::to_string(rc) + ")" +
                             (err.empty() ? "" : ": " + err));
  }
  return out;
}

std::vector<std::uint8_t> decode_audio_pcm(const fs::path& file) {
  return capture({ffmpeg_bin(),
                  "-v",
                  "error",
                  "-nostdin",
                  "-i",
                  tela::parse::utf8_from_path(file),
                  "-vn",
                  "-map",
                  "0:a:0",
                  "-ac",
                  "2",
                  "-f",
                  "f32le",
                  "-c:a",
                  "pcm_f32le",
                  "-"});
}

void probe_equal(const relay::media::ClipProbe& a, const relay::media::Clip& b) {
  check(a.width == b.width && a.height == b.height && a.fps_num == b.fps_num && a.fps_den == b.fps_den &&
            a.has_audio == b.has_audio && a.audio_rate == b.audio_rate && a.audio_channels == b.audio_channels &&
            a.audio_codec == b.audio_codec,
        "probe_clip == read_clip metadata");
}

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[video-io] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 4) {
    std::printf("usage: pipeline_video_check <dit_ckpt> <flash_ckpt> <work_dir>\n");
    return 2;
  }
  const fs::path work_dir = tela::parse::path_from_utf8(argv[3]);
  fs::create_directories(work_dir);
  const fs::path input = work_dir / "input.mp4";
  const fs::path output = work_dir / "output_2x.mp4";
  const fs::path trimmed = work_dir / "trimmed.mp4";

  // 1) 生成小样本输入：96x64 / 30000/1001 fps / 5 帧 h264 yuv420p + AAC 32 kHz 立体声。
  try {
    capture({ffmpeg_bin(),
             "-v",
             "error",
             "-y",
             "-f",
             "lavfi",
             "-i",
             "testsrc2=size=96x64:rate=30000/1001:duration=0.2",
             "-f",
             "lavfi",
             "-i",
             "sine=frequency=440:sample_rate=32000:duration=0.2",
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
             tela::parse::utf8_from_path(input)});
  } catch (const std::exception& e) {
    std::printf("[video-io] cannot generate fixture: %s\n", e.what());
    return 1;
  }
  check(fs::exists(input), "fixture input.mp4 generated");

  // 2) probe / read（全量与 max_frames 截短）。
  const relay::media::ClipProbe probe = relay::media::probe_clip(input);
  check(probe.width == 96 && probe.height == 64, "probe dimensions 96x64");
  check(probe.fps_num == 30000 && probe.fps_den == 1001, "probe fps rational 30000/1001");
  check(probe.has_audio && probe.audio_codec == "aac" && probe.audio_rate == 32000 && probe.audio_channels == 2,
        "probe audio: aac 32000 Hz stereo");

  const relay::media::Clip clip = relay::media::read_clip(input);
  probe_equal(probe, clip);
  check(clip.count == 5, "read_clip decoded 5 frames");
  check(clip.frames.size() == std::size_t(clip.count) * clip.width * clip.height * 3,
        "read_clip frame buffer is count*H*W*3 RGB24");

  const relay::media::Clip first_two = relay::media::read_clip(input, 2);
  check(first_two.count == 2 && first_two.frames.size() == std::size_t(2) * clip.width * clip.height * 3,
        "read_clip(max_frames=2) returns exactly 2 frames");
  check(first_two.frames.size() <= clip.frames.size() &&
            std::memcmp(first_two.frames.data(), clip.frames.data(), first_two.frames.size()) == 0,
        "read_clip(max_frames=2) frames match full decode prefix");

  // 异常输入：不存在的文件。
  bool probe_threw = false;
  try {
    (void)relay::media::probe_clip(work_dir / "missing.mp4");
  } catch (const std::exception&) {
    probe_threw = true;
  }
  check(probe_threw, "probe_clip rejects missing file");

  // 3) 写 mp4（截短 2 帧 + 音轨 copy + duration 截断），读回核对。
  relay::media::VideoWriteOptions write_opts;
  write_opts.audio_source = input;
  write_opts.duration_seconds = 2.0 / clip.fps;
  relay::media::write_clip(trimmed, first_two.frames.data(), 2, clip.width, clip.height, clip.fps_num, clip.fps_den,
                           write_opts);
  const relay::media::Clip trimmed_clip = relay::media::read_clip(trimmed);
  check(trimmed_clip.count == 2, "trimmed write/read: 2 frames");
  check(trimmed_clip.width == clip.width && trimmed_clip.height == clip.height, "trimmed write/read: same dims");
  check(trimmed_clip.fps_num == clip.fps_num && trimmed_clip.fps_den == clip.fps_den,
        "trimmed write/read: same fps rational");
  check(trimmed_clip.has_audio && trimmed_clip.audio_codec == "aac" && trimmed_clip.audio_rate == 32000 &&
            trimmed_clip.audio_channels == 2,
        "trimmed write/read: audio stream copied");

  // 奇尺寸 yuv420p 必须被拒绝且不产生输出。
  bool odd_threw = false;
  const fs::path bad = work_dir / "odd.mp4";
  try {
    relay::media::write_clip(bad, first_two.frames.data(), 1, 95, 64, clip.fps_num, clip.fps_den, {});
  } catch (const std::invalid_argument&) {
    odd_threw = true;
  }
  check(odd_threw && !fs::exists(bad), "write_clip rejects odd width for yuv420p");

  // 4) 整链：输入 mp4 → DiT + 1 步 euler → Flash 解码 → 2× mp4（保留原 fps / 音轨）。
  relay::PipelineOptions pipe;
  pipe.detail = 1.0f;
  pipe.seed = 20261216;
  const relay::PipelineStats stats =
      relay::run_pipeline(input, output, tela::parse::path_from_utf8(argv[1]),
                          tela::parse::path_from_utf8(argv[2]), pipe);
  check(fs::exists(output), "run_pipeline produced output mp4");
  check(stats.input_frames == clip.count && stats.output_frames == clip.count,
        "run_pipeline stats: frame count preserved");
  check(stats.input_width == clip.width && stats.input_height == clip.height &&
            stats.output_width == clip.width * 2 && stats.output_height == clip.height * 2,
        "run_pipeline stats: output is 2x input");
  check(stats.keyframes == static_cast<int>(relay::relay_keyframes(clip.count).size()),
        "run_pipeline stats: keyframe count");
  std::printf("[video-io] timings: read %.1f ms, stageA %.1f ms, stageB %.1f ms, write %.1f ms\n", stats.read_ms,
              stats.stage_a_ms, stats.stage_b_ms, stats.write_ms);

  const relay::media::Clip output_clip = relay::media::read_clip(output);
  check(output_clip.count == clip.count, "output decoded frame count == input");
  check(output_clip.width == clip.width * 2 && output_clip.height == clip.height * 2,
        "output resolution == 2x input (192x128)");
  check(output_clip.fps_num == clip.fps_num && output_clip.fps_den == clip.fps_den,
        "output fps rational == input fps (30000/1001)");
  check(output_clip.has_audio && output_clip.audio_codec == clip.audio_codec &&
            output_clip.audio_rate == clip.audio_rate && output_clip.audio_channels == clip.audio_channels,
        "output preserves original audio stream (aac 32000 Hz stereo)");

  const std::vector<std::uint8_t> pcm_in = decode_audio_pcm(input);
  const std::vector<std::uint8_t> pcm_out = decode_audio_pcm(output);
  check(!pcm_in.empty() && pcm_in.size() == pcm_out.size() && pcm_in == pcm_out,
        "output audio PCM identical to source (stream copied)");

  double mean = 0.0, variance = 0.0;
  for (std::uint8_t v : output_clip.frames) mean += v;
  mean /= double(output_clip.frames.size());
  for (std::uint8_t v : output_clip.frames) {
    const double d = double(v) - mean;
    variance += d * d;
  }
  variance /= double(output_clip.frames.size());
  const double stddev = std::sqrt(variance);
  std::printf("[video-io] output pixels: mean %.2f, stddev %.2f\n", mean, stddev);
  check(stddev > 1.0 && mean > 1.0 && mean < 254.0, "output frames are non-degenerate");

  // 5) max_frames 截短整链：只处理 2 帧，仍保留 2× 尺寸 / fps / 音轨。
  relay::PipelineOptions short_opts = pipe;
  short_opts.max_frames = 2;
  const fs::path short_out = work_dir / "output_partial.mp4";
  const relay::PipelineStats short_stats = relay::run_pipeline(
      input, short_out, tela::parse::path_from_utf8(argv[1]), tela::parse::path_from_utf8(argv[2]), short_opts);
  const relay::media::Clip short_clip = relay::media::read_clip(short_out);
  check(short_clip.count == 2 && short_stats.keyframes == 2, "max_frames=2 pipeline: 2 frames / 2 keyframes");
  check(short_clip.width == clip.width * 2 && short_clip.height == clip.height * 2,
        "max_frames=2 pipeline: output still 2x input");
  check(short_clip.fps_num == clip.fps_num && short_clip.fps_den == clip.fps_den && short_clip.has_audio,
        "max_frames=2 pipeline: fps and audio preserved");

  // 可选：额外用真实输入（argv[4]）做 max_frames=2 的 720p 尺寸烟测。
  if (argc >= 5) {
    const fs::path real_in = tela::parse::path_from_utf8(argv[4]);
    const relay::media::ClipProbe real_probe = relay::media::probe_clip(real_in);
    const fs::path real_out = work_dir / "real_partial.mp4";
    relay::PipelineOptions real_opts = pipe;
    real_opts.max_frames = 2;
    const relay::PipelineStats real_stats =
        relay::run_pipeline(real_in, real_out, tela::parse::path_from_utf8(argv[1]),
                            tela::parse::path_from_utf8(argv[2]), real_opts);
    const relay::media::Clip real_clip = relay::media::read_clip(real_out);
    check(real_clip.count == 2 && real_stats.input_frames == 2, "real input max_frames=2: 2 frames");
    check(real_clip.width == real_probe.width * 2 && real_clip.height == real_probe.height * 2,
          "real input max_frames=2: output resolution == 2x input");
    check(real_clip.fps_num == real_probe.fps_num && real_clip.fps_den == real_probe.fps_den &&
              real_clip.has_audio == real_probe.has_audio,
          "real input max_frames=2: fps and audio presence preserved");
    std::printf("[video-io] real partial: %dx%d -> %dx%d, stageA %.1f ms, stageB %.1f ms, write %.1f ms\n",
                real_probe.width, real_probe.height, real_clip.width, real_clip.height, real_stats.stage_a_ms,
                real_stats.stage_b_ms, real_stats.write_ms);
  }

  std::printf("[video-io] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
