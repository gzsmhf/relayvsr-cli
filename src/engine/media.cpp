#include "engine/media.h"

#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace relay::media {

namespace os = tela::os;
namespace parse = tela::parse;

namespace {

namespace fs = std::filesystem;
using Args = std::vector<std::string>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("media: " + what); }

const char* tool_env_var(std::string_view name) noexcept {
  if (name == "ffmpeg") return "TELA_FFMPEG";
  if (name == "ffprobe") return "TELA_FFPROBE";
  return nullptr;
}

std::optional<std::string> probe_tool_dir(const fs::path& dir, std::string_view name) {
  if (dir.empty()) return std::nullopt;
  if constexpr (os::k_is_windows) {
    if (const fs::path exe = dir / parse::path_from_utf8(std::string(name) + ".exe"); os::is_executable(exe))
      return parse::utf8_from_path(exe);
  }
  if (const fs::path p = dir / parse::path_from_utf8(std::string(name)); os::is_executable(p))
    return parse::utf8_from_path(p);
  return std::nullopt;
}

std::optional<std::string> resolve_tool(std::string_view name, bool throw_on_bad_override) {
  if (name.empty()) return std::nullopt;
  if (const char* env_name = tool_env_var(name)) {
    if (const std::string from_env = os::env_var(env_name); !from_env.empty()) {
      if (const fs::path p = parse::path_from_utf8(from_env); os::is_executable(p)) return parse::utf8_from_path(p);
      if (throw_on_bad_override)
        fail(std::string(env_name) + " points to '" + from_env + "', which is not an executable file");
      return std::nullopt;
    }
  }
  const std::string path_env = os::env_var("PATH");
  constexpr char k_sep = os::k_is_windows ? ';' : ':';
  for (std::size_t pos = 0; pos <= path_env.size();) {
    const std::size_t cut = path_env.find(k_sep, pos);
    std::string_view entry = std::string_view(path_env).substr(pos, cut == std::string::npos ? std::string::npos : cut - pos);
    if constexpr (os::k_is_windows) {
      if (entry.size() >= 2 && entry.front() == '"' && entry.back() == '"') entry = entry.substr(1, entry.size() - 2);
    }
    if (!entry.empty()) {
      if (auto hit = probe_tool_dir(parse::path_from_utf8(entry), name)) return hit;
    }
    if (cut == std::string::npos) break;
    pos = cut + 1;
  }
  if (auto hit = probe_tool_dir(os::executable_dir(), name)) return hit;
  if constexpr (!os::k_is_windows) {
    if (const fs::path home = os::home_dir(); !home.empty()) {
      if (auto hit = probe_tool_dir(home / ".local" / "bin", name)) return hit;
    }
  }
  return std::nullopt;
}

std::string require_tool(std::string_view name, std::string_view purpose) {
  if (auto resolved = resolve_tool(name, true)) return std::move(*resolved);
  std::string hint = "install it on PATH or next to the relayvsr binary";
  if (const char* env_name = tool_env_var(name)) hint += std::string(", or set ") + env_name;
  fail(std::string(name) + " was not found (needed for " + std::string(purpose) + "): " + hint);
}

std::vector<std::uint8_t> capture(const Args& args) {
  os::Process process(args, false, true, true);
  std::vector<std::uint8_t> out = process.read_all();
  const int rc = process.finish();
  if (rc != 0) {
    const std::string_view raw_text =
        out.empty() ? std::string_view{} : std::string_view(reinterpret_cast<const char*>(out.data()), out.size());
    const std::string err(parse::trim(raw_text));
    fail(args.front() + " failed (status " + std::to_string(rc) + ")" + (err.empty() ? "" : ": " + err));
  }
  return out;
}

std::vector<std::pair<std::string, std::string>> probe_pairs(const fs::path& file, const char* stream,
                                                             const char* entries) {
  const Args args = {require_tool("ffprobe", "probing " + parse::utf8_from_path(file)),
                     "-v",
                     "error",
                     "-select_streams",
                     stream,
                     "-show_entries",
                     entries,
                     "-of",
                     "default=noprint_wrappers=1",
                     parse::utf8_from_path(file)};
  const std::vector<std::uint8_t> raw = capture(args);
  std::vector<std::pair<std::string, std::string>> out;
  std::istringstream in(std::string(raw.begin(), raw.end()));
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    out.emplace_back(line.substr(0, eq), line.substr(eq + 1));
  }
  return out;
}

const std::string* find_pair(const std::vector<std::pair<std::string, std::string>>& pairs, std::string_view key) {
  for (const auto& [k, v] : pairs) {
    if (k == key) return &v;
  }
  return nullptr;
}

bool parse_rate(const std::string& text, int& num, int& den) {
  long long n = 0, d = 0;
  if (std::sscanf(text.c_str(), "%lld/%lld", &n, &d) != 2 || n <= 0 || d <= 0) return false;
  if (n > 0x7FFFFFFFll || d > 0x7FFFFFFFll) return false;
  const long long g = std::gcd(n, d);
  num = static_cast<int>(n / g);
  den = static_cast<int>(d / g);
  return true;
}

}  // namespace

ClipProbe probe_clip(const fs::path& video) {
  if (video.empty()) throw std::invalid_argument("media: probe_clip: empty path");
  if (!fs::exists(video)) fail("no such file " + parse::utf8_from_path(video));

  ClipProbe p;
  const auto v = probe_pairs(video, "v:0", "stream=codec_name,width,height,avg_frame_rate,r_frame_rate");
  if (v.empty()) fail(parse::utf8_from_path(video) + " has no video stream");
  if (const auto* codec = find_pair(v, "codec_name")) p.video_codec = *codec;
  if (const auto* w = find_pair(v, "width")) p.width = std::atoi(w->c_str());
  if (const auto* h = find_pair(v, "height")) p.height = std::atoi(h->c_str());
  if (p.width <= 0 || p.height <= 0) fail(parse::utf8_from_path(video) + " has invalid video dimensions");

  int avg_num = 0, avg_den = 0, r_num = 0, r_den = 0;
  bool have_rate = false;
  if (const auto* avg = find_pair(v, "avg_frame_rate"); avg && parse_rate(*avg, avg_num, avg_den))
    have_rate = true;
  if (!have_rate) {
    if (const auto* r = find_pair(v, "r_frame_rate"); r && parse_rate(*r, r_num, r_den)) {
      avg_num = r_num;
      avg_den = r_den;
      have_rate = true;
    }
  }
  if (!have_rate) fail(parse::utf8_from_path(video) + " has no valid frame rate");
  p.fps_num = avg_num;
  p.fps_den = avg_den;
  p.fps = double(avg_num) / double(avg_den);

  const auto a = probe_pairs(video, "a:0", "stream=codec_name,sample_rate,channels");
  if (!a.empty()) {
    p.has_audio = true;
    if (const auto* codec = find_pair(a, "codec_name")) p.audio_codec = *codec;
    if (const auto* rate = find_pair(a, "sample_rate")) p.audio_rate = std::atoi(rate->c_str());
    if (const auto* ch = find_pair(a, "channels")) p.audio_channels = std::atoi(ch->c_str());
    if (p.audio_rate <= 0 || p.audio_channels <= 0)
      fail(parse::utf8_from_path(video) + " has invalid audio stream parameters");
  }
  return p;
}

Clip read_clip(const fs::path& video, int max_frames) {
  if (max_frames < 0) throw std::invalid_argument("media: read_clip: max_frames must be non-negative");
  const ClipProbe probe = probe_clip(video);
  Args args = {
      require_tool("ffmpeg", "decoding " + parse::utf8_from_path(video)),
      "-v",
      "error",
      "-nostdin",
      "-i",
      parse::utf8_from_path(video),
      "-map",
      "0:v:0",
      "-an",
      "-f",
      "rawvideo",
      "-pix_fmt",
      "rgb24",
  };
  if (max_frames > 0) args.insert(args.end(), {"-frames:v", std::to_string(max_frames)});
  args.push_back("-");
  os::Process process(args, false, true, false);
  std::vector<std::uint8_t> raw = process.read_all();
  const int rc = process.finish();
  if (rc != 0) fail("ffmpeg failed to decode " + parse::utf8_from_path(video) + " (status " + std::to_string(rc) + ")");

  const std::size_t frame_bytes = std::size_t(probe.width) * probe.height * 3;
  if (raw.empty() || raw.size() % frame_bytes != 0) {
    fail(parse::utf8_from_path(video) + ": ffmpeg returned " + std::to_string(raw.size()) + " bytes (not whole " +
         std::to_string(probe.width) + "x" + std::to_string(probe.height) + " RGB24 frames)");
  }
  const std::size_t count = raw.size() / frame_bytes;
  if (count > 0x7FFFFFFFul) fail(parse::utf8_from_path(video) + ": too many decoded frames");
  if (max_frames > 0 && count > std::size_t(max_frames))
    fail(parse::utf8_from_path(video) + ": decoder exceeded max_frames");

  Clip clip;
  clip.frames = std::move(raw);
  clip.count = static_cast<int>(count);
  clip.width = probe.width;
  clip.height = probe.height;
  clip.fps_num = probe.fps_num;
  clip.fps_den = probe.fps_den;
  clip.fps = probe.fps;
  clip.video_codec = probe.video_codec;
  clip.has_audio = probe.has_audio;
  clip.audio_rate = probe.audio_rate;
  clip.audio_channels = probe.audio_channels;
  clip.audio_codec = probe.audio_codec;
  return clip;
}

namespace {

struct EncoderArgs {
  fs::path temp;
  std::string ffmpeg;
  Args args;
  std::size_t frame_bytes = 0;
  int frame_count = 0;
  bool copy_audio = false;
};

EncoderArgs build_encoder_args(const fs::path& output, int frame_count, int width, int height, int fps_num,
                               int fps_den, const VideoWriteOptions& options) {
  if (output.empty()) throw std::invalid_argument("media: write_clip: empty output path");
  if (frame_count <= 0 || width <= 0 || height <= 0 || fps_num <= 0 || fps_den <= 0)
    throw std::invalid_argument("media: write_clip: invalid frame buffer or dimensions/fps");
  if (options.crf < 0 || options.crf > 51) throw std::invalid_argument("media: write_clip: crf must be 0..51");
  if (options.duration_seconds < 0.0 || !std::isfinite(options.duration_seconds))
    throw std::invalid_argument("media: write_clip: invalid duration_seconds");
  if (options.pix_fmt.empty()) throw std::invalid_argument("media: write_clip: empty pix_fmt");
  if (options.pix_fmt == "yuv420p" && ((width % 2) != 0 || (height % 2) != 0))
    throw std::invalid_argument("media: write_clip: yuv420p requires even width and height");

  bool copy_audio = false;
  if (!options.audio_source.empty()) {
    if (!fs::exists(options.audio_source))
      fail("audio source does not exist: " + parse::utf8_from_path(options.audio_source));
    copy_audio = !probe_pairs(options.audio_source, "a:0", "stream=codec_name").empty();
  }

  const fs::path parent = output.parent_path();
  if (!parent.empty()) fs::create_directories(parent);

  const std::string ext =
      output.extension().empty() ? std::string(".mp4") : parse::utf8_from_path(output.extension());
  const fs::path temp =
      (parent.empty() ? fs::path() : parent) /
      parse::path_from_utf8(parse::utf8_from_path(output.stem()) + ".tmp." + std::to_string(os::process_id()) + ext);

  const std::string ffmpeg = require_tool("ffmpeg", "encoding " + parse::utf8_from_path(output));
  const std::size_t frame_bytes = std::size_t(width) * height * 3;
  const std::size_t total_bytes = std::size_t(frame_count) * frame_bytes;
  if (total_bytes / frame_bytes != std::size_t(frame_count))
    throw std::invalid_argument("media: write_clip: frame size overflow");

  Args args = {ffmpeg,
               "-v",
               "error",
               "-y",
               "-f",
               "rawvideo",
               "-pix_fmt",
               "rgb24",
               "-s",
               std::to_string(width) + "x" + std::to_string(height),
               "-r",
               std::to_string(fps_num) + "/" + std::to_string(fps_den),
               "-i",
               "-"};
  if (copy_audio) args.insert(args.end(), {"-i", parse::utf8_from_path(options.audio_source)});
  args.insert(args.end(), {"-map", "0:v:0"});
  if (copy_audio) {
    args.insert(args.end(), {"-map", "1:a:0"});
  }
  args.insert(args.end(), {"-c:v", "libx264", "-crf", std::to_string(options.crf), "-pix_fmt", options.pix_fmt});
  if (copy_audio) args.insert(args.end(), {"-c:a", "copy"});
  if (options.duration_seconds > 0.0) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9f", options.duration_seconds);
    args.insert(args.end(), {"-t", buf});
  }
  args.insert(args.end(), {"-movflags", "+faststart", "-f", "mp4", parse::utf8_from_path(temp)});
  return EncoderArgs{temp, ffmpeg, std::move(args), frame_bytes, frame_count, copy_audio};
}

}  // namespace

struct ClipWriter::Impl {
  fs::path output;
  fs::path temp;
  std::string ffmpeg;
  std::size_t frame_bytes = 0;
  int frame_count = 0;
  int frames_written = 0;
  bool finished = false;
  std::unique_ptr<os::Process> process;

  ~Impl() noexcept {
    if (!finished) {
      if (process) {
        try {
          process->close_stdin();
          (void)process->read_all();
          (void)process->finish();
        } catch (...) {
        }
      }
      std::error_code ec;
      if (!temp.empty()) fs::remove(temp, ec);
    }
  }

  void write(const std::uint8_t* rgb) {
    if (frames_written >= frame_count)
      fail("write_frame: too many frames (expected " + std::to_string(frame_count) + ")");
    if (!rgb) throw std::invalid_argument("media: write_frame: null frame pointer");
    try {
      process->write_all(rgb, frame_bytes);
    } catch (...) {
      try {
        process->close_stdin();
        (void)process->read_all();
        (void)process->finish();
      } catch (...) {
      }
      std::error_code ec;
      fs::remove(temp, ec);
      finished = true;
      fail("ffmpeg stopped reading encoded frames");
    }
    ++frames_written;
  }

  void finish() {
    if (frames_written != frame_count)
      fail("finish: wrote " + std::to_string(frames_written) + " of " + std::to_string(frame_count) + " frames");
    process->close_stdin();
    const std::vector<std::uint8_t> raw = process->read_all();
    const int rc = process->finish();
    process.reset();
    const std::string err = std::string(parse::trim(std::string_view(reinterpret_cast<const char*>(raw.data()), raw.size())));
    if (rc != 0) {
      std::error_code ec;
      fs::remove(temp, ec);
      finished = true;
      fail("ffmpeg failed to encode " + parse::utf8_from_path(output) + " (status " + std::to_string(rc) + ")" +
           (err.empty() ? "" : ": " + err));
    }
    os::atomic_replace(temp, output);
    finished = true;
  }
};

ClipWriter::ClipWriter(const fs::path& output, int frame_count, int width, int height, int fps_num, int fps_den,
                       const VideoWriteOptions& options) {
  EncoderArgs enc = build_encoder_args(output, frame_count, width, height, fps_num, fps_den, options);
  impl_ = std::make_unique<Impl>();
  impl_->output = output;
  impl_->temp = enc.temp;
  impl_->ffmpeg = enc.ffmpeg;
  impl_->frame_bytes = enc.frame_bytes;
  impl_->frame_count = frame_count;
  impl_->process = std::make_unique<os::Process>(enc.args, true, true, true);
  frame_count_ = frame_count;
  width_ = width;
  height_ = height;
  frame_bytes_ = enc.frame_bytes;
}

ClipWriter::~ClipWriter() noexcept = default;

void ClipWriter::write_frame(const std::uint8_t* rgb) {
  if (!impl_) throw std::logic_error("media: ClipWriter is moved-from");
  if (finished_) throw std::logic_error("media: write_frame after finish");
  impl_->write(rgb);
  frames_written_ = impl_->frames_written;
}

void ClipWriter::finish() {
  if (!impl_) throw std::logic_error("media: ClipWriter is moved-from");
  if (finished_) return;
  impl_->finish();
  frames_written_ = impl_->frames_written;
  finished_ = true;
}

void write_clip(const fs::path& output, const std::uint8_t* rgb, int frame_count, int width, int height, int fps_num,
                int fps_den, const VideoWriteOptions& options) {
  if (!rgb) throw std::invalid_argument("media: write_clip: null frame buffer");
  ClipWriter writer(output, frame_count, width, height, fps_num, fps_den, options);
  const std::size_t frame_bytes = writer.frame_bytes();
  for (int i = 0; i < frame_count; ++i) writer.write_frame(rgb + std::size_t(i) * frame_bytes);
  writer.finish();
}

}  // namespace relay::media
