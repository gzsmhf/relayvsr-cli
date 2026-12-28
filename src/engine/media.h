#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace relay::media {

// 视频探测信息（ffprobe）。
struct ClipProbe {
  int width = 0;
  int height = 0;
  // 原始有理数帧率：num/den（如 24/1、24000/1001），编码时原样传回 ffmpeg。
  int fps_num = 0;
  int fps_den = 0;
  double fps = 0.0;
  std::string video_codec;

  bool has_audio = false;
  int audio_rate = 0;
  int audio_channels = 0;
  std::string audio_codec;
};

// 解码后的整段 RGB24 帧（count × height × width × 3，按帧/行主序）。
// 音轨不在这里解码：写出时用 ffmpeg -c:a copy 直接复制源视频的音轨。
struct Clip {
  std::vector<std::uint8_t> frames;
  int count = 0;
  int width = 0;
  int height = 0;
  int fps_num = 0;
  int fps_den = 0;
  double fps = 0.0;
  std::string video_codec;

  bool has_audio = false;
  int audio_rate = 0;
  int audio_channels = 0;
  std::string audio_codec;
};

struct VideoWriteOptions {
  int crf = 16;
  std::string pix_fmt = "yuv420p";
  // 非空时把该文件的第一个音频流原样复制（-c:a copy）到输出 mp4。
  std::filesystem::path audio_source;
  // > 0 时截断音轨到该时长（源帧数被 --frames 截短时用）；0 表示整个音轨原样保留。
  double duration_seconds = 0.0;
};

// 通过 ffprobe 读取分辨率、原始有理数帧率、视频/音频编码信息。
// 文件不存在、无视频流、帧率无效等情况抛 std::runtime_error。
ClipProbe probe_clip(const std::filesystem::path& video);

// 通过 ffmpeg 解码为 RGB24 帧；max_frames > 0 时最多读前 max_frames 帧。
Clip read_clip(const std::filesystem::path& video, int max_frames = 0);

// 把 RGB24 帧编码为 H.264/yuv420p 的 mp4（libx264，crf）。
// 帧率用原始 fps_num/fps_den 传给 ffmpeg；有音频源时原样复制其音轨。
// 输出先写临时文件再原子替换，失败不会留下半截目标文件。
// 输出分辨率须为偶数（yuv420p 要求）；输入帧指针/参数非法抛 std::invalid_argument。
void write_clip(const std::filesystem::path& output, const std::uint8_t* rgb, int frame_count, int width, int height,
                int fps_num, int fps_den, const VideoWriteOptions& options = {});

// 流式写 mp4（T8.2）：每算完一帧就 write_frame 一帧，帧不整段驻留显存/内存。
// 生命周期：构造 → 若干次 write_frame（帧数必须等于 frame_count）→ finish()。
// 析构时若未 finish，会关闭 ffmpeg 并删除临时文件（不产生目标文件）。
// 线程约束：非线程安全，调用方串行使用。
class ClipWriter {
 public:
  ClipWriter(const std::filesystem::path& output, int frame_count, int width, int height, int fps_num, int fps_den,
             const VideoWriteOptions& options = {});
  ~ClipWriter() noexcept;
  ClipWriter(const ClipWriter&) = delete;
  ClipWriter& operator=(const ClipWriter&) = delete;

  int frame_count() const noexcept { return frame_count_; }
  int frames_written() const noexcept { return frames_written_; }
  std::size_t frame_bytes() const noexcept { return frame_bytes_; }

  // 写入一帧 RGB24（width*height*3 字节）；超过 frame_count 抛 std::runtime_error。
  void write_frame(const std::uint8_t* rgb);
  // 写完所有帧后调用：关闭 stdin、等待 ffmpeg、校验退出码并原子替换到目标路径。
  // 帧数不足抛 std::runtime_error（临时文件被删除）。
  void finish();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int frame_count_ = 0;
  int width_ = 0;
  int height_ = 0;
  std::size_t frame_bytes_ = 0;
  int frames_written_ = 0;
  bool finished_ = false;
};

}  // namespace relay::media
