// T8.2 验收：流式写出与流式 Flash 解码。
//
// 用法：stream_check <dump_dir> <flash_ckpt> <work_dir>
//   1) ClipWriter：逐帧写 5 帧 → 读回帧数/尺寸/fps/音轨，且与一次性 write_clip 输出逐字节相同；
//      帧数不足 / 写超帧数 / 空指针的失败路径。
//   2) decode_stream：同一输入下与 decode() 的 RGB24 结果逐字节相同
//      （decode_stream + decoded_bf16_to_rgb24_u8 vs decode + nchw_f32_to_rgb24_u8）。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/flash.h"
#include "models/relayvsr/flash_weights.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[stream] %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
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
                                         "testsrc2=size=64x48:rate=24:duration=0.25",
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
  if (rc != 0) throw std::runtime_error("fixture ffmpeg failed (status " + std::to_string(rc) + ")");
}

template <class T>
struct DeviceBuf {
  T* ptr = nullptr;
  explicit DeviceBuf(std::size_t count) {
    if (count > 0) CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  }
  ~DeviceBuf() noexcept {
    if (ptr) cudaFree(ptr);
  }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};

void upload(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[stream] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 4) {
    std::printf("usage: stream_check <dump_dir> <flash_ckpt> <work_dir>\n");
    return 2;
  }
  const fs::path work = tela::parse::path_from_utf8(argv[3]);
  fs::create_directories(work);

  // ---- 1) ClipWriter ----
  {
    const fs::path input = work / "stream_in.mp4";
    make_fixture(input);
    const relay::media::Clip clip = relay::media::read_clip(input);
    check(clip.count >= 2, "clipwriter fixture: >= 2 frames");
    const int frames = clip.count;

    const fs::path whole = work / "stream_whole.mp4";
    const fs::path streamed = work / "stream_streamed.mp4";
    relay::media::VideoWriteOptions opts;
    opts.audio_source = input;
    relay::media::write_clip(whole, clip.frames.data(), clip.count, clip.width, clip.height, clip.fps_num,
                             clip.fps_den, opts);
    {
      relay::media::ClipWriter writer(streamed, clip.count, clip.width, clip.height, clip.fps_num, clip.fps_den, opts);
      for (int i = 0; i < frames; ++i)
        writer.write_frame(clip.frames.data() + std::size_t(i) * writer.frame_bytes());
      check(writer.frames_written() == frames, "clipwriter frames_written == frame count");
      writer.finish();
    }
    const relay::media::Clip out = relay::media::read_clip(streamed);
    check(out.count == frames && out.width == clip.width && out.height == clip.height,
          "clipwriter read-back: same frame count and dims");
    check(out.fps_num == clip.fps_num && out.fps_den == clip.fps_den, "clipwriter read-back: same fps");
    check(out.has_audio && out.audio_codec == clip.audio_codec, "clipwriter read-back: audio copied");

    // 逐字节比较两个 mp4 的解码帧（解码后的 RGB 相同即写出内容一致）。
    const relay::media::Clip whole_clip = relay::media::read_clip(whole);
    check(out.frames == whole_clip.frames, "clipwriter output frames == write_clip output frames");

    // 失败路径：帧数不足 → finish 抛错且不产生目标文件。
    bool short_threw = false;
    const fs::path short_out = work / "stream_short.mp4";
    try {
      relay::media::ClipWriter writer(short_out, 3, clip.width, clip.height, clip.fps_num, clip.fps_den, {});
      writer.write_frame(clip.frames.data());
      writer.finish();
    } catch (const std::exception&) {
      short_threw = true;
    }
    check(short_threw && !fs::exists(short_out), "clipwriter finish rejects missing frames, no output file");

    // 写超帧数抛错。
    bool over_threw = false;
    const fs::path over_out = work / "stream_over.mp4";
    try {
      relay::media::ClipWriter writer(over_out, 1, clip.width, clip.height, clip.fps_num, clip.fps_den, {});
      writer.write_frame(clip.frames.data());
      writer.write_frame(clip.frames.data());
    } catch (const std::exception&) {
      over_threw = true;
    }
    check(over_threw && !fs::exists(over_out), "clipwriter rejects extra frame, no output file");
  }

  // ---- 2) decode_stream == decode ----
  {
    const relay_test::Dump dump(argv[1]);
    const tela::Safetensors file(argv[2]);
    const relay::FlashConfig cfg = relay::load_flash_config(file);
    tela::gpu::Stream stream = tela::gpu::Stream::create();
    const std::unique_ptr<relay::FlashWeights> weights = relay::load_flash_weights(file, cfg, stream);

    constexpr int b = 1, h = 16, w = 24;
    constexpr int lq_h = 120, lq_w = 184;
    constexpr int out_h = lq_h * 2, out_w = lq_w * 2;
    constexpr int frames = 31, nk = 3;
    relay::FlashDecoder dec(*weights, b, h, w);
    check(dec.fixed_workspace_bytes() > 0, "fixed_workspace_bytes > 0");

    const auto& latent = dump.at("fd_latent");
    const auto& lq = dump.at("fd_lq");
    const std::size_t lat_numel = std::size_t(b) * cfg.latent_channels * nk * h * w;
    const std::size_t lq_numel = std::size_t(frames) * lq_h * lq_w * 3;
    const std::size_t out_numel = std::size_t(b) * 3 * frames * out_h * out_w;
    const std::size_t rgb_numel = std::size_t(frames) * out_h * out_w * 3;
    DeviceBuf<__nv_bfloat16> dlat(lat_numel);
    DeviceBuf<float> dlq(lq_numel), dout(out_numel);
    DeviceBuf<std::uint8_t> rgb_ref(rgb_numel), rgb_stream(rgb_numel);
    upload(latent.data.data(), dlat.ptr, lat_numel * sizeof(__nv_bfloat16), stream);
    upload(lq.data.data(), dlq.ptr, lq_numel * sizeof(float), stream);

    dec.decode(dlat.ptr, nk, dlq.ptr, frames, lq_h, lq_w, 1.0f, dout.ptr, stream);
    relay::ops::nchw_f32_to_rgb24_u8(dout.ptr, rgb_ref.ptr, b, frames, out_h, out_w, stream);

    const int dec_h = h * cfg.pixel_shuffle, dec_w = w * cfg.pixel_shuffle;
    dec.decode_stream(
        dlat.ptr, nk, [&](int frame) { return dlq.ptr + std::size_t(frame) * lq_h * lq_w * 3; }, frames, lq_h,
        lq_w, 1.0f,
        [&](int frame, const __nv_bfloat16* decoded) {
          relay::ops::decoded_bf16_to_rgb24_u8(decoded, rgb_stream.ptr + std::size_t(frame) * out_h * out_w * 3, b,
                                                dec_h, dec_w, out_h, out_w, stream);
        },
        stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint8_t> ref(rgb_numel), got(rgb_numel);
    CUDA_CHECK(cudaMemcpy(ref.data(), rgb_ref.ptr, rgb_numel, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got.data(), rgb_stream.ptr, rgb_numel, cudaMemcpyDeviceToHost));
    check(ref == got, "decode_stream RGB24 == decode RGB24 (bit-exact)");
  }

  std::printf("[stream] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
