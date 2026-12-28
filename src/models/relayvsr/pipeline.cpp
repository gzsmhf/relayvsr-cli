#include "models/relayvsr/pipeline.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "kernels/norm/norm.h"
#include "core/perf.h"
#include "models/common/vram.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/dit_weights.h"
#include "models/relayvsr/flash.h"
#include "models/relayvsr/flash_weights.h"
#include "models/relayvsr/ops.h"

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace relay {
namespace {

// splitmix64 → 两个 [0,1) 均匀数 → Box-Muller 标准正态（FP32）。
std::uint32_t next_u32(std::uint64_t& state) {
  state += 0x9E3779B97F4A7C15ull;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return static_cast<std::uint32_t>((z ^ (z >> 31)) >> 32);
}

}  // namespace

std::vector<int> relay_keyframes(int frames) {
  if (frames <= 0) throw std::invalid_argument("relay_keyframes: frames must be positive");
  std::vector<int> keyframes;
  for (int frame = 0; frame < frames - 1; frame += 15) keyframes.push_back(frame);
  keyframes.push_back(frames - 1);
  return keyframes;
}

LatentDims relay_latent_size(int height, int width, int latent_stride) {
  if (height <= 0 || width <= 0 || latent_stride <= 0) {
    throw std::invalid_argument("relay_latent_size: height/width/latent_stride must be positive");
  }
  const int stride = latent_stride * 2;
  auto dim = [stride](int value) { return (value + stride - 1) / stride * 2; };
  return LatentDims{dim(height), dim(width)};
}

std::vector<float> generate_noise(std::size_t count, std::uint64_t seed) {
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  std::vector<float> out(count);
  std::uint64_t state = seed ^ 0xD1B54A32D192ED03ull;
  std::size_t i = 0;
  while (i < count) {
    const double u1 = (static_cast<double>(next_u32(state)) + 0.5) / 4294967296.0;
    const double u2 = (static_cast<double>(next_u32(state)) + 0.5) / 4294967296.0;
    const double radius = std::sqrt(-2.0 * std::log(u1));
    const double angle = kTwoPi * u2;
    out[i] = static_cast<float>(radius * std::cos(angle));
    if (i + 1 < count) out[i + 1] = static_cast<float>(radius * std::sin(angle));
    i += 2;
  }
  return out;
}

void euler_one_step(float* out, const float* x, const __nv_bfloat16* v, std::size_t count, cudaStream_t stream) {
  ops::euler_one_step_f32(out, x, v, count, stream);
}

namespace {

template <class T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t count) { allocate(count); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : arena_(std::move(other.arena_)), count_(std::exchange(other.count_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      arena_ = std::move(other.arena_);
      count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  void allocate(std::size_t count) {
    if (count == 0) throw std::invalid_argument("DeviceBuffer: cannot allocate zero elements");
    arena_.resize(count * sizeof(T));
    count_ = count;
  }
  T* data() const noexcept { return count_ == 0 ? nullptr : reinterpret_cast<T*>(arena_.at(0)); }
  std::size_t size() const noexcept { return count_; }

 private:
  tela::Arena arena_;
  std::size_t count_ = 0;
};

void upload_bytes(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

// host 侧 FP32 → BF16（round-to-nearest-even，同 torch 的 .to(bfloat16)）。
__nv_bfloat16 host_float_to_bf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7F800000u) != 0x7F800000u) bits += 0x00007FFFu + ((bits >> 16) & 1u);
  const std::uint16_t half = static_cast<std::uint16_t>(bits >> 16);
  __nv_bfloat16 out{};
  std::memcpy(&out, &half, sizeof(half));
  return out;
}

// 关键帧 LQ → [1, 3, keyframes, H, W] BF16：RGB24 / 255 → *2 - 1 → BF16。
std::vector<__nv_bfloat16> build_lq_keyframes(const media::Clip& clip, const std::vector<int>& keyframes) {
  const int nk = static_cast<int>(keyframes.size());
  const int h = clip.height;
  const int w = clip.width;
  const std::size_t hw = std::size_t(h) * w;
  std::vector<__nv_bfloat16> out(std::size_t(3) * nk * hw);
  for (int k = 0; k < nk; ++k) {
    const std::uint8_t* src = clip.frames.data() + std::size_t(keyframes[static_cast<std::size_t>(k)]) * hw * 3;
    for (int c = 0; c < 3; ++c) {
      __nv_bfloat16* dst = out.data() + (std::size_t(c) * nk + k) * hw;
      for (std::size_t i = 0; i < hw; ++i) {
        const float v = static_cast<float>(src[i * 3 + c]) / 255.0f;
        const float scaled = v * 2.0f;
        dst[i] = host_float_to_bf16(scaled - 1.0f);
      }
    }
  }
  return out;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::string perf_token(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const unsigned char c : text) {
    const bool ok = std::isalnum(c) != 0 || c == '_' || c == '-' || c == '.' || c == ':';
    out.push_back(ok ? static_cast<char>(c) : '_');
  }
  return out.empty() ? std::string("fallback") : out;
}

std::vector<float> load_noise_file(const std::filesystem::path& path, std::size_t count) {
  const std::size_t want_bytes = count * sizeof(float);
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("run_pipeline: cannot open noise file " + tela::parse::utf8_from_path(path));
  const std::streamoff size = in.tellg();
  if (size < 0 || static_cast<std::size_t>(size) != want_bytes) {
    throw std::runtime_error("run_pipeline: noise file " + tela::parse::utf8_from_path(path) + " has " +
                             std::to_string(static_cast<long long>(size)) + " bytes, expected " +
                             std::to_string(want_bytes));
  }
  in.seekg(0, std::ios::beg);
  std::vector<float> out(count);
  if (!in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(want_bytes))) {
    throw std::runtime_error("run_pipeline: failed to read noise file " + tela::parse::utf8_from_path(path));
  }
  return out;
}

PipelineStats run_clip_with_models(const std::filesystem::path& input_video,
                                   const std::filesystem::path& output_video,
                                   const DitConfig& dit_cfg, const DitWeights& dit_weights,
                                   const FlashConfig& flash_cfg, const FlashWeights& flash_weights,
                                   const PipelineOptions& options) {
  if (input_video.empty() || output_video.empty()) {
    throw std::invalid_argument("run_pipeline: input and output paths must be non-empty");
  }
  if (options.max_frames < 0) throw std::invalid_argument("run_pipeline: max_frames must be non-negative");
  if (options.crf < 0 || options.crf > 51) throw std::invalid_argument("run_pipeline: crf must be 0..51");
  if (!std::isfinite(options.detail)) throw std::invalid_argument("run_pipeline: detail must be finite");

  PipelineStats stats;
  const auto t_total = std::chrono::steady_clock::now();
  tela::perf::RunScope perf_scope;
  const auto t_read = std::chrono::steady_clock::now();
  media::Clip clip = media::read_clip(input_video, options.max_frames);
  stats.read_ms = elapsed_ms(t_read);
  stats.input_frames = clip.count;
  stats.output_frames = clip.count;
  stats.input_width = clip.width;
  stats.input_height = clip.height;
  stats.output_width = clip.width * 2;
  stats.output_height = clip.height * 2;
  stats.fps_num = clip.fps_num;
  stats.fps_den = clip.fps_den;

  const int height = clip.height;
  const int width = clip.width;
  const int frames = clip.count;
  const int batch = 1;
  const std::vector<int> keyframes = relay_keyframes(frames);
  const int nk = static_cast<int>(keyframes.size());
  stats.keyframes = nk;

  tela::gpu::Stream stream = tela::gpu::Stream::create();
  tela::gpu::StreamSyncGuard sync_guard(stream.get());

  // ---- Stage A：关键帧 DiT（30 层 + chunk/cache）+ 1 步 euler → latent BF16 ----
  std::unique_ptr<DeviceBuffer<__nv_bfloat16>> latent;
  int latent_h = 0;
  int latent_w = 0;
  int latent_channels = 0;
  const auto t_a = std::chrono::steady_clock::now();
  {
    const DitConfig& cfg = dit_cfg;
    if (cfg.in_channels <= 0 || cfg.in_channels != cfg.out_channels) {
      throw std::runtime_error("run_pipeline: DiT in_channels/out_channels must match for 1-step euler");
    }
    if (cfg.latent_stride() <= 0) throw std::runtime_error("run_pipeline: invalid DiT latent_stride");
    latent_channels = cfg.in_channels;
    const LatentDims dims = relay_latent_size(height, width, cfg.latent_stride());
    latent_h = dims.height;
    latent_w = dims.width;
    const std::size_t latent_count = std::size_t(batch) * latent_channels * nk * latent_h * latent_w;
    if (latent_count == 0) throw std::runtime_error("run_pipeline: empty latent");

    std::vector<__nv_bfloat16> lq_host = build_lq_keyframes(clip, keyframes);
    latent = std::make_unique<DeviceBuffer<__nv_bfloat16>>(latent_count);
    DitModelRunner runner(dit_weights, batch, nk, latent_h, latent_w);

    DeviceBuffer<__nv_bfloat16> lq_dev(lq_host.size());
    upload_bytes(lq_host.data(), lq_dev.data(), lq_host.size() * sizeof(__nv_bfloat16), stream.get());

    std::vector<float> noise = options.noise_file.empty()
                                   ? generate_noise(latent_count, options.seed)
                                   : load_noise_file(options.noise_file, latent_count);
    DeviceBuffer<float> x_f32(latent_count);
    upload_bytes(noise.data(), x_f32.data(), latent_count * sizeof(float), stream.get());
    DeviceBuffer<__nv_bfloat16> x_bf16(latent_count);
    tela::norm::f32_to_bf16(x_f32.data(), x_bf16.data(), latent_count, stream.get());
    DeviceBuffer<__nv_bfloat16> v_bf16(latent_count);

    const OneStepSchedule schedule = one_step_schedule();
    const float timestep = schedule.timestep;
    DeviceBuffer<float> timestep_dev(1);
    upload_bytes(&timestep, timestep_dev.data(), sizeof(float), stream.get());

    runner.forward(v_bf16.data(), x_bf16.data(), lq_dev.data(), height, width, timestep_dev.data(),
                   dit_weights.positive_conditioning, stream.get());
    // KSampler：x 为 FP32 noise（DiT 输入用 BF16 副本），out = x - float(v)（FP32，原地）。
    euler_one_step(x_f32.data(), x_f32.data(), v_bf16.data(), latent_count, stream.get());
    tela::norm::f32_to_bf16(x_f32.data(), latent->data(), latent_count, stream.get());
    tela::gpu::sync_setup(stream.get());
  }
  stats.stage_a_ms = elapsed_ms(t_a);

  // ---- Stage B: Flash streaming decode -> RGB24 -> mp4 (T8.2) ----
  // No whole-clip [1,3,F,out_h,out_w] FP32 buffer (~9.5 GB for 720p/243) and no whole-clip lq FP32 (~2.4 GB):
  //   lq is uploaded frame by frame into one device buffer; each frame is converted to RGB24 inside the
  //   decode_stream sink, copied D2H, and fed straight into ClipWriter.
  int output_h = 0;
  int output_w = 0;
  const auto t_b = std::chrono::steady_clock::now();
  {
    const FlashConfig& fcfg = flash_cfg;
    if (fcfg.latent_channels != latent_channels) {
      throw std::runtime_error("run_pipeline: Flash latent_channels (" + std::to_string(fcfg.latent_channels) +
                               ") != DiT channels (" + std::to_string(latent_channels) + ")");
    }
    const LatentDims fdims = relay_latent_size(height, width, fcfg.latent_stride());
    if (fdims.height != latent_h || fdims.width != latent_w) {
      throw std::runtime_error("run_pipeline: DiT latent size (" + std::to_string(latent_h) + "x" +
                               std::to_string(latent_w) + ") != Flash latent size (" + std::to_string(fdims.height) +
                               "x" + std::to_string(fdims.width) + ")");
    }
    if (fcfg.upscale_factor != 2) {
      throw std::runtime_error("run_pipeline: RelayVSR x2 Flash weights required (got upscale_factor=" +
                               std::to_string(fcfg.upscale_factor) + ")");
    }
    output_h = height * fcfg.upscale_factor;
    output_w = width * fcfg.upscale_factor;
    stats.output_width = output_w;
    stats.output_height = output_h;

    FlashDecoder decoder(flash_weights, batch, latent_h, latent_w);
    tela::perf::state().record_fusion("rgb24_output", true);

    const std::size_t lq_frame_elems = std::size_t(height) * width * 3;
    const std::size_t out_pix_elems = std::size_t(batch) * output_h * output_w;
    DeviceBuffer<float> lq_dev(lq_frame_elems);
    std::vector<float> lq_host(lq_frame_elems);  // 单帧 lq 的 host 浮点转换缓冲（[0,1]）
    DeviceBuffer<std::uint8_t> rgb_dev(out_pix_elems * 3);
    std::vector<std::uint8_t> rgb_host(out_pix_elems * 3);

    media::VideoWriteOptions write_options;
    write_options.crf = options.crf;
    write_options.audio_source = input_video;
    if (options.max_frames > 0) write_options.duration_seconds = double(frames) / clip.fps;
    media::ClipWriter writer(output_video, frames, output_w, output_h, clip.fps_num, clip.fps_den, write_options);

    const auto t_decode = std::chrono::steady_clock::now();
    decoder.decode_stream(
        latent->data(), nk,
        [&](int frame) -> const float* {
          const std::uint8_t* src = clip.frames.data() + std::size_t(frame) * lq_frame_elems;
          for (std::size_t i = 0; i < lq_frame_elems; ++i) lq_host[i] = static_cast<float>(src[i]) / 255.0f;
          upload_bytes(lq_host.data(), lq_dev.data(), lq_frame_elems * sizeof(float), stream.get());
          return lq_dev.data();
        },
        frames, height, width, options.detail,
        [&](int frame, const __nv_bfloat16* decoded) {
          (void)frame;
          ops::decoded_bf16_to_rgb24_u8(decoded, rgb_dev.data(), batch, latent_h * fcfg.pixel_shuffle,
                                         latent_w * fcfg.pixel_shuffle, output_h, output_w, stream.get());
          CUDA_CHECK(cudaMemcpyAsync(rgb_host.data(), rgb_dev.data(), rgb_host.size(), cudaMemcpyDeviceToHost,
                                     stream.get()));
          tela::gpu::sync_download(stream.get());
          writer.write_frame(rgb_host.data());
          const std::size_t used = tela::vram::self_used_bytes();
          if (used > stats.peak_vram_bytes) stats.peak_vram_bytes = used;
        },
        stream.get());
    writer.finish();
    stats.decode_ms = elapsed_ms(t_decode);
    const std::size_t used_end = tela::vram::self_used_bytes();
    if (used_end > stats.peak_vram_bytes) stats.peak_vram_bytes = used_end;
  }
  stats.stage_b_ms = elapsed_ms(t_b);

  latent.reset();
  std::vector<std::uint8_t>().swap(clip.frames);

  stats.total_ms = elapsed_ms(t_total);
  std::printf("%s\n", format_perf_summary(stats).c_str());
  return stats;
}

}  // namespace

struct PipelineSession::Impl {
  DitConfig dit_cfg;
  std::unique_ptr<DitWeights> dit_weights;
  FlashConfig flash_cfg;
  std::unique_ptr<FlashWeights> flash_weights;
  double dit_load_ms = 0.0;
  double flash_load_ms = 0.0;
};

PipelineSession::PipelineSession(const std::filesystem::path& dit_ckpt, const std::filesystem::path& flash_ckpt)
    : impl_(std::make_unique<Impl>()) {
  if (dit_ckpt.empty() || flash_ckpt.empty()) {
    throw std::invalid_argument("PipelineSession: DiT and Flash checkpoint paths must be non-empty");
  }
  if (!std::filesystem::exists(dit_ckpt)) {
    throw std::runtime_error("PipelineSession: DiT checkpoint not found: " + tela::parse::utf8_from_path(dit_ckpt));
  }
  if (!std::filesystem::exists(flash_ckpt)) {
    throw std::runtime_error("PipelineSession: Flash checkpoint not found: " +
                             tela::parse::utf8_from_path(flash_ckpt));
  }

  tela::gpu::Stream stream = tela::gpu::Stream::create();
  tela::gpu::StreamSyncGuard sync_guard(stream.get());

  {
    const auto t_load = std::chrono::steady_clock::now();
    tela::Safetensors dit_file(dit_ckpt);
    impl_->dit_cfg = load_dit_config(dit_file);
    const DitConfig& cfg = impl_->dit_cfg;
    if (cfg.in_channels <= 0 || cfg.in_channels != cfg.out_channels) {
      throw std::runtime_error("PipelineSession: DiT in_channels/out_channels must match for 1-step euler");
    }
    if (cfg.latent_stride() <= 0) throw std::runtime_error("PipelineSession: invalid DiT latent_stride");
    impl_->dit_weights = load_dit_weights(dit_file, cfg, stream.get());
    tela::gpu::sync_setup(stream.get());
    impl_->dit_load_ms = elapsed_ms(t_load);
  }
  {
    const auto t_load = std::chrono::steady_clock::now();
    tela::Safetensors flash_file(flash_ckpt);
    impl_->flash_cfg = load_flash_config(flash_file);
    const FlashConfig& fcfg = impl_->flash_cfg;
    if (fcfg.latent_channels != impl_->dit_cfg.in_channels) {
      throw std::runtime_error("PipelineSession: Flash latent_channels (" + std::to_string(fcfg.latent_channels) +
                               ") != DiT channels (" + std::to_string(impl_->dit_cfg.in_channels) + ")");
    }
    if (fcfg.latent_stride() != impl_->dit_cfg.latent_stride()) {
      throw std::runtime_error("PipelineSession: Flash latent_stride != DiT latent_stride");
    }
    if (fcfg.upscale_factor != 2) {
      throw std::runtime_error("PipelineSession: RelayVSR x2 Flash weights required (got upscale_factor=" +
                               std::to_string(fcfg.upscale_factor) + ")");
    }
    impl_->flash_weights = load_flash_weights(flash_file, fcfg, stream.get());
    tela::gpu::sync_setup(stream.get());
    impl_->flash_load_ms = elapsed_ms(t_load);
  }
}

PipelineSession::~PipelineSession() = default;

PipelineStats PipelineSession::run(const std::filesystem::path& input_video, const std::filesystem::path& output_video,
                                   const PipelineOptions& options) {
  if (!impl_ || !impl_->dit_weights || !impl_->flash_weights) {
    throw std::runtime_error("PipelineSession: invalid session state");
  }
  return run_clip_with_models(input_video, output_video, impl_->dit_cfg, *impl_->dit_weights, impl_->flash_cfg,
                              *impl_->flash_weights, options);
}

double PipelineSession::dit_load_ms() const noexcept { return impl_ ? impl_->dit_load_ms : 0.0; }
double PipelineSession::flash_load_ms() const noexcept { return impl_ ? impl_->flash_load_ms : 0.0; }

std::size_t PipelineSession::dit_weight_bytes() const noexcept {
  return (impl_ && impl_->dit_weights) ? impl_->dit_weights->arena_bytes : 0;
}

std::size_t PipelineSession::flash_weight_bytes() const noexcept {
  return (impl_ && impl_->flash_weights) ? impl_->flash_weights->device_bytes : 0;
}

PipelineStats run_pipeline(const std::filesystem::path& input_video, const std::filesystem::path& output_video,
                           const std::filesystem::path& dit_ckpt, const std::filesystem::path& flash_ckpt,
                           const PipelineOptions& options) {
  PipelineSession session(dit_ckpt, flash_ckpt);
  return session.run(input_video, output_video, options);
}

std::string format_perf_summary(const PipelineStats& stats) {
  const tela::perf::Snapshot snap = tela::perf::state().snapshot();
  std::string line = "[relay:perf] cuda_graph=" + tela::perf::state().cuda_graph_summary();
  for (const auto& [name, fusion] : snap.fusions) {
    if (!fusion.seen) continue;
    line += " " + name + "=";
    line += fusion.off.reason ? "OFF(" + perf_token(fusion.off.reason) + ")" : "ON";
  }

  std::string fallback;
  auto add_fallback = [&](const std::string& token) {
    if (!fallback.empty()) fallback += ";";
    fallback += token;
  };
  if (snap.graph.seen && snap.graph.off.warn && snap.graph.off.reason) {
    add_fallback("cuda_graph:" + perf_token(snap.graph.off.reason));
  }
  for (const auto& [name, fusion] : snap.fusions) {
    if (fusion.seen && fusion.off.warn && fusion.off.reason) {
      add_fallback(perf_token(name) + ":" + perf_token(fusion.off.reason));
    }
  }
  for (const auto& [tag, info] : snap.notes) {
    const std::string reason = info.second.empty() ? std::string("fallback") : info.second;
    add_fallback(perf_token(tag) + "(x" + std::to_string(info.first) + ":" + perf_token(reason) + ")");
  }
  line += " fallback=" + (fallback.empty() ? std::string("none") : fallback);

  char buf[320];
  std::snprintf(buf, sizeof(buf),
                " read=%.1fms dit=%.1fms vae=%.1fms decode=%.1fms total=%.1fms peak_vram=%.1fMiB", stats.read_ms,
                stats.stage_a_ms, stats.stage_b_ms, stats.decode_ms, stats.total_ms,
                double(stats.peak_vram_bytes) / 1048576.0);
  line += buf;
  return line;
}

}  // namespace relay
