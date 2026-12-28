#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace relay {

// 上游 `relay_keyframes(frames) = list(range(0, frames-1, 15)) + [frames-1]`
// （`model_vsr.py:31-32`）。frames <= 0 抛 std::invalid_argument。
std::vector<int> relay_keyframes(int frames);

struct LatentDims {
  int height = 0;
  int width = 0;
};

// 上游 `relay_latent_size(h, w, latent_stride) = (ceil(h/(stride*2))*2, ceil(w/(stride*2))*2)`
// （`model_vsr.py:35-38`）。参数非正抛 std::invalid_argument。
LatentDims relay_latent_size(int height, int width, int latent_stride);

// KSampler 固定配置（steps=1、cfg=1、euler、simple、denoise=1）下的 flow 调度：
//   sigmas = [1.0, 0.0]（comfy/samplers.py simple_scheduler）
//   timestep = sigma * multiplier = 1000.0（model_sampling.py:325，multiplier=1000）
struct OneStepSchedule {
  float sigma = 1.0f;
  float sigma_next = 0.0f;
  float timestep = 1000.0f;
};

constexpr OneStepSchedule one_step_schedule() noexcept { return OneStepSchedule{1.0f, 0.0f, 1000.0f}; }

// C++ 端确定性标准正态噪声（N(0,1)，FP32，长度 count）。
// PARITY.md #23：不要求逐位复现 torch Philox；对拍时直接喂同一份噪声张量，seed 只用于 C++ 自身复现。
std::vector<float> generate_noise(std::size_t count, std::uint64_t seed);

// 1 步 flow euler（ComfyUI sigma=[1,0]）：
//   x      FP32 latent（KSampler 里的 noise，float32）
//   v      DiT 输出 BF16（model_output）
//   out    FP32 = x - float(v)（与 ComfyUI sample_euler + CONST.calculate_denoised 位同）
// 允许 out == x（原地更新）。
void euler_one_step(float* out, const float* x, const __nv_bfloat16* v, std::size_t count, cudaStream_t stream);

// ---------------------------------------------------------------------------
// T7.2 整链：mp4 → 关键帧 DiT（1 步 euler）→ Flash 逐帧解码 → mp4
// ---------------------------------------------------------------------------

struct PipelineOptions {
  float detail = 1.0f;        // Flash residual 缩放（1.0 = 完整模型输出）
  std::uint64_t seed = 0;     // C++ 自有 N(0,1) 噪声 seed（同 seed 可复现）
  int max_frames = 0;         // > 0 时只处理前 N 帧（调试/截短；音轨同步截到对应时长）
  int crf = 16;               // 输出 mp4 的 libx264 CRF
  // 可选：直接提供 N(0,1) FP32 latent noise（raw little-endian，大小必须为
  // batch * latent_channels * nk * latent_h * latent_w 个 float）。非空时忽略 seed。
  // T7.4 与 ComfyUI KSampler 同噪声对拍用（PARITY #23）。
  std::filesystem::path noise_file;
};

struct PipelineStats {
  int input_frames = 0;
  int output_frames = 0;
  int input_width = 0;
  int input_height = 0;
  int output_width = 0;
  int output_height = 0;
  int fps_num = 0;
  int fps_den = 0;
  int keyframes = 0;
  double read_ms = 0.0;
  double stage_a_ms = 0.0;
  double stage_b_ms = 0.0;
  double decode_ms = 0.0;        // Stage B 内 decode_stream 到 finish 的墙钟（T8.2）
  double write_ms = 0.0;         // Stage B 流式写盘后恒为 0（保留字段兼容）
  double total_ms = 0.0;         // 整条 run_pipeline 墙钟（T8.3）
  std::size_t peak_vram_bytes = 0;  // Stage B 结束时的进程显存占用（vram::self_used_bytes）
};

// 可复用推理会话（T9.1）：构造时一次性加载 DiT + Flash 权重，后续 run() 只分配该片
// 工作空间（DitModelRunner / FlashDecoder / ClipWriter），不在片间卸载/重载权重。
// run() 与 run_pipeline() 的单片输出、[relay:perf] 行和异常语义一致；同一 session 可按
// 任意顺序处理不同分辨率/帧数的视频。对象不可拷贝/移动，析构时释放权重。
class PipelineSession {
 public:
  PipelineSession(const std::filesystem::path& dit_ckpt, const std::filesystem::path& flash_ckpt);
  ~PipelineSession();
  PipelineSession(const PipelineSession&) = delete;
  PipelineSession& operator=(const PipelineSession&) = delete;
  PipelineSession(PipelineSession&&) = delete;
  PipelineSession& operator=(PipelineSession&&) = delete;

  PipelineStats run(const std::filesystem::path& input_video, const std::filesystem::path& output_video,
                    const PipelineOptions& options = {});

  double dit_load_ms() const noexcept;
  double flash_load_ms() const noexcept;
  std::size_t dit_weight_bytes() const noexcept;
  std::size_t flash_weight_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// 单片便捷入口：等价于构造一个 PipelineSession 并调用 run()（权重只加载一次，结束后释放）。
// 权重的加载时间不计入 PipelineStats 的阶段耗时/总耗时；需要跨片复用请直接持有 PipelineSession。
// DiT/Flash 权重均从显式路径加载。任何 I/O、校验或 CUDA 失败抛异常。
PipelineStats run_pipeline(const std::filesystem::path& input_video, const std::filesystem::path& output_video,
                           const std::filesystem::path& dit_ckpt, const std::filesystem::path& flash_ckpt,
                           const PipelineOptions& options = {});

// T8.3：把当前 tela::perf::state() 的融合状态 / CUDA Graph / 回退原因与统计字段格式化成单行
// `[relay:perf] ...`（不含换行）。字段：cuda_graph=..., 各融合 name=ON/OFF(reason),
// fallback=none 或分号分隔的降级原因, read/dit/vae/decode/total（ms）, peak_vram（MiB）。
std::string format_perf_summary(const PipelineStats& stats);

}  // namespace relay
