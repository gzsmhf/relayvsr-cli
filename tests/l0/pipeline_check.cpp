// T7.1 验收：关键帧调度 + latent 尺寸 + 1 步 euler 调度/输出 + C++ 噪声生成。
//
// 用法：pipeline_check <dump_dir>
//   dump 由 tools/parity_dump.py --case pipeline 生成（ComfyUI 真实 model_sampling / sample_euler）：
//     pipe_kf_<frames>      ComfyUI relay_keyframes(frames)（frames=1,2,15,16,30,31,60,243,244）
//     pipe_latent_sizes     relay_latent_size(h,w,8) 的 5 组结果
//     pipe_sigmas           calculate_sigmas(ms, "simple", 1) = [1,0]
//     pipe_timestep         ms.timestep(sigmas[0]) = [1000]
//     pipe_euler_x/v/out    同一 x(FP32)+v(BF16) 经 ComfyUI sample_euler 得到 out=x-v (FP32)
//
// 判据：keyframes / latent 尺寸 / 调度值逐一相等；euler 输出 bit-exact；
//        C++ 自有 RNG 噪声可复现、统计为 N(0,1)（PARITY #23 不要求与 torch Philox 位同）。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/pipeline.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[pipeline] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint32_t fbits(float v) {
  std::uint32_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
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

template <class T>
std::vector<T> download(const T* dev, std::size_t count, cudaStream_t stream) {
  std::vector<T> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

void upload(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[pipeline] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: pipeline_check <dump_dir>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);

  // ---- 1) keyframes ----
  const int kf_frames[] = {1, 2, 15, 16, 30, 31, 60, 243, 244};
  for (int frames : kf_frames) {
    const auto got = relay::relay_keyframes(frames);
    const auto& ref = dump.at("pipe_kf_" + std::to_string(frames));
    const float* rp = ref.as<float>();
    bool ok = got.size() == ref.numel();
    for (std::size_t i = 0; ok && i < got.size(); ++i) ok = (static_cast<float>(got[i]) == rp[i]);
    check(ok, "relay_keyframes(" + std::to_string(frames) + ") == ComfyUI");
  }
  {
    bool threw = false;
    try {
      (void)relay::relay_keyframes(0);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "relay_keyframes(0) throws invalid_argument");
  }

  // ---- 2) latent 尺寸 ----
  const int pairs[5][2] = {{672, 1216}, {720, 1280}, {480, 640}, {1080, 1920}, {100, 100}};
  const auto& lat_ref = dump.at("pipe_latent_sizes");
  const float* lp = lat_ref.as<float>();
  bool lat_ok = lat_ref.numel() == 10;
  for (int i = 0; lat_ok && i < 5; ++i) {
    const relay::LatentDims d = relay::relay_latent_size(pairs[i][0], pairs[i][1], 8);
    lat_ok = (static_cast<float>(d.height) == lp[i * 2]) && (static_cast<float>(d.width) == lp[i * 2 + 1]);
  }
  check(lat_ok, "relay_latent_size(..., 8) == ComfyUI (5 resolutions)");
  {
    bool threw = false;
    try {
      (void)relay::relay_latent_size(0, 10, 8);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "relay_latent_size rejects non-positive height");
  }

  // ---- 3) 1-step schedule ----
  const auto& sig_ref = dump.at("pipe_sigmas");
  const auto& t_ref = dump.at("pipe_timestep");
  const relay::OneStepSchedule s = relay::one_step_schedule();
  check(sig_ref.numel() == 2 && t_ref.numel() == 1, "dump sigmas[2] / timestep[1]");
  check(fbits(s.sigma) == fbits(sig_ref.as<float>()[0]) && fbits(s.sigma_next) == fbits(sig_ref.as<float>()[1]),
        "one_step_schedule sigmas == [1.0, 0.0] (bit-exact)");
  check(fbits(s.timestep) == fbits(t_ref.as<float>()[0]), "one_step_schedule timestep == 1000.0 (bit-exact)");

  // ---- 4) euler one step ----
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  {
    const auto& x_ref = dump.at("pipe_euler_x");
    const auto& v_ref = dump.at("pipe_euler_v");
    const auto& out_ref = dump.at("pipe_euler_out");
    check(x_ref.numel() == v_ref.numel() && x_ref.numel() == out_ref.numel(), "euler dump shapes match");
    DeviceBuf<float> dx(x_ref.numel()), dout(x_ref.numel());
    DeviceBuf<__nv_bfloat16> dv(v_ref.numel());
    upload(x_ref.data.data(), dx.ptr, x_ref.numel() * sizeof(float), stream);
    upload(v_ref.data.data(), dv.ptr, v_ref.numel() * sizeof(__nv_bfloat16), stream);
    relay::euler_one_step(dout.ptr, dx.ptr, dv.ptr, x_ref.numel(), stream);
    const auto got = download(dout.ptr, x_ref.numel(), stream);
    const float* rp = out_ref.as<float>();
    std::size_t exact = 0;
    double max_abs = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (fbits(got[i]) == fbits(rp[i])) ++exact;
      max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(rp[i])));
    }
    std::printf("[pipeline] euler one_step: max_abs=%.3e exact=%zu/%zu (%.2f%%)\n", max_abs, exact, got.size(),
                100.0 * double(exact) / double(got.size()));
    check(exact == got.size(), "euler_one_step == ComfyUI sample_euler (bit-exact, x-v FP32)");
  }

  // ---- 5) C++ 自有噪声生成 ----
  {
    const auto a = relay::generate_noise(100000, 1234567);
    const auto b = relay::generate_noise(100000, 1234567);
    const auto c = relay::generate_noise(100000, 1234568);
    bool same = (a.size() == b.size());
    bool diff = false;
    bool finite = true;
    double sum = 0, sumsq = 0;
    for (std::size_t i = 0; same && i < a.size(); ++i) {
      same = (fbits(a[i]) == fbits(b[i]));
      if (fbits(a[i]) != fbits(c[i])) diff = true;
      if (!std::isfinite(a[i])) finite = false;
      sum += a[i];
      sumsq += double(a[i]) * a[i];
    }
    const double mean = sum / double(a.size());
    const double stddev = std::sqrt(std::max(0.0, sumsq / double(a.size()) - mean * mean));
    std::printf("[pipeline] noise: mean=%.4f std=%.4f deterministic=%d seed-dependent=%d finite=%d\n", mean, stddev,
                same ? 1 : 0, diff ? 1 : 0, finite ? 1 : 0);
    check(same && diff && finite, "generate_noise deterministic, seed-dependent, finite");
    check(std::fabs(mean) < 0.02 && std::fabs(stddev - 1.0) < 0.02, "generate_noise ~ N(0,1) (99k samples)");
    const auto odd = relay::generate_noise(100001, 7);
    check(odd.size() == 100001 && std::isfinite(odd.back()), "generate_noise handles odd count");
  }

  std::printf("[pipeline] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
