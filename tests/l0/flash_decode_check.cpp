// T5.4 验收：RelayFlash.decode 的窗口 / 帧循环 + 帧收集（整段输出对拍）。
//
// 用法：flash_decode_check <dump_dir> <flash_ckpt>
//   dump 由 tools/parity_dump.py --case flash_decode 生成：
//     fd_*  : 31 帧 → keyframes [0,15,30] → 2 个窗口（w0 写 0..15；w1 跳过共享帧 15 写 16..30），
//             lq 120×184 → pad 到 128×192 → decoded 256×384 → crop 回 240×368
//     fd1_* : 1 帧边界（keyframes=[0] → 单窗口 (0,0)）
//   参考是 ComfyUI RelayFlash.decode 的返回值（FP32 in [0,1]）。
//
// 判据：输出是经过 chaotic attention 的整段链（见 REFERENCE §3.12）→ 统计判据
//   mean_abs ≤ 0.01（像素范围 [0,1] 的 1%），另打印 PSNR 与逐帧 mean_abs 区间。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/flash.h"
#include "models/relayvsr/flash_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[flash-decode] %-60s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

struct Err {
  double max_abs = 0, mean_abs = 0, mse = 0;
  double ref_absmax = 0, ref_mean = 0;
};

Err compare_f32(const std::vector<float>& got, const float* ref) {
  Err e;
  double sum = 0, sq = 0, refsum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = got[i], b = ref[i];
    e.ref_absmax = std::max(e.ref_absmax, std::fabs(b));
    refsum += std::fabs(b);
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    sq += d * d;
  }
  const double n = double(got.size());
  e.mean_abs = sum / n;
  e.mse = sq / n;
  e.ref_mean = refsum / n;
  return e;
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
  DeviceBuf(DeviceBuf&& o) noexcept : ptr(std::exchange(o.ptr, nullptr)) {}
  DeviceBuf& operator=(DeviceBuf&& o) noexcept {
    if (ptr) cudaFree(ptr);
    ptr = std::exchange(o.ptr, nullptr);
    return *this;
  }
};

std::vector<float> download_f32(const float* dev, std::size_t count, cudaStream_t stream) {
  std::vector<float> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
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
    std::printf("[flash-decode] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: flash_decode_check <dump_dir> <flash_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::FlashConfig cfg = relay::load_flash_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::FlashWeights> weights = relay::load_flash_weights(file, cfg, stream);

  constexpr int b = 1, h = 16, w = 24;
  constexpr int lq_h = 120, lq_w = 184;
  constexpr int out_h = lq_h * 2, out_w = lq_w * 2;
  relay::FlashDecoder dec(*weights, b, h, w);

  struct Case {
    const char* prefix;
    int frames;
    int nk;
  };
  const Case cases[] = {{"fd", 31, 3}, {"fd1", 1, 1}};

  for (const Case& c : cases) {
    const std::string p(c.prefix);
    const auto& latent = dump.at(p + "_latent");
    const auto& lq = dump.at(p + "_lq");
    const auto& ref = dump.at(p + "_out");
    const std::size_t lat_numel = std::size_t(b) * cfg.latent_channels * c.nk * h * w;
    const std::size_t lq_numel = std::size_t(c.frames) * lq_h * lq_w * 3;
    const std::size_t out_numel = std::size_t(b) * 3 * c.frames * out_h * out_w;
    check(latent.numel() == lat_numel, p + ": latent numel == 48*nk*h*w");
    check(lq.numel() == lq_numel, p + ": lq numel == frames*120*184*3");
    check(ref.numel() == out_numel && ref.dtype == "float32", p + ": out numel == 3*frames*240*368 (f32)");

    DeviceBuf<__nv_bfloat16> dlat(lat_numel);
    DeviceBuf<float> dlq(lq_numel), dout(out_numel);
    upload(latent.data.data(), dlat.ptr, lat_numel * sizeof(__nv_bfloat16), stream);
    upload(lq.data.data(), dlq.ptr, lq_numel * sizeof(float), stream);

    dec.decode(dlat.ptr, c.nk, dlq.ptr, c.frames, lq_h, lq_w, 1.0f, dout.ptr, stream);
    const std::vector<float> got = download_f32(dout.ptr, out_numel, stream);
    const float* refp = ref.as<float>();
    if (argc >= 4) {
      char fname[512];
      std::snprintf(fname, sizeof(fname), "%s/%s_got.bin", argv[3], c.prefix);
      if (std::FILE* f = std::fopen(fname, "wb")) {
        std::fwrite(got.data(), sizeof(float), got.size(), f);
        std::fclose(f);
      }
    }
    const Err e = compare_f32(got, refp);
    const double psnr = e.mse > 0 ? 10.0 * std::log10(1.0 / e.mse) : 99.0;
    std::printf("[flash-decode] %-6s mean_abs=%.3e max_abs=%.3e (ref mean %.3f / max %.3f) mse=%.3e psnr=%.2f dB\n",
                p.c_str(), e.mean_abs, e.max_abs, e.ref_mean, e.ref_absmax, e.mse, psnr);
    check(e.mean_abs <= 0.01, p + ": mean_abs <= 0.01 (1% of [0,1])");

    // 逐帧统计：每帧 mean_abs 的区间
    double fmin = 1e9, fmax = 0;
    const std::size_t fnum = std::size_t(b) * 3 * out_h * out_w;
    for (int f = 0; f < c.frames; ++f) {
      double s = 0;
      for (std::size_t i = 0; i < fnum; ++i) s += std::fabs(got[std::size_t(f) * fnum + i] - refp[std::size_t(f) * fnum + i]);
      const double m = s / double(fnum);
      fmin = std::min(fmin, m);
      fmax = std::max(fmax, m);
    }
    std::printf("[flash-decode] %-6s per-frame mean_abs: min %.3e  max %.3e\n", p.c_str(), fmin, fmax);
    check(fmax <= 0.01, p + ": every frame mean_abs <= 0.01");
  }

  // 错误路径
  {
    const auto& latent = dump.at("fd_latent");
    const auto& lq = dump.at("fd_lq");
    DeviceBuf<__nv_bfloat16> dlat(latent.numel());
    DeviceBuf<float> dlq(lq.numel()), dout(4096);
    upload(latent.data.data(), dlat.ptr, latent.numel() * sizeof(__nv_bfloat16), stream);
    upload(lq.data.data(), dlq.ptr, lq.numel() * sizeof(float), stream);
    auto rejects = [&](auto&& fn) {
      try {
        fn();
        return false;
      } catch (const std::invalid_argument&) {
        return true;
      }
    };
    check(rejects([&] { dec.decode(dlat.ptr, 2, dlq.ptr, 31, lq_h, lq_w, 1.0f, dout.ptr, stream); }),
          "rejects n_keyframes mismatch");
    check(rejects([&] { dec.decode(dlat.ptr, 3, dlq.ptr, 31, 104, lq_w, 1.0f, dout.ptr, stream); }),
          "rejects latent size mismatch (lq 104 -> relay_latent_size 14 != 16)");
    check(rejects([&] { dec.decode(dlat.ptr, 3, dlq.ptr, 0, lq_h, lq_w, 1.0f, dout.ptr, stream); }),
          "rejects frames == 0");
  }

  std::printf("[flash-decode] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
