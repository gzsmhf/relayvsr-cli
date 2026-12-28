// T5.3 验收：decode_frame 完整输出
//   spatial_head(Linear 512→1024 + SiLU) → residual_projection(1024→768) → transpose → pixel_shuffle(16)
//   → * detail → + bicubic(lr, 2×)
//
// 用法：flash_finish_check <dump_dir> <flash_ckpt>
//   dump 由 tools/parity_dump.py --case flash_finish 生成（1 帧，latent 84×152，lr 672×1216）。
//   参考是 ComfyUI RelayFlash.decode_frame 的返回值（detail=1.0 与 detail=0.5 各一份）；
//   输入 x（block 栈输出）与 lr 也来自 dump → 隔离 finish 段，纯确定性链 → max_abs ≤ 2% of peak。
//
//   out 形状 [1, 3, 1344, 2432]（= lr 的 2×；84×16 = 672×2，152×16 = 1216×2）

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
  std::printf("[flash-finish] %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint16_t bits(__nv_bfloat16 v) {
  std::uint16_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

struct Err {
  double max_abs = 0, mean_abs = 0, max_rel = 0;
  double ref_absmax = 0;
  std::size_t exact = 0, total = 0;
};

Err compare_bf16(const std::vector<__nv_bfloat16>& got, const __nv_bfloat16* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
    if (bits(got[i]) == bits(ref[i])) ++e.exact;
    e.ref_absmax = std::max(e.ref_absmax, std::fabs(b));
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    if (std::fabs(b) > 0.1) e.max_rel = std::max(e.max_rel, d / std::fabs(b));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

void report(const char* label, const Err& e) {
  std::printf("[flash-finish] %-16s max_abs=%.3e (%.3f%% of peak %.3f) mean_abs=%.3e exact=%zu/%zu (%.2f%%)\n", label,
              e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs, e.exact,
              e.total, 100.0 * double(e.exact) / double(e.total));
}

bool within_peak(const Err& e) { return e.max_abs <= 0.02 * e.ref_absmax; }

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

std::vector<__nv_bfloat16> download(const __nv_bfloat16* dev, std::size_t count, cudaStream_t stream) {
  std::vector<__nv_bfloat16> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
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
    std::printf("[flash-finish] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: flash_finish_check <dump_dir> <flash_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::FlashConfig cfg = relay::load_flash_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::FlashWeights> weights = relay::load_flash_weights(file, cfg, stream);

  const int b = 1, h = 84, w = 152;
  const int r = cfg.pixel_shuffle;
  const std::size_t tokens = std::size_t(b) * h * w;
  const std::size_t lr_numel = std::size_t(b) * 3 * (h * cfg.latent_stride()) * (w * cfg.latent_stride());
  const std::size_t out_numel = std::size_t(b) * 3 * (h * r) * (w * r);

  const auto& xref = dump.at("ff_x");
  const auto& lr = dump.at("ff_lr");
  const auto& ref1 = dump.at("ff_dec1");
  const auto& ref05 = dump.at("ff_dec05");
  check(xref.numel() == tokens * cfg.dim, "ff_x numel == tokens*dim");
  check(lr.numel() == lr_numel, "ff_lr numel == 3*672*1216");
  check(ref1.numel() == out_numel && ref05.numel() == out_numel, "ff_dec numel == 3*1344*2432");
  check(ref1.shape == std::vector<std::int64_t>{1, 3, h * r, w * r}, "ff_dec1 shape [1,3,1344,2432]");
  check(h * r == h * cfg.latent_stride() * cfg.upscale_factor, "pixel_shuffle output == lr * upscale_factor");

  relay::FlashDecoder dec(*weights, b, h, w);

  DeviceBuf<__nv_bfloat16> dx(xref.numel()), dlr(lr.numel()), dout(out_numel);
  upload(xref.data.data(), dx.ptr, xref.numel() * sizeof(__nv_bfloat16), stream);
  upload(lr.data.data(), dlr.ptr, lr.numel() * sizeof(__nv_bfloat16), stream);

  // detail = 1.0（不缩放）
  dec.finish_frame(dx.ptr, dlr.ptr, 1.0f, dout.ptr, stream);
  {
    const Err e = compare_bf16(download(dout.ptr, out_numel, stream), ref1.as<__nv_bfloat16>());
    report("detail=1.0", e);
    check(within_peak(e), "finish_frame(detail=1.0): max_abs <= 2% of ref peak");
  }
  // detail = 0.5（残差缩放）
  dec.finish_frame(dx.ptr, dlr.ptr, 0.5f, dout.ptr, stream);
  {
    const Err e = compare_bf16(download(dout.ptr, out_numel, stream), ref05.as<__nv_bfloat16>());
    report("detail=0.5", e);
    check(within_peak(e), "finish_frame(detail=0.5): max_abs <= 2% of ref peak");
  }

  std::printf("[flash-finish] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
