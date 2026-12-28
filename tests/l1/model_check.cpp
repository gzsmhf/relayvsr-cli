// T8.4 L1：整模型权重加载 + 最小前向确定性 oracle。
//
// 用法：l1_model_check <dit_ckpt> <flash_ckpt>
//   - DiT：1434 张量全部映射/跳过，30 层权重结构完整；2 帧（latent 12×20，lq 90×150）
//     两次普通前向输出逐位一致且有限/非零。
//   - Flash：200 张量映射/显式忽略（condition_rgb_projection.*），F32→BF16 误差 ≤ 2^-8；
//     4 帧（latent 16×24，lq 120×184）decode_stream 两次 RGB24 输出逐字节一致且非退化。

#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/dit_weights.h"
#include "models/relayvsr/flash.h"
#include "models/relayvsr/flash_weights.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[l1] %-66s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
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

std::vector<__nv_bfloat16> download_bf16(const __nv_bfloat16* dev, std::size_t count, cudaStream_t stream) {
  std::vector<__nv_bfloat16> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

std::vector<std::uint8_t> download_u8(const std::uint8_t* dev, std::size_t count, cudaStream_t stream) {
  std::vector<std::uint8_t> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), dev, count, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

void test_dit(const std::filesystem::path& path, cudaStream_t stream) {
  const tela::Safetensors file(path);
  const relay::DitConfig cfg = relay::load_dit_config(file);
  const std::unique_ptr<relay::DitWeights> weights = relay::load_dit_weights(file, cfg, stream);
  check(file.names().size() == 1434 && weights->blocks.size() == static_cast<std::size_t>(cfg.num_layers),
        "DiT weights: 1434 tensors, layers == num_layers");
  check(weights->mapped_tensors + weights->skipped_tensors == 1434,
        "DiT weights: every tensor mapped or skipped");
  check(weights->payload_bytes > 0 && weights->arena_bytes >= weights->payload_bytes,
        "DiT weights: arena contains full payload");
  check(weights->positive_conditioning != nullptr && weights->head_weight != nullptr,
        "DiT weights: head + conditioning bound");

  constexpr int batch = 1, frames = 2, lat_h = 12, lat_w = 20, lq_h = 90, lq_w = 150;
  const std::size_t latent_count = std::size_t(batch) * cfg.in_channels * frames * lat_h * lat_w;
  const std::size_t lq_count = std::size_t(3) * frames * lq_h * lq_w;
  std::vector<__nv_bfloat16> hx(latent_count), hlq(lq_count);
  for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16_rn(float(int(i % 31) - 15) * 0.0625f);
  for (std::size_t i = 0; i < hlq.size(); ++i) hlq[i] = __float2bfloat16_rn(float(int(i % 19) - 9) * 0.125f);
  DeviceBuf<__nv_bfloat16> dx(hx.size()), dlq(hlq.size()), dout(latent_count);
  DeviceBuf<float> dt(1);
  const float timestep = 1000.0f;
  upload(hx.data(), dx.ptr, hx.size() * sizeof(__nv_bfloat16), stream);
  upload(hlq.data(), dlq.ptr, hlq.size() * sizeof(__nv_bfloat16), stream);
  upload(&timestep, dt.ptr, sizeof(float), stream);

  relay::DitModelRunner runner(*weights, batch, frames, lat_h, lat_w);
  runner.set_graph_enabled(false);
  check(runner.chunks().size() == 1 && !runner.uses_cache(), "DiT runner: 2 frames is one chunk without cache");

  runner.forward(dout.ptr, dx.ptr, dlq.ptr, lq_h, lq_w, dt.ptr, weights->positive_conditioning, stream);
  const auto out1 = download_bf16(dout.ptr, latent_count, stream);
  runner.forward(dout.ptr, dx.ptr, dlq.ptr, lq_h, lq_w, dt.ptr, weights->positive_conditioning, stream);
  const auto out2 = download_bf16(dout.ptr, latent_count, stream);
  check(out1.size() == out2.size() && std::memcmp(out1.data(), out2.data(), latent_count * sizeof(__nv_bfloat16)) == 0,
        "DiT forward: two runs bit-identical");
  bool finite = true, nonzero = false;
  double max_abs = 0;
  for (const auto& v : out1) {
    const float f = __bfloat162float(v);
    finite = finite && std::isfinite(f);
    max_abs = std::max(max_abs, std::fabs(double(f)));
    if (f != 0.0f) nonzero = true;
  }
  std::printf("[l1] DiT latent: max_abs=%.4f finite=%d nonzero=%d\n", max_abs, finite ? 1 : 0, nonzero ? 1 : 0);
  check(finite && nonzero && max_abs > 0.01, "DiT forward: finite, nonzero latent");
}

void test_flash(const std::filesystem::path& path, cudaStream_t stream) {
  const tela::Safetensors file(path);
  const relay::FlashConfig cfg = relay::load_flash_config(file);
  const std::unique_ptr<relay::FlashWeights> weights = relay::load_flash_weights(file, cfg, stream);
  check(file.names().size() == 200 && weights->blocks.size() == static_cast<std::size_t>(cfg.depth),
        "Flash weights: 200 tensors, blocks == depth");
  check(weights->mapped_tensors + weights->ignored_tensors == 200 && weights->ignored_tensors == 2,
        "Flash weights: 198 mapped + 2 ignored");
  check(weights->cast.max_rel <= 0.0039, "Flash weights: F32->BF16 max_rel <= 2^-8");

  constexpr int batch = 1, frames = 4, lat_h = 16, lat_w = 24, lq_h = 120, lq_w = 184, nk = 2;
  constexpr int dec_h = lat_h * 16, dec_w = lat_w * 16, out_h = lq_h * 2, out_w = lq_w * 2;
  const std::size_t latent_count = std::size_t(batch) * 48 * nk * lat_h * lat_w;
  const std::size_t lq_count = std::size_t(frames) * lq_h * lq_w * 3;
  const std::size_t rgb_count = std::size_t(frames) * out_h * out_w * 3;
  std::vector<__nv_bfloat16> hlat(latent_count);
  for (std::size_t i = 0; i < hlat.size(); ++i) hlat[i] = __float2bfloat16_rn(float(int(i % 23) - 11) * 0.05f);
  std::vector<float> hlq(lq_count);
  for (std::size_t i = 0; i < hlq.size(); ++i) hlq[i] = float((i * 37) % 256) / 255.0f;
  DeviceBuf<__nv_bfloat16> dlat(hlat.size());
  DeviceBuf<float> dlq(hlq.size());
  DeviceBuf<std::uint8_t> drgb(rgb_count);
  upload(hlat.data(), dlat.ptr, hlat.size() * sizeof(__nv_bfloat16), stream);
  upload(hlq.data(), dlq.ptr, hlq.size() * sizeof(float), stream);

  relay::FlashDecoder decoder(*weights, batch, lat_h, lat_w);
  decoder.set_graph_enabled(false);
  check(decoder.fixed_workspace_bytes() > 0, "Flash decoder: fixed workspace > 0");
  auto run = [&] {
    decoder.decode_stream(
        dlat.ptr, nk, [&](int f) { return dlq.ptr + std::size_t(f) * lq_h * lq_w * 3; }, frames, lq_h, lq_w, 1.0f,
        [&](int f, const __nv_bfloat16* decoded) {
          relay::ops::decoded_bf16_to_rgb24_u8(decoded, drgb.ptr + std::size_t(f) * out_h * out_w * 3, batch, dec_h,
                                                dec_w, out_h, out_w, stream);
        },
        stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return download_u8(drgb.ptr, rgb_count, stream);
  };
  const auto rgb1 = run();
  const auto rgb2 = run();
  check(rgb1 == rgb2, "Flash decode_stream: two runs bit-identical");
  double mean = 0, var = 0;
  for (std::uint8_t v : rgb1) mean += v;
  mean /= double(rgb1.size());
  for (std::uint8_t v : rgb1) {
    const double d = double(v) - mean;
    var += d * d;
  }
  var /= double(rgb1.size());
  const double stddev = std::sqrt(var);
  std::printf("[l1] Flash RGB24: mean=%.2f stddev=%.2f\n", mean, stddev);
  check(stddev > 1.0 && mean > 1.0 && mean < 254.0, "Flash decode_stream: non-degenerate RGB24");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      std::printf("usage: l1_model_check <dit_ckpt> <flash_ckpt>\n");
      return 2;
    }
    tela::gpu::Stream stream = tela::gpu::Stream::create();
    test_dit(argv[1], stream);
    test_flash(argv[2], stream);
    std::printf("[l1] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("[l1] EXCEPTION: %s\n", e.what());
    return 1;
  }
}
