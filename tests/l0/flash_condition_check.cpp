// T5.1 验收：Flash condition 路径（prepare_condition，10 层 K/V 与 PyTorch 对拍）。
//
// 用法：flash_condition_check <dump_dir> <flash_ckpt>
//   dump 由 tools/parity_dump.py --case flash_condition 生成（ComfyUI 的 RelayFlash 模块，
//   BF16 权重 = checkpoint F32 转 BF16，latent 84×152 是 golden 1216×672 的 latent 尺寸）。
//
// 对拍项：
//   ① condition_encoder + condition_type_embedding 后的 x
//   ② 10 个 block 各自的 condition K（key_norm + RoPE）与 V（value_norm）
//   ③ 10 层走完后的 residual x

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
  std::printf("[flash-cond] %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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

void report(const std::string& label, const Err& e) {
  std::printf("[flash-cond] %-22s max_abs=%.3e (%.3f%% of peak %.3f) mean_abs=%.3e exact=%zu/%zu (%.2f%%)\n",
              label.c_str(), e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs,
              e.exact, e.total, 100.0 * double(e.exact) / double(e.total));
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
    std::printf("[flash-cond] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: flash_condition_check <dump_dir> <flash_ckpt>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::FlashConfig cfg = relay::load_flash_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::FlashWeights> weights = relay::load_flash_weights(file, cfg, stream);

  const auto& latent = dump.at("fc_latent");
  const auto& freqs = dump.at("fc_freqs");
  const auto& x0_ref = dump.at("fc_x0");
  const auto& xfinal_ref = dump.at("fc_xfinal");

  const int b = 1, h = 84, w = 152;
  check(latent.shape == std::vector<std::int64_t>{b, cfg.latent_channels, h, w}, "fc_latent shape [1,48,84,152]");
  const std::size_t tokens = std::size_t(b) * h * w;
  check(x0_ref.numel() == tokens * cfg.dim, "fc_x0 numel == tokens*dim");
  check(freqs.numel() == tokens * (cfg.head_dim / 2) * 4, "fc_freqs shape [s, head_dim/2, 2, 2]");

  DeviceBuf<__nv_bfloat16> dlat(latent.numel());
  DeviceBuf<float> dfreq(freqs.numel());
  upload(latent.data.data(), dlat.ptr, latent.numel() * sizeof(__nv_bfloat16), stream);
  upload(freqs.data.data(), dfreq.ptr, freqs.numel() * sizeof(float), stream);

  relay::FlashDecoder dec(*weights, b, h, w);
  check(dec.tokens() == static_cast<int>(tokens), "decoder tokens == 84*152");

  // ① condition_encoder + condition_type_embedding
  dec.encode_condition(dlat.ptr, stream);
  {
    const Err e = compare_bf16(download(dec.residual(), tokens * cfg.dim, stream), x0_ref.as<__nv_bfloat16>());
    report("encoder+type_emb", e);
    check(within_peak(e), "condition_encoder + type embedding: max_abs <= 2% of ref peak");
  }

  // --- block0 的 q（attention_norm → query → RoPE），确定性前段 ---
  {
    relay::FlashKVSet kvs1 = dec.make_kv_set();
    dec.prepare_condition(dlat.ptr, dfreq.ptr, kvs1, stream, 1);
    check(kvs1.layers.size() == static_cast<std::size_t>(cfg.depth), "kv set has depth layers");
    const auto& ref_q = dump.at("fc_b0_q");
    const Err e = compare_bf16(download(dec.debug_q(), ref_q.numel(), stream), ref_q.as<__nv_bfloat16>());
    report("block0 q", e);
    check(within_peak(e), "block0 q (attn_norm->query->RoPE): max_abs <= 2% of ref peak");
  }

  // ②③ prepare_condition: 10 层 K/V + 末层 residual
  //
  // 判据说明（T5.1 实测）：
  //   - block0 的 k/v 走确定性前段（RMSNorm → 线性 → RMSNorm → RoPE，不经过 attention），
  //     用 max_abs <= 2% of peak 的严格判据；
  //   - block1 起经过了 window attention：该模型的 q 幅度很大（query.weight std 0.297），
  //     attention logits 均值 ~500、softmax 近似 one-hot。BF16 GEMM 累加顺序差异（我们的 q
  //     与 PyTorch 只差 ≤ 1 个 BF16 ULP）会翻转个别 argmax，把误差放大到 10~25% 峰值。
  //     对照：同一模块 FP32 跑 vs BF16 跑，block1 k/v 也差 17.65% / 24.44%。
  //     所以链式部分用统计判据 mean_abs <= 1% of peak（并以 max_abs <= 50% 兜底）。
  relay::FlashKVSet kvs = dec.make_kv_set();
  dec.prepare_condition(dlat.ptr, dfreq.ptr, kvs, stream);
  check(kvs.layers.size() == static_cast<std::size_t>(cfg.depth), "prepare_condition fills depth KVs");
  check(cfg.depth == 10, "flash depth == 10");

  auto stat_ok = [](const Err& e) { return e.mean_abs <= 0.01 * e.ref_absmax && e.max_abs <= 0.5 * e.ref_absmax; };

  const std::size_t kv_numel = tokens * std::size_t(cfg.kv_groups) * cfg.head_dim;
  for (int i = 0; i < cfg.depth; ++i) {
    const auto& ref_k = dump.at("fc_k" + std::to_string(i));
    const auto& ref_v = dump.at("fc_v" + std::to_string(i));
    const Err ek = compare_bf16(download(kvs.layers[static_cast<std::size_t>(i)].k, kv_numel, stream), ref_k.as<__nv_bfloat16>());
    const Err ev = compare_bf16(download(kvs.layers[static_cast<std::size_t>(i)].v, kv_numel, stream), ref_v.as<__nv_bfloat16>());
    report("block" + std::to_string(i) + " k", ek);
    report("block" + std::to_string(i) + " v", ev);
    if (i == 0) {
      check(within_peak(ek), "block0 k: max_abs <= 2% of ref peak  (pre-attention path)");
      check(within_peak(ev), "block0 v: max_abs <= 2% of ref peak  (pre-attention path)");
    } else {
      check(stat_ok(ek), "block" + std::to_string(i) + " k: mean_abs <= 1% of peak (statistical; chaotic attn)");
      check(stat_ok(ev), "block" + std::to_string(i) + " v: mean_abs <= 1% of peak (statistical; chaotic attn)");
    }
  }

  {
    const Err e = compare_bf16(download(dec.residual(), tokens * cfg.dim, stream), xfinal_ref.as<__nv_bfloat16>());
    report("residual after 10", e);
    check(stat_ok(e), "residual after 10 blocks: mean_abs <= 1% of peak (statistical)");
  }

  std::printf("[flash-cond] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
