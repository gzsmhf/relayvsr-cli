// T6.1 验收：Wan DiT 单层 block 前向（RelayVSRAttentionBlock.forward）。
//
// 用法：dit_block_check <dump_dir> <dit_ckpt>
//   dump 由 tools/parity_dump.py --case dit_block 生成（ComfyUI 加载器 + 真实 int8 convrot 权重）：
//     x [1, 6384, 3072]（720p patch 网格 42×76，2 帧）, e0 [1,6,3072], freqs [6384,64,2,2] fp32,
//     context [1,512,3072] 随机；参考 = block.forward；另 dump 中间量
//     （modulate1 / 自注意力 o / norm3 / cross-attn o / modulate2 / ffn out）。
//
// 判据：max_abs ≤ 2% of peak（BF16 链；含 int8 激活量化，T1.2 单层 0.79% 的相对误差是下限）。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit.h"
#include "models/relayvsr/dit_weights.h"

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
  std::printf("[dit-block] %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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
  std::printf("[dit-block] %-14s max_abs=%.3e (%.3f%% of peak %.2f) mean_abs=%.3e exact=%zu/%zu (%.2f%%)\n",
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
    std::printf("[dit-block] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: dit_block_check <dump_dir> <dit_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::DitConfig cfg = relay::load_dit_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::DitWeights> weights = relay::load_dit_weights(file, cfg, stream);

  constexpr int b = 1, frames = 2, h = 42, w = 76;
  const int tokens = frames * h * w;
  const int dim = cfg.dim();
  check(tokens == 6384 && dim == 3072, "geometry: tokens 6384, dim 3072");

  const auto& x_ref = dump.at("db_x");
  const auto& e0_ref = dump.at("db_e0");
  const auto& freqs_ref = dump.at("db_freqs");
  const auto& ctx_ref = dump.at("db_context");
  check(x_ref.numel() == std::size_t(tokens) * dim, "db_x numel == tokens*dim");
  check(e0_ref.numel() == 6 * dim, "db_e0 numel == 6*dim");
  check(freqs_ref.numel() == std::size_t(tokens) * (cfg.attention_head_dim / 2) * 4, "db_freqs numel [s, d/2, 2, 2]");
  check(ctx_ref.numel() == std::size_t(cfg.text_len) * dim, "db_context numel == text_len*dim");

  relay::DitBlockRunner blk(*weights, b, frames, h, w);
  check(blk.tokens() == tokens, "DitBlock tokens");

  const std::size_t xnum = std::size_t(tokens) * dim;
  DeviceBuf<__nv_bfloat16> dx(xnum), de0(6 * dim), dctx(ctx_ref.numel());
  DeviceBuf<float> dfreq(freqs_ref.numel());
  upload(x_ref.data.data(), dx.ptr, xnum * sizeof(__nv_bfloat16), stream);
  upload(e0_ref.data.data(), de0.ptr, e0_ref.numel() * sizeof(__nv_bfloat16), stream);
  upload(freqs_ref.data.data(), dfreq.ptr, freqs_ref.numel() * sizeof(float), stream);
  upload(ctx_ref.data.data(), dctx.ptr, ctx_ref.numel() * sizeof(__nv_bfloat16), stream);

  blk.forward(0, dx.ptr, de0.ptr, dfreq.ptr, dctx.ptr, stream);

  auto check_against = [&](const char* label, const __nv_bfloat16* got, const relay_test::DumpTensor& ref,
                           double tol_frac) {
    const auto g = download(got, ref.numel(), stream);
    const Err e = compare_bf16(g, ref.as<__nv_bfloat16>());
    report(label, e);
    std::size_t over = 0;
    for (std::size_t i = 0; i < g.size(); ++i) {
      if (std::fabs(__bfloat162float(g[i]) - __bfloat162float(ref.as<__nv_bfloat16>()[i])) >
          tol_frac * e.ref_absmax) {
        ++over;
      }
    }
    std::printf("[dit-block]   %-12s elements over %.1f%% peak: %zu / %zu (%.4f%%)\n", label, 100.0 * tol_frac, over,
                g.size(), 100.0 * double(over) / double(g.size()));
    check(e.max_abs <= tol_frac * e.ref_absmax, std::string(label) + ": max_abs <= tol% of ref peak");
  };

  check_against("modulate1", blk.debug_xn(), dump.at("db_x_mod1"), 0.02);
  check_against("self_attn o", blk.debug_sa_o(), dump.at("db_sa"), 0.02);
  check_against("norm3", blk.debug_n3(), dump.at("db_n3"), 0.02);
  check_against("cross o", blk.debug_ca_o(), dump.at("db_ca"), 0.02);
  check_against("modulate2", blk.debug_xn2(), dump.at("db_x_mod2"), 0.02);
  check_against("ffn out", blk.debug_ff_out(), dump.at("db_ff"), 0.02);
  // block 输出是 5 个 int8 线性（每个 ~0.79% 相对误差，T1.2）+ 4 层 norm 的累加 → 放宽到 3%
  check_against("block out", dx.ptr, dump.at("db_out"), 0.03);

  std::printf("[dit-block] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
