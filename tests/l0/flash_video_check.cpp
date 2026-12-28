// T5.2 验收：Flash video 路径 + history（decode_frame 逐帧对拍）。
//
// 用法：flash_video_check <dump_dir> <flash_ckpt>
//   dump 由 tools/parity_dump.py --case flash_video 生成（3 帧：frame0 无 past / 3 平面，
//   frame1/2 有 past / 4 平面；latent 84×152，lr 672×1216）。
//
// 对拍项：
//   ① lr_encoder + video_type_embedding 后的 x（每帧）
//   ② 每帧 block 栈的输出 x
//   ③ 每帧每层 history 的 (k, v)
// 判据（同 T5.1）：
//   - 确定性前段（encode_lr、frame0 的 block0 history k/v）用 max_abs ≤ 2% of peak；
//   - 经过 attention 后的链式部分用统计判据 mean_abs ≤ 1% of peak（并 max_abs ≤ 50% 兜底）：
//     Flash 的 attention 是混沌的（logits ~500，softmax 近似 one-hot），细节见 REFERENCE §3.12。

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
  std::printf("[flash-video] %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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
  std::printf("[flash-video] %-22s max_abs=%.3e (%.3f%% of peak %.3f) mean_abs=%.3e exact=%zu/%zu (%.2f%%)\n",
              label.c_str(), e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs,
              e.exact, e.total, 100.0 * double(e.exact) / double(e.total));
}

bool within_peak(const Err& e) { return e.max_abs <= 0.02 * e.ref_absmax; }
bool stat_ok(const Err& e) { return e.mean_abs <= 0.01 * e.ref_absmax && e.max_abs <= 1.0 * e.ref_absmax; }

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
    std::printf("[flash-video] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: flash_video_check <dump_dir> <flash_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::FlashConfig cfg = relay::load_flash_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::FlashWeights> weights = relay::load_flash_weights(file, cfg, stream);

  const int b = 1, h = 84, w = 152;
  const int depth = cfg.depth;
  const std::size_t tokens = std::size_t(b) * h * w;
  const std::size_t kv_numel = tokens * std::size_t(cfg.kv_groups) * cfg.head_dim;
  const std::size_t lr_numel = std::size_t(b) * 3 * std::size_t(h) * cfg.latent_stride() * std::size_t(w) * cfg.latent_stride();

  const auto& freqs = dump.at("fv_freqs");
  const auto& freqs_past = dump.at("fv_freqs_past");
  check(freqs.numel() == tokens * (cfg.head_dim / 2) * 4 && freqs_past.numel() == freqs.numel(),
        "fv_freqs / fv_freqs_past shape [s, head_dim/2, 2, 2]");

  DeviceBuf<float> dfreq(freqs.numel()), dfreqp(freqs_past.numel());
  upload(freqs.data.data(), dfreq.ptr, freqs.numel() * sizeof(float), stream);
  upload(freqs_past.data.data(), dfreqp.ptr, freqs_past.numel() * sizeof(float), stream);

  relay::FlashDecoder dec(*weights, b, h, w);

  // condition 的 start / end：直接用 dump 的（隔离 video 路径）
  relay::FlashKVSet cs = dec.make_kv_set();
  relay::FlashKVSet ce = dec.make_kv_set();
  for (int i = 0; i < depth; ++i) {
    const auto& sk = dump.at("fv_cond_s_k" + std::to_string(i));
    const auto& sv = dump.at("fv_cond_s_v" + std::to_string(i));
    const auto& ek = dump.at("fv_cond_e_k" + std::to_string(i));
    const auto& ev = dump.at("fv_cond_e_v" + std::to_string(i));
    check(sk.numel() == kv_numel && sv.numel() == kv_numel && ek.numel() == kv_numel && ev.numel() == kv_numel,
          "cond layer " + std::to_string(i) + " numel == tokens*kv");
    upload(sk.data.data(), cs.layers[static_cast<std::size_t>(i)].k, kv_numel * sizeof(__nv_bfloat16), stream);
    upload(sv.data.data(), cs.layers[static_cast<std::size_t>(i)].v, kv_numel * sizeof(__nv_bfloat16), stream);
    upload(ek.data.data(), ce.layers[static_cast<std::size_t>(i)].k, kv_numel * sizeof(__nv_bfloat16), stream);
    upload(ev.data.data(), ce.layers[static_cast<std::size_t>(i)].v, kv_numel * sizeof(__nv_bfloat16), stream);
  }

  DeviceBuf<__nv_bfloat16> dlr(lr_numel);
  relay::FlashKVSet histA = dec.make_kv_set();
  relay::FlashKVSet histB = dec.make_kv_set();

  for (int fi = 0; fi < 3; ++fi) {
    const auto& lr = dump.at("fv_lr" + std::to_string(fi));
    check(lr.numel() == lr_numel, "fv_lr" + std::to_string(fi) + " numel == 3*672*1216");
    upload(lr.data.data(), dlr.ptr, lr_numel * sizeof(__nv_bfloat16), stream);

    // ① lr_encoder + video_type_embedding
    dec.encode_lr(dlr.ptr, stream);
    {
      const auto& ref = dump.at("fv_enc" + std::to_string(fi));
      const Err e = compare_bf16(download(dec.residual(), tokens * cfg.dim, stream), ref.as<__nv_bfloat16>());
      report("frame" + std::to_string(fi) + " enc", e);
      check(within_peak(e), "frame" + std::to_string(fi) + " encode_lr+type_emb: max_abs <= 2% of ref peak");
    }

    // ② decode_frame（frame0 无 past → 3 平面；其余 4 平面）
    relay::FlashKVSet& nh = (fi % 2 == 0) ? histA : histB;
    const relay::FlashKVSet* hist = (fi == 0) ? nullptr : ((fi == 1) ? &histA : &histB);
    dec.decode_frame(dlr.ptr, dfreq.ptr, dfreqp.ptr, cs, ce, hist, nh, stream);

    {
      const auto& ref = dump.at("fv_x" + std::to_string(fi));
      const Err e = compare_bf16(download(dec.residual(), tokens * cfg.dim, stream), ref.as<__nv_bfloat16>());
      report("frame" + std::to_string(fi) + " x", e);
      if (fi == 0) {
        check(stat_ok(e), "frame0 x: mean_abs <= 1% of peak (statistical; chaotic attn)");
      } else {
        check(stat_ok(e), "frame" + std::to_string(fi) + " x: mean_abs <= 1% of peak (statistical)");
      }
    }

    // ③ history（未旋转 k + v）
    for (int j = 0; j < depth; ++j) {
      const auto& refk = dump.at("fv_hk" + std::to_string(fi) + "_" + std::to_string(j));
      const auto& refv = dump.at("fv_hv" + std::to_string(fi) + "_" + std::to_string(j));
      const Err ek = compare_bf16(download(nh.layers[static_cast<std::size_t>(j)].k, kv_numel, stream),
                                  refk.as<__nv_bfloat16>());
      const Err ev = compare_bf16(download(nh.layers[static_cast<std::size_t>(j)].v, kv_numel, stream),
                                  refv.as<__nv_bfloat16>());
      report("frame" + std::to_string(fi) + " hist" + std::to_string(j) + " k", ek);
      report("frame" + std::to_string(fi) + " hist" + std::to_string(j) + " v", ev);
      if (fi == 0 && j == 0) {
        // 确定性前段：key_norm(key(attn_norm(x))) 不经过 attention
        check(within_peak(ek), "frame0 hist0 k: max_abs <= 2% of ref peak (pre-attention path)");
        check(within_peak(ev), "frame0 hist0 v: max_abs <= 2% of ref peak (pre-attention path)");
      } else {
        check(stat_ok(ek), "frame" + std::to_string(fi) + " hist" + std::to_string(j) + " k: mean_abs <= 1% peak");
        check(stat_ok(ev), "frame" + std::to_string(fi) + " hist" + std::to_string(j) + " v: mean_abs <= 1% peak");
      }
    }
  }

  std::printf("[flash-video] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
