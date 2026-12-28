// T6.2 验收：DiT 跨 chunk K/V cache（int8 + 每行 BF16 scale）。
//
// 用法：dit_cache_check <dump_dir> <dit_ckpt>
//   dump 由 tools/parity_dump.py --case dit_cache 生成（ComfyUI 加载器 + 真实 int8 convrot 权重）：
//     block0 在 h=6,w=10（60 token/帧）上跑 6 个变长 chunk（长度 1,1,3,2,1,1，共 9 帧）：
//       past = 0,1,2,3,3,3；new = 1,1,3,2,1,1；old = 0,1,0,1,2,2；
//       each chunk: dc{i}_{x,freqs,sa,out} + 结束后整块 cache（dc{i}_cache_data/scales，未写槽位为 0）。
//     另附 synthetic store 用例 dcs_*：h=2,w=2,nh=2,hd=4，含全零行（tiny clamp）与 .5 舍入 tie。
//
// 判据：
//   - sa 与 block out 沿用 T6.1 的 3% peak 单块链容差（self-attn 4 个 int8 线性 + 窗口注意力；T6.4 改 eager modulate 后 dc0 小样本重测 2.395%）；
//   - cache 的 scale：max_abs ≤ 2% × 参考 scale 峰值（BF16 元素容差，与 K/V 本身误差同量级）；
//   - cache 的 int8 载荷：因 K/V 来自 int8 线性（与 PyTorch 有 BF16 级差异），逐元素允许
//     量化边界翻转；判据取反量化后（int8 × scale）max_abs ≤ 2% peak（实测 1.07%~1.25%）；
//   - 搬运规则另做 bit-exact 结构校验：store=false 时 cache 一字不改；old>0 时槽位 [:old]
//     必须等于上一轮 [past-old:past] 的逐字节拷贝（data + scales）；
//   - synthetic store（同一份 BF16 输入、同一套 torch 口径）必须 **bit-exact**（int8 与 scale 100%）。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/cache.h"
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
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[dit-cache] %-66s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint16_t bits(__nv_bfloat16 v) {
  std::uint16_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

struct Err {
  double max_abs = 0, mean_abs = 0, max_rel = 0, ref_absmax = 0;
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
  std::printf("[dit-cache] %-14s max_abs=%.3e (%.3f%% of peak %.2f) mean_abs=%.3e max_rel=%.2e exact=%zu/%zu (%.2f%%)\n",
              label.c_str(), e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs,
              e.max_rel, e.exact, e.total, 100.0 * double(e.exact) / double(e.total));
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
    std::printf("[dit-cache] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: dit_cache_check <dump_dir> <dit_ckpt>\n");
    return 2;
  }
  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  const relay::DitConfig cfg = relay::load_dit_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const std::unique_ptr<relay::DitWeights> weights = relay::load_dit_weights(file, cfg, stream);

  constexpr int b = 1, h = 6, w = 10, nh = 24, hd = 128, capacity = 3;
  const int tokens = h * w;
  const int dim = cfg.dim();
  const std::size_t frame_elems = std::size_t(tokens) * dim;   // 每帧 K/V 元素数
  const std::size_t frame_rows = std::size_t(tokens) * nh;      // 每帧 scale 元素数
  check(tokens == 60 && dim == 3072 && cfg.temporal_context_frames - 1 == capacity,
        "geometry: tokens 60, dim 3072, cache capacity 3");

  constexpr int num_chunks = 6;
  const int starts[num_chunks] = {0, 1, 2, 5, 7, 8};
  const int lengths[num_chunks] = {1, 1, 3, 2, 1, 1};
  const bool stores[num_chunks] = {true, true, true, true, true, false};

  const auto& e0_ref = dump.at("dc_e0");
  const auto& ctx_ref = dump.at("dc_context");
  check(e0_ref.numel() == 6 * dim, "dc_e0 numel == 6*dim");
  check(ctx_ref.numel() == std::size_t(cfg.text_len) * dim, "dc_context numel == text_len*dim");

  // 每个帧数一个 runner（runner 绑定 frames；本用例的 chunk 长度只取 1/2/3）。
  auto make_runner = [&](int frames) { return std::make_unique<relay::DitBlockRunner>(*weights, b, frames, h, w); };
  std::unique_ptr<relay::DitBlockRunner> runners[4];
  for (int f = 1; f <= 3; ++f) runners[f] = make_runner(f);

  DeviceBuf<__nv_bfloat16> de0(6 * dim), dctx(ctx_ref.numel());
  upload(e0_ref.data.data(), de0.ptr, e0_ref.numel() * sizeof(__nv_bfloat16), stream);
  upload(ctx_ref.data.data(), dctx.ptr, ctx_ref.numel() * sizeof(__nv_bfloat16), stream);
  DeviceBuf<__nv_bfloat16> dx(std::size_t(3) * tokens * dim);
  DeviceBuf<float> dfreq(std::size_t(3) * tokens * (hd / 2) * 4);

  relay::DitKvCache cache(b, h, w, nh, hd, capacity);
  check(cache.tokens_per_frame() == tokens && cache.dim() == dim, "DitKvCache geometry accessors");

  std::printf("[dit-cache] ---- cross-chunk sequence (real block0 int8 weights) ----\n");
  std::vector<std::int8_t> prev_data;
  std::vector<__nv_bfloat16> prev_scales;
  for (int ci = 0; ci < num_chunks; ++ci) {
    const int start = starts[ci], len = lengths[ci];
    const std::string tag = "dc" + std::to_string(ci);
    const auto& x_ref = dump.at(tag + "_x");
    const auto& f_ref = dump.at(tag + "_freqs");
    const auto& sa_ref = dump.at(tag + "_sa");
    const auto& out_ref = dump.at(tag + "_out");
    const auto& cd_ref = dump.at(tag + "_cache_data");
    const auto& cs_ref = dump.at(tag + "_cache_scales");

    const std::size_t xnum = std::size_t(len) * tokens * dim;
    const std::size_t fnum = std::size_t(len) * tokens * (hd / 2) * 4;
    if (x_ref.numel() != xnum || sa_ref.numel() != xnum || out_ref.numel() != xnum ||
        f_ref.numel() != fnum || cd_ref.numel() != 2 * capacity * frame_elems ||
        cs_ref.numel() != 2 * capacity * frame_rows) {
      check(false, "chunk " + std::to_string(ci) + ": dump shapes match geometry");
      continue;
    }
    upload(x_ref.data.data(), dx.ptr, x_ref.numel() * sizeof(__nv_bfloat16), stream);
    upload(f_ref.data.data(), dfreq.ptr, f_ref.numel() * sizeof(float), stream);

    relay::DitBlockRunner& runner = *runners[len];
    runner.forward(0, dx.ptr, de0.ptr, dfreq.ptr, dctx.ptr, stream, &cache, start, stores[ci]);

    const auto got_sa = download(runner.debug_sa_o(), xnum, stream);
    if (ci == 0) {
      const auto& mod_ref = dump.at("dc0_x_mod1");
      const auto got_xn = download(runner.debug_xn(), xnum, stream);
      const Err me = compare_bf16(got_xn, mod_ref.as<__nv_bfloat16>());
      std::printf("[dit-cache] dc0_x_mod1 (modulate1): max_abs=%.3e (%.3f%% peak) mean_abs=%.3e exact=%zu/%zu "
                  "(%.2f%%)\n",
                  me.max_abs, 100.0 * me.max_abs / std::max(me.ref_absmax, 1e-9), me.mean_abs, me.exact, me.total,
                  100.0 * double(me.exact) / double(me.total));
    }
    const auto got_out = download(dx.ptr, xnum, stream);
    const auto got_data = download(cache.data(), 2 * std::size_t(capacity) * frame_elems, stream);
    const auto got_scales = download(cache.scales(), 2 * std::size_t(capacity) * frame_rows, stream);

    const Err sa_e = compare_bf16(got_sa, sa_ref.as<__nv_bfloat16>());
    const Err out_e = compare_bf16(got_out, out_ref.as<__nv_bfloat16>());
    std::printf("[dit-cache] chunk%d start=%d len=%d store=%d\n", ci, start, len, stores[ci] ? 1 : 0);
    report(tag + "_sa", sa_e);
    report(tag + "_out", out_e);
    check(sa_e.max_abs <= 0.03 * sa_e.ref_absmax, tag + ": self_attn sa max_abs <= 3% peak");
    check(out_e.max_abs <= 0.03 * out_e.ref_absmax, tag + ": block out max_abs <= 3% peak");

    // cache 的有效槽位：cache 从 0 开始最多累积 min(end, capacity) 帧。
    const int valid = std::min(start + len, capacity);
    const std::int8_t* ref_data = cd_ref.as<std::int8_t>();
    const __nv_bfloat16* ref_scales = cs_ref.as<__nv_bfloat16>();
    std::size_t total = 0, exact = 0, over1 = 0, sum_lsb = 0;
    int max_lsb = 0;
    double deq_sum = 0, deq_max = 0, deq_peak = 0;  // 反量化后的数值误差（int8 * scale）
    std::size_t deq_over2 = 0;
    for (int kv = 0; kv < 2; ++kv) {
      for (int f = 0; f < valid; ++f) {
        const std::size_t dbase = (std::size_t(kv) * capacity + f) * frame_elems;
        const std::size_t sbase = (std::size_t(kv) * capacity + f) * frame_rows;
        for (std::size_t i = 0; i < frame_elems; ++i) {
          const int g = got_data[dbase + i], r = ref_data[dbase + i];
          const int d = std::abs(g - r);
          ++total;
          if (d == 0) ++exact;
          sum_lsb += std::size_t(d);
          max_lsb = std::max(max_lsb, d);
          if (d > 1) ++over1;
          const double gs = __bfloat162float(got_scales[sbase + i / hd]);
          const double rs = __bfloat162float(ref_scales[sbase + i / hd]);
          const double gv = double(g) * gs;
          const double rv = double(r) * rs;
          const double dq = std::fabs(gv - rv);
          deq_peak = std::max(deq_peak, std::fabs(rv));
          deq_max = std::max(deq_max, dq);
          deq_sum += dq;
        }
        // scale：按 BF16 值比较
        Err se;
        se.total = frame_rows;
        for (std::size_t i = 0; i < frame_rows; ++i) {
          const double g = __bfloat162float(got_scales[sbase + i]);
          const double r = __bfloat162float(ref_scales[sbase + i]);
          if (bits(got_scales[sbase + i]) == bits(ref_scales[sbase + i])) ++se.exact;
          se.ref_absmax = std::max(se.ref_absmax, std::fabs(r));
          const double dd = std::fabs(g - r);
          se.max_abs = std::max(se.max_abs, dd);
          se.mean_abs += dd;
          if (std::fabs(r) > 1e-6) se.max_rel = std::max(se.max_rel, dd / std::fabs(r));
        }
        se.mean_abs /= double(frame_rows);
        std::printf("[dit-cache]   cache%c slot%d scale: max_abs=%.3e (%.3f%% peak) max_rel=%.2e exact=%zu/%zu\n",
                    kv == 0 ? 'K' : 'V', f, se.max_abs, 100.0 * se.max_abs / std::max(se.ref_absmax, 1e-9),
                    se.max_rel, se.exact, se.total);
        check(se.max_abs <= 0.02 * se.ref_absmax, tag + " cache scale max_abs <= 2% peak (slot " +
                                                           std::to_string(kv * capacity + f) + ")");
      }
    }
    std::printf("[dit-cache]   cache int8: exact=%zu/%zu (%.2f%%) mean|d|=%.3f max|d|=%d over1=%zu\n", exact,
                total, 100.0 * double(exact) / double(total), double(sum_lsb) / double(total), max_lsb, over1);
    std::printf("[dit-cache]   cache dequant: mean_abs=%.3e max_abs=%.3e (%.3f%% peak %.2f)\n",
                deq_sum / double(total), deq_max, 100.0 * deq_max / std::max(deq_peak, 1e-9), deq_peak);
    check(deq_max <= 0.02 * deq_peak, tag + ": dequantized cache max_abs <= 2% peak");

    // 搬运规则的结构性验证（与量化噪声无关，bit-exact）：
    //   store=false → cache 一字不改；old>0 → 槽位 [:old] 是上一轮 [past-old:past] 的逐字节拷贝。
    if (ci > 0) {
      const int prev_valid = std::min(start, capacity);
      if (!stores[ci]) {
        const bool same = got_data == prev_data && std::memcmp(got_scales.data(), prev_scales.data(),
                                                               prev_scales.size() * sizeof(__nv_bfloat16)) == 0;
        check(same, tag + ": store=false leaves cache bit-identical");
      } else {
        const int new_frames = std::min(len, capacity);
        const int old = std::min(prev_valid, capacity - new_frames);
        for (int kv = 0; kv < 2; ++kv) {
          for (int f = 0; f < old; ++f) {
            const int src = prev_valid - old + f;
            const std::size_t dst_d = (std::size_t(kv) * capacity + f) * frame_elems;
            const std::size_t src_d = (std::size_t(kv) * capacity + src) * frame_elems;
            const std::size_t dst_s = (std::size_t(kv) * capacity + f) * frame_rows;
            const std::size_t src_s = (std::size_t(kv) * capacity + src) * frame_rows;
            const bool d_ok = std::memcmp(&got_data[dst_d], &prev_data[src_d], frame_elems) == 0;
            const bool s_ok = std::memcmp(&got_scales[dst_s], &prev_scales[src_s],
                                          frame_rows * sizeof(__nv_bfloat16)) == 0;
            check(d_ok && s_ok, tag + ": old shift copies slot " + std::to_string(src) + " -> " +
                                    std::to_string(f) + " (kv " + std::to_string(kv) + ") bit-exact");
          }
        }
      }
    }
    prev_data = got_data;
    prev_scales = got_scales;
  }

  std::printf("[dit-cache] ---- synthetic store (tiny clamp + round-half-even) ----\n");
  {
    constexpr int sh = 2, sw = 2, snh = 2, shd = 4, scap = 3;
    const std::size_t sf_elems = std::size_t(sh) * sw * snh * shd;
    const std::size_t sf_rows = std::size_t(sh) * sw * snh;
    const auto& k_ref = dump.at("dcs_k");
    const auto& v_ref = dump.at("dcs_v");
    const auto& cd_ref = dump.at("dcs_cache_data");
    const auto& cs_ref = dump.at("dcs_cache_scales");
    check(k_ref.numel() == sf_elems && v_ref.numel() == sf_elems && cd_ref.numel() == 2 * scap * sf_elems &&
              cs_ref.numel() == 2 * scap * sf_rows,
          "dcs_* shapes match synthetic cache geometry");
    relay::DitKvCache small(1, sh, sw, snh, shd, scap);
    DeviceBuf<__nv_bfloat16> dk(sf_elems), dv(sf_elems);
    upload(k_ref.data.data(), dk.ptr, sf_elems * sizeof(__nv_bfloat16), stream);
    upload(v_ref.data.data(), dv.ptr, sf_elems * sizeof(__nv_bfloat16), stream);
    small.store(0, 1, 0, dk.ptr, dv.ptr, stream);

    const auto got_data = download(small.data(), 2 * std::size_t(scap) * sf_elems, stream);
    const auto got_scales = download(small.scales(), 2 * std::size_t(scap) * sf_rows, stream);
    const std::int8_t* ref_data = cd_ref.as<std::int8_t>();
    const __nv_bfloat16* ref_scales = cs_ref.as<__nv_bfloat16>();
    std::size_t exact_i = 0, total_i = 0, exact_s = 0, total_s = 0;
    for (int kv = 0; kv < 2; ++kv) {
      // chunk_frames=1, past=0 → 只写 slot0；只比较 slot0（其余槽位上游也不使用）。
      const std::size_t dbase = std::size_t(kv) * scap * sf_elems;
      const std::size_t sbase = std::size_t(kv) * scap * sf_rows;
      for (std::size_t i = 0; i < sf_elems; ++i) {
        ++total_i;
        if (got_data[dbase + i] == ref_data[dbase + i]) ++exact_i;
        else if (exact_i + 10 > total_i) {
          std::printf("[dit-cache]   synthetic int8 mismatch kv=%d elem=%zu got=%d ref=%d\n", kv, i,
                      int(got_data[dbase + i]), int(ref_data[dbase + i]));
        }
      }
      for (std::size_t i = 0; i < sf_rows; ++i) {
        ++total_s;
        if (bits(got_scales[sbase + i]) == bits(ref_scales[sbase + i])) ++exact_s;
        else {
          std::printf("[dit-cache]   synthetic scale mismatch kv=%d row=%zu got=0x%04x ref=0x%04x\n", kv, i,
                      static_cast<unsigned>(bits(got_scales[sbase + i])),
                      static_cast<unsigned>(bits(ref_scales[sbase + i])));
        }
      }
    }
    std::printf("[dit-cache]   synthetic int8 exact=%zu/%zu, scales exact=%zu/%zu\n", exact_i, total_i, exact_s,
                total_s);
    check(exact_i == total_i, "synthetic store int8 bit-exact (incl. zero row + ties)");
    check(exact_s == total_s, "synthetic store scales bit-exact (incl. tiny clamp)");
  }

  std::printf("[dit-cache] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
