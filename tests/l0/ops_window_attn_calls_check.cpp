// T4.2 验收：三处窗口注意力调用点的真实形状对拍。
//
// 用法：ops_window_attn_calls_check <dump_dir>
//   dump 由 tools/parity_dump.py --case window_attn_calls 生成。
//
// 形状取自 golden 1216×672（x2）：latent 84×152（Flash 网格）→ DiT patch 网格 42×76。
//   DiT   : NH=24, D=128, window (22,40), temporal_window=4, clamp=true
//           dit_chunk (Tq=Tk=2, 无 past) / dit_past (Tq=2, Tk=5: 3 past + 2 chunk)
//   Flash : NH=8, KVH=2, D=64, grid 84×152
//           fcond (Tq=Tk=1, 48×48, clamp=false)
//           fvid  (Tq=1, Tk=4 = [cond0, cond1, past(t=-1), cur(t=0)],
//                  窗口 [(48,48),(48,48),(24,24),(24,24)], clamp=false)
//
// 每个用例都从 dump 读 pre-RoPE 的 q/k + v + freqs，自己走
// ops::apply_rope1 → window_attention_naive，与 comfy_kitchen.window_attention 的输出比。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/ops.h"
#include "models/relayvsr/window_attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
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
  std::printf("[win-calls] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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
  std::printf("[win-calls] %-22s max_abs=%.3e (%.3f%% of peak %.3f) mean_abs=%.3e exact=%zu/%zu (%.2f%%)\n", label,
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

// golden 1216×672 的网格常量
constexpr int kDitH = 42, kDitW = 76, kDitNh = 24, kDitD = 128;
constexpr int kFlH = 84, kFlW = 152, kFlNh = 8, kFlKvh = 2, kFlD = 64;

using Shape = std::vector<std::int64_t>;

bool fits(const relay_test::DumpTensor& t, Shape want) { return t.shape == want; }

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[win-calls] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_window_attn_calls_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  auto upload_bf16 = [&](const relay_test::DumpTensor& t, __nv_bfloat16* dst) {
    upload(t.data.data(), dst, t.numel() * sizeof(__nv_bfloat16), stream);
  };

  // ================= 1) DiT chunk: Tq = Tk = 2 =================
  {
    constexpr int tq = 2, tk = 2;
    const auto& q = dump.at("dit_chunk_q_pre");
    const auto& k = dump.at("dit_chunk_k_pre");
    const auto& v = dump.at("dit_chunk_v");
    const auto& fr = dump.at("dit_chunk_freqs");
    const auto& ref = dump.at("dit_chunk_out");
    const Shape g = {1, tq, kDitH, kDitW, kDitNh, kDitD};
    check(fits(q, g) && fits(k, g) && fits(v, g) && fits(ref, g), "dit_chunk: shapes [1,2,42,76,24,128]");
    const int s = tq * kDitH * kDitW;
    check(fr.numel() == std::size_t(s) * (kDitD / 2) * 4, "dit_chunk: freqs numel [s, d/2, 2, 2]");

    DeviceBuf<__nv_bfloat16> dq(q.numel()), dk(k.numel()), dv(v.numel()), dout(ref.numel());
    DeviceBuf<float> df(fr.numel());
    upload_bf16(q, dq.ptr);
    upload_bf16(k, dk.ptr);
    upload_bf16(v, dv.ptr);
    upload(fr.data.data(), df.ptr, fr.numel() * sizeof(float), stream);

    relay::ops::apply_rope1(dq.ptr, df.ptr, 1, s, kDitNh, kDitD, stream);
    relay::ops::apply_rope1(dk.ptr, df.ptr, 1, s, kDitNh, kDitD, stream);

    relay::window_attn::WindowAttnParams p;
    p.batch = 1;
    p.tq = tq;
    p.tk = tk;
    p.h = kDitH;
    p.w = kDitW;
    p.num_heads = kDitNh;
    p.kv_heads = kDitNh;
    p.head_dim = kDitD;
    p.temporal_window = 4;
    p.clamp = true;
    p.scale = 0.f;
    p.window_count = 1;
    p.window_hw[0][0] = 22;
    p.window_hw[0][1] = 40;

    relay::window_attn::window_attention_naive(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("dit_chunk naive", e);
      check(within_peak(e), "dit_chunk: max_abs <= 2% of ref peak  (22x40, temporal 4, clamp)");
    }
    relay::window_attn::window_attention_tiled(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("dit_chunk tiled", e);
      check(within_peak(e), "dit_chunk: tiled max_abs <= 2% of ref peak");
    }
  }

  // ================= 2) DiT past + chunk: Tq = 2, Tk = 5 =================
  {
    constexpr int tq = 2, tk = 5, past = 3;
    const auto& q = dump.at("dit_past_q_pre");
    const auto& kpast = dump.at("dit_past_kpast");
    const auto& kcur = dump.at("dit_past_kcur_pre");
    const auto& v = dump.at("dit_past_v");
    const auto& fr = dump.at("dit_past_freqs");
    const auto& ref = dump.at("dit_past_out");
    check(fits(q, {1, tq, kDitH, kDitW, kDitNh, kDitD}) && fits(kpast, {1, past, kDitH, kDitW, kDitNh, kDitD}) &&
              fits(kcur, {1, tq, kDitH, kDitW, kDitNh, kDitD}) &&
              fits(v, {1, tk, kDitH, kDitW, kDitNh, kDitD}) &&
              fits(ref, {1, tq, kDitH, kDitW, kDitNh, kDitD}),
          "dit_past: shapes [1,2/3/5,42,76,24,128]");
    const int s = tq * kDitH * kDitW;
    check(fr.numel() == std::size_t(s) * (kDitD / 2) * 4, "dit_past: freqs numel [s, d/2, 2, 2]");

    DeviceBuf<__nv_bfloat16> dq(q.numel()), dk(kpast.numel() + kcur.numel()), dv(v.numel()), dout(ref.numel());
    DeviceBuf<float> df(fr.numel());
    upload_bf16(q, dq.ptr);
    upload_bf16(kpast, dk.ptr);               // 平面 0..2：已旋转 + 反量化的 cache 占位
    upload_bf16(kcur, dk.ptr + kpast.numel()); // 平面 3..4：当前 chunk（待旋转）
    upload_bf16(v, dv.ptr);
    upload(fr.data.data(), df.ptr, fr.numel() * sizeof(float), stream);

    relay::ops::apply_rope1(dq.ptr, df.ptr, 1, s, kDitNh, kDitD, stream);
    relay::ops::apply_rope1(dk.ptr + kpast.numel(), df.ptr, 1, s, kDitNh, kDitD, stream);

    relay::window_attn::WindowAttnParams p;
    p.batch = 1;
    p.tq = tq;
    p.tk = tk;
    p.h = kDitH;
    p.w = kDitW;
    p.num_heads = kDitNh;
    p.kv_heads = kDitNh;
    p.head_dim = kDitD;
    p.temporal_window = 4;
    p.clamp = true;
    p.scale = 0.f;
    p.window_count = 1;
    p.window_hw[0][0] = 22;
    p.window_hw[0][1] = 40;

    relay::window_attn::window_attention_naive(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("dit_past naive", e);
      check(within_peak(e), "dit_past: max_abs <= 2% of ref peak  (past 3 + chunk 2)");
    }
    relay::window_attn::window_attention_tiled(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("dit_past tiled", e);
      check(within_peak(e), "dit_past: tiled max_abs <= 2% of ref peak");
    }
  }

  // ================= 3) Flash condition: Tq = Tk = 1, 48x48, clamp=false =================
  {
    constexpr int s = kFlH * kFlW;
    const auto& q = dump.at("fcond_q_pre");
    const auto& k = dump.at("fcond_k_pre");
    const auto& v = dump.at("fcond_v");
    const auto& fr = dump.at("fcond_freqs");
    const auto& ref = dump.at("fcond_out");
    check(fits(q, {1, 1, kFlH, kFlW, kFlNh, kFlD}) && fits(k, {1, 1, kFlH, kFlW, kFlKvh, kFlD}) &&
              fits(v, {1, 1, kFlH, kFlW, kFlKvh, kFlD}) && fits(ref, {1, 1, kFlH, kFlW, kFlNh, kFlD}),
          "fcond: shapes [1,1,84,152,8/2,64]");
    check(fr.numel() == std::size_t(s) * (kFlD / 2) * 4, "fcond: freqs numel [s, d/2, 2, 2]");

    DeviceBuf<__nv_bfloat16> dq(q.numel()), dk(k.numel()), dv(v.numel()), dout(ref.numel());
    DeviceBuf<float> df(fr.numel());
    upload_bf16(q, dq.ptr);
    upload_bf16(k, dk.ptr);
    upload_bf16(v, dv.ptr);
    upload(fr.data.data(), df.ptr, fr.numel() * sizeof(float), stream);

    relay::ops::apply_rope1(dq.ptr, df.ptr, 1, s, kFlNh, kFlD, stream);
    relay::ops::apply_rope1(dk.ptr, df.ptr, 1, s, kFlKvh, kFlD, stream);

    relay::window_attn::WindowAttnParams p;
    p.batch = 1;
    p.tq = 1;
    p.tk = 1;
    p.h = kFlH;
    p.w = kFlW;
    p.num_heads = kFlNh;
    p.kv_heads = kFlKvh;
    p.head_dim = kFlD;
    p.temporal_window = 0;  // None → 全部平面（这里只有 1 个）
    p.clamp = false;
    p.scale = 0.f;
    p.window_count = 1;
    p.window_hw[0][0] = 48;
    p.window_hw[0][1] = 48;

    relay::window_attn::window_attention_naive(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("fcond naive", e);
      check(within_peak(e), "fcond: max_abs <= 2% of ref peak  (48x48, clamp=false, GQA group 4)");
    }
    relay::window_attn::window_attention_tiled(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("fcond tiled", e);
      check(within_peak(e), "fcond: tiled max_abs <= 2% of ref peak");
    }
  }

  // ================= 4) Flash video: 4 planes mixed windows =================
  {
    constexpr int s = kFlH * kFlW;
    const std::size_t plane = std::size_t(s) * kFlKvh * kFlD;
    const auto& q = dump.at("fvid_q_pre");
    const auto& kc0 = dump.at("fvid_k_cond0");
    const auto& kc1 = dump.at("fvid_k_cond1");
    const auto& kp = dump.at("fvid_k_past_pre");
    const auto& ku = dump.at("fvid_k_cur_pre");
    const auto& vc0 = dump.at("fvid_v_cond0");
    const auto& vc1 = dump.at("fvid_v_cond1");
    const auto& vp = dump.at("fvid_v_past");
    const auto& vu = dump.at("fvid_v_cur");
    const auto& fr = dump.at("fvid_freqs");
    const auto& frp = dump.at("fvid_freqs_past");
    const auto& ref = dump.at("fvid_out");

    const Shape kp_shape = {1, 1, kFlH, kFlW, kFlKvh, kFlD};
    check(fits(q, {1, 1, kFlH, kFlW, kFlNh, kFlD}) && fits(kc0, kp_shape) && fits(kc1, kp_shape) &&
              fits(kp, kp_shape) && fits(ku, kp_shape) && fits(vc0, kp_shape) && fits(vc1, kp_shape) &&
              fits(vp, kp_shape) && fits(vu, kp_shape) && fits(ref, {1, 1, kFlH, kFlW, kFlNh, kFlD}),
          "fvid: shapes [1,1,84,152,8/2,64]");
    check(fr.numel() == std::size_t(s) * (kFlD / 2) * 4 && frp.numel() == fr.numel(),
          "fvid: freqs / freqs_past numel [s, d/2, 2, 2]");

    DeviceBuf<__nv_bfloat16> dq(q.numel()), dk(4 * plane), dv(4 * plane), dout(ref.numel());
    DeviceBuf<float> df0(fr.numel()), dfp(frp.numel());
    upload_bf16(q, dq.ptr);
    upload(fr.data.data(), df0.ptr, fr.numel() * sizeof(float), stream);
    upload(frp.data.data(), dfp.ptr, frp.numel() * sizeof(float), stream);

    relay::ops::apply_rope1(dq.ptr, df0.ptr, 1, s, kFlNh, kFlD, stream);

    // keys = [cond0(已旋转), cond1(已旋转), rotate(past, t=-1), rotate(cur, t=0)]
    upload_bf16(kc0, dk.ptr + 0 * plane);
    upload_bf16(kc1, dk.ptr + 1 * plane);
    upload_bf16(kp, dk.ptr + 2 * plane);
    upload_bf16(ku, dk.ptr + 3 * plane);
    relay::ops::apply_rope1(dk.ptr + 2 * plane, dfp.ptr, 1, s, kFlKvh, kFlD, stream);
    relay::ops::apply_rope1(dk.ptr + 3 * plane, df0.ptr, 1, s, kFlKvh, kFlD, stream);

    upload_bf16(vc0, dv.ptr + 0 * plane);
    upload_bf16(vc1, dv.ptr + 1 * plane);
    upload_bf16(vp, dv.ptr + 2 * plane);
    upload_bf16(vu, dv.ptr + 3 * plane);

    relay::window_attn::WindowAttnParams p;
    p.batch = 1;
    p.tq = 1;
    p.tk = 4;
    p.h = kFlH;
    p.w = kFlW;
    p.num_heads = kFlNh;
    p.kv_heads = kFlKvh;
    p.head_dim = kFlD;
    p.temporal_window = 0;  // None → 全部 4 个平面
    p.clamp = false;
    p.scale = 0.f;
    p.window_count = 4;
    p.window_hw[0][0] = 48;
    p.window_hw[0][1] = 48;
    p.window_hw[1][0] = 48;
    p.window_hw[1][1] = 48;
    p.window_hw[2][0] = 24;
    p.window_hw[2][1] = 24;
    p.window_hw[3][0] = 24;
    p.window_hw[3][1] = 24;

    relay::window_attn::window_attention_naive(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("fvid naive", e);
      check(within_peak(e), "fvid: max_abs <= 2% of ref peak  (mixed windows, clamp=false)");
    }
    relay::window_attn::window_attention_tiled(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const Err e = compare_bf16(download(dout.ptr, ref.numel(), stream), ref.as<__nv_bfloat16>());
      report("fvid tiled", e);
      check(within_peak(e), "fvid: tiled max_abs <= 2% of ref peak");
    }
  }

  std::printf("[win-calls] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
