// T4.1 验收：window_attention naive 实现逐项对拍。
//
// 用法：ops_window_attn_check <dump_dir>
//   dump 由 tools/parity_dump.py --case window_attn 生成。
//
// 参考入口与模型实际调用相同：comfy_kitchen.window_attention(q, k, v, windows,
// temporal_window=..., clamp=...)（comfy_kitchen/__init__.py:343-380）。
//
// 覆盖：GQA（group=1/2/4）、clamp=true/false、Tq<Tk 的多 key 平面 + temporal_window 截断、
// 逐平面窗口（Flash video 形态）、窗口被边界截断、窗口大于网格、batch>1。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "l0/dump_reader.h"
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
  std::printf("[win-attn] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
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
  std::printf("[win-attn] %-18s max_abs=%.3e (%.3f%% of peak %.3f) mean_abs=%.3e exact=%zu/%zu (%.2f%%)\n", label,
              e.max_abs, 100.0 * e.max_abs / std::max(e.ref_absmax, 1e-9), e.ref_absmax, e.mean_abs, e.exact,
              e.total, 100.0 * double(e.exact) / double(e.total));
}

// 判据：与 BF16 链路同口径——绝对误差不超过参考值峰值的 2%（1~2 个 BF16 ULP 量级）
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

struct Cfg {
  const char* name;
  int b, tq, tk, h, w, nh, kvh, d;
  std::vector<std::pair<int, int>> windows;  // 1 个 = 所有平面共用；tk 个 = 逐平面
  int tw;                                     // 0 => None（attend 全部平面）
  bool clamp;
};

}  // namespace

int run(int argc, char** argv);

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::printf("[win-attn] EXCEPTION: %s\n", e.what());
    return 1;
  }
}

int run(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_window_attn_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  // 与 parity_dump.py 的 case_window_attn 配置表一一对应
  const std::vector<Cfg> configs = {
      {"wa_gqa_clamp", 1, 1, 1, 7, 9, 4, 2, 64, {{3, 5}}, 1, true},
      {"wa_dit_like", 1, 2, 5, 8, 10, 2, 2, 128, {{5, 7}}, 4, true},
      {"wa_dit_tail", 1, 3, 4, 5, 6, 2, 2, 128, {{4, 4}}, 2, true},
      {"wa_flash_cond", 1, 1, 1, 6, 6, 4, 1, 64, {{4, 4}}, 0, false},
      {"wa_flash_video", 1, 1, 4, 6, 6, 4, 2, 64, {{4, 4}, {4, 4}, {2, 2}, {2, 2}}, 0, false},
      {"wa_cut_window", 1, 1, 1, 4, 5, 2, 1, 64, {{6, 8}}, 1, false},
      {"wa_window_gt_grid", 1, 1, 1, 4, 5, 2, 1, 64, {{10, 10}}, 1, true},
      {"wa_batch2", 2, 2, 3, 4, 4, 2, 2, 64, {{3, 3}}, 2, true},
  };

  for (const Cfg& c : configs) {
    const std::string prefix = std::string(c.name) + "_";
    const auto& q = dump.at(prefix + "q");
    const auto& k = dump.at(prefix + "k");
    const auto& v = dump.at(prefix + "v");
    const auto& ref = dump.at(prefix + "out");

    const std::vector<std::int64_t> want_q = {c.b, c.tq, c.h, c.w, c.nh, c.d};
    const std::vector<std::int64_t> want_k = {c.b, c.tk, c.h, c.w, c.kvh, c.d};
    check(q.shape == want_q && k.shape == want_k && v.shape == want_k && ref.shape == want_q,
          std::string(c.name) + ": dump shapes match config");

    DeviceBuf<__nv_bfloat16> dq(q.numel()), dk(k.numel()), dv(v.numel()), dout(q.numel());
    upload(q.data.data(), dq.ptr, q.numel() * sizeof(__nv_bfloat16), stream);
    upload(k.data.data(), dk.ptr, k.numel() * sizeof(__nv_bfloat16), stream);
    upload(v.data.data(), dv.ptr, v.numel() * sizeof(__nv_bfloat16), stream);

    relay::window_attn::WindowAttnParams p;
    p.batch = c.b;
    p.tq = c.tq;
    p.tk = c.tk;
    p.h = c.h;
    p.w = c.w;
    p.num_heads = c.nh;
    p.kv_heads = c.kvh;
    p.head_dim = c.d;
    p.temporal_window = c.tw;
    p.clamp = c.clamp;
    p.scale = 0.f;
    p.window_count = static_cast<int>(c.windows.size());
    for (std::size_t i = 0; i < c.windows.size(); ++i) {
      p.window_hw[i][0] = c.windows[i].first;
      p.window_hw[i][1] = c.windows[i].second;
    }

    relay::window_attn::window_attention_naive(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const std::vector<__nv_bfloat16> got = download(dout.ptr, q.numel(), stream);
      const Err e = compare_bf16(got, ref.as<__nv_bfloat16>());
      report(c.name, e);
      check(within_peak(e), std::string(c.name) + ": naive max_abs <= 2% of ref peak");
    }
    relay::window_attn::window_attention_tiled(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, stream);
    {
      const std::vector<__nv_bfloat16> got = download(dout.ptr, q.numel(), stream);
      const Err e = compare_bf16(got, ref.as<__nv_bfloat16>());
      report((std::string(c.name) + " tile").c_str(), e);
      check(within_peak(e), std::string(c.name) + ": tiled max_abs <= 2% of ref peak");
    }
  }

  // --- 错误路径 ---
  {
    DeviceBuf<__nv_bfloat16> d(1024);
    relay::window_attn::WindowAttnParams base;
    base.batch = 1;
    base.tq = 1;
    base.tk = 1;
    base.h = 4;
    base.w = 4;
    base.num_heads = 2;
    base.kv_heads = 1;
    base.head_dim = 64;
    base.temporal_window = 1;
    base.window_count = 1;
    base.window_hw[0][0] = 3;
    base.window_hw[0][1] = 3;

    auto rejects = [&](const relay::window_attn::WindowAttnParams& p) {
      try {
        relay::window_attn::window_attention_naive(d.ptr, d.ptr, d.ptr, d.ptr, p, stream);
        return false;
      } catch (const std::invalid_argument&) {
        return true;
      }
    };

    {
      auto p = base;
      p.kv_heads = 3;
      check(rejects(p), "rejects num_heads % kv_heads != 0");
    }
    {
      auto p = base;
      p.tq = 2;
      p.tk = 1;
      check(rejects(p), "rejects tq > tk");
    }
    {
      auto p = base;
      p.head_dim = 32;
      check(rejects(p), "rejects head_dim not in {64, 128}");
    }
    {
      auto p = base;
      p.window_count = 2;  // tk == 1 → 既不是 1 也不是 tk
      check(rejects(p), "rejects window_count not in {1, tk}");
    }
    {
      auto p = base;
      p.window_hw[0][0] = 0;
      check(rejects(p), "rejects non-positive window");
    }
    {
      auto p = base;
      p.h = 0;
      check(rejects(p), "rejects h == 0");
    }
  }

  std::printf("[win-attn] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
