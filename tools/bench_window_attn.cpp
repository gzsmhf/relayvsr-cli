// T4.4：窗口注意力 naive vs tile 性能基准。
//
// 用法：bench_window_attn [--iters N]
//
// 测的是 T4.2 的 4 个真实形状（golden 1216×672 → latent 84×152 → DiT patch 42×76）：
//   dit_chunk : DiT  Tq=Tk=2   42×76  NH=24 D=128  窗口 22×40  tw=4  clamp
//   dit_past  : DiT  Tq=2 Tk=5 42×76  NH=24 D=128  窗口 22×40  tw=4  clamp（3 past + 2 chunk）
//   fcond     : Flash condition Tq=Tk=1 84×152 NH=8 KVH=2 D=64 窗口 48×48 clamp=false
//   fvid      : Flash video Tq=1 Tk=4  84×152 NH=8 KVH=2 D=64 窗口 [48,48]×2+[24,24]×2 clamp=false
//
// 输入为确定性 xorshift 随机 BF16；CUDA event 计时（先 warmup，再取多次平均）。
// 输出：每次调用耗时、useful TFLOP/s（有效 FLOP / 时间）、tile 相对 naive 的加速比。

#include "core/check.h"
#include "models/relayvsr/window_attn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

struct BenchCase {
  const char* name;
  int b, tq, tk, h, w, nh, kvh, d;
  int window_count;
  int win[4][2];
  int tw;  // 0 => None（全部平面）
  bool clamp;
};

const BenchCase kCases[] = {
    {"dit_chunk", 1, 2, 2, 42, 76, 24, 24, 128, 1, {{22, 40}}, 4, true},
    {"dit_past", 1, 2, 5, 42, 76, 24, 24, 128, 1, {{22, 40}}, 4, true},
    {"fcond", 1, 1, 1, 84, 152, 8, 2, 64, 1, {{48, 48}}, 0, false},
    {"fvid", 1, 1, 4, 84, 152, 8, 2, 64, 4, {{48, 48}, {48, 48}, {24, 24}, {24, 24}}, 0, false},
};

relay::window_attn::WindowAttnParams to_params(const BenchCase& c) {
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
  p.window_count = c.window_count;
  for (int i = 0; i < c.window_count; ++i) {
    p.window_hw[i][0] = c.win[i][0];
    p.window_hw[i][1] = c.win[i][1];
  }
  return p;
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

// 确定性 xorshift32 → [-1, 1)
std::uint32_t xs(std::uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

std::vector<__nv_bfloat16> make_random(std::size_t count, std::uint32_t seed) {
  std::vector<__nv_bfloat16> v(count);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t r = xs(s) & 0xffffffu;
    const float f = (float(r) / 8388608.f) - 1.f;
    v[i] = __float2bfloat16_rn(f);
  }
  return v;
}

template <class F>
double time_ms(F&& launch, int iters, int warmup) {
  for (int i = 0; i < warmup; ++i) launch();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) launch();
  CUDA_CHECK(cudaEventRecord(e1));
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return double(ms) / double(iters);
}

// 有效 (query, key) 对数：与语义一致（clamp=false 时边界 query 的窗口被截断）。
double useful_pairs(const BenchCase& c) {
  double pairs = 0;
  for (int t = 0; t < c.tq; ++t) {
    const int last = t + c.tk - c.tq;
    const int tw = c.tw <= 0 ? c.tk : std::min(c.tw, c.tk);
    const int p0 = std::max(0, last - tw + 1);
    for (int pl = p0; pl <= last; ++pl) {
      int wh = c.window_count == 1 ? c.win[0][0] : c.win[pl][0];
      int ww = c.window_count == 1 ? c.win[0][1] : c.win[pl][1];
      if (c.clamp) {
        wh = std::min(wh, c.h);
        ww = std::min(ww, c.w);
        pairs += double(c.h) * c.w * wh * ww;
      } else {
        double sy = 0, sx = 0;
        for (int y = 0; y < c.h; ++y) {
          const int low = y - wh / 2;
          sy += double(std::min(low + wh, c.h) - std::max(low, 0));
        }
        for (int x = 0; x < c.w; ++x) {
          const int low = x - ww / 2;
          sx += double(std::min(low + ww, c.w) - std::max(low, 0));
        }
        pairs += sy * sx;
      }
    }
  }
  return pairs * double(c.b) * c.nh;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int iters_override = 0;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters_override = std::atoi(argv[++i]);
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("[bench] %s  sm_%d%d  %d SM\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    std::printf("\n%-10s %-34s %10s %10s %9s %10s %10s\n", "case", "shape", "naive ms", "tile ms", "speedup",
                "tile TF/s", "naive TF/s");
    std::printf("%s\n", std::string(132, '-').c_str());

    for (const BenchCase& c : kCases) {
      const auto p = to_params(c);
      const std::size_t qn = std::size_t(c.b) * c.tq * c.h * c.w * c.nh * c.d;
      const std::size_t kn = std::size_t(c.b) * c.tk * c.h * c.w * c.kvh * c.d;

      const auto hq = make_random(qn, 0x1234567u);
      const auto hk = make_random(kn, 0x89abcdefu);
      const auto hv = make_random(kn, 0xfeedbeefu);

      DeviceBuf<__nv_bfloat16> dq(qn), dk(kn), dv(kn), dout(qn);
      CUDA_CHECK(cudaMemcpy(dq.ptr, hq.data(), qn * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dk.ptr, hk.data(), kn * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dv.ptr, hv.data(), kn * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

      auto run_naive = [&] {
        relay::window_attn::window_attention_naive(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, nullptr);
      };
      auto run_tiled = [&] {
        relay::window_attn::window_attention_tiled(dq.ptr, dk.ptr, dv.ptr, dout.ptr, p, nullptr);
      };

      // 先各跑一次估时（毫秒），自适应迭代次数（目标 ~500 ms 的测量窗口，1..50 次）
      const double t_naive_1 = time_ms(run_naive, 1, 1);
      const double t_tile_1 = time_ms(run_tiled, 1, 1);
      auto pick_iters = [&](double t_ms) {
        if (iters_override > 0) return iters_override;
        const double target = 500.0;  // ms
        const int n = t_ms > 0 ? int(target / t_ms) : 50;
        return std::max(1, std::min(50, n));
      };
      const int in = pick_iters(t_naive_1);
      const int it = pick_iters(t_tile_1);
      const double t_naive = time_ms(run_naive, in, 1);
      const double t_tile = time_ms(run_tiled, it, 2);

      const double flops = useful_pairs(c) * 4.0 * c.d;  // (QK + PV) × 2 flop / MAC
      const double naive_tf = flops / (t_naive * 1e9);
      const double tile_tf = flops / (t_tile * 1e9);

      char shape[64];
      std::snprintf(shape, sizeof(shape), "b%d tq%d tk%d %dx%d nh%d d%d", c.b, c.tq, c.tk, c.h, c.w, c.nh, c.d);
      std::printf("%-10s %-34s %10.3f %10.3f %8.1fx %10.2f %10.2f\n", c.name, shape, t_naive, t_tile,
                  t_naive / t_tile, tile_tf, naive_tf);
      std::printf("%-10s   (iters: naive=%d tile=%d; useful pairs %.3g, %.1f GFLOP)\n", "", in, it,
                  useful_pairs(c), flops / 1e9);
    }
    std::printf("\n");
    return 0;
  } catch (const std::exception& e) {
    std::printf("[bench] EXCEPTION: %s\n", e.what());
    return 1;
  }
}
