#include "models/relayvsr/window_attn.h"

#include "core/check.h"
#include "kernels/attn/common/ptx.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace relay::window_attn {
namespace {

constexpr int k_threads = 128;
constexpr int k_warps = k_threads / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// 直接法：一个 warp 负责一个 (b, t, y, x, head) query。
//   lane 持有 head_dim 的 1/32（D=64 → 2 个元素，D=128 → 4 个元素）；
//   每个 key 做一次 warp 归约的点积，然后 online softmax 更新（FP32）。
template <int D>
__global__ void window_attn_naive_kernel(const __nv_bfloat16* __restrict__ q,
                                         const __nv_bfloat16* __restrict__ k,
                                         const __nv_bfloat16* __restrict__ v,
                                         __nv_bfloat16* __restrict__ out, WindowAttnParams p) {
  constexpr int k_e = D / 32;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const std::int64_t idx = std::int64_t(blockIdx.x) * k_warps + warp;
  const std::int64_t total = std::int64_t(p.batch) * p.tq * p.h * p.w * p.num_heads;
  if (idx >= total) return;

  const int head = static_cast<int>(idx % p.num_heads);
  std::int64_t rest = idx / p.num_heads;
  const int x = static_cast<int>(rest % p.w);
  rest /= p.w;
  const int y = static_cast<int>(rest % p.h);
  rest /= p.h;
  const int t = static_cast<int>(rest % p.tq);
  rest /= p.tq;
  const int b = static_cast<int>(rest);

  const int kv_head = head / (p.num_heads / p.kv_heads);
  const float scale = p.scale > 0.f ? p.scale : rsqrtf(static_cast<float>(D));
  const std::int64_t kv_stride = std::int64_t(p.kv_heads) * D;
  const std::int64_t plane_stride = std::int64_t(p.h) * p.w * kv_stride;

  const std::int64_t qoff = ((((std::int64_t(b) * p.tq + t) * p.h + y) * p.w + x) * p.num_heads + head) * D;
  float qv[k_e];
#pragma unroll
  for (int i = 0; i < k_e; ++i) qv[i] = __bfloat162float(q[qoff + lane + i * 32]);

  float m = -FLT_MAX;
  float l = 0.f;
  float acc[k_e];
#pragma unroll
  for (int i = 0; i < k_e; ++i) acc[i] = 0.f;

  const int last = t + p.tk - p.tq;
  const int tw = p.temporal_window <= 0 ? p.tk : min(p.temporal_window, p.tk);
  const int p0 = max(0, last - tw + 1);

  for (int pl = p0; pl <= last; ++pl) {
    const int ws = p.window_count == 1 ? 0 : pl;
    int wh = p.window_hw[ws][0];
    int ww = p.window_hw[ws][1];
    if (p.clamp) {
      wh = min(wh, p.h);
      ww = min(ww, p.w);
    }
    int ly = y - wh / 2;
    int lx = x - ww / 2;
    if (p.clamp) {
      ly = min(max(ly, 0), p.h - wh);
      lx = min(max(lx, 0), p.w - ww);
    }
    const int ky0 = max(ly, 0), ky1 = min(ly + wh, p.h);
    const int kx0 = max(lx, 0), kx1 = min(lx + ww, p.w);

    const std::int64_t plane_base = (std::int64_t(b) * p.tk + pl) * plane_stride;
    for (int ky = ky0; ky < ky1; ++ky) {
      const std::int64_t row_base = plane_base + std::int64_t(ky) * p.w * kv_stride + kv_head * D;
      for (int kx = kx0; kx < kx1; ++kx) {
        const std::int64_t off = row_base + std::int64_t(kx) * kv_stride;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < k_e; ++i) dot += qv[i] * __bfloat162float(k[off + lane + i * 32]);
        dot = warp_sum(dot) * scale;

        const float m_new = fmaxf(m, dot);
        const float alpha = expf(m - m_new);
        const float beta = expf(dot - m_new);
        l = l * alpha + beta;
        m = m_new;
#pragma unroll
        for (int i = 0; i < k_e; ++i) acc[i] = acc[i] * alpha + beta * __bfloat162float(v[off + lane + i * 32]);
      }
    }
  }

  const float inv = 1.f / l;
#pragma unroll
  for (int i = 0; i < k_e; ++i) out[qoff + lane + i * 32] = __float2bfloat16_rn(acc[i] * inv);
}

void validate(const WindowAttnParams& p) {
  auto bad = [](const std::string& msg) { throw std::invalid_argument("window_attention: " + msg); };
  if (p.batch <= 0 || p.tq <= 0 || p.tk <= 0 || p.h <= 0 || p.w <= 0) bad("batch/tq/tk/h/w must be positive");
  if (p.num_heads <= 0 || p.kv_heads <= 0) bad("num_heads/kv_heads must be positive");
  if (p.num_heads % p.kv_heads != 0) bad("num_heads must be divisible by kv_heads");
  if (p.tq > p.tk) bad("tq must be <= tk (query planes are the last tq key planes)");
  if (p.head_dim != 64 && p.head_dim != 128) {
    bad("only head_dim 64 or 128 is supported, got " + std::to_string(p.head_dim));
  }
  if (p.window_count != 1 && p.window_count != p.tk) bad("window_count must be 1 or tk");
  if (p.window_count > k_max_window_planes) {
    bad("per-plane windows support at most " + std::to_string(k_max_window_planes) + " planes, got tk=" +
        std::to_string(p.tk));
  }
  for (int i = 0; i < p.window_count; ++i) {
    if (p.window_hw[i][0] <= 0 || p.window_hw[i][1] <= 0) bad("window sizes must be positive");
  }
}

template <int D>
void launch_naive(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
                  const WindowAttnParams& p, cudaStream_t stream) {
  const std::int64_t total = std::int64_t(p.batch) * p.tq * p.h * p.w * p.num_heads;
  const std::int64_t blocks = (total + k_warps - 1) / k_warps;
  window_attn_naive_kernel<D><<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(q, k, v, out, p);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void window_attention_naive(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            __nv_bfloat16* out, const WindowAttnParams& params, cudaStream_t stream) {
  validate(params);
  if (params.head_dim == 64) {
    launch_naive<64>(q, k, v, out, params, stream);
  } else {
    launch_naive<128>(q, k, v, out, params, stream);
  }
}

// ===========================================================================
// Tiled kernel（T4.3）
//
// block = 8×8 查询 tile（BM=64，4 warp，每 warp 16 行），key tile BN=16；
// Q/K/V 经 swizzle_xor8 的无冲突布局进 smem，ldmatrix 取 fragment，mma_bf16 做 QK^T / PV。
// 窗口语义与 naive 完全一致：每个 key 平面先算该 tile 的 union 矩形，按线性下标遍历
// （j -> ky = j / uw, kx = j % uw），再在 score fragment 上按每行自己的窗口边界掩码。
// ===========================================================================

namespace {

using tela::attn::ptx::ex2;
using tela::attn::ptx::ldsm4;
using tela::attn::ptx::ldsm4_t;
using tela::attn::ptx::mma_bf16;
using tela::attn::ptx::pack_bf16;
using tela::attn::ptx::swizzle_xor8;
using tela::attn::ptx::to_smem;

constexpr int k_qth = 8;  // 查询 tile 高
constexpr int k_qtw = 8;  // 查询 tile 宽
constexpr int k_qm = k_qth * k_qtw;
constexpr int k_kn = 16;  // 每个 key tile 的 key 数
constexpr int k_twarps = 4;
constexpr int k_tthreads = k_twarps * 32;
constexpr float k_neg = -1e30f;
constexpr float k_log2e = 1.4426950408889634f;

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_z(uint32_t dst, const void* src, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// 线性 key 下标 j -> 平面内 (ky, kx)。uw 是 union 宽；浮点倒数 + 一步校正。
__device__ __forceinline__ int div_uw(int j, float inv_uw, int uw) {
  int q = static_cast<int>(float(j) * inv_uw);
  q -= (q * uw > j) ? 1 : 0;
  q += ((q + 1) * uw <= j) ? 1 : 0;
  return q;
}

template <int D>
__global__ void __launch_bounds__(k_tthreads) window_attn_tiled_kernel(const __nv_bfloat16* __restrict__ q,
                                                                       const __nv_bfloat16* __restrict__ k,
                                                                       const __nv_bfloat16* __restrict__ v,
                                                                       __nv_bfloat16* __restrict__ out,
                                                                       WindowAttnParams p, int tiles_x) {
  constexpr int k_row_bytes = D * 2;
  constexpr int k_chunks = D / 8;   // 每行 16B chunk 数
  constexpr int k_kiters = D / 16;  // QK^T 的 k 维分段（每段 16）
  constexpr int k_ontiles = D / 8;  // PV 输出的 n8 tile 数

  __shared__ __align__(16) __nv_bfloat16 sQ[k_qm * D];
  __shared__ __align__(16) __nv_bfloat16 sK[k_kn * D];
  __shared__ __align__(16) __nv_bfloat16 sV[k_kn * D];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;  // 0..7：fragment 的行
  const int t4 = lane & 3;    // 0..3：fragment 的列对

  const int nh = p.num_heads;
  const int head = blockIdx.z % nh;
  const int b = blockIdx.z / nh;
  const int kvh = head / (nh / p.kv_heads);
  const int tq = blockIdx.y;

  const int tx = blockIdx.x % tiles_x;
  const int ty = blockIdx.x / tiles_x;
  const int y0 = ty * k_qth;
  const int x0 = tx * k_qtw;

  const uint32_t sq = to_smem(&sQ[0]);
  const uint32_t sk = to_smem(&sK[0]);
  const uint32_t sv = to_smem(&sV[0]);

  // ---- Q tile -> smem（16B chunk，swizzle 无冲突）----
  {
    const int total = k_qm * k_chunks;
    for (int idx = tid; idx < total; idx += k_tthreads) {
      const int r = idx / k_chunks;
      const int ch = idx - r * k_chunks;
      const int qy = y0 + (r >> 3), qx = x0 + (r & 7);
      const bool ok = qy < p.h && qx < p.w;
      const std::int64_t row = ((std::int64_t)(b * p.tq + tq) * p.h + (ok ? qy : 0)) * p.w + (ok ? qx : 0);
      const std::int64_t off = (row * nh + head) * D + ch * 8;
      cp_async16_z(sq + swizzle_xor8(r, ch, k_row_bytes), q + off, ok ? 16 : 0);
    }
    cp_commit();
    cp_wait_all();
  }
  __syncthreads();

  uint32_t qa[k_kiters][4];
  {
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < k_kiters; ++kc) {
      ldsm4(qa[kc], sq + swizzle_xor8(warp * 16 + row_in_16, 2 * kc + half, k_row_bytes));
    }
  }

  const int qrow0 = warp * 16 + gid;
  const int qrow1 = qrow0 + 8;
  const int qy0 = y0 + (qrow0 >> 3), qx0 = x0 + (qrow0 & 7);
  const int qy1 = y0 + (qrow1 >> 3), qx1 = x0 + (qrow1 & 7);
  const bool vrow0 = qy0 < p.h && qx0 < p.w;
  const bool vrow1 = qy1 < p.h && qx1 < p.w;

  const float scale_log2 = (p.scale > 0.f ? p.scale : rsqrtf(static_cast<float>(D))) * k_log2e;

  float o[k_ontiles][4];
#pragma unroll
  for (int i = 0; i < k_ontiles; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m[2] = {k_neg, k_neg};
  float l[2] = {0.f, 0.f};

  const int last = tq + p.tk - p.tq;
  const int tw = p.temporal_window <= 0 ? p.tk : min(p.temporal_window, p.tk);
  const int p0 = max(0, last - tw + 1);

  for (int pl = p0; pl <= last; ++pl) {
    const int ws = p.window_count == 1 ? 0 : pl;
    int wh = p.window_hw[ws][0], ww = p.window_hw[ws][1];
    if (p.clamp) {
      wh = min(wh, p.h);
      ww = min(ww, p.w);
    }

    // 该 tile 在 key 平面 pl 上需要的 union 矩形
    const int ylast = min(y0 + k_qth - 1, p.h - 1);
    const int xlast = min(x0 + k_qtw - 1, p.w - 1);
    int ly0 = y0 - wh / 2, ly1 = ylast - wh / 2;
    int lx0 = x0 - ww / 2, lx1 = xlast - ww / 2;
    if (p.clamp) {
      ly0 = min(max(ly0, 0), p.h - wh);
      ly1 = min(max(ly1, 0), p.h - wh);
      lx0 = min(max(lx0, 0), p.w - ww);
      lx1 = min(max(lx1, 0), p.w - ww);
    }
    const int ylo = max(ly0, 0), yhi = min(ly1 + wh, p.h);
    const int xlo = max(lx0, 0), xhi = min(lx1 + ww, p.w);
    const int uw = xhi - xlo;
    const int n = (yhi - ylo) * uw;
    if (n <= 0) continue;

    // 每个线程负责两行（fragment 的 gid 行与 gid+8 行）各自的窗口边界
    auto row_bounds = [&](int qy, int qx, bool valid, int& by0, int& by1, int& bx0, int& bx1) {
      if (!valid) {
        by0 = 1;
        by1 = 0;
        bx0 = 1;
        bx1 = 0;  // 空窗口 → 整行被掩掉
        return;
      }
      int ly = qy - wh / 2, lx = qx - ww / 2;
      if (p.clamp) {
        ly = min(max(ly, 0), p.h - wh);
        lx = min(max(lx, 0), p.w - ww);
      }
      by0 = max(ly, 0);
      by1 = min(ly + wh, p.h);
      bx0 = max(lx, 0);
      bx1 = min(lx + ww, p.w);
    };
    int b0y0, b0y1, b0x0, b0x1, b1y0, b1y1, b1x0, b1x1;
    row_bounds(qy0, qx0, vrow0, b0y0, b0y1, b0x0, b0x1);
    row_bounds(qy1, qx1, vrow1, b1y0, b1y1, b1x0, b1x1);

    const float inv_uw = 1.f / static_cast<float>(uw);
    const int ntiles = (n + k_kn - 1) / k_kn;

    for (int tile = 0; tile < ntiles; ++tile) {
      const int jbase = tile * k_kn;

      __syncthreads();
      for (int idx = tid; idx < k_kn * k_chunks; idx += k_tthreads) {
        const int i = idx / k_chunks;
        const int ch = idx - i * k_chunks;
        int j = jbase + i;
        if (j >= n) j = n - 1;  // 尾部重复最后一个 key，掩码会剔除
        const int ky = div_uw(j, inv_uw, uw);
        const int kx = j - ky * uw;
        const std::int64_t row = ((std::int64_t)(b * p.tk + pl) * p.h + (ylo + ky)) * p.w + (xlo + kx);
        const std::int64_t off = (row * p.kv_heads + kvh) * D + ch * 8;
        const uint32_t dst = swizzle_xor8(i, ch, k_row_bytes);
        cp_async16(sk + dst, k + off);
        cp_async16(sv + dst, v + off);
      }
      cp_commit();
      cp_wait_all();
      __syncthreads();

      // QK^T：s[0] = keys 0..7，s[1] = keys 8..15
      float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      {
        const int krow = (lane >> 4) * 8 + (lane & 7);
        const int khalf = (lane >> 3) & 1;
#pragma unroll
        for (int kc = 0; kc < k_kiters; ++kc) {
          uint32_t bfrag[4];
          ldsm4(bfrag, sk + swizzle_xor8(krow, 2 * kc + khalf, k_row_bytes));
          mma_bf16(s[0], qa[kc], bfrag[0], bfrag[1]);
          mma_bf16(s[1], qa[kc], bfrag[2], bfrag[3]);
        }
      }

      // 掩码 + scale：每线程 4 个不同 key 列（n-tile0 的 2t4/2t4+1，n-tile1 的 +8）
      {
        const int jj[4] = {jbase + 2 * t4, jbase + 2 * t4 + 1, jbase + 8 + 2 * t4, jbase + 8 + 2 * t4 + 1};
        int kyv[4], kxv[4];
        bool okv[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int j = jj[c];
          okv[c] = j < n;
          const int jc = okv[c] ? j : n - 1;
          const int ky = div_uw(jc, inv_uw, uw);
          kyv[c] = ky + ylo;
          kxv[c] = (jc - ky * uw) + xlo;
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int q2 = nt * 2 + c;
            const int ky = kyv[q2], kx = kxv[q2];
            const bool ok0 = okv[q2] && ky >= b0y0 && ky < b0y1 && kx >= b0x0 && kx < b0x1;
            const bool ok1 = okv[q2] && ky >= b1y0 && ky < b1y1 && kx >= b1x0 && kx < b1x1;
            s[nt][c] = ok0 ? s[nt][c] * scale_log2 : k_neg;
            s[nt][2 + c] = ok1 ? s[nt][2 + c] * scale_log2 : k_neg;
          }
        }
      }
      // online softmax（每个 gid 的 4 条 lane 合并同一行）
      float mx0 = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
      float mx1 = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      const float mn0 = fmaxf(m[0], mx0), mn1 = fmaxf(m[1], mx1);
      const float a0 = ex2(m[0] - mn0), a1 = ex2(m[1] - mn1);
      m[0] = mn0;
      m[1] = mn1;
      l[0] *= a0;
      l[1] *= a1;
#pragma unroll
      for (int i = 0; i < k_ontiles; ++i) {
        o[i][0] *= a0;
        o[i][1] *= a0;
        o[i][2] *= a1;
        o[i][3] *= a1;
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        s[nt][0] = ex2(s[nt][0] - mn0);
        s[nt][1] = ex2(s[nt][1] - mn0);
        s[nt][2] = ex2(s[nt][2] - mn1);
        s[nt][3] = ex2(s[nt][3] - mn1);
      }
      float sum0 = s[0][0] + s[0][1] + s[1][0] + s[1][1];
      float sum1 = s[0][2] + s[0][3] + s[1][2] + s[1][3];
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
      l[0] += sum0;
      l[1] += sum1;

      // PV：pa 是 16(rows) × 16(keys) 的 A fragment
      uint32_t pa[4];
      pa[0] = pack_bf16(s[0][0], s[0][1]);
      pa[1] = pack_bf16(s[0][2], s[0][3]);
      pa[2] = pack_bf16(s[1][0], s[1][1]);
      pa[3] = pack_bf16(s[1][2], s[1][3]);
      const int vrow = ((lane >> 3) & 1) * 8 + (lane & 7);
      const int vhalf = lane >> 4;
#pragma unroll
      for (int dp = 0; dp < k_ontiles / 2; ++dp) {
        uint32_t vb[4];
        ldsm4_t(vb, sv + swizzle_xor8(vrow, 2 * dp + vhalf, k_row_bytes));
        mma_bf16(o[2 * dp], pa, vb[0], vb[1]);
        mma_bf16(o[2 * dp + 1], pa, vb[2], vb[3]);
      }
    }
  }

  const float inv0 = 1.f / l[0], inv1 = 1.f / l[1];
  if (vrow0) {
    const std::int64_t row = ((std::int64_t)(b * p.tq + tq) * p.h + qy0) * p.w + qx0;
    __nv_bfloat16* dst = out + (row * nh + head) * D;
#pragma unroll
    for (int i = 0; i < k_ontiles; ++i) {
      *reinterpret_cast<__nv_bfloat162*>(dst + i * 8 + 2 * t4) =
          __floats2bfloat162_rn(o[i][0] * inv0, o[i][1] * inv0);
    }
  }
  if (vrow1) {
    const std::int64_t row = ((std::int64_t)(b * p.tq + tq) * p.h + qy1) * p.w + qx1;
    __nv_bfloat16* dst = out + (row * nh + head) * D;
#pragma unroll
    for (int i = 0; i < k_ontiles; ++i) {
      *reinterpret_cast<__nv_bfloat162*>(dst + i * 8 + 2 * t4) =
          __floats2bfloat162_rn(o[i][2] * inv1, o[i][3] * inv1);
    }
  }
}

template <int D>
void launch_tiled(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
                  const WindowAttnParams& p, cudaStream_t stream) {
  const int tiles_x = (p.w + k_qtw - 1) / k_qtw;
  const int tiles_y = (p.h + k_qth - 1) / k_qth;
  const dim3 grid(static_cast<unsigned>(tiles_x * tiles_y), static_cast<unsigned>(p.tq),
                  static_cast<unsigned>(p.batch * p.num_heads));
  window_attn_tiled_kernel<D><<<grid, k_tthreads, 0, stream>>>(q, k, v, out, p, tiles_x);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void window_attention_tiled(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            __nv_bfloat16* out, const WindowAttnParams& params, cudaStream_t stream) {
  validate(params);
  if (params.head_dim == 64) {
    launch_tiled<64>(q, k, v, out, params, stream);
  } else {
    launch_tiled<128>(q, k, v, out, params, stream);
  }
}

}  // namespace relay::window_attn
