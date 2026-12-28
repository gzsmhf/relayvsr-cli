#include "models/relayvsr/ops.h"

#include "core/check.h"
#include "kernels/linear/blas.h"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace relay::ops {
namespace {

constexpr int k_block = 256;

void require_positive(const char* what, int n, int c, int h, int w, int r) {
  if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || r <= 0) {
    throw std::invalid_argument(std::string(what) + ": n/c/h/w/r must be positive, got " + std::to_string(n) + "/" +
                                std::to_string(c) + "/" + std::to_string(h) + "/" + std::to_string(w) + "/" +
                                std::to_string(r));
  }
}

// y[n, c*r*r + i*r + j, yo, xo] = x[n, c, yo*r + i, xo*r + j]
template <class T>
__global__ void unshuffle_kernel(const T* __restrict__ x, T* __restrict__ y, int c, int h, int w, int r,
                                 std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ho = h / r, wo = w / r;
  const std::size_t plane = std::size_t(ho) * wo;
  const std::size_t per_n = plane * std::size_t(c) * r * r;
  const int n_idx = static_cast<int>(idx / per_n);
  const std::size_t rest = idx - std::size_t(n_idx) * per_n;
  const int cr = static_cast<int>(rest / plane);
  const int yx = static_cast<int>(rest % plane);
  const int xo = yx % wo, yo = yx / wo;
  const int c_in = cr / (r * r);
  const int rem = cr % (r * r);
  const int i = rem / r, j = rem % r;

  const std::size_t row = (std::size_t(n_idx) * c + c_in) * h + (yo * r + i);
  y[idx] = x[row * w + (xo * r + j)];
}

// y[n, c, yo*r + i, xo*r + j] = x[n, c*r*r + i*r + j, yo, xo]
template <class T>
__global__ void shuffle_kernel(const T* __restrict__ x, T* __restrict__ y, int c_out, int h, int w, int r,
                               std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ho = h * r, wo = w * r;
  const std::size_t plane = std::size_t(ho) * wo;
  const int nc = static_cast<int>(idx / plane);
  const int yx = static_cast<int>(idx % plane);
  const int xo = yx % wo, yo = yx / wo;
  const int n_idx = nc / c_out, c_o = nc % c_out;
  const int i = yo % r, j = xo % r;
  const int c_in = c_o * r * r + i * r + j;

  const std::size_t row = (std::size_t(n_idx) * (c_out * r * r) + c_in) * h + (yo / r);
  y[idx] = x[row * w + (xo / r)];
}

}  // namespace

void pixel_unshuffle(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int h, int w, int r,
                     cudaStream_t stream) {
  require_positive("pixel_unshuffle", n, c, h, w, r);
  if (h % r != 0 || w % r != 0) {
    throw std::invalid_argument("pixel_unshuffle: h=" + std::to_string(h) + " w=" + std::to_string(w) +
                                " are not divisible by r=" + std::to_string(r));
  }
  const std::size_t total = std::size_t(n) * c * r * r * (h / r) * (w / r);
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  unshuffle_kernel<__nv_bfloat16><<<grid, k_block, 0, stream>>>(x, y, c, h, w, r, total);
  CUDA_CHECK(cudaGetLastError());
}

void pixel_unshuffle(const float* x, float* y, int n, int c, int h, int w, int r, cudaStream_t stream) {
  require_positive("pixel_unshuffle", n, c, h, w, r);
  if (h % r != 0 || w % r != 0) {
    throw std::invalid_argument("pixel_unshuffle: h=" + std::to_string(h) + " w=" + std::to_string(w) +
                                " are not divisible by r=" + std::to_string(r));
  }
  const std::size_t total = std::size_t(n) * c * r * r * (h / r) * (w / r);
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  unshuffle_kernel<float><<<grid, k_block, 0, stream>>>(x, y, c, h, w, r, total);
  CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int h, int w, int r,
                   cudaStream_t stream) {
  require_positive("pixel_shuffle", n, c, h, w, r);
  const std::size_t total = std::size_t(n) * c * (h * r) * (w * r);
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  shuffle_kernel<__nv_bfloat16><<<grid, k_block, 0, stream>>>(x, y, c, h, w, r, total);
  CUDA_CHECK(cudaGetLastError());
}

// --- bicubic ---

namespace {

__device__ __forceinline__ float cubic1(float t) {
  const float a = -0.75f;
  return ((a + 2.f) * t - (a + 3.f)) * t * t + 1.f;
}

__device__ __forceinline__ float cubic2(float t) {
  const float a = -0.75f;
  return ((a * t - 5.f * a) * t + 8.f * a) * t - 4.f * a;
}

__global__ void bicubic_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int h, int w,
                               int out_h, int out_w, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int ox = static_cast<int>(idx % out_w);
  const int oy = static_cast<int>((idx / out_w) % out_h);
  const int nc = static_cast<int>(idx / (std::size_t(out_w) * out_h));

  // area_pixel_compute_source_index（align_corners=false, cubic=true）
  const float real_y = (float(h) / float(out_h)) * (float(oy) + 0.5f) - 0.5f;
  const float real_x = (float(w) / float(out_w)) * (float(ox) + 0.5f) - 0.5f;
  const int in_y = static_cast<int>(floorf(real_y));
  const int in_x = static_cast<int>(floorf(real_x));
  const float t_y = real_y - float(in_y);
  const float t_x = real_x - float(in_x);

  const float cx[4] = {cubic2(t_x + 1.f), cubic1(t_x), cubic1(1.f - t_x), cubic2(2.f - t_x)};
  const float cy[4] = {cubic2(t_y + 1.f), cubic1(t_y), cubic1(1.f - t_y), cubic2(2.f - t_y)};

  const __nv_bfloat16* src = x + std::size_t(nc) * h * w;
  float acc = 0.f;
  for (int j = 0; j < 4; ++j) {
    const int yy = min(max(in_y - 1 + j, 0), h - 1);
    float row = 0.f;
    for (int i = 0; i < 4; ++i) {
      const int xx = min(max(in_x - 1 + i, 0), w - 1);
      row += __bfloat162float(src[std::size_t(yy) * w + xx]) * cx[i];
    }
    acc += row * cy[j];
  }
  y[idx] = __float2bfloat16_rn(acc);
}

}  // namespace

void bicubic_upsample(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int h, int w, int out_h, int out_w,
                      cudaStream_t stream) {
  if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || out_h <= 0 || out_w <= 0) {
    throw std::invalid_argument("bicubic_upsample: all dimensions must be positive");
  }
  const std::size_t total = std::size_t(n) * c * out_h * out_w;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  bicubic_kernel<<<grid, k_block, 0, stream>>>(x, y, h, w, out_h, out_w, total);
  CUDA_CHECK(cudaGetLastError());
}

// --- 3D RoPE ---

namespace {

// comfy: scale = torch.linspace(0, (dim-2)/dim, steps=dim//2, dtype=float64)，omega = 1 / theta**scale
__device__ __forceinline__ double rope_omega(int j, int dim, double theta) {
  const double end = double(dim - 2) / double(dim);
  const double step = end / double(dim / 2 - 1);
  return 1.0 / pow(theta, step * double(j));
}

__global__ void rope_freqs_kernel(const float* __restrict__ ids, float* __restrict__ freqs, int s, int a0, int a1,
                                  int a2, double theta) {
  const int pairs = (a0 + a1 + a2) / 2;
  const std::size_t total = std::size_t(s) * pairs;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int t = static_cast<int>(idx / pairs);
  const int p = static_cast<int>(idx % pairs);

  int axis = 0, local = p, dim = a0;
  if (p >= a0 / 2 + a1 / 2) {
    axis = 2;
    local = p - a0 / 2 - a1 / 2;
    dim = a2;
  } else if (p >= a0 / 2) {
    axis = 1;
    local = p - a0 / 2;
    dim = a1;
  }

  const double angle = double(ids[std::size_t(t) * 3 + axis]) * rope_omega(local, dim, theta);
  const double c = cos(angle), sn = sin(angle);

  float* f = freqs + (std::size_t(t) * pairs + p) * 4;
  f[0] = float(c);
  f[1] = float(-sn);
  f[2] = float(sn);
  f[3] = float(c);
}

__global__ void apply_rope1_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ freqs, int b, int s,
                                   int n, int d) {
  const int pairs = d / 2;
  const std::size_t total = std::size_t(b) * s * n * pairs;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int p = static_cast<int>(idx % pairs);
  const int n_i = static_cast<int>((idx / pairs) % n);
  const int s_i = static_cast<int>((idx / (std::size_t(pairs) * n)) % s);
  const int b_i = static_cast<int>(idx / (std::size_t(pairs) * n * s));

  const float* f = freqs + (std::size_t(s_i) * pairs + p) * 4;
  const float c = f[0], neg_sin = f[1], sn = f[2];

  const std::size_t base = ((std::size_t(b_i) * s + s_i) * n + n_i) * d + 2 * p;
  const float xe = __bfloat162float(x[base]);
  const float xo = __bfloat162float(x[base + 1]);
  x[base] = __float2bfloat16_rn(c * xe + neg_sin * xo);
  x[base + 1] = __float2bfloat16_rn(sn * xe + c * xo);
}

}  // namespace

void rope_freqs(const float* ids, float* freqs, int s, int head_dim, std::array<int, 3> axes_dim, float theta,
                cudaStream_t stream) {
  if (s <= 0 || head_dim <= 0) throw std::invalid_argument("rope_freqs: s and head_dim must be positive");
  for (const int a : axes_dim) {
    if (a <= 0 || a % 2 != 0) {
      throw std::invalid_argument("rope_freqs: every axes_dim entry must be positive and even");
    }
  }
  if (axes_dim[0] + axes_dim[1] + axes_dim[2] != head_dim) {
    throw std::invalid_argument("rope_freqs: axes_dim sum " + std::to_string(axes_dim[0] + axes_dim[1] + axes_dim[2]) +
                                " must equal head_dim " + std::to_string(head_dim));
  }
  const std::size_t total = std::size_t(s) * (head_dim / 2);
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  rope_freqs_kernel<<<grid, k_block, 0, stream>>>(ids, freqs, s, axes_dim[0], axes_dim[1], axes_dim[2],
                                                  double(theta));
  CUDA_CHECK(cudaGetLastError());
}

void apply_rope1(__nv_bfloat16* x, const float* freqs, int b, int s, int n, int d, cudaStream_t stream) {
  if (b <= 0 || s <= 0 || n <= 0 || d <= 0 || d % 2 != 0) {
    throw std::invalid_argument("apply_rope1: b/s/n must be positive and d must be even");
  }
  const std::size_t total = std::size_t(b) * s * n * (d / 2);
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  apply_rope1_kernel<<<grid, k_block, 0, stream>>>(x, freqs, b, s, n, d);
  CUDA_CHECK(cudaGetLastError());
}

// --- sinusoidal time embedding ---

namespace {

__global__ void sinusoidal_kernel(const float* __restrict__ position, float* __restrict__ out, int dim,
                                  std::size_t total) {
  const int half = dim / 2;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int i = static_cast<int>(idx / half);
  const int j = static_cast<int>(idx % half);
  const float freq = powf(10000.f, -float(j) / float(half));
  const float angle = position[i] * freq;
  out[std::size_t(i) * dim + j] = cosf(angle);
  out[std::size_t(i) * dim + half + j] = sinf(angle);
}

}  // namespace

void sinusoidal_embedding_1d(const float* position, float* out, int n, int dim, cudaStream_t stream) {
  if (n <= 0 || dim <= 0 || dim % 2 != 0) {
    throw std::invalid_argument("sinusoidal_embedding_1d: n must be positive and dim must be even");
  }
  const std::size_t total = std::size_t(n) * (dim / 2);
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  sinusoidal_kernel<<<grid, k_block, 0, stream>>>(position, out, dim, total);
  CUDA_CHECK(cudaGetLastError());
}

// --- patch_embedding / unpatchify ---

namespace {

__global__ void patchify_kernel(const float* __restrict__ x, float* __restrict__ p, int c, int t, int hp, int wp,
                                std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int cols = c * 4;
  const int col = static_cast<int>(idx % cols);
  const int row = static_cast<int>(idx / cols);

  const int c_i = col / 4, q = (col / 2) % 2, r = col % 2;
  const int w_i = row % wp;
  const int h_i = (row / wp) % hp;
  const int t_i = static_cast<int>((row / (std::size_t(wp) * hp)) % t);
  const int b_i = static_cast<int>(row / (std::size_t(wp) * hp * t));

  const int H = hp * 2, W = wp * 2;
  const std::size_t src = ((std::size_t(b_i) * c + c_i) * t + t_i) * H * W + (2 * h_i + q) * W + (2 * w_i + r);
  p[idx] = x[src];
}

__global__ void unpatchify_kernel(const __nv_bfloat16* __restrict__ p, __nv_bfloat16* __restrict__ y, int c, int f,
                                  int hp, int wp, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int H = hp * 2, W = wp * 2;
  const int xo = static_cast<int>(idx % W);
  const int yo = static_cast<int>((idx / W) % H);
  const int f_i = static_cast<int>((idx / (std::size_t(W) * H)) % f);
  const int c_i = static_cast<int>((idx / (std::size_t(W) * H * f)) % c);
  const int b_i = static_cast<int>(idx / (std::size_t(W) * H * f * c));

  const int h_i = yo / 2, q = yo % 2;
  const int w_i = xo / 2, r = xo % 2;
  const int cols = c * 4;
  const std::size_t src =
      ((std::size_t(b_i) * f + f_i) * hp * wp + h_i * wp + w_i) * cols + q * (2 * c) + r * c + c_i;
  y[idx] = p[src];
}

}  // namespace

void patchify(const float* x, float* patches, int b, int c, int t, int h, int w, cudaStream_t stream) {
  if (b <= 0 || c <= 0 || t <= 0 || h <= 0 || w <= 0 || h % 2 != 0 || w % 2 != 0) {
    throw std::invalid_argument("patchify: b/c/t/h/w must be positive and h/w even");
  }
  const int hp = h / 2, wp = w / 2;
  const std::size_t total = std::size_t(b) * t * hp * wp * c * 4;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  patchify_kernel<<<grid, k_block, 0, stream>>>(x, patches, c, t, hp, wp, total);
  CUDA_CHECK(cudaGetLastError());
}

void patch_embed_gemm(const float* patches, const float* weight, const float* bias, float* y, int rows,
                      int in_features, int out_features, cudaStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0) {
    throw std::invalid_argument("patch_embed_gemm: rows/in_features/out_features must be positive");
  }
  tela::linear::dense_gemm({.w = weight,
                          .x = patches,
                          .y = y,
                          .bias = bias,
                          .m = rows,
                          .n = out_features,
                          .k = in_features,
                          .ab_type = CUDA_R_32F,
                          .cd_type = CUDA_R_32F,
                          .compute = CUBLAS_COMPUTE_32F,
                          .ldx = in_features,
                          .ldy = out_features,
                          .min_align = 4,
                          .ldw = in_features,
                          .trans_w = true,
                          .trans_x = false},
                         stream);
}

void unpatchify(const __nv_bfloat16* patches, __nv_bfloat16* y, int b, int c, int f, int h, int w,
                cudaStream_t stream) {
  if (b <= 0 || c <= 0 || f <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument("unpatchify: all dimensions must be positive");
  }
  const std::size_t total = std::size_t(b) * c * f * (h * 2) * (w * 2);
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  unpatchify_kernel<<<grid, k_block, 0, stream>>>(patches, y, c, f, h, w, total);
  CUDA_CHECK(cudaGetLastError());
}

// --- lq_proj_in ---

namespace {

__global__ void rms_norm_silu_kernel(float* __restrict__ x, const float* __restrict__ weight, int cols, float eps) {
  const std::size_t row = blockIdx.x;
  float* xr = x + row * cols;

  __shared__ float partial[k_block / 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) ss = fmaf(xr[c], xr[c], ss);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if (lane == 0) partial[warp] = ss;
  __syncthreads();

  float total = 0.f;
  for (int i = 0; i < blockDim.x / 32; ++i) total += partial[i];
  const float inv = rsqrtf(total / float(cols) + eps);

  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = xr[c] * inv * weight[c];
    xr[c] = v / (1.f + expf(-v));
  }
}

template <class T>
__global__ void transpose_to_tokens_kernel(const T* __restrict__ x, T* __restrict__ y, int c, int hw,
                                           std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c_i = static_cast<int>(idx % c);
  const int s = static_cast<int>((idx / c) % hw);
  const int n_i = static_cast<int>(idx / (std::size_t(c) * hw));
  y[idx] = x[(std::size_t(n_i) * c + c_i) * hw + s];
}

template <class T>
__global__ void conv3x3_s2_gather_kernel(const T* __restrict__ x, T* __restrict__ p, int c, int h, int w,
                                         int out_h, int out_w, std::size_t total) {  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int cols = c * 9;
  const int col = static_cast<int>(idx % cols);
  const int row = static_cast<int>(idx / cols);

  const int c_i = col / 9, q = (col / 3) % 3, r = col % 3;
  const int wo = row % out_w;
  const int ho = (row / out_w) % out_h;
  const int n_i = static_cast<int>(row / (std::size_t(out_w) * out_h));

  const int sy = 2 * ho + q - 1, sx = 2 * wo + r - 1;
  if (sy < 0 || sy >= h || sx < 0 || sx >= w) {
    p[idx] = 0.f;
    return;
  }
  // x 是 token-major [n, h*w, c]
  p[idx] = x[(std::size_t(n_i) * h * w + std::size_t(sy) * w + sx) * c + c_i];
}

}  // namespace

void transpose_to_tokens(const float* x, float* y, int n, int c, int hw, cudaStream_t stream) {
  if (n <= 0 || c <= 0 || hw <= 0) {
    throw std::invalid_argument("transpose_to_tokens: n/c/hw must be positive");
  }
  const std::size_t total = std::size_t(n) * c * hw;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  transpose_to_tokens_kernel<float><<<grid, k_block, 0, stream>>>(x, y, c, hw, total);
  CUDA_CHECK(cudaGetLastError());
}

void conv1x1_tokens(const float* x, const float* weight, const float* bias, float* y, float* workspace, int n,
                    int c, int o, int h, int w, cudaStream_t stream) {
  if (n <= 0 || c <= 0 || o <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument("conv1x1_tokens: all dimensions must be positive");
  }
  const int hw = h * w;
  transpose_to_tokens(x, workspace, n, c, hw, stream);
  patch_embed_gemm(workspace, weight, bias, y, n * hw, c, o, stream);
}

void rms_norm_silu(float* x, const float* weight, int rows, int cols, float eps, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) throw std::invalid_argument("rms_norm_silu: rows and cols must be positive");
  rms_norm_silu_kernel<<<rows, k_block, 0, stream>>>(x, weight, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ float modulate_block_sum(float v, float* shared) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  if (lane == 0) shared[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < (k_block / 32) ? shared[lane] : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) shared[0] = v;
  }
  __syncthreads();
  const float out = shared[0];
  __syncthreads();
  return out;
}

__global__ void modulate_bf16_eager_kernel(const __nv_bfloat16* __restrict__ x, float eps,
                                           const __nv_bfloat16* __restrict__ shift,
                                           const __nv_bfloat16* __restrict__ scale, int cols,
                                           __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  const __nv_bfloat16* xr = x + std::size_t(row) * cols;
  __nv_bfloat16* yr = out + std::size_t(row) * cols;
  __shared__ float shared[k_block / 32];
  float sum = 0.f;
  for (int c = threadIdx.x; c < cols; c += k_block) sum += __bfloat162float(xr[c]);
  const float mean = modulate_block_sum(sum, shared) / float(cols);
  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += k_block) {
    const float d = __bfloat162float(xr[c]) - mean;
    ss = fmaf(d, d, ss);
  }
  const float inv = rsqrtf(modulate_block_sum(ss, shared) / float(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += k_block) {
    const float norm_f = (__bfloat162float(xr[c]) - mean) * inv;
    const __nv_bfloat16 norm_bf = __float2bfloat16_rn(norm_f);  // F.layer_norm 输出 BF16
    const float one_plus =
        __bfloat162float(__float2bfloat16_rn(1.f + __bfloat162float(scale[c])));  // 1 + scale 在 BF16
    const float res = __bfloat162float(shift[c]) + __bfloat162float(norm_bf) * one_plus;
    yr[c] = __float2bfloat16_rn(res);
  }
}

}  // namespace

void modulate_bf16_eager(const __nv_bfloat16* x, float eps, const __nv_bfloat16* shift,
                         const __nv_bfloat16* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || !x || !shift || !scale || !out) {
    throw std::invalid_argument("modulate_bf16_eager: bad dimensions or pointer");
  }
  modulate_bf16_eager_kernel<<<rows, k_block, 0, stream>>>(x, eps, shift, scale, cols, out);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void lq_frame_to_nchw_bf16_kernel(const __nv_bfloat16* __restrict__ video,
                                             __nv_bfloat16* __restrict__ out, int batch_index, int frame,
                                             int frames, int in_h, int in_w, int out_h, int out_w,
                                             std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int x = static_cast<int>(idx % out_w);
  const int y = static_cast<int>((idx / out_w) % out_h);
  const int c = static_cast<int>(idx / (std::size_t(out_h) * out_w));
  const int sy = min(y, in_h - 1), sx = min(x, in_w - 1);
  out[idx] = video[(((std::size_t(batch_index) * 3 + c) * frames + frame) * in_h + sy) * in_w + sx];
}

void lq_frame_to_nchw_bf16(const __nv_bfloat16* video, __nv_bfloat16* out, int batch_index, int frame, int frames,
                           int in_h, int in_w, int out_h, int out_w, cudaStream_t stream) {
  if (!video || !out || batch_index < 0 || frame < 0 || frame >= frames || frames <= 0 || in_h <= 0 || in_w <= 0 ||
      out_h <= 0 || out_w <= 0) {
    throw std::invalid_argument("lq_frame_to_nchw_bf16: invalid arguments or pointer");
  }
  const std::size_t total = std::size_t(3) * out_h * out_w;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  lq_frame_to_nchw_bf16_kernel<<<grid, k_block, 0, stream>>>(video, out, batch_index, frame, frames, in_h, in_w,
                                                             out_h, out_w, total);
  CUDA_CHECK(cudaGetLastError());
}

int conv3x3_s2_gather(const float* x, float* patches, int n, int c, int h, int w, cudaStream_t stream) {
  if (n <= 0 || c <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument("conv3x3_s2_gather: all dimensions must be positive");
  }
  const int out_h = (h - 1) / 2 + 1, out_w = (w - 1) / 2 + 1;
  const std::size_t total = std::size_t(n) * out_h * out_w * c * 9;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  conv3x3_s2_gather_kernel<float><<<grid, k_block, 0, stream>>>(x, patches, c, h, w, out_h, out_w, total);
  CUDA_CHECK(cudaGetLastError());
  return out_h * out_w;
}

// --- Flash 编码器（BF16）---

namespace {

__global__ void rms_norm_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                     int cols, float eps) {
  const std::size_t row = blockIdx.x;
  __nv_bfloat16* xr = x + row * cols;

  __shared__ float partial[k_block / 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;

  float ss = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    ss = fmaf(v, v, ss);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if (lane == 0) partial[warp] = ss;
  __syncthreads();

  float total = 0.f;
  for (int k = 0; k < blockDim.x / 32; ++k) total += partial[k];
  const float inv = rsqrtf(total / float(cols) + eps);

  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    xr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * __bfloat162float(weight[c]));
  }
}

__global__ void silu_bf16_kernel(__nv_bfloat16* __restrict__ x, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float v = __bfloat162float(x[idx]);
  x[idx] = __float2bfloat16_rn(v / (1.f + expf(-v)));
}

}  // namespace

void transpose_to_tokens_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int hw, cudaStream_t stream) {
  if (n <= 0 || c <= 0 || hw <= 0) {
    throw std::invalid_argument("transpose_to_tokens_bf16: n/c/hw must be positive");
  }
  const std::size_t total = std::size_t(n) * c * hw;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  transpose_to_tokens_kernel<__nv_bfloat16><<<grid, k_block, 0, stream>>>(x, y, c, hw, total);
  CUDA_CHECK(cudaGetLastError());
}

void patch_embed_gemm_bf16(const __nv_bfloat16* patches, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                           __nv_bfloat16* y, int rows, int in_features, int out_features, cudaStream_t stream) {
  if (rows <= 0 || in_features <= 0 || out_features <= 0) {
    throw std::invalid_argument("patch_embed_gemm_bf16: rows/in_features/out_features must be positive");
  }
  tela::linear::dense_gemm({.w = weight,
                          .x = patches,
                          .y = y,
                          .bias = bias,
                          .m = rows,
                          .n = out_features,
                          .k = in_features,
                          .ab_type = CUDA_R_16BF,
                          .cd_type = CUDA_R_16BF,
                          .compute = CUBLAS_COMPUTE_32F,
                          .ldx = in_features,
                          .ldy = out_features,
                          .min_align = 16,
                          .ldw = in_features,
                          .trans_w = true,
                          .trans_x = false},
                         stream);
}

void conv1x1_tokens_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                         __nv_bfloat16* y, __nv_bfloat16* workspace, int n, int c, int o, int h, int w,
                         cudaStream_t stream) {
  if (n <= 0 || c <= 0 || o <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument("conv1x1_tokens_bf16: all dimensions must be positive");
  }
  const int hw = h * w;
  transpose_to_tokens_bf16(x, workspace, n, c, hw, stream);
  patch_embed_gemm_bf16(workspace, weight, bias, y, n * hw, c, o, stream);
}

int conv3x3_s2_gather_bf16(const __nv_bfloat16* x, __nv_bfloat16* patches, int n, int c, int h, int w,
                           cudaStream_t stream) {
  if (n <= 0 || c <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument("conv3x3_s2_gather_bf16: all dimensions must be positive");
  }
  const int out_h = (h - 1) / 2 + 1, out_w = (w - 1) / 2 + 1;
  const std::size_t total = std::size_t(n) * out_h * out_w * c * 9;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  conv3x3_s2_gather_kernel<__nv_bfloat16><<<grid, k_block, 0, stream>>>(x, patches, c, h, w, out_h, out_w, total);
  CUDA_CHECK(cudaGetLastError());
  return out_h * out_w;
}

void rms_norm_bf16(__nv_bfloat16* x, const __nv_bfloat16* weight, int rows, int cols, float eps,
                   cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) throw std::invalid_argument("rms_norm_bf16: rows and cols must be positive");
  rms_norm_bf16_kernel<<<rows, k_block, 0, stream>>>(x, weight, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void silu_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const int grid = static_cast<int>((count + k_block - 1) / k_block);
  silu_bf16_kernel<<<grid, k_block, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

// --- Flash 解码器的小算子 ---

namespace {

__global__ void add_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(y[idx]));
}

__global__ void add_row_bias_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
                                         int cols, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % std::size_t(cols));
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[c]));
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out,
                                   int hidden, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t row = idx / std::size_t(hidden);
  const std::size_t j = idx - row * std::size_t(hidden);
  const std::size_t base = row * std::size_t(hidden) * 2 + j;
  const float g = __bfloat162float(gate_up[base]);
  const float u = __bfloat162float(gate_up[base + std::size_t(hidden)]);
  out[idx] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
}

}  // namespace

void add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const int grid = static_cast<int>((count + k_block - 1) / k_block);
  add_bf16_kernel<<<grid, k_block, 0, stream>>>(x, y, count);
  CUDA_CHECK(cudaGetLastError());
}

void add_row_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) throw std::invalid_argument("add_row_bias_bf16: rows and cols must be positive");
  const std::size_t total = std::size_t(rows) * cols;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  add_row_bias_bf16_kernel<<<grid, k_block, 0, stream>>>(x, bias, cols, total);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int hidden, cudaStream_t stream) {
  if (rows <= 0 || hidden <= 0) throw std::invalid_argument("swiglu_bf16: rows and hidden must be positive");
  const std::size_t total = std::size_t(rows) * hidden;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  swiglu_bf16_kernel<<<grid, k_block, 0, stream>>>(gate_up, out, hidden, total);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void transpose_from_tokens_bf16_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
                                                  int c, int hw, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int s = static_cast<int>(idx % hw);
  const int c_i = static_cast<int>((idx / hw) % c);
  const int n_i = static_cast<int>(idx / (std::size_t(c) * hw));
  y[idx] = x[(std::size_t(n_i) * hw + s) * c + c_i];
}

__global__ void scale_bf16_kernel(__nv_bfloat16* __restrict__ x, float alpha, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) * alpha);
}

}  // namespace

void transpose_from_tokens_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int hw,
                                cudaStream_t stream) {
  if (n <= 0 || c <= 0 || hw <= 0) {
    throw std::invalid_argument("transpose_from_tokens_bf16: n/c/hw must be positive");
  }
  const std::size_t total = std::size_t(n) * c * hw;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  transpose_from_tokens_bf16_kernel<<<grid, k_block, 0, stream>>>(x, y, c, hw, total);
  CUDA_CHECK(cudaGetLastError());
}

void scale_bf16(__nv_bfloat16* x, std::size_t count, float alpha, cudaStream_t stream) {
  if (count == 0) return;
  const int grid = static_cast<int>((count + k_block - 1) / k_block);
  scale_bf16_kernel<<<grid, k_block, 0, stream>>>(x, alpha, count);
  CUDA_CHECK(cudaGetLastError());
}

// --- Flash 完整解码（T5.4）用的小算子 ---

namespace {

__global__ void slice_keyframe_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                           int c, int k_count, int k, int hw, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int t = static_cast<int>(idx % hw);
  const int cc = static_cast<int>((idx / hw) % c);
  const int bi = static_cast<int>(idx / (std::size_t(c) * hw));
  dst[idx] = src[((std::size_t(bi) * c + cc) * k_count + k) * hw + t];
}

__global__ void lr_prepare_bf16_kernel(const float* __restrict__ lq, __nv_bfloat16* __restrict__ lr, int lq_h, int lq_w,
                                       int pad_h, int pad_w, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int x = static_cast<int>(idx % pad_w);
  const int y = static_cast<int>((idx / pad_w) % pad_h);
  const int c = static_cast<int>((idx / (std::size_t(pad_w) * pad_h)) % 3);
  const int sy = min(y, lq_h - 1), sx = min(x, lq_w - 1);
  const float v = lq[(std::size_t(sy) * lq_w + sx) * 3 + c];
  // 与 torch 的 `* 2.0 - 1.0` 同序（不融合成 fma）
  const float scaled = __fmul_rn(v, 2.0f);
  lr[idx] = __float2bfloat16_rn(__fadd_rn(scaled, -1.0f));
}

__global__ void write_frame_f32_kernel(const __nv_bfloat16* __restrict__ dec, float* __restrict__ out, int dec_h,
                                       int dec_w, int out_h, int out_w, std::size_t frame_offset,
                                       std::size_t channel_stride, std::size_t batch_stride, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int x = static_cast<int>(idx % out_w);
  const int y = static_cast<int>((idx / out_w) % out_h);
  const int c = static_cast<int>((idx / (std::size_t(out_w) * out_h)) % 3);
  const int bi = static_cast<int>(idx / (std::size_t(out_w) * out_h * 3));
  const float v = __bfloat162float(dec[((std::size_t(bi) * 3 + c) * dec_h + y) * dec_w + x]);
  // torch: bf16.add_(1.0).div_(2.0).clamp_(0,1).to(f32)（bf16 一步步舍入）
  const float v1 = __bfloat162float(__float2bfloat16_rn(__fadd_rn(v, 1.0f)));
  const float v2 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(v1, 0.5f)));
  out[frame_offset + std::size_t(bi) * batch_stride + std::size_t(c) * channel_stride +
      std::size_t(y) * out_w + x] = fminf(fmaxf(v2, 0.f), 1.f);
}

// --- DiT K/V cache（T6.2）---

__global__ void kv_cache_dequantize_kernel(const std::int8_t* __restrict__ cached,
                                           const __nv_bfloat16* __restrict__ scales,
                                           __nv_bfloat16* __restrict__ out, int head_dim, std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const float s = __bfloat162float(scales[idx / std::size_t(head_dim)]);
  out[idx] = __float2bfloat16_rn(static_cast<float>(cached[idx]) * s);
}

// 一行一个 warp：warp 内求 amax，再按 torch 口径 scale/量化（FP32 运算，BF16 舍入）。
__global__ void kv_cache_quantize_kernel(const __nv_bfloat16* __restrict__ src, std::int8_t* __restrict__ dst,
                                         __nv_bfloat16* __restrict__ scales, int head_dim, std::size_t rows) {
  const std::size_t warp = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const unsigned lane = threadIdx.x & 31u;
  if (warp >= rows) return;
  const __nv_bfloat16* row = src + warp * std::size_t(head_dim);
  float amax = 0.0f;
  for (int i = static_cast<int>(lane); i < head_dim; i += 32) {
    amax = fmaxf(amax, fabsf(__bfloat162float(row[i])));
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
  }
  float scale_f = 0.0f;
  if (lane == 0) {
    // torch: (rows.abs().amax(-1, keepdim=True) / 127.0).clamp_(min=tiny)（BF16）
    const float s = __bfloat162float(__float2bfloat16_rn(amax / 127.0f));
    const __nv_bfloat16 scale_bf = s < 1.1754943508222875e-38f ? __ushort_as_bfloat16(0x0080u)
                                                                  : __float2bfloat16_rn(s);
    scales[warp] = scale_bf;
    scale_f = __bfloat162float(scale_bf);
  }
  scale_f = __shfl_sync(0xffffffffu, scale_f, 0);
  std::int8_t* drow = dst + warp * std::size_t(head_dim);
  for (int i = static_cast<int>(lane); i < head_dim; i += 32) {
    // torch: (rows.float() / scale.float()).round_().clamp_(-127, 127) → int8
    float q = __bfloat162float(row[i]) / scale_f;
    q = rintf(q);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    drow[i] = static_cast<std::int8_t>(static_cast<int>(q));
  }
}

}  // namespace

void slice_keyframe_bf16(const __nv_bfloat16* latent, __nv_bfloat16* dst, int b, int c, int k_count, int k, int hw,
                         cudaStream_t stream) {
  if (b <= 0 || c <= 0 || k_count <= 0 || hw <= 0 || k < 0 || k >= k_count) {
    throw std::invalid_argument("slice_keyframe_bf16: bad dimensions or k out of range");
  }
  const std::size_t total = std::size_t(b) * c * hw;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  slice_keyframe_bf16_kernel<<<grid, k_block, 0, stream>>>(latent, dst, c, k_count, k, hw, total);
  CUDA_CHECK(cudaGetLastError());
}

void lr_prepare_bf16(const float* lq_frame, __nv_bfloat16* lr, int b, int lq_h, int lq_w, int pad_h, int pad_w,
                     cudaStream_t stream) {
  if (b <= 0 || lq_h <= 0 || lq_w <= 0 || pad_h < lq_h || pad_w < lq_w) {
    throw std::invalid_argument("lr_prepare_bf16: bad dimensions");
  }
  const std::size_t total = std::size_t(b) * 3 * pad_h * pad_w;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  lr_prepare_bf16_kernel<<<grid, k_block, 0, stream>>>(lq_frame, lr, lq_h, lq_w, pad_h, pad_w, total);
  CUDA_CHECK(cudaGetLastError());
}

void write_frame_f32(const __nv_bfloat16* decoded, float* out, int b, int dec_h, int dec_w, int out_h, int out_w,
                     std::size_t out_frame_offset, std::size_t out_channel_stride, std::size_t out_batch_stride,
                     cudaStream_t stream) {
  if (b <= 0 || dec_h < out_h || dec_w < out_w || out_h <= 0 || out_w <= 0) {
    throw std::invalid_argument("write_frame_f32: bad dimensions (need dec_h >= out_h, dec_w >= out_w)");
  }
  const std::size_t total = std::size_t(b) * 3 * out_h * out_w;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  write_frame_f32_kernel<<<grid, k_block, 0, stream>>>(decoded, out, dec_h, dec_w, out_h, out_w, out_frame_offset,
                                                        out_channel_stride, out_batch_stride, total);
  CUDA_CHECK(cudaGetLastError());
}

void kv_cache_dequantize(const std::int8_t* cached, const __nv_bfloat16* scales, __nv_bfloat16* out,
                         std::size_t rows, int head_dim, cudaStream_t stream) {
  if (head_dim <= 0 || (rows > 0 && (!cached || !scales || !out))) {
    throw std::invalid_argument("kv_cache_dequantize: bad dimensions or null pointer");
  }
  const std::size_t total = rows * std::size_t(head_dim);
  if (total == 0) return;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  kv_cache_dequantize_kernel<<<grid, k_block, 0, stream>>>(cached, scales, out, head_dim, total);
  CUDA_CHECK(cudaGetLastError());
}

void kv_cache_quantize(const __nv_bfloat16* src, std::int8_t* cached, __nv_bfloat16* scales, std::size_t rows,
                       int head_dim, cudaStream_t stream) {
  if (head_dim <= 0 || (rows > 0 && (!src || !cached || !scales))) {
    throw std::invalid_argument("kv_cache_quantize: bad dimensions or null pointer");
  }
  if (rows == 0) return;
  constexpr int k_rows_per_block = 4;  // 4 warp / block，一行一个 warp
  const int grid = static_cast<int>((rows + k_rows_per_block - 1) / k_rows_per_block);
  kv_cache_quantize_kernel<<<grid, 32 * k_rows_per_block, 0, stream>>>(src, cached, scales, head_dim, rows);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void euler_one_step_f32_kernel(const float* x, const __nv_bfloat16* __restrict__ v, float* out,
                                          std::size_t total) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  // comfy CONST.calculate_denoised(sigma=1): x - v.float()*1；sigma=1, sigma_next=0 时
  // sample_euler 的 d/dt 往返化简为同一结果（实测与 sample_euler 位同）。
  out[idx] = __fsub_rn(x[idx], __bfloat162float(v[idx]));
}

void euler_one_step_f32(float* out, const float* x, const __nv_bfloat16* v, std::size_t count,
                        cudaStream_t stream) {
  if (count > 0 && (!out || !x || !v)) throw std::invalid_argument("euler_one_step_f32: null pointer");
  if (count == 0) return;
  const int grid = static_cast<int>((count + k_block - 1) / k_block);
  euler_one_step_f32_kernel<<<grid, k_block, 0, stream>>>(x, v, out, count);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void nchw_f32_to_rgb24_u8_kernel(const float* __restrict__ in, std::uint8_t* __restrict__ out, int frames,
                                            int h, int w, std::size_t total_pixels) {
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total_pixels) return;
  const int x = static_cast<int>(pix % std::size_t(w));
  const std::size_t row = pix / std::size_t(w);
  const int y = static_cast<int>(row % std::size_t(h));
  const std::size_t plane = row / std::size_t(h);
  const int frame = static_cast<int>(plane % std::size_t(frames));
  const int bi = static_cast<int>(plane / std::size_t(frames));
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t frame_stride = std::size_t(frames) * hw;
  const float* base = in + std::size_t(bi) * 3 * frame_stride + std::size_t(frame) * hw + std::size_t(y) * w + x;
  for (int c = 0; c < 3; ++c) {
    // torch: frame[..., :3] * 255 → clamp(0,255) → .to(torch.uint8)（非负，向零截断）
    const float scaled = __fmul_rn(base[std::size_t(c) * frame_stride], 255.0f);
    const float clamped = fminf(fmaxf(scaled, 0.0f), 255.0f);
    out[pix * 3 + c] = static_cast<std::uint8_t>(clamped);
  }
}

void nchw_f32_to_rgb24_u8(const float* in, std::uint8_t* out, int b, int frames, int h, int w,
                          cudaStream_t stream) {
  if (b <= 0 || frames <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument("nchw_f32_to_rgb24_u8: bad dimensions");
  }
  if (!in || !out) throw std::invalid_argument("nchw_f32_to_rgb24_u8: null pointer");
  const std::size_t total = std::size_t(b) * frames * h * w;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  nchw_f32_to_rgb24_u8_kernel<<<grid, k_block, 0, stream>>>(in, out, frames, h, w, total);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void decoded_bf16_to_rgb24_u8_kernel(const __nv_bfloat16* __restrict__ dec, std::uint8_t* __restrict__ out,
                                                int dec_h, int dec_w, int out_h, int out_w, std::size_t total_pixels) {
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total_pixels) return;
  const int x = static_cast<int>(pix % std::size_t(out_w));
  const std::size_t row = pix / std::size_t(out_w);
  const int y = static_cast<int>(row % std::size_t(out_h));
  const int bi = static_cast<int>(row / std::size_t(out_h));
  for (int c = 0; c < 3; ++c) {
    const float v = __bfloat162float(dec[((std::size_t(bi) * 3 + c) * dec_h + y) * dec_w + x]);
    const float v1 = __bfloat162float(__float2bfloat16_rn(__fadd_rn(v, 1.0f)));
    const float v2 = __bfloat162float(__float2bfloat16_rn(__fmul_rn(v1, 0.5f)));
    const float c1 = fminf(fmaxf(v2, 0.f), 1.f);
    const float scaled = __fmul_rn(c1, 255.0f);
    const float clamped = fminf(fmaxf(scaled, 0.0f), 255.0f);
    out[pix * 3 + c] = static_cast<std::uint8_t>(clamped);
  }
}

}  // namespace

void decoded_bf16_to_rgb24_u8(const __nv_bfloat16* decoded, std::uint8_t* out, int b, int dec_h, int dec_w,
                              int out_h, int out_w, cudaStream_t stream) {
  if (b <= 0 || dec_h < out_h || dec_w < out_w || out_h <= 0 || out_w <= 0) {
    throw std::invalid_argument("decoded_bf16_to_rgb24_u8: bad dimensions (need dec_h >= out_h, dec_w >= out_w)");
  }
  if (!decoded || !out) throw std::invalid_argument("decoded_bf16_to_rgb24_u8: null pointer");
  const std::size_t total = std::size_t(b) * out_h * out_w;
  const int grid = static_cast<int>((total + k_block - 1) / k_block);
  decoded_bf16_to_rgb24_u8_kernel<<<grid, k_block, 0, stream>>>(decoded, out, dec_h, dec_w, out_h, out_w, total);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace relay::ops
