#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace relay::ops {

// NCHW 布局的纯数据重排，与 F.pixel_unshuffle / F.pixel_shuffle 逐元素一致。
//
// pixel_unshuffle：x[n, c, h, w] -> y[n, c*r*r, h/r, w/r]
//     y[n, c*r*r + i*r + j, y, x] = x[n, c, y*r + i, x*r + j]
//
// pixel_shuffle：x[n, c*r*r, h, w] -> y[n, c, h*r, w*r]
//     y[n, c, y*r + i, x*r + j] = x[n, c*r*r + i*r + j, y, x]
//
// 两者互逆。要求 h % r == 0 且 w % r == 0，否则抛 std::invalid_argument。
// x 与 y 不得重叠。

void pixel_unshuffle(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int h, int w, int r,
                     cudaStream_t stream);
void pixel_unshuffle(const float* x, float* y, int n, int c, int h, int w, int r, cudaStream_t stream);

void pixel_shuffle(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int h, int w, int r,
                   cudaStream_t stream);

// bicubic 上采样（align_corners=False），与 F.interpolate(mode="bicubic") 语义一致。
//
//   系数  A = -0.75，核 [c2(t+1), c1(t), c1(1-t), c2(2-t)]
//         c1(t) = ((A+2)t - (A+3)) t² + 1      c2(t) = ((At - 5A)t + 8A)t - 4A
//   坐标  src = (dst + 0.5) * (in / out) - 0.5，in 索引取 floor，t = src - in
//   邻域  4×4（in-1 .. in+2），越界索引 clamp 到 [0, size-1]（replicate）
//   精度  系数与累加用 FP32，输入输出 BF16
//
// x[n, c, h, w] -> y[n, c, out_h, out_w]。x 与 y 不得重叠。
void bicubic_upsample(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int h, int w, int out_h, int out_w,
                      cudaStream_t stream);

// --- 3D RoPE ---
//
// 布局是 **interleaved**（相邻配对）：元素 2i 与 2i+1 组成一对。
// 注意这与 tela `flash::Args.rope` 的 half-rotated 布局（d 与 d + head_dim/2 配对）
// 不同，窗口注意力内核必须按这里的语义自己实现，不能直接复用 flash 的 rope 融合。

// 生成 RoPE 频率表，与 comfy 的 EmbedND(dim, theta, axes_dim) + rope 逐元素一致。
//
//   ids    [s, 3] FP32，(t, h, w) 坐标
//   freqs  [s, head_dim/2, 2, 2] FP32，即 EmbedND 输出去掉外层 size-1 维
//
//   对每个 axis i 与对内下标 j（0 <= j < axes_dim[i]/2）：
//     scale = linspace(0, (dim-2)/dim, steps=dim/2)[j] = j * ((dim-2)/dim) / (dim/2 - 1)
//     omega = 1 / theta^scale
//     angle = ids[s, i] * omega
//     freqs[s, j, :, :] = [[cos, -sin], [sin, cos]]
//
// 频率按 comfy 的口径在 **FP64** 下计算（torch 用 float64 的 linspace 与 theta**scale），
// 再转 FP32。axes_dim 三项之和必须等于 head_dim。
void rope_freqs(const float* ids, float* freqs, int s, int head_dim, std::array<int, 3> axes_dim, float theta,
                cudaStream_t stream);

// 应用 RoPE（interleaved），与 comfy 的 apply_rope1 一致。
//
//   x      [b, s, n, d] BF16，**原地**旋转
//   freqs  [s, d/2, 2, 2] FP32
//
//   x_out[2i]   = cos * x[2i] + (-sin) * x[2i+1]
//   x_out[2i+1] = sin * x[2i] +  cos * x[2i+1]
//
// 运算顺序与 comfy 的 `freqs[...,0] * x_[...,0]` + `addcmul_(freqs[...,1], x_[...,1])`
// 保持一致：全程 FP32，最后舍入回 BF16。
void apply_rope1(__nv_bfloat16* x, const float* freqs, int b, int s, int n, int d, cudaStream_t stream);

// sinusoidal 时间嵌入，与 comfy 的 `sinusoidal_embedding_1d(dim, position)` 一致。
//
//   half = dim / 2
//   freq[j] = 10000 ^ (-j / half)                j = 0 .. half-1   （float32）
//   out[i, j]        = cos(position[i] * freq[j])
//   out[i, half + j] = sin(position[i] * freq[j])
//
// position: [n] FP32；out: [n, dim] FP32。dim 必须为偶数。
// DiT 的 freq_dim = 256，timestep = 1000（sigma 1.0 × multiplier 1000）。
void sinusoidal_embedding_1d(const float* position, float* out, int n, int dim, cudaStream_t stream);

// --- patch_embedding / unpatchify ---
//
// patch_embedding 是 `Conv3d(48→3072, kernel=(1,2,2), stride=(1,2,2))`：核与步长相同 ⇒ 无重叠，
// 等价于「gather 成 patch 序列 + 一次 GEMM」。
//
// comfy 走 FP32（`model_vsr.py:144` 的 `.float()`，权重从 BF16 cast 到 FP32）；tela 的
// `kernels/conv` 只支持 FP16，所以这里用 FP32 gather + cuBLASLt GEMM，不走 conv。

// patchify：x[b, c, t, h, w] → patches[b*t*(h/2)*(w/2), c*4]
//
//   patches[row, c*4 + q*2 + r] = x[b, c, t, 2h' + q, 2w' + r]
//
// 展平顺序与 Conv3d weight `[out, in, 1, 2, 2]` 的 in 维一致。h、w 必须为偶数。
void patchify(const float* x, float* patches, int b, int c, int t, int h, int w, cudaStream_t stream);

// y[row, :] = patches[row, :] @ weight[out_features, in_features]^T + bias[out_features]，全程 FP32。
void patch_embed_gemm(const float* patches, const float* weight, const float* bias, float* y, int rows,
                      int in_features, int out_features, cudaStream_t stream);

// unpatchify（`model.py:727-750`）：patches[b, L, c*4] → y[b, c, f, h*2, w*2]
//
//   y[b, c, f, 2h' + q, 2w' + r] = patches[b, f, h', w', q*(2c) + r*c + c]
//
// 注意展平顺序与 patchify **不同**：这里是 out 通道在最低位（`einsum('bfhwpqrc->bcfphqwr')`），
// 所以不能复用 pixel_shuffle。h、w 是 patch 网格尺寸。
void unpatchify(const __nv_bfloat16* patches, __nv_bfloat16* y, int b, int c, int f, int h, int w,
                cudaStream_t stream);

// --- lq_proj_in（`model_vsr.py:41-59`）---
//
// comfy 整条链路是 FP32：`lq_pixels` 是 IMAGE 类型 float32，权重从 BF16 cast 到 FP32。
//
//   x[b*f, 3, H, W] --pixel_unshuffle(8)--> [b*f, 192, H/8, W/8]
//     --conv1(1×1)--> [b*f, 768, H/8, W/8]
//     --RMSNorm(768) over channel + SiLU-->
//     --conv2(3×3, s2, p1)--> [b*f, 3072, H'/2, W'/2]
//     --flatten + transpose--> [b*f, hw, 3072]
//     --RMSNorm(3072) + SiLU-->
//     --linear--> [b, f*hw, 3072]
//
// conv1 是 1×1 ⇒ 逐像素线性，用 strided batched GEMM（n 个 batch，每 batch [c,hw] @ [o,c]^T）；
// conv2 是 3×3 stride 2 padding 1 ⇒ 有重叠，先 gather 成 patch 序列再走 `patch_embed_gemm`。

// conv1×1：x[n, c, h, w] → y[n*h*w, o]（**token-major** 输出），全程 FP32。
//
// 内部先 `transpose_to_tokens` 再走普通 GEMM。不用 strided batched GEMM——
// cuBLASLt 对「batched + bias epilogue」的 FP32 配置直接报
// "cuBLASLt has no algorithm for 16 x 768 x 192"。
//
// workspace 需容纳 n*h*w*c 个 float。
void conv1x1_tokens(const float* x, const float* weight, const float* bias, float* y, float* workspace, int n,
                    int c, int o, int h, int w, cudaStream_t stream);

// x[n, c, hw] → y[n*hw, c]（channel-major → token-major）
void transpose_to_tokens(const float* x, float* y, int n, int c, int hw, cudaStream_t stream);

// RMSNorm over 最后一维 + SiLU，原地，FP32。
//
//   v = x * rsqrt(mean(x²) + eps) * weight
//   x = v * sigmoid(v)
//
// 对应 comfy 的 `F.rms_norm` + `F.silu`。x 的布局是 [rows, cols]，norm 沿 cols。
void rms_norm_silu(float* x, const float* weight, int rows, int cols, float eps, cudaStream_t stream);

// lq_pixels 切片成单帧 NCHW（BF16，整网 T6.4）：
//   video [b, 3, frames, in_h, in_w] → out [3, out_h, out_w]
//   等价于 comfy `_forward` 的 `video[..., :out_h, :out_w]` 裁剪 + F.pad(replicate)：
//   out[c, y, x] = video[batch, c, frame, min(y, in_h-1), min(x, in_w-1)]。
void lq_frame_to_nchw_bf16(const __nv_bfloat16* video, __nv_bfloat16* out, int batch_index, int frame,
                           int frames, int in_h, int in_w, int out_h, int out_w, cudaStream_t stream);

// conv2 的 gather：x[n*h*w, c]（token-major）→ patches[n*out_h*out_w, c*9]，3×3 stride 2 padding 1。
//
//   patches[row, c*9 + q*3 + r] = x[n, (2h' + q - 1) * w + (2w' + r - 1), c]    越界补 0
//
// out_h = (h - 1) / 2 + 1，out_w = (w - 1) / 2 + 1。返回 out_h * out_w。
int conv3x3_s2_gather(const float* x, float* patches, int n, int c, int h, int w, cudaStream_t stream);

// --- Flash 编码器（`model_vsr.py:254-275`），BF16 路径 ---
//
// lr_encoder：Conv(3→64, 3×3 s2 p1) + SiLU → Conv(64→128, 3×3 s2 p1) + SiLU
//             → Conv(128→128, 3×3 s2 p1) + SiLU → Conv(128→512, 1×1) → RMSNorm(512)
// condition_encoder：Conv(48→512, 1×1) → RMSNorm(512)
//
// 两者最后都做 `flatten(2).transpose(1, 2)` 输出 token-major [n, hw, 512]。
// **Flash 的 RMSNorm eps 是 1e-5**（`model_vsr.py:289`），不是 lq_proj_in 的 1e-6。
//
// 权重是 F32（T2.3 转成 BF16），这里全部按 BF16 计算：GEMM 用 cuBLASLt CUDA_R_16BF + FP32 累加。

void transpose_to_tokens_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int hw, cudaStream_t stream);

void conv1x1_tokens_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                         __nv_bfloat16* y, __nv_bfloat16* workspace, int n, int c, int o, int h, int w,
                         cudaStream_t stream);

int conv3x3_s2_gather_bf16(const __nv_bfloat16* x, __nv_bfloat16* patches, int n, int c, int h, int w,
                           cudaStream_t stream);

void patch_embed_gemm_bf16(const __nv_bfloat16* patches, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                           __nv_bfloat16* y, int rows, int in_features, int out_features, cudaStream_t stream);

// RMSNorm over 最后一维，原地，BF16。x 的布局是 [rows, cols]。
void rms_norm_bf16(__nv_bfloat16* x, const __nv_bfloat16* weight, int rows, int cols, float eps,
                   cudaStream_t stream);

// SiLU 原地，BF16。
void silu_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);

// --- Flash 解码器用的小算子（BF16）---

// x += y（逐元素，FP32 相加后舍入回 BF16）；x 与 y 均为 count 个元素。
void add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, std::size_t count, cudaStream_t stream);

// x[rows, cols] 的每一行加上 bias[cols]（condition_type_embedding 的广播加）。
void add_row_bias_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream);

// SwiGLU：gate_up [rows, 2*hidden] → out [rows, hidden]
//   out[r, j] = silu(gate_up[r, j]) * gate_up[r, hidden + j]
// 与 comfy 的 `_swiglu_eager` 一致（gate 在前半、up 在后半；FP32 计算后舍入）。
void swiglu_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int hidden, cudaStream_t stream);

// x[n*hw, c]（token-major）→ y[n, c, hw]（channel-major，即 NCHW 的 flatten(2) 布局）。
// 与 transpose_to_tokens_bf16 互逆（T5.3：residual_projection 输出转回 [b, 768, h, w] 用）。
void transpose_from_tokens_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, int n, int c, int hw,
                                cudaStream_t stream);

// x *= alpha（逐元素，FP32 乘后舍入回 BF16）。T5.3 的 detail 缩放。
void scale_bf16(__nv_bfloat16* x, std::size_t count, float alpha, cudaStream_t stream);

// --- Flash 完整解码（T5.4）用的小算子 ---

// latent [b, c, k_count, hw]（即 [b, c, K, h, w] 的扁平）的第 k 个 keyframe → dst [b, c, hw]（紧致 NCHW）。
void slice_keyframe_bf16(const __nv_bfloat16* latent, __nv_bfloat16* dst, int b, int c, int k_count, int k,
                         int hw, cudaStream_t stream);

// lq_frame [lq_h, lq_w, 3] FP32（[0,1]）→ lr [b, 3, pad_h, pad_w] BF16：
//   lr[b_i, c, y, x] = bf16(lq[min(y,lq_h-1), min(x,lq_w-1), c] * 2 - 1)   （replicate pad，同一帧复制到每个 batch）
void lr_prepare_bf16(const float* lq_frame, __nv_bfloat16* lr, int b, int lq_h, int lq_w, int pad_h, int pad_w,
                     cudaStream_t stream);

// decoded [b, 3, dec_h, dec_w] BF16 → out 的一帧（out 布局 [b, 3, frames, out_h, out_w]）：
//   (bi, c, y, x) 写到 out[out_frame_offset + bi*out_batch_stride + c*out_channel_stride + y*out_w + x]；
//   decoded 左上裁剪到 (out_h, out_w)，再复刻 decode() 的 bf16(v+1) → bf16(/2) → clamp[0,1] → FP32。
void write_frame_f32(const __nv_bfloat16* decoded, float* out, int b, int dec_h, int dec_w, int out_h, int out_w,
                     std::size_t out_frame_offset, std::size_t out_channel_stride, std::size_t out_batch_stride,
                     cudaStream_t stream);

// --- DiT K/V cache（T6.2，`model_vsr.py:79-90`）---

// comfy `modulate` 在 x.numel() < 16M 时的 eager BF16 口径（`model.py:190-191`）：
//   norm_bf = bf16(LayerNorm(x, no affine, eps))
//   out     = bf16(float(shift) + float(norm_bf) * float(bf16(1 + float(scale))))
// shift/scale 是 BF16 数组 [cols]（广播到所有行）。
void modulate_bf16_eager(const __nv_bfloat16* x, float eps, const __nv_bfloat16* shift,
                         const __nv_bfloat16* scale, int rows, int cols, __nv_bfloat16* out, cudaStream_t stream);

// 反量化：cached [rows, head_dim] int8 + scales [rows] bf16 → out [rows, head_dim] bf16。
// 与 torch 的 `cached.to(bf16) * scales` 同口径（FP32 相乘后舍入回 BF16）。
void kv_cache_dequantize(const std::int8_t* cached, const __nv_bfloat16* scales, __nv_bfloat16* out,
                         std::size_t rows, int head_dim, cudaStream_t stream);

// 量化：src [rows, head_dim] bf16 → cached [rows, head_dim] int8 + scales [rows] bf16。
// 每行：scale = bf16(absmax(x) / 127) clamp(min=bf16 tiny)；
//       cached = round_half_even(x.float() / scale.float()) clamp [-127, 127]（torch 语义）。
void kv_cache_quantize(const __nv_bfloat16* src, std::int8_t* cached, __nv_bfloat16* scales, std::size_t rows,
                       int head_dim, cudaStream_t stream);

// --- 1 步 flow euler（T7.1）---
// ComfyUI sigma=[1,0]：x/out 为 FP32 latent，v 为 DiT 的 BF16 输出；out = x - float(v)（FP32，逐元素）。
// 允许 out == x（原地更新）。
void euler_one_step_f32(float* out, const float* x, const __nv_bfloat16* v, std::size_t count,
                        cudaStream_t stream);

// --- 视频写出（T7.2）---
// Flash decode 的 FP32 输出 [b, 3, frames, h, w]（[0,1]）→ RGB24 帧缓冲 [b, frames, h, w, 3]。
// 逐像素复刻 ComfyUI SaveVideo 的 uint8 转换：clamp(v * 255, 0, 255).to(torch.uint8)（向零截断）。
void nchw_f32_to_rgb24_u8(const float* in, std::uint8_t* out, int b, int frames, int h, int w,
                          cudaStream_t stream);

// --- 流式写出（T8.2）---
// finish_frame 输出 [b, 3, dec_h, dec_w] BF16（已 crop 前的完整 decoded 帧）→ RGB24 [b, out_h, out_w, 3]（左上裁剪）。
// 与 write_frame_f32 + nchw_f32_to_rgb24_u8 的组合逐位一致：
//   bf16(v+1) → bf16(/2) → clamp[0,1] → *255 → clamp[0,255] → uint8（向零截断）。
void decoded_bf16_to_rgb24_u8(const __nv_bfloat16* decoded, std::uint8_t* out, int b, int dec_h, int dec_w,
                              int out_h, int out_w, cudaStream_t stream);

}  // namespace relay::ops
