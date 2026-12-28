#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace relay::window_attn {

// 逐平面窗口规格的最大个数（`window_hw` 的容量）。
// 逐平面窗口只有 Flash 视频路径用，Tk 最大 4；DiT 一路是「所有平面共用同一窗口」。
constexpr int k_max_window_planes = 32;

// 与 comfy_kitchen.window_attention 一一对应的几何参数。
//
// 张量布局（紧致连续，无 padding）：
//   q    [batch, tq, h, w, num_heads, head_dim]      BF16
//   k,v  [batch, tk, h, w, kv_heads, head_dim]       BF16
//   out  [batch, tq, h, w, num_heads, head_dim]      BF16
//
// 语义（comfy_kitchen/__init__.py:343-380）：
//   - tq 个 query 平面是 tk 个 key 平面的最后 tq 个：query 平面 t 对应 key 平面 last = t + tk - tq；
//   - query 平面 t 关注 key 平面 [max(0, last - temporal_window + 1), last]；
//     temporal_window <= 0 表示关注全部平面（None 语义）；
//   - 在 key 平面 p 内，位置 (y, x) 的 query 关注以自己为中心的 window_hw[p] = (wh, ww) 窗口：
//       low = pos - window / 2（整除）
//       clamp=true  ：窗口整体内移 low = clamp(low, 0, size - min(window, size))（NATTEN 风格）
//       clamp=false ：窗口被边界截断 [max(low, 0), min(low + window, size))；
//   - GQA：第 h 个 query 头用第 h / (num_heads / kv_heads) 个 kv 头（与 torch SDPA enable_gqa 分组一致）；
//   - scale <= 0 时取 head_dim^-0.5。
//
// window_hw 有两种用法：
//   window_count == 1  : 所有 key 平面共用 window_hw[0]；
//   window_count == tk : 逐 key 平面（window_hw[0..tk-1]）。
// clamp=true 时窗口先夹到 (min(wh, h), min(ww, w))（与参考实现一致）。
struct WindowAttnParams {
  int batch = 1;
  int tq = 1;
  int tk = 1;
  int h = 0;
  int w = 0;
  int num_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int temporal_window = 1;
  bool clamp = true;
  float scale = 0.f;
  int window_count = 1;
  int window_hw[k_max_window_planes][2] = {};
};

// 直接法（T4.1）：每个 (b, t, y, x, head) query 一个 warp，逐 key 流式 online softmax，
// 全程 FP32 累加、输出舍入回 BF16。用于对拍基准；T4.3 的 tile 版必须与它对拍一致。
//
// 只支持 head_dim == 64（Flash）或 128（DiT）；其余抛 std::invalid_argument。
// 参数非法（维度非正、num_heads 不整除 kv_heads、tq > tk、window_count 非 1/tk 等）抛
// std::invalid_argument。输入输出不得重叠。
void window_attention_naive(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            __nv_bfloat16* out, const WindowAttnParams& params, cudaStream_t stream);

// tile 化版本（T4.3）：语义与 naive 完全一致（同一份参数、同样的掩码/online softmax 口径），
// 用 tensor core 分块计算。block = 8×8 查询 tile（BM=64，4 warp），key tile BN=16，
// 共享内存用 XOR swizzle 布局，ldmatrix 取 fragment，mma.m16n8k16（BF16→FP32）做 QK^T 与 PV。
// 约束：head_dim ∈ {64, 128}；参数非法抛 std::invalid_argument（同 naive）。
void window_attention_tiled(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                            __nv_bfloat16* out, const WindowAttnParams& params, cudaStream_t stream);

}  // namespace relay::window_attn
