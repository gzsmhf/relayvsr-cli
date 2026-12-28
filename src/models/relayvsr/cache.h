#pragma once

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace relay {

// Wan DiT 跨 chunk 的每层 K/V cache（`model_vsr.py:79-90`，T6.2）。
//
// 布局与 PyTorch 完全一致（batch 展开后）：
//   cached [2, batch, capacity, height, width, num_heads, head_dim] int8
//   scales [2, batch, capacity, height, width, num_heads, 1]       BF16
// 第 0 维 0=K、1=V；每个 (token, head) 的 head_dim 个元素共用该行的一个 BF16 scale。
//   存储：scale = bf16(absmax(row) / 127) clamp(min=bf16 tiny)
//         q     = round_half_even(x.float() / scale.float()) clamp [-127, 127] → int8
//   读取：int8.to(bf16) * scale → BF16（FP32 相乘后一次舍入）
//
// 语义照抄上游 `RelayVSRSelfAttention.forward`：
//   past = min(start, capacity)
//   读：cached[:, :, :past].bf16 * scales[:, :, :past]，与当前 chunk 的 K/V 沿帧维拼接；
//   写（store）：new = min(chunk_frames, capacity)
//                old = min(past, capacity - new)
//                old > 0 时把 cached[:, :, past-old:past] 搬到 [:old]（scales 同步）；
//                再把本 chunk 最后 new 帧量化写入 [old, old + new)。
// 与上游一致，未写入的槽位保持未定义；只有 [:valid] 会被读取。
class DitKvCache {
 public:
  DitKvCache(int batch, int height, int width, int num_heads, int head_dim, int capacity);
  ~DitKvCache();
  DitKvCache(const DitKvCache&) = delete;
  DitKvCache& operator=(const DitKvCache&) = delete;

  int batch() const noexcept { return batch_; }
  int height() const noexcept { return height_; }
  int width() const noexcept { return width_; }
  int num_heads() const noexcept { return num_heads_; }
  int head_dim() const noexcept { return head_dim_; }
  int capacity() const noexcept { return capacity_; }
  int tokens_per_frame() const noexcept { return height_ * width_; }
  int dim() const noexcept { return num_heads_ * head_dim_; }

  // 指定 batch 的前 `past` 帧反量化到 BF16：
  //   k_dst / v_dst: [past, height*width, num_heads*head_dim]，紧致连续。
  void dequantize_past(int batch_index, int past, __nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                       cudaStream_t stream) const;

  // 按上游规则搬运 + 量化写入指定 batch：
  //   k / v: [chunk_frames, height*width, num_heads*head_dim] BF16。
  //   past: 本 chunk 之前有效的 cache 帧数（= min(start, capacity)）。
  void store(int batch_index, int chunk_frames, int past, const __nv_bfloat16* k, const __nv_bfloat16* v,
             cudaStream_t stream);

  // 调试/对拍：整块 cache（所有 batch）的原始布局（字节序 = 上面的 shape 展平）。
  const std::int8_t* data() const noexcept { return data_; }
  const __nv_bfloat16* scales() const noexcept { return scales_; }
  std::size_t data_bytes() const noexcept { return data_bytes_; }
  std::size_t scale_bytes() const noexcept { return scale_bytes_; }

 private:
  std::size_t data_slab_offset(int kv, int batch_index) const noexcept;
  std::size_t scale_slab_offset(int kv, int batch_index) const noexcept;

  int batch_ = 0, height_ = 0, width_ = 0, num_heads_ = 0, head_dim_ = 0, capacity_ = 0;
  tela::Arena arena_;
  std::int8_t* data_ = nullptr;
  __nv_bfloat16* scales_ = nullptr;
  std::size_t data_bytes_ = 0;
  std::size_t scale_bytes_ = 0;
};

}  // namespace relay
