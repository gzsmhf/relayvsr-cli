#include "models/relayvsr/cache.h"

#include "core/check.h"
#include "models/relayvsr/ops.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace relay {
namespace {

constexpr std::size_t k_align = 256;

std::size_t align_up(std::size_t bytes) { return (bytes + k_align - 1) / k_align * k_align; }

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("DitKvCache: ") + what);
}

}  // namespace

DitKvCache::DitKvCache(int batch, int height, int width, int num_heads, int head_dim, int capacity)
    : batch_(batch), height_(height), width_(width), num_heads_(num_heads), head_dim_(head_dim),
      capacity_(capacity) {
  require(batch > 0 && height > 0 && width > 0 && num_heads > 0 && head_dim > 0 && capacity > 0,
          "batch/height/width/num_heads/head_dim/capacity must be positive");
  // 与之对应的缓存布局：2 * batch * capacity * (height*width) * num_heads * head_dim
  const std::size_t frame_elems = std::size_t(height_) * std::size_t(width_) * std::size_t(num_heads_) *
                                  std::size_t(head_dim_);
  const std::size_t frame_rows = std::size_t(height_) * std::size_t(width_) * std::size_t(num_heads_);
  const std::size_t slots = std::size_t(2) * std::size_t(batch_) * std::size_t(capacity_);
  data_bytes_ = slots * frame_elems * sizeof(std::int8_t);
  scale_bytes_ = slots * frame_rows * sizeof(__nv_bfloat16);

  const std::size_t scale_offset = align_up(data_bytes_);
  arena_.resize(scale_offset + scale_bytes_);
  data_ = reinterpret_cast<std::int8_t*>(arena_.at(0));
  scales_ = reinterpret_cast<__nv_bfloat16*>(arena_.at(scale_offset));
}

DitKvCache::~DitKvCache() = default;

std::size_t DitKvCache::data_slab_offset(int kv, int batch_index) const noexcept {
  const std::size_t frame_elems = std::size_t(height_) * std::size_t(width_) * std::size_t(num_heads_) *
                                  std::size_t(head_dim_);
  return (std::size_t(kv) * std::size_t(batch_) + std::size_t(batch_index)) * std::size_t(capacity_) *
         frame_elems;
}

std::size_t DitKvCache::scale_slab_offset(int kv, int batch_index) const noexcept {
  const std::size_t frame_rows = std::size_t(height_) * std::size_t(width_) * std::size_t(num_heads_);
  return (std::size_t(kv) * std::size_t(batch_) + std::size_t(batch_index)) * std::size_t(capacity_) *
         frame_rows;
}

void DitKvCache::dequantize_past(int batch_index, int past, __nv_bfloat16* k_dst, __nv_bfloat16* v_dst,
                                 cudaStream_t stream) const {
  require(batch_index >= 0 && batch_index < batch_, "batch_index out of range");
  require(past >= 0 && past <= capacity_, "past out of range");
  if (past == 0) return;
  require(k_dst && v_dst, "null destination pointer");
  const std::size_t rows = std::size_t(past) * std::size_t(height_) * std::size_t(width_) *
                           std::size_t(num_heads_);
  ops::kv_cache_dequantize(data_ + data_slab_offset(0, batch_index),
                           scales_ + scale_slab_offset(0, batch_index), k_dst, rows, head_dim_, stream);
  ops::kv_cache_dequantize(data_ + data_slab_offset(1, batch_index),
                           scales_ + scale_slab_offset(1, batch_index), v_dst, rows, head_dim_, stream);
}

void DitKvCache::store(int batch_index, int chunk_frames, int past, const __nv_bfloat16* k,
                       const __nv_bfloat16* v, cudaStream_t stream) {
  require(batch_index >= 0 && batch_index < batch_, "batch_index out of range");
  require(chunk_frames > 0, "chunk_frames must be positive");
  require(past >= 0 && past <= capacity_, "past out of range");
  require(k && v, "null k/v pointer");

  const int new_frames = std::min(chunk_frames, capacity_);
  const int old = std::min(past, capacity_ - new_frames);

  const std::size_t frame_elems = std::size_t(height_) * std::size_t(width_) * std::size_t(num_heads_) *
                                  std::size_t(head_dim_);
  const std::size_t frame_rows = std::size_t(height_) * std::size_t(width_) * std::size_t(num_heads_);

  for (int kv = 0; kv < 2; ++kv) {
    std::int8_t* data = data_ + data_slab_offset(kv, batch_index);
    __nv_bfloat16* scales = scales_ + scale_slab_offset(kv, batch_index);
    // 旧 cache 左移：cached[:, :, :old] = cached[:, :, past-old:past].clone()
    // 源帧下标 >= 目标帧下标（past-old >= 0），按目标帧升序逐帧拷贝不会覆盖后续源。
    for (int f = 0; f < old; ++f) {
      const int src = past - old + f;
      if (src == f) continue;
      CUDA_CHECK(cudaMemcpyAsync(data + std::size_t(f) * frame_elems, data + std::size_t(src) * frame_elems,
                                 frame_elems * sizeof(std::int8_t), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(scales + std::size_t(f) * frame_rows, scales + std::size_t(src) * frame_rows,
                                 frame_rows * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    // 本 chunk 最后 new_frames 帧量化写入 [old, old + new_frames)。
    const __nv_bfloat16* src = (kv == 0 ? k : v) + std::size_t(chunk_frames - new_frames) * frame_elems;
    ops::kv_cache_quantize(src, data + std::size_t(old) * frame_elems,
                           scales + std::size_t(old) * frame_rows,
                           std::size_t(new_frames) * frame_rows, head_dim_, stream);
  }
}

}  // namespace relay
