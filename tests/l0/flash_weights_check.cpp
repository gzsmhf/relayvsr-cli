// T2.3 验收：Flash 权重加载——200 张量就位、condition_rgb_projection 忽略、
// F32→BF16 精度损失、转换与上传正确性抽检。
//
// 用法：flash_weights_check <flash_ckpt>

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/flash_weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[flash] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

// 设备上的 BF16 必须等于 host 端用同一个转换函数得到的结果
void compare_cast(const tela::Safetensors& file, const std::string& name, const __nv_bfloat16* dev,
                  cudaStream_t stream) {
  const tela::TensorView& view = file.at(name);
  std::size_t count = 1;
  for (const std::int64_t d : view.shape) count *= static_cast<std::size_t>(d);

  std::vector<float> f32(count);
  tela::read_into(file, name, f32.data(), count);
  std::vector<__nv_bfloat16> want(count);
  for (std::size_t i = 0; i < count; ++i) want[i] = __float2bfloat16_rn(f32[i]);

  std::vector<__nv_bfloat16> got(count);
  CUDA_CHECK(cudaMemcpyAsync(got.data(), dev, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const bool same = std::memcmp(want.data(), got.data(), count * sizeof(__nv_bfloat16)) == 0;
  check(same, "device BF16 == host cast: " + name + " (" + std::to_string(count) + " elems)");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: flash_weights_check <flash_ckpt>\n");
    return 2;
  }

  const tela::Safetensors file(argv[1]);
  const relay::FlashConfig cfg = relay::load_flash_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  const std::unique_ptr<relay::FlashWeights> w = relay::load_flash_weights(file, cfg, stream);

  // --- 统计 ---
  std::size_t file_payload = 0, ignored_bytes = 0;
  int ignored_tensors = 0;
  for (const std::string& name : file.names()) {
    const tela::TensorView& view = file.at(name);
    file_payload += view.bytes;
    if (name.starts_with("condition_rgb_projection.")) {
      ignored_bytes += view.bytes;
      ++ignored_tensors;
    }
  }

  std::printf("[flash] tensors in file   = %zu\n", file.names().size());
  std::printf("[flash] mapped to device = %d\n", w->mapped_tensors);
  std::printf("[flash] ignored          = %d (%zu B, condition_rgb_projection.*)\n", w->ignored_tensors,
              ignored_bytes);
  std::printf("[flash] file payload     = %zu B (F32)\n", file_payload);
  std::printf("[flash] mapped source    = %zu B (F32)\n", w->source_bytes);
  std::printf("[flash] arena capacity   = %zu B (BF16)\n", w->device_bytes);
  std::printf("[flash] cast elements    = %zu\n", w->cast.elements);
  std::printf("[flash] cast max_abs     = %.3e\n", w->cast.max_abs);
  std::printf("[flash] cast max_rel     = %.6f\n", w->cast.max_rel);
  std::printf("[flash] cast mean_rel    = %.6f\n", w->cast.mean_rel);

  // --- 验收 ---
  check(file.names().size() == 200, "file has 200 tensors");
  check(w->mapped_tensors + w->ignored_tensors == static_cast<int>(file.names().size()),
        "every tensor is mapped or explicitly ignored");
  check(w->ignored_tensors == 2 && ignored_tensors == 2, "exactly 2 condition_rgb_projection tensors ignored");
  check(w->mapped_tensors == 198, "mapped == 198");
  check(w->source_bytes + ignored_bytes == file_payload, "mapped source + ignored == file payload");

  // BF16 字节数应为 F32 的一半（加对齐填充）
  const std::size_t half = w->source_bytes / 2;
  check(w->device_bytes >= half, "arena >= source / 2");
  check(w->device_bytes - half < static_cast<std::size_t>(w->mapped_tensors) * 256, "alignment padding is small");

  // 精度损失：BF16 有 7 位显式尾数（8 位有效精度），round-to-nearest 的
  // 相对误差上界是 2^-8 ≈ 0.0039
  check(w->cast.max_rel > 0, "cast loss is measured");
  check(w->cast.max_rel <= 0.0039, "cast max_rel <= 2^-8 (0.0039)");
  check(w->cast.mean_rel < w->cast.max_rel, "cast mean_rel < max_rel");
  check(w->cast.elements == w->source_bytes / sizeof(float), "cast covered every mapped element");

  // 结构绑定
  check(w->blocks.size() == static_cast<std::size_t>(cfg.depth), "block count == depth");
  const relay::FlashBlock& b0 = w->blocks.front();
  const relay::FlashBlock& bn = w->blocks.back();
  check(b0.q_weight && b0.k_weight && b0.v_weight && b0.cond_k_weight && b0.cond_v_weight, "block0 attention bound");
  check(b0.key_norm && b0.value_norm && b0.attn_norm && b0.ffn_norm, "block0 norms bound");
  check(b0.gate_up_weight && b0.down_weight && b0.out_weight, "block0 ffn + output bound");
  check(bn.q_weight && bn.gate_up_weight, "last block bound");
  check(w->lr_conv0_weight && w->lr_conv6_weight && w->lr_norm, "lr_encoder bound");
  check(w->cond_proj_weight && w->cond_norm && w->cond_type_embedding && w->video_type_embedding,
        "condition encoder + embeddings bound");
  check(w->spatial_head_weight && w->residual_weight, "heads bound");

  // --- 转换与上传抽检 ---
  compare_cast(file, "backbone.blocks.0.attention.query.weight", b0.q_weight, stream);
  compare_cast(file, "backbone.blocks.0.attention.key_norm.weight", b0.key_norm, stream);
  compare_cast(file, "backbone.blocks.9.feed_forward.gate_up_proj.weight", bn.gate_up_weight, stream);
  compare_cast(file, "lr_encoder.layers.0.weight", w->lr_conv0_weight, stream);
  compare_cast(file, "condition_encoder.projection.weight", w->cond_proj_weight, stream);
  compare_cast(file, "spatial_head.0.bias", w->spatial_head_bias, stream);
  compare_cast(file, "residual_projection.weight", w->residual_weight, stream);

  std::printf("[flash] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
