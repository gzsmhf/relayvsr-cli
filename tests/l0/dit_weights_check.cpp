// T2.2 验收：DiT 权重加载——张量全映射、comfy_quant 逐字节校验、显存占用、数据抽检。
//
// 用法：dit_weights_check <dit_ckpt>

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "models/relayvsr/config.h"
#include "models/relayvsr/dit_weights.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[weights] %-64s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::string mib(std::size_t bytes) {
  return std::to_string(bytes / (1024 * 1024)) + " MiB (" + std::to_string(bytes) + " B)";
}

// 把设备上的张量读回，与文件里的原始字节逐字节比对
void compare_tensor(const tela::Safetensors& file, const std::string& name, const void* dev, std::size_t bytes,
                    cudaStream_t stream) {
  const tela::TensorView& view = file.at(name);
  const std::size_t n = bytes < view.bytes ? bytes : view.bytes;
  std::vector<std::byte> host(n);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), dev, n, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const bool same = std::memcmp(host.data(), view.data, n) == 0;
  check(same, "bytes match file: " + name + " (" + std::to_string(n) + " B)");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: dit_weights_check <dit_ckpt>\n");
    return 2;
  }

  // 先触发 CUDA context，避免把 context 开销算进显存增量
  std::size_t free_before = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total));

  const tela::Safetensors file(argv[1]);
  const relay::DitConfig cfg = relay::load_dit_config(file);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  const std::unique_ptr<relay::DitWeights> w = relay::load_dit_weights(file, cfg, stream);

  std::size_t free_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
  const std::size_t vram_delta = free_before - free_after;

  // --- 统计 ---
  std::size_t file_payload = 0, quant_bytes = 0;
  int quant_tensors = 0;
  for (const std::string& name : file.names()) {
    const tela::TensorView& view = file.at(name);
    file_payload += view.bytes;
    if (name.ends_with(".comfy_quant")) {
      quant_bytes += view.bytes;
      ++quant_tensors;
    }
  }

  std::printf("[weights] tensors in file   = %zu\n", file.names().size());
  std::printf("[weights] mapped to device = %d\n", w->mapped_tensors);
  std::printf("[weights] skipped (comfy_quant) = %d (%zu B)\n", w->skipped_tensors, quant_bytes);
  std::printf("[weights] file payload     = %s\n", mib(file_payload).c_str());
  std::printf("[weights] mapped payload   = %s\n", mib(w->payload_bytes).c_str());
  std::printf("[weights] arena capacity   = %s\n", mib(w->arena_bytes).c_str());
  std::printf("[weights] alignment pad    = %zu B\n", w->arena_bytes - w->payload_bytes);
  std::printf("[weights] VRAM delta       = %s\n", mib(vram_delta).c_str());

  // --- 验收 ---
  check(file.names().size() == 1434, "file has 1434 tensors");
  check(w->mapped_tensors + w->skipped_tensors == static_cast<int>(file.names().size()),
        "every tensor is mapped or explicitly skipped");
  check(w->skipped_tensors == quant_tensors, "skipped set == comfy_quant set");
  check(w->payload_bytes + quant_bytes == file_payload, "mapped payload + comfy_quant == file payload");
  check(w->arena_bytes >= w->payload_bytes, "arena >= payload");
  check(w->arena_bytes - w->payload_bytes < static_cast<std::size_t>(w->mapped_tensors) * 256,
        "alignment padding < 256 B per tensor");

  // 显存增量只作参考，不计入失败：同一块 GPU 上若有外部进程（游戏、其他推理任务）
  // 在测试期间分配或释放显存，delta 会失真。核心验收靠上面的字节闭合与张量计数。
  const bool vram_ok = vram_delta >= w->arena_bytes && vram_delta < w->arena_bytes + (512u << 20);
  std::printf("[weights] %-64s %s\n", "VRAM delta ~= arena (advisory)",
              vram_ok ? "ok" : "WARN: another process is using the GPU");

  // 结构绑定
  check(w->blocks.size() == static_cast<std::size_t>(cfg.num_layers), "block count == num_layers");
  const relay::DitBlock& b0 = w->blocks.front();
  const relay::DitBlock& bn = w->blocks.back();
  check(b0.self_q.rows == cfg.dim() && b0.self_q.cols == cfg.dim(), "block0 self_q is [dim, dim]");
  check(b0.ffn_up.rows == cfg.ffn_dim && b0.ffn_up.cols == cfg.dim(), "block0 ffn_up is [ffn_dim, dim]");
  check(b0.ffn_down.rows == cfg.dim() && b0.ffn_down.cols == cfg.ffn_dim, "block0 ffn_down is [dim, ffn_dim]");
  check(b0.self_q.codes != nullptr && b0.self_q.scale != nullptr && b0.self_q.bias != nullptr,
        "block0 self_q has codes/scale/bias");
  check(b0.modulation != nullptr && b0.norm3_weight != nullptr, "block0 has modulation + norm3");
  check(bn.modulation != nullptr, "last block has modulation");
  check(w->positive_conditioning != nullptr && w->head_weight != nullptr && w->lq_conv1_weight != nullptr,
        "top-level tensors bound");

  // --- 数据抽检：首层 / 末层 / 顶层各取一个 ---
  constexpr std::size_t k_probe = std::size_t(1) << 20;
  compare_tensor(file, "blocks.0.self_attn.q.weight", b0.self_q.codes, k_probe, stream);
  compare_tensor(file, "blocks.0.self_attn.q.weight_scale", b0.self_q.scale, std::size_t(1) << 30, stream);
  compare_tensor(file, "blocks.0.ffn.2.weight", b0.ffn_down.codes, k_probe, stream);
  compare_tensor(file, "blocks.29.modulation", bn.modulation, std::size_t(1) << 30, stream);
  compare_tensor(file, "blocks.29.cross_attn.o.weight", bn.cross_o.codes, k_probe, stream);
  compare_tensor(file, "positive_conditioning", w->positive_conditioning, k_probe, stream);
  compare_tensor(file, "head.head.weight", w->head_weight, std::size_t(1) << 30, stream);
  compare_tensor(file, "lq_proj_in.conv2.weight", w->lq_conv2_weight, k_probe, stream);

  std::printf("[weights] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
