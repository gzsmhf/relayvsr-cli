// T0.2 链路验证：确认方案 A 能链接 tela 的模型无关 target。
//
// 故意引用 core / kernels / nn / models-common 四个层次的真实符号，
// 让链接器真正去解析这些静态库（静态库只拉取被引用的目标文件，
// 不引用就等于没验证）。

#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/common/sampler.h"
#include "nn/norm.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>

namespace {

void print_gpu() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("[smoke] gpu=NONE (cudaGetDeviceCount failed)\n");
    return;
  }
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    std::printf("[smoke] gpu=UNKNOWN (cudaGetDeviceProperties failed)\n");
    return;
  }
  std::printf("[smoke] gpu=%s sm=%d.%d vram=%.2f GiB sms=%d\n", prop.name, prop.major, prop.minor,
              static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0), prop.multiProcessorCount);
}

void print_checkpoint(const char* path) {
  tela::Safetensors file(path);
  std::printf("[smoke] checkpoint=%s tensors=%zu shards=%zu bytes=%zu\n", path, file.names().size(),
              file.shard_count(), file.total_bytes());

  const auto& meta = file.metadata();
  const auto cfg = meta.find("config");
  std::printf("[smoke] metadata.config=%s\n", cfg == meta.end() ? "<missing>" : cfg->second.substr(0, 96).c_str());

  if (file.has("blocks.0.self_attn.q.weight")) {
    const tela::TensorView& w = file.at("blocks.0.self_attn.q.weight");
    std::printf("[smoke] blocks.0.self_attn.q.weight dtype=%s shape=%s\n", tela::dtype_name(w.dtype),
                tela::format_shape(w.shape).c_str());
  }
  if (file.has("blocks.0.self_attn.q.weight_scale")) {
    const tela::TensorView& s = file.at("blocks.0.self_attn.q.weight_scale");
    std::printf("[smoke] blocks.0.self_attn.q.weight_scale dtype=%s shape=%s\n", tela::dtype_name(s.dtype),
                tela::format_shape(s.shape).c_str());
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::printf("[smoke] relayvsr link check\n");

  print_gpu();

  // core
  if (argc > 1) {
    try {
      print_checkpoint(argv[1]);
    } catch (const std::exception& e) {
      std::printf("[smoke] checkpoint error: %s\n", e.what());
      return 1;
    }
  } else {
    std::printf("[smoke] (no checkpoint path given, skipping safetensors probe)\n");
  }

  // kernels
  const std::size_t int8_bytes = tela::linear::weight_bytes(tela::linear::Format::int8, 3072, 3072);
  std::printf("[smoke] linear::weight_bytes(int8,3072,3072)=%zu\n", int8_bytes);

  // nn
  std::printf("[smoke] nn::add_inplace=%p\n", reinterpret_cast<const void*>(&tela::nn::add_inplace));

  // models/common
  const float sigmas[] = {1.0f, 0.0f};
  const tela::model::StepCoeffs coeffs = tela::model::step_coeffs(tela::model::Sampler::euler, sigmas, 0);
  std::printf("[smoke] sampler::step_coeffs(euler,[1,0]) c_x=%.4f w0=%.4f\n", coeffs.c_x, coeffs.w0);

  std::printf("[smoke] OK\n");
  return 0;
}
