// T1.1 / T1.2 · int8 convrot GEMM 对拍 spike
//
// 读取 tools/parity_dump.py 导出的参考张量，用 tela 现有的 int8 路径
// （kernels/linear/int8.cu，只做 16 点块内 rotate_group16）计算同一层，
// 与 comfy_kitchen 的 int8_linear(convrot=True, groupsize=256) 输出比对。
//
// 用法：convrot_spike [dump_dir]
//
// 判读（docs/PARITY.md 第 5 节）：
//   vs out_convrot_* 误差小  -> 旋转阶数匹配，官方权重可直接用
//   vs out_plain_*   误差小  -> tela 的旋转等价于「不旋转」
//   两者都差很多             -> 阶数不匹配，需要新增 256 点旋转（任务 T1.3）

#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int k_rows = 256;
constexpr int k_cols = 3072;
constexpr int k_out = 3072;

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
};

template <class T>
std::vector<T> read_as(const std::string& path, std::size_t count) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  const std::size_t bytes = count * sizeof(T);
  std::vector<T> out(count);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
  if (static_cast<std::size_t>(in.gcount()) != bytes) {
    throw std::runtime_error(path + ": expected " + std::to_string(bytes) + " bytes, got " +
                             std::to_string(in.gcount()));
  }
  return out;
}

template <class T>
void upload(const std::vector<T>& host, T* dev, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

struct Err {
  double max_abs = 0, mean_abs = 0, max_rel = 0;
};

Err compare(const std::vector<float>& got, const std::vector<float>& ref) {
  Err e{};
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::fabs(double(got[i]) - double(ref[i]));
    e.max_abs = std::fmax(e.max_abs, d);
    sum += d;
    const double denom = std::fmax(std::fabs(double(ref[i])), 1e-6);
    e.max_rel = std::fmax(e.max_rel, d / denom);
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __bfloat162float(src[i]);
  return out;
}

void report(const char* label, const Err& e, double rel_bar) {
  std::printf("[spike] vs %-18s max_abs=%.5f mean_abs=%.5f max_rel=%.5f -> %s\n", label, e.max_abs, e.mean_abs,
              e.max_rel, e.max_rel <= rel_bar ? "MATCH" : "differ");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tools/dump/convrot_spike";
  std::printf("[spike] dump=%s rows=%d cols=%d out=%d\n", dir.c_str(), k_rows, k_cols, k_out);

  const auto x_bf16 = read_as<__nv_bfloat16>(dir + "/x_bf16.bin", std::size_t(k_rows) * k_cols);
  const auto w_q = read_as<std::int8_t>(dir + "/w_q.bin", std::size_t(k_out) * k_cols);
  const auto w_scale = read_as<float>(dir + "/w_scale.bin", k_out);
  const auto bias = read_as<__nv_bfloat16>(dir + "/bias.bin", k_out);
  const auto ref_convrot = bf16_to_f32(read_as<__nv_bfloat16>(dir + "/out_convrot_bf16.bin", std::size_t(k_rows) * k_out));
  const auto ref_plain = bf16_to_f32(read_as<__nv_bfloat16>(dir + "/out_plain_bf16.bin", std::size_t(k_rows) * k_out));
  const auto ref_convrot_f32 = read_as<float>(dir + "/out_convrot_f32.bin", std::size_t(k_rows) * k_out);

  tela::gpu::Stream stream = tela::gpu::Stream::create();

  DeviceBuf<__nv_bfloat16> d_x(std::size_t(k_rows) * k_cols);
  DeviceBuf<std::int8_t> d_w(std::size_t(k_out) * k_cols);
  DeviceBuf<float> d_scale(k_out);
  DeviceBuf<__nv_bfloat16> d_bias(k_out);
  DeviceBuf<__nv_bfloat16> d_y(std::size_t(k_rows) * k_out);

  upload(x_bf16, d_x.ptr, stream);
  upload(w_q, d_w.ptr, stream);
  upload(w_scale, d_scale.ptr, stream);
  upload(bias, d_bias.ptr, stream);

  tela::linear::Weight w{};
  w.codes = d_w.ptr;
  w.scale = d_scale.ptr;
  w.bias = d_bias.ptr;
  w.rows = k_out;
  w.cols = k_cols;

  const std::size_t coded_bytes = tela::linear::int8::coded_bytes(tela::linear::Input::plain, k_rows, k_cols);
  DeviceBuf<std::byte> d_codes(coded_bytes);
  std::printf("[spike] coded_bytes=%zu\n", coded_bytes);

  const tela::linear::Coded coded =
      tela::linear::int8::quantize(tela::linear::Input::plain, d_x.ptr, k_rows, k_cols, d_codes.ptr, stream);
  tela::linear::int8::multiply(coded, w, d_y.ptr, stream);

  std::vector<__nv_bfloat16> y_bf16(std::size_t(k_rows) * k_out);
  CUDA_CHECK(cudaMemcpyAsync(y_bf16.data(), d_y.ptr, y_bf16.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<float> got = bf16_to_f32(y_bf16);

  // 参考值量级（判断误差是否有意义）
  double ref_peak = 0;
  for (float v : ref_convrot) ref_peak = std::fmax(ref_peak, std::fabs(double(v)));
  std::printf("[spike] ref_convrot peak=%.4f\n", ref_peak);

  constexpr double k_rel_bar = 5e-2;
  report("out_convrot_bf16", compare(got, ref_convrot), k_rel_bar);
  report("out_convrot_f32", compare(got, ref_convrot_f32), k_rel_bar);
  report("out_plain_bf16", compare(got, ref_plain), k_rel_bar);

  std::printf("[spike] done\n");
  return 0;
}
