// T3.4 验收：sinusoidal time embedding / time_projection / modulate 与 comfy 对拍。
//
// 用法：ops_time_check <dump_dir> <dit_ckpt>
//   dump 由 tools/parity_dump.py --case time 生成（t = 1000）。
//
// 重点：tela 的 nn::AdaNorm 与 Wan 的 modulate 语义是否等价、数值是否 bit-exact。
//
// 已知语义差异（实测验证）：
//   comfy 的 e0 是 BF16，`1 + scale` 在 BF16 下舍入；
//   tela 的 AdaNorm 的 shift/scale 是 `const float*`，`1 + sc` 在 FP32 下算。
//   本测试同时给出两种口径的误差，量化差异来源。

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/safetensors.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/ops.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/norm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[time] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}

std::uint16_t bits(__nv_bfloat16 v) {
  std::uint16_t out;
  std::memcpy(&out, &v, sizeof(out));
  return out;
}

struct Err {
  double max_abs = 0, mean_abs = 0, max_rel = 0;
  std::size_t exact = 0, total = 0;
};

Err compare_f32(const std::vector<float>& got, const float* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] == ref[i]) ++e.exact;
    const double d = std::fabs(double(got[i]) - double(ref[i]));
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    if (std::fabs(double(ref[i])) > 1e-6) e.max_rel = std::max(e.max_rel, d / std::fabs(double(ref[i])));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

Err compare_bf16(const std::vector<__nv_bfloat16>& got, const __nv_bfloat16* ref) {
  Err e;
  e.total = got.size();
  double sum = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double a = __bfloat162float(got[i]), b = __bfloat162float(ref[i]);
    if (bits(got[i]) == bits(ref[i])) ++e.exact;
    const double d = std::fabs(a - b);
    e.max_abs = std::max(e.max_abs, d);
    sum += d;
    if (std::fabs(b) > 1e-3) e.max_rel = std::max(e.max_rel, d / std::fabs(b));
  }
  e.mean_abs = sum / double(got.size());
  return e;
}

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

void upload(const void* src, void* dst, std::size_t bytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::printf("usage: ops_time_check <dump_dir> <dit_ckpt>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  const tela::Safetensors file(argv[2]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  const int freq_dim = 256, dim = 3072;

  // --- 1. sinusoidal embedding ---
  const auto& sin_ref = dump.at("time_sin_emb");
  DeviceBuf<float> d_t(1), d_sin(sin_ref.numel());
  const float t = 1000.f;
  upload(&t, d_t.ptr, sizeof(float), stream);
  relay::ops::sinusoidal_embedding_1d(d_t.ptr, d_sin.ptr, 1, freq_dim, stream);
  std::vector<float> sin_got(sin_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(sin_got.data(), d_sin.ptr, sin_got.size() * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const Err e_sin = compare_f32(sin_got, sin_ref.as<float>());
  std::printf("[time] sin_emb : max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu\n", e_sin.max_abs,
              e_sin.mean_abs, e_sin.max_rel, e_sin.exact, e_sin.total);
  check(e_sin.max_abs <= 1e-6, "sinusoidal_embedding_1d: max_abs <= 1e-6");
  check(e_sin.max_rel <= 1e-5, "sinusoidal_embedding_1d: max_rel <= 1e-5");

  // --- 2. time_embedding → time_projection（tela nn::Linear + norm::silu）---
  DeviceBuf<__nv_bfloat16> d_te0_w(file.at("time_embedding.0.weight").bytes / 2);
  DeviceBuf<__nv_bfloat16> d_te0_b(file.at("time_embedding.0.bias").bytes / 2);
  DeviceBuf<__nv_bfloat16> d_te2_w(file.at("time_embedding.2.weight").bytes / 2);
  DeviceBuf<__nv_bfloat16> d_te2_b(file.at("time_embedding.2.bias").bytes / 2);
  DeviceBuf<__nv_bfloat16> d_tp_w(file.at("time_projection.1.weight").bytes / 2);
  DeviceBuf<__nv_bfloat16> d_tp_b(file.at("time_projection.1.bias").bytes / 2);
  upload(file.at("time_embedding.0.weight").data, d_te0_w.ptr, file.at("time_embedding.0.weight").bytes, stream);
  upload(file.at("time_embedding.0.bias").data, d_te0_b.ptr, file.at("time_embedding.0.bias").bytes, stream);
  upload(file.at("time_embedding.2.weight").data, d_te2_w.ptr, file.at("time_embedding.2.weight").bytes, stream);
  upload(file.at("time_embedding.2.bias").data, d_te2_b.ptr, file.at("time_embedding.2.bias").bytes, stream);
  upload(file.at("time_projection.1.weight").data, d_tp_w.ptr, file.at("time_projection.1.weight").bytes, stream);
  upload(file.at("time_projection.1.bias").data, d_tp_b.ptr, file.at("time_projection.1.bias").bytes, stream);

  tela::nn::Linear te0{}, te2{}, tp{};
  te0.w.codes = d_te0_w.ptr;
  te0.w.bias = d_te0_b.ptr;
  te0.w.rows = dim;
  te0.w.cols = freq_dim;
  te0.format = tela::linear::Format::bf16;
  te2.w.codes = d_te2_w.ptr;
  te2.w.bias = d_te2_b.ptr;
  te2.w.rows = dim;
  te2.w.cols = dim;
  te2.format = tela::linear::Format::bf16;
  tp.w.codes = d_tp_w.ptr;
  tp.w.bias = d_tp_b.ptr;
  tp.w.rows = 6 * dim;
  tp.w.cols = dim;
  tp.format = tela::linear::Format::bf16;

  // 输入：sin_emb 转 BF16
  std::vector<__nv_bfloat16> sin_bf16(sin_ref.numel());
  for (std::size_t i = 0; i < sin_bf16.size(); ++i) sin_bf16[i] = __float2bfloat16_rn(sin_ref.as<float>()[i]);
  DeviceBuf<__nv_bfloat16> d_in(sin_bf16.size());
  upload(sin_bf16.data(), d_in.ptr, sin_bf16.size() * sizeof(__nv_bfloat16), stream);

  tela::nn::Ctx measure = tela::nn::Ctx::measure();
  {
    auto a = te0(measure, {d_in.ptr, 1, freq_dim});
    auto b = te2(measure, a);
    auto c = tp(measure, b);
    (void)a;
    (void)b;
    (void)c;
  }
  tela::Arena arena;
  arena.resize(measure.total_bytes() + (64u << 20));
  tela::nn::Ctx ctx = tela::nn::Ctx::over(arena.at(0), arena.capacity(), stream);

  // 诊断：确认输入上传正确，并验证 nn::Linear 与直接调用 linear::bf16::multiply 结果一致
  std::vector<__nv_bfloat16> direct(dim);
  {
    std::vector<__nv_bfloat16> in_back(sin_bf16.size());
    CUDA_CHECK(cudaMemcpyAsync(in_back.data(), d_in.ptr, in_back.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check(std::memcmp(in_back.data(), sin_bf16.data(), in_back.size() * sizeof(__nv_bfloat16)) == 0,
          "device input roundtrips bit-exact");

    DeviceBuf<__nv_bfloat16> d_direct(dim);
    const tela::linear::Coded coded{d_in.ptr, nullptr, 1, freq_dim};
    tela::linear::bf16::multiply(coded, te0.w, d_direct.ptr, stream);
    CUDA_CHECK(cudaMemcpyAsync(direct.data(), d_direct.ptr, dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  const tela::nn::Tensor<__nv_bfloat16> te0_out = te0(ctx, {d_in.ptr, 1, freq_dim});
  {
    std::vector<__nv_bfloat16> nn_out(dim);
    CUDA_CHECK(cudaMemcpyAsync(nn_out.data(), te0_out.data, dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check(std::memcmp(nn_out.data(), direct.data(), dim * sizeof(__nv_bfloat16)) == 0,
          "nn::Linear matches linear::bf16::multiply bit-exact");
  }
  // time_embedding = Sequential(Linear, SiLU, Linear)
  tela::norm::silu(te0_out.data, dim, stream);
  const tela::nn::Tensor<__nv_bfloat16> e = te2(ctx, te0_out);
  const auto& e_ref = dump.at("time_e");
  std::vector<__nv_bfloat16> e_got(e_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(e_got.data(), e.data, e_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const Err e_e = compare_bf16(e_got, e_ref.as<__nv_bfloat16>());
  std::printf("[time] time_e  : max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu (%.2f%%)\n", e_e.max_abs,
              e_e.mean_abs, e_e.max_rel, e_e.exact, e_e.total, 100.0 * double(e_e.exact) / double(e_e.total));
  check(e_e.max_rel <= 2e-2, "time_embedding: max_rel <= 2% (BF16 GEMM)");

  // time_projection 需要先 SiLU(e)
  DeviceBuf<__nv_bfloat16> d_e_silu(e_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(d_e_silu.ptr, e.data, e_ref.numel() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                             stream));
  tela::norm::silu(d_e_silu.ptr, e_ref.numel(), stream);
  const tela::nn::Tensor<__nv_bfloat16> e0 = tp(ctx, {d_e_silu.ptr, 1, dim});
  const auto& e0_ref = dump.at("time_e0");
  std::vector<__nv_bfloat16> e0_got(e0_ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(e0_got.data(), e0.data, e0_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const Err e_e0 = compare_bf16(e0_got, e0_ref.as<__nv_bfloat16>());
  std::printf("[time] time_e0 : max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu (%.2f%%)\n", e_e0.max_abs,
              e_e0.mean_abs, e_e0.max_rel, e_e0.exact, e_e0.total,
              100.0 * double(e_e0.exact) / double(e_e0.total));
  check(e_e0.max_rel <= 2e-2, "time_projection: max_rel <= 2% (BF16 GEMM)");

  // --- 3. modulate：tela nn::AdaNorm vs Wan 的 shift + norm(x) * (1 + scale) ---
  const auto& x_ref = dump.at("mod_x");
  const auto& y_ref = dump.at("mod_y");
  const auto& shift_ref = dump.at("mod_shift");
  const auto& scale_ref = dump.at("mod_scale");
  const int rows = static_cast<int>(x_ref.shape[0]);
  const int cols = static_cast<int>(x_ref.shape[1]);

  DeviceBuf<__nv_bfloat16> d_x(x_ref.numel());
  upload(x_ref.data.data(), d_x.ptr, x_ref.numel() * sizeof(__nv_bfloat16), stream);

  // 口径 A：tela 原生（shift/scale 的 BF16 值直接转 FP32，`1 + sc` 在 FP32 算）
  // 口径 B：模拟 comfy（`1 + scale` 先在 BF16 舍入再参与运算）
  std::vector<float> shift_f32(cols), scale_f32(cols), scale_bf16_plus(cols);
  for (int i = 0; i < cols; ++i) {
    const float s = __bfloat162float(scale_ref.as<__nv_bfloat16>()[i]);
    shift_f32[i] = __bfloat162float(shift_ref.as<__nv_bfloat16>()[i]);
    scale_f32[i] = s;
    scale_bf16_plus[i] = __bfloat162float(__float2bfloat16_rn(1.f + s)) - 1.f;  // 让 AdaNorm 里的 1+sc 复现 BF16 舍入
  }
  DeviceBuf<float> d_shift(cols), d_scale(cols), d_scale_b(cols);
  upload(shift_f32.data(), d_shift.ptr, cols * sizeof(float), stream);
  upload(scale_f32.data(), d_scale.ptr, cols * sizeof(float), stream);
  upload(scale_bf16_plus.data(), d_scale_b.ptr, cols * sizeof(float), stream);

  for (int variant = 0; variant < 2; ++variant) {
    const float* d_sc = variant == 0 ? d_scale.ptr : d_scale_b.ptr;
    const char* label = variant == 0 ? "AdaNorm FP32 scale" : "AdaNorm BF16-rounded 1+scale";
    tela::nn::AdaNorm ada = tela::nn::AdaNorm::layer(nullptr, 1e-6f, d_shift.ptr, d_sc);
    const tela::nn::Tensor<__nv_bfloat16> y = ctx.alloc<__nv_bfloat16>(rows, cols);
    ada.forward(ctx, {d_x.ptr, rows, cols}, y);

    std::vector<__nv_bfloat16> y_got(y_ref.numel());
    CUDA_CHECK(cudaMemcpyAsync(y_got.data(), y.data, y_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const Err ey = compare_bf16(y_got, y_ref.as<__nv_bfloat16>());
    std::printf("[time] %-30s: max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu (%.2f%%)\n", label,
                ey.max_abs, ey.mean_abs, ey.max_rel, ey.exact, ey.total,
                100.0 * double(ey.exact) / double(ey.total));
    // mod_y 的 absmax ≈ 11.8，BF16 在 [8,16) 的 ULP = 0.0625；容差取 2 ULP
    check(ey.max_abs <= 0.125, std::string("modulate (") + label + "): max_abs <= 2 BF16 ULP (0.125)");
  }

  // --- 3b. comfy eager modulate（x.numel < 16M）对拍 ---
  {
    DeviceBuf<__nv_bfloat16> d_mx(x_ref.numel()), d_msh(shift_ref.numel()), d_msc(scale_ref.numel()),
        d_my(y_ref.numel());
    upload(x_ref.data.data(), d_mx.ptr, x_ref.numel() * sizeof(__nv_bfloat16), stream);
    upload(shift_ref.data.data(), d_msh.ptr, shift_ref.numel() * sizeof(__nv_bfloat16), stream);
    upload(scale_ref.data.data(), d_msc.ptr, scale_ref.numel() * sizeof(__nv_bfloat16), stream);
    relay::ops::modulate_bf16_eager(d_mx.ptr, 1e-6f, d_msh.ptr, d_msc.ptr, rows, cols, d_my.ptr, stream);
    std::vector<__nv_bfloat16> my_got(y_ref.numel());
    CUDA_CHECK(cudaMemcpyAsync(my_got.data(), d_my.ptr, my_got.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto& y_add_ref = dump.at("mod_y_addcmul");
    const Err em = compare_bf16(my_got, y_add_ref.as<__nv_bfloat16>());
    std::printf("[time] modulate eager(addcmul): max_abs=%.3e mean_abs=%.3e max_rel=%.3e exact=%zu/%zu (%.2f%%)\n",
                em.max_abs, em.mean_abs, em.max_rel, em.exact, em.total,
                100.0 * double(em.exact) / double(em.total));
    check(em.max_abs <= 0.125, "modulate eager(addcmul) max_abs <= 2 BF16 ULP");
    const Err em2 = compare_bf16(my_got, y_ref.as<__nv_bfloat16>());
    std::printf("[time] modulate eager(mul+add): max_abs=%.3e exact=%zu/%zu (%.2f%%)\n", em2.max_abs,
                em2.exact, em2.total, 100.0 * double(em2.exact) / double(em2.total));
  }

  // --- 错误路径 ---
  {
    bool threw = false;
    try {
      relay::ops::sinusoidal_embedding_1d(d_t.ptr, d_sin.ptr, 1, 255, stream);  // odd dim
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "sinusoidal_embedding_1d rejects odd dim");
  }

  std::printf("[time] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
