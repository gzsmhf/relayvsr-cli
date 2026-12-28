// T8.4 L0：低频/新补原语的容差 oracle（不依赖 parity dump）。
#include "core/cuda_raii.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
  std::printf("[prim] %-62s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
}
std::uint16_t bits(__nv_bfloat16 v) { std::uint16_t out; std::memcpy(&out, &v, sizeof(out)); return out; }
template <class T>
struct DeviceBuf {
  T* ptr = nullptr;
  explicit DeviceBuf(std::size_t count) { if (count > 0) CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T))); }
  ~DeviceBuf() noexcept { if (ptr) cudaFree(ptr); }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;
};
template <class T>
void upload(const std::vector<T>& src, T* dst, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}
template <class T>
std::vector<T> download(const T* src, std::size_t count, cudaStream_t stream) {
  std::vector<T> out(count);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}
std::vector<__nv_bfloat16> make_bf16(std::size_t n, int mod, int bias, float scale) {
  std::vector<__nv_bfloat16> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(float(int(i % mod) - bias) * scale);
  return out;
}
double max_abs_diff(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& ref) {
  double d = 0;
  for (std::size_t i = 0; i < got.size(); ++i)
    d = std::max(d, std::fabs(double(__bfloat162float(got[i])) - double(__bfloat162float(ref[i]))));
  return d;
}
bool same_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (bits(a[i]) != bits(b[i])) return false;
  return true;
}

void test_bf16_elementwise(cudaStream_t stream) {
  {
    const auto x0 = make_bf16(257, 29, 14, 0.125f), y = make_bf16(257, 17, 8, 0.25f);
    std::vector<__nv_bfloat16> want(x0.size());
    for (std::size_t i = 0; i < want.size(); ++i)
      want[i] = __float2bfloat16_rn(__bfloat162float(x0[i]) + __bfloat162float(y[i]));
    DeviceBuf<__nv_bfloat16> dx(x0.size()), dy(y.size());
    upload(x0, dx.ptr, stream); upload(y, dy.ptr, stream);
    relay::ops::add_bf16(dx.ptr, dy.ptr, x0.size(), stream);
    check(same_bf16(download(dx.ptr, x0.size(), stream), want), "add_bf16 == CPU bf16(x+y) (bit-exact)");
  }
  {
    constexpr int rows = 7, cols = 13;
    const auto x0 = make_bf16(rows * cols, 23, 11, 0.125f), bias = make_bf16(cols, 9, 4, 0.5f);
    std::vector<__nv_bfloat16> want(x0.size());
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c)
        want[r * cols + c] = __float2bfloat16_rn(__bfloat162float(x0[r * cols + c]) + __bfloat162float(bias[c]));
    DeviceBuf<__nv_bfloat16> dx(x0.size()), db(bias.size());
    upload(x0, dx.ptr, stream); upload(bias, db.ptr, stream);
    relay::ops::add_row_bias_bf16(dx.ptr, db.ptr, rows, cols, stream);
    check(same_bf16(download(dx.ptr, x0.size(), stream), want), "add_row_bias_bf16 == CPU row-broadcast (bit-exact)");
  }
  {
    const auto x0 = make_bf16(333, 31, 15, 0.125f);
    constexpr float alpha = 0.375f;
    std::vector<__nv_bfloat16> want(x0.size());
    for (std::size_t i = 0; i < want.size(); ++i) want[i] = __float2bfloat16_rn(__bfloat162float(x0[i]) * alpha);
    DeviceBuf<__nv_bfloat16> dx(x0.size());
    upload(x0, dx.ptr, stream);
    relay::ops::scale_bf16(dx.ptr, x0.size(), alpha, stream);
    check(same_bf16(download(dx.ptr, x0.size(), stream), want), "scale_bf16 == CPU bf16(x*alpha) (bit-exact)");
  }
  {
    const auto x0 = make_bf16(383, 37, 18, 0.09f);
    std::vector<__nv_bfloat16> want(x0.size());
    for (std::size_t i = 0; i < x0.size(); ++i) {
      const float v = __bfloat162float(x0[i]);
      want[i] = __float2bfloat16_rn(v / (1.0f + std::exp(-v)));
    }
    DeviceBuf<__nv_bfloat16> dx(x0.size());
    upload(x0, dx.ptr, stream);
    relay::ops::silu_bf16(dx.ptr, x0.size(), stream);
    const double d = max_abs_diff(download(dx.ptr, x0.size(), stream), want);
    std::printf("[prim] silu_bf16 max_abs=%.4f\n", d);
    check(d <= 0.02, "silu_bf16 vs CPU silu (max_abs <= 0.02)");
  }
  {
    constexpr int rows = 5, cols = 64;
    constexpr float eps = 1e-5f;
    const auto x0 = make_bf16(rows * cols, 23, 11, 0.125f), w = make_bf16(cols, 17, 8, 0.125f);
    std::vector<__nv_bfloat16> want = x0;
    for (int r = 0; r < rows; ++r) {
      double ss = 0;
      for (int c = 0; c < cols; ++c) { const double v = __bfloat162float(x0[r * cols + c]); ss += v * v; }
      const double inv = 1.0 / std::sqrt(ss / cols + eps);
      for (int c = 0; c < cols; ++c)
        want[r * cols + c] = __float2bfloat16_rn(float(__bfloat162float(x0[r * cols + c]) * inv) * __bfloat162float(w[c]));
    }
    DeviceBuf<__nv_bfloat16> dx(x0.size()), dw(w.size());
    upload(x0, dx.ptr, stream); upload(w, dw.ptr, stream);
    relay::ops::rms_norm_bf16(dx.ptr, dw.ptr, rows, cols, eps, stream);
    const double d = max_abs_diff(download(dx.ptr, x0.size(), stream), want);
    std::printf("[prim] rms_norm_bf16 max_abs=%.4f\n", d);
    check(d <= 0.02, "rms_norm_bf16 vs CPU reference (max_abs <= 0.02)");
  }
  {
    constexpr int rows = 7, hidden = 32;
    std::vector<__nv_bfloat16> gu(rows * 2 * hidden);
    for (std::size_t i = 0; i < gu.size(); ++i) gu[i] = __float2bfloat16_rn(float(int(i % 29) - 14) * 0.09f);
    std::vector<__nv_bfloat16> want(rows * hidden);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < hidden; ++j) {
        const float g = __bfloat162float(gu[r * 2 * hidden + j]);
        const float u = __bfloat162float(gu[r * 2 * hidden + hidden + j]);
        want[r * hidden + j] = __float2bfloat16_rn((g / (1.0f + std::exp(-g))) * u);
      }
    DeviceBuf<__nv_bfloat16> dgu(gu.size()), dout(want.size());
    upload(gu, dgu.ptr, stream);
    relay::ops::swiglu_bf16(dgu.ptr, dout.ptr, rows, hidden, stream);
    const double d = max_abs_diff(download(dout.ptr, want.size(), stream), want);
    std::printf("[prim] swiglu_bf16 max_abs=%.4f\n", d);
    check(d <= 0.03, "swiglu_bf16 vs CPU reference (max_abs <= 0.03)");
  }
}
void test_moves(cudaStream_t stream) {
  {
    constexpr int n = 2, c = 5, hw = 7;
    const auto x = make_bf16(n * c * hw, 41, 20, 0.0625f);
    std::vector<__nv_bfloat16> tok(n * hw * c);
    for (int ni = 0; ni < n; ++ni)
      for (int s = 0; s < hw; ++s)
        for (int ci = 0; ci < c; ++ci) tok[(ni * hw + s) * c + ci] = x[(ni * c + ci) * hw + s];
    DeviceBuf<__nv_bfloat16> dx(x.size()), dt(tok.size()), db(x.size());
    upload(x, dx.ptr, stream);
    relay::ops::transpose_to_tokens_bf16(dx.ptr, dt.ptr, n, c, hw, stream);
    check(same_bf16(download(dt.ptr, tok.size(), stream), tok), "transpose_to_tokens_bf16 (bit-exact)");
    relay::ops::transpose_from_tokens_bf16(dt.ptr, db.ptr, n, c, hw, stream);
    check(same_bf16(download(db.ptr, x.size(), stream), x), "transpose_from_tokens_bf16 == inverse (bit-exact)");
  }
  {
    constexpr int b = 2, c = 3, kc = 4, hw = 5, k = 2;
    const auto src = make_bf16(b * c * kc * hw, 53, 26, 0.03125f);
    std::vector<__nv_bfloat16> want(b * c * hw);
    for (int bi = 0; bi < b; ++bi)
      for (int ci = 0; ci < c; ++ci)
        for (int t = 0; t < hw; ++t) want[(bi * c + ci) * hw + t] = src[((bi * c + ci) * kc + k) * hw + t];
    DeviceBuf<__nv_bfloat16> ds(src.size()), dd(want.size());
    upload(src, ds.ptr, stream);
    relay::ops::slice_keyframe_bf16(ds.ptr, dd.ptr, b, c, kc, k, hw, stream);
    check(same_bf16(download(dd.ptr, want.size(), stream), want), "slice_keyframe_bf16 (bit-exact)");
  }
  {
    constexpr int b = 2, frames = 3, in_h = 4, in_w = 5, out_h = 6, out_w = 8, bi = 1, fr = 2;
    const auto video = make_bf16(b * 3 * frames * in_h * in_w, 47, 23, 0.03125f);
    std::vector<__nv_bfloat16> want(3 * out_h * out_w);
    for (int ci = 0; ci < 3; ++ci)
      for (int y = 0; y < out_h; ++y)
        for (int x = 0; x < out_w; ++x) {
          const int sy = std::min(y, in_h - 1), sx = std::min(x, in_w - 1);
          want[(ci * out_h + y) * out_w + x] = video[(((bi * 3 + ci) * frames + fr) * in_h + sy) * in_w + sx];
        }
    DeviceBuf<__nv_bfloat16> dv(video.size()), dout(want.size());
    upload(video, dv.ptr, stream);
    relay::ops::lq_frame_to_nchw_bf16(dv.ptr, dout.ptr, bi, fr, frames, in_h, in_w, out_h, out_w, stream);
    check(same_bf16(download(dout.ptr, want.size(), stream), want),
          "lq_frame_to_nchw_bf16 == crop + replicate pad (bit-exact)");
  }
  {
    constexpr int b = 2, lq_h = 3, lq_w = 4, pad_h = 5, pad_w = 7;
    std::vector<float> lq(lq_h * lq_w * 3);
    for (std::size_t i = 0; i < lq.size(); ++i) lq[i] = float((i * 37) % 256) / 255.0f;
    std::vector<__nv_bfloat16> want(b * 3 * pad_h * pad_w);
    for (int bi = 0; bi < b; ++bi)
      for (int ci = 0; ci < 3; ++ci)
        for (int y = 0; y < pad_h; ++y)
          for (int x = 0; x < pad_w; ++x) {
            const float v = lq[(std::min(y, lq_h - 1) * lq_w + std::min(x, lq_w - 1)) * 3 + ci];
            want[((bi * 3 + ci) * pad_h + y) * pad_w + x] = __float2bfloat16_rn(v * 2.0f - 1.0f);
          }
    DeviceBuf<float> dlq(lq.size());
    DeviceBuf<__nv_bfloat16> dout(want.size());
    upload(lq, dlq.ptr, stream);
    relay::ops::lr_prepare_bf16(dlq.ptr, dout.ptr, b, lq_h, lq_w, pad_h, pad_w, stream);
    check(same_bf16(download(dout.ptr, want.size(), stream), want),
          "lr_prepare_bf16 == bf16(lq*2-1) with pad (bit-exact)");
  }
}

void test_write_and_euler(cudaStream_t stream) {
  // write_frame_f32: crop + bf16(v+1) -> bf16(/2) -> clamp -> strided FP32 write
  {
    constexpr int b = 2, dec_h = 5, dec_w = 6, out_h = 4, out_w = 5, frames = 2;
    std::vector<__nv_bfloat16> dec(b * 3 * dec_h * dec_w);
    for (std::size_t i = 0; i < dec.size(); ++i) dec[i] = __float2bfloat16_rn(float(int(i % 41) - 20) * 0.07f);
    constexpr std::size_t frame_offset = 3, channel_stride = std::size_t(frames) * out_h * out_w + 4,
                             batch_stride = 3 * channel_stride + 7;
    std::vector<float> out(batch_stride * b + frame_offset + 8, -7.0f);
    std::vector<float> want = out;
    const std::size_t hw = std::size_t(dec_h) * dec_w;
    for (int bi = 0; bi < b; ++bi)
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < out_h; ++y)
          for (int x = 0; x < out_w; ++x) {
            float v = __bfloat162float(dec[std::size_t(bi) * 3 * hw + std::size_t(c) * hw + std::size_t(y) * dec_w + x]);
            v = __bfloat162float(__float2bfloat16_rn(v + 1.0f));
            v = __bfloat162float(__float2bfloat16_rn(v * 0.5f));
            v = std::min(std::max(v, 0.0f), 1.0f);
            want[frame_offset + std::size_t(bi) * batch_stride + std::size_t(c) * channel_stride +
                 std::size_t(y) * out_w + x] = v;
          }
    DeviceBuf<__nv_bfloat16> dd(dec.size());
    DeviceBuf<float> dout(out.size());
    upload(dec, dd.ptr, stream);
    upload(out, dout.ptr, stream);
    relay::ops::write_frame_f32(dd.ptr, dout.ptr, b, dec_h, dec_w, out_h, out_w, frame_offset, channel_stride,
                                batch_stride, stream);
    const auto got = download(dout.ptr, out.size(), stream);
    const bool exact = std::memcmp(got.data(), want.data(), out.size() * sizeof(float)) == 0;
    check(exact, "write_frame_f32 == CPU strided/crop/bf16-round oracle (bit-exact)");
  }
  // euler_one_step_f32: separate out and in-place
  {
    constexpr int n = 1021;
    std::vector<float> x(n);
    std::vector<__nv_bfloat16> v(n);
    for (int i = 0; i < n; ++i) {
      x[i] = float((i * 13) % 101 - 50) * 0.125f;
      v[i] = __float2bfloat16_rn(float((i * 7) % 71 - 35) * 0.0625f);
    }
    std::vector<float> want(n);
    for (int i = 0; i < n; ++i) want[i] = x[i] - __bfloat162float(v[i]);
    DeviceBuf<float> dx(x.size()), dout(n);
    DeviceBuf<__nv_bfloat16> dv(v.size());
    upload(x, dx.ptr, stream); upload(v, dv.ptr, stream);
    relay::ops::euler_one_step_f32(dout.ptr, dx.ptr, dv.ptr, n, stream);
    const auto got = download(dout.ptr, n, stream);
    const bool exact = std::memcmp(got.data(), want.data(), n * sizeof(float)) == 0;
    check(exact, "euler_one_step_f32 out-of-place == x-v (bit-exact)");
    relay::ops::euler_one_step_f32(dx.ptr, dx.ptr, dv.ptr, n, stream);
    const auto inplace = download(dx.ptr, n, stream);
    const bool inplace_exact = std::memcmp(inplace.data(), want.data(), n * sizeof(float)) == 0;
    check(inplace_exact, "euler_one_step_f32 in-place out==x (bit-exact)");
  }
}
void test_video_conversions(cudaStream_t stream) {
  {
    constexpr int b = 2, frames = 2, h = 3, w = 4;
    const std::size_t count = std::size_t(b) * 3 * frames * h * w;
    std::vector<float> in(count);
    for (std::size_t i = 0; i < count; ++i) in[i] = float(int((i * 37) % 29) - 4) / 20.0f;  // -0.2 .. 1.2
    // 明确加入边界值
    in[0] = -0.1f; in[1] = 0.0f; in[2] = 0.5f; in[3] = 1.0f; in[4] = 1.2f;
    std::vector<std::uint8_t> want(std::size_t(b) * frames * h * w * 3);
    const std::size_t hw = std::size_t(h) * w, frame_stride = std::size_t(frames) * hw;
    for (int bi = 0; bi < b; ++bi)
      for (int f = 0; f < frames; ++f)
        for (int y = 0; y < h; ++y)
          for (int x = 0; x < w; ++x) {
            const std::size_t pix = ((std::size_t(bi) * frames + f) * h + y) * w + x;
            for (int c = 0; c < 3; ++c) {
              const float v = in[(std::size_t(bi) * 3 + c) * frame_stride + std::size_t(f) * hw + y * w + x];
              const float s = std::min(std::max(v * 255.0f, 0.0f), 255.0f);
              want[pix * 3 + c] = static_cast<std::uint8_t>(s);
            }
          }
    DeviceBuf<float> din(count);
    DeviceBuf<std::uint8_t> dout(want.size());
    upload(in, din.ptr, stream);
    relay::ops::nchw_f32_to_rgb24_u8(din.ptr, dout.ptr, b, frames, h, w, stream);
    const auto got = download(dout.ptr, want.size(), stream);
    check(got == want, "nchw_f32_to_rgb24_u8 == CPU clamp/truncate oracle");
  }
  {
    constexpr int b = 2, dec_h = 5, dec_w = 6, out_h = 4, out_w = 5;
    const std::size_t count = std::size_t(b) * 3 * dec_h * dec_w;
    std::vector<__nv_bfloat16> dec(count);
    for (std::size_t i = 0; i < count; ++i) dec[i] = __float2bfloat16_rn(float(int(i % 53) - 26) * 0.05f);
    dec[0] = __float2bfloat16_rn(-1.5f);
    dec[1] = __float2bfloat16_rn(0.0f);
    dec[2] = __float2bfloat16_rn(0.25f);
    dec[3] = __float2bfloat16_rn(1.5f);
    std::vector<std::uint8_t> want(std::size_t(b) * out_h * out_w * 3);
    const std::size_t hw = std::size_t(dec_h) * dec_w;
    for (int bi = 0; bi < b; ++bi)
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < out_h; ++y)
          for (int x = 0; x < out_w; ++x) {
            float v = __bfloat162float(dec[(std::size_t(bi) * 3 + c) * hw + std::size_t(y) * dec_w + x]);
            v = __bfloat162float(__float2bfloat16_rn(v + 1.0f));
            v = __bfloat162float(__float2bfloat16_rn(v * 0.5f));
            v = std::min(std::max(v, 0.0f), 1.0f);
            const float s = std::min(std::max(v * 255.0f, 0.0f), 255.0f);
            want[(((std::size_t(bi) * out_h + y) * out_w + x) * 3) + c] = static_cast<std::uint8_t>(s);
          }
    DeviceBuf<__nv_bfloat16> ddec(count);
    DeviceBuf<std::uint8_t> dout(want.size());
    upload(dec, ddec.ptr, stream);
    relay::ops::decoded_bf16_to_rgb24_u8(ddec.ptr, dout.ptr, b, dec_h, dec_w, out_h, out_w, stream);
    const auto got = download(dout.ptr, want.size(), stream);
    check(got == want, "decoded_bf16_to_rgb24_u8 == CPU bf16-round/crop oracle");
  }
}

bool throws_invalid(const std::function<void()>& fn) {
  try { fn(); } catch (const std::invalid_argument&) { return true; } catch (...) {}
  return false;
}

}  // namespace

int main() {
  try {
    tela::gpu::Stream stream = tela::gpu::Stream::create();
    test_bf16_elementwise(stream);
    test_moves(stream);
    test_write_and_euler(stream);
    test_video_conversions(stream);
    check(throws_invalid([&] { relay::ops::euler_one_step_f32(nullptr, nullptr, nullptr, 1, stream); }),
          "euler_one_step_f32 rejects null pointers");
    check(throws_invalid([&] { relay::ops::nchw_f32_to_rgb24_u8(nullptr, nullptr, 1, 1, 2, 2, stream); }),
          "nchw_f32_to_rgb24_u8 rejects null pointers");
    check(throws_invalid([&] { relay::ops::decoded_bf16_to_rgb24_u8(nullptr, nullptr, 1, 4, 4, 3, 3, stream); }),
          "decoded_bf16_to_rgb24_u8 rejects null pointers");
    check(throws_invalid([&] { relay::ops::slice_keyframe_bf16(nullptr, nullptr, 1, 1, 1, 1, 1, stream); }),
          "slice_keyframe_bf16 rejects k out of range");
    std::printf("[prim] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("[prim] EXCEPTION: %s\n", e.what());
    return 1;
  }
}
