// T3.1 验收：pixel_unshuffle / pixel_shuffle 与 F.pixel_unshuffle / F.pixel_shuffle 逐元素一致（容差 0）。
//
// 用法：ops_pixel_shuffle_check <dump_dir>
//   dump 由 tools/parity_dump.py --case pixel_shuffle 生成。

#include "core/check.h"
#include "core/cuda_raii.h"
#include "l0/dump_reader.h"
#include "models/relayvsr/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::printf("[ops] %-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++failures;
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

std::string shape_text(const std::vector<std::int64_t>& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (i) out += ",";
    out += std::to_string(s[i]);
  }
  return out + "]";
}

// 设备输出必须与参考逐字节相同（纯搬运，容差 0）
void expect_identical(const char* label, const __nv_bfloat16* dev, const relay_test::DumpTensor& ref,
                      cudaStream_t stream) {
  std::vector<__nv_bfloat16> got(ref.numel());
  CUDA_CHECK(cudaMemcpyAsync(got.data(), dev, ref.numel() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const bool same = std::memcmp(got.data(), ref.data.data(), ref.numel() * sizeof(__nv_bfloat16)) == 0;
  check(same, std::string(label) + " matches " + shape_text(ref.shape) + " bit-exact");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: ops_pixel_shuffle_check <dump_dir>\n");
    return 2;
  }

  const relay_test::Dump dump(argv[1]);
  tela::gpu::Stream stream = tela::gpu::Stream::create();

  // --- pixel_unshuffle：[2,3,64,96] r=8 -> [2,192,8,12] ---
  {
    const auto& x = dump.at("unshuffle_x");
    const auto& y = dump.at("unshuffle_y");
    check(x.shape.size() == 4 && y.shape.size() == 4, "unshuffle dump shapes are 4-D");
    const int n = static_cast<int>(x.shape[0]), c = static_cast<int>(x.shape[1]);
    const int h = static_cast<int>(x.shape[2]), w = static_cast<int>(x.shape[3]);
    const int r = 8;
    check(y.shape[0] == n && y.shape[1] == c * r * r && y.shape[2] == h / r && y.shape[3] == w / r,
          "unshuffle output shape is [n, c*r*r, h/r, w/r]");

    DeviceBuf<__nv_bfloat16> d_x(x.numel()), d_y(y.numel());
    CUDA_CHECK(cudaMemcpyAsync(d_x.ptr, x.data.data(), x.numel() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    relay::ops::pixel_unshuffle(d_x.ptr, d_y.ptr, n, c, h, w, r, stream);
    expect_identical("pixel_unshuffle", d_y.ptr, y, stream);

    // 互逆：pixel_shuffle(y, r) 回到 x
    DeviceBuf<__nv_bfloat16> d_rt(x.numel());
    relay::ops::pixel_shuffle(d_y.ptr, d_rt.ptr, n, c, h / r, w / r, r, stream);
    expect_identical("roundtrip pixel_shuffle(pixel_unshuffle(x))", d_rt.ptr, x, stream);
  }

  // --- pixel_shuffle：[2,768,5,7] r=16 -> [2,3,80,112] ---
  {
    const auto& x = dump.at("shuffle_x");
    const auto& y = dump.at("shuffle_y");
    const int n = static_cast<int>(x.shape[0]);
    const int h = static_cast<int>(x.shape[2]), w = static_cast<int>(x.shape[3]);
    const int r = 16;
    const int c = static_cast<int>(x.shape[1]) / (r * r);
    check(x.shape[1] % (r * r) == 0, "shuffle input channels divisible by r*r");
    check(y.shape[0] == n && y.shape[1] == c && y.shape[2] == h * r && y.shape[3] == w * r,
          "shuffle output shape is [n, c, h*r, w*r]");

    DeviceBuf<__nv_bfloat16> d_x(x.numel()), d_y(y.numel());
    CUDA_CHECK(cudaMemcpyAsync(d_x.ptr, x.data.data(), x.numel() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    relay::ops::pixel_shuffle(d_x.ptr, d_y.ptr, n, c, h, w, r, stream);
    expect_identical("pixel_shuffle", d_y.ptr, y, stream);
  }

  // --- 错误路径 ---
  {
    DeviceBuf<__nv_bfloat16> d(64);
    bool threw = false;
    try {
      relay::ops::pixel_unshuffle(d.ptr, d.ptr, 1, 1, 10, 10, 8, stream);  // 10 % 8 != 0
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "pixel_unshuffle rejects h not divisible by r");

    threw = false;
    try {
      relay::ops::pixel_shuffle(d.ptr, d.ptr, 0, 1, 4, 4, 2, stream);  // n == 0
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "pixel_shuffle rejects non-positive n");
  }

  std::printf("[ops] %s (%d failure%s)\n", failures == 0 ? "ALL OK" : "FAILED", failures, failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
