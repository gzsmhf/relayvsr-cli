"""T5.5 端到端对拍的图像指标（PSNR / SSIM）。

读取 parity_dump 导出的参考帧序列（如 tool dump 的 fe_out）与 C++ 测试写出的我们的输出（fe_got.bin）。

用法：
  python tools/parity_metrics.py --dump tools/dump/flash_e2e --ref fe_out --got build/e2e/fe_got.bin

口径：
  - PSNR：逐帧 MSE → 10*log10(1/MSE)（数据范围 [0,1]）；报 mean / min / max 与整体 PSNR。
  - SSIM：skimage 同款：11×11 高斯窗（σ=1.5）、C1=0.01²、C2=0.03²、valid（不外扩）；
    每帧每通道 SSIM 图取均值，再对通道 / 帧平均。
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F


def load_dump_tensor(dump_dir: str, name: str) -> torch.Tensor:
    man = json.load(open(os.path.join(dump_dir, "manifest.json"), encoding="utf-8"))
    e = [m for m in man if m["name"] == name][0]
    n = int(np.prod(e["shape"]))
    path = os.path.join(dump_dir, name + ".bin")
    if e["dtype"] == "bfloat16":
        return torch.from_file(path, size=n, dtype=torch.uint16).view(torch.bfloat16).view(e["shape"])
    dt = {"float32": torch.float32, "int8": torch.int8}[e["dtype"]]
    return torch.from_file(path, size=n, dtype=dt).view(e["shape"])


def gaussian_window(win: int = 11, sigma: float = 1.5) -> torch.Tensor:
    x = torch.arange(win, dtype=torch.float32) - (win - 1) / 2.0
    g = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, win, win)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--ref", default="fe_out")
    ap.add_argument("--got", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ref = load_dump_tensor(args.dump, args.ref)[0].float()  # [C, F, H, W]
    c, nframes, hh, ww = ref.shape
    got = torch.from_file(args.got, size=ref.numel(), dtype=torch.float32).view(ref.shape)

    dev = torch.device(args.device)
    win = gaussian_window().to(dev)
    c1, c2 = 0.01 ** 2, 0.03 ** 2

    psnrs: list[float] = []
    ssims: list[float] = []
    for f in range(nframes):
        a = ref[:, f].to(dev)
        b = got[:, f].to(dev)
        mse = ((a - b) ** 2).mean().item()
        psnrs.append(10.0 * np.log10(1.0 / mse) if mse > 0 else 99.0)
        acc = []
        for ch in range(c):
            x = a[ch].unsqueeze(0).unsqueeze(0)
            y = b[ch].unsqueeze(0).unsqueeze(0)
            mx = F.conv2d(x, win)
            my = F.conv2d(y, win)
            sxx = F.conv2d(x * x, win) - mx * mx
            syy = F.conv2d(y * y, win) - my * my
            sxy = F.conv2d(x * y, win) - mx * my
            s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
            acc.append(s.mean().item())
        ssims.append(float(np.mean(acc)))

    overall_mse = ((ref - got) ** 2).mean().item()
    overall_psnr = 10.0 * np.log10(1.0 / overall_mse) if overall_mse > 0 else 99.0
    print(f"[metrics] {args.ref} vs {os.path.basename(args.got)}  frames={nframes}  shape={list(ref.shape)}")
    print(f"[metrics] PSNR: mean {np.mean(psnrs):.2f} dB  min {np.min(psnrs):.2f}  max {np.max(psnrs):.2f}"
          f"  overall {overall_psnr:.2f} dB")
    print(f"[metrics] SSIM: mean {np.mean(ssims):.5f}  min {np.min(ssims):.5f}  max {np.max(ssims):.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
