"""T7.4 端到端视频对拍指标（MP4 vs MP4）。

解码两段 mp4 为 RGB24 帧，按与 tools/parity_metrics.py 相同的口径计算：
  - PSNR：逐帧 MSE → 10*log10(1/MSE)（像素范围 [0,1]）；报 mean/min/max 与整体 PSNR。
  - SSIM：11×11 高斯窗（σ=1.5）、C1=0.01²、C2=0.03²、valid；每帧每通道取均值后对通道/帧平均。

用法：
  python tools/video_metrics.py --ref golden.mp4 --got output.mp4 [--json result.json] [--per-frame]

退出码：指标脚本自身正常执行返回 0（是否达标由调用方按报告判据判断）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np


def ffmpeg_bin() -> str:
    for name in ("TELA_FFMPEG", "RELAY_FFMPEG"):
        value = os.environ.get(name, "")
        if value:
            return value
    return "ffmpeg"


def ffprobe_bin() -> str:
    for name in ("TELA_FFPROBE", "RELAY_FFPROBE"):
        value = os.environ.get(name, "")
        if value:
            return value
    return "ffprobe"


def probe(path: str) -> tuple[int, int]:
    raw = subprocess.check_output(
        [
            ffprobe_bin(),
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            path,
        ],
        text=True,
    ).strip()
    parts = raw.split(",")
    if len(parts) != 2:
        raise RuntimeError(f"cannot parse video size from ffprobe: {raw!r}")
    return int(parts[0]), int(parts[1])


def decode_rgb(path: str, width: int, height: int) -> np.ndarray:
    frame_bytes = width * height * 3
    proc = subprocess.Popen(
        [
            ffmpeg_bin(),
            "-v",
            "error",
            "-nostdin",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    data = proc.stdout.read()
    err = proc.stderr.read() if proc.stderr is not None else b""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path} (status {rc}): {err.decode(errors='replace')}")
    if len(data) == 0 or len(data) % frame_bytes != 0:
        raise RuntimeError(f"{path}: decoded {len(data)} bytes, not whole {width}x{height} RGB24 frames")
    frames = np.frombuffer(data, dtype=np.uint8).reshape(-1, height, width, 3)
    return frames


def gaussian_window(torch, win: int = 11, sigma: float = 1.5):
    x = torch.arange(win, dtype=torch.float32) - (win - 1) / 2.0
    g = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, win, win)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference/golden mp4")
    ap.add_argument("--got", required=True, help="C++ output mp4")
    ap.add_argument("--json", default="", help="optional JSON report path")
    ap.add_argument("--per-frame", action="store_true")
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    rw, rh = probe(args.ref)
    gw, gh = probe(args.got)
    if (rw, rh) != (gw, gh):
        raise RuntimeError(f"size mismatch: ref {rw}x{rh} vs got {gw}x{gh}")
    ref = decode_rgb(args.ref, rw, rh)
    got = decode_rgb(args.got, gw, gh)
    if ref.shape[0] != got.shape[0]:
        raise RuntimeError(f"frame count mismatch: ref {ref.shape[0]} vs got {got.shape[0]}")

    dev = torch.device(args.device)
    win = gaussian_window(torch).to(dev)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    psnrs: list[float] = []
    ssims: list[float] = []
    sq_sum = 0.0
    n_pixels = 0
    for f in range(ref.shape[0]):
        a_np = ref[f].astype(np.float32) / 255.0
        b_np = got[f].astype(np.float32) / 255.0
        a = torch.from_numpy(a_np).to(dev).permute(2, 0, 1).unsqueeze(0)
        b = torch.from_numpy(b_np).to(dev).permute(2, 0, 1).unsqueeze(0)
        mse = ((a - b) ** 2).mean().item()
        psnr = 10.0 * math.log10(1.0 / mse) if mse > 0 else 99.0
        psnrs.append(psnr)
        sq_sum += mse * a.numel()
        n_pixels += a.numel()
        acc = []
        for ch in range(3):
            x = a[:, ch : ch + 1]
            y = b[:, ch : ch + 1]
            mx = F.conv2d(x, win)
            my = F.conv2d(y, win)
            sxx = F.conv2d(x * x, win) - mx * mx
            syy = F.conv2d(y * y, win) - my * my
            sxy = F.conv2d(x * y, win) - mx * my
            s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
            acc.append(s.mean().item())
        ssims.append(float(np.mean(acc)))

    overall_mse = sq_sum / max(n_pixels, 1)
    overall_psnr = 10.0 * math.log10(1.0 / overall_mse) if overall_mse > 0 else 99.0
    summary = {
        "ref": args.ref,
        "got": args.got,
        "width": rw,
        "height": rh,
        "frames": int(ref.shape[0]),
        "psnr_mean": float(np.mean(psnrs)),
        "psnr_min": float(np.min(psnrs)),
        "psnr_max": float(np.max(psnrs)),
        "psnr_overall": float(overall_psnr),
        "ssim_mean": float(np.mean(ssims)),
        "ssim_min": float(np.min(ssims)),
        "ssim_max": float(np.max(ssims)),
        "per_frame": [{"frame": i, "psnr": p, "ssim": s} for i, (p, s) in enumerate(zip(psnrs, ssims))],
    }
    print(f"[video-metrics] {os.path.basename(args.ref)} vs {os.path.basename(args.got)}  frames={ref.shape[0]} "
          f"shape={rw}x{rh}")
    print(f"[video-metrics] PSNR: mean {summary['psnr_mean']:.2f} dB  min {summary['psnr_min']:.2f}  "
          f"max {summary['psnr_max']:.2f}  overall {summary['psnr_overall']:.2f} dB")
    print(f"[video-metrics] SSIM: mean {summary['ssim_mean']:.5f}  min {summary['ssim_min']:.5f}  "
          f"max {summary['ssim_max']:.5f}")
    if args.per_frame:
        for row in summary["per_frame"]:
            print(f"[video-metrics] frame {row['frame']:3d}: PSNR {row['psnr']:.2f} dB  SSIM {row['ssim']:.5f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[video-metrics] json -> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
