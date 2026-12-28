"""T1.2 诊断：tela 的 int8 激活旋转究竟等价于哪种变换？

tela 的 kernels/linear/int8.cu 用 rotate_group16（16 线程协作 + 两次 shared-memory
转置 + 两级 h4 蝶形）。这段代码的代数含义有歧义，本脚本用 PyTorch 把几种候选变换
都跑一遍，与 tools/dump/convrot_spike 的参考输出比对，直接看哪个吻合。

候选：
  H256         comfy_kitchen 官方口径 kron(h4,h4,h4,h4)/16
  kron(H16,I)  对每列做 H16（转置语义）
  kron(I,H16)  对每行做 H16（块内语义）
  I            不旋转

用法：
  python tools/probe_convrot_variant.py --dump tools/dump/convrot_spike
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from safetensors.torch import load_file

COMFYUI_ROOT = os.environ.get("COMFYUI_ROOT", "")
if not COMFYUI_ROOT:
    raise SystemExit("COMFYUI_ROOT is not set (set it to your ComfyUI root directory)")
DIT_CKPT = os.path.join(COMFYUI_ROOT, "models/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors")
LAYER = "blocks.0.self_attn.q"
GROUP = 256


def load_dump(path: str) -> dict[str, torch.Tensor]:
    with open(os.path.join(path, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    out = {}
    for item in manifest:
        raw = open(os.path.join(path, item["name"] + ".bin"), "rb").read()
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "int8": torch.int8}[item["dtype"]]
        tensor = torch.frombuffer(bytearray(raw), dtype=dtype).reshape(item["shape"])
        out[item["name"]] = tensor
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", default="tools/dump/convrot_spike")
    args = parser.parse_args()

    from comfy_kitchen.backends.eager.quantization import _int8_matmul_accumulate, quantize_int8_rowwise
    from comfy_kitchen.tensor.int8_utils import _build_hadamard

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dump = load_dump(args.dump)
    x = dump["x_bf16"].to(device).float()
    ref = dump["out_convrot_bf16"].to(device).float()

    sd = load_file(DIT_CKPT)
    w_q = sd[f"{LAYER}.weight"].to(device)
    w_scale = sd[f"{LAYER}.weight_scale"].to(device).reshape(1, -1)
    bias = sd[f"{LAYER}.bias"].to(device).float()

    rows, cols = x.shape
    assert cols % GROUP == 0
    h16 = _build_hadamard(16, device=device, dtype=torch.float32)
    eye16 = torch.eye(16, device=device, dtype=torch.float32)

    candidates = {
        "H256 (comfy)": _build_hadamard(GROUP, device=device, dtype=torch.float32),
        "kron(H16, I16)": torch.kron(h16, eye16),
        "kron(I16, H16)": torch.kron(eye16, h16),
        "I (no rotation)": torch.eye(GROUP, device=device, dtype=torch.float32),
    }

    ref_peak = ref.abs().max().item()
    print(f"[probe] rows={rows} cols={cols} ref_peak={ref_peak:.4f}")

    for name, transform in candidates.items():
        xg = x.reshape(rows, cols // GROUP, GROUP)
        xr = torch.matmul(xg, transform).reshape(rows, cols)
        x8, xs = quantize_int8_rowwise(xr)
        acc = _int8_matmul_accumulate(x8, w_q.T.contiguous())
        out = acc.float() * (xs.to(torch.float32) * w_scale) + bias
        diff = (out - ref).abs()
        print(
            f"[probe] {name:16s} max_abs={diff.max().item():9.5f} "
            f"mean_abs={diff.mean().item():9.5f} rel_peak={diff.max().item() / ref_peak:8.5f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
