"""RelayVSR 数值对拍导出工具。

用 ComfyUI 自带的 python 环境运行（带 torch + comfy_kitchen + safetensors）：

    "<ComfyUI>/python_embeded/python.exe" tools/parity_dump.py \
        --case convrot_spike --out tools/dump/convrot_spike

导出格式（见 docs/PARITY.md 第 2 节）：

    <out>/manifest.json   [{"name", "shape", "dtype", "bytes"}]
    <out>/<name>.bin      小端原始字节

dtype 取值：float32 / bfloat16 / int8。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_file

COMFYUI_ROOT = os.environ.get("COMFYUI_ROOT", "")
if not COMFYUI_ROOT:
    sys.exit("COMFYUI_ROOT is not set (set it to your ComfyUI root directory)")
DIT_CKPT = os.path.join(COMFYUI_ROOT, "models/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors")
FLASH_CKPT = os.path.join(COMFYUI_ROOT, "models/vae/relayvsr_flash_vae_x2_fp32.safetensors")

DTYPE_TAG = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16", torch.int8: "int8"}

# 权重张量名（见 docs/REFERENCE.md 第 4.1 节）
SPIKE_LAYER = "blocks.0.self_attn.q"


class Dumper:
    def __init__(self, out_dir: str) -> None:
        self.out_dir = out_dir
        self.manifest: list[dict] = []
        os.makedirs(out_dir, exist_ok=True)

    def add(self, name: str, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().contiguous().cpu()
        if tensor.dtype not in DTYPE_TAG:
            raise ValueError(f"{name}: unsupported dtype {tensor.dtype}")
        raw = tensor.view(torch.uint8).numpy().tobytes() if tensor.dtype == torch.int8 else _raw_bytes(tensor)
        path = os.path.join(self.out_dir, f"{name}.bin")
        with open(path, "wb") as fh:
            fh.write(raw)
        self.manifest.append(
            {"name": name, "shape": list(tensor.shape), "dtype": DTYPE_TAG[tensor.dtype], "bytes": len(raw)}
        )
        print(f"[dump] {name:24s} {DTYPE_TAG[tensor.dtype]:9s} {list(tensor.shape)}")

    def write_manifest(self) -> None:
        path = os.path.join(self.out_dir, "manifest.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.manifest, fh, indent=2)
        print(f"[dump] manifest -> {path} ({len(self.manifest)} tensors)")


def _raw_bytes(tensor: torch.Tensor) -> bytes:
    """float32/bfloat16/float16 的原始小端字节（bf16 不能直接 numpy）。"""
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.uint16).numpy().tobytes()
    return tensor.numpy().tobytes()


def case_convrot_spike(dumper: Dumper, rows: int, seed: int) -> None:
    """T1.2 用：单层 int8 convrot GEMM 的参考输出。

    同时导出 convrot=True 与 convrot=False 两份输出：
    前者是官方权重的正确口径，后者用于确认「不旋转会差多少」。
    """
    from comfy_kitchen.backends.eager.quantization import int8_linear

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(DIT_CKPT)

    w_q = sd[f"{SPIKE_LAYER}.weight"].to(device)
    w_scale = sd[f"{SPIKE_LAYER}.weight_scale"].to(device)
    bias = sd[f"{SPIKE_LAYER}.bias"].to(device)
    assert w_q.dtype == torch.int8 and w_scale.dtype == torch.float32, (w_q.dtype, w_scale.dtype)
    n, k = w_q.shape
    print(f"[dump] layer={SPIKE_LAYER} N={n} K={k} device={device}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_f32 = torch.randn(rows, k, generator=gen, dtype=torch.float32)
    x_bf16 = x_f32.to(torch.bfloat16)

    out_convrot_bf16 = int8_linear(
        x_bf16.to(device), w_q, w_scale, bias=bias, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    out_plain_bf16 = int8_linear(
        x_bf16.to(device), w_q, w_scale, bias=bias, out_dtype=torch.bfloat16, convrot=False
    )
    out_convrot_f32 = int8_linear(
        x_f32.to(device), w_q, w_scale, bias=bias, out_dtype=torch.float32, convrot=True, convrot_groupsize=256
    )

    dumper.add("x_f32", x_f32)
    dumper.add("x_bf16", x_bf16)
    dumper.add("w_q", w_q)
    dumper.add("w_scale", w_scale)
    dumper.add("bias", bias)
    dumper.add("out_convrot_bf16", out_convrot_bf16)
    dumper.add("out_plain_bf16", out_plain_bf16)
    dumper.add("out_convrot_f32", out_convrot_f32)

    diff = (out_convrot_bf16.float() - out_plain_bf16.float()).abs()
    print(f"[dump] convrot vs plain: max_abs={diff.max().item():.4f} mean_abs={diff.mean().item():.4f}")


def case_probe(_: Dumper) -> None:
    """T0.4 验收用：确认两个权重能被加载，并打印关键张量。"""
    for path in (DIT_CKPT, FLASH_CKPT):
        sd = load_file(path)
        print(f"[probe] {os.path.basename(path)}: {len(sd)} tensors")
        for key in ("blocks.0.self_attn.q.weight", "blocks.0.self_attn.q.weight_scale", "positive_conditioning"):
            if key in sd:
                print(f"[probe]   {key}: {sd[key].dtype} {tuple(sd[key].shape)}")


def case_pixel_shuffle(dumper: Dumper, seed: int) -> None:
    """T3.1 用：pixel_unshuffle / pixel_shuffle 的参考输出。

    尺寸取 RelayVSR 的真实用法：
      lq_proj_in  pixel_unshuffle(4 * upscale_factor) = pixel_unshuffle(8)，输入 [N, 3, H, W]
      Flash 残差  pixel_shuffle(16)，输入 [N, 768, h, w]（768 = 3 * 16 * 16）
    """
    import torch.nn.functional as F

    gen = torch.Generator(device="cpu").manual_seed(seed)

    x_un = torch.randn(2, 3, 64, 96, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    y_un = F.pixel_unshuffle(x_un, 8)
    dumper.add("unshuffle_x", x_un)
    dumper.add("unshuffle_y", y_un)

    x_sh = torch.randn(2, 768, 5, 7, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    y_sh = F.pixel_shuffle(x_sh, 16)
    dumper.add("shuffle_x", x_sh)
    dumper.add("shuffle_y", y_sh)

    # 互逆：pixel_shuffle(pixel_unshuffle(x, r), r) == x
    dumper.add("roundtrip_y", F.pixel_shuffle(y_un, 8))
    print(f"[dump] unshuffle {tuple(x_un.shape)} -> {tuple(y_un.shape)}")
    print(f"[dump] shuffle   {tuple(x_sh.shape)} -> {tuple(y_sh.shape)}")


def case_bicubic(dumper: Dumper, seed: int) -> None:
    """T3.2 用：bicubic 上采样的参考输出。

    Flash 解码器用 F.interpolate(lr, scale_factor=upscale_factor, mode="bicubic", align_corners=False)
    把 LQ 帧放大 2×，再与 pixel_shuffle 残差相加。lr 是 [b, 3, H, W] 的 [-1, 1] 张量。

    尺寸取奇数（9×13），让 src 坐标落进边界外，覆盖 replicate 行为。
    参考在 CUDA 上算（与 ComfyUI 实际运行环境一致）。
    """
    import torch.nn.functional as F

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_f32 = torch.rand(1, 3, 9, 13, generator=gen, dtype=torch.float32) * 2.0 - 1.0
    x_bf16 = x_f32.to(torch.bfloat16).to(device)

    y_bf16 = F.interpolate(x_bf16, scale_factor=2, mode="bicubic", align_corners=False)
    y_f32 = F.interpolate(x_f32.to(device), scale_factor=2, mode="bicubic", align_corners=False)

    dumper.add("bicubic_x_bf16", x_bf16)
    dumper.add("bicubic_y_bf16", y_bf16)
    dumper.add("bicubic_y_f32", y_f32)
    print(f"[dump] bicubic {tuple(x_bf16.shape)} -> {tuple(y_bf16.shape)} on {device}")


def case_rope(dumper: Dumper, seed: int) -> None:
    """T3.3 用：3D RoPE 频率表与 apply_rope1 的参考输出。

    覆盖两套 axes：
      DiT   head_dim=128, axes_dim=[44, 42, 42]（model.py:654-693 的 axes_dim 公式，d=128）
      Flash head_dim=64,  axes_dim=[16, 24, 24]（model_vsr.py:300）

    优先用 comfy 的真实实现（EmbedND + _apply_rope1）；import 失败才回退到逐行复现。
    """
    try:
        sys.path.insert(0, COMFYUI_ROOT)
        from comfy.ldm.flux.layers import EmbedND
        from comfy.ldm.flux.math import _apply_rope1

        source = "comfy"
    except Exception as exc:  # noqa: BLE001
        print(f"[dump] comfy import failed ({exc}), using re-implementation")
        EmbedND = None
        source = "reimpl"

    def rope_ref(pos: torch.Tensor, dim: int, theta: float) -> torch.Tensor:
        scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64)
        omega = 1.0 / (theta**scale)
        out = pos.to(torch.float32).unsqueeze(-1) * omega
        out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
        return out.reshape(*out.shape[:-1], 2, 2).to(torch.float32)

    def embed_ref(ids: torch.Tensor, axes: list[int], theta: float) -> torch.Tensor:
        return torch.cat([rope_ref(ids[..., i], axes[i], theta) for i in range(3)], dim=-3).unsqueeze(1)

    def apply_ref(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        x_ = x.to(freqs.dtype).reshape(*x.shape[:-1], -1, 1, 2)
        out = freqs[..., 0] * x_[..., 0]
        out.addcmul_(freqs[..., 1], x_[..., 1])
        return out.reshape(*x.shape).type_as(x)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device="cpu").manual_seed(seed)
    theta = 10000.0

    for tag, head_dim, axes in (("dit", 128, [44, 42, 42]), ("flash", 64, [16, 24, 24])):
        t_len, h_len, w_len = 2, 3, 4
        ids = torch.zeros((t_len, h_len, w_len, 3), dtype=torch.float32)
        ids[:, :, :, 0] = torch.linspace(0, t_len - 1, steps=t_len).reshape(-1, 1, 1)
        ids[:, :, :, 1] = torch.linspace(0, h_len - 1, steps=h_len).reshape(1, -1, 1)
        ids[:, :, :, 2] = torch.linspace(0, w_len - 1, steps=w_len).reshape(1, 1, -1)
        ids = ids.reshape(1, -1, 3).to(device)
        s = ids.shape[1]

        if source == "comfy":
            # rope_encode / grid_rope 都会 .movedim(1, 2)：(1,1,s,d/2,2,2) -> (1,s,1,d/2,2,2)
            # 不做这一步的话，freqs 的 s 会撞上 x 的 head 维，_apply_rope1 会**静默截断**到 n 个 token。
            freqs = EmbedND(dim=head_dim, theta=theta, axes_dim=axes)(ids).movedim(1, 2)
            apply = _apply_rope1
        else:
            freqs = embed_ref(ids, axes, theta).movedim(1, 2)
            apply = apply_ref

        x = torch.randn(1, s, 2, head_dim, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
        y = apply(x, freqs)

        dumper.add(f"rope_{tag}_ids", ids.squeeze(0))
        dumper.add(f"rope_{tag}_freqs", freqs.squeeze())
        dumper.add(f"rope_{tag}_x", x)
        dumper.add(f"rope_{tag}_y", y)
        print(f"[dump] rope {tag}: s={s} head_dim={head_dim} axes={axes} source={source}")


def case_time(dumper: Dumper, seed: int, rows: int = 64) -> None:
    """T3.4 用：sinusoidal time embedding / time_projection / modulate。

    t = 1000（sigma 1.0 × multiplier 1000，见 REFERENCE.md 3.3）。
    链路：sinusoidal_embedding_1d(256, t) → time_embedding(Linear+SiLU+Linear)
          → time_projection(SiLU+Linear) → unflatten(6, dim) → modulate(x, norm1, e[0], e[1])

    modulate 用纯 PyTorch 口径（comfy 在 < 16M 元素时也走这条）：
        shift + norm(x) * (1 + scale)，shift/scale 是 BF16，norm 是 LayerNorm(elementwise_affine=False)
    """
    import torch.nn as nn
    import torch.nn.functional as F

    sys.path.insert(0, COMFYUI_ROOT)
    from comfy.ldm.wan.model import sinusoidal_embedding_1d

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(DIT_CKPT)
    freq_dim, dim = 256, 3072

    def lin(x: torch.Tensor, prefix: str) -> torch.Tensor:
        w = sd[f"{prefix}.weight"].to(device=device, dtype=torch.bfloat16)
        b = sd[f"{prefix}.bias"].to(device=device, dtype=torch.bfloat16)
        return F.linear(x, w, b)

    t = torch.tensor([1000.0], device=device)
    sin_emb = sinusoidal_embedding_1d(freq_dim, t.flatten())
    dumper.add("time_sin_emb", sin_emb)

    e = sin_emb.to(torch.bfloat16)
    e = F.silu(lin(e, "time_embedding.0"))
    e = lin(e, "time_embedding.2")
    dumper.add("time_e", e)

    e0 = F.silu(e)
    e0 = lin(e0, "time_projection.1")
    e0 = e0.unflatten(1, (6, dim))
    dumper.add("time_e0", e0)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(rows, dim, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False).to(device)
    shift, scale = e0[0, 0], e0[0, 1]
    y = shift + norm(x) * (1 + scale)
    y_addcmul = torch.addcmul(shift, norm(x), 1 + scale)  # 模型实际的 modulate eager 路径
    dumper.add("mod_x", x)
    dumper.add("mod_y", y)
    dumper.add("mod_y_addcmul", y_addcmul)
    dumper.add("mod_shift", shift)
    dumper.add("mod_scale", scale)
    print(f"[dump] time: sin_emb{tuple(sin_emb.shape)} e{tuple(e.shape)} e0{tuple(e0.shape)} mod{tuple(y.shape)}")


def case_patch(dumper: Dumper, seed: int) -> None:
    """T3.5 用：patch_embedding（Conv3d 48→3072, k=(1,2,2), s=(1,2,2)）与 unpatchify。

    patch_embedding 在 comfy 里是 FP32 计算（model_vsr.py:144 的 `.float()`，权重从 BF16 cast 到 FP32），
    所以参考也用 FP32；unpatchify 是纯重排（model.py:727-750）。
    """
    import torch.nn as nn

    # PyTorch 的 cuDNN conv 默认开 TF32（10 位尾数），会让参考值本身只有 ~2e-4 的相对精度。
    # 本实现用 cuBLASLt CUBLAS_COMPUTE_32F（完整 FP32），所以对拍时关掉 TF32，
    # 否则差异反映的是 TF32 的损失而不是实现正确性。
    torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(DIT_CKPT)
    dim, in_ch = 3072, 48

    conv = nn.Conv3d(in_ch, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2)).to(device)
    with torch.no_grad():
        conv.weight.copy_(sd["patch_embedding.weight"].to(device=device, dtype=torch.float32))
        conv.bias.copy_(sd["patch_embedding.bias"].to(device=device, dtype=torch.float32))

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(1, in_ch, 2, 8, 12, generator=gen, dtype=torch.float32).to(device)
    with torch.no_grad():
        y = conv(x).flatten(2).transpose(1, 2)  # [1, 2*4*6, 3072] = [1, 48, 3072]

    dumper.add("patch_x", x)
    dumper.add("patch_w", sd["patch_embedding.weight"].reshape(dim, -1).to(torch.float32))
    dumper.add("patch_b", sd["patch_embedding.bias"].to(torch.float32))
    dumper.add("patch_y", y)

    # unpatchify：输入 [b, L, 192]，L = f*h*w
    f_len, hp, wp = 2, 4, 6
    head_out = torch.randn(1, f_len * hp * wp, in_ch * 4, generator=gen, dtype=torch.float32).to(torch.bfloat16)
    u = head_out.view(1, f_len, hp, wp, 1, 2, 2, in_ch)
    u = torch.einsum("bfhwpqrc->bcfphqwr", u)
    u = u.reshape(1, in_ch, f_len, hp * 2, wp * 2)
    dumper.add("unpatch_x", head_out)
    dumper.add("unpatch_y", u)
    print(f"[dump] patch {tuple(x.shape)} -> {tuple(y.shape)}; unpatch {tuple(head_out.shape)} -> {tuple(u.shape)}")


def case_lq_proj(dumper: Dumper, seed: int) -> None:
    """T3.6 用：lq_proj_in 整段算子链。

    comfy 全程 FP32（lq_pixels 是 IMAGE float32，权重从 BF16 cast 到 FP32）。
    链路：pixel_unshuffle(8) → conv1(1×1) → RMSNorm(768) over channel + SiLU
          → conv2(3×3, s2, p1) → flatten + transpose → RMSNorm(3072) + SiLU → linear

    注意 conv2 之后的 `flatten(2).transpose(1,2)` 展平成 [n*hw, 3072] 时，
    行顺序与「gather 成 patch 序列再 GEMM」的 row 顺序一致，所以 C++ 侧不需要额外转置。
    """
    import torch.nn as nn
    import torch.nn.functional as F

    torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(DIT_CKPT)

    def w(name: str) -> torch.Tensor:
        return sd[name].to(device=device, dtype=torch.float32)

    conv1 = nn.Conv2d(192, 768, 1).to(device)
    conv2 = nn.Conv2d(768, 3072, 3, stride=2, padding=1).to(device)
    linear = nn.Linear(3072, 3072).to(device)
    with torch.no_grad():
        conv1.weight.copy_(w("lq_proj_in.conv1.weight"))
        conv1.bias.copy_(w("lq_proj_in.conv1.bias"))
        conv2.weight.copy_(w("lq_proj_in.conv2.weight"))
        conv2.bias.copy_(w("lq_proj_in.conv2.bias"))
        linear.weight.copy_(w("lq_proj_in.linear.weight"))
        linear.bias.copy_(w("lq_proj_in.linear.bias"))
    norm1_w = w("lq_proj_in.norm1.weight")
    norm2_w = w("lq_proj_in.norm2.weight")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    # 尺寸取真实比例：H/8 × W/8 必须让 conv1 的 batched GEMM 的 n 维（= hu*wu）满足
    # cuBLASLt 的对齐要求（8 的倍数）。16×64 → hu=2, wu=8 → hw=16。
    # 真实 720p 是 hu=84, wu=152 → hw=12768，同样是 8 的倍数。
    b, f_len, c, h, w_ = 1, 2, 3, 16, 64
    video = torch.randn(b, c, f_len, h, w_, generator=gen, dtype=torch.float32).to(device)

    with torch.no_grad():
        x = video.movedim(2, 1).reshape(b * f_len, c, h, w_)
        x = F.pixel_unshuffle(x, 8)
        dumper.add("lq_unshuffled", x)
        x = conv1(x)
        dumper.add("lq_conv1_out", x)
        x = F.silu(F.rms_norm(x.movedim(1, -1), (768,), norm1_w, 1e-6)).movedim(-1, 1)
        dumper.add("lq_norm1_out", x)
        x = conv2(x)
        dumper.add("lq_conv2_out", x)
        x = x.flatten(2).transpose(1, 2)
        x = F.silu(F.rms_norm(x, (3072,), norm2_w, 1e-6))
        dumper.add("lq_norm2_out", x)
        y = linear(x).view(b, -1, 3072)

    dumper.add("lq_video", video)
    dumper.add("lq_conv1_w", w("lq_proj_in.conv1.weight").reshape(768, 192))
    dumper.add("lq_conv1_b", w("lq_proj_in.conv1.bias"))
    dumper.add("lq_norm1_w", norm1_w)
    dumper.add("lq_conv2_w", w("lq_proj_in.conv2.weight").reshape(3072, -1))
    dumper.add("lq_conv2_b", w("lq_proj_in.conv2.bias"))
    dumper.add("lq_norm2_w", norm2_w)
    dumper.add("lq_linear_w", w("lq_proj_in.linear.weight"))
    dumper.add("lq_linear_b", w("lq_proj_in.linear.bias"))
    dumper.add("lq_y", y)
    print(f"[dump] lq_proj: video{tuple(video.shape)} -> y{tuple(y.shape)}")


def case_flash_encoders(dumper: Dumper, seed: int) -> None:
    """T3.7 用：lr_encoder / condition_encoder。

    全程 BF16（本实现把 Flash 的 F32 权重转成 BF16，见 T2.3）。
    **Flash 的 RMSNorm eps 是 1e-5**（model_vsr.py:289），不是 lq_proj_in 的 1e-6。

    lr_encoder：Conv(3→64, 3×3 s2 p1)+SiLU → Conv(64→128)+SiLU → Conv(128→128)+SiLU
                → Conv(128→512, 1×1) → flatten+transpose → RMSNorm(512)
    condition_encoder：Conv(48→512, 1×1) → flatten+transpose → RMSNorm(512)
    """
    import torch.nn.functional as F

    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(FLASH_CKPT)

    def w(name: str) -> torch.Tensor:
        return sd[name].to(device=device, dtype=torch.bfloat16)

    def conv3x3_s2(x: torch.Tensor, prefix: str) -> torch.Tensor:
        return F.conv2d(x, w(f"{prefix}.weight"), w(f"{prefix}.bias"), stride=2, padding=1)

    gen = torch.Generator(device="cpu").manual_seed(seed)

    # --- lr_encoder ---
    lr = torch.randn(1, 3, 32, 48, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    dumper.add("lr_x", lr)
    x = F.silu(conv3x3_s2(lr, "lr_encoder.layers.0"))
    dumper.add("lr_l0", x)
    x = F.silu(conv3x3_s2(x, "lr_encoder.layers.2"))
    dumper.add("lr_l2", x)
    x = F.silu(conv3x3_s2(x, "lr_encoder.layers.4"))
    dumper.add("lr_l4", x)
    x = F.conv2d(x, w("lr_encoder.layers.6.weight"), w("lr_encoder.layers.6.bias"))
    dumper.add("lr_l6", x)
    y = F.rms_norm(x.flatten(2).transpose(1, 2), (512,), w("lr_encoder.norm.weight"), 1e-5)
    dumper.add("lr_y", y)

    for tag in ("layers.0", "layers.2", "layers.4"):
        key = tag.replace(".", "_")
        dumper.add(f"lr_w_{key}", w(f"lr_encoder.{tag}.weight").reshape(sd[f"lr_encoder.{tag}.weight"].shape[0], -1))
        dumper.add(f"lr_b_{key}", w(f"lr_encoder.{tag}.bias"))
    dumper.add("lr_w_layers_6", w("lr_encoder.layers.6.weight").reshape(512, 128))
    dumper.add("lr_b_layers_6", w("lr_encoder.layers.6.bias"))
    dumper.add("lr_norm_w", w("lr_encoder.norm.weight"))

    # --- condition_encoder ---
    lat = torch.randn(1, 48, 4, 6, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    dumper.add("cond_x", lat)
    c = F.conv2d(lat, w("condition_encoder.projection.weight"), w("condition_encoder.projection.bias"))
    dumper.add("cond_proj", c)
    c = F.rms_norm(c.flatten(2).transpose(1, 2), (512,), w("condition_encoder.norm.weight"), 1e-5)
    dumper.add("cond_y", c)
    dumper.add("cond_w", w("condition_encoder.projection.weight").reshape(512, 48))
    dumper.add("cond_b", w("condition_encoder.projection.bias"))
    dumper.add("cond_norm_w", w("condition_encoder.norm.weight"))
    print(f"[dump] lr_encoder {tuple(lr.shape)} -> {tuple(y.shape)}; condition_encoder {tuple(lat.shape)} -> {tuple(c.shape)}")


def case_window_attn(dumper: Dumper, seed: int) -> None:
    """T4.1 用：comfy_kitchen.window_attention 的逐项覆盖。

    与模型调用完全相同的入口（DiT / Flash 都走它）：
        comfy_kitchen.window_attention(q, k, v, windows, temporal_window=..., clamp=...)

    形状约定：q [B, Tq, H, W, NH, D]，k/v [B, Tk, H, W, KVH, D]，输出同 q 形。
    覆盖：GQA（含 group=1/2/4）、clamp=true/false、Tq<Tk 的多 key 平面 + temporal_window 截断、
          逐平面窗口（Flash video 形态）、窗口被边界截断、窗口大于网格（clamp 夹到网格）、batch>1。
    """
    import comfy_kitchen

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # name, B, Tq, Tk, H, W, NH, KVH, D, windows, temporal_window, clamp
    configs = [
        ("wa_gqa_clamp", 1, 1, 1, 7, 9, 4, 2, 64, [3, 5], 1, True),
        ("wa_dit_like", 1, 2, 5, 8, 10, 2, 2, 128, [5, 7], 4, True),
        ("wa_dit_tail", 1, 3, 4, 5, 6, 2, 2, 128, [4, 4], 2, True),
        ("wa_flash_cond", 1, 1, 1, 6, 6, 4, 1, 64, [4, 4], None, False),
        ("wa_flash_video", 1, 1, 4, 6, 6, 4, 2, 64, [[4, 4], [4, 4], [2, 2], [2, 2]], None, False),
        ("wa_cut_window", 1, 1, 1, 4, 5, 2, 1, 64, [6, 8], 1, False),
        ("wa_window_gt_grid", 1, 1, 1, 4, 5, 2, 1, 64, [10, 10], 1, True),
        ("wa_batch2", 2, 2, 3, 4, 4, 2, 2, 64, [3, 3], 2, True),
    ]

    for name, b, tq, tk, h, w, nh, kvh, d, windows, tw, clamp in configs:
        q = torch.randn(b, tq, h, w, nh, d, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
        k = torch.randn(b, tk, h, w, kvh, d, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
        v = torch.randn(b, tk, h, w, kvh, d, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
        out = comfy_kitchen.window_attention(q, k, v, windows, temporal_window=tw, clamp=clamp)
        dumper.add(f"{name}_q", q)
        dumper.add(f"{name}_k", k)
        dumper.add(f"{name}_v", v)
        dumper.add(f"{name}_out", out)
        print(f"[dump] {name}: q{tuple(q.shape)} k{tuple(k.shape)} windows={windows} tw={tw} clamp={clamp}")


def case_window_attn_calls(dumper: Dumper, seed: int) -> None:
    """T4.2 用：三处窗口注意力调用点的真实形状对拍（golden 1216×672）。

    尺寸：latent = ceil(672/16)*2 × ceil(1216/16)*2 = 84×152（Flash 网格），
          DiT patch 网格 = latent/2 = 42×76。
      DiT   NH=24, D=128, window (22,40), temporal_window=4, clamp=True
      Flash NH=8, KVH=2, D=64, grid 84×152
            condition: window (48,48), clamp=False, Tq=Tk=1
            video    : 4 平面窗口 [(48,48),(48,48),(24,24),(24,24)], clamp=False, Tq=1, Tk=4

    输入是随机张量（不加载权重），但形状 / reshape / RoPE / 窗口参数与 model_vsr.py 一致：
      dit_chunk : Tq=Tk=2（无 past）
      dit_past  : Tq=2, Tk=5（前 3 平面是「已旋转 + 反量化」的 cache 占位，后 2 平面当前 chunk）
      fcond     : q、k 都用 t=0 的 freqs 旋转（condition() 里 q 与 key_norm 后的 k 同一份 freqs）
      fvid      : keys = [cond0(t=0), cond1(t=0), rotate(past, t=-1), rotate(cur, t=0)]
                  （条件 K 在 condition() 里已旋转；history K 存的是未旋转的，用时才用 freqs_past 旋转）

    dump 的是 pre-RoPE 的 q/k + freqs，C++ 侧自己做 apply_rope1 → window_attention_naive。
    """
    import comfy_kitchen

    sys.path.insert(0, COMFYUI_ROOT)
    from comfy.ldm.flux.layers import EmbedND
    from comfy.ldm.flux.math import _apply_rope1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device="cpu").manual_seed(seed)

    DIT_H, DIT_W, DIT_NH, DIT_D = 42, 76, 24, 128
    FL_H, FL_W, FL_NH, FL_KVH, FL_D = 84, 152, 8, 2, 64
    DIT_AXES, FL_AXES = [44, 42, 42], [16, 24, 24]

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)

    dit_emb = EmbedND(dim=DIT_D, theta=10000.0, axes_dim=DIT_AXES)
    fl_emb = EmbedND(dim=FL_D, theta=10000.0, axes_dim=FL_AXES)

    def dit_freqs(frames):
        ids = torch.zeros((frames, DIT_H, DIT_W, 3), device=device, dtype=torch.float32)
        ids[..., 0] = torch.arange(frames, device=device, dtype=torch.float32).reshape(-1, 1, 1)
        ids[..., 1] = torch.arange(DIT_H, device=device, dtype=torch.float32).reshape(1, -1, 1)
        ids[..., 2] = torch.arange(DIT_W, device=device, dtype=torch.float32).reshape(1, 1, -1)
        return dit_emb(ids.reshape(1, -1, 3)).movedim(1, 2)  # [1, s, 1, 64, 2, 2]

    def fl_freqs(t):
        ids = torch.zeros((FL_H, FL_W, 3), device=device, dtype=torch.float32)
        ids[..., 0] = float(t)
        ids[..., 1] = torch.arange(FL_H, device=device, dtype=torch.float32)[:, None]
        ids[..., 2] = torch.arange(FL_W, device=device, dtype=torch.float32)[None]
        return fl_emb(ids.reshape(1, -1, 3)).movedim(1, 2)  # [1, s, 1, 32, 2, 2]

    dtok = DIT_H * DIT_W
    # ---------------- 1) DiT chunk: Tq = Tk = 2 ----------------
    tq = 2
    df1 = dit_freqs(tq)
    q = rand(1, tq * dtok, DIT_NH, DIT_D)
    k = rand(1, tq * dtok, DIT_NH, DIT_D)
    v = rand(1, tq * dtok, DIT_NH, DIT_D)
    g = (1, tq, DIT_H, DIT_W, DIT_NH, DIT_D)
    out = comfy_kitchen.window_attention(
        _apply_rope1(q, df1).view(g), _apply_rope1(k, df1).view(g), v.view(g),
        (22, 40), temporal_window=4, clamp=True)
    dumper.add("dit_chunk_q_pre", q.view(g))
    dumper.add("dit_chunk_k_pre", k.view(g))
    dumper.add("dit_chunk_v", v.view(g))
    dumper.add("dit_chunk_freqs", df1.squeeze())
    dumper.add("dit_chunk_out", out)

    # ---------------- 2) DiT past + chunk: Tq = 2, Tk = 5 (past 3) ----------------
    tq, past = 2, 3
    tk = past + tq
    df2 = dit_freqs(tq)
    q2 = rand(1, tq * dtok, DIT_NH, DIT_D)
    kpast = rand(1, past * dtok, DIT_NH, DIT_D)
    kcur = rand(1, tq * dtok, DIT_NH, DIT_D)
    v2 = rand(1, tk * dtok, DIT_NH, DIT_D)
    k_all = torch.cat([kpast.view(1, past, DIT_H, DIT_W, DIT_NH, DIT_D),
                       _apply_rope1(kcur, df2).view(1, tq, DIT_H, DIT_W, DIT_NH, DIT_D)], dim=1)
    out2 = comfy_kitchen.window_attention(
        _apply_rope1(q2, df2).view(1, tq, DIT_H, DIT_W, DIT_NH, DIT_D), k_all,
        v2.view(1, tk, DIT_H, DIT_W, DIT_NH, DIT_D), (22, 40), temporal_window=4, clamp=True)
    dumper.add("dit_past_q_pre", q2.view(1, tq, DIT_H, DIT_W, DIT_NH, DIT_D))
    dumper.add("dit_past_kpast", kpast.view(1, past, DIT_H, DIT_W, DIT_NH, DIT_D))
    dumper.add("dit_past_kcur_pre", kcur.view(1, tq, DIT_H, DIT_W, DIT_NH, DIT_D))
    dumper.add("dit_past_v", v2.view(1, tk, DIT_H, DIT_W, DIT_NH, DIT_D))
    dumper.add("dit_past_freqs", df2.squeeze())
    dumper.add("dit_past_out", out2)

    # ---------------- 3) Flash condition: Tq = Tk = 1, window 48x48, clamp=False ----------------
    ftok = FL_H * FL_W
    f0 = fl_freqs(0)
    fq = rand(1, ftok, FL_NH, FL_D)
    fk = rand(1, ftok, FL_KVH, FL_D)
    fv = rand(1, ftok, FL_KVH, FL_D)
    fg = (1, 1, FL_H, FL_W, FL_NH, FL_D)
    kg = (1, 1, FL_H, FL_W, FL_KVH, FL_D)
    fout = comfy_kitchen.window_attention(
        _apply_rope1(fq, f0).view(fg), _apply_rope1(fk, f0).view(kg), fv.view(kg), (48, 48), clamp=False)
    dumper.add("fcond_q_pre", fq.view(fg))
    dumper.add("fcond_k_pre", fk.view(kg))
    dumper.add("fcond_v", fv.view(kg))
    dumper.add("fcond_freqs", f0.squeeze())
    dumper.add("fcond_out", fout)

    # ---------------- 4) Flash video: 4 planes, [48,48]x2 + [24,24]x2, clamp=False ----------------
    fp = fl_freqs(-1)
    vq = rand(1, ftok, FL_NH, FL_D)
    k_cond0, k_cond1 = rand(1, 1, FL_H, FL_W, FL_KVH, FL_D), rand(1, 1, FL_H, FL_W, FL_KVH, FL_D)
    k_past_pre, k_cur_pre = rand(1, ftok, FL_KVH, FL_D), rand(1, ftok, FL_KVH, FL_D)
    v_cond0, v_cond1 = rand(1, 1, FL_H, FL_W, FL_KVH, FL_D), rand(1, 1, FL_H, FL_W, FL_KVH, FL_D)
    v_past, v_cur = rand(1, 1, FL_H, FL_W, FL_KVH, FL_D), rand(1, 1, FL_H, FL_W, FL_KVH, FL_D)
    keys = torch.cat([k_cond0, k_cond1,
                      _apply_rope1(k_past_pre, fp).view(kg),
                      _apply_rope1(k_cur_pre, f0).view(kg)], dim=1)
    values = torch.cat([v_cond0, v_cond1, v_past, v_cur], dim=1)
    vout = comfy_kitchen.window_attention(
        _apply_rope1(vq, f0).view(fg), keys, values,
        [(48, 48), (48, 48), (24, 24), (24, 24)], clamp=False)
    dumper.add("fvid_q_pre", vq.view(fg))
    dumper.add("fvid_k_cond0", k_cond0)
    dumper.add("fvid_k_cond1", k_cond1)
    dumper.add("fvid_k_past_pre", k_past_pre.view(kg))
    dumper.add("fvid_k_cur_pre", k_cur_pre.view(kg))
    dumper.add("fvid_v_cond0", v_cond0)
    dumper.add("fvid_v_cond1", v_cond1)
    dumper.add("fvid_v_past", v_past)
    dumper.add("fvid_v_cur", v_cur)
    dumper.add("fvid_freqs", f0.squeeze())
    dumper.add("fvid_freqs_past", fp.squeeze())
    dumper.add("fvid_out", vout)

    print(f"[dump] window_attn_calls: DiT 42x76 (chunk Tq=Tk=2, past Tq=2/Tk=5); "
          f"Flash 84x152 condition (48x48), video (4 planes mixed windows)")


def case_flash_condition(dumper: Dumper, seed: int) -> None:
    """T5.1 用：Flash condition 路径（prepare_condition，10 层 K/V）。

    直接实例化 ComfyUI 的 RelayFlash 模块（BF16 权重 = checkpoint F32 转 BF16，
    与 T2.3 的 C++ 侧一致），按 model_vsr.prepare_condition 的流程跑：
      x = condition_encoder(latent) + condition_type_embedding
      for block in backbone.blocks: x, kv = block.condition(x, freqs, H, W)
    尺寸取 golden 的 latent 84×152（输入 1216×672）。
    """
    import comfy.ops as comfy_ops
    from comfy.ldm.wan.model_vsr import RelayFlash

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(FLASH_CKPT)
    model = RelayFlash(upscale_factor=2, device=device, dtype=torch.bfloat16)
    state = {k: v.to(torch.bfloat16) for k, v in sd.items() if not k.startswith("condition_rgb_projection.")}
    model.load_state_dict(state, strict=True)
    model.eval()

    h, w = 84, 152
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn(1, 48, h, w, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    freqs = model.grid_rope(0, h, w, device)

    with torch.no_grad():
        enc = model.condition_encoder(latent)
        x = enc + comfy_ops.cast_to_input(model.condition_type_embedding, latent)
        dumper.add("fc_latent", latent)
        dumper.add("fc_freqs", freqs.squeeze())
        dumper.add("fc_enc", enc)   # 仅调试参考；C++ 侧没有暴露 type-embedding 之前的中间量
        dumper.add("fc_x0", x)

        # block0 的 q（attention_norm → query → RoPE）：确定性前段，单独对拍
        b0 = model.backbone.blocks[0]
        xn = b0.attention_norm(x)
        q0, _, _ = b0.attention.project(xn, b0.attention.condition_key, b0.attention.condition_value, freqs)
        dumper.add("fc_b0_q", q0.view(1, 1, h, w, b0.attention.num_heads, b0.attention.head_dim))

        for i, block in enumerate(model.backbone.blocks):
            x, kv = block.condition(x, freqs, h, w)
            dumper.add(f"fc_k{i}", kv[0])
            dumper.add(f"fc_v{i}", kv[1])
        dumper.add("fc_xfinal", x)
    print(f"[dump] flash_condition: latent {tuple(latent.shape)} -> 10 blocks, "
          f"k/v {model.backbone.blocks[0].attention.kv_groups}x{model.backbone.blocks[0].attention.head_dim} "
          f"x {tuple(x.shape)}")


def case_flash_video(dumper: Dumper, seed: int) -> None:
    """T5.2 用：Flash video 路径 + history（decode_frame 逐帧）。

    decode_frame 的 block 栈部分（model_vsr.py:318-333）：
      x = lr_encoder(lr) + video_type_embedding
      for block, cond, past in zip(blocks, condition, history):
          x, kv = block.video(x, freqs, freqs_past, h, w, cond, past)
      （spatial_head / residual / bicubic 属于 T5.3，不在本用例）
    3 帧：frame0 无 past（3 平面），frame1/2 有 past（4 平面）。
    两个 keyframe latent 的 prepare_condition 10 层 (k, v) 也一并 dump（隔离 video 路径对拍用）。
    """
    import comfy.ops as comfy_ops
    from comfy.ldm.wan.model_vsr import RelayFlash

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(FLASH_CKPT)
    model = RelayFlash(upscale_factor=2, device=device, dtype=torch.bfloat16)
    state = {k: v.to(torch.bfloat16) for k, v in sd.items() if not k.startswith("condition_rgb_projection.")}
    model.load_state_dict(state, strict=True)
    model.eval()

    h, w = 84, 152
    lr_h, lr_w = h * 8, w * 8
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latent_s = torch.randn(1, 48, h, w, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    latent_e = torch.randn(1, 48, h, w, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    lrs = [(torch.rand(1, 3, lr_h, lr_w, generator=gen, dtype=torch.float32) * 2 - 1).to(torch.bfloat16).to(device)
           for _ in range(3)]
    freqs = model.grid_rope(0, h, w, device)
    freqs_past = model.grid_rope(-1, h, w, device)

    with torch.no_grad():
        cs = model.prepare_condition(latent_s, freqs)
        ce = model.prepare_condition(latent_e, freqs)
        condition = list(zip(cs, ce))
        dumper.add("fv_latent_start", latent_s)
        dumper.add("fv_latent_end", latent_e)
        dumper.add("fv_freqs", freqs.squeeze())
        dumper.add("fv_freqs_past", freqs_past.squeeze())
        for i in range(len(cs)):
            dumper.add(f"fv_cond_s_k{i}", cs[i][0])
            dumper.add(f"fv_cond_s_v{i}", cs[i][1])
            dumper.add(f"fv_cond_e_k{i}", ce[i][0])
            dumper.add(f"fv_cond_e_v{i}", ce[i][1])

        history = [None] * len(model.backbone.blocks)
        for i, lr in enumerate(lrs):
            dumper.add(f"fv_lr{i}", lr)
            x = model.lr_encoder(lr.to(torch.bfloat16))
            x = x + comfy_ops.cast_to_input(model.video_type_embedding, x)
            dumper.add(f"fv_enc{i}", x)
            nxt = []
            for blk, cond, past in zip(model.backbone.blocks, condition, history):
                x, kv = blk.video(x, freqs, freqs_past, h, w, cond, past)
                nxt.append(kv)
            history = nxt
            dumper.add(f"fv_x{i}", x)
            for j, (kk, vv) in enumerate(history):
                dumper.add(f"fv_hk{i}_{j}", kk)
                dumper.add(f"fv_hv{i}_{j}", vv)
    print(f"[dump] flash_video: 3 frames lr {lr_h}x{lr_w}, cond 2x10 layers, history 10 layers/frame")


def case_flash_finish(dumper: Dumper, seed: int) -> None:
    """T5.3 用：decode_frame 完整输出（spatial_head → residual_projection → pixel_shuffle(16) → detail → + bicubic(lr)）。

    1 帧（首帧，无 past）。参考直接取 ComfyUI `RelayFlash.decode_frame` 的返回值
    （detail=1.0 与 detail=0.5 各一份），并 dump 该帧的 block 栈输出 x（finish_frame 的输入）。
    """
    import comfy.ops as comfy_ops
    from comfy.ldm.wan.model_vsr import RelayFlash

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(FLASH_CKPT)
    model = RelayFlash(upscale_factor=2, device=device, dtype=torch.bfloat16)
    state = {k: v.to(torch.bfloat16) for k, v in sd.items() if not k.startswith("condition_rgb_projection.")}
    model.load_state_dict(state, strict=True)
    model.eval()

    h, w = 84, 152
    lr_h, lr_w = h * 8, w * 8
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latent_s = torch.randn(1, 48, h, w, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    latent_e = torch.randn(1, 48, h, w, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    lr = (torch.rand(1, 3, lr_h, lr_w, generator=gen, dtype=torch.float32) * 2 - 1).to(torch.bfloat16).to(device)
    freqs = model.grid_rope(0, h, w, device)
    freqs_past = model.grid_rope(-1, h, w, device)
    nblocks = len(model.backbone.blocks)
    nohist = [None] * nblocks

    with torch.no_grad():
        cs = model.prepare_condition(latent_s, freqs)
        ce = model.prepare_condition(latent_e, freqs)
        cond = list(zip(cs, ce))
        # x：block 栈输出（手工镜像 decode_frame 的 block 部分）
        x = model.lr_encoder(lr.to(torch.bfloat16))
        x = x + comfy_ops.cast_to_input(model.video_type_embedding, x)
        for blk, c_, past in zip(model.backbone.blocks, cond, nohist):
            x, _ = blk.video(x, freqs, freqs_past, h, w, c_, past)
        dumper.add("ff_x", x)
        dumper.add("ff_lr", lr)
        dec1, _ = model.decode_frame(lr, torch.bfloat16, freqs, freqs_past, cond, [None] * nblocks, 1.0)
        dec05, _ = model.decode_frame(lr, torch.bfloat16, freqs, freqs_past, cond, [None] * nblocks, 0.5)
        dumper.add("ff_dec1", dec1)
        dumper.add("ff_dec05", dec05)
    print(f"[dump] flash_finish: lr {lr_h}x{lr_w} -> decoded {tuple(dec1.shape)} (detail 1.0 / 0.5)")


def case_flash_decode(dumper: Dumper, seed: int) -> None:
    """T5.4 用：RelayFlash.decode 的完整窗口/帧循环（多窗口 + pad/crop + 首末帧）。

    主用例 31 帧 → keyframes [0,15,30] → 2 个窗口：
      w0 (0,15) 写 0..15（16 帧）；w1 (15,30) 跳过共享帧 15，写 16..30。
    lq 120×184 不是 latent 尺寸整数倍 → replicate pad 到 128×192，decoded 再 crop 回 240×368。
    边界用例 1 帧：keyframes=[0] → zip(kf, kf[1:] or kf) → 单窗口 (0,0) 写第 0 帧。
    """
    from comfy.ldm.wan.model_vsr import RelayFlash, relay_keyframes, relay_latent_size

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(FLASH_CKPT)
    model = RelayFlash(upscale_factor=2, device=device, dtype=torch.bfloat16)
    state = {k: v.to(torch.bfloat16) for k, v in sd.items() if not k.startswith("condition_rgb_projection.")}
    model.load_state_dict(state, strict=True)
    model.eval()

    lq_h, lq_w = 120, 184
    kh = relay_latent_size(lq_h, lq_w, model.latent_stride)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for prefix, frames in (("fd", 31), ("fd1", 1)):
        nk = len(relay_keyframes(frames))
        x = torch.randn(1, 48, nk, kh[0], kh[1], generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
        lq = torch.rand(frames, lq_h, lq_w, 3, generator=gen, dtype=torch.float32)
        with torch.no_grad():
            out = model.decode(x, lq, detail=1.0)
        dumper.add(prefix + "_latent", x)
        dumper.add(prefix + "_lq", lq)
        dumper.add(prefix + "_out", out)
        print(f"[dump] flash_decode {prefix}: frames={frames} kf={relay_keyframes(frames)} "
              f"latent={tuple(x.shape)} out={tuple(out.shape)}")


def case_flash_e2e(dumper: Dumper, seed: int) -> None:
    """T5.5 用：真实尺寸端到端对拍（latent 84×152 → 输出 1344×2432）。

    主用例 fe：31 帧（keyframes [0,15,30] → 2 窗口，跨窗口），lq 672×1216（= latent×8，无 pad）；
    边界用例 fe1：1 帧。
    参考 = ComfyUI RelayFlash.decode 的返回值（FP32 [1,3,F,1344,2432] in [0,1]）。
    """
    from comfy.ldm.wan.model_vsr import RelayFlash, relay_keyframes

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sd = load_file(FLASH_CKPT)
    model = RelayFlash(upscale_factor=2, device=device, dtype=torch.bfloat16)
    state = {k: v.to(torch.bfloat16) for k, v in sd.items() if not k.startswith("condition_rgb_projection.")}
    model.load_state_dict(state, strict=True)
    model.eval()

    h, w = 84, 152
    lq_h, lq_w = h * 8, w * 8
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for prefix, frames in (("fe", 31), ("fe1", 1)):
        nk = len(relay_keyframes(frames))
        x = torch.randn(1, 48, nk, h, w, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
        lq = torch.rand(frames, lq_h, lq_w, 3, generator=gen, dtype=torch.float32)
        with torch.no_grad():
            out = model.decode(x, lq, detail=1.0)
        dumper.add(prefix + "_latent", x)
        dumper.add(prefix + "_lq", lq)
        dumper.add(prefix + "_out", out)
        print(f"[dump] flash_e2e {prefix}: frames={frames} kf={relay_keyframes(frames)} "
              f"latent={tuple(x.shape)} out={tuple(out.shape)}")


def case_dit_block(dumper: Dumper, seed: int) -> None:
    """T6.1 用：Wan DiT 单层 block（RelayVSRAttentionBlock）前向。

    用 ComfyUI 的加载器加载 int8 convrot DiT（真实量化权重），取 blocks[0]：
      x       [1, s, 3072]  s = 2*42*76 = 6384（720p patch 网格，2 帧）
      e0      time_projection(t=1000) → [1,1,6,3072] → 存成 [1,6,3072]
      freqs   dm.rope_encode(2, 84, 152) → squeeze → [s, 64, 2, 2] fp32
      context [1, 512, 3072] 随机
    参考 = block.forward 的返回值；另 dump 手工镜像的中间量（modulate1 / 自注意力 / norm3 / cross / ffn）。
    """
    import comfy.sd
    import comfy.model_management as mm
    from comfy.ldm.wan.model import sinusoidal_embedding_1d, modulate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = comfy.sd.load_diffusion_model(DIT_CKPT)
    dm = mp.model.diffusion_model
    frames, h, w = 2, 42, 76
    s = frames * h * w
    dim = dm.dim
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(1, s, dim, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    context = torch.randn(1, dm.text_len, dim, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)
    t = torch.full((1,), 1000.0)

    with torch.no_grad():
        e = dm.time_embedding(sinusoidal_embedding_1d(dm.freq_dim, t.flatten()).to(dtype=torch.bfloat16).to(device))
        e = e.reshape(t.shape[0], -1, e.shape[-1])
        e0 = dm.time_projection(e).unflatten(2, (6, dim))
        freqs = dm.rope_encode(frames, h * 2, w * 2, device=device, dtype=torch.bfloat16)

        b0 = dm.blocks[0]
        e_t = (mm.cast_to(b0.modulation, dtype=x.dtype, device=x.device).unsqueeze(0) + e0).unbind(2)
        x_mod1 = modulate(x, b0.norm1, e_t[0], e_t[1])
        sa = b0.self_attn(x_mod1, freqs, None, 0, False, transformer_options={"grid_sizes": (frames, h, w)})
        x1 = x.clone()
        x1.addcmul_(sa, e_t[2])
        n3 = b0.norm3(x1)
        ca = b0.cross_attn(n3, context, transformer_options={})
        x2 = x1.clone()
        x2.add_(ca)
        x_mod2 = modulate(x2, b0.norm2, e_t[3], e_t[4])
        ff = b0.ffn(x_mod2)
        x3 = x2.clone()
        x3.addcmul_(ff, e_t[5])
        xc = x.clone()
        out = b0(xc, e0, freqs, context, None, 0, False, transformer_options={"grid_sizes": (frames, h, w)})
        print("[dump] dit_block mirror vs module: max_abs", (out.float() - x3.float()).abs().max().item())
        dumper.add("db_x", x)
        dumper.add("db_e0", e0.reshape(1, 6, dim))
        dumper.add("db_freqs", freqs.squeeze())
        dumper.add("db_context", context)
        dumper.add("db_x_mod1", x_mod1)
        dumper.add("db_sa", sa)
        dumper.add("db_n3", n3)
        dumper.add("db_ca", ca)
        dumper.add("db_x_mod2", x_mod2)
        dumper.add("db_ff", ff)
        dumper.add("db_out", out)
    print(f"[dump] dit_block: frames={frames} grid {h}x{w} s={s} dim={dim} context {tuple(context.shape)}")


def case_dit_cache(dumper: Dumper, seed: int) -> None:
    """T6.2 用：DiT block0 跨 chunk K/V cache（int8 + 每行 scale）。

    小网格 h=6,w=10（tokens=60）跑 6 个变长 chunk：长度 [1,1,3,2,1,1]、共 9 帧：
      past 依次 0,1,2,3,3,3；new=min(frames,3) 依次 1,1,3,2,1,1；
      old=min(past,3-new) 依次 0,1,0,1,2,2。
    覆盖 past 读 0/1/2/3、new=1/2/3、old=0/1/2；每个 chunk：
      x/freqs 为输入，参考 = 真实 block0（cache 为上游同款 int8/bf16 布局）；
      另 dump sa（self_attn 输出）与每个 chunk 结束后的 cache（全槽位，未写 = 0）。
    再附一个小尺寸 synthetic store 用例：零行（tiny clamp）与 round-half-even（0.5/2.5/126.5）。
    """
    import comfy.sd
    import comfy.model_management as mm
    from comfy.ldm.wan.model import sinusoidal_embedding_1d, modulate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = comfy.sd.load_diffusion_model(DIT_CKPT)
    dm = mp.model.diffusion_model
    h, w = 6, 10
    tokens = h * w
    dim = dm.dim
    nh = dm.num_heads
    hd = dim // nh
    capacity = 3
    lengths = [1, 1, 3, 2, 1, 1]
    total = sum(lengths)
    starts = []
    acc = 0
    for length in lengths:
        starts.append(acc)
        acc += length
    print(f"[dump] dit_cache geom h={h} w={w} tokens={tokens} dim={dim} nh={nh} hd={hd} "
          f"total={total} chunks={list(zip(starts, lengths))}")

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_bf16(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)

    context = rand_bf16(1, dm.text_len, dim)
    t = torch.full((1,), 1000.0)
    with torch.no_grad():
        e = dm.time_embedding(sinusoidal_embedding_1d(dm.freq_dim, t.flatten()).to(dtype=torch.bfloat16).to(device))
        e = e.reshape(t.shape[0], -1, e.shape[-1])
        e0 = dm.time_projection(e).unflatten(2, (6, dim))
        freqs = dm.rope_encode(total, h * 2, w * 2, device=device, dtype=torch.bfloat16)
        print(f"[dump] dit_cache freqs shape {tuple(freqs.shape)}")
        cache = (torch.zeros((2, 1, capacity, h, w, nh, hd), device=device, dtype=torch.int8),
                 torch.zeros((2, 1, capacity, h, w, nh, 1), device=device, dtype=torch.bfloat16))
        b0 = dm.blocks[0]
        dumper.add("dc_e0", e0.reshape(1, 6, dim))
        dumper.add("dc_context", context)
        for ci, (start, length) in enumerate(zip(starts, lengths)):
            end = start + length
            store = end < total
            x = rand_bf16(1, length * tokens, dim)
            f = freqs[:, start * tokens:end * tokens]

            # 手工镜像（与 T6.1 同口径）拿 self_attn 中间量 sa；cache_mirror 与 cache 初态相同。
            cache_mirror = (cache[0].clone(), cache[1].clone())
            e_t = (mm.cast_to(b0.modulation, dtype=x.dtype, device=x.device).unsqueeze(0) + e0).unbind(2)
            x_mod1 = modulate(x, b0.norm1, e_t[0], e_t[1])
            sa = b0.self_attn(x_mod1, f, cache_mirror, start, store,
                              transformer_options={"grid_sizes": (length, h, w)})
            x1 = x.clone()
            x1.addcmul_(sa, e_t[2])
            n3 = b0.norm3(x1)
            ca = b0.cross_attn(n3, context, transformer_options={})
            x2 = x1.clone()
            x2.add_(ca)
            x_mod2 = modulate(x2, b0.norm2, e_t[3], e_t[4])
            ff = b0.ffn(x_mod2)
            x3 = x2.clone()
            x3.addcmul_(ff, e_t[5])

            cache_mod = (cache[0].clone(), cache[1].clone())
            xm = x.clone()
            out = b0(xm, e0, f, context, cache_mod, start, store,
                     transformer_options={"grid_sizes": (length, h, w)})
            mirror_diff = (out.float() - x3.float()).abs().max().item()
            print(f"[dump] dit_cache chunk{ci}: start={start} len={length} store={int(store)} "
                  f"mirror_vs_module={mirror_diff:.3g}")
            assert mirror_diff == 0.0, mirror_diff
            cache = cache_mod

            dumper.add(f"dc{ci}_x", x)
            dumper.add(f"dc{ci}_freqs", f.squeeze())
            if ci == 0:
                dumper.add("dc0_x_mod1", x_mod1)
            dumper.add(f"dc{ci}_sa", sa)
            dumper.add(f"dc{ci}_out", out)
            dumper.add(f"dc{ci}_cache_data", cache[0])
            dumper.add(f"dc{ci}_cache_scales", cache[1])

        # 小尺寸 synthetic store：h=2,w=2,nh=2,hd=4，chunk_frames=1（new=1, past=0, old=0）
        sh, sw, snh, shd = 2, 2, 2, 4
        srows = sh * sw * snh
        sk = torch.zeros((srows, shd), dtype=torch.bfloat16)
        sv = torch.zeros((srows, shd), dtype=torch.bfloat16)
        sk[1] = torch.tensor([127.0, 0.5, -2.5, 126.5], dtype=torch.bfloat16)
        sk[2] = torch.tensor([127.0, 1.5, 2.5, -0.5], dtype=torch.bfloat16)
        sk[3] = torch.tensor([127.0, -127.0, 0.5, -1.5], dtype=torch.bfloat16)
        sk[4:] = torch.randn((srows - 4, shd), generator=gen, dtype=torch.float32).mul(20).to(torch.bfloat16)
        sv[1:] = torch.randn((srows - 1, shd), generator=gen, dtype=torch.float32).mul(20).to(torch.bfloat16)
        # 第 0 行全 0 → amax=0 → scale clamp 到 bf16 tiny；cached 应为 0
        sk_grid = sk.to(device).view(1, 1, sh, sw, snh, shd)
        sv_grid = sv.to(device).view(1, 1, sh, sw, snh, shd)
        syn_cached = torch.zeros((2, 1, capacity, sh, sw, snh, shd), device=device, dtype=torch.int8)
        syn_scales = torch.zeros((2, 1, capacity, sh, sw, snh, 1), device=device, dtype=torch.bfloat16)
        for i, rows in enumerate((sk_grid[:, 0:1], sv_grid[:, 0:1])):
            scale = (rows.abs().amax(dim=-1, keepdim=True) / 127.0)
            scale = scale.clamp_(min=torch.finfo(rows.dtype).tiny)
            syn_scales[i, :, 0:1] = scale
            syn_cached[i, :, 0:1] = (rows.float() / scale.float()).round_().clamp_(-127.0, 127.0)
        print("[dump] dit_cache synthetic scale row0 bits:",
              hex(int(syn_scales.view(torch.uint16).flatten()[0].item())),
              "q row1:", syn_cached[0, 0, 0].reshape(-1, shd)[1].tolist())
        dumper.add("dcs_k", sk_grid)
        dumper.add("dcs_v", sv_grid)
        dumper.add("dcs_cache_data", syn_cached)
        dumper.add("dcs_cache_scales", syn_scales)


def _plan_dit_chunks_mirror(frames: int, tokens_per_frame: int, chunk_tokens: int, cache_keyframes: int):
    """Mirror of `RelayVSRWanModel.forward_orig` loop schedule (`model_vsr.py:114-162`)."""
    chunk = max(1, chunk_tokens // tokens_per_frame)
    if frames <= chunk + cache_keyframes:
        chunk = frames
    out = []
    for start in range(0, frames, chunk):
        end = min(start + chunk, frames)
        out.append((start, end - start, end < frames))
    return out


def case_dit_chunks(dumper: Dumper, seed: int) -> None:
    """T6.3 用：chunk 调度（2 层 block 链的跨 chunk 结果）。

    用小尺寸覆盖真实调度代码路径：h=6,w=10（tokens=60），覆盖参数 chunk_tokens=240、cache_keyframes=7：
      - 多 chunk：frames=14 → raw chunk=4，14 > 4+7=11 → chunks (0,4,T),(4,4,T),(8,4,T),(12,2,F)
      - 单 chunk：frames=10 → 10 <= 4+7=11 → chunk=10 → 单次跑完 (0,10,F)，无 cache
    参考 = 真实 blocks[0..1]（无 cache 时传 None；有 cache 时每层一块 int8+scale cache）。
    默认常量（32768 / 7）的调度由 dit_chunk_check 的纯规划用例验证。
    """
    import comfy.sd
    import comfy.model_management as mm
    from comfy.ldm.wan.model import sinusoidal_embedding_1d

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = comfy.sd.load_diffusion_model(DIT_CKPT)
    dm = mp.model.diffusion_model
    h, w = 6, 10
    tokens = h * w
    dim = dm.dim
    nh = dm.num_heads
    hd = dim // nh
    capacity = 3
    chunk_tokens, cache_keyframes = 240, 7
    b0, b1 = dm.blocks[0], dm.blocks[1]

    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_bf16(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)

    context = rand_bf16(1, dm.text_len, dim)
    t = torch.full((1,), 1000.0)
    with torch.no_grad():
        e = dm.time_embedding(sinusoidal_embedding_1d(dm.freq_dim, t.flatten()).to(dtype=torch.bfloat16).to(device))
        e = e.reshape(t.shape[0], -1, e.shape[-1])
        e0 = dm.time_projection(e).unflatten(2, (6, dim))
        dumper.add("dch_e0", e0.reshape(1, 6, dim))
        dumper.add("dch_context", context)

        # ---- multi-chunk: frames=14, override chunk_tokens=240 -> 4,4,4,2 ----
        frames_multi = 14
        plan_multi = _plan_dit_chunks_mirror(frames_multi, tokens, chunk_tokens, cache_keyframes)
        print(f"[dump] dit_chunks multi plan: {plan_multi}")
        assert plan_multi == [(0, 4, True), (4, 4, True), (8, 4, True), (12, 2, False)]
        freqs_m = dm.rope_encode(frames_multi, h * 2, w * 2, device=device, dtype=torch.bfloat16)
        caches = [
            (torch.zeros((2, 1, capacity, h, w, nh, hd), device=device, dtype=torch.int8),
             torch.zeros((2, 1, capacity, h, w, nh, 1), device=device, dtype=torch.bfloat16))
            for _ in range(2)
        ]
        for ci, (start, length, store) in enumerate(plan_multi):
            x = rand_bf16(1, length * tokens, dim)
            f = freqs_m[:, start * tokens:(start + length) * tokens]
            hidden = x.clone()
            for bi, blk in enumerate((b0, b1)):
                hidden = blk(hidden, e0, f, context, caches[bi], start, store,
                             transformer_options={"grid_sizes": (length, h, w)})
            dumper.add(f"dch{ci}_x", x)
            dumper.add(f"dch{ci}_freqs", f.squeeze())
            dumper.add(f"dch{ci}_out", hidden)
            print(f"[dump] dit_chunks multi chunk{ci}: start={start} len={length} store={int(store)}")

        # ---- single-pass: frames=10, 10 <= 4+7 -> chunk=10, no cache ----
        frames_one = 10
        plan_one = _plan_dit_chunks_mirror(frames_one, tokens, chunk_tokens, cache_keyframes)
        print(f"[dump] dit_chunks single plan: {plan_one}")
        assert plan_one == [(0, 10, False)]
        freqs_o = dm.rope_encode(frames_one, h * 2, w * 2, device=device, dtype=torch.bfloat16)
        x_one = rand_bf16(1, frames_one * tokens, dim)
        f_one = freqs_o[:, 0:frames_one * tokens]
        hidden = x_one.clone()
        hidden = b0(hidden, e0, f_one, context, None, 0, False,
                    transformer_options={"grid_sizes": (frames_one, h, w)})
        hidden = b1(hidden, e0, f_one, context, None, 0, False,
                    transformer_options={"grid_sizes": (frames_one, h, w)})
        dumper.add("dch_one_x", x_one)
        dumper.add("dch_one_freqs", f_one.squeeze())
        dumper.add("dch_one_out", hidden)
        print(f"[dump] dit_chunks single: frames={frames_one} (no cache)")


def case_dit_full(dumper: Dumper, seed: int) -> None:
    """T6.4 用：Wan DiT 整网（patch_embedding + lq_proj_in + 30 blocks + head + unpatchify）。

    以 `model_options={"dtype": torch.bfloat16}` 加载真实权重（ComfyUI 的 BF16 推理口径：
    patch_embedding 仍为 FP32，其余 Linear/Conv/RMSNorm 在 BF16 下计算，lq_pixels 由 apply_model cast 到 BF16）。
    小尺寸 h=6,w=10 patch grid（latent 12×20, tokens=60）：
      - dm_one  : frames=2，默认常量 → 单 chunk；lq_pixels 输入 90×150（小于目标 96×160，覆盖裁剪+replicate pad）
      - dm_multi: frames=14，覆盖 chunk_tokens=360（raw chunk=6，14 > 6+7 → 3 chunks 6,6,2），覆盖 30 层 cache 跨 chunk
    参考 = `RelayVSRWanModel._forward(x, timestep=1000, context=positive_conditioning, lq_pixels=...)`。
    """
    import comfy.sd
    import comfy.ldm.wan.model_vsr as mvsr

    # patch_embedding 走 FP32 cuDNN；参考侧关 TF32（与 T3.5 一致，否则参考自身有 ~2e-4 噪声）
    torch.backends.cudnn.allow_tf32 = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = comfy.sd.load_diffusion_model(DIT_CKPT, model_options={"dtype": torch.bfloat16})
    dm = mp.model.diffusion_model
    print(f"[dump] dit_full dtype={dm.dtype} patch_embed={dm.patch_embedding.weight.dtype} "
          f"lq={dm.lq_proj_in.conv1.weight.dtype} blocks={dm.blocks[0].self_attn.q.bias.dtype}")
    assert dm.patch_embedding.weight.dtype == torch.float32
    assert dm.lq_proj_in.conv1.weight.dtype == torch.bfloat16
    assert dm.positive_conditioning.dtype == torch.bfloat16

    latent_h, latent_w = 12, 20
    dim = dm.dim
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand_bf16(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)

    context = dm.positive_conditioning.unsqueeze(0).to(device=device, dtype=torch.bfloat16).clone()
    timestep = torch.tensor([1000.0], device=device, dtype=torch.float32)
    dumper.add("dm_context", context)
    dumper.add("dm_timestep", timestep)

    cases = [
        ("dm_one", 2, 90, 150, mvsr.RELAY_WAN_CHUNK_TOKENS),  # 默认 32768 → 单 chunk；lq 90×150 → pad 96×160
        ("dm_multi", 14, latent_h * 8, latent_w * 8, 360),     # 14 > 6+7 → chunks 6,6,2
    ]
    old_ct, old_kf = mvsr.RELAY_WAN_CHUNK_TOKENS, mvsr.RELAY_WAN_CACHE_KEYFRAMES
    try:
        for prefix, frames, lq_h, lq_w, chunk_tokens in cases:
            x = rand_bf16(1, dm.in_dim, frames, latent_h, latent_w)
            lq = (torch.rand(1, 3, frames, lq_h, lq_w, generator=gen, dtype=torch.float32) * 2.0 - 1.0)
            lq = lq.to(torch.bfloat16).to(device)
            mvsr.RELAY_WAN_CHUNK_TOKENS = chunk_tokens
            mvsr.RELAY_WAN_CACHE_KEYFRAMES = 7
            captured = {}
            orig_head_forward = dm.head.forward
            if prefix.startswith("dm_one"):
                def head_hook(hidden, e, *args, **kw):
                    captured["hidden30"] = hidden.detach().clone()
                    return orig_head_forward(hidden, e, *args, **kw)
                dm.head.forward = head_hook
            try:
                with torch.no_grad():
                    out = dm._forward(x, timestep, context, lq_pixels=lq, transformer_options={})
            finally:
                dm.head.forward = orig_head_forward
            torch.cuda.synchronize()
            assert out.dtype == torch.bfloat16 and tuple(out.shape) == (1, dm.out_dim, frames, latent_h, latent_w)
            assert torch.isfinite(out.float()).all().item()
            dumper.add(f"{prefix}_x", x)
            dumper.add(f"{prefix}_lq", lq)
            if "hidden30" in captured:
                dumper.add(f"{prefix}_hidden30", captured["hidden30"])
            dumper.add(f"{prefix}_out", out)
            print(f"[dump] dit_full {prefix}: frames={frames} lq={lq_h}x{lq_w} chunk_tokens={chunk_tokens} "
                  f"out={tuple(out.shape)} absmax={out.float().abs().max().item():.3f}")
    finally:
        mvsr.RELAY_WAN_CHUNK_TOKENS, mvsr.RELAY_WAN_CACHE_KEYFRAMES = old_ct, old_kf


def case_dit_e2e(dumper: Dumper, seed: int) -> None:
    """T6.5 用：真实 720p 端到端（golden 输入视频关键帧 + 30 层 + 默认 10+8 两 chunk）。

    输入：EP001_SH01.mp4（1216×672 / 243 帧）→ keyframes = range(0,242,15)+[242] = 18 帧；
          latent 84×152，tokens=42×76=3192 → chunk=10，18>10+7 → chunks (0,10,T),(10,8,F)。
    LQ：关键帧 uint8 → float32/255 → [1,3,18,672,1216] * 2 - 1 → BF16（与 apply_model cast 一致）。
    噪声：固定 seed 的 torch.randn [1,48,18,84,152] → BF16（ComfyUI 与 C++ 喂同一份）。
    参考：model_options={"dtype": bfloat16} 的 dm._forward(x, t=1000, context=positive_conditioning,
          lq_pixels=lq)（cudnn TF32 off）。
    """
    import cv2
    import comfy.sd
    import comfy.ldm.wan.model_vsr as mvsr

    torch.backends.cudnn.allow_tf32 = False
    video_path = os.environ.get("RELAY_INPUT_VIDEO", "")
    if not video_path:
        raise RuntimeError("RELAY_INPUT_VIDEO is not set (path to the reference input mp4)")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    total_frames = len(frames)
    h, w = frames[0].shape[:2]
    keyframes = mvsr.relay_keyframes(total_frames)
    print(f"[dump] dit_e2e video={video_path} frames={total_frames} {w}x{h} keyframes={keyframes}")
    assert total_frames == 243 and len(keyframes) == 18

    rgb = torch.from_numpy(np.stack([frames[i] for i in keyframes], axis=0)).to(torch.float32).div_(255.0)
    lq = (rgb.movedim(-1, 0).unsqueeze(0) * 2.0 - 1.0).to(torch.bfloat16)
    # lq shape: [1, 3, 18, 672, 1216]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp = comfy.sd.load_diffusion_model(DIT_CKPT, model_options={"dtype": torch.bfloat16})
    dm = mp.model.diffusion_model
    latent_h, latent_w = mvsr.relay_latent_size(h, w, dm.latent_stride)
    frames_kf = len(keyframes)
    print(f"[dump] dit_e2e latent={latent_h}x{latent_w} tokens/frame={(latent_h // 2) * (latent_w // 2)} "
          f"chunk_tokens={mvsr.RELAY_WAN_CHUNK_TOKENS} cache_keyframes={mvsr.RELAY_WAN_CACHE_KEYFRAMES}")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(1, dm.in_dim, frames_kf, latent_h, latent_w, generator=gen, dtype=torch.float32)
    x = x.to(torch.bfloat16)
    context = dm.positive_conditioning.unsqueeze(0).to(device=device, dtype=torch.bfloat16).clone()
    timestep = torch.tensor([1000.0], device=device, dtype=torch.float32)

    dumper.add("de_x", x)
    dumper.add("de_lq", lq)
    dumper.add("de_context", context.to("cpu"))
    dumper.add("de_timestep", timestep.to("cpu"))

    x_dev = x.to(device)
    lq_dev = lq.to(device)
    t0 = time.time()
    with torch.no_grad():
        out = dm._forward(x_dev, timestep, context, lq_pixels=lq_dev, transformer_options={})
    torch.cuda.synchronize()
    print(f"[dump] dit_e2e reference forward {time.time() - t0:.2f}s out={tuple(out.shape)} dtype={out.dtype} "
          f"absmax={out.float().abs().max().item():.3f}")
    assert out.dtype == torch.bfloat16 and tuple(out.shape) == (1, dm.out_dim, frames_kf, latent_h, latent_w)
    assert torch.isfinite(out.float()).all().item()
    dumper.add("de_out", out)


def case_pipeline(dumper: Dumper, seed: int) -> None:
    """T7.1 用：keyframes / latent 尺寸 / 1 步 euler 调度与 out=x-v 对拍。

    - keyframes：调 ComfyUI `model_vsr.relay_keyframes(frames)`（frames 1,2,15,16,30,31,60,243,244）
    - latent 尺寸：`relay_latent_size(h,w,latent_stride=8)`（5 组分辨率）
    - 调度：真实模型的 `model_sampling`（ModelSamplingDiscreteFlow）经 `comfy.samplers.calculate_sigmas(..., "simple", 1)`
      → sigmas [1.0, 0.0]；`timestep(sigmas[0])` → [1000.0]
    - euler：`comfy.k_diffusion.sampling.sample_euler` + `CONST.calculate_denoised`，x FP32 noise、
      v 为 DiT 风格 BF16 输出；sigma=[1,0] 得到 out=x-v（FP32）。
    """
    import comfy.ldm.wan.model_vsr as mvsr
    import comfy.samplers as cs
    import comfy.sd
    from comfy.k_diffusion.sampling import sample_euler

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for frames in (1, 2, 15, 16, 30, 31, 60, 243, 244):
        kf = mvsr.relay_keyframes(frames)
        dumper.add(f"pipe_kf_{frames}", torch.tensor(kf, dtype=torch.float32))

    pairs = [(672, 1216), (720, 1280), (480, 640), (1080, 1920), (100, 100)]
    sizes = [[mvsr.relay_latent_size(h, w, 8)[0], mvsr.relay_latent_size(h, w, 8)[1]] for h, w in pairs]
    dumper.add("pipe_latent_sizes", torch.tensor(sizes, dtype=torch.float32))

    mp = comfy.sd.load_diffusion_model(DIT_CKPT, model_options={"dtype": torch.bfloat16})
    ms = mp.model.model_sampling
    sigmas = cs.calculate_sigmas(ms, "simple", 1).float().to(device)
    timestep = ms.timestep(sigmas[0:1]).float()
    print(f"[dump] pipeline sigmas={sigmas.tolist()} timestep={timestep.tolist()}")
    dumper.add("pipe_sigmas", sigmas.cpu())
    dumper.add("pipe_timestep", timestep.cpu())

    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = 100000
    x = torch.randn(1, n, generator=gen, dtype=torch.float32).to(device)
    v_bf16 = torch.randn(1, n, generator=gen, dtype=torch.float32).to(torch.bfloat16).to(device)

    class _ConstDummy:
        def __call__(self, in_x, sigma, **kwargs):
            return ms.calculate_denoised(sigma, v_bf16.float(), in_x)

    y = sample_euler(_ConstDummy(), x, sigmas, disable=True)
    y = ms.inverse_noise_scaling(sigmas[-1], y)
    simple = x - v_bf16.float()
    print("[dump] pipeline euler vs x-v exact:",
          torch.equal(y, simple), "maxdiff", (y - simple).abs().max().item(), "dtype", y.dtype)
    dumper.add("pipe_euler_x", x.cpu())
    dumper.add("pipe_euler_v", v_bf16.cpu())
    dumper.add("pipe_euler_out", y.cpu())


CASES = {
    "convrot_spike": case_convrot_spike,
    "pixel_shuffle": case_pixel_shuffle,
    "bicubic": case_bicubic,
    "rope": case_rope,
    "time": case_time,
    "patch": case_patch,
    "lq_proj": case_lq_proj,
    "flash_encoders": case_flash_encoders,
    "window_attn": case_window_attn,
    "window_attn_calls": case_window_attn_calls,
    "flash_condition": case_flash_condition,
    "flash_video": case_flash_video,
    "flash_finish": case_flash_finish,
    "flash_decode": case_flash_decode,
    "flash_e2e": case_flash_e2e,
    "dit_block": case_dit_block,
    "dit_cache": case_dit_cache,
    "dit_chunks": case_dit_chunks,
    "dit_full": case_dit_full,
    "dit_e2e": case_dit_e2e,
    "pipeline": case_pipeline,
    "probe": case_probe,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--out", default="tools/dump/default")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    dumper = Dumper(args.out)
    if args.case == "convrot_spike":
        case_convrot_spike(dumper, args.rows, args.seed)
    elif args.case == "pixel_shuffle":
        case_pixel_shuffle(dumper, args.seed)
    elif args.case == "bicubic":
        case_bicubic(dumper, args.seed)
    elif args.case == "rope":
        case_rope(dumper, args.seed)
    elif args.case == "time":
        case_time(dumper, args.seed, args.rows)
    elif args.case == "patch":
        case_patch(dumper, args.seed)
    elif args.case == "lq_proj":
        case_lq_proj(dumper, args.seed)
    elif args.case == "flash_encoders":
        case_flash_encoders(dumper, args.seed)
    elif args.case == "window_attn":
        case_window_attn(dumper, args.seed)
    elif args.case == "window_attn_calls":
        case_window_attn_calls(dumper, args.seed)
    elif args.case == "flash_condition":
        case_flash_condition(dumper, args.seed)
    elif args.case == "flash_video":
        case_flash_video(dumper, args.seed)
    elif args.case == "flash_finish":
        case_flash_finish(dumper, args.seed)
    elif args.case == "flash_decode":
        case_flash_decode(dumper, args.seed)
    elif args.case == "flash_e2e":
        case_flash_e2e(dumper, args.seed)
    elif args.case == "dit_block":
        case_dit_block(dumper, args.seed)
    elif args.case == "dit_cache":
        case_dit_cache(dumper, args.seed)
    elif args.case == "dit_chunks":
        case_dit_chunks(dumper, args.seed)
    elif args.case == "dit_full":
        case_dit_full(dumper, args.seed)
    elif args.case == "dit_e2e":
        case_dit_e2e(dumper, args.seed)
    elif args.case == "pipeline":
        case_pipeline(dumper, args.seed)
    else:
        CASES[args.case](dumper)
    dumper.write_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
