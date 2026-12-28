# 上游事实参考（已核实，勿重复调研）

> 本文档记录**读过的源码事实**，全部带路径与行号。后续会话直接引用，不要重新翻 ComfyUI / tela 源码，除非某条标注了「待核」。

---

## 1. 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 3060，12,288 MiB，compute_cap **8.6**（sm_86），driver 621.47 |
| CUDA | 12.8（V12.8.93），`nvcc` 在 PATH |
| CPU / 内存 | 20 逻辑核 / 31.8 GiB（可用 18.6 GiB）/ E: 盘余 526 GB |
| ComfyUI | `<ComfyUI_ROOT>`，v0.45.2，commit `6e8488ef986067631e9c86e2a14360644b105663` |
| ComfyUI Python | `<ComfyUI_ROOT>/python_embeded/python.exe` |
| comfy_kitchen | `.../python_embeded/Lib/site-packages/comfy_kitchen`（0.2.41） |
| 工作流 | `utility_relayvsr_video_x2_upscale.json` |
| tela | `third_party/tela`（`native/` 为 C++/CUDA 源码） |
| 本项目 | `<repo>` |

### 权重文件

| 文件 | 大小 | 张量数 |
|---|---|---|
| `<ComfyUI_ROOT>/models/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors` | 5,163,295,248 B | 1,434 |
| `<ComfyUI_ROOT>/models/vae/relayvsr_flash_vae_x2_fp32.safetensors` | 127,759,464 B | 200 |

---

## 2. 工作流链路

`utility_relayvsr_video_x2_upscale.json`：

```text
VHS_LoadVideoPath(205) → RelayVSRConditioning(207) → KSampler(209: steps=1, cfg=1, euler, simple, denoise=1)
  → VSRDecode(211: detail=1) → CreateVideo(212: fps 跟随源, audio 取 205 的音轨) → SaveVideo(106)
```

`RelayVSRConditioning` / `VSRDecode` 是 **comfy-core** 节点（不是自定义节点）。

---

## 3. ComfyUI 实现事实

### 3.1 `comfy/ldm/wan/model_vsr.py`（372 行，核心）

| 行 | 内容 |
|---|---|
| 21–28 | 常量：`RELAY_KEYFRAME_INTERVAL=15`、`RELAY_WAN_CONTEXT=4`、`RELAY_WAN_WINDOW=(22,40)`、`RELAY_WAN_CHUNK_TOKENS=32768`、`RELAY_WAN_CACHE_KEYFRAMES=7`、`RELAY_FLASH_CONDITION_WINDOW=(48,48)`、`RELAY_FLASH_VIDEO_WINDOW=(24,24)` |
| 31–32 | `relay_keyframes(frames) = list(range(0, frames-1, 15)) + [frames-1]` |
| 35–38 | `relay_latent_size(h, w, stride) = (ceil(h/(stride*2))*2, ceil(w/(stride*2))*2)` |
| 41–59 | `RelayLQProjection`：`pixel_unshuffle(4*upscale_factor)` → `conv1`(1×1) → RMSNorm+SiLU → `conv2`(3×3, s2) → RMSNorm+SiLU → `linear`；`upscale_factor==4` 时先 bilinear ×4 |
| 62–91 | `RelayVSRSelfAttention`：RoPE + qk-norm → 拼 cache 的 past K/V → `window_attention` → 写回 cache（**int8 + 每行 scale = absmax/127**） |
| 94–101 | `RelayVSRAttentionBlock`：`x += self_attn(modulate(norm1)) * e2`；`x += cross_attn(norm3(x), context)`；`x += ffn(modulate(norm2)) * e5` |
| 104–112 | `RelayVSRWanModel`：`latent_stride = 16 // upscale_factor`；`positive_conditioning` buffer |
| 114–162 | `forward_orig`：`chunk = max(1, 32768 // tokens)`；`if frames <= chunk + 7: chunk = frames`；`store = end < frames`；`hidden = lq_proj_in(lq) + patch_embedding(x)`；逐 chunk 跑 30 层，`out[...] = unpatchify(head(hidden, e))` |
| 164–174 | `_forward`：`pad_to_patch_size(replicate)`；LQ 裁剪/复制填充到 `hp*latent_stride`；`rope_encode(tp,hp,wp)` |
| 177–222 | `RelayFlashAttention`：`condition()`（窗口 48×48，`clamp=False`，返回 K/V 供复用）、`video()`（拼 2 条件平面 + past + 当前，窗口 `[48,48]×2 + [24,24]×2`） |
| 225–232 | `RelayFlashFeedForward`：`gate_up_proj`(2×hidden) + `down`，`linear_input_act(..., "swiglu")` |
| 235–251 | `RelayFlashBlock`：`x = x + attn(norm(x))`，`x = x + ffn(norm(x))` |
| 254–265 | `RelayFlashEncoder`：`Conv(3→64,s2) → Conv(64→128,s2) → Conv(128→128,s=last_stride) → Conv(128→dim,1×1)` + RMSNorm |
| 268–275 | `RelayFlashConditionEncoder`：`Conv(in→dim,1×1)` + RMSNorm |
| 284–372 | `RelayFlash`：`grid_rope`、`prepare_condition`、`decode_frame`（`pixel_shuffle(residual_projection(spatial_head(x)), 16)` + `bicubic(lr)`，`detail` 缩放残差）、`decode`（逐窗口、逐帧，HostWriter 写回） |

### 3.2 节点与模型装载

| 文件:行 | 内容 |
|---|---|
| `comfy_extras/nodes_wan.py:1463-1487` | `RelayVSRConditioning`：positive = `[positive_conditioning.unsqueeze(0), {"lq_images": images[keyframes]}]`；latent = `zeros[1, latent_channels, len(keyframes), *latent_size]` |
| `comfy_extras/nodes_wan.py:1490-1512` | `VSRDecode`：`vae.decode(samples, vae_options={"lq_images": images, "detail": detail})` |
| `comfy/model_base.py:2066-2077` | `WAN22_RelayVSR`：`lq_pixels = images[..., :3].movedim(-1,0).unsqueeze(0) * 2.0 - 1.0` |
| `comfy/supported_models.py:1363-1385` | `WAN21_T2V`：`sampling_settings = {"shift": 8.0}` |
| `comfy/supported_models.py:1592-1602` | `WAN22_RelayVSR(WAN21_T2V)`：`model_type="relayvsr"`，`latent_format = RelayVSR` |
| `comfy/latent_formats.py:883-888` | `RelayVSR(Wan22)`：`process_in` / `process_out` **都是 identity**（无 scale_factor） |
| `comfy/sd.py:992-1000` | Flash 检测：`latent_channels=48`，`upscale_factor` 只能从 metadata `config` 读 |
| `comfy/model_detection.py:793-795` | 由 `lq_proj_in.conv1.weight` 的 `shape[1]//3` 开方再除 4 反推 `upscale_factor` |

### 3.3 采样数值（1 步 euler）

| 项 | 值 | 来源 |
|---|---|---|
| sigmas | `[1.0, 0.0]` | `comfy/samplers.py:645-652`（simple，steps=1，denoise=1） |
| timestep | **`1000.0`**（`sigma * multiplier`，multiplier=1000） | `comfy/model_sampling.py:324-325` |
| shift | 8.0（只影响多步调度，1 步时 sigma_max 仍为 1.0） | `supported_models.py:1369-1371` |
| 输出 | `denoised = x - sigma * v`，euler 一步后 `x = denoised` | `comfy/k_diffusion/sampling.py:190-215` + flow `calculate_denoised` |
| CFG | cfg=1 → 只跑一次 cond（negative 不执行） | ComfyUI CFG 逻辑 |

### 3.4 Wan 基础模型（`comfy/ldm/wan/model.py`）

| 行 | 内容 |
|---|---|
| 32–105 | `WanSelfAttention`：`q/k/v/o` Linear，`norm_q/norm_k` 是 **RMSNorm(dim)**（across-head），`apply_rope1` |
| 107–125 | `WanT2VCrossAttention`：对 context 算 k/v，全局注意力 |
| 195–200 | `WanFeedForward`：`[Linear(dim→ffn), GELU(tanh), Linear(ffn→dim)]`，**单分支，非 SwiGLU** |
| 202–286 | `WanAttentionBlock`：`norm1`/`norm2` = LayerNorm(no affine)，`norm3` = LayerNorm(affine)，`modulation` 参数 `[1,6,dim]` |
| 370–401 | `Head`：`norm` + `modulation [1,2,dim]` + `head` Linear(dim → prod(patch)*out_dim) |
| 426–545 | `WanModel`：`patch_embedding` Conv3d(in→dim, k=patch, s=patch)、`text_embedding`（Linear+GELU+Linear）、`time_embedding`、`time_projection`（SiLU+Linear(dim→6*dim)）、`rope_embedder` |
| 654–693 | `rope_encode`：`axes_dim = [d - 4*(d//6), 2*(d//6), 2*(d//6)]`（d=128 → `[44,42,42]`） |
| 727–750 | `unpatchify`：`einsum('bfhwpqrc->bcfphqwr')` |

### 3.5 `modulate` 语义与 tela `nn::AdaNorm`（`T3.4` 已核实）

comfy（`model.py:188-192`）：

```python
def modulate(x, norm, shift, scale):
    shift, scale = repeat_e(shift, x), repeat_e(scale, x)
    if in_training or not x.is_cuda or x.numel() < 16 * 1024 * 1024:
        return torch.addcmul(shift, norm(x), 1 + scale)     # 全程 BF16：3 次舍入
    return comfy.quant_ops.ck.adaln(x, scale, shift, norm.eps)
```

Wan 的 `norm1` / `norm2` 是 `LayerNorm(dim, eps=1e-6, elementwise_affine=False)`。

tela 侧（`kernels/norm/norm.cu:393-439` 的 `ada_norm_kernel<CenterMean=true>`）：

```cpp
mean = sum(x) / cols;  ss = sum((x - mean)²);  inv = rsqrt(ss / cols + eps);
normed = (x - mean) * inv * (weight ? weight[c] : 1.f);
out = __float2bfloat16_rn(fmaf(normed, 1.f + sc, sh));      // FP32 累加，1 次舍入
```

**语义等价**：`nn::AdaNorm::layer(nullptr, 1e-6f, shift, scale)` 精确对应 Wan 的 modulate——`center_mean=true` 给 LayerNorm，`weight=nullptr` 给 `elementwise_affine=False`（kernel 里 `w = 1.f`）。

**数值不 bit-exact**（`T3.4` 实测）：comfy 全程 BF16（norm 输出、乘法、加法共 3 次舍入），tela 是 FP32 累加后 1 次舍入。实测 `max_abs = 0.0625`——`mod_y` 的 absmax ≈ 11.8，BF16 在 `[8,16)` 的 ULP 正好是 0.0625，即**差 1 个 ULP**；bit-exact 比例 58.84%。把 `1 + scale` 也改成 BF16 舍入只提升到 64.27%，说明主要差异来自 norm 输出与乘法的 BF16 舍入，而不是 `1 + scale`。

**tela 的实现精度更高**（少两次舍入），这不是缺陷。对拍用 `max_abs ≤ 2 ULP` 判据，不要要求 bit-exact。

### 3.5.1 time embedding 链路（`T3.4` 实测）

```text
t = 1000  （sigma 1.0 × multiplier 1000）
  → sinusoidal_embedding_1d(256, t)            [1,256] FP32
  → time_embedding = Sequential(Linear(256→3072), SiLU, Linear(3072→3072))
  → time_projection = Sequential(SiLU, Linear(3072→18432))
  → unflatten(6, 3072)                          [1,6,3072] BF16
```

实测：sinusoidal **bit-exact 256/256**；`time_e` 99.12% bit-exact、`time_e0` 99.93% bit-exact（差异只在 BF16 GEMM 的舍入边界，max_rel ≤ 7.3e-3）。

> ⚠️ `time_embedding` 中间的 **SiLU 不能漏**——`Sequential(Linear, SiLU, Linear)` 的 SiLU 在两个 Linear 之间，不在 `time_projection` 那一侧。

### 3.9 patch_embedding 与 unpatchify（`T3.5` 实测 bit-exact）

**patch_embedding**（`model_vsr.py:144`）：`Conv3d(48→3072, kernel=(1,2,2), stride=(1,2,2))`，输入 `.float()`。

核与步长相同 ⇒ **无重叠**，等价于「gather 成 patch 序列 + GEMM」：

```text
patchify:  patches[row, c*4 + q*2 + r] = x[b, c, t, 2h'+q, 2w'+r]     row = (b, t, h', w')
           展平顺序与 Conv3d weight [out, in, 1, 2, 2] 的 in 维一致
gemm:      y[row, :] = patches[row, :] @ W[3072, 192]^T + bias
```

实现见 `ops::{patchify, patch_embed_gemm}`——用 cuBLASLt `CUBLAS_COMPUTE_32F`，**不走 tela 的 `kernels/conv`**（后者只支持 FP16，见 `conv.h` 的 `const __half*`）。

> ⚠️ **TF32 陷阱**：PyTorch 的 `torch.backends.cudnn.allow_tf32` 默认 **True**，Conv3d 走 TF32（10 位尾数，eps ≈ 4.9e-4）。开着 TF32 时参考值与本实现差 `max_abs = 9.0e-4`（`patch_y` absmax ≈ 4.07，即相对 ~2e-4）；**关掉后 bit-exact 147456/147456**。
> comfy 实际运行用的就是 TF32，所以本实现（完整 FP32）与 comfy 的实际输出有 ~2e-4 的相对差异——**本实现更精确**。对拍时应在 dump 侧关 TF32，否则测的是 TF32 的损失而不是实现正确性。

**unpatchify**（`model.py:727-750`）：`einsum('bfhwpqrc->bcfphqwr')` + reshape

```text
y[b, c, f, 2h'+q, 2w'+r] = patches[b, f, h', w', q*(2c) + r*c + c]
```

**展平顺序与 patchify 不同**：这里 out 通道在**最低位**（patchify 是 in 通道在高位），所以**不能复用 `pixel_shuffle`**。实现见 `ops::unpatchify`，实测 bit-exact 9216/9216。

### 3.10 lq_proj_in 链路（`T3.6` 实测）

`model_vsr.py:41-59`，全程 FP32（`lq_pixels` 是 IMAGE float32，权重从 BF16 cast）：

```text
x[b*f, 3, H, W] --pixel_unshuffle(8)--> [b*f, 192, H/8, W/8]
  --conv1(1×1)--> [b*f, 768, H/8, W/8]
  --RMSNorm(768) over channel + SiLU-->
  --conv2(3×3, s2, p1)--> [b*f, 3072, H'/2, W'/2]
  --flatten(2) + transpose(1,2)--> [b*f, hw, 3072]
  --RMSNorm(3072) + SiLU-->
  --linear--> [b, f*hw, 3072]
```

**实现选择**：

| 层 | 实现 | 说明 |
|---|---|---|
| `pixel_unshuffle(8)` | `ops::pixel_unshuffle`（FP32 重载） | 纯重排，bit-exact |
| `conv1` (1×1) | `transpose_to_tokens` + `patch_embed_gemm` | **不用 strided batched GEMM** |
| `RMSNorm + SiLU` | `ops::rms_norm_silu`（token-major，norm 沿最后一维） | 选 token-major 后不需要 strided 变体 |
| `conv2` (3×3 s2 p1) | `conv3x3_s2_gather` + `patch_embed_gemm` | gather 从 token-major 读，越界补 0 |
| `linear` | `patch_embed_gemm` | 普通 GEMM |

> ⚠️ **cuBLASLt 的 batched + bias epilogue 不可用**：`dense_gemm` 配 `batches > 1` 且带 bias 时，FP32 直接报
> `cuBLASLt has no algorithm for 16 x 768 x 192`。所以 conv1 改成先 `transpose_to_tokens` 到
> `[n*hw, c]` 再走普通 GEMM——顺带让 norm1 也能用普通布局，省掉一个 strided 变体。

**token-major 的好处**：comfy 在 conv2 之后做 `flatten(2).transpose(1,2)`，其行顺序与
「gather 成 patch 序列再 GEMM」的 row 顺序**一致**，所以整条链路不需要额外转置。

**实测精度**（`ops_lq_proj_check`）：`pixel_unshuffle` bit-exact 100%；其余各步
`max_abs ≤ 1.9e-5`（FP32 累加顺序差异：cuBLASLt vs cuDNN），bit-exact 比例 3%~21%。
判据用 `max_abs ≤ 1e-4`，不要用 `max_rel`（接近 0 的元素会把它放大到 1e-4 以上）。

> **整网 BF16 推理（T6.4）**：ComfyUI `apply_model` 会把 `lq_pixels` cast 到模型 dtype（BF16），
> 此时 `lq_proj_in` 的 conv/norm/linear 全部在 BF16 下算（权重 BF16）。`DitModelRunner` 用 BF16 算子树
> （`ops::{pixel_unshuffle,conv1x1_tokens_bf16,conv3x3_s2_gather_bf16,patch_embed_gemm_bf16,rms_norm_bf16,silu_bf16}`）
> 逐帧实现该路径；上面的 T3.6 FP32 链路仍作为独立算子验收保留。

### 3.11 lr_encoder / condition_encoder（`T3.7` 实测）

`model_vsr.py:254-275`，**BF16 路径**（权重是 F32，T2.3 转成 BF16）：

```text
lr_encoder:        x[b, 3, H, W]
  Conv(3→64,    3×3 s2 p1) + SiLU
  Conv(64→128,  3×3 s2 p1) + SiLU
  Conv(128→128, 3×3 s2 p1) + SiLU     （last_stride = latent_stride / 4 = 2）
  Conv(128→512, 1×1)
  flatten(2) + transpose(1,2) → [b, hw, 512]
  RMSNorm(512, eps=1e-5)

condition_encoder: latent[b, 48, h, w]
  Conv(48→512, 1×1)
  flatten(2) + transpose(1,2) → [b, hw, 512]
  RMSNorm(512, eps=1e-5)
```

**eps 是 1e-5**（`model_vsr.py:289`），不是 lq_proj_in 的 1e-6。

**布局**：只有第一层需要从 NCHW 转 token-major（`transpose_to_tokens_bf16`）；
`conv3x3_s2_gather_bf16` 与 `patch_embed_gemm_bf16` 的输出都是 token-major `[n*hw, c]`，
所以后续层直接串起来，最后的 `flatten + transpose` 自动满足。

**实测精度**（`ops_flash_encoders_check`）：相对值域误差 0.45%~1.70%（1~2 个 BF16 ULP），
bit-exact 比例 32%~74%。

> ⚠️ **判据用相对值域，不用固定阈值**：各层值域差异很大（`lr_l4` 的 peak 只有 0.46，
> 而 `lr_y` 是 3.86），固定阈值会在小值域层误报、在大值域层放过真问题。
> `within_peak()` = `max_abs ≤ 2% × ref_absmax`。

### 3.6 算子语义（`T3.1` 实测确认 bit-exact）

`F.pixel_unshuffle(x, r)`：`x[N,C,H,W]` → `y[N,C*r*r,H/r,W/r]`

```text
y[n, c*r*r + i*r + j, yo, xo] = x[n, c, yo*r + i, xo*r + j]
```

`F.pixel_shuffle(x, r)`：`x[N,C*r*r,H,W]` → `y[N,C,H*r,W*r]`

```text
y[n, c, yo*r + i, xo*r + j] = x[n, c*r*r + i*r + j, yo, xo]
```

两者互逆。RelayVSR 的两处用法：

| 位置 | 调用 | 形状 |
|---|---|---|
| `lq_proj_in`（`model_vsr.py:56`） | `pixel_unshuffle(4 * upscale_factor)` = `pixel_unshuffle(8)` | `[K, 3, H, W]` → `[K, 192, H/8, W/8]` |
| Flash 残差（`model_vsr.py:326`） | `pixel_shuffle(16)` | `[b, 768, h, w]` → `[b, 3, h*16, w*16]`（768 = 3·16²） |

实现见 `src/models/relayvsr/ops.{h,cu}`，对拍用 `tools/parity_dump.py --case pixel_shuffle`。

### 3.7 bicubic 上采样语义（`T3.2` 实测 bit-exact）

`F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)`——Flash 用它把 LQ 帧放大 2×（`model_vsr.py:329`），再与 `pixel_shuffle` 残差相加。

| 项 | 取值 |
|---|---|
| 系数 A | **-0.75** |
| 核 | `[c2(t+1), c1(t), c1(1-t), c2(2-t)]`，`c1(t) = ((A+2)t - (A+3))t² + 1`，`c2(t) = ((At - 5A)t + 8A)t - 4A` |
| 源坐标 | `src = (dst + 0.5) * (in/out) - 0.5`，`in = floor(src)`，`t = src - in`（`area_pixel_compute_source_index`，cubic 时不做下界 clamp） |
| 邻域 | 4×4（`in-1 .. in+2`），越界索引 clamp 到 `[0, size-1]`（replicate） |
| 精度 | 系数与累加 FP32，输入输出按原 dtype |

实现见 `ops::bicubic_upsample`。**实测与 PyTorch（CUDA）bit-exact 1404/1404**——两侧 FP32 累加顺序相同，舍入到 BF16 后完全一致。

> 与 FP32 参考（用**未量化**输入算）的 max_abs 为 0.0055，那是 **BF16 输入量化**经 bicubic 权重放大的结果，与实现无关。对拍目标应始终是「同样用 BF16 输入」的参考。

### 3.8 3D RoPE 语义（`T3.3` 实测 bit-exact）

**频率**（`comfy/ldm/flux/math.py` 的 `rope`）：

```python
scale = torch.linspace(0, (dim - 2) / dim, steps=dim//2, dtype=torch.float64)  # scale[j] = 2j/dim
omega = 1.0 / (theta**scale)         # float64
out   = pos.float32 ⊗ omega          # float64
out   = stack([cos, -sin, sin, cos]) # [..., dim/2, 2, 2]
```

全程 **FP64**，最后 `.to(float32)`——这是能 bit-exact 的前提。

**EmbedND**：`cat([rope(ids[..., i], axes_dim[i], theta) for i in 3], dim=-3).unsqueeze(1)` → `(1, 1, s, d/2, 2, 2)`。

**调用方必须再 `.movedim(1, 2)`** → `(1, s, 1, d/2, 2, 2)`。`model.py:692` 的 `rope_encode` 与 `model_vsr.py:307` 的 `grid_rope` 都做了这一步。

> ⚠️ **不做 movedim 会静默出错**：`_apply_rope1` 里有
> `if x_.shape[2] != 1 and freqs_cis.shape[2] != 1 and x_.shape[2] != freqs_cis.shape[2]: freqs_cis = freqs_cis[:, :, :x_.shape[2]]`
> ——freqs 的 `s` 撞上 head 维时它会**截断**而不是报错。对拍时这会伪装成"实现有 bug"。

**apply_rope1**（**interleaved**，元素 `2i` 与 `2i+1` 配对）：

```text
x_out[2i]   = cos * x[2i] + (-sin) * x[2i+1]
x_out[2i+1] = sin * x[2i] +  cos * x[2i+1]
```

运算顺序照抄 comfy：`freqs[..., 0] * x_[..., 0]` 再 `addcmul_(freqs[..., 1], x_[..., 1])`，全程 FP32，最后舍入回输入 dtype。

**两套 axes**：

| 模型 | head_dim | axes_dim | 来源 |
|---|---|---|---|
| DiT | 128 | `[44, 42, 42]` | `model.py:664` 的 `[d - 4*(d//6), 2*(d//6), 2*(d//6)]` |
| Flash | 64 | `[16, 24, 24]` | `model_vsr.py:300` 的 `EmbedND(dim=64, theta=10000.0, axes_dim=[16,24,24])` |

**与 tela 的布局差异（重要）**：`relay::ops::apply_rope1` 是 **interleaved**（相邻配对），而 tela 的 `flash::Args.rope` 是 **half-rotated**（`d` 与 `d + head_dim/2` 配对，见 `kernels/flash/flash.cu:87-97` 的 `rope_elem`）。**T4.1 的窗口注意力内核必须按 interleaved 语义自己实现 RoPE，不能复用 flash 的 rope 融合。**

实现见 `ops::{rope_freqs, apply_rope1}`；实测 freqs 与 apply 在两套 axes 下全部 bit-exact。

---

### 3.12 Flash condition 路径（`T5.1` 实测）

`model_vsr.py:296-302` 的 `RelayFlash.prepare_condition(latent, freqs)`：

```text
x = RMSNorm(Conv1x1(latent: 48→512) flatten+transpose, cond_norm, eps=1e-5) + condition_type_embedding   [b, hw, 512]
for block in blocks (10):
    xn = attention_norm(x)                              # RMSNorm 512, eps 1e-5
    q  = RoPE(query(xn))                                # Linear 512→512, 8 heads × 64
    k  = RoPE(key_norm(condition_key(xn)))              # Linear 512→128 (2 kv × 64), RMSNorm 64
    v  = value_norm(condition_value(xn))                # Linear 512→128, RMSNorm 64
    a  = window_attention(q, k, v, (48,48), clamp=False)  # GQA group 4
    x  = x + output(a)                                  # Linear 512→512 + bias
    x  = x + down(swiglu(gate_up(ffn_norm(x))))         # gate_up 512→2816, hidden 1408, down 1408→512，均无 bias
  返回 (k, v) 作为该 block 的 condition（k 已 RoPE；v 已 value_norm）
```

- `swiglu` = comfy `_swiglu_eager`: `gate, up = x.chunk(2, -1); silu(gate) * up`（gate 在前半）。
- 实现：`src/models/relayvsr/flash.{h,cpp}` 的 `FlashDecoder`（`encode_condition` / `prepare_condition`，
  缓冲全在 `tela::Arena`；`block_limit` 与 `debug_*` 访问器供调试）。
  新算子：`ops::add_bf16`（x += y）、`ops::add_row_bias_bf16`（广播 type embedding）、`ops::swiglu_bf16`。
- dump：`tools/parity_dump.py --case flash_condition`（ComfyUI 的 `RelayFlash` 模块，BF16，latent 84×152；
  dumper 26 张量：latent / freqs / enc / x0 / block0 q / 10×k / 10×v / xfinal）。

**⚠️ 重要实测：Flash 的 attention 是「混沌」的**

- `query.weight` std 0.297（512 维），`attention_norm` 后 **q 的 std ≈ 22、peak ≈ 398**；`k`（key_norm 后）std 2.36。
  attention logits 均值 ≈ 543、最大 ≈ 800 → **softmax 近似 one-hot**。
- 后果：BF16 GEMM 累加顺序的微小差异（我们的 q 与 PyTorch 的 q 只差 ≤ 1 个 BF16 ULP，mean_abs 0.012）
  就会翻转个别 argmax → 输出差异被放大到 10~25% of peak。
- **噪声地板**（同一模块 FP32 跑 vs BF16 跑）：block0 k 2.62% / v 0.64%，block1 k 17.65% / v 24.44%，
  block5 k 11.79% / v 8.47%，block9 k 2.22% / v 2.15%。我们（BF16）对 bf16 参考的误差同量级：
  block1 k 13.43% / v 24.79%，block5 12.06% / 10.25%，block9 2.27% / 2.30% → **在 BF16 噪声地板以内**。
- T5.1 判据：确定性前段（encoder+type_emb 1.21%、block0 q 0.50%、block0 k 1.52% / v 0.68%）用
  `max_abs ≤ 2% peak`；block1~9 的 k/v 与末层 residual 用统计判据 `mean_abs ≤ 1% peak`（max_abs ≤ 50% 兜底）。
- 对 T5.5 / T7.4 的影响：**不要期望逐元素一致**，端到端按 PSNR / 视觉判断（PARITY §7）。

### 3.13 Flash video 路径 + history（`T5.2` 实测）

`model_vsr.py:318-333` 的 `RelayFlash.decode_frame` 与 `RelayFlashAttention.video`（`:206-220`）：

```text
decode_frame(lr, freqs, freqs_past, condition, history, detail):
    x = lr_encoder(lr) + video_type_embedding                     [b, hw, dim]
    for block, cond, past in zip(blocks, condition, history):
        y, kv = attention.video(attention_norm(x), freqs, freqs_past, h, w, cond, past)
        x = x + y ; x = x + feed_forward(feed_forward_norm(x))
    （spatial_head / residual_projection / pixel_shuffle / bicubic 属 T5.3）
    → 返回 x 与 next_history

attention.video(x, freqs, freqs_past, h, w, condition, past):
    q = RoPE(query(x))                       # 8 heads × 64
    k = key_norm(key(x))                     # 2 kv × 64  ★不旋转 → next_history.k
    v = value_norm(value(x))                 # → next_history.v
    keys   = [cond_start.k, cond_end.k] + ([rotate(past.k, freqs_past)] if past else []) + [rotate(k, freqs)]
    values = [cond_start.v, cond_end.v] + ([past.v] if past else []) + [v]
    windows = [start_window, end_window] + [video_window] * (len(keys) - 2)
    window_attention(q, cat(keys), cat(values), windows, clamp=False)   # temporal None → 全部平面
```

- **首帧**（history 全 None）：Tk = 3（2 cond + cur），窗口 `[48,48],[48,48],[24,24]`。
  **此后每帧**：Tk = 4（2 cond + past + cur），窗口 `[48,48],[48,48],[24,24],[24,24]`。
- `condition` = `zip(prepare_condition(start), prepare_condition(end))` → 两次 prepare 的 10 层 KV 要同时活着，
  用 `FlashKVSet`（自带 Arena 的 10 层 KV 存储）；T5.1 的内部 kv 缓冲已删除。
- `history[i]` = 上一帧的 `(k_unrot, v)`；`next_history` 写本帧的；两套要交替，不能是同一个对象。
- `lr_encoder`（`RelayFlashEncoder`）：`Conv3x3 s2 p1(3→64)+SiLU → (64→128)+SiLU → (128→128)+SiLU → Conv1x1(128→512)`
  → flatten+transpose → RMSNorm(512) → + video_type_embedding。lr 尺寸 = (height×latent_stride, width×latent_stride)
  = (672, 1216) → 3 次 s2 回到 (84, 152)。复用 T3.7 的 `conv3x3_s2_gather_bf16` / `patch_embed_gemm_bf16` / `silu_bf16`。

**实测**（`flash_video_check`，3 帧；dump `tools/dump/flash_video`，113 张量 / 416 MB）：

- 确定性前段：3 帧 `lr_encoder+type_emb` 0.68% / 1.05% / 0.85% of peak；frame0 hist0 k 0.676% / v 0.571%（严格 ≤2% ✓）。
- 链式部分：3 个 `x` + 60 个 history 检查，mean_abs 0.19%~0.43% of peak；max_abs 最高 50.8%
  （chaotic argmax 翻转，与 §3.12 同源）→ 判据 mean_abs ≤ 1% peak + max_abs ≤ 100% peak ✓。
- 实现：`FlashDecoder::encode_lr` / `decode_frame` / `FlashKVSet`（`flash.{h,cpp}`）。

### 3.14 decode_frame 的收尾：spatial_head → pixel_shuffle → detail → bicubic（`T5.3` 实测）

`model_vsr.py:329-333`：

```text
residual = F.pixel_shuffle(residual_projection(spatial_head(x)).transpose(1, 2).reshape(b, 768, h, w), 16)
if detail != 1.0: residual = residual * detail
out = F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False) + residual
```

- `spatial_head` = Linear(512→1024) + SiLU；`residual_projection` = Linear(1024→768) + bias（有 bias）；
  768 = 3 × 16²，pixel_shuffle 的 r = 16 = `cfg.pixel_shuffle`（= 16/upscale×2... 实际是 cfg.pixel_shuffle=16）。
- 输出尺寸 = height×16 × width×16 = 1344×2432 = lr(672×1216) 的 2×。
- 实现：`FlashDecoder::finish_frame(x, lr, detail, out, stream)`（x = block 栈输出，即 `decode_frame` 后的 `residual()`）；
  新算子 `ops::transpose_from_tokens_bf16`（token-major → [n,c,hw]）、`ops::scale_bf16`（detail 缩放）。
- dump：`parity_dump.py --case flash_finish`（1 帧，4 张量 / 55 MB：ff_x / ff_lr / ff_dec1 / ff_dec05）。
- 实测（`flash_finish_check`，纯确定性链）：
  - detail=1.0：max_abs 7.8e-3（0.32% peak，1 个 BF16 ULP），**9,805,812 / 9,805,824 位同（99.9999%）**
  - detail=0.5：max_abs 3.9e-3（0.21% peak），9,805,807 / 9,805,824 位同

### 3.15 `RelayFlash.decode` 的窗口 / 帧循环（`T5.4` 实测）

`model_vsr.py:335-372`：

```text
keyframes = list(range(0, frames-1, 15)) + [frames-1]        # relay_keyframes
start = prepare_condition(x[:, :, 0], freqs)
for window, (first, last) in enumerate(zip(keyframes, keyframes[1:] or keyframes)):
    end = prepare_condition(x[:, :, min(window+1, len(keyframes)-1)], freqs)
    condition = list(zip(start, end)); history = [None] * depth
    lr_window = lq[first:last+1][..., :3].movedim(-1,1) * 2 - 1
    lr_window = F.pad(lr_window, (0, w*stride - lq_w, 0, h*stride - lq_h), mode="replicate")
    for i, frame in enumerate(range(first, last + 1)):
        decoded, history = decode_frame(lr_window[i:i+1] ..., freqs, freqs_past, condition, history, detail)
        if window == 0 or frame > first:
            out[:, :, frame] = clamp((decoded[..., :out_h, :out_w] + 1) / 2, 0, 1).to(out.dtype)
    start = end
```

- latent 的第 k 个 keyframe 是 `x[:, :, k]`（k 是 **keyframe 下标** 0..K-1，不是帧号）；`x` 布局 [b,48,K,h,w] →
  按 c 步长 K·hw 跳（不连续）→ `ops::slice_keyframe_bf16`。
- 窗口数 = K-1（K==1 时 `zip(kf, kf[1:] or kf)` → 1 个窗口 `(kf[0], kf[0])`）。
- 写帧条件 `window == 0 or frame > first`：窗口 0 写 first..last（含 last，它是下一窗口的 keyframe）；
  之后窗口跳过首帧（上一窗口已写）→ 共写出 frames 帧。
- **`out` 布局 `[b, 3, frames, out_h, out_w]`**：通道步长 = frames·H·W（不是每帧紧致 [b,3,H,W]）。
  `frames=1` 时两者恰好相同——T5.4 的 bug 就藏在这（见 PROGRESS 会话 22）。`out` dtype = FP32。
- 写帧：`decoded`（pixel_shuffle 后 = padded×2 = h·16 × w·16）左上裁剪到 (lq_h, lq_w)×2 →
  bf16 `add_(1).div_(2).clamp_(0,1)` → FP32。
- `freqs / freqs_past` 在 decode() 里现场 `grid_rope(0)/grid_rope(-1)`（`ops::rope_freqs` + ids (t,y,x)）。
- 校验：`len(keyframes)` 与 `(ceil(lq_h/16)*2, ceil(lq_w/16)*2)` 要和 latent 匹配（comfy decode_output_shape 的 ValueError）。

**实现**：`FlashDecoder::decode(latent, n_keyframes, lq, frames, lq_h, lq_w, detail, out, stream)` +
`ops::{slice_keyframe_bf16, lr_prepare_bf16, write_frame_f32}`（strided 写帧）。

**实测**（`flash_decode_check`，dump `tools/dump/flash_decode`，6 张量 / 41 MB，latent 16×24 ↔ lq 120×184）：

| 用例 | 说明 | mean_abs | max_abs | PSNR |
|---|---|---|---|---|
| `fd` | 31 帧、keyframes [0,15,30]、2 窗口、pad 120×184→128×192、crop 256×384→240×368 | 3.456e-3 | 0.173 | **46.04 dB** |
| `fd1` | 1 帧边界（单窗口） | 3.641e-3 | 8.0e-2 | **45.27 dB** |

逐帧 mean_abs 3.12e-3~3.73e-3；错误路径 3 条（n_keyframes 不匹配 / latent 尺寸不匹配 / frames==0）全抛 `invalid_argument`。

### 3.16 真实尺寸端到端对拍（`T5.5` 实测）

- 尺寸：latent 84×152（golden 1216×672 的 latent 尺寸）→ lq 672×1216 → 输出 1344×2432（detail=1.0）。
  `fe`：31 帧（keyframes [0,15,30] → 2 窗口）；`fe1`：1 帧（边界）。
- dump：`parity_dump.py --case flash_e2e`（6 张量 / 1.5 GB：`fe_out` / `fe1_out` = FP32 [1,3,F,1344,2432]）。
- C++ 对拍：`flash_e2e_check <dump> <flash_ckpt> [out_dir]`（写 `fe_got.bin` 供算 SSIM）。
  指标脚本 `tools/parity_metrics.py --dump tools/dump/flash_e2e --ref fe_out --got build/e2e/fe_got.bin`
  （PSNR = 逐帧 MSE → 10·log10(1/MSE)；SSIM = skimage 口径：11×11 高斯窗 σ=1.5、C1=0.01²、C2=0.03²、valid）。

| 用例 | mean_abs | max_abs | PSNR mean / min | SSIM mean / min |
|---|---|---|---|---|
| `fe`（31 帧，2 窗口） | 3.394e-3 | 0.273 | 46.16 / 43.97 dB | 0.99985 / 0.99977 |
| `fe1`（1 帧） | 3.715e-3 | 0.296 | 44.15 dB | （未算） |

- 逐帧 mean_abs 3.26e-3~3.61e-3（31 帧均匀，无异常帧）。
- PSNR 上限来自 BF16 chaotic attention 的噪声地板（§3.12）；SSIM ≈ 0.99985 → 视觉无差。
- **P5 收官**（T5.1~T5.5 全 DONE）。

### 3.17 Wan DiT 单层 block（`T6.1` 实测）

`RelayVSRAttentionBlock.forward`（`model_vsr.py:92-100`）＋ `WanAttentionBlock`（`model.py:202-286`）：

```text
e_k = modulation[k] + e0[k]                     # k=0..5；e0 = time_projection 输出 [b,L,6,dim]，本模型 L=1
xn  = modulate(x, norm1, e0, e1)                # LayerNorm(eps=1e-6, 无 affine) * (1+scale) + shift
q   = apply_rope1(norm_q(self_q(xn)) → [b,s,24,128])   # norm_q = RMSNorm(dim=3072, eps=1e-6) across-head
k   = apply_rope1(norm_k(self_k(xn)))
v   = self_v(xn)
a   = window_attention(q, k, v, (22,40), temporal_window=4, clamp=true)   # Tq=Tk=frames（无 cache）
sa  = self_o(a);  x += sa * e2
x  += cross_attn(norm3(x), context)             # norm3 = LayerNorm(3072, affine w+b, eps 1e-6)
      cross：q = norm_q2(cross_q(x)) / k = norm_k2(cross_k(ctx)) / v = cross_v(ctx)
             → 全注意力 over 512 context token → cross_o
xn2 = modulate(x, norm2, e3, e4)
ff  = ffn_down(gelu_tanh(ffn_up(xn2)))          # ffn_up 3072→14336, ffn_down 14336→3072
x  += ff * e5
```

实现（`dit.{h,cpp}` 的 `DitBlockRunner::forward(block_index, x, e0, freqs, context, stream)`）：

- int8 线性：`tela::linear::int8::quantize(Input::plain, x, rows, cols, scratch)` + `int8::multiply(coded, Weight, y)`（T1.2 已验证与 comfy convrot(256) 等价）。
- modulate：`tela::norm::layer_ada_broadcast(x, nullptr, eps, shift_f32, scale_f32, rows, dim, out)`；shift/scale 由 e_k（BF16）`bf16_to_f32` 得到（`1+scale` 在 FP32 算）。
- qk-norm：`tela::norm::rms_norm`；norm3：`tela::norm::layer_norm`；gate（`x.addcmul_(y, e)`）：`tela::norm::gate_broadcast`；
  ffn 激活：`tela::norm::gelu_tanh`；残差加：`tela::norm::add_inplace`。
- cross-attn 的 512-token 全注意力：`tela::flash::attend`（mask=full，kv_rows=text_len，head_dim=128，row_stride=3072）。
- 自注意力窗口：我们的 `window_attn::window_attention_tiled`（window (22,40)，temporal 4，clamp=true，Tq=Tk=frames）。

**实测**（`dit_block_check`，dump `tools/dump/dit_block` 11 张量 / 309 MB；ComfyUI 加载器加载**真实 int8 权重**，
block 0，frames=2，grid 42×76 → s=6384，context [1,512,3072] 随机，e0 来自 t=1000 真实 time chain）：

| 阶段 | max_abs | 相对峰值 | bit-exact |
|---|---|---|---|
| modulate1 | 3.125e-2 | 0.220% | 100.00%（19,611,441 / 19,611,648） |
| self_attn o | 0.25 | 0.575% | 27.46% |
| norm3 | 0.25 | 1.026% | 64.10% |
| cross o | 0.125 | 1.550% | 7.27% |
| modulate2 | 0.1875 | 1.245% | 21.54% |
| ffn out | 1.0 | 1.333% | 16.23% |
| block out | 2.25 | 2.184% | 19.44% |

- 所有阶段 0 个元素超过 2% peak（block out 0 个超 3%）；block out 的 2.184% 是 5 个 int8 线性（T1.2 单层 0.79% 相对差）的累加 → block out 判据 3%。
- `modulate1` 几乎位同 → tela 的 AdaNorm（FP32 `1+scale`）与 comfy 在 >16M 元素时走的 `ck.adaln` 同口径。

### 3.18 Wan DiT K/V cache（`T6.2` 实测）

`RelayVSRSelfAttention.forward`（`model_vsr.py:62-91`；cache 读写在第 79-90 行）：

```text
grid = (b, frames, height, width, n, d)   # frames = 当前 chunk 帧数
past = min(start, 3)                       # 3 = temporal_context_frames - 1
cache: cached [2,b,3,h,w,n,d] int8, scales [2,b,3,h,w,n,1] bf16（第0维 0=K,1=V）
读  : k_past = cached[0][:,:,:past].to(bf16) * scales[0][:,:,:past]   (v 同理)
      keys = cat(k_past, k) ; values = cat(v_past, v)
      window_attention(q, keys, values, (22,40), temporal=4, clamp=true)
写  : store = (end < frames)
      new = min(frames, 3); old = min(past, 3 - new)
      if old > 0: cached[:,:,:old] = cached[:,:,past-old:past].clone(); scales 同步
      for i, rows in enumerate((k[:, frames-new:], v[:, frames-new:])):
          scale = (rows.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_(min=tiny)
          scales[i, :, old:old+new] = scale
          cached[i, :, old:old+new] = (rows.float() / scale.float()).round_().clamp_(-127,127)
```

实现：

- `cache.{h,cpp}`：`DitKvCache` 按上述布局分配 `[2,batch,cap,h,w,n,d]` int8 + `[2,batch,cap,h,w,n]` bf16
  （PyTorch 的 scale 末维 1 省略）；`dequantize_past` / `store` 逐 batch 调
  `ops::kv_cache_dequantize` / `ops::kv_cache_quantize`（`ops.cu`：一行一个 warp；反量化 = int8→FP32 × scale → BF16；
  scale = bf16(absmax/127) clamp 到 bf16 tiny（0x0080）；量化 = FP32 除后 `rintf`（half-to-even）→ clamp [-127,127]）。
  old 左移用同 stream 逐帧 `cudaMemcpyAsync`（目标帧升序拷贝：源帧 = past-old+f ≥ f，不会覆盖后续源）。
- `dit.{h,cpp}`：`forward(..., cudaStream_t, DitKvCache* cache = nullptr, int start = 0, bool store = false)`；
  `past = min(start, cap)`，past>0 时把反量化 past 拼到当前 K/V 前（join buffer 首次按 `(cap+frames)*h*w*dim` 分配），
  `wp.tk = past + frames`；注意力后 `store` 写回。cache=nullptr 时要求 start=0/store=false，行为与 T6.1 完全一致。
- dump `parity_dump.py --case dit_cache`（42 张量 / 20.4 MB）：真实 block0，h=6,w=10（60 token/帧），
  6 个变长 chunk（长度 `1,1,3,2,1,1`，共 9 帧）：start/len/store = `0/1/1, 1/1/1, 2/3/1, 5/2/1, 7/1/1, 8/1/0`
  → 覆盖 past=0,1,2,3；new=1,2,3；old=0,1,2；另附 synthetic store（全零行 tiny clamp + .5 ties）。
- 实测（`dit_cache_check`，每 chunk 与真实 block0 的参考比）：

| chunk | start/len/store | sa max_abs / peak | block out max_abs / peak |
|---|---|---|---|
| 0 | 0/1/1 | 0.750 / 1.796% | 1.750 / 1.471% |
| 1 | 1/1/1 | 0.500 / 1.170% | 1.750 / 2.071% |
| 2 | 2/3/1 | 0.250 / 0.617% | 2.000 / 2.105% |
| 3 | 5/2/1 | 0.250 / 0.621% | 1.500 / 1.775% |
| 4 | 7/1/1 | 0.250 / 0.606% | 1.500 / 1.435% |
| 5 | 8/1/0 | 0.250 / 0.588% | 1.500 / 2.083% |

- 反量化 cache（int8 × scale）vs 参考：max_abs 1.07%~1.25% peak（判据 2% peak）；
  scale vs 参考：max_abs ≤ 1.14% scale 峰值（判据 2% peak）；int8 位同率 71.3%~71.9%（差异来自 K/V 的 int8 GEMM BF16 边界，±1~5 LSB）。
- 搬运规则 bit-exact 校验：`store=false` 时整块 cache 一字不改；old>0 时槽位 `[:old]` 与上一轮 `[past-old:past]` 逐字节相同（data + scales）。
- synthetic store：同一 BF16 输入下 int8 64/64、scales 16/16 **100% bit-exact**（含零行 tiny clamp、0.5/2.5/126.5 ties）。
- 20 项回归全绿。踩坑：`dit.cpp` 拼接 past 时误用 `tokens_`（chunk 总 token）充当单帧 token，多帧 chunk 偏移错 3 倍；
  改为 `height*width` 后 chunk2/3 由 68% 恢复到 0.6%。
- **T6.4 后修正**：引入 comfy 小张量 eager `modulate` 后，block 输入 `dc0_x_mod1` 做到 **100% bit-exact**；
  相应地 `dc0_sa` 最大误差从 1.796% 重测为 **2.395% peak**（旧值是在略有偏差的 modulate 输入下偶然更小），
  其余 chunk 不变；`sa` 判据按单块 4 个 int8 线性链统一为 **3% peak**（block out 仍 ≤2.083% peak）。

### 3.19 Wan DiT chunk 分块调度（`T6.3` 实测）

`RelayVSRWanModel.forward_orig`（`model_vsr.py:114-162`）：

```text
chunk = max(1, RELAY_WAN_CHUNK_TOKENS // tokens)        # 32768 // (height*width)
if frames <= chunk + RELAY_WAN_CACHE_KEYFRAMES: chunk = frames   # +7 → 一次跑完
starts = range(0, frames, chunk)
for start in starts:
    end = min(start + chunk, frames)
    store = end < frames                              # 后面还有 chunk 才写 cache
    grid_sizes = (end - start, height, width)
    hidden = lq_proj + patch_embedding(x[start:end])  # 每个 chunk 独立算初始 hidden
    chunk_freqs = freqs[:, start*tokens : end*tokens]
    for i, block in enumerate(blocks):
        hidden = block(hidden, e0, chunk_freqs, context, caches[i], start, store, ...)
    out[start:end] = unpatchify(head(hidden), grid_sizes)
```

`caches` 只在 `frames > chunk`（即多 chunk）时分配：每个 block 一块 `[2,b,3,h,w,nh,hd]` int8 + scales bf16；
单次跑完时 `None`。

实现（`dit.{h,cpp}`）：

- 常量 `kDitChunkTokens=32768` / `kDitCacheKeyframes=7`；`struct DitChunk{start,frames,store}`；
  `plan_dit_chunks(frames, tokens_per_frame, chunk_tokens=32768, cache_keyframes=7)` 纯规划（默认常量与上游一致；
  覆盖参数仅用于小尺寸对拍低成本覆盖多 chunk 路径）。
- `DitBlockRunner` 新增 `forward_chunk(block_index, frames, ...)`：工作空间按构造时最大 frames 分配，
  本次只处理前 `frames` 帧（尾 chunk 更短时复用同一工作空间）；原 `forward(...)` 委托给 `forward_chunk(frames_)`。
- `DitChunkedBlocks`：构造时生成 plan、按最大 chunk 帧数只建 **一个** `DitBlockRunner` 工作空间；
  多 chunk 时每 block 分配一块 `DitKvCache`（单 chunk 为空）；`run_chunk(ci, hidden, e0, freqs, context, stream)`
  顺序跑全部 block，传入 `cache/start/store`。这样不会为尾 chunk 长度再复制一份大工作空间（720p 下省数 GB 显存）。
- dump `parity_dump.py --case dit_chunks`（17 张量 / 22.4 MB）：真实 int8 权重 `blocks[0..1]`（子集），
  h=6,w=10（tokens=60），覆盖 `chunk_tokens=240, cache_keyframes=7`：
  - multi：frames=14 → `(0,4,T),(4,4,T),(8,4,T),(12,2,F)`（含尾 chunk 2 帧 < 最大 4 帧）
  - single：frames=10 → `10 <= 4+7` → `(0,10,F)`，无 cache
- 实测（`dit_chunk_check`；2 层 = 10 个 int8 线性，判据 3% peak）：

| case | chunk | max_abs / peak |
|---|---|---|
| multi | 0 (0,4,T) | 3.000 / 1.376% |
| multi | 1 (4,4,T) | 3.000 / 1.546% |
| multi | 2 (8,4,T) | 3.000 / 1.685% |
| multi | 3 (12,2,F) | 2.000 / 1.117% |
| single | (0,10,F) | 3.000 / 1.456% |

- 默认常量纯规划用例全过：`(18,3192)→(0,10,T),(10,8,F)`；`(17,3192)→(0,17,F)`；
  `(8,40000)→(0,8,F)`（raw chunk=1 但 8<=1+7 一次跑完）；`(9,40000)→9×len1`；
  `(554,60)→(0,546,T),(546,8,F)`；`(553,60)→(0,553,F)`；`(100,1000)→32,32,32,4`。
- 21 项回归全绿。

### 3.20 Wan DiT 整网前向（`T6.4` 实测）

链路（`RelayVSRWanModel._forward` + `forward_orig`，`model_vsr.py:114-175`）：

```text
_forward:
  x pad_to_patch_size(replicate) → tp,hp,wp；lq_h=hp*latent_stride, lq_w=wp*latent_stride
  lq_pixels = lq_pixels[..., :lq_h, :lq_w] 再 F.pad(replicate) 到 (lq_h,lq_w)
  freqs = rope_encode(tp, hp, wp)（t/h/w 坐标 = 全局关键帧 / patch 网格 y / x）
forward_orig:
  e  = time_embedding(sinusoidal(t).bf16)                    [b,1,dim]（Head 用）
  e0 = time_projection(silu(e)).unflatten(2,(6,dim))         [b,1,6,dim]（30 层用）
  context = text_embedding(context)                          Linear → GELU(tanh) → Linear
  hidden = lq_proj_in(lq_chunk) + patch_embedding(x_chunk.float()).to(bf16).flatten(2).transpose(1,2)
  hidden = blocks[0..29](hidden, e0, chunk_freqs, context, caches[i], start, store)
  out[:, :, start:end] = unpatchify(head(hidden, e), (chunk_frames, tok_h, tok_w))
```

实现（`DitModelRunner`，`dit.{h,cpp}`）：

- 输入输出 BF16：`forward(out, x, lq_pixels, lq_h, lq_w, timestep, context, stream)`；
  `x/out [b,48,total_frames,latent_h,latent_w]`、`lq_pixels [b,3,total_frames,lq_h,lq_w]`、
  `timestep [b] FP32`、`context [b,512,4096]`。要求 `cfg.patch_size==[1,2,2]` 且 latent h/w 为偶数。
- 顶层工作区在构造时一次分配；time/text/head 的 BF16 线性走 `ops::patch_embed_gemm_bf16`（cuBLASLt BF16，FP32 acc）。
- `patch_embedding`：权重/偏置一次 BF16→FP32 上转；x chunk 转 FP32 后 `patchify` + `patch_embed_gemm`
  （每 2048 行 tile）再转 BF16，结果与 T3.5 的 FP32 conv（关 TF32）一致。
- `lq_proj_in`：逐帧 BF16 链（`lq_frame_to_nchw_bf16` 做裁剪 + replicate pad → `pixel_unshuffle(8)` →
  `conv1x1_tokens_bf16` → `rms_norm_bf16+silu` → `conv3x3_s2_gather_bf16` → `patch_embed_gemm_bf16` →
  `rms_norm_bf16+silu` → linear），按 batch×frame 循环复用 per-frame 工作区；每帧输出 `add_bf16` 加到 hidden。
- 30 层：`DitChunkedBlocks`（T6.3），每层缓存 `DitKvCache`；head：`head_shift/scale = time_e + head.modulation[0/1]`
  （BF16 加），每 2048 行 tile 做 modulate+线性；`unpatchify` 后按 (b,c) 拷贝该 chunk 帧到 out。
- RoPE：`ops::rope_freqs` 一次生成 `total_frames*tok_h*tok_w` 个 token 的 freqs（axes `[44,42,42]`, theta 10000），
  按 `chunk.start*tokens_per_frame` 切片（与 `forward_orig` 一致）。

**修正的数值口径：`modulate` 的 eager 路径**（`model.py:188-192`）：

```text
x.numel() < 16*1024*1024 → torch.addcmul(shift, norm(x), 1 + scale)   # 全程 BF16（3 次舍入）
否则                      → comfy.quant_ops.ck.adaln(x, scale, shift, eps)
```

T6.1 的 block 几何是 6384×3072=19.6M >16M，走 `ck.adaln`（与 tela AdaNorm 同口径）；小几何/小 chunk走 eager。
新增 `ops::modulate_bf16_eager`：`norm_bf=bf16(LayerNorm)`，`1+scale` 在 BF16 舍入，
`out=bf16(float(shift)+float(norm_bf)*float(1+scale))`；对拍 `tools/dump/time` 的 `mod_y_addcmul`：
**786431/786432 bit-exact（max_abs 9.766e-4，1 个元素舍入边界）**。`DitBlockRunner` 与 Head 按
`numel < 16M` 自动切换 eager/adaln。`ops_time_check` 增加该对拍项。

**实测**（dump `parity_dump.py --case dit_full`，9 张量 / 7.1 MB；ComfyUI `model_options={"dtype": bfloat16}` 加载真实权重，
`torch.backends.cudnn.allow_tf32=False`；h=6,w=10 patch grid → tokens=60，latent 12×20，context=positive_conditioning，t=1000）：

- `dm_one`：frames=2，默认常量 → 单 chunk；lq 输入 90×150 → 裁剪/replicate pad 到 96×160。
- `dm_multi`：frames=14，覆盖 `chunk_tokens=360` → chunks `(0,6,T),(6,6,T),(12,2,F)`（30 层 cache 跨 chunk 路径）。
- PSNR 口径：`10*log10(ref_absmax² / MSE)`；判据同 dtype ≥40 dB。

| case | 输出 | max_abs / peak | mean_abs | PSNR | bit-exact |
|---|---|---|---|---|---|
| `dm_one` | hidden30（post-block） | 2.000 / 2.29% | 0.0963 | 56.62 dB | 1.86% |
| `dm_one` | latent out | 0.2812 / 5.06% | 0.0420 | **40.07 dB** | 4.90% |
| `dm_multi` | latent out | 0.4932 / 9.56% | 0.0242 | **43.76 dB** | 7.25% |

- 单 chunk 与多 chunk 整网 latent 都达到 ≥40 dB；误差主体是 30 层 ×5 个 int8 线性（T6.1 单 block out 2.18% peak、
  mean_abs≈1% signal）的累积；`modulate`、lq pad、unpatchify 等顶层模块本身 bit-exact。
- `lq_frame_to_nchw_bf16` 90×150→96×160 对拍 bit-exact；`ops_time_check` 新增 eager modulate 对拍（786431/786432 exact）。
- 22 项回归全绿。

### 3.21 Wan DiT 端到端对拍（`T6.5` 实测）

真实 720p 黄金输入 + 默认 chunk 常量 + 同一噪声张量：

- 输入：`EP001_SH01.mp4`（1216×672 / 243 帧）经 `relay_keyframes` 取
  **18 个关键帧**（`[0,15,...,240,242]`）→ `lq_pixels [1,3,18,672,1216] BF16`（`rgb/255*2-1`）。
- latent：`relay_latent_size(672,1216,8)` = **84×152**（48 ch，18 帧），tokens/frame = 42×76 = **3192**；
  默认 `chunk = 32768 // 3192 = 10`，`18 > 10 + 7` ⇒ **chunks `(0,10,store=T)` + `(10,8,store=F)`**（无覆盖参数）。
- 噪声：固定 seed `torch.randn(1,48,18,84,152) → BF16`，ComfyUI 参考与 C++ `DitModelRunner` 喂**同一份** `de_x`。
- 参考：`model_options={"dtype": bfloat16}` 的 `dm._forward(x, t=1000, context=positive_conditioning,
  lq_pixels=lq)`（`cudnn.allow_tf32=False`）；参考前向 **20.31 s**。
- dump：`parity_dump.py --case dit_e2e` 5 张量 / **136.6 MB**（`de_x/de_lq/de_context/de_timestep/de_out`），
  位于 `tools/dump/dit_e2e`（`tools/dump/` gitignored）。

**实测（`dit_e2e_check`）**：

| 指标 | 值 |
|---|---|
| default plan | `(0,10,T),(10,8,F)`，`uses_cache=true` |
| C++ forward | **13.23 s**（CUDA event 13232 ms） |
| latent max_abs | **0.7891**（12.26% × ref peak 6.438） |
| latent mean_abs | 0.01698 |
| latent PSNR | **48.77 dB**（`10·log10(ref_absmax²/MSE)`，判据 ≥40） |
| bit-exact | 1,189,930 / 11,031,552（10.79%） |
| 显存 | weights 后 free 6324 MiB；`DitModelRunner` alloc 后 free 540 MiB（delta 5784 MiB）；forward 后 free≈0 MiB（12 GB 接近打满） |

- 该用例覆盖了 T6.3/T6.4 没有同时覆盖的「默认常量 + 真实 720p 网格 + 18 关键帧 10+8 两 chunk + 真实关键帧 LQ」。
- ⚠️ **显存余量**：12 GB 卡上 `DitModelRunner`（权重 5.16 GB + runner/Top workspace + 30 层 cache 1.8 GB）几乎打满
  （free≈0）；T7 串接 Flash 前必须释放 `DitModelRunner` 的 caches/workspace（或做 T8 工作区复用优化），否则会 OOM。
- 23 项回归全绿。

### 3.22 pipeline 调度 / 噪声 / 1 步 euler（`T7.1` 实测）

上游事实（`model_vsr.py:31-38`、`comfy/samplers.py` KSampler / simple_scheduler、
`comfy/model_sampling.py:294-336` ModelSamplingDiscreteFlow + CONST、`comfy/k_diffusion/sampling.py` sample_euler）：

```text
keyframes = list(range(0, frames-1, 15)) + [frames-1]
latent_h = ceil(H/(latent_stride*2))*2；latent_w = ceil(W/(latent_stride*2))*2
KSampler(1, cfg=1, euler, simple, denoise=1)：
  sigmas = simple_scheduler(ms, 1) = [1.0, 0.0]
  timestep = ms.timestep(sigma) = sigma * multiplier = 1000.0
  采样器输入 x 是 FP32 噪声（prepare_noise 生成 float32；latent_image 也是 float32）
  apply_model：xc = x.to(model_dtype BF16)；model_output(v) = Dit(xc,...) → BF16
  denoised = calculate_denoised(sigma=1, v.float(), x) = x_f32 - v_f32
  sample_euler：d=(x-denoised)/1；dt=0-1；out=x+d*dt；inverse_noise_scaling(sigma=0) 除以 1
  实测 sigma=[1,0] 时 out == x - v.float()（FP32）逐位相等（100000/100000）
```

实现（`pipeline.{h,cpp}` + `ops::euler_one_step_f32`）：

- `relay_keyframes(frames)`：`range(0, frames-1, 15)+[frames-1]`；`frames<=0` 抛 `invalid_argument`。
- `relay_latent_size(height,width,latent_stride)`：`ceil(x/(stride*2))*2`；返回 `{height,width}`。
- `OneStepSchedule one_step_schedule()`：`{sigma=1.0f, sigma_next=0.0f, timestep=1000.0f}`。
- `euler_one_step(out, x, v_bf16, count, stream)`：`out[i] = x[i] - float(v[i])`（FP32，`__fsub_rn`），
  对应 ComfyUI sigma `[1,0]` 的 flow 1 步 euler。
- `generate_noise(count, seed)`：splitmix64 + Box–Muller 生成 FP32 N(0,1)；**不逐位复现 torch Philox**
  （`PARITY.md` #23：对拍时喂同一份噪声；seed 只用于 C++ 自身可复现）。
- dump `parity_dump.py --case pipeline`（15 张量 / 1.0 MB）：真实 ComfyUI
  `relay_keyframes`（1,2,15,16,30,31,60,243,244 帧）、`relay_latent_size` 5 组分辨率、
  真实模型 `calculate_sigmas(ms,"simple",1)` → `[1,0]` / `timestep` `[1000]`、
  `sample_euler` + `CONST.calculate_denoised` 的 `out=x-v`（100000 元素）。
- 实测（`pipeline_check`）：
  - keyframes 9 组全部与 ComfyUI 相等；latent 尺寸 5 组全等（672×1216→84×152 等）
  - sigmas `[1.0,0.0]`、timestep `1000.0` bit-exact
  - `euler_one_step` vs `pipe_euler_out`：**100000/100000 bit-exact（max_abs=0）**
  - noise：mean=-0.0010、std=1.0003、deterministic、seed-dependent、finite；奇数长度可用
  - 24 项回归全绿

### 3.23 整链视频 I/O（`T7.2` 实测）

**新增文件与接口**

- `src/engine/media.{h,cpp}`（CMake `relay_media`，链接 `tela_core`）：
  - `ClipProbe probe_clip(path)`：用 `ffprobe -of default=noprint_wrappers=1` 分别查 v:0 / a:0；
    保存 `width,height,fps_num,fps_den,fps,video_codec,has_audio,audio_rate,audio_channels,audio_codec`。
    帧率保留**原始有理数**（优先 `avg_frame_rate`，回退 `r_frame_rate`，转整数后约分），不经过 double 反推。
  - `Clip read_clip(path, max_frames=0)`：`ffmpeg -f rawvideo -pix_fmt rgb24 -` 解成
    `[count,H,W,3]` RGB24（`-frames:v N` 可截前 N 帧）。
  - `write_clip(output, rgb, frame_count, w, h, fps_num, fps_den, VideoWriteOptions)`：
    `-f rawvideo -pix_fmt rgb24 -r fps_num/fps_den -i -` → libx264/yuv420p（默认 crf=16），
    可选 `audio_source` 时追加 `-i source -map 1:a:0 -c:a copy` **原样复制**音轨（不重编码）；
    `duration_seconds>0` 时加 `-t` 供 `--frames` 截短音轨；输出先写同目录临时文件再 `atomic_replace`。
    若指定 `yuv420p` 而宽/高为奇数，直接抛 `invalid_argument`。
  - ffmpeg/ffprobe 解析顺序：环境变量 `TELA_FFMPEG`/`TELA_FFPROBE` → `PATH` → 可执行文件目录（非 Windows 再加 `~/.local/bin`）。
- `PipelineOptions{PipelineStats}` / `run_pipeline(input, output, dit_ckpt, flash_ckpt, opts)`（`pipeline.{h,cpp}`）：
  1. `read_clip(input, max_frames)`；2. 关键帧 `relay_keyframes(F)`；
     3. **Stage A**：加载 DiT 权重 → `DitModelRunner(b=1, nk, lat_h, lat_w)` →
        `generate_noise` 上传 FP32 `x`、转 BF16 副本喂 `DitModelRunner::forward`（context 直接用权重里的
        `positive_conditioning`，timestep=1000）→ `euler_one_step(x_f32, x_f32, v_bf16)`（**原地**）→
        转 BF16 latent；**离开作用域释放 DiT 权重/runner 后才进入 Stage B**；
     4. **Stage B**：加载 Flash 权重 → `FlashDecoder::decode`（lq 为 `[F,H,W,3]` FP32 RGB/255）→
        `ops::nchw_f32_to_rgb24_u8` 把 `[1,3,F,out_h,out_w]` FP32 转成 `[F,out_h,out_w,3]`，D2H 下载；
     5. 写 mp4：`audio_source=input`，`fps_num/fps_den` 原样传入，`max_frames` 截短时 `-t frames/fps`。
  - `ops::nchw_f32_to_rgb24_u8`：逐元素 `clamp(x*255,0,255)` 后转 `uint8`（向零截断），与 ComfyUI `SaveVideo`
    的 `torch.clamp(frame[..., :3] * 255, min=0, max=255).to(torch.uint8)` 口径一致。
  - `euler_one_step_f32` 的 kernel 去掉 x/out 的 `__restrict__` 以允许原地调用；输出结果不变（T7.1 对拍仍 bit-exact）。

**实测（`tests/l0/pipeline_video_check.cpp`，25 项）**

- 合成样例（ffmpeg lavfi testsrc2 96×64 / 30000÷1001 fps / 5 帧 + sine AAC 32 kHz 立体声）：
  - `probe_clip`：96×64、fps 30000/1001、aac/32000/2；`read_clip` 5 帧；`max_frames=2` 返回前 2 帧且前缀逐字节一致。
  - 截短写出 2 帧 + `-t 2/24` + 音轨 copy：读回 2 帧、同尺寸/同 fps、有音频。
  - `run_pipeline` 全链：输出 **192×128（2×）**、5 帧、fps 30000/1001、AAC 32000/2；输出音轨解码 PCM 与输入**完全相同**。
    输出像素 mean≈78.7 / stddev≈89.7（非退化）；`max_frames=2` 截短链亦通过。
  - 计时（冷启动含权重加载）：read 79 ms、Stage A 1872 ms、Stage B 204 ms、write 59 ms。
- 真实输入 `EP001_SH01.mp4`（1216×672 / 24 fps / AAC 32 kHz）只取前 2 帧冒烟：
  输出 **2432×1344**、2 帧、fps 24/1、音轨保留；Stage A 3585 ms、Stage B 1013 ms、write 299 ms。
  打开真实输出首帧与 1:1 crop 目检：无黑帧、通道错位/反转、块状损坏或明显错位（测试用非 golden 噪声）。
- **25 项 L0 回归全绿**（24 项 `ALL OK` + convrot_spike 诊断正常结束）。

**已知限制（交由 T8.2）**

- 当前 `run_pipeline` 把全部输入帧 RGB24 与全部输出帧 RGB24 留在 host，且 `FlashDecoder::decode`
  一次分配整段输出 FP32（243 帧 1344×2432 ≈ 9.5 GB）与整段 lq FP32（≈2.4 GB）；
  12 GB 卡只能跑短片段/小尺寸（本轮用合成 clip + 720p 前 2 帧验证），整段 720p/243 帧需 T8.2 的
  流式写盘/显存规划（以及 T8 工作区复用）。Stage A→B 已按顺序释放 DiT 权重与 runner。

### 3.24 CLI（`T7.3` 实测）

- 入口：`src/apps/relayvsr/main.cpp`（CMake target `relayvsr`，链接 `relay_pipeline` + `tela_core`）。
- 用法：
  ```text
  relayvsr --video <input.mp4> --out <output.mp4> [--detail 0..1] [--frames N] [--seed S]
  ```
  另有 `--help/-h`，以及模型路径覆盖 `--dit <path>` / `--flash <path>`（未给时取
  `RELAY_DIT_CKPT` / `RELAY_FLASH_CKPT`，否则 `COMFYUI_ROOT`（默认
  `<ComfyUI_ROOT>`）下的 `models/diffusion_models/relayvsr_x2_lightx2v_int8_convrot.safetensors`
  与 `models/vae/relayvsr_flash_vae_x2_fp32.safetensors`）。
- 解析与退出码：
  - 支持 `--opt value` 与 `--opt=value`；重复选项、未知选项、位置参数、缺少选项值、空路径均报用法错误；
  - `--detail`：`from_chars` 完整解析，范围 `[0,1]` 且有限（拒绝 nan/inf/尾随字符）；
  - `--frames`：正整数 `1..INT_MAX`；`--seed`：十进制无符号 64-bit；
  - 解析/用法错误 → `stderr` 打印 `relayvsr: error: ...` + 一行 usage + 提示，退出码 **2**；
  - 输入/权重不存在或运行期异常 → `stderr` 打印 `relayvsr: error: ...`，退出码 **1**；
  - `--help/-h` 退出 0；成功时 stdout 打印帧数/输入输出尺寸/fps/keyframes、四阶段耗时和输出路径。
- 模型/输入检查在进入推理前完成：缺失输入报 `input video not found: <path>`，缺失权重报
  `DiT checkpoint not found` / `Flash checkpoint not found` 并提示对应 `--dit/--flash` 或环境变量。
- 测试：`tests/l0/cli_check.cpp`（CMake target `cli_check`）通过 `tela::os::Process` 子进程调用
  `build/relayvsr`，覆盖 `--help/-h`、缺必填/未知/位置参数/缺值/重复/非法值（detail 5 组、frames 5 组、
  seed 3 组）、缺输入/缺权重运行期错误，以及 `--video/--out/--detail/--frames/--seed` 合法完整运行
  （96×64→192×128，2 帧，fps 24/1 + AAC 32k 立体声）和 `--opt=value` 形式；**ALL OK (0 failures)**。
  另手工验证不传 `--dit/--flash` 走默认路径同样成功（2 帧、192×128）。

### 3.25 `[relay:perf]` 结构化遥测（`T8.3` 实测）

- 入口：`relay::format_perf_summary(const PipelineStats&)`（`models/relayvsr/pipeline.{h,cpp}`，读当前
  `tela::perf::state().snapshot()`；`run_pipeline` 用 `tela::perf::RunScope` 隔离每次运行，异常路径也清理）；
  `PipelineStats` 新增 `total_ms`；`src/apps/relayvsr/main.cpp` 退出前由 `run_pipeline` 打印一行。
- 单行格式（无换行）：
  ```text
  [relay:perf] cuda_graph=<ON(nodes=N,replays=M)|OFF(reason)|N/A>
    [fusion=ON|OFF(reason)]...
    fallback=<none|tag(xN:reason);...>
    read=<ms>ms dit=<ms>ms vae=<ms>ms decode=<ms>ms total=<ms>ms peak_vram=<MiB>MiB
  ```
  字段顺序固定；`fallback` 汇总（分号分隔、空白/分隔符替换为 `_`）：
  `snap.graph.off.warn` 的 graph 原因（`cuda_graph:<reason>`）、warn 的 fusion off
  （`<name>:<reason>`）、以及 `snap.notes` 所有 note（`<tag>(xN:<reason>)`，空 reason 用 `fallback`）。
  没有降级路径时恒为 `fallback=none`；非 warn 的 fusion OFF 只出现在 fusion 状态 token 里，不进 fallback。
- 融合状态（`tela::perf::State::record_fusion`）：
  - `modulate=ON`：DiT block / head 的 LayerNorm+shift+scale 融合 kernel（eager 与 `layer_ada_broadcast` 两种数值口径均为单 kernel）；
  - `swiglu=ON`：Flash FFN 的 `gate_up → SwiGLU` 融合激活 kernel（`ops::swiglu_bf16`）；
  - `rgb24_output=ON`：Stage B sink 的 `decoded_bf16_to_rgb24_u8` 融合裁剪/归一化/RGB24 转换；
  - `lq_norm_silu=OFF(bf16_unfused)`：DiT `lq_proj_in` 的 BF16 路径当前分两步跑 RMSNorm + SiLU
    （FP32 的融合 `ops::rms_norm_silu` 仅用于历史对拍，未进入 BF16 生产路径；这是如实上报，不是回退）。
- 回退/降级记录：
  - CUDA Graph capture 失败：`GraphCache` 记 `record_graph_off(k_off_capture_failed)`，Dit/Flash 始终补
    `note("cuda_graph_error", cap.error ? cap.error : "capture_failed")`，随后执行普通路径；
  - 所有 `perf::state().note(...)` 与 warn fusion off 都会进入 `fallback=`，并由单行摘要统一输出；
  - 实际全量运行中无回退：`fallback=none`。
- 实测（`tests/l0/perf_check.cpp`，CMake `perf_check`，19 项全过）：
  - fresh：`[relay:perf] cuda_graph=N/A ... fallback=none read=12.0ms ... peak_vram=512.0MiB`；
  - ON/OFF fusion 与 graph ON(`capture+replay=2`)；graph/fusion/note 回退聚合含
    `cuda_graph:capture_failed`、`fused_probe:shape_unsupported`、`cuda_graph_error(x2:...)`、空白清洗；
  - reset 清空 fusions/notes/graph。
- 实际 CLI 6 帧（96×64→192×128）示例：
  ```text
  [relay:perf] cuda_graph=ON(nodes=290,replays=4) modulate=ON lq_norm_silu=OFF(bf16_unfused)
  rgb24_output=ON swiglu=ON fallback=none read=136.4ms dit=1956.5ms vae=543.6ms decode=208.9ms
  total=2765.9ms peak_vram=1123.5MiB
  ```
  `cli_check` 增加断言：合法 6 帧运行恰有一行 `[relay:perf]`，含 `cuda_graph=ON(`、4 个 fusion token、
  `fallback=none` 与全部 stage/peak 字段。
- 回归：**28 项 `ALL OK` + convrot_spike 正常结束**（含新增 `perf_check`）。

### 3.26 L0 / L1 测试与 CTest（`T8.4` 实测）

**测试分层与 oracle 映射**

| 层 | 文件/目标 | oracle / 覆盖 |
|---|---|---|
| L0 | `tests/l0/ops_primitives_check.cpp` | 新增自包含 CPU oracle（不依赖 dump）：`add_bf16` / `add_row_bias_bf16` / `scale_bf16` 逐位一致；`silu_bf16`、`rms_norm_bf16`、`swiglu_bf16` 容差（max_abs ≤ 0.02~0.03）；`transpose_to/from_tokens_bf16` 互逆逐位；`slice_keyframe_bf16`、`lq_frame_to_nchw_bf16`、`lr_prepare_bf16` 逐位；`write_frame_f32` 裁剪/stride/bf16 舍入逐位；`euler_one_step_f32` 分离/原地逐位；`nchw_f32_to_rgb24_u8` 与 `decoded_bf16_to_rgb24_u8` 的 clamp/截断/crop 逐字节；4 条错误路径。20 项全过 |
| L0 | 既有 ops 检查 | `ops_pixel_shuffle`（bit-exact）、`ops_bicubic`（bit-exact）、`ops_rope`（bit-exact）、`ops_time`（sin/time/projection/modulate）、`ops_patch`（patchify/GEMM/unpatchify）、`ops_lq_proj`（lq projection）、`ops_flash_encoders`（conv stacks/RMSNorm/SiLU）、`ops_window_attn`/`ops_window_attn_calls`（GQA/clamp/逐平面窗口/真实形状）、`dit_cache_check`（int8 K/V cache store/synthetic ties）、`stream_check`（ClipWriter 错误路径） |
| L0 | 模块对拍 | `config_check`、`flash_condition/video/finish/decode/e2e_check`、`dit_block/cache/chunk/full/e2e_check`、`pipeline_check`、`pipeline_video_check`、`cli_check`、`graph_check`、`perf_check`、`convrot_spike` |
| L1 | `tests/l1/model_check.cpp`（目标 `l1_model_check`） | 真实 DiT 权重：1434 张量全部 mapped/skipped、30 层 payload/arena、head/conditioning 绑定；2 帧（latent 12×20，lq 90×150）`DitModelRunner` 两次普通前向逐位一致、输出有限/非零。真实 Flash 权重：200 张量（198 mapped + 2 ignored）、F32→BF16 max_rel ≤ 2^-8、`fixed_workspace_bytes()>0`；4 帧（latent 16×24，lq 120×184）`decode_stream` 两次 RGB24 逐字节一致、非退化。13 项全过 |
| L1 | 权重加载 | `dit_weights_check` / `flash_weights_check`（已注册为 CTest L1 label）：张量字节闭合与权重抽检 |

**CTest 接入**

- `CMakeLists.txt` 启用 `enable_testing()`，在末尾注册 32 项；`relay_add_test` 统一设置 `LABELS(l0|l1)`、`RUN_SERIAL TRUE`、`TIMEOUT 1200`；
  缺少对应 dump manifest 或权重文件的用例在 configure 时 `DISABLED`（deferred 而非假绿）。
- 可覆盖路径（CMake cache）：`RELAY_TEST_DUMP_DIR`（默认 `tools/dump`）、`RELAY_TEST_WORK_DIR`（默认 `build/ctest_work`）、
  `RELAY_DIT_CKPT` / `RELAY_FLASH_CKPT`（默认本机 ComfyUI 路径）。
- 运行：
  ```bash
  ctest --test-dir build --output-on-failure       # 32/32 passed
  ctest --test-dir build -L l1 --output-on-failure # 3 项 L1
  ```
- 实测：**100% tests passed, 0 failed out of 32**（Label：L0 29 tests / L1 3 tests；real 79.39 s）。
  新增 `ops_primitives_check` 20/20、`l1_model_check` 13/13 均 ALL OK；既有对拍/整链测试全部回归通过。

### 3.27 perf_lint 静态性能检查（`T8.5` 实测）

**工具与扫描范围**

- `scripts/perf_lint.py`：仅依赖 Python 标准库的静态检查器；默认严格模式，任何未标注违规即退出码 1。
  扫描根为 `src/` 与 `apps/`（当前 CLI 位于 `src/apps/relayvsr/`，同时兼容未来的顶层 `apps/`），
  扫描 `.cpp/.cu/.h/.cuh`；空树或 layout 分类计数为 0 时自检失败（fail-closed）。
- 用法：
  ```bash
  python scripts/perf_lint.py            # 严格模式，零违规才返回 0
  python scripts/perf_lint.py --report   # 输出按规则/文件分类明细（有违规仍返回 0，配 --strict 可强制失败）
  python scripts/test_perf_lint.py       # 9 项无 GPU/编译器依赖的自测
  ```
- 违规修复方式：修复真实热点路径问题；不可消除的冷路径例外必须在同一行或上一行写
  `// perf-lint-ok: <非空原因>`（或 `// perf-lint: allow (<原因>)`），空原因不算豁免。

**规则集（从 tela 移植并适配 RelayVSR 布局）**

| 类别 | 规则 |
|---|---|
| CUDA 同步/分配 | `device-sync`（任意 `cudaDeviceSynchronize`）；`hot-path-sync-alloc`（`src/models/` 内 `cudaStreamSynchronize`/`cudaMalloc`/`cudaFree`/Async/Managed）；`hot-event-sync`（`cudaEventSynchronize`、host `.sync()`/`.sync_nothrow()`） |
| 错误与资源 | `sticky-cuda-error`（`!= cudaSuccess` 后无 `cudaGetLastError`/throw 清理）；`raw-host-pin`；`static-dev-mailbox`；`unbounded-pin` / `zero-headroom-pin`；`bad-trim-gate` / `advise-without-trim` |
| 热点与平台 | `uncached-lt-heuristic`；`hot-getenv`；`win32-narrow-fopen-or-rename`；`msvc-nested-lambda-capture`（nvcc host 代码 MSVC C3495）；`pdl-missing-wait` |
| 架构与遥测 | `layer-include-leak` / `model-leak-identifier`（`src/engine/` 边界）；`note-shadowing-perf-field`（禁止 `note()` 覆盖 `[relay:perf]` 顶层字段）；`raw-relay-perf-log`（DiT 文件内禁止裸打 `[relay:perf]`）；`silent-fusion-bypass` / `branch-fusion-fallback`；`magic-eviction-heuristic`；`unguarded-optional-data` |

**首轮扫描与修复（7 处 `hot-path-sync-alloc` → 0）**

- `src/models/relayvsr/pipeline.cpp`：`DeviceBuffer<T>` 由裸 `cudaMalloc`/`cudaFree` 改为持有 `tela::Arena`
  （RAII；保留原 move-only 语义与零元素报错）；
  Stage A 末尾同步改 `tela::gpu::sync_setup(stream.get())`；Stage B 每帧 D2H 后同步改
  `tela::gpu::sync_download(stream.get())`。
- `src/models/relayvsr/dit.cpp`：一次性 RoPE id 上传后的同步改 `tela::gpu::sync_setup(stream)`。
- `src/models/relayvsr/flash_weights.cpp`：权重上传循环末尾同步改 `tela::gpu::sync_setup(stream)`。
- 以上同步仍保持相同 stream 同步语义，仅通过 `core/check.h` 的冷路径 helper 统一入口，避免热路径目录出现裸 CUDA 同步/分配。

**实测结果**

- `python scripts/perf_lint.py --report` → `perf-lint report: 0 violation(s)`；
  `python scripts/perf_lint.py` → `perf-lint OK (0 violations; {'src_files': 21, 'app_files': 1, 'hot_files': 18, 'dit_files': 4, 'cu_files': 2, 'engine_files': 2})`，退出码 0。
- `python scripts/test_perf_lint.py` → `PASS test_perf_lint (9/9)`（覆盖 DIT 正则、perf 字段遮蔽、裸 perf 日志、热点同步/分配与注释豁免、device-sync/sticky error、MSVC 嵌套 lambda、空树 fail-closed、live repo 零违规）。
- 重建后完整回归：`ctest --test-dir build --output-on-failure` → **32/32 passed**（real 101.82 s；L0 29 + L1 3），数值与行为无回退。

### 3.28 单进程多视频 batch / 模型常驻（`T9.1` 实测）

**核心改动**

- `pipeline.{h,cpp}` 新增 `PipelineSession`：构造时一次性加载 DiT + Flash 权重并持续持有；
  `run(input, output, options)` 只创建该片的 `DitModelRunner` / `FlashDecoder` / `ClipWriter` 工作空间，
  片间不卸载/重载权重。`dit_load_ms()` / `flash_load_ms()` / `dit_weight_bytes()` / `flash_weight_bytes()`
  暴露加载统计。`run_pipeline()` 保留为“构造一个 session 并跑一片”的便捷入口，因此单片模式与 batch
  行为一致；权重加载时间不计入 `PipelineStats` 阶段耗时/总耗时（`total_ms` 从读片开始）。
- `src/apps/relayvsr/main.cpp` 新增 `--batch <jobs.json>`（与 `--video/--out` 互斥）与 `--stop-on-error`。
  manifest 顶层支持 `detail/seed/frames/noise_file`，单任务字段覆盖顶层；CLI 显式参数覆盖顶层默认。
  相对 `video`/`out`/`noise_file` 按 manifest 所在目录解析；字段类型/范围/未知字段在启动前校验（exit 2）。
- 失败隔离：单个任务失败（输入缺失/解码/运行期异常）默认打印 failed 并继续下一片；`--stop-on-error`
  立即停止；有失败或未执行任务时退出码 1。权重加载失败直接退出码 1。

**manifest 示例**

```json
{
  "detail": 0.25,
  "seed": 5,
  "frames": 2,
  "jobs": [
    {"video": "in/a.mp4", "out": "out/a.mp4", "detail": 0.5, "seed": 42, "frames": 3},
    {"video": "in/b.mp4", "out": "out/b.mp4"}
  ]
}
```

**日志约定**

- 启动一次：`[relay:batch] models_loaded dit_load_ms=... flash_load_ms=... dit_mib=... flash_mib=...`
- 每片：`[relay:batch] job=i/N status=running ...`，随后原样输出该片 `[relay:perf]` 与 `[relayvsr]` 摘要；
  成功后 `[relay:batch] job=i/N status=ok total_ms=...`，失败打印 `status=failed error=...`
- 结束：`[relay:batch] summary jobs=N ok=K failed=F not_run=R`

**实测（RTX 3060 12 GB）**

- `batch_check`（新增 L0，权重依赖）：**53/53 检查通过**。两片（96×64/5 帧带 AAC、64×48/5 帧无音轨）
  分别覆盖 job 覆盖字段与 manifest 顶层默认，输出与单视频模式 **逐字节一致**；`models_loaded` 只出现
  1 次、`[relay:perf]` 2 条；默认继续/`--stop-on-error`/缺字段等边界全部通过。
- 小片端到端：原生 batch 两片 3.5 s（模型加载 1720+288 ms 一次；逐片模式约 6.0 s）。
- 720p/243 帧（`SHOT-04.mp4`，10.125 s）+ 2 帧小片串联：模型只加载一次（dit 1680.3 ms / flash 270.2 ms）；
  243 帧片 `total=70243.9 ms`、`cuda_graph=ON(nodes=290,replays=256)`、`fallback=none`，紧接着小片
  0.42 s 完成（不再加载权重）；nvidia-smi 100/500 ms 采样峰值 **11616 MiB / 12288 MiB**（常驻 Flash
  BF16 59.4 MiB；DiT arena 4923.9 MiB）。
- 完整回归：`ctest --test-dir build --output-on-failure` → **33/33 passed**（L0 30 + L1 3，real 113.98 s）；
  `scripts/perf_lint.py` → 0 violations；`scripts/test_perf_lint.py` → 9/9 PASS。

**技能配套**

- `relayvsr-batch-upscale` 检测到 `relayvsr --help` 含 `--batch` 时自动把待渲染任务写入
  `_native_batch.json` 并单进程执行（否则回退逐片，也可用 `--no-native-batch` 强制回退）；
  从 `logs/batch.log` 按任务拆分 `logs/<id>.log`，继续输出原有 `report.csv` / `report.md`。

## 4. 权重张量清单

### 4.1 DiT（`relayvsr_x2_lightx2v_int8_convrot.safetensors`）

**metadata `config`**（单一事实源）：

```json
{"patch_size": [1,2,2], "num_attention_heads": 24, "attention_head_dim": 128,
 "in_channels": 48, "out_channels": 48, "text_dim": 4096, "freq_dim": 256,
 "ffn_dim": 14336, "num_layers": 30, "cross_attn_norm": true,
 "qk_norm": "rms_norm_across_heads", "eps": 1e-06, "rope_max_seq_len": 1024,
 "lq_proj_hidden_dim1": 768, "lq_proj_hidden_dim2": 3072,
 "spatial_window_size": [22,40], "temporal_context_frames": 4, "upscale_factor": 2}
```

metadata `format` = `relayvsr-wan-x2-v1`。dtype 分布：F32×300、BF16×534、I8×300、U8×300。

每层（`blocks.{0..29}.`）47 个张量：

| 张量 | dtype | shape |
|---|---|---|
| `self_attn.{q,k,v,o}.weight` | I8 | `[3072, 3072]` |
| `self_attn.{q,k,v,o}.weight_scale` | F32 | `[3072, 1]` |
| `self_attn.{q,k,v,o}.bias` | BF16 | `[3072]` |
| `self_attn.{q,k,v,o}.comfy_quant` | U8 | `[72]`（JSON 字节） |
| `self_attn.norm_{q,k}.weight` | BF16 | `[3072]` |
| `cross_attn.{q,k,v,o}.{weight,weight_scale,bias,comfy_quant}` | 同上 | 同上 |
| `cross_attn.norm_{q,k}.weight` | BF16 | `[3072]` |
| `ffn.0.weight` / `.weight_scale` / `.bias` / `.comfy_quant` | I8 / F32 / BF16 / U8 | `[14336, 3072]` / `[14336,1]` / `[14336]` / `[72]` |
| `ffn.2.weight` / `.weight_scale` / `.bias` / `.comfy_quant` | 同上 | `[3072, 14336]` / `[3072,1]` / `[3072]` / `[72]` |
| `modulation` | BF16 | `[1, 6, 3072]` |
| `norm3.weight` / `norm3.bias` | BF16 | `[3072]` |

非 block 张量：

| 张量 | dtype | shape |
|---|---|---|
| `patch_embedding.weight` / `.bias` | BF16 | `[3072, 48, 1, 2, 2]` / `[3072]` |
| `lq_proj_in.conv1.weight` / `.bias` | BF16 | `[768, 192, 1, 1]` / `[768]` |
| `lq_proj_in.conv2.weight` / `.bias` | BF16 | `[3072, 768, 3, 3]` / `[3072]` |
| `lq_proj_in.linear.weight` / `.bias` | BF16 | `[3072, 3072]` / `[3072]` |
| `lq_proj_in.norm1.weight` / `norm2.weight` | BF16 | `[768]` / `[3072]` |
| `positive_conditioning` | BF16 | `[512, 4096]` |
| `text_embedding.{0,2}.{weight,bias}` | BF16 | `[3072,4096]`/`[3072]`、`[3072,3072]`/`[3072]` |
| `time_embedding.{0,2}.{weight,bias}` | BF16 | `[3072,256]`、`[3072,3072]` |
| `time_projection.1.{weight,bias}` | BF16 | `[18432, 3072]` / `[18432]` |
| `head.head.{weight,bias}` | BF16 | `[192, 3072]` / `[192]` |
| `head.modulation` | BF16 | `[1, 2, 3072]` |

`comfy_quant` JSON（**逐字节校验**）：

```json
{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}
```

**张量构成与加载（`T2.2` 实测）**：

| 类别 | 数量 | 上显存 | 说明 |
|---|---|---|---|
| I8 权重 | 300 | 是 | 30 层 × 10 个线性层（self/cross 的 q,k,v,o + ffn.0 + ffn.2） |
| F32 `weight_scale` | 300 | 是 | `[N, 1]` per-output-channel |
| BF16 | 534 | 是 | norm / modulation / bias / lq_proj_in / patch_embedding / head / text & time embedding / positive_conditioning |
| U8 `comfy_quant` | 300 | **否** | 只逐字节校验后丢弃，共 21,600 B |
| **合计** | **1434** | **1134 上传** | 5,163,130,240 B 上传 + 21,600 B 跳过 = 文件 payload 5,163,151,840 B |

加载后实测：Arena 容量 5,163,130,368 B（对齐填充仅 **128 B**），`cudaMemGetInfo` 显存增量 5,163,188,224 B（4924 MiB），与文件大小吻合。

实现要点（`src/models/relayvsr/dit_weights.{h,cpp}`）：

- **两遍**：`collect()` 只校验 + 用 `Bump::measure()` 算每个张量的 256 对齐偏移；`upload()` 再 `Arena::resize()` 并用 `PinnedUploader::upload_batch()` 批量 H2D。
- **完整性**：`consumed_` 集合记录每个被映射或显式忽略的张量名；遍历 `file.names()` 确认无遗漏，重复映射也报错。
- **int8 线性层**直接填进 `h3::linear::Weight{codes, scale, bias, rows, cols}`（`scale` 是 per-channel `float*`，与 tela 的 int8 路径一致）。

### 4.2 Flash（`relayvsr_flash_vae_x2_fp32.safetensors`）

metadata `config`：

```json
{"variant": "S", "condition_mode": "endpoints", "upscale_factor": 2, "window_size": 2,
 "temporal_rope_policy": "current_relative", "gradient_checkpointing": "none",
 "spatial_attention": {"type": "query_centered", "video_window_size": [24,24],
   "start_condition_window_size": [48,48], "end_condition_window_size": [48,48],
   "condition_self_window_size": [48,48], "backend": "auto"}}
```

全部 200 个张量为 **F32**。分组：`backbone` 180（10 层 × 18）、`lr_encoder` 9、`condition_encoder` 3、`spatial_head` 2（`[1024,512]`+bias）、`residual_projection` 2（`[768,1024]`+bias）、`condition_rgb_projection` 2（`[768,1024]`+bias）、`condition_type_embedding` / `video_type_embedding` 各 1（`[1,1,512]`）。

> ⚠️ `condition_rgb_projection.*` 在 `RelayFlash.__init__` 中**没有对应模块**，加载时必须忽略（否则 strict 加载会失败）。

每层（`backbone.blocks.{0..9}.`，18 个张量）：

| 张量 | shape |
|---|---|
| `attention.query.{weight,bias}` | `[512, 512]` / `[512]` |
| `attention.key.{weight,bias}` | `[128, 512]` / `[128]` |
| `attention.value.{weight,bias}` | `[128, 512]` / `[128]` |
| `attention.condition_key.{weight,bias}` | `[128, 512]` / `[128]` |
| `attention.condition_value.{weight,bias}` | `[128, 512]` / `[128]` |
| `attention.key_norm.weight` / `value_norm.weight` | `[64]` |
| `attention.output.{weight,bias}` | `[512, 512]` / `[512]` |
| `attention_norm.weight` / `feed_forward_norm.weight` | `[512]` |
| `feed_forward.gate_up_proj.weight` | `[2816, 512]`（无 bias） |
| `feed_forward.down.weight` | `[512, 1408]`（无 bias） |

非 block：`lr_encoder.layers.{0,2,4,6}`（nn.Sequential 里 SiLU 占掉奇数位）+ `lr_encoder.norm.weight [512]`；`condition_encoder.projection.weight [512,48,1,1]` + bias + `norm.weight [512]`。

**结构参数从张量 shape 推导（metadata 里没有）**——`T2.1` 实现的规则：

| 参数 | 推导来源 | 值 |
|---|---|---|
| `dim` | `attention.query.weight` 的 `[0]` | 512 |
| `head_dim`（注意力） | `attention.key_norm.weight` 的 `[0]` | 64 |
| `num_heads` | `dim / head_dim` | 8 |
| `kv_groups` | `key.weight[0] / head_dim` | 2 |
| `hidden_dim` | `feed_forward.down.weight` 的 `[1]` | 1408 |
| `latent_channels` | `condition_encoder.projection.weight` 的 `[1]` | 48 |
| `spatial_head_dim` | `spatial_head.0.weight` 的 `[0]` | 1024 |
| `residual_out` | `residual_projection.weight` 的 `[0]`（= `3 × 16²`） | 768 |
| `depth` | 连续存在的 `backbone.blocks.N.attention.query.weight` 数量 | 10 |
| `lr_encoder_channels` | `layers.{0,2,4,6}.weight` 的 `[0]` | `[64,128,128,512]` |

**权重里不存在、只能取自代码的常量**（`model_vsr.py:289-300`）：`eps = 1e-5`、`rope theta = 10000`、`rope axes_dim = [16,24,24]`（和为 64 = 注意力 head_dim）、`pixel_shuffle = 16`。

> ⚠️ **两个 `head_dim` 别混淆**：`RelayFlash.__init__` 的形参 `head_dim=1024` 指的是 `spatial_head` 的输出维度（`nn.Sequential(Linear(dim, head_dim), SiLU)`），**不是**注意力的 head_dim（后者是 `dim / num_heads = 64`）。`config.h` 里分别命名为 `spatial_head_dim` 与 `head_dim`。

**加载与精度（`T2.3` 实测）**：

| 项 | 值 |
|---|---|
| 文件张量 | 200 = **198 映射** + **2 忽略**（`condition_rgb_projection.{weight,bias}`，3,148,800 B） |
| 文件 payload | 127,736,832 B（F32） |
| 映射 source | 124,588,032 B（F32） |
| 显存（Arena） | 62,296,832 B（BF16 = source/2 + 2,816 B 对齐） |
| 转换元素数 | 31,147,008 |
| **max_rel** | **0.003891**（BF16 理论上限 `2^-8 ≈ 0.0039`） |
| **mean_rel** | **0.001410** |
| max_abs | 7.797e-03 |

**选 BF16 而非 FP16 的理由**：与 tela 的 `nn` 层（`Tensor<__nv_bfloat16>`）一致；BF16 的动态范围与 F32 相同（8 位指数），不会像 FP16（5 位指数）那样在权重或激活上溢出。

**BF16 精度说明**：BF16 有 **7 位显式尾数**（8 位有效精度），round-to-nearest 的相对误差上界是 `2^-8 ≈ 0.39%`——实测 max 0.389% / mean 0.141%，与理论吻合。ComfyUI 侧 `RelayVSR Flash` 的 `working_dtypes = [fp16, bf16, fp32]`，本身也可能以 bf16 运行，所以这档损失与 ComfyUI 同量级；实际画质影响由 `T5.5` 端到端对拍确认。

---

## 5. comfy_kitchen 语义

| 文件:行 | 内容 |
|---|---|
| `__init__.py:343-380` | `window_attention(q, k, v, windows, temporal_window=None, clamp=True, scale=None)` 公共 API 与语义文档 |
| `backends/eager/na.py:155-170` | `_axis_keys`：窗口起点 `low = arange(q0,q1) - window//2`，clamp 时夹到 `[0, size-window]` |
| `backends/eager/na.py:172-235` | **纯 PyTorch 参考实现**（tile + 逐 query 掩码 + SDPA），移植时以此为准 |
| `tensor/int8_utils.py` | `_build_hadamard(size)`：`h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`，`h = kron(h,h4)` 递推到 size，**归一化 `/sqrt(size)`**；`_rotate_weight` = `W_grouped @ Hᵀ`；`_rotate_activation` = `x_grouped @ H` |
| `backends/eager/quantization.py:899-907` | `quantize_int8_convrot_weight`：`H = _build_hadamard(group_size)` → `_rotate_weight` → per-row int8 |
| `backends/eager/quantization.py:985-1080` | `int8_linear`：convrot 时先旋转激活 → per-row int8 量化 → int8 GEMM → 乘 `x_scale * w_scale` → 加 bias |

**关键**：comfy 的 convrot（groupsize=256）是**稠密 256 点** Hadamard `H₂₅₆ = kron(h4,h4,h4,h4)/16`；`h4` 对称 ⇒ `H = Hᵀ`。

> `T1.2` 已验证：tela 的 int8 路径输出与 comfy_kitchen `int8_linear(convrot=True)` 的误差为 0.156（参考峰值 19.875，相对 0.79%），与 Python 侧模拟 `H₂₅₆` 的 0.158 一致——CUDA 后端与 eager 的口径一致，旋转阶数匹配。

### 5.1 窗口注意力实现要点（`T4.1` 实测）

**调用入口**：模型走公开 op `comfy_kitchen.window_attention(q, k, v, windows, temporal_window=..., clamp=...)`。
本机实测：该 op 与纯 PyTorch 参考 `backends/eager/na.py` 的差 `max_abs = 7.8e-3`（1 个 BF16 ULP），
**对拍用公开 op**（它就是模型的实际执行路径）。

**语义（`comfy_kitchen/__init__.py:343-380`）**：

- `q [B, Tq, H, W, NH, D]`；`k, v [B, Tk, H, W, KVH, D]`；`out` 同 `q` 形；
- `Tq` 个 query 平面是 `Tk` 个 key 平面的**最后 `Tq` 个**：query 平面 `t` 对应 key 平面 `last = t + Tk - Tq`；
- query 平面 `t` 关注 key 平面 `[max(0, last - tw + 1), last]`，`tw = temporal_window`（`None` ⇒ `Tk`，即全部平面）；
- 在 key 平面 `p` 内，位置 `(y, x)` 的 query 关注以自己为中心的窗口 `windows[p] = (wh, ww)`：
  - `low = pos - window / 2`（整除，偶数窗口全部是偶数）；
  - **`clamp=true`**：窗口先夹到 `(min(wh, H), min(ww, W))`，再整体**内移** `low = clamp(low, 0, size - window)`（NATTEN 风格，窗口永远完整落在网格内）；
  - **`clamp=false`**：窗口不动，被边界**截断**到 `[max(low, 0), min(low + window, size))`；
- GQA：第 `h` 个 query 头用第 `h / (NH / KVH)` 个 kv 头（与 torch SDPA `enable_gqa` 的 `repeat_interleave` 一致）；
- `scale` 默认 `head_dim ** -0.5`。

**实现（`src/models/relayvsr/window_attn.{h,cu}`，`namespace relay::window_attn`）**：

- `WindowAttnParams`：全部几何参数 + `window_hw[32][2]`（`window_count == 1` 所有平面共用；`== tk` 逐平面）。
  逐平面窗口只有 Flash video 用（`Tk ≤ 4`）；DiT 的 `Tk` 可达 chunk+3 甚至整段关键帧数，只走「共用」一条。
- `window_attention_naive`：每个 `(b, t, y, x, head)` query 一个 warp（block 128 线程 = 4 warp）；
  lane 持 `D/32` 个元素；逐 key 做 warp 归约点积 + **online softmax**（FP32），输出舍入回 BF16。
  只支持 `head_dim ∈ {64, 128}`（Flash 64 / DiT 128），其余抛 `std::invalid_argument`。
- **RoPE 不在这个核里**：调用方先用 `ops::apply_rope1`（interleaved，`T3.3` 已 bit-exact）旋转 q/k，
  再进 `window_attention_naive`——与 `model_vsr.py` 的调用顺序一致（RoPE 是独立一步）。

**实测（`ops_window_attn_check`，8 个配置，`tools/dump/window_attn`）**：

| 配置 | 覆盖 | max_abs | 相对峰值 | bit-exact |
|---|---|---|---|---|
| `wa_gqa_clamp` | NH4/KVH2, 3×5 窗, clamp | 7.81e-3 | 0.459% | 69.84% |
| `wa_dit_like` | Tq2/Tk5, tw4, 5×7 窗, D128, clamp | 3.91e-3 | 0.360% | 63.43% |
| `wa_dit_tail` | Tq3/Tk4, tw2（平面区间截断）, clamp | 7.81e-3 | 0.495% | 67.54% |
| `wa_flash_cond` | NH4/KVH1(group 4), 4×4 窗, clamp=false | 7.81e-3 | 0.368% | 69.53% |
| `wa_flash_video` | Tk4 逐平面窗 `[4,4]×2+[2,2]×2`, clamp=false | 7.81e-3 | 0.352% | 69.26% |
| `wa_cut_window` | 窗口 6×8 > 网格 4×5, clamp=false（截断） | 3.91e-3 | 0.228% | 70.23% |
| `wa_window_gt_grid` | 窗口 10×10 > 网格, clamp=true（夹到网格） | 3.91e-3 | 0.325% | 67.03% |
| `wa_batch2` | B=2, Tq2/Tk3, tw2 | 3.91e-3 | 0.307% | 68.55% |

全部 ≤ 1 个 BF16 ULP（相对峰值 ≤ 0.5%）。`ops_window_attn_check` 另验 6 条错误路径
（num_heads/kv_heads 不整除、tq>tk、head_dim 非 64/128、window_count 非 1/tk、窗口非正、h==0）。

### 5.2 三处调用点真实形状实测（`T4.2`）

golden 1216×672 的网格：latent = `ceil(672/16)*2 × ceil(1216/16)*2` = **84×152**（Flash 网格）
→ DiT patch 网格 **42×76**（latent / 2）。

| 调用点 | q / k,v 形状 | 窗口 | temporal | clamp | 说明 |
|---|---|---|---|---|---|
| DiT `dit_chunk` | q,k,v `[1,2,42,76,24,128]` | (22,40) | 4 | true | Tq=Tk=2（无 past）；q、k 各做 `apply_rope1`（axes `[44,42,42]`） |
| DiT `dit_past` | q `[1,2,…]`, k,v `[1,5,…]` | (22,40) | 4 | true | 3 past（已旋转的 cache 占位）+ 2 chunk；RoPE 只作用于最后 2 个平面 |
| Flash `fcond` | q `[1,1,84,152,8,64]`, k,v `[1,1,84,152,2,64]` | (48,48) | None→1 | false | q 与 k 同一份 t=0 freqs（axes `[16,24,24]`）；GQA group 4 |
| Flash `fvid` | q `[1,1,84,152,8,64]`, k,v `[1,4,84,152,2,64]` | `[(48,48),(48,48),(24,24),(24,24)]` | None→4 | false | `[cond0(t=0), cond1(t=0), rotate(past,t=-1), rotate(cur,t=0)]` |

**RoPE 在各调用点的分工（`model_vsr.py`）**：

- **DiT**：`chunk_freqs = freqs[:, start*tokens : end*tokens]`——整段 freqs 沿 s 切片，t 坐标是全局帧号；
  q 与 k（当前 chunk）共用同一份。past 的 K 是上一 chunk 旋转后存进 cache 的（int8+scale 反量化），不再旋转。
- **Flash condition**：q 和 `key_norm(key(x))` 都乘 t=0 的 freqs；返回的 cond K 是**已旋转**的，所有帧复用。
- **Flash video**：`project()` 里 q 乘 t=0 freqs，k 只做 `key_norm`**不旋转**；history 存的是未旋转的 k，
  用时才 `apply_rope1(past[0], freqs_past)`（`freqs_past = grid_rope(-1, …)`，t=-1）再进窗口注意力。

**实测**（`ops_window_attn_calls_check`；dump `tools/dump/window_attn_calls`，28 张量 / 524 MB）：

| 用例 | max_abs | 相对峰值 | bit-exact |
|---|---|---|---|
| `dit_chunk` | 1.953e-3 | 0.355% | 60.07% |
| `dit_past` | 9.766e-4 | 0.429% | 59.08% |
| `fcond` | 1.953e-3 | 0.505% | 59.63% |
| `fvid` | 9.766e-4 | 0.318% | 58.93% |

全部 ≤ 1 个 BF16 ULP。**dump 存的是 pre-RoPE 的 q/k + freqs**，C++ 侧自己
`ops::apply_rope1 → window_attention_naive`，因此 RoPE 与窗口的组合也在对拍范围内。

### 5.3 tile 化内核（`T4.3` 实测）

`window_attention_tiled`（`window_attn.cu`，与 naive 共用 `WindowAttnParams` 与全部窗口语义）。

- **block**：8×8 查询 tile（BM=64 = 4 warp × 16 行）；`grid = (tiles_x*tiles_y, tq, batch*num_heads)`；key tile BN=16。
- **每个 key 平面**：先算该 tile 的 union 矩形 `[ylo,yhi)×[xlo,xhi)`（与 naive 同公式；用 `min(y0+7,h-1)`/`min(x0+7,w-1)` 收窄边界 tile），
  按线性 key 下标 `j` 遍历：`ky = j / uw`（浮点倒数 + 校正，见 `div_uw`），`kx = j - ky*uw`。N = uh·uw。
- **数据通路**：Q/K/V 以 16B chunk + `swizzle_xor8(r, c, row_bytes)` 进 smem（无 padding）；
  Q/K 用 `ldsm4`（非转置）→ `mma.m16n8k16`（BF16→FP32）算 QKᵀ（`s[0]` = keys 0..7，`s[1]` = keys 8..15）；
  V 用 `ldsm4_t`（转置）→ PV。P 从 score fragment 直接 `pack_bf16` 成 A fragment（无需 shuffle）。
- **掩码**：每线程持两行（gid / gid+8）的窗口边界，在 score fragment 上按该列的 `(ky,kx)` 判定；无效 → `-1e30f`；
  尾部 key tile 的重复 key 由 `j >= n` 掩掉。
- **softmax**：`scale × log2e` 后在 FP32 做 online softmax（`ex2.approx`），同一 gid 的 4 lane 用 `shfl_xor` 1/2 归约。
- **输出**：`o / l` 后 `__floats2bfloat162_rn` 逐 32-bit 写回 `[b, t, h, w, nh, D]`。
- **资源**（ptxas）：D=64 → 128 regs / 0 spill / 12,288 B smem（4 block/SM）；D=128 → 165 regs / 0 spill / 24,576 B smem（3 block/SM）。

**ncu 实测（RTX 3060 sm_86，profiling 锁频约 1.29 GHz）**：

| 指标 | fvid（D=64，209×1×8 blocks） | dit_chunk（D=128，60×2×24 blocks） |
|---|---|---|
| duration | 8.16 ms | 10.88 ms |
| shared-load bank conflicts | **0** / 82.9M wavefronts | 96,836 / 75.5M（0.13%） |
| shared-store bank conflicts | 1,198 | 20,400 |
| issue active | 46.6% | 36.2% |
| warps active | 33.0% | 24.7% |
| Compute (SM) Throughput | — | 37.0% |
| L2 Hit Rate | — | 91.8% |

dit_chunk 的最大 stall 是 execution pipe throttle（43.7% 的 issue 间隔）——算力管道排队，**不是 memory/sync 的 idle gap**。
进一步优化（双缓冲、更大 tile、减少 union 浪费）留给 T8。

**对拍（与 naive 用同一参考、同一判据）**：

| 测试集 | tiled 相对峰值 | tiled bit-exact | naive bit-exact |
|---|---|---|---|
| 小配置 8 项（`ops_window_attn_check`） | 0.176%~0.495% | 76.99%~91.67% | 63.43%~70.23% |
| 真实形状 4 项（`ops_window_attn_calls_check`） | 0.318%~0.505% | 83.06%~90.47% | 58.93%~60.07% |

tiled 与参考的 bit-exact 比例反而更高（与参考的 tensor-core 累加顺序更接近），max_abs 与 naive 同一量级（≤ 1 个 BF16 ULP）。

### 5.4 性能基准（`T4.4`）

工具：`tools/bench_window_attn.cpp`（CMake target `bench_window_attn`）。确定性 xorshift 随机 BF16 输入；
CUDA event 计时，warmup 后按 ~500 ms 窗口自适应迭代（1..50 次取平均）。

| 用例 | 形状 | naive ms | tile ms | 加速比 | tile useful TFLOP/s |
|---|---|---|---|---|---|
| dit_chunk | b1 tq2 tk2 42×76 nh24 d128 | 139.36 | 7.56 | **18.4×** | 13.70 |
| dit_past | b1 tq2 tk5 42×76 nh24 d128 | 367.58 | 20.18 | **18.2×** | 13.68 |
| fcond | b1 tq1 tk1 84×152 nh8 kv2 d64 | 73.42 | 2.92 | **25.1×** | 16.28 |
| fvid | b1 tq1 tk4 84×152 nh8 kv2 d64 | 196.02 | 8.39 | **23.4×** | 14.54 |

- `useful TFLOP/s` = 有效 (query,key) 对数 × 4 × head_dim / 时间（不含 union 掩码浪费）；RTX 3060 BF16 tensor 峰值约 25 TFLOPS。
- 加速比 = naive / tile。naive 只有 0.62~0.75 TFLOP/s（每 query 一遍都在重读窗口 K/V）。
- 与 ncu 锁频数据一致（fvid 8.16 ms @1.29 GHz vs 8.39 ms 正常频率）。

---

## 6. tela 可复用清单（`third_party/tela/native`）

### 6.1 CMake target（`CMakeLists.txt`）

| 行 | 内容 |
|---|---|
| 21–23 | `CMAKE_CUDA_ARCHITECTURES` 默认 `86 89 120` |
| 96–100 | `h3_library(name)`：`GLOB_RECURSE` + `add_library STATIC` |
| 109–143 | `h3_kernels`：`GLOB_RECURSE src/kernels/*.cpp|*.cu`，排除 `w4a4_c.cu` 与 `*_120a.cu`（后者仅 sm_120a 启用时编） |
| 159–166 | `h3_nn`：`nn/norm.cpp` `nn/linear.cpp` `nn/mlp.cpp`，依赖 `h3_kernels` + `h3_lora` |
| 167–183 | `h3_common`：10 个 `models/common/*` 源文件，依赖 `h3_nn` `h3_gpu` `h3_plan` |
| 184–194 | `h3_engine_util`：`engine/{options,banner,media,inpaint}.cpp` |

### 6.2 关键接口

| 文件 | 要点 |
|---|---|
| `src/core/safetensors.h` | `Dtype{f32,f16,bf16,i8,u8,i32,i64,f64,f8_e4m3}`、`Safetensors::{has,at,metadata,names}`、`expect_tensor(file,name,dtype,shape)`、`read_into`、`write_safetensors`、`SafetensorsStreamWriter` |
| `src/core/os.h` | 进程（`os::Process`，media 用它调 ffmpeg）、文件、内存查询 |
| `src/core/{arena,bump,ring,heap,pinned_uploader}.h` | 显存/host 内存管理（RAII） |
| `src/core/perf.h` | `perf::state().note(tag, reason)`、`perf::Range`（NVTX） |
| `src/kernels/linear/linear.h` | `Format{int8,bf16,int4,nvfp4}`、`Weight{codes,scale,bias,rows,cols,...}`、`Coded`、`int8::{quantize,quantize_norm,multiply,multiply_gate,multiply_swiglu,quantize_weight}`、`bf16::*` |
| `src/kernels/linear/int8.cu` | L25 `group=256`、L26 `warps=7`；`rotate_group16` 调用点 L132/193/216/290/487/520/660/842/1481；L1728 `quantize_weight` |
| `src/kernels/linear/convrot.cuh` | L8–46 `rotate_group16`：16 点蝶形，归一化因子 `0.0625 = 1/16` |
| `src/kernels/flash/flash.h` | `Args{q,k,v,row_stride,head_stride,rows,q_heads,kv_heads,head_dim,Norm,rope(float2*),rope_pairs,Mask{causal,full},segments,prefix,prefix_rows,kv_out,out}`；`attend(args, stream)` |
| `src/kernels/attn/{attn,chunked}.h` | `Plan{Keys{all,routed,listed},...}`、`dense_begin/consume/finish`、`spark`（稀疏路由，**非窗口注意力**） |
| `src/kernels/conv/conv.h` | `Shape{n,d,h,w,c}`、`Pad`、`Format{fp16,int8,int8_rot}`、`prepare`、`convolve`（CUTLASS conv3d fprop）、`weight_at` |
| `src/kernels/norm/norm.h` | `norm::Range`、modulate/gate 入口 |
| `src/nn/tensor.h` | `Tensor<T>{data,rows,cols}`（2D token 视图）、`CodedTensor` |
| `src/nn/ctx.h` | `Ctx::measure()` / `Ctx::over(ptr,bytes,stream)`、`scope()`、`alloc<T>(rows,cols)` |
| `src/nn/norm.h` | `RmsNorm`、`LayerNorm`、`AdaNorm`（`layer()` → `center_mean=true`）、`Gate`、`add_inplace`/`add_gated` |
| `src/nn/mlp.h` | `Mlp{fc1,fc2,Activation{swiglu,gelu_tanh,gelu_exact,silu}}` |
| `src/nn/linear.h` | `Linear{w,format,path,branch,chunk_rows}`、`forward` / `add_to` / `quantize_norm` |
| `src/models/common/sampler.h` | `Sampler::euler`、`step_coeffs`、`shifted_schedule`、`steps::linear`、`noise_count` |
| `src/models/common/graph.h` | `GraphCache`、`capture_or_replay`、`GraphKey`/`WarmShapeKey` |
| `src/models/common/vram.h` | `usable_bytes` / `fit_resident` / `pick` |
| `src/engine/media.{h,cpp}` | `Clip{frames,count,width,height,fps,audio,audio_samples,audio_rate}`、`read_clip`、`write_clip(const h3_outputs&,...)`、`read_picture`、`read_pcm`、`concat_clips`。**实现走 ffmpeg 子进程**（`capture(ffmpeg(...))`），只依赖 `core/os.h` + `core/parse.h`，耦合点是 `h3_outputs`（来自 `include/h3/engine.h`） |

### 6.3 tela 的 int8 convrot 实现（T1.2 实测确认与 comfy 兼容）

- `int8.cu:25` `constexpr int group = 256`；
- `quantize_rows`（L114–166）里 **16 个线程（half warp）协作处理一个 group 的 256 个元素**，每线程持 16 个，调 `rotate_group16`；
- `convrot.cuh:8-46` 的 `rotate_group16` 是**完整 256 点 Hadamard**：转置 → 两级 h4 蝶形（stride 64 / 16）→ 转置回 → 两级 h4 蝶形（stride 4 / 1）→ 乘 `0.0625` 归一化；合起来即 `kron(H₁₆, H₁₆) = H₂₅₆`；
- `models/h3/dit_weights.cpp:34` 的 `k_quant_text` 与 RelayVSR 权重的 `comfy_quant` **字符串完全相同**，`dit_weights.cpp:368-372` 逐字节校验并要求 `weight_scale` 为 F32 `[N,1]`。

**T1.2 实测结论（2026-12-13）**：tela 的 int8 路径输出 vs comfy_kitchen `int8_linear(convrot=True, groupsize=256)` 的 `max_abs=0.156`（参考峰值 19.875，**相对 0.79%**）；Python 侧模拟 `H₂₅₆` 得到几乎相同的误差（0.158），而 `kron(H₁₆,I₁₆)` / `kron(I₁₆,H₁₆)` / 不旋转分别为 23.3 / 27.3 / 26.0。**旋转口径一致，官方权重可直接喂给 tela 的 int8 路径，无需新增旋转内核。**

---

## 7. 规模速查（720p / 90 帧示例）

| 量 | 值 |
|---|---|
| 关键帧数 | 7（`range(0,89,15)` = 0,15,30,45,60,75 + 89） |
| latent 网格 | 90 × 160（48 通道） |
| 每关键帧 token | 45 × 80 = 3,600 |
| DiT 总 token | 25,200（chunk 上限 32768 → 一次跑完，无 cache） |
| DiT 计算量（估算） | ≈ 280 TFLOP（INT8） |
| Flash 每帧 token | 90 × 160 = 14,400；每帧 ≈ 2.6 TFLOP，90 帧 ≈ 234 TFLOP |
| 输出 | 1440 × 2560 × 90 帧（BF16 约 2 GB，需流式写盘） |

> 以上计算量为理论估算。

---

## 8. ComfyUI 实测基准（T0.3，2026-12-13）

**输入**：`EP001_SH01.mp4` —— 1216×672，24 fps，**243 帧**，10.125 s，h264 + AAC 32 kHz 立体声

**输出**：`tests/golden/relayvsr_golden_ep001_sh01_2x.mp4` —— 2432×1344，24 fps，243 帧，h264 yuv420p + AAC 32 kHz 立体声，20,273,065 字节，sha256 `7c0ff4cade4c200fefd4a9c611e4a417df672090ab779b3442269e6875f35b2e`

**环境**：RTX 3060 12 GB，ComfyUI 0.45.2（DynamicVRAM 开启），工作流 seed `683228033644726`

| 阶段 | 耗时 | 备注 |
|---|---|---|
| 提交 → 产物下载完成（端到端） | **87 s** | 含模型加载、视频解码/编码、下载 |
| DiT（KSampler 1 步） | 14.84 s | RelayVSR **60 blocks** = 30 层 × **2 chunks** |
| ├─ DiT 纯前向 | ≈13 s | 稳态 2.90 block/s |
| └─ 采样器其余开销 | ≈2 s | |
| Flash 解码 243 帧 | ≈37 s | 稳态 ≈7.0 frame/s；每 15 帧一次 condition 切换掉到 ≈2.4 frame/s |
| 其余（加载 / 解码 / 编码 / 下载） | ≈35 s | DiT `4918 MB Staged` + Flash `118 MB Staged` |

**显存**（1 秒间隔采样 122 次）：峰值 **10,539 MiB**（12 GiB 的 85.8%），平均 5,143 MiB，任务前 93 MiB。

**关键观察**：

1. 243 帧 → 18 个关键帧 → `chunk = 32768 // 3192 = 10`，`18 > 10 + 7` ⇒ **触发 chunk 分块与 K/V cache**（60 blocks 而非 30）。对拍必须覆盖这条路径（`T6.2` / `T6.3`）。
2. Flash 每 15 帧一次的 condition 切换是明显速率尖峰（7.0 → 2.4 frame/s）——优化时值得单独立项。
3. 工作流 seed 固定为 `683228033644726`，同环境可复现该 golden；但 **C++ 端若用不同噪声，输出不可逐像素对比**——`T7.4` 必须按 PARITY.md 喂同一份噪声张量，golden 视频只作视觉与性能参照。
4. 复现命令：

   ```bash
   export COMFYUI_WF_DIR="<workflow dir>" COMFYUI_URL="http://127.0.0.1:8188"
   python <comfyui-cli>/scripts/comfyui_run.py run vsr \
     --video "EP001_SH01.mp4" \
     --out relayvsr_golden_ep001_sh01_2x --outdir "<repo>/tests/golden"
   ```
