# RelayVSR 开发文档

> 本文档描述**怎么建、怎么写、怎么验**。上游事实（ComfyUI 源码行号、权重清单、tela 接口）统一收在 [`REFERENCE.md`](REFERENCE.md)，任务拆分与状态在 [`TASKS.md`](TASKS.md)，会话进度在 `PROGRESS.md`。

---

## 1. 目标与范围

### 做什么

把 ComfyUI 0.45.2 的 RelayVSR 2× 视频超分链路改写成独立 C++20/CUDA 程序：

```text
mp4 → 关键帧抽取 → [Stage A] Wan 关键帧 DiT（1 步）→ [Stage B] Flash 逐帧解码 → mp4（2×，保留音轨）
```

### 不做什么

| 项 | 原因 |
|---|---|
| x4 模型 | 用户已确认不需要（x2/x4 权重形状相同，仅 metadata 区分） |
| 文本编码器（umT5） | RelayVSR 的文本条件是**权重内置**的 `positive_conditioning (512, 4096)`，无需 T5 |
| 多步采样 / CFG | 工作流锁死 1 步 euler、cfg=1（cfg=1 时 ComfyUI 只跑一次 cond） |
| 训练、量化、LoRA | 纯推理项目 |
| HTTP 服务 | 后期可选（tela 有 serve 模式可参考） |

### 验收口径

端到端输出与 ComfyUI 同一输入、同一噪声下的输出**画质对齐**（PSNR/SSIM 指标见 [`PARITY.md`](PARITY.md)），同时速度显著优于 ComfyUI。最终验收目标（`P8` 完成）：720p/90 帧在 RTX 3060 12 GB 上不 OOM、输出可流式写盘，端到端以 `[relay:perf]` 结构化摘要记录耗时与显存（当前实测见 README 与 `PARITY.md`）。

---

## 2. 复用策略

### 方案 A（当前采用）：把 tela 当模型无关运行时

> **发布仓库已内置 tela 运行时子集**：`third_party/tela/native/`（只含 `tela_core / tela_kernels / tela_gpu / tela_plan / tela_lora / tela_nn / tela_vram / tela_common` 及其 `third_party/{cutlass,nlohmann}`），`TELA_ROOT` 默认指向它，克隆后无需另装 tela。仍可用 `-DTELA_ROOT=...` 指向完整 tela 仓库。vendored 部分遵循 tela 的 BSL 1.1 许可（见 `third_party/tela/LICENSE` 与 `THIRD_PARTY_NOTICES.txt`）。

> ⚠️ **2026-12-15 tela 更新：`h3_*` → `tela_*` 整体改名**（namespace `h3::` → `tela::`，选项 `H3_TESTS` → `TELA_TESTS`，新增 `TELA_ROOFLINE_BENCH`）。
> 下表是改名前的名字，对应关系：`h3_core → tela_core`、`h3_kernels → tela_kernels`、`h3_common → tela_common`（其余同前缀）。
> 本项目已切到新名字；tela 新树还自带 `src/models/relayvsr/`（同名头文件），我们的 include 路径 `-I<repo>\src` 在前，取的是本项目的头。

tela 的 `native/CMakeLists.txt` 把模型无关部分拆成了独立 target，本项目只链接这些（现名 `tela_*`；改名前的 `h3_*` 对应关系见表下备注）：

| target | 内容 | 本项目用途 |
|---|---|---|
| `tela_core` | OS/进程/文件、Safetensors、Arena/Bump/Ring/Heap、PinnedUploader、check、perf | 全部 |
| `tela_kernels` | linear / attn / norm / conv / flash / common | int8、bf16、norm、conv、flash、l2/launch |
| `tela_gpu` | 硬件事实 | 全部 |
| `tela_plan` | 注意力调度 | 按需（传递依赖） |
| `tela_lora` | LoRA | 被 `tela_nn` 依赖，**带上但不使用** |
| `tela_nn` | Linear / Mlp / RmsNorm / LayerNorm / AdaNorm / Ctx | 全部 |
| `tela_vram` | `vram::{usable_bytes, self_used_bytes, ...}` | `pipeline.cpp` 显存统计（T8.2/T8.3） |
| `tela_common` | graph / sampler / vram / tile / fit / resample / tokenizer / hessian / quantize | `GraphCache` / `capture_or_replay`（T8.1）、vram、tile |

> 改名对应：`h3_core → tela_core`、`h3_kernels → tela_kernels`、`h3_gpu → tela_gpu`、`h3_plan → tela_plan`、`h3_lora → tela_lora`、`h3_nn → tela_nn`、`h3_common → tela_common`（namespace `h3::` → `tela::`）。

**不链接**：`tela_h3_dit`、`tela_h3_video_vae`、`tela_h3_audio_vae`、`tela_qwen3vl`、`tela_h3_pipeline`、`tela_engine`、`tela_w4a4`（H3 专属，约 2.4 万行）。

> ⚠️ **`add_subdirectory` 必须带 `EXCLUDE_FROM_ALL`**。`T0.2` 实测：不加时默认 `all` 会把 tela 的 145 个编译单元全部编译（H3 全部 + `tela.exe` + `tela_w4a4.dll`），耗时 **13 分钟**；加上之后默认 `all` 只剩本项目的可执行文件，H3 相关 target 一个都不编。

CMake 骨架（`T0.2` 已验证，完整文件见仓库根 `CMakeLists.txt`）：

```cmake
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "" FORCE)   # RTX 3060 = sm_86，必须在 add_subdirectory 之前
project(relayvsr LANGUAGES CXX CUDA)

set(TELA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/tela" CACHE PATH "tela 仓库根目录")
set(TELA_TESTS OFF CACHE BOOL "" FORCE)                   # 不编 tela 的测试
set(TELA_ROOFLINE_BENCH OFF CACHE BOOL "" FORCE)          # 不编 tela 的 benchmark
add_subdirectory("${TELA_ROOT}/native" tela_build EXCLUDE_FROM_ALL)

add_executable(relayvsr_smoke tests/l0/smoke.cpp)
target_link_libraries(relayvsr_smoke PRIVATE tela_common)   # 传递依赖 tela_vram/tela_nn/tela_kernels/tela_core/tela_gpu/tela_plan/tela_lora
```

已知代价与注意点（`T0.2` 实测）：

- `tela_kernels` 用 `GLOB_RECURSE`，即使加了 `EXCLUDE_FROM_ALL` 也会把 21k 行 CUDA 全编（含 `hessian_gptq.cu` 86 KB、`nvfp4_*` 约 130 KB）。全量 145 个编译单元实测 **13 分钟**（`-j 10`，20 逻辑核）；只构建本项目依赖链估计 8–10 分钟（未单独实测）。
- tela 的 `project(tela LANGUAGES CXX CUDA)` 在 `add_subdirectory` 内执行**没问题**（嵌套 project 正常，外层 `CMAKE_CUDA_ARCHITECTURES=86` 生效，`_120a` 目标文件被正确排除）。
- 内存 18.6 GB 可用，并行度 `-j 10` 实测稳定。
- 依赖 `third_party/cutlass`（13 MB，int8 GEMM 与 conv3d 都要）——随 tela 一起提供。

### 方案 B（后期可选）：vendor 最小闭包

> **2026-12-20 评估结论：T8.7 为 SKIP**（用户确认）。方案 A 已满足交付（增量编译数秒、ctest 32/32、perf_lint 0 违规）；vendor 需改 tela 三处源码并重跑全套对拍，收益仅换机首次构建 10–13 分钟，风险大于收益。触发条件：需独立仓库交付或 CI 首次编译成瓶颈时再评估（届时记录 tela commit hash）。

> **2026-12-28 发布更新**：发布仓库已把上述运行时子集直接 vendor 进 `third_party/tela/`（仅裁剪 CMake，不改 tela 源码），默认 `TELA_ROOT` 指向它；`-DTELA_ROOT=../tela` 仍可切回完整 tela 仓库。

把 `core/` + `kernels` 必需子集 + `nn/` + `models/common` 必需子集 + `third_party/cutlass` 拷进本仓库，自己显式列源文件。收益是首次编译快 3–5 倍、完全独立于 tela 演进。代价是必须动三处：

1. `kernels/linear/linear.cpp` 是 int8/bf16/int4/w4a8/nvfp4 五格式分发器，直接引用 int4/nvfp4 符号 → 裁 switch 或留 stub；
2. `nn/{linear,mlp,norm}.cpp` 都 `#include "lora/lora.h"` → 裁 `Linear::branch` 或保留 lora；
3. `models/common` 的 tokenizer（+97 KB `unicode.inc`）、hessian、horizon_basis、quantize 用不上。

**决策：先 A 跑通正确性，再评估是否 B。** 本项目最大的风险是数值对齐，不是编译时间。

### 命名空间约定

- vendored / 链接的 tela 代码保持 `h3::` 命名空间，**零改动**；
- 本项目新代码使用 `relay::`（`src/models/relayvsr/`、`src/engine/`、`src/apps/`）。

---

## 3. 架构与数据流

### 3.1 全链路

```text
mp4
 │  ffmpeg 子进程（core/os.h::Process）
 ▼
RGB 帧 [F,H,W,3] uint8 + PCM 音频 + fps
 │
 ├─ 关键帧索引 keyframes = range(0, F-1, 15) + [F-1]          （model_vsr.py:31）
 │   LQ 帧归一化到 [-1,1]，pad 到 (latent_h*8, latent_w*8)
 ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage A · Wan 关键帧 DiT（30 层，int8 convrot 256）         │
│   输入  噪声 latent [1,48,K,lh,lw]，timestep = 1000         │
│         LQ 关键帧 [1,3,K,H,W]                               │
│   内部  lq_proj_in(lq) + patch_embedding(noise)             │
│         → 30 × [窗口自注意力(22×40, 时间 4 平面) +          │
│                  cross-attn(512 token) + GELU FFN]          │
│         → head → unpatchify                                 │
│   输出  latent [1,48,K,lh,lw]                               │
└─────────────────────────────────────────────────────────────┘
 │  1 步 euler（flow）：out = x - v
 ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage B · Flash 逐帧解码（10 层，GQA 8 头 / 2 KV 组）       │
│   每 15 帧：prepare_condition(关键帧 latent) → K/V           │
│   每帧：lr_encoder(LQ) + 窗口注意力(2 条件平面 48×48        │
│         + 上一帧 history + 当前帧 24×24) → spatial_head     │
│         → pixel_shuffle(16) 残差 + bicubic 上采样           │
│   输出  [F, 2H, 2W, 3]                                      │
└─────────────────────────────────────────────────────────────┘
 │  ffmpeg 子进程编码（rgb24 rawvideo → h264）+ 原音轨
 ▼
mp4（2×）
```

### 3.2 关键尺寸推导（单一事实源：权重 metadata 的 `config`）

| 量 | 公式 | 720p 示例 |
|---|---|---|
| `latent_stride` | `16 / upscale_factor` = 8 | 8 |
| latent 网格 `lh × lw` | `ceil(H/16)*2 × ceil(W/16)*2` | 90 × 160 |
| token 网格 | `ceil(H/16) × ceil(W/16)` | 45 × 80 |
| 每关键帧 token | `ceil(H/16) * ceil(W/16)` | 3,600 |
| 关键帧数 `K` | `ceil((F-1)/15) + 1` | 90 帧 → 7 |
| chunk 帧数 | `max(1, 32768 // tokens)`；若 `K <= chunk + 7` 则一次跑完 | 9 → 一次跑完 |
| 输出 | `2H × 2W` | 1440 × 2560 |

**禁止在代码里硬编码这些数字**——一律从 `config` 解析（tela 的铁律：single source of truth）。

---

## 4. 模块设计

| 文件 | 职责 | 关键要点 |
|---|---|---|
| `models/relayvsr/config.{h,cpp}` | 解析 safetensors metadata 的 `config` JSON | DiT：`patch_size / num_attention_heads / attention_head_dim / in_channels / out_channels / text_dim / freq_dim / ffn_dim / num_layers / eps / upscale_factor`；Flash：`upscale_factor / window_size` 等 |
| `models/relayvsr/dit_weights.{h,cpp}` | 加载 DiT 权重 | 1,434 张量：300 个 int8 线性层（`weight` I8 `[N,K]` + `weight_scale` F32 `[N,1]` + `comfy_quant` U8 JSON 逐字节校验）其余 BF16；忽略 `condition_rgb_projection.*` 等 300 个 `comfy_quant`。**校验 `comfy_quant == {"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`**。5.16 GB 一次性驻留 Arena（T2.2） |
| `models/relayvsr/dit.{h,cpp}` | Wan DiT 整网 + 单层/分块/chunk 调度 | `modulate = LayerNorm(no affine) * (1+scale) + shift`（`x.numel()<16M` 走 eager BF16 口径）；FFN 是 **单分支 GELU-tanh**；cross-attn context 算一次 `text_embedding(positive_conditioning)`；`DitBlockRunner` / `DitChunkedBlocks` / `DitModelRunner`；单 chunk 路径接入 CUDA Graph（T8.1）；`lq_proj_in` BF16 逐帧在 `dit.cpp` 内（T3.6/T6.4） |
| `models/relayvsr/cache.{h,cpp}` | 跨 chunk K/V cache | 每层保存最近 3 个关键帧的 K/V，**int8 + 每行 scale**（`absmax/127`），按 `model_vsr.py:79-90` 的搬运规则（T6.2） |
| `models/relayvsr/flash_weights.{h,cpp}` | 加载 Flash 权重 | 200 个 F32 张量 → host 转 BF16 上传（实测 max_rel 0.003891）；显式忽略 `condition_rgb_projection.*`（T2.3） |
| `models/relayvsr/flash.{h,cpp}` | 逐帧解码器 | condition 路径每 15 帧一次；video 路径逐帧、依赖上一帧 history（**帧间串行**）；`detail` 缩放残差；`decode()` 与流式 `decode_stream()`；逐帧 CUDA Graph（T8.1）；`lr_encoder` / `condition_encoder` 在此（T3.7） |
| `models/relayvsr/window_attn.{h,cu}` | **窗口注意力内核** | query-centered 窗口 + 多 key 平面 + GQA + clamp/非 clamp。`window_attention_naive`（T4.1）与 `window_attention_tiled`（8×8 查询 tile、BN=16、`swizzle_xor8`、`tela::attn::ptx` `ldsm4/ldsm4_t/mma_bf16`，T4.3；实测加速 18.2–25.1×） |
| ~~`models/relayvsr/convrot256.{h,cu}`~~ | ~~256 点 regular Hadamard 激活旋转~~ | **不需要**：`T1.2` 证实 tela 的 int8 路径已实现 256 点 |
| `models/relayvsr/ops.{h,cu}` | 基础算子 | `pixel_unshuffle(8)` / `pixel_shuffle(16)` / bicubic（`align_corners=False`，A=-0.75）/ 两套 3D RoPE + `apply_rope1`（interleaved，FP64 频率）/ sinusoidal time embedding / `modulate_bf16_eager` / patchify + patch_embed GEMM + unpatchify / lq_proj_in 链路（FP32 与 BF16 版）/ Flash encoder 算子 / K/V cache 量化反量化 / `euler_one_step_f32` / `write_frame_f32` / `nchw_f32_to_rgb24_u8` / `decoded_bf16_to_rgb24_u8`（流式，T8.2） |
| `models/relayvsr/pipeline.{h,cpp}` | 串联 | 关键帧调度、噪声生成、1 步 euler、chunk 调度、Stage A→B、流式写盘、`format_perf_summary`（`[relay:perf]`，T8.3）；DiT 权重复用时释放、Stage A/B 作用域分离（T8.2）；`PipelineSession` 权重常驻会话与 `relayvsr --batch` 单进程多视频（T9.1） |
| `engine/media.{h,cpp}` | 视频 I/O | ffmpeg 子进程：`probe_clip` / `read_clip` / `write_clip` / `ClipWriter`（逐帧流式写盘 + 原音轨 `-c:a copy` + 有理数 fps + 原子替换；T7.2/T8.2） |
| `apps/relayvsr/main.cpp` | CLI | `relayvsr --video in.mp4 --out out.mp4 [--detail 0..1] [--frames N] [--seed S] [--noise-file P] [--dit P] [--flash P] [--help]`；`--batch jobs.json [--stop-on-error]` 单进程多片权重常驻（T9.1）；用法错 exit 2 / 运行期错 exit 1；文档见 README |
| `tests/l0/*` / `tests/l1/*` | 测试 | 33 项 CTest（`relay_add_test`，labels l0/l1，`RUN_SERIAL`，缺 dump/权重 disabled）；`ops_primitives_check` 20 项自包含 CPU oracle；`batch_check` 53 项单进程 batch；`l1_model_check` 13 项整模型权重加载 + 最小前向（T8.4/T9.1） |
| `scripts/perf_lint.py` | 静态检查 | 扫描 `src/` + `apps/` 的性能/正确性规则（device-sync、hot-path-sync-alloc、layer-include-leak、raw-relay-perf-log 等）；`--strict` / `--report`；`// perf-lint-ok: <reason>` 豁免（T8.5） |

### 4.1 窗口注意力语义（实现时严格照抄）

来自 `comfy_kitchen/__init__.py:343-380` 与 `backends/eager/na.py:172-235`：

- `q` 形状 `(B, Tq, H, W, nh, hd)`；`k/v` 形状 `(B, Tk, H, W, kv_heads, hd)`，`kv_heads` 整除 `nh`（GQA）；
- `Tq` 个 query 平面是 `Tk` 个 key 平面的**最后 `Tq` 个**；query 平面 `i` 关注 key 平面 `i + Tk - Tq` 及其前 `temporal_window - 1` 个；
- 在 key 平面 `p` 内，位置 `(y,x)` 的 query 关注以自己为中心的 `windows[p] = (wh, ww)` 窗口；
- `clamp=true`：边界窗口内移（NATTEN 风格）；`clamp=false`：直接被边界截断；
- `scale` 默认 `head_dim ** -0.5`。

三处调用：

| 调用点 | Tq / Tk | 窗口 | temporal | clamp |
|---|---|---|---|---|
| DiT 自注意力 | chunk 帧数 / `past + chunk` | `(22, 40)` | 4 | true |
| Flash condition | 1 / 1 | `(48, 48)` | 全部 | false |
| Flash video | 1 / 4（起条件、止条件、上一帧、当前帧） | `[(48,48),(48,48),(24,24),(24,24)]` | 全部 | false |

### 4.2 int8 convrot（风险最高处）

- 权重离线旋转：`W_rot = W_grouped @ Hᵀ`，`H = kron(h4,h4,h4,h4)/16`（256 点 regular Hadamard，`h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]`，**h4 对称** ⇒ `H = Hᵀ`）；
- 激活在线旋转：`x_rot = x_grouped @ H`（同一个 `H`），然后 per-row int8 量化；
- GEMM 后乘 `x_scale × w_scale`，再加 bias。
- **tela 现状（`T1.2` 实测确认兼容）**：`kernels/linear/int8.cu` 的 16 线程协作 `rotate_group16`（`convrot.cuh:8-46`）实际是**完整 256 点 Hadamard**（转置 → stride 64/16 蝶形 → 转置 → stride 4/1 蝶形 → `×0.0625`）。官方权重可直接走 tela 的 int8 路径，**不需要新增旋转内核**。实测误差 `max_abs=0.156`（参考峰值 19.875，相对 0.79%），与 Python 模拟 `H₂₅₆` 的 0.158 一致。

---

## 5. 构建

### 5.1 本机必须用 Ninja 生成器

本机 VS Build Tools 的 `MSBuild\Microsoft\VC\v170\BuildCustomizations` 里**没有** `CUDA *.props`（CUDA 安装时未勾选 VS 集成组件），Visual Studio 生成器会在 `CMakeDetermineCUDACompiler` 阶段直接失败。CUDA 自带的集成文件在 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\extras\visual_studio_integration\MSBuildExtensions\`，但没装进 VS——**不要为了省事去改 VS 安装目录**，用 Ninja 即可（CMake 直接驱动 `nvcc`/`cl`，不需要 VS 的 CUDA 集成）。

### 5.2 构建命令

```bash
# 一键（脚本内部 call vcvarsall.bat x64 + Ninja）
cd /e/github/RelayVSR && cmd //c "cd /d <repo> && tools\win_build.bat"
```

等价展开：

```bat
call "<VS2022BuildTools>\VC\Auxiliary\Build\vcvarsall.bat" x64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_MAKE_PROGRAM=<ninja.exe>
cmake --build build --parallel 10
```

> **Git Bash 调 `.bat` 的三个坑**（`T0.2` 全部踩过）：
> 1. `.bat` 必须 **CRLF** 换行——LF 会让 `goto`/label 解析错乱；
> 2. `.bat` 内容必须**全 ASCII**——cmd 按当前代码页（GBK）解析，UTF-8 中文注释会被当成乱码命令执行；
> 3. `cmd //c` 后带反斜杠路径 + 空格参数时 MSYS 转义会搞坏——用 `cmd //c "cd /d <绝对路径> && <bat> <参数>"` 最稳。

### 5.3 外部依赖

- CUDA Toolkit 12.8（本机已装，`nvcc` 在 PATH）
- MSVC 19.44（VS2022 Build Tools）+ CMake ≥ 3.28（本机 4.5.0-rc3）
- `ninja.exe`（在 PATH 上，或用 `RELAY_NINJA` 指定）
- `ffmpeg` 在 PATH（tela 的 `engine/media.cpp` 用子进程调用，不链接 libav）
- cutlass / nlohmann 随 tela 的 `native/third_party` 提供

---

## 6. 编码规范（沿用 tela 的 `docs/CODING_STYLE.md` 要点）

- **分层依赖**：`core → kernels → nn → models → engine → apps`，严格单向；只有 registry 类文件可以 include 模型族头文件。
- **命名**：命名空间 = 名词，函数 = 1–2 词动词；单位后缀（`_bytes` / `_ms` / `_rows` / `_elems`）；`int` 存维度，字节偏移先转 `std::size_t`。
- **RAII**：GPU/host 资源全部 move-only RAII；热路径零 `cudaMalloc` / `cudaFree` / `cudaDeviceSynchronize` / `std::vector` 重分配。
- **显式边界**：每个 arena/ring/cache/循环都有显式字节或计数上界。
- **断言三层**：编译期 `static_assert`、host 边界检查（常开）、device 热循环零 `assert`（仅 `#ifndef NDEBUG`）。
- **错误**：抛 `std::runtime_error`，析构 `noexcept`，不跨 `extern "C"` 抛。
- **注释**：零解释性注释；只保留 1–2 行、已核实的非显然不变量（PTX/MMA/硬件/旋转阶数之类）。
- **每个 CUDA 调用与 kernel launch 都要检查**（`CUDA_CHECK` / `cudaGetLastError()`）。
- **零静默回退**：任何降级路径都要打一行结构化日志（tela 用 `[tela:perf]`，本项目用 `[relay:perf]`，由 `pipeline.cpp::format_perf_summary` 统一输出，含 `cuda_graph`、融合状态与 `fallback=` 原因）。
- **热路径同步走 helper**：`tela::gpu::sync_setup` / `tela::gpu::sync_download`（perf_lint 的 `hot-path-sync-alloc` 规则不允许热点目录里裸 `cudaStreamSynchronize` / `cudaMalloc`；`DeviceBuffer` 复用 `tela::Arena`）。
- 新增 `.h` 保持 NVCC-free，device 代码放 `.cu/.cuh`。

---

## 7. 验证策略

三层，逐层收紧（详见 [`PARITY.md`](PARITY.md)）：

1. **逐模块对拍**：PyTorch 侧（ComfyUI 的 `model_vsr.py` 拆模块）导出中间张量 → C++ 侧逐个比对。**每个模块必须对拍通过才能进下一个**。
2. **L0 / L1 测试**：L0 = 内核与原语（含容差 oracle），L1 = 整模型权重加载与前向。通过 `ctest --test-dir build --output-on-failure` 运行（33 项：L0 30 + L1 3；测试路径由 cache 变量 `RELAY_TEST_DUMP_DIR` / `RELAY_DIT_CKPT` / `RELAY_FLASH_CKPT` / `RELAY_TEST_WORK_DIR` 控制；缺依赖的用例 configure 时禁用，不假绿）。
3. **端到端**：与 ComfyUI golden 视频比 PSNR/SSIM（`tools/video_metrics.py`）；同一份噪声张量下比较（噪声本身不要求逐位复现 torch 的 Philox RNG；C++ `--noise-file` 可喂同一份噪声）。
4. **静态检查**：`scripts/perf_lint.py`（默认严格模式，0 违规；`--report` 仅报告仍 exit 0）与 `scripts/test_perf_lint.py`（9 项自测）。

---

## 8. 风险与对策

| # | 风险 | 影响 | 对策 |
|---|---|---|---|
| R1 | ~~int8 convrot 阶数不匹配~~ | — | **已解除**（`T1.2` 实测：tela 的 `rotate_group16` 就是完整 256 点 Hadamard，与 comfy 口径一致，相对误差 0.79%） |
| R2 | 窗口注意力性能 | 占工期 1/4 | 先 naive 跑对，再 tile 化；用 `nsys` 找 idle gap |
| R3 | 数值对齐（RoPE 轴、bicubic、shuffle 序、timestep=1000、qk_norm across-head） | 不报错但画质退化 | 对拍清单逐项核（见 `PARITY.md` 第 4 节） |
| R4 | Flash 逐帧串行 | 帧间无法并行 | 单帧内充分并行 + CUDA Graph 压 launch 开销 |
| R5 | 3060（sm_86）非 tela 主力调优平台 | 性能/稳定性意外 | `T0.2` 先做 smoke test；`int8.cu` 注释里的 sm_120 调优不代表 sm_86 |
| R6 | 输出帧显存（1440×2560×90×3×2 B ≈ 2 GB） | 12 GB 卡吃紧 | 边解码边流式写盘，不整段驻留 |
| R7 | 跨会话断档 | 进度丢失 | 每任务落盘 + `PROGRESS.md` checkpoint；建议 git 提交 |
| R8 | 首次编译 20–40 分钟阻塞 | 迭代慢 | 后台跑编译；日常增量只编改动文件 |
| R9 | DiT 阶段显存峰值 11.5 GB（720p/243 帧） | 12 GB 卡余量极小 | T8.2 已解决 OOM（流式写盘后 Stage B 仅 ~0.85 GB），Stage A 工作区缩小留作可选优化 |
| R10 | 测试依赖本地 dump / 权重路径 | 换机后测试被禁用 | `relay_add_test` 在 configure 时显式禁用并打印缺什么，不假绿；路径用 cache 变量覆盖 |

---

## 9. 已知问题与限制（T8.6 收尾）

| 项 | 现状 / 说明 |
|---|---|
| 720p/243 帧显存 | 可跑完（55.4 s），Stage A（DiT）峰值 11495 MiB / 12288（94%，权重 5.17 GB + 工作区 ~5.8 GB）；Stage B（流式解码）~850 MiB；720p/90 帧峰值 7971 MiB（65%） |
| 输入内存 | 输出不整段驻留显存/host（`ClipWriter` 逐帧写 ffmpeg）；但输入 clip 帧（`read_clip`）仍整段在 host 内存 |
| 噪声对齐 | C++ splitmix64+Box–Muller，非 torch Philox 位同（PARITY #23）；与 ComfyUI 画质对齐需 `--noise-file`；不同噪声统计等价（PSNR 36 dB 级差异为噪声本身） |
| 模型/输入范围 | 仅 x2 权重（`upscale_factor != 2` 报错）；依赖 PATH 上 ffmpeg/ffprobe；输出 x264 yuv420p 要求宽高偶数；不做显式色彩空间转换；仅 Windows + sm_86 + CUDA 12.8 + MSVC 验证 |
| 性能测量 | 后台 GPU 占用时耗时高 40%–60%（31 帧 16.7 s vs 空闲 10.1 s）；对比前确认 GPU 空闲 |
| 数值差异 | DiT latent PSNR 48.77 dB（30 层 int8 累积）；端到端 vs golden 40.37 dB / SSIM 0.9607（重编码噪声地板 39.03 / 0.9525）；判据已按 T7.4 校准回写 PARITY |
| 依赖 tela 仓库 | 发布仓库已把运行时子集 vendor 到 `third_party/tela/`（默认 `TELA_ROOT`，无需另装）；仍可用 `-DTELA_ROOT=../tela` 指向完整 tela 仓库 |
