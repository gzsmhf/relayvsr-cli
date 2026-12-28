# RelayVSR

[English](README.md) | **中文**

> 把 ComfyUI 里的 **RelayVSR 视频超分工作流**（2×，保留原音轨与帧率）改写为独立的 **C++20 / CUDA** 推理程序，绕过 ComfyUI / PyTorch / comfy_kitchen 的节点图与 Python 运行时开销。

**RelayVSR** 是一条**视频超分**（Video Super-Resolution）链路：把低分辨率 mp4 输入，经 Wan 关键帧 DiT（1 步 euler）+ Flash 2× 逐帧解码，输出**2× 分辨率**的 mp4，同时**保留原音轨与帧率**。本项目把这段原本只能在 ComfyUI 里通过节点图运行的链路，改写成一个独立的命令行程序 `relayvsr.exe`。

> ⚡ **为什么更快**：同一块 **RTX 3060 12 GB** 上，处理一条 **720p / 243 帧** 视频端到端只需 **57.5 s**，而 ComfyUI 需要 **87.0 s**（首跑）——**快约 1.51×**；即使 ComfyUI 模型已常驻内存（暖跑 81.4 s），本项目也快 **1.42×**。速度优势主要来自**省掉 ComfyUI 节点图编码、SaveVideo 与 Python 调度等约 30 s 的开销**，以及单进程批处理时模型权重**只加载一次**、片间常驻复用。

---

## 目录

- [特性](#特性)
- [性能对比](#性能对比)
- [快速开始](#快速开始)
- [批处理](#批处理)
- [测试与对拍](#测试与对拍)
- [致谢 tela](#致谢-tela)
- [目录结构](#目录结构)
- [已知限制](#已知限制)
- [License](#license)

---

## 特性

- **端到端超分**：mp4 → Wan 关键帧 DiT（1 步 euler）→ Flash 2× 逐帧解码 → mp4，保留原 fps 与音轨。
- **独立 CLI**：一条命令处理一条视频，无需启动 ComfyUI 服务或加载 Python 节点图。
- **批量**：单进程 `--batch jobs.json` 串联多片，DiT / Flash 权重**只加载一次**、片间常驻不卸载；输出与单视频模式逐字节一致。
- **画质对齐**：同噪声下与 ComfyUI golden 前 31 帧 PSNR **40.37 dB** / SSIM **0.9607**（详见 [`docs/PARITY.md`](docs/PARITY.md)）。
- **流式写盘**：输出不整段驻留显存 / host，逐帧喂 ffmpeg，长片也能跑。
- **CUDA Graph**：DiT / Flash 热路径接入 CUDA Graph（`cuda_graph=ON`），replay 输出与普通执行逐位一致。
- **确定性**：同 seed 可复现，同命令重跑输出逐字节相同。
- **性能遥测**：stdout 输出 `[relay:perf]` 结构化摘要（分阶段耗时、峰值显存、CUDA Graph 状态、融合/回退标记）。

---

## 性能对比

以下为同机实测：**RTX 3060 12 GB（sm_86）/ CUDA 12.8 / Windows 11**，输入 `1216×672 / 24 fps / 243 帧`，输出 `2432×1344`。

| 指标 | 本项目 `relayvsr.exe` | ComfyUI（workflow api） |
|---|---|---|
| 端到端墙钟（**冷**，首跑） | **57.5 s** | 87.0 s（Prompt executed 86.54 s） |
| 端到端墙钟（**暖**，模型已加载） | **57.5 s** | 81.4 s（Prompt executed 80.84 s） |
| 相对速度 | **1.51×（冷）/ 1.42×（暖）** | 1×（基准） |
| 计算拆分 | read 0.97 s + DiT 15.36 s + Flash 解码+写盘 40.82 s | DiT 13 s + Flash 38 s + 其余约 30 s（编码+SaveVideo+加载） |
| 显存峰值（nvidia-smi 100 ms 采样） | 11495 MiB（DiT 阶段）/ Stage B 约 1.8 GB | 10507 MiB |
| 输出 | 2432×1344 / 243 帧 / 24 fps / h264 + AAC 32k 立体声 | 同规格 |
| 确定性 | 同命令重跑逐字节相同 | 同 seed 重跑输出相同 |

> **速度优势从哪来**：本项目的纯模型计算（DiT 15.4 s + Flash 40.8 s ≈ 56.2 s）与 ComfyUI 的纯计算（DiT 13 s + Flash 38 s ≈ 51 s）其实相当，DiT 阶段还略慢约 2.4 s；**差距几乎全部来自 ComfyUI 节点图编码、SaveVideo 与 Python 调度等约 30 s 的固定开销**。本项目把这些开销全部去掉，因此端到端更快、更可控。若再配合 `--batch` 批处理（权重只加载一次），多片场景的优势更明显。

**批处理优势**（`--batch` 单进程）：两片串联 3.5 s，旧逐片模式约 6.0 s；权重（DiT 约 1.68 s + Flash 0.27 s）只在进程启动时加载一次，后续小片约 **0.2–0.5 s** 完成。

---

## 快速开始

### 环境要求

- **GPU**：NVIDIA（实测 RTX 3060 12 GB，sm_86；CMake 按 sm_86 配置）。
- **CUDA Toolkit 12.8**、**MSVC 19.44（VS2022 Build Tools）**、**CMake ≥ 3.28**、**Ninja**。
- **ffmpeg / ffprobe** 在 `PATH` 上（视频读写走子进程，不链接 libav）。
- **tela** 运行时：已**内置**在 `third_party/tela/`（[tela](https://github.com/sfumato-ai/tela) 的运行时子集，模型无关的 C++/CUDA 运行时）——**无需另行下载 tela**。`TELA_ROOT` 默认指向该目录；仍可用 `-DTELA_ROOT=...` 指向完整 tela 仓库（详见 [致谢 tela](#致谢-tela)）。
- **权重**：`relayvsr_x2_lightx2v_int8_convrot.safetensors`（约 5.16 GB，Wan 关键帧 DiT）+ `relayvsr_flash_vae_x2_fp32.safetensors`（约 128 MB，逐帧 Flash 解码器）。默认从 `$RELAY_DIT_CKPT` / `$RELAY_FLASH_CKPT` 或 `$COMFYUI_ROOT` 下的标准位置读取，也可用 `--dit` / `--flash` 指定。

### 构建

```bat
tools\win_build.bat
```

脚本内部 `call vcvarsall.bat x64` 并走 **Ninja** 生成器（VS 生成器缺 CUDA 集成 props，无法用）。环境变量可覆盖：

| 变量 | 默认 | 说明 |
|---|---|---|
| `RELAY_VS_VCVARS` | 通过 `vswhere` 自动探测 | `vcvarsall.bat` 路径 |
| `RELAY_NINJA` | 在 `PATH` 上自动探测 | `ninja.exe` 路径 |
| `RELAY_JOBS` | `10` | 并行任务数（内存偏紧时降低） |

也可直接手动展开：

```bat
call "<vcvarsall>\vcvarsall.bat" x64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="<ninja>"
cmake --build build --parallel 10
```

> 首次构建会连带编译内置的 tela 运行时（约 10–13 分钟，`-j 10`）。只有想改用外部 tela 仓库时才需要加 `-DTELA_ROOT=<tela 仓库根目录>`。

### 运行

```bat
build\relayvsr.exe --video input.mp4 --out output.mp4
```

常用选项：

| 选项 | 说明 |
|---|---|
| `--video <path>` | 输入 mp4（必填） |
| `--out <path>` | 输出 mp4（必填） |
| `--detail <0..1>` | 残差细节缩放，默认 1.0 |
| `--frames <N>` | 只处理前 N 帧（调试 / 截短） |
| `--seed <uint64>` | 确定性噪声 seed，默认 0（同 seed 可复现） |
| `--noise-file <path>` | 直接提供 FP32 N(0,1) 噪声张量（覆盖 seed；与 ComfyUI 同噪声对拍用） |
| `--dit <path>` / `--flash <path>` | 权重路径；默认 `$RELAY_DIT_CKPT` / `$RELAY_FLASH_CKPT`，否则 `$COMFYUI_ROOT` 下的标准位置 |
| `--batch <jobs.json>` | 单进程多视频 batch（与 `--video/--out` 互斥） |
| `--stop-on-error` | batch 模式首个任务失败后停止（默认继续后续任务） |
| `--help`, `-h` | 打印帮助并退出 |

用法错误退出码 2，运行期错误退出码 1。成功时 stdout 打印：帧数 / 尺寸 / fps / 关键帧数、分阶段耗时、采样峰值显存，以及一行 `[relay:perf]` 结构化摘要（`cuda_graph`、融合状态、`fallback=`、各阶段耗时、峰值显存）。**支持中文 / 非 ASCII 路径**（输入、输出、权重、噪声文件均可含中文）。

### 批处理

```json
{
  "detail": 1.0,
  "seed": 0,
  "jobs": [
    {"video": "F:/videos/a.mp4", "out": "F:/videos/a_2x.mp4"},
    {"video": "F:/videos/b.mp4", "out": "F:/videos/b_2x.mp4", "frames": 31}
  ]
}
```

```bat
build\relayvsr.exe --batch jobs.json
```

清单相对路径按清单所在目录解析；顶层 `detail/seed/frames/noise_file` 可作为默认值，单任务字段覆盖。启动时打印一次 `[relay:batch] models_loaded ...`，随后每片打印 `[relay:batch] job=i/N status=...` 与 `[relay:perf]`，结束时打印 `[relay:batch] summary jobs=N ok=K failed=F not_run=R`；任一任务失败退出码 1（默认继续下一片，`--stop-on-error` 立即停止）。

---

## 测试与对拍

```bat
ctest --test-dir build --output-on-failure
```

33 项测试（L0 内核 / 原语 / CLI / batch oracle 30 项 + L1 权重加载 / 整模型前向 3 项）通过 `CMakeLists.txt` 的 `relay_add_test` 注册；缺少 dump 或权重的项在 configure 阶段禁用并在 `ctest -N` 中显示为 disabled（不假绿）。dump 由 [`tools/parity_dump.py`](tools/parity_dump.py) 生成（路径 `tools/dump/`，不随仓库分发）。测试路径可用 `-DRELAY_TEST_DUMP_DIR=...`、`-DRELAY_DIT_CKPT=...`、`-DRELAY_FLASH_CKPT=...` 覆盖。

静态检查：

```bat
python scripts/perf_lint.py
python scripts/test_perf_lint.py
```

**画质对拍**：同噪声下与 ComfyUI golden 前 31 帧 PSNR **40.37 dB** / SSIM **0.9607**（亮度域 Y-PSNR 42.17 dB / Y-SSIM 0.9767），超过重编码噪声地板（39.03 dB / 0.9525）。判据与实测详见 [`docs/PARITY.md`](docs/PARITY.md)。

---

## 致谢 tela

本项目**借鉴了 [tela](https://github.com/sfumato-ai/tela) 项目的思想与部分代码**，特此致谢：

- tela（`sfumato-ai/tela`）是一个**模型无关的 C++20 / CUDA 裸金属推理引擎**，涵盖 MiniMax-H3 视频 / 音频、Ideogram 4.6 图像编辑，以及 2D/3D 超分（Upscaler / RelayVSR / SeedVR2）。
- 本项目**不 fork tela**，而是把 tela 当作**模型无关的 C++/CUDA 运行时**来复用：直接链接 `tela_core` / `tela_kernels` / `tela_gpu` / `tela_plan` / `tela_lora` / `tela_nn` / `tela_common` / `tela_vram`（经 `add_subdirectory(... EXCLUDE_FROM_ALL)`），并借用其 `nn` / `kernels` / `core` 基础设施（int8 convrot、BF16 GEMM、Arena、窗口注意力等）与编码规范。
- **不链接** tela 的 H3 专属模块（`tela_h3_dit` / `tela_h3_video_vae` / `tela_h3_audio_vae` / `tela_qwen3vl` / `tela_h3_pipeline` / `tela_engine`）。
- 所需的 tela 运行时子集已 **vendor** 在 [`third_party/tela/`](third_party/tela/)（仅裁剪 CMake 构建脚本，tela 源码未改动），克隆仓库后**无需再单独下载 tela**。`TELA_ROOT` 默认指向它，仍可用 `-DTELA_ROOT=...` 覆盖。
- vendored 的 tela 代码仍遵循 **Business Source License 1.1**（见 [`third_party/tela/LICENSE`](third_party/tela/LICENSE) 与 [`THIRD_PARTY_NOTICES.txt`](third_party/tela/THIRD_PARTY_NOTICES.txt)）；该许可仅约束 vendored 文件，本仓库其余部分为 MIT。

> 复用取舍与 vendor 方案评估详见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) 第 2 节。

---

## 目录结构

```text
relayvsr-cli/
├── README.zh.md          # 本文件（中文）；英文版见 README.md
├── CMakeLists.txt
├── LICENSE
├── docs/
│   ├── DEVELOPMENT.md    # 开发文档：架构、复用策略、模块设计、构建、规范、风险
│   ├── REFERENCE.md      # 上游事实：ComfyUI 实现细节、权重清单、tela 复用清单（带路径行号）
│   ├── TASKS.md          # 任务拆分、依赖、验收标准、状态
│   └── PARITY.md         # 数值对拍协议、实测结果与判据校准
├── src/
│   ├── models/relayvsr/  # 自研：配置、权重、DiT、cache、Flash、窗口注意力、算子、pipeline
│   ├── engine/           # 自研：视频 I/O（ffmpeg 子进程：读帧 / 探测 / 流式写盘）
│   └── apps/relayvsr/    # CLI
├── tests/{l0,l1}/        # L0 内核/原语 oracle，L1 整模型权重加载/前向
│   └── golden/           # ComfyUI golden 参考视频（对拍用）
├── scripts/              # perf_lint.py（静态性能/正确性检查）+ 自测
├── third_party/tela/     # vendored tela 运行时子集（BSL 1.1，许可见其内 LICENSE）
└── tools/                # parity_dump.py（参考导出）、video_metrics.py（PSNR/SSIM）、win_build.bat、基准脚本
```

---

## 已知限制

| 项 | 说明 |
|---|---|
| 显存（整段 720p/243 帧） | 可跑完（约 55 s），但 Stage A（DiT）峰值约 **11495 MiB / 12288 MiB**（约 94%，DiT 权重 5.17 GB + 工作区约 5.8 GB）；Stage B（Flash 流式解码）仅约 850 MiB。单进程 batch 会同时常驻 DiT + Flash（Flash BF16 约 59.4 MiB），峰值约 11616 MiB，余量约 672 MiB——跑长片前关闭其他 GPU 程序 |
| 输入内存 | 输出不整段驻留显存 / host（`ClipWriter` 逐帧写 ffmpeg）；但输入 clip 的帧仍整段在 host 内存 |
| 噪声 | C++ 用 splitmix64 + Box–Muller，不逐位复现 torch Philox；与 ComfyUI 对齐画质需 `--noise-file` 喂同一份噪声（PARITY #23） |
| x4 模型 | 不支持（仅 x2 权重，`upscale_factor != 2` 报错退出） |
| 输入格式 | 依赖 PATH 上的 `ffmpeg` / `ffprobe`；输出 x264 `yuv420p` 要求宽高为偶数；不做颜色空间转换 |
| 平台 | 仅在 Windows 11 + RTX 3060（sm_86）+ CUDA 12.8 + MSVC 上构建验证 |
| 性能测量噪声 | GPU 被其他程序占用时耗时可能高 40%–60%，对比性能前确认 GPU 空闲 |
| 数值差异 | DiT 整网 latent PSNR 48.77 dB（30 层 int8 线性累积）；端到端对 golden 的差异主要在编码/噪声量级（详见 [`docs/PARITY.md`](docs/PARITY.md) 第 5 节） |

---

## License

本项目基于 [MIT License](LICENSE) 发布。`third_party/tela/` 下 vendored 的 tela 运行时子集单独遵循 **Business Source License 1.1**（见 [`third_party/tela/LICENSE`](third_party/tela/LICENSE)），其条款与生产使用授权仅适用于这些文件。上游 [tela](https://github.com/sfumato-ai/tela) 为独立项目。
