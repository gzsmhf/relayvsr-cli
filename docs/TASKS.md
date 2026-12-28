# 任务拆分与状态

> **状态更新规则**：开工时把任务改成 `WIP`；完成并通过验收后改成 `DONE`，**同时必须记录一条 checkpoint**（改了什么、怎么验证的、关键数值结论、踩了什么坑）。没写 checkpoint 的 `DONE` 视为无效。
>
> 状态取值：`TODO` 未开始 · `WIP` 进行中 · `DONE` 已完成并验收 · `BLOCKED` 阻塞（必须写原因）· `SKIP` 跳过（必须写原因）

---

## 里程碑

| 里程碑 | 包含阶段 | 可见成果 | 预估墙钟 |
|---|---|---|---|
| M0 | P0 + P1 | ComfyUI 基准到手；**convrot 256 对拍结论落地**（最大返工风险排除） | ~1.5 h |
| M1 | P2 + P3 + P5 | Flash 解码器逐模块对拍通过，能出单帧 2× 超分图 | ~4 h |
| M2 | P4 + P6 | Wan DiT 对拍通过，端到端跑通（正确但未优化） | ~8–10 h |
| M3 | P7 | 输入 mp4 → 输出 2× mp4（含音轨），与 ComfyUI golden 对齐 | ~11–13 h |
| M4 | P8 | 性能优化完成，可交付 | ~15–20 h |

---

## P0 · 环境与基准

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T0.1 | 项目骨架 | — | `CMakeLists.txt`、目录、`.gitignore`、最小 `main.cpp` | `cmake -S . -B build` configure 成功 | DONE |
| T0.2 | 验证方案 A 构建 | T0.1 | 链接 `h3_common` 的最小可执行程序 | 编译链接通过并能运行；打印 GPU 名称与 SM 版本；**记录首次全量编译耗时**与并行度 | DONE |
| T0.3 | ComfyUI 基准实测 | — | `tools/bench_comfyui.*`、golden 输出视频、指标记录 | 用同一输入跑通 ComfyUI `vsr`；记录总耗时、峰值显存、模型加载时间；golden mp4 落盘 | DONE |
| T0.4 | PyTorch 对拍脚本骨架 | — | `tools/parity_dump.py` | 能加载两个权重文件并导出至少一个模块的参考张量（`.npy`/`.bin` + shape 清单） | DONE |

## P1 · Spike：int8 convrot 256 对拍（最高优先级）

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T1.1 | 最小 int8 GEMM 对拍程序 | T0.2 | `tests/l0/convrot_spike.cpp` | 加载 `blocks.0.self_attn.q` 的 I8 权重 + F32 scale，输入随机激活，跑一次 int8 GEMM，dump 输出 | DONE |
| T1.2 | 与 comfy_kitchen 对拍 | T1.1, T0.4 | 对拍脚本 + 结论 | 与 `int8_linear(convrot=True, convrot_groupsize=256)` 的输出比 max/mean 误差；**结论写入 PROGRESS**（匹配 / 不匹配） | DONE |
| T1.3 | [条件] 256 点 Hadamard 旋转 | T1.2 判定需要 | `src/models/relayvsr/convrot256.{h,cu}` | 块内 16 点 + 跨 16 块各一次 `rotate_group16`；与 comfy_kitchen 输出误差在容差内 | SKIP：T1.2 证实 tela 的 `rotate_group16` 已是完整 256 点 Hadamard，官方权重可直接用 |

## P2 · 配置与权重

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T2.1 | config 解析 | T0.2 | `src/models/relayvsr/config.{h,cpp}` | 从两个权重 metadata 的 `config` JSON 解析出全部字段；缺字段报错；**代码中无硬编码维度** | DONE |
| T2.2 | DiT 权重加载 | T2.1 | `dit_weights.{h,cpp}` | 1,434 个张量全部就位；逐字节校验 `comfy_quant`；`weight_scale` 形状 `[N,1]` F32；显存占用与文件大小吻合 | DONE |
| T2.3 | Flash 权重加载 | T2.1 | `flash_weights.{h,cpp}` | 200 个张量就位（F32→BF16/FP16）；**忽略 `condition_rgb_projection.*`**；精度损失记录在案 | DONE |

## P3 · 基础算子

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T3.1 | pixel_unshuffle(8) / pixel_shuffle(16) | T0.2 | `ops.{h,cu}` | 与 `F.pixel_unshuffle/shuffle` 逐元素一致（容差 0） | DONE |
| T3.2 | bicubic 上采样 | T0.2 | `ops.{h,cu}` | 与 `F.interpolate(mode="bicubic", align_corners=False)` 误差在容差内 | DONE |
| T3.3 | 3D RoPE（两套 axes）+ apply_rope1 | T0.2 | `ops.{h,cu}` | DiT axes `[44,42,42]`、Flash axes `[16,24,24]`；与 `apply_rope1` 一致 | DONE |
| T3.4 | sinusoidal time embedding / time_projection / modulate | T0.2 | `ops.{h,cu}` | `t=1000` 的 embedding 与 ComfyUI 一致；`modulate = norm(x)*(1+scale)+shift` 对拍通过 | DONE |
| T3.5 | patch_embedding（Conv3d 1×2×2）+ unpatchify | T2.2, T3.1 | `ops.{h,cu}` | 与 `model.py` 的 patch/unpatchify 一致 | DONE |
| T3.6 | lq_proj_in | T2.2, T3.1 | `dit.cpp` 内 | `pixel_unshuffle(8) → conv1×1 → RMSNorm+SiLU → conv3×3 s2 → RMSNorm+SiLU → linear` 整段对拍通过 | DONE |
| T3.7 | lr_encoder / condition_encoder | T2.3 | `flash.cpp` 内 | 4 个 conv 栈 + RMSNorm 对拍通过 | DONE |

## P4 · 窗口注意力（最大新内核）

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T4.1 | naive 实现 | T0.2 | `window_attn.{h,cu}` | 照 `comfy_kitchen/backends/eager/na.py:172-235` 逐 query 掩码实现；支持 GQA、clamp/非 clamp、多 key 平面 | DONE |
| T4.2 | 三处调用对拍 | T4.1, T0.4 | 对拍用例 | ① DiT（窗口 22×40、temporal 4、clamp）② Flash condition（48×48、clamp=false）③ Flash video（4 平面混合窗口）全部通过 | DONE |
| T4.3 | tile 化优化 | T4.2 | 优化版内核 | 输出与 naive 版一致；tile 化后无 bank conflict / 明显 idle gap | DONE |
| T4.4 | 性能基准 | T4.3 | `tools/bench_window_attn.*` | 记录 naive vs tile 的耗时与加速比；结果写入 PROGRESS | DONE |

## P5 · Flash 解码器

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T5.1 | condition 路径 | T2.3, T3.3, T3.7, T4.1 | `flash.cpp` | `prepare_condition` 10 层 K/V 与 PyTorch 一致 | DONE |
| T5.2 | video 路径 + history | T5.1, T4.1 | `flash.cpp` | `decode_frame` 逐帧输出与 PyTorch 一致（含 history K/V 传递） | DONE |
| T5.3 | spatial_head + 残差 + 上采样 | T3.1, T3.2 | `flash.cpp` | `pixel_shuffle(16)` 残差 + bicubic 底图 + `detail` 缩放，对拍通过 | DONE |
| T5.4 | 逐帧循环 + 帧收集 | T5.2, T5.3 | `flash.cpp` | 窗口边界（每 15 帧换 condition）行为与 `decode()` 一致；首帧/末帧处理正确 | DONE |
| T5.5 | 端到端对拍 | T5.4 | 对拍用例 | 单帧与多帧（≥ 31 帧，跨窗口）输出与 PyTorch 一致 | DONE |

## P6 · Wan DiT

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T6.1 | 单层 block | T2.2, T3.3, T3.4, T4.1 | `dit.cpp` | 窗口自注意力 + cross-attn(512 token) + GELU-tanh FFN + modulate，单层对拍通过 | DONE |
| T6.2 | K/V cache（int8 + scale） | T6.1 | `cache.{h,cpp}` | 按 `model_vsr.py:79-90` 的搬运/量化规则；跨 chunk 结果与 PyTorch 一致 | DONE |
| T6.3 | chunk 分块调度 | T6.2 | `dit.cpp` | `chunk = max(1, 32768 // tokens)`；`frames <= chunk + 7` 时一次跑完；`store = end < frames` | DONE |
| T6.4 | 30 层 + head + unpatchify | T6.1, T3.5, T3.6 | `dit.cpp` | 整网前向输出 latent 与 PyTorch 一致 | DONE |
| T6.5 | DiT 端到端对拍 | T6.4 | 对拍用例 | 同一噪声张量下 latent 与 ComfyUI 一致（容差见 PARITY.md） | DONE |

## P7 · 整链

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T7.1 | 关键帧调度 + 噪声 + 1 步 euler | T6.5 | `pipeline.{h,cpp}` | `keyframes` 索引、latent 尺寸、sigma `[1,0]`、timestep `1000`、`out = x - v` 全部与 ComfyUI 一致 | DONE |
| T7.2 | pipeline + 视频 I/O | T7.1, T5.5 | `pipeline.cpp`、`engine/media.{h,cpp}` | 读 mp4 → Stage A → Stage B → 写 mp4；**保留原音轨与帧率**；输出分辨率 = 2× 输入 | DONE |
| T7.3 | CLI | T7.2 | `src/apps/relayvsr/main.cpp` | `--video / --out / --detail / --frames / --seed` 可用；错误信息清晰 | DONE |
| T7.4 | 端到端对拍 | T7.3, T0.3 | 对拍报告 | 与 ComfyUI golden 比 PSNR/SSIM（同噪声）；记录耗时与显存 | DONE |

## P8 · 优化与交付

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T8.1 | CUDA Graph | T7.4 | `models/common/graph` 接入 | Flash 逐帧路径与 DiT 单 chunk 路径可 capture；`[relay:perf]` 打印 `cuda_graph=ON` | DONE |
| T8.2 | 权重常驻 / 显存规划 / 流式写盘 | T7.4 | `vram` 接入 + writer | 12 GB 卡上跑 720p/90 帧不 OOM；输出帧不整段驻留显存 | DONE |
| T8.3 | `[relay:perf]` 遥测 | T7.4 | `core/perf` 接入 | 每次运行末尾打印一行结构化摘要（stage 耗时、融合状态、回退原因） | DONE |
| T8.4 | L0 / L1 测试 | 随阶段推进 | `tests/{l0,l1}` | 每个内核/原语有容差 oracle；整模型权重加载有测试；`ctest` 全绿 | DONE |
| T8.5 | perf_lint 移植 | T8.4 | `scripts/perf_lint.py` | 扫描 `src/` 与 `apps/`，零违规 | DONE |
| T8.6 | 文档收尾 | T8.4 | README / DEVELOPMENT 更新 | 构建、运行、限制说明齐全；已知问题列表 | DONE |
| T8.7 | [可选] vendor 裁剪（方案 B） | T8.6 | `vendor/tela/` | 首次编译耗时下降 ≥ 3×；功能与方案 A 等价 | SKIP：方案 A 已满足交付（增量编译数秒、ctest 32/32、perf_lint 0 违规）；vendor 需改 tela 三处源码并重跑全套对拍，收益仅换机首次编译 10–13 分钟，风险大于收益。触发条件：需独立仓库交付或 CI 首次编译成为瓶颈时再评估 |

## P9 · 后交付增强

| ID | 任务 | 依赖 | 交付物 | 验收标准 | 状态 |
|---|---|---|---|---|---|
| T9.1 | 单进程多视频 batch（模型常驻） | T8.6 | `PipelineSession` + `relayvsr --batch <jobs.json>` | 单进程按 manifest 连续跑多片，DiT/Flash 权重只加载一次且片间不卸载；batch 输出与单视频模式逐字节一致；失败隔离（默认继续/可 stop-on-error）；测试与 perf_lint 全绿 | DONE |

---

## 依赖关系（简图）

```text
T0.1 → T0.2 ─┬─→ T1.1 → T1.2 → (T1.3)
              ├─→ T2.1 → T2.2 ─┬─→ T3.5 → T3.6 ─┐
              │                 └─→ T3.6          │
              ├─→ T2.3 ─────────→ T3.7 ─┐         │
              ├─→ T3.1/T3.2/T3.3/T3.4   │         │
              │                           ▼         ▼
              │                    T4.1 → T4.2 → T4.3 → T4.4
              │                      │              │
              │                      ▼              │
              │            T5.1 → T5.2 → T5.3 → T5.4 → T5.5
              │                      │                        │
              │                      ▼                        │
              └─→ T6.1 → T6.2 → T6.3 → T6.4 → T6.5 ──────────┤
                                                             ▼
                                              T7.1 → T7.2 → T7.3 → T7.4
                                                             │
                                                             ▼
                                              T8.1 ~ T8.7
```

**关键路径**：T0.2 → T1.2（风险排除）→ T2.x → T3.x → T4.x → T5.x / T6.x → T7.x。

---

## 阻塞与决策记录

> 任何 `BLOCKED` 任务必须在此写明原因与解除条件；关键决策也在此留痕（避免下次会话重新纠结）。

| 日期 | 事项 | 结论 |
|---|---|---|
| 2026-12-13 | 复用方式 | 采用方案 A（`add_subdirectory` 链接 tela 模型无关 target），方案 B（vendor）留到 T8.7 评估 |
| 2026-12-20 | T8.7 vendor 裁剪 | **SKIP**（用户确认）：方案 A 已满足需求；仅在独立交付/CI 首次编译成瓶颈时再评估；如需要至少记录 tela commit hash |
| 2026-12-13 | x4 模型 | 不做（用户确认） |
| 2026-12-13 | 目标硬件 | 本机 RTX 3060 12 GB（用户确认） |
| 2026-12-13 | 噪声对齐 | 接受统计等价噪声，对拍时喂同一份噪声张量（用户确认） |
| 2026-12-13 | 构建生成器 | 用 Ninja + vcvarsall，**不安装 CUDA 的 VS 集成组件**（本机 VS Build Tools 缺 CUDA props；tela 官方 CI 同样用 `-G Ninja`；Ninja 增量与并行调度更快） |
