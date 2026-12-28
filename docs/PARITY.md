# 数值对拍协议

> **铁律：每个模块必须对拍通过才能进入下一个任务。** RelayVSR 的绝大多数错误不会报错，只会静默降低画质——对拍是唯一可靠的护栏。

---

## 1. 原则

1. **逐模块、逐算子**，不等到整网才比。
2. **同一输入**：C++ 侧直接读取 PyTorch 侧导出的输入张量，不各自随机生成。
3. **同一 dtype**：记录 PyTorch 侧实际 compute dtype，C++ 侧对齐（待实测，见第 6 节）。
4. **容差有据**：阈值来自精度位数推导，不靠"放宽到通过为止"（tela 的 test oracle 纪律）。
5. **失败要留证**：对拍失败的 max/mean 误差与出错位置写入变更记录。

---

## 2. PyTorch 侧（参考实现）

### 环境

```text
<ComfyUI_ROOT>/python_embeded/python.exe
```

已带 `torch`、`comfy`、`comfy_kitchen`。直接 `import comfy.ldm.wan.model_vsr` 构建参考模块，用 `safetensors.torch.load_file` 加载权重。

### 导出格式

每个中间张量导出为两个文件：

```text
tools/dump/<case>/<name>.bin     # 原始字节，小端
tools/dump/<case>/manifest.json  # [{"name":..., "shape":[...], "dtype":"float32|bfloat16|int8", "bytes":N}]
```

C++ 侧只读 manifest + bin，不解析 PyTorch 格式。

### 建议的导出点

| 阶段 | 导出内容 |
|---|---|
| 权重 | `blocks.0.self_attn.q.weight`（I8）+ `weight_scale`（F32） |
| 算子 | `pixel_unshuffle(8)` 输出、`bicubic` 输出、RoPE 后的 q/k、`modulate` 输出、time embedding |
| 窗口注意力 | 三处调用各一组 `(q, k, v, out)`：DiT / Flash condition / Flash video |
| Flash | `prepare_condition` 的 10 层 K/V、`decode_frame` 的输出、整段 `decode` 输出 |
| DiT | 单层 block 输出、`lq_proj_in` 输出、整网 latent |
| 整链 | 关键帧索引、latent 尺寸、输出视频帧 |

---

## 3. C++ 侧比对

`tests/l0/parity.cpp`（待建）读取 manifest，逐张量比对并打印：

```text
[parity] <name>  shape=[...]  max_abs=1.2e-3  max_rel=3.4e-3  mean_rel=8.1e-4  -> PASS/FAIL
```

相对误差按 `|a-b| / max(|b|, tiny)` 逐元素计算，同时报告 max 与 mean（max 用于抓单点错误，mean 用于看整体偏移）。

---

## 4. 对齐清单（逐项核对，缺一不可）

| # | 项 | 正确取值 | 出处 |
|---|---|---|---|
| 1 | timestep | **`1000.0`** = sigma(1.0) × multiplier(1000) | `model_sampling.py:324-325` |
| 2 | sigma 调度 | `[1.0, 0.0]`（simple，steps=1，denoise=1） | `samplers.py:645-652` |
| 3 | shift | 8.0（1 步时不影响 sigma_max） | `supported_models.py:1369` |
| 4 | euler 一步 | `out = x - v`（flow 的 `denoised = x - sigma*v`） | `k_diffusion/sampling.py:190-215` |
| 5 | latent format | `process_in` / `process_out` 均为 **identity** | `latent_formats.py:883-888` |
| 6 | LQ 归一化 | `images[..., :3] * 2.0 - 1.0`，pad 用 `replicate` | `model_base.py:2066-2077` |
| 7 | latent 尺寸 | `ceil(H/16)*2 × ceil(W/16)*2`，48 通道 | `model_vsr.py:35-38` |
| 8 | 关键帧 | `range(0, F-1, 15) + [F-1]` | `model_vsr.py:31-32` |
| 9 | RoPE（DiT） | axes `[44, 42, 42]`（d=128），theta 10000 | `model.py:654-693` |
| 10 | RoPE（Flash） | axes `[16, 24, 24]`（d=64），theta 10000 | `model_vsr.py:300` |
| 11 | qk-norm | RMSNorm over **dim**（across-head），eps 1e-6 | `model.py:32-105` |
| 12 | LayerNorm eps | DiT 1e-6；Flash RMSNorm eps 1e-5 | `model_vsr.py:289` |
| 13 | modulate | `norm(x) * (1 + scale) + shift` | `model.py:202-286` |
| 14 | DiT FFN | **单分支 GELU-tanh**（非 SwiGLU） | `model.py:195-200` |
| 15 | Flash FFN | SwiGLU（`gate_up` 合并为 `2*hidden`） | `model_vsr.py:225-232` |
| 16 | 窗口注意力 | query-centered；`clamp=true` 边界内移；`scale = head_dim^-0.5`；query 平面 `i` 关注 key 平面 `i+Tk-Tq` 及前 `temporal_window-1` 个 | `comfy_kitchen/__init__.py:343-380` |
| 17 | bicubic | `F.interpolate(mode="bicubic", align_corners=False)`，antialias 默认 false | `model_vsr.py:329` |
| 18 | shuffle | `pixel_unshuffle(8)` / `pixel_shuffle(16)` 的内存序 | `model_vsr.py:56,326` |
| 19 | K/V cache | int8 + 每行 scale = `absmax/127`，按 `model_vsr.py:79-90` 搬运 | 同左 |
| 20 | detail | 残差乘 `detail`（默认 1.0） | `model_vsr.py:327-328` |
| 21 | 输出映射 | `(x + 1) / 2` 后 `clamp(0,1)` | `model_vsr.py:368` |
| 22 | convrot | `H₂₅₆ = kron(h4,h4,h4,h4)/16`，激活 `x @ H`、权重 `W @ Hᵀ`（h4 对称 ⇒ H=Hᵀ） | `comfy_kitchen/tensor/int8_utils.py` |
| 23 | 噪声 | 不要求逐位复现 torch Philox RNG；**对拍时必须喂同一份噪声张量** | 用户已确认 |

---

## 5. 容差判据

> ⚠️ 以下为**经验判据**，需在 `T1.2` / `T7.4` 实测后校准并回写本文件。不得为了通过而放宽。

| 类别 | 判据 | 依据 |
|---|---|---|
| 纯数据搬运（shuffle / reshape / pad / 索引） | **bit-exact**（误差 0） | 无算术 |
| FP32 elementwise | max rel ≤ 1e-5 | FP32 尾数 24 bit |
| BF16 elementwise | max rel ≤ 2e-2 | BF16 7 位显式尾数（8 位有效精度），eps ≈ 7.8e-3 |
| BF16 GEMM | max rel ≤ 2e-2 | 累加顺序差异 |
| int8 路径（per-row 激活量化） | max rel ≤ 5e-2 | 量化舍入 + scale 舍入 |
| 单层 block 输出 | max rel ≤ 5e-2 | 复合误差 |
| 整网 latent（同一噪声、同一 dtype） | PSNR ≥ 40 dB | 30 层累积 |
| 整网 latent（dtype 不同） | PSNR ≥ 35 dB | fp16 vs bf16 差异 |
| 端到端视频 vs ComfyUI golden（mp4 vs mp4，crf16） | PSNR ≥ 35 dB、SSIM ≥ 0.95 | **T7.4 实测校准**：两侧各自 x264 crf16 重编码的噪声地板为 PSNR 39.03 dB / SSIM 0.9525（golden vs ComfyUI 直接参考的独立编码）；实测 C++ 为 40.37 dB / 0.9607，高于地板。原 0.97 在当前编码条件下不可达，改为 0.95 |
| 端到端视频 亮度（YUV）域 | Y-PSNR ≥ 40 dB、Y-SSIM ≥ 0.97 | 避开色度二次采样与色彩标签差异；golden vs 直接参考同样落在 42.15 dB / 0.9767 |
| 端到端视频 原始 RGB（无重编码，同一噪声） | PSNR ≥ 40 dB | C++ 与直接 BF16 参考 41.66 dB；同参考 BF16 vs FP16 为 47.32 dB |

### 已实测结果（随任务推进回写）

| 任务 | 对象 | 实测 | 判据 |
|---|---|---|---|
| T1.2 | int8 convrot GEMM | `max_abs=0.156`（参考峰值 19.875，相对 0.79%） | 同一变换，量化细节差异 |
| T2.3 | F32 → BF16 权重转换 | `max_rel=0.003891`、`mean_rel=0.001410` | 贴合 BF16 上限 2^-8 ≈ 0.0039 |
| T3.1 | pixel_unshuffle / pixel_shuffle | **bit-exact**（含往返） | 纯搬运 |
| T3.2 | bicubic 上采样 | **bit-exact 1404/1404** | 两侧 FP32 累加顺序相同 |
| T3.3 | 3D RoPE freqs + apply_rope1 | **bit-exact**（DiT 6144/6144、Flash 3072/3072） | 频率按 comfy 口径在 FP64 计算再转 FP32 |
| T3.4 | sinusoidal time embedding | **bit-exact 256/256** | 复刻 comfy 的 float32 口径 |
| T3.4 | time_embedding / time_projection（`nn::Linear`） | 99.12% / 99.93% bit-exact，max_rel ≤ 7.3e-3 | BF16 GEMM 舍入边界 |
| T3.4 | modulate（`nn::AdaNorm`） | 58.84% bit-exact，**max_abs = 1 ULP** | comfy 全程 BF16（3 次舍入）vs tela FP32 累加（1 次）；tela 更精确 |
| T3.5 | patch_embedding（gather + FP32 GEMM） | **bit-exact 147456/147456**（关闭 cuDNN TF32 后） | 开 TF32 时差 max_abs 9e-4（相对 ~2e-4），那是 TF32 的损失 |
| T3.5 | unpatchify | **bit-exact 9216/9216** | 纯重排 |
| T3.6 | lq_proj_in 的 `pixel_unshuffle(8)` | **bit-exact 6144/6144** | 纯重排 |
| T3.6 | lq_proj_in 的 conv1 / norm1 / conv2 / norm2 / linear | `max_abs ≤ 1.9e-5`，bit-exact 3%~21% | FP32 累加顺序：cuBLASLt vs cuDNN |
| T3.7 | lr_encoder 4 层卷积 + RMSNorm | 相对峰值 0.54%~1.70%，bit-exact 32%~74% | BF16 GEMM，1~2 个 ULP |
| T3.7 | condition_encoder | 相对峰值 0.45%~0.67%，bit-exact 71%~72% | 同上 |
| T4.1 | window_attention naive（8 配置） | 相对峰值 0.23%~0.50%（≤ 1 个 BF16 ULP），bit-exact 63%~70% | GQA / clamp / 逐平面窗口 / 截断 / 窗口>网格 全覆盖 |
| T4.2 | 窗口注意力三处调用点真实形状（DiT 42×76 / Flash 84×152） | 相对峰值 0.318%~0.505%（≤ 1 个 BF16 ULP），bit-exact 59%~60% | dit_chunk / dit_past / fcond / fvid 4 用例全过（含 RoPE 组合） |
| T4.3 | window_attention tile 化内核（8 小配置 + 4 真实形状） | 相对峰值 0.176%~0.505%，bit-exact 77%~92%；ncu：shared-load bank conflict D=64 为 0、D=128 0.13% | 与 naive 同一参考同一判据；tiled 与参考的 bit-exact 更高 |
| T5.1 | Flash condition（prepare_condition 10 层 K/V，84×152） | 确定性前段：encoder+type_emb 1.21%、block0 q 0.50%、block0 k/v 1.52%/0.68%（max_abs≤2%peak）。链式部分：block1~9 mean_abs 0.2~0.5% peak，max_abs 3.9~24.8% | 链式部分受 chaotic attention（logits≈500）影响：FP32-vs-BF16 同模块的 noise floor 也在 2.2~24.4% 量级 → 我们已在 BF16 噪声地板以内；用统计判据 |
| T5.2 | Flash video 路径 + history（decode_frame 3 帧，lr 672×1216） | 确定性前段：enc 0.68~1.05%、frame0 hist0 k/v 0.676%/0.571%（max_abs≤2% peak）。链式：x 与 60 项 history mean_abs 0.19~0.43% peak，max 最高 50.8% | 与 T5.1 同源 chaotic attention；统计判据 mean_abs≤1% peak + max≤100% peak |
| T5.3 | decode_frame 完整输出（spatial_head+residual_projection+pixel_shuffle(16)+detail+bicubic） | detail=1.0：max_abs 7.8e-3（0.32% peak），bit-exact 99.9999%（仅 12 元素差 1 ULP）；detail=0.5：3.9e-3（0.21%） | 确定性链（无 attention） |
| T5.4 | RelayFlash.decode 窗口/帧循环（31 帧 2 窗口 + pad/crop；1 帧边界） | 31 帧 PSNR 46.04 dB（mean_abs 3.46e-3，逐帧 3.12e-3~3.73e-3）；1 帧 45.27 dB | 整段链（含 chaotic attention）→ 统计判据 mean_abs ≤ 0.01；窗口跳过首帧/pad+crop/out [b,3,F,H,W] 布局全按 decode() |
| T5.5 | 真实尺寸端到端（84×152 → 1344×2432，31 帧 2 窗口 + 1 帧） | PSNR 46.16 dB（min 43.97）/ SSIM 0.99985（min 0.99977）；mean_abs 3.394e-3；1 帧 44.15 dB | chaotic attention 噪声地板内的统计判据（mean_abs≤0.01、PSNR≥40 dB） |
| T6.1 | Wan DiT 单层 block（int8 线性 + 窗口自注意力 + cross-attn 512 + GELU-tanh FFN + modulate） | modulate1 0.22%（100% bit-exact）、self_attn o 0.575%、norm3 1.03%、cross o 1.55%、ffn out 1.33%、block out 2.18%（0 元素超 3%） | 中间量 max_abs ≤ 2% peak；block out 3%（5 个 int8 线性链式累加） |
| T6.2 | Wan DiT 跨 chunk K/V cache（int8 + 每行 scale；真实 block0，6 个变长 chunk 共 9 帧） | sa 0.588%~2.395% peak（T6.4 改 eager modulate 后 dc0 重测；modulate1 100% bit-exact）；block out 1.435%~2.083% peak；反量化 cache 1.07%~1.25% peak；scale max_abs ≤ 1.14% scale 峰值；store=false / old 搬运 bit-exact；synthetic store（零行 + ties）100% bit-exact | sa 3% peak（单块 4 int8 线性链）、block out 3% peak、反量化 cache 2% peak；搬运与 synthetic bit-exact |
| T6.3 | Wan DiT chunk 分块调度（默认常量 plan + 真实 blocks[0..1] 多/单 chunk 链） | 多 chunk（4,4,4,2）1.117%~1.685% peak；单 chunk（10 帧无 cache）1.456% peak；默认 32768/7 规划用例全过 | 2 层链 3% peak；调度覆盖连续、store=end<frames、尾 chunk 复用最大工作空间 |
| T6.4 | Wan DiT 整网（patch_embedding FP32 + lq_proj_in BF16 + 30 blocks + head + unpatchify；真实权重 BF16） | dm_one（2 帧单 chunk，lq 90×150→pad 96×160）：PSNR 40.07 dB、max_abs 5.06% peak、mean_abs 0.0420；dm_multi（14 帧，chunks 6,6,2）：PSNR 43.76 dB、max_abs 9.56% peak、mean_abs 0.0242；eager modulate 786431/786432 bit-exact；lq pad bit-exact | 同 dtype latent PSNR ≥ 40 dB（PSNR=10log10(ref_absmax²/MSE)）；max_abs ≤ 20% peak sanity |
| T6.5 | Wan DiT 端到端（真实 720p / 18 关键帧 / latent 84×152 / 默认 10+8 两 chunk / 同一噪声） | latent PSNR **48.77 dB**、max_abs 0.7891（12.26% peak 6.438）、mean_abs 0.01698、exact 10.79%；C++ 前向 13.23 s（ComfyUI BF16 参考 20.31 s）；runner alloc 后 free 540 MiB，forward 后 free ≈0 MiB | PSNR ≥ 40 dB（10·log10(ref_absmax²/MSE)）；max_abs ≤ 20% peak |
| T7.1 | pipeline 调度 + 噪声 + 1 步 euler（ComfyUI 参考 dump） | keyframes 9 组（1..244 帧）逐一相等；latent 尺寸 5 组相等；sigmas `[1,0]` / timestep `1000` bit-exact；euler `out=x-v` 100000/100000 bit-exact；C++ 噪声 mean=-0.0010 std=1.0003 可复现 | keyframes/latent/调度值全等；euler 输出 bit-exact；噪声统计 N(0,1)（PARITY #23 不要求 torch Philox 位同） |
| T7.2 | pipeline + 视频 I/O（`engine/media` + `run_pipeline`） | 合成 96×64/30000÷1001 fps/5 帧 AAC：输出 192×128（2×）、5 帧、fps 30000/1001、AAC 32k 立体声音轨 PCM 与输入**逐字节相同**；真实 720p 前 2 帧冒烟 1216×672→2432×1344，fps/音轨保留 | 帧数不变、分辨率 2×、原音轨与原始有理数 fps 保留；整段 720p 243 帧输出仍待 T8.2 流式化 |
| T7.3 | CLI（`apps/relayvsr/main.cpp`） | `--help/-h`、必填项/未知选项/缺值/重复/非法 detail/frames/seed 全部按 exit 2 给出定位到选项的错误；缺文件按 exit 1；合法 5 参数跑通 96×64→192×128、2 帧、fps/音轨保留；`--opt=value` 与默认模型路径亦验证 | 参数解析/校验错误清晰且不进入推理；运行期错误可读 |
| T8.6+ | 中文/非 ASCII 路径支持复核（`cli_check` 新增 5 项断言） | 实测 `tools/dump/中文目录/输入视频.mp4`、含空格与全角括号的新建目录 `新建 目录（测试）/输出 视频.mp4`、中文权重 `扩散权重.safetensors` / `闪存权重.safetensors`、中文噪声 `噪声.bin` 全链路 exit 0、输出 3945275 B 且 sha256 `aefb9931...` 与 ASCII 路径产物**逐字节相同**；`cmd.exe`（chcp 936）调用同路径也成功；中文缺失路径报错原样回显；`cli_check` 5 项新断言全过（共 0 failures），`perf_lint` 0 违规 | Windows argv 经 `tela::os::command_line_args` `GetCommandLineW` → UTF-8；`path_from_utf8`/`utf8_from_path` + `std::filesystem::path` wide；`Process`/`CreateFileW`/`_wfopen`/ffmpeg `-i/-movflags/目标` 全走 UTF-8→wide |
| T8.7 | [可选] vendor 裁剪（方案 B） | SKIP（无代码改动，用户确认）：方案 A 已满足交付，vendor 风险大于收益；触发条件见 `TASKS.md` 决策记录 | 不适用 |
| T8.6 | 文档收尾（README / DEVELOPMENT） | 无新代码/测试；`README.md` 重写（状态/构建/运行/选项/输出/测试/已知问题/目录/复用）；`DEVELOPMENT.md` 更新 `tela_*` target 表、模块设计（补齐 T8.1–T8.5 产物）、验证策略（ctest 32 项 + perf_lint）、风险 R9/R10、新增第 9 节已知问题与限制；实测复核 `perf_lint` 0 违规、`test_perf_lint` 9/9、`ctest -N` 32 项 | 文档与代码/实测一致；构建、运行、限制说明齐全 |
| T8.1 | CUDA Graph（`DitModelRunner::forward` 单 chunk + `FlashDecoder::decode_stream` 逐帧） | `graph_check` 17 项全过：DiT dm_one warmup/capture/replay 输出与 graph-off 基线**逐位一致**（1734 nodes，replays=2）；多 chunk 不进 graph（0 entries）；Flash 31 帧 decode_stream 两个 run 与 graph-off RGB24 **逐字节一致**（290 nodes，entries=4，replays 25/30/63）；无 capture 回退（perf note 0）；`[relay:perf] cuda_graph=ON(nodes=290,replays=29)` 打印；31 帧同噪声输出 sha256 与 T8.2 一致 | graph 路径数值零改动；capture 失败自动回退普通执行并记 note |
| T8.2 | 流式写出 + 流式 Flash 解码（`ClipWriter` / `decode_stream` / `decoded_bf16_to_rgb24_u8`） | 31 帧同噪声输出与 T7.4 产物**逐字节相同**（sha256 `aefb9931...`）；`stream_check` 10 项全过：`ClipWriter` 逐帧写 5 帧读回帧数/尺寸/fps/音轨一致、解码帧 == `write_clip` 输出、缺帧/超帧报错且不留输出；`decode_stream` RGB24 与 `decode` + `nchw_f32_to_rgb24_u8` **bit-exact** | 流式重构不改数值；不整段驻留显存 |
| T8.3 | `[relay:perf]` 结构化遥测（`format_perf_summary` + fusions + fallback） | `perf_check` 19 项全过：fresh state `cuda_graph=N/A fallback=none` + 阶段字段；融合 `modulate=ON/swiglu=ON/rgb24_output=ON/lq_norm_silu=OFF(bf16_unfused)`；graph/fusion/note 回退聚合与 token 清洗；reset 清空；实际 CLI 6 帧输出 `[relay:perf] cuda_graph=ON(nodes=290,replays=4) ... fallback=none read=136.4ms dit=1956.5ms vae=543.6ms decode=208.9ms total=2765.9ms peak_vram=1123.5MiB`；全量回归 28 项 `ALL OK` + convrot_spike | 每次运行单行摘要含 stage 耗时/融合状态/回退原因；零静默回退；数值/CLI 无回退 |
| T8.4 | L0/L1 测试 + CTest（`tests/l0` + `tests/l1`） | `ops_primitives_check` 20 项全过（add/row_bias/scale/silu/rms_norm/swiglu、transpose/slice/lq_frame/lr_prepare/write_frame/euler、RGB24 两转换、错误路径）；`l1_model_check` 13 项全过（DiT 1434/1434 张量、2 帧前向两次逐位一致；Flash 198+2 张量、4 帧 decode_stream 两次 RGB24 逐字节一致）；`ctest --test-dir build --output-on-failure` **32/32 通过**（29 L0 + 3 L1，real 79.39 s） | 每个内核/原语有 oracle；整模型权重加载有测试；ctest 全绿 |
| T7.4 | 端到端视频对拍（EP001_SH01 前 31 帧 1216×672→2432×1344，同噪声 `seed 683228033644726`） | mp4 vs ComfyUI golden（31 帧）：PSNR mean **40.37 dB**（min 39.85 / max 41.34）、SSIM mean **0.96073**（min 0.95652）；亮度域 Y-PSNR 42.17 dB、Y-SSIM 0.97672；vs 直接 BF16 参考 mp4：41.66 dB / 0.96737；不同噪声（seed 12345）：36.05 dB / 0.91621，与同噪声输出 36.26 dB / 0.91862；耗时 read 206 + Stage A 3751 + Stage B 5032 + write 811 ms（总 10.1 s）；显存采样峰值 6385 MiB | 校准后判据：mp4 vs mp4 PSNR ≥ 35 dB、SSIM ≥ 0.95；亮度域 Y-SSIM ≥ 0.97；噪声地板 PSNR 39.03 / SSIM 0.9525；重跑同命令输出逐字节相同 |
| T8.5 | perf_lint 移植（`scripts/perf_lint.py`） | `perf_lint.py --report` / 默认严格模式扫描 `src/` + `apps/`：**0 violations**（21 src files / 18 hot / 4 dit / 2 cu / 2 engine / 1 app）；`scripts/test_perf_lint.py` **9/9 PASS**；修复 7 处 hot-path-sync-alloc：`pipeline.cpp` 的 `DeviceBuffer` 改用 `tela::Arena`（去除 raw `cudaMalloc`/`cudaFree`），4 处 raw `cudaStreamSynchronize` 改走 `tela::gpu::sync_setup`/`sync_download`（pipeline×2、dit×1、flash_weights×1）；完整 `ctest --test-dir build --output-on-failure` **32/32 通过**（real 101.82 s） | 静态扫描 `src/` 与 `apps/` 零违规；覆盖 device-sync / hot-path-sync-alloc / hot-event-sync / sticky-cuda-error / raw-relay-perf-log / msvc-nested-lambda-capture 等规则；豁免仅允许带非空原因的 `// perf-lint-ok: <reason>` |
| T9.1 | 单进程多视频 batch（`PipelineSession` + `relayvsr --batch <jobs.json>`） | `batch_check` **53/53 检查通过**：同进程两片（96×64/5 帧带 AAC、64×48/5 帧无音轨，分别覆盖 job 字段覆盖与 manifest 顶层默认）输出与单视频模式**逐字节一致**；`models_loaded` 仅打印一次、2 条 `[relay:perf]`；失败默认继续、`--stop-on-error` 停止且不加载模型；缺字段/未知字段/非法 detail/frames/缺 manifest 等退出码 2。批量性能：两片小片原生 batch 3.5 s（旧逐片 6.0 s）；SHOT-04 243 帧 + 小片串联，模型加载 1680.3+270.2 ms 仅一次，243 帧总 70.2 s，小片随后 0.42 s 完成；nvidia-smi 峰值 **11616 MiB / 12288** | 单进程多片模型不卸载；输出与单视频逐字节一致（同 seed/detail/frames）；失败隔离；`ctest` 33/33 通过（L0 30 + L1 3，real 113.98 s）；`perf_lint` 0 违规 |

> 对拍目标永远是「**同样 dtype 的输入**」算出的参考。用未量化 FP32 输入算的参考只适合衡量量化损失，不能用来判断实现是否正确（T3.2 里它给出 `max_abs=0.0055`，那是 BF16 输入量化的结果）。

**判读**：

- 单模块远超阈值 → 先查 dtype 差异，再逐项核对第 4 节清单；
- 整网 PSNR 落在 25–35 dB → 实现有细节差异但未必是 bug，需定位；
- 整网 PSNR < 25 dB → 必然有 bug（多半是旋转阶数、RoPE 轴或窗口语义）。

---

## 6. 待实测项

| 项 | 说明 |
|---|---|
| ComfyUI 实际 compute dtype | `supported_inference_dtypes = [fp16, bf16, fp32]`；int8 权重的实际 compute dtype 需在 `T0.4` 打印确认，C++ 侧据此对齐 |
| comfy_kitchen CUDA 后端与 eager 是否数学等价 | 假设等价；`T1.2` 直接验证 |
| Flash 权重 F32 → BF16/FP16 的精度损失 | `T2.3` 记录 |
| 上述容差阈值 | T1.2 已校准 int8 项；T7.4 已校准端到端视频项（见第 5 节） |

---

## 7. 端到端对拍流程（`T7.4`）

1. 固定一条输入视频（建议从 tela 的 `docs/calibration/canonical_scenes.md` 之外自选一条**固定的** 720p 短片，不要每次换）；
2. PyTorch 侧导出：噪声张量、关键帧索引、latent、输出帧；
3. C++ 侧跑同一输入与同一噪声；
4. 比 latent（PSNR）与输出帧（PSNR/SSIM）；
5. 再跑一次**不同噪声**（统计等价），确认画质稳定；
6. 记录耗时与显存，与 `T0.3` 的 ComfyUI 基准对比。
