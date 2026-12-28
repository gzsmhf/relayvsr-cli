# RelayVSR

**English** | [中文](README.zh.md)

> Re-implements the **RelayVSR video super-resolution workflow** (2×, preserving the original audio track and frame rate) from ComfyUI as a standalone **C++20 / CUDA** inference program, bypassing ComfyUI / PyTorch / comfy_kitchen node-graph and Python runtime overhead.

**RelayVSR** is a **video super-resolution** pipeline: it takes a low-resolution mp4, runs it through the Wan keyframe DiT (1-step euler) and a Flash 2× per-frame decoder, and outputs a **2× resolution** mp4 while **preserving the original audio track and frame rate**. This project turns that pipeline — which previously could only run as a node graph inside ComfyUI — into a standalone command-line program, `relayvsr.exe`.

> ⚡ **Why it's faster**: On the same **RTX 3060 12 GB**, processing a **720p / 243-frame** video end-to-end takes **57.5 s**, while ComfyUI takes **87.0 s** (cold run) — **about 1.51× faster**; even with ComfyUI's models already resident (warm run, 81.4 s), this project is **1.42× faster**. The speed gain comes primarily from **eliminating roughly 30 s of ComfyUI node-graph encoding, SaveVideo, and Python scheduling overhead**, plus loading model weights **only once** and keeping them resident across clips in batch mode.

---

## Table of Contents

- [Features](#features)
- [Performance Comparison](#performance-comparison)
- [Getting Started](#getting-started)
- [Batch Mode](#batch-mode)
- [Tests & Parity](#tests--parity)
- [Acknowledgements: tela](#acknowledgements-tela)
- [Directory Layout](#directory-layout)
- [Known Limitations](#known-limitations)
- [License](#license)

---

## Features

- **End-to-end upscaling**: mp4 → Wan keyframe DiT (1-step euler) → Flash 2× per-frame decode → mp4, preserving original fps and audio track.
- **Standalone CLI**: process one video with a single command — no ComfyUI server, no Python node graph.
- **Batch mode**: a single process chains multiple clips with `--batch jobs.json`, loading DiT / Flash weights **only once** and keeping them resident; output is byte-identical to single-video mode.
- **Quality parity**: under identical noise, PSNR **40.37 dB** / SSIM **0.9607** vs the ComfyUI golden over the first 31 frames (see [`docs/PARITY.md`](docs/PARITY.md)).
- **Streaming output**: output is not held entirely in VRAM / host memory — frames are streamed to ffmpeg, so long clips fit.
- **CUDA Graph**: hot paths in DiT / Flash are captured into CUDA Graphs (`cuda_graph=ON`); replay output is bit-identical to normal execution.
- **Determinism**: reproducible for a given seed; rerunning the same command yields byte-identical output.
- **Performance telemetry**: stdout emits a `[relay:perf]` structured summary (per-stage timing, peak VRAM, CUDA-Graph state, fusion / fallback flags).

---

## Performance Comparison

Measured on the same machine: **RTX 3060 12 GB (sm_86) / CUDA 12.8 / Windows 11**, input `1216×672 / 24 fps / 243 frames`, output `2432×1344`.

| Metric | This project `relayvsr.exe` | ComfyUI (workflow api) |
|---|---|---|
| End-to-end wall clock (**cold**, first run) | **57.5 s** | 87.0 s (Prompt executed 86.54 s) |
| End-to-end wall clock (**warm**, models loaded) | **57.5 s** | 81.4 s (Prompt executed 80.84 s) |
| Relative speed | **1.51× (cold) / 1.42× (warm)** | 1× (baseline) |
| Compute breakdown | read 0.97 s + DiT 15.36 s + Flash decode+write 40.82 s | DiT 13 s + Flash 38 s + ~30 s other (encode+SaveVideo+load) |
| Peak VRAM (nvidia-smi 100 ms sampling) | 11495 MiB (DiT stage) / Stage B ~1.8 GB | 10507 MiB |
| Output | 2432×1344 / 243 frames / 24 fps / h264 + AAC 32k stereo | Same spec |
| Determinism | Byte-identical on rerun | Same output for same seed |

> **Where the speed gain comes from**: pure model compute is actually comparable — this project's DiT (15.4 s) + Flash (40.8 s) ≈ 56.2 s vs ComfyUI's DiT (13 s) + Flash (38 s) ≈ 51 s (this project's DiT is ~2.4 s slower). **The gap is almost entirely the ~30 s of fixed ComfyUI node-graph encoding, SaveVideo, and Python scheduling overhead**, which this project removes entirely — making it faster end-to-end and more predictable. With `--batch` (weights loaded once), the advantage grows further for multi-clip jobs.

**Batch-mode advantage** (single process): two clips chained in 3.5 s vs ~6.0 s for the old per-clip mode; weights (DiT ~1.68 s + Flash 0.27 s) load once at startup, then subsequent clips finish in **~0.2–0.5 s**.

---

## Getting Started

### Requirements

- **GPU**: NVIDIA (tested on RTX 3060 12 GB, sm_86; CMake targets sm_86).
- **CUDA Toolkit 12.8**, **MSVC 19.44 (VS2022 Build Tools)**, **CMake ≥ 3.28**, **Ninja**.
- **ffmpeg / ffprobe** on `PATH` (video I/O uses subprocesses, no libav linking).
- **tela** runtime: **bundled** under `third_party/tela/` (a vendored subset of [tela](https://github.com/sfumato-ai/tela), a model-agnostic C++/CUDA runtime) — no separate download needed. `TELA_ROOT` defaults to that directory; you can still point to a full tela checkout with `-DTELA_ROOT=...` (see [Acknowledgements: tela](#acknowledgements-tela)).
- **Weights**: `relayvsr_x2_lightx2v_int8_convrot.safetensors` (~5.16 GB, Wan keyframe DiT) + `relayvsr_flash_vae_x2_fp32.safetensors` (~128 MB, per-frame Flash decoder). By default they are read from `$RELAY_DIT_CKPT` / `$RELAY_FLASH_CKPT` or the standard location under `$COMFYUI_ROOT`; override with `--dit` / `--flash`.

### Build

```bat
tools\win_build.bat
```

The script calls `vcvarsall.bat x64` internally and uses the **Ninja** generator (the VS generator lacks CUDA integration props and cannot be used). Environment overrides:

| Variable | Default | Description |
|---|---|---|
| `RELAY_VS_VCVARS` | auto-detected via `vswhere` | Path to `vcvarsall.bat` |
| `RELAY_NINJA` | auto-detected on `PATH` | Path to `ninja.exe` |
| `RELAY_JOBS` | `10` | Parallel jobs (lower if memory-constrained) |

Or expand manually:

```bat
call "<vcvarsall>\vcvarsall.bat" x64
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="<ninja>"
cmake --build build --parallel 10
```

> The first build also compiles the bundled tela runtime (~10–13 min with `-j 10`). Add `-DTELA_ROOT=<path to tela repo>` only if you want to build against an external tela checkout instead of the bundled one.

### Run

```bat
build\relayvsr.exe --video input.mp4 --out output.mp4
```

Common options:

| Option | Description |
|---|---|
| `--video <path>` | Input mp4 (required) |
| `--out <path>` | Output mp4 (required) |
| `--detail <0..1>` | Residual detail scale, default 1.0 |
| `--frames <N>` | Process only the first N frames (debug / truncation) |
| `--seed <uint64>` | Deterministic noise seed, default 0 (reproducible) |
| `--noise-file <path>` | Supply an FP32 N(0,1) noise tensor directly (overrides seed; used for same-noise parity with ComfyUI) |
| `--dit <path>` / `--flash <path>` | Weight paths; default `$RELAY_DIT_CKPT` / `$RELAY_FLASH_CKPT`, else the standard location under `$COMFYUI_ROOT` |
| `--batch <jobs.json>` | Single-process multi-video batch (mutually exclusive with `--video/--out`) |
| `--stop-on-error` | Stop after the first failing batch job (default: continue) |
| `--help`, `-h` | Print help and exit |

Usage errors exit with code 2, runtime errors with code 1. On success, stdout prints frames / dimensions / fps / keyframe count, per-stage timing, sampled peak VRAM, and a `[relay:perf]` structured summary (`cuda_graph`, fusion state, `fallback=`, per-stage timing, peak VRAM). **Non-ASCII (e.g. Chinese) paths are supported** for input, output, weights, and noise files.

### Batch Mode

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

Relative paths in the manifest are resolved against the manifest's directory; top-level `detail/seed/frames/noise_file` act as defaults, overridden per job. It prints `[relay:batch] models_loaded ...` once at startup, then `[relay:batch] job=i/N status=...` and `[relay:perf]` per clip, and finally `[relay:batch] summary jobs=N ok=K failed=F not_run=R`; any job failure exits 1 (default continues to the next clip; `--stop-on-error` stops immediately).

---

## Tests & Parity

```bat
ctest --test-dir build --output-on-failure
```

33 tests (L0 kernel / primitive / CLI / batch oracle, 30; L1 weight load / full-model forward, 3) are registered via `relay_add_test` in `CMakeLists.txt`; cases missing dumps or weights are disabled at configure time and shown as `disabled` in `ctest -N` (never falsely green). Dumps are generated by [`tools/parity_dump.py`](tools/parity_dump.py) into `tools/dump/` (not distributed). Test paths can be overridden with `-DRELAY_TEST_DUMP_DIR=...`, `-DRELAY_DIT_CKPT=...`, `-DRELAY_FLASH_CKPT=...`.

Static checks:

```bat
python scripts/perf_lint.py
python scripts/test_perf_lint.py
```

**Quality parity**: under identical noise, PSNR **40.37 dB** / SSIM **0.9607** vs the ComfyUI golden over the first 31 frames (luma Y-PSNR 42.17 dB / Y-SSIM 0.9767), above the re-encode noise floor (39.03 dB / 0.9525). Criteria and measurements are in [`docs/PARITY.md`](docs/PARITY.md).

---

## Acknowledgements: tela

This project **borrows ideas and parts of the code from the [tela](https://github.com/sfumato-ai/tela) project**, with our sincere thanks:

- tela (`sfumato-ai/tela`) is a **model-agnostic bare-metal C++20 / CUDA inference engine** covering MiniMax-H3 video / audio, Ideogram 4.6 image editing, and 2D/3D upscaling (Upscaler / RelayVSR / SeedVR2).
- This project does **not fork tela**; it reuses tela as a **model-agnostic C++/CUDA runtime**: it links `tela_core` / `tela_kernels` / `tela_gpu` / `tela_plan` / `tela_lora` / `tela_nn` / `tela_common` / `tela_vram` (via `add_subdirectory(... EXCLUDE_FROM_ALL)`) and borrows its `nn` / `kernels` / `core` infrastructure (int8 convrot, BF16 GEMM, Arena, window attention, etc.) and coding conventions.
- It does **not** link tela's H3-specific modules (`tela_h3_dit` / `tela_h3_video_vae` / `tela_h3_audio_vae` / `tela_qwen3vl` / `tela_h3_pipeline` / `tela_engine`).
- The required tela runtime subset is **vendored** under [`third_party/tela/`](third_party/tela/) (only the CMake build script is trimmed; tela source files are unmodified), so the repository builds without downloading tela separately. `TELA_ROOT` defaults to it; `-DTELA_ROOT=...` still overrides.
- Vendored tela code remains under the **Business Source License 1.1** (see [`third_party/tela/LICENSE`](third_party/tela/LICENSE) and [`THIRD_PARTY_NOTICES.txt`](third_party/tela/THIRD_PARTY_NOTICES.txt)); that license governs the vendored files, while the rest of this repository is MIT.

> For the reuse trade-offs and the vendor evaluation, see [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) §2.

---

## Directory Layout

```text
relayvsr-cli/
├── README.md             # English (default); Chinese version is README.zh.md
├── CMakeLists.txt
├── LICENSE
├── docs/
│   ├── DEVELOPMENT.md    # Dev docs: architecture, reuse strategy, module design, build, conventions, risks
│   ├── REFERENCE.md      # Upstream facts: ComfyUI implementation details, weight inventory, tela reuse list (with paths/line numbers)
│   ├── TASKS.md          # Task breakdown, dependencies, acceptance criteria, status
│   └── PARITY.md         # Numerical parity protocol, measured results, criterion calibration
├── src/
│   ├── models/relayvsr/  # In-house: config, weights, DiT, cache, Flash, window attention, ops, pipeline
│   ├── engine/           # In-house: video I/O (ffmpeg subprocess: read frames / probe / stream write)
│   └── apps/relayvsr/    # CLI
├── tests/{l0,l1}/        # L0 kernel/primitive oracle, L1 full-model weight load/forward
│   └── golden/           # ComfyUI golden reference video (for parity)
├── scripts/              # perf_lint.py (static perf/correctness checks) + self-tests
├── third_party/tela/     # vendored tela runtime subset (BSL 1.1; see LICENSE inside)
└── tools/                # parity_dump.py (reference export), video_metrics.py (PSNR/SSIM), win_build.bat, benchmark scripts
```

---

## Known Limitations

| Item | Description |
|---|---|
| VRAM (full 720p/243-frame) | Runs to completion (~55 s), but Stage A (DiT) peaks at ~**11495 MiB / 12288 MiB** (~94%; DiT weights 5.17 GB + ~5.8 GB workspace); Stage B (Flash streaming decode) uses only ~850 MiB. Single-process batch keeps both DiT and Flash resident (Flash BF16 ~59.4 MiB), peaking ~11616 MiB with ~672 MiB headroom — close other GPU programs before long clips |
| Input memory | Output is not held entirely in VRAM / host (`ClipWriter` streams frames to ffmpeg); but input clip frames are still held in host memory |
| Noise | C++ uses splitmix64 + Box–Muller, not bit-identical to torch Philox; to match ComfyUI quality feed the same noise via `--noise-file` (PARITY #23) |
| x4 model | Not supported (x2 weights only; `upscale_factor != 2` errors out) |
| Input format | Requires `ffmpeg` / `ffprobe` on `PATH`; x264 `yuv420p` output requires even width/height; no color-space conversion |
| Platform | Build-verified only on Windows 11 + RTX 3060 (sm_86) + CUDA 12.8 + MSVC |
| Performance measurement noise | Timing can be 40–60% higher if another program uses the GPU; confirm GPU idle before comparing |
| Numerical differences | DiT full-network latent PSNR 48.77 dB (30-layer int8 linear accumulation); end-to-end differences vs golden are dominated by encoding/noise magnitude (see [`docs/PARITY.md`](docs/PARITY.md) §5) |

---

## License

This project is released under the [MIT License](LICENSE). The vendored tela runtime subset under `third_party/tela/` is licensed separately under the **Business Source License 1.1** (see [`third_party/tela/LICENSE`](third_party/tela/LICENSE)); its terms and production-use grant apply to those files only. The upstream [tela](https://github.com/sfumato-ai/tela) project is independent.
