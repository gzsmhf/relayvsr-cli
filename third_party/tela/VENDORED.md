# Vendored tela runtime

This directory contains a **vendored subset** of the [tela](https://github.com/sfumato-ai/tela)
native runtime, copied from upstream so that RelayVSR builds without a separate tela checkout.

- **Upstream**: https://github.com/sfumato-ai/tela
- **Commit**: `7adeef8a6da3a1e1755b69e0cf2d96739ee4716f` (2026-12-14)
- **License**: Business Source License 1.1 — see [`LICENSE`](LICENSE) and
  [`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt). This license applies to the
  vendored files only; the rest of this repository is MIT.

## What is included

Only the model-agnostic targets that RelayVSR links against:

| Target | Sources |
|---|---|
| `tela_core` | `native/src/core/` |
| `tela_kernels` | `native/src/kernels/` |
| `tela_gpu` | `native/src/gpu/` |
| `tela_plan` | `native/src/plan/` |
| `tela_lora` | `native/src/lora/` |
| `tela_nn` | `native/src/nn/` |
| `tela_vram` | `native/src/models/common/vram.cpp` |
| `tela_common` | `native/src/models/common/` (selected sources) |

Plus `native/include/tela/`, `native/third_party/cutlass/` (BSD-3-Clause) and
`native/third_party/nlohmann/` (MIT).

## What is omitted

Model-specific tela targets (H3 DiT / VAEs / Qwen3-VL / SeedVR2 / Ideogram 4.6 / Wan VAE /
tela-relayvsr), `tela_engine` / CLI apps, tests, tools, assets, and presets.

## What was changed

- `native/CMakeLists.txt` is a trimmed copy of upstream `native/CMakeLists.txt` that defines
  only the targets above (same flags, same `tela_cuda_archs.h` generation, same warning
  function). **tela source files are unmodified.**

`TELA_ROOT` in the top-level `CMakeLists.txt` defaults to this directory; pass
`-DTELA_ROOT=<path to a full tela checkout>` to build against an external tela instead.
