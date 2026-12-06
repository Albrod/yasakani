<!-- Thank you for contributing to YASAKANI! / YASAKANI へのご寄稿ありがとうございます。 -->

## Summary / 変更の概要

<!-- Describe what this PR changes and why. Link related issues if any (e.g. Fixes #123). -->

### Target area / 対象領域

- [ ] Python CLI / HTTP server / API dialects (`python/yasakani/`)
- [ ] Browser launcher / Quickstart (`quickstart/`)
- [ ] Qwen4-35B-A3B engine — CUDA / ROCm HIP (`src/qwen4/`, `include/yskn_qwen4_abi.h`, `src/hip/qwen4/`)
- [ ] Qwen3.8-27B / Gemma 4 31B / Inkling-2 Mini engine — CUDA / ROCm HIP (`src/`, `src/inkling2/`, `src/hip/`, `include/yskn_abi.h`)
- [ ] Tools / Converters / CI (`tools/`)
- [ ] Documentation (`docs/`, `README*.md`, `BUILDING.md`)

## Hardware & Build Environment Tested / 検証環境

- **OS & Python**: <!-- e.g. Windows 11 / Ubuntu 24.04, Python 3.12 -->
- **GPU & VRAM**: <!-- e.g. RTX 4090 24 GB / Radeon AI PRO R9700 32 GB / V100 16 GB / CPU-only -->
- **CUDA / ROCm / Compiler** (if native code changed): <!-- e.g. CUDA 13.2 + MSVC 19.44 / ROCm 7.x / N/A -->

## Verification & Parity Checklist / 確認事項

- [ ] `python -B -X utf8 tools/ci/run_ci.py --full` passes locally (CPU-only syntax, C99 ABI parity, version check, unit tests)
- [ ] No regressions on untouched code paths, model families, or default flags
- [ ] If native GPU kernels or ABI exports changed: `yasakani selfcheck` / output parity notes are included above (or explicitly marked as compile-only / unverified on physical hardware)
- [ ] New or changed behavior includes unit tests where practical

## Cleanroom & License / クリーンルーム・ライセンス確認

- [ ] This contribution is my own cleanroom work (or properly attributed compatible third-party code) and I have the right to contribute it under the [Apache License 2.0](../LICENSE).
