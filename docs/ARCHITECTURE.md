# YASAKANI Architecture Map

A concise guide to the repository layout, runtime data flow, C99 binary interfaces, GPU backend portability, and where common contributions belong. For build instructions see [BUILDING.md](../BUILDING.md); for contribution guidelines see [CONTRIBUTING.md](../CONTRIBUTING.md).

## 1. Repository Layout

| Path | Role |
|---|---|
| [`python/yasakani/`](../python/yasakani/) | Python CLI, local HTTP API server, model runners, VRAM planners, tokenizers, and `ctypes` C99 ABI bindings |
| [`quickstart/`](../quickstart/) | Zero-terminal browser setup & chat workspace (`quickstart.py`, `chat.html`, `START.cmd`; paired with [`START.sh`](../START.sh) on Linux) |
| [`include/`](../include/) | Public C99 ABI headers: [`yskn_abi.h`](../include/yskn_abi.h) (`yskn`) and [`yskn_qwen4_abi.h`](../include/yskn_qwen4_abi.h) (`yskn_qwen4`) |
| [`src/`](../src/) | Native C++17 / CUDA engines for Qwen3.8-27B (`engine35.cpp`, `q35_*.cu`), Gemma 4 31B (`engine_gemma4.cpp`, `gemma4_*.cu`), and optional Linux Inkling-2 (`-DYSKN_WITH_INK2=ON`) |
| [`src/qwen4/`](../src/qwen4/) | Standalone Qwen4-35B-A3B MoE + on-demand Vision Tower + Loop + Steering engine (`-DYSKN_WITH_QWEN4=ON` → `yskn_qwen4.dll` / `libyskn_qwen4.so`) |
| [`src/inkling2/`](../src/inkling2/) | Standalone Inkling-2 Mini engine (`yskn_inkling2.dll` / `libyskn_inkling2.so`; includes CPU emulator `ink2_emu.cpp` for tests) |
| [`src/hip/`](../src/hip/) | AMD ROCm HIP compatibility headers (`compat/`), RDNA 4 (`gfx12`) WMMA kernels (`rdna4/`, `qwen4/q4_hip.h`), and HIP build helpers (`-DYSKN_HIP=ON`) |
| [`tools/`](../tools/) | Independent `.yskn` decoder ([`yskn_decode.py`](../tools/yskn_decode.py)), weight converters ([`tools/convert/`](../tools/convert/)), quality/speed scripts, Spark builder ([`tools/spark/`](../tools/spark/)), and CPU-only CI verifier ([`tools/ci/run_ci.py`](../tools/ci/run_ci.py)) |
| [`python/tests/`](../python/tests/) | CPU-only `unittest` suite using mock / stub libraries (requires no GPU) |
| [`docs/`](.) | Format specification ([`FORMAT.md`](FORMAT.md)), technical notes ([`TECHNOLOGY.md`](TECHNOLOGY.md)), measurements ([`MEASUREMENTS.md`](MEASUREMENTS.md)), FAQ ([`FAQ.md`](FAQ.md)), and CI workflow blueprint ([`ci/github_actions_ci.yml`](ci/github_actions_ci.yml)) |

## 2. Python Layer (`python/yasakani/`)

- **CLI entry & dispatch**: [`cli.py`](../python/yasakani/cli.py) implements `yasakani info | verify | selfcheck | chat | serve | bench | report`. Model folders are detected from `yasakani.json` (`architecture`) and container 4-byte binary magic headers in [`runtime.py`](../python/yasakani/runtime.py). Inkling-2 folders dispatch to [`inkling2_cli.py`](../python/yasakani/inkling2_cli.py) and Qwen4-35B-A3B folders dispatch to [`qwen4_cli.py`](../python/yasakani/qwen4_cli.py).
- **HTTP server & API dialects**:
  - [`server.py`](../python/yasakani/server.py): `ThreadingHTTPServer` bound to `127.0.0.1` by default, enforcing loopback `Host` / same-origin `Origin` checks, optional Bearer / `x-api-key` auth, 15 s SSE keepalive comments, host-RAM `PrefixCacheIndex`, Prometheus `/metrics`, `/health`, and `/v1/models`.
  - [`anthropic.py`](../python/yasakani/anthropic.py): Anthropic Messages API dialect (`POST /v1/messages`, `POST /v1/messages/count_tokens`, `/v1/messages*`-scoped `x-api-key`).
  - [`responses.py`](../python/yasakani/responses.py): OpenAI Responses API dialect (`POST / GET / DELETE /v1/responses`) with a thread-safe bounded LRU `ResponseStore` for `previous_response_id` multi-turn chains.
  - [`sched.py`](../python/yasakani/sched.py): Experimental multi-stream scheduler (`serve --parallel N` and `--conv-cache-mib`) driving `yskn_ms_*` slots on Qwen3.8.
- **Runners, controls & hardware planning**:
  - [`chat.py`](../python/yasakani/chat.py) (`ChatRunner`) + [`engine.py`](../python/yasakani/engine.py) (`Engine`) for Qwen3.8-27B and Gemma 4 31B.
  - [`qwen4_runner.py`](../python/yasakani/qwen4_runner.py) (`Qwen4Runner`) + [`qwen4_tokenizer.py`](../python/yasakani/qwen4_tokenizer.py) + [`qwen4_gpu_plan.py`](../python/yasakani/qwen4_gpu_plan.py) for Qwen4-35B-A3B.
  - [`inkling2.py`](../python/yasakani/inkling2.py) (`Ink2Runner`) + [`inkling2_vision.py`](../python/yasakani/inkling2_vision.py) for Inkling-2 Mini.
  - Shared controls: [`grammar.py`](../python/yasakani/grammar.py) (JSON / JSON Schema / tool-choice constrained decoding), [`loopguard.py`](../python/yasakani/loopguard.py) (repetition loop detector), [`loop_adapter.py`](../python/yasakani/loop_adapter.py) (optional Looped adapter metadata), [`steer.py`](../python/yasakani/steer.py) (stackable directional steering specs), [`gpu.py`](../python/yasakani/gpu.py) (NVIDIA / ROCm GPU discovery & VRAM planning), and [`vision.py`](../python/yasakani/vision.py) (Qwen3.8 vision projector glue).
- **C99 `ctypes` bindings**:
  - [`_native.py`](../python/yasakani/_native.py) → `yskn.dll` / `libyskn.so` (`include/yskn_abi.h` + `src/yskn_ms.h`).
  - [`qwen4_native.py`](../python/yasakani/qwen4_native.py) → `yskn_qwen4.dll` / `libyskn_qwen4.so` (`include/yskn_qwen4_abi.h`).
  - [`_ink2_native.py`](../python/yasakani/_ink2_native.py) → `yskn_inkling2.dll` / `libyskn_inkling2.so` (`src/inkling2/ink2_api.h`).

## 3. Request & Inference Data Flow

All three HTTP API dialects normalize into the same internal `ChatParams` contract before reaching a model runner:

```text
  Browser UI (quickstart/chat.html) · OpenAI SDK · Anthropic SDK · CLI (yasakani chat)
                                         │
                                         ▼
                     HTTP Server (python/yasakani/server.py)
            ┌────────────────────────────┼────────────────────────────┐
            ▼                            ▼                            ▼
  POST /v1/chat/completions     POST /v1/messages            POST /v1/responses
  (server.py parser)            (anthropic.py)               (responses.py + LRU store)
            └────────────────────────────┼────────────────────────────┘
                                         ▼
                     Normalized ChatParams + PrefixCacheIndex
                           (optional Scheduler: sched.py)
            ┌────────────────────────────┼────────────────────────────┐
            ▼                            ▼                            ▼
     ChatRunner (chat.py)     Qwen4Runner (qwen4_runner.py)   Ink2Runner (inkling2.py)
     Engine (engine.py)       Qwen4Engine (qwen4_native.py)   Ink2Native (_ink2_native.py)
            │                            │                            │
            ▼                            ▼                            ▼
     _native.py (ctypes)      qwen4_native.py (ctypes)       _ink2_native.py (ctypes)
     include/yskn_abi.h       include/yskn_qwen4_abi.h       src/inkling2/ink2_api.h
            │                            │                            │
            ▼                            ▼                            ▼
     src/c_api.cpp            src/qwen4/qwen4_capi.cpp       src/inkling2/ink2_engine.cpp
     Engine35 / EngineGemma4  EngineQwen4 (GDN + QSA +       Ink2Engine (CUDA / HIP /
     (optional EngineInk2)    MoE + PLE + DFlash2 + Vision)  CPU emulator)
```

## 4. C99 ABI Contracts & Container Detection

Every native engine exposes a pure-C99 binary interface consumed by Python `ctypes` (and usable from C, C++, or Rust):

- **`yskn` (`include/yskn_abi.h` + `src/yskn_ms.h` → `src/c_api.cpp`)**: Lifecycle (`yskn_open`, `yskn_open_tp`, `yskn_close`, `yskn_reset`), prompt reading & generation (`yskn_spec_generate`, `yskn_decode`, `yskn_verify`, `yskn_commit`), runtime controls (`yskn_set_opt`, `yskn_set_suppress`, `yskn_cancel`), and experimental multi-stream slots (`yskn_ms_*`). Optional features are probed dynamically via `getattr(dll, ...)` so older libraries keep working.
- **`yskn_qwen4` (`include/yskn_qwen4_abi.h` → `src/qwen4/qwen4_capi.cpp`)**: Strict additive ABI v1 with versioned `struct_size` structs (`yskn_q4_create_params`, `yskn_q4_info`) and feature groups (`REQUIRED_SIGNATURES`, `OPTIONAL_SIGNATURES`, `VISION_SIGNATURES`, `LOOP_SIGNATURES`, `STEER_SIGNATURES`, `SUPPRESS_SIGNATURES`). All 31 C99 exports are checked bidirectionally against [`qwen4_native.py`](../python/yasakani/qwen4_native.py) by `tools/ci/run_ci.py --abi-only`.
- **`yskn_inkling2` (`src/inkling2/ink2_api.h`)**: Self-contained ABI with capability bits (`ink2_capabilities()`) covering packed dense weights, drafter, and vision tower.

Model containers are distinguished by their 4-byte magic header (see [`docs/FORMAT.md`](FORMAT.md)):

| Magic | Meaning |
|---|---|
| `YSKN` | Qwen3.8-27B, Gemma 4 31B, or converted Inkling-2 weights |
| `YQK4` / `YQ4\0` | Qwen4-35B-A3B main weights container (`.yskn` or legacy `.yq4`) |
| `YQD2` / `YQV4` | Qwen4 DFlash2 drafter (`YQD2`) and on-demand Vision Tower (`YQV4`) sidecars |
| `PLE8` / `PLE4` | Qwen4 Layer-1 host-RAM PLE N-gram tables (FP8-E4M3 or Q4_0) |

## 5. Native Engines, Build Targets & GPU Portability

[`CMakeLists.txt`](../CMakeLists.txt) builds all native libraries from a single tree (all GPU paths use 4-bit RotG4 KV caches where applicable):

| Target / CMake Option | Shared Library | Primary Sources | Backends & Architectures |
|---|---|---|---|
| Default (`yskn`) | `yskn.dll` / `libyskn.so` | `src/c_api.cpp`, `src/engine35.cpp`, `src/engine_gemma4.cpp`, `src/q35_*.cu`, `src/gemma4_*.cu` | NVIDIA CUDA (`sm_70`, `sm_86`, `sm_89`, `sm_120`, `sm_121`) and AMD ROCm HIP (`-DYSKN_HIP=ON`, `gfx1100..gfx1201`) |
| `-DYSKN_WITH_QWEN4=ON` | `yskn_qwen4.dll` / `libyskn_qwen4.so` | `src/qwen4/qwen4_capi.cpp`, `src/qwen4/engine_qwen4.cpp`, `src/qwen4/q4_*.cu` | NVIDIA CUDA (`70;86;89;120a`, optional `compute_89` PTX) and AMD ROCm HIP (`YSKN_HIP_RDNA4` for `gfx12`) |
| `-DYSKN_WITH_INK2=ON` (Linux CUDA) | Compiled into `libyskn.so` | `src/engine_ink2.cpp`, `src/ink2_*.cu` | Linux NVIDIA CUDA (requires cuBLAS; reads raw safetensors folder) |
| Standalone Inkling-2 | `yskn_inkling2.dll` / `libyskn_inkling2.so` | `src/inkling2/` (`build.cmd`, `build_linux.sh`, or `-DYSKN_HIP=ON -DYSKN_HIP_INK2=ON`) | Windows / Linux NVIDIA CUDA, AMD ROCm HIP, and CPU host build (`ink2_host.dll`) |

**Portability & virtual-silicon guards**:
- **Volta (`sm_70`) & multi-arch CUDA**: Runtime architecture selection lives in `src/gpu_caps.cu` and `src/gpu_compat.hpp`, with Volta-safe kernels in `src/volta_compat.cuh`, `src/lnord_volta.cuh`, `src/q35_g6_volta.cuh`, and `src/q35_atx_rotg4_volta.cuh`. Developers without physical V100 / Radeon cards can exercise portable execution paths via `YSKN_VOLTA_PATH=1` (`yskn`) or `-DYSKN_Q4_FORCE_SM70_SIM=ON` / `-DYSKN_Q4_FORCE_AMD_SIM=ON` (`yskn_qwen4`).
- **AMD ROCm HIP (`-DYSKN_HIP=ON`)**: `src/hip/compat/` translates CUDA runtime/WMMA primitives to HIP Wave32, while `src/hip/rdna4/` and `src/hip/qwen4/q4_hip.h` enable RDNA 4 (`gfx12`) WMMA fast paths when `YSKN_HIP_ARCHITECTURES` targets `gfx1200`/`gfx1201` exclusively.
- **2-GPU Tensor Parallelism (`TP=2`)**: Controlled via `YSKN_DEVICES=0,1` (`yskn_open_tp` + `src/q35_tp.cu` for Qwen3.8; `src/inkling2/` for Inkling-2), splitting weights and KV caches 50% / 50% with P2P and mapped-host DMA fallback.

### Native Module Map

For kernel contributors, the major CUDA/HIP files are organized by model family and subsystem:

- **Qwen4-35B-A3B (`src/qwen4/`)**:
  - `engine_qwen4.cpp` / `engine_qwen4.hpp`: Host orchestration, CUDA Graph capture, and KV/PLE memory allocation (`q4_format.hpp`, `q4_h2d_stage.hpp`).
  - `q4_gdn.cu` / `q4_gdn_chunk64.cuh`: 30 Gated DeltaNet recurrent layers and Chunk-64 WY prompt reading.
  - `q4_qsa_rotg4.cu`: 10 QSA full-attention layers with 4-bit RotG4 KV cache + FP8 Indexer.
  - `q4_linear_moe.cu`, `q4_moe_turbo.cu`, `q4_moe_lnord.cu`: Sparse MoE routing, Q8/LNORD experts, and asymmetric MoE projections.
  - `q4_dense_turbo.cu`, `q4_lnord_dense.cu`, `q4_hc_ple.cu`: Dense trunks, Hyper-Connections, and Layer-1 host-RAM PLE N-gram fusion.
  - `q4_dflash2.cu`, `q4_vision.cu`, `q4_loop.cu`, `q4_steer.cu`: DFlash2 block drafter, on-demand Vision Tower with 3D MRoPE, Open-Channel Loop adapter, and stackable directional steering.
- **Qwen3.8-27B & Gemma 4 31B (`src/`)**:
  - `engine35.cpp` + `q35_g6.cu` / `q35_atx_rotg4*.cu*` / `q35_bdraft.cu` / `q35_loop.cu` / `q35_tp.cu`: Qwen3.8-27B execution, RotG4 attention, multi-stream (`q35_atx_rotg4_ms.cu`, `q35_sample_ms.cu`), looped layers, and `TP=2`.
  - `engine_gemma4.cpp` + `gemma4_kernels.cu` + `gemma4_bdraft.cu`: Gemma 4 31B Dense inference and drafter.
  - `specx.cpp` + `edit_copy.hpp` + `copy_index.hpp`: Look-ahead tree verification and wide edit-copy loops.
- **Tools & converters (`tools/`)**:
  - `tools/convert/`: Apache-2.0 converters (`yskn_convert.py`, `qwen4_lnord_convert.py`, `q4_vision_convert.py`, `gemma4_convert.py`, `inkling2_convert.py`) and CUDA search helper (`tools/convert/native/`).
  - `tools/yskn_decode.py`: Standalone Python/NumPy container inspector and tensor verifier (independent of the C++ engines).
  - `tools/spark/build_spark.sh`: Arm64 RTX Spark / DGX Spark (`sm_121`) source builder.

## 6. Where to Make Common Changes

| Contribution | Primary Files | Verification |
|---|---|---|
| New HTTP route or API dialect field | [`server.py`](../python/yasakani/server.py), [`anthropic.py`](../python/yasakani/anthropic.py), [`responses.py`](../python/yasakani/responses.py), [`chat.py`](../python/yasakani/chat.py) | `python/tests/test_server.py`, `test_anthropic.py`, `test_responses.py` |
| New CLI flag or VRAM/runtime default | [`cli.py`](../python/yasakani/cli.py), [`inkling2_cli.py`](../python/yasakani/inkling2_cli.py), [`runtime.py`](../python/yasakani/runtime.py), [`gpu.py`](../python/yasakani/gpu.py), [`qwen4_gpu_plan.py`](../python/yasakani/qwen4_gpu_plan.py) | `python/tests/test_cli.py`, `test_runtime.py`, `test_gpu.py` |
| New C99 ABI export (`yskn` or `yskn_qwen4`) | [`include/yskn_qwen4_abi.h`](../include/yskn_qwen4_abi.h) + `src/qwen4/qwen4_capi.cpp` + [`qwen4_native.py`](../python/yasakani/qwen4_native.py) (or [`include/yskn_abi.h`](../include/yskn_abi.h) + `src/c_api.cpp` + [`_native.py`](../python/yasakani/_native.py)) | `python -B -X utf8 tools/ci/run_ci.py --abi-only` |
| Qwen4 CUDA or AMD HIP kernel change | `src/qwen4/q4_*.cu`, `src/hip/qwen4/q4_hip.h`, [`CMakeLists.txt`](../CMakeLists.txt) | `yasakani selfcheck` + `run_ci.py --full` (+ optional `SM70_SIM` / `AMD_SIM`) |
| New GPU architecture / HIP portability | [`CMakeLists.txt`](../CMakeLists.txt), `src/gpu_caps.cu`, `src/gpu_compat.hpp`, `src/volta_compat.cuh`, `src/hip/compat/`, `src/hip/rdna4/` | `python/tests/test_v100_amd_067.py`, `test_v100_amd_v2upgrade.py`, `yasakani selfcheck` |
| Browser launcher / WebChat UX | [`quickstart/quickstart.py`](../quickstart/quickstart.py), [`quickstart/chat.html`](../quickstart/chat.html) | `python/tests/test_quickstart_*.py` |

## 7. Local CI & CPU-Only Verification

All Python tests under [`python/tests/`](../python/tests/) run with zero GPU hardware by replacing native shared libraries with mocks or the C stub (`python/tests/stub/yskn_stub.c`). Run the pure-stdlib verifier before opening a pull request (works on both Windows and Linux with `CUDA_VISIBLE_DEVICES=""`):

```sh
# Fast check: Python syntax + C99 ABI parity + version consistency + quick unit subset
python -B -X utf8 tools/ci/run_ci.py --fast

# Full check: syntax + C99 ABI parity + version consistency + entire CPU unittest suite
python -B -X utf8 tools/ci/run_ci.py --full

# ABI parity only (zero third-party dependencies; supports --json)
python -B -X utf8 tools/ci/run_ci.py --abi-only
```

The ready-to-activate GitHub Actions workflow blueprint lives at [`docs/ci/github_actions_ci.yml`](ci/github_actions_ci.yml).
