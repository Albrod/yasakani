# Vulkan Port Blueprint: Full-Parity Qwen4 YASAKANI (`yasakani-v067-sys1`) on Pro (Apple M2 Max / Honeykrisp)

**Date**: 2026-12-07
**Target Host**: `Pro` — Apple MacBook Pro 14" (M2 Max `apple,j414c` / `t6021`, 38-core G14C B1 GPU, 94.53 GiB UMA RAM, Linux `7.1.12` aarch64, Mesa `26.3.1` Honeykrisp, Vulkan `1.4.363`)
**Baseline Source**: `/home/au/w/yasakani-qwen4-vk` (`main` @ `7484aea baseline-dgx-v067-sys1`, synced from DGX `yasakani-v067-sys1`)
**Proven Vulkan Reference**: `/home/au/yv-build/2c-integrated-014/src/vulkan` (YASAKANI v0.1.4 Vulkan runtime, 19.2K LOC) and `/home/au/yv-build/2e/src/vulkan` (Apple G14C trellis tuning)
**Non-Goals**: Zero `llama.cpp` / `llama-server`, zero CUDA/HIP runtime dependencies, zero runtime `metal2vk` translation.

---

## 1. Executive Summary & Architectural Strategy

`yasakani-v067-sys1` serves `Qwen/Qwen4-35B-A3B` (`qwen4-35b-a3b-max-quality-32gb-v2.yskn`, 17.92 GiB) + host PLE sidecar (`qwen4.ple4` 9.83 GiB / `qwen4.ple8` 19.07 GiB) + `DFlash2` Q8 block drafter (401 MiB) + `--suppress-tokens mask_zh-TW_t1.json` + `--steer` (`steer_v1`) + `LoopCD-Hidden` + `state_snap` + OpenAI/Anthropic/Responses/System One/Clairic HTTP endpoints.

Porting `libyskn_qwen4.so` natively to Vulkan on Pro is clean and memory-safe:
- **Zero-copy Host-UMA PLE**: On Pro, `qwen4.ple4` (9.83 GiB) stays in regular host `mmap`/`malloc` memory (**0 B Vulkan GPU VA**). The CPU executes the 16-table N-gram hash gather (`8 KiB/token`, `< 2 µs`) directly into a host-coherent Vulkan buffer (`memoryTypes[0]`, `0x000f`).
- **GPU Footprint Fits Comfortably**: Under `HK_SYSMEM=64424509440` (60.0 GiB in raw bytes — **NOTE**: Mesa Honeykrisp parses `HK_SYSMEM` as raw integer bytes via `strtoull`, so `60G` would silently parse as `60` bytes! Always pass `64424509440`), safely under kernel `agx`'s ~63–64 GiB per-process VA limit:
  - Weights (`32gb-v2.yskn`): **17.92 GiB**
  - DFlash2 Q8 drafter: **0.43 GiB**
  - Fixed states (30L GDN FP32 `S` 60.0 MiB + GDN/PLE conv 1.55 MiB + RotG4 Sink16/Ring512 11.8 MiB) + workspace/scratch (~0.5 GiB): **~0.6 GiB**
  - RotG4-256 + FP8 Indexer KV (`5,760 B/tok`): **0.70 GiB @ 128K**, **1.41 GiB @ 256K**, **5.63 GiB @ 1M**
  - **Total Vulkan VA**: **~19.65 GiB @ 128K** (`~24.6 GiB @ 1M`) — leaving `> 35 GiB` headroom in the `60 GiB` Vulkan heap (and fits alongside `rec-flint.service` at 128K in 94.53 GiB system RAM, or cleanly with `~65 GiB` system headroom if `rec-flint` is stopped).
- **Direct Code Reuse**:
  - **100% of `python/yasakani/`** (76K LOC, including `server.py`, `qwen4_runner.py`, `qwen4_tokenizer.py`, `systemone.py`, `clairic.py`, `responses.py`, `anthropic.py`, `steer.py`) is already v0.6.7 + Sys1/Clairic complete; only 3 tiny Linux/Vulkan guards are needed when `nvidia-smi` is absent.
  - **100% of pure-host C++ logic in `src/qwen4/`** (`q4_format.hpp`, `PromptNgramLookup` / `HybridSpecController` / `Q4SplitMix64Rng` / `q4_speculative_verify_slot` in `engine_qwen4.hpp`, `compute_mrope_position_ids` in `q4_vision.hpp`, host `steer_v1` safetensors parser from `q4_steer.cu`, host `q4_loop_parse_host` from `q4_loop.cu`) compiles directly without CUDA.
  - **100% of `yskn_vk::rt`** (`context`, `buffers`, `pipelines`, `transfer`, `glslc` + `check_spirv.py` + `embed_spv.cmake`, `numeric.glsl`, `trig.glsl`) is proven on Pro in `/home/au/yv-build/2c-integrated-014/src/vulkan/runtime/`.

---

## 2. `libyskn_qwen4.so` C99 ABI & Reuse Classification

### 2.1 Complete C99 Export Contract (`include/yskn_qwen4_abi.h` — 36 Functions)

Every symbol in `include/yskn_qwen4_abi.h` must be exported with `YSKN_Q4_API` visibility and exact binary layout (`YSKN_Q4_ABI_VERSION = 1`, `yskn_q4_create_params` 56 B, `yskn_q4_info` 64 B, `yskn_q4_draft_out` 16 B, `yskn_q4_layer_checksum` 28 B, `yskn_q4_status` `0..-10`):

| Group | Symbols | Vulkan Implementation Notes |
|---|---|---|
| **Lifecycle & Core** (10) | `yskn_q4_create`, `yskn_q4_free`, `yskn_q4_reset`, `yskn_q4_prefill`, `yskn_q4_step`, `yskn_q4_step_draft`, `yskn_q4_get_logits`, `yskn_q4_selfcheck`, `yskn_q4_kv_bytes_per_tok`, `yskn_q4_ple_mode` | `use_graph` accepted and mapped to pre-recorded/batched `CommandBatch` (no CUDA Graph required); `ple_mode` resolves `AUTO -> Q4_PINNED/FP8_PINNED` (host UMA RAM, 0 B Vulkan VA). |
| **Telemetry / Control / Sampling** (8) | `yskn_q4_position`, `yskn_q4_vocab_size`, `yskn_q4_info_get`, `yskn_q4_cancel`, `yskn_q4_truncate`, `yskn_q4_set_sampling`, `yskn_q4_last_error`, `yskn_q4_build_info` | `yskn_q4_cancel` atomic flag checked per chunk/round; `yskn_q4_set_sampling` drives exact host `Q4SplitMix64Rng` + `q4_speculative_verify_slot` (matching CUDA `engine_qwen4.hpp` bit-for-bit). |
| **Token Suppression** (1) | `yskn_q4_set_suppress` | Maintains host `suppress_mask_` bitset AND GPU `u32` bitmask buffer (`7,760 × u32 = 31 KB`) applied inside GPU argmax & verify logits (`-INFINITY`), guaranteeing 0 leaks on both greedy and sampled paths. |
| **Steering** (3) | `yskn_q4_add_steer`, `yskn_q4_clear_steer`, `yskn_q4_steer_count` | Full `steer_v1` `.safetensors` + raw `.f32` stackable subblock steering (`attn_out`/`ffn_out`, `preserve_norm`). Note: `yasakani-v067-sys1` has **`steer_v1` only** (no `steer_v2`/CAST in `q4_steer.cu`); struct layout reserves optional condition-vector fields for seamless future `steer_v2` CAST addition. |
| **Loop Adapter (`LoopCD-Hidden`)** (2) | `yskn_q4_loop_info`, `yskn_q4_set_loop_omega` | Full `Looped-Qwen4-35B-A3B` open-channel recurrence (`T=2..8`, `YSKN_Q4_LOOP_ADAPTER`/`YSKN_LOOP_*` env vars, `HCWorkspaceEntry`, `HCCrossPassMixer`, `<think>` mask, `LoopCD-Hidden`). |
| **State Snapshot (Sys1)** (5) | `yskn_q4_save_state`, `yskn_q4_restore_state`, `yskn_q4_free_state`, `yskn_q4_state_position`, `yskn_q4_state_bytes` | Full host-RAM snapshot (~82.5 MiB at `T=1`) of GDN `S`/conv, PLE conv/ctx2, QSA RotG4 rings & indexer tails, DFlash2 KV ring, last logits, loop think state, `HybridSpecController` history, and `kv_prefix_hash`. |
| **On-Demand Vision** (7) | `yskn_q4_load_vision`, `yskn_q4_unload_vision`, `yskn_q4_vision_loaded`, `yskn_q4_vision_vram_bytes`, `yskn_q4_encode_image_patches`, `yskn_q4_encode_rgb_u8`, `yskn_q4_prefill_multimodal` | **Phase A (live DGX/MSI parity, `vision=false`)**: Export all 7 symbols; `load_vision`/`encode_*` return `YSKN_Q4_ERR_UNSUPPORTED`, `vision_loaded` returns `0`, `prefill_multimodal` works for text-only / pre-encoded BF16 embeds using host `compute_mrope_position_ids`. **Phase B (optional follow-on)**: Port 27-block ViT shaders (`q4_vision.cu`). |

**Exact `yskn_q4_build_info()` string for Vulkan Phase A**:
```text
abi=1;arch=qwen4;backend=vulkan;driver=honeykrisp;pdl=0;rotg4=1;dflash2=1;lnord=1;ple4=1;vision=0;mrope3d=1;tc_m8=0;commit1g=0;hybrid_lookup=1;dfl_tc_q8=0;spec_sample=1;loop_q4=1;steer=1;suppress=1;state_snap=1
```
*(Critical check from `python/yasakani/qwen4_native.py:555-580`: `supports_spec_sampling` explicitly checks `"spec_sample=1"` in `build_info()`, while `supports_loop`, `supports_steer`, `supports_suppress`, `supports_state_snapshot` check ctypes symbol presence.)*

### 2.2 Source File Classification (`src/qwen4/` + `python/yasakani/`)

| Existing Source | CUDA Hits | Disposition in Vulkan Port |
|---|---|---|
| `include/yskn_qwen4_abi.h` | 0 | **Reuse verbatim** (unchanged C99 ABI header). |
| `src/qwen4/q4_format.hpp` | 0 | **Reuse verbatim** (`MmapFile`, `Yqk4Container`, `Ple8Header`, `Q4Dtype`, `parse_ple_header_any`). |
| `src/qwen4/engine_qwen4.hpp` (lines 1–850) | 0 | **Reuse verbatim** via `#define YSKN_Q4_HYBRID_LOOKUP_ONLY` (`PromptNgramLookup`, `HybridSpecController`, `Q4SplitMix64Rng`, `Q4SamplingParams`, `q4_build_target_distribution`, `q4_sample_from_logits`, `q4_speculative_verify_slot`). |
| `src/qwen4/q4_vision.hpp` (`compute_mrope_position_ids`) | 0 | **Reuse verbatim** (extract or include pure-host mRoPE helper). |
| `src/qwen4/qwen4_capi.cpp` | 1 (`cudaSetDevice`) | **Mirror cleanly** into `src/qwen4_vk/qwen4_vk_capi.cpp` (zero CUDA includes; maps `yskn_vk::rt::VkError` -> `YSKN_Q4_ERR_CUDA` / `YSKN_Q4_ERR_OOM_VRAM`). |
| `src/qwen4/q4_steer.cu` (host parser lines 1–315, 480–560) | host-clean | **Extract host parser** (`steer_v1` safetensors/f32 loader + spec parser) into `q4_vk_steer.cpp`; replace 2 CUDA kernels with 1 GLSL shader (`steer_subblock.comp`). |
| `src/qwen4/q4_loop.cu` (host parser `q4_loop_parse_host`) | host-clean | **Extract host parser** (`SafeTensorReader` + MLX sidecar parser) into `q4_vk_loop.cpp`; replace CUDA kernels with 4 GLSL shaders. |
| `src/qwen4/*.cu` (10 remaining GPU kernel files, ~24.5K LOC) | heavy | **Replaced by clean GLSL 460 compute shaders + Vulkan dispatch wrappers** (see Sec. 3 & Sec. 5). Note: CUDA's `q4_dense_turbo.cu`, `q4_moe_turbo.cu`, `q4_linear_moe.cu` contain many SM70/80/89/90/120a PTX/MMA specializations — Vulkan only needs **one clean portable shader family per op** tuned for Honeykrisp (`subgroupSize=32`, `dotPacked4x8EXT`, `<= 32 KiB` SMEM). |
| `python/yasakani/` (all 30+ modules) | 0 runtime | **Reuse 99% verbatim**. 3 minimal patches in Module 4: (1) `qwen4_native.py`: add `build_qwen4_vk/bin` to `_candidate_paths()` and check `YASAKANI_QWEN4_DLL`; (2) `cli.py` / `gpu.py`: when `nvidia-smi` is absent and `libyskn_qwen4.so` reports `backend=vulkan`, skip CUDA-only `nvidia-smi` hard errors and allow Vulkan heap query (`vulkaninfo` / `HK_SYSMEM` env fallback); (3) `qwen4_gpu_plan.py`: accept Vulkan device memory (`60 GiB` with `HK_SYSMEM=64424509440`, else `47.27 GiB` from `vulkaninfo`) so `yasakani serve` auto-plans cleanly on Pro without requiring manual overrides. |

---

## 3. Exact Data Structures & Mathematical Specification

### 3.1 Model Geometry (`Qwen/Qwen4-35B-A3B`)
- `H = 2048`, `L = 40` (`30` GDN linear attention + `10` QSA sparse full attention, read from `meta["layer_types"]`), `hc = 4` streams (`H_4stream = 8192` FP32/tok), `V = 248,320`, `ple_layer = 1`, `eps = 1e-6`, `max_native_ctx = 1,048,576`, `kTmax = 64` (chunked prefill max rows).
- **GDN (30 layers)**: `GK = 16` (Q/K heads), `GV = 32` (V/Z/beta/g heads, 2:1 repeat), `GD = 128`, `CONV = 8192` (`Q=2048 | K=2048 | V=4096`), `Z = 4096`, `conv_k = 4` (`state[8192, 3]` FP32), `S[32, 128, 128]` FP32 (2.0 MiB/layer).
- **QSA (10 layers)**: `HQ = 16`, `HKV = 2` (GQA 8:1), `HD = 256`, `partial_rope_dim = 64` (3D interleaved mRoPE `[11, 11, 10]`, `rope_theta` from container metadata), Indexer: `4` Q heads × `128`, `1` K head × `128`, 4-token mean pooling (`complete_g = (pos+1) >> 2`), top-512 groups (`2048` + up to 3 tail tokens = `2051` keys).
- **MoE (40 layers)**: `E = 256` experts, `top_k = 8`, `I_moe = 512` (`W13: [256, 1024, 2048]`, `W2: [256, 2048, 512]`); Shared expert `I_sh = 512` (`sh.gu: [1024, 2048]`, `sh.down: [2048, 512]`, `sh.gate: [2048]`).

### 3.2 Weight Formats (`YQK4` v1 Container)
Live `qwen4-35b-a3b-max-quality-32gb-v2.yskn` uses **4 active weight dtypes** (plus `DT_LNORD_K4/K6/ROW` for P2–P4 compatibility):

1. **`DT_F32` (0)**: 1D/small tensors (`attn_hc.norm`, `mlp_hc.norm`, `final_hc.norm`, `gdn.{conv1d,A_log,dt_bias,norm}`, `qsa.{q,k,iq,ik}_norm`, `ple.{norm_key,norm_query,norm_conv,conv1d}`, `sh.gate`). Stored directly as FP32 SSBOs.
2. **`DT_BF16` (1)**: Dense `[N, K]` `uint16_t` (`gdn.ab [64,2048]`, `moe.router [256,2048]`, `attn_hc.inj [4,8192]`, `mlp_hc.inj [4,8192]`, `qsa.idx_qk [640,2048]`, `ple.{key_proj,val_proj}`). Loaded as `u32` (packed 2×BF16), unpacked via `uintBitsToFloat((word & 0xFFFFu) << 16)` and `uintBitsToFloat(word & 0xFFFF0000u)`.
3. **`DT_Q8_32` (2)**: Int8 `[N, K]` (`.q`) + FP16 scales `[N, K/32]` (`.s`). Used for `embed`, `lm_head`, `gdn.{qkvz,out}`, `qsa.{qkv,o}`, `hc.{down,up}`, `sh.{gu,down}`, and `DFlash2` Q8.
   - **Vulkan execution**: Pre-quantize activation `x[T, K]` per 32-element group to `int8 qx[T, K]` + `float xsc[T, K/32]`, then accumulate exact 32-element int32 dot products via **`GL_EXT_integer_dot_product` (`dotPacked4x8EXT`)**, scaling each group by `f16_to_f32(w_scale) * xsc` in FP32. (For `embed`, direct row dequant `int8 * fp16_scale` -> broadcast across 4 streams).
4. **`DT_LNORD_K8` (9) (and `K6`=8, `K4`=7, `DT_LNORD_ROW`=10)**: Used for all 40 layers' routed MoE `W13` and `W2` (`L{i}.moe.w13.lno` + `.sc`, `L{i}.moe.w2.lno` + `.sc`) and optionally dense/embed in P2–P4.
   - **Exact packed `lno` layout** (`q4_moe_lnord.cu:419-456`):
     - `NU = K / 2` (`4` uvec4s/lane for K=8, `3` for K=6, `2` for K=4), `G = Kc / 512`, `ntiles = N / 16`.
     - Per-expert stride in `uvec4`: `e_lno_stride = ntiles * G * 2 * NU * 32`.
     - Element `(e, tile16, g, blk∈{0,1}, u∈[0,NU), lane∈[0,32))` sits at `lno[e * e_lno_stride + ((tile16 * G + g) * 2 + blk) * NU * 32 + lane]`.
     - Within each 32-lane warp: `gi = lane >> 2` (`0..7`), `tig = lane & 3` (`0..3`), packing 2 rows (`row0 = tile16*16 + gi`, `row1 = row0 + 8`) × `K` uint32 words covering a 256-weight trellis sequence (`ks = 2*g + blk`), split into 4 segments (`tig=0..3`) of 64 weights each (with `q0_init` carried from the prior `tig-1` lane via `subgroupShuffle` or 12-bit overlap!).
   - **Trellis decode & codebook**: Zero-dependency bit extraction (`lno_decode_pair_step` for `K=4,6,8`), looking up pairs of signed int8 weights from `lnord.lut8_k{4,6,8}` (`4096 × u16 = 8 KiB`, loaded into workgroup shared memory!).
   - **H512 Rotation + Group-512 INT8 Activation Quant** (`lno_wfwht512` + `lno_wa8_tail`):
     - Multiply input `x` by deterministic `sg_in[cols]` (`±1` from `sign_seed=7`), run 512-point Sylvester FWHT (`1/sqrt(512) = 0.0441941738f`), round to FP16 (`float16_t` -> `float`), quantize per 512-group to `int8 [-127, 127]` with `alpha = max(|x|)/127`.
     - Executed **once per token** before MoE `W13` (shared across all 8 active experts) and **once per active `(token, expert)`** on SwiGLU output before `W2`.
   - **Output dequant & optional output H512**: Integer dot sum over `g = 0..G-1` multiplied by `alpha[g] * tau[row]` (`tau = f16_to_f32(sc) * lnord_gamma[ki]`), plus optional inverse `H512` * `sg_out[rows]` when `has_rot_out` is true.
   - **Honeykrisp Optimization**: Reuse `yv-build/2e/src/vulkan/linear/gen_apple_trellis.py` insight — compact scalar `uint` loads / explicit subgroup `dotPacked4x8EXT` loops with `subgroupSize=32`, zero dynamic indexing into register arrays.

### 3.3 Host-UMA PLE Table (`PLE4` / `PLE8`) & Layer-1 PLE Block
- **Container** (`q4_format.hpp:171-225`): 512-byte header (`"PLE4"` or `"PLE8"`, `ver=1`, `total_rows`, `dim=128`, `eos_token_id=248044`, `weight_scale`, `multipliers[3]`, `vocab_sizes[16]`, `offsets[16]`).
  - `PLE4`: `total_rows × 66 B` (`9.83 GiB`) — `[u16 fp16_scale, u8[64] nibbles]`, `val = (nib - 8) * sc`.
  - `PLE8`: `total_rows × 128 B` (`19.07 GiB`) — FP8 E4M3FN byte `b`, `val = e4m3_to_f32(b) * weight_scale`.
- **Host Gather (Pro UMA)**: On `Pro`, host CPU hashes `T` tokens (`c0 = ids[t]`, `c1`, `c2` with `eos_id` reset; `h=0..7` bigram, `h=8..15` trigram) directly from `mmap` or `malloc`'d host buffer into a host-coherent `d_ple_emb` Vulkan buffer (`[kTmax, 2048]` FP32, `<= 512 KiB`). Cost: `16 × 128` floats = `8 KiB/tok` -> `< 2 µs` for `T=1`, `< 100 µs` for `T=64`, while keeping **100% of the 9.83/19.07 GiB table outside Vulkan's 60 GiB VA cap**.
- **Layer-1 GPU ops** (`q4_hc_ple.cu:753-845`):
  1. `ple_k = Linear(ple.key_proj, d_ple_emb)` (`[T, 8192]`), `ple_v = Linear(ple.val_proj, d_ple_emb)` (`[T, 2048]`).
  2. `k_ple_gate_and_norm`: per stream `s∈[0..3]`, RMSNorm `H[s]` (`wq`) and `ple_k[s]` (`wk`), compute `sc = dot * 0.0220970869f` (`1/sqrt(2048)`), `g = sigmoid(copysign(sqrt(max(|sc|, 1e-6)), sc))`, `gv = g * ple_v`, `gvn = RMSNorm(gv) * wc`.
  3. `k_ple_dilated_conv_add`: causal depthwise Conv1d with state `[8192, 9]` FP32 (`dilated` taps from `ple.conv1d`) + residual add to `H`. Includes `verify_m8` snapshot/rollback/commit for speculative rounds.

### 3.4 4-Stream Hyper-Connections (`HC`)
- `k_hc_grouped_norm`: 4 independent RMSNorms (each 2048 dims, `1+w`, `eps=1e-6`) -> `Hn[T, 8192]` (+ optional pre-quantized `Hn_qx`/`Hn_xsc` for Q8_32).
- `k_hc_down_inj`: `lo = SiLU(0.25 * Linear(down [256,8192], Hn))`, `inj4 = Linear(inj [4,8192], Hn)`.
- `k_hc_up_mix_mean`: `gate = sigmoid(Linear(up [8192,256], lo))`, `x[t, c] = 0.25 * sum_{s=0..3}(gate[t, s, c] * Hn[t, s, c])`.
- `k_hc_combine_norm`: `H[t, s, c] += inj4[t, s] * y[t, c]`, fused with next-subblock `grouped_norm` (`attn_hc_norm` or `mlp_hc_norm` or `final_hc_norm`).

### 3.5 30L Gated DeltaNet (GDN) Linear Attention
- Projections: `qkvz = Linear(gdn.qkvz [12288,2048], x)`, `ab = Linear(gdn.ab [64,2048], x)`.
- `gdn_conv_l2_ab.comp`: Depthwise Conv1d (`k=4`, state `[8192, 3]` FP32) + SiLU on `Q[2048], K[2048], V[4096]`, L2-norm per 128-dim head (`Q *= 1/sqrt(128) = 0.0883883476f`, `K` unit-norm), `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)` (`softplus(x) = x > 20 ? x : log(1 + exp(x))`).
- **State Update (`S[32, 128, 128]` FP32)**:
  - **Decode & Verify (`T=1..8`)**: `gdn_state_recur.comp` — 128 workgroups (`32 heads × 4 V-tiles of 32`), 128 threads (`128 K-dims × 32 V-dims` tile in registers = 32 FP32 regs/thread, 0 SMEM needed for `S`!). Exact recurrence:
    `pred = sum_k S[k,v] * k[k]`, `S[k,v] = exp(g)*S[k,v] + beta * k[k] * (v[v] - exp(g)*pred)`, `o[v] = sum_k S[k,v] * q[k]`.
    In `verify_m8`, updates are NOT written to committed `S` (or saved `qkvz8/q8/k8/v8/b8/g8` are committed for `n_commit ∈ 1..8` via `gdn_commit_all.comp`).
  - **Prefill (`T >= 16`)**: `gdn_wy_chunk32.comp` — **Chunk-32 WY** (sized to `<= 24 KiB` shared memory instead of CUDA's 85 KiB Chunk-64!). Stage 1 computes `M = tril_strict(beta_i * exp(gam_i - gam_j) * K K^T)`, forward-substitution `T = (I+M)^{-1}`, `W = T @ (beta*exp(gam)*K)`, `U = T @ (beta*V)`, `A = tril_incl(exp(gam_i - gam_j) * Q K^T)` in `<= 24 KiB` SMEM; Stage 2 updates `S` in register tiles (`32 × 32` blocks, 32× fewer sequential reads of `S` than scalar recurrence). Falls back cleanly to `gdn_state_recur.comp` for tail `< 32`.
- Output Gate: `gdn_norm_gate.comp` — per 128-dim V-head RMSNorm (RAW `w`, `eps=1e-6`) * `sigmoid(z)` -> `Linear(gdn.out [2048,4096], gcore)`.

### 3.6 10L QSA Sparse Attention + FP8 Indexer + 3D mRoPE + `RotG4-256` KV Cache
- **Projections**: Handles both split (`qsa.qkv [9216,2048]` + `qsa.idx_qk [640,2048]`) and unified (`qsa.qkv_idx [9856,2048]`) layouts from container metadata. Layout of `9856`: `Q_and_gate [8192]` (`16H × [256 Q, 256 gate]`), `K [512]` (`2H × 256`), `V [512]` (`2H × 256`), `idx_Q [512]` (`4H × 128`), `idx_K [128]` (`1H × 128`).
- **`qsa_prep_mrope_rotg4.comp`**:
  - Per-head RMSNorm on `Q` (`q_norm[256]`), `K` (`k_norm[256]`), `idx_Q` (`iq_norm[128]`), pooled `idx_K` (`ik_norm[128]`).
  - **3D Interleaved mRoPE** (`partial_dim=64`, sections `[11, 11, 10]`, exact match to `apply_mrope64_sh` in `q4_qsa_rotg4.cu:115-167`, using `trig.glsl` portable `sincos_reduced`).
  - **RotG4-256 Encode** (`q4_qsa_rotg4.cu:46-112`):
    - Sign-flipped 256-point FWHT (`q4_kvx_sign(d)` + butterfly * `0.0625f`).
    - Write exact BF16 rotated vector to `ksink`/`vsink` if `pos < 16`, AND to rolling 512-slot `kring`/`vring` (`rslot = pos & 511`, `rtag[rslot] = pos + 1`).
    - Quantize 256 rotated floats into 8 groups × 32 dims: `sv = bf16(max_abs / 2.734375f)`, 6-bit group scale `rg = round((gmax / (2.734375f * sv)) * 63)`, pick 4-bit Gaussian (`R4_G4[16]`) vs Uniform (`R4_M4[16]`) codebook minimizing total squared error; pack `128 B` nibbles (`kp`/`vp`) + `uint64` scale (`ks`/`vs`: 15-bit `sv_bf16` | 1-bit codebook flag | 8×6-bit `rg`).
  - **FP8 Indexer Pool**: Accumulates 4 consecutive `idx_K` vectors in `idx_tail_k[128]`; every 4th token computes `mean = acc * 0.25`, RMSNorm + mRoPE at `tail_pos0`, quantizes to OCP FP8 E4M3FN (`kp_fp8[g, 128]`) + `kp_sc[g] = max(vmax/448, 1e-12)`. Saves 8-slot snapshots (`tail_k_snap8`, `tail_meta_snap8`) during `verify_m8`.
- **Sparse Selection & Attention** (active when `pos >= 2048`):
  - `qsa_idx_score.comp`: scores all `complete_g = (pos+1)>>2` groups via `sum_{h=0..3} ReLU(dot(iq[h], kp_fp8[g]*kp_sc[g])) * 0.0883883476f`.
  - `qsa_idx_topk512.comp`: exact radix/histogram top-512 threshold selection emitting `sel_idx[t, 2051]` (512×4 group tokens + up to 3 tail tokens).
  - `qsa_attn_split.comp` + `qsa_attn_combine.comp`: Split-K GQA-8 attention (`2 KV heads × n_splits × T`, 8 subgroups/WG = 256 threads; **8 KiB SMEM** for 8-token BF16 K/V tile!). Reads `ksink`/`vsink` if `kp < 16`, `kring`/`vring` if `rtag[kp&511] == kp+1`, else decodes `RotG4-256` on the fly! Note: since both `Q` (rotated via same sign-flipped FWHT!) and `K`/`V` are orthogonal-transform invariant (`<Q, K> = <FWHT(Q), FWHT(K)>`), apply inverse FWHT to combined `O` (or decode V in rotated space and inverse-FWHT once after combine — **256× fewer inverse FWHTs!**), multiply by `sigmoid(gate)`, then `Linear(qsa.o [2048,4096], qsa_out)`.
  - Also supports exact `YSKN_Q4_KV_BF16` path (skips RotG4 encode/decode; reads `k_bf16`/`v_bf16` directly) for A/B numerical verification.

### 3.7 MoE 256E Top-8 + Shared Expert
1. `moe_router_topk.comp`: `logits[256] = BF16_Linear(moe.router, x)` -> FP32 softmax -> top-8 `(eid[8], ew[8])` renormalized to sum=1 + `sh_g = sigmoid(dot(x, sh.gate))`.
2. `moe_group_sort.comp` (for `T > 1`): groups `(t, k)` pairs by `expert_id` so each active expert loads its LNORD `W13`/`W2` weights once across all tokens routed to it (for `T=1`, direct dispatch over the 8 active `eid[0..7]` with zero sort overhead).
3. `h512_quant.comp`: rotates `x[T, 2048]` once via `H512` + `sg_in` -> `qx_in[T, 2048]` (`i8`) + `alpha_in[T, 4]` (`f32`).
4. `moe_lnord_w13.comp`: runs `W13` (`1024 × 2048`, `DT_LNORD_K8/K6/K4`) for active `(expert, token)` pairs -> applies SiLU(gate) * up -> fuses `H512` + `sg_in_w2` quant directly into `qx_act[slot, 512]` (`i8`) + `alpha_act[slot, 1]` (`f32`)!
5. `moe_lnord_w2.comp`: runs `W2` (`2048 × 512`, `DT_LNORD_K8/K6/K4`) -> weighted accumulate `sum_{k=0..7} ew[t,k] * out[slot]` into `d_y[T, 2048]`.
6. Shared expert: `Linear(sh.gu, x)` -> SwiGLU (`contiguous_gate_up` flag respected from `meta["lnord"]["sh_gu_layout"]`) -> `Linear(sh.down, sh_act)` -> `d_y += sh_g * sh_out`.

### 3.8 DFlash2 Drafter (`YQD2`), `HybridLookup`, `spec_sample`, Steer, LoopCD, State Snapshots
- **DFlash2 (`q4_dflash2_q8.yskn`, 401 MiB)**:
  - `YQD2` container (`layers=5, H=2048, I=6144, NH=16, NKV=2, HD=128, W=2048, block_size=8, mask_token_id, conv_taps, selector_rank=256, selector_top_k=16, target_layer_ids=[19,23,27,31,35]`, `tap_mode=4` default).
  - Tap capture: captures 1-stream `d_x[T, 2048]` at entry of `lid = tap_layer + 1` into `d_tap_buf[max_cap_t, 5, 2048]`.
  - Context KV commit (`commit_kv`): `fc` (`10240 -> 2048` Q8_32) -> `hidden_norm` -> 5 layers' `kv_slice` (`512 × 2048` Q8_32) + `k_norm` + RoPE -> circular BF16 KV cache `rk[5][2, 2048, 128]`, `rv[5][2, 2048, 128]` (10.0 MiB total).
  - Draft block (`block_size=8`): embed `[prev_tok, mask×7]` -> 5 layers (LN1 + dynamic gated conv `akp`/`abase` + QKV + Q/K norm + RoPE + causal sliding-window GQA over `[ctx_kv, blk_kv]` + O + LN2 + `mkp`/`mbase` + SwiGLU MLP) -> `final_norm` -> shared target `lm_head` top-16 per slot `[7, 16]` -> CandidateSelector (`sel.proj`/`sel.emb`/`sel.succ`) walk -> 7 drafted token IDs.
  - **Verification & Rollback**: Target runs `M=8` verify (`verify_m8=true`), snapshots pre-verify `gdn_S`/`gdn_conv`/`ple_conv`/`qsa_rtag+ring`/`qsa_idx_tail`, compares target argmax (or lossless `q4_speculative_verify_slot` when `temperature > 0`) against drafted tokens (respecting `suppress_mask_` and `stop_ids`), then runs 1 batched commit for `n_accept ∈ [1..8]`.
  - **Pro Performance Escape Hatch**: Because Honeykrisp lacks `cooperative_matrix`, M=8 verify cost scales super-linearly when draft acceptance is low (observed on Qwen3.8 `2c-integrated-014`). Engine supports full DFlash2 parity by default AND exposes `YSKN_Q4_MAX_DRAFT` / `--draft-mode` so Pro can benchmark and pick the optimal draft depth (`0`, `4`, or `7`) empirically.
- **Steer (`q4_vk_steer`)**:
  - `steer_subblock.comp`: 1 WG (256 threads) per token `t`, loads `y_tok[2048]` into `s_y[2048]` + `s_out[2048]` (**16 KiB SMEM**, fits cleanly in 32 KiB!). Iterates stacked ops: optional `norm_before`, rank-$K$ `s_out -= (sc * dot(qk, s_y)) * pk`, optional `s_out *= norm_before / norm_after`.
  - Hooked at exact `attn_out` (after `gdn.out`/`qsa.o`, before `attn_hc_combine`) and `ffn_out` (after MoE+shared, before `mlp_hc_combine`).
- **LoopCD-Hidden (`q4_vk_loop`)**:
  - Loads MLX/safetensors loop adapter via reused `q4_loop_parse_host()`, allocates `n_extra = num_passes - 1` state slots for core layers (`core_start..core_end`, default `L12..27` = 12 GDN + 4 QSA -> +29.3 MiB fixed + 2,308 B/tok RotG4 KV per extra pass).
  - 4 GLSL shaders (`loop_workspace_entry.comp`, `loop_cross_mixer.comp`, `loop_think_mask.comp`, `loop_cd_hidden.comp`) implementing exact pass-entry mixing, cross-pass mixers, `<think>` state machine, and `h += omega * (h - m_ref)` with RMS-match & outlier clamp.
- **State Snapshots (`q4_vk_state`)**:
  - Exact `Q4StateSnapshot` layout matching `engine_qwen4.hpp:1049-1102`: single 64-byte-aligned host buffer (~82.5 MiB at `T=1`) storing `gdn_S`, `gdn_conv`, `ple_conv`, `qsa_ring` (`rtag` + `kring` + `vring`), `qsa_idx_tail`, `dflash_kv`, `logits`, plus metadata (`pos`, `rope_delta`, `kv_prefix_hash`, `ple_ctx2`, `last_tok_out`, `loop_think_state`, `hybrid_tokens`).
  - Prefix KV validity guard: `kv_prefix_hash_` vector (`0x9E3779B97F4A7C15` seed + per-token rolling hash) ensures `restore_state()` rejects invalidated prefix KV with `YSKN_Q4_ERR_INVALID_ARG`, matching `test_state_snapshot_gpu.py`.
  - On Pro UMA, `save_state`/`restore_state` copies via host-coherent Vulkan buffers (`memcpy` at ~100+ GB/s -> **< 1 ms**!).

---

## 4. Honeykrisp (M2 Max Linux) Constraints & Concrete Mitigations

| Hardware / Driver Limit on Pro | Measured Value | Exact Mitigation in `src/qwen4_vk/` |
|---|---|---|
| Default `memoryHeaps[0]` = 50% RAM (`47.27 GiB`); kernel `agx` per-process VA cap ~63–64 GiB | `47.27 GiB` default; **`60.0 GiB` with `HK_SYSMEM=64424509440`** (raw bytes!) | (1) Launch with `HK_SYSMEM=64424509440` (never `60G`, which parses as 60 B!). (2) Keep `qwen4.ple4` (9.83 GiB) / `ple8` (19.07 GiB) in **host `mmap`/`malloc` RAM (0 B Vulkan VA)**. (3) Total Vulkan VA stays `19.65 GiB @ 128K` / `24.6 GiB @ 1M`. |
| `maxStorageBufferRange` | **`2,147,483,647` B (`2 GiB - 1`)** | Largest Qwen4 tensor (`embed`/`lm_head` Q8_32) is `485 MiB`; largest RotG4 KV plane at 1M ctx is `256 MiB` (BF16 KV is `1.0 GiB`). Sub-allocate all weights/states from **256 MiB / 512 MiB `rt::Arena` pages** so every descriptor range is `<= 512 MiB` (and total `VkDeviceMemory` allocations stay `< 90` vs `maxMemoryAllocationCount=4096`). |
| `maxComputeSharedMemorySize` | **`32,768` B (32 KiB)** | Hard static budget in every shader: `lut8` = 8 KiB, `steer` = 16 KiB, `qsa_attn` = 8 KiB, **`gdn_wy_chunk32` <= 24 KiB** (replaces CUDA's 85 KiB chunk-64), `dflash2` tiles <= 16 KiB. Enforce `<= 32768` check in `check_spirv.py`! |
| `VK_KHR_shader_bfloat16` absent | Not supported | Shared `vk_common.glsl`: `bf16_to_f32(u)` = `uintBitsToFloat(u << 16)`, bit-exact RNE `f32_to_bf16(f)`, and OCP FP8 E4M3FN encode/decode LUT matching `q4_quant_dev.cuh`. |
| `VK_KHR_cooperative_matrix` absent | Not supported (`5.88 TFLOP/s` FP32 FMA) | Use `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`) + `subgroupSize=32` (`GL_KHR_shader_subgroup_arithmetic`/`shuffle`) + register-blocked GEMV/GEMM (`M=1..8` and `M=16..64` prefill tiles) + Apple-tuned compact K8 word loads (`yv-build/2e`). |
| Resident/persistent megakernels time out (>2 WGs) | Honeykrisp DRM scheduler timeout | Zero cross-WG spinlocks or persistent kernels. Record clean DAGs in `rt::CommandBatch` using `VK_KHR_synchronization2` (`vkCmdPipelineBarrier2`) and flush periodically (e.g., per token / prefill chunk) so every GPU job completes well under watchdog timeout. |
| `maxPushConstantsSize` | `256` B | Enforce `<= 128` B push constants on every pipeline (matches `yv-build` ABI). |
| `VK_EXT_memory_budget` absent | Not supported | Track `alloc_bytes_` accurately inside `rt::Arena`/`Buffer` (matching `kapitsa-vk`'s `gpu_vk.cpp`), report exact `vram_bytes` in `yskn_q4_info_get`. |
| Zero `nvidia-smi` on Pro | Absent | Guard `python/yasakani/{cli,gpu,qwen4_gpu_plan}.py` to detect `backend=vulkan` / read `HK_SYSMEM` or `vulkaninfo` heap bytes. |

---

## 5. Exact File Layout & 4-Way Non-Overlapping Parallel Implementation Plan

### 5.0 Frozen Interface Commit (Prerequisite Step 0 — ~200 LOC, done before fan-out)
Before spawning parallel authors, land **2 tiny frozen contract headers** (zero logic, pure types/constants) so all 4 modules compile against identical signatures:
- `src/qwen4_vk/q4_vk_types.hpp`: `VkBufSlice` (wraps `yskn_vk::rt::Slice`), `Q4VkWeight` (Vulkan mirror of `Q4Weight` with `Slice data, scale, outer, lut8, lut_f16, sg_in, sg_out` + `dtype, rows, cols, lnord_k`), `Q4VkRotG4Layer`, `Q4VkPleMeta`, `Q4VkLayerWeights`, `Q4VkLoopSlot`, and cross-module C++ function signatures (`launch_vk_*`).
- `src/qwen4_vk/shaders/vk_common.glsl`: Shared GLSL 460 header (`bf16_to_f32`, `f32_to_bf16`, `e4m3_to_f32`, `f32_to_e4m3`, `wfwht512`, `q4_kvx_sign`, `trig.glsl` include, subgroup reductions, `dotPacked4x8EXT` helpers).

### 5.1 Four Disjoint Implementation Modules (Zero File Collisions)

| Worker / Module | Owned Files (Exclusive Write Scope) | Shader Count & Est. LOC | Deliverable & Unit Test |
|---|---|---|---|
| **Module 1 (`vk-linear-moe`)**: Vulkan Runtime, CMake, YQK4 Loader, Dense & MoE LNORD Kernels | `src/qwen4_vk/CMakeLists.txt`, `src/qwen4_vk/runtime/*` (ported from `yv-build/2c-integrated-014/src/vulkan/runtime/`), `src/qwen4_vk/q4_vk_weights.{hpp,cpp}`, `src/qwen4_vk/q4_vk_linear.{hpp,cpp}`, `src/qwen4_vk/q4_vk_moe.{hpp,cpp}`, `src/qwen4_vk/shaders/linear/*`, `src/qwen4_vk/shaders/moe/*` | **~14 `.comp` shaders**, ~2,600 LOC C++ + ~1,600 LOC GLSL (runtime ~1,400 LOC reused from `yv-build`) | `libyskn_q4_vk_runtime.a` + `YQK4` slabbed loader + `BF16` / `Q8_32` / `LNORD K4,K6,K8,ROW` linear + `embed` + `lm_head_argmax` + `logit_mask` + `MoE 256E top-8` + `shared expert`. Unit tests vs CPU FP64 reference. |
| **Module 2 (`vk-attn-gdn-hc`)**: HC, Host-UMA PLE, 30L GDN & 10L QSA + RotG4-256 + Indexer | `src/qwen4_vk/q4_vk_hc_ple.{hpp,cpp}`, `src/qwen4_vk/q4_vk_gdn.{hpp,cpp}`, `src/qwen4_vk/q4_vk_qsa.{hpp,cpp}`, `src/qwen4_vk/shaders/hc_ple/*`, `src/qwen4_vk/shaders/gdn/*`, `src/qwen4_vk/shaders/qsa/*` | **~18 `.comp` shaders**, ~1,900 LOC C++ + ~2,100 LOC GLSL | 4-stream HC (`norm`, `down_inj`, `up_mix_mean`, `combine_norm`, `stream_mean`), Host-UMA `PLE4`/`PLE8` gather + L1 `ple_gate_norm` + `ple_dilated_conv`, 30L GDN (`conv_l2_ab`, `state_recur`, `wy_chunk32`, `norm_gate`, `verify_commit`), 10L QSA (`prep_mrope_rotg4`, `idx_score`, `idx_topk512`, `attn_split`, `attn_combine`, `verify_snap_restore`, BF16 KV path). Unit tests vs CPU FP64 reference. |
| **Module 3 (`vk-dflash-loop-steer`)**: DFlash2 Q8 Drafter, `steer_v1`, `LoopCD-Hidden` | `src/qwen4_vk/q4_vk_dflash2.{hpp,cpp}`, `src/qwen4_vk/q4_vk_steer.{hpp,cpp}`, `src/qwen4_vk/q4_vk_loop.{hpp,cpp}`, `src/qwen4_vk/shaders/dflash2/*`, `src/qwen4_vk/shaders/steer/*`, `src/qwen4_vk/shaders/loop/*` | **~15 `.comp` shaders**, ~2,200 LOC C++ (incl. reused host parsers) + ~1,500 LOC GLSL | `Q4VkDFlash2` (`YQD2` loader, `tap_mode=4` capture, 5L Q8/BF16 backbone, sliding-window GQA, top-16 LM head + merge + CandidateSelector walk, KV snapshot/restore), `Q4VkSteerEngine` (`steer_v1` parser + `steer_subblock.comp`), `Q4VkLoopState` (`q4_loop_parse_host` + 4 LoopCD shaders). Unit tests per feature. |
| **Module 4 (`vk-engine-abi-py`)**: Engine Orchestrator, C99 ABI, State Snapshots, Python Vulkan Hooks & Test Harness | `src/qwen4_vk/engine_qwen4_vk.{hpp,cpp}`, `src/qwen4_vk/qwen4_vk_capi.cpp`, `src/qwen4_vk/qwen4_vk_state.cpp`, `src/qwen4_vk/tests/*`, `python/yasakani/{qwen4_native.py,qwen4_gpu_plan.py,cli.py}` (minimal Vulkan guards), `deploy/qw4-pro-yskn.service` | **0 shaders**, ~2,400 LOC C++ + ~120 LOC Python + tests | Complete `EngineQwen4Vk` (prefill, decode_one, speculative round w/ `HybridSpecController` + `spec_sample`, `save_state`/`restore_state`, `set_suppress`, `selfcheck`, `mrope3d`), 36-symbol `libyskn_qwen4.so` C ABI, parity harness vs `tests/golden_dgx_v067.json`, systemd service unit on `:11532`. |

**Totals**: **~47 GLSL compute shaders** (~5,200 LOC GLSL) + **~9,100 LOC C++** (including ~1,400 LOC reused from `yv-build/2c-integrated-014/src/vulkan/runtime/` and host parsers from `src/qwen4/`) + **~120 LOC Python** guards.

---

## 6. Staged Verification Gates (`G0` → `G6`)

| Gate | Scope & Commands | Pass Criteria |
|---|---|---|
| **G0 — Build & ABI** | `cmake -S src/qwen4_vk -B build_qwen4_vk -DCMAKE_BUILD_TYPE=Release && cmake --build build_qwen4_vk -j`; `nm -D build_qwen4_vk/bin/libyskn_qwen4.so`; `ldd build_qwen4_vk/bin/libyskn_qwen4.so` | 0 compiler/glslc warnings (`-Werror`); every `.spv` passes `spirv-val` + `<= 32 KiB` SMEM check; all 36 `yskn_q4_*` symbols exported; `ldd` lists only `libvulkan.so.1`, `libstdc++`, `libm`, `libgcc_s`, `libc` (0 CUDA/HIP). |
| **G1 — Unit Kernel Math** | `ctest --test-dir build_qwen4_vk --output-on-failure` (Vulkan validation layer enabled on unit tests) | 0 Vulkan validation errors; exact bit-match on integer/hash/bit-unpack (`H512` quant, `LNORD` unpack, `PLE4/8` hash, `topk512`, `RotG4` bit-pack); `relL2 < 1e-4` vs FP64 CPU oracle for `Q8_32`, `LNORD K8` MoE, `HC`, `GDN` step & chunk32, `QSA` mRoPE+GQA, `steer_v1`, `LoopCD`, `DFlash2`. |
| **G2 — Layer & Logit Parity vs DGX** | `yskn_q4_selfcheck` + deterministic `seed=42, temp=0, max_tokens=64` EN & zh-TW runs against `/home/au/w/yasakani-qwen4-vk/tests/golden_dgx_v067.json` (both `KV_BF16` and `KV_ROTG4`) | Layer checksums (`L0,1,2,3,19,23,27,31,35,39`) match DGX within `1e-3` RMS; greedy top-1 output matches DGX `golden_dgx_v067.json` (or KL `< 0.015` / `>95%` top-1 if minor FP rounding tie-break occurs). |
| **G3 — Feature Parity** | (a) `--suppress-tokens /home/au/models/qwen4-35b-a3b-yskn-v2/mask_zh-TW_t1.json`; (b) `--steer /home/au/models/Qwen4-35B-A3B-Steering/dongfangshuo-qwen4-abliterated.steer.safetensors`; (c) `DFlash2` on vs off greedy equality + `spec_sample` (`temp=0.6`); (d) `LoopCD-Hidden` (`T=3, omega=0.15`); (e) `python3 ref/sys1/test_state_snapshot_gpu.py` | (a) **0 leaks** across 32,211 suppressed IDs on zh-TW & adversarial zh-CN prompts; (b) `yskn_q4_steer_count()==1` + steered logits match DGX; (c) `DFlash2` greedy tokens bitwise-identical to `draft=none`; (d) `LoopCD` passes `yskn_q4_loop_info` + parity; (e) `test_state_snapshot_gpu.py` PASS (`max|diff| == 0.0` on branch restore!). |
| **G4 — Live HTTP & System One / Clairic** | Launch `HK_SYSMEM=64424509440 YASAKANI_QWEN4_DLL=build_qwen4_vk/bin/libyskn_qwen4.so python -m yasakani serve ... --port 11532`; run `python3 ref/sys1/verify_live_sys1.py --base-url http://127.0.0.1:11532` + `probeClairic()` | All HTTP 200: `/health`, `/ready`, `/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/systemone`, `/v1/clairic` (`debias="independent"`, `max|dp| == 0.0`), `/v1/extract`; schema & answers verified vs `golden_dgx_v067.json`. |
| **G5 — Long-Context, Memory & Perf** | 128K RotG4 allocation + prefill/decode benchmark under `HK_SYSMEM=64424509440`; record RSS, Vulkan `vram_bytes`, host PLE bytes, prefill tok/s, serial decode tok/s, DFlash2 decode tok/s, `save_state`/`restore_state` ms | Stable 128K context under `HK_SYSMEM=64424509440` (`vram_bytes < 21 GiB`, host PLE4 `9.83 GiB`), 0 Honeykrisp GPU resets/timeouts, repeatable tok/s numbers logged. |
| **G6 — Systemd Service** | Install & enable `~/.config/systemd/user/qw4-pro-yskn.service` (`127.0.0.1:11532`, `HK_SYSMEM=64424509440`, `ple4`, `mask_zh-TW_t1.json`, `dongfangshuo` steer) | `systemctl --user is-active qw4-pro-yskn` == `active`; `curl http://127.0.0.1:11532/health` + `/ready` HTTP 200; clean coexistence with `qw4-pro` in `~/.zshrc`/`~/.omo`/`~/.pi`. |
