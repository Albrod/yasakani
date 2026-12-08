# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""VRAM + Host RAM automatic planner for Qwen4-35B-A3B on YASAKANI.

Unlike conventional LLMs where only GPU VRAM matters, Qwen4-35B-A3B has a
38.15 GiB (20.48B) Layer-1 PLE N-gram table that YASAKANI offloads completely
to Host RAM / NVMe (0 GiB GPU VRAM, ~0.000 ms decode latency via async overlap
with Layer 0).  Therefore an accurate startup plan must consider **both**:

1. **GPU VRAM (12 GB / 16 GB / 24 GB / 32 GB)** ->
   - Weight profile selection (v2 Unsloth-v3.1-grade asymmetric MoE + all Q8_32 Dense/HC/Head + BF16 Indexer/PLE; requires engine v0.6.5+):
     * ``P1`` (``17.92 GiB``): LNORD K=8 MoE + Q8_32 Dense/HC/Embed/Head + BF16 Indexer/PLE
     * ``P2`` (``16.59 GiB``): Asym MoE (W13 L0-15:K6/L16-39:K8, W2 L0-39:K8) + Q8_32 Core + BF16 Idx/PLE + K=6 Embed
     * ``P3`` (``14.59 GiB``): Asym MoE (W13 K=6, W2 L0-15:K6/L16-39:K8) + Q8_32 Core + BF16 Idx/PLE + K=6 Embed
     * ``P4`` (``10.84 GiB``): Asym MoE (W13 K=4, W2 L0-15:K4/L16-39:K6) + Q8_32 Core + BF16 Idx/PLE + K=6 Embed
   - RotG4 + FP8 Indexer context sizing across standard tiers
     ``(1M, 512K, 256K, 128K, 64K, 32K)`` (stepping down to ``8K`` on tight 12/16 GB cards) using exact Qwen4 cache math:
     * ``5,440 B/tok`` RotG4 KV (10 QSA layers x 2 KV heads x 2 x 136 B)
     * ``  320 B/tok`` FP8 Indexer K cache (10 QSA layers x 128 B / 4-tok pool)
     * ``5,760 B/tok`` total variable cache + ``61.55 MiB`` fixed GDN/PLE state
       + ``11.80 MiB`` RotG4 Sink16/Local512 BF16 sidecar.

2. **Host RAM (16 GB / 32 GB / 64 GB+)** ->
   - Layer-1 PLE N-gram storage tier selection:
     * ``fp8_pinned`` (``19.07 GiB`` Pinned Mapped Host RAM, zero latency, default >= 32 GB RAM)
     * ``q4_pinned``  (`` 9.83 GiB`` Q4_0 per-128-dim row Pinned Host RAM, 16-32 GB RAM)
     * ``mmap``       (NVMe sparse file ``mmap``, ~1.5 GiB resident OS page cache, low RAM)
"""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from .qwen4_native import (
        BF16_IDX_BYTES_PER_TOK,
        BF16_KV_BYTES_PER_TOK,
        BF16_TOTAL_BYTES_PER_TOK,
        DRAFT_DFLASH2,
        DRAFT_MTP,
        DRAFT_NONE,
        FIXED_STATE_BYTES,
        FP8_IDX_BYTES_PER_TOK,
        KV_BF16,
        KV_ROTG4,
        MAX_NATIVE_CTX,
        PLE_FP8_PINNED,
        PLE_MMAP,
        PLE_MODE_BY_NAME,
        PLE_MODE_NAMES,
        PLE_Q4_PINNED,
        PLE_VRAM,
        QWEN4_CONTAINER_MAGICS,
        ROTG4_KV_BYTES_PER_TOK,
        ROTG4_TOTAL_BYTES_PER_TOK,
        is_qwen4_weights_file,
        read_file_magic,
    )
except ImportError:
    from qwen4_native import (  # type: ignore[no-redef]
        BF16_IDX_BYTES_PER_TOK,
        BF16_KV_BYTES_PER_TOK,
        BF16_TOTAL_BYTES_PER_TOK,
        DRAFT_DFLASH2,
        DRAFT_MTP,
        DRAFT_NONE,
        FIXED_STATE_BYTES,
        FP8_IDX_BYTES_PER_TOK,
        KV_BF16,
        KV_ROTG4,
        MAX_NATIVE_CTX,
        PLE_FP8_PINNED,
        PLE_MMAP,
        PLE_MODE_BY_NAME,
        PLE_MODE_NAMES,
        PLE_Q4_PINNED,
        PLE_VRAM,
        QWEN4_CONTAINER_MAGICS,
        ROTG4_KV_BYTES_PER_TOK,
        ROTG4_TOTAL_BYTES_PER_TOK,
        is_qwen4_weights_file,
        read_file_magic,
    )

try:
    from ._native import YasakaniError as _BaseError
except ImportError:
    try:
        from yasakani._native import YasakaniError as _BaseError  # type: ignore[import-not-found]
    except Exception:
        _BaseError = RuntimeError  # type: ignore[assignment,misc]


try:
    from .models_catalog import build_gpu_projection as _build_gpu_projection
    from .resource_plan import (
        AUTO_DRAFT_16GB_CUSHION_MIB,
        AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB,
        DEFAULT_RAM_AVAIL_RATIO,
        HostRamInfo,
        detect_host_ram_os as _rp_detect_host_ram_os,
        qwen4_addon_vram_mib as _rp_addon_vram_mib,
        qwen4_kv_bytes_per_token as _rp_kv_bytes_per_token,
        qwen4_loop_fixed_vram_mib as _rp_loop_fixed_vram_mib,
        qwen4_memory_profile as _rp_qwen4_memory_profile,
        qwen4_normalize_loop_passes as _rp_normalize_loop_passes,
        qwen4_runtime_and_margin_mib as _rp_runtime_and_margin_mib,
        single_device_topology as _rp_single_topology,
        solve_ple_tier as _rp_solve_ple_tier,
        vram_budget_fit as _rp_vram_budget_fit,
    )
except ImportError:
    from models_catalog import build_gpu_projection as _build_gpu_projection  # type: ignore[no-redef]
    from resource_plan import (  # type: ignore[no-redef]
        AUTO_DRAFT_16GB_CUSHION_MIB,
        AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB,
        DEFAULT_RAM_AVAIL_RATIO,
        HostRamInfo,
        detect_host_ram_os as _rp_detect_host_ram_os,
        qwen4_addon_vram_mib as _rp_addon_vram_mib,
        qwen4_kv_bytes_per_token as _rp_kv_bytes_per_token,
        qwen4_loop_fixed_vram_mib as _rp_loop_fixed_vram_mib,
        qwen4_memory_profile as _rp_qwen4_memory_profile,
        qwen4_normalize_loop_passes as _rp_normalize_loop_passes,
        qwen4_runtime_and_margin_mib as _rp_runtime_and_margin_mib,
        single_device_topology as _rp_single_topology,
        solve_ple_tier as _rp_solve_ple_tier,
        vram_budget_fit as _rp_vram_budget_fit,
    )

_Q4_PROJ: Dict[str, Any] = _build_gpu_projection()["QWEN4"]


class Qwen4PlanError(_BaseError):
    """Raised when Qwen4-35B-A3B cannot fit within available GPU VRAM / Host RAM."""


# ---- Exact Qwen4-35B-A3B memory constants (from models_catalog.json) -----------------------------------------------
MIB = 1 << 20
GIB = 1 << 30

# Fixed context-independent O(1) GPU states
GDN_S_FP32_BYTES = 30 * 32 * 128 * 128 * 4         # 62,914,560 B = 60.000 MiB
GDN_CONV_BF16_BYTES = 30 * 8192 * 3 * 2            #  1,474,560 B =  1.406 MiB
PLE_CONV_BF16_BYTES = 1 * 8192 * 9 * 2             #    147,456 B =  0.141 MiB
FIXED_GDN_PLE_MIB = FIXED_STATE_BYTES / MIB        # 61.546875 MiB (~61.55 MiB)
ROTG4_SIDECAR_MIB = _Q4_PROJ["ROTG4_SIDECAR_MIB"]  # Sink16 + Local512 exact BF16 ring across 10 QSA layers

# Looped-Qwen4-35B-A3B (Open-Channel Pure-Recurrence Adapter v1.0, Core L12..27 = 12 GDN + 4 QSA)
LOOP_PASSES_MIN = 1
LOOP_PASSES_MAX = 8
LOOP_ROTG4_EXTRA_BYTES_PER_TOK = _Q4_PROJ["LOOP_ROTG4_EXTRA_BYTES_PER_TOK"]
LOOP_BF16_EXTRA_BYTES_PER_TOK = _Q4_PROJ["LOOP_BF16_EXTRA_BYTES_PER_TOK"]
LOOP_ADAPTER_MIB = _Q4_PROJ["LOOP_ADAPTER_MIB"]
LOOP_SCRATCH_MIB = _Q4_PROJ["LOOP_SCRATCH_MIB"]
LOOP_FIXED_STATE_PER_EXTRA_MIB = _Q4_PROJ["LOOP_FIXED_STATE_PER_EXTRA_MIB"]
LOOP_VERIFY_PER_EXTRA_MIB = _Q4_PROJ["LOOP_VERIFY_PER_EXTRA_MIB"]

# Runtime scratch / CUDA graph / allocator overhead
RUNTIME_OVERHEAD_MIB = _Q4_PROJ["RUNTIME_OVERHEAD_MIB"]
TIGHT_16GB_OVERHEAD_MIB = _Q4_PROJ["TIGHT_16GB_OVERHEAD_MIB"]
TIGHT_12GB_OVERHEAD_MIB = _Q4_PROJ["TIGHT_12GB_OVERHEAD_MIB"]
VRAM_MARGIN_MIB = _Q4_PROJ["VRAM_MARGIN_MIB"]
TIGHT_16GB_MARGIN_MIB = _Q4_PROJ["TIGHT_16GB_MARGIN_MIB"]
TIGHT_12GB_MARGIN_MIB = _Q4_PROJ["TIGHT_12GB_MARGIN_MIB"]
LINUX_16GB_EXTRA_MARGIN_MIB = _Q4_PROJ["LINUX_16GB_EXTRA_MARGIN_MIB"]

# Optional resident add-on footprints (GiB, measured on RTX 5090 v12c)
DFLASH2_VRAM_GIB: Dict[str, float] = dict(_Q4_PROJ["DFLASH2_VRAM_GIB"])
NATIVE_MTP_VRAM_GIB = _Q4_PROJ["NATIVE_MTP_VRAM_GIB"]
VISION_Q8_DISK_GIB = _Q4_PROJ["VISION_Q8_DISK_GIB"]
VISION_Q8_VRAM_GIB = _Q4_PROJ["VISION_Q8_VRAM_GIB"]
VISION_MXFP8_VRAM_GIB = _Q4_PROJ["VISION_MXFP8_VRAM_GIB"]
VISION_BF16_VRAM_GIB = _Q4_PROJ["VISION_BF16_VRAM_GIB"]
VISION_VRAM_GIB: Dict[str, float] = dict(_Q4_PROJ["VISION_VRAM_GIB"])

# Layer-1 PLE N-gram table sizes (160,003,584 rows x 128 dim)
PLE_TOTAL_ROWS = _Q4_PROJ["PLE_TOTAL_ROWS"]
PLE_DIM = _Q4_PROJ["PLE_DIM"]
PLE_FP8_BYTES = PLE_TOTAL_ROWS * PLE_DIM           # 20,480,458,752 B = 19.0739 GiB
PLE_Q4_BYTES = PLE_TOTAL_ROWS * (PLE_DIM // 2 + 2) # 10,560,236,544 B =  9.8350 GiB (~9.84 GiB)
PLE_FP8_GIB = _Q4_PROJ["PLE_FP8_GIB"]
PLE_Q4_GIB = _Q4_PROJ["PLE_Q4_GIB"]
PLE_MMAP_RESIDENT_GIB = _Q4_PROJ["PLE_MMAP_RESIDENT_GIB"]

# Host RAM headroom thresholds for safe pinning without starving the OS
PLE_FP8_MIN_AVAIL_GIB = _Q4_PROJ["PLE_FP8_MIN_AVAIL_GIB"]
PLE_Q4_MIN_AVAIL_GIB = _Q4_PROJ["PLE_Q4_MIN_AVAIL_GIB"]

# Context sizing ladder (preferred named tiers + minimum floor)
CONTEXT_TIERS: Tuple[int, ...] = _Q4_PROJ["CONTEXT_TIERS"]
MIN_CONTEXT = _Q4_PROJ["MIN_CONTEXT"]
CONTEXT_STEP = _Q4_PROJ["CONTEXT_STEP"]


# ---- Weight Profiles (P1..P4) ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Qwen4WeightProfile:
    """One YASAKANI quantization profile for Qwen4-35B-A3B (PLE N-gram excluded: 0 GiB VRAM)."""

    code: str                   # "P1" | "P2" | "P3" | "P4"
    slug: str                   # machine-readable identifier
    label: str                  # human-readable label
    moe_scheme: str
    dense_scheme: str
    embed_head_scheme: str
    weights_gib: float          # measured disk weight container size (GiB)
    active_read_gib: float      # T=1 decode active weight read (GiB/tok)
    target_vram_gb: int         # nominal card class (32 / 24 / 16 / 12)
    est_5090_tok_s: int         # estimated raw T=1 decode on RTX 5090 (no drafter)
    base_vram_gib: float = 0.0  # measured base GPU VRAM (weights + fixed states/scratch, GiB)
    vram_1m_df_gib: Optional[float] = None  # measured 1M ctx + DFlash2 Q8 VRAM (GiB)
    default_weights_file: str = ""  # official v2 weights container filename on HF (*-v2.yskn)
    legacy_weights_file: str = ""   # preserved v1 weights container filename on HF (*.yskn)

    @property
    def weights_mib(self) -> float:
        return self.weights_gib * 1024.0

    @property
    def weights_bytes(self) -> int:
        return int(round(self.weights_gib * GIB))


PROFILE_ORDER: Tuple[str, ...] = tuple(_Q4_PROJ["PROFILE_ORDER"])
PROFILES: Dict[str, Qwen4WeightProfile] = {
    code: Qwen4WeightProfile(
        code=str(p["code"]),
        slug=str(p["slug"]),
        label=str(p["label"]),
        moe_scheme=str(p["moe_scheme"]),
        dense_scheme=str(p["dense_scheme"]),
        embed_head_scheme=str(p["embed_head_scheme"]),
        weights_gib=float(p["weights_gib"]),
        active_read_gib=float(p["active_read_gib"]),
        target_vram_gb=int(p["target_vram_gb"]),
        est_5090_tok_s=int(p["est_5090_tok_s"]),
        base_vram_gib=float(p["base_vram_gib"]),
        vram_1m_df_gib=float(p["vram_1m_df_gib"]) if p.get("vram_1m_df_gib") is not None else None,
        default_weights_file=str(p["default_weights_file"]),
        legacy_weights_file=str(p["legacy_weights_file"]),
    )
    for code, p in _Q4_PROJ["PROFILES"].items()
}
PROFILE_BY_SLUG: Dict[str, str] = dict(_Q4_PROJ["PROFILE_BY_SLUG"])


def resolve_profile_code(name: str) -> str:
    """Normalize ``P1..P4`` or production slug ``p1_max32 / p2_lnord4 / p3_lnord3 / p4_lnord2``."""
    key = str(name or "").strip().lower()
    if key in PROFILE_BY_SLUG:
        return PROFILE_BY_SLUG[key]
    up = key.upper()
    if up in PROFILES:
        return up
    raise ValueError(f"unknown Qwen4 profile {name!r}; expected one of {PROFILE_ORDER} or {tuple(p.slug for p in PROFILES.values())}")


# ---- System Host RAM Detection (dependency-free; delegated to resource_plan) ----------------------------------------
def detect_host_ram() -> Optional[HostRamInfo]:
    """Detect total and available Host RAM without external packages (Windows + Linux/POSIX)."""
    return _rp_detect_host_ram_os()


# ---- KV / State / PLE Calculation Helpers ---------------------------------------------------------------------------
def normalize_loop_passes(loop_passes: int = 1) -> int:
    """Normalize and clamp ``loop_passes`` into ``1..8`` (1 = standard non-looped 40L)."""
    return _rp_normalize_loop_passes(loop_passes)


def loop_fixed_vram_mib(loop_passes: int = 1) -> float:
    """Fixed (context-independent) GPU VRAM overhead in MiB for Looped-Qwen4 ``loop_passes > 1``.

    Returns ``0.0`` when ``loop_passes <= 1``.
    """
    return _rp_loop_fixed_vram_mib(loop_passes)


def loop_extra_vram_mib(
    max_ctx: int,
    *,
    kv_mode: int | str = KV_ROTG4,
    loop_passes: int = 1,
) -> float:
    """Total additional GPU VRAM in MiB required by ``loop_passes > 1`` at ``max_ctx`` tokens.

    Includes fixed adapter/scratch/GDN/verify buffers plus extra QSA KV cache across
    ``E = loop_passes - 1`` extra passes.  Returns ``0.0`` when ``loop_passes <= 1``.
    """
    n = normalize_loop_passes(loop_passes)
    if n <= 1:
        return 0.0
    if isinstance(max_ctx, bool) or int(max_ctx) <= 0:
        raise ValueError(f"max_ctx must be a positive integer, got {max_ctx!r}")
    extra_per_tok = kv_bytes_per_token(kv_mode, loop_passes=n) - kv_bytes_per_token(kv_mode, loop_passes=1)
    return loop_fixed_vram_mib(n) + (int(max_ctx) * extra_per_tok) / MIB


def kv_bytes_per_token(kv_mode: int | str = KV_ROTG4, *, loop_passes: int = 1) -> int:
    """Per-token KV + Indexer cache footprint: 5,760 B/tok (RotG4+FP8) or 21,120 B/tok (BF16) at T=1.

    When ``loop_passes > 1``, adds ``(loop_passes - 1) * 2,308 B/tok`` for RotG4
    (``5,760 -> 8,068 -> 10,376 B/tok``) or ``(loop_passes - 1) * 8,324 B/tok`` for BF16.
    """
    return _rp_kv_bytes_per_token(kv_mode, loop_passes=loop_passes)


def cache_vram_mib(max_ctx: int, *, kv_mode: int | str = KV_ROTG4, loop_passes: int = 1) -> float:
    """Total cache + O(1) recurrent state VRAM in MiB for ``max_ctx`` tokens.

    Includes:
      * 30L GDN FP32 S + conv1d + Layer-1 PLE conv1d = ``61.55 MiB``
      * RotG4 Sink16 + Local512 BF16 sidecar = ``11.80 MiB`` (when RotG4)
      * Variable KV + Indexer = ``max_ctx * kv_bytes_per_token(kv_mode, loop_passes=loop_passes)``
    """
    if isinstance(max_ctx, bool) or int(max_ctx) <= 0:
        raise ValueError(f"max_ctx must be a positive integer, got {max_ctx!r}")
    per_tok = kv_bytes_per_token(kv_mode, loop_passes=loop_passes)
    sidecar = ROTG4_SIDECAR_MIB if kv_mode in (KV_ROTG4, "rotg4") else 0.0
    return FIXED_GDN_PLE_MIB + sidecar + (int(max_ctx) * per_tok) / MIB


def cache_vram_gib(max_ctx: int, *, kv_mode: int | str = KV_ROTG4, loop_passes: int = 1) -> float:
    return cache_vram_mib(max_ctx, kv_mode=kv_mode, loop_passes=loop_passes) / 1024.0


def addon_vram_mib(
    *,
    drafter: str = "off",
    vision: bool | str = False,
    ple_mode: int | str = "auto",
    ple_file_suffix: str = ".ple8",
) -> float:
    """Optional resident GPU VRAM for DFlash2 / Native MTP drafter, Vision Tower, and GPU-resident PLE (``ple_mode='vram'``)."""
    return _rp_addon_vram_mib(
        drafter=drafter,
        vision=vision,
        ple_mode=ple_mode,
        ple_file_suffix=ple_file_suffix,
    )


def _runtime_and_margin_mib(
    total_vram_mib: Optional[int],
    *,
    os_name: Optional[str] = None,
) -> Tuple[int, int, bool]:
    """Return ``(runtime_overhead_mib, safety_margin_mib, is_tight_12gb)``."""
    return _rp_runtime_and_margin_mib(total_vram_mib, os_name=os_name)


def estimate_total_vram_mib(
    weights_mib: float,
    max_ctx: int,
    *,
    kv_mode: int | str = KV_ROTG4,
    drafter: str = "off",
    vision: bool | str = False,
    total_vram_mib: Optional[int] = None,
    os_name: Optional[str] = None,
    loop_passes: int = 1,
    ple_mode: int | str = "auto",
    ple_file_suffix: str = ".ple8",
) -> Tuple[float, float]:
    """Return ``(allocated_vram_mib, required_free_vram_mib_with_margin)``."""
    overhead, margin, _ = _runtime_and_margin_mib(total_vram_mib, os_name=os_name)
    alloc = (
        float(weights_mib)
        + cache_vram_mib(max_ctx, kv_mode=kv_mode, loop_passes=loop_passes)
        + addon_vram_mib(
            drafter=drafter,
            vision=vision,
            ple_mode=ple_mode,
            ple_file_suffix=ple_file_suffix,
        )
        + overhead
        + loop_fixed_vram_mib(loop_passes)
    )
    return alloc, alloc + margin


def max_context_for_vram(
    free_vram_mib: float,
    weights_mib: float,
    *,
    kv_mode: int | str = KV_ROTG4,
    drafter: str = "off",
    vision: bool | str = False,
    total_vram_mib: Optional[int] = None,
    os_name: Optional[str] = None,
    max_ctx_cap: int = MAX_NATIVE_CTX,
    snap_to_tiers: bool = True,
    loop_passes: int = 1,
    ple_mode: int | str = "auto",
    ple_file_suffix: str = ".ple8",
) -> int:
    """Compute the largest context length (up to ``max_ctx_cap``) that fits ``free_vram_mib``.

    Returns 0 when not even ``MIN_CONTEXT`` (8,192) tokens fit.  Delegates to
    :func:`yasakani.resource_plan.vram_budget_fit`.
    """
    if isinstance(max_ctx_cap, bool) or int(max_ctx_cap) <= 0:
        raise ValueError(f"max_ctx_cap must be a positive integer, got {max_ctx_cap!r}")
    topo = _rp_single_topology(free_vram_mib, total_vram_mib, os_name=os_name)
    prof = _rp_qwen4_memory_profile(
        weights_mib,
        kv_mode=kv_mode,
        drafter=drafter,
        vision=vision,
        total_vram_mib=total_vram_mib,
        os_name=os_name,
        max_ctx_cap=int(max_ctx_cap),
        snap_to_tiers=snap_to_tiers,
        loop_passes=loop_passes,
        ple_mode=ple_mode,
        ple_file_suffix=ple_file_suffix,
    )
    ctx, _ = _rp_vram_budget_fit(topo, prof, loop_count=normalize_loop_passes(loop_passes), cap_ctx=int(max_ctx_cap))
    return ctx


# ---- PLE N-gram Host RAM Mode Planner -------------------------------------------------------------------------------
@dataclass(frozen=True)
class PleHostPlan:
    """Chosen Host RAM / NVMe storage tier for the 20.5B Layer-1 PLE N-gram table."""

    mode_code: int              # PLE_FP8_PINNED (1) | PLE_Q4_PINNED (2) | PLE_MMAP (3)
    mode_name: str              # "fp8_pinned" | "q4_pinned" | "mmap"
    ple_host_gib: float         # Pinned/resident Host RAM footprint (GiB)
    pinned: bool
    file_suffix: str            # ".ple8" | ".ple4"
    notes: Tuple[str, ...] = ()


def plan_ple_mode(
    total_ram_mib: Optional[int],
    avail_ram_mib: Optional[int],
    *,
    requested_mode: str | int = "auto",
    available_ple_files: Optional[Sequence[str]] = None,
) -> PleHostPlan:
    """Select optimal PLE N-gram Host RAM mode (FP8 Pinned 19.07 GiB vs Q4 Pinned 9.83 GiB vs NVMe mmap).

    Delegates to :func:`yasakani.resource_plan.solve_ple_tier` (unified ``DEFAULT_RAM_AVAIL_RATIO = 0.78``)."""
    tier = _rp_solve_ple_tier(
        None,
        requested_mode=requested_mode,
        available_ple_files=available_ple_files,
        total_ram_mib=total_ram_mib,
        avail_ram_mib=avail_ram_mib,
    )
    return PleHostPlan(
        mode_code=tier.mode_code,
        mode_name=tier.mode_name,
        ple_host_gib=tier.host_ram_gib,
        pinned=tier.pinned,
        file_suffix=tier.file_suffix,
        notes=tier.notes,
    )


# ---- Unified VRAM + Host RAM Planner --------------------------------------------------------------------------------
@dataclass
class Qwen4AutoPlan:
    """Complete deployment plan combining GPU VRAM profile/context and Host RAM PLE tier."""

    profile: Qwen4WeightProfile
    max_ctx: int
    kv_mode: int
    kv_mode_name: str
    kv_bytes_per_tok: int
    ple: PleHostPlan
    drafter: str
    vision: bool
    weights_gib: float
    cache_gib: float
    fixed_state_mib: float
    addon_gib: float
    runtime_overhead_gib: float
    estimated_vram_gib: float
    vram_free_gib: Optional[float]
    vram_total_gib: Optional[float]
    ram_free_gib: Optional[float]
    ram_total_gib: Optional[float]
    tight_12gb: bool = False
    notes: List[str] = field(default_factory=list)
    gpu_name: Optional[str] = None
    gpu_backend: Optional[str] = None
    gpu_arch: Optional[str] = None
    loop_passes: int = 1
    loop_extra_vram_mib: int = 0

    @property
    def ple_mode(self) -> int:
        return self.ple.mode_code

    @property
    def ple_mode_name(self) -> str:
        return self.ple.mode_name

    @property
    def draft_mode_code(self) -> int:
        d = (self.drafter or "off").strip().lower()
        if d == "mtp":
            return DRAFT_MTP
        if d.startswith("dflash2") or d in ("bf16", "q8", "mxfp8", "k8"):
            return DRAFT_DFLASH2
        return DRAFT_NONE

    def to_env(self) -> Dict[str, str]:
        """Environment variables mirroring YASAKANI ``ContextPlan.env`` conventions."""
        env = {
            "YSKN_Q4_PROFILE": self.profile.code,
            "YSKN_Q4_KV_MODE": self.kv_mode_name,
            "YSKN_Q4_PLE_MODE": self.ple.mode_name,
            "YSKN_Q4_MAX_CTX": str(self.max_ctx),
            "YSKN_Q4_USE_GRAPH": "1",
        }
        if self.tight_12gb:
            env["YSKN_Q4_TIGHT_12GB"] = "1"
        if self.loop_passes > 1:
            env["YSKN_LOOP_PASSES"] = str(self.loop_passes)
        return env

    def to_engine_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments accepted directly by ``qwen4_native.Qwen4Engine``."""
        return {
            "max_ctx": self.max_ctx,
            "kv_mode": self.kv_mode,
            "ple_mode": self.ple.mode_code,
            "draft_mode": self.draft_mode_code,
            "use_graph": True,
        }

    def summary(self) -> str:
        ctx_k = f"{self.max_ctx // 1024}K" if self.max_ctx < 1_048_576 else "1M"
        vram_part = (
            f"{self.estimated_vram_gib:.2f}/{self.vram_free_gib:.1f} GiB free"
            if self.vram_free_gib is not None
            else f"{self.estimated_vram_gib:.2f} GiB est"
        )
        ram_part = (
            f"{self.ple.mode_name} ({self.ple.ple_host_gib:.2f} GiB / {self.ram_free_gib:.1f} GiB RAM free)"
            if self.ram_free_gib is not None
            else f"{self.ple.mode_name} ({self.ple.ple_host_gib:.2f} GiB)"
        )
        loop_part = f" | loop=T{self.loop_passes} (+{self.loop_extra_vram_mib} MiB)" if self.loop_passes > 1 else ""
        return (
            f"Qwen4-35B-A3B plan: {self.profile.code} ({self.weights_gib:.2f} GiB) | "
            f"ctx={ctx_k} ({self.max_ctx:,} tok, {self.kv_mode_name} {self.kv_bytes_per_tok} B/tok, "
            f"cache={self.cache_gib:.3f} GiB) | VRAM={vram_part} | PLE={ram_part}{loop_part}"
        )


def infer_profile_from_weights_bytes(weights_bytes: int) -> Qwen4WeightProfile:
    """Identify the closest Qwen4 profile ``P1..P4`` from an actual ``.yskn`` / ``.yq4`` file size."""
    gib = float(weights_bytes) / GIB
    return min(PROFILES.values(), key=lambda p: abs(p.weights_gib - gib))


def is_v2_qwen4_weights_name(name: str) -> bool:
    """True when ``name`` uses the v2 Qwen4 weights container naming (``*-v2.yskn`` / ``*-v2.yq4``)."""
    low = os.path.basename(str(name or "")).lower()
    return low.endswith(("-v2.yskn", "_v2.yskn", "-v2.yq4", "_v2.yq4"))


def _qwen4_weights_sort_key(path: Path) -> Tuple[int, int, str]:
    return (
        0 if is_v2_qwen4_weights_name(path.name) else 1,
        0 if path.suffix.lower() == ".yskn" else 1,
        path.name.lower(),
    )


def find_qwen4_weights_in_folder(folder: str | os.PathLike[str]) -> Optional[Path]:
    """Locate the main Qwen4 weights container (preferring ``*-v2.yskn`` when v1 & v2 coexist in ``folder``)."""
    root = Path(folder)
    if not root.is_dir():
        return None
    cands = sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".yskn", ".yq4")),
        key=_qwen4_weights_sort_key,
    )
    for p in cands:
        if read_file_magic(p, 4) in QWEN4_CONTAINER_MAGICS:
            return p
    for p in cands:
        if p.suffix.lower() == ".yq4" and is_qwen4_weights_file(p, allow_yq4_ext=True):
            return p
    return None


def _choose_profile_and_ctx(
    free_vram_mib: float,
    total_vram_mib: Optional[int],
    *,
    kv_mode: int,
    drafter: str,
    vision: bool,
    os_name: Optional[str],
    prefer: str,
    requested_profile: Optional[str],
    weights_bytes: Optional[int],
    requested_ctx: Optional[int],
    min_ctx: int,
    loop_passes: int = 1,
    ple_mode: int | str = "auto",
    ple_file_suffix: str = ".ple8",
) -> Tuple[Qwen4WeightProfile, int, float, List[str]]:
    notes: List[str] = []
    loop_n = normalize_loop_passes(loop_passes)

    if weights_bytes is not None:
        prof = infer_profile_from_weights_bytes(weights_bytes)
        w_mib = float(weights_bytes) / MIB
        if requested_ctx is not None:
            alloc, req_free = estimate_total_vram_mib(
                w_mib, requested_ctx, kv_mode=kv_mode, drafter=drafter, vision=vision,
                total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
                ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
            )
            if req_free > free_vram_mib:
                notes.append(
                    f"warning: requested --max-ctx {requested_ctx} with {prof.code} needs ~{req_free / 1024:.2f} GiB "
                    f"(free {free_vram_mib / 1024:.2f} GiB); trying anyway."
                )
            return prof, int(requested_ctx), w_mib, notes
        ctx = max_context_for_vram(
            free_vram_mib, w_mib, kv_mode=kv_mode, drafter=drafter, vision=vision,
            total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
            ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
        )
        if ctx < min_ctx:
            _, need = estimate_total_vram_mib(
                w_mib, min_ctx, kv_mode=kv_mode, drafter=drafter, vision=vision,
                total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
                ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
            )
            raise Qwen4PlanError(
                f"Qwen4 weights ({w_mib / 1024:.2f} GiB, {prof.code}) do not fit in {free_vram_mib / 1024:.2f} GiB "
                f"free VRAM (needs ~{need / 1024:.2f} GiB for {min_ctx} context tokens)."
            )
        return prof, ctx, w_mib, notes

    if requested_profile is not None:
        key = resolve_profile_code(requested_profile)
        prof = PROFILES[key]
        w_mib = prof.weights_mib
        if requested_ctx is not None:
            _, req_free = estimate_total_vram_mib(
                w_mib, requested_ctx, kv_mode=kv_mode, drafter=drafter, vision=vision,
                total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
                ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
            )
            if req_free > free_vram_mib:
                notes.append(
                    f"warning: {prof.code} + --max-ctx {requested_ctx} needs ~{req_free / 1024:.2f} GiB "
                    f"(free {free_vram_mib / 1024:.2f} GiB); trying anyway."
                )
            return prof, int(requested_ctx), w_mib, notes
        ctx = max_context_for_vram(
            free_vram_mib, w_mib, kv_mode=kv_mode, drafter=drafter, vision=vision,
            total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
            ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
        )
        if ctx < min_ctx:
            _, need = estimate_total_vram_mib(
                w_mib, min_ctx, kv_mode=kv_mode, drafter=drafter, vision=vision,
                total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
                ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
            )
            raise Qwen4PlanError(
                f"profile {prof.code} ({prof.weights_gib:.2f} GiB) does not fit in {free_vram_mib / 1024:.2f} GiB "
                f"free VRAM (needs ~{need / 1024:.2f} GiB for {min_ctx} context tokens)."
            )
        return prof, ctx, w_mib, notes

    # Automatic profile selection across P1 -> P2 -> P3 -> P4
    candidates: List[Tuple[Qwen4WeightProfile, int]] = []
    for code in PROFILE_ORDER:
        prof = PROFILES[code]
        ctx = max_context_for_vram(
            free_vram_mib, prof.weights_mib, kv_mode=kv_mode, drafter=drafter, vision=vision,
            total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
            ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
        )
        if requested_ctx is not None:
            if ctx >= requested_ctx:
                candidates.append((prof, int(requested_ctx)))
        elif ctx >= min_ctx:
            candidates.append((prof, ctx))

    if not candidates:
        p4 = PROFILES["P4"]
        need_ctx = requested_ctx or min_ctx
        _, need = estimate_total_vram_mib(
            p4.weights_mib, need_ctx, kv_mode=kv_mode, drafter=drafter, vision=vision,
            total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
            ple_mode=ple_mode, ple_file_suffix=ple_file_suffix,
        )
        raise Qwen4PlanError(
            f"Qwen4-35B-A3B does not fit in {free_vram_mib / 1024:.2f} GiB free VRAM "
            f"(even P4 {p4.weights_gib:.2f} GiB needs ~{need / 1024:.2f} GiB for {need_ctx} tokens). "
            f"Close GPU applications or use a >= 12 GB GPU."
        )

    if requested_ctx is not None:
        # Highest-quality profile that satisfies the requested context
        prof, ctx = candidates[0]
        return prof, ctx, prof.weights_mib, notes

    pref = (prefer or "balanced").strip().lower()
    if pref == "quality":
        # Pick highest quality profile that achieves at least 128K if possible, else highest quality that fits
        good = [(p, c) for p, c in candidates if c >= 131_072]
        prof, ctx = good[0] if good else candidates[0]
        return prof, ctx, prof.weights_mib, notes

    if pref == "context":
        # Maximize context length first, then highest quality tie-breaker
        best_ctx = max(c for _, c in candidates)
        prof, ctx = next((p, c) for p, c in candidates if c == best_ctx)
        return prof, ctx, prof.weights_mib, notes

    # Default "balanced" strategy (matches 4 production v2 LNORD profiles across NVIDIA & AMD GPUs):
    # - 32 GB GPU (RTX 5090 / V100 32GB / R9700): P1 (v2_max32,   17.92 GiB) + 1M ctx (+ DFlash2 + Vision Q8)
    # - 24 GB GPU (RTX 4090 / RX 7900 XTX):       P2 (v2_hq24,    16.59 GiB) + 512K-1M ctx
    # - 20 GB GPU (RX 7900 XT):                   P2 (v2_hq24,    16.59 GiB) + 128K-256K ctx
    # - 16 GB GPU (V100 16GB / RX 9070 XT / 5080):P3 (v2_q16,     14.59 GiB) + 16K-64K ctx (8K+ minimum)
    # - 12 GB GPU (RTX 4070 / 3060 / 5070):       P4 (v2_light12, 10.84 GiB) + 8K-32K ctx
    by_code = {p.code: (p, c) for p, c in candidates}
    p1_min_ctx = 1_048_576 if loop_n <= 3 else 524_288
    p2_min_ctx = 262_144 if loop_n <= 1 else 131_072
    if "P1" in by_code and by_code["P1"][1] >= p1_min_ctx:
        prof, ctx = by_code["P1"]
    elif "P2" in by_code and by_code["P2"][1] >= p2_min_ctx:
        prof, ctx = by_code["P2"]
    elif "P3" in by_code and by_code["P3"][1] >= MIN_CONTEXT:
        prof, ctx = by_code["P3"]
    elif "P4" in by_code and by_code["P4"][1] >= MIN_CONTEXT:
        prof, ctx = by_code["P4"]
    else:
        # Fallback: best available context with highest quality tie-break
        best_ctx = max(c for _, c in candidates)
        prof, ctx = next((p, c) for p, c in candidates if c == best_ctx)
    return prof, ctx, prof.weights_mib, notes


def plan_qwen4(
    *,
    vram_total_mib: Optional[int] = None,
    vram_free_mib: Optional[int] = None,
    ram_total_mib: Optional[int] = None,
    ram_avail_mib: Optional[int] = None,
    profile: Optional[str] = None,
    weights_bytes: Optional[int] = None,
    max_ctx: Optional[int] = None,
    kv_mode: int | str = KV_ROTG4,
    ple_mode: int | str = "auto",
    drafter: str = "off",
    vision: bool | str = False,
    vision_auto_unload: bool = False,
    prefer: str = "balanced",
    min_ctx: int = MIN_CONTEXT,
    os_name: Optional[str] = None,
    available_ple_files: Optional[Sequence[str]] = None,
    device: int = 0,
    environ: Optional[Mapping[str, str]] = None,
    gpu: Optional[Any] = None,
    loop_passes: int = 1,
) -> Qwen4AutoPlan:
    """Build a complete GPU VRAM + Host RAM deployment plan for Qwen4-35B-A3B.

    Parameters
    ----------
    vram_total_mib, vram_free_mib:
        GPU memory in MiB (if ``vram_free_mib`` is omitted but ``vram_total_mib``
        is given, assumes ~94% free on dedicated GPUs; if both are None, attempts
        ``yasakani.gpu.detect`` when available, else uses conservative defaults).
    ram_total_mib, ram_avail_mib:
        Host RAM in MiB (auto-detected via OS APIs when omitted).
    profile:
        Optional explicit profile ``"P1" | "P2" | "P3" | "P4"``.
    weights_bytes:
        Optional actual ``.yq4`` file size in bytes (overrides nominal profile size).
    max_ctx:
        Optional explicit context length override (``--max-ctx``).
    kv_mode:
        ``"rotg4"`` (default, ``5,760 B/tok`` at T=1) or ``"bf16"`` (``21,120 B/tok`` at T=1).
    ple_mode:
        ``"auto"`` (default), ``"fp8_pinned"``, ``"q4_pinned"``, or ``"mmap"``.
    drafter:
        ``"off"`` | ``"dflash2"`` (BF16 +0.74 GiB) | ``"dflash2_q8"`` (+0.43 GiB)
        | ``"dflash2_mxfp8"`` (+0.39 GiB) | ``"dflash2_k8"`` (+0.20 GiB) | ``"mtp"`` (+0.54 GiB).
    vision:
        Vision Tower sidecar format (``"q8"`` +0.59 GiB, ``"mxfp8"`` +0.44 GiB,
        ``"bf16"`` +0.83 GiB, or ``False`` / ``"off"``).
    vision_auto_unload:
        When True, the Vision Tower loads on demand for image requests and
        unloads immediately afterwards (0 GiB resident VRAM reserved against
        steady-state context budgeting, while ``plan.vision`` remains True).
    prefer:
        ``"balanced"`` (default) | ``"quality"`` | ``"context"``.
    loop_passes:
        Looped-Qwen4 Core passes ``1..8`` (1 = disabled, 2 = 56L, 3 = 72L).
        Values ``<= 1`` leave all calculations 100% identical to standard Qwen4.
    """
    if max_ctx is not None:
        if isinstance(max_ctx, bool) or int(max_ctx) <= 0:
            raise ValueError(f"max_ctx must be a positive integer, got {max_ctx!r}")
        max_ctx = int(max_ctx)
    if isinstance(min_ctx, bool) or int(min_ctx) <= 0:
        raise ValueError(f"min_ctx must be a positive integer, got {min_ctx!r}")
    min_ctx = int(min_ctx)
    loop_n = normalize_loop_passes(loop_passes)

    kv_code = KV_ROTG4 if kv_mode in (KV_ROTG4, "rotg4") else (KV_BF16 if kv_mode in (KV_BF16, "bf16") else int(kv_mode))
    kv_name = "rotg4" if kv_code == KV_ROTG4 else "bf16"

    # Auto-detect GPU (NVIDIA CUDA / V100 or AMD ROCm) if not provided
    det_gpu = gpu
    if det_gpu is None and vram_total_mib is None and vram_free_mib is None:
        try:
            try:
                from . import gpu as _ygpu
            except ImportError:
                from yasakani import gpu as _ygpu  # type: ignore[import-not-found]

            det_gpu = _ygpu.detect(int(device), environ=environ).worst()
        except Exception:
            det_gpu = None
    if det_gpu is not None:
        if vram_total_mib is None:
            vram_total_mib = getattr(det_gpu, "total_mib", None)
        if vram_free_mib is None:
            vram_free_mib = getattr(det_gpu, "free_mib", None)
    if vram_free_mib is None and vram_total_mib is not None:
        vram_free_mib = int(round(vram_total_mib * 0.94))

    gpu_name = getattr(det_gpu, "name", None) if det_gpu is not None else None
    gpu_backend = getattr(det_gpu, "backend", None) if det_gpu is not None else None
    gpu_arch: Optional[str] = None
    if det_gpu is not None:
        if getattr(det_gpu, "vulkan_driver", None):
            gpu_arch = str(det_gpu.vulkan_driver)
        elif getattr(det_gpu, "rocm_arch", None):
            gpu_arch = str(det_gpu.rocm_arch)
        elif getattr(det_gpu, "compute_cap", None):
            cc = det_gpu.compute_cap
            gpu_arch = f"sm_{cc[0]}{cc[1]}"

    # Auto-detect Host RAM if not provided
    if ram_total_mib is None and ram_avail_mib is None:
        ram = detect_host_ram()
        if ram is not None:
            ram_total_mib = ram.total_mib
            ram_avail_mib = ram.available_mib
    elif ram_avail_mib is None and ram_total_mib is not None:
        ram_avail_mib = int(round(ram_total_mib * DEFAULT_RAM_AVAIL_RATIO))

    # On Vulkan UMA devices without VK_EXT_memory_budget, cap estimated free heap to available Host RAM.
    if gpu_backend == "vulkan" and vram_free_mib is not None and ram_avail_mib is not None:
        vram_free_mib = min(int(vram_free_mib), int(ram_avail_mib))

    ple_plan = plan_ple_mode(
        ram_total_mib,
        ram_avail_mib,
        requested_mode=ple_mode,
        available_ple_files=available_ple_files,
    )

    vision_on = (
        vision
        if isinstance(vision, bool)
        else str(vision or "off").strip().lower() not in ("off", "none", "false", "0", "")
    )
    resident_vision: bool | str = "off" if (vision_on and vision_auto_unload) else vision

    notes: List[str] = list(ple_plan.notes)
    if vram_free_mib is None:
        # Unknown GPU: pick conservative P1/requested profile with 32K default
        prof = PROFILES[resolve_profile_code(profile or "P1")] if weights_bytes is None else infer_profile_from_weights_bytes(weights_bytes)
        w_mib = float(weights_bytes) / MIB if weights_bytes is not None else prof.weights_mib
        chosen_ctx = int(max_ctx) if max_ctx is not None else 32_768
        notes.append("note: GPU VRAM could not be queried; using conservative default context.")
        overhead_mib, _, tight = _runtime_and_margin_mib(vram_total_mib, os_name=os_name)
    else:
        prof, chosen_ctx, w_mib, vram_notes = _choose_profile_and_ctx(
            float(vram_free_mib),
            vram_total_mib,
            kv_mode=kv_code,
            drafter=drafter,
            vision=resident_vision,
            os_name=os_name,
            prefer=prefer,
            requested_profile=profile,
            weights_bytes=weights_bytes,
            requested_ctx=max_ctx,
            min_ctx=min_ctx,
            loop_passes=loop_n,
            ple_mode=ple_plan.mode_name,
            ple_file_suffix=ple_plan.file_suffix,
        )
        notes.extend(vram_notes)
        overhead_mib, _, tight = _runtime_and_margin_mib(vram_total_mib, os_name=os_name)

    c_mib = cache_vram_mib(chosen_ctx, kv_mode=kv_code, loop_passes=loop_n)
    a_mib = addon_vram_mib(
        drafter=drafter,
        vision=resident_vision,
        ple_mode=ple_plan.mode_name,
        ple_file_suffix=ple_plan.file_suffix,
    )
    loop_fix_mib = loop_fixed_vram_mib(loop_n)
    alloc_mib = w_mib + c_mib + a_mib + overhead_mib + loop_fix_mib
    fixed_state_total_mib = FIXED_GDN_PLE_MIB + (loop_n - 1) * LOOP_FIXED_STATE_PER_EXTRA_MIB
    extra_vram_mib = int(round(loop_extra_vram_mib(chosen_ctx, kv_mode=kv_code, loop_passes=loop_n))) if loop_n > 1 else 0

    return Qwen4AutoPlan(
        profile=prof,
        max_ctx=chosen_ctx,
        kv_mode=kv_code,
        kv_mode_name=kv_name,
        kv_bytes_per_tok=kv_bytes_per_token(kv_code, loop_passes=loop_n),
        ple=ple_plan,
        drafter=drafter,
        vision=vision_on,
        weights_gib=round(w_mib / 1024.0, 2),
        cache_gib=round(c_mib / 1024.0, 3),
        fixed_state_mib=round(fixed_state_total_mib, 2),
        addon_gib=round(a_mib / 1024.0, 2),
        runtime_overhead_gib=round(overhead_mib / 1024.0, 2),
        estimated_vram_gib=round(alloc_mib / 1024.0, 2),
        vram_free_gib=round(vram_free_mib / 1024.0, 2) if vram_free_mib is not None else None,
        vram_total_gib=round(vram_total_mib / 1024.0, 2) if vram_total_mib is not None else None,
        ram_free_gib=round(ram_avail_mib / 1024.0, 2) if ram_avail_mib is not None else None,
        ram_total_gib=round(ram_total_mib / 1024.0, 2) if ram_total_mib is not None else None,
        tight_12gb=tight,
        notes=notes,
        gpu_name=gpu_name,
        gpu_backend=gpu_backend,
        gpu_arch=gpu_arch,
        loop_passes=loop_n,
        loop_extra_vram_mib=extra_vram_mib,
    )


def plan_qwen4_auto_draft(
    *,
    cli_draft: Optional[str] = None,
    draft_name: Optional[str] = None,
    vram_total_mib: Optional[int] = None,
    vram_free_mib: Optional[int] = None,
    ram_total_mib: Optional[int] = None,
    ram_avail_mib: Optional[int] = None,
    profile: Optional[str] = None,
    weights_bytes: Optional[int] = None,
    max_ctx: Optional[int] = None,
    kv_mode: int | str = KV_ROTG4,
    ple_mode: int | str = "auto",
    drafter: str = "off",
    vision: bool | str = False,
    vision_auto_unload: bool = False,
    prefer: str = "balanced",
    min_ctx: int = MIN_CONTEXT,
    os_name: Optional[str] = None,
    available_ple_files: Optional[Sequence[str]] = None,
    device: int = 0,
    environ: Optional[Mapping[str, str]] = None,
    gpu: Optional[Any] = None,
    loop_passes: int = 1,
) -> Qwen4AutoPlan:
    """Plan Qwen4 VRAM/RAM while protecting 12/16 GB GPUs against auto-DFlash2 shared-memory spill.

    - ``cli_draft == "off"`` or ``drafter == "off"``: plans directly with ``drafter="off"``.
    - ``cli_draft == "on"``: forces ``drafter`` without auto-disabling (raises ``Qwen4PlanError`` if unfit).
    - ``cli_draft in (None, "auto")``:
      * On 12/16 GB class GPUs (``total < 20,000 MiB``), reserves an extra ``AUTO_DRAFT_16GB_CUSHION_MIB``
        (512 MiB) for uncounted CUDA/HIP driver context + fatbin overhead whenever DFlash2 is active so
        auto context sizing steps down cleanly (e.g. ``128K -> 64K`` on RTX 5070 Ti 16 GB + v1 16 GB)
        instead of spilling into WDDM shared system memory.
      * When DFlash2 + safety cushion cannot fit ``min_ctx`` (or explicit ``max_ctx``), automatically
        falls back to ``drafter="off"`` and records an explanatory note in ``plan.notes``.
    """
    policy = str(cli_draft or "auto").strip().lower()
    if policy not in ("auto", "on", "off"):
        raise ValueError(f"unsupported cli_draft={cli_draft!r}; expected None, 'auto', 'on', or 'off'")
    d_norm = (drafter or "off").strip().lower()

    common_kw: Dict[str, Any] = dict(
        ram_total_mib=ram_total_mib,
        ram_avail_mib=ram_avail_mib,
        profile=profile,
        weights_bytes=weights_bytes,
        max_ctx=max_ctx,
        kv_mode=kv_mode,
        ple_mode=ple_mode,
        vision=vision,
        vision_auto_unload=vision_auto_unload,
        prefer=prefer,
        min_ctx=min_ctx,
        os_name=os_name,
        available_ple_files=available_ple_files,
        device=device,
        environ=environ,
        loop_passes=loop_passes,
    )

    if policy == "off" or d_norm in ("off", "none", ""):
        return plan_qwen4(
            vram_total_mib=vram_total_mib,
            vram_free_mib=vram_free_mib,
            drafter="off",
            gpu=gpu,
            **common_kw,
        )

    if policy == "on":
        return plan_qwen4(
            vram_total_mib=vram_total_mib,
            vram_free_mib=vram_free_mib,
            drafter=drafter,
            gpu=gpu,
            **common_kw,
        )

    det_gpu = gpu
    if det_gpu is None and vram_total_mib is None and vram_free_mib is None:
        try:
            try:
                from . import gpu as _ygpu
            except ImportError:
                from yasakani import gpu as _ygpu  # type: ignore[import-not-found]

            det_gpu = _ygpu.detect(int(device), environ=environ).worst()
        except Exception:
            det_gpu = None
    eff_total = vram_total_mib if vram_total_mib is not None else (getattr(det_gpu, "total_mib", None) if det_gpu is not None else None)
    eff_free = vram_free_mib if vram_free_mib is not None else (getattr(det_gpu, "free_mib", None) if det_gpu is not None else None)
    if eff_free is None and eff_total is not None:
        eff_free = int(round(eff_total * 0.94))

    df_label = draft_name or drafter
    vision_on = (
        vision
        if isinstance(vision, bool)
        else str(vision or "off").strip().lower() not in ("off", "none", "false", "0", "")
    )
    resident_vision: bool | str = "off" if (vision_on and vision_auto_unload) else vision

    if eff_total is not None and eff_total < AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB and eff_free is not None:
        cushioned_free = float(eff_free) - AUTO_DRAFT_16GB_CUSHION_MIB
        if cushioned_free > 0.0:
            try:
                plan = plan_qwen4(
                    vram_total_mib=eff_total,
                    vram_free_mib=cushioned_free,
                    drafter=drafter,
                    gpu=det_gpu,
                    **common_kw,
                )
                w_mib = float(weights_bytes) / MIB if weights_bytes is not None else plan.profile.weights_mib
                _, req_with_margin = estimate_total_vram_mib(
                    w_mib,
                    plan.max_ctx,
                    kv_mode=plan.kv_mode,
                    drafter=drafter,
                    vision=resident_vision,
                    total_vram_mib=eff_total,
                    os_name=os_name,
                    loop_passes=plan.loop_passes,
                    ple_mode=plan.ple.mode_name,
                    ple_file_suffix=plan.ple.file_suffix,
                )
                if req_with_margin <= cushioned_free + 1e-6:
                    plan.vram_free_gib = round(float(eff_free) / 1024.0, 2)
                    return plan
            except Qwen4PlanError:
                pass

        plan_off = plan_qwen4(
            vram_total_mib=eff_total,
            vram_free_mib=eff_free,
            drafter="off",
            gpu=det_gpu,
            **common_kw,
        )
        gpu_gb = 12 if eff_total < 14500 else 16
        plan_off.notes.append(
            f"note: disabled auto DFlash2 drafter ({df_label}) on {gpu_gb} GB GPU to avoid shared-memory slowdown "
            f"(pass --draft on to force)."
        )
        return plan_off

    try:
        return plan_qwen4(
            vram_total_mib=eff_total,
            vram_free_mib=eff_free,
            drafter=drafter,
            gpu=det_gpu,
            **common_kw,
        )
    except Qwen4PlanError:
        plan_off = plan_qwen4(
            vram_total_mib=eff_total,
            vram_free_mib=eff_free,
            drafter="off",
            gpu=det_gpu,
            **common_kw,
        )
        free_s = f"{float(eff_free) / 1024.0:.2f} GiB" if eff_free is not None else "available"
        plan_off.notes.append(
            f"note: disabled auto DFlash2 drafter ({df_label}) to fit in {free_s} free VRAM (pass --draft on to force)."
        )
        return plan_off


def plan_matrix_table(
    vram_tiers_gb: Sequence[int] = (12, 16, 24, 32),
    ram_tiers_gb: Sequence[int] = (16, 32, 64),
    *,
    drafter: str = "off",
    prefer: str = "balanced",
    loop_passes: int = 1,
) -> List[Dict[str, Any]]:
    """Generate a summary matrix across standard GPU VRAM x Host RAM hardware tiers."""
    rows: List[Dict[str, Any]] = []
    for v_gb in vram_tiers_gb:
        v_tot = int(v_gb * 1024)
        # Typical realistic free VRAM on dedicated card (~95% of total, e.g. 23.0 GiB on 24 GB)
        v_free = int(round(v_tot * 0.96)) if v_gb >= 24 else int(round(v_tot * 0.95))
        for r_gb in ram_tiers_gb:
            r_tot = int(r_gb * 1024)
            r_avail = int(round(r_tot * DEFAULT_RAM_AVAIL_RATIO))
            p = plan_qwen4(
                vram_total_mib=v_tot,
                vram_free_mib=v_free,
                ram_total_mib=r_tot,
                ram_avail_mib=r_avail,
                drafter=drafter,
                prefer=prefer,
                loop_passes=loop_passes,
            )
            row = {
                "vram_gb": v_gb,
                "ram_gb": r_gb,
                "profile": p.profile.code,
                "weights_gib": p.weights_gib,
                "max_ctx": p.max_ctx,
                "cache_gib": p.cache_gib,
                "estimated_vram_gib": p.estimated_vram_gib,
                "ple_mode": p.ple.mode_name,
                "ple_host_gib": p.ple.ple_host_gib,
            }
            if p.loop_passes > 1:
                row["loop_passes"] = p.loop_passes
                row["loop_extra_vram_mib"] = p.loop_extra_vram_mib
            rows.append(row)
    return rows
