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

import ctypes
import os
from pathlib import Path
import sys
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


class Qwen4PlanError(_BaseError):
    """Raised when Qwen4-35B-A3B cannot fit within available GPU VRAM / Host RAM."""


# ---- Exact Qwen4-35B-A3B memory constants (ARCHITECTURE_AND_PLAN_JA.md Sec 4.2-4.4) --------------------------------
MIB = 1 << 20
GIB = 1 << 30

# Fixed context-independent O(1) GPU states
GDN_S_FP32_BYTES = 30 * 32 * 128 * 128 * 4         # 62,914,560 B = 60.000 MiB
GDN_CONV_BF16_BYTES = 30 * 8192 * 3 * 2            #  1,474,560 B =  1.406 MiB
PLE_CONV_BF16_BYTES = 1 * 8192 * 9 * 2             #    147,456 B =  0.141 MiB
FIXED_GDN_PLE_MIB = FIXED_STATE_BYTES / MIB        # 61.546875 MiB (~61.55 MiB)
ROTG4_SIDECAR_MIB = 11.8                           # Sink16 + Local512 exact BF16 ring across 10 QSA layers

# Looped-Qwen4-35B-A3B (Open-Channel Pure-Recurrence Adapter v1.0, Core L12..27 = 12 GDN + 4 QSA)
LOOP_PASSES_MIN = 1
LOOP_PASSES_MAX = 8
LOOP_ROTG4_EXTRA_BYTES_PER_TOK = 2308              # 4 extra QSA layers/pass (RotG4 KV + FP8 Idx + scale)
LOOP_BF16_EXTRA_BYTES_PER_TOK = 8324               # 4 extra QSA layers/pass (BF16 KV + Idx + scale)
LOOP_ADAPTER_MIB = 22.8                            # BF16 A/B adapter weights (Zero-LoRA)
LOOP_SCRATCH_MIB = 32.3                            # anchor / m_prev / low-rank scratch
LOOP_FIXED_STATE_PER_EXTRA_MIB = 29.3              # 12 extra GDN layers (S + conv) + 4 QSA RotG4 sidecars per extra pass
LOOP_VERIFY_PER_EXTRA_MIB = 6.1                    # DFlash2 M=8 verify buffers per extra pass

# Runtime scratch / CUDA graph / allocator overhead (calibrated against RTX 5090 v0.6.5 measurements:
# EngineQwen4 scratch ~331 MiB + LNORD tau expansion 60 MiB + idx_scores 12-32 MiB = ~407 MiB;
# fixed GDN/PLE state 61.55 MiB + RotG4 sidecar 11.8 MiB are accounted for separately in cache_vram_mib).
RUNTIME_OVERHEAD_MIB = 460                         # ~0.45 GiB workspace budget on 24/32 GB cards
TIGHT_16GB_OVERHEAD_MIB = 410                      # ~0.40 GiB measured workspace on tight 16 GB cards
TIGHT_12GB_OVERHEAD_MIB = 408                      # ~0.40 GiB measured workspace on tight 12 GB cards
VRAM_MARGIN_MIB = 512                              # 0.50 GiB desktop / driver safety margin on 24/32 GB cards
TIGHT_16GB_MARGIN_MIB = 64                         # tight CUDA margin on 16 GB cards (free_mib already excludes desktop)
TIGHT_12GB_MARGIN_MIB = 44                         # tight CUDA margin on 12 GB cards (free_mib already excludes desktop)
LINUX_16GB_EXTRA_MARGIN_MIB = 24                   # small extra CUDA-driver cushion on Linux 16 GB (free_mib already excludes compositor)
AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB = 20000             # 12/16 GB GPU classes where CUDA/HIP context + fatbin is tight
AUTO_DRAFT_16GB_CUSHION_MIB = 512                  # extra safety cushion for auto DFlash2 against shared-memory spill

# Optional resident add-on footprints (GiB, measured on RTX 5090 v12c)
DFLASH2_VRAM_GIB: Dict[str, float] = {
    "bf16": 0.74,
    "q8": 0.43,
    "mxfp8": 0.39,
    "k8": 0.20,
    "off": 0.0,
}
NATIVE_MTP_VRAM_GIB = 0.54
VISION_Q8_DISK_GIB = 0.45
VISION_Q8_VRAM_GIB = 0.59
VISION_MXFP8_VRAM_GIB = 0.44
VISION_BF16_VRAM_GIB = 0.83
VISION_VRAM_GIB: Dict[str, float] = {
    "q8": VISION_Q8_VRAM_GIB,
    "mxfp8": VISION_MXFP8_VRAM_GIB,
    "bf16": VISION_BF16_VRAM_GIB,
    "off": 0.0,
}

# Layer-1 PLE N-gram table sizes (160,003,584 rows x 128 dim)
PLE_TOTAL_ROWS = 160_003_584
PLE_DIM = 128
PLE_FP8_BYTES = PLE_TOTAL_ROWS * PLE_DIM           # 20,480,458,752 B = 19.0739 GiB
PLE_Q4_BYTES = PLE_TOTAL_ROWS * (PLE_DIM // 2 + 2) # 10,560,236,544 B =  9.8350 GiB (~9.84 GiB)
PLE_FP8_GIB = 19.07
PLE_Q4_GIB = 9.84
PLE_MMAP_RESIDENT_GIB = 1.50                       # OS page cache working set estimate

# Host RAM headroom thresholds for safe pinning without starving the OS
PLE_FP8_MIN_AVAIL_GIB = 22.0                       # 19.07 GiB pinned + >= ~3 GiB OS headroom
PLE_Q4_MIN_AVAIL_GIB = 12.0                        #  9.83 GiB pinned + >= ~2 GiB OS headroom

# Context sizing ladder (preferred named tiers + minimum floor)
CONTEXT_TIERS: Tuple[int, ...] = (
    1_048_576,  # 1M
    524_288,    # 512K
    262_144,    # 256K
    131_072,    # 128K
    65_536,     # 64K
    32_768,     # 32K
)
MIN_CONTEXT = 8_192
CONTEXT_STEP = 8_192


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


PROFILES: Dict[str, Qwen4WeightProfile] = {
    "P1": Qwen4WeightProfile(
        code="P1",
        slug="p1_max32",
        label="Max-Quality 32 GB (1M ctx, K=8 MoE + Q8_32 Core + BF16 Idx/PLE)",
        moe_scheme="LNORD K=8 W13/W2 (4.00 bpw)",
        dense_scheme="Q8_32 Dense/HC + BF16 Idx/PLE",
        embed_head_scheme="Q8_32 / Q8_32",
        weights_gib=17.92,
        active_read_gib=1.85,
        target_vram_gb=32,
        est_5090_tok_s=610,
        base_vram_gib=18.40,
        vram_1m_df_gib=24.45,
        default_weights_file="qwen4-35b-a3b-max-quality-32gb-v2.yskn",
        legacy_weights_file="qwen4-35b-a3b-max-quality-32gb.yskn",
    ),
    "P2": Qwen4WeightProfile(
        code="P2",
        slug="p2_lnord4",
        label="High-Quality 24 GB (1M ctx, Asym MoE 3.73 bpw + Q8_32 Core + BF16 Idx/PLE)",
        moe_scheme="Asym LNORD W13 L0-15:K6/L16-39:K8, W2 K8 (3.73 bpw)",
        dense_scheme="Q8_32 Dense/HC + BF16 Idx/PLE",
        embed_head_scheme="LNORD K=6 / Q8_32",
        weights_gib=16.59,
        active_read_gib=1.80,
        target_vram_gb=24,
        est_5090_tok_s=630,
        base_vram_gib=17.07,
        vram_1m_df_gib=23.13,
        default_weights_file="qwen4-35b-a3b-high-quality-24gb-v2.yskn",
        legacy_weights_file="qwen4-35b-a3b-high-quality-24gb.yskn",
    ),
    "P3": Qwen4WeightProfile(
        code="P3",
        slug="p3_lnord3",
        label="Quality 16 GB Recommended (64K ctx, Asym MoE 3.20 bpw + Q8_32 Core + BF16 Idx/PLE)",
        moe_scheme="Asym LNORD W13 K6, W2 L0-15:K6/L16-39:K8 (3.20 bpw)",
        dense_scheme="Q8_32 Dense/HC + BF16 Idx/PLE",
        embed_head_scheme="LNORD K=6 / Q8_32",
        weights_gib=14.59,
        active_read_gib=2.73,
        target_vram_gb=16,
        est_5090_tok_s=650,
        base_vram_gib=15.07,
        default_weights_file="qwen4-35b-a3b-quality-16gb-v2.yskn",
        legacy_weights_file="qwen4-35b-a3b-quality-16gb.yskn",
    ),
    "P4": Qwen4WeightProfile(
        code="P4",
        slug="p4_lnord2",
        label="Speed-Light 12 GB (32K ctx, Asym MoE 2.20 bpw + Q8_32 Core + BF16 Idx/PLE)",
        moe_scheme="Asym LNORD W13 K4, W2 L0-15:K4/L16-39:K6 (2.20 bpw)",
        dense_scheme="Q8_32 Dense/HC + BF16 Idx/PLE",
        embed_head_scheme="LNORD K=6 / Q8_32",
        weights_gib=10.84,
        active_read_gib=1.55,
        target_vram_gb=12,
        est_5090_tok_s=670,
        base_vram_gib=11.32,
        default_weights_file="qwen4-35b-a3b-speed-light-12gb-v2.yskn",
        legacy_weights_file="qwen4-35b-a3b-speed-light-12gb.yskn",
    ),
}
PROFILE_ORDER: Tuple[str, ...] = ("P1", "P2", "P3", "P4")
PROFILE_BY_SLUG: Dict[str, str] = {
    "p1": "P1", "p1_max32": "P1", "v2_max32": "P1", "max32": "P1", "max-quality": "P1",
    "max-quality-32gb": "P1", "max-quality-32gb-v2": "P1", "qwen4-35b-a3b-max-quality-32gb": "P1",
    "qwen4-35b-a3b-max-quality-32gb.yskn": "P1", "qwen4-35b-a3b-max-quality-32gb-v2.yskn": "P1",
    "32gb": "P1", "yskn_quality_nvfp4": "P1",
    "p2": "P2", "p2_lnord4": "P2", "v2_hq24": "P2", "lnord4": "P2", "high-quality": "P2",
    "high-quality-24gb": "P2", "high-quality-24gb-v2": "P2", "qwen4-35b-a3b-quality-24gb": "P2",
    "qwen4-35b-a3b-high-quality-24gb.yskn": "P2", "qwen4-35b-a3b-high-quality-24gb-v2.yskn": "P2",
    "24gb": "P2", "yskn_lnord4_k8": "P2",
    "p3": "P3", "p3_lnord3": "P3", "v2_q16": "P3", "v2_16gb_asym": "P3", "lnord3": "P3", "quality": "P3",
    "quality-16gb": "P3", "quality-16gb-v2": "P3", "qwen4-35b-a3b-balanced-16gb": "P3",
    "qwen4-35b-a3b-quality-16gb.yskn": "P3", "qwen4-35b-a3b-quality-16gb-v2.yskn": "P3",
    "16gb": "P3", "yskn_lnord3_k6": "P3",
    "p4": "P4", "p4_lnord2": "P4", "v2_light12": "P4", "v2_12gb_asym_a": "P4", "v2_12gb_asym_b": "P4",
    "lnord2": "P4", "speed-light": "P4", "speed-light-12gb": "P4", "speed-light-12gb-v2": "P4",
    "qwen4-35b-a3b-compact-12gb": "P4", "qwen4-35b-a3b-speed-light-12gb.yskn": "P4",
    "qwen4-35b-a3b-speed-light-12gb-v2.yskn": "P4", "12gb": "P4", "yskn_lnord2_k4": "P4",
}


def resolve_profile_code(name: str) -> str:
    """Normalize ``P1..P4`` or production slug ``p1_max32 / p2_lnord4 / p3_lnord3 / p4_lnord2``."""
    key = str(name or "").strip().lower()
    if key in PROFILE_BY_SLUG:
        return PROFILE_BY_SLUG[key]
    up = key.upper()
    if up in PROFILES:
        return up
    raise ValueError(f"unknown Qwen4 profile {name!r}; expected one of {PROFILE_ORDER} or {tuple(p.slug for p in PROFILES.values())}")


# ---- System Host RAM Detection (dependency-free) --------------------------------------------------------------------
@dataclass(frozen=True)
class HostRamInfo:
    """Host system physical memory summary (MiB)."""

    total_mib: int
    available_mib: int

    @property
    def total_gib(self) -> float:
        return self.total_mib / 1024.0

    @property
    def available_gib(self) -> float:
        return self.available_mib / 1024.0


def detect_host_ram() -> Optional[HostRamInfo]:
    """Detect total and available Host RAM without external packages (Windows + Linux/POSIX)."""
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return HostRamInfo(
                    total_mib=int(st.ullTotalPhys // MIB),
                    available_mib=int(st.ullAvailPhys // MIB),
                )
        except Exception:
            pass

    # Linux / WSL / POSIX /proc/meminfo
    if os.path.isfile("/proc/meminfo"):
        try:
            vals: Dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        key = parts[0][:-1]
                        if key in ("MemTotal", "MemAvailable", "MemFree"):
                            vals[key] = int(parts[1])  # KiB
            if "MemTotal" in vals:
                tot = vals["MemTotal"] // 1024
                avail = vals.get("MemAvailable", vals.get("MemFree", vals["MemTotal"] // 2)) // 1024
                return HostRamInfo(total_mib=tot, available_mib=avail)
        except Exception:
            pass

    # Fallback via POSIX sysconf
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                tot_mib = int((pages * page_sz) // MIB)
                return HostRamInfo(total_mib=tot_mib, available_mib=int(tot_mib * 0.7))
    except Exception:
        pass
    return None


# ---- KV / State / PLE Calculation Helpers ---------------------------------------------------------------------------
def normalize_loop_passes(loop_passes: int = 1) -> int:
    """Normalize and clamp ``loop_passes`` into ``1..8`` (1 = standard non-looped 40L)."""
    if isinstance(loop_passes, bool):
        raise ValueError(f"loop_passes must be an integer, got {loop_passes!r}")
    n = int(loop_passes)
    if n <= LOOP_PASSES_MIN:
        return LOOP_PASSES_MIN
    return min(n, LOOP_PASSES_MAX)


def loop_fixed_vram_mib(loop_passes: int = 1) -> float:
    """Fixed (context-independent) GPU VRAM overhead in MiB for Looped-Qwen4 ``loop_passes > 1``.

    Returns ``0.0`` when ``loop_passes <= 1``.
    """
    n = normalize_loop_passes(loop_passes)
    if n <= 1:
        return 0.0
    extra = n - 1
    return (
        LOOP_ADAPTER_MIB
        + LOOP_SCRATCH_MIB
        + extra * LOOP_FIXED_STATE_PER_EXTRA_MIB
        + extra * LOOP_VERIFY_PER_EXTRA_MIB
    )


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
    n = normalize_loop_passes(loop_passes)
    extra = n - 1
    if kv_mode in (KV_ROTG4, "rotg4"):
        return ROTG4_TOTAL_BYTES_PER_TOK + extra * LOOP_ROTG4_EXTRA_BYTES_PER_TOK
    if kv_mode in (KV_BF16, "bf16"):
        return BF16_TOTAL_BYTES_PER_TOK + extra * LOOP_BF16_EXTRA_BYTES_PER_TOK
    raise ValueError(f"unsupported kv_mode={kv_mode!r}")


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


def addon_vram_mib(*, drafter: str = "off", vision: bool | str = False) -> float:
    """Optional resident GPU VRAM for DFlash2 / Native MTP drafter and Vision Tower (Q8 = 0.59 GiB VRAM / 0.45 GiB disk)."""
    d_key = (drafter or "off").strip().lower()
    if d_key == "mtp":
        d_gib = NATIVE_MTP_VRAM_GIB
    elif d_key in ("dflash2", "dflash2_bf16", "bf16"):
        d_gib = DFLASH2_VRAM_GIB["bf16"]
    elif d_key in ("dflash2_q8", "q8"):
        d_gib = DFLASH2_VRAM_GIB["q8"]
    elif d_key in ("dflash2_mxfp8", "mxfp8"):
        d_gib = DFLASH2_VRAM_GIB["mxfp8"]
    elif d_key in ("dflash2_k8", "k8"):
        d_gib = DFLASH2_VRAM_GIB["k8"]
    elif d_key in ("off", "none", ""):
        d_gib = 0.0
    else:
        raise ValueError(f"unsupported drafter option {drafter!r}")
    if isinstance(vision, bool):
        v_gib = VISION_Q8_VRAM_GIB if vision else 0.0
    else:
        v_key = str(vision or "off").strip().lower()
        if v_key in ("q8", "q8_32", "on", "true", "1"):
            v_gib = VISION_Q8_VRAM_GIB
        elif v_key == "mxfp8":
            v_gib = VISION_MXFP8_VRAM_GIB
        elif v_key == "bf16":
            v_gib = VISION_BF16_VRAM_GIB
        elif v_key in ("off", "none", "false", "0", ""):
            v_gib = 0.0
        else:
            raise ValueError(f"unsupported vision option {vision!r}")
    return (d_gib + v_gib) * 1024.0


def _runtime_and_margin_mib(
    total_vram_mib: Optional[int],
    *,
    os_name: Optional[str] = None,
) -> Tuple[int, int, bool]:
    """Return ``(runtime_overhead_mib, safety_margin_mib, is_tight_12gb)``."""
    plat = os.name if os_name is None else os_name
    tight_12 = total_vram_mib is not None and total_vram_mib < 14500
    tight_16 = total_vram_mib is not None and 14500 <= total_vram_mib < 22000
    if tight_12:
        overhead = TIGHT_12GB_OVERHEAD_MIB
        margin = TIGHT_12GB_MARGIN_MIB
    elif tight_16:
        overhead = TIGHT_16GB_OVERHEAD_MIB
        margin = TIGHT_16GB_MARGIN_MIB + (LINUX_16GB_EXTRA_MARGIN_MIB if plat != "nt" else 0)
    else:
        overhead = RUNTIME_OVERHEAD_MIB
        margin = VRAM_MARGIN_MIB
    return overhead, margin, tight_12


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
) -> Tuple[float, float]:
    """Return ``(allocated_vram_mib, required_free_vram_mib_with_margin)``."""
    overhead, margin, _ = _runtime_and_margin_mib(total_vram_mib, os_name=os_name)
    alloc = (
        float(weights_mib)
        + cache_vram_mib(max_ctx, kv_mode=kv_mode, loop_passes=loop_passes)
        + addon_vram_mib(drafter=drafter, vision=vision)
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
) -> int:
    """Compute the largest context length (up to ``max_ctx_cap``) that fits ``free_vram_mib``.

    Returns 0 when not even ``MIN_CONTEXT`` (8,192) tokens fit.
    """
    if isinstance(max_ctx_cap, bool) or int(max_ctx_cap) <= 0:
        raise ValueError(f"max_ctx_cap must be a positive integer, got {max_ctx_cap!r}")
    overhead, margin, _ = _runtime_and_margin_mib(total_vram_mib, os_name=os_name)
    sidecar = ROTG4_SIDECAR_MIB if kv_mode in (KV_ROTG4, "rotg4") else 0.0
    fixed = (
        float(weights_mib)
        + FIXED_GDN_PLE_MIB
        + sidecar
        + addon_vram_mib(drafter=drafter, vision=vision)
        + overhead
        + margin
        + loop_fixed_vram_mib(loop_passes)
    )
    room_mib = float(free_vram_mib) - fixed
    if room_mib <= 0:
        return 0
    per_tok = kv_bytes_per_token(kv_mode, loop_passes=loop_passes)
    raw_tok = int((room_mib * MIB) // per_tok)
    capped = min(raw_tok, int(max_ctx_cap))
    if capped < MIN_CONTEXT:
        return 0
    if snap_to_tiers:
        for tier in CONTEXT_TIERS:
            if tier <= capped:
                return tier
    return (capped // CONTEXT_STEP) * CONTEXT_STEP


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
    """Select optimal PLE N-gram Host RAM mode (FP8 Pinned 19.07 GiB vs Q4 Pinned 9.83 GiB vs NVMe mmap)."""
    req = PLE_MODE_NAMES.get(requested_mode, str(requested_mode)).strip().lower() if isinstance(requested_mode, int) else str(requested_mode or "auto").strip().lower()
    if req in ("nvme", "nvme_mmap"):
        req = "mmap"
    if req not in ("auto", "fp8_pinned", "q4_pinned", "mmap"):
        raise ValueError(f"unsupported ple_mode={requested_mode!r}; expected auto, fp8_pinned, q4_pinned, or mmap")

    notes: List[str] = []
    avail_gib = (avail_ram_mib / 1024.0) if avail_ram_mib is not None else None
    total_gib = (total_ram_mib / 1024.0) if total_ram_mib is not None else None

    has_ple8 = available_ple_files is None or any(f.endswith(".ple8") for f in available_ple_files)
    has_ple4 = available_ple_files is None or any(f.endswith(".ple4") for f in available_ple_files)

    def _make(name: str) -> PleHostPlan:
        if name == "fp8_pinned":
            if avail_gib is not None and avail_gib < PLE_FP8_MIN_AVAIL_GIB:
                notes.append(
                    f"warning: fp8_pinned requires {PLE_FP8_GIB:.2f} GiB pinned Host RAM "
                    f"(only {avail_gib:.1f} GiB currently available); close background apps or use q4_pinned/mmap."
                )
            return PleHostPlan(
                mode_code=PLE_FP8_PINNED,
                mode_name="fp8_pinned",
                ple_host_gib=round(PLE_FP8_GIB, 2),
                pinned=True,
                file_suffix=".ple8",
                notes=tuple(notes),
            )
        if name == "q4_pinned":
            if avail_gib is not None and avail_gib < PLE_Q4_MIN_AVAIL_GIB:
                notes.append(
                    f"warning: q4_pinned requires {PLE_Q4_GIB:.2f} GiB pinned Host RAM "
                    f"(only {avail_gib:.1f} GiB currently available); consider ple_mode=mmap."
                )
            return PleHostPlan(
                mode_code=PLE_Q4_PINNED,
                mode_name="q4_pinned",
                ple_host_gib=round(PLE_Q4_GIB, 2),
                pinned=True,
                file_suffix=".ple4",
                notes=tuple(notes),
            )
        notes.append(
            "note: PLE N-gram table running in NVMe mmap mode (~1.5 GiB resident RAM); "
            "an NVMe SSD is strongly recommended for low random-lookup latency."
        )
        return PleHostPlan(
            mode_code=PLE_MMAP,
            mode_name="mmap",
            ple_host_gib=PLE_MMAP_RESIDENT_GIB,
            pinned=False,
            file_suffix=".ple4" if has_ple4 else ".ple8",
            notes=tuple(notes),
        )

    if req != "auto":
        return _make(req)

    # Auto selection based on Host RAM availability
    if avail_gib is None:
        if total_gib is not None:
            avail_gib = total_gib * 0.72
        else:
            notes.append("note: Host RAM could not be detected; defaulting PLE mode to q4_pinned (9.83 GiB).")
            return _make("q4_pinned" if has_ple4 else "mmap")

    if has_ple8 and avail_gib >= PLE_FP8_MIN_AVAIL_GIB and (total_gib is None or total_gib >= 30.0):
        notes.append(
            f"PLE Host RAM: fp8_pinned ({PLE_FP8_GIB:.2f} GiB pinned of {avail_gib:.1f} GiB free; 0 GiB GPU VRAM, 0.00 ms overlap)."
        )
        return _make("fp8_pinned")

    if has_ple4 and avail_gib >= PLE_Q4_MIN_AVAIL_GIB:
        reason = (
            f"available RAM {avail_gib:.1f} GiB < {PLE_FP8_MIN_AVAIL_GIB:.0f} GiB needed for fp8_pinned"
            if has_ple8
            else "only .ple4 table present"
        )
        notes.append(f"PLE Host RAM: q4_pinned ({PLE_Q4_GIB:.2f} GiB pinned; {reason}).")
        return _make("q4_pinned")

    notes.append(
        f"PLE Host RAM: mmap fallback (available RAM {avail_gib:.1f} GiB < {PLE_Q4_MIN_AVAIL_GIB:.0f} GiB needed for pinned PLE)."
    )
    return _make("mmap")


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
        )
        if ctx < min_ctx:
            _, need = estimate_total_vram_mib(
                w_mib, min_ctx, kv_mode=kv_mode, drafter=drafter, vision=vision,
                total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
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
        )
        if ctx < min_ctx:
            _, need = estimate_total_vram_mib(
                w_mib, min_ctx, kv_mode=kv_mode, drafter=drafter, vision=vision,
                total_vram_mib=total_vram_mib, os_name=os_name, loop_passes=loop_n,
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
        if getattr(det_gpu, "rocm_arch", None):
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
        ram_avail_mib = int(round(ram_total_mib * 0.78))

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
        )
        notes.extend(vram_notes)
        overhead_mib, _, tight = _runtime_and_margin_mib(vram_total_mib, os_name=os_name)

    c_mib = cache_vram_mib(chosen_ctx, kv_mode=kv_code, loop_passes=loop_n)
    a_mib = addon_vram_mib(drafter=drafter, vision=resident_vision)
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
            r_avail = int(round(r_tot * 0.78))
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
