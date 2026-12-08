# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Universal VRAM and Host RAM resource planner across all YASAKANI model families.

Consolidates the five context-budgeting paths (Qwen3.8 single-stream, Qwen3.8
``--parallel N``, Gemma 4 31B, Inkling-2 converted/HF, and Qwen4-35B-A3B MoE
with Host-RAM PLE tiers and 16 GB WDDM Auto-Draft protection) onto a single
:func:`vram_budget_fit` + :func:`solve_ple_tier` engine with generalized ``TP=N``
asymmetric-rank support and NVIDIA DGX Spark (``sm_121``) unified-memory awareness.
"""
from __future__ import annotations

import ctypes
import os
import platform
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

try:
    from .models_catalog import build_gpu_projection, load_catalog
except ImportError:
    from models_catalog import build_gpu_projection, load_catalog  # type: ignore[no-redef]

MIB: int = 1 << 20
GIB: int = 1 << 30

Vendor = Literal["nvidia", "amd", "unknown"]
DetectSource = Literal["nvidia-smi", "rocm-smi", "amd-smi", "sysfs", "none"]
FamilyId = Literal["qwen35", "gemma4", "inkling2", "inkling2_hf", "qwen4"]

_GPU_PROJ: Dict[str, Any] = build_gpu_projection()
_Q4_PROJ: Dict[str, Any] = _GPU_PROJ["QWEN4"]

DEFAULT_RAM_AVAIL_RATIO: float = float(_GPU_PROJ["DEFAULT_RAM_AVAIL_RATIO"])
AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB: int = int(_GPU_PROJ["AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB"])
AUTO_DRAFT_16GB_CUSHION_MIB: int = int(_GPU_PROJ["AUTO_DRAFT_16GB_CUSHION_MIB"])
FAST_AUTO_CAPS: Tuple[Tuple[int, int], ...] = tuple(_GPU_PROJ["FAST_AUTO_CAPS"])
FAST_AUTO_ROCM_PREFIXES: Tuple[str, ...] = tuple(_GPU_PROJ["FAST_AUTO_ROCM_PREFIXES"])

# Qwen4 PLE mode codes (matching qwen4_native.py / qwen4_capi.h)
PLE_AUTO: int = 0
PLE_FP8_PINNED: int = 1
PLE_Q4_PINNED: int = 2
PLE_MMAP: int = 3
PLE_VRAM: int = 4
PLE_MODE_NAMES: Dict[int, str] = {
    PLE_AUTO: "auto",
    PLE_FP8_PINNED: "fp8_pinned",
    PLE_Q4_PINNED: "q4_pinned",
    PLE_MMAP: "mmap",
    PLE_VRAM: "vram",
}

# Qwen4 KV mode codes & exact per-token byte counts
KV_ROTG4: int = 0
KV_BF16: int = 1
QWEN4_ROTG4_TOTAL_BYTES_PER_TOK: int = 5760
QWEN4_BF16_TOTAL_BYTES_PER_TOK: int = 21120
QWEN4_FIXED_STATE_BYTES: int = 64_536_576
QWEN4_FIXED_GDN_PLE_MIB: float = QWEN4_FIXED_STATE_BYTES / MIB
QWEN4_ROTG4_SIDECAR_MIB: float = float(_Q4_PROJ["ROTG4_SIDECAR_MIB"])
QWEN4_LOOP_PASSES_MIN: int = 1
QWEN4_LOOP_PASSES_MAX: int = 8
QWEN4_LOOP_ROTG4_EXTRA_BYTES_PER_TOK: int = int(_Q4_PROJ["LOOP_ROTG4_EXTRA_BYTES_PER_TOK"])
QWEN4_LOOP_BF16_EXTRA_BYTES_PER_TOK: int = int(_Q4_PROJ["LOOP_BF16_EXTRA_BYTES_PER_TOK"])
QWEN4_LOOP_ADAPTER_MIB: float = float(_Q4_PROJ["LOOP_ADAPTER_MIB"])
QWEN4_LOOP_SCRATCH_MIB: float = float(_Q4_PROJ["LOOP_SCRATCH_MIB"])
QWEN4_LOOP_FIXED_STATE_PER_EXTRA_MIB: float = float(_Q4_PROJ["LOOP_FIXED_STATE_PER_EXTRA_MIB"])
QWEN4_LOOP_VERIFY_PER_EXTRA_MIB: float = float(_Q4_PROJ["LOOP_VERIFY_PER_EXTRA_MIB"])
QWEN4_CONTEXT_TIERS: Tuple[int, ...] = tuple(_Q4_PROJ["CONTEXT_TIERS"])
QWEN4_MIN_CONTEXT: int = int(_Q4_PROJ["MIN_CONTEXT"])
QWEN4_CONTEXT_STEP: int = int(_Q4_PROJ["CONTEXT_STEP"])
QWEN4_PLE_FP8_GIB: float = float(_Q4_PROJ["PLE_FP8_GIB"])
QWEN4_PLE_Q4_GIB: float = float(_Q4_PROJ["PLE_Q4_GIB"])
QWEN4_PLE_MMAP_RESIDENT_GIB: float = float(_Q4_PROJ["PLE_MMAP_RESIDENT_GIB"])
QWEN4_PLE_FP8_MIN_AVAIL_GIB: float = float(_Q4_PROJ["PLE_FP8_MIN_AVAIL_GIB"])
QWEN4_PLE_Q4_MIN_AVAIL_GIB: float = float(_Q4_PROJ["PLE_Q4_MIN_AVAIL_GIB"])
QWEN4_PLE_TOTAL_ROWS: int = int(_Q4_PROJ["PLE_TOTAL_ROWS"])
QWEN4_PLE_DIM: int = int(_Q4_PROJ["PLE_DIM"])
QWEN4_PLE_FP8_BYTES: int = QWEN4_PLE_TOTAL_ROWS * QWEN4_PLE_DIM
QWEN4_PLE_Q4_BYTES: int = QWEN4_PLE_TOTAL_ROWS * (QWEN4_PLE_DIM // 2 + 2)


def _is_arm64_machine(machine: str) -> bool:
    return (machine or "").strip().lower() in ("aarch64", "arm64")


@dataclass(frozen=True)
class DeviceInfo:
    """Normalized physical GPU description across NVIDIA CUDA and AMD ROCm."""

    index: int
    name: str
    total_mib: int
    free_mib: int
    vendor: Vendor = "nvidia"
    cc: Optional[Tuple[int, int]] = None
    gfx_arch: str = ""
    unified_memory: bool = False
    bus_id: str = ""

    @property
    def is_volta(self) -> bool:
        return self.vendor == "nvidia" and self.cc == (7, 0)

    @property
    def is_spark(self) -> bool:
        return self.vendor == "nvidia" and self.cc == (12, 1)

    @property
    def is_amd(self) -> bool:
        return self.vendor == "amd"

    @property
    def supports_fast_auto(self) -> bool:
        if self.is_amd:
            low = (self.gfx_arch or "").strip().lower()
            return any(low.startswith(p) for p in FAST_AUTO_ROCM_PREFIXES)
        if self.vendor == "nvidia":
            return self.cc in FAST_AUTO_CAPS
        return False


@dataclass(frozen=True)
class HostRamInfo:
    """Host system physical memory summary (MiB)."""

    total_mib: int
    available_mib: int
    estimated: bool = False

    @property
    def total_gib(self) -> float:
        return self.total_mib / 1024.0

    @property
    def available_gib(self) -> float:
        return self.available_mib / 1024.0


@dataclass(frozen=True)
class DeviceTopology:
    """Full device and host-memory topology for single-GPU or ``TP=N`` planning."""

    devices: Tuple[DeviceInfo, ...]
    selected_ranks: Tuple[int, ...]
    host_ram: Optional[HostRamInfo] = None
    os_name: str = os.name
    machine: str = platform.machine()
    source: DetectSource = "none"
    error: str = ""

    @property
    def tp(self) -> int:
        return max(1, len(self.selected_ranks))

    @property
    def rank_devices(self) -> Tuple[DeviceInfo, ...]:
        return tuple(self.devices[i] for i in self.selected_ranks)

    @property
    def worst(self) -> Optional[DeviceInfo]:
        devs = self.rank_devices
        return min(devs, key=lambda d: d.free_mib) if devs else None


@dataclass(frozen=True)
class MemoryProfile:
    """Family-specific memory model input to :func:`vram_budget_fit`."""

    family: FamilyId
    # 1. Weights & fixed resident state (bytes)
    sharded_weights_bytes: int
    rank0_addon_bytes: int = 0
    rank0_optional_head_bytes: int = 0
    fixed_state_bytes: int = 0
    # 2. Per-token KV (bytes/tok across full TP; sharded by // tp per rank)
    kv_bytes_per_token: float = 0.0
    extra_kv_per_token_per_loop: float = 0.0
    # 3. Runtime overhead & safety margins (MiB)
    overhead_mib: float = 0.0
    margin_mib: float = 512.0
    platform_extra_margin_mib: float = 0.0
    big_card_load_extra_mib: float = 0.0
    auto_draft_cushion_mib: float = 0.0
    # 4. Parallel streams (--parallel N)
    parallel_slot_fixed_bytes: int = 0
    parallel_carrier_kv_factor: int = 1
    # 5. Context snapping rules
    model_max_ctx: int = 262_144
    min_ctx: int = 16_384
    ctx_step: int = 16_384
    ctx_tiers: Tuple[int, ...] = ()
    head_off_below_ctx: int = 0
    # 6. Prefill reserve (Qwen3.8 auto prefill)
    prefill_reserve_mib: float = 0.0
    prefill_guard_ratio: float = 0.5
    # 7. Host RAM PLE requirement (Qwen4)
    ple_required: bool = False
    # 8. Precision / layout extensions (defaults preserve exact standard behavior)
    unsharded_kv_bytes_per_token: float = 0.0
    fixed_state_extra_mib: float = 0.0
    allow_cap_below_min: bool = True
    integer_kv_shard: bool = False


@dataclass(frozen=True)
class PlanRequest:
    """High-level user/CLI planning request across all five model families."""

    family: FamilyId
    requested_ctx: Optional[int] = None
    parallel: int = 1
    yarn2: bool = False
    loop_count: int = 1
    draft_policy: Literal["auto", "on", "off"] = "auto"
    prefill_mode: Literal["auto", "new", "old"] = "auto"
    ple_mode: Literal["auto", "fp8_pinned", "q4_pinned", "mmap", "vram"] = "auto"
    kv_mode: Literal["auto", "rotg4", "bf16", "kv5", "kv8"] = "auto"
    fast_mode: Literal["auto", "on", "off"] = "auto"
    vision_mode: Literal["auto", "on", "off"] = "auto"
    vision_auto_unload: bool = True
    prefer: Literal["balanced", "quality", "speed", "context"] = "balanced"
    available_ple_files: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PleTierPlan:
    """Selected Host RAM / NVMe / GPU VRAM storage tier for the Qwen4 Layer-1 PLE N-gram table."""

    mode_code: int                       # 1=fp8_pinned, 2=q4_pinned, 3=mmap, 4=vram
    mode_name: Literal["fp8_pinned", "q4_pinned", "mmap", "vram"]
    file_suffix: Literal[".ple8", ".ple4"]
    host_ram_gib: float
    pinned: bool
    notes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RankAllocation:
    """Per-rank VRAM accounting at the chosen context length."""

    rank: int
    device: DeviceInfo
    weights_mib: float
    fixed_mib: float
    kv_mib: float
    overhead_mib: float
    margin_mib: float
    total_mib: float
    headroom_mib: float


@dataclass(frozen=True)
class ResourcePlan:
    """Unified output of :meth:`ResourcePlanner.plan`."""

    family: FamilyId
    max_ctx: int
    parallel: int = 1
    tp: int = 1
    # Selection outcome
    draft_enabled: bool = True
    draft_mode: str = "auto"
    draft_head_off: bool = False
    tp_head_shard_env: Optional[str] = None
    prefill_mode: Literal["new", "old"] = "new"
    kv_mode: str = "kv5"
    fast_enabled: bool = False
    ple: Optional[PleTierPlan] = None
    profile_code: str = ""
    # Accounting & diagnostics
    ranks: Tuple[RankAllocation, ...] = ()
    estimated_vram_mib: float = 0.0
    vram_free_mib: float = 0.0
    tight_12gb: bool = False
    warnings: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()


# ---- Host RAM Detection & PLE 3-Tier Solver ------------------------------------------------------------------------
def detect_host_ram_os() -> Optional[HostRamInfo]:
    """Detect total and available Host RAM without external packages (Windows + Linux/POSIX).

    Uses ``DEFAULT_RAM_AVAIL_RATIO`` (0.78) consistently for the POSIX ``sysconf`` fallback.
    """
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
                    estimated=False,
                )
        except Exception:
            pass

    if os.path.isfile("/proc/meminfo"):
        try:
            vals: Dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        key = parts[0][:-1]
                        if key in ("MemTotal", "MemAvailable", "MemFree"):
                            vals[key] = int(parts[1])
            if "MemTotal" in vals:
                tot = vals["MemTotal"] // 1024
                if "MemAvailable" in vals:
                    return HostRamInfo(total_mib=tot, available_mib=vals["MemAvailable"] // 1024, estimated=False)
                if "MemFree" in vals:
                    return HostRamInfo(total_mib=tot, available_mib=vals["MemFree"] // 1024, estimated=False)
                return HostRamInfo(
                    total_mib=tot,
                    available_mib=int(round(tot * DEFAULT_RAM_AVAIL_RATIO)),
                    estimated=True,
                )
        except Exception:
            pass

    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                tot_mib = int((pages * page_sz) // MIB)
                return HostRamInfo(
                    total_mib=tot_mib,
                    available_mib=int(tot_mib * DEFAULT_RAM_AVAIL_RATIO),
                    estimated=True,
                )
    except Exception:
        pass
    return None


def solve_ple_tier(
    host_ram: Optional[HostRamInfo] = None,
    *,
    requested_mode: str | int = "auto",
    available_ple_files: Optional[Sequence[str]] = None,
    total_ram_mib: Optional[int] = None,
    avail_ram_mib: Optional[int] = None,
) -> PleTierPlan:
    """Select optimal Qwen4 PLE Host RAM tier (``fp8_pinned`` / ``q4_pinned`` / ``mmap``).

    When ``avail_ram_mib`` is omitted and ``total_ram_mib`` is known, estimates available RAM
    uniformly as ``total_ram_mib * DEFAULT_RAM_AVAIL_RATIO`` (0.78).  In ``mmap`` mode,
    prefers ``.ple4`` over ``.ple8`` whenever both files are present.
    """
    if host_ram is not None:
        if total_ram_mib is None:
            total_ram_mib = host_ram.total_mib
        if avail_ram_mib is None:
            avail_ram_mib = host_ram.available_mib

    req = (
        PLE_MODE_NAMES.get(requested_mode, str(requested_mode)).strip().lower()
        if isinstance(requested_mode, int)
        else str(requested_mode or "auto").strip().lower()
    )
    if req in ("nvme", "nvme_mmap"):
        req = "mmap"
    if req not in ("auto", "fp8_pinned", "q4_pinned", "mmap", "vram"):
        raise ValueError(f"unsupported ple_mode={requested_mode!r}; expected auto, fp8_pinned, q4_pinned, mmap, or vram")

    notes: List[str] = []
    avail_gib = (avail_ram_mib / 1024.0) if avail_ram_mib is not None else None
    total_gib = (total_ram_mib / 1024.0) if total_ram_mib is not None else None

    has_ple8 = available_ple_files is None or any(str(f).endswith(".ple8") for f in available_ple_files)
    has_ple4 = available_ple_files is None or any(str(f).endswith(".ple4") for f in available_ple_files)

    def _make(name: Literal["fp8_pinned", "q4_pinned", "mmap", "vram"]) -> PleTierPlan:
        if name == "vram":
            v_suffix: Literal[".ple8", ".ple4"] = ".ple4" if (has_ple4 and not has_ple8) else ".ple8"
            v_gib = QWEN4_PLE_Q4_GIB if v_suffix == ".ple4" else QWEN4_PLE_FP8_GIB
            notes.append(
                f"PLE GPU VRAM: vram ({v_gib:.2f} GiB resident GPU VRAM from {v_suffix}; 0 GiB Host RAM)."
            )
            return PleTierPlan(
                mode_code=PLE_VRAM,
                mode_name="vram",
                file_suffix=v_suffix,
                host_ram_gib=0.0,
                pinned=False,
                notes=tuple(notes),
            )
        if name == "fp8_pinned":
            if avail_gib is not None and avail_gib < QWEN4_PLE_FP8_MIN_AVAIL_GIB:
                notes.append(
                    f"warning: fp8_pinned requires {QWEN4_PLE_FP8_GIB:.2f} GiB pinned Host RAM "
                    f"(only {avail_gib:.1f} GiB currently available); close background apps or use q4_pinned/mmap."
                )
            return PleTierPlan(
                mode_code=PLE_FP8_PINNED,
                mode_name="fp8_pinned",
                file_suffix=".ple8",
                host_ram_gib=round(QWEN4_PLE_FP8_GIB, 2),
                pinned=True,
                notes=tuple(notes),
            )
        if name == "q4_pinned":
            if avail_gib is not None and avail_gib < QWEN4_PLE_Q4_MIN_AVAIL_GIB:
                notes.append(
                    f"warning: q4_pinned requires {QWEN4_PLE_Q4_GIB:.2f} GiB pinned Host RAM "
                    f"(only {avail_gib:.1f} GiB currently available); consider ple_mode=mmap."
                )
            return PleTierPlan(
                mode_code=PLE_Q4_PINNED,
                mode_name="q4_pinned",
                file_suffix=".ple4",
                host_ram_gib=round(QWEN4_PLE_Q4_GIB, 2),
                pinned=True,
                notes=tuple(notes),
            )
        notes.append(
            "note: PLE N-gram table running in NVMe mmap mode (~1.5 GiB resident RAM); "
            "an NVMe SSD is strongly recommended for low random-lookup latency."
        )
        suffix: Literal[".ple8", ".ple4"] = ".ple4" if has_ple4 else ".ple8"
        return PleTierPlan(
            mode_code=PLE_MMAP,
            mode_name="mmap",
            file_suffix=suffix,
            host_ram_gib=QWEN4_PLE_MMAP_RESIDENT_GIB,
            pinned=False,
            notes=tuple(notes),
        )

    if req != "auto":
        return _make(req)  # type: ignore[arg-type]

    if avail_gib is None:
        if total_gib is not None:
            avail_gib = total_gib * DEFAULT_RAM_AVAIL_RATIO
        else:
            notes.append("note: Host RAM could not be detected; defaulting PLE mode to q4_pinned (9.83 GiB).")
            return _make("q4_pinned" if has_ple4 else "mmap")

    if has_ple8 and avail_gib >= QWEN4_PLE_FP8_MIN_AVAIL_GIB and (total_gib is None or total_gib >= 30.0):
        notes.append(
            f"PLE Host RAM: fp8_pinned ({QWEN4_PLE_FP8_GIB:.2f} GiB pinned of {avail_gib:.1f} GiB free; 0 GiB GPU VRAM, 0.00 ms overlap)."
        )
        return _make("fp8_pinned")

    if has_ple4 and avail_gib >= QWEN4_PLE_Q4_MIN_AVAIL_GIB:
        reason = (
            f"available RAM {avail_gib:.1f} GiB < {QWEN4_PLE_FP8_MIN_AVAIL_GIB:.0f} GiB needed for fp8_pinned"
            if has_ple8
            else "only .ple4 table present"
        )
        notes.append(f"PLE Host RAM: q4_pinned ({QWEN4_PLE_Q4_GIB:.2f} GiB pinned; {reason}).")
        return _make("q4_pinned")

    notes.append(
        f"PLE Host RAM: mmap fallback (available RAM {avail_gib:.1f} GiB < {QWEN4_PLE_Q4_MIN_AVAIL_GIB:.0f} GiB needed for pinned PLE)."
    )
    return _make("mmap")


# ---- Unified VRAM Budget Solver ------------------------------------------------------------------------------------
def snap_context(raw_tokens: int, profile: MemoryProfile, cap_ctx: int) -> int:
    """Snap ``raw_tokens`` into ``[min_ctx, cap_ctx]`` using ``ctx_tiers`` or ``ctx_step`` (0 if unfit)."""
    cap = int(cap_ctx)
    raw = int(raw_tokens)
    if cap <= 0 or raw <= 0:
        return 0
    if profile.allow_cap_below_min and not profile.ctx_tiers and raw >= cap:
        return cap
    hi = min(raw, cap)
    if hi < profile.min_ctx:
        return 0
    if profile.ctx_tiers:
        for t in profile.ctx_tiers:
            if t <= hi and t <= cap:
                return int(t)
    step = max(1, int(profile.ctx_step))
    snapped = (hi // step) * step
    return snapped if snapped >= profile.min_ctx else 0


def _evaluate_ranks(
    topology: DeviceTopology,
    profile: MemoryProfile,
    *,
    parallel: int = 1,
    loop_count: int = 1,
    include_optional_head: bool = True,
    extra_reserve_mib: float = 0.0,
    per_rank_platform_margin_mib: Optional[Sequence[float]] = None,
    per_rank_big_card_extra_mib: Optional[Sequence[float]] = None,
    per_rank_extra_reserve_mib: Optional[Sequence[float]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    devs = topology.rank_devices
    if not devs:
        return [], 0
    tp = len(devs)
    par = max(1, int(parallel))
    lp = max(1, int(loop_count))

    eff_kv_total = float(profile.kv_bytes_per_token) + max(0, lp - 1) * float(profile.extra_kv_per_token_per_loop)
    kv_streams = (par + int(profile.parallel_carrier_kv_factor)) if par > 1 else 1
    sharded_kv = float(int(eff_kv_total) // tp) if profile.integer_kv_shard else (eff_kv_total / tp)
    kv_per_tok_r = (sharded_kv + float(profile.unsharded_kv_bytes_per_token)) * kv_streams

    rows: List[Dict[str, Any]] = []
    raw_ctxs: List[int] = []
    for r, dev in enumerate(devs):
        weights_r = (
            int(profile.sharded_weights_bytes) // tp
            + (int(profile.rank0_addon_bytes) if r == 0 else 0)
            + (int(profile.rank0_optional_head_bytes) if (r == 0 and include_optional_head) else 0)
        )
        fixed_r = int(profile.fixed_state_bytes) + (par * int(profile.parallel_slot_fixed_bytes) if par > 1 else 0)
        plat_r = (
            float(per_rank_platform_margin_mib[r])
            if per_rank_platform_margin_mib is not None
            else float(profile.platform_extra_margin_mib)
        )
        big_r = (
            float(per_rank_big_card_extra_mib[r])
            if per_rank_big_card_extra_mib is not None
            else float(profile.big_card_load_extra_mib)
        )
        res_r = (
            float(per_rank_extra_reserve_mib[r])
            if per_rank_extra_reserve_mib is not None
            else float(extra_reserve_mib)
        )

        weights_mib_r = weights_r / MIB
        fixed_mib_r = fixed_r / MIB + float(profile.fixed_state_extra_mib)
        overhead_mib_r = float(profile.overhead_mib) + big_r
        margin_mib_r = float(profile.margin_mib) + plat_r + float(profile.auto_draft_cushion_mib) + res_r
        room_mib_r = float(dev.free_mib) - weights_mib_r - fixed_mib_r - overhead_mib_r - margin_mib_r

        if room_mib_r > 0.0 and kv_per_tok_r > 0.0:
            raw_ctx_r = int((room_mib_r * MIB) // kv_per_tok_r)
        else:
            raw_ctx_r = 0

        raw_ctxs.append(raw_ctx_r)
        rows.append(
            {
                "rank": r,
                "device": dev,
                "weights_mib": weights_mib_r,
                "fixed_mib": fixed_mib_r,
                "overhead_mib": overhead_mib_r,
                "margin_mib": margin_mib_r,
                "kv_per_tok_r": kv_per_tok_r,
                "raw_ctx": raw_ctx_r,
            }
        )

    return rows, min(raw_ctxs)


def fit_raw_tokens(
    topology: DeviceTopology,
    profile: MemoryProfile,
    *,
    parallel: int = 1,
    loop_count: int = 1,
    include_optional_head: bool = True,
    extra_reserve_mib: float = 0.0,
    per_rank_platform_margin_mib: Optional[Sequence[float]] = None,
    per_rank_big_card_extra_mib: Optional[Sequence[float]] = None,
    per_rank_extra_reserve_mib: Optional[Sequence[float]] = None,
) -> Tuple[int, Tuple[int, ...]]:
    """Return ``(bottleneck_raw_tokens, per_rank_raw_tokens)`` without context snapping."""
    rows, bottleneck = _evaluate_ranks(
        topology,
        profile,
        parallel=parallel,
        loop_count=loop_count,
        include_optional_head=include_optional_head,
        extra_reserve_mib=extra_reserve_mib,
        per_rank_platform_margin_mib=per_rank_platform_margin_mib,
        per_rank_big_card_extra_mib=per_rank_big_card_extra_mib,
        per_rank_extra_reserve_mib=per_rank_extra_reserve_mib,
    )
    return bottleneck, tuple(int(r["raw_ctx"]) for r in rows)


def _allocs_for_ctx(rows: Sequence[Mapping[str, Any]], ctx: int) -> Tuple[RankAllocation, ...]:
    allocs: List[RankAllocation] = []
    for row in rows:
        kv_mib_r = (ctx * row["kv_per_tok_r"]) / MIB
        total_mib_r = row["weights_mib"] + row["fixed_mib"] + kv_mib_r + row["overhead_mib"] + row["margin_mib"]
        headroom_mib_r = float(row["device"].free_mib) - total_mib_r
        allocs.append(
            RankAllocation(
                rank=row["rank"],
                device=row["device"],
                weights_mib=row["weights_mib"],
                fixed_mib=row["fixed_mib"],
                kv_mib=kv_mib_r,
                overhead_mib=row["overhead_mib"],
                margin_mib=row["margin_mib"],
                total_mib=total_mib_r,
                headroom_mib=headroom_mib_r,
            )
        )
    return tuple(allocs)


def vram_budget_fit(
    topology: DeviceTopology,
    profile: MemoryProfile,
    *,
    parallel: int = 1,
    loop_count: int = 1,
    cap_ctx: Optional[int] = None,
    include_optional_head: bool = True,
    extra_reserve_mib: float = 0.0,
    per_rank_platform_margin_mib: Optional[Sequence[float]] = None,
    per_rank_big_card_extra_mib: Optional[Sequence[float]] = None,
    per_rank_extra_reserve_mib: Optional[Sequence[float]] = None,
) -> Tuple[int, Tuple[RankAllocation, ...]]:
    """Check VRAM budget independently on every TP rank ``0..tp-1`` and return ``(max_ctx, rank_allocations)``."""
    rows, bottleneck = _evaluate_ranks(
        topology,
        profile,
        parallel=parallel,
        loop_count=loop_count,
        include_optional_head=include_optional_head,
        extra_reserve_mib=extra_reserve_mib,
        per_rank_platform_margin_mib=per_rank_platform_margin_mib,
        per_rank_big_card_extra_mib=per_rank_big_card_extra_mib,
        per_rank_extra_reserve_mib=per_rank_extra_reserve_mib,
    )
    if not rows:
        return 0, ()

    eff_cap = int(profile.model_max_ctx if cap_ctx is None else cap_ctx)
    ctx = snap_context(bottleneck, profile, eff_cap)
    return ctx, _allocs_for_ctx(rows, ctx)


def choose_with_optional_head(
    topology: DeviceTopology,
    profile: MemoryProfile,
    *,
    parallel: int = 1,
    loop_count: int = 1,
    cap_ctx: Optional[int] = None,
    extra_reserve_mib: float = 0.0,
    per_rank_platform_margin_mib: Optional[Sequence[float]] = None,
    per_rank_big_card_extra_mib: Optional[Sequence[float]] = None,
    per_rank_extra_reserve_mib: Optional[Sequence[float]] = None,
) -> Tuple[int, bool, Tuple[RankAllocation, ...]]:
    """Run :func:`vram_budget_fit` with optional rank-0 head offload below ``head_off_below_ctx``."""
    eff_cap = int(profile.model_max_ctx if cap_ctx is None else cap_ctx)
    with_ctx, with_allocs = vram_budget_fit(
        topology,
        profile,
        parallel=parallel,
        loop_count=loop_count,
        cap_ctx=eff_cap,
        include_optional_head=True,
        extra_reserve_mib=extra_reserve_mib,
        per_rank_platform_margin_mib=per_rank_platform_margin_mib,
        per_rank_big_card_extra_mib=per_rank_big_card_extra_mib,
        per_rank_extra_reserve_mib=per_rank_extra_reserve_mib,
    )
    if profile.rank0_optional_head_bytes <= 0 or profile.head_off_below_ctx <= 0:
        return with_ctx, False, with_allocs
    if with_ctx >= min(profile.head_off_below_ctx, eff_cap):
        return with_ctx, False, with_allocs
    without_ctx, without_allocs = vram_budget_fit(
        topology,
        profile,
        parallel=parallel,
        loop_count=loop_count,
        cap_ctx=eff_cap,
        include_optional_head=False,
        extra_reserve_mib=extra_reserve_mib,
        per_rank_platform_margin_mib=per_rank_platform_margin_mib,
        per_rank_big_card_extra_mib=per_rank_big_card_extra_mib,
        per_rank_extra_reserve_mib=per_rank_extra_reserve_mib,
    )
    if without_ctx > with_ctx:
        return without_ctx, True, without_allocs
    return with_ctx, False, with_allocs


# ---- Shared Qwen4 Math Helpers (single source of truth for qwen4_gpu_plan.py & ResourcePlanner) --------------------
def qwen4_normalize_loop_passes(loop_passes: int = 1) -> int:
    if isinstance(loop_passes, bool):
        raise ValueError(f"loop_passes must be an integer, got {loop_passes!r}")
    n = int(loop_passes)
    if n <= QWEN4_LOOP_PASSES_MIN:
        return QWEN4_LOOP_PASSES_MIN
    return min(n, QWEN4_LOOP_PASSES_MAX)


def qwen4_loop_fixed_vram_mib(loop_passes: int = 1) -> float:
    n = qwen4_normalize_loop_passes(loop_passes)
    if n <= 1:
        return 0.0
    extra = n - 1
    return (
        QWEN4_LOOP_ADAPTER_MIB
        + QWEN4_LOOP_SCRATCH_MIB
        + extra * QWEN4_LOOP_FIXED_STATE_PER_EXTRA_MIB
        + extra * QWEN4_LOOP_VERIFY_PER_EXTRA_MIB
    )


def qwen4_kv_bytes_per_token(kv_mode: int | str = KV_ROTG4, *, loop_passes: int = 1) -> int:
    n = qwen4_normalize_loop_passes(loop_passes)
    extra = n - 1
    if kv_mode in (KV_ROTG4, "rotg4"):
        return QWEN4_ROTG4_TOTAL_BYTES_PER_TOK + extra * QWEN4_LOOP_ROTG4_EXTRA_BYTES_PER_TOK
    if kv_mode in (KV_BF16, "bf16"):
        return QWEN4_BF16_TOTAL_BYTES_PER_TOK + extra * QWEN4_LOOP_BF16_EXTRA_BYTES_PER_TOK
    raise ValueError(f"unsupported kv_mode={kv_mode!r}")


def qwen4_runtime_and_margin_mib(
    total_vram_mib: Optional[int],
    *,
    os_name: Optional[str] = None,
) -> Tuple[int, int, bool]:
    plat = os.name if os_name is None else os_name
    tight_12 = total_vram_mib is not None and total_vram_mib < 14500
    tight_16 = total_vram_mib is not None and 14500 <= total_vram_mib < 22000
    if tight_12:
        return int(_Q4_PROJ["TIGHT_12GB_OVERHEAD_MIB"]), int(_Q4_PROJ["TIGHT_12GB_MARGIN_MIB"]), True
    if tight_16:
        extra = int(_Q4_PROJ["LINUX_16GB_EXTRA_MARGIN_MIB"]) if plat != "nt" else 0
        return int(_Q4_PROJ["TIGHT_16GB_OVERHEAD_MIB"]), int(_Q4_PROJ["TIGHT_16GB_MARGIN_MIB"]) + extra, False
    return int(_Q4_PROJ["RUNTIME_OVERHEAD_MIB"]), int(_Q4_PROJ["VRAM_MARGIN_MIB"]), False


def qwen4_ple_vram_mib(*, ple_mode: int | str = "auto", ple_file_suffix: str = ".ple8") -> float:
    """Resident GPU VRAM footprint in MiB when Qwen4 Layer-1 PLE runs in ``ple_mode='vram'`` (0.0 otherwise)."""
    is_vram = ple_mode == PLE_VRAM or (isinstance(ple_mode, str) and ple_mode.strip().lower() == "vram")
    if not is_vram:
        return 0.0
    nbytes = QWEN4_PLE_Q4_BYTES if str(ple_file_suffix).strip().lower().endswith(".ple4") else QWEN4_PLE_FP8_BYTES
    return float(nbytes) / MIB


def qwen4_addon_vram_mib(
    *,
    drafter: str = "off",
    vision: bool | str = False,
    ple_mode: int | str = "auto",
    ple_file_suffix: str = ".ple8",
) -> float:
    df_map = _Q4_PROJ["DFLASH2_VRAM_GIB"]
    vis_map = _Q4_PROJ["VISION_VRAM_GIB"]
    d_key = (drafter or "off").strip().lower()
    if d_key == "mtp":
        d_gib = float(_Q4_PROJ["NATIVE_MTP_VRAM_GIB"])
    elif d_key in ("dflash2", "dflash2_bf16", "bf16"):
        d_gib = float(df_map["bf16"])
    elif d_key in ("dflash2_q8", "q8"):
        d_gib = float(df_map["q8"])
    elif d_key in ("dflash2_mxfp8", "mxfp8"):
        d_gib = float(df_map["mxfp8"])
    elif d_key in ("dflash2_k8", "k8"):
        d_gib = float(df_map["k8"])
    elif d_key in ("off", "none", ""):
        d_gib = 0.0
    else:
        raise ValueError(f"unsupported drafter option {drafter!r}")

    if isinstance(vision, bool):
        v_gib = float(vis_map["q8"]) if vision else 0.0
    else:
        v_key = str(vision or "off").strip().lower()
        if v_key in ("q8", "q8_32", "on", "true", "1"):
            v_gib = float(vis_map["q8"])
        elif v_key == "mxfp8":
            v_gib = float(vis_map["mxfp8"])
        elif v_key == "bf16":
            v_gib = float(vis_map["bf16"])
        elif v_key in ("off", "none", "false", "0", ""):
            v_gib = 0.0
        else:
            raise ValueError(f"unsupported vision option {vision!r}")
    ple_mib = qwen4_ple_vram_mib(ple_mode=ple_mode, ple_file_suffix=ple_file_suffix)
    return (d_gib + v_gib) * 1024.0 + ple_mib


def qwen4_memory_profile(
    weights_mib: float,
    *,
    kv_mode: int | str = KV_ROTG4,
    drafter: str = "off",
    vision: bool | str = False,
    total_vram_mib: Optional[int] = None,
    os_name: Optional[str] = None,
    max_ctx_cap: int = 1_048_576,
    snap_to_tiers: bool = True,
    loop_passes: int = 1,
    auto_draft_cushion_mib: float = 0.0,
    ple_mode: int | str = "auto",
    ple_file_suffix: str = ".ple8",
) -> MemoryProfile:
    """Build a :class:`MemoryProfile` for Qwen4-35B-A3B matching exact measured VRAM terms."""
    lp = qwen4_normalize_loop_passes(loop_passes)
    overhead, margin, _ = qwen4_runtime_and_margin_mib(total_vram_mib, os_name=os_name)
    is_rotg4 = kv_mode in (KV_ROTG4, "rotg4")
    if not is_rotg4 and kv_mode not in (KV_BF16, "bf16"):
        raise ValueError(f"unsupported kv_mode={kv_mode!r}")
    sidecar_mib = QWEN4_ROTG4_SIDECAR_MIB if is_rotg4 else 0.0
    addon_mib = qwen4_addon_vram_mib(
        drafter=drafter,
        vision=vision,
        ple_mode=ple_mode,
        ple_file_suffix=ple_file_suffix,
    )
    loop_fix_mib = qwen4_loop_fixed_vram_mib(lp)
    base_kv = QWEN4_ROTG4_TOTAL_BYTES_PER_TOK if is_rotg4 else QWEN4_BF16_TOTAL_BYTES_PER_TOK
    extra_kv = QWEN4_LOOP_ROTG4_EXTRA_BYTES_PER_TOK if is_rotg4 else QWEN4_LOOP_BF16_EXTRA_BYTES_PER_TOK
    # Preserve exact MiB precision for float weights_mib + float sidecar/addon/loop fixed MiB
    fixed_extra_mib = float(weights_mib) + sidecar_mib + addon_mib + loop_fix_mib
    is_ple_vram = ple_mode == PLE_VRAM or (isinstance(ple_mode, str) and ple_mode.strip().lower() == "vram")
    return MemoryProfile(
        family="qwen4",
        sharded_weights_bytes=0,
        fixed_state_bytes=QWEN4_FIXED_STATE_BYTES,
        fixed_state_extra_mib=fixed_extra_mib,
        kv_bytes_per_token=float(base_kv),
        extra_kv_per_token_per_loop=float(extra_kv),
        overhead_mib=float(overhead),
        margin_mib=float(margin),
        auto_draft_cushion_mib=float(auto_draft_cushion_mib),
        model_max_ctx=int(max_ctx_cap),
        min_ctx=QWEN4_MIN_CONTEXT,
        ctx_step=QWEN4_CONTEXT_STEP,
        ctx_tiers=QWEN4_CONTEXT_TIERS if snap_to_tiers else (),
        ple_required=not is_ple_vram,
        allow_cap_below_min=False,
    )


def device_info_from_gpu_info(
    g: Any,
    *,
    machine: Optional[str] = None,
) -> Optional[DeviceInfo]:
    """Convert a ``gpu.GpuInfo`` (or duck-typed object) into a :class:`DeviceInfo`."""
    if g is None:
        return None
    total = getattr(g, "total_mib", None)
    free = getattr(g, "free_mib", None)
    if total is None or free is None:
        return None
    mach = platform.machine() if machine is None else machine
    is_rocm = bool(getattr(g, "is_rocm", False))
    vendor: Vendor = "amd" if is_rocm else "nvidia"
    cc = getattr(g, "compute_cap", None)
    if cc is not None:
        cc = (int(cc[0]), int(cc[1]))
    gfx = str(getattr(g, "rocm_arch", None) or "")
    unified = (vendor == "nvidia" and cc == (12, 1)) or (vendor == "nvidia" and _is_arm64_machine(mach))
    return DeviceInfo(
        index=int(getattr(g, "index", 0)),
        name=str(getattr(g, "name", "GPU")),
        total_mib=int(total),
        free_mib=int(free),
        vendor=vendor,
        cc=cc,
        gfx_arch=gfx,
        unified_memory=unified,
        bus_id=str(getattr(g, "bus_id", "") or ""),
    )


def single_device_topology(
    free_mib: float,
    total_mib: Optional[int] = None,
    *,
    os_name: Optional[str] = None,
    machine: Optional[str] = None,
    vendor: Vendor = "nvidia",
    cc: Optional[Tuple[int, int]] = None,
    gfx_arch: str = "",
    host_ram: Optional[HostRamInfo] = None,
) -> DeviceTopology:
    """Construct a synthetic 1-GPU :class:`DeviceTopology` for pure budget calculations."""
    mach = platform.machine() if machine is None else machine
    tot = int(round(free_mib)) if total_mib is None else int(total_mib)
    dev = DeviceInfo(
        index=0,
        name="GPU",
        total_mib=tot,
        free_mib=int(free_mib) if isinstance(free_mib, int) else free_mib,  # type: ignore[arg-type]
        vendor=vendor,
        cc=cc,
        gfx_arch=gfx_arch,
        unified_memory=(vendor == "nvidia" and cc == (12, 1)) or (vendor == "nvidia" and _is_arm64_machine(mach)),
    )
    return DeviceTopology(
        devices=(dev,),
        selected_ranks=(0,),
        host_ram=host_ram,
        os_name=os.name if os_name is None else os_name,
        machine=mach,
        source="none",
    )


def _platform_margin_q35(os_name: str, total_mib: Optional[int]) -> float:
    if os_name != "nt" and total_mib is not None:
        if int(_GPU_PROJ["MIN_TOTAL_MIB"]) <= total_mib < int(_GPU_PROJ["QUALITY_MIN_TOTAL_MIB"]):
            return float(_GPU_PROJ["LINUX_EXTRA_MARGIN_MIB"])
    return 0.0


def _q35_overhead_mib(weights_bytes: int, tight: bool = False) -> float:
    if tight and weights_bytes / MIB <= int(_GPU_PROJ["COMPACT_WEIGHTS_MIB"]):
        return float(_GPU_PROJ["TIGHT_OVERHEAD_MIB"])
    oh = _GPU_PROJ["OVERHEAD_MIB"]
    return float(oh["quality"] if weights_bytes / MIB > int(_GPU_PROJ["QUALITY_WEIGHTS_MIB"]) else oh["fastest"])


def _q35_is_tight_12gb(total_mib: Optional[int], weights_bytes: int) -> bool:
    return (
        total_mib is not None
        and total_mib < int(_GPU_PROJ["MIN_TOTAL_MIB"])
        and weights_bytes / MIB <= int(_GPU_PROJ["COMPACT_WEIGHTS_MIB"])
    )


def _ink2_fast_enabled(mode: str, dev: Optional[DeviceInfo]) -> bool:
    m = (mode or "auto").strip().lower()
    if m == "on":
        return True
    if m == "off":
        return False
    if dev is None:
        return False
    return dev.supports_fast_auto


class ResourcePlanner:
    """Universal VRAM + Host RAM planner across Qwen3.8, Gemma 4, Inkling-2, and Qwen4."""

    def __init__(self, catalog: Optional[Mapping[str, Any]] = None) -> None:
        self.catalog: Dict[str, Any] = load_catalog() if catalog is None else dict(catalog)

    def detect_topology(
        self,
        device: int = 0,
        *,
        environ: Optional[Mapping[str, str]] = None,
        tp_devices: Optional[Sequence[int]] = None,
        detect_ram: bool = True,
        os_name: Optional[str] = None,
        machine: Optional[str] = None,
    ) -> DeviceTopology:
        """Detect GPU(s) and Host RAM via ``yasakani.gpu.detect`` and ``qwen4_gpu_plan.detect_host_ram`` hooks."""
        from . import gpu as _ygpu

        env = os.environ if environ is None else environ
        plat_os = os.name if os_name is None else os_name
        mach = platform.machine() if machine is None else machine

        det = _ygpu.detect(int(device), environ=env)
        tp_req = tuple(int(x) for x in tp_devices) if tp_devices is not None else _ygpu.tp_multi_gpu(env)

        dev_list: List[DeviceInfo] = []
        selected: List[int] = []
        source: DetectSource = "none"

        if det.gpus:
            source = "rocm-smi" if any(g.is_rocm for g in det.gpus) else "nvidia-smi"

        if tp_req is not None and len(tp_req) >= 2:
            ranks = _ygpu.tp_ranks(det, tp_req, env)
            if ranks is not None:
                for g in ranks:
                    di = device_info_from_gpu_info(g, machine=mach)
                    if di is not None:
                        selected.append(len(dev_list))
                        dev_list.append(di)
            else:
                w = _ygpu.tp_worst(det, tp_req, env)
                di = device_info_from_gpu_info(w, machine=mach)
                if di is not None:
                    for _ in range(len(tp_req)):
                        selected.append(len(dev_list))
                        dev_list.append(di)
        else:
            w = det.worst()
            di = device_info_from_gpu_info(w, machine=mach)
            if di is not None:
                selected.append(0)
                dev_list.append(di)

        host_ram: Optional[HostRamInfo] = None
        if detect_ram:
            try:
                from . import qwen4_gpu_plan as _qplan

                host_ram = _qplan.detect_host_ram()
            except Exception:
                host_ram = detect_host_ram_os()

        return DeviceTopology(
            devices=tuple(dev_list),
            selected_ranks=tuple(selected),
            host_ram=host_ram,
            os_name=plat_os,
            machine=mach,
            source=source,
        )

    def build_profile(
        self,
        request: PlanRequest,
        topology: DeviceTopology,
        *,
        weights_bytes: Optional[int] = None,
        draft_bytes: int = 0,
        draft_head_bytes: int = 0,
        model_max_ctx: Optional[int] = None,
        cache_bytes_per_position: Optional[int] = None,
        rollback: int = 512,
        vision_mib: float = 0.0,
        qwen4_profile_code: Optional[str] = None,
        drafter: str = "off",
        vision: bool | str = False,
        tight: Optional[bool] = None,
        parallel_kv_bytes: Optional[int] = None,
        parallel_slot_bytes: Optional[int] = None,
        auto_draft_cushion_mib: float = 0.0,
    ) -> MemoryProfile:
        """Build a calibrated :class:`MemoryProfile` for any of the five model families."""
        worst = topology.worst
        total_mib = worst.total_mib if worst is not None else None
        fam = request.family

        if fam == "qwen35":
            w_b = int(weights_bytes or 0)
            is_tight = (
                bool(tight)
                if tight is not None
                else (topology.tp == 1 and _q35_is_tight_12gb(total_mib, w_b))
            )
            max_ctx = int(model_max_ctx or (int(_GPU_PROJ["YARN2_MAX_CTX"]) if request.yarn2 else 262_144))
            kv_base = float(parallel_kv_bytes if (request.parallel > 1 and parallel_kv_bytes is not None) else _GPU_PROJ["KV_BYTES_PER_TOKEN"])
            lp = max(1, int(request.loop_count))
            extended = request.yarn2 or max_ctx > 262_144
            big_extra = (
                float(_GPU_PROJ["BIG_CARD_LOAD_EXTRA_MIB"])
                if ((extended or lp > 1) and total_mib is not None and total_mib >= int(_GPU_PROJ["FULL_CONTEXT_MIN_TOTAL_MIB"]))
                else 0.0
            )
            loop_fixed_bytes = int(_GPU_PROJ["LOOP_ADAPTER_MIB"]) * MIB if lp > 1 else 0
            return MemoryProfile(
                family="qwen35",
                sharded_weights_bytes=w_b,
                rank0_addon_bytes=int(draft_bytes),
                rank0_optional_head_bytes=int(draft_head_bytes),
                fixed_state_bytes=loop_fixed_bytes,
                kv_bytes_per_token=kv_base,
                extra_kv_per_token_per_loop=0.25 * kv_base,
                overhead_mib=_q35_overhead_mib(w_b, tight=is_tight),
                margin_mib=float(_GPU_PROJ["MARGIN_MIB"]),
                platform_extra_margin_mib=_platform_margin_q35(topology.os_name, total_mib),
                big_card_load_extra_mib=big_extra,
                parallel_slot_fixed_bytes=int(parallel_slot_bytes if parallel_slot_bytes is not None else int(_GPU_PROJ["SLOT_MIB"]) * MIB),
                parallel_carrier_kv_factor=1,
                model_max_ctx=max_ctx,
                min_ctx=int(_GPU_PROJ["MIN_CONTEXT"]),
                ctx_step=int(_GPU_PROJ["CONTEXT_STEP"]),
                head_off_below_ctx=int(_GPU_PROJ["HEAD_OFF_BELOW"]),
                prefill_reserve_mib=float(_GPU_PROJ["NEW_PREFILL_RESERVE_MIB"]),
                prefill_guard_ratio=0.5,
                integer_kv_shard=True,
            )

        if fam == "gemma4":
            w_b = int(weights_bytes or 0) + int(draft_bytes)
            return MemoryProfile(
                family="gemma4",
                sharded_weights_bytes=w_b,
                kv_bytes_per_token=float(_GPU_PROJ["GEMMA4_KV_BYTES_PER_TOKEN"]),
                overhead_mib=float(_GPU_PROJ["GEMMA4_OVERHEAD_MIB"]),
                margin_mib=float(_GPU_PROJ["MARGIN_MIB"]),
                platform_extra_margin_mib=_platform_margin_q35(topology.os_name, total_mib),
                model_max_ctx=int(model_max_ctx or _GPU_PROJ["GEMMA4_DEFAULT_CONTEXT"]),
                min_ctx=int(_GPU_PROJ["MIN_CONTEXT"]),
                ctx_step=int(_GPU_PROJ["CONTEXT_STEP"]),
            )

        if fam in ("inkling2", "inkling2_hf"):
            is_hf = fam == "inkling2_hf"
            fast_on = False if is_hf else _ink2_fast_enabled(request.fast_mode, worst)
            has_draft = (request.draft_policy != "off") and (draft_bytes > 0 or not is_hf)
            if cache_bytes_per_position is not None:
                base_cache = int(cache_bytes_per_position)
            elif fast_on:
                base_cache = (65536 // 4) * 9 // 16
            else:
                base_cache = 65536
            extra = 0 if (fast_on or is_hf) else int(_GPU_PROJ["INK2_EXTRA_BYTES_PER_POSITION"])
            unsharded_draft_kv = float(_GPU_PROJ["INK2_DRAFT_BYTES_PER_POSITION"]) if (has_draft and not is_hf) else 0.0
            rb_mib = (
                max(0, int(rollback) - int(_GPU_PROJ["INK2_ENGINE_ROLLBACK"])) * float(_GPU_PROJ["INK2_ROLLBACK_MIB_PER_POSITION"])
                if (rollback and not is_hf)
                else 0.0
            )
            oh = float(_GPU_PROJ["INK2_OVERHEAD_MIB"]) + (float(_GPU_PROJ["INK2_FAST_OVERHEAD_MIB"]) if fast_on else 0.0)
            return MemoryProfile(
                family=fam,
                sharded_weights_bytes=int(weights_bytes or 0),
                rank0_addon_bytes=int(draft_bytes if has_draft else 0),
                fixed_state_extra_mib=rb_mib + float(vision_mib),
                kv_bytes_per_token=float(base_cache + extra),
                unsharded_kv_bytes_per_token=unsharded_draft_kv,
                overhead_mib=oh,
                margin_mib=float(_GPU_PROJ["MARGIN_MIB"]),
                platform_extra_margin_mib=_platform_margin_q35(topology.os_name, total_mib),
                model_max_ctx=int(model_max_ctx or 32_768),
                min_ctx=int(_GPU_PROJ["INK2_MIN_CONTEXT"]),
                ctx_step=int(_GPU_PROJ["INK2_CONTEXT_STEP"]),
                integer_kv_shard=True,
            )

        if fam == "qwen4":
            q4_profiles = _Q4_PROJ["PROFILES"]
            p_code = qwen4_profile_code or "P1"
            w_mib = (float(weights_bytes) / MIB) if weights_bytes is not None else float(q4_profiles[p_code]["weights_gib"]) * 1024.0
            kv_m = KV_BF16 if request.kv_mode == "bf16" else KV_ROTG4
            res_vis = "off" if (request.vision_auto_unload and request.vision_mode != "off") else vision
            return qwen4_memory_profile(
                w_mib,
                kv_mode=kv_m,
                drafter=drafter,
                vision=res_vis,
                total_vram_mib=total_mib,
                os_name=topology.os_name,
                max_ctx_cap=int(model_max_ctx or 1_048_576),
                snap_to_tiers=True,
                loop_passes=request.loop_count,
                auto_draft_cushion_mib=auto_draft_cushion_mib,
            )

        raise ValueError(f"unsupported family {fam!r}")

    def plan(
        self,
        request: PlanRequest,
        topology: DeviceTopology,
        *,
        weights_bytes: Optional[int] = None,
        draft_bytes: int = 0,
        draft_head_bytes: int = 0,
        model_max_ctx: Optional[int] = None,
        cache_bytes_per_position: Optional[int] = None,
        rollback: int = 512,
        vision_mib: float = 0.0,
        qwen4_profile_code: Optional[str] = None,
        drafter: str = "off",
        vision: bool | str = False,
    ) -> ResourcePlan:
        """Compute a complete :class:`ResourcePlan` for ``request`` on ``topology``."""
        fam = request.family
        worst = topology.worst
        tp = topology.tp
        warnings: List[str] = []
        notes: List[str] = []

        if fam == "qwen4":
            return self._plan_qwen4(
                request,
                topology,
                weights_bytes=weights_bytes,
                qwen4_profile_code=qwen4_profile_code,
                drafter=drafter,
                vision=vision,
                model_max_ctx=model_max_ctx,
            )

        if fam in ("inkling2", "inkling2_hf"):
            is_hf = fam == "inkling2_hf"
            fast_on = False if is_hf else _ink2_fast_enabled(request.fast_mode, worst)
            prof = self.build_profile(
                request,
                topology,
                weights_bytes=weights_bytes,
                draft_bytes=draft_bytes,
                model_max_ctx=model_max_ctx,
                cache_bytes_per_position=cache_bytes_per_position,
                rollback=rollback,
                vision_mib=vision_mib,
            )
            if worst is None:
                ctx = int(request.requested_ctx or prof.model_max_ctx)
                return ResourcePlan(
                    family=fam,
                    max_ctx=ctx,
                    tp=tp,
                    draft_enabled=(request.draft_policy != "off" and (draft_bytes > 0 or not is_hf)),
                    draft_mode="mtp" if (request.draft_policy != "off" and not is_hf) else "off",
                    kv_mode="rotg4" if fast_on else "bf16",
                    fast_enabled=fast_on,
                    notes=("GPU free memory unknown; keeping default context.",),
                )
            fit_ctx, allocs = vram_budget_fit(topology, prof, cap_ctx=prof.model_max_ctx)
            if request.requested_ctx is not None:
                chosen = int(request.requested_ctx)
                if chosen > fit_ctx:
                    warnings.append(f"requested context {chosen} exceeds estimated budget {fit_ctx}")
            else:
                chosen = fit_ctx
            est_vram = max((a.weights_mib + a.fixed_mib + a.kv_mib + a.overhead_mib for a in allocs), default=0.0)
            return ResourcePlan(
                family=fam,
                max_ctx=chosen,
                tp=tp,
                draft_enabled=(request.draft_policy != "off" and (draft_bytes > 0 or not is_hf)),
                draft_mode="mtp" if (request.draft_policy != "off" and not is_hf) else "off",
                kv_mode="rotg4" if fast_on else "bf16",
                fast_enabled=fast_on,
                ranks=allocs,
                estimated_vram_mib=est_vram,
                vram_free_mib=float(worst.free_mib),
                warnings=tuple(warnings),
                notes=tuple(notes),
            )

        if fam == "gemma4":
            prof = self.build_profile(
                request,
                topology,
                weights_bytes=weights_bytes,
                draft_bytes=draft_bytes,
                model_max_ctx=model_max_ctx,
            )
            if worst is None:
                ctx = int(request.requested_ctx or prof.model_max_ctx)
                return ResourcePlan(family="gemma4", max_ctx=ctx, tp=tp, draft_enabled=draft_bytes > 0, draft_mode="bdraft", kv_mode="rotg4")
            if request.requested_ctx is None and worst.total_mib >= int(_GPU_PROJ["FULL_CONTEXT_MIN_TOTAL_MIB"]):
                _, allocs = vram_budget_fit(topology, prof, cap_ctx=prof.model_max_ctx)
                est_vram = max((a.weights_mib + a.fixed_mib + a.kv_mib + a.overhead_mib for a in allocs), default=0.0)
                return ResourcePlan(
                    family="gemma4",
                    max_ctx=prof.model_max_ctx,
                    tp=tp,
                    draft_enabled=draft_bytes > 0,
                    draft_mode="bdraft",
                    kv_mode="rotg4",
                    ranks=allocs,
                    estimated_vram_mib=est_vram,
                    vram_free_mib=float(worst.free_mib),
                )
            fit_ctx, allocs = vram_budget_fit(topology, prof, cap_ctx=prof.model_max_ctx)
            if request.requested_ctx is not None:
                chosen = int(request.requested_ctx)
                if chosen > fit_ctx:
                    warnings.append(f"requested context {chosen} may not fit in {worst.free_mib} MiB free VRAM")
            else:
                chosen = fit_ctx
            est_vram = max((a.weights_mib + a.fixed_mib + a.kv_mib + a.overhead_mib for a in allocs), default=0.0)
            return ResourcePlan(
                family="gemma4",
                max_ctx=chosen,
                tp=tp,
                draft_enabled=draft_bytes > 0,
                draft_mode="bdraft",
                kv_mode="rotg4",
                ranks=allocs,
                estimated_vram_mib=est_vram,
                vram_free_mib=float(worst.free_mib),
                warnings=tuple(warnings),
                notes=tuple(notes),
            )

        # Default: qwen35 (single-stream, --parallel N, --yarn2, --loop, TP=N)
        w_b = int(weights_bytes or 0)
        is_tight = tp == 1 and worst is not None and _q35_is_tight_12gb(worst.total_mib, w_b)
        prof = self.build_profile(
            request,
            topology,
            weights_bytes=w_b,
            draft_bytes=draft_bytes,
            draft_head_bytes=draft_head_bytes,
            model_max_ctx=model_max_ctx,
            tight=is_tight,
        )
        if worst is None:
            ctx = int(request.requested_ctx or (262_144 if model_max_ctx is None else model_max_ctx))
            pf: Literal["new", "old"] = "new" if request.prefill_mode == "new" else "old"
            return ResourcePlan(
                family="qwen35",
                max_ctx=ctx,
                parallel=max(1, int(request.parallel)),
                tp=tp,
                draft_enabled=True,
                draft_mode="bdraft",
                prefill_mode=pf,
                kv_mode="rotg4",
            )

        devs = topology.rank_devices
        per_plat = [_platform_margin_q35(topology.os_name, d.total_mib) for d in devs]
        extended = request.yarn2 or prof.model_max_ctx > 262_144
        lp = max(1, int(request.loop_count))
        per_big = [
            float(_GPU_PROJ["BIG_CARD_LOAD_EXTRA_MIB"])
            if ((extended or lp > 1) and d.total_mib >= int(_GPU_PROJ["FULL_CONTEXT_MIN_TOTAL_MIB"]))
            else 0.0
            for d in devs
        ]
        all_big = all(d.total_mib >= int(_GPU_PROJ["FULL_CONTEXT_MIN_TOTAL_MIB"]) for d in devs)
        reserve = float(_GPU_PROJ["NEW_PREFILL_RESERVE_MIB"]) if (request.prefill_mode == "new" and not all_big) else 0.0

        chosen_ctx, head_off, allocs = choose_with_optional_head(
            topology,
            prof,
            parallel=request.parallel,
            loop_count=lp,
            cap_ctx=prof.model_max_ctx,
            extra_reserve_mib=reserve,
            per_rank_platform_margin_mib=per_plat,
            per_rank_big_card_extra_mib=per_big,
        )
        if reserve > 0.0:
            plain_ctx, plain_head_off, plain_allocs = choose_with_optional_head(
                topology,
                prof,
                parallel=request.parallel,
                loop_count=lp,
                cap_ctx=prof.model_max_ctx,
                extra_reserve_mib=0.0,
                per_rank_platform_margin_mib=per_plat,
                per_rank_big_card_extra_mib=per_big,
            )
            if chosen_ctx < prof.min_ctx or chosen_ctx < plain_ctx * prof.prefill_guard_ratio:
                chosen_ctx, head_off, allocs = plain_ctx, plain_head_off, plain_allocs
                reserve = 0.0
                notes.append("prefill reserve dropped because it would cost more than half the context")

        if request.requested_ctx is not None:
            req_ctx = int(request.requested_ctx)
            raw_with, _ = fit_raw_tokens(
                topology,
                prof,
                parallel=request.parallel,
                loop_count=lp,
                include_optional_head=True,
                extra_reserve_mib=reserve,
                per_rank_platform_margin_mib=per_plat,
                per_rank_big_card_extra_mib=per_big,
            )
            head_off = raw_with < req_ctx and prof.rank0_optional_head_bytes > 0
            chosen_ctx = req_ctx
            if head_off:
                raw_no, _ = fit_raw_tokens(
                    topology,
                    prof,
                    parallel=request.parallel,
                    loop_count=lp,
                    include_optional_head=False,
                    extra_reserve_mib=reserve,
                    per_rank_platform_margin_mib=per_plat,
                    per_rank_big_card_extra_mib=per_big,
                )
                if raw_no < req_ctx:
                    warnings.append(f"requested context {req_ctx} may exceed free VRAM")

        if request.prefill_mode == "old":
            pf_out: Literal["new", "old"] = "old"
        elif request.prefill_mode == "new":
            pf_out = "new"
        elif all_big:
            pf_out = "new"
        else:
            pf_out = "old"

        est_vram = max((a.weights_mib + a.fixed_mib + a.kv_mib + a.overhead_mib for a in allocs), default=0.0)
        return ResourcePlan(
            family="qwen35",
            max_ctx=chosen_ctx,
            parallel=max(1, int(request.parallel)),
            tp=tp,
            draft_enabled=True,
            draft_mode="bdraft",
            draft_head_off=head_off,
            tp_head_shard_env="0" if (head_off and tp >= 2) else None,
            prefill_mode=pf_out,
            kv_mode="rotg4",
            ranks=allocs,
            estimated_vram_mib=est_vram,
            vram_free_mib=float(worst.free_mib),
            tight_12gb=is_tight,
            warnings=tuple(warnings),
            notes=tuple(notes),
        )

    def _plan_qwen4(
        self,
        request: PlanRequest,
        topology: DeviceTopology,
        *,
        weights_bytes: Optional[int],
        qwen4_profile_code: Optional[str],
        drafter: str,
        vision: bool | str,
        model_max_ctx: Optional[int],
    ) -> ResourcePlan:
        ple_files = request.available_ple_files if request.available_ple_files else None
        ple = solve_ple_tier(
            topology.host_ram,
            requested_mode=request.ple_mode,
            available_ple_files=ple_files,
        )
        notes: List[str] = list(ple.notes)
        warnings: List[str] = [n for n in ple.notes if n.startswith("warning:")]

        worst = topology.worst
        kv_name = "bf16" if request.kv_mode == "bf16" else "rotg4"
        kv_code = KV_BF16 if kv_name == "bf16" else KV_ROTG4
        lp = qwen4_normalize_loop_passes(request.loop_count)
        q4_profiles = _Q4_PROJ["PROFILES"]
        profile_order: Tuple[str, ...] = tuple(_Q4_PROJ["PROFILE_ORDER"])

        eff_drafter = "off" if request.draft_policy == "off" else (drafter if drafter != "off" else ("dflash2_q8" if request.draft_policy == "on" else "off"))
        res_vision: bool | str = "off" if (request.vision_auto_unload and request.vision_mode != "off") else (vision if request.vision_mode != "off" else False)
        cap_ctx = int(model_max_ctx or 1_048_576)

        if worst is None:
            p_code = qwen4_profile_code or "P1"
            return ResourcePlan(
                family="qwen4",
                max_ctx=int(request.requested_ctx or 32_768),
                tp=topology.tp,
                draft_enabled=eff_drafter != "off",
                draft_mode=eff_drafter,
                kv_mode=kv_name,
                ple=ple,
                profile_code=p_code,
                notes=tuple(notes + ["note: GPU VRAM could not be queried; using conservative default context."]),
                warnings=tuple(warnings),
            )

        def _try_plan(d_mode: str, cushion: float) -> Tuple[Optional[str], int, int, Tuple[RankAllocation, ...], bool]:
            tight_12 = worst.total_mib < 14500

            def _eval_one(p_code: str, w_mib: float) -> Tuple[int, int, Tuple[RankAllocation, ...]]:
                prof = qwen4_memory_profile(
                    w_mib,
                    kv_mode=kv_code,
                    drafter=d_mode,
                    vision=res_vision,
                    total_vram_mib=worst.total_mib,
                    os_name=topology.os_name,
                    max_ctx_cap=cap_ctx,
                    loop_passes=lp,
                    auto_draft_cushion_mib=cushion,
                    ple_mode=ple.mode_name,
                    ple_file_suffix=ple.file_suffix,
                )
                rows, raw_tok = _evaluate_ranks(topology, prof, loop_count=lp)
                snapped = snap_context(raw_tok, prof, cap_ctx)
                eval_ctx = int(request.requested_ctx) if request.requested_ctx is not None else snapped
                return snapped, raw_tok, _allocs_for_ctx(rows, eval_ctx)

            if weights_bytes is not None:
                gib = float(weights_bytes) / GIB
                p_code = qwen4_profile_code or min(
                    profile_order,
                    key=lambda c: abs(float(q4_profiles[c]["weights_gib"]) - gib),
                )
                snapped, raw_tok, allocs = _eval_one(p_code, float(weights_bytes) / MIB)
                return p_code, snapped, raw_tok, allocs, tight_12

            if qwen4_profile_code is not None:
                p_code = qwen4_profile_code
                w_mib = float(q4_profiles[p_code]["weights_gib"]) * 1024.0
                snapped, raw_tok, allocs = _eval_one(p_code, w_mib)
                return p_code, snapped, raw_tok, allocs, tight_12

            # Auto select across P1..P4
            cands: List[Tuple[str, int, int, Tuple[RankAllocation, ...]]] = []
            for code in profile_order:
                w_mib = float(q4_profiles[code]["weights_gib"]) * 1024.0
                snapped, raw_tok, allocs = _eval_one(code, w_mib)
                if request.requested_ctx is not None:
                    if raw_tok >= int(request.requested_ctx):
                        cands.append((code, int(request.requested_ctx), raw_tok, allocs))
                elif snapped >= QWEN4_MIN_CONTEXT:
                    cands.append((code, snapped, raw_tok, allocs))
            if not cands:
                return None, 0, 0, (), tight_12
            if request.requested_ctx is not None:
                c0, ctx0, raw0, a0 = cands[0]
                return c0, ctx0, raw0, a0, tight_12
            pref = str(request.prefer or "balanced").strip().lower()
            if pref == "quality":
                good = [x for x in cands if x[1] >= 131_072]
                c0, ctx0, raw0, a0 = good[0] if good else cands[0]
                return c0, ctx0, raw0, a0, tight_12
            if pref in ("context", "speed"):
                best_ctx = max(x[1] for x in cands)
                c0, ctx0, raw0, a0 = next(x for x in cands if x[1] == best_ctx)
                return c0, ctx0, raw0, a0, tight_12
            by_code = {c: (c, ctx, raw, a) for c, ctx, raw, a in cands}
            p1_min = 1_048_576 if lp <= 3 else 524_288
            p2_min = 262_144 if lp <= 1 else 131_072
            if "P1" in by_code and by_code["P1"][1] >= p1_min:
                c0, ctx0, raw0, a0 = by_code["P1"]
            elif "P2" in by_code and by_code["P2"][1] >= p2_min:
                c0, ctx0, raw0, a0 = by_code["P2"]
            elif "P3" in by_code and by_code["P3"][1] >= QWEN4_MIN_CONTEXT:
                c0, ctx0, raw0, a0 = by_code["P3"]
            elif "P4" in by_code and by_code["P4"][1] >= QWEN4_MIN_CONTEXT:
                c0, ctx0, raw0, a0 = by_code["P4"]
            else:
                best_ctx = max(x[1] for x in cands)
                c0, ctx0, raw0, a0 = next(x for x in cands if x[1] == best_ctx)
            return c0, ctx0, raw0, a0, tight_12

        # 16 GB / 12 GB WDDM Auto-Draft cushion & fallback
        use_cushion = (
            request.draft_policy == "auto"
            and eff_drafter != "off"
            and worst.total_mib < AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB
        )
        cushion_mib = float(AUTO_DRAFT_16GB_CUSHION_MIB) if use_cushion else 0.0
        p_code, fit_ctx, raw_tok, allocs, tight_12 = _try_plan(eff_drafter, cushion_mib)

        req_unfit = (
            p_code is None
            or (request.requested_ctx is None and fit_ctx < QWEN4_MIN_CONTEXT)
            or (request.requested_ctx is not None and raw_tok < int(request.requested_ctx))
        )
        if req_unfit and request.draft_policy == "auto" and eff_drafter != "off":
            p_off, ctx_off, raw_off, allocs_off, tight_12 = _try_plan("off", 0.0)
            gpu_gb = 12 if worst.total_mib < 14500 else 16
            if use_cushion:
                notes.append(
                    f"note: disabled auto DFlash2 drafter ({eff_drafter}) on {gpu_gb} GB GPU to avoid shared-memory slowdown "
                    f"(pass --draft on to force)."
                )
            else:
                notes.append(
                    f"note: disabled auto DFlash2 drafter ({eff_drafter}) to fit in {worst.free_mib / 1024.0:.2f} GiB free VRAM "
                    f"(pass --draft on to force)."
                )
            eff_drafter = "off"
            p_code, fit_ctx, raw_tok, allocs = p_off, ctx_off, raw_off, allocs_off

        chosen_ctx = int(request.requested_ctx) if request.requested_ctx is not None else fit_ctx
        if request.requested_ctx is not None and raw_tok < chosen_ctx:
            warnings.append(
                f"warning: requested --max-ctx {chosen_ctx} exceeds safe budget ({fit_ctx}); trying anyway."
            )
        est_vram = max((a.weights_mib + a.fixed_mib + a.kv_mib + a.overhead_mib for a in allocs), default=0.0)
        return ResourcePlan(
            family="qwen4",
            max_ctx=chosen_ctx,
            tp=topology.tp,
            draft_enabled=eff_drafter != "off",
            draft_mode=eff_drafter,
            kv_mode=kv_name,
            ple=ple,
            profile_code=p_code or "",
            ranks=allocs,
            estimated_vram_mib=est_vram,
            vram_free_mib=float(worst.free_mib),
            tight_12gb=tight_12,
            warnings=tuple(warnings),
            notes=tuple(notes),
        )


__all__ = [
    "MIB",
    "GIB",
    "Vendor",
    "DetectSource",
    "FamilyId",
    "DEFAULT_RAM_AVAIL_RATIO",
    "AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB",
    "AUTO_DRAFT_16GB_CUSHION_MIB",
    "FAST_AUTO_CAPS",
    "FAST_AUTO_ROCM_PREFIXES",
    "PLE_AUTO",
    "PLE_FP8_PINNED",
    "PLE_Q4_PINNED",
    "PLE_MMAP",
    "PLE_VRAM",
    "PLE_MODE_NAMES",
    "KV_ROTG4",
    "KV_BF16",
    "DeviceInfo",
    "HostRamInfo",
    "DeviceTopology",
    "MemoryProfile",
    "PlanRequest",
    "PleTierPlan",
    "RankAllocation",
    "ResourcePlan",
    "detect_host_ram_os",
    "solve_ple_tier",
    "snap_context",
    "fit_raw_tokens",
    "vram_budget_fit",
    "choose_with_optional_head",
    "qwen4_normalize_loop_passes",
    "qwen4_loop_fixed_vram_mib",
    "qwen4_kv_bytes_per_token",
    "qwen4_runtime_and_margin_mib",
    "qwen4_ple_vram_mib",
    "qwen4_addon_vram_mib",
    "qwen4_memory_profile",
    "device_info_from_gpu_info",
    "single_device_topology",
    "ResourcePlanner",
]
