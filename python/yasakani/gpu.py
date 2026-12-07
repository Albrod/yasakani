# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""The GPU the engine runs on, and a context length that fits its memory.

Since 0.1.3 the engine library is built for the RTX 30, 40 and 50 series (compute capability 8.6, 8.9 and 12.x).  It has been tested and
tuned on the RTX 5090 only; on other cards it runs without that tuning, and its speed and operation are not guaranteed.

The engine reserves the key-value cache for the whole context when the model is opened.  On a card with less memory than the RTX 5090,
the default context of 262,144 tokens may not fit next to the model: Windows then keeps part of it in ordinary memory and generation
becomes several times slower, without an error.  :func:`plan_context` therefore picks, before the model is opened, the longest context
that fits the free GPU memory.  On cards with 30,000 MiB or more (the RTX 5090) it changes nothing: the context stays the model's own.

The numbers below were measured on the RTX 5090 with the released engine (Windows, CUDA context included); on smaller cards the fixed
part is expected to be a little smaller, so the rule errs on the safe side.  nvidia-smi is the only source: nothing here starts CUDA.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ._native import YasakaniError
from .models_catalog import build_gpu_projection
from .resource_plan import (
    DeviceInfo as _RpDeviceInfo,
    DeviceTopology as _RpDeviceTopology,
    MemoryProfile as _RpMemoryProfile,
    choose_with_optional_head as _rp_choose_with_optional_head,
    fit_raw_tokens as _rp_fit_raw_tokens,
    single_device_topology as _rp_single_topology,
    vram_budget_fit as _rp_vram_budget_fit,
)

_GPU_PROJ = build_gpu_projection()

MIB = 1 << 20
KV_BYTES_PER_TOKEN = _GPU_PROJ["KV_BYTES_PER_TOKEN"]                  # 4-bit RotG4 KV cache (default since 0.5.0): 17,408 B + 256 B position table & rounding per token
KV5_BYTES_PER_TOKEN = _GPU_PROJ["KV5_BYTES_PER_TOKEN"]                # alias of KV_BYTES_PER_TOKEN kept for compatibility (RotG4 replaced KV8 and KV5 in 0.5.0)
CONTEXT_STEP = _GPU_PROJ["CONTEXT_STEP"]                              # a chosen context is a multiple of this
MIN_CONTEXT = _GPU_PROJ["MIN_CONTEXT"]                                # below this the model is not opened
HEAD_OFF_BELOW = _GPU_PROJ["HEAD_OFF_BELOW"]                          # under this, the draft model's output head is left out to make room
MARGIN_MIB = _GPU_PROJ["MARGIN_MIB"]                                  # the desktop's drift, CUDA graphs, Qwen3.8 image input (at most about 84 MiB), rounding
OVERHEAD_MIB = dict(_GPU_PROJ["OVERHEAD_MIB"])                        # GPU memory above the three model files (0.5.0 RotG4 sink/local ring included)
QUALITY_WEIGHTS_MIB = _GPU_PROJ["QUALITY_WEIGHTS_MIB"]                # weights larger than this are counted with the overhead of the quality model (also the
                                                                      # max-quality model: after load it used 3,182 MiB more than the quality model on the
                                                                      # RTX 5090, and its weights file is 3,203 MiB larger)
FULL_CONTEXT_MIN_TOTAL_MIB = _GPU_PROJ["FULL_CONTEXT_MIN_TOTAL_MIB"]  # cards with this much memory keep the model's own context (as before 0.1.3)
YARN2_MAX_CTX = _GPU_PROJ["YARN2_MAX_CTX"]                            # experimental --yarn2 context limit (2x the model's native 262,144 tokens)
BIG_CARD_LOAD_EXTRA_MIB = _GPU_PROJ["BIG_CARD_LOAD_EXTRA_MIB"]        # extra load memory of runtime.py's 2048/8192 defaults over SMALL_CARD_ENV (about 0.6-0.7 GB)
# Cards with less than FULL_CONTEXT_MIN_TOTAL_MIB keep the prompt-reading sizes of 0.1.7: OVERHEAD_MIB was measured with them.  The
# larger defaults of runtime.py (2,048 rows per pass, 8,192 rows of layer work area) take about 0.6 to 0.7 GB more at load.
SMALL_CARD_ENV = {"YSKN_Q35_PMAX": "1024", "YSKN_Q35_LAYER_ROWS": "4096"}
COMPACT_WEIGHTS_MIB = _GPU_PROJ["COMPACT_WEIGHTS_MIB"]                # 12 GB-class compact weights (<= 8,400 MiB, e.g. qwen38_27b_12gb.yskn = 7,791 MiB)
COMPACT_MIN_TOTAL_MIB = _GPU_PROJ["COMPACT_MIN_TOTAL_MIB"]            # "12 GB": RTX 3060 / 4070 / 4070 SUPER / 4070 Ti / 5070 / A2000 12 GB (compact model only)
TIGHT_OVERHEAD_MIB = _GPU_PROJ["TIGHT_OVERHEAD_MIB"]                  # GPU memory above weights + draft with TIGHT_CARD_ENV and head off (0.5.0 RotG4 sidecars included)
# On a 12 GB-class card (< MIN_TOTAL_MIB) running a compact model (<= COMPACT_WEIGHTS_MIB), the engine drops its larger prefill/head
# scratch areas so 16K-32K RotG4 KV fits alongside the drafter without spilling into Windows shared memory.
TIGHT_CARD_ENV = {
    "YSKN_Q35_PMAX": "512",
    "YSKN_Q35_LAYER_ROWS": "0",
    "YSKN_Q35_PF_V2": "0",
    "YSKN_Q35_G6": "0",
    "YSKN_Q35_HEAD_W": "2",
    "YSKN_Q35_WANT": "256",
    "YSKN_ATX_SPLITS": "16",
    "YSKN_BDR_SHEAD_M": "0",
}
# --prefill (or YASAKANI_PREFILL): auto (the default) = the new, faster prompt reading on a card whose memory is known and at least
# FULL_CONTEXT_MIN_TOTAL_MIB (the card it is tested on); since 0.3.4 also on a card of AUTO_NEW_MIN_TOTAL_MIB or more when a context
# is given (--max-ctx) and the free memory left beside it is at least NEW_PREFILL_RESERVE_MIB (with the sizes of SMALL_CARD_ENV, as
# new); else the reading of 0.1.7 (auto never gives up context for it); new = the new reading on any card (under
# FULL_CONTEXT_MIN_TOTAL_MIB or of unknown memory with the sizes of SMALL_CARD_ENV); old = prompt reading and passes of 64 rows as in
# 0.1.7.  The engine reads YSKN_Q35_PF_V2=0 and then also keeps the sizes of 0.1.7; they are given here as well.
PREFILL_MODES = ("auto", "new", "old")
PREFILL_MODE_ENV = "YASAKANI_PREFILL"
OLD_PREFILL_ENV = dict(SMALL_CARD_ENV, YSKN_Q35_PF_V2="0")
NEW_PREFILL_AREA_MIB = _GPU_PROJ["NEW_PREFILL_AREA_MIB"]              # the work area the new prompt reading makes at the sizes of SMALL_CARD_ENV, at the first long
                                                                      # prompt, and keeps until the model is closed (the engine reports 607,322,112 B; measured on an
                                                                      # RTX 5090 shown as a 24 GB and a 16 GB card: +569 and +607 MiB at the peak)
NEW_PREFILL_SPARE_MIB = _GPU_PROJ["NEW_PREFILL_SPARE_MIB"]            # the engine makes that area only with this much to spare, else it reads prompts without it (slower, same output)
NEW_PREFILL_CUDA_GAP_MIB = _GPU_PROJ["NEW_PREFILL_CUDA_GAP_MIB"]      # CUDA reported this much less free memory than nvidia-smi on the PC of the measurements (the
                                                                      # RTX 5090, Windows 11); the engine asks CUDA, the planners ask nvidia-smi
NEW_PREFILL_RESERVE_MIB = _GPU_PROJ["NEW_PREFILL_RESERVE_MIB"]        # what the planners leave free for it: area + spare + gap - MARGIN_MIB, and about 100 MiB of room
AUTO_NEW_MIN_TOTAL_MIB = _GPU_PROJ["AUTO_NEW_MIN_TOTAL_MIB"]          # 0.3.4: "24 GB" cards, where auto takes the new reading beside a given context that leaves
                                                                      # NEW_PREFILL_RESERVE_MIB free (a user's RTX 3090 Ti, 24,563 MiB, --max-ctx 40,960 to 131,072:
                                                                      # 1.39-1.40x as fast, the same self-check numbers; at 262,144 the engine found no room, #24)
# --edit-copy (or YASAKANI_EDIT_COPY): on | off, passed to the engine as YSKN_EDIT_COPY=1 / 0.  EDIT_COPY_DEFAULT is the default when
# neither is given; changing it is all it takes to change the default.
EDIT_COPY_MODES = ("on", "off")
EDIT_COPY_ENV = "YASAKANI_EDIT_COPY"
EDIT_COPY_DEFAULT = "on"
MIN_TOTAL_MIB = _GPU_PROJ["MIN_TOTAL_MIB"]                            # "16 GB": the smallest cards the released models fit on (fastest model only)
QUALITY_MIN_TOTAL_MIB = _GPU_PROJ["QUALITY_MIN_TOTAL_MIB"]            # "24 GB": the quality and the max-quality model need this much
LINUX_EXTRA_MARGIN_MIB = _GPU_PROJ["LINUX_EXTRA_MARGIN_MIB"]          # extra driver/compositor safety margin on Linux GPUs under QUALITY_MIN_TOTAL_MIB (issue #37)
GEMMA4_KV_BYTES_PER_TOKEN = _GPU_PROJ["GEMMA4_KV_BYTES_PER_TOKEN"]    # Gemma 4 31B global RotG4 4-bit KV (0.5.0): 10 layers x 2 (K,V) x 4 heads x 272 B + 256 B pos table
GEMMA4_OVERHEAD_MIB = _GPU_PROJ["GEMMA4_OVERHEAD_MIB"]                # 50 sliding-window layers (1,600 MiB fixed) + RotG4 sink/local ring (88 MiB) + scratch/graphs/drafter (~2,600 MiB)
HEAD_SLOWER = "about 3%"                                              # each pass without the output head, measured on the RTX 5090
# serve --parallel N (experimental): the carrier and every one of the N stream slots hold the KV of a whole context
POSITION_TABLE_BYTES = _GPU_PROJ["POSITION_TABLE_BYTES"]              # the carrier's position table per token of context (the rest of KV_BYTES_PER_TOKEN is its KV)
SLOT_ALLOC_MIB = _GPU_PROJ["SLOT_ALLOC_MIB"]                          # one slot takes this much more than the engine counts (yskn_ms_info): the driver rounds the
                                                                      # slot's many buffers up (measured 32 to 48 MiB per slot on the RTX 5090)
SLOT_MIB = _GPU_PROJ["SLOT_MIB"]                                      # one slot besides its KV (recurrent states, histories, RotG4 sink/ring, drafter memory): 256.8 MiB + SLOT_ALLOC_MIB, rounded up
PARALLEL_MAX = _GPU_PROJ["PARALLEL_MAX"]                              # stream slots at most (the engine's limit)
FAST_AUTO_CAPS = _GPU_PROJ["FAST_AUTO_CAPS"]                          # NVIDIA compute capabilities with fast-path auto enabled (including Spark sm_121)
FAST_AUTO_ROCM_PREFIXES = _GPU_PROJ["FAST_AUTO_ROCM_PREFIXES"]        # AMD ROCm Wave32 targets with fast-path auto enabled

QUERY_FIELDS = ("index", "uuid", "name", "compute_cap", "memory.total", "memory.used", "driver_version")
_TESTED = re.compile(r"(^|\s)RTX 5090$")


@dataclass(frozen=True)
class GpuInfo:
    """One row of nvidia-smi (or rocm-smi / amd-smi on AMD ROCm).  Values that could not be read are None."""
    index: int
    name: str
    uuid: Optional[str] = None
    compute_cap: Optional[Tuple[int, int]] = None
    total_mib: Optional[int] = None
    used_mib: Optional[int] = None
    driver: Optional[str] = None
    rocm_arch: Optional[str] = None
    vulkan_driver: Optional[str] = None

    @property
    def free_mib(self) -> Optional[int]:
        if self.total_mib is None or self.used_mib is None:
            return None
        return max(0, self.total_mib - self.used_mib)

    @property
    def tested(self) -> bool:
        """The card everything is tested and tuned on: the NVIDIA GeForce RTX 5090 (32 GB)."""
        return bool(_TESTED.search(self.name.strip())) and self.compute_cap in (None, (12, 0))

    @property
    def is_rocm(self) -> bool:
        """True when this GPU was discovered via AMD ROCm (rocm-smi / amd-smi / Linux DRM sysfs)."""
        return bool(self.rocm_arch) or (isinstance(self.driver, str) and self.driver.strip().lower().startswith("rocm"))

    @property
    def is_vulkan(self) -> bool:
        """True when this GPU was discovered via Vulkan (vulkaninfo / HK_SYSMEM)."""
        return bool(self.vulkan_driver) or (isinstance(self.driver, str) and self.driver.strip().lower().startswith("vulkan"))

    @property
    def is_v100(self) -> bool:
        """True for NVIDIA Tesla V100 (Volta, compute capability 7.0)."""
        return self.compute_cap == (7, 0) or ("v100" in self.name.lower())

    @property
    def is_spark(self) -> bool:
        """True for NVIDIA DGX Spark / GB10 (compute capability 12.1)."""
        return (not self.is_rocm) and self.compute_cap == (12, 1)

    @property
    def backend(self) -> str:
        if self.is_vulkan:
            return "vulkan"
        return "rocm" if self.is_rocm else "cuda"

    @property
    def cc_text(self) -> str:
        return "%d.%d" % self.compute_cap if self.compute_cap else "?"

    @property
    def arch_label(self) -> str:
        if self.is_vulkan:
            return ("Vulkan %s" % self.vulkan_driver) if self.vulkan_driver else "Vulkan"
        if self.is_rocm:
            return ("ROCm %s" % self.rocm_arch) if self.rocm_arch else "ROCm"
        return "compute capability %s" % self.cc_text

    @property
    def arch(self) -> str:
        """"ok" (7.0 Volta, 8.6 to 8.9, 12.x), "old" (below 8.6 except 7.0), "no-code" (9.x to 11.x, 13+)
        or "unknown" (nvidia-smi did not tell / AMD ROCm)."""
        cc = self.compute_cap
        if cc is None:
            return "unknown"
        if cc == (7, 0):
            return "ok"
        if cc < (8, 6):
            return "old"
        if cc < (9, 0) or cc[0] == 12:
            return "ok"
        return "no-code"


def smi_path(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The nvidia-smi to ask.  ``YASAKANI_NVIDIA_SMI`` names another one; set to ``none`` (or empty) nothing is asked."""
    env = os.environ if environ is None else environ
    if "YASAKANI_NVIDIA_SMI" in env:
        p = env["YASAKANI_NVIDIA_SMI"].strip()
        return p if p and p.lower() != "none" else None
    return shutil.which("nvidia-smi")


def _value(s: str) -> Optional[str]:
    s = s.strip()
    return None if (not s or s.startswith("[") or s.upper() == "N/A") else s


def _int(s: Optional[str]) -> Optional[int]:
    try:
        return int(round(float(s))) if s is not None else None
    except ValueError:
        return None


def _cc(s: Optional[str]) -> Optional[Tuple[int, int]]:
    m = re.fullmatch(r"(\d+)\.(\d+)", s or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse(text: str, fields: Sequence[str] = QUERY_FIELDS) -> List[GpuInfo]:
    """The output of ``nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits`` -> one GpuInfo per line.  Lines that do not
    have one value per field (an error text, "No devices were found") are skipped."""
    out = []
    for n, line in enumerate(ln for ln in text.splitlines() if ln.strip()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(fields):
            continue
        v = dict(zip(fields, parts))
        name = _value(v.get("name", "")) or ""
        index = _int(_value(v.get("index", ""))) if "index" in v else n
        if not name or index is None:
            continue
        out.append(GpuInfo(index=index, name=name, uuid=_value(v.get("uuid", "")), compute_cap=_cc(_value(v.get("compute_cap", ""))),
                           total_mib=_int(_value(v.get("memory.total", ""))), used_mib=_int(_value(v.get("memory.used", ""))),
                           driver=_value(v.get("driver_version", ""))))
    return out


_GFX_RE = re.compile(r"\b(gfx[0-9a-f]{3,5})\b", re.IGNORECASE)


def infer_rocm_arch(name: Optional[str], hint: Optional[str] = None) -> Optional[str]:
    """Extract or infer AMD ROCm GFX target (e.g. ``gfx1201``, ``gfx1100``, ``gfx90a``, ``gfx942``)."""
    for raw in (hint, name):
        if not raw:
            continue
        m = _GFX_RE.search(str(raw))
        if m:
            return m.group(1).lower()
    low = (name or "").lower()
    if any(k in low for k in ("rx 9070", "rx 9060", "r9700", "rdna 4", "rdna4", "navi 48")):
        return "gfx1201"
    if any(k in low for k in ("rx 7900", "w7900", "navi 31", "rdna 3", "rdna3")):
        return "gfx1100"
    if any(k in low for k in ("rx 7800", "rx 7700", "w7800", "navi 32")):
        return "gfx1101"
    if any(k in low for k in ("rx 7600", "w7600", "navi 33")):
        return "gfx1102"
    if any(k in low for k in ("mi300", "mi308", "mi325")):
        return "gfx942"
    if any(k in low for k in ("mi250", "mi210", "mi200")):
        return "gfx90a"
    return None


def _mem_to_mib(val: object, unit: Optional[str] = None) -> Optional[int]:
    """Convert a numeric memory quantity in B / KiB / MB / MiB / GB / GiB to integer MiB."""
    if isinstance(val, dict):
        return _mem_to_mib(val.get("value"), val.get("unit"))
    if val is None or isinstance(val, bool):
        return None
    s = _value(str(val))
    if s is None:
        return None
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)", s)
    if not m:
        return None
    num = float(m.group(1))
    u = (unit or m.group(2) or "").strip().lower()
    if u in ("", "mb", "mib"):
        return int(round(num))
    if u in ("b", "byte", "bytes"):
        return int(num // MIB)
    if u in ("kb", "kib"):
        return int(round(num / 1024.0))
    if u in ("gb", "gib"):
        return int(round(num * 1024.0))
    return int(round(num))


def rocm_smi_path(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The rocm-smi binary on Linux/ROCm systems.  ``YASAKANI_ROCM_SMI=none`` disables it."""
    env = os.environ if environ is None else environ
    if "YASAKANI_ROCM_SMI" in env:
        p = env["YASAKANI_ROCM_SMI"].strip()
        return p if p and p.lower() != "none" else None
    p = shutil.which("rocm-smi")
    if p:
        return p
    if os.path.isfile("/opt/rocm/bin/rocm-smi"):
        return "/opt/rocm/bin/rocm-smi"
    return None


def amd_smi_path(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The amd-smi binary on modern Linux/ROCm 6+ systems.  ``YASAKANI_AMD_SMI=none`` disables it."""
    env = os.environ if environ is None else environ
    if "YASAKANI_AMD_SMI" in env:
        p = env["YASAKANI_AMD_SMI"].strip()
        return p if p and p.lower() != "none" else None
    p = shutil.which("amd-smi")
    if p:
        return p
    if os.path.isfile("/opt/rocm/bin/amd-smi"):
        return "/opt/rocm/bin/amd-smi"
    return None


def parse_rocm_smi_json(text: str) -> List[GpuInfo]:
    """Parse ``rocm-smi --showproductname --showmeminfo vram --json`` -> list of GpuInfo (VRAM in MiB + GFX arch)."""
    import json
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(raw, dict):
        return []
    cards: List[Tuple[int, dict]] = []
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        m = re.fullmatch(r"card(\d+)", str(k).strip().lower())
        if m:
            cards.append((int(m.group(1)), v))
    cards.sort(key=lambda item: item[0])
    out: List[GpuInfo] = []
    for idx, info in cards:
        name = (
            _value(str(info.get("Card Series") or ""))
            or _value(str(info.get("Card Model") or ""))
            or _value(str(info.get("Card series") or ""))
            or _value(str(info.get("Market Name") or ""))
            or ("AMD Radeon GPU %d" % idx)
        )
        tot_b = _int(_value(str(info.get("VRAM Total Memory (B)") or "")))
        used_b = _int(_value(str(info.get("VRAM Total Used Memory (B)") or "")))
        total_mib = (tot_b // MIB) if (tot_b is not None and tot_b > 0) else None
        used_mib = (used_b // MIB) if (used_b is not None and used_b >= 0) else None
        if total_mib is None:
            for k_tot in ("VRAM Total Memory (MiB)", "VRAM Total Memory (MB)", "VRAM Total"):
                if info.get(k_tot) is not None:
                    total_mib = _mem_to_mib(info.get(k_tot), "MiB")
                    if total_mib is not None:
                        break
        if used_mib is None:
            for k_used in ("VRAM Total Used Memory (MiB)", "VRAM Total Used Memory (MB)", "VRAM Used"):
                if info.get(k_used) is not None:
                    used_mib = _mem_to_mib(info.get(k_used), "MiB")
                    if used_mib is not None:
                        break
        arch_hint = (
            _value(str(info.get("GFX Version") or ""))
            or _value(str(info.get("Target Graphics Version") or ""))
            or _value(str(info.get("gfx_version") or ""))
            or _value(str(info.get("Architecture") or ""))
            or _value(str(info.get("Card SKU") or ""))
        )
        rocm_arch = infer_rocm_arch(name, arch_hint)
        uid = _value(str(info.get("Unique ID") or info.get("UUID") or ""))
        out.append(GpuInfo(index=idx, name=name, uuid=uid, compute_cap=None,
                           total_mib=total_mib, used_mib=used_mib, driver="ROCm", rocm_arch=rocm_arch))
    return out


def parse_amd_smi_json(text: str) -> List[GpuInfo]:
    """Parse ``amd-smi static --asic --vram --json`` / ``amd-smi list --json`` / ``amd-smi monitor`` JSON outputs."""
    import json
    try:
        raw = json.loads(text)
    except (ValueError, TypeError):
        return []
    entries: List[dict] = []
    if isinstance(raw, list):
        entries = [e for e in raw if isinstance(e, dict)]
    elif isinstance(raw, dict):
        if isinstance(raw.get("gpu_data"), list):
            entries = [e for e in raw["gpu_data"] if isinstance(e, dict)]
        elif isinstance(raw.get("gpus"), list):
            entries = [e for e in raw["gpus"] if isinstance(e, dict)]
        else:
            for k, v in sorted(raw.items()):
                if isinstance(v, dict) and re.fullmatch(r"(?:gpu|card)\d+", str(k).strip().lower()):
                    item = dict(v)
                    if "gpu" not in item:
                        item["gpu"] = int(re.sub(r"[^0-9]", "", str(k)) or "0")
                    entries.append(item)
    out: List[GpuInfo] = []
    for n, item in enumerate(entries):
        idx = _int(_value(str(item.get("gpu") if item.get("gpu") is not None else item.get("index", n))))
        if idx is None:
            idx = n
        asic = item.get("asic") if isinstance(item.get("asic"), dict) else {}
        vram = item.get("vram") if isinstance(item.get("vram"), dict) else {}
        mem = item.get("mem_usage") if isinstance(item.get("mem_usage"), dict) else {}
        name = (
            _value(str(asic.get("market_name") or ""))
            or _value(str(asic.get("asic_name") or ""))
            or _value(str(item.get("market_name") or ""))
            or _value(str(item.get("name") or ""))
            or ("AMD Radeon GPU %d" % idx)
        )
        arch_hint = (
            _value(str(asic.get("target_graphics_version") or ""))
            or _value(str(asic.get("gfx_target_version") or ""))
            or _value(str(item.get("target_graphics_version") or ""))
            or _value(str(item.get("gfx_target_version") or ""))
            or _value(str(item.get("gfx_version") or ""))
        )
        rocm_arch = infer_rocm_arch(name, arch_hint)
        total_mib = (
            _mem_to_mib(vram.get("size"))
            or _mem_to_mib(mem.get("total_vram"))
            or _mem_to_mib(item.get("vram_total_mb"), "MiB")
            or _mem_to_mib(item.get("vram_total_bytes"), "B")
        )
        used_mib = _mem_to_mib(vram.get("used"))
        if used_mib is None:
            used_mib = _mem_to_mib(mem.get("used_vram"))
        if used_mib is None:
            used_mib = _mem_to_mib(item.get("vram_used_mb"), "MiB")
        if used_mib is None:
            used_mib = _mem_to_mib(item.get("vram_used_bytes"), "B")
        if total_mib is not None and total_mib <= 0:
            total_mib = None
        if used_mib is not None and used_mib < 0:
            used_mib = None
        uid = _value(str(item.get("uuid") or asic.get("asic_serial") or ""))
        out.append(GpuInfo(index=idx, name=name, uuid=uid, compute_cap=None,
                           total_mib=total_mib, used_mib=used_mib, driver="ROCm", rocm_arch=rocm_arch))
    out.sort(key=lambda g: g.index)
    return out


def query_amd_smi(environ: Optional[Mapping[str, str]] = None, run: Callable = subprocess.run,
                  timeout: float = 15) -> Optional[List[GpuInfo]]:
    """Query AMD GPUs via amd-smi (ROCm 6+) when nvidia-smi/rocm-smi is unavailable."""
    exe = amd_smi_path(environ)
    if not exe:
        return None
    for args in (
        [exe, "static", "--asic", "--vram", "--json"],
        [exe, "list", "--json"],
    ):
        try:
            r = run(args, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        if r.returncode == 0:
            gpus = parse_amd_smi_json(r.stdout or "")
            if gpus:
                # Best-effort live used VRAM merge from `amd-smi monitor -v --json` when static omitted used_mib.
                if any(g.used_mib is None for g in gpus):
                    try:
                        rm = run([exe, "monitor", "-v", "--json"], capture_output=True, text=True, timeout=timeout)
                        if rm.returncode == 0:
                            mon = {m.index: m.used_mib for m in parse_amd_smi_json(rm.stdout or "") if m.used_mib is not None}
                            gpus = [
                                replace(g, used_mib=mon.get(g.index, g.used_mib))
                                if g.used_mib is None else g
                                for g in gpus
                            ]
                    except (OSError, subprocess.SubprocessError, ValueError):
                        pass
                return gpus
    return None


_AMD_PCI_DEVICES: Dict[str, Tuple[str, str]] = {
    "0x7550": ("AMD Radeon RX 9070", "gfx1201"),
    "0x7551": ("AMD Radeon AI PRO R9700", "gfx1201"),
    "0x7590": ("AMD Radeon RX 9060 XT", "gfx1200"),
    "0x744c": ("AMD Radeon RX 7900 Series", "gfx1100"),
    "0x7448": ("AMD Radeon PRO W7900", "gfx1100"),
    "0x744a": ("AMD Radeon PRO W7800", "gfx1100"),
    "0x747e": ("AMD Radeon RX 7800 XT", "gfx1101"),
    "0x7480": ("AMD Radeon RX 7600", "gfx1102"),
    "0x74a0": ("AMD Instinct MI300A", "gfx942"),
    "0x74a1": ("AMD Instinct MI300X", "gfx942"),
    "0x74a5": ("AMD Instinct MI325X", "gfx942"),
    "0x7408": ("AMD Instinct MI250X", "gfx90a"),
    "0x740c": ("AMD Instinct MI250", "gfx90a"),
    "0x740f": ("AMD Instinct MI210", "gfx90a"),
}


def rocm_sysfs_root(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Linux DRM sysfs root for offline AMD GPU fallback.  ``YASAKANI_ROCM_SYSFS=none`` disables it."""
    env = os.environ if environ is None else environ
    if "YASAKANI_ROCM_SYSFS" in env:
        p = env["YASAKANI_ROCM_SYSFS"].strip()
        return p if p and p.lower() != "none" else None
    return "/sys/class/drm"


def _read_sysfs_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return None


def _parse_sysfs_uevent(text: Optional[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not text:
        return out
    for ln in text.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            k = k.strip()
            if k:
                out[k] = v.strip()
    return out


def query_rocm_sysfs(environ: Optional[Mapping[str, str]] = None,
                     drm_root: Optional[str] = None) -> Optional[List[GpuInfo]]:
    """Read-only Linux ``/sys/class/drm/card*/device/`` fallback for AMD GPUs when rocm-smi and amd-smi are absent."""
    root = drm_root if drm_root is not None else rocm_sysfs_root(environ)
    if not root or not os.path.isdir(root):
        return None
    try:
        names = os.listdir(root)
    except OSError:
        return None
    cards: List[Tuple[int, str]] = []
    for entry in names:
        m = re.fullmatch(r"card(\d+)", entry)
        if m:
            cards.append((int(m.group(1)), os.path.join(root, entry, "device")))
    cards.sort(key=lambda item: item[0])
    out: List[GpuInfo] = []
    for idx, dev_dir in cards:
        vendor = (_read_sysfs_text(os.path.join(dev_dir, "vendor")) or "").lower()
        if vendor != "0x1002":
            continue
        uevent = _parse_sysfs_uevent(_read_sysfs_text(os.path.join(dev_dir, "uevent")))
        tot_b = _int(_value(_read_sysfs_text(os.path.join(dev_dir, "mem_info_vram_total")) or ""))
        used_b = _int(_value(_read_sysfs_text(os.path.join(dev_dir, "mem_info_vram_used")) or ""))
        driver_name = (uevent.get("DRIVER") or "").lower()
        if tot_b is None and driver_name != "amdgpu":
            continue
        total_mib = (tot_b // MIB) if (tot_b is not None and tot_b > 0) else None
        used_mib = (used_b // MIB) if (used_b is not None and used_b >= 0) else None

        dev_id = (_read_sysfs_text(os.path.join(dev_dir, "device")) or "").lower()
        if not dev_id:
            pci_id = uevent.get("PCI_ID") or ""
            if ":" in pci_id:
                _, raw_did = pci_id.split(":", 1)
                raw_did = raw_did.strip().lower()
                if raw_did:
                    dev_id = raw_did if raw_did.startswith("0x") else ("0x" + raw_did)
        known_name, known_arch = _AMD_PCI_DEVICES.get(dev_id, (None, None))
        if dev_id == "0x7550" and total_mib is not None and total_mib >= 28000:
            known_name = "AMD Radeon AI PRO R9700"

        product = _value(_read_sysfs_text(os.path.join(dev_dir, "product_name")) or "")
        name = product or known_name or (("AMD Radeon GPU (%s)" % dev_id) if dev_id else ("AMD Radeon GPU %d" % idx))
        arch_hint = (
            _value(_read_sysfs_text(os.path.join(dev_dir, "gfx_target_version")) or "")
            or known_arch
            or uevent.get("PCI_ID")
        )
        rocm_arch = infer_rocm_arch(name, arch_hint)
        uid = _value(_read_sysfs_text(os.path.join(dev_dir, "unique_id")) or "")
        out.append(GpuInfo(index=idx, name=name, uuid=uid, compute_cap=None,
                           total_mib=total_mib, used_mib=used_mib, driver="ROCm", rocm_arch=rocm_arch))
    return out or None


def query_rocm(environ: Optional[Mapping[str, str]] = None, run: Callable = subprocess.run,
               timeout: float = 15) -> Optional[List[GpuInfo]]:
    """Query AMD Radeon / Instinct GPUs via rocm-smi, amd-smi, or Linux DRM sysfs when nvidia-smi is unavailable."""
    exe = rocm_smi_path(environ)
    if exe:
        try:
            r = run([exe, "--showproductname", "--showmeminfo", "vram", "--json"],
                    capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError, ValueError):
            r = None
        if r is not None and r.returncode == 0:
            gpus = parse_rocm_smi_json(r.stdout or "")
            if gpus:
                return gpus
    gpus = query_amd_smi(environ, run=run, timeout=timeout)
    if gpus:
        return gpus
    return query_rocm_sysfs(environ)


def vulkaninfo_path(environ: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """The vulkaninfo binary for Vulkan GPU discovery.  ``YASAKANI_VULKANINFO=none`` disables it."""
    env = os.environ if environ is None else environ
    if "YASAKANI_VULKANINFO" in env:
        p = env["YASAKANI_VULKANINFO"].strip()
        return p if p and p.lower() != "none" else None
    return shutil.which("vulkaninfo")


def _parse_hk_sysmem_mib(environ: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """Parse Honeykrisp ``HK_SYSMEM`` strictly as raw integer bytes (Mesa uses ``strtoull``)."""
    env = os.environ if environ is None else environ
    raw = (env.get("HK_SYSMEM") or "").strip()
    if not raw or not raw.isdigit():
        return None
    val_bytes = int(raw)
    if val_bytes < 256 * MIB:
        return None
    return int(val_bytes // MIB)


def parse_vulkaninfo(text: str, environ: Optional[Mapping[str, str]] = None) -> List[GpuInfo]:
    """Parse ``vulkaninfo`` text into Vulkan :class:`GpuInfo` entries (excluding software CPU rasterizers like llvmpipe)."""
    hk_mib = _parse_hk_sysmem_mib(environ)
    blocks = re.split(r"(?m)^\s*GPU(\d+):\s*$", text or "")
    entries: List[Tuple[int, str]] = []
    if len(blocks) >= 3:
        for i in range(1, len(blocks) - 1, 2):
            entries.append((int(blocks[i]), blocks[i + 1]))
    elif (text or "").strip():
        entries.append((0, text))

    heap_sizes_by_gpu: Dict[int, List[int]] = {}
    cur_gpu = 0
    in_heap = False
    cur_size: Optional[int] = None
    for raw_ln in (text or "").splitlines():
        m_gpu = re.match(r"^\s*GPU(\d+):", raw_ln)
        if m_gpu:
            cur_gpu = int(m_gpu.group(1))
            in_heap = False
            cur_size = None
            continue
        if re.match(r"^\s*memoryHeaps\[\d+\]:", raw_ln):
            in_heap = True
            cur_size = None
            continue
        if in_heap:
            m_sz = re.search(r"\bsize\s*=\s*(\d+)", raw_ln)
            if m_sz:
                cur_size = int(m_sz.group(1))
            elif "MEMORY_HEAP_DEVICE_LOCAL_BIT" in raw_ln and cur_size is not None:
                heap_sizes_by_gpu.setdefault(cur_gpu, []).append(cur_size)
                cur_size = None
            elif re.match(r"^\s*memoryTypes:", raw_ln):
                in_heap = False
                cur_size = None

    by_idx: Dict[int, GpuInfo] = {}
    is_cpu_by_idx: Dict[int, bool] = {}
    for idx, blk in entries:
        m_name = re.search(r"^\s*deviceName\s*=\s*(.+?)\s*$", blk, re.MULTILINE)
        if not m_name:
            continue
        name = m_name.group(1).strip()
        m_type = re.search(r"^\s*deviceType\s*=\s*(\S+)", blk, re.MULTILINE)
        m_drv = re.search(r"^\s*driverName\s*=\s*(.+?)\s*$", blk, re.MULTILINE)
        m_info = re.search(r"^\s*driverInfo\s*=\s*(.+?)\s*$", blk, re.MULTILINE)
        drv_name = m_drv.group(1).strip() if m_drv else "Vulkan"
        drv_info = m_info.group(1).strip() if m_info else ""
        drv_full = ("Vulkan %s (%s)" % (drv_name, drv_info)) if drv_info else ("Vulkan %s" % drv_name)
        low_name = name.lower()
        low_drv = drv_name.lower()
        is_cpu = bool(m_type and "CPU" in m_type.group(1).upper()) or any(
            sw in low_name or sw in low_drv
            for sw in ("llvmpipe", "lavapipe", "swiftshader", "softpipe")
        )
        is_cpu_by_idx[idx] = is_cpu_by_idx.get(idx, False) or is_cpu

        heaps = heap_sizes_by_gpu.get(idx, [])
        total_mib = int(max(heaps) // MIB) if heaps else None
        if hk_mib is not None and ("honeykrisp" in low_drv or "apple" in low_name):
            if total_mib is None or hk_mib > total_mib:
                total_mib = hk_mib
        prev = by_idx.get(idx)
        if prev is None or (prev.total_mib is None and total_mib is not None):
            by_idx[idx] = GpuInfo(
                index=idx,
                name=name,
                uuid=None,
                compute_cap=None,
                total_mib=total_mib,
                used_mib=None,
                driver=drv_full,
                rocm_arch=None,
                vulkan_driver=drv_name,
            )

    return [g for i, g in sorted(by_idx.items()) if not is_cpu_by_idx.get(i, False)]


def query_vulkan(environ: Optional[Mapping[str, str]] = None, run: Callable = subprocess.run,
                 timeout: float = 15) -> Optional[List[GpuInfo]]:
    """Query Vulkan GPU devices via ``vulkaninfo`` (falling back to ``HK_SYSMEM`` raw bytes when set)."""
    env = os.environ if environ is None else environ
    exe = vulkaninfo_path(env)
    if "YASAKANI_VULKANINFO" in env and not exe:
        return None
    if exe:
        run_env = dict(os.environ)
        run_env.update({k: str(v) for k, v in env.items()})
        try:
            r = run([exe], capture_output=True, text=True, timeout=timeout, env=run_env)
        except TypeError:
            try:
                r = run([exe], capture_output=True, text=True, timeout=timeout)
            except (OSError, subprocess.SubprocessError, ValueError):
                r = None
        except (OSError, subprocess.SubprocessError, ValueError):
            r = None
        if r is not None and r.returncode == 0:
            gpus = parse_vulkaninfo(r.stdout or "", environ=env)
            if gpus:
                return gpus
    hk_mib = _parse_hk_sysmem_mib(env)
    if hk_mib is not None:
        return [GpuInfo(index=0, name="Vulkan GPU (HK_SYSMEM)", uuid=None, compute_cap=None,
                        total_mib=hk_mib, used_mib=None, driver="Vulkan Honeykrisp",
                        rocm_arch=None, vulkan_driver="Honeykrisp")]
    return None


def query(environ: Optional[Mapping[str, str]] = None, run: Callable = subprocess.run, timeout: float = 15) -> Optional[List[GpuInfo]]:
    """Every GPU nvidia-smi (or rocm-smi / amd-smi / DRM sysfs on AMD ROCm systems) lists, or None when none can be asked."""
    env = os.environ if environ is None else environ
    exe = smi_path(env)
    if exe:
        for fields in (QUERY_FIELDS, tuple(f for f in QUERY_FIELDS if f != "compute_cap")):
            try:
                r = run([exe, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"], capture_output=True, text=True,
                        timeout=timeout)
            except (OSError, subprocess.SubprocessError, ValueError):
                break
            if r.returncode == 0:
                gpus = parse(r.stdout or "", fields)
                if gpus:
                    return gpus
                break
    # Honor explicit YASAKANI_NVIDIA_SMI=none (used by tests to disable GPU discovery) unless a specific ROCm/Vulkan backend is enabled.
    def _opt_enabled(key: str) -> bool:
        val = (env.get(key) or "").strip()
        return bool(val) and val.lower() != "none"

    nv_disabled = "YASAKANI_NVIDIA_SMI" in env and not exe
    if not nv_disabled or _opt_enabled("YASAKANI_ROCM_SMI") or _opt_enabled("YASAKANI_AMD_SMI") or _opt_enabled("YASAKANI_ROCM_SYSFS"):
        rocm = query_rocm(env, run=run, timeout=timeout)
        if rocm:
            return rocm
    if not nv_disabled or _opt_enabled("YASAKANI_VULKANINFO") or _opt_enabled("HK_SYSMEM"):
        return query_vulkan(env, run=run, timeout=timeout)
    return None


@dataclass
class Detected:
    """What is known about the GPU the engine will use.  ``candidates`` has one entry when it is known which GPU that is, several when
    the PC has more than one and CUDA's numbering cannot be matched with nvidia-smi's, and none when nothing is known.  ``numbered`` is
    True when CUDA's device numbers are nvidia-smi's indexes (one GPU, or PCI bus order without ``CUDA_VISIBLE_DEVICES``)."""
    gpus: List[GpuInfo] = field(default_factory=list)
    candidates: List[GpuInfo] = field(default_factory=list)
    device: int = 0
    numbered: bool = False

    @property
    def gpu(self) -> Optional[GpuInfo]:
        return self.candidates[0] if len(self.candidates) == 1 else None

    @property
    def known(self) -> bool:
        return bool(self.candidates)

    @property
    def tested(self) -> bool:
        return bool(self.candidates) and all(g.tested for g in self.candidates)

    @property
    def untested(self) -> bool:
        """True only when the GPU is known and it is not the RTX 5090 (unknown is not "untested")."""
        return bool(self.candidates) and not self.tested

    def worst(self) -> Optional[GpuInfo]:
        """The GPU itself, or for several candidates the smallest memory and the least free memory of them."""
        if not self.candidates:
            return None
        if len(self.candidates) == 1:
            return self.candidates[0]
        totals = [g.total_mib for g in self.candidates]
        frees = [g.free_mib for g in self.candidates]
        if None in totals or None in frees:
            return None
        caps = [g.compute_cap for g in self.candidates if g.compute_cap]
        rocm_arches = sorted({g.rocm_arch for g in self.candidates if g.rocm_arch})
        t, f = min(totals), min(frees)
        return replace(self.candidates[0], name="the smallest of %d GPUs" % len(self.candidates), uuid=None, total_mib=t,
                       used_mib=t - f, compute_cap=min(caps) if caps else None,
                       rocm_arch=rocm_arches[0] if len(rocm_arches) == 1 else None)


def _pci_order(env: Mapping[str, str]) -> bool:
    return (env.get("CUDA_DEVICE_ORDER") or "").strip().upper() == "PCI_BUS_ID"


def has_uuid(g: Optional[GpuInfo]) -> bool:
    """True when nvidia-smi gave the GPU's UUID (``GPU-...``), the name ``CUDA_VISIBLE_DEVICES`` is set to (:func:`visible_only`)."""
    return g is not None and bool(g.uuid) and g.uuid.upper().startswith("GPU-")


def _is_rocm_gpus(gpus: Sequence[GpuInfo]) -> bool:
    return bool(gpus) and all(g.is_rocm for g in gpus)


def _is_vulkan_gpus(gpus: Sequence[GpuInfo]) -> bool:
    return bool(gpus) and all(g.is_vulkan for g in gpus)


def _rocm_visible(gpus: Sequence[GpuInfo], env: Mapping[str, str]) -> List[GpuInfo]:
    """Resolve ROCm/HIP visible GPUs honoring ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES, including non-contiguous card indices."""
    vis = list(gpus)
    for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        if var not in env:
            continue
        entries = [e.strip() for e in (env.get(var) or "").split(",") if e.strip()]
        nxt: List[GpuInfo] = []
        for e in entries:
            if e.isdigit():
                idx = int(e)
                if 0 <= idx < len(vis):
                    nxt.append(vis[idx])
                else:
                    m = [g for g in vis if g.index == idx]
                    if len(m) == 1:
                        nxt.append(m[0])
            elif e.upper().startswith("GPU-"):
                m = [g for g in vis if g.uuid and g.uuid.lower().startswith(e.lower())]
                if len(m) == 1:
                    nxt.append(m[0])
        vis = nxt
    return vis


def numbering(environ: Optional[Mapping[str, str]] = None, gpus: Optional[Sequence[GpuInfo]] = None) -> str:
    """How ``--device`` relates to nvidia-smi's GPU numbers (one line for ``yasakani info`` on a PC with several GPUs).  With ``gpus``
    (nvidia-smi's list) it also says whether the commands that load the model let the engine see only that GPU (0.1.6): not for a GPU
    whose UUID nvidia-smi did not give."""
    env = os.environ if environ is None else environ
    if gpus and _is_vulkan_gpus(gpus):
        return "--device N selects the N-th Vulkan GPU above (0-based)"
    if gpus and _is_rocm_gpus(gpus):
        for var in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
            if var in env:
                return "--device counts only the GPUs in %s=%s, in that order" % (var, env.get(var))
        return "--device N selects the N-th ROCm GPU above (0-based)"
    if "CUDA_VISIBLE_DEVICES" in env:
        return "--device counts only the GPUs in CUDA_VISIBLE_DEVICES=%s, in that order" % env.get("CUDA_VISIBLE_DEVICES")
    if not _pci_order(env):
        return "--device follows CUDA_DEVICE_ORDER=%s, not the GPU numbers above" % env.get("CUDA_DEVICE_ORDER")
    line = "--device N is GPU N above (PCI bus order)"
    if gpus is None:
        return line
    missing = [g.index for g in gpus if not has_uuid(g)]
    if not missing:
        return line + "; the engine then sees only that GPU"
    if len(missing) == len(gpus):
        return line + "; nvidia-smi gave no UUIDs, so the engine also sees the other GPUs"
    return line + "; the engine then sees only that GPU, except GPU %s (nvidia-smi gave no UUID): then it also sees the other GPUs" % (
        ", ".join(str(i) for i in missing))


def tp_devices(environ: Optional[Mapping[str, str]] = None) -> Optional[Tuple[int, ...]]:
    """Tensor-parallel device tuple requested by ``YSKN_DEVICES`` or ``YSKN_TP=N`` (``N >= 2``), or None for single-GPU.

    Matches ``parse_tp_env_devices`` in ``src/engine35.cpp`` and ``src/inkling2/ink2_engine.cpp`` for ``TP=2`` and
    generalizes cleanly to arbitrary ``TP=N``."""
    env = os.environ if environ is None else environ
    ds = (env.get("YSKN_DEVICES") or "").strip()
    if ds:
        parts = [x for x in re.split(r"[\s,;]+", ds) if x]
        parsed: List[int] = []
        for x in parts:
            try:
                parsed.append(int(x))
            except ValueError:
                return None
        return tuple(parsed) if len(parsed) >= 2 else None
    raw_tp = (env.get("YSKN_TP") or "").strip()
    if raw_tp:
        try:
            n_tp = int(raw_tp)
        except ValueError:
            return None
        if n_tp >= 2:
            return tuple(range(n_tp))
    return None


def tp_multi_gpu(environ: Optional[Mapping[str, str]] = None) -> Optional[Tuple[int, ...]]:
    """Like :func:`tp_devices`, but only when all selected GPUs are distinct (excludes same-GPU ``0,0`` test mode)."""
    devs = tp_devices(environ)
    return devs if devs is not None and len(set(devs)) == len(devs) else None


def tp_worst(det: Detected, pair: Sequence[int], environ: Optional[Mapping[str, str]] = None) -> Optional[GpuInfo]:
    """Conservative GPU memory summary across the distinct GPUs of ``pair`` (falls back to ``det.worst()``)."""
    env = os.environ if environ is None else environ
    seen = set()
    cands: List[GpuInfo] = []
    for dev in pair:
        for g in select(det.gpus, dev, env):
            if g.index not in seen:
                seen.add(g.index)
                cands.append(g)
    if not cands:
        return det.worst()
    return Detected(gpus=det.gpus, candidates=cands, device=det.device, numbered=det.numbered).worst()


def tp_ranks(det: Detected, pair: Sequence[int], environ: Optional[Mapping[str, str]] = None) -> Optional[Tuple[GpuInfo, ...]]:
    """Resolve ``(rank0, ..., rank_{N-1})`` GPU info for distinct ``TP=N`` devices when all are unambiguous."""
    env = os.environ if environ is None else environ
    resolved: List[GpuInfo] = []
    for dev in pair:
        cands = select(det.gpus, dev, env)
        if len(cands) != 1:
            return None
        g = cands[0]
        if g.total_mib is None or g.free_mib is None:
            return None
        resolved.append(g)
    return tuple(resolved) if len(resolved) >= 2 else None


def visible_only(det: Detected, environ: Optional[Mapping[str, str]] = None) -> Optional[GpuInfo]:
    """0.1.6 (issue #20): the GPU to make the only one CUDA sees, or None to leave CUDA's view of the GPUs as it is.

    On a PC with two GPUs, the engine was reported to fail ("graph instantiate failed") when it ran on a GPU that was not CUDA's
    device 0 while the other GPU was visible too; the same GPU passed when it was the only one visible (as the quickstart sets it).
    So when nvidia-smi lists more than one GPU, ``CUDA_VISIBLE_DEVICES`` is not set and it is known which GPU ``--device`` is (PCI
    bus order), the command line sets ``CUDA_VISIBLE_DEVICES`` to the UUID of that GPU before the engine library is loaded and opens
    the engine as device 0, as the quickstart does for the GPU it checked.  None on a PC with one GPU, when ``CUDA_VISIBLE_DEVICES``
    is set (even empty: the user's choice is kept), when 2-GPU tensor parallelism (``YSKN_DEVICES`` / ``YSKN_TP=2``) selects two
    distinct GPUs, and when the GPU or its UUID is not known."""
    env = os.environ if environ is None else environ
    if tp_multi_gpu(env) is not None:
        return None
    if "CUDA_VISIBLE_DEVICES" in env or len(det.gpus) < 2 or not det.numbered:
        return None
    g = det.gpu
    if g is not None and (g.is_rocm or g.is_vulkan):
        return None
    return g if has_uuid(g) else None


def select(gpus: Sequence[GpuInfo], device: int = 0, environ: Optional[Mapping[str, str]] = None) -> List[GpuInfo]:
    """The GPU(s) that CUDA/HIP device ``device`` can be.  nvidia-smi numbers GPUs in PCI order; CUDA does too only with
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` (its default puts the fastest first; since 0.1.5 the package sets PCI_BUS_ID when it is not set,
    :func:`yasakani._native.pci_bus_order`), and ``CUDA_VISIBLE_DEVICES`` renumbers them.  On AMD ROCm, ``ROCR_VISIBLE_DEVICES``
    and ``HIP_VISIBLE_DEVICES`` select GPUs in ordinal order (supporting non-contiguous rocm-smi card numbers)."""
    env = os.environ if environ is None else environ
    gpus = list(gpus)
    if not gpus or device < 0:
        return []
    if _is_vulkan_gpus(gpus):
        return [gpus[device]] if 0 <= device < len(gpus) else []
    if _is_rocm_gpus(gpus):
        vis = _rocm_visible(gpus, env)
        return [vis[device]] if 0 <= device < len(vis) else []
    pci_order = _pci_order(env)
    if "CUDA_VISIBLE_DEVICES" in env:
        entries = [e.strip() for e in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if e.strip()]
        if device >= len(entries):
            return []
        e = entries[device]
        if e.upper().startswith("GPU-"):
            m = [g for g in gpus if g.uuid and g.uuid.lower().startswith(e.lower())]
            return m if len(m) == 1 else gpus
        if e.isdigit() and (pci_order or len(gpus) == 1):
            return [g for g in gpus if g.index == int(e)]
        return gpus
    if len(gpus) == 1:
        return gpus if device == 0 else []
    if pci_order:
        return [g for g in gpus if g.index == device]
    return gpus


def detect(device: int = 0, environ: Optional[Mapping[str, str]] = None, gpus: Optional[Sequence[GpuInfo]] = None,
           run: Callable = subprocess.run) -> Detected:
    """Ask nvidia-smi once (unless ``gpus`` is given) and match CUDA/HIP device ``device``.  Never raises."""
    if gpus is None:
        gpus = query(environ, run=run) or []
    env = os.environ if environ is None else environ
    if _is_vulkan_gpus(gpus):
        numbered = ("YSKN_VK_DEVICE" not in env)
    elif _is_rocm_gpus(gpus):
        numbered = ("ROCR_VISIBLE_DEVICES" not in env) and ("HIP_VISIBLE_DEVICES" not in env)
    else:
        numbered = bool(gpus) and "CUDA_VISIBLE_DEVICES" not in env and (len(gpus) == 1 or _pci_order(env))
    return Detected(gpus=list(gpus), candidates=select(gpus, device, environ), device=device, numbered=numbered)


def describe(g: GpuInfo) -> str:
    """One line on what YASAKANI does on this GPU."""
    if g.is_vulkan:
        mem = ("%d MiB Vulkan heap" % g.total_mib) if g.total_mib is not None else "unknown Vulkan heap"
        return "native Vulkan backend (%s, %s)" % (g.vulkan_driver or "Vulkan", mem)
    if g.tested:
        return "RTX 5090: the card YASAKANI is tested and tuned on"
    if g.arch == "old":
        if g.compute_cap is not None and g.compute_cap < (7, 0):
            return "compute capability %s: below 7.0, the engine has no code for it" % g.cc_text
        return "compute capability %s: the engine has no code for it (it is built for 7.0 Volta, 8.6, 8.9 and 12.x)" % g.cc_text
    if g.arch == "no-code":
        return "compute capability %s: the engine has no code for it (it is built for 7.0 Volta, 8.6, 8.9 and 12.x)" % g.cc_text
    if g.total_mib is not None and g.total_mib < COMPACT_MIN_TOTAL_MIB:
        return "%d MiB: too small, the released models need a 12 GB card" % g.total_mib
    if g.total_mib is not None and g.total_mib < MIN_TOTAL_MIB:
        return ("runs since 0.4.1, but not optimized or tested (only the RTX 5090 is); speed and operation are not guaranteed"
                "; lightweight model only")
    small = g.total_mib is not None and g.total_mib < QUALITY_MIN_TOTAL_MIB
    return ("runs since 0.1.3, but not optimized or tested (only the RTX 5090 is); speed and operation are not guaranteed"
            + ("; fastest or lightweight model only" if small else ""))


def untested_note(det: Detected) -> Optional[str]:
    """The line printed at start on any GPU that is not the RTX 5090."""
    if not det.untested:
        return None
    g = det.gpu
    if g and g.is_vulkan:
        return "note: %s (%s) - using native Vulkan backend." % (g.name, g.arch_label)
    if g:
        what = "%s (%s)" % (g.name, g.arch_label)
    else:
        what = "this PC's GPUs (%s)" % ", ".join(sorted({x.name for x in det.candidates}))
    note = ("note: %s - YASAKANI runs on it since 0.1.3, but it is not optimized or tested there (it is tested on the RTX 5090 only); "
            "speed and operation are not guaranteed." % what)
    if g and g.arch in ("old", "no-code"):
        note += "  The released engine has no code for compute capability %s, so it will probably not start." % g.cc_text
    return note


@dataclass
class ContextPlan:
    """What :func:`plan_context` decided.  ``max_ctx`` None = the model's own context (unchanged); ``env`` = engine settings to add."""
    max_ctx: Optional[int] = None
    env: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    free_mib: Optional[int] = None
    parallel: int = 1                     # stream slots the context was chosen for (plan_parallel; 1 = one request at a time)
    prefill: str = ""                     # the prompt reading use_prefill chose: "new" or "old" ("" = not chosen yet)
    prefill_line: str = ""                # the one line on that choice, printed at start
    edit_copy: str = ""                   # use_edit_copy: "on" or "off" ("" = not chosen yet)
    reserve_mib: int = 0                  # GPU memory left free besides the context (prefill_reserve_mib; 0 = none)
    given: bool = False                   # the context was given (--max-ctx; plan_given_context, plan_given_parallel)
    room_mib: Optional[int] = None        # plan_given_context / plan_given_parallel: free GPU memory left beside the given context(s),
                                          # the files, the overhead and MARGIN_MIB (None = not known; plan_given_context also leaves it
                                          # None on a card of FULL_CONTEXT_MIN_TOTAL_MIB or more)
    tight: bool = False                   # True when TIGHT_CARD_ENV was chosen (12 GB-class card with compact weights)
    extra_margin_mib: int = 0             # platform safety margin applied when planning (e.g. Linux 16 GB cards)


def _is_tight_12gb(g, weights_bytes: int) -> bool:
    """True on a 12 GB-class card (< MIN_TOTAL_MIB) running a compact model (<= COMPACT_WEIGHTS_MIB)."""
    return (g is not None and g.total_mib is not None and g.total_mib < MIN_TOTAL_MIB
            and weights_bytes / MIB <= COMPACT_WEIGHTS_MIB)


def _small_card_env(plan: "ContextPlan", g, weights_bytes: Optional[int] = None, tp: int = 1) -> None:
    """On a card with less than FULL_CONTEXT_MIN_TOTAL_MIB: the prompt-reading sizes of 0.1.7 (SMALL_CARD_ENV), or TIGHT_CARD_ENV
    on a single 12 GB-class card with a compact model, so that the overhead the context is chosen with stays true."""
    if tp == 1 and weights_bytes is not None and _is_tight_12gb(g, weights_bytes):
        plan.tight = True
        plan.env.update(TIGHT_CARD_ENV)
    elif g is not None and g.total_mib is not None and g.total_mib < FULL_CONTEXT_MIN_TOTAL_MIB:
        plan.env.update(SMALL_CARD_ENV)


def prefill_mode_of(value: Optional[str] = None, environ: Optional[Mapping[str, str]] = None) -> str:
    """auto | new | old: ``value`` (the command line), else ``YASAKANI_PREFILL``, else auto."""
    env = os.environ if environ is None else environ
    v = value if value not in (None, "") else env.get(PREFILL_MODE_ENV, "")
    v = (v or "auto").strip().lower()
    if v not in PREFILL_MODES:
        raise YasakaniError("%s / --prefill must be one of %s, not %r" % (PREFILL_MODE_ENV, ", ".join(PREFILL_MODES), v))
    return v


def _card_total(g) -> Tuple[Optional[int], int]:
    """(total memory of the card in MiB or None when not known, how many GPUs it was chosen from).  ``g`` is a GpuInfo or a Detected;
    for several candidates (CUDA's numbering cannot be matched) the smallest total counts, when every total is known."""
    if isinstance(g, Detected):
        if len(g.candidates) > 1:
            totals = [c.total_mib for c in g.candidates]
            return (None if None in totals else min(totals)), len(totals)
        g = g.gpu
    return (g.total_mib if g is not None else None), 1


def prefill_choice(mode: str, g, room_mib: Optional[int] = None, given_ctx: Optional[int] = None) -> Tuple[str, Dict[str, str], str]:
    """What ``mode`` (auto | new | old) means on the card ``g`` (a GpuInfo, a Detected or None): (reading, engine settings, line).
    reading is "new" or "old"; the line says which reading and why, printed once at start (as the line of the wide copy passes).
    ``given_ctx`` is a context given with --max-ctx and ``room_mib`` the free memory left beside it (ContextPlan.room_mib): with both,
    auto on a card of AUTO_NEW_MIN_TOTAL_MIB to FULL_CONTEXT_MIN_TOTAL_MIB takes the new reading when room_mib is at least
    NEW_PREFILL_RESERVE_MIB (what --prefill new plans with)."""
    total, n = _card_total(g)
    big = total is not None and total >= FULL_CONTEXT_MIN_TOTAL_MIB
    if total is None:
        card = "card memory not known"
    elif n > 1:
        card = "smallest of %d GPUs: %d MiB" % (n, total)
    else:
        card = "%d MiB card" % total
    if mode == "old":
        return "old", dict(OLD_PREFILL_ENV), "prompt reading: as in 0.1.7 (setting old)"
    if mode == "new":
        if big:
            return "new", {}, "prompt reading: new (setting new)"
        return "new", dict(SMALL_CARD_ENV), "prompt reading: new (setting new; %s, so prompt sizes of 0.1.7)" % card
    if big:
        return "new", {}, "prompt reading: new (setting auto: %s)" % card
    try_new = "--prefill new or %s=new to try it" % PREFILL_MODE_ENV
    if total is not None and total >= AUTO_NEW_MIN_TOTAL_MIB:
        if given_ctx and room_mib is not None:
            if room_mib >= NEW_PREFILL_RESERVE_MIB:
                return "new", dict(SMALL_CARD_ENV), ("prompt reading: new (setting auto: %s, %d MiB free beside --max-ctx %d; --prefill "
                                                     "old for the 0.1.7 one)" % (card, room_mib, given_ctx))
            return "old", dict(OLD_PREFILL_ENV), ("prompt reading: as in 0.1.7 (setting auto: %s, %d MiB free beside --max-ctx %d, new "
                                                  "needs %d; --prefill new to try it)" % (card, max(0, room_mib), given_ctx,
                                                                                         NEW_PREFILL_RESERVE_MIB))
        if given_ctx:                                   # --max-ctx was given, but the room beside it is not known here
            return "old", dict(OLD_PREFILL_ENV), "prompt reading: as in 0.1.7 (setting auto: %s; %s)" % (card, try_new)
        return "old", dict(OLD_PREFILL_ENV), ("prompt reading: as in 0.1.7 (setting auto: %s and no --max-ctx; %s)" % (card, try_new))
    why = "%s, new only from %d MiB" % (card, FULL_CONTEXT_MIN_TOTAL_MIB) if total is not None else card
    return "old", dict(OLD_PREFILL_ENV), "prompt reading: as in 0.1.7 (setting auto: %s; %s)" % (why, try_new)


def prefill_reserve_mib(mode: str, g) -> int:
    """GPU memory the planners leave free for the prompt reading that ``mode`` gives on the card ``g``: NEW_PREFILL_RESERVE_MIB for
    the new reading on a card under FULL_CONTEXT_MIN_TOTAL_MIB or of unknown memory (only --prefill new gives that), else 0."""
    reading, env, _ = prefill_choice(mode, g)
    return NEW_PREFILL_RESERVE_MIB if reading == "new" and env else 0


NO_ROOM_NOTE = ("note: --prefill new: keeping %d MiB free for the work area of the new prompt reading would cost more than half of the "
                "context, so the context is chosen without it; the engine reads prompts without that work area when it finds no room")


def _reserve_note(plan: "ContextPlan", reserve_mib: int, chosen: bool) -> None:
    plan.reserve_mib = int(reserve_mib)
    if not reserve_mib:
        return
    if chosen:
        plan.notes.append("note: --prefill new: the context is chosen with %d MiB more left free (the new prompt reading keeps a work "
                          "area of about %d MiB from the first long prompt on; the engine makes it only with %d MiB to spare, and "
                          "reads prompts without it when it finds less)" % (reserve_mib, NEW_PREFILL_AREA_MIB, NEW_PREFILL_SPARE_MIB))
    else:
        plan.notes.append("note: --prefill new: the new prompt reading needs about %d MiB free in nvidia-smi after the model is loaded "
                          "(a work area of about %d MiB, made only with %d MiB to spare); with less, prompts are read without that work area.  "
                          "The context you gave is used as it is"
                          % (NEW_PREFILL_AREA_MIB + NEW_PREFILL_SPARE_MIB + NEW_PREFILL_CUDA_GAP_MIB, NEW_PREFILL_AREA_MIB,
                             NEW_PREFILL_SPARE_MIB))


def use_prefill(plan: "ContextPlan", mode: str, g=None) -> "ContextPlan":
    """Add the engine settings of :func:`prefill_choice` for ``mode`` on the card ``g`` to ``plan.env`` and keep the choice in
    ``plan.prefill`` and ``plan.prefill_line``.  old, and auto on a card under FULL_CONTEXT_MIN_TOTAL_MIB or of unknown memory, add
    OLD_PREFILL_ENV; auto on a larger card changes nothing; new adds SMALL_CARD_ENV unless the card is known to be that large.  auto
    with a given context on a card of AUTO_NEW_MIN_TOTAL_MIB or more that leaves NEW_PREFILL_RESERVE_MIB free (plan.room_mib) adds
    SMALL_CARD_ENV, as new does."""
    reading, env, line = prefill_choice(mode, g, plan.room_mib, plan.max_ctx if plan.given else None)
    if plan.tight:
        if reading == "old":
            plan.env["YSKN_Q35_PF_V2"] = "0"
        else:
            plan.env.pop("YSKN_Q35_PF_V2", None)
    else:
        plan.env.update(env)
    plan.prefill, plan.prefill_line = reading, line
    if mode == "auto" and reading == "new" and env and not plan.tight:      # 0.3.4: auto beside a given context on a 24 GB card keeps the reserve too
        plan.reserve_mib = NEW_PREFILL_RESERVE_MIB
    return plan


def edit_copy_of(value: Optional[str] = None, environ: Optional[Mapping[str, str]] = None) -> str:
    """on | off: ``value`` (the command line), else ``YASAKANI_EDIT_COPY``, else EDIT_COPY_DEFAULT."""
    env = os.environ if environ is None else environ
    v = value if value not in (None, "") else env.get(EDIT_COPY_ENV, "")
    v = (v or EDIT_COPY_DEFAULT).strip().lower()
    if v not in EDIT_COPY_MODES:
        raise YasakaniError("%s / --edit-copy must be one of %s, not %r" % (EDIT_COPY_ENV, ", ".join(EDIT_COPY_MODES), v))
    return v


def use_edit_copy(plan: "ContextPlan", mode: str) -> "ContextPlan":
    """Pass ``mode`` (on | off) to the engine as YSKN_EDIT_COPY=1 / 0 in ``plan.env``, and keep it in ``plan.edit_copy``."""
    if mode not in EDIT_COPY_MODES:
        raise YasakaniError("--edit-copy must be one of %s, not %r" % (", ".join(EDIT_COPY_MODES), mode))
    plan.env["YSKN_EDIT_COPY"] = "1" if mode == "on" else "0"
    plan.edit_copy = mode
    return plan


def kv_bytes_per_token(tight: bool = False, loop_passes: int = 1) -> int:
    """Bytes reserved per token of context for one request at a time: KV5 on the 12 GB tight profile, else the default 8-bit KV.
    With ``loop_passes > 1`` (--loop 2|3), recurrent middle layers (16 of 64) add +25% KV per extra pass."""
    base = KV5_BYTES_PER_TOKEN if tight else KV_BYTES_PER_TOKEN
    lp = max(1, int(loop_passes))
    if lp > 1:
        return int(round(base * (1.0 + 0.25 * (lp - 1))))
    return base


LOOP_ADAPTER_MIB = _GPU_PROJ["LOOP_ADAPTER_MIB"]


def _overflow_sentence(os_name: Optional[str] = None) -> str:
    if (os.name if os_name is None else os_name) == "nt":
        return ("When the GPU memory overflows, Windows keeps part of it in ordinary memory and everything becomes several "
                "times slower, without an error.")
    return "When the GPU memory overflows, allocations or CUDA graph setup may fail, or paging may slow generation down."


def overhead_mib(weights_bytes: int, tight: bool = False) -> int:
    if tight and weights_bytes / MIB <= COMPACT_WEIGHTS_MIB:
        return TIGHT_OVERHEAD_MIB
    return OVERHEAD_MIB["quality"] if weights_bytes / MIB > QUALITY_WEIGHTS_MIB else OVERHEAD_MIB["fastest"]


def platform_margin_mib(os_name: Optional[str] = None, total_mib: Optional[int] = None) -> int:
    """Extra GPU memory margin on non-Windows 16 GB-class cards (MIN_TOTAL_MIB <= total < QUALITY_MIN_TOTAL_MIB)."""
    plat = os.name if os_name is None else os_name
    if plat != "nt" and total_mib is not None and MIN_TOTAL_MIB <= total_mib < QUALITY_MIN_TOTAL_MIB:
        return LINUX_EXTRA_MARGIN_MIB
    return 0


def fit_tokens(free_mib: float, files_bytes: int, overhead: int, tight: bool = False, *,
               extra_margin_mib: int = 0, kv_bytes: Optional[int] = None) -> int:
    """How many tokens of context fit: (free - files - overhead - margin) / bytes per token (0 when nothing fits)."""
    kv_b = kv_bytes_per_token(tight) if kv_bytes is None else int(kv_bytes)
    topo = _rp_single_topology(free_mib)
    prof = _RpMemoryProfile(
        family="qwen35",
        sharded_weights_bytes=int(files_bytes),
        kv_bytes_per_token=float(kv_b),
        overhead_mib=float(overhead),
        margin_mib=float(MARGIN_MIB),
        platform_extra_margin_mib=float(extra_margin_mib),
        min_ctx=MIN_CONTEXT,
        ctx_step=CONTEXT_STEP,
    )
    raw, _ = _rp_fit_raw_tokens(topo, prof)
    return raw


def choose_tp(free_mibs: Sequence[float], weights_bytes: int, draft_bytes: int, head_bytes: int, model_max: int,
              tight: bool = False, *, extra_margins_mib: Optional[Sequence[float]] = None,
              loop_passes: int = 1) -> Tuple[int, bool]:
    """Per-rank ``TP=N`` context & ``shead`` budget for symmetric or asymmetric multi-GPU topologies.

    Rank 0 holds ``weights // N + drafter + optional shead + KV // N``; ranks ``1..N-1`` hold
    ``weights // N + KV // N``.  Delegates to :func:`yasakani.resource_plan.choose_with_optional_head`."""
    tp = max(1, len(free_mibs))
    over = overhead_mib(weights_bytes, tight=tight)
    devs = tuple(
        _RpDeviceInfo(index=i, name=f"rank{i}", total_mib=max(0, int(round(f))), free_mib=f)  # type: ignore[arg-type]
        for i, f in enumerate(free_mibs)
    )
    topo = _RpDeviceTopology(devices=devs, selected_ranks=tuple(range(tp)))
    base_kv = float(KV5_BYTES_PER_TOKEN if tight else KV_BYTES_PER_TOKEN)
    prof = _RpMemoryProfile(
        family="qwen35",
        sharded_weights_bytes=int(weights_bytes),
        rank0_addon_bytes=int(draft_bytes),
        rank0_optional_head_bytes=int(head_bytes),
        kv_bytes_per_token=base_kv,
        extra_kv_per_token_per_loop=0.25 * base_kv,
        overhead_mib=float(over),
        margin_mib=float(MARGIN_MIB),
        model_max_ctx=int(model_max),
        min_ctx=MIN_CONTEXT,
        ctx_step=CONTEXT_STEP,
        head_off_below_ctx=HEAD_OFF_BELOW,
        integer_kv_shard=True,
    )
    margins = [0.0] * tp if extra_margins_mib is None else [float(m) for m in extra_margins_mib]
    ctx, head_off, _ = _rp_choose_with_optional_head(
        topo,
        prof,
        loop_count=max(1, int(loop_passes)),
        cap_ctx=int(model_max),
        per_rank_platform_margin_mib=margins,
    )
    return ctx, head_off


def choose(free_mib: float, weights_bytes: int, draft_bytes: int, head_bytes: int, model_max: int, tight: bool = False, *,
           extra_margin_mib: int = 0, tp: int = 1, loop_passes: int = 1) -> Tuple[int, bool]:
    """The rule: (context, head_off).  context is ``model_max`` when it fits, else a multiple of CONTEXT_STEP, 0 when even
    MIN_CONTEXT does not fit.  Under HEAD_OFF_BELOW the draft model's output head is left out when that gives more room.
    With ``tp=N`` (distinct GPUs), weights and KV cache are split evenly while the drafter stays on rank 0."""
    n_ranks = max(1, int(tp))
    return choose_tp(
        [free_mib] * n_ranks,
        weights_bytes,
        draft_bytes,
        head_bytes,
        model_max,
        tight=tight,
        extra_margins_mib=[extra_margin_mib] * n_ranks,
        loop_passes=loop_passes,
    )


def choose_tp2(free0_mib: float, free1_mib: float, weights_bytes: int, draft_bytes: int, head_bytes: int, model_max: int,
               tight: bool = False, *, extra_margin0_mib: int = 0, extra_margin1_mib: int = 0,
               loop_passes: int = 1) -> Tuple[int, bool]:
    """0.6.4 (issue #44): per-rank TP=2 context & shead budget for symmetric or asymmetric 2-GPU pairs.

    Rank 0 holds half weights + drafter + optional draft head (``shead``) + half KV; rank 1 holds half weights +
    half KV without the drafter or ``shead``.  The context is capped by the tighter rank, while ``shead`` is only
    dropped when rank 0 itself gains context room by leaving it out."""
    return choose_tp(
        (free0_mib, free1_mib),
        weights_bytes,
        draft_bytes,
        head_bytes,
        model_max,
        tight=tight,
        extra_margins_mib=(extra_margin0_mib, extra_margin1_mib),
        loop_passes=loop_passes,
    )


def _which_gpu(det: Detected, sizes: Sequence[int], model_max: int, *, os_name: Optional[str] = None) -> str:
    """For the message when the model does not fit, on a PC with several GPUs: which GPU that was, and another one with room
    ("" on a PC with one GPU, so that its message stays as before)."""
    if len(det.gpus) < 2:
        return ""
    if len(det.candidates) > 1:
        return ("This PC has %d GPUs and CUDA's device %d cannot be matched with nvidia-smi's list, so these are the numbers of the "
                "smallest of them (unset CUDA_DEVICE_ORDER or set it to PCI_BUS_ID to match them).  " % (len(det.candidates), det.device))
    g = det.gpu
    if g is None:
        return ""
    s = "That is nvidia-smi's GPU %d (%s)" % (g.index, g.name)
    if det.numbered:
        room = [o for o in det.gpus if o.index != g.index and o.arch not in ("old", "no-code") and o.free_mib is not None
                and choose(o.free_mib, sizes[0], sizes[1], sizes[2], model_max, tight=_is_tight_12gb(o, sizes[0]),
                           extra_margin_mib=platform_margin_mib(os_name, o.total_mib))[0] >= MIN_CONTEXT]
        if room:
            o = max(room, key=lambda o: (o.tested, o.free_mib, -o.index))
            s += "; GPU %d (%s, %d MiB free) has room for it: add --device %d" % (o.index, o.name, o.free_mib, o.index)
    return s + ".  "


def gemma4_context(free_mib: float, files_bytes: int, model_max: int = 65536, *, extra_margin_mib: int = 0) -> int:
    """Context tokens that fit for Gemma 4 31B Dense (weights + draft; target lm_head is reused, so no extra draft_head)."""
    topo = _rp_single_topology(free_mib)
    prof = _RpMemoryProfile(
        family="gemma4",
        sharded_weights_bytes=int(files_bytes),
        kv_bytes_per_token=float(GEMMA4_KV_BYTES_PER_TOKEN),
        overhead_mib=float(GEMMA4_OVERHEAD_MIB),
        margin_mib=float(MARGIN_MIB),
        platform_extra_margin_mib=float(extra_margin_mib),
        model_max_ctx=int(model_max),
        min_ctx=MIN_CONTEXT,
        ctx_step=CONTEXT_STEP,
    )
    ctx, _ = _rp_vram_budget_fit(topo, prof, cap_ctx=int(model_max))
    return ctx


def plan_context(pack, det: Detected, reserve_mib: int = 0, max_ctx_limit: Optional[int] = None,
                 os_name: Optional[str] = None, environ: Optional[Mapping[str, str]] = None,
                 loop_passes: int = 1) -> ContextPlan:
    """The context for ``pack`` on the detected GPU.  Unchanged (None) on cards with FULL_CONTEXT_MIN_TOTAL_MIB or more (unless
    ``--yarn2`` asks for a longer context), and when nvidia-smi gave no answer (even with ``--yarn2``, so a card with 24 GB or less
    cannot silently spill into shared memory).  When free memory is known and ``max_ctx_limit`` exceeds ``pack.max_ctx`` (e.g.
    ``--yarn2``), the context is planned against free GPU memory on every card.  Raises YasakaniError when not even MIN_CONTEXT
    tokens fit.  ``reserve_mib`` (prefill_reserve_mib) is taken off the free memory before the context is chosen."""
    if getattr(pack, "is_hf_inkling2", False):
        return ContextPlan(max_ctx=min(int(pack.max_ctx), 32768))
    if getattr(pack, "is_gemma4", False):
        plan = ContextPlan()
        g = det.worst()
        if g is None or g.total_mib is None or g.free_mib is None:
            return plan
        if g.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB:
            return plan
        plan.free_mib = g.free_mib
        plat_margin = platform_margin_mib(os_name, g.total_mib)
        files_b = pack.weights.stat().st_size + (pack.draft.stat().st_size if pack.draft else 0)
        n = gemma4_context(g.free_mib, files_b, pack.max_ctx, extra_margin_mib=plat_margin)
        if n < MIN_CONTEXT:
            need = int(files_b / MIB + GEMMA4_OVERHEAD_MIB + MARGIN_MIB + plat_margin + MIN_CONTEXT * GEMMA4_KV_BYTES_PER_TOKEN / MIB)
            raise YasakaniError(
                "the model does not fit in the free GPU memory (%d of %d MiB free; it needs about %d MiB with a context of %d tokens).  "
                "Close other programs that use the GPU, or give --max-ctx to try anyway."
                % (g.free_mib, g.total_mib, need, MIN_CONTEXT))
        if n < pack.max_ctx:
            plan.max_ctx = n
            plan.notes.append("context: %d tokens, chosen from the free GPU memory (%d of %d MiB free); --max-ctx sets it yourself"
                              % (n, g.free_mib, g.total_mib))
        return plan
    env = os.environ if environ is None else environ
    tp_pair = tp_multi_gpu(env)
    tp = len(tp_pair) if tp_pair is not None else 1
    plan = ContextPlan()
    limit = pack.max_ctx if max_ctx_limit is None else int(max_ctx_limit)
    extended = limit > pack.max_ctx
    ranks = tp_ranks(det, tp_pair, env) if tp_pair is not None else None
    g = tp_worst(det, tp_pair, env) if tp_pair is not None else det.worst()
    sizes = [p.stat().st_size for p in (pack.weights, pack.draft, pack.draft_head)]
    _small_card_env(plan, g, sizes[0], tp=tp)
    if g is None or g.total_mib is None or g.free_mib is None:
        if extended:
            plan.notes.append("note: GPU free memory could not be read, so --yarn2 keeps the model's native %d-token context; "
                              "pass --max-ctx to set a longer context" % pack.max_ctx)
        if len(det.candidates) > 1:
            plan.notes.append("note: this PC has %d GPUs and their memory could not be read; the context stays %d tokens"
                              % (len(det.candidates), pack.max_ctx))
        return plan
    lp = max(1, int(loop_passes))
    if not extended and lp <= 1 and g.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB:
        return plan
    plan.free_mib = g.free_mib
    plat_margin = platform_margin_mib(os_name, g.total_mib)
    plan.extra_margin_mib = plat_margin
    loop_extra = LOOP_ADAPTER_MIB if lp > 1 else 0
    extra = (BIG_CARD_LOAD_EXTRA_MIB if ((extended or lp > 1) and g.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB) else 0) + loop_extra
    if ranks is not None:
        pms = [platform_margin_mib(os_name, r.total_mib) for r in ranks]
        exs = [
            (BIG_CARD_LOAD_EXTRA_MIB if ((extended or lp > 1) and r.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB) else 0) + loop_extra
            for r in ranks
        ]
        n, head_off = choose_tp(
            [r.free_mib - reserve_mib - ex for r, ex in zip(ranks, exs)],
            sizes[0], sizes[1], sizes[2], limit, tight=plan.tight,
            extra_margins_mib=pms, loop_passes=lp,
        )
        if reserve_mib:
            plain = choose_tp(
                [r.free_mib - ex for r, ex in zip(ranks, exs)],
                sizes[0], sizes[1], sizes[2], limit, tight=plan.tight,
                extra_margins_mib=pms, loop_passes=lp,
            )
            if n < MIN_CONTEXT or 2 * n < plain[0]:
                n, head_off = plain
                if n >= MIN_CONTEXT:
                    plan.notes.append(NO_ROOM_NOTE % reserve_mib)
                reserve_mib = 0
    else:
        n, head_off = choose(g.free_mib - reserve_mib - extra, sizes[0], sizes[1], sizes[2], limit, tight=plan.tight,
                             extra_margin_mib=plat_margin, tp=tp, loop_passes=lp)
        if reserve_mib:                              # not at the cost of more than half of the context: then the plan of the other
            plain = choose(g.free_mib - extra, sizes[0], sizes[1], sizes[2], limit, tight=plan.tight,
                           extra_margin_mib=plat_margin, tp=tp, loop_passes=lp)                     # readings, and the engine decides
            if n < MIN_CONTEXT or 2 * n < plain[0]:
                n, head_off = plain
                if n >= MIN_CONTEXT:
                    plan.notes.append(NO_ROOM_NOTE % reserve_mib)
                reserve_mib = 0
    if len(det.candidates) > 1:
        plan.notes.append("note: this PC has %d GPUs and CUDA's device %d cannot be matched with nvidia-smi's list, so the context is "
                          "chosen for the smallest of them (set CUDA_DEVICE_ORDER=PCI_BUS_ID to match them)" % (len(det.candidates), det.device))
    if n < MIN_CONTEXT:
        kv_b = kv_bytes_per_token(plan.tight, loop_passes=lp) // tp
        if ranks is not None:
            over = overhead_mib(sizes[0], tight=plan.tight)
            needs = [
                int((sizes[0] // tp + (sizes[1] if i == 0 else 0)) / MIB + over + MARGIN_MIB + pm + ex + MIN_CONTEXT * kv_b / MIB)
                for i, (r, pm, ex) in enumerate(zip(ranks, pms, exs))
            ]
            lim_idx = min(range(len(ranks)), key=lambda i: ranks[i].free_mib - needs[i])
            lim_g, lim_need = ranks[lim_idx], needs[lim_idx]
            raise YasakaniError(
                "the model does not fit in the free GPU memory (%d of %d MiB free; it needs about %d MiB with a context of %d tokens).  "
                "%sClose other programs that use the GPU%s, or give --max-ctx to try anyway."
                % (lim_g.free_mib, lim_g.total_mib, lim_need, MIN_CONTEXT, _which_gpu(det, sizes, limit, os_name=os_name),
                   "" if sizes[0] / MIB <= QUALITY_WEIGHTS_MIB else ", or use the fastest model"))
        raise YasakaniError(
            "the model does not fit in the free GPU memory (%d of %d MiB free; it needs about %d MiB with a context of %d tokens).  "
            "%sClose other programs that use the GPU%s, or give --max-ctx to try anyway."
            % (g.free_mib, g.total_mib, int((sizes[0] // tp + sizes[1]) / MIB + overhead_mib(sizes[0], tight=plan.tight) + MARGIN_MIB
                                            + plat_margin + extra + MIN_CONTEXT * kv_b / MIB),
               MIN_CONTEXT, _which_gpu(det, sizes, limit, os_name=os_name),
               "" if sizes[0] / MIB <= QUALITY_WEIGHTS_MIB else ", or use the fastest model"))
    if head_off:
        plan.env["YSKN_BDR_SHEAD"] = "0"
        if tp >= 2 and "YSKN_TP_HEAD_SHARD" not in env:
            plan.env["YSKN_TP_HEAD_SHARD"] = "0"
        plan.notes.append("note: to leave room for the context, the output head of the draft model (%s, %.1f GiB) is not loaded; "
                          "each pass takes %s longer (measured on the RTX 5090)" % (pack.draft_head.name, sizes[2] / (1 << 30), HEAD_SLOWER))
    if extended:
        plan.max_ctx = n
        if n == limit:
            plan.notes.append("context: %d tokens (2x YaRN, experimental; %d of %d MiB free); --max-ctx sets it yourself"
                              % (n, g.free_mib, g.total_mib))
        elif n > pack.max_ctx:
            plan.notes.append("context: %d tokens (2x YaRN, experimental), chosen from the free GPU memory (%d of %d MiB free); "
                              "--max-ctx sets it yourself" % (n, g.free_mib, g.total_mib))
        else:
            plan.notes.append("context: %d tokens, chosen from the free GPU memory (%d of %d MiB free); this fits within the model's "
                              "native %d-token context, so --yarn2 does not give a longer context here (it only changes the outputs)"
                              % (n, g.free_mib, g.total_mib, pack.max_ctx))
    elif n < pack.max_ctx:
        plan.max_ctx = n
        plan.notes.append("context: %d tokens, chosen from the free GPU memory (%d of %d MiB free); --max-ctx sets it yourself"
                          % (n, g.free_mib, g.total_mib))
    _reserve_note(plan, reserve_mib, True)
    return plan


def plan_given_context(pack, det: Detected, max_ctx: int, reserve_mib: int = 0,
                       os_name: Optional[str] = None, environ: Optional[Mapping[str, str]] = None,
                       loop_passes: int = 1) -> ContextPlan:
    """The plan for a context given with --max-ctx.  The context stays as given (it is tried even where the rule says it does not fit),
    but on a card with less than FULL_CONTEXT_MIN_TOTAL_MIB (or when ``max_ctx`` exceeds ``pack.max_ctx``, e.g. ``--yarn2``) the draft
    model's output head is left out when it does not fit beside that context.  Without this the head is always loaded: the package names
    it in YSKN_BDR_SHEAD, and the engine loads a named head without the free-memory check it makes for one it finds by itself.  Unchanged
    on larger cards for native contexts and when nvidia-smi gave no answer."""
    env = os.environ if environ is None else environ
    tp_pair = tp_multi_gpu(env)
    tp = len(tp_pair) if tp_pair is not None else 1
    plan = ContextPlan(max_ctx=int(max_ctx), given=True)
    if getattr(pack, "is_hf_inkling2", False):
        return plan
    if getattr(pack, "is_gemma4", False):
        g = det.worst()
        w_file = getattr(pack, "weights", None)
        if g is None or g.total_mib is None or g.free_mib is None or w_file is None:
            return plan
        if plan.max_ctx <= getattr(pack, "max_ctx", 65536) and g.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB:
            return plan
        plan.free_mib = g.free_mib
        plat_margin = platform_margin_mib(os_name, g.total_mib)
        plan.extra_margin_mib = plat_margin
        d_file = getattr(pack, "draft", None)
        files_b = w_file.stat().st_size + (d_file.stat().st_size if d_file else 0)
        fit_n = gemma4_context(g.free_mib, files_b, max(int(getattr(pack, "max_ctx", 65536)), plan.max_ctx), extra_margin_mib=plat_margin)
        if fit_n < plan.max_ctx:
            plan.notes.append("warning: %d tokens of context may not fit in the free GPU memory (%d of %d MiB free); trying anyway.  "
                              "%s  Lower --max-ctx if needed."
                              % (plan.max_ctx, g.free_mib, g.total_mib, _overflow_sentence(os_name)))
        return plan
    extended = plan.max_ctx > pack.max_ctx
    ranks = tp_ranks(det, tp_pair, env) if tp_pair is not None else None
    g = tp_worst(det, tp_pair, env) if tp_pair is not None else det.worst()
    sizes = [p.stat().st_size for p in (pack.weights, pack.draft, pack.draft_head)]
    _small_card_env(plan, g, sizes[0], tp=tp)
    lp = max(1, int(loop_passes))
    if g is None or g.total_mib is None or g.free_mib is None or (not extended and lp <= 1 and g.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB):
        return plan
    plan.free_mib = g.free_mib
    plat_margin = platform_margin_mib(os_name, g.total_mib)
    plan.extra_margin_mib = plat_margin
    loop_extra = LOOP_ADAPTER_MIB if lp > 1 else 0
    extra = (BIG_CARD_LOAD_EXTRA_MIB if ((extended or lp > 1) and g.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB) else 0) + loop_extra
    _reserve_note(plan, reserve_mib, False)
    over = overhead_mib(sizes[0], tight=plan.tight)
    kv_b = kv_bytes_per_token(plan.tight, loop_passes=lp) // tp
    w_rank = sizes[0] // tp
    if ranks is not None:
        pms = [platform_margin_mib(os_name, r.total_mib) for r in ranks]
        exs = [
            (BIG_CARD_LOAD_EXTRA_MIB if ((extended or lp > 1) and r.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB) else 0) + loop_extra
            for r in ranks
        ]
        head = fit_tokens(ranks[0].free_mib - reserve_mib - exs[0], w_rank + sizes[1] + sizes[2], over, tight=plan.tight,
                          extra_margin_mib=pms[0], kv_bytes=kv_b) >= plan.max_ctx
        rooms = []
        fits_no_head = True
        for i, (r, pm, ex) in enumerate(zip(ranks, pms, exs)):
            files_i = (w_rank + sizes[1] + (sizes[2] if head else 0)) if i == 0 else w_rank
            rooms.append(int((r.free_mib - ex - files_i / MIB - over - MARGIN_MIB - pm) - plan.max_ctx * kv_b / MIB))
            files_no_head_i = (w_rank + sizes[1]) if i == 0 else w_rank
            if fit_tokens(r.free_mib - reserve_mib - ex, files_no_head_i, over, tight=plan.tight,
                          extra_margin_mib=pm, kv_bytes=kv_b) < plan.max_ctx:
                fits_no_head = False
        plan.room_mib = min(rooms)
        head_g = ranks[0]
    else:
        head = fit_tokens(g.free_mib - reserve_mib - extra, w_rank + sizes[1] + sizes[2], over, tight=plan.tight,
                          extra_margin_mib=plat_margin, kv_bytes=kv_b) >= plan.max_ctx
        files = (w_rank + sizes[1] + sizes[2]) if head else (w_rank + sizes[1])
        plan.room_mib = int((g.free_mib - extra - files / MIB - over - MARGIN_MIB - plat_margin) - plan.max_ctx * kv_b / MIB)
        head_g = g
        fits_no_head = fit_tokens(g.free_mib - reserve_mib - extra, w_rank + sizes[1], over, tight=plan.tight,
                                  extra_margin_mib=plat_margin, kv_bytes=kv_b) >= plan.max_ctx
    if not head:
        plan.env["YSKN_BDR_SHEAD"] = "0"
        if tp >= 2 and "YSKN_TP_HEAD_SHARD" not in env:
            plan.env["YSKN_TP_HEAD_SHARD"] = "0"
        plan.notes.append("note: the output head of the draft model (%s, %.1f GiB) is not loaded: it does not fit beside %d tokens of "
                          "context in the free GPU memory (%d of %d MiB free); each pass takes %s longer (measured on the RTX 5090)"
                          % (pack.draft_head.name, sizes[2] / (1 << 30), plan.max_ctx, head_g.free_mib, head_g.total_mib, HEAD_SLOWER))
        if (extended or lp > 1) and not fits_no_head:
            plan.notes.append("warning: %d tokens of context may not fit in the free GPU memory (%d of %d MiB free); trying anyway.  "
                              "%s  Lower --max-ctx if needed."
                              % (plan.max_ctx, g.free_mib, g.total_mib, _overflow_sentence(os_name)))
    return plan


# ---- several requests at once (serve --parallel N; experimental) ------------------------------------------------------------------
def parallel_fit(free_mib: float, files_bytes: int, overhead: int, n: int, kv_bytes: int = KV5_BYTES_PER_TOKEN,
                 slot_bytes: int = SLOT_MIB * MIB, *, extra_margin_mib: int = 0) -> int:
    """How many tokens of context fit for the carrier and ``n`` stream slots, all with the same context:
    (n + 1) x context x kv_bytes + n x slot_bytes + files + overhead + margin <= free (0 when nothing fits)."""
    topo = _rp_single_topology(free_mib)
    prof = _RpMemoryProfile(
        family="qwen35",
        sharded_weights_bytes=int(files_bytes),
        kv_bytes_per_token=float(kv_bytes),
        overhead_mib=float(overhead),
        margin_mib=float(MARGIN_MIB),
        platform_extra_margin_mib=float(extra_margin_mib),
        parallel_slot_fixed_bytes=int(slot_bytes),
        parallel_carrier_kv_factor=1,
        min_ctx=MIN_CONTEXT,
        ctx_step=CONTEXT_STEP,
    )
    raw, _ = _rp_fit_raw_tokens(topo, prof, parallel=max(1, int(n)))
    return raw


def choose_parallel(free_mib: float, weights_bytes: int, draft_bytes: int, head_bytes: int, model_max: int, n: int,
                    kv_bytes: int = KV5_BYTES_PER_TOKEN, slot_bytes: int = SLOT_MIB * MIB, tight: bool = False,
                    *, extra_margin_mib: int = 0) -> Tuple[int, bool]:
    """:func:`choose` for ``n`` stream slots: (context, head_off).  The same steps and the same rule for the draft model's output head
    (left out under HEAD_OFF_BELOW when that gives more room)."""
    over = overhead_mib(weights_bytes, tight=tight)
    topo = _rp_single_topology(free_mib)
    prof = _RpMemoryProfile(
        family="qwen35",
        sharded_weights_bytes=int(weights_bytes),
        rank0_addon_bytes=int(draft_bytes),
        rank0_optional_head_bytes=int(head_bytes),
        kv_bytes_per_token=float(kv_bytes),
        overhead_mib=float(over),
        margin_mib=float(MARGIN_MIB),
        platform_extra_margin_mib=float(extra_margin_mib),
        parallel_slot_fixed_bytes=int(slot_bytes),
        parallel_carrier_kv_factor=1,
        model_max_ctx=int(model_max),
        min_ctx=MIN_CONTEXT,
        ctx_step=CONTEXT_STEP,
        head_off_below_ctx=HEAD_OFF_BELOW,
    )
    ctx, head_off, _ = _rp_choose_with_optional_head(topo, prof, parallel=max(1, int(n)), cap_ctx=int(model_max))
    return ctx, head_off


def plan_parallel(pack, det: Detected, n: int, reserve_mib: int = 0, max_ctx_limit: Optional[int] = None,
                  os_name: Optional[str] = None) -> ContextPlan:
    """The context for ``n`` requests at once (serve --parallel n): the carrier and every stream slot take the same context, the
    longest that fits the free GPU memory, a multiple of CONTEXT_STEP and at most ``max_ctx_limit`` (default: the model's own); on
    every card (the RTX 5090 included, where the model's own context does not fit n + 1 times).  The draft model's output head is left
    out by the rule of :func:`choose`.  Raises YasakaniError when not even MIN_CONTEXT tokens fit (naming the most streams that do).
    When nvidia-smi gives no free memory, the plan is for one request at a time (``parallel`` 1, with a note)."""
    n = int(n)
    limit = pack.max_ctx if max_ctx_limit is None else int(max_ctx_limit)
    extended = limit > pack.max_ctx
    plan = ContextPlan(parallel=n)
    g = det.worst()
    sizes = [p.stat().st_size for p in (pack.weights, pack.draft, pack.draft_head)]
    _small_card_env(plan, g, sizes[0])
    if g is None or g.total_mib is None or g.free_mib is None:
        plan.parallel = 1
        plan.notes.append("note: --parallel %d chooses the context from the free GPU memory, and nvidia-smi could not tell it; serving "
                          "one request at a time (give --max-ctx to choose the context yourself)" % n)
        return plan
    plan.free_mib = g.free_mib
    plat_margin = platform_margin_mib(os_name, g.total_mib)
    plan.extra_margin_mib = plat_margin
    extra = BIG_CARD_LOAD_EXTRA_MIB if (extended and g.total_mib >= FULL_CONTEXT_MIN_TOTAL_MIB) else 0
    free = g.free_mib - reserve_mib - extra
    ctx, head_off = choose_parallel(free, sizes[0], sizes[1], sizes[2], limit, n, tight=plan.tight,
                                    extra_margin_mib=plat_margin)
    if reserve_mib:                              # not at the cost of more than half of the context (as plan_context)
        plain = choose_parallel(g.free_mib - extra, sizes[0], sizes[1], sizes[2], limit, n, tight=plan.tight,
                                extra_margin_mib=plat_margin)
        if ctx < MIN_CONTEXT or 2 * ctx < plain[0]:
            ctx, head_off = plain
            if ctx >= MIN_CONTEXT:
                plan.notes.append(NO_ROOM_NOTE % reserve_mib)
            free, reserve_mib = g.free_mib - extra, 0
    if ctx < MIN_CONTEXT:
        fits = [m for m in range(n - 1, 1, -1)
                if choose_parallel(free, sizes[0], sizes[1], sizes[2], limit, m, tight=plan.tight,
                                   extra_margin_mib=plat_margin)[0] >= MIN_CONTEXT]
        raise YasakaniError(
            "--parallel %d does not fit in the free GPU memory (%d of %d MiB free): every request needs a context of at least %d tokens "
            "of its own.  %s" % (n, g.free_mib, g.total_mib, MIN_CONTEXT, ("--parallel %d fits." % fits[0]) if fits
                                 else "Even --parallel 2 does not fit: serve one request at a time."))
    if head_off:
        plan.env["YSKN_BDR_SHEAD"] = "0"
        plan.notes.append("note: to leave room for the contexts, the output head of the draft model (%s, %.1f GiB) is not loaded; "
                          "each pass takes %s longer (measured on the RTX 5090)"
                          % (pack.draft_head.name, sizes[2] / (1 << 30), HEAD_SLOWER))
    plan.max_ctx = ctx
    plan.notes.append("context: %d tokens for each of %d requests at once, chosen from the free GPU memory (%d of %d MiB free); "
                      "--max-ctx sets it yourself" % (ctx, n, g.free_mib, g.total_mib))
    if extended and ctx <= pack.max_ctx:
        plan.notes.append("note: %d tokens per request fits within the model's native %d-token context, so --yarn2 does not give a "
                          "longer context here (it only changes the outputs)" % (ctx, pack.max_ctx))
    _reserve_note(plan, reserve_mib, True)
    return plan


def plan_given_parallel(pack, det: Detected, max_ctx: int, n: int, reserve_mib: int = 0,
                        os_name: Optional[str] = None) -> ContextPlan:
    """The plan for ``n`` requests at once with a context given by --max-ctx: the context stays as given (as for one request, it is
    tried even where the rule says it does not fit, with a warning); the draft model's output head is left out when the contexts fit
    only without it.  Unchanged when nvidia-smi gave no answer.  As plan_given_context, it sets ``room_mib``: the free memory left beside
    the files, the overhead, MARGIN_MIB, the n slots and the n + 1 contexts (the terms of parallel_fit), so that --prefill auto can take
    the new reading on a 24 GB-class card here too."""
    plan = ContextPlan(max_ctx=int(max_ctx), parallel=int(n), given=True)
    g = det.worst()
    sizes = [p.stat().st_size for p in (pack.weights, pack.draft, pack.draft_head)]
    _small_card_env(plan, g, sizes[0])
    if g is None or g.total_mib is None or g.free_mib is None:
        return plan
    plan.free_mib = g.free_mib
    plat_margin = platform_margin_mib(os_name, g.total_mib)
    plan.extra_margin_mib = plat_margin
    over = overhead_mib(sizes[0], tight=plan.tight)
    _reserve_note(plan, reserve_mib, False)
    free = g.free_mib - reserve_mib

    def room(files_bytes: int) -> int:
        return int(g.free_mib - files_bytes / MIB - over - MARGIN_MIB - plat_margin - n * SLOT_MIB - (n + 1) * plan.max_ctx * KV5_BYTES_PER_TOKEN / MIB)

    plan.room_mib = room(sum(sizes))
    if parallel_fit(free, sum(sizes), over, n, extra_margin_mib=plat_margin) >= plan.max_ctx:
        return plan
    if parallel_fit(free, sizes[0] + sizes[1], over, n, extra_margin_mib=plat_margin) >= plan.max_ctx:
        plan.room_mib = room(sizes[0] + sizes[1])
        plan.env["YSKN_BDR_SHEAD"] = "0"
        plan.notes.append("note: the output head of the draft model (%s, %.1f GiB) is not loaded: it does not fit beside %d requests "
                          "with %d tokens of context each in the free GPU memory (%d of %d MiB free); each pass takes %s longer "
                          "(measured on the RTX 5090)" % (pack.draft_head.name, sizes[2] / (1 << 30), n, plan.max_ctx, g.free_mib,
                                                          g.total_mib, HEAD_SLOWER))
        return plan
    plan.notes.append("warning: %d requests with %d tokens of context each do not fit in the free GPU memory (%d of %d MiB free); "
                      "trying anyway.  %s  Lower --max-ctx or --parallel."
                      % (n, plan.max_ctx, g.free_mib, g.total_mib, _overflow_sentence(os_name)))
    return plan


def parallel_need_mib(files_bytes: int, weights_bytes: int, ctx: int, n: int, kv_bytes: int, slot_bytes: int,
                      *, tight: bool = False, extra_margin_mib: int = 0) -> float:
    """GPU memory for the model, the carrier's context and ``n`` stream slots by the engine's own numbers (yskn_ms_info: the KV bytes
    of one position of one sequence in its KV format, the bytes of one slot besides its KV): (n + 1) x ctx x kv_bytes + the carrier's
    position table + n x (slot_bytes + SLOT_ALLOC_MIB) + the files, the overhead and the margin."""
    return (files_bytes / MIB + overhead_mib(weights_bytes, tight=tight) + MARGIN_MIB + int(extra_margin_mib)
            + (ctx * (kv_bytes + POSITION_TABLE_BYTES) + n * (ctx * kv_bytes + slot_bytes + SLOT_ALLOC_MIB * MIB)) / MIB)


def check_parallel(pack, plan: Optional[ContextPlan], info, n: int) -> Tuple[int, Optional[str]]:
    """After the model is open: how many of ``n`` stream slots to make, by what the engine says of itself (``info``, a
    :class:`yasakani.engine.MsInfo`): 1 when the multi-stream pass does not take the engine's settings (e.g. an 8-bit KV), else the
    most slots up to ``n`` whose KV (in the engine's own KV format) fits the free memory the plan was made for.  Returns that number
    and a note (None when it is ``n``).  Without a known free memory the number stays ``n`` (a binding that does not fit fails, and the
    server then serves one request at a time)."""
    n = int(n)
    if info.unsupported:
        return 1, ("note: --parallel %d is off: the multi-stream pass does not take this engine's settings (%s); serving one request "
                   "at a time" % (n, info.reason))
    if plan is None or plan.free_mib is None:
        return n, None
    w = pack.weights.stat().st_size
    files = w + pack.draft.stat().st_size + (pack.draft_head.stat().st_size if info.draft_head else 0)
    tight = bool(getattr(plan, "tight", False))
    extra_margin = int(getattr(plan, "extra_margin_mib", 0))
    m = n
    room = plan.free_mib - plan.reserve_mib      # --prefill new on a card under FULL_CONTEXT_MIN_TOTAL_MIB keeps its reserve
    kept = " (besides %d MiB kept for the new prompt reading)" % plan.reserve_mib if plan.reserve_mib else ""
    while m >= 2 and parallel_need_mib(files, w, info.max_ctx, m, info.kv_bytes_per_position, info.slot_bytes,
                                       tight=tight, extra_margin_mib=extra_margin) > room:
        m -= 1
    if m == n:
        return n, None
    need = parallel_need_mib(files, w, info.max_ctx, n, info.kv_bytes_per_position, info.slot_bytes,
                             tight=tight, extra_margin_mib=extra_margin)
    if m >= 2:
        return m, ("note: by the engine's own numbers %d requests with %d tokens of context each need about %d MiB and %d MiB are free%s; "
                   "serving %d at a time" % (n, info.max_ctx, need, room, kept, m))
    return 1, ("note: by the engine's own numbers %d requests with %d tokens of context each need about %d MiB and %d MiB are free%s, and "
               "not even 2 fit; serving one request at a time" % (n, info.max_ctx, need, room, kept))


# ---- Inkling-2 (0.3.2).  Its engine reserves the key/value cache of the whole context, the rings of the rollback positions and its
# work areas when the model is loaded.  Measured on the RTX 5090 (Windows 11, the 0.3.1 engine library, the converted quality folder
# of Hugging Face, 15,052,423,172 B of weights and a 209,688,040 B drafter; nvidia-smi's memory in use before the load, after the load
# and the warm-up, and after one answer to a prompt of 3,923 tokens; contexts 8,192, 16,384 and 32,768, drafter on and off, rollback 512
# and the engine's own 64).
INK2_EXTRA_BYTES_PER_POSITION = _GPU_PROJ["INK2_EXTRA_BYTES_PER_POSITION"]      # the engine took 77,824 B per position of context; config.json's cache gives 65,536 of them
INK2_DRAFT_BYTES_PER_POSITION = _GPU_PROJ["INK2_DRAFT_BYTES_PER_POSITION"]      # with the drafter loaded: 87,296 B per position (9,472 more), rounded up
INK2_ENGINE_ROLLBACK = _GPU_PROJ["INK2_ENGINE_ROLLBACK"]                        # the engine's own rollback positions, part of the overhead below
INK2_ROLLBACK_MIB_PER_POSITION = _GPU_PROJ["INK2_ROLLBACK_MIB_PER_POSITION"]    # 512 rollback positions took 801 MiB more than the engine's own 64 (1.79 MiB each)
INK2_OVERHEAD_MIB = _GPU_PROJ["INK2_OVERHEAD_MIB"]                              # the rest above the files, the cache and the rollback rings: 1,511 to 1,732 MiB measured
INK2_FAST_OVERHEAD_MIB = _GPU_PROJ["INK2_FAST_OVERHEAD_MIB"]                    # the fast path (0.3.3) on top: passes of 256 rows, BF16 copies, partials (384 to 470 MiB)
INK2_CONTEXT_STEP = _GPU_PROJ["INK2_CONTEXT_STEP"]                              # a context chosen from the free memory is a multiple of this
INK2_MIN_CONTEXT = _GPU_PROJ["INK2_MIN_CONTEXT"]                                # below this the model is not loaded (give --max-ctx to try a smaller one)


# The image tower of Inkling-2 Mini, loaded after the model when image input is on.  Measured on the RTX 5090: the
# weights are the 422 bfloat16 tensors (636,512,256 B); the encoder's scratch is reserved at load for the per-image cap
# (88,821,760 B at 1,024 image tokens, 355,225,600 B at 4,096: 20,480 B + 86,720 B per image token); the feature buffer holds
# the image vectors of one request (bfloat16, 2,304 values per image token).
INK2_VISION_WEIGHTS_BYTES = _GPU_PROJ["INK2_VISION_WEIGHTS_BYTES"]
INK2_VISION_SCRATCH_BYTES = _GPU_PROJ["INK2_VISION_SCRATCH_BYTES"]
INK2_VISION_SCRATCH_BYTES_PER_TOKEN = _GPU_PROJ["INK2_VISION_SCRATCH_BYTES_PER_TOKEN"]
INK2_VISION_FEATURE_BYTES_PER_ROW = _GPU_PROJ["INK2_VISION_FEATURE_BYTES_PER_ROW"]


def ink2_vision_mib(max_image_tokens: int, max_feature_rows: int, weights: bool = True) -> float:
    """GPU memory of the image tower: its weights (``weights`` False when the caller already counts them in the files, as for
    the published safetensors file, which holds them), the scratch of ``max_image_tokens`` per image and the feature buffer of
    ``max_feature_rows`` image tokens per request."""
    n = (INK2_VISION_WEIGHTS_BYTES if weights else 0) + INK2_VISION_SCRATCH_BYTES
    n += INK2_VISION_SCRATCH_BYTES_PER_TOKEN * int(max_image_tokens) + INK2_VISION_FEATURE_BYTES_PER_ROW * int(max_feature_rows)
    return n / MIB


def ink2_rollback_mib(rollback: int) -> float:
    """GPU memory of ``rollback`` rollback positions beyond the engine's own (0 = the engine's own 64)."""
    return max(0, int(rollback) - INK2_ENGINE_ROLLBACK) * INK2_ROLLBACK_MIB_PER_POSITION if rollback else 0.0


def ink2_context(free_mib: float, files_bytes: int, bytes_per_position: int, default_ctx: int, rollback: int, fast: bool = False,
                 vision_mib: float = 0.0) -> int:
    """The context of an Inkling-2 folder for ``free_mib`` MiB of free GPU memory: ``default_ctx`` (the folder's) when it fits, else
    the longest multiple of INK2_CONTEXT_STEP that fits, 0 when not even INK2_MIN_CONTEXT fits.  ``files_bytes`` = the weights and,
    when it is loaded, the drafter; ``bytes_per_position`` = the engine's per position of context (ink2_bytes_per_position);
    ``fast``: the fast path of 0.3.3 (INK2_FAST_OVERHEAD_MIB more); ``vision_mib``: the image tower when it will be loaded
    (ink2_vision_mib; 0 when image input is off or the folder has none)."""
    topo = _rp_single_topology(free_mib)
    prof = _RpMemoryProfile(
        family="inkling2",
        sharded_weights_bytes=int(files_bytes),
        fixed_state_extra_mib=ink2_rollback_mib(rollback) + float(vision_mib),
        kv_bytes_per_token=float(bytes_per_position),
        overhead_mib=float(ink2_overhead_mib(fast)),
        margin_mib=float(MARGIN_MIB),
        model_max_ctx=int(default_ctx),
        min_ctx=INK2_MIN_CONTEXT,
        ctx_step=INK2_CONTEXT_STEP,
    )
    ctx, _ = _rp_vram_budget_fit(topo, prof, cap_ctx=int(default_ctx))
    return ctx


def ink2_overhead_mib(fast: bool = False) -> int:
    return INK2_OVERHEAD_MIB + (INK2_FAST_OVERHEAD_MIB if fast else 0)


def ink2_bytes_per_position(cache_bytes: int, drafter: bool, fast: bool = False, *, tp: int = 1) -> int:
    """What the engine takes per position of context: the cache of config.json (``cache_bytes``) and the measured rest.  With the
    fast path the attention scores of the full-attention visits need no buffer per position (their cache is 8-bit: give
    ``cache_bytes`` of inkling2.bytes_per_position(config, mxfp8=True))."""
    extra = 0 if fast else INK2_EXTRA_BYTES_PER_POSITION
    return (int(cache_bytes) + extra) // tp + (INK2_DRAFT_BYTES_PER_POSITION if drafter else 0)


def ink2_need_mib(ctx: int, files_bytes: int, bytes_per_position: int, rollback: int, fast: bool = False,
                  vision_mib: float = 0.0) -> int:
    """The free GPU memory a context of ``ctx`` positions needs by the rule of ink2_context (for the message when it does not fit)."""
    return int(files_bytes / MIB + ink2_overhead_mib(fast) + ink2_rollback_mib(rollback) + MARGIN_MIB + float(vision_mib)
               + ctx * bytes_per_position / MIB) + 1
