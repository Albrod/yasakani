# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""ctypes binding for the unified YASAKANI v2 control-plane C99 ABI (`include/yskn_v2_abi.h`)."""
from __future__ import annotations

import ctypes as C
from ctypes import c_char as char
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ._native import YasakaniError, _ensure_wsl_ptxjit_preloaded, find_library, pci_bus_order

YSKN_V2_ABI_VERSION = 20000

# Status codes (yskn_v2_status)
YSKN_V2_OK = 0
YSKN_V2_ERR_INVALID_ARG = -1
YSKN_V2_ERR_OOM = -2
YSKN_V2_ERR_BACKEND = -3
YSKN_V2_ERR_UNSUPPORTED_CAP = -4
YSKN_V2_ERR_CANCELLED = -5
YSKN_V2_ERR_CTX_OVERFLOW = -6

V2_STATUS_NAMES: Dict[int, str] = {
    YSKN_V2_OK: "YSKN_V2_OK",
    YSKN_V2_ERR_INVALID_ARG: "YSKN_V2_ERR_INVALID_ARG",
    YSKN_V2_ERR_OOM: "YSKN_V2_ERR_OOM",
    YSKN_V2_ERR_BACKEND: "YSKN_V2_ERR_BACKEND",
    YSKN_V2_ERR_UNSUPPORTED_CAP: "YSKN_V2_ERR_UNSUPPORTED_CAP",
    YSKN_V2_ERR_CANCELLED: "YSKN_V2_ERR_CANCELLED",
    YSKN_V2_ERR_CTX_OVERFLOW: "YSKN_V2_ERR_CTX_OVERFLOW",
}

# 64-bit capability bitmask (bits 0..19 defined; bits 20..63 reserved 0)
YSKN_CAP_ROTG4_KV = 1 << 0
YSKN_CAP_VERIFY_COMMIT = 1 << 1
YSKN_CAP_TRUNCATE = 1 << 2
YSKN_CAP_SUPPRESS = 1 << 3
YSKN_CAP_STEER = 1 << 4
YSKN_CAP_MID_PREFILL_CANCEL = 1 << 5
YSKN_CAP_SPEC_MTP = 1 << 6
YSKN_CAP_SPEC_DFLASH2 = 1 << 7
YSKN_CAP_SPEC_TREE = 1 << 8
YSKN_CAP_PREFIX_CACHE = 1 << 9
YSKN_CAP_MULTISTREAM = 1 << 10
YSKN_CAP_MS_SAVE_RESTORE = 1 << 11
YSKN_CAP_VISION = 1 << 12
YSKN_CAP_TP2 = 1 << 13
YSKN_CAP_PACKED_DENSE = 1 << 14
YSKN_CAP_EXACT_SUM = 1 << 15
YSKN_CAP_WIDE_COPY = 1 << 16
YSKN_CAP_LOOP_WEIGHTS = 1 << 17
YSKN_CAP_HOST_EMU = 1 << 18
YSKN_CAP_HIP_BACKEND = 1 << 19
YSKN_CAP_KNOWN_MASK = (1 << 20) - 1

YSKN_CAP_NAMES: Dict[int, str] = {
    YSKN_CAP_ROTG4_KV: "ROTG4_KV",
    YSKN_CAP_VERIFY_COMMIT: "VERIFY_COMMIT",
    YSKN_CAP_TRUNCATE: "TRUNCATE",
    YSKN_CAP_SUPPRESS: "SUPPRESS",
    YSKN_CAP_STEER: "STEER",
    YSKN_CAP_MID_PREFILL_CANCEL: "MID_PREFILL_CANCEL",
    YSKN_CAP_SPEC_MTP: "SPEC_MTP",
    YSKN_CAP_SPEC_DFLASH2: "SPEC_DFLASH2",
    YSKN_CAP_SPEC_TREE: "SPEC_TREE",
    YSKN_CAP_PREFIX_CACHE: "PREFIX_CACHE",
    YSKN_CAP_MULTISTREAM: "MULTISTREAM",
    YSKN_CAP_MS_SAVE_RESTORE: "MS_SAVE_RESTORE",
    YSKN_CAP_VISION: "VISION",
    YSKN_CAP_TP2: "TP2",
    YSKN_CAP_PACKED_DENSE: "PACKED_DENSE",
    YSKN_CAP_EXACT_SUM: "EXACT_SUM",
    YSKN_CAP_WIDE_COPY: "WIDE_COPY",
    YSKN_CAP_LOOP_WEIGHTS: "LOOP_WEIGHTS",
    YSKN_CAP_HOST_EMU: "HOST_EMU",
    YSKN_CAP_HIP_BACKEND: "HIP_BACKEND",
}

P = C.c_void_p
CS = C.c_char_p
I32 = C.c_int32
U32 = C.c_uint32
U64 = C.c_uint64


class V2NativeError(YasakaniError):
    """Structured error raised when a yskn_v2_* call fails."""

    def __init__(self, code: int, message: str) -> None:
        self.code = int(code)
        self.message = str(message)
        name = V2_STATUS_NAMES.get(self.code, f"ERR({self.code})")
        super().__init__(f"{name} ({self.code}): {self.message}" if self.message else f"{name} ({self.code})")


class V2OpenParams(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("max_ctx", C.c_int32),
        ("device", C.c_int32),
        ("tp_devs", C.POINTER(C.c_int32)),
        ("n_tp_devs", C.c_int32),
        ("flags", C.c_uint32),
        ("backend", C.c_char_p),
        ("draft_path", C.c_char_p),
        ("vision_path", C.c_char_p),
    ]

    def __init__(
        self,
        *,
        max_ctx: int = 0,
        device: int = 0,
        tp_devs=None,
        n_tp_devs: int = 0,
        flags: int = 0,
        backend: Optional[bytes] = None,
        draft_path: Optional[bytes] = None,
        vision_path: Optional[bytes] = None,
    ) -> None:
        super().__init__(
            struct_size=C.sizeof(V2OpenParams),
            max_ctx=int(max_ctx),
            device=int(device),
            tp_devs=tp_devs,
            n_tp_devs=int(n_tp_devs),
            flags=int(flags),
            backend=backend,
            draft_path=draft_path,
            vision_path=vision_path,
        )


class V2Info(C.Structure):
    _fields_ = [
        ("struct_size", C.c_uint32),
        ("arch", char * 32),
        ("kv_format", char * 16),
        ("vocab_size", C.c_int32),
        ("hidden_size", C.c_int32),
        ("num_layers", C.c_int32),
        ("max_ctx", C.c_int32),
        ("tp_size", C.c_int32),
        ("caps", C.c_uint64),
    ]

    def __init__(self) -> None:
        super().__init__(struct_size=C.sizeof(V2Info))

    @property
    def arch_str(self) -> str:
        return bytes(self.arch).split(b"\x00", 1)[0].decode("utf-8", "replace")

    @property
    def kv_format_str(self) -> str:
        return bytes(self.kv_format).split(b"\x00", 1)[0].decode("utf-8", "replace")


V2_SIGNATURES: Dict[str, Tuple[list, object]] = {
    # Lifecycle, metadata, and error handling
    "yskn_v2_abi_version": ([], I32),
    "yskn_v2_build_info": ([], CS),
    "yskn_v2_last_error": ([], CS),
    "yskn_v2_open": ([CS, C.POINTER(V2OpenParams)], P),
    "yskn_v2_close": ([P], None),
    "yskn_v2_caps": ([P], U64),
    "yskn_v2_get_info": ([P, C.POINTER(V2Info)], I32),
    "yskn_v2_reset": ([P], I32),
    "yskn_v2_position": ([P], I32),
    "yskn_v2_cancel": ([P], I32),
    "yskn_v2_set_opt": ([P, I32, I32], I32),
    # Core inference
    "yskn_v2_prefill": ([P, P, I32, P], I32),
    "yskn_v2_step": ([P, I32, P, P], I32),
    "yskn_v2_verify": ([P, P, P, I32, I32, P, P, P, P], I32),
    "yskn_v2_commit": ([P, I32], I32),
    "yskn_v2_truncate": ([P, I32], I32),
    "yskn_v2_logits": ([P, I32, I32, P], I32),
    "yskn_v2_set_suppress": ([P, P, I32], I32),
    "yskn_v2_state_hash": ([P, P, I32, P], I32),
    # Directional steering
    "yskn_v2_steer_add": ([P, CS], I32),
    "yskn_v2_steer_clear": ([P], I32),
    "yskn_v2_steer_info": ([P, P, P], I32),
    # Vision
    "yskn_v2_vision_load": ([P, CS, I32, I32], I32),
    "yskn_v2_vision_unload": ([P], I32),
    "yskn_v2_vision_encode_rgb": ([P, P, I32, I32, I32, P, P], I32),
    "yskn_v2_vision_prefill": ([P, P, P, I32, P], I32),
    "yskn_v2_vision_set_features": ([P, P, P, I32, P, I32, I32], I32),
    # Multi-stream parallel execution
    "yskn_v2_ms_info": ([P, P, I32, P], I32),
    "yskn_v2_ms_bind": ([P, P, I32, I32], I32),
    "yskn_v2_ms_opt": ([P, I32, I32], I32),
    "yskn_v2_ms_load": ([P, I32, P], I32),
    "yskn_v2_ms_unload": ([P, I32, P, I32], I32),
    "yskn_v2_ms_set_sampling": ([P, I32, I32, I32, I32, I32, I32, U32], I32),
    "yskn_v2_ms_draft": ([P, I32, P, P, P, I32], I32),
    "yskn_v2_ms_step": ([P, I32, P, P, I32, P, P, P, P], I32),
    "yskn_v2_ms_commit": ([P, I32, P, P], I32),
    "yskn_v2_ms_flush": ([P], I32),
    "yskn_v2_ms_save_bytes": ([P, I32, P], I32),
    "yskn_v2_ms_save": ([P, I32, P, U64, P], I32),
    "yskn_v2_ms_restore": ([P, I32, P, U64], I32),
}


def decode_caps(caps_mask: int) -> List[str]:
    """Return human-readable capability names set in ``caps_mask`` in ascending bit order."""
    mask = int(caps_mask)
    return [name for bit, name in YSKN_CAP_NAMES.items() if (mask & bit) != 0]


def make_open_params(
    *,
    max_ctx: int = 0,
    device: int = 0,
    tp_devs: Optional[Sequence[int]] = None,
    flags: int = 0,
    backend: Optional[str] = None,
    draft_path: Optional[str] = None,
    vision_path: Optional[str] = None,
) -> Tuple[V2OpenParams, Tuple[object, ...]]:
    """Build a ``V2OpenParams`` struct and keep backing buffers alive in the returned tuple."""
    keepalive: List[object] = []
    tp_ptr = None
    n_tp = 0
    if tp_devs:
        arr_t = C.c_int32 * len(tp_devs)
        arr = arr_t(*(int(d) for d in tp_devs))
        keepalive.append(arr)
        tp_ptr = C.cast(arr, C.POINTER(C.c_int32))
        n_tp = len(tp_devs)
    be_b = backend.encode("utf-8") if backend else None
    dp_b = draft_path.encode("utf-8") if draft_path else None
    vp_b = vision_path.encode("utf-8") if vision_path else None
    keepalive.extend([be_b, dp_b, vp_b])
    params = V2OpenParams(
        max_ctx=max_ctx,
        device=device,
        tp_devs=tp_ptr,
        n_tp_devs=n_tp,
        flags=flags,
        backend=be_b,
        draft_path=dp_b,
        vision_path=vp_b,
    )
    return params, tuple(keepalive)


class V2NativeLib:
    """Loaded `yskn` library with typed `yskn_v2_*` bindings and safe control-plane helpers."""

    def __init__(self, path: Optional[str] = None, *, strict_version: bool = True) -> None:
        self.path: Path = find_library(path)
        pci_bus_order()
        _ensure_wsl_ptxjit_preloaded()
        try:
            self.dll = C.CDLL(str(self.path))
        except OSError as ex:
            raise YasakaniError(f"failed to load engine library {self.path}: {ex}") from ex

        self.fn: Dict[str, object] = {}
        missing: List[str] = []
        for name, (argtypes, restype) in V2_SIGNATURES.items():
            f = getattr(self.dll, name, None)
            if f is None:
                missing.append(name)
                continue
            f.argtypes = argtypes
            f.restype = restype
            self.fn[name] = f
        if missing:
            raise YasakaniError("engine library is missing v2 exports: " + ", ".join(missing))

        if strict_version:
            ver = self.abi_version()
            if ver != YSKN_V2_ABI_VERSION:
                raise YasakaniError(
                    f"v2 ABI version mismatch: library reports {ver}, expected {YSKN_V2_ABI_VERSION}"
                )

    def abi_version(self) -> int:
        return int(self.fn["yskn_v2_abi_version"]())

    def build_info(self) -> str:
        raw = self.fn["yskn_v2_build_info"]()
        return raw.decode("utf-8", "replace") if raw else ""

    def last_error(self) -> str:
        raw = self.fn["yskn_v2_last_error"]()
        return raw.decode("utf-8", "replace") if raw else ""

    def check_status(self, rc: int, op: str = "yskn_v2") -> int:
        code = int(rc)
        if code < 0:
            err = self.last_error() or f"{op} failed"
            raise V2NativeError(code, err)
        return code

    def open(
        self,
        model_path: str | Path,
        params: Optional[V2OpenParams] = None,
    ) -> int:
        p_bytes = str(model_path).encode("utf-8")
        p_ptr = C.byref(params) if params is not None else None
        handle = self.fn["yskn_v2_open"](p_bytes, p_ptr)
        if not handle:
            raise V2NativeError(YSKN_V2_ERR_BACKEND, self.last_error() or "yskn_v2_open failed")
        return int(handle)

    def close(self, handle: Optional[int]) -> None:
        self.fn["yskn_v2_close"](handle)

    def caps(self, handle: Optional[int]) -> int:
        return int(self.fn["yskn_v2_caps"](handle))

    def has_cap(self, handle: Optional[int], cap_bit: int) -> bool:
        return (self.caps(handle) & int(cap_bit)) != 0

    def get_info(self, handle: Optional[int]) -> V2Info:
        info = V2Info()
        rc = self.fn["yskn_v2_get_info"](handle, C.byref(info))
        self.check_status(rc, "yskn_v2_get_info")
        return info

    def reset(self, handle: Optional[int]) -> int:
        return self.check_status(self.fn["yskn_v2_reset"](handle), "yskn_v2_reset")

    def position(self, handle: Optional[int]) -> int:
        return int(self.fn["yskn_v2_position"](handle))

    def cancel(self, handle: Optional[int]) -> int:
        """Lock-free NO_CUDA cancellation request; safe to invoke with None/0 (returns status code)."""
        return int(self.fn["yskn_v2_cancel"](handle))

    def set_opt(self, handle: Optional[int], key: int, value: int) -> int:
        return self.check_status(self.fn["yskn_v2_set_opt"](handle, int(key), int(value)), "yskn_v2_set_opt")

    def steer_add(self, handle: Optional[int], spec: str) -> int:
        return self.check_status(
            self.fn["yskn_v2_steer_add"](handle, spec.encode("utf-8")),
            "yskn_v2_steer_add",
        )

    def steer_clear(self, handle: Optional[int]) -> int:
        return self.check_status(self.fn["yskn_v2_steer_clear"](handle), "yskn_v2_steer_clear")

    def steer_info(self, handle: Optional[int]) -> Tuple[int, int]:
        cnt = C.c_int32(0)
        vram = C.c_uint64(0)
        rc = self.fn["yskn_v2_steer_info"](handle, C.addressof(cnt), C.addressof(vram))
        self.check_status(rc, "yskn_v2_steer_info")
        return int(cnt.value), int(vram.value)
