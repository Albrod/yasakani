# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unified Inkling-2 6-step port tests (static hygiene + live ctypes verification)."""
from __future__ import annotations

import ctypes
import json
import math
import os
import re
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Optional

import numpy as np

from tests import support  # noqa: F401
from yasakani._ink2_native import Ink2Config

REPO_ROOT = Path(__file__).resolve().parents[2]
INK2_DIR = REPO_ROOT / "src" / "inkling2"

CAP_DFLASH2 = 64
CAP_TREE = 128
CAP_SUPPRESS = 256
CAP_PREFIX_CACHE = 512
CAP_STEER = 1024
CAP_CANCEL = 2048

REQUIRED_EXT_EXPORTS = (
    "ink2_set_suppress",
    "ink2_cancel",
    "ink2_cancel_clear",
    "ink2_is_cancelled",
    "ink2_steer_add",
    "ink2_steer_clear",
    "ink2_steer_info",
    "ink2_prefix_cache_enable",
    "ink2_prefix_cache_clear",
    "ink2_prefix_cache_save",
    "ink2_prefix_cache_stats",
    "ink2_tree_select",
    "ink2_tree_build_suffix",
    "ink2_tree_commit",
    "ink2_tree_info",
    "ink2_dflash_load_config",
    "ink2_dflash_validate",
    "ink2_dflash_active",
    "ink2_dflash_unload",
    "ink2_accept_tokens",
    "ink2_accept_tokens_sparse",
    "ink2_probe_file",
    "ink2_load_safetensors_manifest",
    "ink2_load_file",
)


class Ink2TreeSpec(ctypes.Structure):
    _fields_ = [
        ("M", ctypes.c_int),
        ("max_depth", ctypes.c_int),
        ("tok", ctypes.c_int * 12),
        ("p1", ctypes.c_int8 * 12),
        ("p2", ctypes.c_int8 * 12),
        ("p3", ctypes.c_int8 * 12),
        ("depth", ctypes.c_uint8 * 12),
        ("anc_mask", ctypes.c_uint32 * 12),
    ]


class Ink2DFlashConfig(ctypes.Structure):
    _fields_ = [
        ("hidden", ctypes.c_int),
        ("num_layers", ctypes.c_int),
        ("hq", ctypes.c_int),
        ("hkv", ctypes.c_int),
        ("head_dim", ctypes.c_int),
        ("ffn", ctypes.c_int),
        ("swa", ctypes.c_int),
        ("block", ctypes.c_int),
        ("conv_group_size", ctypes.c_int),
        ("conv_kernel_size", ctypes.c_int),
        ("selector_rank", ctypes.c_int),
        ("selector_top_k", ctypes.c_int),
        ("mask_token_id", ctypes.c_int),
        ("vocab_padded", ctypes.c_int),
        ("after_correction", ctypes.c_int),
        ("taps", ctypes.c_int * 4),
        ("rope_theta", ctypes.c_float),
        ("rms_eps", ctypes.c_float),
        ("logit_softcap", ctypes.c_float),
    ]


class Ink2FileProbe(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_int),
        ("version", ctypes.c_int),
        ("tensor_count", ctypes.c_int),
        ("crc_ok", ctypes.c_int),
        ("file_bytes", ctypes.c_longlong),
        ("header_bytes", ctypes.c_longlong),
        ("data_offset", ctypes.c_longlong),
    ]


def _find_ink2_dll() -> Optional[Path]:
    env_p = os.environ.get("YASAKANI_TEST_INK2_DLL")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    for rel in (
        "build/inkling2/yskn_inkling2.dll",
        "build/inkling2/ink2_host.dll",
        "build/inkling2/libyskn_inkling2.so",
    ):
        cand = REPO_ROOT / rel
        if cand.is_file():
            return cand
    return None


def _bind_ext(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cll = ctypes.c_longlong
    cull = ctypes.c_ulonglong
    cf = ctypes.c_float
    cp = ctypes.c_char_p

    lib.ink2_abi_version.argtypes = []
    lib.ink2_abi_version.restype = ci
    lib.ink2_capabilities.argtypes = []
    lib.ink2_capabilities.restype = ci
    lib.ink2_create.argtypes = [ctypes.POINTER(Ink2Config), cp]
    lib.ink2_create.restype = vp
    lib.ink2_destroy.argtypes = [vp]
    lib.ink2_destroy.restype = None
    lib.ink2_last_error.argtypes = [vp]
    lib.ink2_last_error.restype = cp
    lib.ink2_set_tensor.argtypes = [vp, cp, vp, cll]
    lib.ink2_set_tensor.restype = ci
    lib.ink2_finalize.argtypes = [vp]
    lib.ink2_finalize.restype = ci
    lib.ink2_reset.argtypes = [vp]
    lib.ink2_reset.restype = ci
    lib.ink2_set_option.argtypes = [vp, cp, ci]
    lib.ink2_set_option.restype = ci
    lib.ink2_step.argtypes = [vp, ci, vp]
    lib.ink2_step.restype = ci
    lib.ink2_step_top1.argtypes = [vp, ci, ctypes.POINTER(ci)]
    lib.ink2_step_top1.restype = ci
    lib.ink2_feed_many.argtypes = [vp, vp, ci]
    lib.ink2_feed_many.restype = ci
    lib.ink2_step_many.argtypes = [vp, vp, ci, vp, vp, vp]
    lib.ink2_step_many.restype = ci
    lib.ink2_position.argtypes = [vp]
    lib.ink2_position.restype = ci
    lib.ink2_selftest.argtypes = [cp, cp, ci]
    lib.ink2_selftest.restype = ci

    lib.ink2_set_suppress.argtypes = [vp, vp, ci]
    lib.ink2_set_suppress.restype = ci
    lib.ink2_cancel.argtypes = [vp]
    lib.ink2_cancel.restype = ci
    lib.ink2_cancel_clear.argtypes = [vp]
    lib.ink2_cancel_clear.restype = ci
    lib.ink2_is_cancelled.argtypes = [vp]
    lib.ink2_is_cancelled.restype = ci
    lib.ink2_steer_add.argtypes = [vp, cp]
    lib.ink2_steer_add.restype = ci
    lib.ink2_steer_clear.argtypes = [vp]
    lib.ink2_steer_clear.restype = ci
    lib.ink2_steer_info.argtypes = [vp, ctypes.POINTER(ci), ctypes.POINTER(cll)]
    lib.ink2_steer_info.restype = ci

    lib.ink2_prefix_cache_enable.argtypes = [vp, ci]
    lib.ink2_prefix_cache_enable.restype = ci
    lib.ink2_prefix_cache_clear.argtypes = [vp]
    lib.ink2_prefix_cache_clear.restype = ci
    lib.ink2_prefix_cache_save.argtypes = [vp]
    lib.ink2_prefix_cache_save.restype = ci
    lib.ink2_prefix_cache_stats.argtypes = [
        vp, ctypes.POINTER(ci), ctypes.POINTER(ci),
        ctypes.POINTER(cll), ctypes.POINTER(cll),
        ctypes.POINTER(cll), ctypes.POINTER(cll),
    ]
    lib.ink2_prefix_cache_stats.restype = ci

    lib.ink2_tree_select.argtypes = [
        vp, vp, vp, vp, ci, ci, ci, cf, ctypes.POINTER(Ink2TreeSpec)
    ]
    lib.ink2_tree_select.restype = ci
    lib.ink2_tree_build_suffix.argtypes = [
        vp, ci, ci, ci, ci, ctypes.POINTER(Ink2TreeSpec)
    ]
    lib.ink2_tree_build_suffix.restype = ci
    lib.ink2_tree_commit.argtypes = [vp, vp, ci, vp, ci, vp, vp, vp, vp]
    lib.ink2_tree_commit.restype = ci
    lib.ink2_tree_info.argtypes = [vp, ctypes.POINTER(ci), ctypes.POINTER(ci), ctypes.POINTER(ci)]
    lib.ink2_tree_info.restype = ci

    lib.ink2_dflash_load_config.argtypes = [vp, cp, ctypes.POINTER(Ink2DFlashConfig)]
    lib.ink2_dflash_load_config.restype = ci
    lib.ink2_dflash_validate.argtypes = [vp, cp, cp, ci]
    lib.ink2_dflash_validate.restype = ci
    lib.ink2_dflash_active.argtypes = [vp]
    lib.ink2_dflash_active.restype = ci
    lib.ink2_dflash_unload.argtypes = [vp]
    lib.ink2_dflash_unload.restype = ci

    lib.ink2_accept_tokens.argtypes = [vp, vp, ci, ci, vp, vp, vp, cf, ci, cf, cf, cull, cll]
    lib.ink2_accept_tokens.restype = ci
    lib.ink2_accept_tokens_sparse.argtypes = [vp, vp, ci, ci, vp, vp, vp, ci, vp, cf, ci, cf, cf, cull, cll]
    lib.ink2_accept_tokens_sparse.restype = ci

    lib.ink2_probe_file.argtypes = [cp, ctypes.POINTER(Ink2FileProbe), cp, ci]
    lib.ink2_probe_file.restype = ci
    lib.ink2_load_safetensors_manifest.argtypes = [cp, cp, ci, ctypes.POINTER(ci), cp, ci]
    lib.ink2_load_safetensors_manifest.restype = ci
    lib.ink2_load_file.argtypes = [vp, cp, cp, cp, ci]
    lib.ink2_load_file.restype = ci
    return lib


def _make_tiny_host_engine(lib: ctypes.CDLL):
    """Build a minimal 2-layer Inkling-2 engine on the CPU Fiber emulator for fast live API tests."""
    cfg = Ink2Config()
    cfg.vocab = 32
    cfg.embed_rows = 32
    cfg.hidden = 64
    cfg.layers = 2
    cfg.nh_full = 1
    cfg.nkv_full = 1
    cfg.hd_full = 128
    cfg.nh_sw = 1
    cfg.nkv_sw = 1
    cfg.hd_sw = 128
    cfg.window = 16
    cfg.d_rel = 8
    cfg.rel_extent = 16
    cfg.conv_k = 4
    cfg.expert_inner = 32
    cfg.experts = 4
    cfg.top_k = 2
    cfg.bar_block = 1
    cfg.loop_start = 1
    cfg.loop_end = 2
    cfg.loop_passes = 2
    cfg.gate_rank = 8
    cfg.n_floor = 16
    cfg.max_positions = 32
    cfg.eps = 1e-6
    cfg.qk_thr = 22.627417
    cfg.rel_thr = 8.0
    cfg.alpha = 0.1
    cfg.route_scale = 8.0
    cfg.gate_cap = 4.0
    cfg.up_cap = 25.0
    cfg.logit_cap = 30.0
    cfg.sliding[0] = 1
    cfg.sliding[1] = 0

    h = lib.ink2_create(ctypes.byref(cfg), b"host")
    if not h:
        raise RuntimeError(f"ink2_create failed: {lib.ink2_last_error(None)}")

    rng = np.random.default_rng(12345)

    def put_bf16(name: str, count: int, scale: float = 0.05) -> None:
        arr = (rng.normal(0.0, scale, size=count).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        rc = lib.ink2_set_tensor(h, name.encode(), arr.ctypes.data, arr.nbytes)
        if rc != 0:
            raise RuntimeError(f"set_tensor({name}) failed: {lib.ink2_last_error(h)}")

    def put_f32(name: str, count: int, scale: float = 0.05) -> None:
        arr = rng.normal(0.0, scale, size=count).astype(np.float32)
        rc = lib.ink2_set_tensor(h, name.encode(), arr.ctypes.data, arr.nbytes)
        if rc != 0:
            raise RuntimeError(f"set_tensor({name}) failed: {lib.ink2_last_error(h)}")

    def put_u8(name: str, count: int, val: int = 127) -> None:
        arr = np.full(count, val, dtype=np.uint8)
        rc = lib.ink2_set_tensor(h, name.encode(), arr.ctypes.data, arr.nbytes)
        if rc != 0:
            raise RuntimeError(f"set_tensor({name}) failed: {lib.ink2_last_error(h)}")

    H, I, E, K, R = cfg.hidden, cfg.expert_inner, cfg.experts, cfg.conv_k, cfg.gate_rank
    put_bf16("embed", cfg.embed_rows * H, 0.2)
    put_bf16("embed_norm", H, 0.5)
    put_bf16("norm", H, 0.5)
    put_bf16("unembed", cfg.vocab * H, 0.2)
    put_f32("output_query", H, 0.1)
    put_f32("msg_q", (cfg.loop_end - cfg.loop_start) * 4 * H, 0.1)

    for i in range(cfg.layers):
        p = f"L{i}."
        sliding = cfg.sliding[i] != 0
        nh, nkv, hd = (cfg.nh_sw, cfg.nkv_sw, cfg.hd_sw) if sliding else (cfg.nh_full, cfg.nkv_full, cfg.hd_full)
        rel_ext = cfg.window if sliding else cfg.rel_extent
        nq = 1 if sliding else 3
        A, C = nh * hd, nkv * hd
        if i > 0:
            put_f32(p + "attn_query", nq * H)
        put_f32(p + "mlp_query", H)
        if sliding:
            put_bf16(p + "attn_norm", H, 0.5)
            put_bf16(p + "k_conv", C * K)
            put_bf16(p + "v_conv", C * K)
        else:
            put_bf16(p + "q_norm", H, 0.5)
            put_bf16(p + "k_norm", H, 0.5)
            put_bf16(p + "v_norm", H, 0.5)
            put_bf16(p + "k_static", K * C)
            put_bf16(p + "v_static", K * C)
            put_bf16(p + "k_wproj", nkv * K * H)
            put_bf16(p + "v_wproj", nkv * K * H)
        put_bf16(p + "mlp_norm", H, 0.5)
        put_bf16(p + "wq", A * H)
        put_bf16(p + "wk", C * H)
        put_bf16(p + "wv", C * H)
        put_bf16(p + "wr", nh * cfg.d_rel * H)
        put_bf16(p + "wo", H * A)
        put_bf16(p + "w_gate", A * H)
        put_bf16(p + "w_sink", nh * H)
        put_bf16(p + "q_scale", A, 0.5)
        put_bf16(p + "rel_scale", nh * cfg.d_rel, 0.5)
        put_bf16(p + "rel_proj", cfg.d_rel * rel_ext)
        put_bf16(p + "attn_sconv", H * K)
        put_bf16(p + "mlp_sconv", H * K)
        put_bf16(p + "router_w", E * H)
        put_f32(p + "router_bias", E)
        # MXFP8 experts (valid non-NaN E4M3 codes + exponent 127)
        put_u8(p + "w13", E * (2 * I) * H, 0x38)
        put_u8(p + "w13_scale", E * (2 * I) * H // 32, 125)
        put_u8(p + "w2", E * H * I, 0x38)
        put_u8(p + "w2_scale", E * H * I // 32, 125)
        if cfg.loop_start <= i < cfg.loop_end:
            for gn in ("q", "k", "v", "mlp"):
                gp = f"{p}gate_{gn}"
                put_bf16(gp + "_down", R * 2 * H)
                put_bf16(gp + "_forget", H * R)
                put_bf16(gp + "_gain", H * R)

    if lib.ink2_finalize(h) != 0:
        err = lib.ink2_last_error(h)
        lib.ink2_destroy(h)
        raise RuntimeError(f"ink2_finalize failed: {err}")
    return h, cfg


class StaticInk2UnifiedPortTests(unittest.TestCase):
    """Static source/header hygiene checks (always run in CPU CI)."""

    def test_zero_cublas_or_rocblas_in_inkling2(self):
        forbidden = [
            re.compile(r"#\s*include\s*[<\"](?:cublas|rocblas|hipblas)", re.I),
            re.compile(r"\bcublas(?:Handle_t|Create|Destroy|Gemm|Sgemm|SetStream)\b"),
            re.compile(r"(?:-l(?:cublas|rocblas|hipblas)|cublas\w*\.lib)", re.I),
        ]
        exts = {".h", ".hpp", ".cuh", ".inc", ".cpp", ".cu", ".cmd", ".sh"}
        hits = []
        for path in sorted(INK2_DIR.iterdir()):
            if path.suffix.lower() not in exts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for pat in forbidden:
                for m in pat.finditer(text):
                    hits.append(f"{path.name}: {m.group(0)}")
        self.assertEqual(hits, [], f"Forbidden BLAS references in src/inkling2/: {hits}")

    def test_ext_api_header_contract(self):
        hdr = (INK2_DIR / "ink2_ext_api.h").read_text(encoding="utf-8")
        for sym in REQUIRED_EXT_EXPORTS:
            self.assertRegex(
                hdr,
                r"\bINK2_API\s+[^;]+\b" + re.escape(sym) + r"\s*\(",
                f"Missing INK2_API declaration for {sym} in ink2_ext_api.h",
            )
        for name, val in (
            ("INK2_CAP_DFLASH2", 64),
            ("INK2_CAP_TREE", 128),
            ("INK2_CAP_SUPPRESS", 256),
            ("INK2_CAP_PREFIX_CACHE", 512),
            ("INK2_CAP_STEER", 1024),
            ("INK2_CAP_CANCEL", 2048),
        ):
            self.assertRegex(hdr, rf"\b{name}\s*=\s*{val}\b")
        for st in ("Ink2TreeSpec", "Ink2DFlashConfig", "Ink2FileProbe"):
            self.assertIn(f"typedef struct {st}", hdr)

    def test_core_abi_v4_unchanged(self):
        api_h = (INK2_DIR / "ink2_api.h").read_text(encoding="utf-8")
        self.assertIn("#define INK2_ABI_VERSION 4", api_h)
        for sym in REQUIRED_EXT_EXPORTS:
            self.assertNotIn(sym, api_h, f"Extension symbol {sym} must stay in ink2_ext_api.h, not ink2_api.h")

    def test_build_scripts_wire_new_units(self):
        for fname in ("build.cmd", "build_linux.sh"):
            txt = (INK2_DIR / fname).read_text(encoding="utf-8")
            for unit in (
                "ink2_tree.cpp",
                "ink2_tree.cu",
                "ink2_dflash2.cpp",
                "ink2_accept.cpp",
                "ink2_loader.cpp",
                "steer_hook.cu",
            ):
                self.assertIn(unit, txt, f"{fname} missing {unit}")

    def test_legacy_pr28_ink2_files_retired_and_zero_cublas_in_cmake(self):
        legacy_files = (
            "src/engine_ink2.cpp",
            "src/engine_ink2.hpp",
            "src/engine_ink2_tree_draft.cpp",
            "src/engine_ink2_tree_select.cpp",
            "src/ink2_kernels.cu",
            "src/ink2_kernels.cuh",
            "src/ink2_prefix_cache.hpp",
            "src/ink2_tree_commit.cu",
            "src/ink2_tree_draft.cu",
            "src/ink2_vision.cu",
            "src/ink2_vision.hpp",
        )
        present = [rel for rel in legacy_files if (REPO_ROOT / rel).exists()]
        self.assertEqual(present, [], f"Legacy PR #28 Inkling-2 files must be retired: {present}")

        cm = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertNotIn("CUDA::cublas", cm, "CMakeLists.txt must not reference CUDA::cublas")
        for needle in (
            "option(YSKN_BUILD_INK2",
            "option(YSKN_HIP_INK2",
            "option(YSKN_INK2_HOST_ONLY",
            "add_library(yskn_inkling2 SHARED",
            "add_library(yskn_inkling2_host SHARED",
            "src/inkling2/ink2_accept.cpp",
            "src/inkling2/ink2_dflash2.cpp",
            "src/inkling2/ink2_loader.cpp",
            "src/inkling2/ink2_tree.cpp",
            "src/inkling2/ink2_tree.cu",
            "src/core/steer_hook.cu",
        ):
            self.assertIn(needle, cm, f"CMakeLists.txt missing unified Inkling-2 wiring: {needle}")


_DLL_PATH = _find_ink2_dll()


@unittest.skipUnless(_DLL_PATH is not None, "Set YASAKANI_TEST_INK2_DLL or build yskn_inkling2 to run live checks")
class LiveInk2UnifiedPortTests(unittest.TestCase):
    """Live ctypes verification against the built Inkling-2 shared library."""

    @classmethod
    def setUpClass(cls):
        cls.lib = _bind_ext(ctypes.CDLL(str(_DLL_PATH)))

    def test_abi_and_additive_capabilities(self):
        self.assertEqual(self.lib.ink2_abi_version(), 4)
        caps = self.lib.ink2_capabilities()
        want = CAP_DFLASH2 | CAP_TREE | CAP_SUPPRESS | CAP_PREFIX_CACHE | CAP_STEER | CAP_CANCEL
        self.assertEqual(caps & want, want, f"Missing capability bits: caps={caps:#x}")

    def test_accept_tokens_dense_and_sparse(self):
        V = 16
        K = 4
        draft = np.array([2, 5, 7, 9], dtype=np.int32)
        v_arg = np.array([2, 5, 3, 9, 11], dtype=np.int32)
        out = np.zeros(K + 1, dtype=np.int32)
        # Greedy exact match: accepts 2, 5, rejects at index 2 -> emits verify_argmax[2] = 3
        a = self.lib.ink2_accept_tokens(
            out.ctypes.data, draft.ctypes.data, K, V,
            None, None, v_arg.ctypes.data,
            0.0, 0, 1.0, 0.0, 42, 0,
        )
        self.assertEqual(a, 2)
        self.assertEqual(out[:3].tolist(), [2, 5, 3])

        # Sampled deterministic reproducibility (identical p == q -> always accepts all K!)
        rng = np.random.default_rng(7)
        v_log = rng.normal(0.0, 1.5, size=(K + 1, V)).astype(np.float32)
        d_log = v_log[:K].copy()
        out1 = np.zeros(K + 1, dtype=np.int32)
        out2 = np.zeros(K + 1, dtype=np.int32)
        a1 = self.lib.ink2_accept_tokens(
            out1.ctypes.data, draft.ctypes.data, K, V,
            v_log.ctypes.data, d_log.ctypes.data, v_arg.ctypes.data,
            0.8, 8, 0.95, 0.0, 9999, 17,
        )
        a2 = self.lib.ink2_accept_tokens(
            out2.ctypes.data, draft.ctypes.data, K, V,
            v_log.ctypes.data, d_log.ctypes.data, v_arg.ctypes.data,
            0.8, 8, 0.95, 0.0, 9999, 17,
        )
        self.assertEqual(a1, a2)
        self.assertEqual(out1[: a1 + 1].tolist(), out2[: a2 + 1].tolist())

        # Sparse acceptance (unfiltered + filtered)
        cand_ids = np.tile(np.arange(4, dtype=np.int32), (K, 1))
        cand_probs = np.full((K, 4), 0.25, dtype=np.float32)
        draft_s = np.array([0, 1, 2, 3], dtype=np.int32)
        outs1 = np.zeros(K + 1, dtype=np.int32)
        outs2 = np.zeros(K + 1, dtype=np.int32)
        as1 = self.lib.ink2_accept_tokens_sparse(
            outs1.ctypes.data, draft_s.ctypes.data, K, V,
            v_log.ctypes.data, cand_ids.ctypes.data, cand_probs.ctypes.data, 4,
            v_arg.ctypes.data, 1.0, 0, 1.0, 0.0, 12345, 5,
        )
        as2 = self.lib.ink2_accept_tokens_sparse(
            outs2.ctypes.data, draft_s.ctypes.data, K, V,
            v_log.ctypes.data, cand_ids.ctypes.data, cand_probs.ctypes.data, 4,
            v_arg.ctypes.data, 1.0, 0, 1.0, 0.0, 12345, 5,
        )
        self.assertGreaterEqual(as1, 0)
        self.assertEqual(as1, as2)
        self.assertEqual(outs1[: as1 + 1].tolist(), outs2[: as2 + 1].tolist())

    def test_tree_select_suffix_and_tap_commit(self):
        # Construct valid beam-search node table (root + 6 confident children)
        tok = np.zeros(64, dtype=np.int32)
        par = np.full(64, -1, dtype=np.int8)
        dep = np.zeros(64, dtype=np.uint8)
        lp = np.full(64, -1e30, dtype=np.float32)
        tok[0], par[0], dep[0], lp[0] = 100, -1, 0, 0.0
        for i in range(1, 7):
            tok[i] = 100 + i
            par[i] = i - 1
            dep[i] = i
            lp[i] = -0.05 * i
        spec = Ink2TreeSpec()
        m = self.lib.ink2_tree_select(
            tok.ctypes.data, par.ctypes.data, dep.ctypes.data, lp.ctypes.data,
            7, 12, 7, 12.0, ctypes.byref(spec),
        )
        self.assertIn(m, (2, 3, 4, 5, 6, 8, 10, 12))
        self.assertEqual(spec.M, m)
        self.assertEqual(spec.tok[0], 100)
        self.assertEqual(spec.p1[0], -1)
        self.assertEqual(spec.anc_mask[0], 1)
        for u in range(1, m):
            q = int(spec.p1[u])
            self.assertGreaterEqual(q, 0)
            self.assertLess(q, u)
            self.assertEqual(spec.anc_mask[u], (1 << u) | spec.anc_mask[q])

        # Suffix / repeat tree
        hist = np.array([10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40], dtype=np.int32)
        sspec = Ink2TreeSpec()
        sm = self.lib.ink2_tree_build_suffix(
            hist.ctypes.data, len(hist), 50, 12, 8, ctypes.byref(sspec)
        )
        self.assertGreaterEqual(sm, 2)
        self.assertEqual(sspec.tok[0], 50)
        self.assertEqual(sspec.tok[1], 60)

        # Standalone 4-tap compaction (cycle permutation)
        H = 16
        taps = [np.arange(12 * H, dtype=np.float32).reshape(12, H) + 1000 * k for k in range(4)]
        orig = [t.copy() for t in taps]
        path = np.array([0, 3, 1, 2], dtype=np.int32)
        rc = self.lib.ink2_tree_commit(
            None, path.ctypes.data, 4, None, H,
            taps[0].ctypes.data, taps[1].ctypes.data, taps[2].ctypes.data, taps[3].ctypes.data,
        )
        self.assertEqual(rc, 0)
        for k in range(4):
            for row_i, src_i in enumerate(path):
                np.testing.assert_array_equal(taps[k][row_i], orig[k][src_i])

        ready, max_n, gcnt = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
        self.assertEqual(
            self.lib.ink2_tree_info(None, ctypes.byref(ready), ctypes.byref(max_n), ctypes.byref(gcnt)), 0
        )
        self.assertEqual(ready.value, 1)
        self.assertEqual(max_n.value, 12)

    def test_dflash_and_mapped_file_utf8_japanese_path(self):
        with tempfile.TemporaryDirectory(prefix="ink2_テスト_日本語_") as td:
            root = Path(td)
            # 1. Valid DFlash2 config.json
            df_cfg = {
                "hidden_size": 2304,
                "num_hidden_layers": 5,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 6912,
                "sliding_window": 2048,
                "rms_norm_eps": 1e-6,
                "vocab_size": 201024,
                "rope_theta": 10000.0,
                "is_causal": False,
                "use_sliding_window": True,
                "hidden_act": "silu",
                "attention_bias": False,
                "layer_types": ["sliding_attention"] * 5,
                "num_target_layers": 48,
                "dflash_config": {
                    "block_size": 8,
                    "conv_group_size": 16,
                    "conv_kernel_size": 2,
                    "selector_rank": 256,
                    "selector_top_k": 16,
                    "mask_token_id": 200056,
                    "final_logit_softcapping": 30.0,
                    "selector_softcap_mode": "after_correction",
                    "target_layer_ids": [5, 23, 41, 48],
                },
            }
            df_dir = root / "dflash_モデル"
            df_dir.mkdir()
            (df_dir / "config.json").write_text(json.dumps(df_cfg), encoding="utf-8")
            parsed = Ink2DFlashConfig()
            self.assertEqual(
                self.lib.ink2_dflash_load_config(None, str(df_dir).encode("utf-8"), ctypes.byref(parsed)), 0
            )
            self.assertEqual((parsed.hidden, parsed.num_layers, parsed.block, list(parsed.taps)),
                             (2304, 5, 8, [5, 23, 41, 48]))
            err = ctypes.create_string_buffer(512)
            self.assertEqual(
                self.lib.ink2_dflash_validate(None, str(df_dir).encode("utf-8"), err, len(err)), 0, err.value
            )

            # Invalid DFlash2 config (is_causal=True) must be rejected
            df_bad = dict(df_cfg, is_causal=True)
            bad_p = root / "bad_config.json"
            bad_p.write_text(json.dumps(df_bad), encoding="utf-8")
            self.assertNotEqual(self.lib.ink2_dflash_validate(None, str(bad_p).encode("utf-8"), err, len(err)), 0)
            self.assertIn(b"is_causal", err.value)

            # 2. Valid safetensors file in UTF-8 Japanese path
            st_path = root / "重み_model.safetensors"
            w_data = np.arange(8, dtype=np.float32).tobytes()
            st_hdr = json.dumps({
                "test.weight": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, len(w_data)]}
            }).encode("utf-8")
            st_path.write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + w_data)
            probe = Ink2FileProbe()
            self.assertEqual(
                self.lib.ink2_probe_file(str(st_path).encode("utf-8"), ctypes.byref(probe), err, len(err)),
                0, err.value,
            )
            self.assertEqual((probe.format, probe.version, probe.tensor_count, probe.crc_ok), (1, 1, 1, 1))
            jbuf = ctypes.create_string_buffer(1024)
            tcnt = ctypes.c_int(0)
            self.assertEqual(
                self.lib.ink2_load_safetensors_manifest(
                    str(st_path).encode("utf-8"), jbuf, len(jbuf), ctypes.byref(tcnt), err, len(err)
                ),
                0, err.value,
            )
            self.assertEqual(tcnt.value, 1)
            self.assertIn(b"test.weight", jbuf.value)

            # 3. Valid .yskn v2 file with exact 40-byte prefix + IEEE CRC-32 + corruption detection
            yskn_path = root / "モデル_v2.yskn"
            payload = np.zeros(16, dtype=np.uint8).tobytes()
            data_off = 4096
            yskn_hdr = json.dumps({
                "format": "yskn",
                "version": 2,
                "alignment": 4096,
                "model": {},
                "tensors": [{
                    "name": "dummy",
                    "encoding": "bf16",
                    "shape": [8],
                    "parts": [{"part": "data", "dtype": "bf16", "shape": [8], "offset": data_off, "nbytes": len(payload)}],
                }],
            }, separators=(",", ":")).encode("ascii")
            file_len = data_off + len(payload)
            prefix = b"YSKN" + struct.pack("<IQQQII", 2, len(yskn_hdr), data_off, file_len, zlib.crc32(yskn_hdr), 0)
            blob = prefix + yskn_hdr + b"\x00" * (data_off - len(prefix) - len(yskn_hdr)) + payload
            yskn_path.write_bytes(blob)

            self.assertEqual(
                self.lib.ink2_probe_file(str(yskn_path).encode("utf-8"), ctypes.byref(probe), err, len(err)),
                0, err.value,
            )
            self.assertEqual((probe.format, probe.version, probe.tensor_count, probe.crc_ok), (2, 2, 1, 1))

            # Flip one byte in JSON header -> CRC-32 check must fail
            corrupt = bytearray(blob)
            corrupt[45] ^= 0x01
            yskn_bad = root / "破損_v2.yskn"
            yskn_bad.write_bytes(bytes(corrupt))
            self.assertNotEqual(
                self.lib.ink2_probe_file(str(yskn_bad).encode("utf-8"), ctypes.byref(probe), err, len(err)), 0
            )
            self.assertIn(b"CRC-32", err.value)

    def test_host_engine_suppress_cancel_prefix_cache_and_selftest(self):
        # 1. Run CPU Fiber emulator selftest (host vs host) -> 0 failures!
        rep = ctypes.create_string_buffer(16384)
        rc = self.lib.ink2_selftest(b"host", rep, len(rep))
        self.assertEqual(rc, 0, rep.value.decode("utf-8", errors="replace"))

        # 2. Live synthetic host engine: suppress, cancel, prefix cache, steer_info
        h, cfg = _make_tiny_host_engine(self.lib)
        try:
            self.assertEqual(self.lib.ink2_set_option(h, b"device_greedy", 1), 0)
            logits0 = np.zeros(cfg.vocab, dtype=np.float32)
            self.assertEqual(self.lib.ink2_step(h, 1, logits0.ctypes.data), 0)
            top0 = int(np.argmax(logits0))

            # Suppress top0 -> logits[top0] == -inf, step_top1 != top0, step_many argmax != top0
            sup_arr = np.array([top0], dtype=np.int32)
            self.assertEqual(self.lib.ink2_set_suppress(h, sup_arr.ctypes.data, 1), 0)
            self.assertEqual(self.lib.ink2_reset(h), 0)
            logits1 = np.zeros(cfg.vocab, dtype=np.float32)
            self.assertEqual(self.lib.ink2_step(h, 1, logits1.ctypes.data), 0)
            self.assertTrue(math.isinf(float(logits1[top0])) and float(logits1[top0]) < 0.0)
            self.assertNotEqual(int(np.argmax(logits1)), top0)

            self.assertEqual(self.lib.ink2_reset(h), 0)
            winner = ctypes.c_int(-1)
            self.assertEqual(self.lib.ink2_step_top1(h, 1, ctypes.byref(winner)), 0)
            self.assertNotEqual(winner.value, top0)

            self.assertEqual(self.lib.ink2_reset(h), 0)
            ids2 = np.array([1, 2], dtype=np.int32)
            am2 = np.zeros(2, dtype=np.int32)
            mv2 = np.zeros(2, dtype=np.float32)
            self.assertEqual(self.lib.ink2_step_many(h, ids2.ctypes.data, 2, None, am2.ctypes.data, mv2.ctypes.data), 0)
            self.assertNotEqual(int(am2[0]), top0)

            # Clear suppress -> logits[top0] matches logits0[top0]
            self.assertEqual(self.lib.ink2_set_suppress(h, None, 0), 0)
            self.assertEqual(self.lib.ink2_reset(h), 0)
            logits2 = np.zeros(cfg.vocab, dtype=np.float32)
            self.assertEqual(self.lib.ink2_step(h, 1, logits2.ctypes.data), 0)
            self.assertEqual(float(logits2[top0]), float(logits0[top0]))

            # Cancel token: feed_many aborts immediately when cancelled, reset clears it
            self.assertEqual(self.lib.ink2_reset(h), 0)
            self.assertEqual(self.lib.ink2_cancel(h), 0)
            self.assertEqual(self.lib.ink2_is_cancelled(h), 1)
            prompt = np.array([1, 2, 3, 4], dtype=np.int32)
            self.assertEqual(self.lib.ink2_feed_many(h, prompt.ctypes.data, len(prompt)), -1)
            self.assertIn(b"cancelled", self.lib.ink2_last_error(h))
            self.assertEqual(self.lib.ink2_reset(h), 0)
            self.assertEqual(self.lib.ink2_is_cancelled(h), 0)

            # Prefix cache: save prompt [1,2,3,4], reset, feed [1,2,3,4,5], verify exact logit match!
            full_prompt = np.array([1, 2, 3, 4, 5], dtype=np.int32)
            self.assertEqual(self.lib.ink2_feed_many(h, full_prompt.ctypes.data, len(full_prompt)), 0)
            ref_logits = np.zeros(cfg.vocab, dtype=np.float32)
            self.assertEqual(self.lib.ink2_step(h, 6, ref_logits.ctypes.data), 0)

            self.assertEqual(self.lib.ink2_reset(h), 0)
            self.assertEqual(self.lib.ink2_prefix_cache_enable(h, 1), 0)
            self.assertEqual(self.lib.ink2_feed_many(h, prompt.ctypes.data, len(prompt)), 0)
            vslots, lpos = ctypes.c_int(0), ctypes.c_int(0)
            hits, misses, saved, hbytes = ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_longlong(0), ctypes.c_longlong(0)
            self.assertEqual(
                self.lib.ink2_prefix_cache_stats(
                    h, ctypes.byref(vslots), ctypes.byref(lpos),
                    ctypes.byref(hits), ctypes.byref(misses), ctypes.byref(saved), ctypes.byref(hbytes),
                ),
                0,
            )
            self.assertEqual(vslots.value, 1)
            self.assertEqual(lpos.value, 4)
            self.assertGreater(hbytes.value, 0)

            # Reset active KV/conv (prefix cache stays populated!), feed extended prompt -> cache HIT!
            self.assertEqual(self.lib.ink2_reset(h), 0)
            self.assertEqual(self.lib.ink2_feed_many(h, full_prompt.ctypes.data, len(full_prompt)), 0)
            cached_logits = np.zeros(cfg.vocab, dtype=np.float32)
            self.assertEqual(self.lib.ink2_step(h, 6, cached_logits.ctypes.data), 0)
            np.testing.assert_allclose(cached_logits, ref_logits, rtol=0, atol=1e-5)

            self.assertEqual(
                self.lib.ink2_prefix_cache_stats(
                    h, ctypes.byref(vslots), ctypes.byref(lpos),
                    ctypes.byref(hits), ctypes.byref(misses), ctypes.byref(saved), ctypes.byref(hbytes),
                ),
                0,
            )
            self.assertEqual(hits.value, 1)
            self.assertEqual(saved.value, 4)

            # Steer info idle check (0 count, 0 VRAM)
            scnt = ctypes.c_int(-1)
            svram = ctypes.c_longlong(-1)
            self.assertEqual(self.lib.ink2_steer_info(h, ctypes.byref(scnt), ctypes.byref(svram)), 0)
            self.assertEqual((scnt.value, svram.value), (0, 0))
            self.assertEqual(self.lib.ink2_dflash_active(h), 0)
        finally:
            self.lib.ink2_destroy(h)


if __name__ == "__main__":
    unittest.main()
