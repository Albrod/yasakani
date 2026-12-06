# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit tests for the unified YASAKANI v2 control-plane C99 ABI."""
from __future__ import annotations

import ctypes as C
import importlib.util
import os
import re
import sys
import unittest
from pathlib import Path

from yasakani import _v2_native as v2
from yasakani._native import YasakaniError

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_HDR = REPO_ROOT / "include" / "yskn_v2_abi.h"
V2_CPP = REPO_ROOT / "src" / "v2" / "v2_capi.cpp"
IENGINE_HPP = REPO_ROOT / "src" / "core" / "iengine.hpp"
CI_SCRIPT = REPO_ROOT / "tools" / "ci" / "run_ci.py"

NO_CUDA_V2_FNS = (
    "yskn_v2_abi_version",
    "yskn_v2_build_info",
    "yskn_v2_last_error",
    "yskn_v2_caps",
    "yskn_v2_position",
    "yskn_v2_cancel",
)


def _load_ci_module():
    name = "yskn_run_ci_v2test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, str(CI_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_brace_body(text: str, open_brace_idx: int) -> str:
    depth = 1
    i = open_brace_idx + 1
    n = len(text)
    in_str = None
    in_line = False
    in_block = False
    while i < n and depth > 0:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line:
            if ch == "\n":
                in_line = False
        elif in_block:
            if ch == "*" and nxt == "/":
                in_block = False
                i += 1
        elif in_str is not None:
            if ch == "\\":
                i += 1
            elif ch == in_str:
                in_str = None
        else:
            if ch == "/" and nxt == "/":
                in_line = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block = True
                i += 1
            elif ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        i += 1
    return text[open_brace_idx + 1 : i - 1]


class TestV2AbiLayoutAndConstants(unittest.TestCase):
    def test_abi_version_constant(self) -> None:
        self.assertEqual(v2.YSKN_V2_ABI_VERSION, 20000)

    def test_struct_sizes_and_alignment(self) -> None:
        # 64-bit platform layout: V2OpenParams = 56 bytes, V2Info = 80 bytes (zero padding in V2Info)
        self.assertEqual(C.sizeof(C.c_void_p), 8)
        self.assertEqual(C.sizeof(v2.V2OpenParams), 56)
        self.assertEqual(C.sizeof(v2.V2Info), 80)

        self.assertEqual(v2.V2OpenParams.struct_size.offset, 0)
        self.assertEqual(v2.V2OpenParams.max_ctx.offset, 4)
        self.assertEqual(v2.V2OpenParams.device.offset, 8)
        self.assertEqual(v2.V2OpenParams.tp_devs.offset, 16)
        self.assertEqual(v2.V2OpenParams.n_tp_devs.offset, 24)
        self.assertEqual(v2.V2OpenParams.flags.offset, 28)
        self.assertEqual(v2.V2OpenParams.backend.offset, 32)
        self.assertEqual(v2.V2OpenParams.draft_path.offset, 40)
        self.assertEqual(v2.V2OpenParams.vision_path.offset, 48)

        self.assertEqual(v2.V2Info.struct_size.offset, 0)
        self.assertEqual(v2.V2Info.arch.offset, 4)
        self.assertEqual(v2.V2Info.kv_format.offset, 36)
        self.assertEqual(v2.V2Info.vocab_size.offset, 52)
        self.assertEqual(v2.V2Info.hidden_size.offset, 56)
        self.assertEqual(v2.V2Info.num_layers.offset, 60)
        self.assertEqual(v2.V2Info.max_ctx.offset, 64)
        self.assertEqual(v2.V2Info.tp_size.offset, 68)
        self.assertEqual(v2.V2Info.caps.offset, 72)

    def test_struct_helpers(self) -> None:
        params, keepalive = v2.make_open_params(
            max_ctx=4096,
            device=-1,
            tp_devs=[0, 1],
            flags=3,
            backend="cuda",
            draft_path="/tmp/draft.yskn",
            vision_path="/tmp/vis.safetensors",
        )
        self.assertEqual(params.struct_size, C.sizeof(v2.V2OpenParams))
        self.assertEqual(params.max_ctx, 4096)
        self.assertEqual(params.device, -1)
        self.assertEqual(params.n_tp_devs, 2)
        self.assertEqual(params.tp_devs[0], 0)
        self.assertEqual(params.tp_devs[1], 1)
        self.assertEqual(params.flags, 3)
        self.assertEqual(params.backend, b"cuda")
        self.assertEqual(params.draft_path, b"/tmp/draft.yskn")
        self.assertEqual(params.vision_path, b"/tmp/vis.safetensors")
        self.assertGreaterEqual(len(keepalive), 4)

        info = v2.V2Info()
        self.assertEqual(info.struct_size, C.sizeof(v2.V2Info))
        info.arch = b"qwen3_5"
        info.kv_format = b"rotg4"
        self.assertEqual(info.arch_str, "qwen3_5")
        self.assertEqual(info.kv_format_str, "rotg4")

    def test_capability_bitmask_constants(self) -> None:
        caps = [
            v2.YSKN_CAP_ROTG4_KV,
            v2.YSKN_CAP_VERIFY_COMMIT,
            v2.YSKN_CAP_TRUNCATE,
            v2.YSKN_CAP_SUPPRESS,
            v2.YSKN_CAP_STEER,
            v2.YSKN_CAP_MID_PREFILL_CANCEL,
            v2.YSKN_CAP_SPEC_MTP,
            v2.YSKN_CAP_SPEC_DFLASH2,
            v2.YSKN_CAP_SPEC_TREE,
            v2.YSKN_CAP_PREFIX_CACHE,
            v2.YSKN_CAP_MULTISTREAM,
            v2.YSKN_CAP_MS_SAVE_RESTORE,
            v2.YSKN_CAP_VISION,
            v2.YSKN_CAP_TP2,
            v2.YSKN_CAP_PACKED_DENSE,
            v2.YSKN_CAP_EXACT_SUM,
            v2.YSKN_CAP_WIDE_COPY,
            v2.YSKN_CAP_LOOP_WEIGHTS,
            v2.YSKN_CAP_HOST_EMU,
            v2.YSKN_CAP_HIP_BACKEND,
        ]
        self.assertEqual(len(caps), 20)
        combined = 0
        for bit_idx, val in enumerate(caps):
            self.assertEqual(val, 1 << bit_idx)
            self.assertEqual(combined & val, 0)
            combined |= val
        self.assertEqual(combined, v2.YSKN_CAP_KNOWN_MASK)
        self.assertEqual(combined >> 20, 0)
        self.assertEqual(
            v2.decode_caps(v2.YSKN_CAP_ROTG4_KV | v2.YSKN_CAP_STEER | v2.YSKN_CAP_HIP_BACKEND),
            ["ROTG4_KV", "STEER", "HIP_BACKEND"],
        )

    def test_status_codes_match_header(self) -> None:
        if not V2_HDR.is_file():
            self.skipTest("include/yskn_v2_abi.h not present")
        hdr = V2_HDR.read_text(encoding="utf-8")
        expected = {
            "YSKN_V2_OK": 0,
            "YSKN_V2_ERR_INVALID_ARG": -1,
            "YSKN_V2_ERR_OOM": -2,
            "YSKN_V2_ERR_BACKEND": -3,
            "YSKN_V2_ERR_UNSUPPORTED_CAP": -4,
            "YSKN_V2_ERR_CANCELLED": -5,
            "YSKN_V2_ERR_CTX_OVERFLOW": -6,
        }
        for name, val in expected.items():
            self.assertEqual(getattr(v2, name), val)
            m = re.search(rf"\b{name}\s*=\s*(-?\d+)", hdr)
            self.assertIsNotNone(m, f"{name} missing in header")
            assert m is not None
            self.assertEqual(int(m.group(1)), val)

        # Verify all 20 YSKN_CAP_* macros match bit positions in header
        for bit_idx, (bit_val, short_name) in enumerate(v2.YSKN_CAP_NAMES.items()):
            macro = f"YSKN_CAP_{short_name}"
            self.assertEqual(bit_val, 1 << bit_idx)
            m = re.search(rf"#define\s+{macro}\s+\(1ULL\s*<<\s*(\d+)\)", hdr)
            self.assertIsNotNone(m, f"{macro} missing in header")
            assert m is not None
            self.assertEqual(int(m.group(1)), bit_idx)


class TestV2CiParityAndSourceGuards(unittest.TestCase):
    def test_ci_v2_abi_parity_zero_issues(self) -> None:
        if not CI_SCRIPT.is_file() or not V2_HDR.is_file():
            self.skipTest("repo CI/header files not present")
        ci = _load_ci_module()
        res = ci.check_v2_abi_parity(REPO_ROOT, require=True)
        self.assertTrue(res["ok"], msg=res["issues"])
        self.assertFalse(res["skipped"])
        self.assertEqual(res["issues"], [])
        self.assertEqual(res["abi_version_header"], 20000)
        self.assertEqual(res["abi_version_python"], 20000)
        self.assertEqual(res["header_exports"], 40)
        self.assertEqual(res["python_bindings"], 40)
        self.assertEqual(res["cpp_definitions"], 40)
        self.assertEqual(res["structs_checked"], 2)

    def test_no_cuda_entries_are_lock_free_and_gpu_entries_use_devguard(self) -> None:
        if not V2_CPP.is_file():
            self.skipTest("src/v2/v2_capi.cpp not present")
        src = V2_CPP.read_text(encoding="utf-8")
        bodies = {}
        for m in re.finditer(r"YSKN_V2_API\s+[^;{}()]+?\b(yskn_v2_\w+)\s*\(([^)]*)\)\s*\{", src):
            bodies[m.group(1)] = (m.group(2), _extract_brace_body(src, m.end() - 1))

        self.assertEqual(len(bodies), 40)
        for fn in NO_CUDA_V2_FNS:
            self.assertIn(fn, bodies)
            _, body = bodies[fn]
            self.assertNotIn("cudaSetDevice", body, fn)
            self.assertNotIn("DevGuard", body, fn)
            self.assertNotIn("YSKN_V2_TRY_GPU", body, fn)

        host_only_exempt = set(NO_CUDA_V2_FNS) | {
            "yskn_v2_open",
            "yskn_v2_close",
            "yskn_v2_get_info",
            "yskn_v2_steer_info",
        }
        for fn, (params, body) in bodies.items():
            if fn in host_only_exempt:
                continue
            if "yskn_v2_engine*" in params.replace(" *", "*"):
                has_guard = ("YSKN_V2_TRY_GPU" in body) or ("DevGuard" in body)
                self.assertTrue(has_guard, f"{fn} missing GPU DevGuard")

    def test_iengine_header_declares_mixins_and_factory_hook(self) -> None:
        if not IENGINE_HPP.is_file():
            self.skipTest("src/core/iengine.hpp not present")
        text = IENGINE_HPP.read_text(encoding="utf-8")
        for sym in (
            "struct EngineInfo",
            "struct VerifyResult",
            "class IEngine",
            "class ISpeculativeEngine",
            "class IMultiStreamEngine",
            "class IVisionEngine",
            "class ISteerableEngine",
            "register_v2_engine_factory",
            "open_registered_v2_engine",
        ):
            self.assertIn(sym, text)


class TestV2NativeLiveLibrary(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        explicit = os.environ.get("YASAKANI_DLL")
        try:
            cls.lib = v2.V2NativeLib(explicit)
        except YasakaniError as ex:
            raise unittest.SkipTest(f"built yskn shared library not available: {ex}") from ex

    def test_abi_version_and_build_info(self) -> None:
        self.assertEqual(self.lib.abi_version(), 20000)
        info = self.lib.build_info()
        self.assertTrue(info)
        self.assertIn("abi=20000", info)

    def test_null_handle_guards_and_cancel_safety(self) -> None:
        self.assertEqual(self.lib.cancel(None), v2.YSKN_V2_ERR_INVALID_ARG)
        self.assertIn("null", self.lib.last_error().lower())
        self.assertEqual(self.lib.position(None), v2.YSKN_V2_ERR_INVALID_ARG)
        self.assertEqual(self.lib.caps(None), 0)
        # close(None) must be a safe no-op
        self.lib.close(None)

        with self.assertRaises(v2.V2NativeError) as ctx:
            self.lib.get_info(None)
        self.assertEqual(ctx.exception.code, v2.YSKN_V2_ERR_INVALID_ARG)

        with self.assertRaises(v2.V2NativeError) as ctx:
            self.lib.reset(None)
        self.assertEqual(ctx.exception.code, v2.YSKN_V2_ERR_INVALID_ARG)

        with self.assertRaises(v2.V2NativeError) as ctx:
            self.lib.steer_info(None)
        self.assertEqual(ctx.exception.code, v2.YSKN_V2_ERR_INVALID_ARG)

        # Bad struct_size in open_params is rejected cleanly without touching GPU
        bad_params = v2.V2OpenParams()
        bad_params.struct_size = 4
        h = self.lib.fn["yskn_v2_open"](b"missing_model.yskn", C.byref(bad_params))
        self.assertFalse(h)
        self.assertIn("struct_size", self.lib.last_error())

        # Empty path is rejected cleanly
        with self.assertRaises(v2.V2NativeError):
            self.lib.open("")


if __name__ == "__main__":
    unittest.main()
