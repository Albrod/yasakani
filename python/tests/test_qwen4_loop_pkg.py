# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for Looped-Qwen4-35B-A3B Python package support.

Covers (strictly on CPU, no CUDA/HIP initialization, no external network calls):
  1. Adapter specs, real adapter SHA-256 verification (with mock fallback when absent),
     offline resolution, directory resolution, corrupt SHA-256 rejection, and mocked
     opt-in download with sibling ``ckpt_best.json`` & partial cleanup.
  2. ``default_loop_omega(..., arch="qwen4") == 0.0`` vs Qwen3.8 backward compatibility.
  3. VRAM planning across 12 / 16 / 20 / 24 / 32 GB tiers x T=1/2/3 on RTX, Tesla V100,
     and AMD Radeon RX 7900 XT / RX 9070 XT / RX 7900 XTX, plus 1-bit T=1 parity.
  4. Optional C ABI bindings (``yskn_q4_loop_info``, ``yskn_q4_set_loop_omega``) and
     graceful fallback on older DLLs lacking loop exports.
  5. ``qwen4_runner`` environment wiring (``YSKN_LOOP_*``) & ``plan_qwen4`` integration.
  6. ``cli.py`` Qwen4 ``--loop`` / ``--loop-omega`` / ``--loop-adapter`` end-to-end wiring.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import cli as ycli
from yasakani import gpu as ygpu
from yasakani import loop_adapter as la
from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_native as qnat
from yasakani import qwen4_runner as qrun
from yasakani import qwen4_tokenizer as qtok
from yasakani._native import YasakaniError
from yasakani.server import ApiState, ServerConfig, model_json

REAL_ADAPTER_DIR = Path(r"D:\work_12gb\looped_qwen4\adapter")
REAL_ADAPTER_FILE = REAL_ADAPTER_DIR / la.QWEN4_LOOP_FILENAME


# ---- Mock DLLs (New Loop-enabled ABI vs Legacy DLL without Loop exports) -------------------------------------------
class _StrictAttrMockBase:
    """Base object mimicking ctypes.CDLL where missing symbols raise AttributeError."""

    def __getattr__(self, name: str):
        raise AttributeError(f"function {name!r} not found")


class _MockQwen4LoopDll(_StrictAttrMockBase):
    """Real ctypes.CFUNCTYPE mock DLL supporting optional loop C ABI toggles."""

    def __init__(self, *, support_loop: bool = True, init_passes: int = 1, init_omega: float = 0.0):
        self.support_loop = bool(support_loop)
        self.init_passes = int(init_passes)
        self.init_omega = float(init_omega)
        self._handles: dict[int, dict] = {}
        self._next_h = 0x2000
        self._last_err = C.create_string_buffer(b"", 256)
        self._build_info = C.create_string_buffer(
            b"abi=1;arch=qwen4;cuda=mock;rotg4=1;dflash2=1;loop=1"
            if support_loop
            else b"abi=1;arch=qwen4;cuda=mock;rotg4=1;dflash2=1"
        )
        self.seen_create_env: list[dict[str, str | None]] = []
        self._refs: list = []
        self._bind()

    def _reg(self, name: str, restype, argtypes, fn):
        cb = C.CFUNCTYPE(restype, *argtypes)(fn)
        setattr(cb, "_mock_fixed_sig", True)
        self._refs.append(cb)
        setattr(self, name, cb)

    def _bind(self):
        P, I32, I64, F32 = C.c_void_p, C.c_int32, C.c_int64, C.c_float

        def _create(p_ptr):
            params = p_ptr.contents
            env_snap = {
                k: os.environ.get(k)
                for k in ("YSKN_LOOP_ADAPTER", "YSKN_LOOP_PASSES", "YSKN_LOOP_OMEGA", "YSKN_LOOP_THINK_ONLY")
            }
            self.seen_create_env.append(env_snap)
            passes = self.init_passes
            omega = self.init_omega
            if env_snap.get("YSKN_LOOP_ADAPTER") and env_snap.get("YSKN_LOOP_PASSES"):
                try:
                    passes = max(1, min(8, int(env_snap["YSKN_LOOP_PASSES"])))
                except ValueError:
                    passes = 1
                if env_snap.get("YSKN_LOOP_OMEGA") is not None:
                    omega = float(env_snap["YSKN_LOOP_OMEGA"])
            h = self._next_h
            self._next_h += 16
            self._handles[h] = {
                "max_ctx": int(params.max_ctx),
                "kv_mode": int(params.kv_mode),
                "ple_mode": int(params.ple_mode) if int(params.ple_mode) != qnat.PLE_AUTO else qnat.PLE_FP8_PINNED,
                "draft_mode": int(params.draft_mode),
                "passes": passes,
                "omega": omega,
            }
            return h

        def _free(h):
            self._handles.pop(int(h or 0), None)

        def _reset(h):
            return qnat.STATUS_OK if int(h or 0) in self._handles else qnat.STATUS_ERR_INVALID_ARG

        def _prefill(h, ids_ptr, n_ids, out_next):
            if out_next:
                out_next[0] = 42
            return qnat.STATUS_OK

        def _step(h, tok_id, use_graph, out_next):
            if out_next:
                out_next[0] = 42
            return qnat.STATUS_OK

        def _step_draft(h, frontier, max_d, stop_ptr, n_stops, out_toks, max_out, out_info):
            out_toks[0] = 42
            out_info.contents.n_tokens = 1
            out_info.contents.n_drafted = 0
            out_info.contents.n_accepted = 0
            out_info.contents.stopped = 0
            return qnat.STATUS_OK

        def _get_logits(h, out_ptr, vocab_sz):
            return qnat.STATUS_OK

        def _selfcheck(h, p_ptr, n_p, n_steps, gen_ptr, chk_ptr, max_chks, out_n):
            for i in range(n_steps):
                gen_ptr[i] = 42
            out_n[0] = 0
            return qnat.STATUS_OK

        def _kv_bpt(h):
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.ROTG4_TOTAL_BYTES_PER_TOK
            return qplan.kv_bytes_per_token(st["kv_mode"], loop_passes=st["passes"])

        def _ple_mode(h):
            st = self._handles.get(int(h or 0))
            return st["ple_mode"] if st else qnat.PLE_FP8_PINNED

        def _last_error():
            return C.cast(self._last_err, C.c_char_p).value

        def _build_info():
            return C.cast(self._build_info, C.c_char_p).value

        self._reg("yskn_q4_create", P, [C.POINTER(qnat.Qwen4CreateParams)], _create)
        self._reg("yskn_q4_free", None, [P], _free)
        self._reg("yskn_q4_reset", I32, [P], _reset)
        self._reg("yskn_q4_prefill", I32, [P, C.POINTER(I32), I32, C.POINTER(I32)], _prefill)
        self._reg("yskn_q4_step", I32, [P, I32, I32, C.POINTER(I32)], _step)
        self._reg(
            "yskn_q4_step_draft",
            I32,
            [P, I32, I32, C.POINTER(I32), I32, C.POINTER(I32), I32, C.POINTER(qnat.Qwen4DraftOut)],
            _step_draft,
        )
        self._reg("yskn_q4_get_logits", I32, [P, C.POINTER(F32), I32], _get_logits)
        self._reg(
            "yskn_q4_selfcheck",
            I32,
            [P, C.POINTER(I32), I32, I32, C.POINTER(I32), C.POINTER(qnat.Qwen4LayerChecksum), I32, C.POINTER(I32)],
            _selfcheck,
        )
        self._reg("yskn_q4_kv_bytes_per_tok", I64, [P], _kv_bpt)
        self._reg("yskn_q4_ple_mode", I32, [P], _ple_mode)
        self._reg("yskn_q4_last_error", C.c_char_p, [], _last_error)
        self._reg("yskn_q4_build_info", C.c_char_p, [], _build_info)

        if self.support_loop:
            def _loop_info(h, out_passes, out_omega):
                st = self._handles.get(int(h or 0))
                if st is None:
                    return qnat.STATUS_ERR_INVALID_ARG
                if out_passes:
                    out_passes[0] = int(st["passes"])
                if out_omega:
                    out_omega[0] = float(st["omega"])
                return qnat.STATUS_OK

            def _set_loop_omega(h, omega):
                st = self._handles.get(int(h or 0))
                if st is None:
                    return qnat.STATUS_ERR_INVALID_ARG
                st["omega"] = float(omega)
                return qnat.STATUS_OK

            self._reg("yskn_q4_loop_info", I32, [P, C.POINTER(I32), C.POINTER(F32)], _loop_info)
            self._reg("yskn_q4_set_loop_omega", I32, [P, F32], _set_loop_omega)


# ---- 1. Loop Adapter Specs, SHA-256 Verification & Resolution -------------------------------------------------------
class TestQwen4LoopAdapter(unittest.TestCase):
    def test_qwen4_constants_and_specs_registry(self):
        self.assertEqual(la.QWEN4_LOOP_REPO_ID, "sliderforthewin/Looped-Qwen4-35B-A3B")
        self.assertEqual(la.QWEN4_LOOP_VERSION, "qwen4_v2.2")
        self.assertEqual(la.QWEN4_LOOP_FILENAME, "ckpt_best.safetensors")
        self.assertEqual(la.QWEN4_LOOP_META_FILENAME, "ckpt_best.json")
        self.assertEqual(la.QWEN4_LOOP_SIZE_BYTES, 51253824)
        self.assertEqual(
            la.QWEN4_LOOP_SHA256,
            "c1c81ce74de1d82389cdc172cbd4ff01404f2877853b45532389dcbdbb0f54cc",
        )
        self.assertEqual(
            la.QWEN4_LOOP_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/bdabe89eb9e7092e92821529d646ede5bf5c368d/ckpt_best.safetensors",
        )
        self.assertEqual(
            la.QWEN4_LOOP_META_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/bdabe89eb9e7092e92821529d646ede5bf5c368d/ckpt_best.json",
        )
        self.assertEqual(la.QWEN4_LOOP_LEGACY_V1_VERSION, "qwen4_v1.0")
        self.assertEqual(la.QWEN4_LOOP_LEGACY_V1_SIZE_BYTES, 104613120)
        self.assertEqual(
            la.QWEN4_LOOP_LEGACY_V1_SHA256,
            "ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f",
        )
        self.assertEqual(la.QWEN4_LOOP_LICENSE, "MIT")
        self.assertIn("qwen35", la.LOOP_ADAPTER_SPECS)
        self.assertIn("qwen4", la.LOOP_ADAPTER_SPECS)
        q4s = la.LOOP_ADAPTER_SPECS["qwen4"]
        self.assertEqual(q4s["repo_id"], la.QWEN4_LOOP_REPO_ID)
        self.assertEqual(q4s["version"], la.QWEN4_LOOP_VERSION)
        self.assertEqual(q4s["filename"], la.QWEN4_LOOP_FILENAME)
        self.assertEqual(q4s["meta_filename"], la.QWEN4_LOOP_META_FILENAME)
        self.assertEqual(q4s["size_bytes"], la.QWEN4_LOOP_SIZE_BYTES)
        self.assertEqual(q4s["sha256"], la.QWEN4_LOOP_SHA256)
        self.assertEqual(q4s["url"], la.QWEN4_LOOP_URL)
        self.assertEqual(q4s["meta_url"], la.QWEN4_LOOP_META_URL)
        self.assertEqual(q4s["license"], "MIT")
        # Qwen3.8 spec commit-pinned while keeping exact v3.1 SHA-256 unchanged
        q35s = la.LOOP_ADAPTER_SPECS["qwen35"]
        self.assertEqual(q35s["repo_id"], la.DEFAULT_LOOP_REPO)
        self.assertEqual(q35s["filename"], la.DEFAULT_LOOP_FILENAME)
        self.assertEqual(
            la.DEFAULT_LOOP_SHA256,
            "f2f8e31f596384ce7ce04aba43aac76d0215a3db48dd9e9393b0cf42fd1ec1f6",
        )
        self.assertEqual(
            la.DEFAULT_LOOP_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/resolve/689aa0f7a9ed2e07dae9e56843da45991111a3fa/v3.1/ckpt_200.safetensors",
        )
        self.assertEqual(
            la.DEFAULT_LOOP_META_URL,
            "https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B/resolve/689aa0f7a9ed2e07dae9e56843da45991111a3fa/v3.1/ckpt_200.json",
        )

    def test_default_loop_omega_qwen4_vs_qwen35_backward_compat(self):
        # Qwen3.8 legacy behavior: 100% preserved
        self.assertEqual(la.default_loop_omega(1), 0.0)
        self.assertEqual(la.default_loop_omega(2), 0.0)
        self.assertAlmostEqual(la.default_loop_omega(3), 0.15)
        self.assertAlmostEqual(la.default_loop_omega(8), 0.15)
        self.assertAlmostEqual(la.default_loop_omega(3, arch="qwen35"), 0.15)

        # Qwen4 optimal default: 0.0 for all T (8-suite Macro 81.08%)
        for passes in (1, 2, 3, 4, 8):
            self.assertEqual(la.default_loop_omega(passes, arch="qwen4"), 0.0)
            self.assertEqual(la.default_loop_omega(passes, arch="qwen4_moe"), 0.0)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("YASAKANI_LOOP_OMEGA", None)
            self.assertEqual(la.parse_loop_omega(None, 3, arch="qwen4"), 0.0)
            self.assertAlmostEqual(la.parse_loop_omega(None, 3), 0.15)
            # Explicit override still respected for Qwen4
            self.assertAlmostEqual(la.parse_loop_omega(0.15, 3, arch="qwen4"), 0.15)
            self.assertAlmostEqual(la.parse_loop_omega(0.20, 2, arch="qwen4"), 0.20)

    def test_real_adapter_sha256_and_directory_resolution_or_mock_fallback(self):
        if REAL_ADAPTER_FILE.is_file():
            got_pair = (REAL_ADAPTER_FILE.stat().st_size, la.sha256_file(REAL_ADAPTER_FILE).lower())
            self.assertIn(
                got_pair,
                {
                    (la.QWEN4_LOOP_SIZE_BYTES, la.QWEN4_LOOP_SHA256),
                    (la.QWEN4_LOOP_LEGACY_V1_SIZE_BYTES, la.QWEN4_LOOP_LEGACY_V1_SHA256),
                },
            )
            # Explicit file & explicit directory resolution on the real adapter tree
            self.assertEqual(la.resolve_qwen4_loop_adapter(explicit=REAL_ADAPTER_FILE), REAL_ADAPTER_FILE.resolve())
            self.assertEqual(la.resolve_qwen4_loop_adapter(explicit=REAL_ADAPTER_DIR), REAL_ADAPTER_FILE.resolve())
            # Sidecar mlx/sushi subfolder resolution if present
            mlx_t3 = REAL_ADAPTER_DIR / "mlx" / "default_t3"
            if mlx_t3.is_dir():
                got_mlx = la.resolve_qwen4_loop_adapter(explicit=mlx_t3)
                self.assertEqual(got_mlx.name, "loop_adapter_mlx.safetensors")
        else:
            # Mock fallback when running on CI/other machines without local D:\work_12gb
            payload = b"mock-qwen4-ckpt-best-safetensors"
            sha = hashlib.sha256(payload).hexdigest()
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                fp = root / la.QWEN4_LOOP_FILENAME
                fp.write_bytes(payload)
                with mock.patch.object(la, "QWEN4_LOOP_SHA256", sha), \
                     mock.patch.object(la, "QWEN4_LOOP_SIZE_BYTES", len(payload)):
                    self.assertEqual(la.sha256_file(fp), sha)
                    self.assertEqual(la.resolve_qwen4_loop_adapter(explicit=root), fp.resolve())

    def test_cache_path_cached_check_and_offline_resolution(self):
        payload = b"offline-qwen4-loop-adapter-bytes"
        good_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "model_q4"
            mdir.mkdir()
            cdir = root / "global_cache" / la.QWEN4_LOOP_VERSION

            # Cache path layout
            self.assertEqual(
                la.qwen4_loop_cache_path(mdir),
                mdir / "loop_adapter" / la.QWEN4_LOOP_FILENAME,
            )
            with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(root / "env_cache")}, clear=False):
                self.assertEqual(
                    la.qwen4_loop_cache_path(),
                    root / "env_cache" / "loop_adapters" / la.QWEN4_LOOP_VERSION / la.QWEN4_LOOP_FILENAME,
                )

            with mock.patch.object(la, "QWEN4_LOOP_SHA256", good_sha), \
                 mock.patch.object(la, "QWEN4_LOOP_SIZE_BYTES", len(payload)), \
                 mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("YASAKANI_Q4_LOOP_ADAPTER", None)
                os.environ.pop("YASAKANI_LOOP_ADAPTER", None)

                # Not cached yet
                self.assertFalse(la.is_qwen4_loop_cached(mdir))
                self.assertFalse(la.is_qwen4_loop_cached(cache_dir=cdir))
                with self.assertRaises(YasakaniError) as ctx:
                    la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False, cache_dir=cdir)
                self.assertIn(la.QWEN4_LOOP_REPO_ID, str(ctx.exception))
                self.assertIn("MIT", str(ctx.exception))

                # Wrong-size file fails is_qwen4_loop_cached and corrupt SHA-256 is rejected
                in_mdir = la.qwen4_loop_cache_path(mdir)
                in_mdir.parent.mkdir(parents=True, exist_ok=True)
                in_mdir.write_bytes(b"corrupt")
                self.assertFalse(la.is_qwen4_loop_cached(mdir))
                with self.assertRaises(YasakaniError) as bad_ctx:
                    la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False, cache_dir=cdir)
                self.assertIn("SHA-256", str(bad_ctx.exception))

                # Valid file in <model_dir>/loop_adapter/ succeeds offline
                in_mdir.write_bytes(payload)
                self.assertTrue(la.is_qwen4_loop_cached(mdir))
                self.assertTrue(la.is_qwen4_loop_cached(mdir, verify_sha256=True))
                resolved = la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False, cache_dir=cdir)
                self.assertEqual(resolved, in_mdir.resolve())

                # Remove from model_dir -> falls back to global cache with SHA-256 check
                in_mdir.unlink()
                cdir.mkdir(parents=True, exist_ok=True)
                gfile = cdir / la.QWEN4_LOOP_FILENAME
                gfile.write_bytes(payload)
                self.assertTrue(la.is_qwen4_loop_cached(cache_dir=cdir))
                self.assertEqual(
                    la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False, cache_dir=cdir),
                    gfile.resolve(),
                )

    def test_download_sha256_verification_meta_json_and_corrupt_cleanup(self):
        payload = b"valid-downloaded-qwen4-adapter-payload"
        good_sha = hashlib.sha256(payload).hexdigest()
        meta_json = json.dumps({"format": "looped-qwen4-exp-v1", "delta_rms_match": True}).encode("utf-8")

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache_q4"
            progress_events: list[tuple[int, int]] = []
            fetched_urls: list[str] = []

            def fake_corrupt_fetch(url: str, dst: Path, cb):
                fetched_urls.append(url)
                dst.write_bytes(b"corrupted-bytes-from-network")
                if cb:
                    cb(28, 28)

            def fake_bad_meta_fetch(url: str, dst: Path, cb):
                fetched_urls.append(url)
                if url.endswith(".safetensors"):
                    dst.write_bytes(payload)
                else:
                    dst.write_bytes(b"{not-valid-json")

            def fake_good_fetch(url: str, dst: Path, cb):
                fetched_urls.append(url)
                if url.endswith(".safetensors"):
                    dst.write_bytes(payload)
                    if cb:
                        cb(len(payload), len(payload))
                else:
                    dst.write_bytes(meta_json)

            with mock.patch.object(la, "QWEN4_LOOP_SHA256", good_sha), \
                 mock.patch.object(la, "QWEN4_LOOP_SIZE_BYTES", len(payload)), \
                 mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("YASAKANI_Q4_LOOP_ADAPTER", None)
                os.environ.pop("YASAKANI_LOOP_ADAPTER", None)

                # 1. Corrupt weights download -> rejected AND .part cleaned up!
                with self.assertRaises(YasakaniError) as ctx:
                    la.resolve_qwen4_loop_adapter(
                        download=True,
                        progress_cb=lambda d, t: progress_events.append((d, t)),
                        cache_dir=cdir,
                        fetcher=fake_corrupt_fetch,
                    )
                self.assertIn("SHA-256", str(ctx.exception))
                self.assertFalse((cdir / la.QWEN4_LOOP_FILENAME).exists())
                self.assertEqual(list(cdir.glob("*.part")), [])

                # 2. Corrupt ckpt_best.json -> rejected AND both .part files cleaned up!
                with self.assertRaises(YasakaniError) as mctx:
                    la.resolve_qwen4_loop_adapter(
                        download=True,
                        cache_dir=cdir,
                        fetcher=fake_bad_meta_fetch,
                    )
                self.assertIn("JSON", str(mctx.exception))
                self.assertFalse((cdir / la.QWEN4_LOOP_FILENAME).exists())
                self.assertFalse((cdir / la.QWEN4_LOOP_META_FILENAME).exists())
                self.assertEqual(list(cdir.glob("*.part")), [])

                # 3. Valid download -> places both ckpt_best.safetensors & ckpt_best.json
                fetched_urls.clear()
                progress_events.clear()
                got = la.resolve_qwen4_loop_adapter(
                    download=True,
                    progress_cb=lambda d, t: progress_events.append((d, t)),
                    cache_dir=cdir,
                    fetcher=fake_good_fetch,
                )
                self.assertEqual(got, (cdir / la.QWEN4_LOOP_FILENAME).resolve())
                self.assertTrue((cdir / la.QWEN4_LOOP_META_FILENAME).is_file())
                self.assertEqual(len(fetched_urls), 2)
                self.assertEqual(progress_events, [(len(payload), len(payload))])
                self.assertTrue(la.is_qwen4_loop_cached(cache_dir=cdir, verify_sha256=True))

                # 4. Subsequent call hits cache with 0 downloads
                fetched_urls.clear()
                got2 = la.resolve_qwen4_loop_adapter(download=True, cache_dir=cdir, fetcher=fake_good_fetch)
                self.assertEqual(got2, got)
                self.assertEqual(fetched_urls, [])

    def test_legacy_v1_local_compat_and_strict_v22_download(self):
        v22_payload = b"qwen4-v2.2-stripped-adapter-bytes"
        v22_sha = hashlib.sha256(v22_payload).hexdigest()
        v10_payload = b"qwen4-v1.0-legacy-adapter-bytes-longer"
        v10_sha = hashlib.sha256(v10_payload).hexdigest()
        meta_json = json.dumps({"format": "looped-qwen4-exp-v2.2"}).encode("utf-8")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "model_q4"
            mdir.mkdir()
            cache_base = root / "cache_root"
            v10_dir = cache_base / "loop_adapters" / la.QWEN4_LOOP_LEGACY_V1_VERSION
            v22_dir = cache_base / "loop_adapters" / la.QWEN4_LOOP_VERSION

            with mock.patch.object(la, "QWEN4_LOOP_SHA256", v22_sha), \
                 mock.patch.object(la, "QWEN4_LOOP_SIZE_BYTES", len(v22_payload)), \
                 mock.patch.object(la, "QWEN4_LOOP_LEGACY_V1_SHA256", v10_sha), \
                 mock.patch.object(la, "QWEN4_LOOP_LEGACY_V1_SIZE_BYTES", len(v10_payload)), \
                 mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(cache_base)}, clear=False):
                os.environ.pop("YASAKANI_Q4_LOOP_ADAPTER", None)
                os.environ.pop("YASAKANI_LOOP_ADAPTER", None)

                # Missing adapter error advertises ~48.9 MiB and qwen4_v2.2 destination
                with self.assertRaises(YasakaniError) as miss_ctx:
                    la.resolve_qwen4_loop_adapter(download=False)
                self.assertIn("~48.9 MiB", str(miss_ctx.exception))
                self.assertIn("qwen4_v2.2", str(miss_ctx.exception))

                # 1. Existing verified legacy v1.0 in <model_dir>/loop_adapter/ is accepted offline
                in_mdir = mdir / "loop_adapter" / la.QWEN4_LOOP_FILENAME
                in_mdir.parent.mkdir(parents=True, exist_ok=True)
                in_mdir.write_bytes(v10_payload)
                self.assertTrue(la.is_qwen4_loop_cached(mdir))
                self.assertTrue(la.is_qwen4_loop_cached(mdir, verify_sha256=True))
                self.assertEqual(
                    la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False),
                    in_mdir.resolve(),
                )
                in_mdir.unlink()

                # 2. Existing verified legacy v1.0 in cache subdir qwen4_v1.0/ is accepted when download=False
                v10_dir.mkdir(parents=True, exist_ok=True)
                v10_file = v10_dir / la.QWEN4_LOOP_FILENAME
                v10_file.write_bytes(v10_payload)
                self.assertTrue(la.is_qwen4_loop_cached())
                self.assertTrue(la.is_qwen4_loop_cached(verify_sha256=True))
                self.assertEqual(
                    la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False),
                    v10_file.resolve(),
                )

                # 3. Corrupt file in qwen4_v1.0/ is rejected
                v10_file.write_bytes(b"corrupt-legacy-bytes")
                self.assertFalse(la.is_qwen4_loop_cached(verify_sha256=True))
                with self.assertRaises(YasakaniError) as bad_v1_ctx:
                    la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False)
                self.assertIn("SHA-256", str(bad_v1_ctx.exception))
                v10_file.write_bytes(v10_payload)

                # 4. download=True strictly enforces v2.2 SHA-256 (rejects downloaded v1.0 payload!)
                def fetch_legacy_v1(url: str, dst: Path, cb):
                    dst.write_bytes(v10_payload if url.endswith(".safetensors") else meta_json)

                with self.assertRaises(YasakaniError) as dl_v1_ctx:
                    la.resolve_qwen4_loop_adapter(download=True, fetcher=fetch_legacy_v1)
                self.assertIn("SHA-256", str(dl_v1_ctx.exception))
                self.assertFalse((v22_dir / la.QWEN4_LOOP_FILENAME).exists())

                # 5. download=True fetches v2.2 into qwen4_v2.2/ even if legacy qwen4_v1.0/ exists
                def fetch_v22(url: str, dst: Path, cb):
                    dst.write_bytes(v22_payload if url.endswith(".safetensors") else meta_json)

                got_v22 = la.resolve_qwen4_loop_adapter(download=True, fetcher=fetch_v22)
                self.assertEqual(got_v22, (v22_dir / la.QWEN4_LOOP_FILENAME).resolve())
                # And offline resolution now prefers qwen4_v2.2/ over legacy qwen4_v1.0/
                self.assertEqual(
                    la.resolve_qwen4_loop_adapter(model_dir=mdir, download=False),
                    got_v22,
                )


# ---- 2. VRAM Planner Tests across All GPU Tiers & T=1/2/3 -----------------------------------------------------------
class TestQwen4LoopGpuPlan(unittest.TestCase):
    def test_t1_bit_exact_backward_compatibility(self):
        # Default plan (no loop_passes arg) must match loop_passes=1 and loop_passes=0 identically
        for tot, free, df in (
            (32607, 31800, "dflash2_q8"),
            (24576, 23800, "dflash2_q8"),
            (20480, 20096, "off"),
            (16384, 15800, "off"),
            (12288, 11800, "off"),
        ):
            p_def = qplan.plan_qwen4(
                vram_total_mib=tot, vram_free_mib=free,
                ram_total_mib=65536, ram_avail_mib=48000, drafter=df, os_name="nt",
            )
            p_t1 = qplan.plan_qwen4(
                vram_total_mib=tot, vram_free_mib=free,
                ram_total_mib=65536, ram_avail_mib=48000, drafter=df, os_name="nt", loop_passes=1,
            )
            self.assertEqual(p_def, p_t1)
            self.assertEqual(p_t1.loop_passes, 1)
            self.assertEqual(p_t1.loop_extra_vram_mib, 0)
            self.assertEqual(p_t1.kv_bytes_per_tok, 5760)
            self.assertNotIn("YSKN_LOOP_PASSES", p_t1.to_env())
            self.assertNotIn("loop=T", p_t1.summary())

    def test_kv_bytes_and_fixed_overhead_math_and_clamping(self):
        # RotG4: 5760 -> 8068 -> 10376
        self.assertEqual(qplan.kv_bytes_per_token("rotg4", loop_passes=1), 5760)
        self.assertEqual(qplan.kv_bytes_per_token("rotg4", loop_passes=2), 8068)
        self.assertEqual(qplan.kv_bytes_per_token("rotg4", loop_passes=3), 10376)
        # Clamp upper bound at 8, lower bound at 1
        self.assertEqual(qplan.kv_bytes_per_token("rotg4", loop_passes=12), 5760 + 7 * 2308)
        self.assertEqual(qplan.kv_bytes_per_token("rotg4", loop_passes=0), 5760)
        # BF16: 21120 -> 29444 -> 37768
        self.assertEqual(qplan.kv_bytes_per_token("bf16", loop_passes=1), 21120)
        self.assertEqual(qplan.kv_bytes_per_token("bf16", loop_passes=2), 29444)
        self.assertEqual(qplan.kv_bytes_per_token("bf16", loop_passes=3), 37768)
        # Fixed overhead: adapter(22.8) + scratch(32.3) + E*29.3 + E*6.1
        self.assertEqual(qplan.loop_fixed_vram_mib(1), 0.0)
        self.assertAlmostEqual(qplan.loop_fixed_vram_mib(2), 22.8 + 32.3 + 29.3 + 6.1, places=4)
        self.assertAlmostEqual(qplan.loop_fixed_vram_mib(3), 22.8 + 32.3 + 2 * 29.3 + 2 * 6.1, places=4)
        self.assertAlmostEqual(qplan.loop_fixed_vram_mib(99), qplan.loop_fixed_vram_mib(8), places=4)

    def test_all_gpu_tiers_rtx_v100_amd_t1_t2_t3_zero_oom(self):
        # 1. 32 GB RTX 5090 (P1) & Tesla V100 32GB (P1): T=1/2/3 + DFlash2 Q8 -> 1M ctx!
        v100_32 = ygpu.parse("0, GPU-v1003200-0000, Tesla V100-SXM2-32GB, 7.0, 32768, 320, 580.88")[0]
        rtx_5090 = ygpu.parse("0, GPU-50900000-0000, NVIDIA GeForce RTX 5090, 12.0, 32607, 800, 580.88")[0]
        for g, os_n in ((rtx_5090, "nt"), (v100_32, "posix")):
            ests = []
            for t in (1, 2, 3):
                p = qplan.plan_qwen4(
                    gpu=g, drafter="dflash2_q8",
                    ram_total_mib=65536, ram_avail_mib=48000, os_name=os_n, loop_passes=t,
                )
                self.assertEqual(p.profile.code, "P1", (g.name, t))
                self.assertEqual(p.max_ctx, 1_048_576, (g.name, t))
                self.assertEqual(p.loop_passes, t)
                self.assertLess(p.estimated_vram_gib, p.vram_free_gib, (g.name, t))
                ests.append(p.estimated_vram_gib)
                if t > 1:
                    self.assertGreater(p.loop_extra_vram_mib, 0)
                    self.assertEqual(p.to_env()["YSKN_LOOP_PASSES"], str(t))
                    self.assertIn(f"loop=T{t}", p.summary())
            self.assertLess(ests[0], ests[1])
            self.assertLess(ests[1], ests[2])

        # 2. 24 GB RTX 4090 / RX 7900 XTX (P2): T=3 + DFlash2 Q8 -> 512K ctx!
        rx_7900xtx = ygpu.parse_rocm_smi_json(json.dumps({
            "card0": {
                "Card Series": "AMD Radeon RX 7900 XTX",
                "GFX Version": "gfx1100",
                "VRAM Total Memory (B)": str(24 * (1 << 30)),
                "VRAM Total Used Memory (B)": str(384 * (1 << 20)),
            }
        }))[0]
        for kwargs in (
            dict(vram_total_mib=24576, vram_free_mib=23900, os_name="nt"),
            dict(gpu=rx_7900xtx, os_name="posix"),
        ):
            p1 = qplan.plan_qwen4(drafter="dflash2_q8", ram_total_mib=65536, ram_avail_mib=48000, loop_passes=1, **kwargs)
            p2 = qplan.plan_qwen4(drafter="dflash2_q8", ram_total_mib=65536, ram_avail_mib=48000, loop_passes=2, **kwargs)
            p3 = qplan.plan_qwen4(drafter="dflash2_q8", ram_total_mib=65536, ram_avail_mib=48000, loop_passes=3, **kwargs)
            self.assertEqual((p1.profile.code, p2.profile.code, p3.profile.code), ("P2", "P2", "P2"))
            self.assertGreaterEqual(p2.max_ctx, 524_288)
            self.assertEqual(p3.max_ctx, 524_288)
            for p in (p1, p2, p3):
                self.assertLess(p.estimated_vram_gib, p.vram_free_gib)

        # 3. 20 GB AMD RX 7900 XT (gfx1100, P2): T=1/2 -> 256K, T=3 -> 128K, stays on P2!
        rx_7900xt = ygpu.parse_rocm_smi_json(json.dumps({
            "card0": {
                "Card Series": "AMD Radeon RX 7900 XT",
                "GFX Version": "gfx1100",
                "VRAM Total Memory (B)": str(20 * (1 << 30)),
                "VRAM Total Used Memory (B)": str(384 * (1 << 20)),
            }
        }))[0]
        for t, min_ctx in ((1, 262_144), (2, 262_144), (3, 131_072)):
            p = qplan.plan_qwen4(gpu=rx_7900xt, ram_total_mib=65536, ram_avail_mib=48000, os_name="posix", loop_passes=t)
            self.assertEqual(p.profile.code, "P2", t)
            self.assertGreaterEqual(p.max_ctx, min_ctx, t)
            self.assertLess(p.estimated_vram_gib, p.vram_free_gib, t)

        # 4. 16 GB (RTX 5070Ti / V100 16GB / RX 9070 XT, P3): T=3 -> 32K ctx!
        v100_16 = ygpu.parse("0, GPU-v1001600-0000, Tesla V100-SXM2-16GB, 7.0, 16384, 228, 580.88")[0]
        rx_9070xt = ygpu.parse_rocm_smi_json(json.dumps({
            "card0": {
                "Card Series": "AMD Radeon RX 9070 XT",
                "GFX Version": "gfx1201",
                "VRAM Total Memory (B)": str(16 * (1 << 30)),
                "VRAM Total Used Memory (B)": str(320 * (1 << 20)),
            }
        }))[0]
        for kwargs in (
            dict(vram_total_mib=16384, vram_free_mib=15974, os_name="nt"),
            dict(gpu=v100_16, os_name="posix"),
            dict(gpu=rx_9070xt, os_name="posix"),
        ):
            p3 = qplan.plan_qwen4(ram_total_mib=32768, ram_avail_mib=24000, loop_passes=3, **kwargs)
            self.assertEqual(p3.profile.code, "P3")
            self.assertEqual(p3.max_ctx, 32_768)
            self.assertLess(p3.estimated_vram_gib, p3.vram_free_gib)

        # 5. 12 GB (RTX 4070 / 3060, P4, 11.7 GiB budget = 11,981 MiB free): T=2 -> 32K, T=3 -> 16K!
        p12_t1 = qplan.plan_qwen4(vram_total_mib=12288, vram_free_mib=11981, ram_total_mib=32768, ram_avail_mib=24000, os_name="nt", loop_passes=1)
        p12_t2 = qplan.plan_qwen4(vram_total_mib=12288, vram_free_mib=11981, ram_total_mib=32768, ram_avail_mib=24000, os_name="nt", loop_passes=2)
        p12_t3 = qplan.plan_qwen4(vram_total_mib=12288, vram_free_mib=11981, ram_total_mib=32768, ram_avail_mib=24000, os_name="nt", loop_passes=3)
        self.assertEqual((p12_t1.profile.code, p12_t2.profile.code, p12_t3.profile.code), ("P4", "P4", "P4"))
        self.assertEqual(p12_t2.max_ctx, 32_768)
        self.assertEqual(p12_t3.max_ctx, 16_384)
        for p in (p12_t1, p12_t2, p12_t3):
            self.assertLess(p.estimated_vram_gib, p.vram_free_gib)


# ---- 3. Optional C ABI Binding & Runner Env Wiring ------------------------------------------------------------------
class TestQwen4NativeAndRunnerLoop(unittest.TestCase):
    def test_optional_c_abi_fallback_on_legacy_dll(self):
        old_dll = _MockQwen4LoopDll(support_loop=False)
        lib = qnat.Qwen4NativeLib(cdll=old_dll)
        self.assertFalse(lib.supports_loop)
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=16384, lib=lib) as eng:
            self.assertFalse(eng.supports_loop)
            self.assertEqual(eng.loop_info(), (1, 0.0))
            with self.assertRaises(qnat.Qwen4Error):
                eng.set_loop_omega(0.15)

    def test_optional_c_abi_active_on_loop_enabled_dll(self):
        new_dll = _MockQwen4LoopDll(support_loop=True, init_passes=3, init_omega=0.0)
        lib = qnat.Qwen4NativeLib(cdll=new_dll)
        self.assertTrue(lib.supports_loop)
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=32768, lib=lib) as eng:
            self.assertTrue(eng.supports_loop)
            passes, om = eng.loop_info()
            self.assertEqual(passes, 3)
            self.assertAlmostEqual(om, 0.0, places=5)
            self.assertEqual(eng.kv_bytes_per_tok, 10376)

            eng.set_loop_omega(0.15)
            passes2, om2 = eng.loop_info()
            self.assertEqual(passes2, 3)
            self.assertAlmostEqual(om2, 0.15, places=5)

            with self.assertRaises(ValueError):
                eng.set_loop_omega(1.5)
            with self.assertRaises(ValueError):
                eng.set_loop_omega(float("nan"))

    def test_runner_open_qwen4_engine_env_wiring_and_plan_integration(self):
        dll = _MockQwen4LoopDll(support_loop=True)
        lib = qnat.Qwen4NativeLib(cdll=dll)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w = root / "qwen4.yskn"
            pl = root / "qwen4.ple4"
            adp = root / "ckpt_best.safetensors"
            w.write_bytes(b"YQK4" + b"\x00" * 32)
            pl.write_bytes(b"PLE4" + b"\x00" * 32)
            adp.write_bytes(b"stub-adapter")

            orig_adapter_env = os.environ.get("YSKN_LOOP_ADAPTER")
            with mock.patch.dict(os.environ, {"YSKN_LOOP_PASSES": "7", "YSKN_LOOP_ADAPTER": "stale"}, clear=False):
                # 1. T=3 with default omega=0.0
                eng, plan = qrun.open_qwen4_engine(
                    w, pl,
                    lib=lib,
                    vram_total_mib=32607,
                    vram_free_mib=31800,
                    ram_total_mib=65536,
                    ram_avail_mib=48000,
                    loop_passes=3,
                    loop_adapter=adp,
                )
                try:
                    self.assertEqual(plan.loop_passes, 3)
                    self.assertEqual(plan.kv_bytes_per_tok, 10376)
                    self.assertEqual(eng.loop_info(), (3, 0.0))
                    seen = dll.seen_create_env[-1]
                    self.assertEqual(seen["YSKN_LOOP_ADAPTER"], str(adp.resolve()))
                    self.assertEqual(seen["YSKN_LOOP_PASSES"], "3")
                    self.assertEqual(seen["YSKN_LOOP_OMEGA"], "0.0000")
                    self.assertEqual(seen["YSKN_LOOP_THINK_ONLY"], "1")
                finally:
                    eng.close()
                # Restored cleanly after engine creation
                self.assertEqual(os.environ.get("YSKN_LOOP_PASSES"), "7")
                self.assertEqual(os.environ.get("YSKN_LOOP_ADAPTER"), "stale")

                # 2. T=2 with explicit omega=0.20 and think_only=False
                eng2, plan2 = qrun.open_qwen4_engine(
                    w, pl,
                    lib=lib,
                    vram_total_mib=32607,
                    vram_free_mib=31800,
                    ram_total_mib=65536,
                    ram_avail_mib=48000,
                    loop_passes=2,
                    loop_adapter=adp,
                    loop_omega=0.20,
                    loop_think_only=False,
                )
                try:
                    self.assertEqual(plan2.loop_passes, 2)
                    self.assertEqual(plan2.kv_bytes_per_tok, 8068)
                    p2_n, p2_om = eng2.loop_info()
                    self.assertEqual(p2_n, 2)
                    self.assertAlmostEqual(p2_om, 0.20, places=4)
                    seen2 = dll.seen_create_env[-1]
                    self.assertEqual(seen2["YSKN_LOOP_OMEGA"], "0.2000")
                    self.assertEqual(seen2["YSKN_LOOP_THINK_ONLY"], "0")
                finally:
                    eng2.close()

                # 3. T=1 clears stale parent YSKN_LOOP_* during yskn_q4_create and restores afterwards
                eng1, plan1 = qrun.open_qwen4_engine(
                    w, pl,
                    lib=lib,
                    vram_total_mib=32607,
                    vram_free_mib=31800,
                    ram_total_mib=65536,
                    ram_avail_mib=48000,
                    loop_passes=1,
                )
                try:
                    self.assertEqual(plan1.loop_passes, 1)
                    self.assertEqual(eng1.loop_info(), (1, 0.0))
                    seen1 = dll.seen_create_env[-1]
                    self.assertIsNone(seen1["YSKN_LOOP_ADAPTER"])
                    self.assertIsNone(seen1["YSKN_LOOP_PASSES"])
                finally:
                    eng1.close()
                self.assertEqual(os.environ.get("YSKN_LOOP_ADAPTER"), "stale")
            self.assertEqual(os.environ.get("YSKN_LOOP_ADAPTER"), orig_adapter_env)

    def test_configure_server_config_loop_metadata(self):
        cfg = ServerConfig(model_id="qwen4-35b-a3b", qwen4=True)
        qrun.configure_server_config(cfg, loop_passes=3, loop_omega=0.0, loop_think_only=True)
        mj = model_json(ApiState(cfg))
        self.assertEqual(mj["loop_passes"], 3)
        self.assertEqual(mj["loop_omega"], 0.0)
        self.assertTrue(mj["loop_think_only"])


# ---- 4. CLI Argument Wiring for Qwen4 -------------------------------------------------------------------------------
class TestQwen4LoopCliWiring(unittest.TestCase):
    def test_cli_qwen4_open_stack_resolves_adapter_omega_zero_and_env(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "w.yskn").write_bytes(b"YQK4" + b"\x00" * 32)
            (d / "q.ple4").write_bytes(b"PLE4" + b"\x00" * 32)
            (d / "yasakani.json").write_text(
                json.dumps({"architecture": "qwen4_moe", "max_ctx": 1048576, "profile": "P1"}),
                encoding="utf-8",
            )
            fake_resolved = (d / "loop_adapter" / la.QWEN4_LOOP_FILENAME).resolve()
            fake_resolved.parent.mkdir(parents=True, exist_ok=True)
            fake_resolved.write_bytes(b"adapter-bytes")

            seen_env: dict[str, str | None] = {}
            seen_runner_kw: dict = {}
            resolve_calls: list[dict] = []

            def fake_resolve(explicit=None, model_dir=None, download=False, progress_cb=None, **kw):
                resolve_calls.append(dict(explicit=explicit, model_dir=model_dir, download=download))
                return fake_resolved

            class FakeEng:
                supports_vision = False
                supports_loop = True
                max_ctx = 1048576
                kv_bytes_per_tok = 10376
                ple_mode_name = "q4_pinned"

                def __init__(self, *a, **kw):
                    for k in ("YSKN_LOOP_ADAPTER", "YSKN_LOOP_PASSES", "YSKN_LOOP_OMEGA", "YSKN_LOOP_THINK_ONLY"):
                        seen_env[k] = os.environ.get(k)

                def close(self):
                    pass

            class FakeRunner:
                def __init__(self, eng, fmt, **kw):
                    seen_runner_kw.update(kw)

                def warmup(self, say=None):
                    pass

            for sub in ("serve", "chat", "bench"):
                seen_env.clear()
                seen_runner_kw.clear()
                resolve_calls.clear()
                args = ycli.build_parser().parse_args([sub, str(d), "--loop", "3"])
                args.qwen4_model_dir = d

                g32 = ygpu.GpuInfo(
                    index=0, name="NVIDIA GeForce RTX 5090", uuid="GPU-5090", compute_cap=(12, 0),
                    total_mib=32607, used_mib=800, driver="580.88",
                )
                det32 = ygpu.Detected(gpus=[g32], candidates=[g32], device=0, numbered=True)

                with mock.patch.dict(os.environ, {}, clear=False), \
                     mock.patch.object(ygpu, "detect", return_value=det32), \
                     mock.patch.object(la, "resolve_qwen4_loop_adapter", side_effect=fake_resolve), \
                     mock.patch.object(qnat, "Qwen4Engine", FakeEng), \
                     mock.patch.object(qrun, "Qwen4Runner", FakeRunner), \
                     mock.patch.object(qtok, "Qwen4ChatFormatter", lambda r: types.SimpleNamespace()), \
                     mock.patch.object(ycli, "_say", lambda *a: None):
                    os.environ.pop("YASAKANI_LOOP_OMEGA", None)
                    os.environ.pop("YASAKANI_LOOP_ADAPTER", None)
                    _, eng, _, _, plan = ycli._qwen4_open_stack(args, warm=False)

                # Offline-only in inference package (download=False; 1-click download lives in Quickstart)
                self.assertEqual(len(resolve_calls), 1, sub)
                self.assertIsNone(resolve_calls[0]["explicit"], sub)
                self.assertFalse(resolve_calls[0]["download"], sub)
                # Default Qwen4 omega is 0.0 (not Qwen3.8's 0.15!)
                self.assertEqual(args.loop_info["passes"], 3, sub)
                self.assertEqual(args.loop_info["omega"], 0.0, sub)
                self.assertEqual(seen_env["YSKN_LOOP_ADAPTER"], str(fake_resolved), sub)
                self.assertEqual(seen_env["YSKN_LOOP_PASSES"], "3", sub)
                self.assertEqual(seen_env["YSKN_LOOP_OMEGA"], "0.0000", sub)
                self.assertEqual(seen_env["YSKN_LOOP_THINK_ONLY"], "1", sub)
                self.assertEqual(plan.loop_passes, 3, sub)
                self.assertEqual(plan.kv_bytes_per_tok, 10376, sub)
                self.assertEqual(seen_runner_kw["loop_passes"], 3, sub)
                self.assertEqual(seen_runner_kw["loop_omega"], 0.0, sub)

    def test_cli_qwen4_plan_clamps_max_ctx_preserving_loop_vram(self):
        g32 = ygpu.GpuInfo(
            index=0, name="NVIDIA GeForce RTX 5090", uuid="GPU-1", compute_cap=(12, 0),
            total_mib=32607, used_mib=500, driver="580.88",
        )
        det = ygpu.Detected(gpus=[g32], candidates=[g32], device=0, numbered=True)
        args = ycli.build_parser().parse_args(["serve", "--loop", "3"])
        info_big = dict(profile="P1", weights=None, ple_by_suffix={}, draft=None, vision=None, max_ctx=1048576)
        info_small = dict(info_big, max_ctx=32768)
        p_big, _, _, _ = ycli._qwen4_plan(info_big, args, det=det)
        p_small, _, _, _ = ycli._qwen4_plan(info_small, args, det=det)
        self.assertEqual(p_big.loop_passes, 3)
        self.assertEqual(p_small.loop_passes, 3)
        self.assertEqual(p_small.max_ctx, 32768)
        self.assertEqual(p_small.kv_bytes_per_tok, 10376)
        self.assertLess(p_small.loop_extra_vram_mib, p_big.loop_extra_vram_mib)
        self.assertAlmostEqual(
            p_small.loop_extra_vram_mib,
            round(qplan.loop_extra_vram_mib(32768, kv_mode=qnat.KV_ROTG4, loop_passes=3)),
            delta=1,
        )

    def test_cli_qwen4_selfcheck_rejects_loop(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            args = ycli.build_parser().parse_args(["selfcheck", str(d)])
            args.qwen4_model_dir = d
            with mock.patch.dict(os.environ, {"YASAKANI_LOOP": "3"}, clear=False):
                with self.assertRaises(YasakaniError) as ctx:
                    ycli._qwen4_open_stack(args, warm=False)
                self.assertIn("selfcheck does not support --loop", str(ctx.exception))

    def test_issue53_cli_help_and_missing_adapter_user_error(self):
        # 1. --loop-adapter help text must not claim auto-download
        help_text = ycli.build_parser().format_help()
        for sub in ("serve", "chat", "bench"):
            sub_help = ycli.build_parser()._subparsers._group_actions[0].choices[sub].format_help()
            self.assertNotIn("auto-downloads ckpt_best.safetensors if missing", sub_help, sub)
            self.assertIn("Quickstart", sub_help, sub)
        self.assertNotIn("auto-downloads", help_text)

        # 2. Missing Qwen4 adapter under --loop 3 raises user-facing offline error (not internal fetcher= error)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "w.yskn").write_bytes(b"YQK4" + b"\x00" * 32)
            (d / "q.ple4").write_bytes(b"PLE4" + b"\x00" * 32)
            (d / "yasakani.json").write_text(
                json.dumps({"architecture": "qwen4_moe", "max_ctx": 1048576, "profile": "P1"}),
                encoding="utf-8",
            )
            empty_cache = d / "empty_cache"
            g32 = ygpu.GpuInfo(
                index=0, name="NVIDIA GeForce RTX 5090", uuid="GPU-5090", compute_cap=(12, 0),
                total_mib=32607, used_mib=800, driver="580.88",
            )
            det32 = ygpu.Detected(gpus=[g32], candidates=[g32], device=0, numbered=True)
            args = ycli.build_parser().parse_args(["serve", str(d), "--loop", "3"])
            args.qwen4_model_dir = d
            with mock.patch.dict(os.environ, {"YASAKANI_CACHE_DIR": str(empty_cache)}, clear=False), \
                 mock.patch.object(ygpu, "detect", return_value=det32):
                os.environ.pop("YASAKANI_Q4_LOOP_ADAPTER", None)
                os.environ.pop("YASAKANI_LOOP_ADAPTER", None)
                with self.assertRaises(YasakaniError) as ctx:
                    ycli._qwen4_open_stack(args, warm=False)
            msg = str(ctx.exception)
            self.assertNotIn("fetcher=", msg)
            self.assertNotIn("run with download enabled", msg)
            self.assertIn(la.QWEN4_LOOP_REPO_ID, msg)
            self.assertIn("--loop-adapter PATH", msg)
            self.assertIn("Quickstart", msg)

    def test_issue53_loop_adapter_without_loop_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            adp = d / "ckpt_best.safetensors"
            adp.write_bytes(b"stub")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("YASAKANI_LOOP", None)
                for extra in ([], ["--loop", "1"]):
                    # Qwen4 path
                    args_q4 = ycli.build_parser().parse_args(["serve", str(d), "--loop-adapter", str(adp)] + extra)
                    args_q4.qwen4_model_dir = d
                    with self.assertRaises(YasakaniError) as ctx_q4:
                        ycli._qwen4_open_stack(args_q4, warm=False)
                    self.assertEqual(str(ctx_q4.exception), "--loop-adapter requires --loop T (e.g. --loop 3)")

                    # Standard _open_stack path
                    args_std = ycli.build_parser().parse_args(["serve", str(d), "--loop-adapter", str(adp)] + extra)
                    with self.assertRaises(YasakaniError) as ctx_std:
                        ycli._open_stack(args_std, warm=False)
                    self.assertEqual(str(ctx_std.exception), "--loop-adapter requires --loop T (e.g. --loop 3)")

    def test_issue53_inkling2_and_gemma4_reject_loop_with_updated_message(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for label, fake_pack in (
                ("Inkling-2", types.SimpleNamespace(root=d, is_hf_inkling2=True, is_gemma4=False)),
                ("Gemma 4", types.SimpleNamespace(root=d, is_hf_inkling2=False, is_gemma4=True)),
            ):
                args = ycli.build_parser().parse_args(["serve", str(d), "--loop", "3"])
                with mock.patch.object(ycli.ModelPack, "load", return_value=fake_pack):
                    with self.assertRaises(YasakaniError) as ctx:
                        ycli._open_stack(args, warm=False)
                self.assertEqual(
                    str(ctx.exception),
                    f"--loop is for Qwen3.8-27B and Qwen4-35B-A3B model folders only (not for {label})",
                )

    def test_issue53_qwen4_legacy_dll_without_supports_loop_closes_and_raises(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "w.yskn").write_bytes(b"YQK4" + b"\x00" * 32)
            (d / "q.ple4").write_bytes(b"PLE4" + b"\x00" * 32)
            (d / "yasakani.json").write_text(
                json.dumps({"architecture": "qwen4_moe", "max_ctx": 1048576, "profile": "P1"}),
                encoding="utf-8",
            )
            adp = (d / "loop_adapter" / la.QWEN4_LOOP_FILENAME).resolve()
            adp.parent.mkdir(parents=True, exist_ok=True)
            adp.write_bytes(b"adapter-bytes")

            closed_calls: list[bool] = []

            class LegacyFakeEng:
                supports_vision = False
                supports_loop = False
                max_ctx = 1048576
                kv_bytes_per_tok = 5760
                ple_mode_name = "q4_pinned"

                def __init__(self, *a, **kw):
                    pass

                def close(self):
                    closed_calls.append(True)

            g32 = ygpu.GpuInfo(
                index=0, name="NVIDIA GeForce RTX 5090", uuid="GPU-5090", compute_cap=(12, 0),
                total_mib=32607, used_mib=800, driver="580.88",
            )
            det32 = ygpu.Detected(gpus=[g32], candidates=[g32], device=0, numbered=True)
            args = ycli.build_parser().parse_args(["serve", str(d), "--loop", "3", "--loop-adapter", str(adp)])
            args.qwen4_model_dir = d

            with mock.patch.object(ygpu, "detect", return_value=det32), \
                 mock.patch.object(qnat, "Qwen4Engine", LegacyFakeEng), \
                 mock.patch.object(qtok, "Qwen4ChatFormatter", lambda r: types.SimpleNamespace()), \
                 mock.patch.object(ycli, "_say", lambda *a: None):
                with self.assertRaises(YasakaniError) as ctx:
                    ycli._qwen4_open_stack(args, warm=False)
            self.assertEqual(closed_calls, [True])
            self.assertIn("does not support --loop", str(ctx.exception))

    def test_p3_v2_16gb_active_read_gib_matches_measured(self):
        self.assertAlmostEqual(qplan.PROFILES["P3"].active_read_gib, 2.73, places=2)


if __name__ == "__main__":
    unittest.main()
