# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Tests for stackable directional steering (--steer), steer_v1/raw .f32 loading, and CLI/server integration."""
from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Optional
from unittest import mock

import numpy as np

from yasakani import cli as ycli
from yasakani import inkling2_cli
from yasakani import qwen4_native as qnat
from yasakani import qwen4_tokenizer as qtok
from yasakani import runtime as yruntime
from yasakani import server
from yasakani import steer as ysteer
from yasakani._native import YasakaniError

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import test_qwen4_pkg as q4pkg  # noqa: E402


@contextmanager
def _mock_qwen4_dir():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "q4_test"
        root.mkdir()
        yq4 = root / "qwen4_test.yq4"
        ple = root / "qwen4_test.ple8"
        yq4.write_bytes(b"YQK4" + b"\x00" * 60)
        ple.write_bytes(b"PLE8" + b"\x00" * 60)
        (root / "yasakani.json").write_text(
            json.dumps(
                {
                    "architecture": yruntime.QWEN4_ARCH,
                    "model_id": "qwen4-35b-a3b-steer-test",
                    "profile": "P3",
                    "max_ctx": 32768,
                    "files": {"weights": yq4.name, "ple8": ple.name},
                }
            ),
            encoding="utf-8",
        )
        yield root, yq4, ple


def _write_steer_v1_safetensors(
    path: Path,
    *,
    meta: dict,
    tensors: dict,
) -> Path:
    hdr = {"__metadata__": meta}
    chunks = bytearray()
    offset = 0
    for name, (dtype_tag, arr) in tensors.items():
        if dtype_tag == "BF16":
            f32 = np.ascontiguousarray(arr, dtype=np.float32)
            u32 = f32.view(np.uint32)
            raw_arr = (u32 >> np.uint32(16)).astype("<u2")
            raw_bytes = raw_arr.tobytes()
        elif dtype_tag == "F16":
            raw_bytes = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            raw_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        hdr[name] = {
            "dtype": dtype_tag,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw_bytes)],
        }
        chunks.extend(raw_bytes)
        offset += len(raw_bytes)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes = hdr_bytes + (b" " * pad)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(chunks))
    return path


class ParseSteerSpecTests(unittest.TestCase):
    def test_bare_and_options_and_windows_drive(self):
        sp = ysteer.parse_steer_spec("/tmp/vec.safetensors")
        self.assertEqual(sp.path, "/tmp/vec.safetensors")
        self.assertEqual(sp.scale, 1.0)
        self.assertFalse(sp.has_attn)
        self.assertFalse(sp.has_ffn)
        self.assertFalse(sp.has_norm)

        win = ysteer.parse_steer_spec(r"C:\models\steer\ablit.f32")
        self.assertEqual(win.path, r"C:\models\steer\ablit.f32")
        self.assertEqual(win.scale, 1.0)

        win_opts = ysteer.parse_steer_spec(r"D:/dir/vec.safetensors:scale=-0.5,attn=1.25,ffn=0,norm=1")
        self.assertEqual(win_opts.path, "D:/dir/vec.safetensors")
        self.assertAlmostEqual(win_opts.scale, -0.5)
        self.assertTrue(win_opts.has_attn)
        self.assertAlmostEqual(win_opts.attn, 1.25)
        self.assertTrue(win_opts.has_ffn)
        self.assertAlmostEqual(win_opts.ffn, 0.0)
        self.assertTrue(win_opts.has_norm)
        self.assertTrue(win_opts.preserve_norm)

        bool_words = ysteer.parse_steer_spec("v.f32:NORM=false")
        self.assertTrue(bool_words.has_norm)
        self.assertFalse(bool_words.preserve_norm)

    def test_invalid_specs_rejected(self):
        bad_cases = [
            "",
            ":scale=1.0",
            "vec.safetensors:",
            "vec.safetensors:scale=1.0,",
            "vec.safetensors:scale=",
            "vec.safetensors:scale",
            "vec.safetensors:unknown=1",
            "vec.safetensors:scale=nan",
            "vec.safetensors:attn=inf",
            "vec.safetensors:norm=2",
        ]
        for bad in bad_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(YasakaniError):
                    ysteer.parse_steer_spec(bad)

    def test_specs_from_args_and_env_delimiter(self):
        class Args:
            steer = None

        with mock.patch.dict(os.environ, {"YASAKANI_STEER": r"C:\a.f32:scale=0.5,norm=1; /b.safetensors:ffn=0.8"}):
            self.assertEqual(
                ysteer.steer_specs_from_args(Args()),
                (r"C:\a.f32:scale=0.5,norm=1", "/b.safetensors:ffn=0.8"),
            )
        Args.steer = ["first.f32:scale=0", "second.safetensors"]
        self.assertEqual(ysteer.steer_specs_from_args(Args()), ("first.f32:scale=0", "second.safetensors"))


class SteerLoaderAndMathTests(unittest.TestCase):
    def test_steer_v1_safetensors_biorthogonal_and_norm_preservation(self):
        rng = np.random.default_rng(7)
        L, K, D = 2, 3, 16
        attn_in = rng.normal(size=(L, K, D)).astype(np.float32)
        attn_in /= np.linalg.norm(attn_in, axis=-1, keepdims=True)
        attn_out = rng.normal(size=(L, K, D)).astype(np.float32)
        attn_out /= np.linalg.norm(attn_out, axis=-1, keepdims=True)
        attn_sc = np.array([[1.0, 0.5, 0.0], [0.25, 0.75, 1.0]], dtype=np.float32)
        ffn_in = rng.normal(size=(L, D)).astype(np.float32)  # 2D rank-1 [L, D]
        ffn_sc = np.array([0.8, 0.0], dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            p = _write_steer_v1_safetensors(
                Path(td) / "test.steer.safetensors",
                meta={
                    "format": "steer_v1",
                    "hidden_size": str(D),
                    "num_layers": str(L),
                    "preserve_norm": "1",
                    "site": "subblock",
                },
                tensors={
                    "attn_in": ("F32", attn_in),
                    "attn_out": ("F16", attn_out),
                    "attn_scale": ("BF16", attn_sc),
                    "ffn_in": ("F32", ffn_in),
                    "ffn_scale": ("F32", ffn_sc),
                },
            )
            loaded = ysteer.load_steer_data(f"{p}:scale=1.0", hidden_size=D, num_layers=L)
            self.assertEqual(loaded["format"], "steer_v1")
            self.assertTrue(loaded["preserve_norm"])

            y = rng.normal(size=(4, D)).astype(np.float32)
            y_attn = ysteer.apply_steer_numpy(y, [loaded], layer=0, site="attn")
            np.testing.assert_allclose(
                np.linalg.norm(y_attn, axis=-1),
                np.linalg.norm(y, axis=-1),
                rtol=1e-5,
                atol=1e-5,
            )

            # scale=0 must preserve input identically
            loaded_zero = ysteer.load_steer_data(f"{p}:scale=0", hidden_size=D, num_layers=L)
            y_zero = ysteer.apply_steer_numpy(y, [loaded_zero], layer=0, site="attn")
            np.testing.assert_array_equal(y_zero, y)

            # override norm=0 clears norm preservation
            loaded_nonorm = ysteer.load_steer_data(f"{p}:norm=0", hidden_size=D, num_layers=L)
            y_ffn_nonorm = ysteer.apply_steer_numpy(y, [loaded_nonorm], layer=0, site="ffn")
            q0 = ffn_in[0]
            expected = y - (0.8 * (y @ q0)[:, None]) * q0[None, :]
            np.testing.assert_allclose(y_ffn_nonorm, expected, rtol=1e-5, atol=1e-5)

    def test_raw_f32_defaults_and_stacking(self):
        rng = np.random.default_rng(11)
        L, D = 2, 8
        raw_v = rng.normal(size=(L, D)).astype(np.float32)
        raw_v /= np.linalg.norm(raw_v, axis=-1, keepdims=True)
        with tempfile.TemporaryDirectory() as td:
            f32_path = Path(td) / "candor.f32"
            f32_path.write_bytes(raw_v.tobytes())
            st_path = _write_steer_v1_safetensors(
                Path(td) / "ablit.steer.safetensors",
                meta={"format": "steer_v1", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "1", "site": "subblock"},
                tensors={
                    "attn_in": ("F32", raw_v[:, None, :]),
                    "ffn_in": ("F32", raw_v[:, None, :]),
                },
            )
            ysteer.validate_steer_specs([str(f32_path), str(st_path)], hidden_size=D, num_layers=L)

            d_f32 = ysteer.load_steer_data(str(f32_path), hidden_size=D, num_layers=L)
            # raw .f32 default: attn=0.0, ffn=1.0, norm=False
            y = rng.normal(size=(3, D)).astype(np.float32)
            np.testing.assert_array_equal(ysteer.apply_steer_numpy(y, [d_f32], layer=0, site="attn"), y)
            np.testing.assert_allclose(
                ysteer.apply_steer_numpy(y, [d_f32], layer=0, site="ffn"),
                y - (y @ raw_v[0])[:, None] * raw_v[0][None, :],
                rtol=1e-5,
                atol=1e-5,
            )

            # Stacking st + raw .f32 applies sequentially
            d_st = ysteer.load_steer_data(str(st_path), hidden_size=D, num_layers=L)
            d_f32_half = ysteer.load_steer_data(f"{f32_path}:scale=0.5", hidden_size=D, num_layers=L)
            seq = ysteer.apply_steer_numpy(ysteer.apply_steer_numpy(y, [d_st], 0, "ffn"), [d_f32_half], 0, "ffn")
            stacked = ysteer.apply_steer_numpy(y, [d_st, d_f32_half], 0, "ffn")
            np.testing.assert_allclose(stacked, seq, rtol=1e-6, atol=1e-6)

    def test_malformed_steer_files_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_empty_tensors = _write_steer_v1_safetensors(
                d / "empty.steer.safetensors",
                meta={"format": "steer_v1", "hidden_size": "8", "num_layers": "2", "site": "subblock"},
                tensors={},
            )
            with self.assertRaises(YasakaniError):
                ysteer.load_steer_data(str(p_empty_tensors))

            p_bad_site = _write_steer_v1_safetensors(
                d / "badsite.steer.safetensors",
                meta={"format": "steer_v1", "hidden_size": "8", "num_layers": "2", "site": "residual"},
                tensors={"ffn_in": ("F32", np.zeros((2, 1, 8), np.float32))},
            )
            with self.assertRaises(YasakaniError):
                ysteer.load_steer_data(str(p_bad_site))

            p_bad_f32 = d / "bad.f32"
            p_bad_f32.write_bytes(np.zeros((2, 7), np.float32).tobytes())
            with self.assertRaises(YasakaniError):
                ysteer.load_steer_data(str(p_bad_f32), hidden_size=8, num_layers=2)

            # Malformed .safetensors of exact [L, D] F32 byte size must not fall back to raw F32.
            p_zero_st = d / "zeroed.steer.safetensors"
            p_zero_st.write_bytes(b"\x00" * (2 * 8 * 4))
            with self.assertRaises(YasakaniError):
                ysteer.load_steer_data(str(p_zero_st), hidden_size=8, num_layers=2)


class SteerNativeCliAndServerTests(unittest.TestCase):
    def test_yskn_q4_abi_declares_steer_signatures(self):
        abi_txt = (Path(__file__).resolve().parents[2] / "include" / "yskn_qwen4_abi.h").read_text(encoding="utf-8")
        for sym in qnat.STEER_SIGNATURES:
            self.assertIn(sym, abi_txt)

    def test_qwen4_engine_steer_api_and_unsupported_error(self):
        mock_dll_ok = q4pkg.MockQwen4CDll(support_steer=True)
        with _mock_qwen4_dir() as (_, yq4, ple):
            lib = qnat.Qwen4NativeLib(cdll=mock_dll_ok)
            self.assertTrue(lib.supports_steer)
            eng = qnat.Qwen4Engine(yq4, ple, max_ctx=1024, lib=lib)
            try:
                self.assertEqual(eng.steer_count(), 0)
                self.assertEqual(eng.add_steer("/tmp/a.steer.safetensors"), 1)
                self.assertEqual(eng.add_steer("/tmp/b.f32:scale=0.5"), 2)
                self.assertEqual(eng.steer_count(), 2)
                self.assertEqual(eng.set_steer(["/tmp/c.f32"]), 1)
                # Mutating steering stack invalidates live prefix state so read_prompt recomputes cleanly.
                eng.read_prompt([10, 20, 30])
                self.assertEqual(eng.fed_ids, (10, 20, 30))
                eng.add_steer("/tmp/d.f32")
                self.assertEqual(eng.fed_ids, ())
                _, cached = eng.read_prompt([10, 20, 30, 40])
                self.assertEqual(cached, 0)

                eng.read_prompt_multimodal([10, 20], None, [(1, 2, 2)])
                eng.clear_steer()
                self.assertEqual(eng.fed_ids, ())
                self.assertEqual(eng.steer_count(), 0)
            finally:
                eng.close()

        mock_dll_old = q4pkg.MockQwen4CDll(support_steer=False)
        with _mock_qwen4_dir() as (_, yq4, ple):
            lib_old = qnat.Qwen4NativeLib(cdll=mock_dll_old)
            self.assertFalse(lib_old.supports_steer)
            eng_old = qnat.Qwen4Engine(yq4, ple, max_ctx=1024, lib=lib_old)
            try:
                self.assertEqual(eng_old.steer_count(), 0)
                self.assertEqual(eng_old.set_steer([]), 0)
                with self.assertRaises(qnat.Qwen4Error):
                    eng_old.add_steer("/tmp/a.f32")
            finally:
                eng_old.close()

    def test_cli_serve_applies_stacked_steer_and_reports_in_models(self):
        mock_dll = q4pkg.MockQwen4CDll(script=[72, 105, 248046], support_steer=True)
        mock_lib = qnat.Qwen4NativeLib(cdll=mock_dll)
        fake_det = mock.MagicMock()
        fake_det.worst.return_value = types.SimpleNamespace(total_mib=32607, free_mib=30500)
        fake_det.gpu = None
        fake_det.gpus = []
        fake_fmt = mock.MagicMock(spec=qtok.Qwen4ChatFormatter)
        fake_fmt.tok = mock.MagicMock()
        fake_fmt.prompt.return_value = ([1, 2, 3], True)
        with (
            _mock_qwen4_dir() as (q4_dir, _, _),
            tempfile.TemporaryDirectory() as td,
        ):
            s1 = _write_steer_v1_safetensors(
                Path(td) / "s1.steer.safetensors",
                meta={"format": "steer_v1", "hidden_size": "16", "num_layers": "2", "preserve_norm": "1", "site": "subblock"},
                tensors={"ffn_in": ("F32", np.ones((2, 1, 16), np.float32))},
            )
            s2 = Path(td) / "s2.f32"
            s2.write_bytes(np.zeros((2, 16), np.float32).tobytes())
            spec1 = f"{s1}:scale=0.8"
            spec2 = f"{s2}:scale=0.5"

            args = ycli.build_parser().parse_args(
                [
                    "serve",
                    "--model-dir",
                    str(q4_dir),
                    "--port",
                    "0",
                    "--max-ctx",
                    "2048",
                    "--no-warmup",
                    "--steer",
                    spec1,
                    "--steer",
                    spec2,
                ]
            )
            fn = ycli._qwen4_command(args)
            self.assertIsNotNone(fn)

            real_bind = server.bind
            bound = {}
            models_resp = {}

            def spy_bind(st):
                srv = real_bind(st)
                bound["srv"] = srv
                return srv

            def probe_models(_sec):
                port = bound["srv"].server_address[1]
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/v1/models", headers={"Host": f"127.0.0.1:{port}"})
                    resp = conn.getresponse()
                    models_resp["code"] = resp.status
                    models_resp["body"] = json.loads(resp.read())
                finally:
                    conn.close()
                raise KeyboardInterrupt

            err = io.StringIO()
            with (
                mock.patch("yasakani.qwen4_native.Qwen4NativeLib", return_value=mock_lib),
                mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", return_value=fake_fmt),
                mock.patch("yasakani.cli.gpus.detect", return_value=fake_det),
                mock.patch("yasakani.cli._visible_gpu", side_effect=lambda det, dev: dev),
                mock.patch("yasakani.cli._stop_on_signals"),
                mock.patch("yasakani.server.bind", side_effect=spy_bind),
                mock.patch("yasakani.cli.time.sleep", side_effect=probe_models),
                contextlib.redirect_stderr(err),
            ):
                rc = fn(args)

            self.assertEqual(rc, 0, err.getvalue())
            self.assertEqual(mock_dll.stats["add_steer"], 2)
            self.assertEqual(models_resp["code"], 200)
            reported = models_resp["body"]["data"][0]["steer"]
            self.assertEqual(reported, [f"{s1.name}:scale=0.8", f"{s2.name}:scale=0.5"])
            for entry in reported:
                self.assertNotIn(str(s1.parent), entry)

    def test_sanitize_steer_spec_strips_local_directories(self):
        self.assertEqual(
            ysteer.sanitize_steer_spec(r"D:\models\vectors\sample.steer.safetensors:scale=0.8,norm=1"),
            "sample.steer.safetensors:scale=0.8,norm=1",
        )
        self.assertEqual(
            ysteer.sanitize_steer_spec(r"D:\models\vectors\vec.f32"),
            "vec.f32",
        )
        self.assertEqual(
            ysteer.sanitize_steer_spec("/opt/models/vectors/v1.f32:attn=0,ffn=1.2"),
            "v1.f32:attn=0,ffn=1.2",
        )
        self.assertEqual(ysteer.sanitize_steer_spec("plain.f32"), "plain.f32")

        cfg = server.ServerConfig(
            qwen4=True,
            steer_specs=(r"D:\private\dir\a.steer.safetensors:scale=0.5", "/var/private/b.f32"),
        )
        st = server.ApiState(cfg)
        self.assertEqual(server.model_json(st)["steer"], ["a.steer.safetensors:scale=0.5", "b.f32"])

    def test_cli_refuses_steer_on_inkling2_and_non_qwen4_and_selfcheck(self):
        class InkArgs:
            dflash_dir = None
            steer = ["foo.f32"]

        with self.assertRaises(YasakaniError):
            inkling2_cli.refuse_unsupported(InkArgs())

        with _mock_qwen4_dir() as (q4_dir, _, _):
            args_sc = ycli.build_parser().parse_args(["selfcheck", "--model-dir", str(q4_dir)])
            args_sc.steer = ["some.f32"]
            fn_sc = ycli._qwen4_command(args_sc)
            with self.assertRaises(YasakaniError):
                fn_sc(args_sc)

        # Unsteered ServerConfig omits "steer" field from /v1/models
        cfg = server.ServerConfig(qwen4=True)
        st = server.ApiState(cfg)
        self.assertNotIn("steer", server.model_json(st))


class SteerV2CastAndCudaTests(unittest.TestCase):
    def _find_built_dll(self) -> Optional[Path]:
        if os.environ.get("YASAKANI_TEST_CUDA_STEER") != "1":
            return None
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd is not None and not cvd.strip():
            return None
        env_dll = os.environ.get("YSKN_QWEN4_DLL") or os.environ.get("YASAKANI_QWEN4_DLL")
        if env_dll and Path(env_dll).is_file():
            return Path(env_dll)
        root = Path(__file__).resolve().parents[2]
        for cand in (
            root / "build" / "bin" / qnat.QWEN4_LIBRARY_NAME,
            root / "build" / "bin" / "Release" / qnat.QWEN4_LIBRARY_NAME,
            root / "build" / "Release" / qnat.QWEN4_LIBRARY_NAME,
            root / "build_qwen4" / "bin" / qnat.QWEN4_LIBRARY_NAME,
        ):
            if cand.is_file():
                return cand
        return None

    @contextmanager
    def _open_steer_dll(self, dll_path: Path):
        import ctypes as C

        dll_dir_handles = []
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            candidate_dirs = [dll_path.resolve().parent]
            cuda_path = os.environ.get("CUDA_PATH")
            if cuda_path:
                candidate_dirs.extend([Path(cuda_path) / "bin", Path(cuda_path) / "bin" / "x64"])
            for p_entry in os.environ.get("PATH", "").split(os.pathsep):
                if p_entry and "cuda" in p_entry.lower():
                    candidate_dirs.append(Path(p_entry))
            seen = set()
            for d in candidate_dirs:
                try:
                    rd = d.resolve()
                    key = os.path.normcase(str(rd))
                    if rd.is_dir() and key not in seen:
                        seen.add(key)
                        dll_dir_handles.append(os.add_dll_directory(str(rd)))
                except OSError:
                    pass
        try:
            try:
                dll = qnat.Qwen4NativeLib(dll_path).dll
            except qnat.Qwen4Error:
                dll = C.CDLL(str(dll_path))
            yield dll
        finally:
            for h in dll_dir_handles:
                h.close()

    def _cuda_apply(self, dll_path: Path, specs: list[str], layer: int, site: int, y: np.ndarray, L: int):
        import ctypes as C

        with self._open_steer_dll(dll_path) as dll:
            fn = dll.yskn_q4_steer_test_apply
            fn.argtypes = [
                C.POINTER(C.c_char_p),
                C.c_int32,
                C.c_int32,
                C.c_int32,
                C.c_int32,
                C.c_int32,
                C.c_int32,
                C.POINTER(C.c_float),
                C.POINTER(C.c_uint64),
                C.POINTER(C.c_uint64),
            ]
            fn.restype = C.c_int32
            arr_specs = (C.c_char_p * len(specs))(*[s.encode("utf-8") for s in specs])
            buf = np.ascontiguousarray(y, dtype=np.float32).copy()
            fired = C.c_uint64(0)
            total = C.c_uint64(0)
            rc = int(
                fn(
                    arr_specs,
                    len(specs),
                    layer,
                    site,
                    int(buf.shape[0]),
                    int(buf.shape[1]),
                    L,
                    buf.ctypes.data_as(C.POINTER(C.c_float)),
                    C.byref(fired),
                    C.byref(total),
                )
            )
            if rc != 0:
                err = ""
                last_err_fn = getattr(dll, "yskn_q4_last_error", None)
                if last_err_fn is not None:
                    last_err_fn.argtypes = []
                    last_err_fn.restype = C.c_char_p
                    raw = last_err_fn()
                    if raw:
                        err = raw.decode("utf-8", "replace")
                raise RuntimeError(f"yskn_q4_steer_test_apply rc={rc}: {err}")
            return buf, int(fired.value), int(total.value)

    def test_cuda_dll_opt_in_gating_and_error_raises_runtime_error(self):
        with tempfile.TemporaryDirectory() as td:
            fake_dll = Path(td) / qnat.QWEN4_LIBRARY_NAME
            fake_dll.write_bytes(b"")
            with mock.patch.dict(os.environ, {"YSKN_QWEN4_DLL": str(fake_dll)}, clear=False):
                os.environ.pop("YASAKANI_TEST_CUDA_STEER", None)
                self.assertIsNone(self._find_built_dll())
            with mock.patch.dict(
                os.environ,
                {"YASAKANI_TEST_CUDA_STEER": "1", "CUDA_VISIBLE_DEVICES": "", "YSKN_QWEN4_DLL": str(fake_dll)},
                clear=False,
            ):
                self.assertIsNone(self._find_built_dll())
            with mock.patch.dict(
                os.environ,
                {"YASAKANI_TEST_CUDA_STEER": "1", "CUDA_VISIBLE_DEVICES": "0", "YSKN_QWEN4_DLL": str(fake_dll)},
                clear=False,
            ):
                self.assertEqual(self._find_built_dll(), fake_dll)

        def _fail_apply(*_args):
            return -1

        def _last_err():
            return b"alpha overflow"

        fake_dll_obj = types.SimpleNamespace(
            yskn_q4_steer_test_apply=_fail_apply,
            yskn_q4_last_error=_last_err,
        )

        @contextmanager
        def _fake_open(_path):
            yield fake_dll_obj

        with mock.patch.object(self, "_open_steer_dll", side_effect=_fake_open):
            with self.assertRaisesRegex(RuntimeError, r"yskn_q4_steer_test_apply rc=-1: alpha overflow"):
                self._cuda_apply(Path("fake.dll"), ["a.steer.safetensors"], layer=0, site=0, y=np.zeros((1, 4), np.float32), L=1)

    def test_parse_cast_options_and_validation(self):
        dll_path = self._find_built_dll()
        sp = ysteer.parse_steer_spec("/tmp/cast.steer.safetensors:scale=0.5,alpha=0.25,tau_shift=-0.02,norm=1")
        self.assertTrue(sp.has_alpha)
        self.assertAlmostEqual(sp.alpha, 0.25)
        self.assertTrue(sp.has_tau_shift)
        self.assertAlmostEqual(sp.tau_shift, -0.02)
        self.assertTrue(sp.preserve_norm)

        with self.assertRaises(YasakaniError):
            ysteer.parse_steer_spec("/tmp/cast.steer.safetensors:bogus=1")

        L, D = 2, 16
        g = np.zeros((L, 1, D), dtype=np.float32)
        add = np.zeros((L, 1, D), dtype=np.float32)
        tau = np.zeros((L, 1), dtype=np.float32)
        bad_cap = np.array([[0.1], [-0.01]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p_neg_cap = _write_steer_v1_safetensors(
                Path(td) / "bad_cap.steer.safetensors",
                meta={"format": "steer_v2", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "0", "site": "subblock"},
                tensors={"attn_gate": ("F32", g), "attn_add": ("F32", add), "attn_tau": ("F32", tau), "attn_cap": ("F32", bad_cap)},
            )
            with self.assertRaises(YasakaniError):
                ysteer.load_steer_data(str(p_neg_cap), hidden_size=D, num_layers=L)

            p_no_gate = _write_steer_v1_safetensors(
                Path(td) / "no_gate.steer.safetensors",
                meta={"format": "steer_v2", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "0", "site": "subblock"},
                tensors={"attn_cap": ("F32", np.ones((L, 1), dtype=np.float32))},
            )
            with self.assertRaises(YasakaniError):
                ysteer.load_steer_data(str(p_no_gate), hidden_size=D, num_layers=L)

            # Omitting _tau must default to 0.0 (plus tau_shift) instead of failing validation.
            tiny_g = np.zeros((L, 1, D), dtype=np.float32)
            tiny_g[1, 0, 0] = 1e-9  # below 1e-8: must still unit-normalize to +1.0 along dim 0
            tiny_add = np.zeros((L, 1, D), dtype=np.float32)
            tiny_add[1, 0, 1] = 2.0
            p_no_tau = _write_steer_v1_safetensors(
                Path(td) / "no_tau.steer.safetensors",
                meta={"format": "steer_v2", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "0", "site": "subblock"},
                tensors={"attn_gate": ("F32", tiny_g), "attn_add": ("F32", tiny_add)},
            )
            loaded_nt = ysteer.load_steer_data(f"{p_no_tau}:tau_shift=-0.25", hidden_size=D, num_layers=L)
            cast_nt = loaded_nt["attn"]["cast"]
            self.assertAlmostEqual(float(cast_nt["tau"][1, 0]), -0.25, places=6)
            self.assertAlmostEqual(float(cast_nt["gate"][1, 0, 0]), 1.0, places=5)

            if dll_path is not None:
                # Zero gate with negative effective tau should fire (cos=0 > -0.25 -> excess=0.25).
                zg = np.zeros((L, 1, D), dtype=np.float32)
                p_zg = _write_steer_v1_safetensors(
                    Path(td) / "zero_gate.steer.safetensors",
                    meta={"format": "steer_v2", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "0", "site": "subblock"},
                    tensors={"attn_gate": ("F32", zg), "attn_add": ("F32", tiny_add)},
                )
                y_zg = np.zeros((1, D), dtype=np.float32)
                y_zg[0, 2] = 1.0
                got_zg, fired_zg, total_zg = self._cuda_apply(dll_path, [f"{p_zg}:tau_shift=-0.25"], layer=1, site=0, y=y_zg, L=L)
                self.assertEqual((fired_zg, total_zg), (1, 1))
                self.assertAlmostEqual(float(got_zg[0, 1]), 0.5, places=5)

                # Very small nonzero gate (1e-9) must normalize in FP64 on C++/CUDA as well.
                y_tg = np.zeros((1, D), dtype=np.float32)
                y_tg[0, 0] = 1.0
                got_tg, fired_tg, _ = self._cuda_apply(dll_path, [str(p_no_tau)], layer=1, site=0, y=y_tg, L=L)
                self.assertEqual(fired_tg, 1)
                self.assertAlmostEqual(float(got_tg[0, 1]), 2.0, places=5)

                # Overflow in defaulted alpha scalar (no *_alpha tensor, scale*alpha overflows) must fail closed.
                with self.assertRaises(RuntimeError):
                    self._cuda_apply(dll_path, [f"{p_no_tau}:scale=1e20,alpha=1e20"], layer=1, site=0, y=y_tg, L=L)

    def test_steer_v2_numpy_and_cuda_parity(self):
        dll_path = self._find_built_dll()
        rng = np.random.default_rng(123)
        for D in (2048, 4608):  # tests both smem (<=4096) and large (>4096) CUDA kernels
            L = 2
            g = np.zeros((L, 1, D), dtype=np.float32)
            g[1, 0, 0] = 3.0  # non-unit on disk; loader must unit-normalize
            add = np.zeros((L, 1, D), dtype=np.float32)
            add[1, 0, 1] = 2.5
            tau = np.array([[0.9], [0.5]], dtype=np.float32)
            cap = np.array([[0.2], [0.2]], dtype=np.float32)
            alpha = np.array([[0.0], [1.5]], dtype=np.float32)

            er_q = np.zeros((L, 1, D), dtype=np.float32)
            er_q[1, 0, 2] = 1.0
            er_sc = np.array([[0.0], [0.5]], dtype=np.float32)

            with tempfile.TemporaryDirectory() as td:
                p_cast = _write_steer_v1_safetensors(
                    Path(td) / "cast_only.steer.safetensors",
                    meta={"format": "steer_v2", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "0", "site": "subblock"},
                    tensors={
                        "attn_gate": ("F32", g),
                        "attn_add": ("F32", add),
                        "attn_tau": ("F32", tau),
                        "attn_cap": ("F32", cap),
                        "attn_alpha": ("F32", alpha),
                    },
                )
                p_hyb = _write_steer_v1_safetensors(
                    Path(td) / "cast_hyb.steer.safetensors",
                    meta={"format": "steer_v2", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "1", "site": "subblock"},
                    tensors={
                        "ffn_in": ("F32", er_q),
                        "ffn_scale": ("F32", er_sc),
                        "ffn_gate": ("F32", g),
                        "ffn_add": ("F32", add),
                        "ffn_tau": ("F32", tau),
                        "ffn_cap": ("F32", cap),
                        "ffn_alpha": ("F32", alpha),
                    },
                )
                # 4 tokens: cos=0.2 (< tau, no-op), cos=0.5 (== tau, no-op), cos=0.6 (linear), cos=0.9 (clamped)
                y = np.zeros((4, D), dtype=np.float32)
                y[0, 0], y[0, 3] = 0.2, np.sqrt(1.0 - 0.04)
                y[1, 0], y[1, 3] = 0.5, np.sqrt(1.0 - 0.25)
                y[2, 0], y[2, 3] = 0.6, np.sqrt(1.0 - 0.36)
                y[3, 0], y[3, 3] = 0.9, np.sqrt(1.0 - 0.81)
                y *= 10.0

                loaded = [ysteer.load_steer_data(str(p_cast), hidden_size=D, num_layers=L)]
                ref = ysteer.apply_steer_numpy(y, loaded, layer=1, site="attn")
                np.testing.assert_array_equal(ref[:2], y[:2])
                self.assertAlmostEqual(float(ref[2, 1]), 1.5 * 0.1 * 2.5, places=5)
                self.assertAlmostEqual(float(ref[3, 1]), 1.5 * 0.2 * 2.5, places=5)

                if dll_path is not None:
                    got, fired, total = self._cuda_apply(dll_path, [str(p_cast)], layer=1, site=0, y=y, L=L)
                    self.assertEqual((fired, total), (2, 4))
                    np.testing.assert_array_equal(got[:2], y[:2])
                    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

                    # Hybrid (K=1 + M=1 + norm=1)
                    y_hyb = rng.normal(size=(5, D)).astype(np.float32)
                    loaded_hyb = [ysteer.load_steer_data(f"{p_hyb}:alpha=0.5", hidden_size=D, num_layers=L)]
                    ref_hyb = ysteer.apply_steer_numpy(y_hyb, loaded_hyb, layer=1, site="ffn")
                    got_hyb, _, tot_hyb = self._cuda_apply(dll_path, [f"{p_hyb}:alpha=0.5"], layer=1, site=1, y=y_hyb, L=L)
                    self.assertEqual(tot_hyb, 5)
                    np.testing.assert_allclose(got_hyb, ref_hyb, rtol=1e-5, atol=1e-5)

                    # Stacked [erasure steer_v1, cast steer_v2]
                    p_v1 = _write_steer_v1_safetensors(
                        Path(td) / "v1.steer.safetensors",
                        meta={"format": "steer_v1", "hidden_size": str(D), "num_layers": str(L), "preserve_norm": "1", "site": "subblock"},
                        tensors={"attn_in": ("F32", er_q), "attn_scale": ("F32", er_sc)},
                    )
                    specs = [str(p_v1), f"{p_cast}:tau_shift=-0.15,norm=1"]
                    ref_stk = ysteer.apply_steer_numpy(
                        y,
                        [ysteer.load_steer_data(s, hidden_size=D, num_layers=L) for s in specs],
                        layer=1,
                        site="attn",
                    )
                    got_stk, fired_stk, total_stk = self._cuda_apply(dll_path, specs, layer=1, site=0, y=y, L=L)
                    self.assertEqual((fired_stk, total_stk), (3, 4))
                    np.testing.assert_allclose(got_stk, ref_stk, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
