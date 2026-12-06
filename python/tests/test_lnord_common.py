#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-runnable 0-diff parity and unit tests for tools/convert/lnord_common.py and vision_common.py."""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CONVERT_DIR = REPO_ROOT / "tools" / "convert"
if str(CONVERT_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERT_DIR))

import inkling2_quant as IQ
import lnord_common as LCOM
import vision_common as VCOM
import yskn_convert as YSKN

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

if HAS_TORCH:
    import lnord_codec as LCODEC
    import trellis_search as TS

    YSKN.need_torch()
else:
    LCODEC = None  # type: ignore[assignment]
    TS = None  # type: ignore[assignment]

Q4V = None
if HAS_TORCH:
    try:
        import q4_vision_convert as _Q4V

        Q4V = _Q4V
    except ImportError:
        Q4V = None


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_safetensors(path: Path, tensors: Dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> None:
    """Write a valid safetensors file in pure stdlib."""
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        b0 = len(payload)
        payload.extend(raw)
        b1 = len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [b0, b1]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(payload)


class TorchFreeImportTests(unittest.TestCase):
    """Verify both vision_common and lnord_common import cleanly without PyTorch."""

    def test_import_without_torch(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['torch'] = None\n"
            f"sys.path.insert(0, {str(CONVERT_DIR)!r})\n"
            "import vision_common as vc\n"
            "import lnord_common as lc\n"
            "assert vc.align_up(1, 64) == 64\n"
            "assert lc.sign_stream(16).shape == (16,)\n"
            "assert lc.pad_k_to_32(__import__('numpy').ones((2, 17), dtype='float32')).shape == (2, 32)\n"
            "try:\n"
            "    lc.fwht512_rows(None, None)\n"
            "    raise AssertionError('expected RuntimeError without torch')\n"
            "except RuntimeError:\n"
            "    pass\n"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, msg=f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")


class PureNumpyLnordCommonTests(unittest.TestCase):
    """NumPy-only 0-diff parity tests (always run even without PyTorch)."""

    def test_sign_stream_and_vectors_match_yskn_convert(self) -> None:
        for seed in (LCOM.SIGN_SEED, 0, 42, 0x12345678):
            si_ref, so_ref = YSKN.sign_vectors(512, 1024, seed=seed)
            si_new, so_new = LCOM.sign_vectors(512, 1024, seed=seed)
            self.assertEqual(si_ref.tobytes(), si_new.tobytes())
            self.assertEqual(so_ref.tobytes(), so_new.tobytes())
            self.assertEqual(si_new.dtype, np.float32)
            # Offset continuity
            full = LCOM.sign_stream(1536, offset=0, seed=seed)
            self.assertEqual(full[:512].tobytes(), si_new.tobytes())
            self.assertEqual(full[512:].tobytes(), so_new.tobytes())
            tail = LCOM.sign_stream(1024, offset=512, seed=seed)
            self.assertEqual(tail.tobytes(), so_new.tobytes())
        self.assertEqual(LCOM.sign_stream(0).shape, (0,))

    def test_load_value_tables_matches_yskn_convert_all_k(self) -> None:
        ref = YSKN.load_tables()
        got = LCOM.load_value_tables()
        self.assertEqual(set(got.keys()), {4, 6, 8, 10})
        for K in (4, 6, 8, 10):
            self.assertEqual(ref[K].dtype, got[K].dtype)
            self.assertEqual(ref[K].tobytes(), got[K].tobytes())
        got_sub = LCOM.load_value_tables(LCOM.DATA_DIR, ks=(4, 6, 8))
        self.assertEqual(set(got_sub.keys()), {4, 6, 8})
        for K in (4, 6, 8):
            self.assertEqual(ref[K].tobytes(), got_sub[K].tobytes())

    def test_feedback_tables_matches_yskn_convert(self) -> None:
        rng = np.random.default_rng(20260401)
        A = rng.standard_normal((256, 256)).astype(np.float32)
        Cb = np.triu(A)
        np.fill_diagonal(Cb, np.abs(np.diag(Cb)) + 1.0)
        for taps in (0, 4, 8):
            ref = YSKN.feedback_tables(Cb, taps)
            got = LCOM.feedback_tables(Cb, taps)
            self.assertEqual(ref.dtype, got.dtype)
            self.assertEqual(ref.tobytes(), got.tobytes())

    def test_pack_row_and_warp_zero_diff_vs_yskn_convert_all_k(self) -> None:
        rng = np.random.default_rng(20260402)
        rows, cols = 64, 512
        for K in (4, 6, 8, 10):
            dt = LCOM.sym_dtype(K)
            sym = rng.integers(0, 1 << K, size=(rows, cols // 2), dtype=np.int32).astype(dt)

            # pack_row_words flattened == yskn_convert.pack_row (including chunk boundary test)
            ref_row = YSKN.pack_row(sym, rows, cols, K, chunk=17).astype("<u4")
            got_row = LCOM.pack_row_words(sym, K, chunk=17)
            self.assertEqual(got_row.shape, (rows, cols // 256, 4 * K))
            self.assertEqual(_sha256_bytes(ref_row.tobytes()), _sha256_bytes(got_row.reshape(-1).tobytes()))

            # Lossless row unpack roundtrip for all K=4,6,8,10
            unpacked = LCOM.unpack_row_words(got_row, K)
            self.assertEqual(unpacked.dtype, dt)
            self.assertTrue(np.array_equal(unpacked, sym))

            # pack_warp == yskn_convert.pack_warp
            ref_warp = YSKN.pack_warp(sym, rows, cols, K, chunk=19).astype("<u4")
            got_warp = LCOM.pack_warp(sym, K, chunk=19)
            self.assertEqual(_sha256_bytes(ref_warp.tobytes()), _sha256_bytes(got_warp.tobytes()))

    def test_pack_lno_roundtrip_numpy(self) -> None:
        rng = np.random.default_rng(20260403)
        E, N, Kc = 3, 64, 512
        for K in (4, 6, 8):
            sym3 = rng.integers(0, 1 << K, size=(E, N, Kc // 2), dtype=np.uint8)
            rw3 = LCOM.pack_row_words(sym3, K)
            lno3 = LCOM.pack_lno_from_row(rw3, K)
            self.assertEqual(lno3.nbytes, (E * N * Kc * K) // 16)
            self.assertEqual(lno3.tobytes(), LCOM.pack_lno_from_sym(sym3, K).tobytes())
            self.assertTrue(np.array_equal(LCOM.unpack_lno_to_row(lno3, E, N, Kc, K), rw3))
            self.assertTrue(np.array_equal(LCOM.unpack_lno_to_sym(lno3, E, N, Kc, K), sym3))

            # 2D matrix (no expert dim)
            lno2 = LCOM.pack_lno_from_sym(sym3[0], K)
            self.assertEqual(lno2.tobytes(), lno3[0].tobytes())

    def test_inkling2_quant_cpu_reference_zero_diff(self) -> None:
        rng = np.random.default_rng(20260404)
        # Normal random weights + adversarial rows: all-zero block, large/tiny values, exact ties
        w = rng.standard_normal((96, 256)).astype(np.float32) * 0.15
        w[0, :32] = 0.0
        w[1, :32] = -0.0
        w[2, :16] = np.array(
            [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, -3.5],
            dtype=np.float32,
        )
        w[3, :32] = 1e-18
        w[4, :32] = 448.0

        # MXFP8 parity (search_exp=True, use_halving_tree=True)
        iq_mx = IQ.mxfp8_quant(w, search=1, threads=1)
        q_mx, s_mx, dq_mx = LCOM.quant_mxfp8(w, search_exp=True, use_halving_tree=True, return_dequant=True)
        self.assertEqual(iq_mx["weight"].tobytes(), q_mx.tobytes())
        self.assertEqual(iq_mx["scale"].tobytes(), s_mx.tobytes())
        self.assertLess(LCOM.rel_mse(w, dq_mx), 1e-2)

        # NVFP4 parity (search=6, use_halving_tree=True, return_amax=True, zero_fallback="inkling2")
        iq_nv = IQ.nvfp4_quant(w, search=6, threads=1)
        p_nv, sc_nv, amax_nv, dq_nv = LCOM.quant_nvfp4_fast(
            w, search=6, use_halving_tree=True, return_amax=True, zero_fallback="inkling2", return_dequant=True
        )
        self.assertEqual(iq_nv["weight"].tobytes(), p_nv.tobytes())
        self.assertEqual(iq_nv["scale"].tobytes(), sc_nv.tobytes())
        self.assertEqual(iq_nv["amax"].tobytes(), np.array([amax_nv], dtype=np.float32).tobytes())
        self.assertLess(LCOM.rel_mse(w, dq_nv), 0.05)

        # Multi-threaded NumPy determinism (threads=4 == threads=1)
        q_mx_mt, s_mx_mt = LCOM.quant_mxfp8(w, search_exp=True, use_halving_tree=True, threads=4)
        self.assertEqual(q_mx.tobytes(), q_mx_mt.tobytes())
        self.assertEqual(s_mx.tobytes(), s_mx_mt.tobytes())
        p_nv_mt, sc_nv_mt, amax_nv_mt = LCOM.quant_nvfp4_fast(
            w, search=6, use_halving_tree=True, return_amax=True, zero_fallback="inkling2", threads=4
        )
        self.assertEqual(p_nv.tobytes(), p_nv_mt.tobytes())
        self.assertEqual(sc_nv.tobytes(), sc_nv_mt.tobytes())
        self.assertEqual(float(amax_nv), float(amax_nv_mt))

        # All-zero matrix edge case for NVFP4
        z = np.zeros((16, 64), dtype=np.float32)
        iq_z = IQ.nvfp4_quant(z, search=6, threads=1)
        pz, scz, amaxz = LCOM.quant_nvfp4_fast(
            z, search=6, use_halving_tree=True, return_amax=True, zero_fallback="inkling2"
        )
        self.assertEqual(iq_z["weight"].tobytes(), pz.tobytes())
        self.assertEqual(iq_z["scale"].tobytes(), scz.tobytes())
        self.assertEqual(iq_z["amax"].tobytes(), np.array([amaxz], dtype=np.float32).tobytes())

    def test_helpers_block_sum_pad_k_rel_mse_q8_numpy(self) -> None:
        x = np.arange(32, dtype=np.float32).reshape(1, 32)
        self.assertEqual(float(LCOM.block_sum_halving(x)[0]), float(np.sum(x)))
        with self.assertRaises(ValueError):
            LCOM.block_sum_halving(np.zeros((2, 30), dtype=np.float32))

        w = np.ones((4, 4304), dtype=np.float32)
        wp = LCOM.pad_k_to_32(w)
        self.assertEqual(wp.shape, (4, 4320))
        self.assertTrue(np.all(wp[:, :4304] == 1.0))
        self.assertTrue(np.all(wp[:, 4304:] == 0.0))
        # Already aligned returns identical content without expanding
        self.assertIs(LCOM.pad_k_to_32(wp), wp)

        self.assertEqual(LCOM.rel_mse(w, w), 0.0)
        self.assertEqual(LCOM.rel_mse(np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32)), 0.0)

        rng = np.random.default_rng(7)
        mat = rng.standard_normal((16, 50)).astype(np.float32)
        q, sc, dq = LCOM.quant_q8_32(mat, pad_k=True, return_dequant=True)
        self.assertEqual(q.shape, (16, 64))
        self.assertEqual(sc.shape, (16, 2))
        self.assertLess(LCOM.rel_mse(mat, dq[:, :50]), 1e-4)


class VisionCommonTests(unittest.TestCase):
    """Full unit tests for tools/convert/vision_common.py (pure NumPy/stdlib)."""

    def test_align_up_and_write_aligned_padding(self) -> None:
        self.assertEqual(VCOM.align_up(0, 64), 0)
        self.assertEqual(VCOM.align_up(1, 64), 64)
        self.assertEqual(VCOM.align_up(64, 64), 64)
        self.assertEqual(VCOM.align_up(65, 64), 128)
        self.assertEqual(VCOM.align_up(100, 4096), 4096)
        self.assertEqual(VCOM.align_up(10, 12), 12)
        with self.assertRaises(ValueError):
            VCOM.align_up(-1, 64)
        with self.assertRaises(ValueError):
            VCOM.align_up(10, 0)

        buf = io.BytesIO()
        buf.write(b"YQV4" + b"\x01" * 13)
        pad = VCOM.write_aligned_padding(buf, 64)
        self.assertEqual(pad, 64 - 17)
        self.assertEqual(buf.tell(), 64)
        self.assertEqual(buf.getvalue()[17:], b"\x00" * (64 - 17))
        self.assertEqual(VCOM.write_aligned_padding(buf, 64), 0)

    def test_atomic_write_text_and_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yskn_vcom_") as td:
            root = Path(td)
            txt_path = root / "sub" / "NOTICE"
            VCOM.atomic_write_text(txt_path, "line1\nline2\n")
            self.assertEqual(txt_path.read_bytes(), b"line1\nline2\n")
            self.assertFalse((root / "sub" / "NOTICE.tmp").exists())

            # Replace existing text
            VCOM.atomic_write_text(txt_path, "updated\n")
            self.assertEqual(txt_path.read_bytes(), b"updated\n")

            # Binary callable write
            bin_path = root / "sidecar.yskn"

            def _writer(f) -> None:
                f.write(b"YQV4")
                VCOM.write_aligned_padding(f, 64)
                f.write(b"\xAB" * 32)

            VCOM.atomic_write_bytes(bin_path, _writer)
            expected = b"YQV4" + (b"\x00" * 60) + (b"\xAB" * 32)
            self.assertEqual(bin_path.read_bytes(), expected)
            self.assertFalse((root / "sidecar.yskn.tmp").exists())

            # Failure during atomic_write_bytes preserves original file and cleans .tmp
            def _boom(f) -> None:
                f.write(b"partial")
                raise RuntimeError("simulated disk error")

            with self.assertRaises(RuntimeError):
                VCOM.atomic_write_bytes(bin_path, _boom)
            self.assertEqual(bin_path.read_bytes(), expected)
            self.assertFalse((root / "sidecar.yskn.tmp").exists())

            # Raw bytes shortcut
            VCOM.atomic_write_bytes(bin_path, b"RAW_DATA")
            self.assertEqual(bin_path.read_bytes(), b"RAW_DATA")

    def test_sha256_file_and_range(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yskn_sha_") as td:
            p = Path(td) / "blob.bin"
            data = bytes((i * 37 + 11) & 0xFF for i in range(4099))
            p.write_bytes(data)

            self.assertEqual(VCOM.sha256_file(p, chunk_bytes=113), _sha256_bytes(data))
            self.assertEqual(VCOM.sha256_range(p, 0, len(data), chunk_bytes=97), _sha256_bytes(data))
            self.assertEqual(VCOM.sha256_range(p, 123, 777, chunk_bytes=19), _sha256_bytes(data[123 : 123 + 777]))
            self.assertEqual(VCOM.sha256_range(p, 500, 0), _sha256_bytes(b""))

            with self.assertRaises(EOFError):
                VCOM.sha256_range(p, len(data) - 10, 11)
            with self.assertRaises(ValueError):
                VCOM.sha256_range(p, -1, 10)

    def test_to_bf16_u16_round_to_nearest_even_and_specials(self) -> None:
        u32 = np.array(
            [
                0x00000000,  # +0.0 -> 0x0000
                0x80000000,  # -0.0 -> 0x8000
                0x7F800000,  # +Inf -> 0x7F80
                0xFF800000,  # -Inf -> 0xFF80
                0x3F800000,  # 1.0 -> 0x3F80
                0x3F808000,  # tie with even lsb -> 0x3F80
                0x3F818000,  # tie with odd lsb -> 0x3F82
                0x7F7F7FFF,  # max finite BF16 just below tie -> 0x7F7F
                0x7F7F8000,  # max finite BF16 tie -> overflow to +Inf (0x7F80)
                0x00008000,  # subnormal tie even -> 0x0000
                0x00018000,  # subnormal tie odd -> 0x0002
            ],
            dtype=np.uint32,
        )
        expected = np.array(
            [0x0000, 0x8000, 0x7F80, 0xFF80, 0x3F80, 0x3F80, 0x3F82, 0x7F7F, 0x7F80, 0x0000, 0x0002],
            dtype=np.uint16,
        )
        got = VCOM.to_bf16_u16(u32.view(np.float32))
        self.assertEqual(got.dtype, np.uint16)
        self.assertTrue(np.array_equal(got, expected), f"got={[hex(int(x)) for x in got]}")

        # Signaling and quiet NaNs must remain quiet NaN (never Inf)
        nan_u32 = np.array([0x7F800001, 0x7FC00000, 0xFFC01234], dtype=np.uint32)
        nan_bf16 = VCOM.to_bf16_u16(nan_u32.view(np.float32))
        self.assertTrue(np.all((nan_bf16 & np.uint16(0x7FFF)) > np.uint16(0x7F80)))

        if HAS_TORCH:
            rng = np.random.default_rng(20260405)
            vals = (rng.standard_normal((100, 100)).astype(np.float32) * 10.0)
            np_u16 = VCOM.to_bf16_u16(vals)
            pt_t = torch.from_numpy(vals.copy())
            pt_u16 = VCOM.to_bf16_u16(pt_t)
            pt_ref = pt_t.to(torch.bfloat16).view(torch.uint16).numpy()
            self.assertEqual(np_u16.tobytes(), pt_ref.tobytes())
            self.assertEqual(pt_u16.tobytes(), pt_ref.tobytes())

    def test_vision_common_reexports_pad_k_and_rel_mse(self) -> None:
        w = np.arange(10, dtype=np.float32).reshape(2, 5)
        wp = VCOM.pad_k_to_32(w)
        self.assertEqual(wp.shape, (2, 32))
        self.assertAlmostEqual(VCOM.rel_mse(w, wp[:, :5]), 0.0)

    def test_safetensors_shard_index_sharded_and_single(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yskn_st_") as td:
            root = Path(td)
            sharded = root / "sharded"
            sharded.mkdir()

            f32_arr = np.array([[1.25, -2.5], [3.75, 0.0]], dtype=np.float32)
            bf16_src = np.array([0.5, -1.5, 4.0, -8.0], dtype=np.float32)
            bf16_u16 = VCOM.to_bf16_u16(bf16_src)
            f16_arr = np.array([0.25, -0.75], dtype=np.float16)

            _write_safetensors(
                sharded / "model-00001-of-00002.safetensors",
                {
                    "model.language_model.norm.weight": ("F32", [2, 2], f32_arr.tobytes()),
                    "model.visual.patch_embed.weight": ("BF16", [4], bf16_u16.astype("<u2").tobytes()),
                },
                metadata={"format": "pt"},
            )
            _write_safetensors(
                sharded / "model-00002-of-00002.safetensors",
                {
                    "visual.norm.bias": ("F16", [2], f16_arr.astype("<f2").tobytes()),
                    "model.visual.blocks.0.weight": ("F32", [2, 2], f32_arr.astype("<f4").tobytes()),
                },
            )
            index_obj = {
                "weight_map": {
                    "model.language_model.norm.weight": "model-00001-of-00002.safetensors",
                    "model.visual.patch_embed.weight": "model-00001-of-00002.safetensors",
                    "visual.norm.bias": "model-00002-of-00002.safetensors",
                    "model.visual.blocks.0.weight": "model-00002-of-00002.safetensors",
                }
            }
            VCOM.atomic_write_text(sharded / "model.safetensors.index.json", json.dumps(index_obj))

            with VCOM.SafetensorsShardIndex(sharded) as idx:
                self.assertEqual(
                    idx.keys(),
                    [
                        "model.visual.blocks.0.weight",
                        "model.visual.patch_embed.weight",
                        "visual.norm.bias",
                    ],
                )
                self.assertNotIn("model.language_model.norm.weight", idx)
                self.assertEqual(len(idx), 3)

                # BF16 default decodes losslessly to float32; bf16_u16 returns exact uint16 bits
                loaded_bf16_f32 = idx.load_tensor("model.visual.patch_embed.weight")
                self.assertEqual(loaded_bf16_f32.dtype, np.float32)
                self.assertTrue(np.array_equal(loaded_bf16_f32, bf16_src))
                loaded_bf16_raw = idx.load_tensor("model.visual.patch_embed.weight", dtype="bf16_u16")
                self.assertEqual(loaded_bf16_raw.dtype, np.uint16)
                self.assertEqual(loaded_bf16_raw.tobytes(), bf16_u16.astype("<u2").tobytes())

                # F32 and F16 + explicit cast
                self.assertTrue(np.array_equal(idx.load_tensor("model.visual.blocks.0.weight"), f32_arr))
                self.assertTrue(np.array_equal(idx.load_tensor("visual.norm.bias"), f16_arr))
                self.assertEqual(idx.load_tensor("visual.norm.bias", dtype="float32").dtype, np.float32)

                # Metadata and byte-range SHA consistency
                meta = idx.tensor_meta("model.visual.patch_embed.weight")
                self.assertEqual(meta["dtype"], "BF16")
                self.assertEqual(meta["shape"], [4])
                shard_file = sharded / meta["shard"]
                self.assertEqual(
                    VCOM.sha256_range(shard_file, meta["file_offset"], meta["nbytes"]),
                    _sha256_bytes(idx.load_raw("model.visual.patch_embed.weight")),
                )

            # Single-file directory + direct file path
            single_dir = root / "single"
            single_path = single_dir / "model.safetensors"
            _write_safetensors(
                single_path,
                {
                    "model.llm.norm": ("F32", [2, 2], f32_arr.tobytes()),
                    "model.visual.proj": ("F32", [2, 2], f32_arr.tobytes()),
                },
            )
            with VCOM.SafetensorsShardIndex(single_dir) as idx_s:
                self.assertEqual(idx_s.keys(), ["model.visual.proj"])
                self.assertTrue(np.array_equal(idx_s.load_tensor("model.visual.proj"), f32_arr))
            with VCOM.SafetensorsShardIndex(single_path, prefixes=None) as idx_all:
                self.assertEqual(idx_all.keys(), ["model.llm.norm", "model.visual.proj"])

            # Path traversal in weight_map must be rejected
            evil = root / "evil"
            evil.mkdir()
            VCOM.atomic_write_text(
                evil / "model.safetensors.index.json",
                json.dumps({"weight_map": {"model.visual.x": "../single/model.safetensors"}}),
            )
            with self.assertRaises(ValueError):
                VCOM.SafetensorsShardIndex(evil)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed in this environment")
class TorchZeroDiffParityTests(unittest.TestCase):
    """CPU PyTorch bit-exact 0-diff parity tests against yskn_convert, lnord_codec, inkling2_quant, q4_vision_convert."""

    def test_rotation_and_scales_zero_diff_vs_yskn_and_lnord_codec(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(20261206)
        W = torch.randn((512, 512), generator=gen, dtype=torch.float32) * 0.05
        X = torch.randn((1024, 512), generator=gen, dtype=torch.float32)
        H = (X.t() @ X) / 1024.0
        si_np, so_np = LCOM.sign_vectors(512, 512)
        si = torch.from_numpy(si_np)
        so = torch.from_numpy(so_np)

        # fwht512_rows forward & inverse
        for inv in (False, True):
            got = LCOM.fwht512_rows(W, si, inverse=inv)
            ref_y = YSKN.fwht512_rows(W, si, inverse=inv)
            ref_l = LCODEC.fwht512_rows(W, si, inverse=inv)
            self.assertTrue(torch.equal(got.view(torch.int32), ref_y.view(torch.int32)))
            self.assertTrue(torch.equal(got.view(torch.int32), ref_l.view(torch.int32)))

        # rotate_weight (two-sided + one-sided)
        wr_got = LCOM.rotate_weight(W, si, so)
        self.assertTrue(torch.equal(wr_got.view(torch.int32), YSKN.rotate_weight(W, si, so).view(torch.int32)))
        self.assertTrue(torch.equal(wr_got.view(torch.int32), LCODEC.rotate_weight(W, si, so).view(torch.int32)))
        wr_one = LCOM.rotate_weight(W, si, None)
        self.assertTrue(torch.equal(wr_one.view(torch.int32), LCODEC.rotate_weight(W, si, None).view(torch.int32)))

        # inverse_rotate (2D two-sided, 2D one-sided, 3D batched)
        inv2 = LCOM.inverse_rotate(wr_got, si, so)
        self.assertTrue(torch.equal(inv2.view(torch.int32), YSKN.inverse_rotate(wr_got, si, so).view(torch.int32)))
        self.assertTrue(torch.equal(inv2.view(torch.int32), LCODEC.inverse_rotate(wr_got, si, so).view(torch.int32)))
        self.assertLess(float((inv2 - W).abs().max()), 1e-6)

        inv_one = LCOM.inverse_rotate(wr_one, si, None)
        self.assertTrue(torch.equal(inv_one.view(torch.int32), LCODEC.inverse_rotate(wr_one, si, None).view(torch.int32)))

        batched = torch.stack([wr_got, wr_got * 0.5], dim=0)
        inv3 = LCOM.inverse_rotate(batched, si, so)
        self.assertTrue(torch.equal(inv3.view(torch.int32), LCODEC.inverse_rotate(batched, si, so).view(torch.int32)))

        # rotate_stat
        hr_got = LCOM.rotate_stat(H, si)
        self.assertTrue(torch.equal(hr_got.view(torch.int32), YSKN.rotate_stat(H, si).view(torch.int32)))
        self.assertTrue(torch.equal(hr_got.view(torch.int32), LCODEC.rotate_stat(H, si).view(torch.int32)))

        # row_scale16 & row_scale16_direct
        s16_got = LCOM.row_scale16(W)
        self.assertTrue(torch.equal(s16_got.view(torch.int16), YSKN.row_scale16(W).view(torch.int16)))
        self.assertTrue(torch.equal(s16_got.view(torch.int16), LCODEC.row_scale16(W).view(torch.int16)))
        s16d_got = LCOM.row_scale16_direct(W)
        self.assertTrue(torch.equal(s16d_got.view(torch.int16), YSKN.row_scale16_direct(W).view(torch.int16)))

    def test_upper_factor_and_input_side_zero_diff_both_modes(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(20261207)
        X = torch.randn((1024, 512), generator=gen, dtype=torch.float64)
        H_spd = (X.t() @ X) / 1024.0

        # Mode A: auto_escalate=False -> bit-exact vs yskn_convert
        c_y = YSKN.upper_factor_of_inverse(H_spd, LCOM.DAMP_IN)
        c_new = LCOM.upper_factor_of_inverse(H_spd, LCOM.DAMP_IN, auto_escalate=False)
        self.assertTrue(torch.equal(c_y.view(torch.int32), c_new.view(torch.int32)))

        cm_y, fbs_y = YSKN.input_side(H_spd, LCOM.TAPS, LCOM.DAMP_IN)
        cm_n, fbs_n = LCOM.input_side(H_spd, LCOM.TAPS, LCOM.DAMP_IN, auto_escalate=False)
        self.assertTrue(torch.equal(cm_y.view(torch.int32), cm_n.view(torch.int32)))
        self.assertEqual(len(fbs_y), len(fbs_n))
        for fy, fn in zip(fbs_y, fbs_n):
            self.assertTrue(torch.equal(fy.view(torch.int32), fn.view(torch.int32)))

        # Mode B: auto_escalate=True -> bit-exact vs lnord_codec (SPD, ill-conditioned, zero, indefinite fallback)
        H_asym = H_spd.clone()
        H_asym[0, 1] += 1e-5
        H_near_indef = H_spd.clone()
        H_near_indef[0, 0] -= 0.5 * float(H_spd.diagonal().mean())
        H_zero = torch.zeros((64, 64), dtype=torch.float64)
        H_bad = -10.0 * torch.eye(64, dtype=torch.float64)
        H_bad[0, 0] = 1000.0  # positive mean diag, but negative eigenvalues force diagonal fallback
        for H_case in (H_spd, H_asym, H_near_indef, H_zero, H_bad):
            ref_c = LCODEC.upper_factor_of_inverse(H_case, damp=LCOM.DAMP_IN)
            got_c = LCOM.upper_factor_of_inverse(H_case, damp=LCOM.DAMP_IN, auto_escalate=True)
            self.assertTrue(torch.equal(ref_c.view(torch.int32), got_c.view(torch.int32)))

        cm_l, fbs_l = LCODEC.input_side(H_asym, taps=LCOM.TAPS, damp=LCOM.DAMP_IN)
        cm_ln, fbs_ln = LCOM.input_side(H_asym, taps=LCOM.TAPS, damp=LCOM.DAMP_IN, auto_escalate=True)
        self.assertTrue(torch.equal(cm_l.view(torch.int32), cm_ln.view(torch.int32)))
        for fl, fln in zip(fbs_l, fbs_ln):
            self.assertTrue(torch.equal(fl.view(torch.int32), fln.view(torch.int32)))

    def test_encode_matrix_and_packing_zero_diff_vs_yskn_convert_all_k(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(20261208)
        m, n = 16, 512
        Wrot = torch.randn((m, n), generator=gen, dtype=torch.float32) * 0.05
        X = torch.randn((1024, n), generator=gen, dtype=torch.float32)
        Y = torch.randn((128, m), generator=gen, dtype=torch.float32)
        HI64 = ((X.t() @ X) / 1024.0).double()
        HO64 = ((Y.t() @ Y) / 128.0).double()
        tables = LCOM.load_value_tables()

        for K in (4, 6, 8, 10):
            tab32 = torch.from_numpy(tables[K].view(np.float16).astype(np.float32).reshape(-1, 2))
            # Two-sided LDLQ parity vs yskn_convert
            st_ref: dict = {}
            st_got: dict = {}
            sym_ref, s16_ref, Q_ref = YSKN.encode_matrix(
                Wrot, HI64, TS.reference_search, tab32, K=K, HO64=HO64, R=8, stats=st_ref
            )
            sym_got, s16_got, Q_got = LCOM.encode_matrix(
                Wrot, HI64, TS.reference_search, tab32, K=K, HO64=HO64, R=8, stats=st_got, auto_escalate=False
            )
            self.assertEqual(sym_ref.tobytes(), sym_got.tobytes(), f"K={K} two-sided symbols differed")
            self.assertTrue(torch.equal(s16_ref.view(torch.int16), s16_got.view(torch.int16)))
            self.assertTrue(torch.equal(Q_ref.view(torch.int32), Q_got.view(torch.int32)))
            self.assertEqual(st_ref, st_got)

            # quad_error parity (1-sided and 2-sided)
            D = Wrot - Q_got
            self.assertEqual(YSKN.quad(D, HI64), LCOM.quad_error(D, HI64))
            self.assertEqual(YSKN.quad(D, HI64, HO64), LCOM.quad_error(D, HI64, HO64))

            # decode_block parity on first 256-col block
            sb0 = torch.from_numpy(sym_got[:, :128].astype(np.int64))
            db_ref = YSKN.decode_block(sb0, tab32, s16_ref.float(), K)
            db_got = LCOM.decode_block(sb0, tab32, s16_got.float(), K)
            self.assertTrue(torch.equal(db_ref.view(torch.int32), db_got.view(torch.int32)))

            # Stream packing parity on real encoded symbols
            sym_typed = sym_got.astype(LCOM.sym_dtype(K))
            self.assertEqual(
                YSKN.pack_warp(sym_typed, m, n, K).astype("<u4").tobytes(),
                LCOM.pack_warp(sym_typed, K).tobytes(),
            )
            self.assertEqual(
                YSKN.pack_row(sym_typed, m, n, K).astype("<u4").tobytes(),
                LCOM.pack_row_words(sym_typed, K).reshape(-1).tobytes(),
            )

        # Direct encode_rows parity with row_scale16_direct (yskn_convert head path) and Cm=None (lnord_codec path)
        tab8 = torch.from_numpy(tables[8].view(np.float16).astype(np.float32).reshape(-1, 2))
        s16d = LCOM.row_scale16_direct(Wrot)
        Cm, fbs = LCOM.input_side(HI64, LCOM.TAPS, LCOM.DAMP_IN, auto_escalate=False)
        er_ref, q_ref = YSKN.encode_rows(Wrot, Cm, fbs, TS.reference_search, tab8, 8, LCOM.TAPS, s16d)
        er_got, q_got = LCOM.encode_rows(Wrot, Cm, fbs, TS.reference_search, tab8, 8, LCOM.TAPS, s16d)
        self.assertTrue(torch.equal(er_ref, er_got))
        self.assertTrue(torch.equal(q_ref.view(torch.int32), q_got.view(torch.int32)))

        er_none_ref, q_none_ref = LCODEC.encode_rows(Wrot, None, None, TS.reference_search, tab8, 8, 0, s16d)
        er_none_got, q_none_got = LCOM.encode_rows(Wrot, None, None, TS.reference_search, tab8, 8, 0, s16d)
        self.assertTrue(torch.equal(er_none_ref, er_none_got))
        self.assertTrue(torch.equal(q_none_ref.view(torch.int32), q_none_got.view(torch.int32)))

    def test_encode_matrix_and_lno_zero_diff_vs_lnord_codec(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(20261209)
        m, n = 16, 512
        Wrot = torch.randn((m, n), generator=gen, dtype=torch.float32) * 0.05
        X = torch.randn((1024, n), generator=gen, dtype=torch.float32)
        Y = torch.randn((128, m), generator=gen, dtype=torch.float32)
        HI64 = ((X.t() @ X) / 1024.0).double()
        HO64 = ((Y.t() @ Y) / 128.0).double()
        tables = LCOM.load_value_tables(ks=(4, 6, 8))

        for K in (4, 6, 8):
            tab32 = torch.from_numpy(tables[K].view(np.float16).astype(np.float32).reshape(-1, 2))
            for hi_arg, ho_arg in ((None, None), (HI64, None), (HI64, HO64)):
                sym_ref, sc_ref, Q_ref = LCODEC.encode_matrix_lnord(
                    Wrot, hi_arg, TS.reference_search, tab32, K=K, taps=LCOM.TAPS, damp=LCOM.DAMP_IN,
                    HO64=ho_arg, row_block=8
                )
                sym_got, sc_got, Q_got = LCOM.encode_matrix(
                    Wrot, hi_arg, TS.reference_search, tab32, K=K, taps=LCOM.TAPS, damp=LCOM.DAMP_IN,
                    HO64=ho_arg, row_block=8, auto_escalate=True, sym_as_uint8=True, scales_as_u16=True
                )
                self.assertEqual(sym_ref.tobytes(), sym_got.tobytes())
                self.assertEqual(sc_ref.tobytes(), sc_got.tobytes())
                self.assertTrue(torch.equal(Q_ref.view(torch.int32), Q_got.view(torch.int32)))

            # pack_row_words & pack_lno_from_row & CUDA warp-decoder simulation parity
            rw_ref = LCODEC.pack_row_words(sym_ref, K)
            rw_got = LCOM.pack_row_words(sym_got, K)
            self.assertEqual(rw_ref.tobytes(), rw_got.tobytes())

            lno_ref = LCODEC.pack_lno_from_row(rw_ref, K)
            lno_got = LCOM.pack_lno_from_row(rw_got, K)
            self.assertEqual(lno_ref.tobytes(), lno_got.tobytes())

            lut8_u16, gamma = LCODEC.build_lut8_and_gamma(tables[K])
            tau = sc_got.view("<f2").astype(np.float32) * float(gamma)
            sim_ref = LCODEC.simulate_q4_moe_lnord_warp_decode(lno_ref, lut8_u16, tau, m, n, K)
            sim_got = LCODEC.simulate_q4_moe_lnord_warp_decode(lno_got, lut8_u16, tau, m, n, K)
            self.assertEqual(sim_ref.tobytes(), sim_got.tobytes())

    def test_quantizers_zero_diff_vs_lnord_codec_inkling2_and_q4_vision(self) -> None:
        rng = np.random.default_rng(20261210)
        w_np = rng.standard_normal((64, 256)).astype(np.float32) * 0.2
        w_np[0, :32] = 0.0  # test zero-block edge behavior across all backends
        w_t = torch.from_numpy(w_np.copy())

        # 1. MXFP8 vs lnord_codec (search_exp=False) — Torch AND NumPy paths
        lc_mx_w, lc_mx_e = LCODEC.quant_mxfp8(w_t, device="cpu")
        cm_mx_w, cm_mx_e, cm_mx_dq = LCOM.quant_mxfp8(w_t, search_exp=False, return_dequant=True)
        self.assertEqual(lc_mx_w, cm_mx_w.contiguous().numpy().tobytes())
        self.assertEqual(lc_mx_e, cm_mx_e.contiguous().numpy().tobytes())
        self.assertTrue(torch.equal(LCODEC.dequant_mxfp8(lc_mx_w, lc_mx_e, 64, 256).view(torch.int32), cm_mx_dq.view(torch.int32)))

        cm_mx_np_w, cm_mx_np_e = LCOM.quant_mxfp8(w_np, search_exp=False)
        self.assertEqual(lc_mx_w, cm_mx_np_w.tobytes())
        self.assertEqual(lc_mx_e, cm_mx_np_e.tobytes())

        # 2. MXFP8 vs inkling2_quant (search_exp=True, use_halving_tree=True) — NumPy & Torch
        tnv, tmx = IQ.torch_quantisers("cpu")
        iq_mx_np = IQ.mxfp8_quant(w_np, search=1, threads=1)
        iq_mx_pt = tmx(w_np, search=1)
        cm_iq_mx_pt_w, cm_iq_mx_pt_e = LCOM.quant_mxfp8(w_t, search_exp=True, use_halving_tree=True)
        cm_iq_mx_np_w, cm_iq_mx_np_e = LCOM.quant_mxfp8(w_np, search_exp=True, use_halving_tree=True)
        self.assertEqual(iq_mx_np["weight"].tobytes(), iq_mx_pt["weight"].tobytes())
        self.assertEqual(iq_mx_np["weight"].tobytes(), cm_iq_mx_pt_w.numpy().tobytes())
        self.assertEqual(iq_mx_np["scale"].tobytes(), cm_iq_mx_pt_e.numpy().tobytes())
        self.assertEqual(iq_mx_np["weight"].tobytes(), cm_iq_mx_np_w.tobytes())
        self.assertEqual(iq_mx_np["scale"].tobytes(), cm_iq_mx_np_e.tobytes())

        # 3. NVFP4 vs lnord_codec (use_halving_tree=False, zero_fallback="lnord")
        lc_nv_p, lc_nv_s, lc_nv_f = LCODEC.quant_nvfp4_fast(w_t, device="cpu", search=6)
        cm_nv_p, cm_nv_s, cm_nv_f, cm_nv_dq = LCOM.quant_nvfp4_fast(
            w_t, search=6, use_halving_tree=False, zero_fallback="lnord", return_dequant=True
        )
        self.assertEqual(lc_nv_p, cm_nv_p.contiguous().numpy().tobytes())
        self.assertEqual(lc_nv_s, cm_nv_s.contiguous().numpy().tobytes())
        self.assertEqual(lc_nv_f, struct.pack("<f", float(cm_nv_f)))
        self.assertTrue(
            torch.equal(LCODEC.dequant_nvfp4(lc_nv_p, lc_nv_s, lc_nv_f, 64, 256).view(torch.int32), cm_nv_dq.view(torch.int32))
        )

        # 4. NVFP4 vs inkling2_quant (use_halving_tree=True, zero_fallback="inkling2", return_amax=True) — NumPy & Torch
        iq_nv_np = IQ.nvfp4_quant(w_np, search=6, threads=1)
        iq_nv_pt = tnv(w_np, search=6)
        cm_iq_nv_pt_p, cm_iq_nv_pt_s, cm_iq_nv_pt_a = LCOM.quant_nvfp4_fast(
            w_t, search=6, use_halving_tree=True, zero_fallback="inkling2", return_amax=True
        )
        cm_iq_nv_np_p, cm_iq_nv_np_s, cm_iq_nv_np_a = LCOM.quant_nvfp4_fast(
            w_np, search=6, use_halving_tree=True, zero_fallback="inkling2", return_amax=True
        )
        self.assertEqual(iq_nv_np["weight"].tobytes(), iq_nv_pt["weight"].tobytes())
        self.assertEqual(iq_nv_np["weight"].tobytes(), cm_iq_nv_pt_p.numpy().tobytes())
        self.assertEqual(iq_nv_np["scale"].tobytes(), cm_iq_nv_pt_s.numpy().tobytes())
        self.assertEqual(iq_nv_np["amax"].tobytes(), np.array([cm_iq_nv_pt_a], dtype=np.float32).tobytes())
        self.assertEqual(iq_nv_np["weight"].tobytes(), cm_iq_nv_np_p.tobytes())
        self.assertEqual(iq_nv_np["scale"].tobytes(), cm_iq_nv_np_s.tobytes())
        self.assertEqual(iq_nv_np["amax"].tobytes(), np.array([cm_iq_nv_np_a], dtype=np.float32).tobytes())

        # 5. Q8_32 vs lnord_codec (use_reciprocal=False) — Torch & NumPy
        lc_q8_q, lc_q8_s = LCODEC.quant_q8_32(w_t)
        cm_q8_q, cm_q8_s, cm_q8_dq = LCOM.quant_q8_32(w_t, use_reciprocal=False, return_dequant=True)
        self.assertEqual(lc_q8_q, cm_q8_q.contiguous().numpy().tobytes())
        self.assertEqual(lc_q8_s, cm_q8_s.contiguous().numpy().tobytes())
        self.assertTrue(torch.equal(LCODEC.dequant_q8_32(lc_q8_q, lc_q8_s, 64, 256).view(torch.int32), cm_q8_dq.view(torch.int32)))

        cm_q8_np_q, cm_q8_np_s = LCOM.quant_q8_32(w_np, use_reciprocal=False)
        self.assertEqual(lc_q8_q, cm_q8_np_q.tobytes())
        self.assertEqual(lc_q8_s, cm_q8_np_s.tobytes())

        # 6. Q8_32 & MXFP8 vs q4_vision_convert (non-32-aligned K=144 -> padded 160)
        if Q4V is not None:
            w_unaligned = torch.from_numpy(rng.standard_normal((32, 144)).astype(np.float32) * 0.1)
            q4_q, q4_s, q4_mse, q4_shp = Q4V.quantize_q8_32(w_unaligned)
            cm_q, cm_s, cm_dq = LCOM.quant_q8_32(w_unaligned, pad_k=True, use_reciprocal=True, return_dequant=True)
            self.assertEqual(tuple(cm_q.shape), q4_shp)
            self.assertEqual(q4_q.tobytes(), cm_q.numpy().tobytes())
            self.assertEqual(q4_s.tobytes(), cm_s.numpy().tobytes())
            self.assertEqual(q4_mse, LCOM.rel_mse(w_unaligned, cm_dq[:, :144]))

            q4_mw, q4_ms, q4_mmse, q4_mshp = Q4V.quantize_mxfp8(w_unaligned)
            cm_mw, cm_ms, cm_mdq = LCOM.quant_mxfp8(w_unaligned, pad_k=True, search_exp=False, return_dequant=True)
            self.assertEqual(tuple(cm_mw.shape), q4_mshp)
            self.assertEqual(q4_mw.tobytes(), cm_mw.numpy().tobytes())
            self.assertEqual(q4_ms.tobytes(), cm_ms.numpy().tobytes())
            self.assertEqual(q4_mmse, LCOM.rel_mse(w_unaligned, cm_mdq[:, :144]))


class MigrationParityTests(unittest.TestCase):
    """Verify post-migration delegation, pre-migration golden hashes, dual imports, and Q4 vision I/O."""

    def test_delegation_aliases_and_identities(self) -> None:
        self.assertIs(YSKN.sign_stream, LCOM.sign_stream)
        self.assertIs(YSKN.sign_vectors, LCOM.sign_vectors)
        self.assertIs(YSKN.fwht512_rows, LCOM.fwht512_rows)
        self.assertIs(YSKN.rotate_weight, LCOM.rotate_weight)
        self.assertIs(YSKN.inverse_rotate, LCOM.inverse_rotate)
        self.assertIs(YSKN.rotate_stat, LCOM.rotate_stat)
        self.assertIs(YSKN.feedback_tables, LCOM.feedback_tables)
        self.assertIs(YSKN.row_scale16, LCOM.row_scale16)
        self.assertIs(YSKN.row_scale16_direct, LCOM.row_scale16_direct)
        self.assertIs(YSKN.decode_block, LCOM.decode_block)
        self.assertIs(YSKN.encode_rows, LCOM.encode_rows)
        self.assertIs(YSKN.quad, LCOM.quad_error)
        self.assertIs(YSKN.quad_error, LCOM.quad_error)
        self.assertIs(YSKN.load_tables, LCOM.load_value_tables)
        self.assertIs(YSKN.load_value_tables, LCOM.load_value_tables)
        self.assertIs(YSKN.pack_row_words, LCOM.pack_row_words)
        self.assertIs(YSKN.sym_dtype, LCOM.sym_dtype)

        self.assertIs(IQ.e4m3_encode, LCOM.e4m3_encode)
        self.assertIs(IQ.e2m1_encode, LCOM.e2m1_encode)
        self.assertIs(IQ.block_sum, LCOM.block_sum_halving)
        self.assertIs(IQ.E2M1_VALUES, LCOM.E2M1_VALS)

        if HAS_TORCH:
            self.assertIs(LCODEC.sign_stream, LCOM.sign_stream)
            self.assertIs(LCODEC.sign_vectors, LCOM.sign_vectors)
            self.assertIs(LCODEC.fwht512_rows, LCOM.fwht512_rows)
            self.assertIs(LCODEC.rotate_weight, LCOM.rotate_weight)
            self.assertIs(LCODEC.inverse_rotate, LCOM.inverse_rotate)
            self.assertIs(LCODEC.rotate_stat, LCOM.rotate_stat)
            self.assertIs(LCODEC.feedback_tables, LCOM.feedback_tables)
            self.assertIs(LCODEC.row_scale16, LCOM.row_scale16)
            self.assertIs(LCODEC.decode_block, LCOM.decode_block)
            self.assertIs(LCODEC.encode_rows, LCOM.encode_rows)
            self.assertIs(LCODEC.quad_error, LCOM.quad_error)
            self.assertIs(LCODEC.pack_row_words, LCOM.pack_row_words)
            self.assertIs(LCODEC.unpack_row_words, LCOM.unpack_row_words)
            self.assertIs(LCODEC.pack_lno_from_row, LCOM.pack_lno_from_row)
            self.assertIs(LCODEC.pack_lno_from_sym, LCOM.pack_lno_from_sym)
            self.assertIs(LCODEC.unpack_lno_to_row, LCOM.unpack_lno_to_row)
            self.assertIs(LCODEC.unpack_lno_to_sym, LCOM.unpack_lno_to_sym)
            if Q4V is not None:
                self.assertIs(Q4V.to_bf16_u16, VCOM.to_bf16_u16)
                self.assertIs(Q4V.pad_k_to_32, LCOM.pad_k_to_32)
            import qwen4_lnord_convert as Q4C

            self.assertIs(Q4C.quad_error, LCOM.quad_error)

    def test_pre_migration_golden_hashes_exact_match(self) -> None:
        """Golden SHA-256 digests captured before migration must remain byte-for-byte identical."""
        golden = {
            "yskn_sign_512x512": "2af541cdd3c5f66d2b8385f856a239e7b897c64c38d18bcb697c404217ef8c19",
            "yskn_tables_all_k": "b149895863ed68466bd64c24e7991bdcbf6e95bb6ed7664d311b14eaf186bf6f",
            "iq_nv_s6": "ab01b4376a88be4b71738b546b2951d135235de1d8ef60b7d31ff21bff7695d3",
            "iq_nv_s0": "b22db470a675ce019a177592574eb20b2ef358e7d360d6f4141e56a188304dfe",
            "iq_mx_s1": "30db58fec88920878da3b94fc9531b7f522173b052e3bbb74d826b04cd5645e3",
            "iq_mx_s0": "9d170d3d2c80e0393da661e186666219a4e3484b2833fc884c0817ea316fd0c8",
            "pack_k4": "c1f5c5952d2dd0681feaaa62310d35b116f7bac01e0104ece9d17629e7f881ee",
            "pack_k6": "9674e586c6383f597bbe271e488efc16a2568d2e203633a8433f70520dd62fd2",
            "pack_k8": "692c06ddefa91b6c2fcae897ca2ec4bf685b42d8ddec589958422c531572aa19",
            "pack_k10": "61980d8dc1c6f2a81fff342512727046f8e01023b0db4f63ee91a2db4008a890",
        }

        def _h(*arrs: np.ndarray) -> str:
            h = hashlib.sha256()
            for a in arrs:
                h.update(np.ascontiguousarray(a).tobytes())
            return h.hexdigest()

        si, so = YSKN.sign_vectors(512, 512, seed=7)
        self.assertEqual(_h(si, so), golden["yskn_sign_512x512"])
        tabs = YSKN.load_tables()
        self.assertEqual(_h(*(tabs[k] for k in (4, 6, 8, 10))), golden["yskn_tables_all_k"])

        rng2 = np.random.default_rng(20260402)
        for K in (4, 6, 8, 10):
            sym = rng2.integers(0, 1 << K, size=(64, 256), dtype=np.int32).astype(YSKN.sym_dtype(K))
            got = _h(YSKN.pack_row(sym, 64, 512, K, chunk=17), YSKN.pack_warp(sym, 64, 512, K, chunk=19))
            self.assertEqual(got, golden[f"pack_k{K}"], f"pack golden mismatch for K={K}")

        rng = np.random.default_rng(20261210)
        w_np = rng.standard_normal((64, 256)).astype(np.float32) * 0.2
        w_np[0, :32] = 0.0
        nv6 = IQ.nvfp4_quant(w_np, 6, 1)
        nv0 = IQ.nvfp4_quant(w_np, 0, 1)
        mx1 = IQ.mxfp8_quant(w_np, 1, 1)
        mx0 = IQ.mxfp8_quant(w_np, 0, 1)
        self.assertEqual(_h(nv6["weight"], nv6["scale"], nv6["amax"]), golden["iq_nv_s6"])
        self.assertEqual(_h(nv0["weight"], nv0["scale"], nv0["amax"]), golden["iq_nv_s0"])
        self.assertEqual(_h(mx1["weight"], mx1["scale"]), golden["iq_mx_s1"])
        self.assertEqual(_h(mx0["weight"], mx0["scale"]), golden["iq_mx_s0"])

        if HAS_TORCH:
            tnv, tmx = IQ.torch_quantisers("cpu")
            tnv6 = tnv(w_np, 6)
            tmx1 = tmx(w_np, 1)
            tmx0 = tmx(w_np, 0)
            self.assertEqual(_h(tnv6["weight"], tnv6["scale"], tnv6["amax"]), golden["iq_nv_s6"])
            self.assertEqual(_h(tmx1["weight"], tmx1["scale"]), golden["iq_mx_s1"])
            self.assertEqual(_h(tmx0["weight"], tmx0["scale"]), golden["iq_mx_s0"])

    def test_package_and_torch_free_imports(self) -> None:
        code_notorch = (
            "import importlib.util, sys\n"
            "sys.modules['torch'] = None\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            "from tools.convert import lnord_common, vision_common, yskn_convert, inkling2_quant, inkling2_vision_convert\n"
            "assert yskn_convert.quad is lnord_common.quad_error\n"
            "assert inkling2_quant.block_sum is lnord_common.block_sum_halving\n"
            "assert inkling2_vision_convert.sha256_of is not None\n"
            f"spec = importlib.util.spec_from_file_location('_ink2v_isolated', {str(CONVERT_DIR / 'inkling2_vision_convert.py')!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "assert hasattr(mod, 'convert_vision')\n"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code_notorch],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(res.returncode, 0, msg=f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")

        if HAS_TORCH:
            code_torch = (
                "import sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from tools.convert import (\n"
                "    lnord_common, vision_common, yskn_convert, lnord_codec,\n"
                "    gemma4_convert, qwen4_lnord_convert, inkling2_quant,\n"
                "    inkling2_vision_convert, q4_vision_convert, eval_qwen4_quality,\n"
                ")\n"
                "assert gemma4_convert.quad is lnord_common.quad_error\n"
                "assert qwen4_lnord_convert.quad_error is lnord_common.quad_error\n"
                "assert eval_qwen4_quality.unpack_row_words is lnord_common.unpack_row_words\n"
                "assert q4_vision_convert.to_bf16_u16 is vision_common.to_bf16_u16\n"
            )
            res2 = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", "-c", code_torch],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res2.returncode, 0, msg=f"stdout:\n{res2.stdout}\nstderr:\n{res2.stderr}")

    @unittest.skipUnless(HAS_TORCH and Q4V is not None, "PyTorch / q4_vision_convert required")
    def test_q4_vision_loader_and_writer_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yskn_q4v_") as td:
            root = Path(td)
            bf16_u16 = VCOM.to_bf16_u16(np.array([1.0, -2.0, 0.5, -0.25], dtype=np.float32))
            shard0: Dict[str, tuple[str, list[int], bytes]] = {}
            shard1: Dict[str, tuple[str, list[int], bytes]] = {}
            weight_map: Dict[str, str] = {"model.language_model.norm.weight": "s0.safetensors"}
            shard0["model.language_model.norm.weight"] = ("BF16", [4], bf16_u16.astype("<u2").tobytes())
            for i in range(333):
                k = f"model.visual.t{i:03d}"
                if i < 166:
                    shard0[k] = ("BF16", [4], bf16_u16.astype("<u2").tobytes())
                    weight_map[k] = "s0.safetensors"
                else:
                    shard1[k] = ("BF16", [4], bf16_u16.astype("<u2").tobytes())
                    weight_map[k] = "s1.safetensors"
            _write_safetensors(root / "s0.safetensors", shard0)
            _write_safetensors(root / "s1.safetensors", shard1)
            VCOM.atomic_write_text(root / "model.safetensors.index.json", json.dumps({"weight_map": weight_map}))

            sd = Q4V.load_visual_tensors(root)
            self.assertEqual(len(sd), 333)
            self.assertEqual(sd["t000"].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(sd["t332"].view(torch.uint16), torch.from_numpy(bf16_u16)))

            # Roundtrip Yqv4Writer with BF16, Q8, and MXFP8 linear weights
            out_yskn = root / "test_vis.yskn"
            wr = Q4V.Yqv4Writer()
            w = torch.randn((16, 48), dtype=torch.float32)
            wr.add_bf16("emb", w)
            wr.add_linear("lin_q8", w, "q8")
            wr.add_linear("lin_mx", w, "mxfp8")
            total = wr.write(out_yskn, {"kind": "test"})
            self.assertEqual(out_yskn.stat().st_size, total)
            raw = out_yskn.read_bytes()
            self.assertEqual(raw[:4], b"YQV4")
            ver, jlen, data_off, data_bytes = struct.unpack_from("<IQQQ", raw, 4)
            self.assertEqual((ver, data_off % 64, data_off + data_bytes), (1, 0, total))
            hdr = json.loads(raw[32 : 32 + jlen].decode("utf-8"))
            self.assertEqual(len(hdr["tensors"]), 3)
            for e in hdr["tensors"]:
                self.assertEqual(e["offset"] % 64, 0)
                if "scale_offset" in e:
                    self.assertEqual(e["scale_offset"] % 64, 0)


if __name__ == "__main__":
    unittest.main()
