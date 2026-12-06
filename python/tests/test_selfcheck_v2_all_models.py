# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for unified ``selfcheck v2`` across all 4 model families
(Qwen3.8, Gemma 4, Qwen4, Inkling-2):

1. Unified ``format: 2`` schema read/write and 100% backward compatibility reading
   legacy v1 (Qwen3.8/Gemma4), legacy Inkling-2 v1 (``tokens`` list), and legacy
   Qwen4 v1 (``"yasakani-qwen4-selfcheck-v1"``).
2. Unified exit codes across all 4 families:
   - 0 = Exact PASS
   - 3 = Teacher-forced NLL ``close_check`` PASS (non-reference GPU tie-break diff)
   - 1 = FAIL (NLL drift, NaN/Inf, prompt mismatch, or M=1 vs M=8 mismatch)
   - 2 = Invalid args / missing or unknown-format reference
3. Qwen4 native 33-export C ABI (``yskn_q4_verify_nll`` & ``yskn_q4_verify_batch_logits``)
   AND legacy 31-export DLL Python fallback (``close_check`` fallback + M=1 vs M=8 SKIP).
4. Inkling-2 unlocked ``selfcheck --write``, ``step_many`` teacher-forced NLL ``close_check``,
   and M=1 vs M=8 ``step`` vs ``step_many`` consistency check (zero C ABI change).
"""
from __future__ import annotations

import contextlib
import ctypes as C
import io
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from yasakani import cli, cli_common, inkling2_cli, qwen4_cli
from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_native as qnat
from yasakani import selfcheck as sc


# ---- Deterministic toy logit model shared by Qwen4 & Inkling-2 mock engines ----------------------------------------
_MOCK_VOCAB = 64


def _toy_logits(pos: int, prev_tok: int, *, vocab: int = _MOCK_VOCAB, tie_flip: bool = False,
                nll_shift: float = 0.0, inject_nan: bool = False, m8_delta: float = 0.0) -> np.ndarray:
    """Deterministic FP32 logits with a clear top-1 winner (or near-tie when ``tie_flip``)."""
    z = np.full(vocab, -4.0, dtype=np.float32)
    base_winner = (pos * 7 + prev_tok * 3 + 5) % (vocab - 4) + 2
    runner_up = (base_winner + 1) % (vocab - 4) + 2
    if tie_flip and pos % 2 == 1:
        # Near-tie (margin ~0.004): another GPU flips top-1 with negligible NLL diff
        z[base_winner] = 5.000
        z[runner_up] = 5.004
    else:
        z[base_winner] = 8.0 - float(nll_shift)
        z[runner_up] = 4.0 + float(nll_shift)
    if m8_delta:
        z[base_winner] = float(z[base_winner]) + float(m8_delta)
    if inject_nan:
        z[0] = np.float32("nan")
    return z


class _StrictAttrMockBase:
    def __getattr__(self, name: str):
        raise AttributeError(f"symbol {name!r} not found")


class _MockQwen4VerifyDll(_StrictAttrMockBase):
    """ctypes CFUNCTYPE mock DLL supporting both 33-export native verify ABIs and legacy 31-export fallback."""

    def __init__(
        self,
        *,
        vocab: int = _MOCK_VOCAB,
        export_verify_nll: bool = True,
        export_verify_batch_logits: bool = True,
        tie_flip_gen: bool = False,
        tie_flip_nll: bool = False,
        nll_shift: float = 0.0,
        inject_nan: bool = False,
        m8_logit_delta: float = 0.0,
        m8_flip_argmax: bool = False,
    ):
        self.vocab = int(vocab)
        self.export_verify_nll = bool(export_verify_nll)
        self.export_verify_batch_logits = bool(export_verify_batch_logits)
        self.tie_flip_gen = bool(tie_flip_gen)
        self.tie_flip_nll = bool(tie_flip_nll)
        self.nll_shift = float(nll_shift)
        self.inject_nan = bool(inject_nan)
        self.m8_logit_delta = float(m8_logit_delta)
        self.m8_flip_argmax = bool(m8_flip_argmax)
        self._handles: dict[int, dict] = {}
        self._next_h = 0x4000
        self._last_err = C.create_string_buffer(b"", 256)
        self._build_info = C.create_string_buffer(b"abi=1;arch=qwen4;mock=1;verify=1")
        self._refs: list = []
        self.verify_nll_calls = 0
        self.verify_batch_calls = 0
        self._bind()

    def _reg(self, name: str, restype, argtypes, fn):
        cb = C.CFUNCTYPE(restype, *argtypes)(fn)
        setattr(cb, "_mock_fixed_sig", True)
        self._refs.append(cb)
        setattr(self, name, cb)

    def _row(self, pos: int, tok: int, *, for_gen: bool = False, for_m8: bool = False) -> np.ndarray:
        z = _toy_logits(
            pos,
            tok,
            vocab=self.vocab,
            tie_flip=(self.tie_flip_gen if for_gen else self.tie_flip_nll),
            nll_shift=0.0 if for_gen else self.nll_shift,
            inject_nan=False if for_gen else self.inject_nan,
            m8_delta=self.m8_logit_delta if for_m8 else 0.0,
        )
        if for_m8 and self.m8_flip_argmax:
            best = int(np.argmax(z))
            z[(best + 2) % self.vocab] = float(z[best]) + 2.0
        return z

    def _bind(self):
        P, I32, I64, F32 = C.c_void_p, C.c_int32, C.c_int64, C.c_float

        def _create(p_ptr):
            p = p_ptr.contents
            h = self._next_h
            self._next_h += 16
            self._handles[h] = {
                "max_ctx": int(p.max_ctx),
                "pos": 0,
                "last_logits": np.zeros(self.vocab, dtype=np.float32),
            }
            return h

        def _free(h):
            self._handles.pop(int(h or 0), None)

        def _reset(h):
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            st["pos"] = 0
            st["last_logits"] = np.zeros(self.vocab, dtype=np.float32)
            return qnat.STATUS_OK

        def _prefill(h, ids_ptr, n_ids, out_next):
            st = self._handles[int(h)]
            for i in range(int(n_ids)):
                tok = int(ids_ptr[i])
                st["last_logits"] = self._row(st["pos"], tok, for_gen=False)
                st["pos"] += 1
            if out_next:
                fin = np.isfinite(st["last_logits"])
                out_next[0] = int(np.argmax(np.where(fin, st["last_logits"], -np.inf))) if np.any(fin) else 0
            return qnat.STATUS_OK

        def _step(h, tok_id, use_graph, out_next):
            st = self._handles[int(h)]
            st["last_logits"] = self._row(st["pos"], int(tok_id), for_gen=False)
            st["pos"] += 1
            if out_next:
                fin = np.isfinite(st["last_logits"])
                out_next[0] = int(np.argmax(np.where(fin, st["last_logits"], -np.inf))) if np.any(fin) else 0
            return qnat.STATUS_OK

        def _step_draft(h, frontier, max_d, stop_ptr, n_stops, out_toks, max_out, out_info):
            out_toks[0] = 1
            out_info.contents.n_tokens = 1
            return qnat.STATUS_OK

        def _get_logits(h, out_ptr, vocab_sz):
            st = self._handles[int(h)]
            arr = np.ctypeslib.as_array(out_ptr, shape=(int(vocab_sz),))
            arr[:] = st["last_logits"][: int(vocab_sz)]
            return qnat.STATUS_OK

        def _selfcheck(h, p_ptr, n_p, n_steps, gen_ptr, chk_ptr, max_chks, out_n):
            st = self._handles[int(h)]
            pos = 0
            logits = np.zeros(self.vocab, dtype=np.float32)
            for i in range(int(n_p)):
                logits = self._row(pos, int(p_ptr[i]), for_gen=True)
                pos += 1
            for k in range(int(n_steps)):
                tok = int(np.argmax(logits))
                gen_ptr[k] = tok
                logits = self._row(pos, tok, for_gen=True)
                pos += 1
            st["pos"] = 0
            if int(max_chks) > 0:
                chk_ptr[0].layer = 0
                chk_ptr[0].rms = 1.0
                chk_ptr[0].sum = 0.0
                out_n[0] = 1
            else:
                out_n[0] = 0
            return qnat.STATUS_OK

        def _kv_bpt(h):
            return qnat.ROTG4_TOTAL_BYTES_PER_TOK

        def _ple_mode(h):
            return qnat.PLE_Q4_PINNED

        def _vocab_size(h):
            return self.vocab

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
        self._reg("yskn_q4_vocab_size", I32, [P], _vocab_size)
        self._reg("yskn_q4_last_error", C.c_char_p, [], _last_error)
        self._reg("yskn_q4_build_info", C.c_char_p, [], _build_info)

        if self.export_verify_nll:
            def _verify_nll(h, toks_ptr, n_tokens, eval_start, nll_out, argmax_out, margin_out, nf_out):
                self.verify_nll_calls += 1
                st = self._handles[int(h)]
                toks = [int(toks_ptr[i]) for i in range(int(n_tokens))]
                ev = int(eval_start)
                n_eval = int(n_tokens) - ev - 1
                rows = []
                for p in range(int(n_tokens) - 1):
                    r = self._row(st["pos"], toks[p], for_gen=False)
                    st["pos"] += 1
                    if p >= ev:
                        rows.append(r)
                am, nl, mg, nf = sc.logits_nll_stats(np.stack(rows, axis=0), toks[ev + 1:])
                for i in range(n_eval):
                    nll_out[i] = float(nl[i])
                    argmax_out[i] = int(am[i])
                    if margin_out:
                        margin_out[i] = float(mg[i])
                if nf_out:
                    nf_out[0] = int(nf)
                return qnat.STATUS_OK

            self._reg(
                "yskn_q4_verify_nll",
                I32,
                [P, C.POINTER(I32), I32, I32, C.POINTER(F32), C.POINTER(I32), C.POINTER(F32), C.POINTER(I32)],
                _verify_nll,
            )

        if self.export_verify_batch_logits:
            def _verify_batch_logits(h, toks_ptr, n, logits_out, argmax_out, top1_out):
                self.verify_batch_calls += 1
                st = self._handles[int(h)]
                n_i = int(n)
                rows = []
                for k in range(n_i):
                    r = self._row(st["pos"], int(toks_ptr[k]), for_gen=False, for_m8=True)
                    st["pos"] += 1
                    rows.append(r)
                    fin = np.isfinite(r)
                    best_id = int(np.argmax(np.where(fin, r, -np.inf))) if np.any(fin) else 0
                    argmax_out[k] = best_id
                    if top1_out:
                        top1_out[k] = float(r[best_id])
                if logits_out:
                    buf = np.ctypeslib.as_array(logits_out, shape=(n_i, self.vocab))
                    buf[:] = np.stack(rows, axis=0)
                return qnat.STATUS_OK

            self._reg(
                "yskn_q4_verify_batch_logits",
                I32,
                [P, C.POINTER(I32), I32, C.POINTER(F32), C.POINTER(I32), C.POINTER(F32)],
                _verify_batch_logits,
            )


class _MockInk2Native:
    """Minimal Ink2Native stand-in implementing ``feed_many``, ``step``, and ``step_many``."""

    def __init__(
        self,
        *,
        vocab: int = _MOCK_VOCAB,
        abi: int = 4,
        max_step_rows: int = 8,
        tie_flip_gen: bool = False,
        tie_flip_nll: bool = False,
        nll_shift: float = 0.0,
        inject_nan: bool = False,
        m8_logit_delta: float = 0.0,
        m8_flip_argmax: bool = False,
    ):
        self.vocab = int(vocab)
        self.abi = int(abi)
        self.max_step_rows = int(max_step_rows)
        self.tie_flip_gen = bool(tie_flip_gen)
        self.tie_flip_nll = bool(tie_flip_nll)
        self.nll_shift = float(nll_shift)
        self.inject_nan = bool(inject_nan)
        self.m8_logit_delta = float(m8_logit_delta)
        self.m8_flip_argmax = bool(m8_flip_argmax)
        self.pos = 0
        self.step_many_calls = 0

    def reset(self):
        self.pos = 0

    def feed_many(self, ids):
        self.pos += len(ids)

    def _row(self, pos: int, tok: int, *, for_gen: bool = False, for_m8: bool = False) -> np.ndarray:
        z = _toy_logits(
            pos,
            tok,
            vocab=self.vocab,
            tie_flip=(self.tie_flip_gen if for_gen else self.tie_flip_nll),
            nll_shift=0.0 if for_gen else self.nll_shift,
            inject_nan=False if for_gen else self.inject_nan,
            m8_delta=self.m8_logit_delta if for_m8 else 0.0,
        )
        if for_m8 and self.m8_flip_argmax:
            best = int(np.argmax(z))
            z[(best + 2) % self.vocab] = float(z[best]) + 2.0
        return z

    def step(self, tok: int) -> np.ndarray:
        r = self._row(self.pos, int(tok), for_gen=False)
        self.pos += 1
        return r

    def step_many(self, ids, logits: bool = True):
        self.step_many_calls += 1
        rows = []
        top = np.empty(len(ids), dtype=np.int32)
        val = np.empty(len(ids), dtype=np.float32)
        for i, tok in enumerate(ids):
            r = self._row(self.pos, int(tok), for_gen=False, for_m8=True)
            self.pos += 1
            rows.append(r)
            fin = np.isfinite(r)
            best = int(np.argmax(np.where(fin, r, -np.inf))) if np.any(fin) else 0
            top[i] = best
            val[i] = float(r[best])
        out = np.stack(rows, axis=0) if logits else None
        return out, top, val


class _MockInk2Engine:
    """Minimal Ink2Engine stand-in compatible with ``ink.generate``, ``sc.ink2_*``, and ``inkling2_cli``."""

    def __init__(self, native: _MockInk2Native, *, max_ctx: int = 4096):
        self.native = native
        self.max_ctx = int(max_ctx)
        self.fed: list[int] = []
        self.drafting = False
        self.copying = False
        self.device_greedy = False
        self.closed = False

    def reset(self):
        self.native.reset()
        self.fed = []

    def can_draft(self):
        return False

    def can_spec(self):
        return False

    def read_prompt(self, ids):
        self.reset()
        if len(ids) > 1:
            self.native.feed_many(ids[:-1])
        logits = self.native._row(self.native.pos, int(ids[-1]), for_gen=True)
        self.native.pos += 1
        self.fed = [int(x) for x in ids]
        return logits, 0

    def step(self, tok: int):
        logits = self.native._row(self.native.pos, int(tok), for_gen=True)
        self.native.pos += 1
        self.fed.append(int(tok))
        return logits

    def close(self):
        self.closed = True


class _MockSimpleFormatter:
    """Tiny deterministic formatter shared by Qwen4 & Inkling-2 unit tests."""

    def render(self, messages, **kw):
        return "|".join(f"{m['role']}:{m['content']}" for m in messages) + f"|{sorted(kw.items())}"

    def encode(self, text: str) -> list[int]:
        return [((ord(ch) % 20) + 1) for ch in text[:12]]

    def decode(self, ids) -> str:
        return " ".join(str(int(x)) for x in ids)

    def prompt(self, messages, **kw):
        return self.encode(self.render(messages, **kw)), False


class SelfcheckV2SchemaAndCompatTests(unittest.TestCase):
    def test_load_reference_reads_v1_qwen4_v1_ink2_v1_and_v2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ids = [10, 11, 12, 13]
            p_ids = [1, 2, 3]
            n = len(p_ids) + len(ids) - 1
            forced16 = dict(rows=16, argmax=[2, 3, 10, 11, 12, 13], nll=[0.1] * n, margin=[3.0] * n)

            # 1. Legacy Qwen3.8 format 1
            p_v1 = root / "v1_q38.json"
            p_v1.write_text(json.dumps({
                "format": 1,
                "model_id": "qwen3.8-27b",
                "yasakani": "0.1.4",
                "gpu": "NVIDIA GeForce RTX 5090",
                "cases": [{
                    "name": "short-answer",
                    "prompt_tokens": len(p_ids),
                    "prompt_sha256": sc.ids_sha(p_ids),
                    "tokens": len(ids),
                    "sha256": sc.ids_sha(ids),
                    "head": ids,
                    "ids": ids,
                    "forced": forced16,
                }],
            }), encoding="utf-8")
            ref_v1 = sc.load_reference(p_v1)
            self.assertEqual(ref_v1.format, 1)
            self.assertEqual(ref_v1.architecture, "qwen35")
            self.assertEqual(ref_v1.cases[0].ids, ids)
            self.assertIsNotNone(sc.forced_data_of(ref_v1.cases[0], expected_rows=16))

            # 2. Legacy Qwen4 format "yasakani-qwen4-selfcheck-v1"
            p_q4v1 = root / "v1_q4.json"
            p_q4v1.write_text(json.dumps({
                "format": sc.QWEN4_FORMAT_V1,
                "yasakani": "0.6.5",
                "model": "qwen4-35b-a3b",
                "architecture": "qwen4_moe",
                "cases": [{
                    "name": "short-answer",
                    "prompt_tokens": len(p_ids),
                    "prompt_sha256": sc.ids_sha(p_ids),
                    "tokens": len(ids),
                    "sha256": sc.ids_sha(ids),
                    "head": ids,
                    "checksums": [{"layer": 0, "rms": 1.0}],
                }],
            }), encoding="utf-8")
            ref_q4v1 = sc.load_reference(p_q4v1)
            self.assertEqual(ref_q4v1.format, sc.QWEN4_FORMAT_V1)
            self.assertEqual(ref_q4v1.architecture, "qwen4_moe")
            self.assertEqual(ref_q4v1.cases[0].token_count, len(ids))
            self.assertEqual(ref_q4v1.cases[0].sha256, sc.ids_sha(ids))
            self.assertIsNone(sc.forced_data_of(ref_q4v1.cases[0]))

            # 3. Legacy Inkling-2 format 1 (tokens is a LIST of ints!)
            p_ink1 = root / "v1_ink2.json"
            p_ink1.write_text(json.dumps({
                "format": 1,
                "architecture": "inkling2",
                "model_id": "inkling-2-mini",
                "cases": [{
                    "name": "english",
                    "messages": [{"role": "user", "content": "hi"}],
                    "template_kwargs": {"reasoning_effort": "none"},
                    "prompt_ids": p_ids,
                    "tokens": ids,
                }],
            }), encoding="utf-8")
            ref_ink1 = sc.load_reference(p_ink1)
            self.assertEqual(ref_ink1.format, 1)
            self.assertEqual(ref_ink1.architecture, "inkling2")
            self.assertEqual(ref_ink1.cases[0].ids, ids)
            self.assertEqual(ref_ink1.cases[0].token_count, len(ids))
            self.assertEqual(ref_ink1.cases[0].prompt_ids, p_ids)
            self.assertEqual(ref_ink1.cases[0].sha256, sc.ids_sha(ids))

            # 4. Unified format 2 with teacher_forcing and consistency
            p_v2 = root / "v2.json"
            p_v2.write_text(json.dumps({
                "format": 2,
                "architecture": "gemma4",
                "model_key": "g4",
                "engine_version": "0.6.7",
                "reference_gpu": "NVIDIA GeForce RTX 5090",
                "thresholds": {"top1_min": 0.99, "output_mean_nll_max": 0.02},
                "cases": [{
                    "name": "short-answer",
                    "prompt_ids": p_ids,
                    "tokens": ids,
                    "token_sha256": sc.ids_sha(ids),
                    "teacher_forcing": {
                        "rows": 8,
                        "eval_start": len(p_ids) - 1,
                        "argmax": ids,
                        "nll": [0.05] * len(ids),
                        "ref_top1_margins": [3.5] * len(ids),
                    },
                }],
                "consistency": {"kind": "m1_vs_m8", "prompt_ids": p_ids, "probe_tokens": ids},
            }), encoding="utf-8")
            ref_v2 = sc.load_reference(p_v2)
            self.assertEqual(ref_v2.format, 2)
            self.assertEqual(ref_v2.architecture, "gemma4")
            self.assertEqual(ref_v2.gpu, "NVIDIA GeForce RTX 5090")
            self.assertAlmostEqual(ref_v2.thresholds["top1_min"], 0.99)
            self.assertEqual(sc.thresholds_to_tolerance(ref_v2.thresholds)["output_mean_nll"], 0.02)
            self.assertIsNotNone(sc.forced_data_of(ref_v2.cases[0]))
            self.assertEqual(ref_v2.consistency["kind"], "m1_vs_m8")

            # 5. Unknown format rejected cleanly
            p_bad = root / "bad.json"
            p_bad.write_text(json.dumps({"format": 99, "cases": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                sc.load_reference(p_bad)

    def test_qwen35_and_gemma4_cli_selfcheck_one_reads_v1_and_writes_v2(self):
        class _FakeForced:
            def __init__(self, seq):
                n = len(seq) - 1
                self.argmax = np.asarray(seq[1:], dtype=np.int32)
                self.nll = np.full(n, 0.05, dtype=np.float32)
                self.margin = np.full(n, 3.0, dtype=np.float32)

        class _FakeEng:
            supports_forced = True
            wide_result = None

            def __init__(self, diff_out: bool = False):
                self.diff_out = diff_out

            def set_sampling(self, _s):
                pass

            def reset(self):
                pass

            def generate(self, prompt, max_new):
                ids = [10, 11, 12, 13] if not self.diff_out else [10, 99, 12, 13]
                return types.SimpleNamespace(ids=ids, passes=1, stats={})

            def teacher_forced(self, seq, rows=16, margins=False):
                return _FakeForced(seq)

            def wide_state(self):
                return None

        fmt = _MockSimpleFormatter()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pack_g4 = types.SimpleNamespace(root=root, model_id="gemma4-test", is_gemma4=True, is_hf_inkling2=False)
            ref_file = root / "selfcheck.json"

            # Write v2 reference for Gemma 4
            args_w = types.SimpleNamespace(write=str(ref_file), reference=None, gpu_detected=None)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_w = cli._selfcheck_one(args_w, pack_g4, _FakeEng(), fmt)
            self.assertEqual(rc_w, sc.RC_EXACT_PASS)
            written = json.loads(ref_file.read_text(encoding="utf-8"))
            self.assertEqual(written["format"], 2)
            self.assertEqual(written["architecture"], "gemma4")
            self.assertIn("thresholds", written)

            # Exact compare against v2 reference -> exit 0
            args_r = types.SimpleNamespace(write=None, reference=str(ref_file), gpu_detected=None)
            with contextlib.redirect_stdout(io.StringIO()):
                rc_exact = cli._selfcheck_one(args_r, pack_g4, _FakeEng(diff_out=False), fmt)
            self.assertEqual(rc_exact, sc.RC_EXACT_PASS)

            # Untested GPU with tie-break output diff but matching teacher-forced NLL -> exit 3
            det_other = types.SimpleNamespace(untested=True, tested=False, gpu=None)
            args_close = types.SimpleNamespace(write=None, reference=str(ref_file), gpu_detected=det_other)
            with contextlib.redirect_stdout(io.StringIO()):
                rc_close = cli._selfcheck_one(args_close, pack_g4, _FakeEng(diff_out=True), fmt)
            self.assertEqual(rc_close, sc.RC_CLOSE_PASS)

            # Downgrade file to format 1 -> still passes!
            written["format"] = 1
            ref_file.write_text(json.dumps(written), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                rc_v1 = cli._selfcheck_one(args_r, pack_g4, _FakeEng(diff_out=False), fmt)
            self.assertEqual(rc_v1, sc.RC_EXACT_PASS)


class M1M8ThresholdTests(unittest.TestCase):
    def test_family_limit_on_write_and_read(self):
        before = dict(sc.DEFAULT_THRESHOLDS)
        self.assertEqual(sc.thresholds_for("qwen4_moe")["m1_m8_max_abs_logit_diff"], sc.QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF)
        self.assertEqual(sc.thresholds_for("inkling2")["m1_m8_max_abs_logit_diff"], sc.QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF)
        self.assertEqual(sc.thresholds_for("qwen35")["m1_m8_max_abs_logit_diff"], sc.M1_M8_MAX_ABS_LOGIT_DIFF)
        self.assertEqual(sc.DEFAULT_THRESHOLDS, before)

        def norm(arch, version, thr):
            raw = {"format": 2, "architecture": arch, "yasakani": version, "cases": []}
            if thr is not None:
                raw["thresholds"] = thr
            return sc.normalize_reference(raw).thresholds.get("m1_m8_max_abs_logit_diff")

        g = sc.M1_M8_MAX_ABS_LOGIT_DIFF
        self.assertIsNone(norm("qwen4_moe", "0.7.0", {"m1_m8_max_abs_logit_diff": g}))     # copied by the 0.7.0 writer
        self.assertIsNone(norm("inkling2", "0.7.0", {"m1_m8_max_abs_logit_diff": g}))
        self.assertIsNone(norm("qwen4_moe", "0.6.7", None))                                 # no key at all
        self.assertEqual(norm("qwen4_moe", "0.7.1", {"m1_m8_max_abs_logit_diff": g}), g)    # chosen
        self.assertEqual(norm("qwen4_moe", "0.7.0", {"m1_m8_max_abs_logit_diff": 1.0}), 1.0)
        self.assertEqual(norm("qwen35", "0.7.0", {"m1_m8_max_abs_logit_diff": g}), g)       # other families unchanged
        self.assertEqual(norm("gemma4", "0.6.7", None), g)
        r = sc.BatchConsistency(probe_tokens=8, top1_matches=8, max_abs_logit_diff=2.7,
                                default_max_abs_logit_diff=sc.QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF)
        self.assertEqual(r.failures({}), [])                                                # report without a file


class Qwen4SelfcheckV2Tests(unittest.TestCase):
    def _run_q4_selfcheck(self, dll: _MockQwen4VerifyDll, root: Path, argv: list[str], *, untested_gpu: bool = False):
        lib = qnat.Qwen4NativeLib(cdll=dll)
        eng = qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=1024, lib=lib)
        fmt = _MockSimpleFormatter()
        plan_obj = qplan.plan_qwen4(vram_total_mib=24576, vram_free_mib=23000, ram_total_mib=65536, ram_avail_mib=48000, drafter="off")
        args = cli.build_parser().parse_args(["selfcheck", "--model-dir", str(root), *argv])
        args.qwen4_model_dir = root
        if untested_gpu:
            args.gpu_detected = types.SimpleNamespace(untested=True, tested=False, gpu=types.SimpleNamespace(name="Tesla V100"))
        else:
            args.gpu_detected = types.SimpleNamespace(untested=False, tested=True, gpu=types.SimpleNamespace(name="NVIDIA GeForce RTX 5090"))
        fake_open = lambda _a, *, warm=False: ({"root": root, "model_id": "qwen4-test"}, eng, fmt, None, plan_obj)
        out = io.StringIO()
        with mock.patch("yasakani.cli._qwen4_open_stack", side_effect=fake_open), contextlib.redirect_stdout(out):
            rc = qwen4_cli.cmd_selfcheck(args)
        return rc, out.getvalue()

    def test_qwen4_native_v2_exit_codes_0_3_1_2_and_m1_m8_consistency(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref_file = root / "q4_v2_ref.json"

            # 1. --write produces format: 2 with forced, teacher_forcing, and consistency
            dll_ref = _MockQwen4VerifyDll(export_verify_nll=True, export_verify_batch_logits=True)
            rc_w, out_w = self._run_q4_selfcheck(dll_ref, root, ["--write", str(ref_file)])
            self.assertEqual(rc_w, sc.RC_EXACT_PASS, out_w)
            self.assertGreaterEqual(dll_ref.verify_nll_calls, len(qwen4_cli.SELFCHECK_CASES))
            rec = json.loads(ref_file.read_text(encoding="utf-8"))
            self.assertEqual(rec["format"], 2)
            self.assertEqual(rec["architecture"], "qwen4_moe")
            self.assertEqual(rec["consistency"]["kind"], "m1_vs_m8")
            self.assertEqual(len(rec["cases"]), len(qwen4_cli.SELFCHECK_CASES))
            for c in rec["cases"]:
                self.assertIn("forced", c)
                self.assertIn("teacher_forcing", c)
                self.assertEqual(len(c["ids"]), c["tokens"])

            # 2. Exact match + M=1 vs M=8 match -> exit 0
            dll_ok = _MockQwen4VerifyDll(export_verify_nll=True, export_verify_batch_logits=True)
            rc_0, out_0 = self._run_q4_selfcheck(dll_ok, root, ["--reference", str(ref_file)])
            self.assertEqual(rc_0, sc.RC_EXACT_PASS, out_0)
            self.assertEqual(out_0.count("PASS"), len(qwen4_cli.SELFCHECK_CASES))
            self.assertEqual(dll_ok.verify_batch_calls, 1)

            # 3. Tie-break output diff (V100/AMD style) with small NLL diff -> close_check PASS (exit 3)!
            dll_close = _MockQwen4VerifyDll(
                export_verify_nll=True,
                export_verify_batch_logits=True,
                tie_flip_gen=True,
                tie_flip_nll=False,
                nll_shift=0.001,
            )
            rc_3, out_3 = self._run_q4_selfcheck(dll_close, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_3, sc.RC_CLOSE_PASS, out_3)
            self.assertIn("exit code 3", out_3.lower())
            self.assertEqual(dll_close.verify_nll_calls, len(qwen4_cli.SELFCHECK_CASES))
            self.assertEqual(dll_close.verify_batch_calls, 1)

            # 4. Large NLL drift -> close_check FAIL (exit 1)
            dll_drift = _MockQwen4VerifyDll(
                export_verify_nll=True,
                export_verify_batch_logits=True,
                tie_flip_gen=True,
                nll_shift=1.5,
            )
            rc_drift, out_drift = self._run_q4_selfcheck(dll_drift, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_drift, sc.RC_FAIL, out_drift)
            self.assertIn("FAILED", out_drift)

            # 5. NaN logits in verify_nll -> FAIL (exit 1)
            dll_nan = _MockQwen4VerifyDll(
                export_verify_nll=True,
                export_verify_batch_logits=True,
                tie_flip_gen=True,
                inject_nan=True,
            )
            rc_nan, out_nan = self._run_q4_selfcheck(dll_nan, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_nan, sc.RC_FAIL, out_nan)
            self.assertIn("NaN", out_nan)

            # 6. M=1 vs M=8 logit divergence above the Qwen4 limit (3.0) -> FAIL (exit 1); the reference written in step 1
            #    carries that limit, not the generic 0.05
            self.assertEqual(rec["thresholds"]["m1_m8_max_abs_logit_diff"], sc.QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF)
            dll_m8_bad = _MockQwen4VerifyDll(
                export_verify_nll=True,
                export_verify_batch_logits=True,
                m8_logit_delta=3.5,
            )
            rc_m8, out_m8 = self._run_q4_selfcheck(dll_m8_bad, root, ["--reference", str(ref_file)])
            self.assertEqual(rc_m8, sc.RC_FAIL, out_m8)
            self.assertIn("M=1 vs M=8", out_m8)

            # 6b. A spread inside the Qwen4 limit (BF16/INT8 M=8 vs FP32 M=1; ~1.6-2.7 on real GPUs) -> exit 0
            dll_m8_spread = _MockQwen4VerifyDll(
                export_verify_nll=True,
                export_verify_batch_logits=True,
                m8_logit_delta=2.0,
            )
            rc_sp, out_sp = self._run_q4_selfcheck(dll_m8_spread, root, ["--reference", str(ref_file)])
            self.assertEqual(rc_sp, sc.RC_EXACT_PASS, out_sp)

            # 6c. A reference written by 0.7.0 (generic 0.05 copied into a Qwen4 file) reads as "no limit given": the
            #     Qwen4 limit applies; an explicit limit other than the generic one is still honoured
            legacy = json.loads(ref_file.read_text(encoding="utf-8"))
            legacy["yasakani"] = "0.7.0"
            legacy["engine_version"] = "0.7.0"
            legacy["thresholds"]["m1_m8_max_abs_logit_diff"] = sc.M1_M8_MAX_ABS_LOGIT_DIFF
            ref_legacy = root / "q4_v2_ref_070.json"
            ref_legacy.write_text(json.dumps(legacy), encoding="utf-8")
            rc_lg, out_lg = self._run_q4_selfcheck(dll_m8_spread, root, ["--reference", str(ref_legacy)])
            self.assertEqual(rc_lg, sc.RC_EXACT_PASS, out_lg)
            #     ... but only for files written by 0.7.0: a 0.05 written by another version is a limit someone chose
            chosen = dict(legacy, yasakani="0.7.1", engine_version="0.7.1")
            ref_chosen = root / "q4_v2_ref_chosen.json"
            ref_chosen.write_text(json.dumps(chosen), encoding="utf-8")
            rc_ch, out_ch = self._run_q4_selfcheck(dll_m8_spread, root, ["--reference", str(ref_chosen)])
            self.assertEqual(rc_ch, sc.RC_FAIL, out_ch)
            self.assertIn("exceeds 0.0500", out_ch)
            # 6d. A file without the key (Qwen4 v1 files shipped with older model folders) -> the Qwen4 limit applies
            nokey = dict(legacy, thresholds={k: v for k, v in legacy["thresholds"].items() if k != "m1_m8_max_abs_logit_diff"})
            ref_nokey = root / "q4_v2_ref_nokey.json"
            ref_nokey.write_text(json.dumps(nokey), encoding="utf-8")
            rc_nk, out_nk = self._run_q4_selfcheck(dll_m8_spread, root, ["--reference", str(ref_nokey)])
            self.assertEqual(rc_nk, sc.RC_EXACT_PASS, out_nk)
            strict = dict(legacy, thresholds=dict(legacy["thresholds"], m1_m8_max_abs_logit_diff=1.0))
            ref_strict = root / "q4_v2_ref_strict.json"
            ref_strict.write_text(json.dumps(strict), encoding="utf-8")
            rc_st, out_st = self._run_q4_selfcheck(dll_m8_spread, root, ["--reference", str(ref_strict)])
            self.assertEqual(rc_st, sc.RC_FAIL, out_st)
            self.assertIn("exceeds 1.0000", out_st)

            # 7. M=1 vs M=8 argmax mismatch -> FAIL (exit 1)
            dll_m8_flip = _MockQwen4VerifyDll(
                export_verify_nll=True,
                export_verify_batch_logits=True,
                m8_flip_argmax=True,
            )
            rc_flip, out_flip = self._run_q4_selfcheck(dll_m8_flip, root, ["--reference", str(ref_file)])
            self.assertEqual(rc_flip, sc.RC_FAIL, out_flip)
            self.assertIn("top-1 argmax", out_flip)

            # 8. Missing reference -> exit 2
            rc_2, _ = self._run_q4_selfcheck(dll_ok, root, ["--reference", str(root / "missing.json")])
            self.assertEqual(rc_2, sc.RC_INVALID)

    def test_qwen4_legacy_31_export_dll_fallback_close_check_and_m8_skip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref_file = root / "q4_legacy_ref.json"

            # Write reference using legacy 31-export DLL (Python prefill_logits + step_logits fallback!)
            dll_old_ref = _MockQwen4VerifyDll(export_verify_nll=False, export_verify_batch_logits=False)
            rc_w, out_w = self._run_q4_selfcheck(dll_old_ref, root, ["--write", str(ref_file)])
            self.assertEqual(rc_w, sc.RC_EXACT_PASS, out_w)
            rec = json.loads(ref_file.read_text(encoding="utf-8"))
            self.assertEqual(rec["format"], 2)
            self.assertIn("forced", rec["cases"][0])

            # Compare with tie-break diff on legacy DLL -> close_check passes via Python fallback (exit 3), M=1 vs M=8 SKIP!
            dll_old_close = _MockQwen4VerifyDll(
                export_verify_nll=False,
                export_verify_batch_logits=False,
                tie_flip_gen=True,
                nll_shift=0.001,
            )
            rc_3, out_3 = self._run_q4_selfcheck(dll_old_close, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_3, sc.RC_CLOSE_PASS, out_3)
            self.assertIn("SKIP (legacy DLL", out_3)

            # Compare with large NLL drift on legacy DLL -> FAIL (exit 1)
            dll_old_fail = _MockQwen4VerifyDll(
                export_verify_nll=False,
                export_verify_batch_logits=False,
                tie_flip_gen=True,
                nll_shift=1.2,
            )
            rc_1, _ = self._run_q4_selfcheck(dll_old_fail, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_1, sc.RC_FAIL)


class Inkling2SelfcheckV2Tests(unittest.TestCase):
    def _run_ink2_selfcheck(self, native: _MockInk2Native, root: Path, argv: list[str], *, untested_gpu: bool = False):
        eng = _MockInk2Engine(native)
        fmt = _MockSimpleFormatter()
        pack = types.SimpleNamespace(root=root, model_id="inkling-2-mini-test")
        args = cli.build_parser().parse_args(["selfcheck", "--model-dir", str(root), *argv])
        args.model_dir_path = root
        fake_det = types.SimpleNamespace(
            untested=untested_gpu,
            tested=not untested_gpu,
            gpu=types.SimpleNamespace(name="Tesla V100" if untested_gpu else "NVIDIA GeForce RTX 5090"),
        )
        out = io.StringIO()
        with (
            mock.patch.object(inkling2_cli.ink.Ink2Pack, "load", return_value=pack),
            mock.patch.object(inkling2_cli, "open_stack", return_value=(pack, eng, fmt, None)),
            mock.patch("yasakani.gpu.detect", return_value=fake_det),
            mock.patch.object(inkling2_cli, "_say", lambda *a: None),
            contextlib.redirect_stdout(out),
        ):
            rc = inkling2_cli.cmd_selfcheck(args)
        return rc, out.getvalue(), eng

    def test_inkling2_write_unlocked_and_exit_codes_0_3_1_2(self):
        # 1. Option validation unlocks --write on inkling2!
        args_opt = cli.build_parser().parse_args(["selfcheck", "--write", "out.json"])
        cli_common.validate_family_options("inkling2", "selfcheck", args_opt)
        inkling2_cli.refuse_unsupported(args_opt)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ref_file = root / "ink2_v2_ref.json"

            # 2. --write generates format: 2 reference with step_many forced predictions & consistency
            nat_ref = _MockInk2Native()
            rc_w, out_w, eng_w = self._run_ink2_selfcheck(nat_ref, root, ["--write", str(ref_file)])
            self.assertEqual(rc_w, sc.RC_EXACT_PASS, out_w)
            self.assertTrue(eng_w.closed)
            self.assertGreater(nat_ref.step_many_calls, 0)
            rec = json.loads(ref_file.read_text(encoding="utf-8"))
            self.assertEqual(rec["format"], 2)
            self.assertEqual(rec["architecture"], "inkling2")
            self.assertEqual(len(rec["cases"]), len(inkling2_cli.INK2_SELFCHECK_CASES))
            self.assertEqual(rec["consistency"]["kind"], "m1_vs_m8")
            for c in rec["cases"]:
                self.assertIsInstance(c["tokens"], list)
                self.assertEqual(len(c["tokens"]), inkling2_cli.INK2_SELFCHECK_TOKENS)
                self.assertIn("forced", c)
                self.assertIn("teacher_forcing", c)

            # 3. Exact match + M=1 vs M=8 match -> exit 0
            nat_ok = _MockInk2Native()
            rc_0, out_0, _ = self._run_ink2_selfcheck(nat_ok, root, ["--reference", str(ref_file)])
            self.assertEqual(rc_0, sc.RC_EXACT_PASS, out_0)
            self.assertEqual(out_0.count("PASS"), len(inkling2_cli.INK2_SELFCHECK_CASES))
            self.assertGreater(nat_ok.step_many_calls, 0)

            # 4. Tie-break diff with close teacher-forced NLL -> exit 3 (close_check PASS)
            nat_close = _MockInk2Native(tie_flip_gen=True, nll_shift=0.001)
            rc_3, out_3, _ = self._run_ink2_selfcheck(nat_close, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_3, sc.RC_CLOSE_PASS, out_3)
            self.assertIn("exit code 3", out_3.lower())
            self.assertGreater(nat_close.step_many_calls, 0)

            # 5. Large NLL drift -> exit 1 (FAIL)
            nat_drift = _MockInk2Native(tie_flip_gen=True, nll_shift=1.5)
            rc_drift, out_drift, _ = self._run_ink2_selfcheck(nat_drift, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_drift, sc.RC_FAIL, out_drift)
            self.assertIn("FAILED", out_drift)

            # 6. NaN logits -> exit 1 (FAIL)
            nat_nan = _MockInk2Native(tie_flip_gen=True, inject_nan=True)
            rc_nan, out_nan, _ = self._run_ink2_selfcheck(nat_nan, root, ["--reference", str(ref_file)], untested_gpu=True)
            self.assertEqual(rc_nan, sc.RC_FAIL, out_nan)
            self.assertIn("NaN", out_nan)

            # 7. M=1 vs M=8 logit mismatch above the Inkling-2 limit (3.0) -> exit 1 (FAIL); a spread inside it passes
            self.assertEqual(rec["thresholds"]["m1_m8_max_abs_logit_diff"], sc.QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF)
            nat_m8_spread = _MockInk2Native(m8_logit_delta=2.0)
            rc_sp, out_sp, _ = self._run_ink2_selfcheck(nat_m8_spread, root, ["--reference", str(ref_file)])
            self.assertEqual(rc_sp, sc.RC_EXACT_PASS, out_sp)
            nat_m8_bad = _MockInk2Native(m8_logit_delta=3.5)
            rc_m8, out_m8, _ = self._run_ink2_selfcheck(nat_m8_bad, root, ["--reference", str(ref_file)])
            self.assertEqual(rc_m8, sc.RC_FAIL, out_m8)
            self.assertIn("M=1 vs M=8", out_m8)

            # 8. Missing reference -> exit 2
            rc_2, _, _ = self._run_ink2_selfcheck(nat_ok, root, ["--reference", str(root / "missing.json")])
            self.assertEqual(rc_2, sc.RC_INVALID)

            # 9. Legacy Inkling-2 v1 reference (format: 1, no forced) -> exact match still passes (exit 0)
            v1_ref = root / "ink2_v1_ref.json"
            v1_cases = [
                {
                    "name": c["name"],
                    "messages": c["messages"],
                    "template_kwargs": c["template_kwargs"],
                    "prompt_ids": c["prompt_ids"],
                    "tokens": c["tokens"],
                }
                for c in rec["cases"]
            ]
            v1_ref.write_text(json.dumps({"format": 1, "architecture": "inkling2", "cases": v1_cases}), encoding="utf-8")
            rc_v1, out_v1, _ = self._run_ink2_selfcheck(_MockInk2Native(), root, ["--reference", str(v1_ref)])
            self.assertEqual(rc_v1, sc.RC_EXACT_PASS, out_v1)

            # Legacy v1 reference with differing output (no forced data) -> FAIL (exit 1)
            rc_v1_fail, _, _ = self._run_ink2_selfcheck(_MockInk2Native(tie_flip_gen=True), root, ["--reference", str(v1_ref)])
            self.assertEqual(rc_v1_fail, sc.RC_FAIL)


if __name__ == "__main__":
    unittest.main()
