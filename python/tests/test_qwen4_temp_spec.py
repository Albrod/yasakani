# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for Qwen4 lossless temperature>0 speculative sampling,
prefill cancel recovery, and YSKN_Q4_LOOP_ADAPTER env scope isolation.

Runs 100% on CPU (zero CUDA/HIP initialization, zero external model files):
  1. `supports_spec_sampling` detection from `yskn_q4_build_info()` (`spec_sample=1`)
     and `Qwen4Runner.run()` `use_spec` switching + seeded repeatability.
  2. Exact Leviathan et al. (2023) Theorem 1 deterministic-draft rejection sampling
     statistical distribution parity (Pearson chi-square & TVD) across arbitrary
     `(temperature, top_p, top_k, min_p)` combinations, edge drafts (`p(d)=0`, `p(d)=1`),
     and multi-slot speculative chains.
  3. `qwen4_loop_env_scope` and `open_qwen4_engine` stashing, clearing, and restoring
     the higher-priority `YSKN_Q4_LOOP_ADAPTER` env var on both override and off paths.
  4. Prefill cancellation recovery keeping native and Python engine mirrors synchronized.
"""
from __future__ import annotations

import ctypes as C
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import qwen4_native as qnat
from yasakani import qwen4_runner as qrun
from yasakani import qwen4_tokenizer as qtok


# ---- Exact reference target distribution & deterministic-draft speculative sampler ----------------------------------
def exact_target_probs(
    logits: np.ndarray,
    *,
    temperature: float,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Compute exact normalized target probability vector matching `qwen4_runner.sample_logits`
    and `engine_qwen4.hpp::q4_build_target_distribution`."""
    scores = np.asarray(logits, dtype=np.float64).copy()
    v = scores.shape[0]
    finite = np.isfinite(scores)
    if not np.any(finite):
        scores.fill(0.0)
    elif not np.all(finite):
        floor = float(np.min(scores[finite])) - 1e6
        scores = np.where(finite, scores, floor)

    if temperature <= 0.0 or not math.isfinite(temperature):
        out = np.zeros(v, dtype=np.float64)
        out[int(np.argmax(scores))] = 1.0
        return out

    cand = np.arange(v, dtype=np.int32)
    k = int(top_k or 0)
    if 0 < k < v:
        order_all = np.lexsort((cand, -scores))
        keep_idx = order_all[:k]
        cand = cand[keep_idx]
        scores = scores[keep_idx]

    scaled = (scores - float(np.max(scores))) / float(temperature)
    probs = np.exp(scaled)
    psum = float(probs.sum())
    if not math.isfinite(psum) or psum <= 0.0:
        out = np.zeros(v, dtype=np.float64)
        out[int(cand[int(np.argmax(scores))])] = 1.0
        return out
    probs /= psum

    mp = float(min_p or 0.0)
    if 0.0 < mp <= 1.0:
        keep = probs >= (mp * float(np.max(probs)))
        if np.any(keep):
            cand = cand[keep]
            probs = probs[keep]
            probs /= float(probs.sum())

    tp = float(top_p) if top_p is not None else 1.0
    if 0.0 < tp < 1.0 and cand.size > 1:
        order = np.lexsort((cand, -probs))
        cand = cand[order]
        probs = probs[order]
        csum = np.cumsum(probs)
        cutoff = max(1, min(int(np.searchsorted(csum, tp, side="left")) + 1, cand.size))
        cand = cand[:cutoff]
        probs = probs[:cutoff]
        probs /= float(probs.sum())

    full = np.zeros(v, dtype=np.float64)
    full[cand] = probs
    return full


def speculative_verify_slot_ref(
    probs: np.ndarray,
    draft_tok: int,
    rng: np.random.Generator,
) -> tuple[int, bool]:
    """Leviathan et al. (2023) Theorem 1 exact rejection sampler for deterministic draft `draft_tok`."""
    v = probs.shape[0]
    p_d = float(probs[draft_tok]) if 0 <= draft_tok < v else 0.0
    rem = probs.copy()
    if 0 <= draft_tok < v:
        rem[draft_tok] = 0.0
    rem_sum = float(rem.sum())
    if rem_sum <= 0.0 and p_d > 0.0:
        return int(draft_tok), True
    u = float(rng.random())
    if u < p_d:
        return int(draft_tok), True
    rem /= rem_sum
    cdf = np.cumsum(rem)
    idx = int(np.searchsorted(cdf, float(rng.random()), side="right"))
    if idx >= v:
        idx = int(np.flatnonzero(rem > 0.0)[-1])
    return idx, False


def pearson_chi2_critical(df: int, z: float = 4.2) -> float:
    """Conservative Wilson-Hilferty upper critical bound for chi-square(df) (p < ~1.3e-5)."""
    if df <= 0:
        return 0.0
    a = 2.0 / (9.0 * df)
    return float(df * ((1.0 - a + z * math.sqrt(a)) ** 3))


# ---- Self-contained offline tokenizer + mock DLL --------------------------------------------------------------------
class _MiniTok:
    """Zero-dependency minimal tokenizer compatible with `Qwen4ChatFormatter` / `Qwen4OutputStream`."""

    vocab_size = 64

    def __init__(self) -> None:
        self.special_tokens = {
            qtok.IM_START: qtok.IM_START_ID,
            qtok.IM_END: qtok.IM_END_ID,
            qtok.THINK_O: qtok.THINK_OPEN_ID,
            qtok.THINK_C: qtok.THINK_CLOSE_ID,
            qtok.TOOL_CALL_O: qtok.TOOL_CALL_OPEN_ID,
            qtok.TOOL_CALL_C: qtok.TOOL_CALL_CLOSE_ID,
        }
        self.all_special_ids_set = frozenset(self.special_tokens.values())

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if len(text) == 1 and text.isdigit():
            return [10 + int(text)]
        return [20 + (b % 30) for b in text.encode("utf-8")] or [20]

    def decode_single_token_bytes(self, tid: int) -> bytes:
        if 0 <= tid < 26:
            return chr(ord("a") + tid).encode("ascii")
        if 26 <= tid < 52:
            return chr(ord("A") + (tid - 26)).encode("ascii")
        return f"<{tid}>".encode("ascii")

    def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
        return b"".join(self.decode_single_token_bytes(int(i)) for i in ids).decode("utf-8", "replace")


class _MiniFormatter(qtok.Qwen4ChatFormatter):
    """Lightweight offline formatter backed by `_MiniTok` (no `tiktoken.model` required)."""

    def __init__(self) -> None:
        self.tok = _MiniTok()
        self.im_start = qtok.IM_START_ID
        self.im_end = qtok.IM_END_ID
        self.think_start = qtok.THINK_OPEN_ID
        self.think_end = qtok.THINK_CLOSE_ID
        self.tool_call_open = qtok.TOOL_CALL_OPEN_ID
        self.tool_call_close = qtok.TOOL_CALL_CLOSE_ID
        self.eos_ids = qtok.EOS_IDS
        self.digit_ids = np.arange(10, 20, dtype=np.int32)


class _MockTempSpecDll:
    """Real `ctypes.CFUNCTYPE` mock DLL supporting `spec_sample=1` toggle, exact rejection
    sampling in `step_draft`, and loop env snapshotting."""

    def __init__(
        self,
        *,
        vocab_size: int = 32,
        spec_sample: bool = True,
        export_set_sampling: bool = True,
        build_info_override: bytes | None = None,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.spec_sample = bool(spec_sample)
        self.export_set_sampling = bool(export_set_sampling)
        self.fail_prefill_code: int | None = None
        self.fail_prefill_partial: int = 0
        self.seen_create_env: list[dict[str, str | None]] = []
        self.seen_sampling: list[tuple[float, float, int, float, int]] = []
        self.stats = {
            "create": 0,
            "free": 0,
            "reset": 0,
            "prefill": 0,
            "step": 0,
            "step_draft": 0,
            "get_logits": 0,
            "set_sampling": 0,
            "cancel": 0,
            "truncate": 0,
        }
        self._handles: dict[int, dict] = {}
        self._next_h = 0x3000
        self._last_err = C.create_string_buffer(b"", 256)
        if build_info_override is not None:
            raw_info = build_info_override
        elif spec_sample:
            raw_info = b"abi=1;arch=qwen4;cuda=mock;rotg4=1;dflash2=1;spec_sample=1;loop_q4=1"
        else:
            raw_info = b"abi=1;arch=qwen4;cuda=mock;rotg4=1;dflash2=1;loop_q4=1"
        self._build_info = C.create_string_buffer(raw_info)
        self._refs: list = []
        self._bind()

    def __getattr__(self, name: str):
        raise AttributeError(f"function {name!r} not found")

    def _slot_logits(self, prev_tok: int, pos: int) -> np.ndarray:
        lg = np.full(self.vocab_size, -6.0, dtype=np.float32)
        base = (int(prev_tok) * 7 + int(pos) * 3) % (self.vocab_size - 4)
        lg[base] = 2.4
        lg[base + 1] = 2.0
        lg[base + 2] = 1.6
        lg[base + 3] = 1.1
        return lg

    def _reg(self, name: str, restype, argtypes, fn) -> None:
        cb = C.CFUNCTYPE(restype, *argtypes)(fn)
        setattr(cb, "_mock_fixed_sig", True)
        self._refs.append(cb)
        setattr(self, name, cb)

    def _bind(self) -> None:
        P, I32, I64, U64, F32 = C.c_void_p, C.c_int32, C.c_int64, C.c_uint64, C.c_float

        def _create(p_ptr):
            self.stats["create"] += 1
            params = p_ptr.contents
            self.seen_create_env.append(
                {
                    k: os.environ.get(k)
                    for k in (
                        "YSKN_Q4_LOOP_ADAPTER",
                        "YSKN_LOOP_ADAPTER",
                        "YSKN_LOOP_PASSES",
                        "YSKN_LOOP_OMEGA",
                        "YSKN_LOOP_THINK_ONLY",
                    )
                }
            )
            h = self._next_h
            self._next_h += 16
            self._handles[h] = {
                "max_ctx": int(params.max_ctx),
                "kv_mode": int(params.kv_mode),
                "ple_mode": int(params.ple_mode) if int(params.ple_mode) != qnat.PLE_AUTO else qnat.PLE_Q4_PINNED,
                "draft_mode": int(params.draft_mode),
                "fed": [],
                "logits": np.zeros(self.vocab_size, dtype=np.float32),
                "cancelled": False,
                "temp": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "seed": 0,
                "rng": np.random.default_rng(0),
            }
            return h

        def _free(h):
            self.stats["free"] += 1
            self._handles.pop(int(h or 0), None)

        def _reset(h):
            self.stats["reset"] += 1
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            st["fed"].clear()
            st["cancelled"] = False
            return qnat.STATUS_OK

        def _prefill(h, ids_ptr, n_ids, out_next):
            self.stats["prefill"] += 1
            st = self._handles.get(int(h or 0))
            if st is None or n_ids <= 0:
                return qnat.STATUS_ERR_INVALID_ARG
            st["cancelled"] = False
            if self.fail_prefill_code is not None:
                adv = min(int(n_ids), max(0, int(self.fail_prefill_partial)))
                for i in range(adv):
                    st["fed"].append(int(ids_ptr[i]))
                self._last_err.value = b"EngineQwen4::prefill cancelled"
                return int(self.fail_prefill_code)
            for i in range(int(n_ids)):
                st["fed"].append(int(ids_ptr[i]))
            lg = self._slot_logits(st["fed"][-1], len(st["fed"]))
            st["logits"] = lg
            if out_next:
                out_next[0] = int(np.argmax(lg))
            return qnat.STATUS_OK

        def _step(h, tok_id, use_graph, out_next):
            self.stats["step"] += 1
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            st["fed"].append(int(tok_id))
            lg = self._slot_logits(int(tok_id), len(st["fed"]))
            st["logits"] = lg
            if out_next:
                out_next[0] = int(np.argmax(lg))
            return qnat.STATUS_OK

        def _step_draft(h, frontier_tok, max_draft, stop_ptr, n_stop, out_toks, max_out, out_info):
            self.stats["step_draft"] += 1
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            if st["cancelled"]:
                self._last_err.value = b"Cancelled"
                return qnat.STATUS_ERR_CANCELLED
            stops = {int(stop_ptr[i]) for i in range(int(n_stop))} if (stop_ptr and n_stop > 0) else set()
            draft_cap = min(3, max(1, int(max_draft)), max(1, int(max_out) - 1))
            pos0 = len(st["fed"])
            # Deterministic drafter proposes greedy continuation from frontier_tok
            verify_ids = [int(frontier_tok)]
            cur = int(frontier_tok)
            for k in range(draft_cap):
                lg_d = self._slot_logits(cur, pos0 + 1 + k)
                cur = int(np.argmax(lg_d))
                verify_ids.append(cur)
            drafted = verify_ids[1:]

            emitted: list[int] = []
            n_acc = 0
            hit_stop = False
            for k in range(draft_cap):
                lg_k = self._slot_logits(verify_ids[k], pos0 + 1 + k)
                st["logits"] = lg_k
                if st["temp"] <= 0.0:
                    tok = int(np.argmax(lg_k))
                    emitted.append(tok)
                    if tok in stops:
                        hit_stop = True
                        break
                    if tok == drafted[k]:
                        n_acc += 1
                    else:
                        break
                else:
                    probs = exact_target_probs(
                        lg_k,
                        temperature=st["temp"],
                        top_p=st["top_p"],
                        top_k=st["top_k"],
                        min_p=st["min_p"],
                    )
                    tok, acc = speculative_verify_slot_ref(probs, drafted[k], st["rng"])
                    emitted.append(tok)
                    if acc:
                        n_acc += 1
                        if tok in stops:
                            hit_stop = True
                            break
                    else:
                        if tok in stops:
                            hit_stop = True
                        break
            if not hit_stop and n_acc == draft_cap and len(emitted) < int(max_out):
                lg_b = self._slot_logits(verify_ids[draft_cap], pos0 + 1 + draft_cap)
                st["logits"] = lg_b
                if st["temp"] <= 0.0:
                    btok = int(np.argmax(lg_b))
                else:
                    probs = exact_target_probs(
                        lg_b,
                        temperature=st["temp"],
                        top_p=st["top_p"],
                        top_k=st["top_k"],
                        min_p=st["min_p"],
                    )
                    btok = int(st["rng"].choice(self.vocab_size, p=probs))
                emitted.append(btok)
                if btok in stops:
                    hit_stop = True

            n_commit = len(emitted)
            st["fed"].extend(verify_ids[:n_commit])
            for i, tid in enumerate(emitted):
                out_toks[i] = int(tid)
            out_info.contents.n_tokens = n_commit
            out_info.contents.n_drafted = draft_cap
            out_info.contents.n_accepted = n_acc
            out_info.contents.stopped = 1 if hit_stop else 0
            return qnat.STATUS_OK

        def _get_logits(h, out_ptr, vocab_sz):
            self.stats["get_logits"] += 1
            st = self._handles.get(int(h or 0))
            if st is None or vocab_sz < self.vocab_size:
                return qnat.STATUS_ERR_INVALID_ARG
            C.memmove(out_ptr, st["logits"].ctypes.data, self.vocab_size * 4)
            return qnat.STATUS_OK

        def _selfcheck(h, p_ptr, n_p, n_steps, gen_ptr, chk_ptr, max_chks, out_n):
            for i in range(int(n_steps)):
                gen_ptr[i] = 1
            out_n[0] = 0
            return qnat.STATUS_OK

        def _kv_bpt(h):
            return qnat.ROTG4_TOTAL_BYTES_PER_TOK

        def _ple_mode(h):
            st = self._handles.get(int(h or 0))
            return st["ple_mode"] if st else qnat.PLE_Q4_PINNED

        def _position(h):
            st = self._handles.get(int(h or 0))
            return len(st["fed"]) if st else 0

        def _vocab_size(h):
            return self.vocab_size

        def _info_get(h, out_info):
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            out_info.contents.abi_version = qnat.ABI_VERSION
            out_info.contents.vocab_size = self.vocab_size
            out_info.contents.hidden_size = qnat.HIDDEN_SIZE
            out_info.contents.num_layers = qnat.NUM_LAYERS
            out_info.contents.max_ctx = st["max_ctx"]
            out_info.contents.kv_mode = st["kv_mode"]
            out_info.contents.ple_mode = st["ple_mode"]
            out_info.contents.draft_mode = st["draft_mode"]
            out_info.contents.draft_block_size = 8 if st["draft_mode"] == qnat.DRAFT_DFLASH2 else 0
            out_info.contents.vram_bytes = 1024
            out_info.contents.host_ple_bytes = 1024
            out_info.contents.fixed_state_bytes = qnat.FIXED_STATE_BYTES
            return qnat.STATUS_OK

        def _cancel(h):
            self.stats["cancel"] += 1
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            st["cancelled"] = True
            return qnat.STATUS_OK

        def _truncate(h, new_pos):
            self.stats["truncate"] += 1
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            if new_pos < 0 or new_pos > len(st["fed"]):
                return qnat.STATUS_ERR_INVALID_ARG
            st["fed"] = st["fed"][: int(new_pos)]
            return qnat.STATUS_OK

        def _set_sampling(h, temp, top_p, top_k, min_p, seed):
            self.stats["set_sampling"] += 1
            st = self._handles.get(int(h or 0))
            if st is None:
                return qnat.STATUS_ERR_INVALID_ARG
            st["temp"] = float(temp) if (math.isfinite(temp) and temp > 0.0) else 0.0
            st["top_p"] = float(top_p)
            st["top_k"] = int(top_k)
            st["min_p"] = float(min_p)
            st["seed"] = int(seed)
            st["rng"] = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
            self.seen_sampling.append((float(temp), float(top_p), int(top_k), float(min_p), int(seed)))
            return qnat.STATUS_OK

        def _last_error():
            return C.addressof(self._last_err)

        def _build_info():
            return C.addressof(self._build_info)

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
        self._reg("yskn_q4_position", I32, [P], _position)
        self._reg("yskn_q4_vocab_size", I32, [P], _vocab_size)
        self._reg("yskn_q4_info_get", I32, [P, C.POINTER(qnat.Qwen4Info)], _info_get)
        self._reg("yskn_q4_cancel", I32, [P], _cancel)
        self._reg("yskn_q4_truncate", I32, [P, I32], _truncate)
        if self.export_set_sampling:
            self._reg("yskn_q4_set_sampling", I32, [P, F32, F32, I32, F32, U64], _set_sampling)
        self._reg("yskn_q4_last_error", C.c_void_p, [], _last_error)
        self._reg("yskn_q4_build_info", C.c_void_p, [], _build_info)


# ---- 1. supports_spec_sampling & use_spec switching -----------------------------------------------------------------
class TestSpecSamplingCapabilityAndRouting(unittest.TestCase):
    def test_supports_spec_sampling_flag_parsing(self):
        # 1. Present token + yskn_q4_set_sampling -> True
        dll_yes = _MockTempSpecDll(spec_sample=True)
        lib_yes = qnat.Qwen4NativeLib(cdll=dll_yes)
        self.assertTrue(lib_yes.supports_spec_sampling)
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=1024, draft_mode="dflash2", lib=lib_yes) as eng:
            self.assertTrue(eng.supports_spec_sampling)

        # 2. Absent token -> False
        dll_no = _MockTempSpecDll(spec_sample=False)
        lib_no = qnat.Qwen4NativeLib(cdll=dll_no)
        self.assertFalse(lib_no.supports_spec_sampling)
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=1024, draft_mode="dflash2", lib=lib_no) as eng:
            self.assertFalse(eng.supports_spec_sampling)

        # 3. Missing yskn_q4_set_sampling export -> False even if build_info claims spec_sample=1
        dll_noset = _MockTempSpecDll(spec_sample=True, export_set_sampling=False)
        lib_noset = qnat.Qwen4NativeLib(cdll=dll_noset)
        self.assertFalse(lib_noset.supports_spec_sampling)

        # 4. Prefix/substring spoof (`no_spec_sample=1` or `spec_sample=0`) -> False
        for spoof in (b"abi=1;no_spec_sample=1;loop_q4=1", b"abi=1;spec_sample=0;loop_q4=1"):
            dll_sp = _MockTempSpecDll(build_info_override=spoof)
            self.assertFalse(qnat.Qwen4NativeLib(cdll=dll_sp).supports_spec_sampling, spoof)

        # 5. Trailing semicolon or end-of-string token -> True
        for good in (b"abi=1;spec_sample=1;", b"abi=1;spec_sample=1", b"spec_sample=1;abi=1"):
            dll_ok = _MockTempSpecDll(build_info_override=good)
            self.assertTrue(qnat.Qwen4NativeLib(cdll=dll_ok).supports_spec_sampling, good)

    def test_runner_use_spec_switching_and_seeded_repeatability(self):
        fmt = _MiniFormatter()
        prepared = qrun.PreparedQwen4(np.asarray([1, 2, 3, 4], dtype=np.int32), False)

        # Case A: DLL WITH spec_sample=1 -> temperature > 0 uses step_draft AND is seed-reproducible!
        dll_new = _MockTempSpecDll(spec_sample=True)
        lib_new = qnat.Qwen4NativeLib(cdll=dll_new)
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=1024, draft_mode="dflash2", lib=lib_new) as eng:
            runner = qrun.Qwen4Runner(eng, fmt)

            def _run_once(seed: int, temp: float = 0.75) -> tuple[str, qrun.Usage]:
                out: list[str] = []
                params = qrun.ChatParams(
                    messages=[{"role": "user", "content": "hi"}],
                    max_tokens=16,
                    temperature=temp,
                    top_p=0.9,
                    top_k=12,
                    min_p=0.05,
                    seed=seed,
                    ignore_eos=True,
                    loop_guard=False,
                )
                usage = runner.run(params, lambda k, v: out.append(v) if k == "content" else None, prepared=prepared)
                return "".join(out), usage

            txt1, u1 = _run_once(seed=2026)
            self.assertGreater(dll_new.stats["step_draft"], 0)
            self.assertEqual(dll_new.stats["step"], 0)
            self.assertIsNotNone(u1.spec)
            self.assertEqual(u1.completion_tokens, 16)
            self.assertEqual(len(eng.fed_ids), len(prepared[0]) + 15)
            seen_t, seen_tp, seen_tk, seen_mp, seen_sd = dll_new.seen_sampling[-1]
            self.assertAlmostEqual(seen_t, 0.75, places=5)
            self.assertAlmostEqual(seen_tp, 0.9, places=5)
            self.assertEqual(seen_tk, 12)
            self.assertAlmostEqual(seen_mp, 0.05, places=5)
            self.assertEqual(seen_sd, 2026)

            # Same seed -> identical output across fresh runs (and across cached prompt reuse!)
            eng.reset()
            txt2, u2 = _run_once(seed=2026)
            self.assertEqual(txt1, txt2)
            self.assertEqual(u2.completion_tokens, 16)

            # Different seeds -> stochastic variation occurs across seeds
            eng.reset()
            outs = {_run_once(seed=s)[0] for s in (101, 202, 303, 404, 505)}
            self.assertGreater(len(outs), 1)

        # Case B: Legacy DLL WITHOUT spec_sample=1 -> temperature > 0 falls back to M=1 step(),
        # while temperature == 0.0 STILL uses step_draft!
        dll_old = _MockTempSpecDll(spec_sample=False)
        lib_old = qnat.Qwen4NativeLib(cdll=dll_old)
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=1024, draft_mode="dflash2", lib=lib_old) as eng_old:
            runner_old = qrun.Qwen4Runner(eng_old, fmt)
            p_stoch = qrun.ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=10,
                temperature=0.8,
                top_p=0.95,
                top_k=10,
                seed=77,
                ignore_eos=True,
                loop_guard=False,
            )
            u_stoch = runner_old.run(p_stoch, lambda k, v: None, prepared=prepared)
            self.assertEqual(dll_old.stats["step_draft"], 0)
            self.assertGreater(dll_old.stats["step"], 0)
            self.assertIsNone(u_stoch.spec)
            self.assertEqual(u_stoch.completion_tokens, 10)

            # Greedy (temperature=0.0) still takes fast step_draft path on legacy DLL
            p_greedy = qrun.ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=10,
                temperature=0.0,
                ignore_eos=True,
                loop_guard=False,
            )
            u_greedy = runner_old.run(p_greedy, lambda k, v: None, prepared=prepared)
            self.assertGreater(dll_old.stats["step_draft"], 0)
            self.assertIsNotNone(u_greedy.spec)
            self.assertEqual(u_greedy.completion_tokens, 10)


# ---- 2. Exact Rejection Sampling Distribution Parity Tests ----------------------------------------------------------
class TestDeterministicDraftRejectionSamplingDistribution(unittest.TestCase):
    def _assert_matches_target(
        self,
        logits: np.ndarray,
        *,
        draft_tok: int,
        temperature: float,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        n_trials: int = 40_000,
        seed: int = 12345,
    ) -> None:
        target = exact_target_probs(
            logits, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p
        )
        rng = np.random.default_rng(seed)
        counts = np.zeros(logits.shape[0], dtype=np.int64)
        n_acc = 0
        for _ in range(n_trials):
            tok, acc = speculative_verify_slot_ref(target, draft_tok, rng)
            counts[tok] += 1
            if acc:
                n_acc += 1

        # Zero-probability tokens must NEVER be sampled
        zero_mask = target == 0.0
        self.assertEqual(int(counts[zero_mask].sum()), 0)

        # Acceptance rate must match p(draft_tok)
        p_d = float(target[draft_tok]) if 0 <= draft_tok < target.size else 0.0
        emp_acc = n_acc / n_trials
        tol_acc = 4.5 * math.sqrt(max(p_d * (1.0 - p_d), 1e-6) / n_trials) + 1e-3
        self.assertAlmostEqual(emp_acc, p_d, delta=tol_acc)

        # Empirical distribution vs exact target distribution: TVD & Pearson chi-square
        emp = counts / float(n_trials)
        tvd = 0.5 * float(np.abs(emp - target).sum())
        self.assertLess(tvd, 0.012, f"TVD too large: {tvd}")

        # Group cells with expected count >= 20 for valid chi-square test
        expected = target * n_trials
        support = np.flatnonzero(expected >= 20.0)
        if support.size >= 2:
            obs_s = counts[support].astype(np.float64)
            exp_s = expected[support]
            tail_exp = float(expected.sum() - exp_s.sum())
            tail_obs = float(counts.sum() - obs_s.sum())
            if tail_exp >= 20.0:
                obs_s = np.append(obs_s, tail_obs)
                exp_s = np.append(exp_s, tail_exp)
            chi2 = float(np.sum(((obs_s - exp_s) ** 2) / exp_s))
            df = int(obs_s.size - 1)
            crit = pearson_chi2_critical(df)
            self.assertLess(chi2, crit, f"chi2={chi2:.2f} >= crit={crit:.2f} (df={df})")

    def test_distribution_parity_across_sampling_configs_and_draft_choices(self):
        rng_lg = np.random.default_rng(7)
        logits = rng_lg.normal(loc=0.0, scale=1.5, size=32).astype(np.float32)
        logits[3] = 4.2
        logits[7] = 3.9
        logits[11] = 3.5
        logits[15] = 3.1
        logits[19] = 2.6

        configs = [
            # Pure temperature
            dict(temperature=0.8, top_p=1.0, top_k=0, min_p=0.0, draft_tok=3, seed=1001),
            # Full Qwen4 production combo: temperature + top_p + top_k + min_p (draft = mode)
            dict(temperature=0.7, top_p=0.9, top_k=10, min_p=0.05, draft_tok=3, seed=1002),
            # Same combo with low-probability runner-up draft
            dict(temperature=0.7, top_p=0.9, top_k=10, min_p=0.05, draft_tok=15, seed=1003),
            # Same combo with out-of-support draft (p(d) == 0 -> always reject, residual == target)
            dict(temperature=0.7, top_p=0.9, top_k=10, min_p=0.05, draft_tok=0, seed=1004),
            # High temperature + small top_k + top_p
            dict(temperature=1.3, top_p=0.85, top_k=6, min_p=0.0, draft_tok=7, seed=1005),
            # min_p only (no top_k, no top_p)
            dict(temperature=0.6, top_p=1.0, top_k=0, min_p=0.12, draft_tok=11, seed=1006),
        ]
        for cfg in configs:
            with self.subTest(**cfg):
                self._assert_matches_target(logits, **cfg)

    def test_point_mass_distribution_accepts_without_zero_division(self):
        # Single-token support (top_k=1 or extreme temperature) -> p(d) == 1.0 must always accept cleanly
        logits = np.array([1.0, 5.0, 2.0, -3.0], dtype=np.float32)
        target = exact_target_probs(logits, temperature=0.8, top_p=1.0, top_k=1, min_p=0.0)
        self.assertEqual(target[1], 1.0)
        rng = np.random.default_rng(99)
        for _ in range(500):
            tok, acc = speculative_verify_slot_ref(target, draft_tok=1, rng=rng)
            self.assertEqual(tok, 1)
            self.assertTrue(acc)
            # Out-of-support draft with 1-point target always rejects to token 1
            tok2, acc2 = speculative_verify_slot_ref(target, draft_tok=0, rng=rng)
            self.assertEqual(tok2, 1)
            self.assertFalse(acc2)

    def test_sample_logits_matches_exact_target_distribution(self):
        logits = np.array([3.2, 2.8, 2.5, 1.9, 1.1, 0.2, -1.5, -4.0], dtype=np.float32)
        cfg = dict(temperature=0.85, top_p=0.9, top_k=6, min_p=0.08)
        target = exact_target_probs(logits, **cfg)
        rng = np.random.default_rng(2026)
        n_trials = 30_000
        counts = np.zeros(logits.size, dtype=np.int64)
        for _ in range(n_trials):
            counts[qrun.sample_logits(logits, rng=rng, **cfg)] += 1
        emp = counts / float(n_trials)
        self.assertLess(0.5 * float(np.abs(emp - target).sum()), 0.012)
        self.assertEqual(int(counts[target == 0.0].sum()), 0)

    def test_multislot_speculative_chain_joint_distribution_invariant_to_drafter(self):
        """A 3-token autoregressive Markov chain generated by multi-slot speculative sampling
        must match the exact joint distribution P(t0, t1, t2) regardless of the drafter policy."""
        # 4-token vocabulary -> 4^3 = 64 joint outcomes
        rng_m = np.random.default_rng(314)
        # Transition logits[prev_tok] -> logits over {0, 1, 2, 3}
        trans_logits = rng_m.normal(0.0, 1.1, size=(4, 4)).astype(np.float32)
        cfg = dict(temperature=0.9, top_p=0.92, top_k=4, min_p=0.05)
        trans_p = np.stack([exact_target_probs(trans_logits[s], **cfg) for s in range(4)], axis=0)

        # Exact joint distribution starting from frontier s0 = 0 for (t0, t1, t2)
        joint_exact = np.zeros(64, dtype=np.float64)
        for t0 in range(4):
            for t1 in range(4):
                for t2 in range(4):
                    joint_exact[t0 * 16 + t1 * 4 + t2] = trans_p[0, t0] * trans_p[t0, t1] * trans_p[t1, t2]

        # Test three drastically different deterministic drafters: greedy, cyclic-bad, and constant-3
        drafters = {
            "greedy": lambda s: int(np.argmax(trans_logits[s])),
            "anti_greedy": lambda s: int(np.argmin(trans_logits[s])),
            "const_3": lambda s: 3,
        }
        n_trials = 50_000
        for name, draft_fn in drafters.items():
            with self.subTest(drafter=name):
                rng = np.random.default_rng(5000 + len(name))
                counts = np.zeros(64, dtype=np.int64)
                for _ in range(n_trials):
                    seq: list[int] = []
                    frontier = 0
                    while len(seq) < 3:
                        rem = 3 - len(seq)
                        draft_cap = min(2, rem)
                        # Build deterministic draft chain from frontier
                        vids = [frontier]
                        c = frontier
                        for _ in range(draft_cap):
                            c = draft_fn(c)
                            vids.append(c)
                        n_acc = 0
                        for k in range(draft_cap):
                            tok, acc = speculative_verify_slot_ref(trans_p[vids[k]], vids[k + 1], rng)
                            seq.append(tok)
                            if acc:
                                n_acc += 1
                            else:
                                break
                        if n_acc == draft_cap and len(seq) < 3:
                            p_b = trans_p[vids[draft_cap]]
                            btok = int(rng.choice(4, p=p_b))
                            seq.append(btok)
                        frontier = seq[-1]
                    counts[seq[0] * 16 + seq[1] * 4 + seq[2]] += 1

                expected = joint_exact * n_trials
                support = np.flatnonzero(expected >= 20.0)
                obs_s = counts[support].astype(np.float64)
                exp_s = expected[support]
                chi2 = float(np.sum(((obs_s - exp_s) ** 2) / exp_s))
                crit = pearson_chi2_critical(int(obs_s.size - 1))
                self.assertLess(chi2, crit, f"{name}: chi2={chi2:.2f} >= crit={crit:.2f}")
                tvd = 0.5 * float(np.abs(counts / float(n_trials) - joint_exact).sum())
                self.assertLess(tvd, 0.015, f"{name}: TVD={tvd:.4f}")


# ---- 3. YSKN_Q4_LOOP_ADAPTER Environment Scope Isolation Tests ------------------------------------------------------
class TestLoopAdapterEnvScope(unittest.TestCase):
    def test_qwen4_loop_env_keys_includes_q4_adapter_alias(self):
        self.assertIn("YSKN_Q4_LOOP_ADAPTER", qrun._QWEN4_LOOP_ENV_KEYS)
        self.assertIn("YSKN_LOOP_ADAPTER", qrun._QWEN4_LOOP_ENV_KEYS)

    def test_scope_clears_and_restores_q4_adapter_on_override_and_off(self):
        parent_env = {
            "YSKN_Q4_LOOP_ADAPTER": "/stale/q4_adapter.safetensors",
            "YSKN_LOOP_ADAPTER": "/stale/generic_adapter.safetensors",
            "YSKN_LOOP_PASSES": "5",
            "YSKN_LOOP_OMEGA": "0.25",
            "YSKN_LOOP_THINK_ONLY": "0",
        }
        with mock.patch.dict(os.environ, parent_env, clear=False):
            # 1. Overriding YSKN_LOOP_ADAPTER MUST temporarily clear higher-priority YSKN_Q4_LOOP_ADAPTER
            with qrun.qwen4_loop_env_scope(
                {"YSKN_LOOP_ADAPTER": "/new/adapter.safetensors", "YSKN_LOOP_PASSES": "3"},
                clear_when_off=False,
            ):
                self.assertIsNone(os.environ.get("YSKN_Q4_LOOP_ADAPTER"))
                self.assertEqual(os.environ.get("YSKN_LOOP_ADAPTER"), "/new/adapter.safetensors")
                self.assertEqual(os.environ.get("YSKN_LOOP_PASSES"), "3")
            # Restored cleanly after exit
            for k, v in parent_env.items():
                self.assertEqual(os.environ.get(k), v, k)

            # 2. clear_when_off=True MUST clear YSKN_Q4_LOOP_ADAPTER as well as all YSKN_LOOP_*
            with qrun.qwen4_loop_env_scope({}, clear_when_off=True):
                for k in parent_env:
                    self.assertIsNone(os.environ.get(k), k)
            for k, v in parent_env.items():
                self.assertEqual(os.environ.get(k), v, k)

            # 3. Explicit YSKN_Q4_LOOP_ADAPTER override is respected and restored
            with qrun.qwen4_loop_env_scope(
                {"YSKN_Q4_LOOP_ADAPTER": "/explicit/q4.safetensors", "YSKN_LOOP_ADAPTER": "/new/adapter.safetensors"},
                clear_when_off=False,
            ):
                self.assertEqual(os.environ.get("YSKN_Q4_LOOP_ADAPTER"), "/explicit/q4.safetensors")
                self.assertEqual(os.environ.get("YSKN_LOOP_ADAPTER"), "/new/adapter.safetensors")
            self.assertEqual(os.environ.get("YSKN_Q4_LOOP_ADAPTER"), parent_env["YSKN_Q4_LOOP_ADAPTER"])

            # 4. Exception inside scope still restores YSKN_Q4_LOOP_ADAPTER
            with self.assertRaises(RuntimeError):
                with qrun.qwen4_loop_env_scope({"YSKN_LOOP_ADAPTER": "/boom.safetensors"}):
                    self.assertIsNone(os.environ.get("YSKN_Q4_LOOP_ADAPTER"))
                    raise RuntimeError("boom")
            self.assertEqual(os.environ.get("YSKN_Q4_LOOP_ADAPTER"), parent_env["YSKN_Q4_LOOP_ADAPTER"])

    def test_open_qwen4_engine_isolates_stale_q4_loop_adapter(self):
        dll = _MockTempSpecDll(spec_sample=True)
        lib = qnat.Qwen4NativeLib(cdll=dll)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w = root / "qwen4.yskn"
            pl = root / "qwen4.ple4"
            adp = root / "ckpt_best.safetensors"
            w.write_bytes(b"YQK4" + b"\x00" * 32)
            pl.write_bytes(b"PLE4" + b"\x00" * 32)
            adp.write_bytes(b"stub-adapter")

            with mock.patch.dict(
                os.environ,
                {"YSKN_Q4_LOOP_ADAPTER": "/stale/hijack.safetensors", "YSKN_LOOP_ADAPTER": "/stale/old.safetensors"},
                clear=False,
            ):
                # Loop ON (T=3): YSKN_Q4_LOOP_ADAPTER cleared during yskn_q4_create so YSKN_LOOP_ADAPTER takes effect
                eng3, _ = qrun.open_qwen4_engine(
                    w, pl, lib=lib,
                    vram_total_mib=32607, vram_free_mib=31800,
                    ram_total_mib=65536, ram_avail_mib=48000,
                    loop_passes=3, loop_adapter=adp,
                )
                eng3.close()
                seen_on = dll.seen_create_env[-1]
                self.assertIsNone(seen_on["YSKN_Q4_LOOP_ADAPTER"])
                self.assertEqual(seen_on["YSKN_LOOP_ADAPTER"], str(adp.resolve()))
                self.assertEqual(os.environ.get("YSKN_Q4_LOOP_ADAPTER"), "/stale/hijack.safetensors")

                # Loop OFF (T=1): both YSKN_Q4_LOOP_ADAPTER and YSKN_LOOP_ADAPTER cleared during yskn_q4_create
                eng1, _ = qrun.open_qwen4_engine(
                    w, pl, lib=lib,
                    vram_total_mib=32607, vram_free_mib=31800,
                    ram_total_mib=65536, ram_avail_mib=48000,
                    loop_passes=1,
                )
                eng1.close()
                seen_off = dll.seen_create_env[-1]
                self.assertIsNone(seen_off["YSKN_Q4_LOOP_ADAPTER"])
                self.assertIsNone(seen_off["YSKN_LOOP_ADAPTER"])
                self.assertEqual(os.environ.get("YSKN_Q4_LOOP_ADAPTER"), "/stale/hijack.safetensors")


# ---- 4. Prefill Cancel State Recovery -------------------------------------------------------------------------------
class TestPrefillCancelRecovery(unittest.TestCase):
    def test_prefill_cancel_resets_state_and_allows_clean_followup_spec_sampling(self):
        dll = _MockTempSpecDll(spec_sample=True)
        lib = qnat.Qwen4NativeLib(cdll=dll)
        with qnat.Qwen4Engine("m.yskn", "p.ple4", max_ctx=2048, draft_mode="dflash2", lib=lib) as eng:
            # Simulate mid-prefill chunk cancellation after 512 tokens
            dll.fail_prefill_code = qnat.STATUS_ERR_CANCELLED
            dll.fail_prefill_partial = 512
            with self.assertRaises(qnat.Qwen4Error) as ctx:
                eng.prefill(list(range(1, 1025)))
            self.assertIn("-8", str(ctx.exception))
            # Both native state and Python mirror must be cleanly reset to pos=0 (zero desync!)
            self.assertEqual(eng.fed_ids, ())
            self.assertEqual(eng.position(), 0)
            self.assertGreaterEqual(dll.stats["reset"], 1)

            # Follow-up request with temperature > 0 and speculative sampling succeeds cleanly
            dll.fail_prefill_code = None
            eng.clear_cancel()
            eng.set_sampling(temperature=0.7, top_p=0.9, top_k=10, min_p=0.05, seed=99)
            nxt, cached = eng.read_prompt([1, 2, 3, 4, 5])
            self.assertEqual(cached, 0)
            self.assertEqual(eng.position(), 5)
            emitted, n_d, n_a, stopped = eng.step_draft(nxt, max_draft=3)
            self.assertGreaterEqual(len(emitted), 1)
            self.assertEqual(n_d, 3)
            self.assertEqual(eng.position(), len(eng.fed_ids))


if __name__ == "__main__":
    unittest.main()
