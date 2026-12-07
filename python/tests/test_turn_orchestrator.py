# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Comprehensive CPU-only unit tests for TokenPipeline, TurnOrchestrator (S0..S12),
and the 4 declarative model families (Qwen3.8, Gemma 4, Qwen4, Inkling-2 Win+HF)."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from yasakani import loopguard
from yasakani.core.adapter import BatchGenResult, DraftBurst, EngineAdapter, EngineCaps, PrefillResult
from yasakani.core.dialect import ModelDialect, OutputStreamProto, PreparedTurn, TokenConstraint
from yasakani.core.draft_policy import (
    AdaptiveCostDraftPolicy,
    NativeBatchDraftPolicy,
    NullDraftPolicy,
)
from yasakani.core.orchestrator import TurnOrchestrator, TurnState
from yasakani.core.pipeline import TokenAction, TokenDecision, TokenPipeline
from yasakani.core.registry import REGISTRY, ModelRegistry
from yasakani.core.sampler import AllowSet, SamplingConfig
from yasakani.core.types import ChatParams, ContextLengthError, RequestError, StopFilter, Usage
from yasakani.engine import GenResult
from yasakani.families import (
    BUILTIN_SPECS,
    GEMMA4_SPEC,
    INKLING2_HF_SPEC,
    INKLING2_SPEC,
    QWEN38_SPEC,
    QWEN4_SPEC,
    Gemma4Dialect,
    Ink2GovernorDraftPolicy,
    Ink2WinEngineAdapter,
    Inkling2BlockStream,
    Inkling2Dialect,
    LibYsknEngineAdapter,
    Qwen38Dialect,
    Qwen4Dialect,
    Qwen4EngineAdapter,
    _Gemma4LoopWatch,
    register_builtin_families,
)
from yasakani.inkling2 import (
    ANSWER_OPENERS,
    Allow,
    NameTrie,
    T_CALL,
    T_END,
    T_MODEL,
    T_STOP,
    T_TEXT,
    T_THINKING,
)
from yasakani.qwen4_tokenizer import (
    EOS_IDS as Q4_EOS_IDS,
    THINK_CLOSE_ID as Q4_THINK_CLOSE,
    THINK_OPEN_ID as Q4_THINK_OPEN,
    TOOL_CALL_CLOSE_ID as Q4_TOOL_CLOSE,
    TOOL_CALL_OPEN_ID as Q4_TOOL_OPEN,
)


# =====================================================================================================================
# Shared Lightweight CPU Test Fixtures (Tokenizers, Formatters, Batch & Token-Step Engines)
# =====================================================================================================================
class _VirtualClock:
    """Deterministic monotonic clock (seconds) for timing/cost-model tests."""

    def __init__(self, start_s: float = 50.0) -> None:
        self.now = float(start_s)

    def advance_ms(self, ms: float) -> None:
        self.now += float(ms) / 1000.0

    def __call__(self) -> float:
        return self.now


class _TinyWordTokenizer:
    """Minimal deterministic vocab/tokenizer for CPU-only formatter & grammar tests."""

    def __init__(self, extra_tokens: Sequence[str] = ()) -> None:
        base = [
            "<|im_end|>",       # 0
            "<|endoftext|>",    # 1
            "<|im_start|>",     # 2
            "<think>",          # 3
            "</think>",         # 4
            "<|channel>",       # 5
            "<channel|>",       # 6
            "<|turn>",          # 7
            "<turn|>",          # 8
            "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
            "{", "}", "[", "]", ":", ",", '"', " ", "\n",
            "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
            "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
            "A", "B", "C", "H", "O", "K", "T", "W",
            "<", ">", "/", "=", "_", "-", ".", "!", "?", "|",
            "thought\n",
            "hello", "world", "ans", "ok", "yes", "done", "STOP", "END",
            "weather", "city", "Tokyo", "Osaka", "temp", "get_weather", "search",
            "<tool_call>", "</tool_call>", "<function=", "<parameter=",
            "</parameter>", "</function>",
            "<|tool_call>", "<tool_call|>", "call:", '<|"|>',
            "bridge_txt",
        ]
        seen = set()
        self.id_to_str: List[str] = []
        self.str_to_id: Dict[str, int] = {}
        for tok in list(base) + list(extra_tokens):
            if tok not in seen:
                seen.add(tok)
                self.str_to_id[tok] = len(self.id_to_str)
                self.id_to_str.append(tok)
        self.vocab_size = len(self.id_to_str)
        # Sort longest-first for greedy encode
        self._sorted_toks = sorted(self.str_to_id.keys(), key=len, reverse=True)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return self.vocab_size

    def token_to_id(self, token: str) -> Optional[int]:
        return self.str_to_id.get(token)

    def encode_ids(self, text: str) -> List[int]:
        out: List[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            matched = False
            for t in self._sorted_toks:
                if text.startswith(t, pos):
                    out.append(self.str_to_id[t])
                    pos += len(t)
                    matched = True
                    break
            if not matched:
                # Unknown char -> encode as single-char fallback token added dynamically? No, map to space
                out.append(self.str_to_id[" "])
                pos += 1
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.id_to_str[int(i)] for i in ids if 0 <= int(i) < self.vocab_size)

    def decode_batch(self, batches: Sequence[Sequence[int]], skip_special_tokens: bool = False) -> List[str]:
        return [self.decode(b, skip_special_tokens=skip_special_tokens) for b in batches]

    def decode_single_token_bytes(self, tid: int) -> bytes:
        return self.id_to_str[int(tid)].encode("utf-8")


class _FakeTextFormatter:
    """Minimal ChatFormatter stand-in supporting both Qwen3.8 and Gemma 4."""

    def __init__(self, *, is_gemma4: bool = False) -> None:
        self.tok = _TinyWordTokenizer()
        self.is_gemma4 = bool(is_gemma4)
        self.hf_inkling2 = False
        self.arch = "gemma4" if is_gemma4 else "qwen35"
        if is_gemma4:
            self.im_start = self.tok.str_to_id["<|turn>"]
            self.im_end = self.tok.str_to_id["<turn|>"]
            self.think_start = self.tok.str_to_id["<|channel>"]
            self.think_end = self.tok.str_to_id["<channel|>"]
            self.eos_ids = (self.im_end, self.tok.str_to_id["<|endoftext|>"])
        else:
            self.im_start = self.tok.str_to_id["<|im_start|>"]
            self.im_end = self.tok.str_to_id["<|im_end|>"]
            self.think_start = self.tok.str_to_id["<think>"]
            self.think_end = self.tok.str_to_id["</think>"]
            self.eos_ids = (self.im_end, self.tok.str_to_id["<|endoftext|>"])
        self.digit_ids = np.array([self.tok.str_to_id[str(d)] for d in range(10)], dtype=np.int32)

    def encode(self, text: str) -> np.ndarray:
        if text == loopguard.BRIDGE:
            return np.asarray([self.tok.str_to_id["bridge_txt"], self.think_end], dtype=np.int32)
        return np.asarray(self.tok.encode_ids(text), dtype=np.int32)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(ids)

    def prompt(self, messages: Sequence[dict], **kw: Any) -> Tuple[np.ndarray, bool]:
        en_think = kw.get("enable_thinking", True)
        base_ids = [self.im_start, self.tok.str_to_id["hello"]]
        if self.is_gemma4:
            if en_think is False:
                return np.asarray(base_ids, dtype=np.int32), False
            if kw.get("_preopen_g4_think"):
                return np.asarray(base_ids + [self.think_start], dtype=np.int32), True
            return np.asarray(base_ids, dtype=np.int32), False
        if en_think is False:
            return np.asarray(base_ids, dtype=np.int32), False
        return np.asarray(base_ids + [self.think_start], dtype=np.int32), True


class _FakeBatchEngine:
    """Deterministic mock for ``Engine`` / ``ScheduledEngine`` wrapped by ``LibYsknEngineAdapter``."""

    def __init__(
        self,
        fmt: _FakeTextFormatter,
        *,
        stages: Optional[List[Tuple[Sequence[int], str]]] = None,
        logits_script: Optional[List[int]] = None,
        zero_logits: bool = False,
        poll_chunk: int = 2,
        max_ctx: int = 4096,
        parallel_stats: Optional[Dict[str, float]] = None,
        fail_on_step_logits: bool = False,
    ) -> None:
        self.fmt = fmt
        self.max_ctx = int(max_ctx)
        self.pack = SimpleNamespace(
            eos_ids=fmt.eos_ids,
            vocab_size=fmt.tok.vocab_size,
            padded_vocab_size=fmt.tok.vocab_size,
            draft="mock_draft",
        )
        self.supports_visual = True
        self.supports_suppress = True
        self.supports_logits = True
        self.supports_parallel = False
        self.supports_wide_check = False
        self.suppressed_ids: frozenset[int] = frozenset()
        self._cancelled = False
        self.stages = list(stages or [])
        self.stage_calls: List[Dict[str, Any]] = []
        self.logits_script = list(logits_script or [])
        self._logits_cursor = 0
        self.zero_logits = bool(zero_logits)
        self.poll_chunk = max(1, int(poll_chunk))
        self.parallel_stats = parallel_stats or {}
        self.fail_on_step_logits = bool(fail_on_step_logits)

        self.visual_entered = 0
        self.visual_exited = 0
        self.vision_loaded = False
        self.vision_unloaded = 0
        self.end_logits_calls = 0
        self.prefill_logits_calls: List[np.ndarray] = []
        self.step_logits_calls: List[int] = []
        self.sampling = None

    def set_sampling(self, smp: Any) -> Any:
        self.sampling = smp
        return smp

    def cancel(self) -> None:
        self._cancelled = True

    def reset(self) -> None:
        self._cancelled = False

    def unload_vision(self) -> None:
        self.vision_loaded = False
        self.vision_unloaded += 1

    @contextlib.contextmanager
    def visual_input(self, **kwargs: Any):
        self.visual_entered += 1
        try:
            yield
        finally:
            self.visual_exited += 1

    def generate(
        self,
        prompt: Sequence[int],
        max_new: int,
        *,
        stop_ids: Optional[Sequence[int]] = None,
        on_tokens: Optional[Callable[[np.ndarray], None]] = None,
    ) -> GenResult:
        self._cancelled = False
        self.stage_calls.append(
            {"prompt": np.asarray(prompt, dtype=np.int32).copy(), "max_new": int(max_new), "stop_ids": stop_ids}
        )
        if self.stages:
            seq_raw, base_finish = self.stages.pop(0)
        else:
            seq_raw, base_finish = [self.fmt.eos_ids[0]], "stop"
        seq = [int(x) for x in seq_raw][: int(max_new)]
        stop_set = frozenset(int(x) for x in (stop_ids or ()))
        emitted: List[int] = []
        finish = base_finish
        i = 0
        while i < len(seq):
            if self._cancelled:
                finish = "cancelled"
                break
            chunk = seq[i : i + self.poll_chunk]
            hit_stop = False
            for tid in chunk:
                emitted.append(tid)
                if stop_set and tid in stop_set:
                    finish = "stop"
                    hit_stop = True
                    break
            i += len(chunk)
            if on_tokens is not None:
                on_tokens(np.asarray(emitted, dtype=np.int32))
            if hit_stop or self._cancelled:
                if self._cancelled and not hit_stop:
                    finish = "cancelled"
                break
        if not self._cancelled and finish != "stop" and len(emitted) >= int(max_new):
            finish = "length"
        return GenResult(
            ids=emitted,
            finish=finish,
            prompt_tokens=len(prompt),
            cached_tokens=0,
            snap_mode=0,
            passes=max(1, len(emitted)),
            prefill_ms=1.5,
            gen_ms=2.5,
            stats=dict(self.parallel_stats),
            draft_n=len(emitted),
            draft_n_accepted=max(0, len(emitted) - 1),
        )

    def _next_logits(self) -> np.ndarray:
        v = self.fmt.tok.vocab_size
        if self.zero_logits:
            return np.zeros(v, dtype=np.float32)
        lg = np.full(v, -10.0, dtype=np.float32)
        if self._logits_cursor < len(self.logits_script):
            tid = self.logits_script[self._logits_cursor]
            self._logits_cursor += 1
            lg[int(tid)] = 25.0
        else:
            lg[self.fmt.eos_ids[0]] = 25.0
        return lg

    def prefill_logits(self, ids: Sequence[int], *, reset: bool = True) -> np.ndarray:
        self._cancelled = False
        self.prefill_logits_calls.append(np.asarray(ids, dtype=np.int32).copy())
        return self._next_logits()

    def step_logits(self, token_id: int) -> np.ndarray:
        self.step_logits_calls.append(int(token_id))
        if self.fail_on_step_logits:
            raise RuntimeError("injected step_logits failure")
        return self._next_logits()

    def end_logits(self) -> None:
        self.end_logits_calls += 1


class _FakeQwen4Tokenizer:
    """Minimal Qwen4Tokenizer stand-in using exact canonical Qwen4 control IDs."""

    def __init__(self) -> None:
        self._word_tok = _TinyWordTokenizer()
        # Use a compact vocab where control IDs are mapped to canonical small slots or real IDs
        self.id_to_str: Dict[int, str] = {i: s for i, s in enumerate(self._word_tok.id_to_str)}
        self.str_to_id: Dict[str, int] = dict(self._word_tok.str_to_id)
        # Put canonical Qwen4 control IDs right in the table (vocab_size = 256 for fast tests!)
        self.special_tokens: Dict[str, int] = {
            "<|endoftext|>": 240,
            "<|im_start|>": 241,
            "<|im_end|>": 242,
            "<tool_call>": 243,
            "</tool_call>": 244,
            "<think>": 245,
            "</think>": 246,
        }
        for s, tid in self.special_tokens.items():
            self.id_to_str[tid] = s
            self.str_to_id[s] = tid
        self.vocab_size = 256
        self.all_special_ids_set = frozenset(self.special_tokens.values())

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        if allow_special and text in self.special_tokens:
            return [self.special_tokens[text]]
        return self._word_tok.encode_ids(text)

    def token_to_id(self, token: str) -> Optional[int]:
        return self.str_to_id.get(token)

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return self.id_to_str.get(int(token_id), "").encode("utf-8")

    def decode(self, ids: Sequence[int] | np.ndarray, skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in self.all_special_ids_set:
                continue
            out.append(self.id_to_str.get(ii, ""))
        return "".join(out)

    def decode_batch(self, batches: Sequence[Sequence[int]], skip_special_tokens: bool = False) -> List[str]:
        return [self.decode(b, skip_special_tokens=skip_special_tokens) for b in batches]


class _FakeQwen4Formatter:
    """Minimal Qwen4ChatFormatter compatible with Qwen4Dialect."""

    def __init__(self) -> None:
        self.tok = _FakeQwen4Tokenizer()
        self.arch = "qwen4_moe"
        self.im_start = self.tok.special_tokens["<|im_start|>"]
        self.im_end = self.tok.special_tokens["<|im_end|>"]
        self.think_start = self.tok.special_tokens["<think>"]
        self.think_end = self.tok.special_tokens["</think>"]
        self.tool_call_open = self.tok.special_tokens["<tool_call>"]
        self.tool_call_close = self.tok.special_tokens["</tool_call>"]
        self.eos_ids = (self.im_end, self.tok.special_tokens["<|endoftext|>"])
        self.digit_ids = np.array([self.tok.tokenize_segment(str(d))[0] for d in range(10)], dtype=np.int32)
        self.encoder = self  # simple stub encoder

    def normalize_effort(self, raw: Any) -> Optional[str]:
        return None if raw is None else str(raw)

    def encode(
        self,
        messages: Sequence[dict],
        *,
        tools: Any = None,
        add_generation_prompt: bool = True,
        enable_thinking: Any = None,
        reasoning_effort: Any = None,
        preserve_thinking: bool = True,
    ) -> List[Any]:
        return [SimpleNamespace(text="hello", allow_special=False, tag="user", image_idx=None)]

    def to_tokens(self, segs: Sequence[Any]) -> List[int]:
        return [self.im_start, self.tok.str_to_id["hello"], self.think_start]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(ids)


class _FakeQwen4Engine:
    """Deterministic token-step Qwen4Engine mock supporting draft bursts, truncate, and logits."""

    def __init__(
        self,
        fmt: _FakeQwen4Formatter,
        *,
        script: Optional[List[int]] = None,
        draft_bursts: Optional[List[List[int]]] = None,
        logits_script: Optional[List[int]] = None,
        truncate_succeeds: bool = True,
        draft_block_size: int = 4,
        supports_draft: bool = True,
        max_ctx: int = 4096,
        clock: Optional[_VirtualClock] = None,
        draft_ms_per_pass: float = 0.0,
        step_ms_per_pass: float = 0.0,
    ) -> None:
        self.fmt = fmt
        self.vocab_size = fmt.tok.vocab_size
        self.max_ctx = int(max_ctx)
        self.eos_ids = fmt.eos_ids
        self.supports_draft = bool(supports_draft)
        self.supports_spec_sampling = False
        self.supports_vision = True
        self.draft_block_size = int(draft_block_size)
        self.draft_mode = 2
        self._suppress_set: frozenset[int] = frozenset()
        self._suppress_arr: Optional[np.ndarray] = None
        self._cancelled = False
        self.fed_ids: List[int] = []
        self._fed_ids = self.fed_ids

        self.script = list(script or [fmt.im_end])
        self._script_pos = 0
        self.draft_bursts = list(draft_bursts or [])
        self.logits_script = list(logits_script or [])
        self._logits_pos = 0
        self.truncate_succeeds = bool(truncate_succeeds)
        self.truncate_calls: List[int] = []
        self.prefill_calls: List[np.ndarray] = []
        self.step_calls: List[int] = []
        self.end_logits_calls = 0
        self.vision_loaded = False
        self.vision_unloaded = 0
        self._clock = clock
        self._draft_ms = float(draft_ms_per_pass)
        self._step_ms = float(step_ms_per_pass)
        self._last_pred = fmt.im_end

    def clear_cancel(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def reset(self) -> None:
        self.fed_ids.clear()
        self._cancelled = False

    def set_sampling(self, **kw: Any) -> None:
        return None

    def unload_vision(self) -> None:
        self.vision_loaded = False
        self.vision_unloaded += 1

    def _pop_script(self) -> int:
        if self._script_pos < len(self.script):
            t = int(self.script[self._script_pos])
            self._script_pos += 1
            return t
        return self.fmt.im_end

    def read_prompt(self, prompt_ids: Sequence[int]) -> Tuple[int, int]:
        arr = np.asarray(prompt_ids, dtype=np.int32).ravel()
        self.prefill_calls.append(arr.copy())
        self.fed_ids[:] = [int(x) for x in arr.tolist()]
        self._last_pred = self._pop_script()
        return self._last_pred, 0

    def step(self, tok_id: int) -> int:
        if self._clock is not None and self._step_ms > 0:
            self._clock.advance_ms(self._step_ms)
        self.step_calls.append(int(tok_id))
        self.fed_ids.append(int(tok_id))
        self._last_pred = self._pop_script()
        return self._last_pred

    def step_draft(
        self,
        frontier_tok: int,
        *,
        max_draft: int = 4,
        stop_ids: Sequence[int] = (),
    ) -> Tuple[List[int], int, int, bool]:
        if self._clock is not None and self._draft_ms > 0:
            self._clock.advance_ms(self._draft_ms)
        if self.draft_bursts:
            emitted = [int(x) for x in self.draft_bursts.pop(0)]
        else:
            count = min(int(max_draft) + 1, max(1, len(self.script) - self._script_pos))
            emitted = [self._pop_script() for _ in range(count)]
        # Respect engine invariant: commit frontier_tok and emitted[:-1]
        if emitted:
            self.fed_ids.append(int(frontier_tok))
            if len(emitted) > 1:
                self.fed_ids.extend(emitted[:-1])
            self._last_pred = emitted[-1]
        stop_set = frozenset(int(x) for x in stop_ids)
        stopped = bool(emitted and emitted[-1] in stop_set)
        n_d = max(0, len(emitted) - 1)
        return emitted, n_d, n_d, stopped

    def truncate(self, pos: int) -> bool:
        self.truncate_calls.append(int(pos))
        if self.truncate_succeeds:
            del self.fed_ids[int(pos) :]
            return True
        self.fed_ids.clear()
        return False

    def _make_logits(self, target_tok: int) -> np.ndarray:
        lg = np.full(self.vocab_size, -10.0, dtype=np.float32)
        lg[int(target_tok)] = 20.0
        return lg

    def get_logits(self, *, copy: bool = False) -> np.ndarray:
        lg = self._make_logits(self._last_pred)
        return lg.copy() if copy else lg

    def prefill_logits(self, ids: Sequence[int], *, reset: bool = True) -> np.ndarray:
        arr = np.asarray(ids, dtype=np.int32).ravel()
        self.prefill_calls.append(arr.copy())
        self.fed_ids[:] = [int(x) for x in arr.tolist()]
        tok = self.logits_script[self._logits_pos] if self._logits_pos < len(self.logits_script) else self.fmt.im_end
        if self._logits_pos < len(self.logits_script):
            self._logits_pos += 1
        self._last_pred = int(tok)
        return self._make_logits(self._last_pred)

    def step_logits(self, tok_id: int) -> np.ndarray:
        self.step_calls.append(int(tok_id))
        self.fed_ids.append(int(tok_id))
        tok = self.logits_script[self._logits_pos] if self._logits_pos < len(self.logits_script) else self.fmt.im_end
        if self._logits_pos < len(self.logits_script):
            self._logits_pos += 1
        self._last_pred = int(tok)
        return self._make_logits(self._last_pred)

    def end_logits(self) -> None:
        self.end_logits_calls += 1


class _FakeInk2Formatter:
    """Minimal Ink2Formatter stand-in with real NameTrie & Inkling2BlockStream support."""

    def __init__(self) -> None:
        self._tok = _TinyWordTokenizer(
            extra_tokens=(
                T_MODEL,
                T_THINKING,
                T_TEXT,
                T_END,
                T_STOP,
                T_CALL,
                "<|content_tool_error|>",
                "<|content_invoke_tool_text|>",
                '{"name":"get_weather","args":{"city":"Tokyo"}}',
                '{"args":{"city":"Tokyo"}}',
                '{"city":"Osaka"}',
                '{"broken":',
                "plan_think",
                "final_ans",
            )
        )
        self.tok = self._tok
        self.ids: Dict[str, int] = {
            name: self._tok.str_to_id[name]
            for name in (T_MODEL, T_THINKING, T_TEXT, T_END, T_STOP) + ANSWER_OPENERS
        }
        self.special: frozenset[int] = frozenset(self.ids.values())
        self.answer_prefix = [self.ids[T_MODEL], self.ids[T_TEXT]]
        self.digit_ids = np.array([self._tok.str_to_id[str(d)] for d in range(10)], dtype=np.int32)

    def encode(self, text: str) -> List[int]:
        return self._tok.encode_ids(text)

    def decode(self, ids: Sequence[int]) -> str:
        return self._tok.decode(ids)

    def call_header(self, name: str) -> List[int]:
        return [self.ids[T_MODEL]] + self.encode(name) + [self.ids[T_CALL]]

    def name_trie(self, tools: Sequence[dict]) -> NameTrie:
        return NameTrie(self, [t["function"]["name"] for t in tools])

    def prompt(self, messages: Sequence[dict], template_kwargs: Optional[dict] = None) -> Tuple[List[int], bool]:
        kw = dict(template_kwargs or {})
        base = [self._tok.str_to_id["hello"]]
        if kw.get("enable_thinking") is False:
            return base + self.answer_prefix, True
        return base, False

    def tool_prompt(
        self,
        messages: Sequence[dict],
        tools: Sequence[dict],
        template_kwargs: Optional[dict] = None,
        call: Optional[str] = None,
    ) -> Tuple[List[int], str, Any]:
        kw = dict(template_kwargs or {})
        base = [self._tok.str_to_id["hello"]]
        if call is None:
            return base, "free", []
        if kw.get("enable_thinking") is False:
            if call:
                return base + self.call_header(call), "call", []
            trie = self.name_trie(tools)
            return base + [self.ids[T_MODEL]], "head", trie.allowed(trie.root)
        return base + [self.ids[T_MODEL], self.ids[T_THINKING]], "reasoning", []


class _FakeInk2Engine:
    """Deterministic mock for ``Ink2Engine`` supporting logits, drafting bursts, and exact truncate."""

    def __init__(
        self,
        fmt: _FakeInk2Formatter,
        *,
        logits_fn: Optional[Callable[[int, List[int]], np.ndarray]] = None,
        script: Optional[List[int]] = None,
        draft_bursts: Optional[List[Tuple[List[int], int]]] = None,
        drafting: bool = False,
        max_ctx: int = 4096,
    ) -> None:
        import threading

        self.fmt = fmt
        self.vocab = fmt.tok.vocab_size
        self.max_ctx = int(max_ctx)
        self.fed: List[int] = []
        self.last_logits: Optional[np.ndarray] = None
        self.drafting = bool(drafting)
        self.draft_mode = "auto" if drafting else "off"
        self.draft_depth = 3 if drafting else 0
        self.copying = False
        self.device_greedy = False
        self.vision = None
        self.last_vision: dict = {}
        self._cancel = threading.Event()
        self.native = SimpleNamespace(rollback=64)

        self._logits_fn = logits_fn
        self._script = list(script or [fmt.ids[T_STOP]])
        self._pos = 0
        self._draft_bursts = list(draft_bursts or [])
        self._proposed = 0
        self._accepted = 0
        self.truncate_calls: List[int] = []
        self.step_calls: List[int] = []

    def reset(self) -> None:
        self.fed = []
        self.last_logits = None

    def cancel(self) -> None:
        self._cancel.set()

    def can_draft(self) -> bool:
        return self.drafting and len(self.fed) + 1 + self.draft_depth <= self.max_ctx

    def can_spec(self) -> bool:
        return self.can_draft()

    def draft_stats(self) -> dict:
        return {"proposed": self._proposed, "accepted": self._accepted}

    def _produce_logits(self) -> np.ndarray:
        if self._logits_fn is not None:
            lg = self._logits_fn(self._pos, list(self.fed))
            self._pos += 1
            return lg
        lg = np.full(self.vocab, -10.0, dtype=np.float32)
        tok = self._script[self._pos] if self._pos < len(self._script) else self.fmt.ids[T_STOP]
        self._pos += 1
        lg[int(tok)] = 20.0
        return lg

    def read_prompt(self, ids: Sequence[int]) -> Tuple[np.ndarray, int]:
        self.fed = [int(x) for x in ids]
        self.last_logits = self._produce_logits()
        return self.last_logits, 0

    def step(self, token: int) -> np.ndarray:
        self.step_calls.append(int(token))
        self.fed.append(int(token))
        self.last_logits = self._produce_logits()
        return self.last_logits

    def spec_step(self, anchor: int, pick: Any = None) -> Tuple[List[int], int]:
        if self._draft_bursts:
            accepted, nxt = self._draft_bursts.pop(0)
        else:
            accepted, nxt = [], int(np.argmax(self._produce_logits()))
        self.fed.append(int(anchor))
        self.fed.extend(int(a) for a in accepted)
        self._proposed += len(accepted)
        self._accepted += len(accepted)
        self.last_logits = None
        return [int(a) for a in accepted], int(nxt)

    def truncate(self, n: int) -> None:
        self.truncate_calls.append(int(n))
        del self.fed[int(n) :]
        self.last_logits = None


# =====================================================================================================================
# 1. Canonical 7-Stage TokenPipeline Tests & consume_batch Timing Independence
# =====================================================================================================================
class TokenPipelineTests(unittest.TestCase):
    def test_canonical_7_stage_order_exact_sequence(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)
        stream = dialect.create_output_stream(
            PreparedTurn(prompt_ids=np.array([2], dtype=np.int32), in_reasoning=False),
            ChatParams(messages=[]),
            eos_ids=fmt.eos_ids,
        )
        stages_seen: List[Tuple[str, int]] = []
        emitted: List[Tuple[str, Any]] = []
        pipe = TokenPipeline(
            stream=stream,
            emit=lambda k, v: emitted.append((k, v)),
            max_tokens=16,
            eos_ids=fmt.eos_ids,
            stop_filter=StopFilter(["STOP"]),
            dialect=dialect,
            on_stage_hook=lambda stage, tid: stages_seen.append((stage, tid)),
        )

        tok_hello = fmt.tok.str_to_id["hello"]
        dec = pipe.consume(tok_hello)
        self.assertEqual(dec.action, TokenAction.CONTINUE)
        self.assertEqual(
            [s for s, _ in stages_seen],
            ["suppress", "decode", "stop", "single_tool", "loopguard", "budget", "emit"],
        )
        self.assertEqual(emitted, [("content", "hello")])

    def test_stage_precedence_suppress_stop_single_tool_loop_budget_emit(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]

        # 1. Cancel in Stage 1 skips stages 2..7 and does not grow gen_len
        stream_c = dialect.create_output_stream(
            PreparedTurn(prompt_ids=np.array([2], dtype=np.int32), in_reasoning=False),
            ChatParams(messages=[]),
            eos_ids=fmt.eos_ids,
        )
        stages_c: List[str] = []
        pipe_c = TokenPipeline(
            stream=stream_c,
            emit=lambda k, v: None,
            max_tokens=10,
            eos_ids=fmt.eos_ids,
            cancel_check=lambda: True,
            on_stage_hook=lambda s, _: stages_c.append(s),
        )
        dec_c = pipe_c.consume(fmt.tok.str_to_id["hello"])
        self.assertEqual(dec_c.action, TokenAction.STOP_DROP)
        self.assertEqual(dec_c.finish, "cancelled")
        self.assertEqual(stages_c, ["suppress"])
        self.assertEqual(pipe_c.gen_len, 0)

        # 2. Stage 3 StopFilter cuts cleanly before stop string and suppresses LoopWatch
        stream_s = dialect.create_output_stream(
            PreparedTurn(prompt_ids=np.array([2], dtype=np.int32), in_reasoning=False),
            ChatParams(messages=[]),
            eos_ids=fmt.eos_ids,
        )
        emitted_s: List[Tuple[str, Any]] = []
        pipe_s = TokenPipeline(
            stream=stream_s,
            emit=lambda k, v: emitted_s.append((k, v)),
            max_tokens=10,
            eos_ids=fmt.eos_ids,
            stop_filter=StopFilter(["STOP"]),
        )
        self.assertEqual(pipe_s.consume(fmt.tok.str_to_id["hello"]).action, TokenAction.CONTINUE)
        dec_stop = pipe_s.consume(fmt.tok.str_to_id["STOP"])
        self.assertEqual(dec_stop.action, TokenAction.STOP_KEEP)
        self.assertEqual(dec_stop.finish, "stop")
        self.assertEqual(dec_stop.stop_sequence, "STOP")
        self.assertEqual("".join(v for k, v in emitted_s if k == "content"), "hello")

        # 3. Stage 4 single-tool stop with parallel_tool_calls=False & Stage 7 required-tool buffering
        stream_t = dialect.create_output_stream(
            PreparedTurn(prompt_ids=np.array([2], dtype=np.int32), in_reasoning=False),
            ChatParams(messages=[], tools=tools),
            eos_ids=fmt.eos_ids,
        )
        emitted_t: List[Tuple[str, Any]] = []
        pipe_t = TokenPipeline(
            stream=stream_t,
            emit=lambda k, v: emitted_t.append((k, v)),
            max_tokens=64,
            eos_ids=fmt.eos_ids,
            tool_filter=dialect.create_tool_filter(ChatParams(messages=[], tools=tools)),
            parallel_tool_calls=False,
            buffer_answer_for_required_tool=True,
        )
        call_ids = fmt.tok.encode_ids(
            'hello<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>'
            '<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>\n</tool_call>'
        )
        stop_at = None
        for idx, tid in enumerate(call_ids):
            dec = pipe_t.consume(tid)
            if dec.action == TokenAction.STOP_KEEP:
                stop_at = idx
                break
        self.assertIsNotNone(stop_at)
        self.assertLess(stop_at, len(call_ids) - 1)
        self.assertEqual(pipe_t.tool_calls, 1)
        # Buffered "hello" was released right before the first tool_call
        self.assertEqual([k for k, _ in emitted_t], ["content", "tool_call"])
        self.assertEqual(emitted_t[0][1], "hello")
        self.assertEqual(emitted_t[1][1], {"name": "get_weather", "arguments": {"city": "Tokyo"}})

    def test_consume_batch_loopwatch_timing_independence_across_chunk_sizes(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)
        tok_a, tok_b = fmt.tok.str_to_id["a"], fmt.tok.str_to_id["b"]
        # Repeating period-2 inside thinking: triggers at RUN_REASONING + PERIOD_MAX = 272
        full_seq = np.array([tok_a, tok_b] * 180, dtype=np.int32)

        results: List[Tuple[List[int], str, int]] = []
        for chunk_sz in (1, 3, 7, 64, len(full_seq)):
            stream = dialect.create_output_stream(
                PreparedTurn(prompt_ids=np.array([2], dtype=np.int32), in_reasoning=True),
                ChatParams(messages=[]),
                eos_ids=fmt.eos_ids,
            )
            watch = loopguard.LoopWatch(fmt.think_end, fmt.digit_ids, True, budget=0, loops=True)
            ev: List[Tuple[str, Any]] = []
            pipe = TokenPipeline(
                stream=stream,
                emit=lambda k, v, out=ev: out.append((k, v)),
                max_tokens=500,
                eos_ids=fmt.eos_ids,
                loop_watch=watch,
            )
            dec = TokenDecision(TokenAction.CONTINUE)
            for end in range(chunk_sz, len(full_seq) + chunk_sz, chunk_sz):
                dec = pipe.consume_batch(full_seq[: min(end, len(full_seq))])
                if dec.action != TokenAction.CONTINUE:
                    break
            self.assertEqual(dec.action, TokenAction.LOOP_BRIDGE)
            assert dec.loop_hit is not None
            results.append((pipe.generated_ids.tolist(), "".join(v for _, v in ev), int(dec.loop_hit.at)))

        # Every chunking cadence produces IDENTICAL tokens, IDENTICAL text, and IDENTICAL cut_at!
        for r in results[1:]:
            self.assertEqual(r, results[0])
        self.assertEqual(results[0][2], loopguard.RUN_REASONING + loopguard.PERIOD_MAX)
        self.assertEqual(len(results[0][0]), results[0][2])

    def test_consume_batch_clamps_hit_at_to_gen_len_and_earlier_eos_supersedes_loop(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)

        # 1. hit.at behind already-consumed gen_len -> clamped to gen_len (never rewinds emitted text)
        class _LagWatch:
            def __init__(self) -> None:
                self.fired = False

            def check(self, ids: np.ndarray) -> Optional[loopguard.LoopHit]:
                if not self.fired and len(ids) >= 6:
                    self.fired = True
                    return loopguard.LoopHit(where="reasoning", kind="repeat", at=3, period=2)
                return None

        stream = dialect.create_output_stream(
            PreparedTurn(prompt_ids=np.array([2], dtype=np.int32), in_reasoning=True),
            ChatParams(messages=[]),
            eos_ids=fmt.eos_ids,
        )
        pipe = TokenPipeline(
            stream=stream, emit=lambda k, v: None, max_tokens=20, eos_ids=fmt.eos_ids, loop_watch=_LagWatch()
        )
        tok_a = fmt.tok.str_to_id["a"]
        self.assertEqual(pipe.consume_batch(np.array([tok_a] * 5, dtype=np.int32)).action, TokenAction.CONTINUE)
        self.assertEqual(pipe.gen_len, 5)
        dec = pipe.consume_batch(np.array([tok_a] * 8, dtype=np.int32))
        self.assertEqual(dec.action, TokenAction.LOOP_BRIDGE)
        self.assertEqual(pipe.gen_len, 5)  # max(5, 3) == 5

        # 2. Earlier EOS at index 1 supersedes a loop hit reported at index 4
        class _LateLoopWatch:
            def check(self, ids: np.ndarray) -> Optional[loopguard.LoopHit]:
                return loopguard.LoopHit(where="reasoning", kind="repeat", at=4, period=1)

        stream2 = dialect.create_output_stream(
            PreparedTurn(prompt_ids=np.array([2], dtype=np.int32), in_reasoning=True),
            ChatParams(messages=[]),
            eos_ids=fmt.eos_ids,
        )
        pipe2 = TokenPipeline(
            stream=stream2, emit=lambda k, v: None, max_tokens=20, eos_ids=fmt.eos_ids, loop_watch=_LateLoopWatch()
        )
        dec2 = pipe2.consume_batch(np.array([tok_a, fmt.im_end, tok_a, tok_a, tok_a], dtype=np.int32))
        self.assertEqual(dec2.action, TokenAction.STOP_KEEP)
        self.assertEqual(dec2.finish, "stop")
        self.assertEqual(pipe2.gen_len, 2)
        self.assertIsNone(pipe2.loop_hit)


# =====================================================================================================================
# 2. TurnOrchestrator S0..S12 State Machine Tests (Batch-Poll & Token-Step)
# =====================================================================================================================
class TurnOrchestratorBatchPollTests(unittest.TestCase):
    def test_free_answer_and_thinking_to_answer_transitions(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)

        # Case A: Non-thinking free answer -> S0 -> S1 -> S5 -> S10 -> S11 -> S12
        eng_free = _FakeBatchEngine(
            fmt,
            stages=[([fmt.tok.str_to_id["hello"], fmt.tok.str_to_id["world"], fmt.im_end], "stop")],
            parallel_stats={"queue_ms": 4.2, "ms_passes": 3, "parallel_avg": 2.0},
        )
        orch_free = TurnOrchestrator(
            LibYsknEngineAdapter(eng_free),
            dialect,
            draft_policy=NativeBatchDraftPolicy(),
            min_output_room=16,
        )
        ev_free: List[Tuple[str, Any]] = []
        usage_free = orch_free.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=32, template_kwargs={"enable_thinking": False}),
            lambda k, v: ev_free.append((k, v)),
        )
        self.assertEqual(
            orch_free.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S5_ANSWER_FREE,
                TurnState.S10_FLUSH,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        self.assertEqual("".join(v for k, v in ev_free if k == "content"), "helloworld")
        self.assertEqual(usage_free.finish, "stop")
        self.assertEqual(usage_free.completion_tokens, 3)
        self.assertEqual(usage_free.reasoning_tokens, 0)
        self.assertAlmostEqual(usage_free.queue_ms or 0.0, 4.2, places=3)
        self.assertAlmostEqual(usage_free.parallel_avg or 0.0, 2.0, places=3)

        # Case B: Thinking -> natural </think> -> answer -> S0 -> S1 -> S3 -> S5 -> S10 -> S11 -> S12
        eng_th = _FakeBatchEngine(
            fmt,
            stages=[
                ([fmt.tok.str_to_id["a"], fmt.tok.str_to_id["b"], fmt.think_end, fmt.tok.str_to_id["ok"], fmt.im_end], "stop")
            ],
            poll_chunk=1,
        )
        orch_th = TurnOrchestrator(LibYsknEngineAdapter(eng_th), dialect, min_output_room=16)
        ev_th: List[Tuple[str, Any]] = []
        usage_th = orch_th.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=32),
            lambda k, v: ev_th.append((k, v)),
        )
        self.assertEqual(
            orch_th.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S3_THINK_FREE,
                TurnState.S5_ANSWER_FREE,
                TurnState.S10_FLUSH,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        self.assertEqual("".join(v for k, v in ev_th if k == "reasoning"), "ab")
        self.assertEqual("".join(v for k, v in ev_th if k == "content"), "ok")
        self.assertEqual(usage_th.reasoning_tokens, 2)
        self.assertEqual(usage_th.completion_tokens, 5)
        self.assertEqual(usage_th.finish, "stop")

    def test_loopguard_bridge_and_thinking_budget_bridge_reprefill(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)

        # Case A: LoopGuard inside thinking -> S3 -> S4_THINK_BRIDGE -> S5_ANSWER_FREE -> S10 -> S11 -> S12
        tok_a, tok_b = fmt.tok.str_to_id["a"], fmt.tok.str_to_id["b"]
        loop_stage1 = [tok_a, tok_b] * 160
        ans_stage2 = [fmt.tok.str_to_id["done"], fmt.im_end]
        eng_lg = _FakeBatchEngine(fmt, stages=[(loop_stage1, "length"), (ans_stage2, "stop")], poll_chunk=8)
        orch_lg = TurnOrchestrator(LibYsknEngineAdapter(eng_lg), dialect, min_output_room=16)
        ev_lg: List[Tuple[str, Any]] = []
        usage_lg = orch_lg.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=400),
            lambda k, v: ev_lg.append((k, v)),
        )
        self.assertEqual(
            orch_lg.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S3_THINK_FREE,
                TurnState.S4_THINK_BRIDGE,
                TurnState.S5_ANSWER_FREE,
                TurnState.S10_FLUSH,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        self.assertIn(loopguard.NOTICE, "".join(v for k, v in ev_lg if k == "reasoning"))
        self.assertEqual("".join(v for k, v in ev_lg if k == "content"), "done")
        self.assertIsNotNone(usage_lg.loop_guard)
        assert usage_lg.loop_guard is not None
        self.assertEqual(usage_lg.loop_guard["where"], "reasoning")
        self.assertEqual(usage_lg.loop_guard["answer_tokens"], 2)
        self.assertEqual(usage_lg.finish, "stop")

        # Case B: thinking_budget bridge -> emits BUDGET_NOTICE + stage 2 answer
        eng_tb = _FakeBatchEngine(
            fmt,
            stages=[([tok_a, tok_b, tok_a, tok_b], "length"), ([fmt.tok.str_to_id["yes"], fmt.im_end], "stop")],
            poll_chunk=2,
        )
        orch_tb = TurnOrchestrator(LibYsknEngineAdapter(eng_tb), dialect, min_output_room=16)
        ev_tb: List[Tuple[str, Any]] = []
        usage_tb = orch_tb.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=64, thinking_budget=3),
            lambda k, v: ev_tb.append((k, v)),
        )
        self.assertIn(TurnState.S4_THINK_BRIDGE, orch_tb.last_trace)
        self.assertIn(loopguard.BUDGET_NOTICE, "".join(v for k, v in ev_tb if k == "reasoning"))
        self.assertEqual("".join(v for k, v in ev_tb if k == "content"), "yes")
        self.assertEqual(usage_tb.finish, "stop")

    def test_constrained_json_and_end_logits_hook(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)
        json_tokens = fmt.tok.encode_ids('{"ok":1}') + [fmt.im_end]

        eng = _FakeBatchEngine(
            fmt,
            stages=[([fmt.tok.str_to_id["a"], fmt.think_end], "stop")],
            logits_script=json_tokens,
        )
        orch = TurnOrchestrator(LibYsknEngineAdapter(eng), dialect, min_output_room=16)
        ev: List[Tuple[str, Any]] = []
        usage = orch.run(
            ChatParams(
                messages=[{"role": "user", "content": "json"}],
                max_tokens=32,
                temperature=0.0,
                response_format={"type": "json_object"},
            ),
            lambda k, v: ev.append((k, v)),
        )
        self.assertEqual(
            orch.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S3_THINK_FREE,
                TurnState.S6_CONSTRAINED,
                TurnState.S10_FLUSH,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        self.assertEqual("".join(v for k, v in ev if k == "reasoning"), "a")
        content = "".join(v for k, v in ev if k == "content")
        self.assertEqual(json.loads(content), {"ok": 1})
        self.assertEqual(usage.finish, "stop")
        self.assertEqual(eng.end_logits_calls, 1)

    def test_gemma4_step0_think_start_and_gemma4_loop_watch_and_tool_call(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=True)
        dialect = Gemma4Dialect(fmt, eos_ids=fmt.eos_ids)

        # Case A: Gemma 4 step-0 think_start inside S6_CONSTRAINED -> S3_THINK_FREE -> S6_CONSTRAINED
        json_tokens = fmt.tok.encode_ids('{"ok":1}') + [fmt.im_end]
        # First logits pick `<|channel>` (step 0), then thinking runs via generate_batch, then JSON logits run!
        eng = _FakeBatchEngine(
            fmt,
            stages=[([fmt.tok.str_to_id["thought\n"], fmt.tok.str_to_id["hello"], fmt.think_end], "stop")],
            logits_script=[fmt.think_start] + json_tokens,
            poll_chunk=1,
        )
        orch = TurnOrchestrator(LibYsknEngineAdapter(eng), dialect, min_output_room=16)
        ev: List[Tuple[str, Any]] = []
        usage = orch.run(
            ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=64,
                temperature=0.0,
                template_kwargs={"enable_thinking": True},
                response_format={"type": "json_object"},
            ),
            lambda k, v: ev.append((k, v)),
        )
        self.assertEqual(
            orch.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S6_CONSTRAINED,
                TurnState.S3_THINK_FREE,
                TurnState.S6_CONSTRAINED,
                TurnState.S10_FLUSH,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        # "thought\n" header stripped cleanly from Gemma 4 reasoning!
        self.assertEqual("".join(v for k, v in ev if k == "reasoning"), "hello")
        self.assertEqual(json.loads("".join(v for k, v in ev if k == "content")), {"ok": 1})
        self.assertEqual(usage.finish, "stop")
        self.assertGreaterEqual(eng.end_logits_calls, 1)

        # Case B: _Gemma4LoopWatch activates budget right after <|channel>
        w = _Gemma4LoopWatch(fmt.think_start, fmt.think_end, fmt.digit_ids, budget=3, loops=True)
        tok_a = fmt.tok.str_to_id["a"]
        self.assertIsNone(w.check(np.array([tok_a, fmt.think_start, tok_a, tok_a], dtype=np.int32)))
        hit = w.check(np.array([tok_a, fmt.think_start, tok_a, tok_a, tok_a], dtype=np.int32))
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual((hit.where, hit.kind, hit.at), ("reasoning", "budget", 5))

        # Case C: Gemma 4 tool call parsing <|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        g4_call_ids = fmt.tok.encode_ids('<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>') + [fmt.im_end]
        eng_t = _FakeBatchEngine(fmt, stages=[(g4_call_ids, "stop")])
        orch_t = TurnOrchestrator(LibYsknEngineAdapter(eng_t), dialect, min_output_room=16)
        ev_t: List[Tuple[str, Any]] = []
        usage_t = orch_t.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=64,
                tools=tools,
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev_t.append((k, v)),
        )
        self.assertEqual([v for k, v in ev_t if k == "tool_call"], [{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
        self.assertEqual(usage_t.tool_calls, 1)
        self.assertEqual(usage_t.finish, "tool_calls")

    def test_tool_choice_required_fallback_and_zero_logits_preservation(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ]
        # Stage 1 skips tool call (writes "hello"), S7_TOOL_FALLBACK enforces valid JSON tool call
        fb_ids = fmt.tok.encode_ids('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>') + [
            fmt.im_end
        ]
        eng_fb = _FakeBatchEngine(
            fmt,
            stages=[([fmt.tok.str_to_id["hello"], fmt.im_end], "stop")],
            logits_script=fb_ids,
        )
        orch_fb = TurnOrchestrator(LibYsknEngineAdapter(eng_fb), dialect, min_output_room=16)
        ev_fb: List[Tuple[str, Any]] = []
        usage_fb = orch_fb.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=128,
                temperature=0.0,
                tools=tools,
                tool_choice="required",
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev_fb.append((k, v)),
        )
        self.assertEqual(
            orch_fb.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S5_ANSWER_FREE,
                TurnState.S10_FLUSH,
                TurnState.S7_TOOL_FALLBACK,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        # Buffered plain text "hello" discarded; enforced tool call emitted!
        self.assertEqual([v for k, v in ev_fb if k == "content"], [])
        self.assertEqual([v for k, v in ev_fb if k == "tool_call"], [{"name": "get_weather", "arguments": {"city": "Tokyo"}}])
        self.assertEqual(usage_fb.tool_calls, 1)
        self.assertEqual(usage_fb.finish, "tool_calls")
        self.assertEqual(eng_fb.end_logits_calls, 1)

        # All-zero dummy logits in S7 -> keeps buffered plain text
        eng_z = _FakeBatchEngine(
            fmt,
            stages=[([fmt.tok.str_to_id["hello"], fmt.im_end], "stop")],
            zero_logits=True,
        )
        orch_z = TurnOrchestrator(LibYsknEngineAdapter(eng_z), dialect, min_output_room=16)
        ev_z: List[Tuple[str, Any]] = []
        usage_z = orch_z.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=128,
                temperature=0.0,
                tools=tools,
                tool_choice="required",
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev_z.append((k, v)),
        )
        self.assertIn(TurnState.S7_TOOL_FALLBACK, orch_z.last_trace)
        self.assertEqual("".join(v for k, v in ev_z if k == "content"), "hello")
        self.assertEqual(usage_z.tool_calls, 0)
        self.assertEqual(usage_z.finish, "stop")
        self.assertEqual(eng_z.end_logits_calls, 1)

    def test_finally_visual_unload_and_end_logits_on_exception(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)
        json_tokens = fmt.tok.encode_ids('{"ok":1}') + [fmt.im_end]

        eng = _FakeBatchEngine(fmt, logits_script=json_tokens, fail_on_step_logits=True)
        eng.vision_loaded = True
        vis_cfg = SimpleNamespace(auto_unload=True)
        orch = TurnOrchestrator(
            LibYsknEngineAdapter(eng),
            dialect,
            vision=vis_cfg,
            min_output_room=16,
        )
        prep = PreparedTurn(
            prompt_ids=np.array([fmt.im_start, fmt.tok.str_to_id["hello"]], dtype=np.int32),
            in_reasoning=False,
            visual={"dummy": True},
        )
        with self.assertRaisesRegex(RuntimeError, "injected step_logits failure"):
            orch.run(
                ChatParams(
                    messages=[{"role": "user", "content": "img"}],
                    max_tokens=32,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                ),
                lambda k, v: None,
                prepared=prep,
            )
        # finally: guaranteed visual_context exit, vision auto_unload, AND end_logits()!
        self.assertEqual(eng.visual_entered, 1)
        self.assertEqual(eng.visual_exited, 1)
        self.assertEqual(eng.vision_unloaded, 1)
        self.assertFalse(eng.vision_loaded)
        self.assertEqual(eng.end_logits_calls, 1)


# =====================================================================================================================
# 3. Token-Step Orchestrator Tests (Qwen4 & Inkling-2: Rollback, Inline Trie, DROP/END, Cancel)
# =====================================================================================================================
class TurnOrchestratorTokenStepTests(unittest.TestCase):
    def test_qwen4_rollback_exact_truncate_and_single_tool_stop(self) -> None:
        fmt = _FakeQwen4Formatter()
        dialect = Qwen4Dialect(fmt)
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]

        call_body = fmt.tok.tokenize_segment("\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n")
        # Prefill emits <tool_call>, then a single draft burst emits call_body + </tool_call> + trailing tokens
        trailing = [fmt.tok.str_to_id["hello"], fmt.tok.str_to_id["world"]]
        burst = call_body + [fmt.tool_call_close] + trailing
        eng = _FakeQwen4Engine(
            fmt,
            script=[fmt.tool_call_open],
            draft_bursts=[burst],
            draft_block_size=len(burst),
        )
        adapter = Qwen4EngineAdapter(eng)
        pol = AdaptiveCostDraftPolicy("on", draft_block_size=len(burst))
        orch = TurnOrchestrator(
            adapter,
            dialect,
            draft_policy=pol,
            full_vocab_sampling=True,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev: List[Tuple[str, Any]] = []
        usage = orch.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=64,
                temperature=0.0,
                tools=tools,
                parallel_tool_calls=False,
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev.append((k, v)),
        )
        self.assertIn(TurnState.S9_ROLLBACK_SYNC, orch.last_trace)
        self.assertEqual(usage.tool_calls, 1)
        self.assertEqual(usage.finish, "tool_calls")
        self.assertEqual(ev, [("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})])
        # Exact truncate: prompt(3) + anchor(1) + len(call_body) (stopped at </tool_call>, trailing dropped!)
        expected_trunc = 3 + 1 + len(call_body)
        self.assertEqual(eng.truncate_calls, [expected_trunc])
        self.assertEqual(len(eng.fed_ids), expected_trunc)

    def test_qwen4_thinking_budget_and_loopguard_bridge_with_reset_fallback(self) -> None:
        fmt = _FakeQwen4Formatter()
        dialect = Qwen4Dialect(fmt)
        tok_a, tok_b = fmt.tok.str_to_id["a"], fmt.tok.str_to_id["b"]

        # Case A: Qwen4 live inline thinking_budget bridge (</think> injected directly!)
        # Index 2 (tok_a) is the model's discarded thinking continuation superseded by forced </think>.
        eng_tb = _FakeQwen4Engine(
            fmt,
            script=[tok_a, tok_b, tok_a, fmt.tok.str_to_id["ok"], fmt.im_end],
            supports_draft=False,
        )
        orch_tb = TurnOrchestrator(
            Qwen4EngineAdapter(eng_tb),
            dialect,
            full_vocab_sampling=True,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev_tb: List[Tuple[str, Any]] = []
        usage_tb = orch_tb.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=32, temperature=0.0, thinking_budget=2),
            lambda k, v: ev_tb.append((k, v)),
        )
        self.assertEqual(
            orch_tb.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S2_PREFILL,
                TurnState.S3_THINK_FREE,
                TurnState.S4_THINK_BRIDGE,
                TurnState.S5_ANSWER_FREE,
                TurnState.S10_FLUSH,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        self.assertEqual("".join(v for k, v in ev_tb if k == "reasoning"), "ab")
        self.assertEqual("".join(v for k, v in ev_tb if k == "content"), "ok")
        self.assertEqual(usage_tb.finish, "stop")

        # Case B: Qwen4 LoopGuard mid-burst + truncate() returning False (reset fallback re-prefills!)
        n_loop = loopguard.RUN_REASONING + loopguard.PERIOD_MAX
        loop_tokens = [tok_a, tok_b] * (n_loop // 2)
        # First token is loop_tokens[0]; burst has the rest + extra tail so rollback triggers!
        burst = loop_tokens[1:] + [tok_a, tok_b]
        eng_lg = _FakeQwen4Engine(
            fmt,
            script=[loop_tokens[0], fmt.tok.str_to_id["done"], fmt.im_end],
            draft_bursts=[burst],
            truncate_succeeds=False,
            draft_block_size=len(burst),
        )
        orch_lg = TurnOrchestrator(
            Qwen4EngineAdapter(eng_lg),
            dialect,
            draft_policy=AdaptiveCostDraftPolicy("on", draft_block_size=len(burst)),
            full_vocab_sampling=True,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev_lg: List[Tuple[str, Any]] = []
        usage_lg = orch_lg.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=400, temperature=0.0),
            lambda k, v: ev_lg.append((k, v)),
        )
        self.assertIn(TurnState.S9_ROLLBACK_SYNC, orch_lg.last_trace)
        self.assertIn(TurnState.S4_THINK_BRIDGE, orch_lg.last_trace)
        self.assertIn(loopguard.NOTICE, "".join(v for k, v in ev_lg if k == "reasoning"))
        self.assertEqual("".join(v for k, v in ev_lg if k == "content"), "done")
        # Second prefill happened because truncate returned False!
        self.assertEqual(len(eng_lg.prefill_calls), 2)
        self.assertEqual(int(eng_lg.prefill_calls[1][-1]), fmt.think_end)
        self.assertEqual(usage_lg.finish, "stop")

    def test_qwen4_required_tool_fallback_xml_grammar(self) -> None:
        fmt = _FakeQwen4Formatter()
        dialect = Qwen4Dialect(fmt)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            }
        ]
        xml_inner = fmt.tok.tokenize_segment("\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n")
        eng = _FakeQwen4Engine(
            fmt,
            script=[fmt.tok.str_to_id["hello"], fmt.im_end],
            logits_script=xml_inner + [fmt.tool_call_close],
            supports_draft=False,
        )
        orch = TurnOrchestrator(
            Qwen4EngineAdapter(eng),
            dialect,
            full_vocab_sampling=True,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev: List[Tuple[str, Any]] = []
        usage = orch.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=128,
                temperature=0.0,
                tools=tools,
                tool_choice="required",
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev.append((k, v)),
        )
        self.assertIn(TurnState.S7_TOOL_FALLBACK, orch.last_trace)
        self.assertEqual(ev, [("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})])
        self.assertEqual(usage.tool_calls, 1)
        self.assertEqual(usage.finish, "tool_calls")
        self.assertEqual(eng.end_logits_calls, 1)

    def test_ink2_inline_trie_forced_stop_and_drop_paths(self) -> None:
        fmt = _FakeInk2Formatter()
        dialect = Inkling2Dialect(fmt, mode="pack")
        tools = [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}},
        ]

        # Case A: start_mode="head" -> initial NameTrie AllowSet constraint -> forced T_STOP after call!
        # Model prefers "hello" (forbidden by NameTrie!) over "get_weather" at step 0,
        # so NameTrie mask MUST force "get_weather", then T_CALL, then JSON body, then T_END -> forced T_STOP!
        tok_hello = fmt.tok.str_to_id["hello"]
        tok_gw = fmt.tok.str_to_id["get_weather"]
        tok_body = fmt.tok.str_to_id['{"name":"get_weather","args":{"city":"Tokyo"}}']
        t_call = fmt.ids[T_CALL]
        t_end = fmt.ids[T_END]
        t_stop = fmt.ids[T_STOP]
        t_model = fmt.ids[T_MODEL]

        def logits_trie_ok(pos: int, _fed: List[int]) -> np.ndarray:
            lg = np.full(fmt.tok.vocab_size, -10.0, dtype=np.float32)
            if pos == 0:
                lg[tok_hello] = 100.0   # disallowed by NameTrie!
                lg[tok_gw] = 5.0        # allowed by NameTrie!
            elif pos == 1:
                lg[tok_hello] = 100.0   # disallowed!
                lg[t_call] = 5.0        # allowed end of name!
            elif pos == 2:
                lg[tok_body] = 20.0
            elif pos == 3:
                lg[t_end] = 20.0
            else:
                lg[tok_hello] = 20.0    # would keep going if T_STOP were not forced!
            return lg

        eng_ok = _FakeInk2Engine(fmt, logits_fn=logits_trie_ok)
        orch_ok = TurnOrchestrator(
            Ink2WinEngineAdapter(eng_ok, stop_ids=(t_stop,)),
            dialect,
            draft_policy=Ink2GovernorDraftPolicy(),
            full_vocab_sampling=True,
            sampler_draw_mode="block_sum",
            supports_response_format=False,
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev_ok: List[Tuple[str, Any]] = []
        usage_ok = orch_ok.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=32,
                temperature=0.0,
                tools=tools,
                tool_choice="required",
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev_ok.append((k, v)),
        )
        self.assertIn(TurnState.S8_TOOL_INLINE_CONSTRAINED, orch_ok.last_trace)
        self.assertIn(TurnState.S5_ANSWER_FREE, orch_ok.last_trace)
        self.assertEqual(ev_ok, [("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})])
        self.assertEqual(usage_ok.tool_calls, 1)
        self.assertEqual(usage_ok.finish, "tool_calls")
        # 5 tokens: get_weather, T_CALL, body, T_END, forced T_STOP
        self.assertEqual(usage_ok.completion_tokens, 5)

        # Case B: Malformed call -> more_stage="end" -> picks T_MODEL -> more_stage="head" -> non-name -> DROP!
        tok_bad = fmt.tok.str_to_id['{"broken":']
        t_text = fmt.ids[T_TEXT]

        def logits_drop(pos: int, _fed: List[int]) -> np.ndarray:
            lg = np.full(fmt.tok.vocab_size, -10.0, dtype=np.float32)
            if pos == 0:
                lg[tok_gw] = 10.0
            elif pos == 1:
                lg[t_call] = 10.0
            elif pos == 2:
                lg[tok_bad] = 10.0
            elif pos == 3:
                lg[t_end] = 10.0
            elif pos == 4:
                lg[t_model] = 10.0     # Allowed in {T_MODEL, T_STOP}
            elif pos == 5:
                lg[t_text] = 50.0      # Special token not in trie.root -> triggers DROP!
            else:
                lg[t_stop] = 10.0
            return lg

        eng_drop = _FakeInk2Engine(fmt, logits_fn=logits_drop)
        orch_drop = TurnOrchestrator(
            Ink2WinEngineAdapter(eng_drop, stop_ids=(t_stop,)),
            dialect,
            full_vocab_sampling=True,
            sampler_draw_mode="block_sum",
            supports_response_format=False,
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev_drop: List[Tuple[str, Any]] = []
        usage_drop = orch_drop.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=32,
                temperature=0.0,
                tools=tools,
                tool_choice="required",
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev_drop.append((k, v)),
        )
        # Dropped token T_TEXT is NOT counted in completion_tokens (only 5 tokens: gw, T_CALL, bad, T_END, T_MODEL)
        self.assertEqual(usage_drop.completion_tokens, 5)
        self.assertEqual(usage_drop.finish, "stop")
        self.assertEqual(usage_drop.tool_calls, 0)
        self.assertEqual("".join(v for k, v in ev_drop if k == "content"), '{"broken":')

    def test_ink2_block_stream_shared_pack_vs_hf_semantics_and_thinking_budget(self) -> None:
        fmt = _FakeInk2Formatter()
        t_model = fmt.ids[T_MODEL]
        t_think = fmt.ids[T_THINKING]
        t_text = fmt.ids[T_TEXT]
        t_call = fmt.ids[T_CALL]
        t_end = fmt.ids[T_END]
        t_stop = fmt.ids[T_STOP]
        tok_gw = fmt.tok.str_to_id["get_weather"]
        tok_bad = fmt.tok.str_to_id['{"broken":']
        tok_no_name = fmt.tok.str_to_id['{"city":"Osaka"}']

        # 1. Shared header name fallback works in BOTH pack and hf modes
        seq_hdr = [t_model, tok_gw, t_call, tok_no_name, t_end, t_stop]
        for mode in ("pack", "hf"):
            st = Inkling2BlockStream(fmt, mode=mode, hidden_ids=(t_stop,), tools=True)
            evs = st.feed(seq_hdr, final=True)
            self.assertEqual(evs, [("tool_call", {"name": "get_weather", "arguments": {"city": "Osaka"}})])

        # 2. Malformed closed block: preserved in pack mode, suppressed in hf mode when tools=True, preserved when tools=False
        seq_bad = [t_model, tok_gw, t_call, tok_bad, t_end]
        st_pack = Inkling2BlockStream(fmt, mode="pack", hidden_ids=(t_stop,), tools=True)
        self.assertEqual(st_pack.feed(seq_bad, final=True), [("content", '{"broken":')])

        st_hf_tools = Inkling2BlockStream(fmt, mode="hf", hidden_ids=(t_stop,), tools=True)
        self.assertEqual(st_hf_tools.feed(seq_bad, final=True), [])

        st_hf_notools = Inkling2BlockStream(fmt, mode="hf", hidden_ids=(t_stop,), tools=False)
        self.assertEqual(st_hf_notools.feed(seq_bad, final=True), [("content", '{"broken":')])

        # 3. Truncated tool block in hf mode emits zero leaked JSON at EOF
        st_hf_trunc = Inkling2BlockStream(fmt, mode="hf", hidden_ids=(t_stop,), tools=True)
        self.assertEqual(st_hf_trunc.feed([t_model, tok_gw, t_call, tok_bad], final=True), [])

        # 4. Ink2 thinking_budget injects [T_END, T_MODEL, T_TEXT] inline -> answer!
        dialect = Inkling2Dialect(fmt, mode="pack")
        tok_plan = fmt.tok.str_to_id["plan_think"]
        tok_ans = fmt.tok.str_to_id["final_ans"]

        def logits_tb(pos: int, fed: List[int]) -> np.ndarray:
            lg = np.full(fmt.tok.vocab_size, -10.0, dtype=np.float32)
            last = fed[-1] if fed else -1
            if last == t_text:
                lg[tok_ans] = 20.0
            elif last == tok_ans:
                lg[t_end] = 20.0
            elif last == t_end:
                lg[t_stop] = 20.0
            elif pos == 0:
                lg[t_model] = 20.0
            elif pos == 1:
                lg[t_think] = 20.0
            else:
                lg[tok_plan] = 20.0
            return lg

        eng_tb = _FakeInk2Engine(fmt, logits_fn=logits_tb)
        orch_tb = TurnOrchestrator(
            Ink2WinEngineAdapter(eng_tb, stop_ids=(t_stop,)),
            dialect,
            full_vocab_sampling=True,
            sampler_draw_mode="block_sum",
            supports_response_format=False,
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev_tb: List[Tuple[str, Any]] = []
        usage_tb = orch_tb.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=32, temperature=0.0, thinking_budget=4),
            lambda k, v: ev_tb.append((k, v)),
        )
        self.assertIn(TurnState.S4_THINK_BRIDGE, orch_tb.last_trace)
        self.assertEqual("".join(v for k, v in ev_tb if k == "content"), "final_ans")
        self.assertEqual(usage_tb.finish, "stop")

        # 5. Opt-in LoopGuard on Inkling2Dialect (off by default, active when enable_loop_guard=True)
        p_turn = PreparedTurn(prompt_ids=np.array([1], dtype=np.int32), in_reasoning=True)
        self.assertIsNone(Inkling2Dialect(fmt, mode="pack").create_loop_watch(p_turn, ChatParams(messages=[])))
        self.assertIsNotNone(
            Inkling2Dialect(fmt, mode="pack", enable_loop_guard=True).create_loop_watch(p_turn, ChatParams(messages=[]))
        )

    def test_early_and_mid_turn_cancel_and_context_length_check(self) -> None:
        fmt = _FakeQwen4Formatter()
        dialect = Qwen4Dialect(fmt)
        tok_a = fmt.tok.str_to_id["a"]

        # 1. Early cancel in S0_INIT -> S0 -> S11 -> S12 (0 prefill calls, 0 completion tokens)
        eng_e = _FakeQwen4Engine(fmt, script=[tok_a, tok_a, fmt.im_end])
        orch_e = TurnOrchestrator(
            Qwen4EngineAdapter(eng_e),
            dialect,
            min_output_room=0,
            min_tool_output_room=0,
        )
        usage_e = orch_e.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=16, temperature=0.0),
            lambda k, v: None,
            cancel_cb=lambda: True,
        )
        self.assertEqual(orch_e.last_trace, [TurnState.S0_INIT, TurnState.S11_FINALIZE, TurnState.S12_DONE])
        self.assertEqual(usage_e.completion_tokens, 0)
        self.assertEqual(usage_e.finish, "stop")
        self.assertEqual(len(eng_e.prefill_calls), 0)

        # 2. Mid-turn cancel via cancel_cb during token-step burst -> S9_ROLLBACK_SYNC -> S10 -> S11 -> S12 (skips S7!)
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        checks = [0]

        def cancel_after_2() -> bool:
            checks[0] += 1
            return checks[0] >= 5

        eng_m = _FakeQwen4Engine(
            fmt,
            script=[tok_a],
            draft_bursts=[[tok_a, tok_a, tok_a, tok_a]],
            draft_block_size=4,
        )
        orch_m = TurnOrchestrator(
            Qwen4EngineAdapter(eng_m),
            dialect,
            draft_policy=AdaptiveCostDraftPolicy("on", draft_block_size=4),
            min_output_room=0,
            min_tool_output_room=0,
        )
        usage_m = orch_m.run(
            ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=32,
                temperature=0.0,
                tools=tools,
                tool_choice="required",
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: None,
            cancel_cb=cancel_after_2,
        )
        self.assertIn(TurnState.S9_ROLLBACK_SYNC, orch_m.last_trace)
        self.assertNotIn(TurnState.S7_TOOL_FALLBACK, orch_m.last_trace)
        self.assertEqual(usage_m.finish, "stop")

        # 3. Context overflow raises ContextLengthError
        eng_small = _FakeQwen4Engine(fmt, max_ctx=10)
        orch_small = TurnOrchestrator(
            Qwen4EngineAdapter(eng_small), dialect, context_margin=8, min_output_room=0, min_tool_output_room=0
        )
        with self.assertRaises(ContextLengthError):
            orch_small.prepare_checked(ChatParams(messages=[{"role": "user", "content": "hi"}]))

    def test_qwen4_thinking_to_constrained_json_and_adaptive_cost_in_orchestrator(self) -> None:
        fmt = _FakeQwen4Formatter()
        dialect = Qwen4Dialect(fmt)
        tok_a = fmt.tok.str_to_id["a"]

        # 1. Token-step thinking -> </think> -> S6_CONSTRAINED JSON
        json_ids = fmt.tok.tokenize_segment('{"ok":1}') + [fmt.im_end]
        eng_rf = _FakeQwen4Engine(
            fmt,
            script=[tok_a, fmt.think_end],
            logits_script=json_ids,
            supports_draft=False,
        )
        orch_rf = TurnOrchestrator(
            Qwen4EngineAdapter(eng_rf),
            dialect,
            full_vocab_sampling=True,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev_rf: List[Tuple[str, Any]] = []
        usage_rf = orch_rf.run(
            ChatParams(
                messages=[{"role": "user", "content": "json"}],
                max_tokens=32,
                temperature=0.0,
                response_format={"type": "json_object"},
            ),
            lambda k, v: ev_rf.append((k, v)),
        )
        self.assertEqual(
            orch_rf.last_trace,
            [
                TurnState.S0_INIT,
                TurnState.S1_PREPARE,
                TurnState.S2_PREFILL,
                TurnState.S3_THINK_FREE,
                TurnState.S6_CONSTRAINED,
                TurnState.S10_FLUSH,
                TurnState.S11_FINALIZE,
                TurnState.S12_DONE,
            ],
        )
        self.assertEqual("".join(v for k, v in ev_rf if k == "reasoning"), "a")
        self.assertEqual(json.loads("".join(v for k, v in ev_rf if k == "content")), {"ok": 1})
        self.assertEqual(usage_rf.finish, "stop")
        self.assertEqual(eng_rf.end_logits_calls, 1)

        # 2. AdaptiveCostDraftPolicy("auto") live inside TurnOrchestrator NEVER disables DFlash2 on slow passes
        clk = _VirtualClock()
        notes: List[str] = []
        pol = AdaptiveCostDraftPolicy("auto", draft_block_size=2, say=notes.append, clock=clk)
        pol.record_warmup_step_ms(10.0)
        # Slow passes (2 tokens @ 60 ms = 30 ms/tok >> 10 ms single-step) across 2 turns must keep DFlash2 active!
        bursts = [[tok_a, tok_a]] * 16
        eng_ac = _FakeQwen4Engine(
            fmt,
            script=[tok_a] * 60 + [fmt.im_end],
            draft_bursts=bursts,
            draft_block_size=2,
            clock=clk,
            draft_ms_per_pass=60.0,
            step_ms_per_pass=10.0,
        )
        orch_ac = TurnOrchestrator(
            Qwen4EngineAdapter(eng_ac),
            dialect,
            draft_policy=pol,
            clock=clk,
            full_vocab_sampling=True,
            min_output_room=0,
            min_tool_output_room=0,
        )
        p_ac = ChatParams(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0.0,
            template_kwargs={"enable_thinking": False},
        )
        usage_ac = orch_ac.run(p_ac, lambda k, v: None)
        self.assertFalse(pol.auto_spec_disabled)
        self.assertEqual(notes, [])
        self.assertIsNotNone(usage_ac.spec)
        assert usage_ac.spec is not None
        self.assertNotIn("auto_fallback", usage_ac.spec)
        # 1 prefill token + 7 draft passes * 2 tokens = 15 tokens, then 1 final near_limit step() -> 16 tokens
        self.assertEqual(usage_ac.spec["draft_passes"], 7)
        self.assertEqual(len(eng_ac.step_calls), 1)
        self.assertEqual(usage_ac.completion_tokens, 16)

        # Turn 2 on the same session continues using step_draft for all 7 eligible passes
        eng_ac.reset()
        usage_ac2 = orch_ac.run(p_ac, lambda k, v: None)
        self.assertFalse(pol.auto_spec_disabled)
        self.assertEqual(notes, [])
        self.assertIsNotNone(usage_ac2.spec)
        assert usage_ac2.spec is not None
        self.assertNotIn("auto_fallback", usage_ac2.spec)
        self.assertEqual(usage_ac2.spec["draft_passes"], 7)
        self.assertEqual(len(eng_ac.step_calls), 2)
        self.assertEqual(usage_ac2.completion_tokens, 16)

    def test_ink2_mid_burst_inject_and_constraint_rollback_sync(self) -> None:
        fmt = _FakeInk2Formatter()
        dialect = Inkling2Dialect(fmt, mode="pack")
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        t_end = fmt.ids[T_END]
        t_stop = fmt.ids[T_STOP]
        tok_body = fmt.tok.str_to_id['{"name":"get_weather","args":{"city":"Tokyo"}}']
        tok_hello = fmt.tok.str_to_id["hello"]

        # Single named tool with enable_thinking=False -> start_mode="call" (drafting allowed in S5!)
        # Prefill emits tok_body; draft burst emits accepted=[t_end, tok_hello], nxt=tok_hello.
        # On t_end (idx 0 < last), Ink2 returns INJECT_TOKENS((t_stop,)) -> S9_ROLLBACK_SYNC truncates to base + 2!
        eng = _FakeInk2Engine(
            fmt,
            script=[tok_body, tok_hello, tok_hello],
            draft_bursts=[([t_end, tok_hello], tok_hello)],
            drafting=True,
        )
        orch = TurnOrchestrator(
            Ink2WinEngineAdapter(eng, stop_ids=(t_stop,)),
            dialect,
            draft_policy=Ink2GovernorDraftPolicy(),
            full_vocab_sampling=True,
            sampler_draw_mode="block_sum",
            supports_response_format=False,
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        ev: List[Tuple[str, Any]] = []
        usage = orch.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=32,
                temperature=0.0,
                tools=tools,
                tool_choice="required",
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev.append((k, v)),
        )
        self.assertIn(TurnState.S9_ROLLBACK_SYNC, orch.last_trace)
        self.assertIn(TurnState.S8_TOOL_INLINE_CONSTRAINED, orch.last_trace)
        self.assertEqual(ev, [("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})])
        self.assertEqual(usage.tool_calls, 1)
        self.assertEqual(usage.finish, "tool_calls")
        # Prompt length is 4 ([hello, T_MODEL, get_weather, T_CALL]); base=4, idx=0 -> truncate(4 + 2 + 0 = 6)
        self.assertEqual(eng.truncate_calls, [6])
        self.assertEqual(usage.completion_tokens, 3)  # tok_body, t_end, forced t_stop

    def test_batch_poll_stage1b_continuation_and_parallel_tool_calls_false(self) -> None:
        fmt = _FakeTextFormatter(is_gemma4=False)
        dialect = Qwen38Dialect(fmt, eos_ids=fmt.eos_ids)

        # 1. Stage 1b continuation: thinking finishes within budget=3, Stage 1 hits n1=3 with finish="length",
        #    Stage 1b seamlessly continues answer until EOS!
        eng_1b = _FakeBatchEngine(
            fmt,
            stages=[
                ([fmt.tok.str_to_id["a"], fmt.think_end, fmt.tok.str_to_id["hello"]], "length"),
                ([fmt.tok.str_to_id["world"], fmt.im_end], "stop"),
            ],
            poll_chunk=1,
        )
        orch_1b = TurnOrchestrator(LibYsknEngineAdapter(eng_1b), dialect, min_output_room=16)
        ev_1b: List[Tuple[str, Any]] = []
        usage_1b = orch_1b.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=20, thinking_budget=3),
            lambda k, v: ev_1b.append((k, v)),
        )
        self.assertEqual(len(eng_1b.stage_calls), 2)
        self.assertEqual("".join(v for k, v in ev_1b if k == "reasoning"), "a")
        self.assertEqual("".join(v for k, v in ev_1b if k == "content"), "helloworld")
        self.assertEqual(usage_1b.finish, "stop")

        # 2. parallel_tool_calls=False stops after first valid tool call on batch_poll
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        two_calls = fmt.tok.encode_ids(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>\n</tool_call>"
        ) + [fmt.im_end]
        eng_st = _FakeBatchEngine(fmt, stages=[(two_calls, "stop")], poll_chunk=2)
        orch_st = TurnOrchestrator(LibYsknEngineAdapter(eng_st), dialect, min_output_room=16)
        ev_st: List[Tuple[str, Any]] = []
        usage_st = orch_st.run(
            ChatParams(
                messages=[{"role": "user", "content": "w"}],
                max_tokens=128,
                tools=tools,
                parallel_tool_calls=False,
                template_kwargs={"enable_thinking": False},
            ),
            lambda k, v: ev_st.append((k, v)),
        )
        self.assertEqual(usage_st.tool_calls, 1)
        self.assertEqual(usage_st.finish, "tool_calls")
        self.assertEqual(ev_st, [("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})])


# =====================================================================================================================
# 4. Built-in Family Registration & Priority Detection Across All 5 Routes
# =====================================================================================================================
class BuiltinFamilyRegistryTests(unittest.TestCase):
    def test_register_builtin_families_idempotent_and_exact_priority_order(self) -> None:
        # Global REGISTRY already populated on import; calling again is idempotent!
        specs1 = register_builtin_families()
        specs2 = register_builtin_families()
        self.assertEqual([s.name for s in specs1], [s.name for s in specs2])
        self.assertEqual(
            [s.name for s in REGISTRY.all_specs()],
            ["inkling2", "qwen4", "gemma4", "qwen38", "inkling2_hf"],
        )
        self.assertEqual([s.priority for s in REGISTRY.all_specs()], [10, 20, 30, 40, 70])

        # Also works on an isolated registry
        reg = ModelRegistry()
        register_builtin_families(reg)
        register_builtin_families(reg)
        self.assertEqual(len(reg), len(BUILTIN_SPECS))
        self.assertEqual([s.name for s in reg.all_specs()], ["inkling2", "qwen4", "gemma4", "qwen38", "inkling2_hf"])

    def test_detection_priority_across_all_5_routes(self) -> None:
        reg = ModelRegistry()
        register_builtin_families(reg)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)

            # Route 1 (priority 10): inkling2 manifest arch beats HF config & binary magic
            d_ink = base / "ink2_pack"
            d_ink.mkdir()
            (d_ink / "yasakani.json").write_text(json.dumps({"architecture": "inkling2"}), encoding="utf-8")
            (d_ink / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8")
            (d_ink / "m.yskn").write_bytes(b"YQK4\x00\x00\x00\x00")
            det1 = reg.detect(d_ink, allow_hf_inkling2=True)
            self.assertIsNotNone(det1)
            assert det1 is not None
            self.assertEqual((det1.spec.name, det1.matched_by), ("inkling2", "manifest_arch"))

            # Route 2 (priority 20): qwen4 via manifest arch, binary magic (YQK4 / YQ4\0), and HF model_type
            d_q4m = base / "q4_manifest"
            d_q4m.mkdir()
            (d_q4m / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe"}), encoding="utf-8")
            det2a = reg.detect(d_q4m)
            assert det2a is not None
            self.assertEqual((det2a.spec.name, det2a.matched_by), ("qwen4", "manifest_arch"))

            for magic, fn in ((b"YQK4", "q.yskn"), (b"YQ4\x00", "q.yq4")):
                dm = base / f"q4_magic_{fn}"
                dm.mkdir()
                (dm / fn).write_bytes(magic + b"\x00" * 8)
                det2b = reg.detect(dm)
                assert det2b is not None
                self.assertEqual((det2b.spec.name, det2b.matched_by), ("qwen4", "binary_magic"))

            d_q4hf = base / "q4_hf"
            d_q4hf.mkdir()
            (d_q4hf / "config.json").write_text(
                json.dumps({"text_config": {"model_type": "qwen4_moe_text"}}), encoding="utf-8"
            )
            det2c = reg.detect(d_q4hf)
            assert det2c is not None
            self.assertEqual((det2c.spec.name, det2c.matched_by), ("qwen4", "hf_model_type"))

            # Route 3 (priority 30): gemma4 via manifest arch
            d_g4 = base / "g4_pack"
            d_g4.mkdir()
            (d_g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4"}), encoding="utf-8")
            det3 = reg.detect(d_g4)
            assert det3 is not None
            self.assertEqual((det3.spec.name, det3.matched_by), ("gemma4", "manifest_arch"))

            # Route 4 (priority 70): inkling2_hf ONLY when no yasakani.json and allow_hf_inkling2=True
            d_ihf = base / "ink2_hf"
            d_ihf.mkdir()
            (d_ihf / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8")
            det4 = reg.detect(d_ihf, allow_hf_inkling2=True)
            assert det4 is not None
            self.assertEqual((det4.spec.name, det4.matched_by), ("inkling2_hf", "hf_model_type"))
            self.assertIsNone(reg.detect(d_ihf, allow_hf_inkling2=False))
            det4_fb = reg.detect_or_default(d_ihf, allow_hf_inkling2=False)
            self.assertEqual((det4_fb.spec.name, det4_fb.matched_by), ("qwen38", "legacy_fallback"))

            # Adding yasakani.json without architecture prevents inkling2_hf match
            (d_ihf / "yasakani.json").write_text(json.dumps({"model_id": "x"}), encoding="utf-8")
            self.assertIsNone(reg.detect(d_ihf, allow_hf_inkling2=True))

            # Route 5 (priority 40 + legacy_fallback): qwen38 explicit arch and arch-less fallback
            d_q38 = base / "q38_pack"
            d_q38.mkdir()
            (d_q38 / "yasakani.json").write_text(json.dumps({"architecture": "qwen35"}), encoding="utf-8")
            det5a = reg.detect(d_q38)
            assert det5a is not None
            self.assertEqual((det5a.spec.name, det5a.matched_by), ("qwen38", "manifest_arch"))

            d_leg = base / "legacy_folder"
            d_leg.mkdir()
            (d_leg / "weights.yskn").write_bytes(b"YSKN\x00\x00\x00\x00")
            self.assertIsNone(reg.detect(d_leg))
            det5b = reg.detect_or_default(d_leg)
            self.assertEqual((det5b.spec.name, det5b.matched_by), ("qwen38", "legacy_fallback"))

    def test_family_specs_caps_and_protocol_conformance(self) -> None:
        # Verify static capability matrix across all 5 built-in specs
        self.assertTrue(QWEN38_SPEC.caps.supports_parallel)
        self.assertTrue(QWEN38_SPEC.caps.supports_yarn2)
        self.assertTrue(QWEN38_SPEC.caps.supports_wide_check)
        self.assertAlmostEqual(QWEN38_SPEC.caps.default_loop_omega, 0.15)

        self.assertFalse(GEMMA4_SPEC.caps.supports_parallel)
        self.assertTrue(GEMMA4_SPEC.caps.supports_wide_check)
        self.assertEqual(GEMMA4_SPEC.eos_ids_default, (106, 1))

        self.assertTrue(QWEN4_SPEC.caps.supports_steer)
        self.assertTrue(QWEN4_SPEC.caps.keep_tool_ids)
        self.assertTrue(QWEN4_SPEC.caps.full_vocab_sampling)

        self.assertFalse(INKLING2_SPEC.caps.supports_response_format)
        self.assertFalse(INKLING2_SPEC.caps.supports_suppress)
        self.assertTrue(INKLING2_SPEC.caps.supports_copy_edit)
        self.assertEqual(INKLING2_SPEC.context_margin, 16)

        self.assertFalse(INKLING2_HF_SPEC.caps.supports_response_format)
        self.assertTrue(INKLING2_HF_SPEC.require_no_manifest_for_hf)
        self.assertEqual(INKLING2_HF_SPEC.requires_opt_in_flag, "allow_hf_inkling2")

        # Verify runtime protocol conformance of all concrete dialects, adapters, and streams
        q38_fmt = _FakeTextFormatter(is_gemma4=False)
        g4_fmt = _FakeTextFormatter(is_gemma4=True)
        q4_fmt = _FakeQwen4Formatter()
        ink_fmt = _FakeInk2Formatter()

        for dialect in (
            Qwen38Dialect(q38_fmt),
            Gemma4Dialect(g4_fmt),
            Qwen4Dialect(q4_fmt),
            Inkling2Dialect(ink_fmt, mode="pack"),
            Inkling2Dialect(ink_fmt, mode="hf"),
        ):
            self.assertIsInstance(dialect, ModelDialect)
            st = dialect.create_output_stream(
                PreparedTurn(prompt_ids=np.array([1], dtype=np.int32), in_reasoning=False),
                ChatParams(messages=[]),
                eos_ids=dialect.eos_ids,
            )
            self.assertIsInstance(st, OutputStreamProto)

        for adapter in (
            LibYsknEngineAdapter(_FakeBatchEngine(q38_fmt)),
            Qwen4EngineAdapter(_FakeQwen4Engine(q4_fmt)),
            Ink2WinEngineAdapter(_FakeInk2Engine(ink_fmt)),
        ):
            self.assertIsInstance(adapter, EngineAdapter)

        # Verify configure_server hooks across all 5 specs
        for spec in BUILTIN_SPECS:
            self.assertIsNotNone(spec.configure_server)
            assert spec.configure_server is not None
            cfg = SimpleNamespace()
            out_cfg = spec.configure_server(cfg, None)
            self.assertIs(out_cfg, cfg)
            self.assertTrue(hasattr(cfg, "sampling_defaults"))
            self.assertTrue(hasattr(cfg, "effort_aliases"))


if __name__ == "__main__":
    unittest.main()
