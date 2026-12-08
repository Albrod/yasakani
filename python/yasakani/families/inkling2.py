# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Declarative Inkling-2 model family (shared across Windows pack & Linux HF routes).

Provides:
  * :class:`Inkling2BlockStream` — unified structured block stream parser serving
    both Windows ``yskn_inkling2.dll`` packs (``mode="pack"``) and Linux HF
    ``YSKN_WITH_INK2`` folders (``mode="hf"``).
  * :class:`Ink2WinEngineAdapter` — ``EngineAdapter`` for ``Ink2Engine``.
  * :class:`Ink2GovernorDraftPolicy` — ``DraftPolicy`` wrapping ``Ink2Engine``
    speculative/copy-edit drafting without monkey-patching.
  * :class:`Inkling2Dialect` — shared ``ModelDialect`` supporting ``NameTrie``
    inline constraints, ``DROP``/``END`` routing, ``thinking_budget``, and opt-in
    ``LoopGuard``.
  * :data:`INKLING2_SPEC` (priority 10) and :data:`INKLING2_HF_SPEC` (priority 70).
"""
from __future__ import annotations

import contextlib
import json
from typing import Any, Callable, Dict, FrozenSet, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .. import loopguard
from .._native import YasakaniError
from ..core.adapter import BatchGenResult, DraftBurst, EngineCaps, PrefillResult
from ..core.dialect import PreparedTurn, TokenConstraint
from ..core.draft_policy import DraftDecision, NativeBatchDraftPolicy
from ..core.registry import MemoryProfileHooks, ModelCaps, ModelSpec
from ..core.sampler import AllowSet, SamplingConfig
from ..core.types import ChatParams, RequestError, StopFilter
from ..engine import CONTEXT_MARGIN as HF_CONTEXT_MARGIN
from ..inkling2 import (
    ANSWER_OPENERS,
    ARCHITECTURE,
    CONTEXT_MARGIN as PACK_CONTEXT_MARGIN,
    EFFORT_ALIASES,
    NAME as INK2_NAME_MARKER,
    T_CALL,
    T_END,
    T_MODEL,
    T_STOP,
    T_TEXT,
    T_THINKING,
    Ink2Pack,
    NameTrie,
    PromptIds,
    StreamDecoder,
    bytes_per_position,
    parse_call,
    vision_plan_mib,
)
from ..runtime import HF_INKLING2_ARCH, ModelPack
from .qwen38 import LibYsknEngineAdapter

INKLING2_SAMPLING_DEFAULTS: Dict[str, float] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
}

INKLING2_PACK_EOS_IDS: Tuple[int, ...] = (200006,)
INKLING2_HF_EOS_IDS: Tuple[int, ...] = (200006, 199999)


def _extract_ink2_token_ids(fmt: Any) -> Dict[str, Any]:
    """Read Inkling-2 control token IDs uniformly from ``Ink2Formatter``, ``ChatFormatter``, or mocks."""
    ids_map = getattr(fmt, "ids", None)
    if isinstance(ids_map, dict):
        t_model = int(ids_map.get(T_MODEL, -1))
        t_thinking = int(ids_map.get(T_THINKING, -1))
        t_text = int(ids_map.get(T_TEXT, -1))
        t_end = int(ids_map.get(T_END, -1))
        t_stop = int(ids_map.get(T_STOP, 200006))
        t_call = int(ids_map.get(T_CALL, -1))
        answer_openers = frozenset(int(ids_map[n]) for n in ANSWER_OPENERS if n in ids_map)
        special = getattr(fmt, "special", None)
        if special is None:
            special = frozenset(int(v) for v in ids_map.values() if isinstance(v, int) and v >= 0)
        else:
            special = frozenset(int(x) for x in special)
    else:
        t_model = int(getattr(fmt, "msg_model", -1))
        t_thinking = int(getattr(fmt, "think_start", -1))
        t_text = int(getattr(fmt, "content_text", -1))
        t_end = int(getattr(fmt, "im_end", getattr(fmt, "think_end", -1)))
        t_stop = int(getattr(fmt, "model_end_sampling", 200006))
        t_call = int(getattr(fmt, "tool_call_open", -1))
        answer_openers = frozenset(x for x in (t_text,) if x >= 0)
        special = frozenset(x for x in (t_model, t_thinking, t_text, t_end, t_stop, t_call) if x >= 0)
    return {
        "t_model": t_model,
        "t_thinking": t_thinking,
        "t_text": t_text,
        "t_end": t_end,
        "t_stop": t_stop,
        "t_call": t_call,
        "answer_openers": answer_openers,
        "special": special,
    }


def _parse_ink2_tool_json(
    raw: str,
    header_name: str,
    *,
    pin_names: FrozenSet[str] = frozenset(),
    hf_raw_str_args: bool = False,
) -> Optional[Dict[str, Any]]:
    """Parse an Inkling-2 JSON tool call block, falling back to the block header name when omitted."""
    if not hf_raw_str_args:
        call = parse_call(raw, header_name)
        if call is not None and header_name in pin_names:
            call["name"] = header_name
        return call

    text = raw.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") if isinstance(obj.get("name"), str) and obj.get("name") else (header_name or "").strip()
    if not name:
        return None
    if "args" in obj or "arguments" in obj:
        args = obj.get("args", obj.get("arguments"))
    elif "name" not in obj:
        args = obj
    else:
        args = {}
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            args = {"raw": args}
    if not isinstance(args, dict):
        args = {}
    if header_name in pin_names:
        name = header_name
    return {"name": name, "arguments": args}


class Inkling2BlockStream:
    """Unified structured-block stream parser for Inkling-2 (Windows pack & Linux HF).

    Conforms to :class:`yasakani.core.dialect.OutputStreamProto` while preserving
    exact behavioral parity for both:
      * ``mode="pack"`` (Windows ``yskn_inkling2.dll``): malformed tool calls fall
        back to content (``allow_malformed_fallback=True``), ``reasoning_count``
        tracks tokens before the first answer opener when reasoning was seen.
      * ``mode="hf"`` (Linux ``YSKN_WITH_INK2``): closed malformed tool blocks
        follow ``allow_malformed_fallback=(not tools)``, while truncated tool
        blocks / headers at EOF or hidden EOS are dropped without leaking raw JSON.
    """

    def __init__(
        self,
        fmt: Any,
        *,
        mode: Literal["pack", "hf"] = "pack",
        hidden_ids: Sequence[int] = INKLING2_HF_EOS_IDS,
        tools: bool = False,
        in_answer: bool = False,
        start: Optional[str] = None,
        call_name: str = "",
        pin_names: Sequence[str] = (),
        allow_malformed_fallback: Optional[bool] = None,
        opencc: Any = None,
        convert_answer: bool = True,
    ) -> None:
        self.fmt = fmt
        self.stream_mode: Literal["pack", "hf"] = mode
        self.hidden: FrozenSet[int] = frozenset(int(i) for i in hidden_ids)
        self.tools: bool = bool(tools)
        self.allow_malformed_fallback: bool = (
            (True if mode == "pack" else (not self.tools))
            if allow_malformed_fallback is None
            else bool(allow_malformed_fallback)
        )

        tok_info = _extract_ink2_token_ids(fmt)
        self.t_model: int = tok_info["t_model"]
        self.t_thinking: int = tok_info["t_thinking"]
        self.t_text: int = tok_info["t_text"]
        self.t_end: int = tok_info["t_end"]
        self.t_stop: int = tok_info["t_stop"]
        self.t_call: int = tok_info["t_call"]
        self.special: FrozenSet[int] = tok_info["special"] | self.hidden

        self.opens: Dict[int, str] = {}
        if self.t_thinking >= 0:
            self.opens[self.t_thinking] = "reasoning"
        for aid in tok_info["answer_openers"]:
            self.opens[aid] = "content"
        if self.t_call >= 0:
            if mode == "hf" or self.tools:
                self.opens[self.t_call] = "call"
            else:
                self.opens[self.t_call] = "raw_call"

        norm_start = start or ("content" if in_answer else "head")
        self.mode: str = "head" if norm_start == "free" else norm_start
        if self.mode not in ("head", "content", "reasoning", "call", "raw_call", "idle"):
            raise ValueError("unknown Inkling-2 stream start mode %r" % norm_start)

        self.dec = StreamDecoder(fmt.tok)
        self.seen: int = 0
        self.reasoning_tokens: int = 0
        self.think_start_at: Optional[int] = 0 if self.mode == "reasoning" else None
        self.think_end_at: Optional[int] = None
        self.answer_at: Optional[int] = 0 if self.mode in ("content", "call") else None
        self.saw_reasoning: bool = self.mode == "reasoning"
        self.head: List[int] = []
        self.call_ids: List[int] = []
        self.call_name: str = call_name if self.mode == "call" else ""
        self.pin_names: FrozenSet[str] = frozenset(pin_names)
        self.tool_calls: int = 0
        self._flushed: bool = False
        conv = None if opencc is False else (opencc if opencc is not None else getattr(fmt, "opencc", None))
        if conv is not None:
            from ..opencc_filter import OpenCCStreamFilter

            self._reason_occ: Any = OpenCCStreamFilter(conv)
            self._content_occ: Any = OpenCCStreamFilter(conv) if convert_answer else None
        else:
            self._reason_occ = None
            self._content_occ = None

    def flush_reasoning(self) -> List[Tuple[str, Any]]:
        """Flush pending UTF-8 / OpenCC reasoning state before bridge notices or stage transitions."""
        out: List[Tuple[str, Any]] = []
        if self.mode == "reasoning":
            self._emit_text(out, "reasoning", self.dec.flush(), final=True)
        return out

    @property
    def n(self) -> int:
        return self.seen

    @property
    def calls(self) -> int:
        return self.tool_calls

    @property
    def in_reasoning(self) -> bool:
        return self.mode == "reasoning"

    @in_reasoning.setter
    def in_reasoning(self, value: bool) -> None:
        if value:
            self.mode = "reasoning"
            self.saw_reasoning = True
        elif self.mode == "reasoning":
            self.mode = "head"

    @property
    def reasoning_count(self) -> int:
        if self.stream_mode == "hf":
            return self.reasoning_tokens
        return self.reasoning_tokens if self.saw_reasoning else 0

    def _decode_ids(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        if hasattr(self.fmt, "decode"):
            return self.fmt.decode(ids)
        return self.fmt.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def _emit_text(self, out: List[Tuple[str, Any]], kind: str, text: str, *, final: bool = False) -> None:
        occ = self._reason_occ if kind == "reasoning" else self._content_occ
        if occ is not None:
            converted = occ.feed(text) if text else ""
            if final:
                converted += occ.flush()
            text = converted
        if text:
            out.append((kind, text))

    def _emit_call(self, out: List[Tuple[str, Any]], *, allow_fallback: bool) -> None:
        raw = self._decode_ids(self.call_ids)
        header_name = self.call_name
        self.call_ids = []
        self.call_name = ""
        if not raw.strip():
            return
        call = _parse_ink2_tool_json(
            raw,
            header_name,
            pin_names=self.pin_names,
            hf_raw_str_args=(self.stream_mode == "hf"),
        )
        if call is not None:
            self.tool_calls += 1
            out.append(("tool_call", call))
        elif allow_fallback:
            text_out = raw.strip() if self.stream_mode == "hf" else raw
            if text_out:
                out.append(("content", text_out))

    def feed_token(self, token_id: int) -> List[Tuple[str, Any]]:
        tok = int(token_id)
        out: List[Tuple[str, Any]] = []
        idx = self.seen
        self.seen += 1

        if self.stream_mode == "hf":
            if tok in self.hidden:
                if self.mode == "call":
                    self._emit_call(out, allow_fallback=False)
                    self.mode = "idle"
                return out
            if tok == self.t_model:
                if self.mode == "call":
                    self._emit_call(out, allow_fallback=self.allow_malformed_fallback)
                elif self.mode in ("reasoning", "content", "idle"):
                    kind = "reasoning" if self.mode == "reasoning" else "content"
                    self._emit_text(out, kind, self.dec.flush(), final=True)
                elif self.mode == "head" and self.head:
                    self._emit_text(out, "content", self._decode_ids(self.head), final=True)
                self.head = []
                self.dec = StreamDecoder(self.fmt.tok)
                self.mode = "head"
                return out
            if tok == self.t_thinking and self.t_thinking >= 0:
                self.head = []
                self.dec = StreamDecoder(self.fmt.tok)
                self.mode = "reasoning"
                self.saw_reasoning = True
                if self.think_start_at is None:
                    self.think_start_at = idx
                return out
            if tok == self.t_text and self.t_text >= 0:
                self.head = []
                self.dec = StreamDecoder(self.fmt.tok)
                self.mode = "content"
                if self.answer_at is None:
                    self.answer_at = idx
                return out
            if tok == self.t_call and self.t_call >= 0:
                self.call_name = self._decode_ids(self.head).strip() if self.head else ""
                self.head = []
                self.call_ids = []
                self.dec = StreamDecoder(self.fmt.tok)
                self.mode = "call"
                if self.answer_at is None:
                    self.answer_at = idx
                return out
            if tok == self.t_end and self.t_end >= 0:
                if self.mode == "reasoning":
                    self._emit_text(out, "reasoning", self.dec.flush(), final=True)
                    self.think_end_at = self.seen
                elif self.mode in ("content", "idle"):
                    self._emit_text(out, "content", self.dec.flush(), final=True)
                elif self.mode == "call":
                    self._emit_call(out, allow_fallback=self.allow_malformed_fallback)
                elif self.mode == "head" and self.head:
                    self._emit_text(out, "content", self._decode_ids(self.head), final=True)
                self.head = []
                self.dec = StreamDecoder(self.fmt.tok)
                self.mode = "idle"
                return out
            if self.mode == "reasoning":
                self.reasoning_tokens += 1
                piece = self.dec.push((tok,))
                if piece:
                    self._emit_text(out, "reasoning", piece)
            elif self.mode in ("content", "idle"):
                piece = self.dec.push((tok,))
                if piece:
                    self._emit_text(out, "content", piece)
            elif self.mode == "call":
                self.call_ids.append(tok)
            elif self.mode == "head":
                self.head.append(tok)
            return out

        # ---- mode == "pack" (Windows yskn_inkling2.dll exact semantics) ----
        if tok in self.special:
            if self.mode in ("reasoning", "content"):
                self._emit_text(out, self.mode, self.dec.flush(), final=True)
            elif self.mode == "raw_call":
                raw_tail = self.dec.flush()
                if raw_tail:
                    out.append(("content", raw_tail))
            elif self.mode == "call":
                self._emit_call(out, allow_fallback=self.allow_malformed_fallback)
            if tok in self.opens:
                if self.opens[tok] == "call":
                    self.call_name = self._decode_ids(self.head).strip() if self.mode == "head" else ""
                    self.call_ids = []
                self.mode = self.opens[tok]
                if self.mode == "reasoning":
                    self.saw_reasoning = True
                    if self.think_start_at is None:
                        self.think_start_at = idx
                elif self.answer_at is None:
                    self.answer_at = idx
            elif tok in (self.t_model, self.t_end):
                if self.mode == "reasoning" and tok == self.t_end:
                    self.think_end_at = idx
                self.mode = "head"
            elif self.mode == "call":
                self.mode = "head"
            self.head = []
            self.dec = StreamDecoder(self.fmt.tok)
            if self.answer_at is None:
                self.reasoning_tokens = self.seen
            return out

        if self.answer_at is None:
            self.reasoning_tokens = self.seen
        if self.mode in ("reasoning", "content"):
            piece = self.dec.push((tok,))
            if piece:
                self._emit_text(out, self.mode, piece)
        elif self.mode == "raw_call":
            piece = self.dec.push((tok,))
            if piece:
                out.append(("content", piece))
        elif self.mode == "call":
            self.call_ids.append(tok)
        elif self.mode == "head":
            self.head.append(tok)
        return out

    def feed(self, ids: Sequence[int] | np.ndarray, *, final: bool = False) -> List[Tuple[str, Any]]:
        arr = np.asarray(ids, dtype=np.int32).ravel()
        out: List[Tuple[str, Any]] = []
        for i in range(self.seen, int(arr.size)):
            out.extend(self.feed_token(int(arr[i])))
        if final:
            out.extend(self.flush())
        return out

    def flush(self) -> List[Tuple[str, Any]]:
        if self._flushed:
            return []
        self._flushed = True
        out: List[Tuple[str, Any]] = []
        if self.mode == "reasoning":
            self._emit_text(out, "reasoning", self.dec.flush(), final=True)
        elif self.mode in ("content", "idle"):
            self._emit_text(out, "content", self.dec.flush(), final=True)
        elif self.mode == "raw_call":
            raw_tail = self.dec.flush()
            if raw_tail:
                out.append(("content", raw_tail))
        elif self.mode == "call":
            allow_fb = False if self.stream_mode == "hf" else self.allow_malformed_fallback
            self._emit_call(out, allow_fallback=allow_fb)
            self.mode = "idle" if self.stream_mode == "hf" else "head"
        if self.stream_mode == "hf":
            self.head = []
            self.mode = "idle"
        return out

    def reasoning_budget_reached(self, budget: int) -> bool:
        return budget > 0 and self.mode == "reasoning" and self.answer_at is None and self.seen >= budget


class Ink2WinEngineAdapter:
    """``EngineAdapter`` wrapping :class:`yasakani.inkling2.Ink2Engine` (token-step mode)."""

    def __init__(self, engine: Any, *, stop_ids: Optional[Sequence[int]] = None) -> None:
        self._engine = engine
        self._eos_ids: Tuple[int, ...] = tuple(
            int(x) for x in (stop_ids if stop_ids is not None else INKLING2_PACK_EOS_IDS)
        )

    @property
    def raw_engine(self) -> Any:
        return self._engine

    @property
    def max_ctx(self) -> int:
        return int(self._engine.max_ctx)

    @property
    def caps(self) -> EngineCaps:
        eng = self._engine
        nat = getattr(eng, "native", None)
        can_draft_or_copy = bool(getattr(eng, "drafting", False) or getattr(eng, "copying", False))
        return EngineCaps(
            execution_mode="token_step",
            supports_logits=True,
            supports_draft=can_draft_or_copy,
            supports_spec_sampling=True,
            supports_device_greedy=bool(getattr(eng, "device_greedy", False)),
            supports_truncate=True,
            rollback_limit=int(getattr(nat, "rollback", 0) or 0) if nat is not None else 0,
            draft_block_size=int(getattr(eng, "draft_depth", 0) or 0),
            supports_visual=bool(getattr(eng, "vision", None) is not None),
            supports_suppress=False,
            supports_cancel_cb=True,
            supports_parallel=False,
            supports_wide_check=False,
            vocab_size=int(getattr(eng, "vocab", 201024) or 201024),
            padded_vocab_size=int(getattr(eng, "vocab", 201024) or 201024),
        )

    @property
    def eos_ids(self) -> Tuple[int, ...]:
        return self._eos_ids

    @eos_ids.setter
    def eos_ids(self, value: Sequence[int]) -> None:
        self._eos_ids = tuple(int(x) for x in value)

    @property
    def suppressed_set(self) -> FrozenSet[int]:
        return frozenset()

    @property
    def suppressed_array(self) -> Optional[np.ndarray]:
        return None

    @property
    def fed_len(self) -> int:
        fed = getattr(self._engine, "fed", None)
        return len(fed) if fed is not None else 0

    def clear_cancel(self) -> None:
        ev = getattr(self._engine, "_cancel", None)
        if ev is not None and hasattr(ev, "clear"):
            ev.clear()

    def cancel(self) -> None:
        self._engine.cancel()

    def is_cancelled(self) -> bool:
        ev = getattr(self._engine, "_cancel", None)
        if ev is not None and hasattr(ev, "is_set"):
            return bool(ev.is_set())
        return bool(getattr(self._engine, "_cancelled", False))

    def reset(self) -> None:
        self._engine.reset()

    def set_sampling(self, smp: SamplingConfig) -> None:
        # Ink2Engine samples in Python via UnifiedSampler / pick_fn.
        return None

    def visual_context(self, visual: Any) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    @staticmethod
    def _prompt_input(prompt_ids: np.ndarray, visual: Any) -> Any:
        ids_list = [int(x) for x in np.asarray(prompt_ids, dtype=np.int32).ravel().tolist()]
        if isinstance(visual, PromptIds) and getattr(visual, "images", None):
            if len(ids_list) >= len(visual) and ids_list[: len(visual)] == list(visual):
                if len(ids_list) == len(visual):
                    return visual
                ext = PromptIds(ids_list)
                ext.images = visual.images
                ext.image_tokens = visual.image_tokens
                return ext
        return ids_list

    def prefill(
        self,
        prompt_ids: np.ndarray,
        *,
        visual: Any = None,
        want_logits: bool = False,
    ) -> PrefillResult:
        inp: Any = self._prompt_input(prompt_ids, visual)
        logits, cached = self._engine.read_prompt(inp)
        vstats = dict(getattr(self._engine, "last_vision", None) or {}) if getattr(inp, "images", None) else None
        res = PrefillResult(
            first_token=None,
            first_logits=logits,
            cached_tokens=int(cached),
            snap_mode=1 if int(cached) > 0 else 0,
            vision_stats=vstats,
        )
        self._last_prefill_res = res
        return res

    def step_token(
        self,
        token_id: int,
        *,
        want_logits: bool = False,
        device_greedy: bool = False,
    ) -> Tuple[Optional[int], Optional[np.ndarray]]:
        if device_greedy and getattr(self._engine, "device_greedy", False) and not want_logits:
            return int(self._engine.step_top1(int(token_id))), None
        logits = self._engine.step(int(token_id))
        return None, logits

    def step_draft(
        self,
        anchor_token: int,
        *,
        max_draft: int,
        stop_ids: Tuple[int, ...],
        pick_fn: Optional[Callable[[np.ndarray], int]] = None,
        want_logits: bool = False,
    ) -> DraftBurst:
        eng = self._engine
        st0 = eng.draft_stats() if callable(getattr(eng, "draft_stats", None)) else {}
        accepted, nxt = eng.spec_step(int(anchor_token), pick_fn)
        st1 = eng.draft_stats() if callable(getattr(eng, "draft_stats", None)) else {}
        proposed = max(0, int(st1.get("proposed", 0)) - int(st0.get("proposed", 0)))
        acc_delta = max(0, int(st1.get("accepted", 0)) - int(st0.get("accepted", 0)))
        emitted = [int(a) for a in accepted] + [int(nxt)]
        return DraftBurst(
            emitted=emitted,
            draft_proposed=proposed,
            draft_accepted=acc_delta,
            stopped_eos=False,
            is_copy_pass=bool(getattr(eng, "copying", False) and not getattr(eng, "drafting", False)),
        )

    def get_logits(self, *, copy: bool = False) -> np.ndarray:
        lg = getattr(self._engine, "last_logits", None)
        if lg is None:
            raise RuntimeError("Ink2Engine has no cached last_logits")
        return lg.copy() if copy else lg

    def truncate(self, pos: int) -> bool:
        self._engine.truncate(int(pos))
        return True

    def generate_batch(
        self,
        prompt_ids: np.ndarray,
        max_new: int,
        *,
        stop_ids: Optional[Sequence[int]],
        on_tokens: Optional[Callable[[np.ndarray], None]] = None,
    ) -> BatchGenResult:
        raise NotImplementedError("Ink2WinEngineAdapter runs in token_step execution mode")

    def prefill_logits(self, prompt_ids: np.ndarray, *, reset: bool = True, visual: Any = None) -> np.ndarray:
        if reset and visual is None:
            self._engine.reset()
        inp: Any = self._prompt_input(prompt_ids, visual)
        logits, cached = self._engine.read_prompt(inp)
        vstats = dict(getattr(self._engine, "last_vision", None) or {}) if getattr(inp, "images", None) else None
        self._last_prefill_res = PrefillResult(
            first_token=None,
            first_logits=logits,
            cached_tokens=int(cached),
            snap_mode=1 if int(cached) > 0 else 0,
            vision_stats=vstats,
        )
        return logits

    def step_logits(self, token_id: int) -> np.ndarray:
        return self._engine.step(int(token_id))

    def end_logits(self) -> None:
        fn = getattr(self._engine, "end_logits", None)
        if callable(fn):
            fn()

    def draft_stats_snapshot(self) -> Dict[str, Any]:
        return {
            "draft_mode": str(getattr(self._engine, "draft_mode", "off")),
            "drafting": bool(getattr(self._engine, "drafting", False)),
            "copying": bool(getattr(self._engine, "copying", False)),
        }


class Ink2GovernorDraftPolicy:
    """``DraftPolicy`` delegating speculative & copy-edit decisions to ``Ink2Engine``'s governor."""

    def __init__(self, mode: Literal["auto", "on", "off"] = "auto") -> None:
        self.mode: Literal["auto", "on", "off"] = mode
        self._adapter: Any = None
        self._draft_passes: int = 0
        self._draft_mode: str = "off"
        self._drafting: bool = False

    def record_warmup_step_ms(self, median_ms: float) -> None:
        return None

    def begin_turn(self, adapter: Any, params: ChatParams) -> None:
        self._adapter = adapter
        self._draft_passes = 0
        raw = getattr(adapter, "raw_engine", adapter)
        self._drafting = bool(getattr(raw, "drafting", False))
        self._draft_mode = str(getattr(raw, "draft_mode", "off"))

    def decide(
        self,
        *,
        pos: int,
        rem_tokens: int,
        ctx_rem: int,
        in_reasoning: bool,
        reasoning_tokens: int,
        thinking_budget: int,
        has_constraint: bool,
        has_forced: bool,
        temperature: float,
    ) -> DraftDecision:
        if self.mode == "off" or has_forced or has_constraint or self._adapter is None:
            return DraftDecision(False, 0, False, "disabled_or_constrained")
        raw = getattr(self._adapter, "raw_engine", self._adapter)
        can = raw.can_spec() if getattr(raw, "copying", False) else raw.can_draft()
        if not can:
            return DraftDecision(False, 0, False, "cannot_spec")
        depth = max(1, int(getattr(raw, "draft_depth", 1) or 1))
        return DraftDecision(True, depth, False, "ok")

    def on_plain_step(self, elapsed_ms: float, *, pos: int) -> None:
        return None

    def on_draft_burst(self, burst: DraftBurst, *, pos: int, was_graph_warm: bool, is_probe: bool) -> None:
        self._draft_passes += 1

    def on_reset(self) -> None:
        return None

    def on_truncate(self, pos: int) -> None:
        return None

    def telemetry(self, total_tokens: int, total_passes: int) -> Optional[Dict[str, Any]]:
        if not self._drafting:
            return None
        p = max(0, int(total_passes))
        return {
            "draft_mode": self._draft_mode,
            "draft_passes": p,
            "tokens_per_pass": round(int(total_tokens) / p, 3) if p else 0.0,
        }


class Inkling2Dialect:
    """Shared declarative :class:`ModelDialect` for Inkling-2 (Windows ``mode="pack"`` & Linux ``mode="hf"``).

    Unifies :class:`Inkling2BlockStream`, inline :class:`NameTrie` tool enforcement
    (with ``DROP``/``END``/forced ``T_STOP``), ``thinking_budget``, and opt-in
    :class:`loopguard.LoopWatch` (disabled by default to preserve current Inkling-2 behavior).
    """

    tool_parse_layer: Literal["text", "token_id"] = "token_id"

    def __init__(
        self,
        fmt: Any,
        *,
        mode: Literal["pack", "hf"] = "pack",
        eos_ids: Optional[Sequence[int]] = None,
        enable_loop_guard: bool = False,
    ) -> None:
        if mode not in ("pack", "hf"):
            raise ValueError(f"unsupported Inkling2Dialect mode={mode!r}; expected 'pack' or 'hf'")
        self.fmt = fmt
        self.mode: Literal["pack", "hf"] = mode
        self.enable_loop_guard: bool = bool(enable_loop_guard)
        self.arch: str = ARCHITECTURE if mode == "pack" else HF_INKLING2_ARCH
        self.bridge_strategy: Literal["reprefill", "inline_inject", "none"] = (
            "inline_inject" if mode == "pack" else "none"
        )
        self.required_tool_strategy: Literal["post_fallback", "inline_trie", "none"] = (
            "inline_trie" if mode == "pack" else "none"
        )

        tok_info = _extract_ink2_token_ids(fmt)
        self.t_model: int = tok_info["t_model"]
        self.t_thinking: int = tok_info["t_thinking"]
        self.t_text: int = tok_info["t_text"]
        self.t_end: int = tok_info["t_end"]
        self.t_stop: int = tok_info["t_stop"]
        self.t_call: int = tok_info["t_call"]
        self.special_ids: FrozenSet[int] = tok_info["special"]

        default_eos = (self.t_stop,) if (mode == "pack" and self.t_stop >= 0) else INKLING2_HF_EOS_IDS
        self.eos_ids: Tuple[int, ...] = tuple(int(x) for x in (eos_ids if eos_ids is not None else default_eos))
        self.think_start_id: int = self.t_thinking
        self.think_end_id: int = self.t_end

        if hasattr(fmt, "digit_ids"):
            self.digit_ids = np.asarray(fmt.digit_ids, dtype=np.int32)
        else:
            digs: List[int] = []
            for d in range(10):
                enc = fmt.encode(str(d)) if hasattr(fmt, "encode") else []
                if len(enc) == 1:
                    digs.append(int(enc[0]))
            self.digit_ids = np.asarray(digs, dtype=np.int32)

    def normalize_prepared(self, prepared: tuple, params: ChatParams) -> PreparedTurn:
        """Convert legacy Ink2 2-tuple ``(ids, in_answer)`` or 3-tuple ``(ids, start, plan)``."""
        if len(prepared) == 3:
            ids_raw, start_mode, plan = prepared
            arr = np.ascontiguousarray(np.asarray(ids_raw, dtype=np.int32).ravel())
            vis = ids_raw if isinstance(ids_raw, PromptIds) else None
            return PreparedTurn(
                prompt_ids=arr,
                in_reasoning=(str(start_mode) == "reasoning"),
                start_mode=str(start_mode),
                visual=vis,
                tool_plan=plan,
                legacy_tuple=prepared,
            )
        ids_raw, flag = prepared[0], prepared[1]
        arr = np.ascontiguousarray(np.asarray(ids_raw, dtype=np.int32).ravel())
        vis = getattr(prepared, "visual", None) or (ids_raw if isinstance(ids_raw, PromptIds) else None)
        if self.mode == "pack":
            in_answer = bool(flag)
            return PreparedTurn(
                prompt_ids=arr,
                in_reasoning=False,
                start_mode="content" if in_answer else "free",
                visual=vis,
                legacy_tuple=prepared,
            )
        return PreparedTurn(
            prompt_ids=arr,
            in_reasoning=bool(flag),
            start_mode="free",
            visual=vis,
            legacy_tuple=prepared,
        )

    def prepare_turn(self, params: ChatParams, *, vision: Any = None, max_ctx: int = 0) -> PreparedTurn:
        if self.mode == "hf":
            from ..vision import PreparedVisual, error_text, split_images

            messages, sources = split_images(params.messages, is_inkling2=True)
            if sources and vision is None:
                raise RequestError(
                    "only text content is supported: image input is not configured "
                    "(the Inkling-2 image encoder needs the Linux engine library built with YSKN_WITH_INK2 "
                    "and a model folder with its image tower)"
                )
            kw = dict(params.template_kwargs)
            if params.tools:
                kw["tools"] = params.tools
            try:
                from jinja2.exceptions import TemplateError

                prompt, in_reasoning = self.fmt.prompt(messages, **kw)
            except TemplateError as ex:
                raise RequestError("the chat template does not accept these messages: %s" % ex) from ex
            prompt_arr = np.ascontiguousarray(np.asarray(prompt, dtype=np.int32).ravel())
            if sources:
                ctx = int(max_ctx) if max_ctx > 0 else 131072
                try:
                    vis_prompt, visual = vision.prepare(prompt_arr, sources, self.fmt, ctx - HF_CONTEXT_MARGIN, ctx)
                except RequestError:
                    raise
                except ValueError as ex:
                    raise RequestError("image input: %s" % error_text(ex)) from ex
                except Exception as ex:
                    raise YasakaniError("image input failed: %s" % error_text(ex)) from ex
                vis_arr = np.ascontiguousarray(np.asarray(vis_prompt, dtype=np.int32).ravel())
                return PreparedTurn(
                    prompt_ids=vis_arr,
                    in_reasoning=bool(in_reasoning),
                    start_mode="free",
                    visual=visual,
                    legacy_tuple=PreparedVisual(vis_arr, bool(in_reasoning), visual),
                )
            return PreparedTurn(
                prompt_ids=prompt_arr,
                in_reasoning=bool(in_reasoning),
                start_mode="free",
                legacy_tuple=(prompt_arr, bool(in_reasoning)),
            )

        # ---- mode == "pack" ----
        from ..inkling2 import IMAGE_TOKEN, _part_kind

        has_media = any(
            isinstance(m.get("content"), list) and any(_part_kind(q) for q in m["content"])
            for m in params.messages
        )
        if has_media:
            from .. import inkling2_vision as V

            messages_mm: List[dict] = []
            sources_mm: List[Tuple[int, dict]] = []
            for i, m in enumerate(params.messages):
                content = m.get("content")
                if isinstance(content, list) and any(_part_kind(q) for q in content):
                    if any(_part_kind(q) == "video" for q in content):
                        raise RequestError("messages[%d]: video is not supported (only still images)" % i)
                    if m.get("role") not in ("user", "tool"):
                        raise RequestError("messages[%d]: images are supported only in user and tool messages" % i)
                    parts: List[dict] = []
                    for q in content:
                        if _part_kind(q) == "image":
                            sources_mm.append((i, q))
                            parts.append({"type": "image"})
                        elif isinstance(q, str):
                            parts.append({"type": "text", "text": q})
                        elif isinstance(q, dict) and q.get("type") in ("text", "input_text", None):
                            parts.append({"type": "text", "text": str(q.get("text", ""))})
                        else:
                            raise RequestError(
                                "messages[%d]: content part %s is not supported for this model"
                                % (i, repr(q.get("type") if isinstance(q, dict) else type(q).__name__)[:60])
                            )
                    msg_mm = dict(m, content=parts)
                elif isinstance(content, list):
                    if any(isinstance(q, dict) and q.get("type") not in ("text", None) for q in content):
                        raise RequestError("messages[%d]: only text content is supported for this model" % i)
                    msg_mm = dict(m, content="".join(str(q.get("text", "")) for q in content if isinstance(q, dict)))
                else:
                    msg_mm = dict(m)
                if msg_mm.get("tool_calls"):
                    calls = []
                    for k, c in enumerate(msg_mm["tool_calls"]):
                        f = c.get("function") if isinstance(c, dict) else None
                        args_v = f.get("arguments") if isinstance(f, dict) else None
                        if isinstance(args_v, str):
                            try:
                                args_v = json.loads(args_v) if args_v.strip() else {}
                            except ValueError:
                                raise RequestError("messages[%d].tool_calls[%d]: arguments is not valid JSON" % (i, k))
                            c = dict(c, function=dict(f, arguments=args_v))
                        calls.append(c)
                    msg_mm["tool_calls"] = calls
                messages_mm.append(msg_mm)

            if vision is None:
                raise RequestError("image input is not available: %s" % V.NO_TOWER)
            if len(sources_mm) > V.MAX_IMAGES:
                raise RequestError(
                    "image input: at most %d images are supported per request (got %d)"
                    % (V.MAX_IMAGES, len(sources_mm))
                )
            cap = int(getattr(vision, "max_image_tokens", V.DEFAULT_IMAGE_TOKENS))
            req_lim = int(getattr(vision, "max_request_tokens", cap * 8))
            allow_local = getattr(vision, "allow_local_files", None)
            images_prep = []
            for i, q in sources_mm:
                try:
                    t_kind = q.get("type")
                    x = (
                        q.get("image_url")
                        if t_kind == "image_url"
                        else (q.get("image_url", q.get("image")) if t_kind == "input_image" else q.get("image", q.get("image_url")))
                    )
                    if isinstance(x, dict):
                        x = x.get("url")
                    if isinstance(x, V.PreparedImage):
                        im_p = x if x.tokens <= cap else V.prepare_rgb(x.rgb, cap)
                    elif isinstance(x, (bytes, bytearray, memoryview)):
                        im_p = V.prepare_image(bytes(x), cap)
                    elif isinstance(x, str) and x:
                        im_p = V.prepare_image(V.source_bytes(x, allow_local_files=allow_local), cap)
                    else:
                        raise V.VisionError(
                            "an image part needs its image: a data:image/...;base64 URI, file bytes, or a local path (with %s)"
                            % V.LOCAL_FILES_HINT
                        )
                    images_prep.append(im_p)
                except V.VisionError as ex:
                    raise RequestError("messages[%d]: image input: %s" % (i, ex)) from None
                except ImportError as ex:
                    raise YasakaniError(str(ex)) from ex
            try:
                total_img_tok = V.check_request(images_prep, cap, req_lim)
            except V.VisionError as ex:
                raise RequestError("image input: %s" % ex) from None

            try:
                from jinja2.exceptions import TemplateError

                if not params.tools:
                    ids_mm, in_answer_mm = self.fmt.prompt(messages_mm, params.template_kwargs)
                    out_rest: Tuple[Any, ...] = (bool(in_answer_mm),)
                    start_m = "content" if in_answer_mm else "free"
                    plan_mm = None
                else:
                    call_mm: Optional[str] = None
                    if params.tool_choice == "required":
                        call_mm = params.tools[0]["function"]["name"] if len(params.tools) == 1 else ""
                    ids_mm, start_m, ban_first_mm = self.fmt.tool_prompt(
                        messages_mm, params.tools, params.template_kwargs, call_mm
                    )
                    trie_mm = self.fmt.name_trie(params.tools) if call_mm == "" else None
                    plan_mm = {"call": call_mm, "ban_first": ban_first_mm, "trie": trie_mm}
                    out_rest = (start_m, plan_mm)
            except TemplateError as ex:
                raise RequestError("the chat template does not accept these messages: %s" % ex) from ex
            except YasakaniError as ex:
                raise RequestError(str(ex)) from ex

            if sum(1 for t in ids_mm if t == IMAGE_TOKEN) != len(images_prep):
                raise RequestError(
                    "the text of the messages contains the image placeholder <|unused_200054|>, which is reserved for images"
                )
            expanded = PromptIds()
            placed = []
            k_img = 0
            for t in ids_mm:
                if t == IMAGE_TOKEN:
                    im_cur = images_prep[k_img]
                    k_img += 1
                    placed.append((len(expanded), im_cur))
                    expanded.extend([IMAGE_TOKEN] * int(im_cur.tokens))
                else:
                    expanded.append(int(t))
            expanded.images = tuple(placed)
            expanded.image_tokens = total_img_tok
            arr_mm = np.ascontiguousarray(np.asarray(expanded, dtype=np.int32).ravel())
            return PreparedTurn(
                prompt_ids=arr_mm,
                in_reasoning=(str(start_m) == "reasoning"),
                start_mode=str(start_m),
                visual=expanded,
                tool_plan=plan_mm,
                legacy_tuple=(expanded,) + out_rest,
            )

        clean_msgs: List[dict] = []
        for i, m in enumerate(params.messages):
            msg = dict(m)
            if isinstance(msg.get("content"), list):
                if any(isinstance(q, dict) and q.get("type") not in ("text", None) for q in msg["content"]):
                    raise RequestError("messages[%d]: only text content is supported for this model" % i)
                msg["content"] = "".join(str(q.get("text", "")) for q in msg["content"] if isinstance(q, dict))
            if msg.get("tool_calls"):
                calls = []
                for k, c in enumerate(msg["tool_calls"]):
                    f = c.get("function") if isinstance(c, dict) else None
                    args = f.get("arguments") if isinstance(f, dict) else None
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except ValueError:
                            raise RequestError("messages[%d].tool_calls[%d]: arguments is not valid JSON" % (i, k))
                        c = dict(c, function=dict(f, arguments=args))
                    calls.append(c)
                msg["tool_calls"] = calls
            clean_msgs.append(msg)

        try:
            from jinja2.exceptions import TemplateError

            if not params.tools:
                ids_list, in_answer = self.fmt.prompt(clean_msgs, params.template_kwargs)
                arr = np.ascontiguousarray(np.asarray(ids_list, dtype=np.int32).ravel())
                return PreparedTurn(
                    prompt_ids=arr,
                    in_reasoning=False,
                    start_mode="content" if in_answer else "free",
                    legacy_tuple=(ids_list, bool(in_answer)),
                )
            call: Optional[str] = None
            offered_tools = list(params.tools)
            tc_raw: Any = params.tool_choice
            forced_name: Optional[str] = None
            if isinstance(tc_raw, dict):
                if tc_raw.get("type") == "function" and isinstance(tc_raw.get("function"), dict):
                    fn_nm = tc_raw["function"].get("name")
                    if isinstance(fn_nm, str) and fn_nm:
                        forced_name = fn_nm
                elif tc_raw.get("type") in ("tool", "function") and isinstance(tc_raw.get("name"), str) and tc_raw["name"]:
                    forced_name = tc_raw["name"]
            if forced_name is not None:
                matched = [t for t in offered_tools if ((t.get("function") or t).get("name") == forced_name)]
                if not matched:
                    raise RequestError(f"tool_choice names a function that is not in tools: {forced_name!r}")
                offered_tools = matched
                call = forced_name
            elif tc_raw == "required" or (isinstance(tc_raw, dict) and tc_raw.get("type") in ("any", "required")):
                call = offered_tools[0]["function"]["name"] if len(offered_tools) == 1 else ""
            ids_list, start_mode, ban_first = self.fmt.tool_prompt(
                clean_msgs, offered_tools, params.template_kwargs, call
            )
            trie = self.fmt.name_trie(offered_tools) if call == "" else None
            plan = {"call": call, "ban_first": ban_first, "trie": trie}
            arr = np.ascontiguousarray(np.asarray(ids_list, dtype=np.int32).ravel())
            return PreparedTurn(
                prompt_ids=arr,
                in_reasoning=(start_mode == "reasoning"),
                start_mode=str(start_mode),
                tool_plan=plan,
                legacy_tuple=(ids_list, start_mode, plan),
            )
        except TemplateError as ex:
            raise RequestError("the chat template does not accept these messages: %s" % ex) from ex
        except YasakaniError as ex:
            raise RequestError(str(ex)) from ex

    def create_output_stream(
        self,
        prepared: PreparedTurn,
        params: ChatParams,
        *,
        eos_ids: Tuple[int, ...],
        force_answer_mode: bool = False,
        strip_g4_header: Optional[bool] = None,
    ) -> Inkling2BlockStream:
        from ..opencc_filter import should_convert_answer

        conv_ans = should_convert_answer(params)
        if self.mode == "hf":
            return Inkling2BlockStream(
                self.fmt,
                mode="hf",
                hidden_ids=eos_ids,
                tools=bool(params.tools),
                start="content" if force_answer_mode else "head",
                convert_answer=conv_ans,
            )
        plan = prepared.tool_plan
        if plan is None:
            start = "content" if (force_answer_mode or prepared.start_mode == "content") else "head"
            return Inkling2BlockStream(
                self.fmt,
                mode="pack",
                hidden_ids=eos_ids,
                tools=False,
                start=start,
                convert_answer=conv_ans,
            )
        pin_names = [t["function"]["name"] for t in (params.tools or ())] if plan.get("call") is not None else ()
        return Inkling2BlockStream(
            self.fmt,
            mode="pack",
            hidden_ids=eos_ids,
            tools=True,
            start="content" if force_answer_mode else prepared.start_mode,
            call_name=plan.get("call") or "",
            pin_names=pin_names,
            convert_answer=conv_ans,
        )

    def create_tool_filter(self, params: ChatParams) -> Optional[Any]:
        return None  # Inkling-2 parses tool blocks at the token-ID layer

    def create_loop_watch(
        self,
        prepared: PreparedTurn,
        params: ChatParams,
        *,
        base: int = 0,
        in_reasoning: Optional[bool] = None,
    ) -> Optional[loopguard.LoopWatch]:
        if not self.enable_loop_guard or not bool(params.loop_guard) or bool(params.ignore_eos):
            return None
        in_r = prepared.in_reasoning if in_reasoning is None else bool(in_reasoning)
        return loopguard.LoopWatch(
            self.think_end_id,
            self.digit_ids,
            in_r,
            base=int(base),
            budget=0,
            loops=True,
        )

    def _after_thinking_plan(self, plan: Optional[Dict[str, Any]]) -> Tuple[Tuple[int, ...], Any]:
        if plan is None:
            return (self.t_model, self.t_text), None
        call = plan.get("call")
        if call:
            return tuple(int(x) for x in self.fmt.call_header(call)), None
        if call == "":
            return (self.t_model,), INK2_NAME_MARKER
        return (self.t_model,), (self.t_thinking,)

    def init_constraint_state(self, prepared: PreparedTurn, params: ChatParams) -> Dict[str, Any]:
        """Initialize mutable inline-constraint state for ``on_token_constraint`` / ``should_drop_token``."""
        if self.mode != "pack":
            return {}
        plan = prepared.tool_plan
        trie = None
        name_node = None
        after_thinking, after_ban = self._after_thinking_plan(plan)
        if plan is not None and plan.get("call") is not None:
            trie = plan.get("trie")
            if trie is None:
                if plan["call"] == "":
                    trie = self.fmt.name_trie(params.tools or ())
                else:
                    trie = NameTrie(self.fmt, [plan["call"]])
            if prepared.start_mode == "head":
                name_node = trie.root
        return {
            "plan": plan,
            "trie": trie,
            "name_node": name_node,
            "ban_pending": None,
            "more_stage": None,
            "after_thinking": after_thinking,
            "after_ban": after_ban,
        }

    def initial_constraint(self, prepared: PreparedTurn, params: ChatParams) -> Optional[TokenConstraint]:
        if self.mode != "pack":
            return None
        plan = prepared.tool_plan
        if not plan or not plan.get("ban_first"):
            return None
        bf = plan["ban_first"]
        if isinstance(bf, (AllowSet, frozenset)):
            return TokenConstraint(allow_ids=AllowSet(int(x) for x in bf))
        return TokenConstraint(ban_ids=tuple(int(x) for x in bf))

    def should_drop_token(self, tid: int, state: Dict[str, Any]) -> bool:
        """Stage 1 pre-drop check for Inkling-2 post-call header validation (``DROP``)."""
        if state.get("more_stage") == "head":
            state["more_stage"] = None
            trie = state.get("trie")
            if trie is not None and int(tid) not in trie.root:
                return True
        return False

    def on_token_constraint(
        self,
        tid: int,
        prev_mode: str,
        stream: Any,
        state: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[TokenConstraint]]:
        if self.mode != "pack" or not state:
            return None, None

        tok = int(tid)
        plan = state.get("plan")
        trie = state.get("trie")
        next_allow: Optional[AllowSet] = None
        next_ban: Tuple[int, ...] = ()
        forced: Tuple[int, ...] = ()

        # 1. Advance active NameTrie node or pending post-T_MODEL ban/allow mask
        if state.get("name_node") is not None and trie is not None:
            node = state["name_node"].get(tok) if tok != trie.end else None
            state["name_node"] = node
            if node is not None:
                next_allow = AllowSet(int(x) for x in node)
        elif tok == self.t_model and state.get("ban_pending") is not None:
            pending = state["ban_pending"]
            state["ban_pending"] = None
            if pending == INK2_NAME_MARKER and trie is not None:
                state["name_node"] = trie.root
                next_allow = AllowSet(int(x) for x in trie.root)
            elif isinstance(pending, (AllowSet, frozenset)):
                next_allow = AllowSet(int(x) for x in pending)
            else:
                next_ban = tuple(int(x) for x in pending)

        # 2. Post-call header re-entry stage
        if state.get("more_stage") == "end":
            state["more_stage"] = None
            if tok == self.t_model and trie is not None:
                state["more_stage"] = "head"
                state["name_node"] = trie.root
                next_allow = AllowSet(set(int(x) for x in trie.root) | set(self.special_ids))

        # 3. Forced call completion or malformed-call retry gate
        if trie is not None and prev_mode == "call" and tok == self.t_end:
            if int(getattr(stream, "tool_calls", 0)) > 0:
                forced = (self.t_stop,)
            else:
                state["more_stage"] = "end"
                next_allow = AllowSet({self.t_model, self.t_stop})
        elif (
            plan is not None
            and plan.get("call") is not None
            and prev_mode == "reasoning"
            and tok == self.t_end
            and int(getattr(stream, "tool_calls", 0)) == 0
        ):
            state["ban_pending"] = state.get("after_ban")
            forced = tuple(int(x) for x in state.get("after_thinking", ()))
        elif (
            plan is not None
            and plan.get("call") is not None
            and prev_mode == "reasoning"
            and tok == self.t_model
            and int(getattr(stream, "tool_calls", 0)) == 0
        ):
            if plan["call"]:
                forced = tuple(int(x) for x in self.fmt.call_header(plan["call"])[1:])
            elif trie is not None:
                state["name_node"] = trie.root
                next_allow = AllowSet(int(x) for x in trie.root)

        if forced or next_allow is not None or next_ban:
            return None, TokenConstraint(forced_ids=forced, allow_ids=next_allow, ban_ids=next_ban)
        return None, None

    def on_bridge(self, state: Dict[str, Any], plan: Optional[Dict[str, Any]]) -> None:
        """Arm post-thinking constraint state when ``thinking_budget`` interrupts reasoning."""
        if self.mode == "pack" and plan is not None and state:
            state["ban_pending"] = state.get("after_ban")

    def loop_bridge_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> np.ndarray:
        if self.mode == "hf":
            return np.zeros(0, dtype=np.int32)
        return np.asarray(self.think_close_ids(plan=plan), dtype=np.int32)

    def think_close_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> Tuple[int, ...]:
        if self.mode == "hf":
            return ()
        after_thinking, _ = self._after_thinking_plan(plan)
        return (self.t_end,) + after_thinking

    def loop_notice(self, kind: str) -> Optional[str]:
        return None

    def required_tool_grammar(
        self,
        tools: Sequence[dict],
        tool_choice: Optional[str],
    ) -> Tuple[Any, Tuple[int, ...], Tuple[int, ...]]:
        raise NotImplementedError("Inkling-2 enforces required tools via inline NameTrie constraints")

    def parse_relaxed_tool_call(self, inner_text: str, tools: Sequence[dict]) -> Optional[Dict[str, Any]]:
        return parse_call(inner_text)

    def special_ids_for_mask(self, eos_ids: Tuple[int, ...], suppressed_ids: FrozenSet[int]) -> FrozenSet[int]:
        return self.special_ids | frozenset(int(x) for x in eos_ids) | frozenset(int(x) for x in suppressed_ids)

    def stop_prefix_tokens(
        self,
        ids: np.ndarray,
        in_reasoning: bool,
        eos_ids: Tuple[int, ...],
        stops: Sequence[str],
    ) -> int:
        arr = np.asarray(ids, dtype=np.int32).ravel()
        if not stops or arr.size == 0:
            return int(arr.size)
        sf = StopFilter(stops)
        st = Inkling2BlockStream(self.fmt, mode=self.mode, hidden_ids=eos_ids)
        for i in range(int(arr.size)):
            for kind, text in st.feed_token(int(arr[i])):
                if kind == "content":
                    sf.push(text)
                    if sf.hit:
                        return i + 1
        return int(arr.size)


# ---- Declarative ModelSpec hooks (Pack + HF) ------------------------------------------------------------------------
def _load_ink2_pack(root: Any, **kw: Any) -> Ink2Pack:
    return Ink2Pack.load(root)


def _load_ink2_hf_pack(root: Any, **kw: Any) -> ModelPack:
    return ModelPack.load(root, hf_inkling2=True)


def _build_ink2_pack_dialect(fmt: Any, **kw: Any) -> Inkling2Dialect:
    return Inkling2Dialect(
        fmt,
        mode="pack",
        eos_ids=kw.get("eos_ids"),
        enable_loop_guard=bool(kw.get("enable_loop_guard", False)),
    )


def _build_ink2_hf_dialect(fmt: Any, **kw: Any) -> Inkling2Dialect:
    return Inkling2Dialect(
        fmt,
        mode="hf",
        eos_ids=kw.get("eos_ids"),
        enable_loop_guard=bool(kw.get("enable_loop_guard", False)),
    )


def _build_ink2_pack_adapter(engine: Any, **kw: Any) -> Ink2WinEngineAdapter:
    return Ink2WinEngineAdapter(engine, stop_ids=kw.get("stop_ids"))


def _build_ink2_hf_adapter(engine: Any, **kw: Any) -> LibYsknEngineAdapter:
    return LibYsknEngineAdapter(engine)


def _build_ink2_pack_draft_policy(mode: str = "auto", **kw: Any) -> Ink2GovernorDraftPolicy:
    return Ink2GovernorDraftPolicy(mode=mode)  # type: ignore[arg-type]


def _build_ink2_hf_draft_policy(mode: str = "auto", **kw: Any) -> NativeBatchDraftPolicy:
    return NativeBatchDraftPolicy(mode=mode)  # type: ignore[arg-type]


def _ink2_plan_context(pack: Any, args: Any, det: Any) -> Any:
    from .. import gpu
    return gpu.ink2_context(pack, det) if hasattr(gpu, "ink2_context") else None


def _ink2_kv_bytes(config: Any, **opts: Any) -> int:
    cfg = config if isinstance(config, dict) else {}
    return bytes_per_position(cfg, mxfp8=bool(opts.get("mxfp8", False)), rotg4=bool(opts.get("rotg4", False)))


def _ink2_vision_vram(pack: Any, **opts: Any) -> float:
    return vision_plan_mib(pack, **opts)


def _ink2_configure_server(cfg: Any, pack_or_opts: Any = None) -> Any:
    cfg.effort_aliases = dict(EFFORT_ALIASES)
    cfg.keep_tool_ids = True
    cfg.sampling_defaults = dict(INKLING2_SAMPLING_DEFAULTS)
    cfg.vision_parts = True
    return cfg


def _ink2_hf_configure_server(cfg: Any, pack_or_opts: Any = None) -> Any:
    cfg.hf_inkling2 = True
    cfg.effort_aliases = dict(EFFORT_ALIASES)
    cfg.keep_tool_ids = True
    cfg.sampling_defaults = dict(INKLING2_SAMPLING_DEFAULTS)
    cfg.vision_parts = False
    return cfg


INKLING2_SPEC = ModelSpec(
    name="inkling2",
    priority=10,
    arch_aliases=(ARCHITECTURE,),
    caps=ModelCaps(
        supports_thinking=True,
        supports_thinking_budget=True,
        supports_tools=True,
        supports_tool_choice_required=True,
        supports_response_format=False,
        supports_vision=True,
        supports_parallel=False,
        supports_suppress=False,
        supports_steer=False,
        supports_loop_adapter=False,
        supports_yarn2=False,
        supports_wide_check=False,
        supports_copy_edit=True,
        keep_tool_ids=True,
        vision_parts_in_tool_role=True,
        full_vocab_sampling=True,
        default_loop_omega=0.0,
    ),
    sampling_defaults=dict(INKLING2_SAMPLING_DEFAULTS),
    effort_aliases=dict(EFFORT_ALIASES),
    eos_ids_default=INKLING2_PACK_EOS_IDS,
    vocab_size_default=200058,
    hidden_size_default=2304,
    context_margin=PACK_CONTEXT_MARGIN,
    min_output_room=0,
    min_tool_output_room=0,
    load_pack=_load_ink2_pack,
    build_dialect=_build_ink2_pack_dialect,
    build_adapter=_build_ink2_pack_adapter,
    build_draft_policy=_build_ink2_pack_draft_policy,
    memory_hooks=MemoryProfileHooks(
        plan_context=_ink2_plan_context,
        kv_bytes_per_token=_ink2_kv_bytes,
        vision_vram_mib=_ink2_vision_vram,
    ),
    configure_server=_ink2_configure_server,
)

INKLING2_HF_SPEC = ModelSpec(
    name="inkling2_hf",
    priority=70,
    arch_aliases=(),
    hf_model_types=(HF_INKLING2_ARCH, "inkling2_loop_text"),
    require_no_manifest_for_hf=True,
    requires_opt_in_flag="allow_hf_inkling2",
    caps=ModelCaps(
        supports_thinking=True,
        supports_thinking_budget=False,
        supports_tools=True,
        supports_tool_choice_required=False,
        supports_response_format=False,
        supports_vision=True,
        supports_parallel=False,
        supports_suppress=False,
        supports_steer=False,
        supports_loop_adapter=False,
        supports_yarn2=False,
        supports_wide_check=False,
        supports_copy_edit=False,
        keep_tool_ids=True,
        vision_parts_in_tool_role=True,
        full_vocab_sampling=True,
        default_loop_omega=0.0,
    ),
    sampling_defaults=dict(INKLING2_SAMPLING_DEFAULTS),
    effort_aliases=dict(EFFORT_ALIASES),
    eos_ids_default=INKLING2_HF_EOS_IDS,
    vocab_size_default=200058,
    hidden_size_default=2304,
    context_margin=HF_CONTEXT_MARGIN,
    min_output_room=1024,
    min_tool_output_room=2048,
    load_pack=_load_ink2_hf_pack,
    build_dialect=_build_ink2_hf_dialect,
    build_adapter=_build_ink2_hf_adapter,
    build_draft_policy=_build_ink2_hf_draft_policy,
    memory_hooks=MemoryProfileHooks(
        plan_context=_ink2_plan_context,
        kv_bytes_per_token=_ink2_kv_bytes,
    ),
    configure_server=_ink2_hf_configure_server,
)


__all__ = [
    "INKLING2_SAMPLING_DEFAULTS",
    "INKLING2_PACK_EOS_IDS",
    "INKLING2_HF_EOS_IDS",
    "Inkling2BlockStream",
    "Ink2WinEngineAdapter",
    "Ink2GovernorDraftPolicy",
    "Inkling2Dialect",
    "INKLING2_SPEC",
    "INKLING2_HF_SPEC",
]
