# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Canonical 7-stage token consumption pipeline shared across all model families and execution modes.

Every emitted token passes through the exact same ordered stages regardless of
whether the engine operates in ``batch_poll`` or ``token_step`` mode:

    1. suppress    -> cancel check, dialect pre-drop, int32 buffer record
    2. decode      -> incremental OutputStream decode + dialect inline constraint update
    3. stop        -> StopFilter string holdback/cut, EOS check, text-layer ToolCallFilter
    4. single_tool -> tool call counting and ``parallel_tool_calls=False`` cutoff
    5. loopguard   -> position-independent repetition/digit/budget LoopWatch check
    6. budget      -> ``max_tokens``, ``thinking_budget``, and dialect forced/constraint routing
    7. emit        -> direct emission or ``tool_choice="required"`` answer buffering
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from .dialect import ModelDialect, OutputStreamProto, TokenConstraint
from .types import StopFilter


class TokenAction(IntEnum):
    """Action returned by :meth:`TokenPipeline.consume` / :meth:`TokenPipeline.consume_batch`."""

    CONTINUE = 0
    STOP_KEEP = 1        # keep through this token and stop (EOS / stop / single-tool / max_tokens / answer loop / END)
    STOP_DROP = 2        # discard this token and stop (Inkling-2 DROP / cancel)
    INJECT_TOKENS = 3    # inject ``forced_ids`` deterministically next (after_thinking / T_STOP / think_close)
    LOOP_BRIDGE = 4      # repetition/digits loop inside reasoning -> S4_THINK_BRIDGE
    BUDGET_BRIDGE = 5    # thinking_budget reached inside reasoning -> S4_THINK_BRIDGE
    CONSTRAINT_STEP = 6  # inline token constraint active -> S8_TOOL_INLINE_CONSTRAINED


@dataclass
class TokenDecision:
    """Decision returned after consuming one token or one batch chunk."""

    action: TokenAction
    finish: Optional[str] = None
    forced_ids: Tuple[int, ...] = ()
    next_constraint: Optional[TokenConstraint] = None
    loop_hit: Optional[Any] = None
    stop_sequence: Optional[str] = None


class TokenPipeline:
    """Canonical 7-stage single-token and batch-chunk consumption pipeline.

    Strict stage order on every token:
      1. ``suppress`` -> 2. ``decode`` -> 3. ``stop`` -> 4. ``single_tool``
      -> 5. ``loopguard`` -> 6. ``budget`` -> 7. ``emit``
    """

    STAGE_NAMES: Tuple[str, ...] = (
        "suppress",
        "decode",
        "stop",
        "single_tool",
        "loopguard",
        "budget",
        "emit",
    )

    def __init__(
        self,
        stream: OutputStreamProto,
        emit: Callable[[str, Any], None],
        *,
        max_tokens: int,
        eos_ids: Sequence[int] = (),
        ignore_eos: bool = False,
        stop_filter: Optional[StopFilter] = None,
        tool_filter: Optional[Any] = None,
        loop_watch: Optional[Any] = None,
        dialect: Optional[ModelDialect] = None,
        thinking_budget: int = 0,
        parallel_tool_calls: bool = True,
        buffer_answer_for_required_tool: bool = False,
        hidden_ids: Optional[Sequence[int]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        constraint_state: Optional[Dict[str, Any]] = None,
        initial_buf_cap: Optional[int] = None,
        on_stage_hook: Optional[Callable[[str, int], None]] = None,
    ) -> None:
        self.stream: OutputStreamProto = stream
        self.emit: Callable[[str, Any], None] = emit
        self.max_tokens: int = max(1, int(max_tokens))
        self.eos_set: FrozenSet[int] = frozenset(int(x) for x in eos_ids)
        self.ignore_eos: bool = bool(ignore_eos)
        self.stop_filter: Optional[StopFilter] = stop_filter
        self.tool_filter: Optional[Any] = tool_filter
        self.loop_watch: Optional[Any] = loop_watch
        self.dialect: Optional[ModelDialect] = dialect
        self.thinking_budget: int = max(0, int(thinking_budget))
        self.parallel_tool_calls: bool = bool(parallel_tool_calls)
        self.buffer_answer_for_required_tool: bool = bool(buffer_answer_for_required_tool)
        self.hidden_ids: FrozenSet[int] = (
            self.eos_set if hidden_ids is None else frozenset(int(x) for x in hidden_ids)
        )
        self.cancel_check: Optional[Callable[[], bool]] = cancel_check
        self.cstate: Dict[str, Any] = {} if constraint_state is None else constraint_state
        self.on_stage_hook: Optional[Callable[[str, int], None]] = on_stage_hook

        cap = int(initial_buf_cap) if initial_buf_cap is not None else min(max(self.max_tokens + 64, 64), 131072)
        self.gen_arr: np.ndarray = np.empty(max(64, cap), dtype=np.int32)
        self.gen_len: int = 0

        self.tool_calls: int = 0
        self.seen_tool_call: bool = False
        self.single_tool_stop: bool = False
        self.buffered_answer: List[Tuple[str, Any]] = []
        self.stop_triggered: bool = False
        self.stop_sequence: Optional[str] = None
        self.eos_triggered: bool = False
        self.loop_hit: Optional[Any] = None
        self.budget_closed: bool = False
        self.last_finish: Optional[str] = None
        self.current_constraint: Optional[TokenConstraint] = None
        self._pre_drop_fn: Optional[Callable[[int, Dict[str, Any]], bool]] = (
            getattr(dialect, "should_drop_token", None) if dialect is not None else None
        )

    @property
    def generated_ids(self) -> np.ndarray:
        """Contiguous int32 view of all accepted token IDs consumed so far."""
        return self.gen_arr[:self.gen_len]

    def _append_token_id(self, tid: int) -> None:
        if self.gen_len >= self.gen_arr.size:
            nxt = np.empty(self.gen_arr.size * 2, dtype=np.int32)
            nxt[:self.gen_len] = self.gen_arr
            self.gen_arr = nxt
        self.gen_arr[self.gen_len] = tid
        self.gen_len += 1

    def _emit_or_buf(self, kind: str, item: Any) -> None:
        if not self.buffer_answer_for_required_tool:
            self.emit(kind, item)
            return
        if kind == "tool_call":
            self.seen_tool_call = True
            if self.buffered_answer:
                for bk, bi in self.buffered_answer:
                    self.emit(bk, bi)
                self.buffered_answer.clear()
            self.emit(kind, item)
        elif kind == "content" and not self.seen_tool_call:
            self.buffered_answer.append((kind, item))
        else:
            self.emit(kind, item)

    def _process_raw_events(self, raw_events: Sequence[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
        """Apply Stage 3 stop-string filtering and text-layer tool parsing to stream events."""
        out: List[Tuple[str, Any]] = []
        stopf = self.stop_filter
        toolf = self.tool_filter
        for kind, payload in raw_events:
            if kind == "tool_call":
                out.append(("tool_call", payload))
            elif kind == "content":
                text = stopf.push(payload) if stopf is not None else payload
                if text:
                    if toolf is not None:
                        for tk, ti in toolf.push(text):
                            out.append((tk, ti))
                    else:
                        out.append(("content", text))
            elif payload:
                out.append((kind, payload))
        return out

    def _filter_single_tool(self, events: Sequence[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
        """Apply Stage 4 tool-call counting and ``parallel_tool_calls=False`` truncation."""
        surviving: List[Tuple[str, Any]] = []
        for kind, payload in events:
            if self.single_tool_stop:
                break
            if kind == "tool_call":
                self.tool_calls += 1
                surviving.append((kind, payload))
                if not self.parallel_tool_calls:
                    self.single_tool_stop = True
                    break
            else:
                surviving.append((kind, payload))
        return surviving

    def consume(self, tid: int, *, _skip_loop_watch: bool = False) -> TokenDecision:
        """Consume a single generated token ID through all 7 canonical stages in strict order."""
        tok = int(tid)
        hook = self.on_stage_hook

        # ---- Stage 1: SUPPRESS (cancel / dialect pre-drop / int32 buffer append) ----
        if hook is not None:
            hook("suppress", tok)
        if self.cancel_check is not None and self.cancel_check():
            self.last_finish = "cancelled"
            return TokenDecision(TokenAction.STOP_DROP, finish="cancelled")
        if self._pre_drop_fn is not None and self._pre_drop_fn(tok, self.cstate):
            self.last_finish = "stop"
            return TokenDecision(TokenAction.STOP_DROP, finish="stop")
        self._append_token_id(tok)

        # ---- Stage 2: DECODE (incremental OutputStream + dialect inline constraint update) ----
        if hook is not None:
            hook("decode", tok)
        prev_mode = str(getattr(self.stream, "mode", "reasoning" if self.stream.in_reasoning else "content"))
        raw_events = self.stream.feed_token(tok)
        dialect_sig: Optional[str] = None
        dialect_constraint: Optional[TokenConstraint] = None
        if self.dialect is not None:
            dialect_sig, dialect_constraint = self.dialect.on_token_constraint(tok, prev_mode, self.stream, self.cstate)
            if dialect_sig == "DROP":
                self.gen_len -= 1
                self.last_finish = "stop"
                return TokenDecision(TokenAction.STOP_DROP, finish="stop")

        # ---- Stage 3: STOP (StopFilter string holdback/cut, EOS check, text-layer ToolCallFilter) ----
        if hook is not None:
            hook("stop", tok)
        processed_events = self._process_raw_events(raw_events)
        stop_hit = bool(self.stop_filter is not None and self.stop_filter.hit)
        if stop_hit:
            self.stop_triggered = True
            self.stop_sequence = self.stop_filter.hit_sequence if self.stop_filter is not None else None
        eos_hit = (not self.ignore_eos) and (tok in self.eos_set)
        if eos_hit:
            self.eos_triggered = True

        # ---- Stage 4: SINGLE-TOOL (tool call counting & parallel_tool_calls=False cutoff) ----
        if hook is not None:
            hook("single_tool", tok)
        surviving_events = self._filter_single_tool(processed_events)

        # ---- Stage 5: LOOPGUARD (position-independent LoopWatch check) ----
        if hook is not None:
            hook("loopguard", tok)
        step_loop_hit: Optional[Any] = None
        if (
            not _skip_loop_watch
            and self.loop_watch is not None
            and self.loop_hit is None
            and not (stop_hit or eos_hit or self.single_tool_stop or dialect_sig == "END")
        ):
            hit = self.loop_watch.check(self.gen_arr[:self.gen_len])
            if hit is not None:
                self.loop_hit = hit
                step_loop_hit = hit

        # ---- Stage 6: BUDGET (max_tokens, thinking_budget, and dialect constraint/forced routing) ----
        if hook is not None:
            hook("budget", tok)
        decision: TokenDecision
        if self.single_tool_stop:
            decision = TokenDecision(TokenAction.STOP_KEEP, finish="stop")
        elif stop_hit:
            decision = TokenDecision(TokenAction.STOP_KEEP, finish="stop", stop_sequence=self.stop_sequence)
        elif eos_hit:
            decision = TokenDecision(TokenAction.STOP_KEEP, finish="stop")
        elif dialect_sig == "END":
            decision = TokenDecision(TokenAction.STOP_KEEP, finish="stop")
        elif step_loop_hit is not None:
            if getattr(step_loop_hit, "where", "answer") == "reasoning":
                if getattr(step_loop_hit, "kind", "") == "budget":
                    decision = TokenDecision(TokenAction.BUDGET_BRIDGE, loop_hit=step_loop_hit)
                else:
                    decision = TokenDecision(TokenAction.LOOP_BRIDGE, loop_hit=step_loop_hit)
            else:
                decision = TokenDecision(TokenAction.STOP_KEEP, finish="length", loop_hit=step_loop_hit)
        elif self.gen_len >= self.max_tokens:
            decision = TokenDecision(TokenAction.STOP_KEEP, finish="length")
        elif (
            self.thinking_budget > 0
            and not self.ignore_eos
            and not self.budget_closed
            and self.stream.reasoning_budget_reached(self.thinking_budget)
        ):
            self.budget_closed = True
            decision = TokenDecision(TokenAction.BUDGET_BRIDGE)
        elif dialect_constraint is not None and dialect_constraint.forced_ids:
            rem_constraint = (
                TokenConstraint(
                    forced_ids=(),
                    allow_ids=dialect_constraint.allow_ids,
                    ban_ids=dialect_constraint.ban_ids,
                )
                if (dialect_constraint.allow_ids is not None or dialect_constraint.ban_ids)
                else None
            )
            decision = TokenDecision(
                TokenAction.INJECT_TOKENS,
                forced_ids=dialect_constraint.forced_ids,
                next_constraint=rem_constraint,
            )
        elif dialect_constraint is not None and (
            dialect_constraint.allow_ids is not None or dialect_constraint.ban_ids
        ):
            decision = TokenDecision(TokenAction.CONSTRAINT_STEP, next_constraint=dialect_constraint)
        else:
            decision = TokenDecision(TokenAction.CONTINUE)

        self.current_constraint = decision.next_constraint
        if decision.action in (TokenAction.STOP_KEEP, TokenAction.STOP_DROP) and decision.finish:
            self.last_finish = decision.finish

        # ---- Stage 7: EMIT (direct emit or required-tool answer buffering) ----
        if hook is not None:
            hook("emit", tok)
        for kind, payload in surviving_events:
            self._emit_or_buf(kind, payload)

        return decision

    def consume_batch(self, ids: Sequence[int] | np.ndarray) -> TokenDecision:
        """Consume a growing ID array from a ``batch_poll`` engine with position-independent clamping.

        Evaluates ``loop_watch.check(ids)`` up front so ``cut_at = max(self.gen_len, hit.at)``
        never exposes tokens past the exact trigger position regardless of polling cadence,
        then feeds ``ids[self.gen_len:cut_at]`` through the exact same 7-stage :meth:`consume`.
        """
        arr = np.asarray(ids, dtype=np.int32).ravel()
        if (
            self.loop_watch is not None
            and self.loop_hit is None
            and not self.stop_triggered
            and not self.single_tool_stop
        ):
            hit = self.loop_watch.check(arr)
            if hit is not None:
                self.loop_hit = hit

        if self.loop_hit is not None:
            cut_at = min(int(arr.size), max(self.gen_len, int(self.loop_hit.at)))
        else:
            cut_at = int(arr.size)

        for i in range(self.gen_len, cut_at):
            dec = self.consume(int(arr[i]), _skip_loop_watch=True)
            if dec.action != TokenAction.CONTINUE:
                if (
                    self.loop_hit is not None
                    and self.gen_len < int(self.loop_hit.at)
                    and (self.stop_triggered or self.eos_triggered or self.single_tool_stop)
                ):
                    self.loop_hit = None
                return dec

        if self.loop_hit is not None:
            hit = self.loop_hit
            if getattr(hit, "where", "answer") == "reasoning":
                if getattr(hit, "kind", "") == "budget":
                    return TokenDecision(TokenAction.BUDGET_BRIDGE, loop_hit=hit)
                return TokenDecision(TokenAction.LOOP_BRIDGE, loop_hit=hit)
            self.last_finish = "length"
            return TokenDecision(TokenAction.STOP_KEEP, finish="length", loop_hit=hit)

        return TokenDecision(TokenAction.CONTINUE)

    def flush_reasoning(self) -> None:
        """Flush pending UTF-8 / OpenCC reasoning state before loop-guard notices or constrained answer transition."""
        fn = getattr(self.stream, "flush_reasoning", None)
        if callable(fn):
            for kind, payload in fn():
                self._emit_or_buf(kind, payload)

    def flush(self) -> None:
        """Flush ``stream -> stop_filter -> tool_filter`` in canonical order (``S10_FLUSH``)."""
        if not self.single_tool_stop and not self.stop_triggered:
            raw = self.stream.flush()
            if raw:
                proc = self._process_raw_events(raw)
                if self.stop_filter is not None and self.stop_filter.hit:
                    self.stop_triggered = True
                    self.stop_sequence = self.stop_filter.hit_sequence
                for kind, payload in self._filter_single_tool(proc):
                    self._emit_or_buf(kind, payload)

        if not self.single_tool_stop and self.stop_filter is not None:
            tail = self.stop_filter.flush()
            if tail:
                if self.tool_filter is not None:
                    proc_tail = list(self.tool_filter.push(tail))
                    for kind, payload in self._filter_single_tool(proc_tail):
                        self._emit_or_buf(kind, payload)
                else:
                    self._emit_or_buf("content", tail)

        if not self.single_tool_stop and self.tool_filter is not None:
            flushed = list(self.tool_filter.flush())
            for kind, payload in self._filter_single_tool(flushed):
                self._emit_or_buf(kind, payload)

    def flush_buffered_answer(self) -> None:
        """Release any answer chunks held back while waiting for a required tool call."""
        if self.buffered_answer:
            for bk, bi in self.buffered_answer:
                self.emit(bk, bi)
            self.buffered_answer.clear()


__all__ = [
    "TokenAction",
    "TokenDecision",
    "TokenPipeline",
]
