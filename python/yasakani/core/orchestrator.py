# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unified 12-transition-stage TurnOrchestrator (S0..S12) for all model families.

Replaces the three legacy model-specific chat runners with a single declarative
state machine that supports both ``batch_poll`` (Engine / ScheduledEngine) and
``token_step`` (Qwen4 / Inkling-2) engines via :class:`EngineAdapter`,
:class:`ModelDialect`, :class:`DraftPolicy`, and :class:`TokenPipeline`.
"""
from __future__ import annotations

from enum import IntEnum
import dataclasses
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .adapter import BatchGenResult, DraftBurst, EngineAdapter
from .dialect import ModelDialect, OutputStreamProto, PreparedTurn, TokenConstraint
from .draft_policy import DraftPolicy, NativeBatchDraftPolicy, NullDraftPolicy
from .pipeline import TokenAction, TokenDecision, TokenPipeline
from .sampler import SamplingConfig, UnifiedSampler
from .types import (
    ChatParams,
    ContextLengthError,
    RequestError,
    StopFilter,
    Usage,
    context_length_error,
)


class TurnState(IntEnum):
    """12-transition-stage state machine for one chat completion turn (S0..S12)."""

    S0_INIT = 0                     # entry: clear cancel, seed/sampling init, early cancel check
    S1_PREPARE = 1                  # prompt preparation, context-room check, pipeline setup
    S2_PREFILL = 2                  # token_step prefill / prefix-reuse + first-token pick
    S3_THINK_FREE = 3               # free/speculative/batch reasoning stage until think_end / loop / budget
    S4_THINK_BRIDGE = 4             # reasoning interruption bridge (reprefill or inline_inject)
    S5_ANSWER_FREE = 5              # free/speculative/batch answer & optimistic tool generation
    S6_CONSTRAINED = 6              # response_format (JSON / JSON Schema) grammar-masked logits decode
    S7_TOOL_FALLBACK = 7            # post-turn constrained fallback for tool_choice="required"
    S8_TOOL_INLINE_CONSTRAINED = 8  # inline token-constrained step (NameTrie / AllowSet / forced_ids / DROP)
    S9_ROLLBACK_SYNC = 9            # exact engine KV/recurrent rollback & draft policy sync on mid-burst exit
    S10_FLUSH = 10                  # stream.flush -> stopf.flush -> toolf.flush + fallback check
    S11_FINALIZE = 11               # Usage finalization + finally: vision unload + end_logits() cleanup
    S12_DONE = 12                   # terminal state: return Usage


def _extract_forced_tool_name(tool_choice: Any) -> Optional[str]:
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and isinstance(tool_choice.get("function"), dict):
            nm = tool_choice["function"].get("name")
            if isinstance(nm, str) and nm:
                return nm
            raise RequestError("tool_choice of the type function needs function.name (a non-empty string)")
        if tool_choice.get("type") in ("tool", "function") and isinstance(tool_choice.get("name"), str) and tool_choice["name"]:
            return tool_choice["name"]
    return None


def _normalize_tool_choice_params(params: ChatParams) -> ChatParams:
    """Normalize dict ``tool_choice`` (e.g. ``{"type": "function", "function": {"name": ...}}``) on direct ``ChatParams``."""
    tc: Any = getattr(params, "tool_choice", None)
    if tc is None or tc in ("auto", "required"):
        return params
    if tc == "none" or (isinstance(tc, dict) and tc.get("type") == "none"):
        return dataclasses.replace(params, tools=None, tool_choice=None)
    forced = _extract_forced_tool_name(tc)
    if forced is not None:
        if not params.tools:
            raise RequestError(f"tool_choice {forced!r} needs tools")
        matched = [t for t in params.tools if ((t.get("function") or t).get("name") == forced)]
        if not matched:
            raise RequestError(f"tool_choice names a function that is not in tools: {forced!r}")
        return dataclasses.replace(params, tools=matched, tool_choice="required")
    if isinstance(tc, dict) and tc.get("type") in ("any", "required"):
        if not params.tools:
            raise RequestError("tool_choice 'required' needs tools")
        return dataclasses.replace(params, tool_choice="required")
    return params


def _call_prefill_logits(
    adapter: EngineAdapter,
    prompt_ids: np.ndarray,
    *,
    reset: bool = True,
    visual: Any = None,
) -> np.ndarray:
    try:
        return adapter.prefill_logits(prompt_ids, reset=reset, visual=visual)
    except TypeError:
        return adapter.prefill_logits(prompt_ids, reset=reset)


def _note_parallel(usage: Usage, res: BatchGenResult) -> None:
    """Accumulate multi-stream scheduler wait and parallelism metrics onto ``usage``."""
    st = res.stats or {}
    if "queue_ms" not in st:
        return
    passes = int(st.get("ms_passes", 0))
    shared = (usage.parallel_avg or 0.0) * usage.ms_passes + float(st.get("parallel_avg", 1.0)) * passes
    usage.queue_ms = (usage.queue_ms or 0.0) + float(st["queue_ms"])
    usage.ms_passes += passes
    usage.parallel_avg = shared / usage.ms_passes if usage.ms_passes else 1.0


def _stream_reasoning_tokens(stream: OutputStreamProto, n_out: int) -> int:
    """Extract canonical reasoning token count from any :class:`OutputStreamProto`."""
    rc = getattr(stream, "reasoning_count", None)
    if isinstance(rc, int):
        return max(0, rc)
    rt = getattr(stream, "reasoning_tokens", None)
    if isinstance(rt, int) and (
        getattr(stream, "think_end_at", None) is None
        and getattr(stream, "think_start_at", None) is None
        and not getattr(stream, "in_reasoning", False)
    ):
        return max(0, rt)
    think_end = getattr(stream, "think_end_at", None)
    think_start = getattr(stream, "think_start_at", None)
    if isinstance(rt, int) and rt > 0:
        return rt
    r_start = (int(think_start) + 1) if think_start is not None else 0
    if think_end is not None:
        return max(0, int(think_end) - r_start)
    if getattr(stream, "in_reasoning", False):
        return max(0, int(n_out) - r_start)
    return 0


class TurnOrchestrator:
    """Single model-agnostic chat inference orchestrator unifying all 4 model families."""

    supports_cancel_cb: bool = True

    def __init__(
        self,
        adapter: EngineAdapter,
        dialect: ModelDialect,
        *,
        draft_policy: Optional[DraftPolicy] = None,
        vision: Any = None,
        seed0: int = 1,
        clock: Callable[[], float] = time.perf_counter,
        context_margin: int = 64,
        min_output_room: int = 1024,
        min_tool_output_room: int = 2048,
        full_vocab_sampling: bool = False,
        sampler_draw_mode: Literal["exact_f64", "block_sum"] = "exact_f64",
        supports_response_format: bool = True,
        on_state_change: Optional[Callable[[TurnState, TurnState], None]] = None,
    ) -> None:
        self.adapter: EngineAdapter = adapter
        self.dialect: ModelDialect = dialect
        self.draft_policy: DraftPolicy = (
            draft_policy if draft_policy is not None else NullDraftPolicy()
        )
        self.vision: Any = vision
        self._seed: int = int(seed0)
        self._seed_lock = threading.Lock()
        self.clock: Callable[[], float] = clock
        self.context_margin: int = max(0, int(context_margin))
        self.min_output_room: int = max(0, int(min_output_room))
        self.min_tool_output_room: int = max(0, int(min_tool_output_room))
        self.full_vocab_sampling: bool = bool(full_vocab_sampling)
        self.sampler_draw_mode: Literal["exact_f64", "block_sum"] = sampler_draw_mode
        self.supports_response_format: bool = bool(supports_response_format)
        self.on_state_change: Optional[Callable[[TurnState, TurnState], None]] = on_state_change
        self.last_trace: List[TurnState] = []

    def next_seed(self) -> int:
        with self._seed_lock:
            s = self._seed
            self._seed += 1
            return s

    def warmup(self, say: Optional[Callable[[str], None]] = None, check: bool = True) -> None:
        """Warm up engine graphs and (for token-step policies) measure single-step baseline latency."""
        if self.adapter.caps.execution_mode == "batch_poll":
            raw = self.adapter.raw_engine
            fmt = getattr(self.dialect, "fmt", None)
            if hasattr(raw, "warmup") and fmt is not None:
                plain = fmt.encode("warm-up")
                chat_ids, _ = fmt.prompt([{"role": "user", "content": "warm-up"}])
                wide_ids = None
                if check and bool(self.adapter.caps.supports_wide_check):
                    try:
                        from .. import widecheck
                        wide_ids = widecheck.check_ids(fmt)
                    except Exception:
                        wide_ids = None
                raw.warmup([plain, chat_ids], n_gen=32, wide_ids=wide_ids, say=say)
                return
            prep = self.prepare(ChatParams(messages=[{"role": "user", "content": "warm-up"}]))
            self.adapter.reset()
            self.adapter.generate_batch(prep.prompt_ids, 4, stop_ids=self.adapter.eos_ids)
            self.adapter.reset()
            return

        # Token-step warmup: prefill short prompt, time 4 steps (skipping step 0 capture), optionally draft.
        prep = self.prepare(
            ChatParams(
                messages=[{"role": "user", "content": "warm-up"}],
                template_kwargs={"enable_thinking": False},
            )
        )
        res = self.adapter.prefill(prep.prompt_ids, want_logits=False)
        tok = (
            int(res.first_token)
            if res.first_token is not None
            else int(np.argmax(res.first_logits if res.first_logits is not None else self.adapter.get_logits()))
        )
        samples_ms: List[float] = []
        for _ in range(4):
            t0 = self.clock()
            nxt, lg = self.adapter.step_token(tok, want_logits=False)
            dt_ms = (self.clock() - t0) * 1000.0
            samples_ms.append(dt_ms)
            if nxt is not None:
                tok = int(nxt)
            elif lg is not None:
                tok = int(np.argmax(lg))
        if len(samples_ms) > 1:
            med = sorted(samples_ms[1:])[len(samples_ms[1:]) // 2]
            self.draft_policy.record_warmup_step_ms(med)
        self.adapter.reset()
        self.draft_policy.on_reset()
        if say is not None:
            say(f"{self.dialect.arch} warm-up ok")

    def prepare(self, params: ChatParams) -> PreparedTurn:
        """Prepare messages, tools, thinking controls, and vision payloads via the active dialect."""
        norm_params = _normalize_tool_choice_params(params)
        return self.dialect.prepare_turn(norm_params, vision=self.vision, max_ctx=self.adapter.max_ctx)

    def prepare_checked(self, params: ChatParams) -> PreparedTurn:
        """Run :meth:`prepare` and enforce context length & output room bounds."""
        norm_params = _normalize_tool_choice_params(params)
        prepared = self.prepare(norm_params)
        max_ctx = int(self.adapter.max_ctx)
        n_prompt = int(len(prepared.prompt_ids))
        usable = max_ctx - self.context_margin
        if self.min_output_room > 0 or self.min_tool_output_room > 0:
            room = usable - n_prompt
            want = max(1, int(params.max_tokens))
            floor = self.min_tool_output_room if params.tools else self.min_output_room
            min_room = min(want, floor, max(1, usable // 4)) if floor > 0 else min(want, max(1, usable // 4))
            if room < min_room:
                raise context_length_error(n_prompt, max_ctx)
        else:
            if n_prompt >= usable:
                vis = prepared.visual
                imgs = getattr(vis, "images", ()) if vis is not None else ()
                if imgs:
                    img_toks = int(getattr(vis, "image_tokens", 0))
                    raise ContextLengthError(
                        "the input is too long: %d tokens (%d of them image tokens of %d image%s) exceeds the "
                        "model's maximum context length of %d tokens (input, thinking and answer together)"
                        % (n_prompt, img_toks, len(imgs), "" if len(imgs) == 1 else "s", max_ctx)
                    )
                raise context_length_error(n_prompt, max_ctx)
        return prepared

    def close(self) -> None:
        if self.vision is not None and hasattr(self.vision, "close"):
            self.vision.close()

    def _normalize_prepared(self, prepared: PreparedTurn | tuple, params: ChatParams) -> PreparedTurn:
        if isinstance(prepared, PreparedTurn):
            return prepared
        norm_fn = getattr(self.dialect, "normalize_prepared", None)
        if callable(norm_fn):
            return norm_fn(prepared, params)
        if isinstance(prepared, tuple) and len(prepared) == 3:
            ids_raw, start_mode, plan = prepared
            arr = np.ascontiguousarray(np.asarray(ids_raw, dtype=np.int32).ravel())
            vis = ids_raw if getattr(ids_raw, "images", None) else None
            return PreparedTurn(
                prompt_ids=arr,
                in_reasoning=(str(start_mode) == "reasoning"),
                start_mode=str(start_mode),
                visual=vis,
                tool_plan=plan,
                legacy_tuple=prepared,
            )
        if isinstance(prepared, tuple) and len(prepared) == 2:
            ids_raw, flag = prepared
            arr = np.ascontiguousarray(np.asarray(ids_raw, dtype=np.int32).ravel())
            vis = getattr(prepared, "visual", None)
            if vis is None:
                imgs = getattr(prepared, "images", None)
                if imgs:
                    vis = tuple(imgs)
            return PreparedTurn(
                prompt_ids=arr,
                in_reasoning=bool(flag),
                visual=vis,
                legacy_tuple=prepared,
            )
        raise TypeError(f"unsupported prepared prompt type: {type(prepared).__name__}")

    def _resolve_adapter(self, eng: Optional[EngineAdapter | Any]) -> EngineAdapter:
        if eng is None:
            return self.adapter
        if isinstance(eng, EngineAdapter):
            return eng
        wrap_fn = getattr(self.adapter, "wrap_peer", None)
        if callable(wrap_fn):
            return wrap_fn(eng)
        return eng

    def _is_cancelled(self, adapter: EngineAdapter, cancel_cb: Optional[Callable[[], bool]]) -> bool:
        if adapter.is_cancelled():
            return True
        if cancel_cb is not None:
            try:
                if cancel_cb():
                    adapter.cancel()
                    return True
            except Exception:
                pass
        return False

    def _get_mask_cache(
        self,
        adapter: EngineAdapter,
        eos_ids: Tuple[int, ...],
    ) -> Any:
        special = self.dialect.special_ids_for_mask(eos_ids, adapter.suppressed_set)
        vocab_size = adapter.caps.vocab_size or None
        fn = getattr(self.dialect, "get_mask_cache", None)
        if callable(fn):
            return fn(eos_ids=eos_ids, suppressed_ids=adapter.suppressed_set, vocab_size=vocab_size)
        from .. import grammar
        tok_obj = getattr(self.dialect, "fmt", None) or getattr(self.dialect, "tok", None)
        return grammar.get_token_mask_cache(tok_obj, vocab_size=vocab_size, special_ids=special)

    @staticmethod
    def _resolve_suppressed(adapter: EngineAdapter) -> Any:
        arr = adapter.suppressed_array
        if arr is not None and arr.size > 0:
            return arr
        return adapter.suppressed_set if adapter.suppressed_set else None

    def _sample_with_constraint(
        self,
        sampler: UnifiedSampler,
        logits: np.ndarray,
        constraint: Optional[TokenConstraint],
        adapter: EngineAdapter,
        *,
        seek_pos: Optional[int] = None,
    ) -> int:
        sup = self._resolve_suppressed(adapter)
        if constraint is not None:
            banned: Any = (
                constraint.allow_ids
                if constraint.allow_ids is not None
                else (constraint.ban_ids if constraint.ban_ids else None)
            )
        else:
            banned = None
        try:
            return sampler.sample(logits, banned_ids=banned, suppressed_ids=sup, seek_pos=seek_pos)
        except ValueError as exc:
            raise RequestError(str(exc)) from exc

    def _init_constraint_state(self, prepared: PreparedTurn, params: ChatParams) -> Dict[str, Any]:
        init_fn = getattr(self.dialect, "init_constraint_state", None)
        if callable(init_fn):
            return dict(init_fn(prepared, params))
        return {}

    def run(
        self,
        params: ChatParams,
        emit: Callable[[str, Any], None],
        prepared: Optional[PreparedTurn | tuple] = None,
        eng: Optional[EngineAdapter | Any] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> Usage:
        """Execute one chat turn end-to-end across ``TurnState.S0_INIT .. S12_DONE``."""
        trace: List[TurnState] = []
        self.last_trace = trace
        cur_state = TurnState.S0_INIT
        trace.append(cur_state)

        def transition(nxt: TurnState) -> TurnState:
            nonlocal cur_state
            if nxt != cur_state:
                if self.on_state_change is not None:
                    self.on_state_change(cur_state, nxt)
                cur_state = nxt
                trace.append(nxt)
            return nxt

        adapter = self._resolve_adapter(eng)
        vis_cm: Any = None
        logits_active = False
        cleaned_up = False

        def cleanup_resources(exc_info: Tuple[Any, Any, Any] = (None, None, None)) -> None:
            nonlocal vis_cm, logits_active, cleaned_up
            if cleaned_up:
                return
            cleaned_up = True
            # 1. Release logits mode hook if the adapter or raw engine exposes end_logits()
            if logits_active:
                logits_active = False
                end_fn = getattr(adapter, "end_logits", None)
                if not callable(end_fn):
                    raw = getattr(adapter, "raw_engine", None)
                    end_fn = getattr(raw, "end_logits", None) if raw is not None else None
                if callable(end_fn):
                    try:
                        end_fn()
                    except Exception:
                        if exc_info[0] is None:
                            raise
            # 2. Exit visual_context if entered
            if vis_cm is not None:
                cm, vis_cm = vis_cm, None
                try:
                    cm.__exit__(*exc_info)
                except Exception:
                    if exc_info[0] is None:
                        raise
            # 3. Unload on-demand Vision Tower when auto_unload is enabled
            if self.vision is not None and getattr(self.vision, "auto_unload", False):
                raw = getattr(adapter, "raw_engine", adapter)
                if bool(getattr(raw, "vision_loaded", False)) and callable(getattr(raw, "unload_vision", None)):
                    try:
                        raw.unload_vision()
                    except Exception:
                        if exc_info[0] is None:
                            raise
                elif bool(getattr(adapter, "vision_loaded", False)) and callable(getattr(adapter, "unload_vision", None)):
                    try:
                        adapter.unload_vision()
                    except Exception:
                        if exc_info[0] is None:
                            raise

        # ---- Turn-local state shared across S0..S12 ----
        params = _normalize_tool_choice_params(params)
        orig_emit = emit
        on_prefill_cb = getattr(orig_emit, "on_prefill", None)
        prefill_notified = [False]
        emitted_content_parts: List[str] = []
        emitted_tool_calls: List[dict] = []

        def _notify_prefill(pt: int, ct: int) -> None:
            if prefill_notified[0]:
                return
            prefill_notified[0] = True
            if callable(on_prefill_cb):
                pt_clamped = max(0, int(pt))
                ct_clamped = min(max(0, int(ct)), pt_clamped)
                on_prefill_cb(pt_clamped, ct_clamped)

        def _tracked_emit(kind: str, payload: Any) -> None:
            if kind == "content" and isinstance(payload, str):
                emitted_content_parts.append(payload)
            elif kind == "tool_call" and isinstance(payload, dict):
                emitted_tool_calls.append(payload)
            orig_emit(kind, payload)

        emit = _tracked_emit

        usage = Usage()
        max_new = max(1, int(params.max_tokens))
        seed = params.seed if params.seed is not None else self.next_seed()
        top_k_cap = None if self.full_vocab_sampling else 20
        smp_cfg = SamplingConfig(
            temperature=float(params.temperature),
            top_p=float(params.top_p),
            top_k=int(params.top_k or 0),
            min_p=float(params.min_p or 0.0),
            seed=int(seed),
            top_k_cap=top_k_cap,
        )
        sampler = UnifiedSampler(smp_cfg.normalized(), draw_mode=self.sampler_draw_mode)
        eos_ids: Tuple[int, ...] = tuple(adapter.eos_ids or self.dialect.eos_ids)
        rf = params.response_format if isinstance(params.response_format, dict) else None
        want_rf = bool(rf is not None and rf.get("type") in ("json_object", "json_schema"))
        want_tool_req = (params.tool_choice == "required") and bool(params.tools)
        has_logits = bool(adapter.caps.supports_logits)
        is_batch = adapter.caps.execution_mode == "batch_poll"

        prep: Optional[PreparedTurn] = None
        prompt: np.ndarray = np.zeros(0, dtype=np.int32)
        stop_filter: StopFilter = StopFilter(params.stop)
        tool_filter: Optional[Any] = None
        stream: Optional[OutputStreamProto] = None
        pipeline: Optional[TokenPipeline] = None
        cstate: Dict[str, Any] = {}
        tool_req_fallback = False

        finish: str = "length"
        cancelled: bool = False
        stage1_produced: int = 0
        stage2_seq: Optional[np.ndarray] = None
        stage2_max: int = 0
        stage2_active: bool = False
        stage2_extra_tokens: int = 0
        loop_info: Optional[Dict[str, Any]] = None
        pending_bridge_action: Optional[TokenAction] = None
        pending_bridge_hit: Optional[Any] = None

        # Token-step execution state
        cur_tok: Optional[int] = None
        cur_tok_fed: bool = False
        forced_queue: List[int] = []
        active_constraint: Optional[TokenConstraint] = None
        rollback_target_pos: int = 0
        rollback_next_state: TurnState = TurnState.S10_FLUSH
        needs_reprefill: bool = False
        t_gen0: Optional[float] = None
        loop_cut_reasoning: bool = False
        tok_step_first_consumed: bool = False
        ctx_reserve: int = 0 if adapter.caps.supports_device_greedy else 1

        # Constrained decoding (S6 / S7) state
        constrained_prefix: np.ndarray = np.zeros(0, dtype=np.int32)
        prior_gen_tokens: int = 0
        constrained_gen_len: int = 0
        constrained_mode_ran: bool = False
        g4_think_done: bool = False
        strip_g4_hdr: bool = False
        had_think_stage: bool = False
        fb_prefix: Optional[np.ndarray] = None
        fb_prior_gen: int = 0
        fallback_succeeded: bool = False

        def handle_step_decision(dec: TokenDecision, *, from_state: TurnState) -> TurnState:
            nonlocal finish, cancelled, active_constraint, pending_bridge_action, pending_bridge_hit
            if dec.action == TokenAction.STOP_DROP:
                if dec.finish == "cancelled":
                    cancelled = True
                    finish = "stop"
                else:
                    finish = dec.finish or "stop"
                return TurnState.S10_FLUSH
            if dec.action == TokenAction.STOP_KEEP:
                finish = dec.finish or "stop"
                if dec.loop_hit is not None:
                    h = dec.loop_hit
                    usage.loop_guard = dict(
                        where=h.where, kind=h.kind, period=h.period, run=h.run, at=h.at,
                    )
                return TurnState.S10_FLUSH
            if dec.action in (TokenAction.LOOP_BRIDGE, TokenAction.BUDGET_BRIDGE):
                if dec.action == TokenAction.LOOP_BRIDGE and loop_cut_reasoning:
                    finish = "length"
                    return TurnState.S10_FLUSH
                pending_bridge_action = dec.action
                pending_bridge_hit = dec.loop_hit
                return TurnState.S4_THINK_BRIDGE
            if dec.action == TokenAction.INJECT_TOKENS:
                forced_queue[:] = [int(x) for x in dec.forced_ids]
                active_constraint = dec.next_constraint
                return TurnState.S8_TOOL_INLINE_CONSTRAINED
            if dec.action == TokenAction.CONSTRAINT_STEP:
                active_constraint = dec.next_constraint
                return TurnState.S8_TOOL_INLINE_CONSTRAINED
            # TokenAction.CONTINUE
            assert stream is not None
            if want_rf and not stream.in_reasoning and from_state == TurnState.S3_THINK_FREE:
                return TurnState.S6_CONSTRAINED
            if active_constraint is not None or forced_queue:
                return TurnState.S8_TOOL_INLINE_CONSTRAINED
            if stream.in_reasoning:
                return TurnState.S3_THINK_FREE
            return TurnState.S5_ANSWER_FREE

        try:
            while cur_state != TurnState.S12_DONE:
                # =====================================================================
                # S0_INIT
                # =====================================================================
                if cur_state == TurnState.S0_INIT:
                    adapter.clear_cancel()
                    adapter.set_sampling(smp_cfg)
                    if self._is_cancelled(adapter, cancel_cb):
                        cancelled = True
                        usage.completion_tokens = 0
                        usage.finish = "stop"
                        finish = "stop"
                        transition(TurnState.S11_FINALIZE)
                        continue
                    self.draft_policy.begin_turn(adapter, params)
                    transition(TurnState.S1_PREPARE)
                    continue

                # =====================================================================
                # S1_PREPARE
                # =====================================================================
                if cur_state == TurnState.S1_PREPARE:
                    if want_rf:
                        if not self.supports_response_format:
                            raise RequestError(
                                "response_format %r is not supported for this model" % (rf.get("type") if rf else None)
                            )
                        if not has_logits:
                            raise RequestError(
                                "response_format constrained decoding requires single-stream engine logits support"
                            )
                    prep = (
                        self.prepare_checked(params)
                        if prepared is None
                        else self._normalize_prepared(prepared, params)
                    )
                    prompt = np.ascontiguousarray(np.asarray(prep.prompt_ids, dtype=np.int32).ravel())
                    usage.prompt_tokens = int(prompt.size)
                    constrained_prefix = prompt

                    stop_filter = StopFilter(params.stop)
                    tool_filter = self.dialect.create_tool_filter(params)
                    stream = self.dialect.create_output_stream(prep, params, eos_ids=eos_ids)
                    loop_watch = self.dialect.create_loop_watch(prep, params, base=0)
                    tool_req_fallback = (
                        want_tool_req
                        and not want_rf
                        and self.dialect.required_tool_strategy == "post_fallback"
                        and has_logits
                    )
                    cstate = self._init_constraint_state(prep, params)
                    # On batch_poll, LoopWatch handles thinking_budget so pipeline stays single-sourced.
                    if is_batch:
                        pipe_budget = 0 if loop_watch is not None else (
                            max(0, int(params.thinking_budget)) if (prep.in_reasoning and not params.ignore_eos) else 0
                        )
                    else:
                        pipe_budget = (
                            max(0, int(params.thinking_budget))
                            if (
                                (prep.in_reasoning or prep.start_mode in ("free", "head", "reasoning"))
                                and not params.ignore_eos
                            )
                            else 0
                        )
                    pipeline = TokenPipeline(
                        stream=stream,
                        emit=emit,
                        max_tokens=max_new,
                        eos_ids=eos_ids,
                        ignore_eos=params.ignore_eos,
                        stop_filter=None if (want_rf and prep.in_reasoning) else stop_filter,
                        tool_filter=None if (want_rf and prep.in_reasoning) else tool_filter,
                        loop_watch=loop_watch,
                        dialect=self.dialect,
                        thinking_budget=pipe_budget,
                        parallel_tool_calls=params.parallel_tool_calls,
                        buffer_answer_for_required_tool=tool_req_fallback,
                        hidden_ids=eos_ids,
                        cancel_check=lambda: self._is_cancelled(adapter, cancel_cb),
                        constraint_state=cstate,
                    )

                    if is_batch and prep.visual is not None:
                        vis_cm = adapter.visual_context(prep.visual)
                        vis_cm.__enter__()

                    if is_batch:
                        if want_rf:
                            if prep.in_reasoning:
                                transition(TurnState.S3_THINK_FREE)
                            else:
                                transition(TurnState.S6_CONSTRAINED)
                        else:
                            if prep.in_reasoning or prep.g4_can_think:
                                transition(TurnState.S3_THINK_FREE)
                            else:
                                transition(TurnState.S5_ANSWER_FREE)
                    else:
                        transition(TurnState.S2_PREFILL)
                    continue

                # =====================================================================
                # S2_PREFILL (token_step path)
                # =====================================================================
                if cur_state == TurnState.S2_PREFILL:
                    assert prep is not None and pipeline is not None and stream is not None
                    if self._is_cancelled(adapter, cancel_cb):
                        cancelled = True
                        finish = "stop"
                        transition(TurnState.S11_FINALIZE)
                        continue
                    if want_rf and not prep.in_reasoning:
                        transition(TurnState.S6_CONSTRAINED)
                        continue

                    init_constraint = self.dialect.initial_constraint(prep, params)
                    need_logits = bool(init_constraint is not None or sampler.temperature > 0.0)
                    t0 = self.clock()
                    pre_res = adapter.prefill(prompt, visual=prep.visual, want_logits=need_logits)
                    pre_ms = (self.clock() - t0) * 1000.0
                    usage.prefill_ms += pre_ms
                    if usage.prompt_ms == 0.0:
                        usage.prompt_ms = pre_ms
                        usage.cached_tokens = min(max(0, int(pre_res.cached_tokens)), usage.prompt_tokens)
                        usage.snap_mode = int(pre_res.snap_mode)
                    if pre_res.vision_stats:
                        usage.vision = dict(pre_res.vision_stats)
                    _notify_prefill(usage.prompt_tokens, usage.cached_tokens)
                    t_gen0 = self.clock()

                    if init_constraint is not None and init_constraint.forced_ids:
                        cur_tok = int(init_constraint.forced_ids[0])
                        forced_queue = [int(x) for x in init_constraint.forced_ids[1:]]
                        active_constraint = (
                            TokenConstraint(
                                forced_ids=(),
                                allow_ids=init_constraint.allow_ids,
                                ban_ids=init_constraint.ban_ids,
                            )
                            if (init_constraint.allow_ids is not None or init_constraint.ban_ids)
                            else None
                        )
                    elif init_constraint is not None and (
                        init_constraint.allow_ids is not None or init_constraint.ban_ids
                    ):
                        lg = pre_res.first_logits if pre_res.first_logits is not None else adapter.get_logits(copy=False)
                        cur_tok = self._sample_with_constraint(sampler, lg, init_constraint, adapter, seek_pos=0)
                    elif pre_res.first_token is not None:
                        cur_tok = sampler.pick_from_greedy_or_logits(
                            int(pre_res.first_token),
                            lambda: pre_res.first_logits if pre_res.first_logits is not None else adapter.get_logits(copy=False),
                            suppressed_set=adapter.suppressed_set,
                            suppressed_arr=adapter.suppressed_array,
                            seek_pos=0,
                        )
                    else:
                        lg = pre_res.first_logits if pre_res.first_logits is not None else adapter.get_logits(copy=False)
                        cur_tok = self._sample_with_constraint(sampler, lg, None, adapter, seek_pos=0)

                    if init_constraint is not None:
                        transition(TurnState.S8_TOOL_INLINE_CONSTRAINED)
                    elif prep.in_reasoning:
                        transition(TurnState.S3_THINK_FREE)
                    else:
                        transition(TurnState.S5_ANSWER_FREE)
                    continue

                # =====================================================================
                # S3_THINK_FREE (batch_poll and token_step)
                # =====================================================================
                if cur_state == TurnState.S3_THINK_FREE:
                    assert prep is not None and pipeline is not None and stream is not None
                    if is_batch and want_rf:
                        # Fast speculative thinking before S6_CONSTRAINED (including Gemma4 step-0 re-entry)
                        had_think_stage = True
                        limit = max(0, max_new - prior_gen_tokens)
                        if limit <= 0:
                            finish = "length"
                            transition(TurnState.S10_FLUSH)
                            continue
                        th_stream = self.dialect.create_output_stream(
                            prep,
                            params,
                            eos_ids=eos_ids,
                            force_answer_mode=False,
                            strip_g4_header=True if strip_g4_hdr else None,
                        )
                        # Ensure thinking mode is active (especially for Gemma4 re-entry where prep.in_reasoning=False)
                        th_stream.in_reasoning = True
                        th_budget = max(0, int(params.thinking_budget)) if not params.ignore_eos else 0
                        th_watch = self.dialect.create_loop_watch(
                            prep, params, base=0, in_reasoning=True
                        )
                        th_pipe = TokenPipeline(
                            stream=th_stream,
                            emit=emit,
                            max_tokens=limit,
                            eos_ids=eos_ids,
                            ignore_eos=params.ignore_eos,
                            stop_filter=None,
                            tool_filter=None,
                            loop_watch=th_watch,
                            dialect=self.dialect,
                            thinking_budget=0 if th_watch is not None else th_budget,
                            hidden_ids=eos_ids,
                            cancel_check=lambda: self._is_cancelled(adapter, cancel_cb),
                        )
                        think_end_id = int(self.dialect.think_end_id)
                        think_stops = (think_end_id, eos_ids[0]) if eos_ids else (think_end_id,)
                        found_think_end = [False]
                        internal_cancel = [False]
                        th_dec_box: List[TokenDecision] = [TokenDecision(TokenAction.CONTINUE)]

                        def on_th_tokens(ids_chunk: np.ndarray) -> None:
                            live_ct = getattr(getattr(adapter, "raw_engine", None), "_live_cached_tokens", None)
                            if isinstance(live_ct, int):
                                _notify_prefill(usage.prompt_tokens, live_ct)
                            arr = np.asarray(ids_chunk, dtype=np.int32).ravel()
                            # Stop before anything past think_end_id
                            if think_end_id >= 0:
                                pos_arr = np.flatnonzero(arr == think_end_id)
                                if pos_arr.size:
                                    arr = arr[: int(pos_arr[0]) + 1]
                                    found_think_end[0] = True
                            dec_b = th_pipe.consume_batch(arr)
                            th_dec_box[0] = dec_b
                            if found_think_end[0] or dec_b.action != TokenAction.CONTINUE:
                                internal_cancel[0] = True
                                adapter.cancel()

                        n1 = min(limit, th_budget) if th_budget else limit
                        r1 = adapter.generate_batch(
                            constrained_prefix, n1, stop_ids=think_stops, on_tokens=on_th_tokens
                        )
                        if internal_cancel[0] and not (cancel_cb is not None and cancel_cb()):
                            adapter.clear_cancel()
                        elif r1.finish == "cancelled" or self._is_cancelled(adapter, cancel_cb):
                            cancelled = True
                        usage.cached_tokens = min(max(0, int(r1.cached_tokens)), usage.prompt_tokens)
                        usage.snap_mode = r1.snap_mode
                        _notify_prefill(usage.prompt_tokens, usage.cached_tokens)
                        usage.passes += r1.passes
                        usage.prefill_ms += r1.prefill_ms
                        if usage.prompt_ms == 0.0:
                            usage.prompt_ms = r1.prefill_ms
                        usage.gen_ms += r1.gen_ms
                        usage.draft_n += r1.draft_n
                        usage.draft_n_accepted += r1.draft_n_accepted
                        if isinstance(self.draft_policy, NativeBatchDraftPolicy):
                            self.draft_policy.record_batch_stats(r1.draft_n, r1.draft_n_accepted)
                        _note_parallel(usage, r1)

                        arr1 = np.asarray(r1.ids, dtype=np.int32).ravel()
                        if think_end_id >= 0:
                            pos_arr = np.flatnonzero(arr1 == think_end_id)
                            if pos_arr.size:
                                arr1 = arr1[: int(pos_arr[0]) + 1]
                                found_think_end[0] = True
                        dec_final = th_pipe.consume_batch(arr1)
                        th_pipe.flush()
                        out_th = th_pipe.generated_ids.copy()

                        if found_think_end[0] and think_end_id in out_th.tolist():
                            pos = out_th.tolist().index(think_end_id)
                            kept = out_th[: pos + 1]
                            usage.reasoning_tokens += pos
                            constrained_prefix = np.concatenate([constrained_prefix, kept]).astype(np.int32)
                            prior_gen_tokens += int(kept.size)
                            transition(TurnState.S6_CONSTRAINED)
                            continue
                        if dec_final.action in (TokenAction.LOOP_BRIDGE, TokenAction.BUDGET_BRIDGE):
                            pending_bridge_action = dec_final.action
                            pending_bridge_hit = dec_final.loop_hit
                            usage.reasoning_tokens += int(out_th.size)
                            # Save thinking IDs in pipeline buffer for S4_THINK_BRIDGE
                            pipeline.gen_arr = np.empty(max(64, int(out_th.size) + 16), dtype=np.int32)
                            pipeline.gen_arr[: int(out_th.size)] = out_th
                            pipeline.gen_len = int(out_th.size)
                            transition(TurnState.S4_THINK_BRIDGE)
                            continue
                        usage.reasoning_tokens += int(out_th.size)
                        prior_gen_tokens += int(out_th.size)
                        constrained_prefix = np.concatenate([constrained_prefix, out_th]).astype(np.int32)
                        finish = "stop" if r1.finish == "cancelled" and self._is_cancelled(adapter, cancel_cb) else "length"
                        constrained_mode_ran = True
                        transition(TurnState.S10_FLUSH)
                        continue

                    if is_batch and not want_rf:
                        # Standard batch_poll Stage 1 (starts in thinking / g4_can_think, may transition to S5)
                        stops_arg = None if params.ignore_eos else eos_ids
                        budget = (
                            max(0, int(params.thinking_budget))
                            if ((prep.in_reasoning or prep.g4_can_think) and not params.ignore_eos)
                            else 0
                        )
                        n1 = min(max_new, budget + (1 if prep.g4_can_think else 0)) if budget else max_new
                        dec_last: List[TokenDecision] = [TokenDecision(TokenAction.CONTINUE)]
                        internal_cancel_s1 = [False]

                        def on_tok_s1(ids_chunk: np.ndarray) -> None:
                            live_ct = getattr(getattr(adapter, "raw_engine", None), "_live_cached_tokens", None)
                            if isinstance(live_ct, int):
                                _notify_prefill(usage.prompt_tokens, live_ct)
                            d = pipeline.consume_batch(ids_chunk)
                            dec_last[0] = d
                            if cur_state == TurnState.S3_THINK_FREE and (
                                not stream.in_reasoning and stream.think_end_at is not None
                            ):
                                transition(TurnState.S5_ANSWER_FREE)
                            if d.action != TokenAction.CONTINUE:
                                internal_cancel_s1[0] = True
                                adapter.cancel()

                        r1 = adapter.generate_batch(prompt, n1, stop_ids=stops_arg, on_tokens=on_tok_s1)
                        if internal_cancel_s1[0] and not (cancel_cb is not None and cancel_cb()):
                            adapter.clear_cancel()
                        elif r1.finish == "cancelled" or self._is_cancelled(adapter, cancel_cb):
                            cancelled = True
                        out_ids = np.asarray(r1.ids, dtype=np.int32).ravel()
                        dec_fin = pipeline.consume_batch(out_ids)
                        finish = r1.finish
                        usage.cached_tokens = min(max(0, int(r1.cached_tokens)), usage.prompt_tokens)
                        usage.snap_mode = r1.snap_mode
                        _notify_prefill(usage.prompt_tokens, usage.cached_tokens)
                        usage.passes, usage.prefill_ms, usage.gen_ms = r1.passes, r1.prefill_ms, r1.gen_ms
                        usage.prompt_ms = r1.prefill_ms
                        usage.draft_n, usage.draft_n_accepted = r1.draft_n, r1.draft_n_accepted
                        if isinstance(self.draft_policy, NativeBatchDraftPolicy):
                            self.draft_policy.record_batch_stats(r1.draft_n, r1.draft_n_accepted)
                        _note_parallel(usage, r1)

                        # Stage 1b continuation when thinking finished within thinking_budget
                        if (
                            n1 < max_new
                            and dec_fin.action == TokenAction.CONTINUE
                            and not pipeline.stop_triggered
                            and not pipeline.single_tool_stop
                            and finish == "length"
                            and int(out_ids.size) == n1
                            and int(prompt.size) + n1 < adapter.max_ctx - self.context_margin
                        ):
                            if cur_state == TurnState.S3_THINK_FREE:
                                transition(TurnState.S5_ANSWER_FREE)
                            head = out_ids
                            seq1b = np.concatenate([prompt, head]).astype(np.int32)
                            internal_cancel_s1[0] = False
                            r1b = adapter.generate_batch(
                                seq1b,
                                max_new - n1,
                                stop_ids=stops_arg,
                                on_tokens=lambda ch: on_tok_s1(np.concatenate([head, np.asarray(ch, dtype=np.int32)])),
                            )
                            if internal_cancel_s1[0] and not (cancel_cb is not None and cancel_cb()):
                                adapter.clear_cancel()
                            elif r1b.finish == "cancelled" or self._is_cancelled(adapter, cancel_cb):
                                cancelled = True
                            out_ids = np.concatenate([head, np.asarray(r1b.ids, dtype=np.int32).ravel()])
                            dec_fin = pipeline.consume_batch(out_ids)
                            finish = r1b.finish
                            usage.passes += r1b.passes
                            usage.prefill_ms += r1b.prefill_ms
                            usage.gen_ms += r1b.gen_ms
                            usage.draft_n += r1b.draft_n
                            usage.draft_n_accepted += r1b.draft_n_accepted
                            if isinstance(self.draft_policy, NativeBatchDraftPolicy):
                                self.draft_policy.record_batch_stats(r1b.draft_n, r1b.draft_n_accepted)
                            _note_parallel(usage, r1b)

                        stage1_produced = int(out_ids.size)
                        if cur_state == TurnState.S3_THINK_FREE and (
                            not stream.in_reasoning and stream.think_end_at is not None
                        ):
                            transition(TurnState.S5_ANSWER_FREE)

                        if dec_fin.action in (TokenAction.LOOP_BRIDGE, TokenAction.BUDGET_BRIDGE):
                            ended = (finish == "stop" and pipeline.gen_len == stage1_produced)
                            h = dec_fin.loop_hit
                            if h is not None:
                                loop_info = dict(
                                    where=h.where,
                                    kind=h.kind,
                                    period=h.period,
                                    run=h.run,
                                    at=h.at,
                                    tokens_before=pipeline.gen_len,
                                )
                                usage.loop_guard = loop_info
                            if not ended and not pipeline.stop_triggered and not pipeline.single_tool_stop:
                                pending_bridge_action = dec_fin.action
                                pending_bridge_hit = h
                                transition(TurnState.S4_THINK_BRIDGE)
                                continue
                            finish = "length" if (not pipeline.stop_triggered and not pipeline.single_tool_stop) else "stop"
                        elif dec_fin.action == TokenAction.STOP_KEEP and dec_fin.loop_hit is not None:
                            h = dec_fin.loop_hit
                            loop_info = dict(
                                where=h.where,
                                kind=h.kind,
                                period=h.period,
                                run=h.run,
                                at=h.at,
                                tokens_before=pipeline.gen_len,
                            )
                            usage.loop_guard = loop_info
                            finish = "length" if (not pipeline.stop_triggered and not pipeline.single_tool_stop) else "stop"
                        elif dec_fin.action in (TokenAction.STOP_KEEP, TokenAction.STOP_DROP) and dec_fin.finish:
                            finish = dec_fin.finish
                        transition(TurnState.S10_FLUSH)
                        continue

                # =====================================================================
                # S5_ANSWER_FREE (batch_poll Stage 1 / Stage 2; token_step handled below)
                # =====================================================================
                if cur_state == TurnState.S5_ANSWER_FREE and is_batch:
                    assert prep is not None and pipeline is not None and stream is not None
                    stops_arg = None if params.ignore_eos else eos_ids
                    if stage2_active:
                        assert stage2_seq is not None
                        s2_stream = self.dialect.create_output_stream(
                            prep, params, eos_ids=eos_ids, force_answer_mode=True
                        )
                        s2_watch = self.dialect.create_loop_watch(
                            prep, params, base=0, in_reasoning=False
                        )
                        s2_pipe = TokenPipeline(
                            stream=s2_stream,
                            emit=emit,
                            max_tokens=stage2_max,
                            eos_ids=eos_ids,
                            ignore_eos=params.ignore_eos,
                            stop_filter=stop_filter,
                            tool_filter=tool_filter,
                            loop_watch=s2_watch,
                            dialect=self.dialect,
                            thinking_budget=0,
                            parallel_tool_calls=params.parallel_tool_calls,
                            buffer_answer_for_required_tool=tool_req_fallback,
                            hidden_ids=eos_ids,
                            cancel_check=lambda: self._is_cancelled(adapter, cancel_cb),
                        )
                        # Carry over tool/buffer state from Stage 1
                        s2_pipe.buffered_answer = pipeline.buffered_answer
                        s2_pipe.seen_tool_call = pipeline.seen_tool_call
                        s2_pipe.tool_calls = pipeline.tool_calls
                        s2_pipe.single_tool_stop = pipeline.single_tool_stop

                        internal_cancel_s2 = [False]

                        def on_tok_s2(ids_chunk: np.ndarray) -> None:
                            d = s2_pipe.consume_batch(ids_chunk)
                            if d.action != TokenAction.CONTINUE:
                                internal_cancel_s2[0] = True
                                adapter.cancel()

                        r2 = adapter.generate_batch(stage2_seq, stage2_max, stop_ids=stops_arg, on_tokens=on_tok_s2)
                        if internal_cancel_s2[0] and not (cancel_cb is not None and cancel_cb()):
                            adapter.clear_cancel()
                        elif r2.finish == "cancelled" or self._is_cancelled(adapter, cancel_cb):
                            cancelled = True
                        ids2 = np.asarray(r2.ids, dtype=np.int32).ravel()
                        dec2 = s2_pipe.consume_batch(ids2)
                        if not s2_pipe.single_tool_stop and not s2_pipe.stop_triggered:
                            s2_tail = s2_pipe.stream.flush()
                            if s2_tail:
                                s2_proc = s2_pipe._process_raw_events(s2_tail)
                                if s2_pipe.stop_filter is not None and s2_pipe.stop_filter.hit:
                                    s2_pipe.stop_triggered = True
                                    s2_pipe.stop_sequence = s2_pipe.stop_filter.hit_sequence
                                for kind, payload in s2_pipe._filter_single_tool(s2_proc):
                                    s2_pipe._emit_or_buf(kind, payload)
                        pipeline.tool_calls = s2_pipe.tool_calls
                        pipeline.seen_tool_call = s2_pipe.seen_tool_call
                        pipeline.single_tool_stop = s2_pipe.single_tool_stop
                        pipeline.stop_triggered = pipeline.stop_triggered or s2_pipe.stop_triggered
                        if s2_pipe.stop_sequence:
                            pipeline.stop_sequence = s2_pipe.stop_sequence

                        kept2 = s2_pipe.generated_ids.copy()
                        if stop_filter.hit:
                            n2_keep = self.dialect.stop_prefix_tokens(kept2, False, eos_ids, params.stop)
                            kept2 = kept2[:n2_keep]
                        bridge_len = int(len(self.dialect.loop_bridge_ids(plan=prep.tool_plan)))
                        stage2_extra_tokens = bridge_len + int(kept2.size)
                        if loop_info is not None:
                            loop_info.update(
                                answer_tokens=int(kept2.size),
                                answer_cached=int(r2.cached_tokens),
                                extra_tokens=stage2_extra_tokens,
                            )
                        usage.passes += r2.passes
                        usage.prefill_ms += r2.prefill_ms
                        usage.gen_ms += r2.gen_ms
                        usage.draft_n += r2.draft_n
                        usage.draft_n_accepted += r2.draft_n_accepted
                        if isinstance(self.draft_policy, NativeBatchDraftPolicy):
                            self.draft_policy.record_batch_stats(r2.draft_n, r2.draft_n_accepted)
                        _note_parallel(usage, r2)
                        if dec2.loop_hit is not None:
                            if loop_info is not None:
                                loop_info["answer_loop"] = dict(
                                    kind=dec2.loop_hit.kind,
                                    period=dec2.loop_hit.period,
                                    at=dec2.loop_hit.at,
                                )
                            finish = "length"
                        else:
                            finish = r2.finish
                        stage2_active = False
                        transition(TurnState.S10_FLUSH)
                        continue

                    # Stage 1 non-thinking batch_poll
                    internal_cancel_ans = [False]

                    def on_tok_ans(ids_chunk: np.ndarray) -> None:
                        d = pipeline.consume_batch(ids_chunk)
                        if d.action != TokenAction.CONTINUE:
                            internal_cancel_ans[0] = True
                            adapter.cancel()

                    r1 = adapter.generate_batch(prompt, max_new, stop_ids=stops_arg, on_tokens=on_tok_ans)
                    if internal_cancel_ans[0] and not (cancel_cb is not None and cancel_cb()):
                        adapter.clear_cancel()
                    elif r1.finish == "cancelled" or self._is_cancelled(adapter, cancel_cb):
                        cancelled = True
                    out_ids = np.asarray(r1.ids, dtype=np.int32).ravel()
                    dec_fin = pipeline.consume_batch(out_ids)
                    finish = r1.finish
                    usage.cached_tokens, usage.snap_mode = r1.cached_tokens, r1.snap_mode
                    usage.passes, usage.prefill_ms, usage.gen_ms = r1.passes, r1.prefill_ms, r1.gen_ms
                    usage.prompt_ms = r1.prefill_ms
                    usage.draft_n, usage.draft_n_accepted = r1.draft_n, r1.draft_n_accepted
                    if isinstance(self.draft_policy, NativeBatchDraftPolicy):
                        self.draft_policy.record_batch_stats(r1.draft_n, r1.draft_n_accepted)
                    _note_parallel(usage, r1)
                    if dec_fin.loop_hit is not None:
                        h = dec_fin.loop_hit
                        loop_info = dict(
                            where=h.where, kind=h.kind, period=h.period, run=h.run, at=h.at,
                            tokens_before=pipeline.gen_len,
                        )
                        usage.loop_guard = loop_info
                        finish = "length" if (not pipeline.stop_triggered and not pipeline.single_tool_stop) else "stop"
                    elif dec_fin.action in (TokenAction.STOP_KEEP, TokenAction.STOP_DROP) and dec_fin.finish:
                        finish = dec_fin.finish
                    transition(TurnState.S10_FLUSH)
                    continue

                # =====================================================================
                # TOKEN-STEP EXECUTION (S3_THINK_FREE / S5_ANSWER_FREE / S8_TOOL_INLINE_CONSTRAINED)
                # =====================================================================
                if cur_state in (
                    TurnState.S3_THINK_FREE,
                    TurnState.S5_ANSWER_FREE,
                    TurnState.S8_TOOL_INLINE_CONSTRAINED,
                ) and not is_batch:
                    assert prep is not None and pipeline is not None and stream is not None

                    # First token from S2_PREFILL hasn't been consumed yet
                    if not tok_step_first_consumed:
                        tok_step_first_consumed = True
                        assert cur_tok is not None
                        dec0 = pipeline.consume(cur_tok)
                        nxt_st = handle_step_decision(dec0, from_state=cur_state)
                        if nxt_st == TurnState.S6_CONSTRAINED:
                            think_ids = pipeline.generated_ids.copy()
                            constrained_prefix = np.concatenate([prompt, think_ids]).astype(np.int32)
                            prior_gen_tokens = int(think_ids.size)
                            usage.reasoning_tokens += _stream_reasoning_tokens(stream, int(think_ids.size))
                        transition(nxt_st)
                        continue

                    if self._is_cancelled(adapter, cancel_cb):
                        cancelled = True
                        finish = "stop"
                        transition(TurnState.S10_FLUSH)
                        continue

                    rem_tokens = max_new - pipeline.gen_len
                    if rem_tokens <= 0:
                        finish = "length"
                        transition(TurnState.S10_FLUSH)
                        continue

                    ctx_rem = (adapter.max_ctx - ctx_reserve) - adapter.fed_len
                    if ctx_rem <= 0:
                        finish = "length"
                        transition(TurnState.S10_FLUSH)
                        continue

                    # Path A: Forced token injection queue (S8_TOOL_INLINE_CONSTRAINED)
                    if forced_queue:
                        if not cur_tok_fed:
                            assert cur_tok is not None
                            adapter.step_token(cur_tok, want_logits=False)
                            usage.passes += 1
                        cur_tok_fed = False
                        cur_tok = forced_queue.pop(0)
                        dec_f = pipeline.consume(cur_tok)
                        nxt_st = handle_step_decision(dec_f, from_state=cur_state)
                        if nxt_st == TurnState.S6_CONSTRAINED:
                            think_ids = pipeline.generated_ids.copy()
                            constrained_prefix = np.concatenate([prompt, think_ids]).astype(np.int32)
                            prior_gen_tokens = int(think_ids.size)
                            usage.reasoning_tokens += _stream_reasoning_tokens(stream, int(think_ids.size))
                        transition(nxt_st)
                        continue

                    # Path B: Consult DraftPolicy for speculative vs plain token step
                    ddec = self.draft_policy.decide(
                        pos=adapter.fed_len,
                        rem_tokens=rem_tokens,
                        ctx_rem=ctx_rem,
                        in_reasoning=bool(stream.in_reasoning),
                        reasoning_tokens=int(stream.reasoning_tokens),
                        thinking_budget=pipeline.thinking_budget,
                        has_constraint=bool(active_constraint is not None),
                        has_forced=bool(forced_queue),
                        temperature=sampler.temperature,
                    )

                    if ddec.use_draft and adapter.caps.supports_draft:
                        assert cur_tok is not None
                        fed_before = adapter.fed_len
                        was_warm = bool(getattr(self.draft_policy, "spec_graph_warmed", True))
                        pick_fn = sampler.make_row_picker(pipeline.gen_len) if sampler.temperature > 0.0 else None
                        t_sd0 = self.clock()
                        burst: DraftBurst = adapter.step_draft(
                            cur_tok,
                            max_draft=ddec.max_draft,
                            stop_ids=() if params.ignore_eos else eos_ids,
                            pick_fn=pick_fn,
                        )
                        if burst.elapsed_ms <= 0.0:
                            burst.elapsed_ms = (self.clock() - t_sd0) * 1000.0
                        usage.passes += 1
                        self.draft_policy.on_draft_burst(
                            burst, pos=fed_before, was_graph_warm=was_warm, is_probe=ddec.is_probe
                        )
                        usage.draft_n += int(burst.draft_proposed)
                        usage.draft_n_accepted += int(burst.draft_accepted)

                        if not burst.emitted:
                            finish = "stop" if (not params.ignore_eos and burst.stopped_eos) else "length"
                            transition(TurnState.S10_FLUSH)
                            continue

                        broke_state: Optional[TurnState] = None
                        for idx_out, t_out in enumerate(burst.emitted):
                            cur_tok = int(t_out)
                            dec_b = pipeline.consume(cur_tok)
                            nxt_st = handle_step_decision(dec_b, from_state=cur_state)
                            is_last = idx_out == len(burst.emitted) - 1

                            if dec_b.action == TokenAction.INJECT_TOKENS:
                                if not is_last:
                                    # Keep cur_tok fed in KV (base + 2 + idx_out) and pop next forced token directly!
                                    rollback_target_pos = fed_before + 2 + idx_out
                                    rollback_next_state = TurnState.S8_TOOL_INLINE_CONSTRAINED
                                    cur_tok_fed = True
                                    broke_state = TurnState.S9_ROLLBACK_SYNC
                                else:
                                    cur_tok_fed = False
                                    broke_state = TurnState.S8_TOOL_INLINE_CONSTRAINED
                                break

                            if dec_b.action != TokenAction.CONTINUE or nxt_st == TurnState.S6_CONSTRAINED:
                                if nxt_st == TurnState.S6_CONSTRAINED:
                                    think_ids = pipeline.generated_ids.copy()
                                    constrained_prefix = np.concatenate([prompt, think_ids]).astype(np.int32)
                                    prior_gen_tokens = int(think_ids.size)
                                    usage.reasoning_tokens += _stream_reasoning_tokens(stream, int(think_ids.size))
                                if not is_last:
                                    rollback_target_pos = fed_before + 1 + idx_out
                                    rollback_next_state = nxt_st
                                    cur_tok_fed = False
                                    broke_state = TurnState.S9_ROLLBACK_SYNC
                                else:
                                    cur_tok_fed = False
                                    broke_state = nxt_st
                                break

                            # Mid-burst transition S3 -> S5 without exiting burst
                            if nxt_st != cur_state:
                                transition(nxt_st)

                        if broke_state is not None:
                            transition(broke_state)
                            continue

                        if not params.ignore_eos and burst.stopped_eos:
                            finish = "stop"
                            transition(TurnState.S10_FLUSH)
                            continue
                        continue

                    # Path C: Plain single-token step
                    assert cur_tok is not None
                    use_dev_greedy = bool(
                        adapter.caps.supports_device_greedy
                        and sampler.temperature <= 0.0
                        and active_constraint is None
                        and not adapter.suppressed_set
                    )
                    want_lg = bool(
                        active_constraint is not None
                        or sampler.temperature > 0.0
                        or (not use_dev_greedy and bool(adapter.suppressed_set))
                    )
                    t_st0 = self.clock()
                    pred_tok, lg = adapter.step_token(cur_tok, want_logits=want_lg, device_greedy=use_dev_greedy)
                    dt_st_ms = (self.clock() - t_st0) * 1000.0
                    usage.passes += 1
                    self.draft_policy.on_plain_step(dt_st_ms, pos=adapter.fed_len)

                    if active_constraint is not None:
                        logits = lg if lg is not None else adapter.get_logits(copy=False)
                        cur_tok = self._sample_with_constraint(
                            sampler, logits, active_constraint, adapter, seek_pos=pipeline.gen_len
                        )
                        active_constraint = None
                    elif pred_tok is not None:
                        cur_tok = sampler.pick_from_greedy_or_logits(
                            int(pred_tok),
                            lambda: lg if lg is not None else adapter.get_logits(copy=False),
                            suppressed_set=adapter.suppressed_set,
                            suppressed_arr=adapter.suppressed_array,
                            seek_pos=pipeline.gen_len,
                        )
                    else:
                        logits = lg if lg is not None else adapter.get_logits(copy=False)
                        cur_tok = self._sample_with_constraint(
                            sampler, logits, None, adapter, seek_pos=pipeline.gen_len
                        )

                    dec_p = pipeline.consume(cur_tok)
                    nxt_st = handle_step_decision(dec_p, from_state=cur_state)
                    if nxt_st == TurnState.S6_CONSTRAINED:
                        think_ids = pipeline.generated_ids.copy()
                        constrained_prefix = np.concatenate([prompt, think_ids]).astype(np.int32)
                        prior_gen_tokens = int(think_ids.size)
                        usage.reasoning_tokens += _stream_reasoning_tokens(stream, int(think_ids.size))
                    transition(nxt_st)
                    continue

                # =====================================================================
                # S9_ROLLBACK_SYNC
                # =====================================================================
                if cur_state == TurnState.S9_ROLLBACK_SYNC:
                    ok = adapter.truncate(rollback_target_pos)
                    self.draft_policy.on_truncate(rollback_target_pos)
                    needs_reprefill = not ok
                    transition(rollback_next_state)
                    continue

                # =====================================================================
                # S4_THINK_BRIDGE
                # =====================================================================
                if cur_state == TurnState.S4_THINK_BRIDGE:
                    assert prep is not None and pipeline is not None and stream is not None
                    bridge_kind = "budget" if (
                        pending_bridge_action == TokenAction.BUDGET_BRIDGE
                        or (pending_bridge_hit is not None and getattr(pending_bridge_hit, "kind", "") == "budget")
                    ) else "repeat"
                    if pending_bridge_hit is not None and usage.loop_guard is None:
                        h = pending_bridge_hit
                        loop_info = dict(
                            where=h.where, kind=h.kind, period=h.period, run=h.run, at=h.at,
                            tokens_before=pipeline.gen_len,
                        )
                        usage.loop_guard = loop_info
                    pending_bridge_action = None
                    pending_bridge_hit = None
                    loop_cut_reasoning = True
                    pipeline.flush_reasoning()

                    strategy = self.dialect.bridge_strategy
                    if strategy == "none":
                        finish = "length"
                        transition(TurnState.S10_FLUSH)
                        continue

                    if strategy == "reprefill":
                        bridge_ids = np.asarray(self.dialect.loop_bridge_ids(plan=prep.tool_plan), dtype=np.int32).ravel()
                        out_ids = pipeline.generated_ids.copy()
                        notice = self.dialect.loop_notice(bridge_kind)
                        if want_rf:
                            limit = max(0, max_new - prior_gen_tokens)
                            if int(out_ids.size) + int(bridge_ids.size) >= limit:
                                prior_gen_tokens += int(out_ids.size)
                                constrained_mode_ran = True
                                finish = "length"
                                transition(TurnState.S10_FLUSH)
                                continue
                            if notice:
                                emit("reasoning", notice)
                            constrained_prefix = np.concatenate([constrained_prefix, out_ids, bridge_ids]).astype(np.int32)
                            prior_gen_tokens += int(out_ids.size) + int(bridge_ids.size)
                            transition(TurnState.S6_CONSTRAINED)
                            continue

                        seq = np.concatenate([prompt, out_ids, bridge_ids]).astype(np.int32)
                        n2 = min(
                            max_new - 1 - int(out_ids.size) - int(bridge_ids.size),
                            adapter.max_ctx - int(seq.size) - self.context_margin,
                        )
                        if n2 < 16:
                            if loop_info is not None:
                                loop_info["answer_tokens"] = 0
                            finish = "length"
                            transition(TurnState.S10_FLUSH)
                            continue
                        if notice:
                            emit("reasoning", notice)
                        stage2_seq = seq
                        stage2_max = n2 + 1
                        stage2_active = True
                        transition(TurnState.S5_ANSWER_FREE)
                        continue

                    # strategy == "inline_inject" (Qwen4 & Inkling-2 Windows)
                    close_ids = tuple(int(x) for x in self.dialect.think_close_ids(plan=prep.tool_plan))
                    notice = self.dialect.loop_notice(bridge_kind)
                    if notice:
                        emit("reasoning", notice)
                    on_bridge_fn = getattr(self.dialect, "on_bridge", None)
                    if callable(on_bridge_fn):
                        on_bridge_fn(cstate, prep.tool_plan)

                    if want_rf:
                        out_ids = pipeline.generated_ids.copy()
                        if (
                            int(out_ids.size) + len(close_ids) > max_new
                            or int(prompt.size) + int(out_ids.size) + len(close_ids) > adapter.max_ctx - 1
                        ):
                            prior_gen_tokens = int(out_ids.size)
                            usage.reasoning_tokens += _stream_reasoning_tokens(stream, int(out_ids.size))
                            constrained_mode_ran = True
                            finish = "length"
                            transition(TurnState.S10_FLUSH)
                            continue
                        close_arr = np.asarray(close_ids, dtype=np.int32)
                        constrained_prefix = np.concatenate([prompt, out_ids, close_arr]).astype(np.int32)
                        prior_gen_tokens = int(out_ids.size) + len(close_ids)
                        usage.reasoning_tokens += _stream_reasoning_tokens(stream, int(out_ids.size))
                        transition(TurnState.S6_CONSTRAINED)
                        continue

                    if not close_ids or pipeline.gen_len >= max_new or (
                        int(prompt.size) + pipeline.gen_len >= adapter.max_ctx - ctx_reserve
                    ):
                        finish = "length"
                        transition(TurnState.S10_FLUSH)
                        continue

                    # Re-arm answer-only LoopWatch starting after the injected close tokens
                    pipeline.loop_watch = self.dialect.create_loop_watch(
                        prep, params, base=pipeline.gen_len + len(close_ids), in_reasoning=False
                    )
                    pipeline.loop_hit = None
                    pipeline.budget_closed = True

                    if not needs_reprefill and adapter.fed_len == int(prompt.size) + pipeline.gen_len - 1:
                        # Live KV state is intact: feed cur_tok and inject close_ids inline!
                        assert cur_tok is not None
                        adapter.step_token(cur_tok, want_logits=False)
                        usage.passes += 1
                        cur_tok_fed = False
                        cur_tok = close_ids[0]
                        forced_queue = list(close_ids[1:])
                        dec_c = pipeline.consume(cur_tok)
                        nxt_st = handle_step_decision(dec_c, from_state=TurnState.S4_THINK_BRIDGE)
                        if nxt_st == TurnState.S5_ANSWER_FREE and (forced_queue or active_constraint is not None):
                            nxt_st = TurnState.S8_TOOL_INLINE_CONSTRAINED
                        transition(nxt_st)
                        continue

                    # Truncate fell back to reset(): append close_ids to pipeline and re-prefill cleanly
                    needs_reprefill = False
                    for cid in close_ids:
                        pipeline._append_token_id(cid)
                        for kind, payload in pipeline._filter_single_tool(
                            pipeline._process_raw_events(stream.feed_token(cid))
                        ):
                            pipeline._emit_or_buf(kind, payload)
                    if pipeline.gen_len >= max_new:
                        finish = "length"
                        transition(TurnState.S10_FLUSH)
                        continue
                    bridge_prefix = np.concatenate([prompt, pipeline.generated_ids]).astype(np.int32)
                    pre_b = adapter.prefill(bridge_prefix, visual=prep.visual, want_logits=False)
                    if pre_b.first_token is not None:
                        cur_tok = sampler.pick_from_greedy_or_logits(
                            int(pre_b.first_token),
                            lambda: pre_b.first_logits if pre_b.first_logits is not None else adapter.get_logits(copy=False),
                            suppressed_set=adapter.suppressed_set,
                            suppressed_arr=adapter.suppressed_array,
                            seek_pos=pipeline.gen_len,
                        )
                    else:
                        lg_b = pre_b.first_logits if pre_b.first_logits is not None else adapter.get_logits(copy=False)
                        cur_tok = self._sample_with_constraint(sampler, lg_b, None, adapter, seek_pos=pipeline.gen_len)
                    cur_tok_fed = False
                    dec_b2 = pipeline.consume(cur_tok)
                    nxt_st = handle_step_decision(dec_b2, from_state=TurnState.S4_THINK_BRIDGE)
                    transition(nxt_st)
                    continue

                # =====================================================================
                # S6_CONSTRAINED (response_format JSON / JSON Schema)
                # =====================================================================
                if cur_state == TurnState.S6_CONSTRAINED:
                    assert prep is not None and rf is not None
                    constrained_mode_ran = True
                    ctx_limit = adapter.max_ctx - (self.context_margin if is_batch else 1)
                    rem = min(max_new - prior_gen_tokens, ctx_limit - int(constrained_prefix.size))
                    if rem <= 0:
                        finish = "length"
                        transition(TurnState.S10_FLUSH)
                        continue

                    from .. import grammar
                    gram = grammar.response_format_grammar(rf)
                    mask_cache = self._get_mask_cache(adapter, eos_ids)
                    gstate = gram.initial_state()

                    adapter.clear_cancel()
                    t0 = self.clock()
                    logits = _call_prefill_logits(
                        adapter,
                        constrained_prefix,
                        reset=bool(is_batch),
                        visual=prep.visual,
                    )
                    logits_active = True
                    pre_ms = (self.clock() - t0) * 1000.0
                    usage.prefill_ms += pre_ms
                    if not had_think_stage and usage.prompt_ms == 0.0:
                        usage.prompt_ms = pre_ms
                    if not had_think_stage:
                        last_pre = getattr(adapter, "_last_prefill_res", None)
                        if last_pre is not None:
                            usage.cached_tokens = min(max(0, int(last_pre.cached_tokens)), usage.prompt_tokens)
                            usage.snap_mode = int(last_pre.snap_mode)
                            if last_pre.vision_stats and usage.vision is None:
                                usage.vision = dict(last_pre.vision_stats)
                        else:
                            live_ct = getattr(getattr(adapter, "raw_engine", None), "_live_cached_tokens", None)
                            if isinstance(live_ct, int):
                                usage.cached_tokens = min(max(0, int(live_ct)), usage.prompt_tokens)
                                usage.snap_mode = 1 if usage.cached_tokens > 0 else 0
                        _notify_prefill(usage.prompt_tokens, usage.cached_tokens)

                    # Gemma 4 step-0 think_start opportunity (when enable_thinking=True starts outside <|channel>)
                    first_tok: Optional[int] = None
                    if (
                        prep.g4_can_think
                        and not g4_think_done
                        and rem > 1
                        and self.dialect.think_start_id >= 0
                        and self.dialect.think_start_id not in adapter.suppressed_set
                    ):
                        extra0 = (int(self.dialect.think_start_id),)
                        allowed0 = mask_cache.allowed_token_ids(
                            gram, gstate, eos_ids=eos_ids, ignore_eos=params.ignore_eos, extra_ids=extra0
                        )
                        if allowed0.size > 0:
                            try:
                                tok0 = sampler.sample(
                                    logits,
                                    allowed_ids=allowed0,
                                    suppressed_ids=self._resolve_suppressed(adapter),
                                )
                            except ValueError as exc:
                                raise RequestError(str(exc)) from exc
                            if tok0 == int(self.dialect.think_start_id):
                                g4_think_done = True
                                strip_g4_hdr = True
                                constrained_prefix = np.concatenate(
                                    [constrained_prefix, np.asarray([tok0], dtype=np.int32)]
                                ).astype(np.int32)
                                prior_gen_tokens += 1
                                if logits_active:
                                    logits_active = False
                                    end_fn = getattr(adapter, "end_logits", None) or getattr(
                                        getattr(adapter, "raw_engine", None), "end_logits", None
                                    )
                                    if callable(end_fn):
                                        end_fn()
                                transition(TurnState.S3_THINK_FREE)
                                continue
                            first_tok = tok0

                    if pipeline is not None:
                        pipeline.flush_reasoning()
                    ans_stream = self.dialect.create_output_stream(
                        prep, params, eos_ids=eos_ids, force_answer_mode=True
                    )
                    if hasattr(ans_stream, "_lead"):
                        setattr(ans_stream, "_lead", False)
                    ans_pipe = TokenPipeline(
                        stream=ans_stream,
                        emit=emit,
                        max_tokens=rem,
                        eos_ids=eos_ids,
                        ignore_eos=params.ignore_eos,
                        stop_filter=stop_filter,
                        tool_filter=tool_filter,
                        loop_watch=None,
                        dialect=None,
                        thinking_budget=0,
                        parallel_tool_calls=params.parallel_tool_calls,
                        buffer_answer_for_required_tool=False,
                        hidden_ids=eos_ids,
                        cancel_check=lambda: self._is_cancelled(adapter, cancel_cb),
                    )
                    pipeline = ans_pipe
                    stream = ans_stream
                    finish = "length"
                    for step in range(rem):
                        if self._is_cancelled(adapter, cancel_cb):
                            cancelled = True
                            finish = "cancelled"
                            break
                        if step == 0 and first_tok is not None:
                            tok = first_tok
                        else:
                            allowed = mask_cache.allowed_token_ids(
                                gram, gstate, eos_ids=eos_ids, ignore_eos=params.ignore_eos
                            )
                            if allowed.size == 0:
                                finish = "stop" if gram.is_accepting(gstate) else "length"
                                break
                            try:
                                tok = sampler.sample(
                                    logits,
                                    allowed_ids=allowed,
                                    suppressed_ids=self._resolve_suppressed(adapter),
                                )
                            except ValueError as exc:
                                raise RequestError(str(exc)) from exc

                        dec_c = ans_pipe.consume(tok)
                        if dec_c.action in (TokenAction.STOP_KEEP, TokenAction.STOP_DROP):
                            finish = dec_c.finish or "stop"
                            if finish == "cancelled":
                                cancelled = True
                            break
                        nxt_gs = gram.advance(gstate, mask_cache.token_text(tok))
                        if nxt_gs is None:
                            finish = "stop" if gram.is_accepting(gstate) else "length"
                            break
                        gstate = nxt_gs
                        if step + 1 < rem:
                            if self._is_cancelled(adapter, cancel_cb):
                                cancelled = True
                                finish = "cancelled"
                                break
                            if not is_batch and adapter.fed_len >= adapter.max_ctx - 1:
                                finish = "length"
                                break
                            ts = self.clock()
                            logits = adapter.step_logits(tok)
                            usage.gen_ms += (self.clock() - ts) * 1000.0
                            usage.passes += 1

                    constrained_gen_len = ans_pipe.gen_len
                    if usage.loop_guard is not None:
                        b_len = int(len(self.dialect.loop_bridge_ids(plan=prep.tool_plan)))
                        usage.loop_guard.update(answer_tokens=constrained_gen_len, extra_tokens=b_len + constrained_gen_len)
                    transition(TurnState.S10_FLUSH)
                    continue

                # =====================================================================
                # S10_FLUSH
                # =====================================================================
                if cur_state == TurnState.S10_FLUSH:
                    assert prep is not None and pipeline is not None and stream is not None
                    if t_gen0 is not None and not is_batch and not constrained_mode_ran:
                        usage.gen_ms += (self.clock() - t_gen0) * 1000.0
                        t_gen0 = None

                    pipeline.flush()
                    if pipeline.single_tool_stop:
                        finish = "stop"
                        usage.tool_calls = 1
                    else:
                        usage.tool_calls = max(usage.tool_calls, pipeline.tool_calls)

                    if pipeline.stop_triggered:
                        finish = "stop"

                    # Decide whether S7_TOOL_FALLBACK must run for tool_choice="required"
                    if (
                        tool_req_fallback
                        and usage.tool_calls == 0
                        and not pipeline.stop_triggered
                        and not cancelled
                        and not self._is_cancelled(adapter, cancel_cb)
                        and self.dialect.required_tool_strategy == "post_fallback"
                        and has_logits
                    ):
                        out_ids = pipeline.generated_ids.copy()
                        re_end = getattr(stream, "think_end_at", None)
                        skip_fb = False
                        if re_end is not None and int(re_end) < int(out_ids.size):
                            fb_prefix = np.concatenate([prompt, out_ids[: int(re_end) + 1]]).astype(np.int32)
                            fb_prior_gen = int(re_end) + 1
                        elif (
                            usage.loop_guard
                            and usage.loop_guard.get("where") == "reasoning"
                            and int(len(self.dialect.loop_bridge_ids(plan=prep.tool_plan))) > 0
                            and int(usage.loop_guard.get("extra_tokens", 0)) > 0
                        ):
                            b_ids = np.asarray(self.dialect.loop_bridge_ids(plan=prep.tool_plan), dtype=np.int32)
                            fb_prefix = np.concatenate([prompt, out_ids, b_ids]).astype(np.int32)
                            fb_prior_gen = int(out_ids.size) + int(b_ids.size)
                        elif getattr(stream, "in_reasoning", False):
                            if not is_batch and self.dialect.think_end_id >= 0:
                                think_body = [int(t) for t in out_ids.tolist() if int(t) not in eos_ids]
                                think_kept = np.asarray(think_body + [int(self.dialect.think_end_id)], dtype=np.int32)
                                fb_prefix = np.concatenate([prompt, think_kept]).astype(np.int32)
                                fb_prior_gen = int(think_kept.size)
                            else:
                                skip_fb = True
                        else:
                            fb_prefix = prompt
                            fb_prior_gen = 0

                        if not skip_fb and fb_prefix is not None and fb_prior_gen < max_new:
                            transition(TurnState.S7_TOOL_FALLBACK)
                            continue

                    pipeline.flush_buffered_answer()
                    transition(TurnState.S11_FINALIZE)
                    continue

                # =====================================================================
                # S7_TOOL_FALLBACK (constrained required tool-call fallback)
                # =====================================================================
                if cur_state == TurnState.S7_TOOL_FALLBACK:
                    assert prep is not None and pipeline is not None and fb_prefix is not None
                    assert params.tools is not None
                    ctx_limit = adapter.max_ctx - (self.context_margin if is_batch else 1)
                    rem = min(max_new - fb_prior_gen, ctx_limit - int(fb_prefix.size))
                    if rem < 2:
                        pipeline.flush_buffered_answer()
                        transition(TurnState.S11_FINALIZE)
                        continue

                    gram, forced_open_ids, close_eos_ids = self.dialect.required_tool_grammar(
                        params.tools, params.tool_choice
                    )
                    mask_cache = self._get_mask_cache(adapter, eos_ids)
                    gstate = gram.initial_state()
                    open_arr = np.asarray(forced_open_ids, dtype=np.int32)
                    fb_seq = (
                        np.concatenate([fb_prefix, open_arr]).astype(np.int32)
                        if open_arr.size > 0
                        else fb_prefix
                    )

                    adapter.clear_cancel()
                    t0 = self.clock()
                    logits = _call_prefill_logits(
                        adapter,
                        fb_seq,
                        reset=bool(is_batch),
                        visual=prep.visual,
                    )
                    logits_active = True
                    pre_ms = (self.clock() - t0) * 1000.0
                    # For batch_poll C stubs returning dummy all-zero logits, keep buffered plain text.
                    if is_batch and open_arr.size == 0 and not np.any(logits):
                        pipeline.flush_buffered_answer()
                        transition(TurnState.S11_FINALIZE)
                        continue
                    usage.prefill_ms += pre_ms

                    fb_stream = self.dialect.create_output_stream(
                        prep, params, eos_ids=eos_ids, force_answer_mode=True
                    )
                    if hasattr(fb_stream, "_lead"):
                        setattr(fb_stream, "_lead", False)
                    for oid in forced_open_ids:
                        fb_stream.feed_token(int(oid))
                    fb_stopf = StopFilter(params.stop)
                    fb_toolf = self.dialect.create_tool_filter(params)
                    fb_pipe = TokenPipeline(
                        stream=fb_stream,
                        emit=emit,
                        max_tokens=max(1, rem - len(forced_open_ids)),
                        eos_ids=close_eos_ids,
                        ignore_eos=False,
                        stop_filter=fb_stopf,
                        tool_filter=fb_toolf,
                        loop_watch=None,
                        dialect=None,
                        thinking_budget=0,
                        parallel_tool_calls=params.parallel_tool_calls,
                        buffer_answer_for_required_tool=False,
                        hidden_ids=eos_ids,
                        cancel_check=lambda: self._is_cancelled(adapter, cancel_cb),
                    )
                    close_set = frozenset(int(x) for x in close_eos_ids)
                    inner_ids: List[int] = []
                    fb_steps = max(0, rem - len(forced_open_ids))

                    for step in range(fb_steps):
                        if self._is_cancelled(adapter, cancel_cb):
                            cancelled = True
                            break
                        allowed = mask_cache.allowed_token_ids(
                            gram, gstate, eos_ids=close_eos_ids, ignore_eos=False
                        )
                        if allowed.size == 0:
                            break
                        try:
                            tok = sampler.sample(
                                logits,
                                allowed_ids=allowed,
                                suppressed_ids=self._resolve_suppressed(adapter),
                            )
                        except ValueError as exc:
                            raise RequestError(str(exc)) from exc
                        if tok not in close_set:
                            inner_ids.append(tok)
                        dec_fb = fb_pipe.consume(tok)
                        if tok in close_set or dec_fb.action in (TokenAction.STOP_KEEP, TokenAction.STOP_DROP):
                            break
                        nxt_gs = gram.advance(gstate, mask_cache.token_text(tok))
                        if nxt_gs is None:
                            break
                        gstate = nxt_gs
                        if step + 1 < fb_steps:
                            if self._is_cancelled(adapter, cancel_cb):
                                cancelled = True
                                break
                            if not is_batch and adapter.fed_len >= adapter.max_ctx - 1:
                                break
                            ts = self.clock()
                            logits = adapter.step_logits(tok)
                            usage.gen_ms += (self.clock() - ts) * 1000.0
                            usage.passes += 1

                    fb_pipe.flush()

                    made_call = fb_pipe.tool_calls > 0
                    if not made_call and inner_ids:
                        tok_decode = getattr(self.dialect, "fmt", None) or getattr(self.dialect, "tok", None)
                        if tok_decode is not None and hasattr(tok_decode, "decode"):
                            inner_text = tok_decode.decode(inner_ids)
                        else:
                            inner_text = "".join(mask_cache.token_text(i) for i in inner_ids)
                        relaxed = self.dialect.parse_relaxed_tool_call(inner_text, params.tools)
                        if relaxed is not None:
                            emit("tool_call", relaxed)
                            fb_pipe.tool_calls += 1
                            made_call = True

                    if made_call:
                        pipeline.buffered_answer.clear()
                        usage.tool_calls = fb_pipe.tool_calls
                        fallback_succeeded = True
                        fb_committed_ids = np.concatenate(
                            [fb_seq[int(prompt.size) :], fb_pipe.generated_ids]
                        ).astype(np.int32)
                        usage.completion_tokens = max(
                            fb_prior_gen + len(forced_open_ids) + fb_pipe.gen_len,
                            usage.reasoning_tokens,
                        )
                        finish = "tool_calls"
                    else:
                        fb_committed_ids = None
                        pipeline.flush_buffered_answer()
                    transition(TurnState.S11_FINALIZE)
                    continue

                # =====================================================================
                # S11_FINALIZE
                # =====================================================================
                if cur_state == TurnState.S11_FINALIZE:
                    if pipeline is not None and stream is not None and prep is not None:
                        committed_gen_ids: Optional[np.ndarray] = None
                        if fallback_succeeded:
                            usage.finish = "tool_calls"
                            committed_gen_ids = locals().get("fb_committed_ids")
                        elif constrained_mode_ran:
                            usage.completion_tokens = prior_gen_tokens + constrained_gen_len
                            usage.finish = "stop" if (finish == "stop" or stop_filter.hit) else "length"
                            if usage.tool_calls > 0 and usage.finish == "stop":
                                usage.finish = "tool_calls"
                            elif stop_filter.hit:
                                usage.stop_sequence = stop_filter.hit_sequence
                            c_gen = pipeline.generated_ids
                            if not is_batch and stop_filter.hit:
                                commit_fn = getattr(self.dialect, "committed_prefix_tokens", None)
                                if callable(commit_fn):
                                    n_c_keep = int(
                                        commit_fn(
                                            c_gen,
                                            False,
                                            eos_ids,
                                            stops=params.stop,
                                            tools=None,
                                            single_tool_only=False,
                                            kept_content_len=sum(len(s) for s in emitted_content_parts),
                                        )
                                    )
                                    c_gen = c_gen[:n_c_keep]
                                    target_c_pos = int(constrained_prefix.size) + n_c_keep
                                    if adapter.fed_len > target_c_pos:
                                        adapter.truncate(target_c_pos)
                            committed_gen_ids = np.concatenate(
                                [constrained_prefix[int(prompt.size) :], c_gen]
                            ).astype(np.int32)
                        else:
                            out_ids = pipeline.generated_ids
                            if is_batch and stop_filter.hit and stage2_extra_tokens == 0:
                                n_out = self.dialect.stop_prefix_tokens(
                                    out_ids, prep.in_reasoning, eos_ids, params.stop
                                )
                            else:
                                n_out = int(out_ids.size)

                            n_committed = int(out_ids.size)
                            if not is_batch and (stop_filter.hit or pipeline.single_tool_stop):
                                commit_fn = getattr(self.dialect, "committed_prefix_tokens", None)
                                if callable(commit_fn):
                                    n_committed = int(
                                        commit_fn(
                                            out_ids,
                                            prep.in_reasoning,
                                            eos_ids,
                                            stops=params.stop if stop_filter.hit else (),
                                            tools=params.tools,
                                            single_tool_only=bool(pipeline.single_tool_stop),
                                            kept_content_len=(
                                                sum(len(s) for s in emitted_content_parts)
                                                if stop_filter.hit
                                                else None
                                            ),
                                        )
                                    )
                                elif stop_filter.hit:
                                    n_committed = int(
                                        self.dialect.stop_prefix_tokens(
                                            out_ids, prep.in_reasoning, eos_ids, params.stop
                                        )
                                    )
                                target_pos = int(prompt.size) + n_committed
                                if adapter.fed_len > target_pos:
                                    adapter.truncate(target_pos)
                            committed_gen_ids = out_ids[:n_committed]

                            if usage.reasoning_tokens == 0:
                                usage.reasoning_tokens = _stream_reasoning_tokens(stream, n_out)
                            extra_toks = stage2_extra_tokens or int((usage.loop_guard or {}).get("extra_tokens", 0))
                            usage.completion_tokens = n_out + extra_toks
                            usage.finish = (
                                "stop"
                                if (finish == "stop" or stop_filter.hit or pipeline.single_tool_stop or cancelled)
                                else "length"
                            )
                            if usage.tool_calls > 0 and usage.finish == "stop":
                                usage.finish = "tool_calls"
                            elif stop_filter.hit and usage.finish == "stop":
                                usage.stop_sequence = stop_filter.hit_sequence

                        if not cancelled and committed_gen_ids is not None:
                            rec_fn = getattr(self.dialect, "record_committed_turn", None)
                            if callable(rec_fn):
                                rec_fn(
                                    prep=prep,
                                    gen_ids=committed_gen_ids,
                                    content="".join(emitted_content_parts),
                                    tool_calls=emitted_tool_calls,
                                )

                        tel = self.draft_policy.telemetry(usage.completion_tokens, usage.passes)
                        if tel is not None:
                            usage.spec = tel
                    else:
                        # Early cancel from S0_INIT / S2_PREFILL before pipeline creation
                        usage.completion_tokens = 0
                        usage.finish = "stop"

                    usage.cached_tokens = min(max(0, int(usage.cached_tokens)), max(0, int(usage.prompt_tokens)))
                    cleanup_resources()
                    transition(TurnState.S12_DONE)
                    continue

            return usage
        except BaseException as exc:
            cleanup_resources((type(exc), exc, exc.__traceback__))
            raise
        finally:
            cleanup_resources()


__all__ = [
    "TurnState",
    "TurnOrchestrator",
]
