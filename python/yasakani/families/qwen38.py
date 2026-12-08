# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Declarative Qwen3.8 model family: Qwen38Dialect, LibYsknEngineAdapter, and QWEN38_SPEC."""
from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, FrozenSet, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .. import grammar, loopguard
from .._native import YasakaniError
from ..core.adapter import BatchGenResult, DraftBurst, EngineCaps, PrefillResult
from ..core.dialect import PreparedTurn, TokenConstraint
from ..core.draft_policy import NativeBatchDraftPolicy
from ..core.registry import MemoryProfileHooks, ModelCaps, ModelSpec
from ..core.sampler import SamplingConfig
from ..core.types import ChatParams, RequestError, StopFilter
from ..engine import CONTEXT_MARGIN, Sampling
from ..runtime import EOS_IDS, HIDDEN, VOCAB_SIZE, ModelPack
from ..textio import OutputStream, ToolCallFilter, parse_tool_call, tool_schemas

QWEN38_SAMPLING_DEFAULTS: Dict[str, float] = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
}

QWEN38_EFFORT_ALIASES: Dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "xhigh",
    "xhigh": "xhigh",
}


class _TextOutputStreamAdapter:
    """Adapter presenting :class:`yasakani.textio.OutputStream` as :class:`OutputStreamProto`."""

    def __init__(
        self,
        fmt: Any,
        in_reasoning: bool,
        *,
        hidden_ids: Sequence[int] = EOS_IDS,
        g4_strip_header: Optional[bool] = None,
        convert_answer: bool = True,
    ) -> None:
        self._inner = OutputStream(
            fmt,
            in_reasoning,
            hidden_ids=hidden_ids,
            g4_strip_header=g4_strip_header,
            convert_answer=convert_answer,
        )
        self._ids: List[int] = []
        self._flushed: bool = False
        self.reasoning_tokens: int = 0
        self.tool_calls: int = 0

    @property
    def seen(self) -> int:
        return int(self._inner.seen)

    @property
    def in_reasoning(self) -> bool:
        return bool(self._inner.in_reasoning)

    @in_reasoning.setter
    def in_reasoning(self, value: bool) -> None:
        self._inner.in_reasoning = bool(value)

    @property
    def think_start_at(self) -> Optional[int]:
        return self._inner.think_start_at

    @property
    def think_end_at(self) -> Optional[int]:
        return self._inner.think_end_at

    @property
    def _lead(self) -> bool:
        return bool(self._inner._lead)

    @_lead.setter
    def _lead(self, value: bool) -> None:
        self._inner._lead = bool(value)

    def feed_token(self, token_id: int) -> List[Tuple[str, Any]]:
        tid = int(token_id)
        was_in_reasoning = self._inner.in_reasoning
        think_end = getattr(self._inner.fmt, "think_end", -1)
        if was_in_reasoning and tid not in self._inner.hidden and tid != think_end:
            self.reasoning_tokens += 1
        self._ids.append(tid)
        return list(self._inner.feed(np.asarray(self._ids, dtype=np.int32), final=False))

    def feed(self, ids: Sequence[int] | np.ndarray, *, final: bool = False) -> List[Tuple[str, Any]]:
        arr = np.asarray(ids, dtype=np.int32).ravel()
        events: List[Tuple[str, Any]] = []
        for i in range(self.seen, int(arr.size)):
            events.extend(self.feed_token(int(arr[i])))
        if final:
            events.extend(self.flush())
        return events

    def flush(self) -> List[Tuple[str, Any]]:
        if self._flushed:
            return []
        self._flushed = True
        return list(self._inner.feed(np.asarray(self._ids, dtype=np.int32), final=True))

    def reasoning_budget_reached(self, budget: int) -> bool:
        return budget > 0 and self.in_reasoning and self.reasoning_tokens >= budget


class LibYsknEngineAdapter:
    """``EngineAdapter`` wrapping :class:`yasakani.engine.Engine` or :class:`yasakani.sched.ScheduledEngine`."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self._suppressed_cache_src: Any = None
        self._suppressed_set_cache: FrozenSet[int] = frozenset()
        self._suppressed_arr_cache: Optional[np.ndarray] = None

    def wrap_peer(self, engine: Any) -> "LibYsknEngineAdapter":
        """Wrap a per-request engine handle (e.g. ``ScheduledEngine``) in a matching adapter."""
        return LibYsknEngineAdapter(engine)

    @property
    def raw_engine(self) -> Any:
        return self._engine

    @property
    def max_ctx(self) -> int:
        return int(self._engine.max_ctx)

    @property
    def caps(self) -> EngineCaps:
        eng = self._engine
        pack = getattr(eng, "pack", None)
        has_logits = (
            callable(getattr(eng, "prefill_logits", None))
            and callable(getattr(eng, "step_logits", None))
            and bool(getattr(eng, "supports_logits", True))
        )
        vocab = int(getattr(pack, "vocab_size", VOCAB_SIZE)) if pack is not None else int(getattr(eng, "vocab_size", VOCAB_SIZE))
        padded = int(getattr(pack, "padded_vocab_size", vocab)) if pack is not None else vocab
        return EngineCaps(
            execution_mode="batch_poll",
            supports_logits=has_logits,
            supports_draft=bool(getattr(pack, "draft", None) is not None),
            supports_spec_sampling=False,
            supports_device_greedy=False,
            supports_truncate=False,
            rollback_limit=0,
            draft_block_size=0,
            supports_visual=bool(getattr(eng, "supports_visual", False)),
            supports_suppress=bool(getattr(eng, "supports_suppress", False)),
            supports_cancel_cb=True,
            supports_parallel=bool(getattr(eng, "supports_parallel", False)),
            supports_wide_check=bool(getattr(eng, "supports_wide_check", False)),
            vocab_size=vocab,
            padded_vocab_size=padded,
        )

    @property
    def eos_ids(self) -> Tuple[int, ...]:
        pack = getattr(self._engine, "pack", None)
        raw = getattr(pack, "eos_ids", None) if pack is not None else getattr(self._engine, "eos_ids", None)
        if raw:
            return tuple(int(x) for x in raw)
        return EOS_IDS

    def _sync_suppressed(self) -> None:
        raw = getattr(self._engine, "suppressed_ids", ())
        if raw is self._suppressed_cache_src:
            return
        self._suppressed_cache_src = raw
        if not raw:
            self._suppressed_set_cache = frozenset()
            self._suppressed_arr_cache = None
        else:
            s = raw if isinstance(raw, frozenset) else frozenset(int(x) for x in raw)
            self._suppressed_set_cache = s
            self._suppressed_arr_cache = np.asarray(sorted(s), dtype=np.int32)

    @property
    def suppressed_set(self) -> FrozenSet[int]:
        self._sync_suppressed()
        return self._suppressed_set_cache

    @property
    def suppressed_array(self) -> Optional[np.ndarray]:
        self._sync_suppressed()
        return self._suppressed_arr_cache

    @property
    def fed_len(self) -> int:
        pos_fn = getattr(self._engine, "position", None)
        if callable(pos_fn):
            try:
                return int(pos_fn())
            except Exception:
                return 0
        return 0

    def clear_cancel(self) -> None:
        if hasattr(self._engine, "_cancelled"):
            try:
                self._engine._cancelled = False
            except Exception:
                pass

    def cancel(self) -> None:
        self._engine.cancel()

    def is_cancelled(self) -> bool:
        return bool(getattr(self._engine, "_cancelled", False))

    def reset(self) -> None:
        if hasattr(self._engine, "reset"):
            self._engine.reset()

    def set_sampling(self, smp: SamplingConfig) -> None:
        self._engine.set_sampling(
            Sampling(smp.temperature, smp.top_p, smp.top_k, smp.min_p, smp.seed, smp.mode)
        )

    def visual_context(self, visual: Any) -> contextlib.AbstractContextManager[None]:
        if visual is None:
            return contextlib.nullcontext()
        if isinstance(visual, dict):
            return self._engine.visual_input(**visual)
        return contextlib.nullcontext()

    # --- Token-step surface (used only if explicitly invoked) ---
    def prefill(
        self,
        prompt_ids: np.ndarray,
        *,
        visual: Any = None,
        want_logits: bool = False,
    ) -> PrefillResult:
        lg = self.prefill_logits(prompt_ids, reset=True)
        return PrefillResult(first_token=int(np.argmax(lg)), first_logits=lg if want_logits else None)

    def step_token(
        self,
        token_id: int,
        *,
        want_logits: bool = False,
        device_greedy: bool = False,
    ) -> Tuple[Optional[int], Optional[np.ndarray]]:
        lg = self.step_logits(token_id)
        return int(np.argmax(lg)), (lg if want_logits else None)

    def step_draft(
        self,
        anchor_token: int,
        *,
        max_draft: int,
        stop_ids: Tuple[int, ...],
        pick_fn: Optional[Callable[[np.ndarray], int]] = None,
        want_logits: bool = False,
    ) -> DraftBurst:
        raise NotImplementedError("LibYsknEngineAdapter runs speculative drafting inside generate_batch()")

    def get_logits(self, *, copy: bool = False) -> np.ndarray:
        raise NotImplementedError("LibYsknEngineAdapter returns logits via prefill_logits()/step_logits()")

    def truncate(self, pos: int) -> bool:
        return False

    # --- Batch-poll surface ---
    def generate_batch(
        self,
        prompt_ids: np.ndarray,
        max_new: int,
        *,
        stop_ids: Optional[Sequence[int]],
        on_tokens: Optional[Callable[[np.ndarray], None]] = None,
    ) -> BatchGenResult:
        r = self._engine.generate(prompt_ids, int(max_new), stop_ids=stop_ids, on_tokens=on_tokens)
        finish_val = r.finish if r.finish in ("stop", "length", "cancelled") else "length"
        return BatchGenResult(
            ids=np.asarray(r.ids, dtype=np.int32),
            finish=finish_val,  # type: ignore[arg-type]
            cached_tokens=int(getattr(r, "cached_tokens", 0)),
            snap_mode=int(getattr(r, "snap_mode", 0)),
            passes=int(getattr(r, "passes", 0)),
            prefill_ms=float(getattr(r, "prefill_ms", 0.0)),
            gen_ms=float(getattr(r, "gen_ms", 0.0)),
            draft_n=int(getattr(r, "draft_n", 0)),
            draft_n_accepted=int(getattr(r, "draft_n_accepted", 0)),
            stats=dict(getattr(r, "stats", None) or {}),
        )

    def prefill_logits(self, prompt_ids: np.ndarray, *, reset: bool = True, visual: Any = None) -> np.ndarray:
        _ = visual
        return self._engine.prefill_logits(prompt_ids, reset=reset)

    def step_logits(self, token_id: int) -> np.ndarray:
        return self._engine.step_logits(int(token_id))

    def end_logits(self) -> None:
        fn = getattr(self._engine, "end_logits", None)
        if callable(fn):
            fn()

    def draft_stats_snapshot(self) -> Dict[str, Any]:
        return {}


class Qwen38Dialect:
    """Declarative :class:`ModelDialect` for Qwen3.8-27B (and legacy Qwen3.5 packs)."""

    arch: str = "qwen35"
    tool_parse_layer: Literal["text", "token_id"] = "text"
    bridge_strategy: Literal["reprefill", "inline_inject", "none"] = "reprefill"
    required_tool_strategy: Literal["post_fallback", "inline_trie", "none"] = "post_fallback"

    def __init__(self, fmt: Any, *, eos_ids: Optional[Sequence[int]] = None) -> None:
        self.fmt = fmt
        self.eos_ids: Tuple[int, ...] = tuple(int(x) for x in (eos_ids if eos_ids is not None else EOS_IDS))
        self.think_start_id: int = int(getattr(fmt, "think_start", -1))
        self.think_end_id: int = int(getattr(fmt, "think_end", -1))
        self.digit_ids: np.ndarray = np.asarray(getattr(fmt, "digit_ids", np.zeros(0, dtype=np.int32)), dtype=np.int32)
        self._bridge: np.ndarray = self._build_bridge(fmt)

    def _build_bridge(self, fmt: Any) -> np.ndarray:
        bridge = np.asarray(fmt.encode(loopguard.BRIDGE), dtype=np.int32)
        if self.think_end_id >= 0 and self.think_end_id not in bridge.tolist():
            raise YasakaniError("tokenizer: </think> is not a single id in the loop-guard bridge")
        return bridge

    @property
    def bridge(self) -> np.ndarray:
        """Loop-guard bridge token array (backward compatible with ``ChatRunner.bridge``)."""
        return self._bridge

    def prepare_turn(self, params: ChatParams, *, vision: Any = None, max_ctx: int = 0) -> PreparedTurn:
        from ..vision import PreparedVisual, error_text, split_images

        messages, sources = split_images(params.messages, is_inkling2=False)
        if sources and vision is None:
            raise RequestError(
                "only text content is supported: image input is not configured "
                "(start the server with --mmproj, --llama-dir and --vision-model)"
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
            ctx = int(max_ctx) if max_ctx > 0 else 262144
            try:
                vis_prompt, visual = vision.prepare(prompt_arr, sources, self.fmt, ctx - CONTEXT_MARGIN, ctx)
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
                visual=visual,
                legacy_tuple=PreparedVisual(vis_arr, bool(in_reasoning), visual),
            )
        return PreparedTurn(
            prompt_ids=prompt_arr,
            in_reasoning=bool(in_reasoning),
            legacy_tuple=(prompt_arr, bool(in_reasoning)),
        )

    def create_output_stream(
        self,
        prepared: PreparedTurn,
        params: ChatParams,
        *,
        eos_ids: Tuple[int, ...],
        force_answer_mode: bool = False,
        strip_g4_header: Optional[bool] = None,
    ) -> _TextOutputStreamAdapter:
        from ..opencc_filter import should_convert_answer

        in_r = False if force_answer_mode else bool(prepared.in_reasoning)
        return _TextOutputStreamAdapter(
            self.fmt,
            in_r,
            hidden_ids=eos_ids,
            g4_strip_header=strip_g4_header,
            convert_answer=should_convert_answer(params),
        )

    def create_tool_filter(self, params: ChatParams) -> Optional[ToolCallFilter]:
        return ToolCallFilter(params.tools, is_gemma4=False) if params.tools else None

    def create_loop_watch(
        self,
        prepared: PreparedTurn,
        params: ChatParams,
        *,
        base: int = 0,
        in_reasoning: Optional[bool] = None,
    ) -> Optional[loopguard.LoopWatch]:
        guard_on = bool(params.loop_guard) and not bool(params.ignore_eos)
        in_r = prepared.in_reasoning if in_reasoning is None else bool(in_reasoning)
        budget = max(0, int(params.thinking_budget)) if (in_r and not params.ignore_eos) else 0
        if not (guard_on or budget):
            return None
        return loopguard.LoopWatch(
            self.think_end_id,
            self.digit_ids,
            in_r,
            base=int(base),
            budget=budget,
            loops=guard_on,
        )

    def loop_bridge_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> np.ndarray:
        return self._bridge

    def think_close_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> Tuple[int, ...]:
        return (self.think_end_id,) if self.think_end_id >= 0 else ()

    def loop_notice(self, kind: str) -> Optional[str]:
        return loopguard.BUDGET_NOTICE if kind == "budget" else loopguard.NOTICE

    def required_tool_grammar(
        self,
        tools: Sequence[dict],
        tool_choice: Optional[str],
    ) -> Tuple[Any, Tuple[int, ...], Tuple[int, ...]]:
        return grammar.tool_choice_grammar(tools, tool_choice, is_gemma4=False), (), self.eos_ids

    def parse_relaxed_tool_call(self, inner_text: str, tools: Sequence[dict]) -> Optional[Dict[str, Any]]:
        return parse_tool_call(inner_text, tool_schemas(tools))

    def initial_constraint(self, prepared: PreparedTurn, params: ChatParams) -> Optional[TokenConstraint]:
        return None

    def on_token_constraint(
        self,
        tid: int,
        prev_mode: str,
        stream: Any,
        state: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[TokenConstraint]]:
        return None, None

    def special_ids_for_mask(self, eos_ids: Tuple[int, ...], suppressed_ids: FrozenSet[int]) -> FrozenSet[int]:
        special = set(int(x) for x in eos_ids) | set(int(x) for x in suppressed_ids)
        for attr in ("think_start", "think_end", "im_start", "im_end"):
            val = getattr(self.fmt, attr, -1)
            if isinstance(val, int) and val >= 0:
                special.add(val)
        return frozenset(special)

    def get_mask_cache(
        self,
        *,
        eos_ids: Tuple[int, ...],
        suppressed_ids: FrozenSet[int],
        vocab_size: Optional[int] = None,
    ) -> grammar.TokenMaskCache:
        special = self.special_ids_for_mask(eos_ids, suppressed_ids)
        return grammar.get_token_mask_cache(self.fmt, vocab_size=vocab_size, special_ids=special)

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
        st = OutputStream(self.fmt, in_reasoning, hidden_ids=eos_ids)
        for i in range(int(arr.size)):
            for kind, text in st.feed(arr[: i + 1]):
                if kind == "content":
                    sf.push(text)
                    if sf.hit:
                        return i + 1
        return int(arr.size)


# ---- Declarative ModelSpec hooks ------------------------------------------------------------------------------------
def _load_qwen38_pack(root: Any, **kw: Any) -> ModelPack:
    return ModelPack.load(root, hf_inkling2=False)


def _build_qwen38_dialect(fmt: Any, **kw: Any) -> Qwen38Dialect:
    return Qwen38Dialect(fmt, eos_ids=kw.get("eos_ids"))


def _build_qwen38_adapter(engine: Any, **kw: Any) -> LibYsknEngineAdapter:
    return LibYsknEngineAdapter(engine)


def _build_qwen38_draft_policy(mode: str = "auto", **kw: Any) -> NativeBatchDraftPolicy:
    return NativeBatchDraftPolicy(mode=mode)  # type: ignore[arg-type]


def _qwen38_plan_context(pack: Any, args: Any, det: Any) -> Any:
    from .. import gpu
    return gpu.plan_context(pack, args, det) if hasattr(gpu, "plan_context") else None


def _qwen38_kv_bytes_per_token(_cfg: Any = None, **opts: Any) -> int:
    # KV5 packed format on Qwen3.8-27B (16 full-attn layers, 4 KV heads, dim 256)
    return int(opts.get("kv_bytes_per_token", 40960))


def _qwen38_configure_server(cfg: Any, pack_or_opts: Any = None) -> Any:
    cfg.effort_aliases = dict(QWEN38_EFFORT_ALIASES)
    cfg.keep_tool_ids = False
    cfg.sampling_defaults = dict(QWEN38_SAMPLING_DEFAULTS)
    cfg.vision_parts = False
    return cfg


QWEN38_SPEC = ModelSpec(
    name="qwen38",
    priority=40,
    arch_aliases=("qwen35", "qwen38"),
    caps=ModelCaps(
        supports_thinking=True,
        supports_thinking_budget=True,
        supports_tools=True,
        supports_tool_choice_required=True,
        supports_response_format=True,
        supports_vision=True,
        supports_parallel=True,
        supports_suppress=True,
        supports_steer=False,
        supports_loop_adapter=True,
        supports_yarn2=True,
        supports_wide_check=True,
        supports_copy_edit=False,
        keep_tool_ids=False,
        vision_parts_in_tool_role=False,
        full_vocab_sampling=False,
        default_loop_omega=0.15,
    ),
    sampling_defaults=dict(QWEN38_SAMPLING_DEFAULTS),
    effort_aliases=dict(QWEN38_EFFORT_ALIASES),
    eos_ids_default=EOS_IDS,
    vocab_size_default=VOCAB_SIZE,
    hidden_size_default=HIDDEN,
    context_margin=CONTEXT_MARGIN,
    min_output_room=1024,
    min_tool_output_room=2048,
    load_pack=_load_qwen38_pack,
    build_dialect=_build_qwen38_dialect,
    build_adapter=_build_qwen38_adapter,
    build_draft_policy=_build_qwen38_draft_policy,
    memory_hooks=MemoryProfileHooks(
        plan_context=_qwen38_plan_context,
        kv_bytes_per_token=_qwen38_kv_bytes_per_token,
    ),
    configure_server=_qwen38_configure_server,
    is_legacy_fallback=True,
)


__all__ = [
    "QWEN38_SAMPLING_DEFAULTS",
    "QWEN38_EFFORT_ALIASES",
    "LibYsknEngineAdapter",
    "Qwen38Dialect",
    "QWEN38_SPEC",
]
