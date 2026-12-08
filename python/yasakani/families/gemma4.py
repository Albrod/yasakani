# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Declarative Gemma 4 model family: _Gemma4LoopWatch, Gemma4Dialect, and GEMMA4_SPEC."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .. import grammar, loopguard
from ..core.dialect import PreparedTurn
from ..core.draft_policy import NativeBatchDraftPolicy
from ..core.registry import MemoryProfileHooks, ModelCaps, ModelSpec
from ..core.types import ChatParams, RequestError
from ..engine import CONTEXT_MARGIN
from ..runtime import GEMMA4_ARCH, GEMMA4_EOS_IDS, GEMMA4_HIDDEN, GEMMA4_VOCAB_SIZE, ModelPack
from ..textio import ToolCallFilter, parse_gemma4_tool_call
from .qwen38 import (
    QWEN38_EFFORT_ALIASES,
    QWEN38_SAMPLING_DEFAULTS,
    LibYsknEngineAdapter,
    Qwen38Dialect,
)


class _Gemma4LoopWatch:
    """Tracks Gemma 4 standard turns (starting outside ``<|channel>thought\\n``) so thinking
    budget and reasoning loop detection activate as soon as ``<|channel>`` is emitted."""

    def __init__(
        self,
        think_start: int,
        think_end: int,
        digit_ids: np.ndarray,
        *,
        budget: int = 0,
        loops: bool = True,
    ) -> None:
        self.think_start = int(think_start)
        self.think_end = int(think_end)
        self.digit_ids = digit_ids
        self.budget = max(0, int(budget))
        self.loops = bool(loops)
        self._pre = loopguard.LoopWatch(think_end, digit_ids, False, budget=0, loops=loops) if loops else None
        self._inner: Optional[loopguard.LoopWatch] = None
        self._think_base: Optional[int] = None

    def check(self, ids: np.ndarray) -> Optional[loopguard.LoopHit]:
        arr = np.asarray(ids, dtype=np.int32)
        if self._think_base is None:
            pos = np.flatnonzero(arr == self.think_start)
            if pos.size:
                self._think_base = int(pos[0]) + 1
                self._inner = loopguard.LoopWatch(
                    self.think_end,
                    self.digit_ids,
                    True,
                    budget=self.budget,
                    loops=self.loops,
                )
            else:
                return self._pre.check(arr) if self._pre is not None else None
        assert self._inner is not None
        h = self._inner.check(arr[self._think_base :])
        if h is None:
            return None
        return loopguard.LoopHit(
            where=h.where,
            kind=h.kind,
            period=h.period,
            run=h.run,
            at=self._think_base + h.at,
        )


class Gemma4Dialect(Qwen38Dialect):
    """Declarative :class:`ModelDialect` for Gemma 4 31B Dense.

    Handles ``<|channel>thought\\n...<channel|>`` reasoning blocks (including step-0
    ``think_start`` entry under ``response_format``), :class:`_Gemma4LoopWatch`,
    and Gemma 4 ``<|tool_call>call:name{...}<tool_call|>`` tool calls.
    """

    arch: str = GEMMA4_ARCH

    def __init__(self, fmt: Any, *, eos_ids: Optional[Sequence[int]] = None) -> None:
        super().__init__(fmt, eos_ids=eos_ids if eos_ids is not None else GEMMA4_EOS_IDS)

    def _build_bridge(self, fmt: Any) -> np.ndarray:
        return np.asarray(fmt.encode("\n<channel|>"), dtype=np.int32)

    def prepare_turn(self, params: ChatParams, *, vision: Any = None, max_ctx: int = 0) -> PreparedTurn:
        turn = Qwen38Dialect.prepare_turn(self, params, vision=vision, max_ctx=max_ctx)
        g4_can_think = (
            not bool(turn.in_reasoning)
            and bool(params.template_kwargs.get("enable_thinking"))
            and self.think_start_id >= 0
        )
        return PreparedTurn(
            prompt_ids=turn.prompt_ids,
            in_reasoning=bool(turn.in_reasoning),
            start_mode=turn.start_mode,
            g4_can_think=g4_can_think,
            visual=turn.visual,
            tool_plan=turn.tool_plan,
            legacy_tuple=turn.legacy_tuple,
        )

    def normalize_prepared(self, prepared: Any, params: ChatParams) -> PreparedTurn:
        if isinstance(prepared, PreparedTurn):
            return prepared
        if isinstance(prepared, tuple) and len(prepared) == 2:
            ids_raw, flag = prepared
            arr = np.ascontiguousarray(np.asarray(ids_raw, dtype=np.int32).ravel())
            vis = getattr(prepared, "visual", None)
            if vis is None:
                imgs = getattr(prepared, "images", None)
                if imgs:
                    vis = tuple(imgs)
            in_r = bool(flag)
            g4_can_think = (
                not in_r
                and bool(params.template_kwargs.get("enable_thinking"))
                and self.think_start_id >= 0
            )
            return PreparedTurn(
                prompt_ids=arr,
                in_reasoning=in_r,
                g4_can_think=g4_can_think,
                visual=vis,
                legacy_tuple=prepared,
            )
        raise TypeError(f"unsupported Gemma 4 prepared prompt type: {type(prepared).__name__}")

    def create_tool_filter(self, params: ChatParams) -> Optional[ToolCallFilter]:
        return ToolCallFilter(params.tools, is_gemma4=True) if params.tools else None

    def create_loop_watch(
        self,
        prepared: PreparedTurn,
        params: ChatParams,
        *,
        base: int = 0,
        in_reasoning: Optional[bool] = None,
    ) -> Optional[Any]:
        guard_on = bool(params.loop_guard) and not bool(params.ignore_eos)
        if in_reasoning is None and prepared.g4_can_think:
            budget = max(0, int(params.thinking_budget)) if not params.ignore_eos else 0
            if not (guard_on or budget):
                return None
            return _Gemma4LoopWatch(
                self.think_start_id,
                self.think_end_id,
                self.digit_ids,
                budget=budget,
                loops=guard_on,
            )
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

    def required_tool_grammar(
        self,
        tools: Sequence[dict],
        tool_choice: Optional[str],
    ) -> Tuple[Any, Tuple[int, ...], Tuple[int, ...]]:
        return grammar.tool_choice_grammar(tools, tool_choice, is_gemma4=True), (), self.eos_ids

    def parse_relaxed_tool_call(self, inner_text: str, tools: Sequence[dict]) -> Optional[Dict[str, Any]]:
        return parse_gemma4_tool_call(inner_text)


# ---- Declarative ModelSpec hooks ------------------------------------------------------------------------------------
def _load_gemma4_pack(root: Any, **kw: Any) -> ModelPack:
    return ModelPack.load(root, hf_inkling2=False)


def _build_gemma4_dialect(fmt: Any, **kw: Any) -> Gemma4Dialect:
    return Gemma4Dialect(fmt, eos_ids=kw.get("eos_ids"))


def _build_gemma4_adapter(engine: Any, **kw: Any) -> LibYsknEngineAdapter:
    return LibYsknEngineAdapter(engine)


def _build_gemma4_draft_policy(mode: str = "auto", **kw: Any) -> NativeBatchDraftPolicy:
    return NativeBatchDraftPolicy(mode=mode)  # type: ignore[arg-type]


def _gemma4_plan_context(pack: Any, args: Any, det: Any) -> Any:
    from .. import gpu
    return gpu.plan_context(pack, args, det) if hasattr(gpu, "plan_context") else None


def _gemma4_kv_bytes_per_token(_cfg: Any = None, **opts: Any) -> int:
    return int(opts.get("kv_bytes_per_token", 49152))


def _gemma4_configure_server(cfg: Any, pack_or_opts: Any = None) -> Any:
    cfg.effort_aliases = dict(QWEN38_EFFORT_ALIASES)
    cfg.keep_tool_ids = False
    cfg.sampling_defaults = dict(QWEN38_SAMPLING_DEFAULTS)
    cfg.vision_parts = False
    return cfg


GEMMA4_SPEC = ModelSpec(
    name="gemma4",
    priority=30,
    arch_aliases=(GEMMA4_ARCH,),
    caps=ModelCaps(
        supports_thinking=True,
        supports_thinking_budget=True,
        supports_tools=True,
        supports_tool_choice_required=True,
        supports_response_format=True,
        supports_vision=False,
        supports_parallel=False,
        supports_suppress=True,
        supports_steer=False,
        supports_loop_adapter=False,
        supports_yarn2=False,
        supports_wide_check=True,
        supports_copy_edit=False,
        keep_tool_ids=False,
        vision_parts_in_tool_role=False,
        full_vocab_sampling=False,
        default_loop_omega=0.0,
    ),
    sampling_defaults=dict(QWEN38_SAMPLING_DEFAULTS),
    effort_aliases=dict(QWEN38_EFFORT_ALIASES),
    eos_ids_default=GEMMA4_EOS_IDS,
    vocab_size_default=GEMMA4_VOCAB_SIZE,
    hidden_size_default=GEMMA4_HIDDEN,
    context_margin=CONTEXT_MARGIN,
    min_output_room=1024,
    min_tool_output_room=2048,
    load_pack=_load_gemma4_pack,
    build_dialect=_build_gemma4_dialect,
    build_adapter=_build_gemma4_adapter,
    build_draft_policy=_build_gemma4_draft_policy,
    memory_hooks=MemoryProfileHooks(
        plan_context=_gemma4_plan_context,
        kv_bytes_per_token=_gemma4_kv_bytes_per_token,
    ),
    configure_server=_gemma4_configure_server,
)


__all__ = [
    "_Gemma4LoopWatch",
    "Gemma4Dialect",
    "GEMMA4_SPEC",
]
