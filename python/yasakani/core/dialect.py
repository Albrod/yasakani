# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Model dialect protocol capturing prompt formatting, stream parsing, tool constraints, and loop bridges."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Literal, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from .sampler import AllowSet

if TYPE_CHECKING:
    from .types import ChatParams


@dataclass(frozen=True)
class TokenConstraint:
    """Per-step token constraint (forced injection, allow whitelist, or ban list)."""

    forced_ids: Tuple[int, ...] = ()             # non-empty: inject deterministically from head
    allow_ids: Optional[AllowSet] = None         # non-None: only these token IDs are permitted
    ban_ids: Tuple[int, ...] = ()                # token IDs prohibited on this step


@dataclass
class PreparedTurn:
    """Normalized prepared prompt consumed by the turn orchestrator."""

    prompt_ids: np.ndarray                       # contiguous int32[L]
    in_reasoning: bool
    start_mode: str = "default"                  # "default" | "free" | "head" | "reasoning" | "call" | "content"
    visual: Any = None                           # model-specific visual payload (or None)
    tool_plan: Optional[Dict[str, Any]] = None   # model-specific tool enforcement plan
    reasoning_effort: Optional[str] = None
    g4_can_think: bool = False                   # Gemma 4 enable_thinking=True waiting for channel header
    legacy_tuple: Optional[tuple] = None         # legacy 2-tuple / 3-tuple / PreparedVisual / PreparedQwen4


@runtime_checkable
class OutputStreamProto(Protocol):
    """Incremental token-ID stream parser emitting ``(kind, payload)`` events."""

    seen: int
    in_reasoning: bool
    reasoning_tokens: int
    think_start_at: Optional[int]
    think_end_at: Optional[int]
    tool_calls: int

    def feed_token(self, token_id: int) -> List[Tuple[str, Any]]: ...
    def feed(self, ids: Sequence[int] | np.ndarray, *, final: bool = False) -> List[Tuple[str, Any]]: ...
    def flush(self) -> List[Tuple[str, Any]]: ...
    def reasoning_budget_reached(self, budget: int) -> bool: ...


@runtime_checkable
class ModelDialect(Protocol):
    """Family-specific contract for prompt preparation, output parsing, tool constraints, and loop bridging."""

    arch: str
    eos_ids: Tuple[int, ...]
    think_start_id: int
    think_end_id: int
    digit_ids: np.ndarray
    tool_parse_layer: Literal["text", "token_id"]             # text: Qwen3.8/Gemma 4, token_id: Qwen4/Inkling-2
    bridge_strategy: Literal["reprefill", "inline_inject", "none"]
    required_tool_strategy: Literal["post_fallback", "inline_trie", "none"]

    def prepare_turn(self, params: "ChatParams", *, vision: Any = None, max_ctx: int = 0) -> PreparedTurn: ...

    def create_output_stream(
        self,
        prepared: PreparedTurn,
        params: "ChatParams",
        *,
        eos_ids: Tuple[int, ...],
        force_answer_mode: bool = False,
        strip_g4_header: Optional[bool] = None,
    ) -> OutputStreamProto: ...

    def create_tool_filter(self, params: "ChatParams") -> Optional[Any]: ...

    def create_loop_watch(
        self,
        prepared: PreparedTurn,
        params: "ChatParams",
        *,
        base: int = 0,
        in_reasoning: Optional[bool] = None,
    ) -> Optional[Any]: ...

    def loop_bridge_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> np.ndarray: ...
    def think_close_ids(self, *, plan: Optional[Dict[str, Any]] = None) -> Tuple[int, ...]: ...
    def loop_notice(self, kind: str) -> Optional[str]: ...

    def required_tool_grammar(
        self,
        tools: Sequence[dict],
        tool_choice: Optional[str],
    ) -> Tuple[Any, Tuple[int, ...], Tuple[int, ...]]:
        """Return ``(grammar_obj, forced_open_ids, close_eos_ids)``."""
        ...

    def parse_relaxed_tool_call(self, inner_text: str, tools: Sequence[dict]) -> Optional[Dict[str, Any]]: ...
    def initial_constraint(self, prepared: PreparedTurn, params: "ChatParams") -> Optional[TokenConstraint]: ...

    def on_token_constraint(
        self,
        tid: int,
        prev_mode: str,
        stream: OutputStreamProto,
        state: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[TokenConstraint]]:
        """Inline constraint transition hook returning ``(None | 'DROP' | 'END', next_constraint)``."""
        ...

    def special_ids_for_mask(self, eos_ids: Tuple[int, ...], suppressed_ids: FrozenSet[int]) -> FrozenSet[int]: ...
    def stop_prefix_tokens(
        self,
        ids: np.ndarray,
        in_reasoning: bool,
        eos_ids: Tuple[int, ...],
        stops: Sequence[str],
    ) -> int: ...


__all__ = [
    "TokenConstraint",
    "PreparedTurn",
    "OutputStreamProto",
    "ModelDialect",
]
