# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Low-level engine adapter protocol and capability/result containers."""
from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, List, Literal, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from .sampler import SamplingConfig


@dataclass(frozen=True)
class EngineCaps:
    """Dynamic capability descriptor of a concrete or mock inference engine."""

    execution_mode: Literal["batch_poll", "token_step"]  # Engine/ScheduledEngine="batch_poll", Qwen4/Ink2="token_step"
    supports_logits: bool = True                         # prefill_logits / step_logits / get_logits availability
    supports_draft: bool = False                         # step_draft / spec_step availability
    supports_spec_sampling: bool = False                 # lossless speculative sampling at temperature > 0
    supports_device_greedy: bool = False                 # device-side greedy top-1 (skips logits D2H copy)
    supports_truncate: bool = False                      # in-place KV / recurrent state rollback
    rollback_limit: int = 0                              # max rollback positions (0 = unlimited or unsupported)
    draft_block_size: int = 0                            # max tokens proposed per draft burst
    supports_visual: bool = False
    supports_suppress: bool = False
    supports_cancel_cb: bool = True
    supports_parallel: bool = False
    supports_wide_check: bool = False
    vocab_size: int = 0
    padded_vocab_size: int = 0


@dataclass
class PrefillResult:
    """Result returned by :meth:`EngineAdapter.prefill`."""

    first_token: Optional[int] = None                    # greedy first token predicted from prompt
    first_logits: Optional[np.ndarray] = None            # optional float32[V] logits for first token
    cached_tokens: int = 0
    snap_mode: int = 0
    prefill_ms: float = 0.0
    vision_stats: Optional[Dict[str, Any]] = None


@dataclass
class DraftBurst:
    """Result returned by one speculative :meth:`EngineAdapter.step_draft` pass."""

    emitted: List[int]                                   # all confirmed tokens (accepted drafts + bonus/next token)
    draft_proposed: int = 0
    draft_accepted: int = 0
    stopped_eos: bool = False
    elapsed_ms: float = 0.0
    next_logits: Optional[np.ndarray] = None
    is_copy_pass: bool = False


@dataclass
class BatchGenResult:
    """Result returned by one :meth:`EngineAdapter.generate_batch` call."""

    ids: np.ndarray                                      # int32[N]
    finish: Literal["stop", "length", "cancelled"]
    cached_tokens: int = 0
    snap_mode: int = 0
    passes: int = 0
    prefill_ms: float = 0.0
    gen_ms: float = 0.0
    draft_n: int = 0
    draft_n_accepted: int = 0
    stats: Dict[str, float] = field(default_factory=dict)


@runtime_checkable
class EngineAdapter(Protocol):
    """Unified low-level adapter contract across batch-poll and token-step engines."""

    @property
    def raw_engine(self) -> Any: ...

    @property
    def max_ctx(self) -> int: ...

    @property
    def caps(self) -> EngineCaps: ...

    @property
    def eos_ids(self) -> Tuple[int, ...]: ...

    @property
    def suppressed_set(self) -> FrozenSet[int]: ...      # O(1) cached reference (no hot-path copy)

    @property
    def suppressed_array(self) -> Optional[np.ndarray]: ...

    @property
    def fed_len(self) -> int: ...                        # committed token count inside the engine state

    def clear_cancel(self) -> None: ...
    def cancel(self) -> None: ...
    def is_cancelled(self) -> bool: ...
    def reset(self) -> None: ...
    def set_sampling(self, smp: "SamplingConfig") -> None: ...

    def visual_context(self, visual: Any) -> AbstractContextManager[None]: ...

    # --- Token-step path (Qwen4 / Inkling-2 / constrained decoding) ---
    def prefill(
        self,
        prompt_ids: np.ndarray,
        *,
        visual: Any = None,
        want_logits: bool = False,
    ) -> PrefillResult: ...

    def step_token(
        self,
        token_id: int,
        *,
        want_logits: bool = False,
        device_greedy: bool = False,
    ) -> Tuple[Optional[int], Optional[np.ndarray]]: ...

    def step_draft(
        self,
        anchor_token: int,
        *,
        max_draft: int,
        stop_ids: Tuple[int, ...],
        pick_fn: Optional[Callable[[np.ndarray], int]] = None,
        want_logits: bool = False,
    ) -> DraftBurst: ...

    def get_logits(self, *, copy: bool = False) -> np.ndarray: ...
    def truncate(self, pos: int) -> bool: ...            # True = in-place rollback ok, False = reset fallback

    # --- Batch-poll path (Qwen3.8 / Gemma 4 / HF-Inkling-2 / ScheduledEngine) ---
    def generate_batch(
        self,
        prompt_ids: np.ndarray,
        max_new: int,
        *,
        stop_ids: Optional[Sequence[int]],
        on_tokens: Optional[Callable[[np.ndarray], None]] = None,
    ) -> BatchGenResult: ...

    def prefill_logits(self, prompt_ids: np.ndarray, *, reset: bool = True, visual: Any = None) -> np.ndarray: ...
    def step_logits(self, token_id: int) -> np.ndarray: ...
    def draft_stats_snapshot(self) -> Dict[str, Any]: ...


__all__ = [
    "EngineCaps",
    "PrefillResult",
    "DraftBurst",
    "BatchGenResult",
    "EngineAdapter",
]
