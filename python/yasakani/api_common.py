# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Shared request parsing, ID generation, and single-tool gating for all HTTP API dialects.

Consumed by:
  - ``yasakani/server.py`` (OpenAI ``/v1/chat/completions``)
  - ``yasakani/anthropic.py`` (Anthropic ``/v1/messages`` and ``/v1/messages/count_tokens``)
  - ``yasakani/responses.py`` (OpenAI ``/v1/responses``)
"""
from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Tuple, Type

from .chat import DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P, RequestError


@dataclass(frozen=True)
class SamplingAndLimits:
    """Validated sampling parameters and generation limits shared across API dialects."""

    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    seed: Optional[int]
    ignore_eos: bool
    loop_guard: bool


def _parse_number(
    body: Mapping[str, Any],
    key: str,
    default: Any,
    lo: Optional[float],
    hi: Optional[float],
    kind: type,
    error_cls: Type[Exception],
) -> Any:
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool):
        raise error_cls(f"{key} must be a number")
    if kind is int and isinstance(v, float) and (not math.isfinite(v) or not v.is_integer()):
        raise error_cls(f"{key} must be an integer")
    try:
        v = kind(v)
    except (TypeError, ValueError, OverflowError) as ex:
        raise error_cls(f"{key} must be a number") from ex
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        raise error_cls(f"{key} must be a finite number")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        if hi is None:
            raise error_cls(f"{key} must be >= {lo}")
        raise error_cls(f"{key} must be between {lo} and {hi}")
    return v


def parse_sampling_and_limits(
    body: Mapping[str, Any],
    cfg: Any,
    *,
    max_token_keys: Tuple[str, ...] = ("max_completion_tokens", "max_tokens"),
    max_tokens_required: bool = False,
    allow_min_p: bool = True,
    allow_ignore_eos: bool = True,
    allow_loop_guard: bool = True,
    error_cls: Type[Exception] = RequestError,
) -> SamplingAndLimits:
    """Parse and validate token limits and sampling controls with ``cfg`` defaults."""
    chosen_key: Optional[str] = None
    raw_mt: Any = None
    for k in max_token_keys:
        v = body.get(k)
        if v is not None:
            chosen_key = k
            raw_mt = v
            break

    if raw_mt is None:
        if max_tokens_required:
            primary = max_token_keys[0] if max_token_keys else "max_tokens"
            raise error_cls(f"{primary} is required")
        max_tokens = int(getattr(cfg, "default_max_tokens", 32768))
    else:
        if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
            raise error_cls(f"{chosen_key} must be a positive integer")
        max_tokens = int(raw_mt)

    cap = getattr(cfg, "max_tokens_cap", None)
    if cap:
        max_tokens = min(max_tokens, int(cap))

    defaults = getattr(cfg, "sampling_defaults", None) or {}
    temperature = _parse_number(body, "temperature", defaults.get("temperature", DEFAULT_TEMPERATURE), 0.0, 2.0, float, error_cls)
    top_p = _parse_number(body, "top_p", defaults.get("top_p", DEFAULT_TOP_P), 1e-6, 1.0, float, error_cls)
    top_k = _parse_number(body, "top_k", defaults.get("top_k", DEFAULT_TOP_K), 0, None, int, error_cls)
    min_p = _parse_number(body, "min_p", 0.0, 0.0, 1.0, float, error_cls) if allow_min_p else 0.0

    raw_seed = body.get("seed")
    if raw_seed is None:
        seed = getattr(cfg, "default_seed", None)
    else:
        seed = _parse_number(body, "seed", 0, None, None, int, error_cls)

    ignore_eos = bool(body.get("ignore_eos", False)) if allow_ignore_eos else False
    loop_guard = (body.get("loop_guard", True) is not False) if allow_loop_guard else True

    return SamplingAndLimits(
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        seed=seed,
        ignore_eos=ignore_eos,
        loop_guard=loop_guard,
    )


def make_tool_call_id(
    prefix: str,
    seed: Optional[int],
    index: int,
    *,
    turn_salt: Optional[int] = None,
) -> str:
    """Return a deterministic ``<prefix><sha256[:16]>`` when ``seed`` is set, else random ``<prefix><uuid[:24]>``."""
    if seed is not None:
        if turn_salt:
            raw = f"{int(seed)}:{int(turn_salt)}:{int(index)}"
        else:
            raw = f"{int(seed)}:{int(index)}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"{prefix}{digest}"
    return f"{prefix}{uuid.uuid4().hex[:24]}"


def message_turn_salt(messages: Any) -> int:
    """Return a deterministic non-zero turn salt on multi-turn histories (0 on Turn 1 for backward compatibility)."""
    if not isinstance(messages, (list, tuple)):
        return 0
    has_prior_assistant = any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)
    return len(messages) if has_prior_assistant else 0


class SingleToolGate:
    """Block events after the first ``tool_call`` when ``parallel_tool_calls=False`` and fire ``on_limit`` once."""

    def __init__(self, *, enabled: bool = False, on_limit: Optional[Callable[[], None]] = None) -> None:
        self.enabled = bool(enabled)
        self._on_limit = on_limit
        self.fired = False

    def allow(self, kind: str) -> bool:
        """Return ``True`` if an event of type ``kind`` may be emitted."""
        if not self.enabled:
            return True
        if self.fired:
            return False
        if kind == "tool_call":
            self.fired = True
            return True
        return True

    def after_tool_call(self) -> None:
        """Invoke ``on_limit`` at most once after the first allowed ``tool_call`` has been emitted."""
        if self.enabled and self.fired and self._on_limit is not None:
            cb = self._on_limit
            self._on_limit = None
            cb()
