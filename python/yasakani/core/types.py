# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Canonical request, usage, error, and stop-filtering types shared across all model families."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

# Default generation parameters (matching Qwen3.8 generation_config.json and chat.py).
DEFAULT_TEMPERATURE: float = 1.0
DEFAULT_TOP_P: float = 0.95
DEFAULT_TOP_K: int = 20


class RequestError(ValueError):
    """The request cannot be served as asked (maps to HTTP 400)."""


class ContextLengthError(RequestError):
    """The input does not fit into the context (HTTP 400 with the error code ``context_length_exceeded``)."""

    code = "context_length_exceeded"


def context_length_error(n_tokens: int, max_ctx: int) -> ContextLengthError:
    """The error for an input of ``n_tokens`` tokens (images included) that leaves no room for an answer."""
    return ContextLengthError(
        "the input is too long: %d tokens exceeds the model's maximum context length of %d tokens "
        "(input, thinking and answer together)" % (n_tokens, max_ctx)
    )


@dataclass
class ChatParams:
    messages: List[dict]
    max_tokens: int = 32768
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    min_p: float = 0.0
    seed: Optional[int] = None
    stop: List[str] = field(default_factory=list)
    ignore_eos: bool = False
    loop_guard: bool = True
    thinking_budget: int = 0                   # > 0: cut the thinking after this many tokens and go on to the answer (0 = no limit)
    template_kwargs: Dict[str, object] = field(default_factory=dict)
    tools: Optional[List[dict]] = None         # OpenAI-style tool definitions; None = a plain chat request
    tool_choice: Optional[str] = None          # "required": a call must be made (tool_choice "required" or a named function)
    response_format: Optional[dict] = None     # OpenAI response_format: {"type": "json_object"} or {"type": "json_schema", ...}
    parallel_tool_calls: bool = True           # False: stop after emitting the first valid tool call


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    finish: str = "stop"
    passes: int = 0
    prefill_ms: float = 0.0                    # every reading of a prompt (the first one, and those of a second or third stage)
    gen_ms: float = 0.0
    prompt_ms: float = 0.0                     # the first reading only: the request's prompt, up to its first generated token
    draft_n: int = 0                           # tokens proposed by the look-ahead, all stages
    draft_n_accepted: int = 0
    snap_mode: int = 0
    loop_guard: Optional[dict] = None
    tool_calls: int = 0
    queue_ms: Optional[float] = None           # served in parallel (serve --parallel): time the request waited for a stream slot
    parallel_avg: Optional[float] = None       # served in parallel: streams that shared its passes, on average
    ms_passes: int = 0                         # served in parallel: passes of the request in the multi-stream pass
    spec: Optional[dict] = None                # speculative drafter telemetry: draft_mode, draft_passes, tokens_per_pass
    stop_sequence: Optional[str] = None
    vision: Optional[dict] = None              # multimodal request: {"images": N, "image_tokens": M}


class StopFilter:
    """Holds back text that might be the start of a stop string; cuts at the first complete one."""

    def __init__(self, stops: Sequence[str]):
        self.stops = [s for s in stops if s]
        self.buf = ""
        self.hit = False
        self.hit_sequence: Optional[str] = None

    def push(self, text: str) -> str:
        if not self.stops or self.hit:
            return "" if self.hit else text
        self.buf += text
        cuts = [(self.buf.find(s), idx, s) for idx, s in enumerate(self.stops) if s in self.buf]
        if cuts:
            pos, _, hit_seq = min(cuts)
            out = self.buf[:pos]
            self.buf, self.hit, self.hit_sequence = "", True, hit_seq
            return out
        keep = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(s[:k]):
                    keep = max(keep, k)
                    break
        cut = len(self.buf) - keep
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


__all__ = [
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_P",
    "DEFAULT_TOP_K",
    "RequestError",
    "ContextLengthError",
    "context_length_error",
    "ChatParams",
    "Usage",
    "StopFilter",
]
