# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Speculative drafting policy protocol and concrete policies (Null, NativeBatch, AdaptiveCost)."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence, Tuple, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from .adapter import DraftBurst, EngineAdapter
    from .types import ChatParams

_T = TypeVar("_T")

# Draft policy modes and legacy exported constants kept for CLI/API/import backward compatibility.
# Runtime latency-based auto-disable / unwarmed probing is intentionally removed: startup VRAM
# planning (qwen4_gpu_plan.py) decides drafter eligibility before engine creation, and at runtime
# both "auto" and "on" keep speculative drafting enabled whenever loaded.
DRAFT_POLICIES: Tuple[str, ...] = ("auto", "on", "off")
AUTO_DRAFT_MIN_BASELINE_MS: float = 1.0          # legacy export (runtime latency auto-off removed)
AUTO_DRAFT_MIN_MEASURED_PASSES: int = 4          # legacy export (runtime latency auto-off removed)
AUTO_DRAFT_SLOWDOWN_RATIO: float = 1.15          # legacy export (runtime latency auto-off removed)
AUTO_DRAFT_UNWARMED_PROBE_MS: float = 25.0       # legacy export (runtime latency auto-off removed)
AUTO_DRAFT_UNWARMED_PROBE_STEPS: int = 3         # legacy export (runtime latency auto-off removed)


@dataclass(frozen=True)
class DraftDecision:
    """Decision returned by :meth:`DraftPolicy.decide` for the next decoding step."""

    use_draft: bool
    max_draft: int = 0
    is_probe: bool = False
    reason: str = ""


@runtime_checkable
class DraftPolicy(Protocol):
    """Speculative drafting decision, depth, and telemetry contract."""

    mode: Literal["auto", "on", "off"]

    def record_warmup_step_ms(self, median_ms: float) -> None: ...
    def begin_turn(self, adapter: "EngineAdapter", params: "ChatParams") -> None: ...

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
    ) -> DraftDecision: ...

    def on_plain_step(self, elapsed_ms: float, *, pos: int) -> None: ...
    def on_draft_burst(self, burst: "DraftBurst", *, pos: int, was_graph_warm: bool, is_probe: bool) -> None: ...
    def on_reset(self) -> None: ...
    def on_truncate(self, pos: int) -> None: ...
    def telemetry(self, total_tokens: int, total_passes: int) -> Optional[Dict[str, Any]]: ...


class NullDraftPolicy:
    """Always-off policy for engines or sessions without speculative drafting."""

    def __init__(self) -> None:
        self.mode: Literal["auto", "on", "off"] = "off"

    def record_warmup_step_ms(self, median_ms: float) -> None:
        return None

    def begin_turn(self, adapter: "EngineAdapter", params: "ChatParams") -> None:
        return None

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
        return DraftDecision(use_draft=False, max_draft=0, is_probe=False, reason="disabled")

    def on_plain_step(self, elapsed_ms: float, *, pos: int) -> None:
        return None

    def on_draft_burst(self, burst: "DraftBurst", *, pos: int, was_graph_warm: bool, is_probe: bool) -> None:
        return None

    def on_reset(self) -> None:
        return None

    def on_truncate(self, pos: int) -> None:
        return None

    def telemetry(self, total_tokens: int, total_passes: int) -> Optional[Dict[str, Any]]:
        return None


class NativeBatchDraftPolicy:
    """Policy for engines whose native batch generator manages drafting internally.

    Tracks per-turn ``draft_n`` and ``draft_n_accepted`` totals while leaving
    step-level ``decide()`` disabled (batch-poll engines run drafting in C++).
    """

    def __init__(self, mode: Literal["auto", "on", "off"] = "auto") -> None:
        norm = str(mode or "auto").strip().lower()
        if norm not in DRAFT_POLICIES:
            raise ValueError(f"unsupported draft mode={mode!r}; expected one of {DRAFT_POLICIES}")
        self.mode: Literal["auto", "on", "off"] = norm  # type: ignore[assignment]
        self.draft_n: int = 0
        self.draft_n_accepted: int = 0
        self.draft_passes: int = 0

    def record_warmup_step_ms(self, median_ms: float) -> None:
        return None

    def begin_turn(self, adapter: "EngineAdapter", params: "ChatParams") -> None:
        self.draft_n = 0
        self.draft_n_accepted = 0
        self.draft_passes = 0

    def record_batch_stats(self, draft_n: int, draft_n_accepted: int) -> None:
        """Accumulate proposed and accepted draft counts reported by ``BatchGenResult``."""
        self.draft_n += int(draft_n)
        self.draft_n_accepted += int(draft_n_accepted)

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
        return DraftDecision(use_draft=False, max_draft=0, is_probe=False, reason="native_batch")

    def on_plain_step(self, elapsed_ms: float, *, pos: int) -> None:
        return None

    def on_draft_burst(self, burst: "DraftBurst", *, pos: int, was_graph_warm: bool, is_probe: bool) -> None:
        self.draft_passes += 1
        self.draft_n += int(burst.draft_proposed)
        self.draft_n_accepted += int(burst.draft_accepted)

    def on_reset(self) -> None:
        return None

    def on_truncate(self, pos: int) -> None:
        return None

    def telemetry(self, total_tokens: int, total_passes: int) -> Optional[Dict[str, Any]]:
        return None


class AdaptiveCostDraftPolicy:
    """Session-wide speculative drafting policy for token-step engines (e.g. Qwen4 DFlash2).

    Both ``mode="auto"`` and ``mode="on"`` keep speculative drafting enabled whenever
    the engine loaded a drafter (``supports_draft=True``) and never disable drafting
    mid-session based on runtime latency spikes, CUDA graph re-captures, long context,
    ``temperature > 0``, ``PLE_MMAP``, or unwarmed probing.  Startup VRAM safety
    planning in ``qwen4_gpu_plan.py`` determines drafter eligibility before engine
    creation.

    All exact per-step correctness guards are enforced in :meth:`decide`
    (``mode == "off"``, forced tokens, active constraints, unsupported drafter,
    stochastic sampling without native speculative sampling support, near output or
    context limit, ``thinking_budget`` proximity, and zero draft depth).
    """

    def __init__(
        self,
        mode: Literal["auto", "on", "off"] = "auto",
        *,
        draft_mode_name: str = "DFlash2",
        draft_block_size: int = 0,
        supports_spec_sampling: bool = False,
        say: Optional[Callable[[str], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
        min_baseline_ms: float = AUTO_DRAFT_MIN_BASELINE_MS,
        min_measured_passes: int = AUTO_DRAFT_MIN_MEASURED_PASSES,
        slowdown_ratio: float = AUTO_DRAFT_SLOWDOWN_RATIO,
        unwarmed_probe_ms: float = AUTO_DRAFT_UNWARMED_PROBE_MS,
    ) -> None:
        norm = str(mode or "auto").strip().lower()
        if norm not in DRAFT_POLICIES:
            raise ValueError(f"unsupported draft_policy={mode!r}; expected one of {DRAFT_POLICIES}")
        self.mode: Literal["auto", "on", "off"] = norm  # type: ignore[assignment]
        self.clock: Callable[[], float] = clock
        self._say: Optional[Callable[[str], None]] = say
        self._draft_mode_name: str = str(draft_mode_name or "DFlash2")
        self._draft_block_size: int = max(0, int(draft_block_size))
        self._supports_spec_sampling: bool = bool(supports_spec_sampling)
        self._min_baseline_ms: float = float(min_baseline_ms)
        # Legacy constructor arguments retained for API compatibility (runtime latency auto-off removed).
        self._min_measured_passes: int = max(1, int(min_measured_passes))
        self._slowdown_ratio: float = float(slowdown_ratio)
        self._unwarmed_probe_ms: float = float(unwarmed_probe_ms)

        # Session-wide state (persists across turns and engine resets).
        self._baseline_step_ms: Optional[float] = None
        self._spec_graph_warmed: bool = False

        # Per-turn state (reset by begin_turn).
        self._adapter: Any = None
        self._can_spec: bool = self._draft_block_size > 0
        self._draft_passes: int = 0
        self._draft_proposed: int = 0
        self._draft_accepted: int = 0

    @property
    def baseline_step_ms(self) -> Optional[float]:
        return self._baseline_step_ms

    @baseline_step_ms.setter
    def baseline_step_ms(self, value: Optional[float]) -> None:
        self._baseline_step_ms = None if value is None else float(value)

    @property
    def auto_spec_disabled(self) -> bool:
        """Always ``False``: runtime latency-based auto-disable has been removed."""
        return False

    @auto_spec_disabled.setter
    def auto_spec_disabled(self, value: bool) -> None:
        # Retained as a no-op for backward compatibility; runtime auto-disable is permanently removed.
        return None

    @property
    def spec_graph_warmed(self) -> bool:
        if self._spec_graph_warmed:
            return True
        if self._adapter is not None:
            raw = getattr(self._adapter, "raw_engine", self._adapter)
            if bool(getattr(raw, "_spec_graph_warmed", False)):
                return True
        return False

    @property
    def is_probing(self) -> bool:
        """Always ``False``: runtime unwarmed T=1 probing has been removed."""
        return False

    @property
    def draft_passes(self) -> int:
        return self._draft_passes

    @property
    def draft_proposed(self) -> int:
        return self._draft_proposed

    @property
    def draft_accepted(self) -> int:
        return self._draft_accepted

    @property
    def say(self) -> Optional[Callable[[str], None]]:
        return self._say

    @say.setter
    def say(self, callback: Optional[Callable[[str], None]]) -> None:
        self._say = callback

    def measure_ms(self, fn: Callable[[], _T]) -> Tuple[_T, float]:
        """Execute ``fn()`` timed with the policy's injectable ``clock`` and return ``(result, elapsed_ms)``."""
        t0 = self.clock()
        out = fn()
        dt_ms = (self.clock() - t0) * 1000.0
        return out, dt_ms

    def record_warmup_step_ms(self, median_ms: float) -> None:
        """Record median post-capture single-token step latency from warmup."""
        med = float(median_ms)
        self._baseline_step_ms = med if med >= self._min_baseline_ms else None

    def record_warmup_samples(self, step_samples_ms: Sequence[float]) -> Optional[float]:
        """Compute median from warmup samples (excluding index 0 graph capture) and record baseline."""
        samples = [float(x) for x in step_samples_ms[1:]] if len(step_samples_ms) > 1 else []
        if not samples:
            self._baseline_step_ms = None
            return None
        med = sorted(samples)[len(samples) // 2]
        self.record_warmup_step_ms(med)
        return self._baseline_step_ms

    def warmup_from_steps(self, step_fn: Callable[[], Any], *, steps: int = 4) -> Optional[float]:
        """Run ``steps`` single-token steps timed via ``self.clock`` and record post-capture median latency."""
        samples: List[float] = []
        for _ in range(max(1, int(steps))):
            _, dt_ms = self.measure_ms(step_fn)
            samples.append(dt_ms)
        return self.record_warmup_samples(samples)

    def begin_turn(self, adapter: "EngineAdapter", params: "ChatParams") -> None:
        self._adapter = adapter
        caps = getattr(adapter, "caps", None)
        if caps is not None:
            supports_draft = bool(caps.supports_draft)
            self._supports_spec_sampling = bool(caps.supports_spec_sampling)
            if int(caps.draft_block_size) > 0:
                self._draft_block_size = int(caps.draft_block_size)
        else:
            supports_draft = bool(getattr(adapter, "supports_draft", False))
            self._supports_spec_sampling = bool(getattr(adapter, "supports_spec_sampling", False))
            bs = int(getattr(adapter, "draft_block_size", 0) or 0)
            if bs > 0:
                self._draft_block_size = bs

        snap_fn = getattr(adapter, "draft_stats_snapshot", None)
        if callable(snap_fn):
            try:
                snap = snap_fn()
                if isinstance(snap, dict) and isinstance(snap.get("draft_mode"), str) and snap["draft_mode"]:
                    self._draft_mode_name = snap["draft_mode"]
            except Exception:
                pass

        raw = getattr(adapter, "raw_engine", adapter)
        if bool(getattr(raw, "_spec_graph_warmed", False)):
            self._spec_graph_warmed = True

        temp = float(getattr(params, "temperature", 0.0))
        self._can_spec = bool(supports_draft and (temp <= 0.0 or self._supports_spec_sampling))
        self._draft_passes = 0
        self._draft_proposed = 0
        self._draft_accepted = 0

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
        if self.mode == "off":
            return DraftDecision(False, 0, False, "mode_off")
        if has_forced:
            return DraftDecision(False, 0, False, "forced")
        if has_constraint:
            return DraftDecision(False, 0, False, "constrained")
        if not self._can_spec:
            return DraftDecision(False, 0, False, "unsupported")
        if temperature > 0.0 and not self._supports_spec_sampling:
            return DraftDecision(False, 0, False, "stochastic_unsupported")
        if rem_tokens < 2 or ctx_rem < 2:
            return DraftDecision(False, 0, False, "near_limit")
        bs = self._draft_block_size
        if bs <= 0:
            return DraftDecision(False, 0, False, "no_block_size")
        if thinking_budget > 0 and in_reasoning and (reasoning_tokens + bs + 1) > thinking_budget:
            return DraftDecision(False, 0, False, "thinking_budget_near")
        max_d = min(bs, rem_tokens - 1, ctx_rem - 1)
        if max_d < 1:
            return DraftDecision(False, 0, False, "max_draft_zero")
        return DraftDecision(True, max_d, False, "ok")

    def on_plain_step(self, elapsed_ms: float, *, pos: int) -> None:
        return None

    def on_draft_burst(self, burst: "DraftBurst", *, pos: int, was_graph_warm: bool, is_probe: bool) -> None:
        if not was_graph_warm:
            self._spec_graph_warmed = True
            if self._adapter is not None:
                raw = getattr(self._adapter, "raw_engine", self._adapter)
                try:
                    setattr(raw, "_spec_graph_warmed", True)
                except Exception:
                    pass

        self._draft_passes += 1
        self._draft_proposed += int(burst.draft_proposed)
        self._draft_accepted += int(burst.draft_accepted)

    def on_reset(self) -> None:
        return None

    def on_truncate(self, pos: int) -> None:
        return None

    def telemetry(self, total_tokens: int, total_passes: int) -> Optional[Dict[str, Any]]:
        if self._draft_passes > 0:
            return {
                "draft_mode": self._draft_mode_name,
                "draft_passes": self._draft_passes,
                "tokens_per_pass": round(int(total_tokens) / max(1, int(total_passes)), 3),
            }
        return None


__all__ = [
    "DRAFT_POLICIES",
    "AUTO_DRAFT_MIN_BASELINE_MS",
    "AUTO_DRAFT_MIN_MEASURED_PASSES",
    "AUTO_DRAFT_SLOWDOWN_RATIO",
    "AUTO_DRAFT_UNWARMED_PROBE_MS",
    "AUTO_DRAFT_UNWARMED_PROBE_STEPS",
    "DraftDecision",
    "DraftPolicy",
    "NullDraftPolicy",
    "NativeBatchDraftPolicy",
    "AdaptiveCostDraftPolicy",
]
