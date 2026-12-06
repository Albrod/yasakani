# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Speculative drafting policy protocol and concrete policies (Null, NativeBatch, AdaptiveCost)."""
from __future__ import annotations

from dataclasses import dataclass
import sys
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence, Tuple, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from .adapter import DraftBurst, EngineAdapter
    from .types import ChatParams

_T = TypeVar("_T")

# Online --draft auto cost-model thresholds (protecting against VRAM spill / slow drafter passes).
DRAFT_POLICIES: Tuple[str, ...] = ("auto", "on", "off")
AUTO_DRAFT_MIN_BASELINE_MS: float = 1.0          # ignore sub-millisecond CPU mock engines
AUTO_DRAFT_MIN_MEASURED_PASSES: int = 4          # post-graph-capture speculative passes before evaluating
AUTO_DRAFT_SLOWDOWN_RATIO: float = 1.15          # disable when eff_ms_per_tok > baseline_step_ms * 1.15
AUTO_DRAFT_UNWARMED_PROBE_MS: float = 25.0       # when --no-warmup sees >=25 ms/tok over 4 passes, probe 3 T=1 steps
AUTO_DRAFT_UNWARMED_PROBE_STEPS: int = 3         # 1 graph-capture step + 2 measured T=1 steps


@dataclass(frozen=True)
class DraftDecision:
    """Decision returned by :meth:`DraftPolicy.decide` for the next decoding step."""

    use_draft: bool
    max_draft: int = 0
    is_probe: bool = False
    reason: str = ""


@runtime_checkable
class DraftPolicy(Protocol):
    """Speculative drafting decision, depth, and online cost-model contract."""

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
    """Session-wide online cost-model policy for token-step speculative drafting.

    Implements the Issue #48 online cost model:
      * Excludes the first speculative pass from measurement (CUDA graph capture).
      * After ``min_measured_passes`` (default 4) warm passes, compares effective
        ``ms/tok`` against ``baseline_step_ms * slowdown_ratio`` (default ``1.15x``).
      * When warm-up was skipped (``baseline_step_ms is None``) and effective
        latency reaches ``unwarmed_probe_ms`` (default ``25.0 ms/tok``) over 4
        warm passes, runs a 3-step single-token probe (discarding step 1 for T=1
        graph capture, taking ``min`` of steps 2 and 3) to establish the baseline
        and either disable drafting for the session or resume drafting.
      * Emits a diagnostic note at most once per session.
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
        self._min_measured_passes: int = max(1, int(min_measured_passes))
        self._slowdown_ratio: float = float(slowdown_ratio)
        self._unwarmed_probe_ms: float = float(unwarmed_probe_ms)

        # Session-wide state (persists across turns and engine resets).
        self._baseline_step_ms: Optional[float] = None
        self._spec_graph_warmed: bool = False
        self._spec_measured_passes: int = 0
        self._spec_measured_tokens: int = 0
        self._spec_measured_ms: float = 0.0
        self._auto_spec_disabled: bool = False
        self._auto_spec_fallback_noted: bool = False
        self._auto_spec_eff_ms_per_tok: Optional[float] = None

        # Per-turn state (reset by begin_turn).
        self._adapter: Any = None
        self._can_spec: bool = self._draft_block_size > 0
        self._draft_passes: int = 0
        self._draft_proposed: int = 0
        self._draft_accepted: int = 0
        self._req_spec_passes: int = 0
        self._req_spec_tokens: int = 0
        self._req_spec_ms: float = 0.0
        self._unwarmed_probe_rem: int = 0
        self._unwarmed_probe_samples: List[float] = []

    @property
    def baseline_step_ms(self) -> Optional[float]:
        return self._baseline_step_ms

    @baseline_step_ms.setter
    def baseline_step_ms(self, value: Optional[float]) -> None:
        self._baseline_step_ms = None if value is None else float(value)

    @property
    def auto_spec_disabled(self) -> bool:
        return self._auto_spec_disabled

    @auto_spec_disabled.setter
    def auto_spec_disabled(self, value: bool) -> None:
        self._auto_spec_disabled = bool(value)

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
        return self._unwarmed_probe_rem > 0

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

    def _trigger_fallback(self, eff_ms_per_tok: float, baseline_ms: float) -> None:
        """Disable auto speculative drafting for the remainder of the session and emit a one-time note."""
        self._auto_spec_disabled = True
        self._auto_spec_eff_ms_per_tok = float(eff_ms_per_tok)
        if not self._auto_spec_fallback_noted:
            self._auto_spec_fallback_noted = True
            msg = (
                f"note: auto-disabled {self._draft_mode_name} drafter for this session "
                f"({eff_ms_per_tok:.1f} ms/tok > {baseline_ms:.1f} ms/tok single-step; "
                f"likely GPU VRAM spill — pass --draft on to force)."
            )
            if self._say is not None:
                self._say(msg)
            else:
                print(msg, file=sys.stderr, flush=True)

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
        self._req_spec_passes = 0
        self._req_spec_tokens = 0
        self._req_spec_ms = 0.0
        self._unwarmed_probe_rem = 0
        self._unwarmed_probe_samples.clear()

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
        if self.mode == "auto" and self._auto_spec_disabled:
            return DraftDecision(False, 0, False, "auto_disabled")
        if self._unwarmed_probe_rem > 0:
            return DraftDecision(False, 0, True, "unwarmed_probe")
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
        if self._unwarmed_probe_rem <= 0:
            return
        # Step 1 of the 3-step probe (rem == 3) is discarded for T=1 CUDA graph capture;
        # steps 2 and 3 (rem == 2, 1) are recorded and their min becomes the baseline.
        if self._unwarmed_probe_rem <= 2:
            self._unwarmed_probe_samples.append(float(elapsed_ms))
        self._unwarmed_probe_rem -= 1
        if self._unwarmed_probe_rem == 0 and self._unwarmed_probe_samples:
            probe_ms = min(self._unwarmed_probe_samples)
            if probe_ms >= self._min_baseline_ms:
                self._baseline_step_ms = probe_ms
                eff_ms_per_tok = self._req_spec_ms / max(1, self._req_spec_tokens)
                if eff_ms_per_tok > probe_ms * self._slowdown_ratio:
                    self._trigger_fallback(eff_ms_per_tok, probe_ms)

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

        # First pass is excluded from cost-model measurement (verify/commit CUDA graph capture).
        if not was_graph_warm or self.mode != "auto" or self._auto_spec_disabled:
            return
        n_pass_toks = len(burst.emitted)
        if n_pass_toks <= 0:
            return

        dt_sd_ms = float(burst.elapsed_ms)
        self._req_spec_passes += 1
        self._req_spec_tokens += n_pass_toks
        self._req_spec_ms += dt_sd_ms
        if self._spec_measured_passes >= 8:
            self._spec_measured_passes //= 2
            self._spec_measured_tokens = max(1, self._spec_measured_tokens // 2)
            self._spec_measured_ms *= 0.5
        self._spec_measured_passes += 1
        self._spec_measured_tokens += n_pass_toks
        self._spec_measured_ms += dt_sd_ms

        if self._baseline_step_ms is not None and self._baseline_step_ms >= self._min_baseline_ms:
            eff_ms_per_tok: Optional[float] = None
            if self._req_spec_passes >= self._min_measured_passes:
                eff_ms_per_tok = self._req_spec_ms / max(1, self._req_spec_tokens)
            elif self._spec_measured_passes >= self._min_measured_passes:
                eff_ms_per_tok = self._spec_measured_ms / max(1, self._spec_measured_tokens)
            if eff_ms_per_tok is not None and eff_ms_per_tok > self._baseline_step_ms * self._slowdown_ratio:
                self._trigger_fallback(eff_ms_per_tok, self._baseline_step_ms)
        elif self._req_spec_passes >= self._min_measured_passes and self._unwarmed_probe_rem == 0:
            eff_unwarmed = self._req_spec_ms / max(1, self._req_spec_tokens)
            if eff_unwarmed >= self._unwarmed_probe_ms:
                self._unwarmed_probe_rem = AUTO_DRAFT_UNWARMED_PROBE_STEPS
                self._unwarmed_probe_samples.clear()

    def on_reset(self) -> None:
        # Session-wide baseline and auto-disable decision survive engine resets.
        return None

    def on_truncate(self, pos: int) -> None:
        return None

    def telemetry(self, total_tokens: int, total_passes: int) -> Optional[Dict[str, Any]]:
        if self._draft_passes > 0 or (self._auto_spec_disabled and self._can_spec and self.mode == "auto"):
            spec_info: Dict[str, Any] = {
                "draft_mode": self._draft_mode_name,
                "draft_passes": self._draft_passes,
                "tokens_per_pass": round(int(total_tokens) / max(1, int(total_passes)), 3),
            }
            if self._auto_spec_disabled and self.mode == "auto":
                spec_info["auto_fallback"] = True
                if self._auto_spec_eff_ms_per_tok is not None:
                    spec_info["eff_ms_per_tok"] = round(self._auto_spec_eff_ms_per_tok, 3)
                if self._baseline_step_ms is not None:
                    spec_info["baseline_ms_per_tok"] = round(self._baseline_step_ms, 3)
            return spec_info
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
