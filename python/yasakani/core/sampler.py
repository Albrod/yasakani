# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unified deterministic sampler supporting PCG64 seek, allow/ban/suppress masks, and NaN-safe fallbacks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, FrozenSet, Iterable, Literal, Optional, Sequence, Union

import numpy as np


@dataclass(frozen=True)
class SamplingConfig:
    """Seeded sampling parameters shared across all model families.

    ``temperature <= 0`` selects greedy decoding.  When ``top_k_cap`` is an
    integer (for example ``20`` on Qwen3.8 / Gemma 4), :meth:`normalized`
    clamps ``top_k`` into ``[1, top_k_cap]`` (and treats ``0`` as
    ``top_k_cap``).  When ``top_k_cap`` is ``None`` (Qwen4 / Inkling-2),
    ``top_k = 0`` keeps full-vocabulary sampling.
    """

    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    seed: int = 0
    mode: int = 3
    top_k_cap: Optional[int] = 20

    def normalized(self) -> "SamplingConfig":
        if self.top_k_cap is None:
            if self.temperature <= 0.0:
                return SamplingConfig(0.0, 1.0, 1, 0.0, 0, self.mode, None)
            return SamplingConfig(
                float(self.temperature),
                float(self.top_p),
                max(0, int(self.top_k or 0)),
                float(self.min_p or 0.0),
                int(self.seed),
                self.mode,
                None,
            )
        cap = int(self.top_k_cap)
        if self.temperature <= 0.0:
            return SamplingConfig(0.0, 0.95, cap, 0.0, 0, self.mode, self.top_k_cap)
        k = int(self.top_k) if self.top_k else cap
        if k <= 0 or k > cap:
            k = cap
        return SamplingConfig(
            float(self.temperature),
            float(self.top_p),
            k,
            float(self.min_p or 0.0),
            int(self.seed),
            self.mode,
            self.top_k_cap,
        )

    def normalized_full(self) -> "SamplingConfig":
        """Normalize without capping ``top_k`` (full-vocabulary mode)."""
        return SamplingConfig(
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.seed,
            self.mode,
            None,
        ).normalized()


class AllowSet(frozenset):
    """Whitelist of token IDs that are the only ones allowed to be picked.

    Semantically identical to ``inkling2.Allow``: when passed as ``banned_ids``
    to :meth:`UnifiedSampler.sample`, only IDs contained in the ``AllowSet``
    remain eligible and all other token IDs are masked out.
    """


def _to_valid_indices(ids: Optional[Union[Sequence[int], Iterable[int], np.ndarray]], vocab: int) -> np.ndarray:
    """Convert a sequence, set, iterable, or ndarray of token IDs into valid 1-D intp indices in ``[0, vocab)``."""
    if ids is None:
        return np.empty(0, dtype=np.intp)
    if isinstance(ids, np.ndarray):
        arr = ids.astype(np.intp, copy=False).ravel()
    elif isinstance(ids, (list, tuple)):
        if not ids:
            return np.empty(0, dtype=np.intp)
        arr = np.asarray(ids, dtype=np.intp).ravel()
    else:
        items = list(ids)
        if not items:
            return np.empty(0, dtype=np.intp)
        arr = np.asarray(items, dtype=np.intp).ravel()
    if arr.size == 0:
        return arr
    return arr[(arr >= 0) & (arr < vocab)]


class UnifiedSampler:
    """Deterministic sampler unified across all model families, constraints, and speculative rollback.

    Uses ``numpy.random.PCG64`` directly so :meth:`seek` can jump to draw index
    ``k`` in O(1) time via ``bit_generator.advance(k)``.  Every stochastic draw
    consumes exactly one 64-bit output of the generator in both ``exact_f64``
    and ``block_sum`` draw modes.
    """

    BLOCK: int = 1024

    def __init__(
        self,
        cfg: Optional[SamplingConfig] = None,
        *,
        draw_mode: Literal["exact_f64", "block_sum"] = "exact_f64",
    ) -> None:
        if draw_mode not in ("exact_f64", "block_sum"):
            raise ValueError(f"unsupported draw_mode={draw_mode!r}; expected 'exact_f64' or 'block_sum'")
        self.cfg: SamplingConfig = SamplingConfig() if cfg is None else cfg
        self.draw_mode: Literal["exact_f64", "block_sum"] = draw_mode
        self.temperature: float = float(self.cfg.temperature)
        self.top_p: float = float(self.cfg.top_p)
        self.top_k: int = max(0, int(self.cfg.top_k or 0))
        self.min_p: float = float(self.cfg.min_p or 0.0)
        self.seed: int = int(self.cfg.seed) & 0xFFFFFFFFFFFFFFFF
        self.rng: np.random.Generator = np.random.Generator(np.random.PCG64(self.seed))
        self._state0 = self.rng.bit_generator.state
        self._k: int = 0

    @property
    def draw_index(self) -> int:
        """Current PCG64 draw position."""
        return self._k

    def seek(self, k: int) -> None:
        """Position the PCG64 stream at draw number ``k`` (one 64-bit output per token).

        Guarantees identical random numbers at output index ``k`` regardless of
        whether earlier speculative rows were proposed and later discarded.
        """
        k = int(k)
        if k < 0:
            raise ValueError(f"seek position must be >= 0, got {k}")
        if k != self._k:
            bg = self.rng.bit_generator
            bg.state = self._state0
            if k:
                bg.advance(k)
            self._k = k

    def make_row_picker(self, start_k: int) -> Callable[[np.ndarray], int]:
        """Return a row-wise picker callback for speculative passes starting at output index ``start_k``."""
        pos = [int(start_k)]

        def pick(logits: np.ndarray) -> int:
            k = pos[0]
            pos[0] = k + 1
            return self.sample(logits, seek_pos=k)

        return pick

    def pick_from_greedy_or_logits(
        self,
        greedy_tok: int,
        get_logits_fn: Callable[[], np.ndarray],
        *,
        suppressed_set: FrozenSet[int] = frozenset(),
        suppressed_arr: Optional[np.ndarray] = None,
        seek_pos: Optional[int] = None,
    ) -> int:
        """Fast path for greedy decoding without copying logits unless needed.

        When ``temperature <= 0`` and ``greedy_tok`` is not suppressed, returns
        ``int(greedy_tok)`` immediately without invoking ``get_logits_fn``.
        """
        if seek_pos is not None:
            self.seek(seek_pos)
        tok = int(greedy_tok)
        has_arr = suppressed_arr is not None and suppressed_arr.size > 0
        if self.temperature <= 0.0:
            if suppressed_set:
                if tok not in suppressed_set:
                    return tok
            elif not has_arr:
                return tok
            else:
                if not bool(np.any(suppressed_arr == tok)):
                    return tok
            logits = get_logits_fn()
            sup = suppressed_arr if has_arr else (suppressed_set if suppressed_set else None)
            return self.sample(logits, suppressed_ids=sup)

        logits = get_logits_fn()
        sup = suppressed_arr if has_arr else (suppressed_set if suppressed_set else None)
        return self.sample(logits, suppressed_ids=sup)

    def _draw_exact(self, probs: np.ndarray) -> int:
        """Draw one index from non-negative weights using a single PCG64 ``random()`` output."""
        cdf = np.cumsum(probs, dtype=np.float64)
        total = float(cdf[-1])
        r = self.rng.random() * total
        self._k += 1
        j = min(int(np.searchsorted(cdf, r, side="right")), probs.size - 1)
        while j > 0 and probs[j] == 0.0:
            j -= 1
        return j

    def _draw_block(self, p: np.ndarray) -> int:
        """Two-level block-sum draw matching ``inkling2.Sampler._draw`` (one PCG64 output)."""
        n, bsize = p.size, self.BLOCK
        nb = -(-n // bsize)
        if nb * bsize != n:
            p = np.concatenate([p, np.zeros(nb * bsize - n, dtype=p.dtype)])
        cb = np.cumsum(p.reshape(nb, bsize).sum(axis=1, dtype=np.float64))
        r = self.rng.random() * float(cb[-1])
        self._k += 1
        b = min(int(np.searchsorted(cb, r, side="right")), nb - 1)
        while b > 0 and cb[b] == cb[b - 1]:
            b -= 1
        r -= float(cb[b - 1]) if b else 0.0
        blk = p[b * bsize:(b + 1) * bsize]
        c = np.cumsum(blk, dtype=np.float64)
        j = min(int(np.searchsorted(c, r, side="right")), bsize - 1)
        while j > 0 and blk[j] == 0.0:
            j -= 1
        return b * bsize + j

    def _sample_block_sum(self, scores: np.ndarray, cand: Optional[np.ndarray]) -> int:
        x = np.asarray(scores, dtype=np.float32)
        idx = None
        if 0 < self.top_k < x.size:
            idx = np.argpartition(x, -self.top_k)[-self.top_k:]
            x = x[idx]
        p = np.exp((x - x.max()) * np.float32(1.0 / self.temperature))
        if self.min_p > 0.0:
            p[p < self.min_p] = 0.0
            if not np.any(p > 0.0):
                p = np.exp((x - x.max()) * np.float32(1.0 / self.temperature))
        if 0.0 < self.top_p < 1.0 and p.size > 1:
            total = float(p.sum(dtype=np.float64))
            want = self.top_p * total
            thr = 1e-4
            while True:
                sub = np.flatnonzero(p >= thr) if thr > 0 else np.arange(p.size)
                if thr <= 0 or float(p[sub].sum(dtype=np.float64)) >= want:
                    break
                thr = thr * 1e-4 if thr > 1e-30 else 0.0
            sub = sub[np.argsort(-p[sub], kind="stable")]
            cum = np.cumsum(p[sub], dtype=np.float64)
            keep = max(1, min(int(np.searchsorted(cum - p[sub], want, side="left")), sub.size))
            sub = sub[:keep]
            j = int(sub[self._draw_block(p[sub])])
        else:
            j = self._draw_block(p)
        local = int(idx[j]) if idx is not None else j
        return int(cand[local]) if cand is not None else local

    def _sample_exact_f64(self, scores: np.ndarray, cand: Optional[np.ndarray]) -> int:
        scaled = np.asarray(scores, dtype=np.float64) / self.temperature
        k = self.top_k
        if 0 < k < scaled.size:
            idx = np.argpartition(scaled, -k)[-k:]
            scaled = scaled[idx]
            cand = cand[idx] if cand is not None else idx.astype(np.int32)
        elif cand is None:
            cand = np.arange(scaled.size, dtype=np.int32)

        scaled = scaled - float(np.max(scaled))
        probs = np.exp(scaled)
        psum = float(probs.sum())
        if not np.isfinite(psum) or psum <= 0.0:
            return int(cand[int(np.argmax(scaled))])
        probs = probs / psum

        mp = self.min_p
        if mp > 0.0:
            keep = probs >= (mp * float(np.max(probs)))
            if np.any(keep):
                cand = cand[keep]
                probs = probs[keep]
                probs = probs / float(probs.sum())

        tp = self.top_p
        if 0.0 < tp < 1.0 and cand.size > 1:
            order = np.argsort(-probs, kind="mergesort")
            cand = cand[order]
            probs = probs[order]
            csum = np.cumsum(probs)
            cutoff = max(1, min(int(np.searchsorted(csum, tp, side="left")) + 1, cand.size))
            cand = cand[:cutoff]
            probs = probs[:cutoff]
            probs = probs / float(probs.sum())

        return int(cand[self._draw_exact(probs)])

    def sample(
        self,
        logits: np.ndarray,
        *,
        allowed_ids: Optional[Sequence[int] | np.ndarray] = None,
        banned_ids: Optional[Sequence[int] | AllowSet] = None,
        suppressed_ids: Optional[Sequence[int] | np.ndarray] = None,
        seek_pos: Optional[int] = None,
    ) -> int:
        """Sample a single token ID from ``logits`` under optional allow/ban/suppress constraints.

        Raises ``ValueError("constraint conflict: ...")`` when no eligible token
        remains after intersecting ``allowed_ids`` (or an ``AllowSet``) with
        ``suppressed_ids`` / ``banned_ids``.  Safely avoids suppressed and
        banned tokens even when all logits are ``NaN`` or ``-inf``.
        """
        if seek_pos is not None:
            self.seek(seek_pos)

        logits_arr = np.asarray(logits)
        if logits_arr.ndim != 1 or logits_arr.shape[0] <= 0:
            raise ValueError(f"logits must be a non-empty 1-D array, got shape {logits_arr.shape}")
        vocab = int(logits_arr.shape[0])

        sup = _to_valid_indices(suppressed_ids, vocab)

        # Resolve AllowSet passed via banned_ids (inkling2.Allow convention) vs regular ban list.
        allow_from_banned: Optional[np.ndarray] = None
        ban = np.empty(0, dtype=np.intp)
        if isinstance(banned_ids, AllowSet):
            allow_from_banned = _to_valid_indices(banned_ids, vocab)
            if allow_from_banned.size == 0:
                raise ValueError("constraint conflict: AllowSet contains no valid token IDs")
        elif banned_ids is not None:
            ban = _to_valid_indices(banned_ids, vocab)

        if sup.size > 0 and ban.size > 0:
            excluded = np.concatenate([sup, ban])
        elif sup.size > 0:
            excluded = sup
        else:
            excluded = ban

        # Determine effective candidate whitelist, if any.
        cand: Optional[np.ndarray] = None
        if allowed_ids is not None:
            cand = _to_valid_indices(allowed_ids, vocab).astype(np.int32, copy=False)
            if cand.size == 0:
                raise ValueError("sample received no valid allowed token IDs")
            if allow_from_banned is not None:
                allow_mask = np.zeros(vocab, dtype=bool)
                allow_mask[allow_from_banned] = True
                cand = cand[allow_mask[cand]]
                if cand.size == 0:
                    raise ValueError("constraint conflict: allowed_ids and AllowSet have no overlap")
        elif allow_from_banned is not None:
            cand = allow_from_banned.astype(np.int32, copy=False)

        if cand is not None:
            if excluded.size > 0:
                excl_mask = np.zeros(vocab, dtype=bool)
                excl_mask[excluded] = True
                cand = cand[~excl_mask[cand]]
                if cand.size == 0:
                    raise ValueError("constraint conflict: all allowed token IDs are suppressed or banned")
            if cand.size == 1:
                return int(cand[0])
            work_dtype = np.float32 if self.draw_mode == "block_sum" else np.float64
            scores = np.asarray(logits_arr, dtype=work_dtype)[cand]
        else:
            # Fast path when no whitelist is active and no exclusions exist.
            if excluded.size == 0:
                if self.temperature <= 0.0:
                    best = int(np.argmax(logits_arr))
                    if np.isfinite(logits_arr[best]):
                        return best
                    finite_mask = np.isfinite(logits_arr)
                    if not np.any(finite_mask):
                        return 0
                    rem = np.flatnonzero(finite_mask)
                    return int(rem[int(np.argmax(logits_arr[rem]))])
                work_dtype = np.float32 if self.draw_mode == "block_sum" else np.float64
                scores = np.asarray(logits_arr, dtype=work_dtype)
            else:
                work_dtype = np.float32 if self.draw_mode == "block_sum" else np.float64
                lg = np.array(logits_arr, dtype=work_dtype, copy=True)
                lg[excluded] = -np.inf
                if self.temperature <= 0.0:
                    best = int(np.argmax(lg))
                    if np.isfinite(lg[best]):
                        return best
                    finite_mask = np.isfinite(lg)
                    if np.any(finite_mask):
                        rem = np.flatnonzero(finite_mask)
                        return int(rem[int(np.argmax(lg[rem]))])
                    unmasked = np.ones(vocab, dtype=bool)
                    unmasked[excluded] = False
                    rem = np.flatnonzero(unmasked)
                    if rem.size == 0:
                        raise ValueError("constraint conflict: all vocabulary token IDs are suppressed or banned")
                    return int(rem[0])

                # Stochastic path with exclusions: narrow to finite unmasked tokens, or all unmasked if none finite.
                finite_idx = np.flatnonzero(np.isfinite(lg)).astype(np.int32)
                if finite_idx.size == 0:
                    unmasked = np.ones(vocab, dtype=bool)
                    unmasked[excluded] = False
                    rem = np.flatnonzero(unmasked).astype(np.int32)
                    if rem.size == 0:
                        raise ValueError("constraint conflict: all vocabulary token IDs are suppressed or banned")
                    cand = rem
                    scores = np.zeros(cand.size, dtype=work_dtype)
                elif finite_idx.size == vocab:
                    cand = None
                    scores = lg
                else:
                    cand = finite_idx
                    scores = lg[cand]

        # Ensure finite scores for all candidate entries before greedy / stochastic selection.
        finite = np.isfinite(scores)
        if not np.any(finite):
            scores = np.zeros_like(scores)
        elif not np.all(finite):
            floor = float(np.min(scores[finite])) - 1e6
            scores = np.where(finite, scores, floor)

        if self.temperature <= 0.0:
            best = int(np.argmax(scores))
            return int(cand[best]) if cand is not None else best

        if self.draw_mode == "block_sum":
            return self._sample_block_sum(scores, cand)
        return self._sample_exact_f64(scores, cand)


__all__ = [
    "SamplingConfig",
    "AllowSet",
    "UnifiedSampler",
]
