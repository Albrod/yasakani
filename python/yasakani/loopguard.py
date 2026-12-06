# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Loop guard: stop a generation that has fallen into an endless repetition.

Models sometimes get stuck writing the same few ids forever (or thousands of digits in a row) while "thinking".  The guard watches the
ids as they are committed and reports a loop; the caller then cancels the generation and, inside the thinking, asks the model to answer
from what it has.  Requests without a loop are untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

PERIOD_MAX = 16            # longest repeating unit that is recognised (ids)
RUN_REASONING = 256        # an exact repetition this long inside the thinking is a loop
RUN_ANSWER = 1024          # ... inside the answer
DIGITS = 1000              # this many digit ids in a row inside the thinking is a loop
LONG_PERIOD_MAX = 512      # longer repeating units (a whole sentence or paragraph), looked for by a second, slower scan
LONG_EVERY = 64            # the long scan runs once this many new ids have arrived (and on </think>)
LONG_ROW_PERIOD_MAX = 80   # answer units up to this length may be single rows of a table or struct array initializer
RUN_LONG_ROW = 2048        # minimum repeated ids in the answer for medium-period row units (17..80)
LONG_ROW_COPIES = 72       # minimum repeated copies (after the first) in the answer for medium-period row units
RUN_LONG_BOILER = 4096     # minimum repeated ids in the answer for low-diversity boilerplate (zero matrices, empty tables)
MAX_LONG_BOILER = 8192     # cap on the boilerplate threshold so runaway repetitive data still stops well before max_tokens
LONG_BOILER_COPIES = 128   # minimum repeated copies (after the first) up to MAX_LONG_BOILER for low-diversity boilerplate

BRIDGE = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n")
NOTICE = "\n\n[loop guard: the same sequence kept repeating, so the thinking was cut here and the answer follows]\n"
BUDGET_NOTICE = "\n\n[thinking budget: the thinking reached its limit, so it was cut here and the answer follows]\n"


def loop_period(ids: np.ndarray, start: int, n: int, run: int) -> int:
    """If the last ``run + p`` ids of ``ids[start:n]`` repeat with a period ``p <= PERIOD_MAX``, the smallest such p, else 0."""
    if n - start < run + PERIOD_MAX:
        return 0
    t = ids[n - run - PERIOD_MAX:n]
    tail = t[PERIOD_MAX:]
    for p in range(1, PERIOD_MAX + 1):
        if np.array_equal(tail, t[PERIOD_MAX - p:len(t) - p]):
            return p
    return 0


@dataclass
class LoopHit:
    where: str            # "reasoning" | "answer"
    kind: str             # "repeat" | "digits" | "budget"
    at: int               # ids to keep: the smallest count at which the rule holds
    period: int = 0
    run: int = 0


class LoopWatch:
    """Feed it the growing id array (``check(ids)``); it returns a ``LoopHit`` once, then stays quiet.

    Every position is looked at, however the ids arrive: ``LoopHit.at`` is the smallest number of ids at which a rule holds (repeat,
    then digits, then budget).  The caller keeps exactly ``at`` ids, so the text of a request does not depend on how many ids the
    engine commits per pass or on when the caller looks."""

    def __init__(self, think_end_id: int, digit_ids: np.ndarray, in_reasoning: bool, base: int = 0, budget: int = 0, loops: bool = True):
        self.think_end = int(think_end_id)
        self.digits = np.asarray(digit_ids, np.int32)
        self.base = int(base)                           # ids before this index belong to an earlier stage and are not looked at
        self.budget = int(budget)                       # > 0: the thinking may take this many ids at most (0 = no limit)
        self.loops = bool(loops)                        # False: only the budget is watched
        self.think_at: Optional[int] = None if in_reasoning else -1
        self.checked = self.base
        self.dig_run = 0
        self.runs = [0] * (PERIOD_MAX + 1)              # per period p: ids in a row with ids[i] == ids[i - p], up to the last checked id
        self.long_checked = self.base                   # the long scan has looked at ids[:long_checked]
        self.long_runs = [0] * (LONG_PERIOD_MAX + 1)    # as runs, for PERIOD_MAX < p <= LONG_PERIOD_MAX
        self.hit: Optional[LoopHit] = None

    def check(self, ids: np.ndarray) -> Optional[LoopHit]:
        n = len(ids)
        if self.hit is not None or n <= self.checked:
            return None
        ids = np.asarray(ids)
        lo, self.checked = self.checked, n
        if self.think_at is None:
            found = np.flatnonzero(ids[lo:n] == self.think_end)
            k = lo + int(found[0]) if len(found) else n          # ids[lo:k] are thinking
            h_short = self._reasoning(ids, lo, k)
            if k < n or h_short is not None or k - self.long_checked >= LONG_EVERY:
                lim = k if h_short is None else h_short.at
                h_long = self._scan_long(ids, lim, self.base, RUN_REASONING, "reasoning")
                if h_long is not None and (h_short is None
                                           or (h_long.at, 0, h_long.period) < (h_short.at, 0 if h_short.kind == "repeat" else 1, h_short.period)):
                    self.hit = h_long
                    return self.hit
            if h_short is not None:
                self.hit = h_short
                return self.hit
            if k == n:
                return None
            self.think_at = k
            self.runs = [0] * (PERIOD_MAX + 1)
            self.long_runs = [0] * (LONG_PERIOD_MAX + 1)
            self.long_checked = max(k + 1, self.base)
            lo = k + 1
        if self.loops:
            s = max(self.think_at + 1, self.base)
            h_ans = None
            m, p = self._repeat(ids, max(lo, s), n, s, RUN_ANSWER)
            if m:
                h_ans = LoopHit(where="answer", kind="repeat", at=m, period=p)
            if h_ans is not None or n - self.long_checked >= LONG_EVERY:
                lim = n if h_ans is None else h_ans.at
                h_long = self._scan_long(ids, lim, s, RUN_ANSWER, "answer")
                if h_long is not None and (h_ans is None or (h_long.at, h_long.period) < (h_ans.at, h_ans.period)):
                    self.hit = h_long
                    return self.hit
            if h_ans is not None:
                self.hit = h_ans
                return self.hit
        return None

    def _scan_long(self, ids: np.ndarray, lim: int, start: int, run: int, where: str) -> Optional[LoopHit]:
        """The scan for repeating units longer than PERIOD_MAX ids, run once LONG_EVERY new ids have arrived (and flushed at
        ``</think>`` so chunk boundaries never drop a loop right before the end of thinking).

        Inside the thinking, a repetition counts once it runs for ``max(run, 2 * p)`` ids.  Inside the answer, single-row units
        (``p <= LONG_ROW_PERIOD_MAX``) and low-diversity boilerplate units (zero-initialised matrices, empty template tables, etc.)
        require enough copies that legitimate 50..64-row tables and struct arrays pass untouched while paragraph and runaway loops stop."""
        if not self.loops or lim <= self.long_checked:
            return None
        lo, self.long_checked = self.long_checked, lim
        m, p = self._repeat_long(ids, lo, lim, start, run, answer=(where == "answer"))
        return LoopHit(where=where, kind="repeat", at=m, period=p) if m else None

    @staticmethod
    def _long_run_needed(unit: np.ndarray, p: int, run: int, answer: bool) -> int:
        if not answer:
            return max(run, 2 * p)
        u = len(set(unit.tolist()))
        if u <= 12 or u * 3 < p:                         # low-diversity data (zero matrix, empty table, repeated fields)
            return max(RUN_LONG_BOILER, min(MAX_LONG_BOILER, LONG_BOILER_COPIES * p))
        if p <= LONG_ROW_PERIOD_MAX:                     # single-line row / struct element: allow 64-entry tables/arrays
            return max(RUN_LONG_ROW, LONG_ROW_COPIES * p)
        return max(run, 2 * p)

    def _repeat_long(self, ids: np.ndarray, a0: int, b: int, s: int, run: int, answer: bool = False):
        """As ``_repeat`` for PERIOD_MAX < p <= LONG_PERIOD_MAX: the smallest m in (a0, b] and its period, (0, 0) if there is none."""
        best_m, best_p = 0, 0
        for p in range(PERIOD_MAX + 1, LONG_PERIOD_MAX + 1):
            a = max(a0, s + p)
            if a >= b:
                break                                    # larger periods start even later
            carry = self.long_runs[p] if a == a0 else 0
            idx = np.arange(b - a)
            same = ids[a:b] == ids[a - p:b - p]
            last_diff = np.maximum.accumulate(np.where(same, -1 - carry, idx))
            cnt = idx - last_diff
            self.long_runs[p] = int(cnt[-1])
            floor = max(RUN_LONG_ROW, LONG_ROW_COPIES * p) if (answer and p <= LONG_ROW_PERIOD_MAX) else max(run, 2 * p)
            cand = np.flatnonzero(cnt >= floor)
            if not len(cand):
                continue
            ld = last_diff[cand]
            starts = cand[np.concatenate(([True], ld[1:] != ld[:-1]))]
            for k0_np in starts:
                k0 = int(k0_np)
                m0 = a + k0 + 1
                if best_m and m0 >= best_m:
                    break                                # later runs in [a, b) have even larger m
                w = ids[m0 - 2 * p:m0]                   # skip a unit whose minimal period is smaller (exact scan or divisor of p)
                if any(np.array_equal(w[q:], w[:len(w) - q]) for q in range(1, PERIOD_MAX + 1)):
                    continue
                unit = w[p:]
                if any(p % q == 0 and np.array_equal(unit[q:], unit[:p - q]) for q in range(PERIOD_MAX + 1, p // 2 + 1)):
                    continue
                req = self._long_run_needed(unit, p, run, answer)
                if req <= int(cnt[k0]):
                    m = m0
                else:
                    d = int(last_diff[k0])
                    hit_idx = np.flatnonzero((last_diff == d) & (cnt >= req))
                    if not len(hit_idx):
                        continue
                    m = a + int(hit_idx[0]) + 1
                if best_m == 0 or m < best_m:
                    best_m, best_p = m, p
                break                                    # any subsequent run in [a, b) starts strictly after m
        return best_m, best_p

    def _reasoning(self, ids: np.ndarray, lo: int, k: int) -> Optional[LoopHit]:
        found = []                                       # (ids kept, rule order, hit)
        if self.loops:
            m, p = self._repeat(ids, lo, k, self.base, RUN_REASONING)
            if m:
                found.append((m, 0, LoopHit(where="reasoning", kind="repeat", at=m, period=p)))
            m = self._digits(ids, lo, k)
            if m:
                found.append((m, 1, LoopHit(where="reasoning", kind="digits", at=m, run=DIGITS)))
        if self.budget > 0:
            m = self.base + self.budget
            if lo < m <= k:
                found.append((m, 2, LoopHit(where="reasoning", kind="budget", at=m)))
        return min(found, key=lambda f: (f[0], f[1]))[2] if found else None

    def _repeat(self, ids: np.ndarray, a0: int, b: int, s: int, run: int):
        """The smallest m in (a0, b] such that ``loop_period(ids, s, m, run)`` is nonzero, and that period; (0, 0) if there is none.
        ``self.runs`` carries the counts from the ids before a0 (same start s)."""
        best_m, best_p = 0, 0
        first = s + run + PERIOD_MAX - 1                 # loop_period needs m - s >= run + PERIOD_MAX, i.e. index m - 1 >= first
        for p in range(1, PERIOD_MAX + 1):
            a = max(a0, s + p)
            if a >= b:
                continue
            carry = self.runs[p] if a == a0 else 0
            idx = np.arange(b - a)
            same = ids[a:b] == ids[a - p:b - p]
            cnt = idx - np.maximum.accumulate(np.where(same, -1 - carry, idx))
            self.runs[p] = int(cnt[-1])
            ok = np.flatnonzero((cnt >= run) & (idx >= first - a))
            if len(ok) and (best_m == 0 or a + int(ok[0]) + 1 < best_m):
                best_m, best_p = a + int(ok[0]) + 1, p
        return best_m, best_p

    def _digits(self, ids: np.ndarray, lo: int, k: int) -> int:
        """The smallest m in (lo, k] at which the last DIGITS ids are all digits (0 if there is none)."""
        if k <= lo:
            return 0
        idx = np.arange(k - lo)
        dig = np.isin(ids[lo:k], self.digits)
        cnt = idx - np.maximum.accumulate(np.where(dig, -1 - self.dig_run, idx))
        self.dig_run = int(cnt[-1])
        ok = np.flatnonzero(cnt >= DIGITS)
        return lo + int(ok[0]) + 1 if len(ok) else 0
