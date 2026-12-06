# SPDX-License-Identifier: Apache-2.0
"""The loop guard and the thinking budget cut at a position that depends only on the ids, not on how they arrive."""
import unittest

import numpy as np

from yasakani import loopguard
from yasakani.loopguard import DIGITS, RUN_ANSWER, RUN_REASONING, LoopWatch, loop_period

THINK_END = 50
DIGIT_IDS = np.arange(10, 20, dtype=np.int32)


def reference(ids, in_reasoning=True, base=0, budget=0, loops=True):
    """The rules applied one id at a time: (where, kind, ids kept, period) of the first hit, or None."""
    think_at = None if in_reasoning else -1
    dig = 0
    for m in range(base + 1, len(ids) + 1):
        t = int(ids[m - 1])
        if think_at is None:
            if t == THINK_END:
                think_at = m - 1
                continue
            dig = dig + 1 if t in DIGIT_IDS else 0
            p = loop_period(ids, base, m, RUN_REASONING)
            if loops and p:
                return ("reasoning", "repeat", m, p)
            if loops and dig >= DIGITS:
                return ("reasoning", "digits", m, 0)
            if budget and m - base >= budget:
                return ("reasoning", "budget", m, 0)
        else:
            p = loop_period(ids, max(think_at + 1, base), m, RUN_ANSWER)
            if loops and p:
                return ("answer", "repeat", m, p)
    return None


def watch(ids, chunks, in_reasoning=True, base=0, budget=0, loops=True):
    w = LoopWatch(THINK_END, DIGIT_IDS, in_reasoning, base=base, budget=budget, loops=loops)
    n = 0
    for c in chunks:
        n = min(len(ids), n + c)
        h = w.check(ids[:n])
        if h is not None:
            return (h.where, h.kind, h.at, h.period)
        if n == len(ids):
            break
    h = w.check(ids)
    return None if h is None else (h.where, h.kind, h.at, h.period)


def chunkings(n, rng):
    yield [1] * n
    for c in (2, 7, 16, 48, 64, 1000):
        yield [c] * (n // c + 2)
    yield list(rng.integers(1, 80, size=n))
    yield [n]


class LoopWatchTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def noise(self, n):
        return self.rng.integers(100, 5000, size=n).astype(np.int32)

    def same_for_all_chunkings(self, ids, expect_kind, **kw):
        ref = reference(ids, **kw)
        if expect_kind is None:
            self.assertIsNone(ref)
        else:
            self.assertIsNotNone(ref)
            self.assertEqual(ref[1], expect_kind)
        for ch in chunkings(len(ids), self.rng):
            self.assertEqual(watch(ids, ch, **kw), ref, "chunks %s..." % ch[:5])
        return ref

    def test_repeat_in_the_thinking(self):
        unit = self.noise(5)
        ids = np.concatenate([self.noise(300), np.tile(unit, 120), self.noise(50)])
        ref = self.same_for_all_chunkings(ids, "repeat")
        self.assertEqual(ref[3], 5)
        self.assertLess(ref[2], 300 + 5 * 120)

    def test_repeat_that_stops_inside_one_poll(self):
        # exactly long enough to count, then broken: a check that only looks at the newest id would miss it with big chunks
        ids = np.concatenate([self.noise(40), np.tile(self.noise(3), (RUN_REASONING + 3) // 3 + 1), self.noise(200)])
        self.same_for_all_chunkings(ids, "repeat")

    def test_repeat_in_the_answer(self):
        ids = np.concatenate([self.noise(30), [THINK_END], self.noise(40), np.tile(self.noise(7), 200), self.noise(10)]).astype(np.int32)
        ref = self.same_for_all_chunkings(ids, "repeat")
        self.assertEqual(ref[0], "answer")

    def test_answer_from_the_start(self):
        ids = np.concatenate([self.noise(20), np.tile(self.noise(4), 300)]).astype(np.int32)
        ref = self.same_for_all_chunkings(ids, "repeat", in_reasoning=False)
        self.assertEqual(ref[0], "answer")

    def test_digits(self):
        ids = np.concatenate([self.noise(30), self.rng.integers(10, 20, size=DIGITS + 100), self.noise(10)]).astype(np.int32)
        ref = self.same_for_all_chunkings(ids, "digits")
        self.assertEqual(ref[2], 30 + DIGITS)

    def test_budget(self):
        ids = self.noise(900)
        ref = self.same_for_all_chunkings(ids, "budget", budget=500)
        self.assertEqual(ref[2], 500)

    def test_budget_with_the_thinking_ending_at_the_limit(self):
        for end in (497, 498, 499, 500, 501):
            ids = self.noise(900)
            ids[end] = THINK_END
            ref = self.same_for_all_chunkings(ids, "budget" if end >= 500 else None, budget=500)
            if ref:
                self.assertEqual(ref[2], 500)

    def test_budget_only_when_loops_are_off(self):
        ids = np.concatenate([self.noise(100), np.tile(self.noise(3), 400)]).astype(np.int32)
        ref = self.same_for_all_chunkings(ids, "budget", budget=700, loops=False)
        self.assertEqual(ref[2], 700)

    def test_base(self):
        ids = np.concatenate([np.tile(self.noise(2), 200), self.noise(400)]).astype(np.int32)
        self.same_for_all_chunkings(ids, "budget", base=400, budget=300)

    def test_nothing(self):
        self.same_for_all_chunkings(self.noise(1500), None)

    def test_random_mixtures(self):
        for trial in range(40):
            parts = []
            for _ in range(self.rng.integers(2, 6)):
                kind = self.rng.integers(0, 4)
                if kind == 0:
                    parts.append(self.noise(int(self.rng.integers(1, 300))))
                elif kind == 1:
                    parts.append(np.tile(self.noise(int(self.rng.integers(1, 17))), int(self.rng.integers(5, 90))))
                elif kind == 2:
                    parts.append(self.rng.integers(10, 20, size=int(self.rng.integers(1, 1200))).astype(np.int32))
                else:
                    parts.append(np.array([THINK_END], np.int32))
            ids = np.concatenate(parts).astype(np.int32)
            budget = int(self.rng.integers(0, 2)) * int(self.rng.integers(50, 1500))
            kw = dict(budget=budget, in_reasoning=bool(trial % 5), loops=bool(trial % 7))
            ref = reference(ids, **kw)
            for ch in chunkings(len(ids), self.rng):
                self.assertEqual(watch(ids, ch, **kw), ref, "trial %d" % trial)

    def test_hit_is_reported_once(self):
        w = LoopWatch(THINK_END, DIGIT_IDS, True, budget=10)
        ids = self.noise(40)
        self.assertIsNotNone(w.check(ids[:20]))
        self.assertIsNone(w.check(ids))
        self.assertEqual(w.hit.at, 10)
        self.assertIs(loopguard.LoopWatch, LoopWatch)


class LongPeriodTests(unittest.TestCase):
    """Repeating units longer than PERIOD_MAX (a whole sentence or paragraph) are found by the long scan."""

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def tokens(self, n):
        return self.rng.integers(100, 30000, size=n).astype(np.int32)

    def prose_paragraph(self, n, vocab_size=80):
        # Realistic natural-language paragraph diversity (~55-75% unique tokens, mixed with recurring function words)
        vocab = self.rng.choice(np.arange(200, 20000, dtype=np.int32), size=vocab_size, replace=False)
        return self.rng.choice(vocab, size=n, replace=True).astype(np.int32)

    def test_paragraph_loop_in_the_answer(self):
        para = self.tokens(130)
        ids = np.concatenate([self.tokens(500), np.tile(para, 40)])
        for c in (1, 7, 64, 1000):
            h = watch(ids, [c] * (len(ids) // c + 2), in_reasoning=False)
            self.assertIsNotNone(h)
            where, kind, at, period = h
            self.assertEqual((where, kind, period), ("answer", "repeat", 130))
            self.assertLess(at, 500 + 130 * 12)

    def test_paragraph_loop_in_the_thinking(self):
        ids = np.concatenate([self.tokens(300), np.tile(self.tokens(200), 10)])
        h = watch(ids, [5] * (len(ids) // 5 + 2), in_reasoning=True)
        self.assertEqual(h[:2], ("reasoning", "repeat"))
        self.assertEqual(h[3], 200)

    def test_two_copies_are_not_a_loop(self):
        block = self.tokens(400)                          # e.g. the same function written twice
        ids = np.concatenate([self.tokens(300), block, block, self.tokens(1500)])
        self.assertIsNone(watch(ids, [16] * (len(ids) // 16 + 2), in_reasoning=False))

    def test_varied_text_is_not_a_loop(self):
        ids = self.tokens(6000)
        self.assertIsNone(watch(ids, [9] * (len(ids) // 9 + 2), in_reasoning=False))

    def test_short_loops_keep_their_exact_position(self):
        ids = np.concatenate([self.tokens(400), np.tile(self.tokens(5), 400)])
        for c in (1, 64):
            self.assertEqual(watch(ids, [c] * (len(ids) // c + 2), in_reasoning=False),
                             reference(ids, in_reasoning=False))

    def test_disabled(self):
        ids = np.concatenate([self.tokens(500), np.tile(self.tokens(130), 40)])
        self.assertIsNone(watch(ids, [8] * (len(ids) // 8 + 2), in_reasoning=False, loops=False))

    def test_zero_matrix_50x8_is_not_cut(self):
        # 50x8 zero-initialised float matrix ("    [0.0000, ... 8 cols ...],\n", p=49, 5 unique ids) and wide 50x16 (p=97)
        cell = [15, 13, 15, 15, 15]                       # "0.000"
        row8 = np.array([262] + cell + ([328] + cell) * 7 + [930], np.int32)
        self.assertEqual(len(row8), 49)
        row16 = np.array([262] + cell + ([328] + cell) * 15 + [930], np.int32)
        self.assertEqual(len(row16), 97)
        for row in (row8, row16):
            ans = np.concatenate([self.tokens(80), np.tile(row, 50), self.tokens(80)])
            for c in (1, 16, 64, len(ans)):
                self.assertIsNone(watch(ans, [c] * (len(ans) // c + 2), in_reasoning=False))
            with_think = np.concatenate([self.tokens(120), np.array([THINK_END], np.int32), ans])
            self.assertIsNone(watch(with_think, [32] * (len(with_think) // 32 + 2), in_reasoning=True))

    def test_cpp_struct_array_64_is_not_cut(self):
        # 64-element C++ struct initialisers: positional (p=28), designated (p=44, 26 unique ids -> exercises 2*p=88 harmonic skip),
        # and wide 10-field designated struct (p=68, 18 unique ids).
        pos_row = np.array([300, 15, 301, 302, 16, 301, 15, 301, 303, 301, 304, 301,
                            15, 13, 15, 305, 301, 16, 13, 15, 305, 301, 306, 307,
                            301, 15, 308, 198], np.int32)
        self.assertEqual(len(pos_row), 28)
        desig_row = np.array([
            300, 401, 310, 302, 16, 301, 402, 310, 15, 301, 403, 310, 15, 301,
            404, 310, 405, 301, 406, 310, 303, 301, 407, 310, 304, 301,
            408, 310, 409, 301, 410, 310, 411, 301, 412, 310, 413, 301,
            414, 310, 415, 301, 308, 198,
        ], np.int32)
        self.assertEqual(len(desig_row), 44)
        wide_fields = []
        for idx_f in range(10):
            wide_fields.extend([320, 500 + idx_f, 310, 15, 301, 220])
        wide_row = np.array([300, 220, 220, 220] + wide_fields + [308, 309, 301, 198], np.int32)
        self.assertEqual(len(wide_row), 68)
        for row in (pos_row, desig_row, wide_row):
            ids = np.concatenate([self.tokens(60), np.tile(row, 64), self.tokens(60)])
            for c in (1, 13, 64, len(ids)):
                self.assertIsNone(watch(ids, [c] * (len(ids) // c + 2), in_reasoning=False))

    def test_template_table_60_rows_is_not_cut(self):
        # 60-row empty HTML "<tr><td>...</td></tr>\n" (p=22) and 60-row placeholder table (p=36)
        html_row = np.array([600] + [601, 602, 603] * 6 + [604, 605, 198], np.int32)
        self.assertEqual(len(html_row), 22)
        tpl_row = np.array([600, 610, 611, 612, 15, 13, 15, 603] * 3 + [600, 610, 613, 612, 614, 603] * 2, np.int32)
        self.assertEqual(len(tpl_row), 36)
        for row in (html_row, tpl_row):
            ids = np.concatenate([self.tokens(70), np.tile(row, 60), self.tokens(50)])
            for c in (1, 11, 64, len(ids)):
                self.assertIsNone(watch(ids, [c] * (len(ids) // c + 2), in_reasoning=False))

    def test_paragraph_loops_120_to_200_stop_in_answer_and_thinking(self):
        for p in (120, 150, 180, 200):
            para = self.prose_paragraph(p, vocab_size=max(55, p // 2))
            ans_ids = np.concatenate([self.tokens(200), np.array([THINK_END], np.int32), self.tokens(100), np.tile(para, 14)])
            for c in (1, 19, 64, len(ans_ids)):
                h = watch(ans_ids, [c] * (len(ans_ids) // c + 2), in_reasoning=True)
                self.assertIsNotNone(h)
                self.assertEqual((h[0], h[1], h[3]), ("answer", "repeat", p))
                self.assertEqual(h[2], 301 + p + max(RUN_ANSWER, 2 * p))
            th_ids = np.concatenate([self.tokens(150), np.tile(para, 6)])
            h_th = watch(th_ids, [17] * (len(th_ids) // 17 + 2), in_reasoning=True)
            self.assertEqual(h_th, ("reasoning", "repeat", 150 + p + max(RUN_REASONING, 2 * p), p))

    def test_long_loop_right_before_think_end_matches_step1_and_oneshot(self):
        # Thinking loop reaches threshold at m=666 (26 ids past the 640 scan boundary), followed closely by </think> (< LONG_EVERY)
        para = self.prose_paragraph(110, vocab_size=70)
        expect_at = 300 + 110 + RUN_REASONING
        for tail_before_end in (0, 1, 17, 35, 63):
            think_len = expect_at + tail_before_end
            reps = (think_len - 300) // 110 + 2
            think_part = np.concatenate([self.tokens(300), np.tile(para, reps)])[:think_len]
            ids = np.concatenate([think_part, np.array([THINK_END], np.int32), self.tokens(40)])
            expect = ("reasoning", "repeat", expect_at, 110)
            self.assertEqual(watch(ids, [1] * len(ids), in_reasoning=True), expect)
            self.assertEqual(watch(ids, [len(ids)], in_reasoning=True), expect)
            for c in (3, 7, 32, 64):
                self.assertEqual(watch(ids, [c] * (len(ids) // c + 2), in_reasoning=True), expect)


if __name__ == "__main__":
    unittest.main()
