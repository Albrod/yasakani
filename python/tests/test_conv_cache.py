# SPDX-License-Identifier: Apache-2.0
"""The conversation cache of the scheduler (``save_mib``) against the stub library: a finished conversation that loses its slot to
another request is saved to host memory, and its next turn is restored into a slot and read as a continuation (snap_mode 1), with the
ids it gets alone on the single path.  The cache stays within its memory, drops the conversation saved longest ago first, keeps only
streams of ``save_min_tokens`` or more, is off without the library entries, and a failed save or a refused restore only means the turn
is read from the start."""
import ctypes
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import support
from tests import test_sched as TS
from tests.test_sched import GREEDY, MIXED, Job
from yasakani._native import YasakaniError
from yasakani.sched import Scheduler


class ConvCacheTests(unittest.TestCase):
    MAX_CTX = 4096

    @classmethod
    def setUpClass(cls):
        cls.stub = support.Stub()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.stub.delay_us(0)
        self.stub.clear_scripts()
        self.e = support.open_engine(Path(self.tmp.name), self.stub, max_ctx=self.MAX_CTX, overrides={"YSKN_TB_CAP": "1"})
        self.ref = support.open_engine(Path(self.tmp.name), self.stub, max_ctx=self.MAX_CTX, name="ref", overrides={"YSKN_TB_CAP": "1"})
        for e in (self.e, self.ref):
            self.stub.model(e, True, eos_every=0, vocab=64)
        self.stub.draft_mode(self.e, 0)
        self.scheds = []

    def tearDown(self):
        for s in self.scheds:
            s.close()
        self.e.close()
        self.ref.close()
        self.tmp.cleanup()

    # the helpers of the scheduler tests (run_jobs, single, check_same) work on these attributes
    run_jobs = TS.SchedTests.run_jobs
    single = TS.SchedTests.single
    check_same = TS.SchedTests.check_same

    def sched(self, n, **kw):
        kw.setdefault("save_min_tokens", 4)
        s = Scheduler(self.e, n, **kw)
        self.scheds.append(s)
        return s

    def saves(self):
        return self.stub.d.stub_saves(), self.stub.d.stub_restores()

    def conversations(self, s, k, first_len=12, new=8):
        """k conversations, one turn each, one at a time: returns their first prompts and results."""
        out = []
        for c in range(k):
            p = [100 + 50 * c + i for i in range(first_len)]
            out.append((p, self.run_jobs(s, [Job(p, new, GREEDY)])[0]))
        return out

    def test_three_conversations_two_slots(self):
        """Three conversations take turns on two slots: without the cache the turn of the conversation that lost its slot is read
        from the start; with it, that turn is restored and read as a continuation, with the same ids as alone."""
        for mib in (0, 64):
            with self.subTest(save_mib=mib):
                trace = []
                s = self.sched(2, save_mib=mib, trace=trace)
                convs = self.conversations(s, 3)
                modes = []
                for rnd in range(2):
                    for c, (p, j) in enumerate(convs):
                        nxt = j.prompt + j.result.ids + [900 + 10 * rnd + c]
                        j2 = self.run_jobs(s, [Job(nxt, 6, MIXED[c % len(MIXED)])])[0]
                        self.check_same([j2], "round %d conversation %d" % (rnd, c))
                        modes.append(j2.result.snap_mode)
                        convs[c] = (p, j2)
                if mib:
                    self.assertEqual(modes, [1] * 6, trace)
                    self.assertGreater(s.perf["saves"], 0)
                    self.assertGreater(s.perf["restores"], 0)
                    self.assertIn("restore", [t[0] for t in trace])
                else:
                    self.assertIn(0, modes)
                    self.assertEqual((s.perf["saves"], s.perf["restores"]), (0, 0))
                s.close()

    def test_restored_turn_has_the_cached_tokens(self):
        """The restored turn reports the conversation as cached (all but the frontier, as a continuation in a slot)."""
        s = self.sched(2, save_mib=64)
        convs = self.conversations(s, 3)
        p, j = convs[0]                                                     # the first conversation lost its slot
        nxt = j.prompt + j.result.ids + [777]
        j2 = self.run_jobs(s, [Job(nxt, 5, GREEDY)])[0]
        self.check_same([j2])
        self.assertEqual((j2.result.snap_mode, j2.result.cached_tokens), (1, len(j.prompt) + len(j.result.ids) - 1))
        self.assertEqual(s.status()["saved"], 1)                            # the one that gave its slot now waits in the cache

    def test_short_streams_are_not_saved(self):
        s = self.sched(2, save_mib=64, save_min_tokens=1000)
        self.conversations(s, 3)
        self.assertEqual((s.perf["saves"], s.status()["saved"]), (0, 0))

    def test_the_cache_keeps_within_its_memory_and_drops_the_oldest(self):
        """With room for one saved stream only, the second save drops the first: the oldest conversation is read from the start."""
        with mock.patch("yasakani.sched.SAVE_GRAIN", 1):
            s = self.sched(1, save_mib=1)
            s.save_bytes = 4 * (16 + 2 * 40)                                # the stub's layout: one stream of up to 40 tokens
            convs = self.conversations(s, 4, first_len=20, new=8)          # one slot: a, then b are saved; b drops a
            self.assertEqual(s.perf["save_drops"], 1)
            self.assertLessEqual(s._used_bytes(), s.save_bytes)
            pa, ja = convs[0]
            pb, jb = convs[1]
            ra = self.run_jobs(s, [Job(ja.prompt + ja.result.ids + [5], 4, GREEDY)])[0]
            self.assertEqual(ra.result.snap_mode, 0)                        # dropped: read from the start
            self.check_same([ra])
            self.assertEqual(s.perf["restores"], 0)

    def test_a_full_cache_never_gives_away_the_stream_it_restores(self):
        """Room for one saved stream only, and a conversation comes back while the slot it gets holds another one: saving that one
        must not take the room (or the buffer) of the stream being restored.  The restored turn continues with the ids it gets
        alone, and the scheduler keeps serving."""
        with mock.patch("yasakani.sched.SAVE_GRAIN", 1):
            s = self.sched(1, save_mib=1)
            s.save_bytes = 4 * (16 + 2 * 40)                                # the stub's layout: one stream of up to 40 tokens
            convs = self.conversations(s, 3, first_len=20, new=8)          # one slot: a is saved when c pushes b into the slot
            self.assertEqual(s.status()["saved"], 1)
            pa, ja = convs[0]
            ra = self.run_jobs(s, [Job(ja.prompt + ja.result.ids + [5], 4, GREEDY)])[0]
            self.check_same([ra])
            self.assertEqual(ra.result.snap_mode, 1)                        # restored, not read again
            self.assertEqual(s.perf["restores"], 1)
            self.assertEqual(s.status()["state"], "ok")
            self.assertLessEqual(s._used_bytes(), s.save_bytes)
            pb, jb = convs[1]
            rb = self.run_jobs(s, [Job(jb.prompt + jb.result.ids + [6], 4, GREEDY)])[0]
            self.check_same([rb])
            self.assertEqual(s.status()["state"], "ok")

    def test_off_without_the_library_entries(self):
        with mock.patch.object(type(self.e), "supports_save", new_callable=mock.PropertyMock, return_value=False):
            s = self.sched(2, save_mib=64)
            self.assertEqual(s.save_bytes, 0)
            self.conversations(s, 3)
            self.assertEqual(s.perf["saves"], 0)

    def test_a_failed_save_reads_the_turn_again(self):
        s = self.sched(2, save_mib=64)
        os.environ["STUB_SAVE_FAIL"] = "1"
        try:
            convs = self.conversations(s, 4)
        finally:
            del os.environ["STUB_SAVE_FAIL"]
        self.assertGreater(s.perf["save_fails"], 0)
        p, j = convs[0]
        j2 = self.run_jobs(s, [Job(j.prompt + j.result.ids + [5], 4, GREEDY)])[0]
        self.check_same([j2])
        self.assertEqual(j2.result.snap_mode, 0)

    def test_a_refused_restore_reads_the_turn_again(self):
        """A saved stream the engine refuses (here: saved with another context size) is dropped; the turn is read from the start."""
        s = self.sched(2, save_mib=64)
        convs = self.conversations(s, 4)
        self.assertEqual(s.status()["saved"], 1)
        sv = s._saved[0]
        a = (ctypes.c_int32 * 3).from_address(sv.buf.ptr.value)
        a[2] += 1                                                           # max_ctx in the stub's header
        p, j = convs[0]
        j2 = self.run_jobs(s, [Job(j.prompt + j.result.ids + [5], 4, GREEDY)])[0]
        self.check_same([j2])
        self.assertEqual(j2.result.snap_mode, 0)
        self.assertEqual(s.perf["restores"], 0)
        self.assertEqual((s.perf["restore_fails"], s.perf["save_fails"]), (1, 0))

    def test_a_truncated_saved_stream_is_refused_and_the_slot_kept(self):
        """A saved state whose size does not match its header is refused before the slot is touched: the slot still holds its
        stream (the engine library checks the size first), and the scheduler reads the turn from the start."""
        s = self.sched(2, save_mib=64)
        convs = self.conversations(s, 4)
        sv = s._saved[0]
        sv.n -= 4                                                           # one int32 short
        before = [(x.idx, None if x.held is None else list(x.held.tokens)) for x in s._slots]
        self.assertTrue(all(h is not None for _, h in before))
        e = self.e
        slot = s._slots[0].idx
        h0 = e.ms_slot_hash(slot).tolist()
        with self.assertRaises(YasakaniError):
            e.ms_restore(slot, sv.buf, sv.n, sv.sampling)
        self.assertEqual(e.ms_slot_hash(slot).tolist(), h0)                 # refused before anything in the slot changed
        p, j = convs[0]
        j2 = self.run_jobs(s, [Job(j.prompt + j.result.ids + [5], 4, GREEDY)])[0]
        self.check_same([j2])
        self.assertEqual(j2.result.snap_mode, 0)
        self.assertEqual(s.perf["restore_fails"], 1)

    def test_a_restore_that_fails_part_way_leaves_the_slot_empty(self):
        """A restore that fails after the engine began to overwrite the slot (STUB_RESTORE_FAIL: the stub clears the slot, as the
        engine does before its copies, then fails): the scheduler keeps nothing in that slot, the turn is read from the start with the
        ids it gets alone, and later turns still use the slot and the cache."""
        s = self.sched(2, save_mib=64)
        convs = self.conversations(s, 4)
        self.assertGreater(s.status()["saved"], 0)
        p, j = convs[0]
        trace = s.trace = []
        os.environ["STUB_RESTORE_FAIL"] = "1"
        try:
            j2 = self.run_jobs(s, [Job(j.prompt + j.result.ids + [5], 4, GREEDY)])[0]
        finally:
            del os.environ["STUB_RESTORE_FAIL"]
        failed = [it[1] for it in trace if it[0] == "restore_fail"]
        self.assertEqual(len(failed), 1)
        slot = next(x for x in s._slots if x.idx == failed[0])
        held = slot.held
        self.assertTrue(held is None or held.tokens[:len(j2.prompt)] == j2.prompt,    # nothing, or the turn read after the failure
                        "the slot whose restore failed still holds the stream it held before")
        self.check_same([j2])
        self.assertEqual(j2.result.snap_mode, 0)
        self.assertEqual((s.perf["restores"], s.perf["restore_fails"]), (0, 1))
        self.assertEqual(s.status()["conv_cache"]["restore_fails"], 1)
        p1, j1 = convs[1]
        j3 = self.run_jobs(s, [Job(j1.prompt + j1.result.ids + [7], 4, GREEDY)])[0]   # the cache still works afterwards
        self.check_same([j3])
        self.assertEqual(s.perf["restore_fails"], 1)

    def test_the_counters_of_the_cache(self):
        """status()["conv_cache"]: None when the cache is off; with it, what it saved, restored and missed, and its pinned memory."""
        off = self.sched(2)
        self.assertIsNone(off.status()["conv_cache"])
        s = self.sched(2, save_mib=64)
        self.run_jobs(s, [Job([30], 1, GREEDY)])                            # 2 tokens: too short to save when it loses its slot
        convs = self.conversations(s, 4)
        p, j = convs[0]
        self.run_jobs(s, [Job(j.prompt + j.result.ids + [5], 4, GREEDY)])
        self.run_jobs(s, [Job([40 + i for i in range(17)], 2, GREEDY)])   # continues nothing saved
        c = s.status()["conv_cache"]
        self.assertEqual(c["limit_mib"], 64)
        self.assertGreaterEqual(c["restores"], 1)
        self.assertGreaterEqual(c["saves"], c["restores"])
        self.assertGreaterEqual(c["misses"], 1)
        self.assertGreaterEqual(c["short"], 1)
        self.assertEqual((c["fails"], c["restore_fails"], c["too_big"]), (0, 0, 0))
        self.assertGreater(c["pinned_mib"], 0)
        self.assertLessEqual(c["pinned_mib"], 64)
        self.assertGreaterEqual(c["save_s"], c["save_max_s"])
        self.assertGreaterEqual(c["save_s"], c["save_alloc_s"])
        self.assertGreaterEqual(c["restore_s"], c["restore_max_s"])

    def test_saved_buffers_are_freed_at_close(self):
        s = self.sched(2, save_mib=64)
        self.conversations(s, 4)
        self.assertGreater(s.status()["saved"], 0)
        s.close()
        self.assertEqual((s._saved, s._pool), ([], []))

    def test_option_from_the_command_line(self):
        from yasakani import cli
        args = cli.build_parser().parse_args(["serve", "--model-dir", "x", "--conv-cache-mib", "2048"])
        self.assertEqual(cli._conv_cache_mib(args), 2048)
        args = cli.build_parser().parse_args(["serve", "--model-dir", "x"])
        with mock.patch.dict(os.environ, {"YASAKANI_CONV_CACHE_MIB": ""}):
            self.assertEqual(cli._conv_cache_mib(args), 0)
        with mock.patch.dict(os.environ, {"YASAKANI_CONV_CACHE_MIB": "512"}):
            self.assertEqual(cli._conv_cache_mib(args), 512)
        for bad in ("lots", "-1"):
            with mock.patch.dict(os.environ, {"YASAKANI_CONV_CACHE_MIB": bad}):
                with self.assertRaisesRegex(YasakaniError, "--conv-cache-mib"):
                    cli._conv_cache_mib(args)


if __name__ == "__main__":
    unittest.main()
