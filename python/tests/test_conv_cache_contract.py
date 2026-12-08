# SPDX-License-Identifier: Apache-2.0
"""The conversation cache of engines that hold one conversation at a time (``serve --conv-cache-mib``) is an option of the
server, not of one engine: any engine that keeps the contract of :mod:`yasakani.conv_cache` (``ENGINE_CONTRACT``) gets it.

CPU only, against a pure-Python engine that implements nothing but the contract (no ctypes, no Qwen4 code): if the cache or
the server set-up needed anything else of an engine, these tests would fail.
"""
from __future__ import annotations

import unittest
from typing import Any, Optional, Sequence, Tuple

from yasakani import cli
from yasakani import conv_cache as cc


class FakeBuffer:
    def __init__(self, nbytes: int):
        self.cap = int(nbytes)
        self.data: Any = None
        self.freed = False

    def free(self) -> None:
        self.freed = True


class ContractEngine:
    """An engine with one conversation state, which only keeps the contract."""

    def __init__(self, *, supports_state: bool = True):
        self.supports_state = supports_state
        self.held: Tuple[int, ...] = ()
        self.refuse = False
        self.fail_midway = False
        self.bad_n: Optional[int] = None
        self.cache: Any = None
        self.saves = self.restores = 0

    # ---- the contract ----
    def state_bytes(self) -> int:
        return 100 + 4 * len(self.held)

    def host_buffer(self, nbytes: int) -> FakeBuffer:
        return FakeBuffer(nbytes)

    def save_state(self, buf: FakeBuffer) -> int:
        n = self.state_bytes()
        assert buf.cap >= n
        buf.data = ("state", self.held)
        self.saves += 1
        return n if self.bad_n is None else self.bad_n

    def restore_state(self, buf: FakeBuffer, n: int, tokens: Sequence[int], last_pred: Optional[int]) -> None:
        if self.refuse:
            raise RuntimeError("refused")              # a refused blob leaves the conversation held now as it was
        if self.fail_midway:
            self.held = ()                             # a failure part way leaves the engine empty
            raise RuntimeError("failed part way")
        assert buf.data == ("state", tuple(tokens))
        self.held = tuple(tokens)
        self.restores += 1

    def attach_conv_cache(self, cache: Any) -> bool:
        self.cache = cache
        return True


A = tuple(range(10, 18))
B = tuple(range(20, 28))


class ContractTests(unittest.TestCase):
    def test_the_contract_lists_what_the_cache_uses(self):
        self.assertEqual(set(cc.ENGINE_CONTRACT),
                         {"supports_state", "state_bytes", "host_buffer", "save_state", "restore_state", "attach_conv_cache"})

    def test_the_qwen4_engine_keeps_the_contract(self):
        from yasakani.qwen4_native import Qwen4Engine
        missing = [name for name in cc.ENGINE_CONTRACT if not hasattr(Qwen4Engine, name)]
        self.assertEqual(missing, [])

    def test_the_qwen4_name_is_the_same_cache(self):
        from yasakani.qwen4_conv_cache import Qwen4ConvCache
        self.assertIs(Qwen4ConvCache, cc.ConvCache)


class SwitchTests(unittest.TestCase):
    def cache(self, limit: int = 1 << 20) -> cc.ConvCache:
        return cc.ConvCache(limit, min_tokens=4, grain=256)

    def test_switch_saves_the_held_conversation_and_restores_the_longest_saved_prefix(self):
        eng, cache = ContractEngine(), self.cache()
        eng.held = A
        self.assertIsNone(cache.switch(eng, A, 7, B))            # nothing saved serves B; A is saved
        eng.held = B
        got = cache.switch(eng, B, 9, A + (1, 2))
        self.assertIsNotNone(got)
        self.assertEqual(got.tokens, A)
        self.assertEqual(got.last_pred, 7)
        self.assertEqual(eng.held, A)                             # A is back in the engine
        self.assertEqual(cache.saved_tokens(), [B, A])            # B was saved, then A moved to MRU on restore
        self.assertEqual((cache.stats["saves"], cache.stats["restores"]), (2, 1))

    def test_switch_without_a_held_conversation_only_looks(self):
        eng, cache = ContractEngine(), self.cache()
        self.assertIsNone(cache.switch(eng, None, None, A))
        self.assertEqual(eng.saves, 0)

    def test_a_refused_restore_drops_the_blob_and_keeps_the_live_state(self):
        eng, cache = ContractEngine(), self.cache()
        eng.held = A
        cache.switch(eng, A, None, B)
        eng.held = B
        eng.refuse = True
        self.assertIsNone(cache.switch(eng, None, None, A + (1,)))
        self.assertEqual(eng.held, B)
        self.assertEqual(cache.saved_tokens(), [])
        self.assertEqual(cache.stats["restore_errors"], 1)


    def test_a_restore_that_fails_part_way_is_not_a_hit_and_drops_the_blob(self):
        eng, cache = ContractEngine(), self.cache()
        eng.held = A
        cache.switch(eng, A, None, B)
        eng.held = B
        eng.fail_midway = True
        self.assertIsNone(cache.switch(eng, None, None, A + (1,)))
        self.assertEqual(eng.held, ())
        self.assertEqual((cache.stats["restores"], cache.stats["restore_errors"], cache.stats["tokens_avoided"]), (0, 1, 0))
        self.assertEqual(cache.saved_tokens(), [])

    def test_a_save_reporting_a_size_outside_the_buffer_is_not_kept(self):
        # the contract: a successful save returns 0 < n <= buf.cap; anything else is a failed save (no entry published)
        for bad in (0, -1, 10 ** 9):
            eng, cache = ContractEngine(), self.cache()
            eng.held = A
            eng.bad_n = bad
            self.assertIsNone(cache.switch(eng, A, None, B))
            self.assertEqual(cache.saved_tokens(), [], bad)
            self.assertEqual((cache.stats["saves"], cache.stats["save_errors"]), (0, 1), bad)
            self.assertLessEqual(cache.used_bytes(), cache.limit)


class ServeSetupTests(unittest.TestCase):
    def test_setup_attaches_the_cache_to_any_engine_that_keeps_the_contract(self):
        eng = ContractEngine()
        note = cli._setup_conv_cache(eng, 512)
        self.assertIsInstance(eng.cache, cc.ConvCache)
        self.assertEqual(eng.cache.limit, 512 << 20)
        self.assertIn("512 MiB", note)

    def test_setup_off_with_zero(self):
        eng = ContractEngine()
        self.assertIsNone(cli._setup_conv_cache(eng, 0))
        self.assertIsNone(eng.cache)

    def test_setup_off_when_the_engine_cannot_save(self):
        eng = ContractEngine(supports_state=False)
        self.assertIn("cannot save", cli._setup_conv_cache(eng, 512))
        self.assertIsNone(eng.cache)

    def test_setup_off_when_the_engine_misses_part_of_the_contract(self):
        class Partial(ContractEngine):
            restore_state = None                                  # type: ignore[assignment]
        eng = Partial()
        note = cli._setup_conv_cache(eng, 512)
        self.assertIn("restore_state", note)
        self.assertIsNone(eng.cache)

    def test_a_note_when_the_option_has_nothing_to_act_on(self):
        # Qwen3.8 served one request at a time: the option needs --parallel 2 or more there; say so instead of ignoring it
        self.assertIsNone(cli._conv_cache_unused_note(0))
        self.assertIn("--parallel", cli._conv_cache_unused_note(2048))


if __name__ == "__main__":
    unittest.main()
