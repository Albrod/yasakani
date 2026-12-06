# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Verification that Ink2 monkey-patch Layers 1, 2, and 3 are completely retired.

Covers:
1. AST checks across _ink2_native.py, _ink2_drafter_native.py, _ink2_draft_gov.py, and
   _ink2_copyedit.py ensuring zero setattr() method injection, zero types.MethodType
   shadowing, zero install()/_install() hooks, and zero class-wide reset/truncate patching.
2. Runtime MRO and duck-type compatibility checks (Ink2Native -> _Ink2DrafterMixin,
   standin_class subclassing, _ink2_drafter_native.spec_step on FakeDrafter,
   _ink2_draft_gov compatibility helpers on SimpleNamespace, _ink2_native.ink2_ckpt).
3. Explicit governor initialization in _draft_after_load (fast_governor + draft_fast).
4. Copy-edit behavioral isolation across two distinct Ink2Native instances (enabling,
   greedy/sampled copy passes, want_logits bypass, truncate, reset, calibrate, disable)
   without mutating the class or affecting sibling instances.
"""
import ast
import ctypes
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tests import support  # noqa: F401  (puts the package on sys.path)
from tests.test_inkling2 import standin_class
from yasakani import _ink2_copyedit as ce
from yasakani import _ink2_draft_gov as gov
from yasakani import _ink2_drafter_native as drafter_mod
from yasakani import _ink2_native as native_mod

PKG_DIR = Path(native_mod.__file__).resolve().parent
TARGET_MODULES = (
    "_ink2_native.py",
    "_ink2_drafter_native.py",
    "_ink2_draft_gov.py",
    "_ink2_copyedit.py",
)

EXPECTED_DRAFTER_METHODS = (
    "draft_load",
    "draft_calibrate",
    "draft_time",
    "draft_loaded",
    "draft_unload",
    "draft_mode",
    "draft_set",
    "draft_propose",
    "draft_commit_features",
    "draft_memory",
    "draft_packed",
    "_row_logits",
    "_drafter_spec_step",
    "spec_step",
    "spec_stats",
    "lib_max_positions",
    "draft_conf",
    "draft_propose_conf",
    "draft_cut",
    "draft_gov",
    "draft_attn_sk",
)


class _FakeLib:
    """Minimal pure-Python stand-in for the ctypes DLL handle used by Ink2Native."""

    def __init__(self, next_tok_fn, *, vocab=64, max_pos=4096):
        self.abi = 2
        self.caps = 0
        self.has_vision = False
        self.vocab = vocab
        self.max_pos = max_pos
        self._next_tok_fn = next_tok_fn
        self._seq = []
        self._last_logits = []
        self.reset_calls = 0
        self.truncate_calls = []
        self.step_many_calls = []
        self.step_calls = []

    def ink2_last_error(self, h):
        return b""

    def ink2_reset(self, h):
        self.reset_calls += 1
        self._seq.clear()
        self._last_logits.clear()
        return 0

    def ink2_position(self, h):
        return len(self._seq)

    def ink2_limits(self, h, lim):
        lim[0] = 32
        lim[1] = 32
        lim[2] = 32
        lim[3] = self.max_pos
        return 0

    def ink2_truncate(self, h, n):
        self.truncate_calls.append(int(n))
        del self._seq[int(n):]
        return 0

    def ink2_feed_many(self, h, ptr, n):
        arr = np.ctypeslib.as_array((ctypes.c_int32 * n).from_address(ptr.value))
        self._seq.extend(int(x) for x in arr)
        return 0

    def ink2_step(self, h, tok, out_ptr):
        self.step_calls.append(int(tok))
        self._seq.append(int(tok))
        winner = int(self._next_tok_fn(list(self._seq)))
        logits = np.full(self.vocab, -5.0, dtype=np.float32)
        logits[winner] = 10.0
        dst = np.ctypeslib.as_array((ctypes.c_float * self.vocab).from_address(out_ptr.value))
        dst[:] = logits
        self._last_logits = [logits]
        return 0

    def ink2_step_many(self, h, ids_ptr, n, out_ptr, top_ptr, val_ptr):
        ids = list(np.ctypeslib.as_array((ctypes.c_int32 * n).from_address(ids_ptr.value)))
        self.step_many_calls.append(ids)
        top = np.ctypeslib.as_array((ctypes.c_int32 * n).from_address(top_ptr.value))
        val = np.ctypeslib.as_array((ctypes.c_float * n).from_address(val_ptr.value))
        out = None
        if out_ptr is not None:
            out = np.ctypeslib.as_array((ctypes.c_float * (n * self.vocab)).from_address(out_ptr.value)).reshape(n, self.vocab)
        self._last_logits = []
        for r, tok in enumerate(ids):
            self._seq.append(int(tok))
            winner = int(self._next_tok_fn(list(self._seq)))
            logits = np.full(self.vocab, -5.0, dtype=np.float32)
            logits[winner] = 10.0
            self._last_logits.append(logits)
            top[r] = winner
            val[r] = 10.0
            if out is not None:
                out[r] = logits
        return 0

    def ink2_get_row(self, h, what, visit, row, out_ptr, nbytes):
        dst = np.ctypeslib.as_array((ctypes.c_float * self.vocab).from_address(out_ptr.value))
        dst[:] = self._last_logits[int(row)]
        return 0


class _TestInk2Native(native_mod.Ink2Native):
    """Lightweight Ink2Native subclass backed by _FakeLib for CPU-only isolation tests."""

    def __init__(self, next_tok_fn, *, vocab=64, max_pos=4096):
        super().__init__()
        self.lib = _FakeLib(next_tok_fn, vocab=vocab, max_pos=max_pos)
        self.h = 1
        self.abi = 2
        self.vocab = vocab
        self.max_rows = 32
        self.max_step_rows = 32
        self.rollback = 32
        self.num_seen = 0
        self.seen_ids = []
        self.draft_set_calls = []

    def draft_loaded(self):
        return False

    def draft_set(self, name, value):
        self.draft_set_calls.append((name, int(value)))


class NoMonkeyPatchAstTests(unittest.TestCase):
    """AST assertions guaranteeing Layers 1, 2, and 3 monkey-patches stay absent."""

    def _trees(self):
        out = {}
        for name in TARGET_MODULES:
            path = PKG_DIR / name
            out[name] = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        return out

    def test_zero_setattr_calls(self):
        for name, tree in self._trees().items():
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr":
                    self.fail(f"{name}:{node.lineno} contains forbidden setattr() call")

    def test_zero_methodtype_or_types_import(self):
        for name, tree in self._trees().items():
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "types", f"{name}:{node.lineno} imports types")
                elif isinstance(node, ast.ImportFrom) and node.module == "types":
                    self.fail(f"{name}:{node.lineno} imports from types")
                elif isinstance(node, ast.Attribute) and node.attr == "MethodType":
                    self.fail(f"{name}:{node.lineno} references MethodType")
                elif isinstance(node, ast.Name) and node.id == "MethodType":
                    self.fail(f"{name}:{node.lineno} references MethodType")

    def test_zero_install_hooks(self):
        for name, tree in self._trees().items():
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in ("install", "_install"):
                    self.fail(f"{name}:{node.lineno} defines forbidden {node.name}() hook")
                if isinstance(node, ast.Call):
                    fn = node.func
                    if isinstance(fn, ast.Attribute) and fn.attr in ("install", "_install"):
                        self.fail(f"{name}:{node.lineno} calls forbidden .{fn.attr}()")
                    if isinstance(fn, ast.Name) and fn.id in ("install", "_install"):
                        self.fail(f"{name}:{node.lineno} calls forbidden {fn.id}()")

    def test_zero_class_method_overwrites_or_copyedit_hooks(self):
        forbidden_attrs = {"reset", "truncate", "spec_step", "_copyedit_hooks"}
        for name, tree in self._trees().items():
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for tgt in node.targets:
                        elts = tgt.elts if isinstance(tgt, (ast.Tuple, ast.List)) else [tgt]
                        for el in elts:
                            if isinstance(el, ast.Attribute) and el.attr in forbidden_attrs:
                                self.fail(f"{name}:{node.lineno} assigns forbidden attribute .{el.attr}")
                if isinstance(node, ast.Attribute) and node.attr == "_copyedit_hooks":
                    self.fail(f"{name}:{node.lineno} references _copyedit_hooks")

    def test_no_type_self_spec_step_bypass(self):
        tree = self._trees()["_ink2_copyedit.py"]
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "spec_step":
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "type"
                ):
                    self.fail(f"_ink2_copyedit.py:{node.lineno} uses type(self).spec_step MRO bypass")


class Ink2NativeMroTests(unittest.TestCase):
    """Runtime assertions for normal MRO, removed install hooks, and duck-type contracts."""

    def test_mixin_inheritance_and_no_install_symbols(self):
        Ink2Native = native_mod.Ink2Native
        self.assertIn(drafter_mod._Ink2DrafterMixin, Ink2Native.__mro__)
        self.assertFalse(hasattr(drafter_mod, "install"))
        self.assertFalse(hasattr(gov, "install"))
        self.assertFalse(hasattr(ce, "_install"))
        self.assertFalse(hasattr(Ink2Native, "_copyedit_hooks"))
        for method_name in EXPECTED_DRAFTER_METHODS:
            self.assertTrue(callable(getattr(Ink2Native, method_name, None)), f"missing {method_name}")
        # Keep _ink2_native.ink2_ckpt contract intact
        self.assertTrue(hasattr(native_mod.ink2_ckpt, "Checkpoint"))

    def test_new_and_init_copy_controller_default(self):
        raw = native_mod.Ink2Native.__new__(native_mod.Ink2Native)
        self.assertIsNone(raw._copy_controller)
        inst = native_mod.Ink2Native()
        self.assertIsNone(inst._copy_controller)
        self.assertNotIn("spec_step", inst.__dict__)

    def test_standin_class_normal_mro(self):
        StandIn = standin_class(native_mod.Ink2Native)
        self.assertEqual(StandIn.__mro__[:3], (StandIn, native_mod.Ink2Native, drafter_mod._Ink2DrafterMixin))
        inst = StandIn()
        self.assertIsNone(inst._copy_controller)
        self.assertFalse(inst.draft_loaded())
        self.assertEqual(inst.draft_gov(), "cut")
        self.assertEqual(inst.draft_attn_sk(), 0)
        # standin_class overrides spec_step cleanly through MRO
        self.assertIs(StandIn.spec_step, StandIn.__dict__["spec_step"])
        self.assertIsNot(StandIn.spec_step, native_mod.Ink2Native.spec_step)

    def test_top_level_spec_step_duck_typed(self):
        called = []

        class DuckDrafter:
            _d_mode = "on"
            _d_depth = 5
            _cut = None
            max_step_rows = 8
            rollback = 3
            h = 1
            vocab = 16
            device_greedy = False
            _sstats = None

            def draft_loaded(self):
                return True

            def position(self):
                return 6

            def lib_max_positions(self):
                return 1024

            def spec_stats(self, reset=False):
                return drafter_mod.spec_stats(self, reset=reset)

            def _check(self, rc, name):
                pass

            class lib:
                @staticmethod
                def ink2_spec_pass(h, anchor, depth, drafts, top, greedy):
                    called.append((anchor, depth))
                    top[0] = 7
                    return 0

        d = DuckDrafter()
        d._gov = SimpleNamespace(update_plain=lambda *a: None, update_spec=lambda *a: None, t_draft={i: 0.0 for i in range(8)})
        d._cgov = SimpleNamespace(update_plain=lambda *a: None, update_spec=lambda *a: None)
        d.seen_ids = [1] * 6
        d.num_seen = 6
        acc, nxt, lg = drafter_mod.spec_step(d, 4)
        self.assertEqual((acc, nxt, lg), ([], 7, None))
        self.assertEqual(called, [(4, 3)])


class GovernorInitTests(unittest.TestCase):
    """Layer 2: explicit HybridGovernor + attn_sk initialization without ydg.install."""

    def test_after_load_explicit_fast_governor_and_draft_fast_compat(self):
        # 1. Default (draft_fast unset, fast_governor=None) -> CutGovernor, attn_sk=0
        a = _TestInk2Native(lambda seq: 1)
        drafter_mod._draft_after_load(a, "dummy.safetensors", calibrate=False, cut=None)
        self.assertEqual(a.draft_gov(), "cut")
        self.assertIsInstance(a._cgov, drafter_mod.CutGovernor)
        self.assertEqual(a.draft_attn_sk(), 0)
        self.assertEqual(a.draft_set_calls, [])

        # 2. Legacy draft_fast=True attribute -> HybridGovernor, attn_sk=1
        b = _TestInk2Native(lambda seq: 1)
        b.draft_fast = True
        drafter_mod._draft_after_load(b, "dummy.safetensors", calibrate=False, cut=None)
        self.assertEqual(b.draft_gov(), "hyb")
        self.assertIsInstance(b._cgov, gov.HybridGovernor)
        self.assertEqual(b.draft_attn_sk(), 1)
        self.assertEqual(b.draft_set_calls, [("attn_sk", 1)])

        # 3. Explicit fast_governor=True without draft_fast attribute -> HybridGovernor, attn_sk=1
        c = _TestInk2Native(lambda seq: 1)
        drafter_mod._draft_after_load(c, "dummy.safetensors", calibrate=False, cut=None, fast_governor=True)
        self.assertEqual(c.draft_gov(), "hyb")
        self.assertEqual(c.draft_attn_sk(), 1)

        # 4. Explicit fast_governor=False overrides draft_fast=True -> CutGovernor, attn_sk=0
        d = _TestInk2Native(lambda seq: 1)
        d.draft_fast = True
        drafter_mod._draft_after_load(d, "dummy.safetensors", calibrate=False, cut=None, fast_governor=False)
        self.assertEqual(d.draft_gov(), "cut")
        self.assertEqual(d.draft_attn_sk(), 0)
        self.assertEqual(d.draft_set_calls, [])

    def test_draft_gov_method_kinds_and_validation(self):
        inst = _TestInk2Native(lambda seq: 1)
        self.assertEqual(inst.draft_gov("pos"), "pos")
        self.assertIsInstance(inst._cgov, gov.PosCutGovernor)
        self.assertEqual(inst.draft_gov("hyb"), "hyb")
        self.assertIsInstance(inst._cgov, gov.HybridGovernor)
        self.assertEqual(inst.draft_gov("cut"), "cut")
        self.assertIsInstance(inst._cgov, drafter_mod.CutGovernor)
        with self.assertRaises(ValueError):
            inst.draft_gov("unknown")

    def test_compat_functions_on_simplenamespace(self):
        calls = []
        ns = SimpleNamespace(draft_set=lambda n, v: calls.append((n, v)), position=lambda: 0, draft_fast=True)
        gov.after_load(ns)
        self.assertEqual(calls, [("attn_sk", 1)])
        self.assertEqual(gov.draft_gov(ns), "hyb")
        self.assertEqual(gov.draft_attn_sk(ns), 1)


class CopyEditIsolationTests(unittest.TestCase):
    """Layer 3: per-instance CopyEditController isolation without class/method mutation."""

    @staticmethod
    def _echo_rule(pattern):
        """Predict next token following `pattern` whenever the last 4 tokens match an earlier slice."""
        pat = list(pattern)

        def next_tok(seq):
            # Look for the last 4 tokens in `pat` and return the token that followed them.
            if len(seq) >= 4:
                tail = seq[-4:]
                for i in range(len(pat) - 4):
                    if pat[i:i + 4] == tail:
                        return pat[i + 4]
            return 60

        return next_tok

    def test_two_instances_isolated_and_class_unmutated(self):
        pattern = list(range(10, 42))  # 32 unique tokens: 10..41
        rule = self._echo_rule(pattern)
        a = _TestInk2Native(rule)
        b = _TestInk2Native(rule)

        orig_sub_reset = _TestInk2Native.reset
        orig_sub_truncate = _TestInk2Native.truncate
        orig_sub_spec_step = _TestInk2Native.spec_step
        orig_base_reset = native_mod.Ink2Native.reset
        orig_base_truncate = native_mod.Ink2Native.truncate
        orig_base_spec_step = native_mod.Ink2Native.spec_step

        # Enable copy-edit ONLY on instance `a`
        info = ce.enable(a, "auto", min_match=4)
        self.assertEqual(info["mode"], "auto")
        self.assertIsInstance(a._copy_controller, ce.CopyEditController)
        self.assertIsNone(b._copy_controller)

        # Class and instance dicts must remain completely unpatched
        self.assertIs(_TestInk2Native.reset, orig_sub_reset)
        self.assertIs(_TestInk2Native.truncate, orig_sub_truncate)
        self.assertIs(_TestInk2Native.spec_step, orig_sub_spec_step)
        self.assertIs(native_mod.Ink2Native.reset, orig_base_reset)
        self.assertIs(native_mod.Ink2Native.truncate, orig_base_truncate)
        self.assertIs(native_mod.Ink2Native.spec_step, orig_base_spec_step)
        self.assertFalse(hasattr(native_mod.Ink2Native, "_copyedit_hooks"))
        self.assertFalse(hasattr(_TestInk2Native, "_copyedit_hooks"))
        self.assertNotIn("spec_step", a.__dict__)
        self.assertNotIn("spec_step", b.__dict__)

        # Feed identical prompts ending with the start of `pattern` (a 16-token repeat -> LONG_MATCH copy pass)
        prompt = pattern + [55, 56] + pattern[:15]
        a.feed_many(prompt)
        b.feed_many(prompt)
        anchor = pattern[15]  # completes 16-token match pattern[0..15]

        # Instance A takes a copy pass via step_many
        acc_a, nxt_a, lg_a = a.spec_step(anchor)
        self.assertIsNone(lg_a)
        self.assertGreater(len(acc_a), 0)
        self.assertEqual(acc_a, pattern[16:16 + len(acc_a)])
        self.assertEqual(nxt_a, pattern[16 + len(acc_a)])
        self.assertEqual(len(a.lib.step_many_calls), 1)
        st_a = ce.stats(a)
        self.assertEqual(st_a["copy_passes"], 1)
        self.assertEqual(st_a["long_copy_passes"], 1)
        self.assertEqual(st_a["copy_accepted"], len(acc_a))

        # Instance B is completely unaffected: plain step only, zero copy stats
        acc_b, nxt_b, lg_b = b.spec_step(anchor)
        self.assertEqual((acc_b, nxt_b, lg_b), ([], pattern[16], None))
        self.assertEqual(b.lib.step_many_calls, [])
        self.assertEqual(len(b.lib.step_calls), 1)
        self.assertEqual(ce.stats(b), {})

        # want_logits=True on A bypasses copy controller and returns float32 logits
        acc_w, nxt_w, lg_w = a.spec_step(nxt_a, want_logits=True)
        self.assertEqual(acc_w, [])
        self.assertIsNotNone(lg_w)
        self.assertEqual(lg_w.shape, (a.vocab,))

        # Truncate and reset on A synchronize A's controller only (enable B too to verify isolation)
        ce.enable(b, "auto", min_match=4)
        b.spec_step(nxt_b)
        self.assertGreater(b._copy_controller.ix.upto, 0)
        b_upto_before = b._copy_controller.ix.upto

        # Truncate A back inside already-indexed tokens
        a_before = a.num_seen
        a.truncate(20)
        self.assertEqual(a.num_seen, 20)
        self.assertEqual(len(a.seen_ids), 20)
        self.assertLessEqual(a._copy_controller.ix.upto, 20)
        self.assertEqual(b._copy_controller.ix.upto, b_upto_before)
        self.assertGreater(a_before, 20)

        # Reset A clears A's index/cursor while leaving B untouched
        a.reset()
        self.assertEqual(a.num_seen, 0)
        self.assertEqual(a.seen_ids, [])
        self.assertEqual(a._copy_controller.ix.upto, 0)
        self.assertEqual(a._copy_controller.ix.grams, {})
        self.assertEqual(a._copy_controller.cur, -1)
        self.assertEqual(b._copy_controller.ix.upto, b_upto_before)

        # Disable A cleanly restores copy-off behavior
        self.assertEqual(ce.disable(a), {"mode": "off"})
        self.assertIsNone(a._copy_controller)
        self.assertEqual(ce.stats(a), {})
        self.assertIsNotNone(b._copy_controller)

        # Ink2Native.enable_copy convenience method works on instance only
        res = a.enable_copy("auto", min_match=6)
        self.assertEqual(res["mode"], "auto")
        self.assertEqual(res["min_match"], 6)
        self.assertIsInstance(a._copy_controller, ce.CopyEditController)
        self.assertEqual(a.enable_copy("off"), {"mode": "off"})
        self.assertIsNone(a._copy_controller)

    def test_sampled_copy_pass_and_partial_accept_truncate(self):
        pattern = list(range(10, 42))
        rule = self._echo_rule(pattern)
        a = _TestInk2Native(rule)
        ce.enable(a, "auto", min_match=4)
        prompt = pattern + [55, 56] + pattern[:15]
        a.feed_many(prompt)
        anchor = pattern[15]

        # Force sampling to agree with first 2 proposed tokens and diverge on the 3rd
        draws = [pattern[16], pattern[17], 61]
        idx = [0]

        def pick(logits):
            self.assertEqual(logits.shape, (a.vocab,))
            v = draws[idx[0]]
            idx[0] += 1
            return v

        f_before = len(a.seen_ids)
        acc, nxt, lg = a.spec_step(anchor, pick=pick)
        self.assertIsNone(lg)
        self.assertEqual(acc, [pattern[16], pattern[17]])
        self.assertEqual(nxt, 61)
        # Rejected suffix was truncated back to f_before + 1 (anchor) + 2 (accepted)
        self.assertEqual(a.num_seen, f_before + 3)
        self.assertEqual(len(a.seen_ids), f_before + 3)
        st = ce.stats(a)
        self.assertEqual(st["sampled_copy_passes"], 1)
        self.assertEqual(st["sampled_copy_accepted"], 2)

    def test_calibrate_and_simplenamespace_graceful_handling(self):
        a = _TestInk2Native(lambda seq: 1)
        ce.enable(a, "auto", min_match=4)
        a.feed_many([1, 2, 3, 4])
        out = ce.calibrate(a, reps=1)
        self.assertTrue(out)
        self.assertFalse(hasattr(a, "_copy_maxpos"))
        self.assertEqual(a.position(), 4)

        # Graceful handling on SimpleNamespace fakes without mutating SimpleNamespace class
        ns_off = SimpleNamespace()
        self.assertEqual(ce.enable(ns_off, "off"), {"mode": "off"})
        self.assertEqual(ce.disable(ns_off), {"mode": "off"})
        self.assertEqual(ce.stats(ns_off), {})
        self.assertFalse(hasattr(SimpleNamespace, "_copyedit_hooks"))

        ns_old = SimpleNamespace(abi=1, max_step_rows=1)
        with self.assertRaises(RuntimeError):
            ce.enable(ns_old, "auto")

        ns_ok = SimpleNamespace(abi=2, max_step_rows=16, rollback=16, lib_max_positions=lambda: 2048)
        st = ce.enable(ns_ok, "auto", min_match=8)
        self.assertEqual(st["mode"], "auto")
        self.assertIsInstance(ns_ok._copy_controller, ce.CopyEditController)
        self.assertNotIn("spec_step", ns_ok.__dict__)
        self.assertEqual(ce.disable(ns_ok), {"mode": "off"})
        self.assertIsNone(ns_ok._copy_controller)


if __name__ == "__main__":
    unittest.main()
