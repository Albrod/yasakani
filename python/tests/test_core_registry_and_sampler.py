# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU unit tests for yasakani.core foundations: types, registry, sampler, image cache, and draft policies."""
from __future__ import annotations

import contextlib
from dataclasses import fields as dc_fields
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from yasakani import chat as ychat
from yasakani import inkling2 as yink
from yasakani import qwen4_runner as yqrun
from yasakani import core as ycore
from yasakani.core.adapter import (
    BatchGenResult,
    DraftBurst,
    EngineAdapter,
    EngineCaps,
    PrefillResult,
)
from yasakani.core.dialect import (
    ModelDialect,
    OutputStreamProto,
    PreparedTurn,
    TokenConstraint,
)
from yasakani.core.draft_policy import (
    AUTO_DRAFT_MIN_BASELINE_MS,
    AUTO_DRAFT_MIN_MEASURED_PASSES,
    AUTO_DRAFT_SLOWDOWN_RATIO,
    AUTO_DRAFT_UNWARMED_PROBE_MS,
    AUTO_DRAFT_UNWARMED_PROBE_STEPS,
    AdaptiveCostDraftPolicy,
    DraftDecision,
    DraftPolicy,
    NativeBatchDraftPolicy,
    NullDraftPolicy,
)
from yasakani.core.image_cache import CachedVisualEntry, UnifiedImageCache
from yasakani.core.registry import (
    REGISTRY,
    MemoryProfileHooks,
    ModelCaps,
    ModelDetection,
    ModelRegistry,
    ModelSpec,
)
from yasakani.core.sampler import AllowSet, SamplingConfig, UnifiedSampler
from yasakani.core.types import (
    ChatParams,
    ContextLengthError,
    RequestError,
    StopFilter,
    Usage,
    context_length_error,
)


class _VirtualClock:
    """Deterministic monotonic virtual clock (seconds) for cost-model tests."""

    def __init__(self, start_s: float = 100.0) -> None:
        self.now = float(start_s)

    def advance_ms(self, ms: float) -> None:
        self.now += float(ms) / 1000.0

    def __call__(self) -> float:
        return self.now


def _build_standard_test_registry() -> ModelRegistry:
    """Populate an isolated ModelRegistry with the 5 standard priority-ordered specs."""
    reg = ModelRegistry()
    reg.register(
        ModelSpec(
            name="inkling2",
            priority=10,
            arch_aliases=("inkling2",),
            caps=ModelCaps(supports_response_format=False, supports_suppress=False, supports_copy_edit=True, keep_tool_ids=True),
            context_margin=16,
        )
    )
    reg.register(
        ModelSpec(
            name="qwen4",
            priority=20,
            arch_aliases=("qwen4_moe",),
            hf_model_types=("qwen4_moe", "qwen4_moe_text"),
            container_magics=(b"YQK4", b"YQ4\x00"),
            caps=ModelCaps(supports_vision=True, supports_steer=True, supports_loop_adapter=True, keep_tool_ids=True, full_vocab_sampling=True),
        )
    )
    reg.register(
        ModelSpec(
            name="gemma4",
            priority=30,
            arch_aliases=("gemma4",),
            caps=ModelCaps(supports_wide_check=True),
        )
    )
    reg.register(
        ModelSpec(
            name="qwen38",
            priority=40,
            arch_aliases=("qwen35", "qwen38"),
            caps=ModelCaps(supports_vision=True, supports_parallel=True, supports_loop_adapter=True, supports_yarn2=True, supports_wide_check=True),
        )
    )
    reg.register(
        ModelSpec(
            name="inkling2_hf",
            priority=70,
            arch_aliases=(),
            hf_model_types=("inkling2_loop", "inkling2_loop_text"),
            require_no_manifest_for_hf=True,
            requires_opt_in_flag="allow_hf_inkling2",
            caps=ModelCaps(supports_vision=True, full_vocab_sampling=True),
        )
    )
    return reg


# =====================================================================================================================
# 1. Canonical Types & StopFilter Parity Tests
# =====================================================================================================================
class CoreTypesAndStopFilterTests(unittest.TestCase):
    def test_chat_params_and_usage_exact_schema_parity_with_chat_py(self):
        core_cp = [(f.name, f.default, f.default_factory) for f in dc_fields(ChatParams)]
        chat_cp = [(f.name, f.default, f.default_factory) for f in dc_fields(ychat.ChatParams)]
        self.assertEqual([n for n, _, _ in core_cp], [n for n, _, _ in chat_cp])

        inst_core = ChatParams(messages=[{"role": "user", "content": "hi"}])
        inst_chat = ychat.ChatParams(messages=[{"role": "user", "content": "hi"}])
        for f in dc_fields(ChatParams):
            self.assertEqual(getattr(inst_core, f.name), getattr(inst_chat, f.name), f"ChatParams.{f.name} mismatch")

        core_u = [f.name for f in dc_fields(Usage)]
        chat_u = [f.name for f in dc_fields(ychat.Usage)]
        self.assertEqual(core_u, chat_u)

        u_core = Usage()
        u_chat = ychat.Usage()
        for name in core_u:
            self.assertEqual(getattr(u_core, name), getattr(u_chat, name), f"Usage.{name} mismatch")

    def test_error_types_and_context_length_error_parity(self):
        self.assertTrue(issubclass(RequestError, ValueError))
        self.assertTrue(issubclass(ContextLengthError, RequestError))
        self.assertEqual(ContextLengthError.code, "context_length_exceeded")

        e_core = context_length_error(5000, 4096)
        e_chat = ychat.context_length_error(5000, 4096)
        self.assertIsInstance(e_core, ContextLengthError)
        self.assertEqual(e_core.code, e_chat.code)
        self.assertEqual(str(e_core), str(e_chat))

    def test_stop_filter_exact_parity_across_chunkings_and_tiebreaks(self):
        cases = [
            (["END", "STOP"], "hello EN world END trailing"),
            (["ab", "abc", "bc"], "xxabcyy"),
            (["aaab", "aab"], "aaaaabtail"),
            (["", "###", ""], "line1\n##still\n###cut here"),
            (["\n\n"], "a\nb\n\nc"),
            (["XYZ"], "partial XY"),
            ([], "no stops at all"),
            (["a", "ab"], "zzab"),
        ]
        for stops, text in cases:
            for step in (1, 2, 3, 7, len(text) or 1):
                sf_core = StopFilter(stops)
                sf_chat = ychat.StopFilter(stops)
                out_core, out_chat = [], []
                for i in range(0, len(text), step):
                    chunk = text[i : i + step]
                    c1 = sf_core.push(chunk)
                    c2 = sf_chat.push(chunk)
                    self.assertEqual(c1, c2, (stops, text, step, i))
                    self.assertEqual(sf_core.hit, sf_chat.hit)
                    self.assertEqual(sf_core.hit_sequence, sf_chat.hit_sequence)
                    out_core.append(c1)
                    out_chat.append(c2)
                # Extra push after hit must yield empty string
                self.assertEqual(sf_core.push("extra"), sf_chat.push("extra"))
                out_core.append(sf_core.flush())
                out_chat.append(sf_chat.flush())
                self.assertEqual("".join(out_core), "".join(out_chat))
                self.assertEqual(sf_core.buf, "")
                self.assertEqual(sf_core.hit, sf_chat.hit)
                self.assertEqual(sf_core.hit_sequence, sf_chat.hit_sequence)

    def test_core_package_exports_and_protocol_dataclasses(self):
        self.assertIs(ycore.ChatParams, ChatParams)
        self.assertIs(ycore.Usage, Usage)
        self.assertIs(ycore.StopFilter, StopFilter)
        self.assertIs(ycore.REGISTRY, REGISTRY)
        self.assertIs(ycore.AllowSet, AllowSet)

        tc = TokenConstraint(forced_ids=(1, 2), allow_ids=AllowSet({3, 4}), ban_ids=(5,))
        self.assertEqual(tc.forced_ids, (1, 2))
        self.assertIn(3, tc.allow_ids)

        pt = PreparedTurn(prompt_ids=np.array([1, 2], dtype=np.int32), in_reasoning=True)
        self.assertEqual(pt.start_mode, "default")
        self.assertFalse(pt.g4_can_think)

        caps = EngineCaps(execution_mode="token_step", supports_draft=True, draft_block_size=8)
        self.assertEqual(caps.execution_mode, "token_step")
        self.assertEqual(caps.draft_block_size, 8)

        pr = PrefillResult(first_token=42, cached_tokens=10)
        self.assertEqual(pr.first_token, 42)

        br = BatchGenResult(ids=np.array([1, 2], dtype=np.int32), finish="stop")
        self.assertEqual(br.finish, "stop")

        self.assertTrue(hasattr(ModelDialect, "prepare_turn"))
        self.assertTrue(hasattr(OutputStreamProto, "feed_token"))
        self.assertTrue(hasattr(EngineAdapter, "step_draft"))


# =====================================================================================================================
# 2. ModelRegistry Detection Priority Tests
# =====================================================================================================================
class ModelRegistryTests(unittest.TestCase):
    def test_registration_ordering_and_duplicate_guards(self):
        reg = _build_standard_test_registry()
        self.assertEqual(
            [s.name for s in reg.all_specs()],
            ["inkling2", "qwen4", "gemma4", "qwen38", "inkling2_hf"],
        )
        self.assertEqual(len(reg), 5)
        self.assertIn("qwen4", reg)
        self.assertEqual(reg.get("gemma4").priority, 30)

        with self.assertRaises(ValueError):
            reg.register(ModelSpec(name="qwen4", priority=25))

        updated = ModelSpec(name="qwen4", priority=25, arch_aliases=("qwen4_moe",))
        reg.register(updated, replace=True)
        self.assertEqual(reg.get("qwen4").priority, 25)

        with self.assertRaises(KeyError):
            reg.get("nonexistent")

        self.assertIsNotNone(reg.unregister("gemma4"))
        self.assertNotIn("gemma4", reg)

    def test_manifest_arch_outranks_magic_and_hf_config(self):
        reg = _build_standard_test_registry()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "model"
            root.mkdir()
            # Plant conflicting magic (YQK4) AND conflicting HF config (inkling2_loop), plus manifest arch=gemma4
            (root / "weights.yskn").write_bytes(b"YQK4\x00\x00\x00\x00")
            (root / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8")
            (root / "yasakani.json").write_text(json.dumps({"architecture": "gemma4"}), encoding="utf-8")

            det = reg.detect(root, allow_hf_inkling2=True)
            self.assertIsNotNone(det)
            assert det is not None
            self.assertEqual(det.spec.name, "gemma4")
            self.assertEqual(det.matched_by, "manifest_arch")
            self.assertEqual(det.meta["architecture"], "gemma4")

            # Also supports legacy "arch" alias key and case-insensitivity
            (root / "yasakani.json").write_text(json.dumps({"arch": "QWEN35"}), encoding="utf-8")
            det2 = reg.detect(root)
            self.assertIsNotNone(det2)
            assert det2 is not None
            self.assertEqual(det2.spec.name, "qwen38")
            self.assertEqual(det2.matched_by, "manifest_arch")

    def test_explicit_unknown_manifest_arch_halts_magic_and_hf_fallthrough(self):
        reg = _build_standard_test_registry()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "future_model"
            root.mkdir()
            (root / "yasakani.json").write_text(json.dumps({"architecture": "future_v9"}), encoding="utf-8")
            (root / "weights.yq4").write_bytes(b"YQK4\x01\x02\x03\x04")
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

            # Explicit unknown arch must NOT leak into binary_magic or hf_model_type!
            self.assertIsNone(reg.detect(root, allow_hf_inkling2=True))

    def test_binary_magic_detection_and_non_matching_magics(self):
        reg = _build_standard_test_registry()
        with tempfile.TemporaryDirectory() as td:
            # YQK4 and YQ4\0 match qwen4 even if config.json names inkling2_loop
            for magic, fname in ((b"YQK4", "m.yskn"), (b"YQ4\x00", "m.yq4")):
                d = Path(td) / f"case_{fname}"
                d.mkdir()
                (d / fname).write_bytes(magic + b"\x00" * 12)
                (d / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}), encoding="utf-8")
                det = reg.detect(d, allow_hf_inkling2=True)
                self.assertIsNotNone(det)
                assert det is not None
                self.assertEqual(det.spec.name, "qwen4")
                self.assertEqual(det.matched_by, "binary_magic")

            # Existing YSKN / sidecar magics must NEVER match qwen4
            for bad_magic in (b"YSKN", b"YQD2", b"YQV4", b"PLE8", b"PLE4"):
                d = Path(td) / f"non_{bad_magic.decode('ascii')}"
                d.mkdir()
                (d / "weights.yskn").write_bytes(bad_magic + b"\x00" * 12)
                self.assertIsNone(reg.detect(d))

    def test_hf_config_require_no_manifest_and_opt_in_flag(self):
        reg = _build_standard_test_registry()
        with tempfile.TemporaryDirectory() as td:
            # 1. HF Inkling-2 without yasakani.json
            d_hf = Path(td) / "ink2_hf"
            d_hf.mkdir()
            (d_hf / "config.json").write_text(
                json.dumps({"model_type": "other", "text_config": {"model_type": "inkling2_loop_text"}}),
                encoding="utf-8",
            )
            det_on = reg.detect(d_hf, allow_hf_inkling2=True)
            self.assertIsNotNone(det_on)
            assert det_on is not None
            self.assertEqual(det_on.spec.name, "inkling2_hf")
            self.assertEqual(det_on.matched_by, "hf_model_type")

            # Opt-in disabled -> detect() returns None; detect_or_default() falls back to qwen38
            self.assertIsNone(reg.detect(d_hf, allow_hf_inkling2=False))
            det_fb = reg.detect_or_default(d_hf, allow_hf_inkling2=False)
            self.assertEqual(det_fb.spec.name, "qwen38")
            self.assertEqual(det_fb.matched_by, "legacy_fallback")

            # 2. Presence of yasakani.json (even without architecture) blocks inkling2_hf
            (d_hf / "yasakani.json").write_text(json.dumps({"format_version": 1}), encoding="utf-8")
            self.assertIsNone(reg.detect(d_hf, allow_hf_inkling2=True))
            det_fb2 = reg.detect_or_default(d_hf, allow_hf_inkling2=True)
            self.assertEqual(det_fb2.spec.name, "qwen38")
            self.assertEqual(det_fb2.matched_by, "legacy_fallback")

            # 3. yasakani.json with architecture=inkling2 resolves to inkling2 (manifest_arch)
            (d_hf / "yasakani.json").write_text(json.dumps({"architecture": "inkling2"}), encoding="utf-8")
            det_ink = reg.detect(d_hf, allow_hf_inkling2=True)
            self.assertIsNotNone(det_ink)
            assert det_ink is not None
            self.assertEqual(det_ink.spec.name, "inkling2")
            self.assertEqual(det_ink.matched_by, "manifest_arch")

            # 4. HF Qwen4 config without require_no_manifest_for_hf works even with arch-less manifest
            d_q4 = Path(td) / "q4_hf"
            d_q4.mkdir()
            (d_q4 / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")
            det_q4 = reg.detect(d_q4, allow_hf_inkling2=False)
            self.assertIsNotNone(det_q4)
            assert det_q4 is not None
            self.assertEqual(det_q4.spec.name, "qwen4")
            self.assertEqual(det_q4.matched_by, "hf_model_type")

    def test_broken_config_json_ignored_cleanly_and_falls_back(self):
        reg = _build_standard_test_registry()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "legacy_qwen"
            d.mkdir()
            (d / "config.json").write_text("not json {{{", encoding="utf-8")
            self.assertIsNone(reg.detect(d, allow_hf_inkling2=True))
            det = reg.detect_or_default(d, allow_hf_inkling2=True)
            self.assertEqual(det.spec.name, "qwen38")
            self.assertEqual(det.matched_by, "legacy_fallback")

            # Non-dict JSON in config.json and broken yasakani.json also never raise
            (d / "config.json").write_text("[1, 2, 3]", encoding="utf-8")
            (d / "yasakani.json").write_text("{broken", encoding="utf-8")
            det2 = reg.detect_or_default(d, allow_hf_inkling2=True)
            self.assertEqual(det2.spec.name, "qwen38")
            self.assertEqual(det2.matched_by, "legacy_fallback")

    def test_empty_registry_and_custom_detect_hook_and_opt_in_flags(self):
        empty = ModelRegistry()
        self.assertIsNone(empty.detect(Path(".")))
        with self.assertRaises(LookupError):
            empty.detect_or_default(Path("."))

        reg = ModelRegistry()
        reg.register(
            ModelSpec(
                name="custom_beta",
                priority=15,
                requires_opt_in_flag="allow_custom_beta",
                detect_hook=lambda root, _meta: (root / "BETA.flag").is_file(),
                memory_hooks=MemoryProfileHooks(plan_context=lambda *a: None, kv_bytes_per_token=lambda *a: 64),
            )
        )
        reg.register(ModelSpec(name="base", priority=100, is_legacy_fallback=True))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "BETA.flag").write_text("ok", encoding="utf-8")
            self.assertIsNone(reg.detect(d))
            det = reg.detect(d, opt_in_flags={"allow_custom_beta": True})
            self.assertIsNotNone(det)
            assert det is not None
            self.assertEqual(det.spec.name, "custom_beta")
            self.assertEqual(det.matched_by, "detect_hook")


# =====================================================================================================================
# 3. UnifiedSampler Tests
# =====================================================================================================================
class UnifiedSamplerTests(unittest.TestCase):
    def test_sampling_config_normalization_capped_and_full(self):
        self.assertEqual(
            SamplingConfig(1.0, 1.0, 0, 0.0, 7, top_k_cap=20).normalized().top_k,
            20,
        )
        self.assertEqual(
            SamplingConfig(0.8, 0.9, 50, 0.05, 7, top_k_cap=20).normalized().top_k,
            20,
        )
        self.assertEqual(
            SamplingConfig(0.0, 0.5, 9, 0.1, 7, top_k_cap=20).normalized(),
            SamplingConfig(0.0, 0.95, 20, 0.0, 0, 3, 20),
        )
        self.assertEqual(
            SamplingConfig(1.0, 1.0, 0, 0.0, 7, top_k_cap=None).normalized(),
            SamplingConfig(1.0, 1.0, 0, 0.0, 7, 3, None),
        )
        self.assertEqual(
            SamplingConfig(0.7, 0.9, 50, 0.05, 3, top_k_cap=None).normalized().top_k,
            50,
        )
        self.assertEqual(
            SamplingConfig(0.0, 0.5, 9, 0.0, 3, top_k_cap=None).normalized(),
            SamplingConfig(0.0, 1.0, 1, 0.0, 0, 3, None),
        )
        self.assertEqual(
            SamplingConfig(0.7, 0.9, 50, 0.05, 3, top_k_cap=20).normalized_full().top_k,
            50,
        )

    def test_pcg64_seek_determinism_and_row_picker_in_both_draw_modes(self):
        rng_logits = np.random.default_rng(1234)
        steps_logits = [rng_logits.normal(0.0, 1.5, size=256).astype(np.float32) for _ in range(12)]

        for draw_mode in ("exact_f64", "block_sum"):
            cfg = SamplingConfig(temperature=0.85, top_p=0.92, top_k=40, min_p=0.02, seed=999, top_k_cap=None)
            s_seq = UnifiedSampler(cfg, draw_mode=draw_mode)
            seq_tokens = [s_seq.sample(lg) for lg in steps_logits]

            # Simulate speculative passes with rejected drafts that rewind via seek / make_row_picker
            s_spec = UnifiedSampler(cfg, draw_mode=draw_mode)
            spec_tokens = []
            # Burst 1 starts at k=0, draws 4 rows, only keeps first 2
            p0 = s_spec.make_row_picker(0)
            b0 = [p0(steps_logits[i]) for i in range(4)]
            spec_tokens.extend(b0[:2])
            # Burst 2 rewinds to k=2, draws 5 rows, keeps 3
            p2 = s_spec.make_row_picker(2)
            b2 = [p2(steps_logits[2 + i]) for i in range(5)]
            spec_tokens.extend(b2[:3])
            # Direct out-of-order seek(k) for remaining positions
            for k in reversed(range(5, 12)):
                tok = s_spec.sample(steps_logits[k], seek_pos=k)
                self.assertEqual(tok, seq_tokens[k], (draw_mode, k))
            for k in range(5, 12):
                spec_tokens.append(s_spec.sample(steps_logits[k], seek_pos=k))

            self.assertEqual(spec_tokens, seq_tokens, f"seek determinism mismatch in {draw_mode}")

        with self.assertRaises(ValueError):
            UnifiedSampler(SamplingConfig(seed=1)).seek(-1)

    def test_block_sum_parity_with_inkling2_sampler(self):
        rng_l = np.random.default_rng(77)
        logits_seq = [rng_l.normal(0.0, 2.0, size=2500).astype(np.float32) for _ in range(8)]
        ink_s = yink.Sampler(temperature=0.9, top_p=0.95, top_k=0, min_p=0.01, seed=2026)
        core_s = UnifiedSampler(
            SamplingConfig(temperature=0.9, top_p=0.95, top_k=0, min_p=0.01, seed=2026, top_k_cap=None),
            draw_mode="block_sum",
        )
        ink_out = [ink_s(lg) for lg in logits_seq]
        core_out = [core_s.sample(lg) for lg in logits_seq]
        self.assertEqual(core_out, ink_out)

    def test_allow_set_banned_suppressed_and_conflict_handling(self):
        logits = np.full(64, -10.0, dtype=np.float32)
        logits[3] = 50.0
        logits[7] = 10.0
        logits[12] = 5.0

        greedy = UnifiedSampler(SamplingConfig(temperature=0.0, seed=1))
        stoch = UnifiedSampler(SamplingConfig(temperature=0.8, top_p=0.95, top_k=20, seed=42))

        # AllowSet passed as banned_ids acts as a strict whitelist
        self.assertEqual(greedy.sample(logits, banned_ids=AllowSet({7, 12})), 7)
        for _ in range(25):
            self.assertIn(stoch.sample(logits, banned_ids=AllowSet({7, 12})), (7, 12))

        # Regular list/tuple banned_ids acts as blacklist
        self.assertEqual(greedy.sample(logits, banned_ids=[3]), 7)
        self.assertEqual(greedy.sample(logits, banned_ids=(3, 7)), 12)

        # Non-empty np.ndarray suppressed_ids (no array truth-value ambiguity)
        self.assertEqual(greedy.sample(logits, suppressed_ids=np.array([3, 8], dtype=np.int32)), 7)
        for _ in range(30):
            self.assertNotEqual(stoch.sample(logits, suppressed_ids=np.array([3], dtype=np.int32)), 3)

        # allowed_ids minus suppressed_ids picks unmasked allowed option
        self.assertEqual(greedy.sample(logits, allowed_ids=[3, 7], suppressed_ids=[3]), 7)
        self.assertEqual(greedy.sample(logits, allowed_ids=[3, 7, 12], banned_ids=AllowSet({7, 12})), 7)

        # Constraint conflicts raise ValueError("constraint conflict: ...")
        with self.assertRaisesRegex(ValueError, "constraint conflict"):
            greedy.sample(logits, allowed_ids=[3], suppressed_ids=[3])
        with self.assertRaisesRegex(ValueError, "constraint conflict"):
            stoch.sample(logits, allowed_ids=[3], suppressed_ids=[3])
        with self.assertRaisesRegex(ValueError, "constraint conflict"):
            greedy.sample(logits, allowed_ids=[3, 7], banned_ids=AllowSet({12}))
        with self.assertRaisesRegex(ValueError, "constraint conflict"):
            greedy.sample(logits, banned_ids=AllowSet())
        with self.assertRaisesRegex(ValueError, "constraint conflict"):
            greedy.sample(np.zeros(4, dtype=np.float32), suppressed_ids=[0, 1, 2, 3])

    def test_nan_and_neg_inf_logits_never_pick_suppressed_tokens(self):
        nan_logits = np.full(64, np.nan, dtype=np.float32)
        ninf_logits = np.full(64, -np.inf, dtype=np.float32)
        mixed_logits = np.array([np.nan, -np.inf, 4.0, np.nan, 9.0, 1.0], dtype=np.float32)

        for draw_mode in ("exact_f64", "block_sum"):
            greedy = UnifiedSampler(SamplingConfig(temperature=0.0, seed=1), draw_mode=draw_mode)
            stoch = UnifiedSampler(SamplingConfig(temperature=0.8, top_p=0.95, top_k=20, seed=42), draw_mode=draw_mode)

            self.assertEqual(greedy.sample(nan_logits, suppressed_ids=[0, 1]), 2)
            self.assertEqual(greedy.sample(ninf_logits, suppressed_ids=[0, 1]), 2)
            self.assertEqual(greedy.sample(mixed_logits), 4)
            self.assertEqual(greedy.sample(mixed_logits, suppressed_ids=[4]), 2)

            for _ in range(30):
                self.assertNotIn(stoch.sample(nan_logits, suppressed_ids=[0, 1]), (0, 1))
                self.assertNotIn(stoch.sample(ninf_logits, suppressed_ids=[0, 1]), (0, 1))

    def test_pick_from_greedy_or_logits_fast_path_and_fallbacks(self):
        logits = np.full(64, -5.0, dtype=np.float32)
        logits[3] = 100.0
        logits[9] = 12.0

        def fail_get_logits():
            raise AssertionError("get_logits_fn must not be called on greedy unmasked fast path")

        greedy = UnifiedSampler(SamplingConfig(temperature=0.0, seed=1))
        # Fast path: unmasked greedy_tok returns immediately without touching logits
        self.assertEqual(
            greedy.pick_from_greedy_or_logits(9, fail_get_logits, suppressed_set=frozenset({3})),
            9,
        )
        self.assertEqual(
            greedy.pick_from_greedy_or_logits(9, fail_get_logits, suppressed_arr=np.array([3], dtype=np.int32)),
            9,
        )

        # Suppressed greedy_tok falls back to get_logits_fn and masks token 3
        calls = [0]

        def get_logits():
            calls[0] += 1
            return logits

        self.assertEqual(
            greedy.pick_from_greedy_or_logits(
                3, get_logits, suppressed_set=frozenset({3}), suppressed_arr=np.array([3], dtype=np.int32)
            ),
            9,
        )
        self.assertEqual(calls[0], 1)

        # Stochastic sampling always calls get_logits_fn and obeys suppression
        stoch = UnifiedSampler(SamplingConfig(temperature=0.7, top_p=0.95, top_k=10, seed=7))
        for _ in range(20):
            tok = stoch.pick_from_greedy_or_logits(3, get_logits, suppressed_set=frozenset({3}))
            self.assertNotEqual(tok, 3)

    def test_top_p_min_p_filtering_and_invalid_inputs(self):
        # Craft distribution: token 0 has logit 10 (prob ~0.88), token 1 has logit 8 (prob ~0.12), rest -20 (~0)
        logits = np.full(32, -20.0, dtype=np.float32)
        logits[0] = 10.0
        logits[1] = 8.0
        logits[2] = 5.0  # prob ~0.006

        for draw_mode in ("exact_f64", "block_sum"):
            # min_p=0.2 keeps only token 0 (p0=1.0, p1=exp(-2)~0.135 < 0.2)
            s_minp = UnifiedSampler(
                SamplingConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.2, seed=5, top_k_cap=None),
                draw_mode=draw_mode,
            )
            for _ in range(20):
                self.assertEqual(s_minp.sample(logits), 0)

            # top_p=0.5 keeps only token 0 (cum prob already > 0.5)
            s_topp = UnifiedSampler(
                SamplingConfig(temperature=1.0, top_p=0.5, top_k=0, min_p=0.0, seed=5, top_k_cap=None),
                draw_mode=draw_mode,
            )
            for _ in range(20):
                self.assertEqual(s_topp.sample(logits), 0)

        with self.assertRaises(ValueError):
            UnifiedSampler(SamplingConfig(), draw_mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            UnifiedSampler(SamplingConfig()).sample(np.zeros((2, 2), dtype=np.float32))


# =====================================================================================================================
# 4. UnifiedImageCache Tests
# =====================================================================================================================
class UnifiedImageCacheTests(unittest.TestCase):
    @staticmethod
    def _entry(tokens: int, dim: int = 8, fill: int = 1, *, with_grid: bool = True, with_pos: bool = False) -> CachedVisualEntry:
        feat = np.full((tokens, dim), fill, dtype=np.uint16)
        grid = np.array([1, tokens], dtype=np.int32) if with_grid else None
        pos = np.zeros((3, tokens), dtype=np.int32) if with_pos else None
        return CachedVisualEntry(features=feat, grid=grid, positions=pos)

    def test_lru_eviction_duplicate_replace_and_expected_tokens(self):
        # Each entry: 4*8*2 = 64 bytes (without grid/pos)
        e1 = self._entry(4, dim=8, fill=1, with_grid=False)
        e2 = self._entry(4, dim=8, fill=2, with_grid=False)
        e3 = self._entry(4, dim=8, fill=3, with_grid=False)
        self.assertEqual(e1.nbytes, 64)

        cache = UnifiedImageCache(max_bytes=128)
        self.assertTrue(cache.put("k1", e1))
        self.assertTrue(cache.put("k2", e2))
        self.assertEqual(cache.bytes, 128)
        self.assertEqual(len(cache), 2)

        # Touch k1 so k2 becomes the least-recently-used entry
        hit = cache.get("k1", expected_tokens=4)
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(int(hit.features[0, 0]), 1)

        # expected_tokens mismatch counts as miss
        self.assertIsNone(cache.get("k1", expected_tokens=5))

        # Inserting k3 must evict k2 (LRU), keeping k1 and k3
        self.assertTrue(cache.put("k3", e3))
        self.assertIsNone(cache.get("k2"))
        self.assertIsNotNone(cache.get("k1"))
        self.assertIsNotNone(cache.get("k3"))
        self.assertEqual(cache.stats()["evictions"], 1)

        # Duplicate key update must not leak cache.bytes
        e3_bigger = self._entry(6, dim=8, fill=9, with_grid=False)  # 96 bytes
        self.assertTrue(cache.put("k3", e3_bigger))
        self.assertEqual(cache.bytes, 96)
        self.assertIsNone(cache.get("k1"))  # evicted to make room for 96B entry

        # Oversized entry (> max_bytes) returns False and is not stored
        too_big = self._entry(16, dim=8, fill=4, with_grid=False)  # 256 bytes > 128
        self.assertFalse(cache.put("huge", too_big))
        self.assertIsNone(cache.get("huge"))
        self.assertEqual(cache.bytes, 96)

    def test_fingerprint_invalidation_and_copy_on_put_immutability(self):
        cache = UnifiedImageCache(max_bytes=4096, copy_on_put=True)
        self.assertTrue(cache.set_fingerprint(b"fp-v1"))
        self.assertFalse(cache.set_fingerprint(b"fp-v1"))

        raw = np.ones((3, 4), dtype=np.uint16)
        self.assertTrue(cache.put("img1", CachedVisualEntry(features=raw)))
        raw[:] = 999  # caller mutation must not affect cached copy
        got = cache.get("img1")
        self.assertIsNotNone(got)
        assert got is not None
        self.assertFalse(got.features.flags.writeable)
        self.assertEqual(int(got.features[0, 0]), 1)

        # Changing fingerprint clears memory cache
        self.assertTrue(cache.set_fingerprint(b"fp-v2"))
        self.assertEqual(len(cache), 0)
        self.assertEqual(cache.bytes, 0)
        self.assertIsNone(cache.get("img1"))

    def test_atomic_disk_cache_roundtrip_damage_and_savez_hook(self):
        with tempfile.TemporaryDirectory() as td:
            disk_dir = Path(td) / "vcache"
            entry = self._entry(6, dim=8, fill=7, with_grid=True, with_pos=True)
            key = "a" * 64

            # 1. Custom savez_fn hook is invoked on write
            called = []

            def spy_savez(stream, **kw):
                called.append(sorted(kw.keys()))
                np.savez(stream, **kw)

            c1 = UnifiedImageCache(max_bytes=4096, disk_dir=disk_dir, savez_fn=spy_savez)
            self.assertTrue(c1.put(key, entry, write_disk=True))
            self.assertEqual(called, [["features", "grid", "positions"]])
            self.assertEqual(list(disk_dir.glob("*.tmp")), [])
            self.assertTrue((disk_dir / f"{key}.npz").is_file())

            # 2. Fresh cache reads back from disk cleanly
            c2 = UnifiedImageCache(max_bytes=4096, disk_dir=disk_dir)
            loaded = c2.get(key, expected_tokens=6)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            np.testing.assert_array_equal(loaded.features, entry.features)
            np.testing.assert_array_equal(loaded.grid, entry.grid)
            np.testing.assert_array_equal(loaded.positions, entry.positions)
            self.assertEqual(c2.stats()["disk_hits"], 1)

            # 3. Damaged disk entry is treated as a miss (never raises)
            (disk_dir / f"{key}.npz").write_bytes(b"PK\x03\x04 truncated")
            c3 = UnifiedImageCache(max_bytes=4096, disk_dir=disk_dir)
            self.assertIsNone(c3.get(key))

            # 4. Validator failure on put raises; validator failure on disk read yields miss
            def strict_val(e: CachedVisualEntry) -> None:
                if int(e.features[0, 0]) != 7:
                    raise ValueError("bad marker")

            c_val = UnifiedImageCache(max_bytes=4096, disk_dir=disk_dir, validator=strict_val)
            with self.assertRaisesRegex(ValueError, "bad marker"):
                c_val.put("badkey", self._entry(4, dim=8, fill=2))

            # 5. Failing savez_fn is non-fatal, logs note, and leaves zero files behind
            err_dir = Path(td) / "err_cache"

            def boom_savez(_stream, **_kw):
                raise OSError("disk full")

            c_err = UnifiedImageCache(max_bytes=4096, disk_dir=err_dir, savez_fn=boom_savez)
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                self.assertTrue(c_err.put("k_err", entry, write_disk=True))
            self.assertIn("not written", buf.getvalue())
            self.assertEqual(c_err.stats()["disk_write_errors"], 1)
            self.assertEqual(list(err_dir.iterdir()), [])

            # 6. Keys with Windows-unsafe chars (e.g. "C:\\vision.yskn|digest") round-trip safely on disk
            safe_dir = Path(td) / "unsafe_key_cache"
            raw_key = r"C:\models\q4_vision.yskn|deadbeef"
            c_u1 = UnifiedImageCache(max_bytes=4096, disk_dir=safe_dir)
            self.assertTrue(c_u1.put(raw_key, entry, write_disk=True))
            c_u2 = UnifiedImageCache(max_bytes=4096, disk_dir=safe_dir)
            got_u = c_u2.get(raw_key)
            self.assertIsNotNone(got_u)
            assert got_u is not None
            np.testing.assert_array_equal(got_u.features, entry.features)


# =====================================================================================================================
# 5. DraftPolicy Tests (Null, NativeBatch, AdaptiveCost / Issue #48)
# =====================================================================================================================
class DraftPolicyTests(unittest.TestCase):
    @staticmethod
    def _stub_adapter(*, supports_draft: bool = True, supports_spec_sampling: bool = False, block_size: int = 8):
        caps = EngineCaps(
            execution_mode="token_step",
            supports_draft=supports_draft,
            supports_spec_sampling=supports_spec_sampling,
            draft_block_size=block_size,
        )
        raw = SimpleNamespace()
        return SimpleNamespace(
            caps=caps,
            raw_engine=raw,
            draft_stats_snapshot=lambda: {"draft_mode": "DFlash2"},
        )

    def test_protocol_conformance_and_constants_parity(self):
        self.assertEqual(AUTO_DRAFT_MIN_BASELINE_MS, yqrun.AUTO_DRAFT_MIN_BASELINE_MS)
        self.assertEqual(AUTO_DRAFT_MIN_MEASURED_PASSES, yqrun.AUTO_DRAFT_MIN_MEASURED_PASSES)
        self.assertEqual(AUTO_DRAFT_SLOWDOWN_RATIO, yqrun.AUTO_DRAFT_SLOWDOWN_RATIO)
        self.assertEqual(AUTO_DRAFT_UNWARMED_PROBE_MS, yqrun.AUTO_DRAFT_UNWARMED_PROBE_MS)
        self.assertEqual(AUTO_DRAFT_UNWARMED_PROBE_STEPS, 3)

        p_null = NullDraftPolicy()
        p_native = NativeBatchDraftPolicy()
        p_adapt = AdaptiveCostDraftPolicy()
        for pol in (p_null, p_native, p_adapt):
            self.assertIsInstance(pol, DraftPolicy)

        d_null = p_null.decide(
            pos=0, rem_tokens=32, ctx_rem=512, in_reasoning=False, reasoning_tokens=0,
            thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
        )
        self.assertFalse(d_null.use_draft)
        self.assertIsNone(p_null.telemetry(10, 10))

        p_native.begin_turn(self._stub_adapter(), ChatParams(messages=[]))
        p_native.record_batch_stats(12, 9)
        p_native.on_draft_burst(DraftBurst(emitted=[1, 2], draft_proposed=3, draft_accepted=1), pos=10, was_graph_warm=True, is_probe=False)
        self.assertEqual(p_native.draft_n, 15)
        self.assertEqual(p_native.draft_n_accepted, 10)
        self.assertIsNone(p_native.telemetry(20, 10))

    def test_adaptive_cost_excludes_first_pass_capture_and_keeps_fast_drafter(self):
        clk = _VirtualClock()
        notes: list[str] = []
        pol = AdaptiveCostDraftPolicy("auto", say=notes.append, clock=clk)

        # Warmup with 1st-step capture spike (60 ms) + 3 steady 3.0 ms steps -> baseline == 3.0 ms
        step_latencies = iter([60.0, 3.0, 3.0, 3.0])
        base = pol.warmup_from_steps(lambda: clk.advance_ms(next(step_latencies)), steps=4)
        self.assertAlmostEqual(base or 0.0, 3.0, places=3)
        self.assertAlmostEqual(pol.baseline_step_ms or 0.0, 3.0, places=3)

        adapter = self._stub_adapter(block_size=8)
        pol.begin_turn(adapter, ChatParams(messages=[], temperature=0.0))

        # Pass 1: 140 ms CUDA graph capture (was_graph_warm=False) -> MUST NOT trigger fallback!
        self.assertFalse(pol.spec_graph_warmed)
        pol.on_draft_burst(
            DraftBurst(emitted=[1, 2, 3, 4], draft_proposed=4, draft_accepted=3, elapsed_ms=140.0),
            pos=1, was_graph_warm=False, is_probe=False,
        )
        self.assertTrue(pol.spec_graph_warmed)
        self.assertFalse(pol.auto_spec_disabled)

        # Next 6 warm passes at 4.6 ms for 4 tokens (1.15 ms/tok << 3.0 * 1.15 = 3.45 ms/tok)
        for i in range(6):
            dec = pol.decide(
                pos=5 + 4 * i, rem_tokens=40, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
            )
            self.assertTrue(dec.use_draft)
            self.assertEqual(dec.max_draft, 8)
            pol.on_draft_burst(
                DraftBurst(emitted=[1, 2, 3, 4], draft_proposed=4, draft_accepted=3, elapsed_ms=4.6),
                pos=5 + 4 * i, was_graph_warm=True, is_probe=False,
            )

        self.assertFalse(pol.auto_spec_disabled)
        self.assertEqual(notes, [])
        self.assertEqual(pol.draft_passes, 7)
        self.assertEqual(pol.draft_proposed, 28)
        self.assertEqual(pol.draft_accepted, 21)
        tel = pol.telemetry(total_tokens=29, total_passes=7)
        self.assertIsNotNone(tel)
        assert tel is not None
        self.assertEqual(tel["draft_mode"], "DFlash2")
        self.assertEqual(tel["draft_passes"], 7)
        self.assertNotIn("auto_fallback", tel)

    def test_adaptive_cost_auto_never_disables_on_slow_passes_or_across_turns(self):
        clk = _VirtualClock()
        notes: list[str] = []
        pol = AdaptiveCostDraftPolicy("auto", say=notes.append, clock=clk)
        pol.record_warmup_step_ms(12.0)

        adapter = self._stub_adapter(block_size=8)
        pol.begin_turn(adapter, ChatParams(messages=[], temperature=0.0))

        # Pass 1 (capture spike) + 10 slow warm passes (40 ms/tok >> 12 ms * 1.15) + extreme spike
        pol.on_draft_burst(
            DraftBurst(emitted=[1, 2, 3], draft_proposed=3, draft_accepted=2, elapsed_ms=180.0),
            pos=1, was_graph_warm=False, is_probe=False,
        )
        for i in range(10):
            pol.on_draft_burst(
                DraftBurst(emitted=[1, 2, 3], draft_proposed=3, draft_accepted=2, elapsed_ms=120.0),
                pos=4 + 3 * i, was_graph_warm=True, is_probe=False,
            )
            self.assertFalse(pol.auto_spec_disabled)
            self.assertFalse(pol.is_probing)
        # Simulated mid-session CUDA graph re-capture / PLE_MMAP stall spike (1500 ms)
        pol.on_draft_burst(
            DraftBurst(emitted=[1], draft_proposed=8, draft_accepted=0, elapsed_ms=1500.0),
            pos=40, was_graph_warm=False, is_probe=False,
        )

        self.assertFalse(pol.auto_spec_disabled)
        # Setter retained for compatibility, never flips auto_spec_disabled to True
        pol.auto_spec_disabled = True
        self.assertFalse(pol.auto_spec_disabled)
        self.assertEqual(notes, [])

        dec_after = pol.decide(
            pos=41, rem_tokens=30, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
            thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
        )
        self.assertTrue(dec_after.use_draft)
        self.assertEqual(dec_after.max_draft, 8)
        self.assertFalse(dec_after.is_probe)
        self.assertEqual(dec_after.reason, "ok")

        self.assertEqual(pol.draft_passes, 12)
        self.assertEqual(pol.draft_proposed, 11 * 3 + 8)
        self.assertEqual(pol.draft_accepted, 11 * 2)
        tel1 = pol.telemetry(total_tokens=45, total_passes=12)
        self.assertIsNotNone(tel1)
        assert tel1 is not None
        self.assertEqual(tel1["draft_mode"], "DFlash2")
        self.assertEqual(tel1["draft_passes"], 12)
        self.assertNotIn("auto_fallback", tel1)

        # Engine reset + Turn 2 stays enabled, counters reset cleanly on begin_turn
        pol.on_reset()
        pol.begin_turn(adapter, ChatParams(messages=[], temperature=0.0))
        self.assertEqual(pol.draft_passes, 0)
        self.assertEqual(pol.draft_proposed, 0)
        self.assertEqual(pol.draft_accepted, 0)
        self.assertIsNone(pol.telemetry(total_tokens=0, total_passes=0))
        dec_turn2 = pol.decide(
            pos=1, rem_tokens=40, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
            thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
        )
        self.assertTrue(dec_turn2.use_draft)
        self.assertFalse(pol.auto_spec_disabled)
        self.assertEqual(notes, [])

    def test_adaptive_cost_unwarmed_never_probes_or_disables_on_slow_passes(self):
        # Unwarmed session (baseline_step_ms is None) with slow passes (>= 25 ms/tok) never enters T=1 probe
        clk = _VirtualClock()
        notes: list[str] = []
        pol = AdaptiveCostDraftPolicy("auto", say=notes.append, clock=clk)
        self.assertIsNone(pol.baseline_step_ms)
        pol.begin_turn(self._stub_adapter(block_size=8), ChatParams(messages=[], temperature=0.0))

        pol.on_draft_burst(DraftBurst(emitted=[1, 2, 3], elapsed_ms=150.0), pos=1, was_graph_warm=False, is_probe=False)
        for i in range(8):
            pol.on_draft_burst(
                DraftBurst(emitted=[1, 2, 3], draft_proposed=3, draft_accepted=2, elapsed_ms=120.0),
                pos=4 + 3 * i, was_graph_warm=True, is_probe=False,
            )

        self.assertFalse(pol.is_probing)
        self.assertFalse(pol.auto_spec_disabled)
        self.assertIsNone(pol.baseline_step_ms)
        dec = pol.decide(
            pos=30, rem_tokens=30, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
            thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
        )
        self.assertTrue(dec.use_draft)
        self.assertFalse(dec.is_probe)
        self.assertEqual(dec.reason, "ok")

        # Calling on_plain_step is a safe no-op and never modifies baseline or disables drafting
        pol.on_plain_step(12.0, pos=31)
        self.assertFalse(pol.is_probing)
        self.assertFalse(pol.auto_spec_disabled)
        self.assertIsNone(pol.baseline_step_ms)
        self.assertEqual(notes, [])

    def test_adaptive_cost_modes_on_off_and_step_guards(self):
        # Both mode="auto" and mode="on" keep drafting enabled on slow passes and enforce all exact guards
        for mode in ("auto", "on"):
            pol = AdaptiveCostDraftPolicy(mode)
            pol.record_warmup_step_ms(10.0)
            pol.begin_turn(self._stub_adapter(block_size=8), ChatParams(messages=[], temperature=0.0))
            pol.on_draft_burst(DraftBurst(emitted=[1, 2], elapsed_ms=200.0), pos=1, was_graph_warm=False, is_probe=False)
            for i in range(6):
                pol.on_draft_burst(
                    DraftBurst(emitted=[1, 2], elapsed_ms=200.0), pos=3 + 2 * i, was_graph_warm=True, is_probe=False,
                )
            self.assertFalse(pol.auto_spec_disabled)
            self.assertTrue(
                pol.decide(
                    pos=20, rem_tokens=20, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                    thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
                ).use_draft
            )

            # Exact correctness guards: constraint, forced, thinking_budget proximity,
            # temperature>0 without spec_sampling, rem_tokens/ctx_rem < 2
            d_con = pol.decide(
                pos=20, rem_tokens=20, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=True, has_forced=False, temperature=0.0,
            )
            self.assertFalse(d_con.use_draft)
            self.assertEqual(d_con.reason, "constrained")

            d_frc = pol.decide(
                pos=20, rem_tokens=20, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=False, has_forced=True, temperature=0.0,
            )
            self.assertFalse(d_frc.use_draft)
            self.assertEqual(d_frc.reason, "forced")

            d_tb = pol.decide(
                pos=20, rem_tokens=20, ctx_rem=500, in_reasoning=True, reasoning_tokens=15,
                thinking_budget=20, has_constraint=False, has_forced=False, temperature=0.0,
            )
            self.assertFalse(d_tb.use_draft)
            self.assertEqual(d_tb.reason, "thinking_budget_near")

            d_st = pol.decide(
                pos=20, rem_tokens=20, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.7,
            )
            self.assertFalse(d_st.use_draft)
            self.assertEqual(d_st.reason, "stochastic_unsupported")

            d_rem = pol.decide(
                pos=20, rem_tokens=1, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
            )
            self.assertFalse(d_rem.use_draft)
            self.assertEqual(d_rem.reason, "near_limit")

            d_ctx = pol.decide(
                pos=20, rem_tokens=20, ctx_rem=1, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
            )
            self.assertFalse(d_ctx.use_draft)
            self.assertEqual(d_ctx.reason, "near_limit")

        # When supports_spec_sampling=True, temperature > 0 keeps drafting active even under slow passes
        pol_stoch = AdaptiveCostDraftPolicy("auto")
        pol_stoch.begin_turn(
            self._stub_adapter(block_size=8, supports_spec_sampling=True),
            ChatParams(messages=[], temperature=0.7),
        )
        for i in range(6):
            pol_stoch.on_draft_burst(
                DraftBurst(emitted=[1, 2], elapsed_ms=300.0), pos=1 + 2 * i, was_graph_warm=(i > 0), is_probe=False,
            )
        self.assertFalse(pol_stoch.auto_spec_disabled)
        self.assertTrue(
            pol_stoch.decide(
                pos=20, rem_tokens=20, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.7,
            ).use_draft
        )

        # supports_draft=False disables drafting via unsupported guard
        pol_unsup = AdaptiveCostDraftPolicy("auto")
        pol_unsup.begin_turn(self._stub_adapter(supports_draft=False, block_size=8), ChatParams(messages=[]))
        d_unsup = pol_unsup.decide(
            pos=1, rem_tokens=20, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
            thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
        )
        self.assertFalse(d_unsup.use_draft)
        self.assertEqual(d_unsup.reason, "unsupported")

        # mode="off" never drafts
        pol_off = AdaptiveCostDraftPolicy("off")
        pol_off.begin_turn(self._stub_adapter(block_size=8), ChatParams(messages=[], temperature=0.0))
        d_off = pol_off.decide(
            pos=1, rem_tokens=20, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
            thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
        )
        self.assertFalse(d_off.use_draft)
        self.assertEqual(d_off.reason, "mode_off")
        self.assertIsNone(pol_off.telemetry(20, 20))

    def test_adaptive_cost_subms_baseline_and_multi_turn_never_disable(self):
        # 1. Sub-millisecond mock engine baseline (< 1.0 ms) is ignored
        pol_mock = AdaptiveCostDraftPolicy("auto")
        pol_mock.record_warmup_step_ms(0.2)
        self.assertIsNone(pol_mock.baseline_step_ms)

        # 2. Multi-turn slow passes (including long-context pos and re-captures) NEVER disable drafting
        notes: list[str] = []
        adapter = self._stub_adapter(block_size=8)
        pol_mt = AdaptiveCostDraftPolicy("auto", say=notes.append)
        pol_mt.record_warmup_step_ms(10.0)
        for turn in range(3):
            pol_mt.begin_turn(adapter, ChatParams(messages=[], temperature=0.0))
            pol_mt.on_draft_burst(
                DraftBurst(emitted=[1, 2], draft_proposed=8, draft_accepted=1, elapsed_ms=300.0),
                pos=65536 * turn + 1, was_graph_warm=False, is_probe=False,
            )
            for i in range(5):
                pol_mt.on_draft_burst(
                    DraftBurst(emitted=[1, 2], draft_proposed=8, draft_accepted=1, elapsed_ms=150.0),
                    pos=65536 * turn + 3 + 2 * i, was_graph_warm=True, is_probe=False,
                )
            self.assertFalse(pol_mt.auto_spec_disabled)
            dec = pol_mt.decide(
                pos=65536 * turn + 20, rem_tokens=32, ctx_rem=500, in_reasoning=False, reasoning_tokens=0,
                thinking_budget=0, has_constraint=False, has_forced=False, temperature=0.0,
            )
            self.assertTrue(dec.use_draft)
            tel = pol_mt.telemetry(total_tokens=12, total_passes=6)
            self.assertIsNotNone(tel)
            assert tel is not None
            self.assertNotIn("auto_fallback", tel)
            self.assertEqual(tel["draft_passes"], 6)
        self.assertEqual(notes, [])


if __name__ == "__main__":
    unittest.main()
