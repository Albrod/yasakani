# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for the single-source-of-truth models_catalog.json/.py."""
from __future__ import annotations

import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

from yasakani import gpu as G
from yasakani import loop_adapter as LA
from yasakani import models_catalog as MC
from yasakani import qwen4_gpu_plan as Q4

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"
CHAT_HTML_PATH = REPO_ROOT / "quickstart" / "chat.html"
HARNESS_PATH = REPO_ROOT / "harness" / "harness_files" / "harness.py"


def _load_module(path: Path, name: str):
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestModelsCatalogCore(unittest.TestCase):
    def test_schema_limits_and_load_isolation(self):
        cat1 = MC.load_catalog()
        cat2 = MC.load_catalog()
        self.assertEqual(cat1["schema_version"], 1)
        self.assertEqual(cat1["limits"]["http_max_body_bytes"], 67_108_864)
        self.assertEqual(cat1["limits"]["start_file_max_bytes"], 4 << 20)
        self.assertEqual(cat1["limits"]["start_zip_max_bytes"], 16 << 20)
        self.assertEqual(cat1["gpu_rules"]["default_ram_avail_ratio"], 0.78)
        self.assertIn([12, 1], cat1["gpu_rules"]["fast_auto_caps"])
        # Mutating returned dict does not poison subsequent loads
        cat1["limits"]["http_max_body_bytes"] = 0
        self.assertEqual(cat2["limits"]["http_max_body_bytes"], 67_108_864)
        self.assertEqual(MC.load_catalog()["limits"]["http_max_body_bytes"], 67_108_864)

    def test_family_specs_and_aliases(self):
        for canonical in ("qwen35", "gemma4", "inkling2", "qwen4"):
            spec = MC.get_family(canonical)
            self.assertIsInstance(spec, MC.FamilySpec)
            self.assertGreater(spec.kv_bytes_per_tok, 0)
            self.assertGreater(spec.overhead_mib, 0)
            self.assertGreater(spec.default_context, 0)
            self.assertGreaterEqual(spec.max_context, spec.default_context)

        self.assertEqual(MC.get_family("qwen3_5"), MC.get_family("qwen35"))
        self.assertEqual(MC.get_family("qwen38"), MC.get_family("qwen35"))
        self.assertEqual(MC.get_family("qwen4_moe"), MC.get_family("qwen4"))
        self.assertEqual(MC.get_family("qwen4_moe_text"), MC.get_family("qwen4"))
        self.assertEqual(MC.get_family("inkling2_hf"), MC.get_family("inkling2"))

        self.assertTrue(MC.get_family("qwen35").supports_loop)
        self.assertTrue(MC.get_family("qwen4").supports_loop)
        self.assertFalse(MC.get_family("gemma4").supports_loop)
        self.assertFalse(MC.get_family("inkling2").supports_loop)
        self.assertEqual(MC.get_family("qwen4").sampling_defaults["temperature"], 0.0)
        self.assertEqual(MC.get_family("qwen35").sampling_defaults["temperature"], 1.0)
        self.assertEqual(MC.get_family("gemma4").sampling_defaults["top_k"], 64.0)

        with self.assertRaises(KeyError):
            MC.get_family("nonexistent_family")

    def test_model_entries_and_listing(self):
        all_models = MC.list_models()
        self.assertEqual(len(all_models), 10)
        self.assertEqual(
            tuple(m.key for m in all_models),
            (
                "quality",
                "speed",
                "max",
                "light",
                "inkling2",
                "gemma4",
                "qwen4-35b-a3b-max-quality-32gb",
                "qwen4-35b-a3b-quality-24gb",
                "qwen4-35b-a3b-balanced-16gb",
                "qwen4-35b-a3b-compact-12gb",
            ),
        )
        self.assertEqual(len(MC.list_models("qwen35")), 4)
        self.assertEqual(len(MC.list_models("qwen4")), 4)
        self.assertEqual(len(MC.list_models("inkling2")), 1)
        self.assertEqual(len(MC.list_models("gemma4")), 1)

        entry = MC.get_model("qwen4-35b-a3b-balanced-16gb")
        self.assertIsInstance(entry, MC.ModelEntry)
        self.assertEqual(entry.family, "qwen4")
        self.assertEqual(entry.profile_slug, "p3_lnord3")
        self.assertEqual(entry.size_bytes, 15_668_112_128)
        self.assertIn("ja", entry.i18n)
        self.assertIn("en", entry.i18n)

        with self.assertRaises(KeyError):
            MC.get_model("does-not-exist")

    def test_detect_family_from_dir(self):
        with tempfile.TemporaryDirectory(prefix="yskn_cat_det_") as td:
            root = Path(td)

            # 1. Manifest architecture precedence
            d_g4 = root / "m_g4"
            d_g4.mkdir()
            (d_g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4"}), encoding="utf-8")
            self.assertEqual(MC.detect_family_from_dir(d_g4), "gemma4")

            d_ink = root / "m_ink"
            d_ink.mkdir()
            (d_ink / "yasakani.json").write_text(json.dumps({"architecture": "inkling2"}), encoding="utf-8")
            self.assertEqual(MC.detect_family_from_dir(d_ink), "inkling2")

            d_q4m = root / "m_q4m"
            d_q4m.mkdir()
            (d_q4m / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe"}), encoding="utf-8")
            self.assertEqual(MC.detect_family_from_dir(d_q4m), "qwen4")

            # 2. Binary container magic (YQK4 and legacy YQ4\0)
            d_magic1 = root / "m_magic1"
            d_magic1.mkdir()
            (d_magic1 / "weights.yskn").write_bytes(b"YQK4" + b"\x00" * 16)
            self.assertEqual(MC.detect_family_from_dir(d_magic1), "qwen4")

            d_magic2 = root / "m_magic2"
            d_magic2.mkdir()
            (d_magic2 / "legacy.yq4").write_bytes(b"YQ4\x00" + b"\x00" * 16)
            self.assertEqual(MC.detect_family_from_dir(d_magic2), "qwen4")

            # 3. Filename prefixes (gemma4_*.yskn, inkling_2_*.yskn)
            d_pref_g4 = root / "m_pref_g4"
            d_pref_g4.mkdir()
            (d_pref_g4 / "gemma4_31b_k6.yskn").write_bytes(b"YSKN" + b"\x00" * 16)
            self.assertEqual(MC.detect_family_from_dir(d_pref_g4), "gemma4")

            d_pref_i2 = root / "m_pref_i2"
            d_pref_i2.mkdir()
            (d_pref_i2 / "inkling_2_mini_quality.yskn").write_bytes(b"YSKN" + b"\x00" * 16)
            self.assertEqual(MC.detect_family_from_dir(d_pref_i2), "inkling2")

            # 4. HF config.json model_type / text_config.model_type
            d_hf = root / "m_hf_ink"
            d_hf.mkdir()
            (d_hf / "config.json").write_text(
                json.dumps({"text_config": {"model_type": "inkling2_loop"}}),
                encoding="utf-8",
            )
            self.assertEqual(MC.detect_family_from_dir(d_hf), "inkling2")

            # 5. Folder basename fallback and default qwen35
            d_q4_name = root / "qwen4-custom"
            d_q4_name.mkdir()
            self.assertEqual(MC.detect_family_from_dir(d_q4_name), "qwen4")

            d_plain = root / "plain_model"
            d_plain.mkdir()
            self.assertEqual(MC.detect_family_from_dir(d_plain), "qwen35")

    def test_no_network_imports(self):
        src = (REPO_ROOT / "python" / "yasakani" / "models_catalog.py").read_text(encoding="utf-8")
        for forbidden in ("urllib", "http.client", "socket", "urlopen", "create_connection"):
            self.assertNotIn(forbidden, src, forbidden)


class TestModelsCatalogZeroDriftParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qs = _load_module(QS_PATH, "yasakani_qs_catalog_parity")
        cls.harness = _load_module(HARNESS_PATH, "yasakani_harness_catalog_parity")

    def test_exact_parity_with_gpu_py(self):
        proj = MC.build_gpu_projection()
        for key in (
            "KV_BYTES_PER_TOKEN",
            "KV5_BYTES_PER_TOKEN",
            "CONTEXT_STEP",
            "MIN_CONTEXT",
            "HEAD_OFF_BELOW",
            "MARGIN_MIB",
            "OVERHEAD_MIB",
            "QUALITY_WEIGHTS_MIB",
            "FULL_CONTEXT_MIN_TOTAL_MIB",
            "YARN2_MAX_CTX",
            "BIG_CARD_LOAD_EXTRA_MIB",
            "COMPACT_WEIGHTS_MIB",
            "COMPACT_MIN_TOTAL_MIB",
            "TIGHT_OVERHEAD_MIB",
            "NEW_PREFILL_AREA_MIB",
            "NEW_PREFILL_SPARE_MIB",
            "NEW_PREFILL_CUDA_GAP_MIB",
            "NEW_PREFILL_RESERVE_MIB",
            "AUTO_NEW_MIN_TOTAL_MIB",
            "MIN_TOTAL_MIB",
            "QUALITY_MIN_TOTAL_MIB",
            "LINUX_EXTRA_MARGIN_MIB",
            "POSITION_TABLE_BYTES",
            "SLOT_ALLOC_MIB",
            "SLOT_MIB",
            "PARALLEL_MAX",
            "LOOP_ADAPTER_MIB",
            "GEMMA4_KV_BYTES_PER_TOKEN",
            "GEMMA4_OVERHEAD_MIB",
            "INK2_EXTRA_BYTES_PER_POSITION",
            "INK2_DRAFT_BYTES_PER_POSITION",
            "INK2_ENGINE_ROLLBACK",
            "INK2_ROLLBACK_MIB_PER_POSITION",
            "INK2_OVERHEAD_MIB",
            "INK2_FAST_OVERHEAD_MIB",
            "INK2_CONTEXT_STEP",
            "INK2_MIN_CONTEXT",
            "INK2_VISION_WEIGHTS_BYTES",
            "INK2_VISION_SCRATCH_BYTES",
            "INK2_VISION_SCRATCH_BYTES_PER_TOKEN",
            "INK2_VISION_FEATURE_BYTES_PER_ROW",
            "FAST_AUTO_CAPS",
            "FAST_AUTO_ROCM_PREFIXES",
        ):
            self.assertEqual(proj[key], getattr(G, key), key)
        self.assertEqual(proj["FAST_AUTO_CAPS"], ((7, 0), (8, 6), (8, 9), (12, 0), (12, 1)))

    def test_exact_parity_with_qwen4_gpu_plan(self):
        q4p = MC.build_gpu_projection()["QWEN4"]
        self.assertEqual(q4p["PROFILE_ORDER"], Q4.PROFILE_ORDER)
        self.assertEqual(q4p["PROFILE_BY_SLUG"], Q4.PROFILE_BY_SLUG)
        self.assertEqual(q4p["CONTEXT_TIERS"], Q4.CONTEXT_TIERS)
        self.assertEqual(q4p["MIN_CONTEXT"], Q4.MIN_CONTEXT)
        self.assertEqual(q4p["CONTEXT_STEP"], Q4.CONTEXT_STEP)
        self.assertEqual(q4p["DFLASH2_VRAM_GIB"], Q4.DFLASH2_VRAM_GIB)
        self.assertEqual(q4p["VISION_VRAM_GIB"], Q4.VISION_VRAM_GIB)
        self.assertEqual(q4p["PLE_FP8_GIB"], Q4.PLE_FP8_GIB)
        self.assertEqual(q4p["PLE_Q4_GIB"], Q4.PLE_Q4_GIB)
        self.assertEqual(q4p["PLE_MMAP_RESIDENT_GIB"], Q4.PLE_MMAP_RESIDENT_GIB)
        self.assertEqual(q4p["PLE_FP8_MIN_AVAIL_GIB"], Q4.PLE_FP8_MIN_AVAIL_GIB)
        self.assertEqual(q4p["PLE_Q4_MIN_AVAIL_GIB"], Q4.PLE_Q4_MIN_AVAIL_GIB)
        for code in Q4.PROFILE_ORDER:
            p_mod = Q4.PROFILES[code]
            p_cat = q4p["PROFILES"][code]
            self.assertEqual(p_mod.slug, p_cat["slug"])
            self.assertEqual(p_mod.weights_gib, p_cat["weights_gib"])
            self.assertEqual(p_mod.base_vram_gib, p_cat["base_vram_gib"])
            self.assertEqual(p_mod.vram_1m_df_gib, p_cat["vram_1m_df_gib"])
            self.assertEqual(p_mod.default_weights_file, p_cat["default_weights_file"])
            self.assertEqual(p_mod.legacy_weights_file, p_cat["legacy_weights_file"])

    def test_exact_parity_with_loop_adapter(self):
        lp = MC.build_loop_adapter_projection()
        for key in (
            "DEFAULT_LOOP_REPO",
            "DEFAULT_LOOP_VERSION",
            "DEFAULT_LOOP_FILENAME",
            "DEFAULT_LOOP_META_FILENAME",
            "DEFAULT_LOOP_SHA256",
            "DEFAULT_LOOP_URL",
            "DEFAULT_LOOP_META_URL",
            "QWEN4_LOOP_REPO_ID",
            "QWEN4_LOOP_REPO",
            "QWEN4_LOOP_VERSION",
            "QWEN4_LOOP_FILENAME",
            "QWEN4_LOOP_META_FILENAME",
            "QWEN4_LOOP_SIZE_BYTES",
            "QWEN4_LOOP_SHA256",
            "QWEN4_LOOP_LICENSE",
            "QWEN4_LOOP_URL",
            "QWEN4_LOOP_META_URL",
            "LOOP_ADAPTER_SPECS",
            "LOOP_PASSES_MIN",
            "LOOP_PASSES_MAX",
            "LOOP_OMEGA_MIN",
            "LOOP_OMEGA_MAX",
        ):
            self.assertEqual(lp[key], getattr(LA, key), key)

    def test_exact_parity_with_quickstart_py(self):
        if self.qs is None:
            self.skipTest("quickstart/quickstart.py not found")
        qs = self.qs
        qp = MC.build_quickstart_projection()

        # Catalog unifies HTTP MAX_BODY to 64 MiB (ready for Wave 3 bundler)
        self.assertEqual(qp["MAX_BODY"], 67_108_864)
        self.assertEqual(qp["INK2_FAST_AUTO_CAPS"], ((7, 0), (8, 6), (8, 9), (12, 0), (12, 1)))

        exact_keys = (
            "MAX_START_FILE",
            "MAX_START_ZIP",
            "CONTROL_MAX_BODY",
            "QWEN38_LOOP_MODELS",
            "QWEN4_LOOP_MODELS",
            "LOOP_MODELS",
            "LOOP_REPO",
            "LOOP_VERSION",
            "LOOP_FILE",
            "LOOP_META",
            "LOOP_SHA256",
            "LOOP_URL",
            "LOOP_META_URL",
            "QWEN4_LOOP_REPO_ID",
            "QWEN4_LOOP_VERSION",
            "QWEN4_LOOP_FILENAME",
            "QWEN4_LOOP_META_FILENAME",
            "QWEN4_LOOP_BYTES",
            "QWEN4_LOOP_SHA256",
            "QWEN4_LOOP_LICENSE",
            "QWEN4_LOOP_DEFAULT_OMEGA",
            "QWEN4_LOOP_URL",
            "QWEN4_LOOP_META_URL",
            "INK2_FOLDER_SIZES",
            "INK2_IMAGE",
            "INK2_IMAGE_FILE",
            "INK2_FILES_BYTES",
            "INK2_BYTES_PER_POSITION",
            "INK2_ROLLBACK_MIB",
            "INK2_OVERHEAD_MIB",
            "INK2_FAST_BYTES_PER_POSITION",
            "INK2_FAST_OVERHEAD_MIB",
            "INK2_DEFAULT_CONTEXT",
            "INK2_CONTEXT_STEP",
            "INK2_MIN_CONTEXT",
            "INK2_VISION_WEIGHTS_BYTES",
            "INK2_VISION_SCRATCH_BYTES",
            "INK2_VISION_SCRATCH_BYTES_PER_TOKEN",
            "INK2_VISION_FEATURE_BYTES_PER_ROW",
            "INK2_VISION_IMAGE_TOKENS",
            "INK2_VISION_REQUEST_FACTOR",
            "GEMMA4_FILES_BYTES",
            "GEMMA4_KV_BYTES_PER_TOKEN",
            "GEMMA4_OVERHEAD_MIB",
            "GEMMA4_DEFAULT_CONTEXT",
            "QWEN4_ARCH",
            "QWEN4_HF_REPO",
            "QWEN4_ADDON_FILES",
            "QWEN4_LEGACY_V1_HF_FILES",
            "QWEN4_HF_FILES",
            "QWEN4_SHARED_BASE_FILES",
            "QWEN4_LARGE_SHARED_FILES",
            "QWEN4_SHARED_ALL_FILES",
            "QWEN4_MODEL_ORDER",
            "QWEN4_MODEL_TO_PROFILE",
            "QWEN4_PROFILE_TO_MODEL",
            "QWEN4_PROFILES",
            "QWEN4_PROFILE_ORDER",
            "QWEN4_ROTG4_BYTES_PER_TOKEN",
            "QWEN4_BF16_BYTES_PER_TOKEN",
            "QWEN4_FIXED_STATE_MIB",
            "QWEN4_ROTG4_SIDECAR_MIB",
            "QWEN4_OVERHEAD_MIB",
            "QWEN4_TIGHT_16GB_OVERHEAD_MIB",
            "QWEN4_TIGHT_16GB_MARGIN_MIB",
            "QWEN4_TIGHT_12GB_OVERHEAD_MIB",
            "QWEN4_TIGHT_12GB_MARGIN_MIB",
            "QWEN4_AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB",
            "QWEN4_AUTO_DRAFT_16GB_CUSHION_MIB",
            "QWEN4_MIN_CONTEXT",
            "QWEN4_CONTEXT_STEP",
            "QWEN4_PLE_FP8_GIB",
            "QWEN4_PLE_Q4_GIB",
            "QWEN4_PLE_MMAP_GIB",
            "QWEN4_PLE_FP8_MIN_AVAIL_GIB",
            "QWEN4_PLE_Q4_MIN_AVAIL_GIB",
            "QWEN4_DFLASH2_GIB",
            "QWEN4_VISION_Q8_DISK_GIB",
            "QWEN4_VISION_Q8_GIB",
            "QWEN4_CONTEXT_TIERS",
            "MODELS",
            "MODEL_ORDER",
            "MODEL_KEYS",
            "MODEL_FILE_GB",
            "MODEL_BYTES",
            "OVERHEAD_MIB",
            "TIGHT_OVERHEAD_MIB",
            "COMPACT_MIN_TOTAL_MIB",
            "MIN_TOTAL_MIB",
            "QUALITY_MIN_TOTAL_MIB",
            "FULL_CONTEXT_MIN_TOTAL_MIB",
            "KV_BYTES_PER_TOKEN",
            "KV5_BYTES_PER_TOKEN",
            "CONTEXT_STEP",
            "MIN_CONTEXT",
            "HEAD_OFF_BELOW",
            "MARGIN_MIB",
            "FULL_CONTEXT",
            "MIN_DRIVER",
            "MIN_CUDA_DRIVER_API",
        )
        for key in exact_keys:
            self.assertEqual(qp[key], getattr(qs, key), f"quickstart parity mismatch for {key}")

        for m_key, i18n_pair in qp["T_MODELS"].items():
            self.assertEqual(i18n_pair, qs.T[m_key], m_key)

    def test_exact_parity_with_chat_html_and_harness(self):
        cp = MC.build_chat_html_projection()
        self.assertEqual(cp["BODY_MAX"], 67_108_864)
        self.assertEqual(set(cp["KNOWN"]), set(m.key for m in MC.list_models()))
        self.assertEqual(set(cp["TEXT_MODELS"]["ja"]), set(cp["TEXT_MODELS"]["en"]))

        if CHAT_HTML_PATH.is_file():
            html = CHAT_HTML_PATH.read_text(encoding="utf-8")
            for q4_key, (name_k, desc_k) in cp["QWEN4_I18N"].items():
                self.assertIn(f"'{q4_key}'", html)
                self.assertIn(f"'{name_k}'", html)
                self.assertIn(f"'{desc_k}'", html)
            for lang in ("ja", "en"):
                for t_key, val in cp["TEXT_MODELS"][lang].items():
                    self.assertIn(f"{t_key}: '{val}'", html, f"{lang}.{t_key}")

        if self.harness is not None:
            hp = MC.build_harness_projection()
            self.assertEqual(hp["MODEL_ORDER"], self.harness.MODEL_ORDER)
            self.assertEqual(hp["MODEL_IDS"], self.harness.MODEL_IDS)
            self.assertEqual(hp["LOOP_MODELS"], self.harness.LOOP_MODELS)
            self.assertEqual(hp["LOOP_FILE"], self.harness.LOOP_FILE)
            self.assertEqual(hp["LOOP_FILE_QWEN4"], self.harness.LOOP_FILE_QWEN4)
            self.assertEqual(hp["LOOP_QWEN4_DIR_CANDIDATES"], self.harness.LOOP_QWEN4_DIR_CANDIDATES)
            self.assertEqual(hp["QWEN4_ARCH"], self.harness.QWEN4_ARCH)
            self.assertEqual(hp["MAX_BODY"], self.harness.MAX_BODY)
            for mk, pair in hp["T_MODELS"].items():
                self.assertEqual(pair, self.harness.T[mk], mk)


if __name__ == "__main__":
    unittest.main()
