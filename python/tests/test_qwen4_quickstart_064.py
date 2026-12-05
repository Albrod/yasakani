"""CPU-only unit tests for YASAKANI v0.6.4 Quickstart & 1-click Qwen4-35B-A3B setup overhaul.

Runs strictly on CPU with loopback HTTP servers only (zero GPU allocations, zero external network calls).
"""
from __future__ import annotations

import hashlib
import http.client
from http.server import BaseHTTPRequestHandler
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"
README_PATH = REPO_ROOT / "quickstart" / "README.txt"

QS = None
if QS_PATH.is_file():
    _spec = importlib.util.spec_from_file_location("yasakani_quickstart_064", QS_PATH)
    assert _spec is not None and _spec.loader is not None
    QS = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(QS)

from yasakani import cli as yk_cli
from yasakani import qwen4_gpu_plan as q4_plan


def _http_req(port: int, method: str, path: str, headers: dict | None = None, body: bytes | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        r = conn.getresponse()
        raw = r.read()
        return r.status, raw, r
    finally:
        conn.close()


class _NullUI:
    lang = "en"

    def __init__(self):
        self.events = []

    def t(self, key, **kw):
        return key

    def say(self, key, **kw):
        self.events.append((key, kw))

    def step(self, i, n, key):
        self.events.append(("step", i, n, key))


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class Qwen4ModelRegistrationTests(unittest.TestCase):
    EXPECTED_TIERS = (
        "qwen4-35b-a3b-max-quality-32gb",
        "qwen4-35b-a3b-quality-24gb",
        "qwen4-35b-a3b-balanced-16gb",
        "qwen4-35b-a3b-compact-12gb",
    )

    def test_four_tiers_registered_in_models_order_keys_and_i18n(self):
        for key in self.EXPECTED_TIERS:
            self.assertIn(key, QS.MODELS)
            self.assertIn(key, QS.MODEL_ORDER)
            self.assertIn(key, QS.MODEL_KEYS.values())
            self.assertIn(key, QS.MODEL_FILE_GB)
            self.assertIn("m_" + key, QS.T)
            self.assertIn("ja", QS.T["m_" + key])
            self.assertIn("en", QS.T["m_" + key])
            self.assertTrue(QS.is_qwen4_model_key(key))
            info = QS.MODELS[key]
            self.assertEqual(info["repo"], "yasakani-dev/Qwen4-35B-A3B-YASAKANI")
            self.assertEqual(info["arch"], "qwen4_moe")
            wf = info["weights_file"]
            self.assertIn(wf, QS.QWEN4_HF_FILES)
            size_b, sha = QS.QWEN4_HF_FILES[wf]
            self.assertGreater(size_b, 8 * (1 << 30))
            self.assertRegex(sha, r"^[0-9a-f]{64}$")

        # Legacy 6 models remain intact and first in MODEL_ORDER / MODEL_KEYS
        self.assertEqual(QS.MODEL_ORDER[:6], ("quality", "speed", "max", "light", "inkling2", "gemma4"))
        self.assertFalse(QS.is_qwen4_model_key("quality"))

    def test_cli_parse_args_accepts_all_four_qwen4_tiers(self):
        for key in self.EXPECTED_TIERS:
            args = QS.parse_args(["--model", key])
            self.assertEqual(args.model, key)

    def test_vram_tier_matching(self):
        # 32 GB GPU fits all 4 Qwen4 tiers
        for key in self.EXPECTED_TIERS:
            self.assertTrue(QS.model_fits_vram(key, total_mib=32607), key)
        # 24 GB GPU fits 24/16/12 GB tiers, excludes 32 GB tier
        self.assertFalse(QS.model_fits_vram("qwen4-35b-a3b-max-quality-32gb", total_mib=24576))
        self.assertTrue(QS.model_fits_vram("qwen4-35b-a3b-quality-24gb", total_mib=24576))
        self.assertTrue(QS.model_fits_vram("qwen4-35b-a3b-balanced-16gb", total_mib=24576))
        self.assertTrue(QS.model_fits_vram("qwen4-35b-a3b-compact-12gb", total_mib=24576))
        # 16 GB GPU fits 16/12 GB tiers only
        self.assertFalse(QS.model_fits_vram("qwen4-35b-a3b-quality-24gb", total_mib=16384))
        self.assertTrue(QS.model_fits_vram("qwen4-35b-a3b-balanced-16gb", total_mib=16384))
        self.assertTrue(QS.model_fits_vram("qwen4-35b-a3b-compact-12gb", total_mib=16384))
        # 12 GB GPU fits 12 GB tier only
        self.assertFalse(QS.model_fits_vram("qwen4-35b-a3b-balanced-16gb", total_mib=12288))
        self.assertTrue(QS.model_fits_vram("qwen4-35b-a3b-compact-12gb", total_mib=12288))
        # 8 GB GPU fits none of the Qwen4 tiers
        self.assertFalse(QS.model_fits_vram("qwen4-35b-a3b-compact-12gb", total_mib=8192))

    def test_qwen4_overhead_and_context_tiers_synced_with_gpu_plan(self):
        self.assertEqual(QS.QWEN4_OVERHEAD_MIB, q4_plan.RUNTIME_OVERHEAD_MIB)
        self.assertEqual(QS.QWEN4_OVERHEAD_MIB, 460)
        self.assertEqual(QS.QWEN4_TIGHT_16GB_OVERHEAD_MIB, q4_plan.TIGHT_16GB_OVERHEAD_MIB)
        self.assertEqual(QS.QWEN4_TIGHT_16GB_MARGIN_MIB, q4_plan.TIGHT_16GB_MARGIN_MIB)
        self.assertEqual(QS.QWEN4_TIGHT_12GB_OVERHEAD_MIB, q4_plan.TIGHT_12GB_OVERHEAD_MIB)
        self.assertEqual(QS.QWEN4_TIGHT_12GB_MARGIN_MIB, q4_plan.TIGHT_12GB_MARGIN_MIB)
        self.assertEqual(QS.QWEN4_MIN_CONTEXT, q4_plan.MIN_CONTEXT)
        self.assertEqual(QS.QWEN4_CONTEXT_STEP, q4_plan.CONTEXT_STEP)
        self.assertEqual(tuple(QS.QWEN4_CONTEXT_TIERS), tuple(q4_plan.CONTEXT_TIERS))
        self.assertIn(65536, QS.QWEN4_CONTEXT_TIERS)


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class SmartHostRamPleTests(unittest.TestCase):
    def test_high_ram_picks_fp8_pinned_ple8(self):
        ram = {"total_mib": 65536, "available_mib": 49152}
        plan = QS.plan_qwen4_ple(ram=ram)
        self.assertEqual(plan["mode"], "fp8_pinned")
        self.assertEqual(plan["file"], ".ple8")
        self.assertEqual(QS.select_qwen4_ple_file(ram=ram), "qwen4.ple8")
        self.assertEqual(QS.qwen4_ple_cli_args(ram=ram, environ={}), [])

    def test_32gb_mid_avail_picks_q4_pinned_ple4(self):
        ram = {"total_mib": 32768, "available_mib": 18432}
        plan = QS.plan_qwen4_ple(ram=ram)
        self.assertEqual(plan["mode"], "q4_pinned")
        self.assertEqual(plan["file"], ".ple4")
        self.assertEqual(QS.select_qwen4_ple_file(ram=ram), "qwen4.ple4")
        self.assertEqual(QS.qwen4_ple_cli_args(ram=ram, environ={}), [])

    def test_16gb_ram_pc_always_picks_ple4_and_mmap_no_inversion(self):
        # 16 GB PC with 13 GiB available: total < 22 GiB must NOT pin, must pick .ple4 + --ple-mode mmap
        for avail_mib in (13312, 8192, 4096):
            ram = {"total_mib": 16384, "available_mib": avail_mib}
            plan = QS.plan_qwen4_ple(ram=ram)
            self.assertEqual(plan["mode"], "mmap", ram)
            self.assertEqual(plan["file"], ".ple4", ram)
            self.assertEqual(QS.select_qwen4_ple_file(ram=ram), "qwen4.ple4")
            self.assertEqual(QS.qwen4_ple_cli_args(ram=ram, environ={}), ["--ple-mode", "mmap"])

    def test_low_available_on_32gb_falls_back_to_mmap_ple4_not_ple8(self):
        ram = {"total_mib": 32768, "available_mib": 6144}
        plan = QS.plan_qwen4_ple(ram=ram)
        self.assertEqual(plan["mode"], "mmap")
        self.assertEqual(plan["file"], ".ple4")
        self.assertEqual(QS.qwen4_ple_cli_args(ram=ram, environ={}), ["--ple-mode", "mmap"])

    def test_env_override_suppresses_auto_ple_mode_flag(self):
        ram = {"total_mib": 16384, "available_mib": 8192}
        self.assertEqual(QS.qwen4_ple_cli_args(ram=ram, environ={"YASAKANI_Q4_PLE_MODE": "pinned"}), [])


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class SharedSidecarsAndManifestTests(unittest.TestCase):
    def _make_mini_specs(self):
        payloads = {
            "qwen4-35b-a3b-quality-16gb-v2.yskn": b"YQK4" + b"W" * 128,
            "qwen4-35b-a3b-speed-light-12gb-v2.yskn": b"YQK4" + b"L" * 96,
            "qwen4-35b-a3b-quality-16gb.yskn": b"YQK4" + b"V" * 120,
            "qwen4-35b-a3b-speed-light-12gb.yskn": b"YQK4" + b"U" * 88,
            "qwen4.ple4": b"PLE4" + b"P" * 256,
            "qwen4.ple8": b"PLE8" + b"Q" * 384,
            "q4_dflash2_q8.yskn": b"DFL2" + b"D" * 160,
            "qwen4_vision_q8.yskn": b"Q4VS" + b"V" * 144,
            "tiktoken.model": b"tok_vocab_line\n",
            "tokenizer_config.json": b'{"tokenizer_class":"Qwen4Tokenizer"}\n',
            "config.json": b'{"architectures":["Qwen4ForCausalLM"]}\n',
            "generation_config.json": b'{"do_sample":true}\n',
            "preprocessor_config.json": b'{"image_processor_type":"Qwen4ImageProcessor"}\n',
            "processor_config.json": b'{"processor_class":"Qwen4Processor"}\n',
            "encoding_qwen4.py": b"# encoding\n",
            "processing_qwen4.py": b"# processing\n",
            "qwen4_detector.py": b"# detector\n",
            "tokenization_qwen4.py": b"# tokenization\n",
            "LICENSE": b"Apache-2.0\n",
        }
        specs = {
            fn: (len(data), hashlib.sha256(data).hexdigest())
            for fn, data in payloads.items()
        }
        return payloads, specs

    def test_shared_dir_outside_models_not_discovered_as_model(self):
        with tempfile.TemporaryDirectory(prefix="yskn_q4_shared_") as td:
            shared = QS.qwen4_shared_dir(td)
            models_dir = os.path.join(os.path.abspath(td), "models")
            self.assertNotEqual(os.path.dirname(shared), models_dir)
            self.assertEqual(os.path.basename(shared), "qwen4_shared")
            os.makedirs(shared, exist_ok=True)
            os.makedirs(models_dir, exist_ok=True)
            # Even if shared folder has Qwen4 binary files, discover_qwen4_folders() only scans models/*
            Path(shared, "qwen4.ple4").write_bytes(b"PLE4" + b"\x00" * 16)
            Path(shared, "qwen4_vision_q8.yskn").write_bytes(b"Q4VS" + b"\x00" * 16)
            self.assertEqual(QS.discover_qwen4_folders(td), [])

    def test_reverse_seed_verifies_sha_and_rejects_corrupt(self):
        payloads, specs = self._make_mini_specs()
        with tempfile.TemporaryDirectory(prefix="yskn_q4_seed_") as td:
            old_dir = Path(td) / "models" / "legacy_qwen4"
            old_dir.mkdir(parents=True)
            # Good file
            (old_dir / "qwen4.ple4").write_bytes(payloads["qwen4.ple4"])
            # Corrupt file with matching size but wrong bytes
            bad_vision = b"X" * len(payloads["qwen4_vision_q8.yskn"])
            (old_dir / "qwen4_vision_q8.yskn").write_bytes(bad_vision)

            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                seeded = QS.reverse_seed_qwen4_shared(
                    td,
                    target_files=("qwen4.ple4", "qwen4_vision_q8.yskn"),
                    verify_sha=True,
                )
            self.assertEqual(seeded, ["qwen4.ple4"])
            shared = Path(QS.qwen4_shared_dir(td))
            self.assertTrue((shared / "qwen4.ple4").is_file())
            self.assertFalse((shared / "qwen4_vision_q8.yskn").exists())

    def test_hardlink_and_exfat_relative_fallback_verify_with_cli(self):
        payloads, specs = self._make_mini_specs()
        with tempfile.TemporaryDirectory(prefix="yskn_q4_link_") as td:
            shared = Path(QS.qwen4_shared_dir(td))
            shared.mkdir(parents=True)
            for fn in list(QS.QWEN4_SHARED_BASE_FILES) + ["qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn"]:
                (shared / fn).write_bytes(payloads[fn])
            # Also put a selfcheck.json in shared to verify auto-copy
            (shared / "selfcheck.json").write_text('{"prompts": []}\n', encoding="utf-8")

            # Case A: Normal hardlink (v2 weights file)
            mdir_hl = Path(td) / "models" / "qwen4-35b-a3b-balanced-16gb"
            mdir_hl.mkdir(parents=True)
            (mdir_hl / "qwen4-35b-a3b-quality-16gb-v2.yskn").write_bytes(payloads["qwen4-35b-a3b-quality-16gb-v2.yskn"])
            shared_list = list(QS.QWEN4_SHARED_BASE_FILES) + ["qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn"]

            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                rels_hl = QS.link_qwen4_sidecars(td, str(mdir_hl), shared_list)
                self.assertEqual(rels_hl["qwen4.ple4"], "qwen4.ple4")
                self.assertTrue(os.path.samefile(shared / "qwen4.ple4", mdir_hl / "qwen4.ple4"))
                manifest_hl = QS.write_qwen4_manifest(
                    str(mdir_hl), "qwen4-35b-a3b-balanced-16gb", rel_paths=rels_hl,
                    ple_file="qwen4.ple4", storage_dir=td,
                )
            self.assertEqual(manifest_hl["format_version"], 1)
            self.assertEqual(manifest_hl["architecture"], "qwen4_moe")
            self.assertEqual(manifest_hl["arch"], "qwen4_moe")
            self.assertEqual(manifest_hl["weights"], "qwen4-35b-a3b-quality-16gb-v2.yskn")
            self.assertEqual(manifest_hl["ple"], "qwen4.ple4")
            self.assertEqual(manifest_hl["dflash2"], "q4_dflash2_q8.yskn")
            self.assertEqual(manifest_hl["vision"], "qwen4_vision_q8.yskn")
            self.assertTrue((mdir_hl / "selfcheck.json").is_file())

            # Case B: Simulated exFAT / cross-device OSError on os.link
            mdir_rel = Path(td) / "models" / "qwen4-35b-a3b-compact-12gb"
            mdir_rel.mkdir(parents=True)
            (mdir_rel / "qwen4-35b-a3b-speed-light-12gb-v2.yskn").write_bytes(payloads["qwen4-35b-a3b-speed-light-12gb-v2.yskn"])

            def _fail_link(_src, _dst):
                raise OSError("EXDEV: cross-device link not permitted")

            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                rels_ex = QS.link_qwen4_sidecars(td, str(mdir_rel), shared_list, link_fn=_fail_link)
                # Large sidecars must NOT be copied; must use relative path ../../qwen4_shared/<file>
                self.assertEqual(rels_ex["qwen4.ple4"], "../../qwen4_shared/qwen4.ple4")
                self.assertEqual(rels_ex["q4_dflash2_q8.yskn"], "../../qwen4_shared/q4_dflash2_q8.yskn")
                self.assertEqual(rels_ex["qwen4_vision_q8.yskn"], "../../qwen4_shared/qwen4_vision_q8.yskn")
                self.assertFalse((mdir_rel / "qwen4.ple4").exists())
                # Small tokenizer file copied locally so Qwen4Tokenizer finds it directly
                self.assertEqual(rels_ex["tiktoken.model"], "tiktoken.model")
                self.assertTrue((mdir_rel / "tiktoken.model").is_file())

                manifest_rel = QS.write_qwen4_manifest(
                    str(mdir_rel), "qwen4-35b-a3b-compact-12gb", rel_paths=rels_ex,
                    ple_file="qwen4.ple4", storage_dir=td,
                )
            self.assertEqual(manifest_rel["ple"], "../../qwen4_shared/qwen4.ple4")
            self.assertEqual(manifest_rel["files"]["ple"], "../../qwen4_shared/qwen4.ple4")
            self.assertIn("../../qwen4_shared/qwen4.ple4", manifest_rel["sha256"])

            # Cross-check with yasakani.cli resolver & CPU-only verify!
            cli_args = SimpleNamespace(
                model_dir=str(mdir_rel), qwen4_model_dir=str(mdir_rel),
                weights=None, ple=None, draft=None, vision=None,
                no_draft=False, no_vision=False,
            )
            resolved = yk_cli._qwen4_resolve_files(mdir_rel, manifest_rel, cli_args)
            self.assertTrue(Path(resolved["weights"]).is_file())
            self.assertIn(".ple4", resolved["ple_by_suffix"])
            self.assertTrue(Path(resolved["ple_by_suffix"][".ple4"]).is_file())
            self.assertTrue(Path(resolved["draft"]).is_file())
            self.assertTrue(Path(resolved["vision"]).is_file())
            rc = yk_cli._qwen4_cmd_verify(cli_args)
            self.assertEqual(rc, 0)

    def test_fetch_qwen4_model_progress_verify_disk_check_and_cancel(self):
        payloads, specs = self._make_mini_specs()
        ram_16 = {"total_mib": 16384, "available_mib": 10240}
        with tempfile.TemporaryDirectory(prefix="yskn_q4_fetch_") as td:
            mdir = os.path.join(td, "models", "qwen4-35b-a3b-balanced-16gb")
            ui = _NullUI()

            # 1. Pre-download disk check aborts BEFORE any fetch call when free space is too low
            fetch_called = []
            with mock.patch.object(QS, "QWEN4_HF_FILES", specs), \
                 mock.patch.object(shutil, "disk_usage", return_value=shutil._ntuple_diskusage(10**9, 999 * 10**6, 1024)):
                with self.assertRaises(RuntimeError):
                    QS.fetch_qwen4_model(
                        ui, td, "qwen4-35b-a3b-balanced-16gb", mdir, ram=ram_16,
                        fetch=lambda *a, **kw: fetch_called.append(a),
                    )
            self.assertEqual(fetch_called, [])

            # 2. Full download + SHA-256 verification + linking + manifest generation
            events = []

            def fake_fetch(url, dst, progress=None, cancel_event=None):
                fn = url.rsplit("/", 1)[-1]
                data = payloads[fn]
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(data)
                if progress is not None:
                    progress(len(data), len(data), 42.5, 0.0)

            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                rc = QS.fetch_qwen4_model(
                    ui, td, "qwen4-35b-a3b-balanced-16gb", mdir, ram=ram_16,
                    fetch=fake_fetch, progress_cb=lambda **kw: events.append(kw),
                )
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(os.path.join(mdir, "yasakani.json")))
            phases = {e.get("phase") for e in events}
            self.assertTrue({"downloading", "verifying", "linking"}.issubset(phases), phases)
            dl_ev = [e for e in events if e.get("phase") == "downloading" and "mbps" in e]
            ver_ev = [e for e in events if e.get("phase") == "verifying" and e.get("verify_file")]
            self.assertTrue(dl_ev)
            self.assertTrue(ver_ev)
            self.assertIn("eta_sec", dl_ev[-1])
            self.assertIn("verify_pct", ver_ev[-1])

            # 3. Second tier (12gb) downloads ONLY v2 weights (zero duplicate shared sidecars!)
            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                plan2 = QS.plan_qwen4_download(td, "qwen4-35b-a3b-compact-12gb", ram=ram_16)
            self.assertEqual([x["filename"] for x in plan2["files_to_download"]], ["qwen4-35b-a3b-speed-light-12gb-v2.yskn"])
            self.assertIn("already cached", plan2["shared_note"])
            self.assertIn("保存済み", plan2["shared_note_ja"])

            # 4. Corrupted download fails SHA-256 verification and removes corrupt file
            mdir3 = os.path.join(td, "models", "qwen4-35b-a3b-compact-12gb")

            def corrupt_fetch(url, dst, progress=None, cancel_event=None):
                fn = url.rsplit("/", 1)[-1]
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(dst, "wb") as f:
                    f.write(b"Z" * len(payloads[fn]))

            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                with self.assertRaises(RuntimeError) as ctx:
                    QS.fetch_qwen4_model(ui, td, "qwen4-35b-a3b-compact-12gb", mdir3, ram=ram_16, fetch=corrupt_fetch)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))
            self.assertFalse(os.path.exists(os.path.join(mdir3, "qwen4-35b-a3b-speed-light-12gb-v2.yskn")))

            # 5. Cancellation mid-flight raises SetupCancelled
            cancel = threading.Event()
            cancel.set()
            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                with self.assertRaises(QS.SetupCancelled):
                    QS.fetch_qwen4_model(ui, td, "qwen4-35b-a3b-compact-12gb", mdir3, ram=ram_16,
                                         fetch=fake_fetch, cancel_event=cancel)

    def test_check_vision_pillow_non_vision_never_crashes(self):
        # Vision disabled + missing Pillow -> status ok, no crash
        with mock.patch("importlib.util.find_spec", return_value=None):
            res_off = QS.check_vision_pillow(vision_enabled=False)
            self.assertEqual(res_off["status"], "ok")
            self.assertFalse(res_off["pillow_ok"])
            res_on = QS.check_vision_pillow(vision_enabled=True)
            self.assertEqual(res_on["status"], "missing_pillow")
            self.assertIn("Pillow", res_on["message"])
            self.assertIn("Pillow", res_on["message_ja"])
        # Vision enabled + Pillow present -> status ok
        with mock.patch("importlib.util.find_spec", return_value=object()):
            res_ok = QS.check_vision_pillow(vision_enabled=True)
            self.assertEqual(res_ok["status"], "ok")
            self.assertTrue(res_ok["pillow_ok"])


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class VramSelfStarvationAndPathsTests(unittest.TestCase):
    def test_baseline_used_mib_prevents_self_vram_starvation(self):
        with tempfile.TemporaryDirectory(prefix="yskn_vram_base_") as td:
            gpu = {"index": 0, "uuid": "GPU-1", "name": "NVIDIA GeForce RTX 5090", "cc": (12, 0),
                   "total": 32607, "used": 1200, "driver": "580.88"}
            # Live nvidia-smi reports 28,500 MiB used because our own YASAKANI server holds the loaded model
            live_watch = QS.GpuWatch(gpu, query=lambda: [dict(gpu, used=28500)])
            sess = QS.WebSession("quality", engine_port=18765, installed=("quality",), baseline_used_mib=1200)
            st = {}
            mgr = QS.SetupManager(_NullUI(), QS.parse_args([]), td, os.path.join(td, "state.json"),
                                  st, lambda: None, gpu, live_watch, "tested", None, None, td,
                                  baseline_used_mib=1200)
            snap = mgr.state(session=sess)
            # Display VRAM meter still shows live 28,500 MiB
            self.assertEqual(snap["hardware"]["gpu"]["used_mib"], 28500)
            self.assertEqual(snap["hardware"]["gpu"]["baseline_used_mib"], 1200)
            # Yet other switchable 32 GB / 24 GB / 16 GB / 12 GB models still fit!
            by_key = {m["key"]: m for m in snap["models"]}
            self.assertTrue(by_key["qwen4-35b-a3b-max-quality-32gb"]["fits"])
            self.assertTrue(by_key["qwen4-35b-a3b-quality-24gb"]["fits"])
            self.assertTrue(by_key["qwen4-35b-a3b-balanced-16gb"]["fits"])
            self.assertTrue(by_key["qwen4-35b-a3b-compact-12gb"]["fits"])
            self.assertTrue(by_key["speed"]["fits"])

    def test_unfit_reason_en_and_ja_populated_on_small_gpu(self):
        gpu_12 = {"name": "RTX 4070", "cc": (8, 9), "total": 12288, "used": 488}
        models = QS.build_setup_models(None, gpu_12, None, ram={"total_mib": 16384, "available_mib": 10240})
        by_key = {m["key"]: m for m in models}
        self.assertFalse(by_key["qwen4-35b-a3b-max-quality-32gb"]["fits"])
        self.assertIn("32 GB", by_key["qwen4-35b-a3b-max-quality-32gb"]["unfit_reason"])
        self.assertIn("32 GB", by_key["qwen4-35b-a3b-max-quality-32gb"]["unfit_reason_ja"])
        self.assertTrue(by_key["qwen4-35b-a3b-compact-12gb"]["fits"])
        self.assertEqual(by_key["qwen4-35b-a3b-compact-12gb"]["unfit_reason"], "")
        self.assertIn("qwen4_shared/", by_key["qwen4-35b-a3b-compact-12gb"]["shared_note"])
        self.assertIn("qwen4_shared/", by_key["qwen4-35b-a3b-compact-12gb"]["shared_note_ja"])
        self.assertGreater(by_key["qwen4-35b-a3b-compact-12gb"]["net_download_gib"], 10.0)

    def test_windows_non_ascii_short_path_and_staging_fallback(self):
        # Plain ASCII path
        p_ascii, mode_a = QS.resolve_ascii_runtime_path(r"C:\yasakani\models", plat="win32")
        self.assertEqual(mode_a, "ascii")
        # Non-ASCII path with 8.3 short path available
        jp_path = r"C:\yasakani\デスクトップ\モデル"
        p_short, mode_s = QS.resolve_ascii_runtime_path(
            jp_path, get_short=lambda _p: r"C:\yasakani\DESKTO~1\MODEL~1", plat="win32"
        )
        self.assertEqual(mode_s, "short")
        self.assertEqual(p_short, r"C:\yasakani\DESKTO~1\MODEL~1")
        # Non-ASCII path with 8.3 disabled -> ASCII staging relocation
        p_stage, mode_st = QS.resolve_ascii_runtime_path(
            jp_path, fallback_root=r"C:\yasakani_stage", get_short=lambda _p: None, plat="win32"
        )
        self.assertEqual(mode_st, "staged")
        self.assertTrue(p_stage.startswith(r"C:\yasakani_stage"))
        p_stage.encode("ascii")

    def test_prepare_download_env_creates_and_points_caches_under_downloads(self):
        with tempfile.TemporaryDirectory(prefix="yskn_dlenv_") as td:
            env = QS.prepare_download_env({"PATH": "x"}, td)
            dl_root = os.path.join(os.path.abspath(td), "downloads")
            for k in ("HF_HUB_CACHE", "PIP_CACHE_DIR", "TEMP", "TMP"):
                self.assertTrue(env[k].startswith(dl_root), (k, env[k]))
                self.assertTrue(os.path.isdir(env[k]), env[k])

    def test_moving_speed_tracker_and_sha256_progress(self):
        trk = QS.MovingSpeedTracker(window_sec=5.0)
        mib = 1 << 20
        trk.reset(0, now=100.0)
        mbps1, eta1 = trk.update(10 * mib, 100 * mib, now=101.0)
        self.assertAlmostEqual(mbps1, 10.0, delta=0.1)
        self.assertAlmostEqual(eta1, 9.0, delta=0.2)
        mbps2, eta2 = trk.update(30 * mib, 100 * mib, now=102.0)
        self.assertGreater(mbps2, 14.0)
        self.assertIsNotNone(eta2)

        with tempfile.TemporaryDirectory(prefix="yskn_sha_") as td:
            f = Path(td) / "blob.bin"
            data = b"yasakani" * 2048
            f.write_bytes(data)
            seen = []
            got = QS.sha256_of_progress(str(f), progress=lambda d, t, p, fn: seen.append((d, t, p, fn)), filename="blob.bin")
            self.assertEqual(got, hashlib.sha256(data).hexdigest())
            self.assertTrue(seen)
            self.assertEqual(seen[-1][3], "blob.bin")
            self.assertAlmostEqual(seen[-1][2], 100.0, delta=0.1)


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class WebEndpointsAndSecurityTests(unittest.TestCase):
    def test_state_rescan_storage_switch_cancel_and_model_dir_drawer_unlock(self):
        with tempfile.TemporaryDirectory(prefix="yskn_api064_") as td:
            storage2 = os.path.join(td, "alt_storage")
            gpu_reads = [{"index": 0, "uuid": "GPU-A", "name": "NVIDIA GeForce RTX 5090", "cc": (12, 0),
                          "total": 32607, "used": 1100, "driver": "580.88"}]
            probes = [0]

            def _q():
                probes[0] += 1
                return list(gpu_reads)

            watch = QS.GpuWatch(gpu_reads[0], query=_q)
            st = {}
            saved = [0]

            def _save():
                saved[0] += 1

            mgr = QS.SetupManager(_NullUI(), QS.parse_args([]), td, os.path.join(td, "state.json"),
                                  st, _save, gpu_reads[0], watch, "tested", None, None, td,
                                  baseline_used_mib=1100)
            ctrl = QS.ControlRequest()
            # Simulate --model-dir launch (model="custom", installed=())
            sess = QS.WebSession("custom", engine_port=None, installed=(), available=(),
                                 baseline_used_mib=1100, vision_enabled=True, is_qwen4=True)
            cancelled = [0]
            port = QS.pick_port(29510)
            handler = QS.make_web_handler(
                b"<html></html>",
                {"lang": "en", "model": "custom", "version": QS.QS_VERSION, "storage_dir": td},
                None, port, None, ctrl, sess, gpu=watch, setup=mgr,
                switch_cancel_cb=lambda: cancelled.__setitem__(0, cancelled[0] + 1),
            )
            srv = QS.LocalServer(("127.0.0.1", port), handler)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            try:
                own = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
                auth = dict(own)
                auth[QS.ControlRequest.HEADER] = ctrl.token

                # 1. GET /webchat/state exposes unlocked drawer + required fields even under --model-dir
                code, raw, _ = _http_req(port, "GET", "/webchat/state", own)
                self.assertEqual(code, 200)
                j = json.loads(raw)
                self.assertTrue(j["model_drawer_unlocked"])
                self.assertEqual(os.path.abspath(j["storage_dir"]), os.path.abspath(td))
                self.assertIsInstance(j["free_gib"], (int, float))
                self.assertTrue(j["vision_enabled"])
                self.assertTrue(j["is_qwen4"])
                self.assertIn("ram_gib", j)
                self.assertIn("switching", j)
                self.assertIn("switch_stage", j)

                # Config also exposes model_drawer_unlocked: True
                code, raw, _ = _http_req(port, "GET", "/webchat/config", own)
                self.assertEqual(code, 200)
                cfg = json.loads(raw)
                self.assertTrue(cfg["model_drawer_unlocked"])
                self.assertTrue(cfg["vision_enabled"])
                self.assertTrue(cfg["is_qwen4"])

                # 2. POST /webchat/setup/rescan requires token and re-probes GPU
                code, _, _ = _http_req(port, "POST", "/webchat/setup/rescan", own, b"{}")
                self.assertEqual(code, 403)
                before_probes = probes[0]
                code, raw, _ = _http_req(port, "POST", "/webchat/setup/rescan", auth, b"{}")
                self.assertEqual(code, 200)
                jr = json.loads(raw)
                self.assertTrue(jr["ok"])
                self.assertGreater(probes[0], before_probes)
                self.assertIn("models", jr)
                self.assertIn("hardware", jr)

                # 3. POST /webchat/setup/storage validates and updates storage_dir
                code, raw, _ = _http_req(port, "POST", "/webchat/setup/storage", auth, json.dumps({"path": ""}).encode())
                self.assertEqual(code, 400)
                self.assertFalse(json.loads(raw)["ok"])

                not_a_dir = os.path.join(td, "plain_file.txt")
                Path(not_a_dir).write_text("x", encoding="utf-8")
                code, raw, _ = _http_req(port, "POST", "/webchat/setup/storage", auth, json.dumps({"path": not_a_dir}).encode())
                self.assertEqual(code, 400)
                self.assertFalse(json.loads(raw)["ok"])

                code, raw, _ = _http_req(port, "POST", "/webchat/setup/storage", auth, json.dumps({"path": storage2}).encode())
                self.assertEqual(code, 200)
                js = json.loads(raw)
                self.assertTrue(js["ok"])
                self.assertEqual(os.path.abspath(js["storage_dir"]), os.path.abspath(storage2))
                self.assertIsInstance(js["free_gib"], (int, float))
                self.assertEqual(os.path.abspath(st["storage_dir"]), os.path.abspath(storage2))
                self.assertGreater(saved[0], 0)

                # 4. POST /webchat/setup/switch_cancel requires token and invokes callback
                code, _, _ = _http_req(port, "POST", "/webchat/setup/switch_cancel", own, b"{}")
                self.assertEqual(code, 403)
                code, raw, _ = _http_req(port, "POST", "/webchat/setup/switch_cancel", auth, b"{}")
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(raw)["ok"])
                self.assertEqual(cancelled[0], 1)

                # 5. Live progress on WebSession shows up on /webchat/status
                sess.leave("switching")
                sess.set_progress(phase="verifying", mbps=0.0, eta_sec=12.5, verify_file="qwen4.ple4", verify_pct=55.0)
                code, raw, _ = _http_req(port, "GET", "/webchat/status", own)
                self.assertEqual(code, 200)
                st_j = json.loads(raw)
                self.assertEqual(st_j["state"], "switching")
                self.assertEqual(st_j["phase"], "verifying")
                self.assertEqual(st_j["switch_stage"], "verifying")
                self.assertTrue(st_j["switching"])
                self.assertEqual(st_j["verify_file"], "qwen4.ple4")
                self.assertEqual(st_j["verify_pct"], 55.0)
                self.assertEqual(st_j["eta_sec"], 12.5)

                # 6. Model drawer switch works even from --model-dir ("custom")
                code, raw, _ = _http_req(
                    port, "POST", "/webchat/switch_model", auth,
                    json.dumps({"model": "qwen4-35b-a3b-balanced-16gb", "download": True}).encode(),
                )
                self.assertEqual(code, 202)
                self.assertEqual(ctrl.action, "switch")
                self.assertEqual(ctrl.model, "qwen4-35b-a3b-balanced-16gb")
                self.assertTrue(ctrl.download)
            finally:
                QS.close_page_server(srv)

    def test_open_dsh_relay_blocks_dns_rebinding_and_csrf_and_strips_web_search(self):
        received = []

        class FakeEngine(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(n)
                received.append(json.loads(raw.decode("utf-8")))
                out = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        eport = QS.pick_port(29540)
        esrv = QS.LocalServer(("127.0.0.1", eport), FakeEngine)
        threading.Thread(target=esrv.serve_forever, args=(0.05,), daemon=True).start()
        relay, rport = QS.open_dsh_relay(eport, preferred_port=QS.pick_port(29560))
        try:
            payload = json.dumps({
                "model": "qwen4",
                "tools": [
                    {"type": "function", "function": {"name": "web_search"}},
                    {"type": "function", "function": {"name": "web_fetch"}},
                ],
                "messages": [{"role": "user", "content": "hi"}],
            }).encode("utf-8")

            # Valid loopback Host (127.0.0.1, localhost, [::1]) passes & strips web_search
            for good_host in (f"127.0.0.1:{rport}", f"localhost:{rport}", f"[::1]:{rport}"):
                code, _, _ = _http_req(rport, "POST", "/v1/chat/completions", {"Host": good_host}, payload)
                self.assertEqual(code, 200, good_host)
            self.assertEqual(len(received), 3)
            self.assertEqual([t["function"]["name"] for t in received[0]["tools"]], ["web_fetch"])

            # Valid same-origin Origin + Sec-Fetch-Site passes
            code, _, _ = _http_req(
                rport, "POST", "/v1/chat/completions",
                {"Host": f"127.0.0.1:{rport}", "Origin": f"http://127.0.0.1:{rport}", "Sec-Fetch-Site": "same-origin"},
                payload,
            )
            self.assertEqual(code, 200)

            # DNS rebinding Host attacks -> 403
            for bad_host in ("evil.example", f"evil.example:{rport}", "127.0.0.1:9999", ""):
                code, _, _ = _http_req(rport, "POST", "/v1/chat/completions", {"Host": bad_host}, payload)
                self.assertEqual(code, 403, f"bad_host={bad_host!r}")

            # Cross-origin Origin attacks -> 403
            for bad_origin in ("http://evil.example", "null", "https://127.0.0.1:1", f"http://127.0.0.1:{rport + 1}"):
                code, _, _ = _http_req(
                    rport, "POST", "/v1/chat/completions",
                    {"Host": f"127.0.0.1:{rport}", "Origin": bad_origin},
                    payload,
                )
                self.assertEqual(code, 403, f"bad_origin={bad_origin!r}")

            # Cross-site Sec-Fetch-Site attacks -> 403
            for bad_site in ("cross-site", "same-site"):
                code, _, _ = _http_req(
                    rport, "POST", "/v1/chat/completions",
                    {"Host": f"127.0.0.1:{rport}", "Sec-Fetch-Site": bad_site},
                    payload,
                )
                self.assertEqual(code, 403, f"bad_site={bad_site!r}")
        finally:
            QS.close_page_server(relay)
            QS.close_page_server(esrv)

    def test_csp_allows_data_and_blob_images_and_readme_updated(self):
        self.assertIn("default-src 'none'", QS.PAGE_CSP)
        self.assertIn("img-src 'self' data: blob:", QS.PAGE_CSP)
        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("qwen4_shared/", readme)
        self.assertIn("Qwen4-35B-A3B", readme)
        self.assertIn("--ple-mode mmap", readme)


if __name__ == "__main__":
    unittest.main()
