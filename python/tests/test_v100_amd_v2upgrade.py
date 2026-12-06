# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for:
1. One-click Qwen4 v1 -> v2 upgrade detection, API (/webchat/setup/start & /webchat/switch_model),
   zero-byte shared sidecar reuse, non-destructive v1 preservation, and chat.html UI integration.
2. NVIDIA Tesla V100 (16 GB / 32 GB / 2x V100) GPU detection, Qwen4 auto-planning, and CLI launch args.
3. AMD Radeon RDNA 3/4 (RX 9070 XT 16 GB gfx1201, RX 7900 XT 20 GB gfx1100, RX 7900 XTX 24 GB gfx1100,
   MI250/MI300) rocm-smi & amd-smi parsing, Qwen4 planning, Quickstart readiness, and Linux HIP library discovery.

Runs strictly on CPU (no CUDA/HIP initialization, no external network calls).
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from yasakani import cli as ycli
from yasakani import gpu as ygpu
from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_native as qnat

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"
CHAT_HTML = REPO_ROOT / "quickstart" / "chat.html"

QS = None
if QS_PATH.is_file():
    _spec = importlib.util.spec_from_file_location("yasakani_quickstart_v066_lanef", QS_PATH)
    assert _spec is not None and _spec.loader is not None
    QS = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(QS)


def _http_req(port: int, method: str, path: str, headers: dict | None = None, body: bytes | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        hdrs = dict(headers or {})
        if body is not None and "Content-Type" not in hdrs:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=hdrs)
        r = conn.getresponse()
        return r.status, r.read(), r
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


def _make_mock_qwen4_payloads():
    payloads = {
        "qwen4-35b-a3b-max-quality-32gb.yskn": b"YQK4" + b"1" * 96,
        "qwen4-35b-a3b-max-quality-32gb-v2.yskn": b"YQK4" + b"2" * 128,
        "qwen4-35b-a3b-high-quality-24gb.yskn": b"YQK4" + b"3" * 88,
        "qwen4-35b-a3b-high-quality-24gb-v2.yskn": b"YQK4" + b"4" * 120,
        "qwen4-35b-a3b-quality-16gb.yskn": b"YQK4" + b"5" * 80,
        "qwen4-35b-a3b-quality-16gb-v2.yskn": b"YQK4" + b"6" * 112,
        "qwen4-35b-a3b-speed-light-12gb.yskn": b"YQK4" + b"7" * 72,
        "qwen4-35b-a3b-speed-light-12gb-v2.yskn": b"YQK4" + b"8" * 104,
        "qwen4.ple4": b"PLE4" + b"P" * 160,
        "qwen4.ple8": b"PLE8" + b"Q" * 240,
        "q4_dflash2_q8.yskn": b"YQD2" + b"D" * 96,
        "qwen4_vision_q8.yskn": b"YQV4" + b"V" * 96,
        "tiktoken.model": b"tok_vocab\n",
        "tokenizer_config.json": b'{"tokenizer_class":"Qwen4Tokenizer"}\n',
        "config.json": b'{"architectures":["Qwen4ForCausalLM"],"model_type":"qwen4_moe"}\n',
        "generation_config.json": b'{"do_sample":true}\n',
        "preprocessor_config.json": b'{"image_processor_type":"Qwen4ImageProcessor"}\n',
        "processor_config.json": b'{"processor_class":"Qwen4Processor"}\n',
        "encoding_qwen4.py": b"# encoding\n",
        "processing_qwen4.py": b"# processing\n",
        "qwen4_detector.py": b"# detector\n",
        "tokenization_qwen4.py": b"# tokenization\n",
        "LICENSE": b"Apache-2.0\n",
    }
    specs = {fn: (len(data), hashlib.sha256(data).hexdigest()) for fn, data in payloads.items()}
    return payloads, specs


def _populate_legacy_v1_folder(home: Path, model_key: str, payloads: dict, ple_file: str = "qwen4.ple4"):
    assert QS is not None
    info = QS.MODELS[model_key]
    v1_name = info["legacy_weights_file"]
    mdir = home / "models" / model_key
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / v1_name).write_bytes(payloads[v1_name])
    for fn in list(QS.QWEN4_SHARED_BASE_FILES) + [ple_file, "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn"]:
        (mdir / fn).write_bytes(payloads[fn])
    manifest = {
        "format_version": 1,
        "architecture": "qwen4_moe",
        "arch": "qwen4_moe",
        "model_id": model_key,
        "profile": info["profile"],
        "weights": v1_name,
        "ple": ple_file,
        "dflash2": "q4_dflash2_q8.yskn",
        "vision": "qwen4_vision_q8.yskn",
        "files": {
            "weights": v1_name,
            "ple": ple_file,
            ("ple8" if ple_file.endswith(".ple8") else "ple4"): ple_file,
            "draft": "q4_dflash2_q8.yskn",
            "vision": "qwen4_vision_q8.yskn",
            "tokenizer": "tiktoken.model",
        },
        "sha256": {
            v1_name: hashlib.sha256(payloads[v1_name]).hexdigest(),
            ple_file: hashlib.sha256(payloads[ple_file]).hexdigest(),
        },
    }
    (mdir / "yasakani.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return mdir, v1_name


@unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
class TestOneClickV1ToV2Upgrade(unittest.TestCase):
    EXPECTED_V2_GIB = {
        "qwen4-35b-a3b-max-quality-32gb": 17.92,
        "qwen4-35b-a3b-quality-24gb": 16.59,
        "qwen4-35b-a3b-balanced-16gb": 14.59,
        "qwen4-35b-a3b-compact-12gb": 10.84,
    }

    def test_v1_detection_reports_exact_v2_upgrade_gib_across_all_four_tiers(self):
        payloads, _ = _make_mock_qwen4_payloads()
        gpu32 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "cc": (12, 0), "total": 32607, "used": 800, "driver": "616.92"}
        ram64 = {"total_mib": 65536, "available_mib": 48000}
        with tempfile.TemporaryDirectory(prefix="yskn_v2gib_") as td:
            home = Path(td)
            for mkey in self.EXPECTED_V2_GIB:
                _populate_legacy_v1_folder(home, mkey, payloads)
            models = QS.build_setup_models(str(home), gpu32, st={}, ram=ram64)
            by_k = {m["key"]: m for m in models}
            for mkey, want_gib in self.EXPECTED_V2_GIB.items():
                row = by_k[mkey]
                self.assertTrue(row["installed"], mkey)
                self.assertEqual(row["weights_generation"], "v1", mkey)
                self.assertTrue(row["v2_upgrade_available"], mkey)
                self.assertAlmostEqual(row["v2_upgrade_gib"], want_gib, places=2, msg=mkey)
                self.assertEqual(row["net_download_gib"], 0.0, mkey)
                self.assertIn("qwen4_shared/", row["shared_note"])
                self.assertIn("qwen4_shared/", row["shared_note_ja"])
            # Non-Qwen4 models never claim v2_upgrade_available
            self.assertFalse(by_k["quality"]["v2_upgrade_available"])
            self.assertIsNone(by_k["quality"]["v2_upgrade_gib"])

    def test_one_click_v2_upgrade_reuses_sidecars_zero_bytes_and_preserves_v1(self):
        """Even on a 64 GB RAM machine where auto-PLE prefers .ple8, upgrading a .ple4 v1 folder
        must download ONLY *-v2.yskn (0 B sidecar re-download), keep v1 intact, verify SHA-256,
        update yasakani.json to v2, and flip build_setup_models() to weights_generation='v2'."""
        payloads, specs = _make_mock_qwen4_payloads()
        mkey = "qwen4-35b-a3b-balanced-16gb"
        v2_name = QS.MODELS[mkey]["weights_file"]
        ram64 = {"total_mib": 65536, "available_mib": 48000}
        gpu16 = {"index": 0, "name": "Tesla V100-SXM2-16GB", "cc": (7, 0), "total": 16384, "used": 250, "driver": "580.88"}

        with tempfile.TemporaryDirectory(prefix="yskn_v1_to_v2_") as td:
            home = Path(td)
            mdir, v1_name = _populate_legacy_v1_folder(home, mkey, payloads, ple_file="qwen4.ple4")

            # Before upgrade: detected as v1 with exact v2_upgrade_gib = 14.59
            before = {m["key"]: m for m in QS.build_setup_models(str(home), gpu16, st={}, ram=ram64)}[mkey]
            self.assertEqual(before["weights_generation"], "v1")
            self.assertTrue(before["v2_upgrade_available"])
            self.assertAlmostEqual(before["v2_upgrade_gib"], 14.59, places=2)

            fetched = []
            progress_phases = []

            def fake_fetch(url, dst, progress=None, cancel_event=None):
                fn = url.rsplit("/", 1)[-1]
                fetched.append(fn)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                data = payloads[fn]
                with open(dst, "wb") as f:
                    f.write(data)
                if progress is not None:
                    progress(len(data), len(data), 120.0, 0.0)

            with mock.patch.object(QS, "QWEN4_HF_FILES", specs):
                plan = QS.plan_qwen4_download(str(home), mkey, ram=ram64, upgrade_v2=True)
                self.assertEqual([x["filename"] for x in plan["files_to_download"]], [v2_name])
                self.assertEqual(plan["ple_file"], "qwen4.ple4")
                rc = QS.fetch_qwen4_model(
                    _NullUI(), str(home), mkey, str(mdir), ram=ram64,
                    fetch=fake_fetch,
                    progress_cb=lambda **kw: progress_phases.append(kw.get("phase")),
                    upgrade_v2=True,
                )

            self.assertEqual(rc, 0)
            # Only *-v2.yskn downloaded; shared sidecars (.ple4, DFlash2, Vision, tokenizer) = 0 B re-download!
            self.assertEqual(fetched, [v2_name])
            self.assertTrue({"downloading", "verifying", "linking"}.issubset(set(progress_phases)))
            # Legacy v1 weights preserved byte-for-byte
            self.assertTrue((mdir / v1_name).is_file())
            self.assertEqual((mdir / v1_name).read_bytes(), payloads[v1_name])
            # New v2 weights written & manifest updated to v2
            self.assertTrue((mdir / v2_name).is_file())
            self.assertEqual((mdir / v2_name).read_bytes(), payloads[v2_name])
            manifest = json.loads((mdir / "yasakani.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["weights"], v2_name)
            self.assertEqual(manifest["files"]["weights"], v2_name)
            self.assertEqual(manifest["sha256"][v2_name], specs[v2_name][1])
            # Shared dir populated with reused sidecars
            self.assertTrue((home / "qwen4_shared" / "qwen4.ple4").is_file())
            # After upgrade: build_setup_models reports v2 & v2_upgrade_available=False
            after = {m["key"]: m for m in QS.build_setup_models(str(home), gpu16, st={}, ram=ram64)}[mkey]
            self.assertTrue(after["installed"])
            self.assertEqual(after["weights_generation"], "v2")
            self.assertFalse(after["v2_upgrade_available"])
            self.assertIsNone(after["v2_upgrade_gib"])

    def test_http_endpoints_setup_start_and_switch_model_accept_upgrade_v2_even_when_current(self):
        payloads, specs = _make_mock_qwen4_payloads()
        mkey = "qwen4-35b-a3b-balanced-16gb"
        v2_name = QS.MODELS[mkey]["weights_file"]
        gpu16 = {"index": 0, "uuid": "GPU-v100-0", "name": "Tesla V100-SXM2-16GB", "cc": (7, 0),
                 "total": 16384, "used": 250, "driver": "580.88"}

        with tempfile.TemporaryDirectory(prefix="yskn_http_v2_") as td:
            home = Path(td)
            mdir, v1_name = _populate_legacy_v1_folder(home, mkey, payloads)
            # Fake already-installed engine + venv so SetupManager._run_real skips engine/venv downloads
            edir = home / "engine"
            edir.mkdir(parents=True)
            (edir / "yskn.dll").write_bytes(b"MZ")
            (edir / "yskn_qwen4.dll").write_bytes(b"MZ")
            (edir / "libyskn.so").write_bytes(b"\x7fELF")
            (edir / "libyskn_qwen4.so").write_bytes(b"\x7fELF")
            (edir / "pyproject.toml").write_text("[project]\nname='yasakani'\n", encoding="utf-8")
            vpy = Path(QS.venv_python(str(home / "venv")))
            vpy.parent.mkdir(parents=True, exist_ok=True)
            vpy.write_bytes(b"")

            st = {
                "engine_sha": QS.ENGINE_SHA256,
                "venv_ok": True,
                "model": mkey,
                "models_downloaded": {mkey: True},
                "models_ok": {mkey: True},
            }
            watch = QS.GpuWatch(gpu16, query=lambda: [dict(gpu16)])
            args = QS.parse_args(["--skip-checks"])
            mgr = QS.SetupManager(
                _NullUI(), args, str(home), str(home / "state.json"), st, lambda: None,
                gpu16, watch, "other", 13000, None, str(home),
            )
            ctrl = QS.ControlRequest()
            # Simulate active chat session currently running v1 of the SAME model
            sess = QS.WebSession(mkey, engine_port=18765, installed=(mkey,), available=QS.MODEL_ORDER, is_qwen4=True)
            port = QS.pick_port(29610)
            handler = QS.make_web_handler(
                b"<html></html>",
                {"lang": "en", "model": mkey, "version": QS.QS_VERSION, "storage_dir": str(home)},
                None, port, None, ctrl, sess, gpu=watch, setup=mgr,
            )
            srv = QS.LocalServer(("127.0.0.1", port), handler)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            try:
                own = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
                auth = dict(own)
                auth[QS.ControlRequest.HEADER] = ctrl.token

                # 1. GET /webchat/setup/state exposes v2_upgrade_available=True & v2_upgrade_gib=14.59
                code, raw, _ = _http_req(port, "GET", "/webchat/setup/state", own)
                self.assertEqual(code, 200)
                jstate = json.loads(raw)
                row = {m["key"]: m for m in jstate["models"]}[mkey]
                self.assertTrue(row["v2_upgrade_available"])
                self.assertAlmostEqual(row["v2_upgrade_gib"], 14.59, places=2)

                # 2. Non-Qwen4 model rejects upgrade_v2=True with 400
                code, _, _ = _http_req(
                    port, "POST", "/webchat/setup/start", auth,
                    json.dumps({"model": "quality", "upgrade_v2": True}).encode(),
                )
                self.assertEqual(code, 400)

                # 3. POST /webchat/setup/start with upgrade_v2=True executes real v1->v2 upgrade path
                fetched = []

                def fake_dl(url, dst, progress=None, cancel_event=None):
                    fn = url.rsplit("/", 1)[-1]
                    fetched.append(fn)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with open(dst, "wb") as f:
                        f.write(payloads[fn])

                with mock.patch.object(QS, "QWEN4_HF_FILES", specs), \
                     mock.patch.object(QS, "download", fake_dl), \
                     mock.patch.object(QS, "pillow_ok", return_value=True), \
                     mock.patch.object(QS, "linux_venv_needs_update", return_value=(False, "fp")):
                    code, raw, _ = _http_req(
                        port, "POST", "/webchat/setup/start", auth,
                        json.dumps({"model": mkey, "upgrade_v2": True}).encode(),
                    )
                    self.assertEqual(code, 202, raw)
                    self.assertTrue(json.loads(raw)["upgrade_v2"])
                    self.assertTrue(mgr.done_event.wait(10), mgr.state())

                self.assertEqual(fetched, [v2_name])
                self.assertTrue((mdir / v1_name).is_file())
                self.assertTrue((mdir / v2_name).is_file())

                # Re-query /webchat/setup/state: now v2!
                code, raw, _ = _http_req(port, "GET", "/webchat/setup/state", own)
                row2 = {m["key"]: m for m in json.loads(raw)["models"]}[mkey]
                self.assertEqual(row2["weights_generation"], "v2")
                self.assertFalse(row2["v2_upgrade_available"])
                self.assertIsNone(row2["v2_upgrade_gib"])

                # 4. POST /webchat/switch_model on the SAME active model:
                #    without upgrade_v2 -> 409 conflict; with upgrade_v2=True -> 202 accepted!
                code, _, _ = _http_req(
                    port, "POST", "/webchat/switch_model", auth,
                    json.dumps({"model": mkey}).encode(),
                )
                self.assertEqual(code, 409)
                code, raw, _ = _http_req(
                    port, "POST", "/webchat/switch_model", auth,
                    json.dumps({"model": mkey, "download": True, "upgrade_v2": True}).encode(),
                )
                self.assertEqual(code, 202, raw)
                ans = json.loads(raw)
                self.assertTrue(ans["upgrade_v2"])
                self.assertEqual(ctrl.action, "switch")
                self.assertEqual(ctrl.model, mkey)
                self.assertTrue(ctrl.download)
                self.assertTrue(ctrl.upgrade_v2)
            finally:
                mgr.cancel()
                if mgr._thread is not None:
                    mgr._thread.join(timeout=3)
                QS.close_page_server(srv)

    def test_chat_html_v2_upgrade_ui_markers_i18n_and_node_syntax(self):
        html = CHAT_HTML.read_text(encoding="utf-8")
        # Both #setup model cards and #model_drawer must expose the v2 upgrade badge & button
        for marker in (
            "v2_upgrade_available",
            "v2_upgrade_gib",
            "v2 に更新（+{g} GB）",
            "Upgrade to v2 (+{g} GB)",
            "現在 v1 使用中（そのまま起動可）",
            "Using v1 (ready as-is)",
            "startV2Upgrade",
            "upgrade_v2: true",
            "data-upgrade-v2",
            "mcard-v2-row",
            "v2-upg-btn",
        ):
            self.assertIn(marker, html, marker)

        node = shutil.which("node")
        if not node:
            self.skipTest("node is not on PATH")
        script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
        with tempfile.TemporaryDirectory(prefix="yskn_v2_js_") as td:
            js_file = Path(td) / "chat.js"
            js_file.write_text(script, encoding="utf-8")
            r = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)

            text_obj = re.search(r"const CSV = [^\n]+\nconst TEXT = \{.*?\n\};", script, re.S).group(0)
            v2_fn = re.search(r"function v2UpgradeLabel\(m\) \{.*?\n\}", script, re.S).group(0)
            harness = "\n".join([
                text_obj,
                "let L = TEXT.ja;",
                "const t = (k, v) => String(L[k] !== undefined ? L[k] : k).replace(/\\{(\\w+)\\}/g, (m, a) => (v && a in v ? v[a] : m));",
                v2_fn,
                "const ja16 = v2UpgradeLabel({ v2_upgrade_gib: 14.59 });",
                "const ja12 = v2UpgradeLabel({ v2_upgrade_gib: 10.84 });",
                "L = TEXT.en;",
                "const en24 = v2UpgradeLabel({ v2_upgrade_gib: 16.59 });",
                "const en32 = v2UpgradeLabel({ v2_upgrade_gib: 17.92 });",
                "console.log(JSON.stringify({ ja16, ja12, en24, en32 }));",
            ])
            h_file = Path(td) / "v2_labels.js"
            h_file.write_text(harness, encoding="utf-8")
            r2 = subprocess.run([node, str(h_file)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            out = json.loads(r2.stdout)
            self.assertEqual(out["ja16"], "v2 に更新（+14.6 GB）")
            self.assertEqual(out["ja12"], "v2 に更新（+10.8 GB）")
            self.assertEqual(out["en24"], "Upgrade to v2 (+16.6 GB)")
            self.assertEqual(out["en32"], "Upgrade to v2 (+17.9 GB)")


class TestV100Support(unittest.TestCase):
    V100_16_ROW = "0, GPU-v1000000-0000, Tesla V100-SXM2-16GB, 7.0, 16384, 228, 580.88"
    V100_32_ROW = "0, GPU-v1003200-0000, Tesla V100-SXM2-32GB, 7.0, 32768, 320, 580.88"
    V100_2X_ROWS = (
        "0, GPU-v1000000-0000, Tesla V100-SXM2-16GB, 7.0, 16384, 228, 580.88\n"
        "1, GPU-v1001111-1111, Tesla V100-SXM2-16GB, 7.0, 16384, 32, 580.88\n"
    )

    def test_v100_16gb_detection_planning_and_quickstart_readiness(self):
        gs = ygpu.parse(self.V100_16_ROW)
        self.assertEqual(len(gs), 1)
        g = gs[0]
        self.assertEqual(g.compute_cap, (7, 0))
        self.assertEqual(g.arch, "ok")
        self.assertTrue(g.is_v100)
        self.assertFalse(g.is_rocm)
        self.assertEqual(g.backend, "cuda")
        self.assertNotIn("no code", ygpu.describe(g))
        det = ygpu.detect(0, environ={"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}, gpus=gs)
        note = ygpu.untested_note(det)
        self.assertIsNotNone(note)
        self.assertNotIn("will probably not start", note)

        # Auto plan on V100 16GB: v2_q16 (P3) fits 32K-64K ctx!
        p_auto = qplan.plan_qwen4(
            gpu=g, ram_total_mib=65536, ram_avail_mib=48000, os_name="posix",
        )
        self.assertEqual(p_auto.profile.code, "P3")
        self.assertGreaterEqual(p_auto.max_ctx, 32_768)
        self.assertLessEqual(p_auto.max_ctx, 65_536)
        self.assertEqual(p_auto.gpu_arch, "sm_70")
        self.assertEqual(p_auto.gpu_backend, "cuda")
        kw = p_auto.to_engine_kwargs()
        self.assertEqual(kw["max_ctx"], p_auto.max_ctx)
        self.assertEqual(kw["kv_mode"], qnat.KV_ROTG4)
        self.assertEqual(p_auto.to_env()["YSKN_Q4_PROFILE"], "P3")

        # V100 16GB with v2_light12 (P4) + DFlash2 Q8: comfortable long context (>= 256K)!
        p_light = qplan.plan_qwen4(
            gpu=g, profile="v2_light12", drafter="dflash2_q8",
            ram_total_mib=65536, ram_avail_mib=48000, os_name="posix",
        )
        self.assertEqual(p_light.profile.code, "P4")
        self.assertEqual(p_light.draft_mode_code, qnat.DRAFT_DFLASH2)
        self.assertGreaterEqual(p_light.max_ctx, 262_144)

        if QS is not None:
            qgs = QS.parse_gpus(self.V100_16_ROW)
            self.assertEqual(QS.gpu_verdict(qgs[0]), "other")
            self.assertEqual(QS.driver_verdict(qgs[0]["driver"]), "ok")
            models = {m["key"]: m for m in QS.build_setup_models(None, qgs[0], ram={"total_mib": 32768, "available_mib": 24000})}
            self.assertTrue(models["qwen4-35b-a3b-balanced-16gb"]["fits"])
            self.assertTrue(models["qwen4-35b-a3b-compact-12gb"]["fits"])
            self.assertTrue(models["qwen4-35b-a3b-balanced-16gb"]["qwen4_recommended"])
            self.assertGreaterEqual(models["qwen4-35b-a3b-balanced-16gb"]["est_context"], 32_768)

    def test_v100_32gb_runs_v2_max32_with_1m_ctx_and_addons(self):
        gs = ygpu.parse(self.V100_32_ROW)
        g = gs[0]
        self.assertEqual((g.compute_cap, g.arch, g.total_mib), ((7, 0), "ok", 32768))
        p32 = qplan.plan_qwen4(
            gpu=g, drafter="dflash2_q8", vision="q8",
            ram_total_mib=65536, ram_avail_mib=48000, os_name="posix",
        )
        self.assertEqual(p32.profile.code, "P1")
        self.assertEqual(p32.max_ctx, 1_048_576)
        self.assertEqual(p32.draft_mode_code, qnat.DRAFT_DFLASH2)
        self.assertTrue(p32.vision)
        self.assertEqual(p32.gpu_arch, "sm_70")

        if QS is not None:
            qgs = QS.parse_gpus(self.V100_32_ROW)
            self.assertEqual(QS.gpu_verdict(qgs[0]), "other")
            models = {m["key"]: m for m in QS.build_setup_models(None, qgs[0], ram={"total_mib": 65536, "available_mib": 48000})}
            for key in QS.QWEN4_MODEL_ORDER:
                self.assertTrue(models[key]["fits"], key)
            self.assertTrue(models["qwen4-35b-a3b-max-quality-32gb"]["qwen4_recommended"])
            self.assertEqual(models["qwen4-35b-a3b-max-quality-32gb"]["est_context"], 1_048_576)

    def test_dual_v100_16gb_device_isolation_tp2_and_cli_qwen4_plan(self):
        gs = ygpu.parse(self.V100_2X_ROWS)
        self.assertEqual(len(gs), 2)
        env_single = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        det1 = ygpu.detect(1, environ=env_single, gpus=gs)
        self.assertEqual(det1.gpu.index, 1)
        self.assertEqual(det1.gpu.uuid, "GPU-v1001111-1111")

        # Single-GPU launch on --device 1 isolates GPU 1 via CUDA_VISIBLE_DEVICES and opens device 0
        env_mut = dict(env_single)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            opened = ycli._visible_gpu(det1, 1, environ=env_mut, cuda_started=False)
        self.assertEqual(opened, 0)
        self.assertEqual(env_mut["CUDA_VISIBLE_DEVICES"], "GPU-v1001111-1111")

        # 2xV100 TP=2 keeps both GPUs visible and returns rank 0
        env_tp2 = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "YSKN_DEVICES": "0,1"}
        det_tp = ygpu.detect(0, environ=env_tp2, gpus=gs)
        self.assertIsNone(ygpu.visible_only(det_tp, env_tp2))
        self.assertEqual(ycli._visible_gpu(det_tp, 0, environ=env_tp2, cuda_started=False), 0)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env_tp2)

        # CLI _qwen4_plan on GPU 1 of 2xV100 16GB with v2_light12 + DFlash2 Q8 generates clean launch params
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory(prefix="yskn_2xv100_") as td:
            root = Path(td)
            w = root / "qwen4-35b-a3b-speed-light-12gb-v2.yskn"
            pl = root / "qwen4.ple4"
            df = root / "q4_dflash2_q8.yskn"
            w.write_bytes(b"YQK4" + b"\x00" * 16)
            pl.write_bytes(b"PLE4" + b"\x00" * 16)
            df.write_bytes(b"YQD2" + b"\x00" * 16)
            meta = {"profile": "P4", "files": {"weights": w.name, "ple4": pl.name, "draft": df.name}}
            args = parser.parse_args(["serve", "--device", "1", "--ple-mode", "q4_pinned"])
            info = ycli._qwen4_resolve_files(root, meta, args)
            orig_stat = Path.stat

            def _fake_stat(self_p, *a, **kw):
                st = orig_stat(self_p, *a, **kw)
                if self_p == w:
                    return types.SimpleNamespace(st_size=11641580288, st_mode=st.st_mode)
                return st

            with mock.patch.object(Path, "stat", _fake_stat):
                plan, ple_mode, kv_mode, used_det = ycli._qwen4_plan(info, args, det=det1)
            self.assertEqual(plan.profile.code, "P4")
            self.assertEqual(plan.draft_mode_code, qnat.DRAFT_DFLASH2)
            self.assertGreaterEqual(plan.max_ctx, 262_144)
            self.assertEqual(ple_mode, "q4_pinned")
            self.assertEqual(kv_mode, "rotg4")
            self.assertEqual(used_det.gpu.index, 1)


class TestAmdRadeonRocmSupport(unittest.TestCase):
    ROCM_RX9070XT = json.dumps({
        "card0": {
            "Card Series": "AMD Radeon RX 9070 XT",
            "GFX Version": "gfx1201",
            "VRAM Total Memory (B)": str(16 * (1 << 30)),
            "VRAM Total Used Memory (B)": str(320 * (1 << 20)),
        }
    })
    ROCM_RX7900XT = json.dumps({
        "card0": {
            "Card Series": "AMD Radeon RX 7900 XT",
            "GFX Version": "gfx1100",
            "VRAM Total Memory (B)": str(20 * (1 << 30)),
            "VRAM Total Used Memory (B)": str(384 * (1 << 20)),
        }
    })
    ROCM_RX7900XTX = json.dumps({
        "card0": {
            "Card Series": "AMD Radeon RX 7900 XTX",
            "GFX Version": "gfx1100",
            "VRAM Total Memory (B)": str(24 * (1 << 30)),
            "VRAM Total Used Memory (B)": str(384 * (1 << 20)),
        }
    })
    ROCM_MI300X = json.dumps({
        "card0": {
            "Card Series": "AMD Instinct MI300X",
            "VRAM Total Memory (B)": str(192 * (1 << 30)),
            "VRAM Total Used Memory (B)": str(512 * (1 << 20)),
        }
    })
    AMD_SMI_RX9070XT = json.dumps([
        {
            "gpu": 0,
            "asic": {"market_name": "AMD Radeon RX 9070 XT", "target_graphics_version": "gfx1201"},
            "vram": {"size": {"value": 16384, "unit": "MB"}, "used": {"value": 256, "unit": "MB"}},
        }
    ])

    def test_rocm_smi_and_amd_smi_parsing_for_rdna3_rdna4_and_cdna(self):
        g_9070 = ygpu.parse_rocm_smi_json(self.ROCM_RX9070XT)[0]
        self.assertEqual(g_9070.name, "AMD Radeon RX 9070 XT")
        self.assertEqual(g_9070.total_mib, 16384)
        self.assertEqual(g_9070.used_mib, 320)
        self.assertEqual(g_9070.rocm_arch, "gfx1201")
        self.assertTrue(g_9070.is_rocm)
        self.assertEqual(g_9070.backend, "rocm")
        self.assertEqual(g_9070.arch_label, "ROCm gfx1201")
        self.assertNotIn("no code", ygpu.describe(g_9070))

        g_7900xtx = ygpu.parse_rocm_smi_json(self.ROCM_RX7900XTX)[0]
        self.assertEqual((g_7900xtx.total_mib, g_7900xtx.rocm_arch), (24576, "gfx1100"))

        g_mi300 = ygpu.parse_rocm_smi_json(self.ROCM_MI300X)[0]
        self.assertEqual((g_mi300.total_mib, g_mi300.rocm_arch), (196608, "gfx942"))

        # amd-smi JSON parsing & query fallback
        g_amdsmi = ygpu.parse_amd_smi_json(self.AMD_SMI_RX9070XT)[0]
        self.assertEqual((g_amdsmi.name, g_amdsmi.total_mib, g_amdsmi.used_mib, g_amdsmi.rocm_arch),
                         ("AMD Radeon RX 9070 XT", 16384, 256, "gfx1201"))
        fake_proc = subprocess.CompletedProcess(["amd-smi"], 0, stdout=self.AMD_SMI_RX9070XT, stderr="")
        found = ygpu.query(
            environ={"YASAKANI_NVIDIA_SMI": "none", "YASAKANI_ROCM_SMI": "none", "YASAKANI_AMD_SMI": "/opt/rocm/bin/amd-smi"},
            run=lambda *a, **kw: fake_proc,
        )
        self.assertIsNotNone(found)
        self.assertEqual(found[0].rocm_arch, "gfx1201")

        # Multi-GPU AMD ROCm does not emit bogus nvidia-smi UUID warnings in cli._visible_gpu
        dual_rocm = ygpu.parse_rocm_smi_json(json.dumps({
            "card0": {"Card Series": "AMD Radeon RX 9070 XT", "GFX Version": "gfx1201",
                      "VRAM Total Memory (B)": str(16 * (1 << 30)), "VRAM Total Used Memory (B)": "268435456"},
            "card1": {"Card Series": "AMD Radeon RX 7900 XTX", "GFX Version": "gfx1100",
                      "VRAM Total Memory (B)": str(24 * (1 << 30)), "VRAM Total Used Memory (B)": "268435456"},
        }))
        det = ygpu.detect(1, environ={}, gpus=dual_rocm)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            dev = ycli._visible_gpu(det, 1, environ={}, cuda_started=False)
        self.assertEqual(dev, 1)
        self.assertNotIn("nvidia-smi", err.getvalue())

    def test_qwen4_plans_for_rx9070xt_16gb_rx7900xt_20gb_and_rx7900xtx_24gb(self):
        # 1. RX 9070 XT 16 GB (gfx1201): auto picks P3 (v2_q16, 32K-64K ctx); v2_light12 + DF2 fits >=256K
        g_9070 = ygpu.parse_rocm_smi_json(self.ROCM_RX9070XT)[0]
        p_9070 = qplan.plan_qwen4(gpu=g_9070, ram_total_mib=65536, ram_avail_mib=48000, os_name="posix")
        self.assertEqual(p_9070.profile.code, "P3")
        self.assertGreaterEqual(p_9070.max_ctx, 32_768)
        self.assertEqual((p_9070.gpu_backend, p_9070.gpu_arch), ("rocm", "gfx1201"))

        # 2. RX 7900 XT 20 GB (gfx1100): fits P2 (v2_hq24) with 256K ctx!
        g_7900xt = ygpu.parse_rocm_smi_json(self.ROCM_RX7900XT)[0]
        p_7900xt = qplan.plan_qwen4(gpu=g_7900xt, ram_total_mib=65536, ram_avail_mib=48000, os_name="posix")
        self.assertEqual(p_7900xt.profile.code, "P2")
        self.assertGreaterEqual(p_7900xt.max_ctx, 262_144)
        self.assertEqual((p_7900xt.gpu_backend, p_7900xt.gpu_arch), ("rocm", "gfx1100"))

        # 3. RX 7900 XTX 24 GB (gfx1100): P2 (v2_hq24) fits full 1M ctx!
        g_7900xtx = ygpu.parse_rocm_smi_json(self.ROCM_RX7900XTX)[0]
        p_7900xtx = qplan.plan_qwen4(gpu=g_7900xtx, ram_total_mib=65536, ram_avail_mib=48000, os_name="posix")
        self.assertEqual(p_7900xtx.profile.code, "P2")
        self.assertEqual(p_7900xtx.max_ctx, 1_048_576)
        self.assertEqual((p_7900xtx.gpu_backend, p_7900xtx.gpu_arch), ("rocm", "gfx1100"))

        if QS is not None:
            # Quickstart fallback query_gpus + driver_verdict + build_hardware_info + build_setup_models
            fake_rocm = subprocess.CompletedProcess(["rocm-smi"], 0, stdout=self.ROCM_RX7900XTX, stderr="")
            qgs = QS.query_gpus(
                run=lambda *a, **kw: fake_rocm,
                environ={"YASAKANI_NVIDIA_SMI": "none", "YASAKANI_ROCM_SMI": "/opt/rocm/bin/rocm-smi"},
            )
            self.assertEqual(len(qgs), 1)
            self.assertEqual(qgs[0]["name"], "AMD Radeon RX 7900 XTX")
            self.assertEqual(qgs[0]["rocm_arch"], "gfx1100")
            self.assertEqual(QS.gpu_verdict(qgs[0]), "other")
            self.assertEqual(QS.driver_verdict(qgs[0]["driver"]), "ok")
            hw = QS.build_hardware_info(qgs[0], cuda=None, lang="en")
            self.assertEqual(hw["driver_verdict"], "ok")
            self.assertEqual(hw["gpu"]["backend"], "rocm")
            self.assertEqual(hw["gpu"]["rocm_arch"], "gfx1100")
            self.assertEqual(hw["gpu"]["verdict"], "other")

            # RX 7900 XTX 24 GB fits P2 (v2_hq24) with 1M ctx; RX 7900 XT 20 GB fits P2 with 256K ctx
            m_xtx = {m["key"]: m for m in QS.build_setup_models(None, qgs[0], ram={"total_mib": 65536, "available_mib": 48000})}
            self.assertTrue(m_xtx["qwen4-35b-a3b-quality-24gb"]["fits"])
            self.assertTrue(m_xtx["qwen4-35b-a3b-quality-24gb"]["qwen4_recommended"])
            self.assertEqual(m_xtx["qwen4-35b-a3b-quality-24gb"]["est_context"], 1_048_576)

            g_xt_qs = QS.parse_rocm_smi_json(self.ROCM_RX7900XT)[0]
            self.assertTrue(QS.model_fits_vram("qwen4-35b-a3b-quality-24gb", total_mib=g_xt_qs["total"]))
            self.assertIn(
                "qwen4-35b-a3b-quality-24gb",
                QS.compatible_models(False, speed_fits=True, max32_fits=False, total_mib=g_xt_qs["total"]),
            )
            m_xt = {m["key"]: m for m in QS.build_setup_models(None, g_xt_qs, ram={"total_mib": 65536, "available_mib": 48000})}
            self.assertTrue(m_xt["qwen4-35b-a3b-quality-24gb"]["fits"])
            self.assertGreaterEqual(m_xt["qwen4-35b-a3b-quality-24gb"]["est_context"], 262_144)

        # CLI memory warning mentions "HIP graph" for ROCm GPUs (while preserving "CUDA graph" for NVIDIA)
        full_rocm = ygpu.GpuInfo(
            index=0, name="AMD Radeon RX 9070 XT", uuid=None, compute_cap=None,
            total_mib=16384, used_mib=15800, driver="ROCm", rocm_arch="gfx1201",
        )
        with mock.patch.object(ygpu, "smi_path", return_value=None), \
             mock.patch.object(ygpu, "query", return_value=[full_rocm]):
            warn_rocm = ycli._gpu_memory_warning(0, os_name="posix")
        self.assertIsNotNone(warn_rocm)
        self.assertIn("HIP graph", warn_rocm)

    def test_linux_hip_qwen4_library_resolution(self):
        with tempfile.TemporaryDirectory(prefix="yskn_hip_lib_") as td:
            root = Path(td)
            # Simulate repo tree with both CUDA build/bin/libyskn_qwen4.so and HIP build_hip/bin/libyskn_qwen4.so
            cuda_so = root / "build" / "bin" / "libyskn_qwen4.so"
            hip_so = root / "build_hip" / "bin" / "libyskn_qwen4.so"
            cuda_so.parent.mkdir(parents=True)
            hip_so.parent.mkdir(parents=True)
            cuda_so.write_bytes(b"\x7fELFcuda")
            hip_so.write_bytes(b"\x7fELFhip")

            # Fake python/yasakani/qwen4_native.py location inside temp repo
            fake_mod_file = root / "python" / "yasakani" / "qwen4_native.py"
            fake_mod_file.parent.mkdir(parents=True)
            fake_mod_file.write_text("", encoding="utf-8")

            with mock.patch.object(qnat, "__file__", str(fake_mod_file)):
                found_hip = qnat.find_qwen4_library(None, plat="linux", prefer_hip=True, environ={})
                found_cuda = qnat.find_qwen4_library(None, plat="linux", prefer_hip=False, environ={})
                # Also works via automatic ROCm env detection (HIP_VISIBLE_DEVICES)
                found_auto = qnat.find_qwen4_library(None, plat="linux", environ={"HIP_VISIBLE_DEVICES": "0"})
            self.assertEqual(found_hip.resolve(), hip_so.resolve())
            self.assertEqual(found_cuda.resolve(), cuda_so.resolve())
            self.assertEqual(found_auto.resolve(), hip_so.resolve())

            # Quickstart find_qwen4_engine_lib also prefers build_hip/bin/libyskn_qwen4.so on ROCm Linux
            if QS is not None:
                qs_dir = root / "quickstart"
                qs_dir.mkdir(parents=True)
                got_hip = QS.find_qwen4_engine_lib(
                    home=str(root / "home"), qs_dir=str(qs_dir), environ={}, plat="linux", prefer_hip=True,
                )
                got_cuda = QS.find_qwen4_engine_lib(
                    home=str(root / "home"), qs_dir=str(qs_dir), environ={}, plat="linux", prefer_hip=False,
                )
                self.assertEqual(Path(got_hip).resolve(), hip_so.resolve())
                self.assertEqual(Path(got_cuda).resolve(), cuda_so.resolve())


if __name__ == "__main__":
    unittest.main()
