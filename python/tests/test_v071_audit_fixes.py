# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Regression tests for v0.7.1 packaging, Quickstart setup, CLI, Vision, and Inkling-2 fixes."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests import support  # noqa: F401
from yasakani import cli as ycli
from yasakani import qwen4_cli
from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_native as qnat
from yasakani import qwen4_pack as qpack
from yasakani import qwen4_runner as qrun
from yasakani.core.types import ChatParams, RequestError
from yasakani.families.gemma4 import Gemma4Dialect
from yasakani.families.inkling2 import Inkling2Dialect

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_CI_PATH = REPO_ROOT / "tools" / "ci" / "run_ci.py"
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"
CHAT_HTML_PATH = REPO_ROOT / "quickstart" / "chat.html"
HARNESS_PATH = REPO_ROOT / "harness" / "harness_files" / "harness.py"
CMAKELISTS_PATH = REPO_ROOT / "CMakeLists.txt"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class PackagingManifestGateTests(unittest.TestCase):
    def test_repo_packaging_manifest_passes_and_detects_omissions(self):
        if not RUN_CI_PATH.is_file():
            self.skipTest("tools/ci/run_ci.py not present in isolated packaging tree")
        run_ci = _load_module("_yskn_test_run_ci_071", RUN_CI_PATH)
        res = run_ci.check_packaging_manifest(REPO_ROOT)
        self.assertTrue(res["ok"], f"check_packaging_manifest failed: {res}")
        self.assertEqual(res["issues"], [])

        with tempfile.TemporaryDirectory(prefix="yskn_pkg_gate_") as td:
            root = Path(td)
            (root / "python" / "yasakani" / "core").mkdir(parents=True)
            (root / "python" / "yasakani" / "__init__.py").write_text("", encoding="utf-8")
            (root / "python" / "yasakani" / "core" / "__init__.py").write_text("", encoding="utf-8")
            (root / "python" / "yasakani" / "models_catalog.json").write_text("{}", encoding="utf-8")
            (root / "python" / "pyproject.toml").write_text(
                '[tool.setuptools]\npackages = ["yasakani"]\n'
                '[tool.setuptools.package-data]\nyasakani = []\n',
                encoding="utf-8",
            )
            res2 = run_ci.check_packaging_manifest(root)
            self.assertFalse(res2["ok"])
            joined = "\n".join(res2["issues"])
            self.assertIn("yasakani.core", joined)
            self.assertIn("models_catalog.json", joined)


class Qwen4CliAndVisionDiscoveryTests(unittest.TestCase):
    def test_cli_info_accepts_qwen4_flags(self):
        p = ycli.build_parser()
        ns = p.parse_args([
            "info",
            "--model-dir", "dummy_dir",
            "--ple-mode", "mmap",
            "--kv-mode", "rotg4",
            "--dflash2", "on",
            "--vision-file", "dummy_vis.yskn",
        ])
        self.assertEqual(ns.cmd, "info")
        self.assertEqual(ns.ple_mode, "mmap")
        self.assertEqual(ns.kv_mode, "rotg4")
        self.assertEqual(ns.dflash2, "on")
        self.assertEqual(ns.vision_file, "dummy_vis.yskn")

    def test_resolve_files_and_inspect_discover_shared_sidecars(self):
        with tempfile.TemporaryDirectory(prefix="yskn_q4shared_") as td:
            base = Path(td)
            shared = base / "qwen4_shared"
            shared.mkdir()
            (shared / "qwen4.ple4").write_bytes(b"PLE4" + b"\x00" * 16)
            (shared / "q4_dflash2_q8.yskn").write_bytes(b"YQD2" + b"\x00" * 16)
            (shared / "qwen4_vision_q8.yskn").write_bytes(b"YQV4" + b"\x00" * 16)
            (shared / "tiktoken.model").write_bytes(b"tok\n")

            mdir = base / "qwen4-16gb"
            mdir.mkdir()
            (mdir / "qwen4-35b-a3b-quality-16gb-v2.yskn").write_bytes(b"YQK4" + b"\x00" * 16)

            ns = ycli.build_parser().parse_args(["info", "--model-dir", str(mdir)])
            files = qwen4_cli.resolve_files(mdir, {}, ns)
            self.assertEqual(Path(files["ple_by_suffix"][".ple4"]).resolve(), (shared / "qwen4.ple4").resolve())
            self.assertEqual(Path(files["draft"]).resolve(), (shared / "q4_dflash2_q8.yskn").resolve())
            self.assertEqual(Path(files["vision"]).resolve(), (shared / "qwen4_vision_q8.yskn").resolve())
            self.assertEqual(Path(files["tokenizer"]).resolve(), (shared / "tiktoken.model").resolve())

            insp = qpack.inspect_qwen4_folder(mdir)
            self.assertIsNotNone(insp)
            self.assertEqual(insp["weights"], "qwen4-35b-a3b-quality-16gb-v2.yskn")
            self.assertEqual(insp["ple4"], "qwen4.ple4")
            self.assertEqual(insp["draft"], "q4_dflash2_q8.yskn")
            self.assertEqual(insp["vision"], "qwen4_vision_q8.yskn")
            self.assertTrue(insp["has_tokenizer"])

    def test_cmd_info_survives_transient_low_free_vram_plan_error(self):
        with tempfile.TemporaryDirectory(prefix="yskn_q4info_") as td:
            mdir = Path(td)
            (mdir / "qwen4-35b-a3b-quality-16gb-v2.yskn").write_bytes(b"YQK4" + b"\x00" * 16)
            (mdir / "qwen4.ple4").write_bytes(b"PLE4" + b"\x00" * 16)
            (mdir / "tiktoken.model").write_bytes(b"tok\n")
            (mdir / "yasakani.json").write_text(
                json.dumps({"arch": "qwen4_moe", "model": "qwen4-35b-a3b-quality-16gb-v2.yskn"}),
                encoding="utf-8",
            )
            ns = ycli.build_parser().parse_args(["info", "--model-dir", str(mdir), "--ple-mode", "mmap"])
            ns.qwen4_model_dir = str(mdir)

            class _FakeFmt:
                vocab_size = 200000

                def __init__(self, _root):
                    pass

                def prompt(self, _msgs):
                    return [1, 2, 3], False

            fake_gpu = ycli.gpus.GpuInfo(
                index=0,
                name="Test RTX 16GB",
                uuid="GPU-test-0000",
                compute_cap=(8, 9),
                total_mib=16384,
                used_mib=14800,
                driver="570.00",
            )

            class _FakeIdlePlan:
                def summary(self):
                    return "idle-ok"

            class _FakeLib:
                def __init__(self, _p):
                    self.supports_vision = True
                    self.supports_dflash2 = True
                    self.supports_loop = True
                    self.supports_state = True
                    self.state_version = 3
                    self.supports_pinned = True

                def build_info(self):
                    return "qwen4-test"

            fake_dll = mdir / "yskn_qwen4.dll"
            fake_dll.write_bytes(b"MZ")
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {"YSKN_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}, clear=False), \
                 mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", _FakeFmt), \
                 mock.patch.object(qwen4_cli, "plan", side_effect=qplan.Qwen4PlanError("transient low free VRAM")), \
                 mock.patch.object(qplan, "plan_qwen4_auto_draft", return_value=_FakeIdlePlan()), \
                 mock.patch.object(qnat, "find_qwen4_library", return_value=fake_dll), \
                 mock.patch.object(qnat, "Qwen4NativeLib", _FakeLib), \
                 mock.patch.object(ycli.gpus, "query", return_value=[fake_gpu]), \
                 contextlib.redirect_stdout(buf):
                rc = qwen4_cli.cmd_info(ns)
            self.assertEqual(rc, 0, buf.getvalue())
            out = buf.getvalue()
            self.assertIn("plan       NOTE: transient low free VRAM", out)
            self.assertIn("plan(idle) idle-ok", out)

    def test_qwen4_runner_auto_picks_engine_vision_file(self):
        eng = qnat.Qwen4Engine.__new__(qnat.Qwen4Engine)
        eng._vision_path = "/tmp/qwen4_vision_q8.yskn"
        eng._handle = None
        eng._lock = contextlib.nullcontext()
        eng._f = {}
        eng.max_ctx = 4096
        eng.draft_mode = 0

        class _FakeFmt:
            tok = mock.MagicMock()
            encoder = mock.MagicMock()
            eos_ids = (2, 3)
            think_start = 4
            think_end = 5

        self.assertEqual(eng.vision_path, "/tmp/qwen4_vision_q8.yskn")
        self.assertEqual(eng.vision_file, "/tmp/qwen4_vision_q8.yskn")
        runner = qrun.Qwen4Runner(eng, _FakeFmt())
        self.assertIsNotNone(runner.vision)
        self.assertTrue(runner.vision.vision_path.replace("\\", "/").endswith("/tmp/qwen4_vision_q8.yskn"))

    def test_encode_rgb_u8_auto_resize(self):
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")

        eng = qnat.Qwen4Engine.__new__(qnat.Qwen4Engine)
        eng._lock = contextlib.nullcontext()
        eng._need_open = lambda: None
        eng._check = lambda rc, name: None
        eng._handle = 1
        seen = {}

        def _fake_encode(h, ptr, n_frames, h_px, w_px, out_ptr, out_cap, n_toks_ptr):
            seen["dims"] = (int(n_frames), int(h_px), int(w_px))
            n_toks_ptr._obj.value = (int(h_px) // 32) * (int(w_px) // 32)
            return 0

        eng._f = {"yskn_q4_encode_rgb_u8": _fake_encode}
        rgb = np.zeros((50, 64, 3), dtype=np.uint8)
        with self.assertRaises(ValueError) as cm:
            eng.encode_rgb_u8(rgb)
        self.assertIn("auto_resize=True", str(cm.exception))

        out = eng.encode_rgb_u8(rgb, auto_resize=True)
        self.assertIn("dims", seen)
        n_frames, rh, rw = seen["dims"]
        self.assertEqual(n_frames, 1)
        self.assertEqual(rh % 32, 0)
        self.assertEqual(rw % 32, 0)
        self.assertEqual(out.shape, ((rh // 32) * (rw // 32), qnat.VISION_OUT_DIM))


class DialectMultimodalTests(unittest.TestCase):
    def test_gemma4_dialect_rejects_image_parts_and_normalizes_text_parts(self):
        class _FakeG4Fmt:
            def __init__(self):
                self.seen_messages = None

            def token_id(self, s):
                return {"<|think|>": 100, "<|thought|>": 101, "<|/thought|>": 102}.get(s, -1)

            def encode(self, s):
                return [1, 2]

            def prompt(self, messages, **kw):
                self.seen_messages = messages
                return [10, 11, 12], False

        fmt = _FakeG4Fmt()
        d = Gemma4Dialect(fmt)
        with self.assertRaises(RequestError):
            d.prepare_turn(
                ChatParams(messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    ],
                }])
            )
        turn = d.prepare_turn(
            ChatParams(messages=[{
                "role": "user",
                "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}],
            }])
        )
        self.assertEqual(turn.prompt_ids.tolist(), [10, 11, 12])
        self.assertIsNotNone(fmt.seen_messages)

    def test_inkling2_pack_mode_supports_images_with_vision_and_rejects_without(self):
        from yasakani.inkling2 import IMAGE_TOKEN

        class _FakePackFmt:
            def __init__(self):
                self.seen = None

            def prompt(self, messages, template_kwargs=None, **kw):
                self.seen = messages
                has_img = any(
                    isinstance(m.get("content"), list)
                    and any(isinstance(p, dict) and p.get("type") == "image" for p in m["content"])
                    for m in messages
                )
                return ([10, IMAGE_TOKEN, 20] if has_img else [10, 20]), False

            def token_id(self, s):
                return IMAGE_TOKEN if s == "<|unused_200054|>" else -1

        class _FakeVision:
            max_image_tokens = 1024
            max_request_tokens = 8192
            allow_local_files = False

        import base64
        try:
            from PIL import Image
            buf = io.BytesIO()
            Image.new("RGB", (80, 80), (220, 40, 40)).save(buf, format="PNG")
            img_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except ImportError:
            self.skipTest("Pillow not installed")

        fmt = _FakePackFmt()
        d = Inkling2Dialect(fmt, mode="pack")
        params_img = ChatParams(messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": "What color?"},
                {"type": "image_url", "image_url": {"url": img_uri}},
            ],
        }])
        with self.assertRaises(RequestError) as cm:
            d.prepare_turn(params_img, vision=None)
        self.assertIn("image input is not available", str(cm.exception))

        turn = d.prepare_turn(params_img, vision=_FakeVision())
        self.assertIsNotNone(turn.visual)
        self.assertEqual(turn.prompt_ids.tolist(), [10, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, IMAGE_TOKEN, 20])
        self.assertEqual(len(turn.visual.images), 1)
        self.assertEqual(turn.visual.images[0][0], 1)

        params_vid = ChatParams(messages=[{
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA=="}}],
        }])
        with self.assertRaises(RequestError):
            d.prepare_turn(params_vid, vision=_FakeVision())


class QuickstartAndHarnessAuditTests(unittest.TestCase):
    def test_quickstart_sink_progress_reset_failed_phase_and_linux_hash(self):
        if not QS_PATH.is_file():
            self.skipTest("quickstart/quickstart.py not present in isolated packaging tree")
        QS = _load_module("_yskn_test_qs_071", QS_PATH)

        with tempfile.TemporaryDirectory(prefix="yskn_qsmgr_") as td:
            mgr = QS.SetupManager(QS.Ui("en"), mock.MagicMock(), td)
            sink = QS.WebInstallSink(mgr)
            mgr._update(phase="downloading", bytes_done=104_857_600, bytes_total=104_857_600, pct=90.0)
            sink.on_progress("verifying", file="yasakani info")
            st = dict(mgr._task)
            self.assertEqual(st["phase"], "verifying")
            self.assertEqual(st["bytes_done"], 0)
            self.assertEqual(st["bytes_total"], 0)
            self.assertEqual(st["file"], "yasakani info")

            class _StubProcNoStdout:
                returncode = 0

                def poll(self):
                    return 0

                def wait(self, timeout=None):
                    return 0

            with mock.patch("subprocess.Popen", return_value=_StubProcNoStdout()):
                rc = mgr._run_proc(["dummy"])
            self.assertEqual(rc, 0)

            class _StubProcWithStdout:
                returncode = 1

                def __init__(self):
                    self.stdout = io.StringIO("line1\nTraceback: missing pkg\n")

                def poll(self):
                    return 1

                def wait(self, timeout=None):
                    return 1

            with mock.patch("subprocess.Popen", return_value=_StubProcWithStdout()):
                rc2 = mgr._run_proc(["dummy"])
            self.assertEqual(rc2, 1)
            self.assertIn("missing pkg", mgr._last_proc_detail)

        with tempfile.TemporaryDirectory(prefix="yskn_lhash_") as td:
            root = Path(td)
            (root / "python" / "yasakani" / "core").mkdir(parents=True)
            (root / "python" / "pyproject.toml").write_text("[project]\nname='yasakani'\n", encoding="utf-8")
            nested = root / "python" / "yasakani" / "core" / "types.py"
            nested.write_text("X = 1\n", encoding="utf-8")
            _, h1 = QS.linux_pkg_source_info(str(root / "python"))
            nested.write_text("X = 2\n", encoding="utf-8")
            _, h2 = QS.linux_pkg_source_info(str(root / "python"))
            self.assertNotEqual(h1, h2)

        if CHAT_HTML_PATH.is_file():
            html = CHAT_HTML_PATH.read_text(encoding="utf-8")
            self.assertIn("task.failed_phase", html)

    def test_harness_has_vision_sidecar_detections(self):
        if not HARNESS_PATH.is_file():
            self.skipTest("harness.py not present in isolated packaging tree")
        H = _load_module("_yskn_test_harness_071", HARNESS_PATH)

        with tempfile.TemporaryDirectory(prefix="yskn_hvis_") as td:
            base = Path(td)
            # 1) Inkling-2 top-level meta["vision"]["file"]
            ink_top = base / "ink_top"
            ink_top.mkdir()
            (ink_top / "inkling_2_mini_vision.yskn").write_bytes(b"v")
            (ink_top / "yasakani.json").write_text(
                json.dumps({"format": "inkling2", "vision": {"file": "inkling_2_mini_vision.yskn"}}),
                encoding="utf-8",
            )
            self.assertTrue(H.has_vision_sidecar(ink_top))

            # 2) Inkling-2 HF safetensors config.json vision_config (raw HF without yasakani.json)
            ink_hf = base / "ink_hf"
            ink_hf.mkdir()
            (ink_hf / "config.json").write_text(
                json.dumps({"model_type": "inkling2_loop", "vision_config": {"hidden_size": 1024}}),
                encoding="utf-8",
            )
            self.assertTrue(H.has_vision_sidecar(ink_hf))

            # 2b) Inkling-2 text-only .yskn without vision sidecar still False
            ink_text = base / "ink_text"
            ink_text.mkdir()
            (ink_text / "inkling_2_mini_q3.yskn").write_bytes(b"w")
            (ink_text / "config.json").write_text(
                json.dumps({"model_type": "inkling2_loop", "vision_config": {"hidden_size": 1024}}),
                encoding="utf-8",
            )
            self.assertFalse(H.has_vision_sidecar(ink_text))

            # 3) Qwen4 shared vision sidecar in ../qwen4_shared/
            shared = base / "qwen4_shared"
            shared.mkdir()
            (shared / "qwen4_vision_q8.yskn").write_bytes(b"YQV4")
            q4_dir = base / "qwen4-16gb"
            q4_dir.mkdir()
            (q4_dir / "yasakani.json").write_text(
                json.dumps({"arch": "qwen4_moe", "model": "qwen4-35b-a3b-quality-16gb-v2.yskn"}),
                encoding="utf-8",
            )
            self.assertTrue(H.has_vision_sidecar(q4_dir))

    def test_cmake_inkling2_dll_drops_openmp_flag(self):
        if not CMAKELISTS_PATH.is_file():
            self.skipTest("CMakeLists.txt not present in isolated packaging tree")
        txt = CMAKELISTS_PATH.read_text(encoding="utf-8")
        marker = "add_library(yskn_inkling2 SHARED"
        self.assertIn(marker, txt)
        before, after = txt.split(marker, 1)
        self.assertIn("/openmp", before)
        self.assertNotIn("/openmp", after)


if __name__ == "__main__":
    unittest.main()
