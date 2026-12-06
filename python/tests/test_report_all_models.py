# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for capability-driven ``yasakani report`` 4-model unlock
(Qwen3.8, Gemma 4, Qwen4, Inkling-2):

1. ``models_catalog.get_family(arch)`` drives capabilities cleanly:
   - Qwen3.8: ``supports_wide=True``, ``supports_editbench=True``
   - Gemma 4 / Qwen4 / Inkling-2: ``supports_wide=False`` (widecheck marked
     ``"skipped"`` with explicit reason, never crashing or refusing),
     ``supports_editbench=True``.
2. ``report.run_report`` executes end-to-end across all 4 families in both
   Markdown and ``--json`` (+ ``--out``) modes with zero private data leaks.
3. CLI dispatch routes ``yasakani report`` cleanly for Qwen3.8, Gemma 4,
   Qwen4 (``qwen4_cli.cmd_report``), and Inkling-2 (``inkling2_cli.cmd_report``).
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from yasakani import cli, editbench, inkling2_cli, models_catalog, qwen4_cli, report
from yasakani import qwen4_gpu_plan as qplan
from yasakani import selfcheck as sc
from yasakani.chat import Usage
from yasakani.gpu import GpuInfo


def _fake_det():
    g = GpuInfo(index=0, name="NVIDIA GeForce RTX 5090", uuid="GPU-secret-uuid-1234", compute_cap=(12, 0),
                total_mib=32607, used_mib=1024, driver="580.88")
    return types.SimpleNamespace(gpu=g, gpus=[g], worst=lambda: g, untested=False, tested=True)


class _SimpleRunner:
    def __init__(self, eng, expected_map: dict[str, str]):
        self.engine = eng
        self.expected_map = expected_map

    def prepare(self, params):
        return [1, 2, 3, 4], False

    def run(self, params, emit):
        ans = self.expected_map.get(params.messages[0]["content"], "ok")
        emit("content", ans)
        return Usage(
            prompt_tokens=16,
            completion_tokens=40,
            cached_tokens=8,
            finish="stop",
            passes=20,
            gen_ms=200.0,
            prompt_ms=25.0,
            spec={"tokens_per_pass": 2.0},
        )


class _TinyFmt:
    def render(self, messages, **kw):
        return str(messages[0]["content"])

    def encode(self, text: str):
        return [1, 2, 3, 4]

    def decode(self, ids):
        return "ok"

    def prompt(self, messages, **kw):
        return [1, 2, 3, 4], False


class ReportCapabilitiesAndAllModelsTests(unittest.TestCase):
    def setUp(self):
        self.tasks = editbench.load_tasks()
        self.expected_map = {t.messages[0]["content"]: t.expected for t in self.tasks}

    def test_capabilities_driven_by_models_catalog(self):
        for arch, want_wide in (("qwen35", True), ("gemma4", False), ("qwen4", False), ("inkling2", False)):
            spec, caps = report.capabilities_for(arch)
            self.assertEqual(spec, models_catalog.get_family(arch))
            self.assertEqual(caps["supports_wide"], want_wide, arch)
            self.assertTrue(caps["supports_editbench"], arch)

    def test_cli_dispatch_report_all_4_families(self):
        parser = cli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            q38 = root / "q38"
            q38.mkdir()
            (q38 / "yasakani.json").write_text(json.dumps({"model_id": "qwen3.8-27b"}), encoding="utf-8")

            g4 = root / "g4"
            g4.mkdir()
            (g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4"}), encoding="utf-8")

            q4 = root / "q4"
            q4.mkdir()
            (q4 / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe"}), encoding="utf-8")

            ink2 = root / "ink2"
            ink2.mkdir()
            (ink2 / "yasakani.json").write_text(json.dumps({"architecture": "inkling2"}), encoding="utf-8")

            a_q38 = parser.parse_args(["report", str(q38)])
            self.assertIsNone(cli._qwen4_command(a_q38))
            self.assertIsNone(cli._inkling2_command(a_q38))
            self.assertIs(a_q38.func, cli.cmd_report)

            a_g4 = parser.parse_args(["report", str(g4)])
            self.assertIsNone(cli._qwen4_command(a_g4))
            self.assertIsNone(cli._inkling2_command(a_g4))
            self.assertIs(a_g4.func, cli.cmd_report)

            a_q4 = parser.parse_args(["report", str(q4)])
            self.assertIs(cli._qwen4_command(a_q4), qwen4_cli.cmd_report)
            self.assertIs(qwen4_cli.dispatch("report", a_q4), qwen4_cli.cmd_report)

            a_ink = parser.parse_args(["report", str(ink2)])
            self.assertIs(cli._inkling2_command(a_ink), inkling2_cli.cmd_report)
            self.assertIs(inkling2_cli.dispatch("report", a_ink), inkling2_cli.cmd_report)

    def test_report_qwen4_json_markdown_and_wide_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            q4_dir = root / "q4"
            q4_dir.mkdir()
            (q4_dir / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe"}), encoding="utf-8")
            fake_dll = q4_dir / "yskn_qwen4.dll"
            fake_dll.write_bytes(b"q4-dll")

            class _FakeQ4Eng:
                max_ctx = 65536
                supports_verify_batch_logits = True
                lib = types.SimpleNamespace(path=fake_dll, build_info=lambda: "abi=1;qwen4=1")
                closed = False

                def reset(self):
                    pass

                def prefill(self, ids):
                    return 5

                def step_logits(self, tok, use_graph=False):
                    z = np.full(32, -3.0, dtype=np.float32)
                    z[(tok + 1) % 32] = 6.0
                    return z

                def verify_batch_logits(self, tokens, return_logits=True, return_top1_val=True, allow_fallback=False):
                    rows = [self.step_logits(t) for t in tokens]
                    arr = np.stack(rows, axis=0)
                    am = np.argmax(arr, axis=1).astype(np.int32)
                    return {"logits": arr, "argmax": am, "top1_val": arr[np.arange(len(tokens)), am], "used_fallback": False}

                def selfcheck(self, p_ids, n_steps=32):
                    return [5, 6, 7, 8], [{"layer": 0, "rms": 1.0}]

                def close(self):
                    self.closed = True

            eng = _FakeQ4Eng()
            runner = _SimpleRunner(eng, self.expected_map)
            fmt = _TinyFmt()
            plan_obj = qplan.plan_qwen4(vram_total_mib=32607, vram_free_mib=31000, ram_total_mib=65536, ram_avail_mib=48000, drafter="off")
            info = {"root": q4_dir, "model_id": "qwen4-35b-a3b", "weights": q4_dir / "q4.yskn"}

            # Write matching v2 reference so selfcheck reports "same"
            ref_cases = [
                {
                    "name": name,
                    "prompt_tokens": 4,
                    "prompt_sha256": sc.ids_sha([1, 2, 3, 4]),
                    "tokens": 4,
                    "sha256": sc.ids_sha([5, 6, 7, 8]),
                    "head": [5, 6, 7, 8],
                    "ids": [5, 6, 7, 8],
                }
                for name, _, _, _ in qwen4_cli.SELFCHECK_CASES
            ]
            (q4_dir / "selfcheck.json").write_text(json.dumps({"format": 2, "architecture": "qwen4_moe", "cases": ref_cases}), encoding="utf-8")

            out_file = root / "q4_report.md"
            args_j = cli.build_parser().parse_args(["report", str(q4_dir), "--json"])
            buf_j = io.StringIO()
            with (
                mock.patch("yasakani.cli._qwen4_open_stack", return_value=(info, eng, fmt, runner, plan_obj)),
                mock.patch("yasakani.gpu.detect", return_value=_fake_det()),
                mock.patch("yasakani.widecheck.smi_fields", return_value={"name": "NVIDIA GeForce RTX 5090", "driver_version": "580.88"}),
                mock.patch.object(report, "_say", lambda _m: None),
                contextlib.redirect_stdout(buf_j),
            ):
                rc = qwen4_cli.cmd_report(args_j)
            self.assertEqual(rc, 0)
            self.assertTrue(eng.closed)
            rep = json.loads(buf_j.getvalue())
            self.assertEqual(rep["capabilities"]["architecture"], "qwen4_moe")
            self.assertFalse(rep["capabilities"]["supports_wide"])
            self.assertEqual(rep["check"]["status"], "skipped")
            self.assertEqual(rep["machine"]["wide"]["status"], "skipped")
            self.assertEqual(rep["bench"]["mode"], "standard")
            self.assertEqual(len(rep["bench"]["rows"]), 3)
            self.assertEqual(rep["selfcheck"]["consistency"]["kind"], "m1_vs_m8")
            self.assertEqual(rep["selfcheck"]["consistency"]["status"], "passed")

            # Markdown rendering + --out file + zero private data
            eng.closed = False
            args_md = cli.build_parser().parse_args(["report", str(q4_dir), "--out", str(out_file)])
            buf_md = io.StringIO()
            with (
                mock.patch("yasakani.cli._qwen4_open_stack", return_value=(info, eng, fmt, runner, plan_obj)),
                mock.patch("yasakani.gpu.detect", return_value=_fake_det()),
                mock.patch("yasakani.widecheck.smi_fields", return_value={"name": "NVIDIA GeForce RTX 5090", "driver_version": "580.88"}),
                mock.patch.object(report, "_say", lambda _m: None),
                contextlib.redirect_stdout(buf_md),
            ):
                rc_md = qwen4_cli.cmd_report(args_md)
            self.assertEqual(rc_md, 0)
            md = buf_md.getvalue()
            self.assertTrue(out_file.is_file())
            self.assertIn("skipped (not applicable for qwen4_moe)", md)
            self.assertIn("**Wide copy check**: skipped", md)
            self.assertIn("self-consistency (M=1 vs M=8): top-1 match", md)
            self.assertNotIn("GPU-secret", md)
            self.assertIsNone(re.search(r"[A-Za-z]:[\\/]|/home/|/root/|Users", md))

    def test_report_inkling2_json_markdown_and_wide_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ink_dir = root / "ink2"
            ink_dir.mkdir()
            (ink_dir / "yasakani.json").write_text(json.dumps({"architecture": "inkling2"}), encoding="utf-8")
            fake_dll = ink_dir / "yskn_inkling2.dll"
            fake_dll.write_bytes(b"ink2-dll")

            class _FakeInkNat:
                abi = 4
                max_step_rows = 8
                lib = types.SimpleNamespace(ink2_build_info=lambda: b"cuda-mock")

                def feed_many(self, ids):
                    pass

                def step(self, tok):
                    z = np.full(32, -3.0, dtype=np.float32)
                    z[(int(tok) + 1) % 32] = 6.0
                    return z

                def step_many(self, ids, logits=True):
                    rows = [self.step(t) for t in ids]
                    arr = np.stack(rows, axis=0)
                    am = np.argmax(arr, axis=1).astype(np.int32)
                    return arr, am, arr[np.arange(len(ids)), am]

            class _FakeInkEng:
                max_ctx = 65536
                dll = fake_dll
                backend = "cuda"
                fast = False
                draft_mode = "off"
                drafting = False
                copying = False
                device_greedy = False
                native = _FakeInkNat()
                closed = False

                def __init__(self):
                    self.fed = []

                def reset(self):
                    self.fed = []

                def can_draft(self):
                    return False

                def read_prompt(self, ids):
                    self.fed = list(ids)
                    return self.native.step(ids[-1]), 0

                def step(self, tok):
                    self.fed.append(int(tok))
                    return self.native.step(tok)

                def close(self):
                    self.closed = True

            eng = _FakeInkEng()
            runner = _SimpleRunner(eng, self.expected_map)
            fmt = _TinyFmt()
            pack = types.SimpleNamespace(root=ink_dir, model_id="inkling-2-mini", weights=ink_dir / "ink2.yskn")

            args_j = cli.build_parser().parse_args(["report", str(ink_dir), "--json"])
            buf_j = io.StringIO()
            with (
                mock.patch.object(inkling2_cli, "open_stack", return_value=(pack, eng, fmt, runner)),
                mock.patch("yasakani.gpu.detect", return_value=_fake_det()),
                mock.patch("yasakani.widecheck.smi_fields", return_value={"name": "NVIDIA GeForce RTX 5090", "driver_version": "580.88"}),
                mock.patch.object(report, "_say", lambda _m: None),
                contextlib.redirect_stdout(buf_j),
            ):
                rc = inkling2_cli.cmd_report(args_j)
            self.assertEqual(rc, 0)
            self.assertTrue(eng.closed)
            rep = json.loads(buf_j.getvalue())
            self.assertEqual(rep["capabilities"]["architecture"], "inkling2")
            self.assertFalse(rep["capabilities"]["supports_wide"])
            self.assertEqual(rep["check"]["status"], "skipped")
            self.assertEqual(rep["machine"]["wide"]["status"], "skipped")
            self.assertEqual(rep["bench"]["mode"], "standard")
            self.assertEqual(len(rep["bench"]["rows"]), 3)
            self.assertEqual(rep["selfcheck"]["consistency"]["kind"], "m1_vs_m8")
            self.assertEqual(rep["selfcheck"]["consistency"]["status"], "passed")

            md = report.render(rep)
            self.assertIn("skipped (not applicable for inkling2)", md)
            self.assertIn("**Wide copy check**: skipped", md)
            self.assertNotIn("GPU-secret", md)
            self.assertIsNone(re.search(r"[A-Za-z]:[\\/]|/home/|/root/|Users", md))

    def test_report_gemma4_and_qwen35_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_dll = root / "yskn.dll"
            fake_dll.write_bytes(b"yskn-dll")

            # 1. Gemma 4: supports_wide=False -> check skipped, standard bench runs!
            g4_dir = root / "g4"
            g4_dir.mkdir()
            (g4_dir / "yasakani.json").write_text(json.dumps({"architecture": "gemma4"}), encoding="utf-8")

            class _FakeG4Eng:
                max_ctx = 65536
                supports_forced = False
                wide_mode = "off"
                wide_result = None
                lib = types.SimpleNamespace(path=fake_dll, build_info=lambda: "cuda=1;gemma4=1")
                closed = False

                def set_sampling(self, _s):
                    pass

                def reset(self):
                    pass

                def generate(self, prompt, max_new):
                    return types.SimpleNamespace(ids=[1, 2, 3], passes=1, stats={})

                def close(self):
                    self.closed = True

            g4_eng = _FakeG4Eng()
            g4_pack = types.SimpleNamespace(root=g4_dir, model_id="gemma-4-31b", weights=g4_dir / "g4.yskn")
            g4_runner = _SimpleRunner(g4_eng, self.expected_map)
            g4_fmt = _TinyFmt()

            args_g4 = cli.build_parser().parse_args(["report", str(g4_dir), "--json"])
            buf_g4 = io.StringIO()
            with (
                mock.patch("yasakani.cli._open_stack", return_value=(g4_pack, g4_eng, g4_fmt, g4_runner)),
                mock.patch.object(report, "_say", lambda _m: None),
                contextlib.redirect_stdout(buf_g4),
            ):
                rc_g4 = report.run_report(args_g4)
            self.assertEqual(rc_g4, 0)
            self.assertTrue(g4_eng.closed)
            rep_g4 = json.loads(buf_g4.getvalue())
            self.assertEqual(rep_g4["capabilities"]["architecture"], "gemma4")
            self.assertEqual(rep_g4["check"]["status"], "skipped")
            self.assertEqual(rep_g4["machine"]["wide"]["status"], "skipped")
            self.assertEqual(rep_g4["bench"]["mode"], "standard")
            self.assertEqual(rep_g4["selfcheck"]["consistency"]["status"], "skipped")
            md_g4 = report.render(rep_g4)
            self.assertIn("skipped (not applicable for gemma4)", md_g4)

            # 2. Qwen3.8: supports_wide=True -> check is NOT skipped as unsupported
            q38_dir = root / "q38"
            q38_dir.mkdir()
            (q38_dir / "yasakani.json").write_text(json.dumps({"model_id": "qwen3.8-27b"}), encoding="utf-8")
            q38_eng = _FakeG4Eng()
            q38_eng.wide_state = lambda: None
            q38_pack = types.SimpleNamespace(root=q38_dir, model_id="qwen3.8-27b", weights=q38_dir / "q38.yskn")
            args_q38 = cli.build_parser().parse_args(["report", str(q38_dir), "--no-bench", "--no-selfcheck", "--json"])
            buf_q38 = io.StringIO()
            with (
                mock.patch("yasakani.cli._open_stack", return_value=(q38_pack, q38_eng, g4_fmt, _SimpleRunner(q38_eng, self.expected_map))),
                mock.patch.object(report, "_say", lambda _m: None),
                contextlib.redirect_stdout(buf_q38),
            ):
                rc_q38 = report.run_report(args_q38)
            self.assertEqual(rc_q38, 0)
            rep_q38 = json.loads(buf_q38.getvalue())
            self.assertTrue(rep_q38["capabilities"]["supports_wide"])
            self.assertIsNone(rep_q38["check"])
            self.assertNotEqual(rep_q38["machine"]["wide"]["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
