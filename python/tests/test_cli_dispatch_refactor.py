# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Regression tests for extracting the Qwen4 CLI command stack into ``yasakani/qwen4_cli.py``.

Verifies:
1. ``qwen4_cli`` exposes clean public entrypoints and ``cli.py`` stays well under 2,000 lines.
2. Every legacy Qwen4 symbol remains re-exported identically on ``yasakani.cli``.
3. ``mock.patch("yasakani.cli.<hook>", ...)`` transparently intercepts calls made inside ``qwen4_cli``
   (including ``gpus.detect``, ``gpus.untested_note``, ``_visible_gpu``, ``_gpu_memory_warning``,
   ``_stop_on_signals``, ``time.sleep``, ``_gpu_lines``, and ``_qwen4_open_stack``).
4. Both import orders (``qwen4_cli`` first vs ``cli`` first) succeed without circular-import failures.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from yasakani import cli as ycli
from yasakani import qwen4_cli
from yasakani import qwen4_gpu_plan as qplan
from yasakani import runtime as yruntime


def _make_qwen4_stub_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "qwen4-35b-a3b-quality-16gb.yskn").write_bytes(b"YQK4" + b"\x00" * 32)
    (root / "qwen4.ple4").write_bytes(b"PLE4" + b"\x00" * 32)
    (root / "tiktoken.model").write_bytes(b"stub\n")
    meta = {
        "architecture": "qwen4_moe",
        "model_id": "qwen4-35b-a3b-refactor-test",
        "profile": "P3",
        "max_ctx": 65536,
        "files": {
            "weights": "qwen4-35b-a3b-quality-16gb.yskn",
            "ple4": "qwen4.ple4",
            "tokenizer": "tiktoken.model",
        },
    }
    (root / "yasakani.json").write_text(json.dumps(meta), encoding="utf-8")
    return root


class TestCliDispatchRefactor(unittest.TestCase):
    def test_cli_line_budget_and_qwen4_cli_entrypoints(self):
        cli_path = PYTHON_ROOT / "yasakani" / "cli.py"
        q4_path = PYTHON_ROOT / "yasakani" / "qwen4_cli.py"
        self.assertTrue(q4_path.is_file())
        cli_lines = len(cli_path.read_text(encoding="utf-8").splitlines())
        q4_lines = len(q4_path.read_text(encoding="utf-8").splitlines())
        self.assertLess(cli_lines, 2000, f"cli.py should stay well under 2,000 lines (got {cli_lines})")
        self.assertGreater(q4_lines, 400, f"qwen4_cli.py should host the extracted Qwen4 CLI stack (got {q4_lines})")

        expected_public = (
            "SELFCHECK_FORMAT",
            "SELFCHECK_CASES",
            "CHAT_HELP",
            "COMMANDS",
            "dispatch",
            "ple_mode",
            "kv_mode",
            "draft_policy",
            "folder_meta",
            "resolve_q4_file",
            "resolve_files",
            "drafter_key",
            "vision_key",
            "loop_options",
            "plan",
            "open_stack",
            "parse_sha256sums",
            "cmd_info",
            "cmd_verify",
            "cmd_serve",
            "cmd_chat",
            "cmd_bench",
            "cmd_selfcheck",
        )
        for name in expected_public:
            self.assertTrue(hasattr(qwen4_cli, name), f"qwen4_cli missing {name}")

    def test_backward_compatible_reexports_on_cli(self):
        self.assertIs(ycli.is_qwen4_folder, yruntime.is_qwen4_folder)
        pairs = (
            ("QWEN4_SELFCHECK_FORMAT", "SELFCHECK_FORMAT"),
            ("QWEN4_SELFCHECK_CASES", "SELFCHECK_CASES"),
            ("QWEN4_CHAT_HELP", "CHAT_HELP"),
            ("_QWEN4_COMMANDS", "COMMANDS"),
            ("_qwen4_ple_mode", "ple_mode"),
            ("_qwen4_kv_mode", "kv_mode"),
            ("_qwen4_draft_policy", "draft_policy"),
            ("_qwen4_folder_meta", "folder_meta"),
            ("_resolve_q4_file", "resolve_q4_file"),
            ("_qwen4_resolve_files", "resolve_files"),
            ("_qwen4_drafter_key", "drafter_key"),
            ("_qwen4_vision_key", "vision_key"),
            ("_qwen4_loop_options", "loop_options"),
            ("_qwen4_plan", "plan"),
            ("_qwen4_open_stack", "open_stack"),
            ("_parse_sha256sums", "parse_sha256sums"),
            ("_qwen4_cmd_info", "cmd_info"),
            ("_qwen4_cmd_verify", "cmd_verify"),
            ("_qwen4_cmd_serve", "cmd_serve"),
            ("_qwen4_cmd_chat", "cmd_chat"),
            ("_qwen4_cmd_bench", "cmd_bench"),
            ("_qwen4_cmd_selfcheck", "cmd_selfcheck"),
        )
        for cli_name, q4_name in pairs:
            self.assertIs(getattr(ycli, cli_name), getattr(qwen4_cli, q4_name), cli_name)

        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            q4_dir = _make_qwen4_stub_dir(Path(td) / "q4")
            plain_dir = Path(td) / "plain"
            plain_dir.mkdir()
            for cmd in ("info", "verify", "selfcheck", "chat", "serve", "bench"):
                args = parser.parse_args([cmd, "--model-dir", str(q4_dir)])
                fn_via_cli = ycli._qwen4_command(args)
                fn_via_q4 = qwen4_cli.dispatch(cmd, args)
                self.assertIs(fn_via_cli, qwen4_cli.COMMANDS[cmd], cmd)
                self.assertIs(fn_via_q4, ycli._QWEN4_COMMANDS[cmd], cmd)
                self.assertEqual(args.qwen4_model_dir, q4_dir)

                args_plain = parser.parse_args([cmd, "--model-dir", str(plain_dir)])
                self.assertIsNone(ycli._qwen4_command(args_plain), cmd)
                self.assertIsNone(qwen4_cli.dispatch(cmd, args_plain), cmd)

    def test_import_qwen4_cli_first_has_no_circular_import(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(PYTHON_ROOT), PYTHONDONTWRITEBYTECODE="1")
        code = (
            "from yasakani import qwen4_cli; "
            "from yasakani import cli; "
            "assert cli._qwen4_open_stack is qwen4_cli.open_stack; "
            "assert cli._QWEN4_COMMANDS is qwen4_cli.COMMANDS; "
            "print('OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "OK")

    def test_cli_patches_intercept_qwen4_open_stack_and_plan(self):
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = _make_qwen4_stub_dir(Path(td) / "q4")

            fake_gpu = types.SimpleNamespace(
                index=0,
                name="NVIDIA GeForce RTX 5090",
                total_mib=32607,
                free_mib=31000,
                is_rocm=False,
            )
            fake_det = mock.MagicMock()
            fake_det.worst.return_value = fake_gpu
            fake_det.gpu = fake_gpu
            fake_det.gpus = [fake_gpu]

            fake_eng = mock.MagicMock()
            fake_eng.max_ctx = 65536
            fake_eng.kv_bytes_per_tok = 5760
            fake_eng.ple_mode_name = "q4_pinned"
            fake_eng.supports_vision = False

            fake_runner = mock.MagicMock()
            warn_msg = "warning: the GPU memory is almost full (32000 of 32607 MiB in use)."
            note_msg = "note: simulated untested GPU"
            said: list[str] = []

            args = parser.parse_args(["serve", "--model-dir", str(root), "--ple-mode", "q4_pinned"])
            args.qwen4_model_dir = root

            with (
                mock.patch("yasakani.cli.gpus.detect", return_value=fake_det) as mock_detect,
                mock.patch("yasakani.cli.gpus.untested_note", return_value=note_msg) as mock_note,
                mock.patch("yasakani.cli._visible_gpu", return_value=0) as mock_vis,
                mock.patch("yasakani.cli._gpu_memory_warning", return_value=warn_msg) as mock_warn,
                mock.patch("yasakani.cli._say", side_effect=lambda *a: said.append(" ".join(str(x) for x in a))),
                mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", return_value=mock.MagicMock()),
                mock.patch("yasakani.qwen4_native.Qwen4Engine", return_value=fake_eng),
                mock.patch("yasakani.qwen4_runner.Qwen4Runner", return_value=fake_runner),
            ):
                # Call via qwen4_cli directly — patches on yasakani.cli MUST still intercept!
                _, eng, _, runner, _ = qwen4_cli.open_stack(args, warm=True)

            self.assertIs(eng, fake_eng)
            self.assertIs(runner, fake_runner)
            mock_detect.assert_called_once_with(0)
            mock_note.assert_called_once_with(fake_det)
            mock_vis.assert_called_once_with(fake_det, 0)
            mock_warn.assert_called_once_with(0)
            self.assertTrue(any(warn_msg in line for line in said), said)
            self.assertTrue(any(note_msg in line for line in said), said)

    def test_cli_and_qwen4_cli_open_stack_patches_both_intercept_bench(self):
        parser = ycli.build_parser()
        plan_obj = qplan.plan_qwen4(
            vram_total_mib=24576,
            vram_free_mib=23000,
            ram_total_mib=65536,
            ram_avail_mib=48000,
            drafter="off",
        )
        fake_usage = types.SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=8,
            gen_ms=100.0,
            prompt_ms=20.0,
            passes=8,
            draft_n=0,
            draft_n_accepted=0,
            spec=None,
        )

        class _FakeEng:
            def reset(self):
                pass

            def close(self):
                pass

        class _FakeRunner:
            def run(self, params, emit):
                return fake_usage

        def _fake_open(_args, *, warm: bool = True):
            return {"model_id": "qwen4-mock"}, _FakeEng(), None, _FakeRunner(), plan_obj

        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "prompts.json"
            pf.write_text(json.dumps(["hello"]), encoding="utf-8")
            args = parser.parse_args(["bench", "--prompts-file", str(pf), "--n", "8", "--runs", "1", "--json"])

            # 1. Patch on yasakani.cli._qwen4_open_stack intercepts cmd_bench
            out1 = io.StringIO()
            with (
                mock.patch("yasakani.cli._qwen4_open_stack", side_effect=_fake_open) as p_cli,
                mock.patch("yasakani.cli._gpu_lines", return_value=["Mock GPU 1"]),
                mock.patch("yasakani.cli._say", lambda *a: None),
                contextlib.redirect_stdout(out1),
            ):
                rc1 = ycli._qwen4_cmd_bench(args)
            self.assertEqual(rc1, 0)
            p_cli.assert_called_once()
            self.assertEqual(json.loads(out1.getvalue())["gpu"], ["Mock GPU 1"])

            # 2. Patch on yasakani.qwen4_cli.open_stack also intercepts cmd_bench
            out2 = io.StringIO()
            with (
                mock.patch("yasakani.qwen4_cli.open_stack", side_effect=_fake_open) as p_q4,
                mock.patch("yasakani.cli._gpu_lines", return_value=["Mock GPU 2"]),
                mock.patch("yasakani.cli._say", lambda *a: None),
                contextlib.redirect_stdout(out2),
            ):
                rc2 = qwen4_cli.cmd_bench(args)
            self.assertEqual(rc2, 0)
            p_q4.assert_called_once()
            self.assertEqual(json.loads(out2.getvalue())["gpu"], ["Mock GPU 2"])

    def test_cli_stop_and_sleep_patches_intercept_qwen4_serve(self):
        parser = ycli.build_parser()
        plan_obj = qplan.plan_qwen4(
            vram_total_mib=24576,
            vram_free_mib=23000,
            ram_total_mib=65536,
            ram_avail_mib=48000,
            drafter="off",
        )
        fake_eng = mock.MagicMock()
        fake_eng.ple_mode_name = "q4_pinned"
        fake_runner = mock.MagicMock()
        args = parser.parse_args(["serve", "--port", "0", "--no-warmup"])

        def _fake_open(_args, *, warm: bool = True):
            return {"model_id": "qwen4-serve-test"}, fake_eng, None, fake_runner, plan_obj

        with (
            mock.patch("yasakani.cli._qwen4_open_stack", side_effect=_fake_open),
            mock.patch("yasakani.cli._stop_on_signals") as mock_sig,
            mock.patch("yasakani.cli.time.sleep", side_effect=KeyboardInterrupt) as mock_sleep,
            mock.patch("yasakani.cli._say", lambda *a: None),
        ):
            rc = qwen4_cli.cmd_serve(args)

        self.assertEqual(rc, 0)
        mock_sig.assert_called_once()
        mock_sleep.assert_called_once_with(0.5)
        fake_eng.cancel.assert_called_once()
        fake_eng.close.assert_called_once()

    def test_cmd_info_selfcheck_and_chat_hooks_via_cli_patches(self):
        parser = ycli.build_parser()
        plan_obj = qplan.plan_qwen4(
            vram_total_mib=24576,
            vram_free_mib=23000,
            ram_total_mib=65536,
            ram_avail_mib=48000,
            drafter="off",
        )
        with tempfile.TemporaryDirectory() as td:
            root = _make_qwen4_stub_dir(Path(td) / "q4")
            fake_dll = root / "yskn_qwen4.dll"
            fake_dll.write_bytes(b"MZ-stub")

            fake_gpu = types.SimpleNamespace(
                index=0,
                name="Mock RTX",
                arch_label="Blackwell",
                total_mib=24576,
                free_mib=23000,
                is_rocm=False,
            )
            fake_det = mock.MagicMock()
            fake_det.worst.return_value = fake_gpu

            class _FakeFmt:
                vocab_size = 248320

                def prompt(self, messages, **kw):
                    return [1, 2, 3], {}

            class _FakeEng:
                def selfcheck(self, p_ids, n_steps=32):
                    return [10, 11, 12], [1234]

                def reset(self):
                    pass

                def close(self):
                    pass

            class _FakeRunner:
                vision = None

                def run(self, params, emit):
                    emit("content", "Hello from Qwen4!")
                    return types.SimpleNamespace(
                        prompt_tokens=3,
                        completion_tokens=4,
                        cached_tokens=0,
                        gen_ms=50.0,
                        finish="stop",
                    )

            # 1. cmd_info via cli patches (gpus.query, gpus.detect, _gpu_lines)
            args_info = parser.parse_args(["info", "--model-dir", str(root)])
            fn_info = ycli._qwen4_command(args_info)
            out_info = io.StringIO()
            real_import = qwen4_cli.importlib.import_module

            def _fake_import(name, *a, **kw):
                if name in ("numpy", "tokenizers", "jinja2", "tiktoken"):
                    return types.SimpleNamespace(__version__="0.0.test")
                return real_import(name, *a, **kw)

            with (
                mock.patch.object(qwen4_cli.importlib, "import_module", side_effect=_fake_import),
                mock.patch("yasakani.cli.gpus.query", return_value=[fake_gpu]) as mock_query,
                mock.patch("yasakani.cli.gpus.describe", return_value="24 GiB"),
                mock.patch("yasakani.cli.gpus.detect", return_value=fake_det),
                mock.patch("yasakani.cli._gpu_lines", return_value=["Mock RTX, 24576 MiB"]),
                mock.patch("yasakani.qwen4_native.find_qwen4_library", return_value=fake_dll),
                mock.patch("yasakani.qwen4_native.Qwen4NativeLib", return_value=types.SimpleNamespace(build_info=lambda: "mock-abi")),
                mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", return_value=_FakeFmt()),
                contextlib.redirect_stdout(out_info),
            ):
                rc_info = fn_info(args_info)
            self.assertEqual(rc_info, 0, out_info.getvalue())
            mock_query.assert_called_once()
            self.assertIn("architecture qwen4_moe", out_info.getvalue())
            self.assertIn("tokenizer  ok", out_info.getvalue())

            # 2. cmd_selfcheck --write then --reference via cli._qwen4_open_stack + cli._ids_sha
            ref_file = Path(td) / "ref.json"
            fake_open = lambda _a, *, warm=False: ({"root": root, "model_id": "q4-test"}, _FakeEng(), _FakeFmt(), _FakeRunner(), plan_obj)
            args_w = parser.parse_args(["selfcheck", "--model-dir", str(root), "--write", str(ref_file)])
            fn_sc = ycli._qwen4_command(args_w)
            out_w = io.StringIO()
            with (
                mock.patch("yasakani.cli._qwen4_open_stack", side_effect=fake_open),
                contextlib.redirect_stdout(out_w),
            ):
                rc_w = fn_sc(args_w)
            self.assertEqual(rc_w, 0, out_w.getvalue())
            self.assertTrue(ref_file.is_file())

            args_r = parser.parse_args(["selfcheck", "--model-dir", str(root), "--reference", str(ref_file)])
            fn_sc_r = ycli._qwen4_command(args_r)
            out_r = io.StringIO()
            with (
                mock.patch("yasakani.cli._qwen4_open_stack", side_effect=fake_open),
                contextlib.redirect_stdout(out_r),
            ):
                rc_r = fn_sc_r(args_r)
            self.assertEqual(rc_r, 0, out_r.getvalue())
            self.assertEqual(out_r.getvalue().count("PASS"), len(qwen4_cli.SELFCHECK_CASES))

            # 3. cmd_chat one-shot --ask via cli._use_color + cli._qwen4_open_stack
            args_c = parser.parse_args(["chat", "--model-dir", str(root), "--no-think", "--ask", "Hi"])
            fn_c = ycli._qwen4_command(args_c)
            out_c = io.StringIO()
            with (
                mock.patch("yasakani.cli._qwen4_open_stack", side_effect=fake_open),
                mock.patch("yasakani.cli._use_color", return_value=False) as mock_color,
                contextlib.redirect_stdout(out_c),
            ):
                rc_c = fn_c(args_c)
            self.assertEqual(rc_c, 0, out_c.getvalue())
            mock_color.assert_called_once()
            self.assertIn("Hello from Qwen4!", out_c.getvalue())


if __name__ == "__main__":
    unittest.main()
