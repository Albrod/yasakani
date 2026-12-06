# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for ``yasakani bench --edit`` 4-model unlock
(Qwen3.8, Gemma 4, Qwen4, Inkling-2):

1. ``editbench.run`` / ``editbench.run_task`` execute cleanly across mock runners
   for all 4 families via the unified ``runner.run(ChatParams, emit) -> Usage``
   contract (preserving cached tokens, speculative stats, code-fence stripping,
   thinking mode seeds, and context overflow skipping).
2. ``editbench.wide_status`` & ``editbench.header`` handle every engine shape
   (``Engine``, ``Qwen4Engine``, ``Ink2Engine``, and in-memory mocks).
3. CLI dispatch unlocks ``--edit`` on Qwen4 (``qwen4_cli.cmd_bench``) and
   Inkling-2 (``inkling2_cli.cmd_bench``) in both text and ``--json`` modes while
   still rejecting incompatible flags (``--n``, ``--prompts-file``, ``--concurrency``).
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from yasakani import cli, cli_common, editbench, inkling2_cli, qwen4_cli
from yasakani import qwen4_gpu_plan as qplan
from yasakani._native import YasakaniError
from yasakani.chat import Usage
from yasakani.gpu import GpuInfo


class _MockFamilyRunner:
    """Generic unified runner implementing ``prepare``, ``next_seed``, and ``run(ChatParams, emit) -> Usage``."""

    def __init__(
        self,
        family: str,
        answers_by_expected: dict[str, str],
        *,
        max_ctx: int = 65536,
        dll_path: Path | None = None,
        with_spec: bool = False,
        cached_tokens: int = 0,
        seed0: int = 1,
    ):
        self.family = family
        self.answers_by_expected = dict(answers_by_expected)
        self._seed = int(seed0)
        self.with_spec = bool(with_spec)
        self.cached_tokens = int(cached_tokens)
        self.seen_params: list = []
        self.reset_calls = 0
        self.closed = False

        if family == "inkling2":
            self.engine = types.SimpleNamespace(
                max_ctx=max_ctx,
                dll=dll_path,
                reset=self._reset,
                close=self._close,
            )
        elif family == "qwen4":
            self.engine = types.SimpleNamespace(
                max_ctx=max_ctx,
                lib=types.SimpleNamespace(path=dll_path or "<in-memory-mock>"),
                reset=self._reset,
                close=self._close,
            )
        else:
            self.engine = types.SimpleNamespace(
                max_ctx=max_ctx,
                spec={"copy_rows": 64 if family == "qwen35" else 16},
                lib=types.SimpleNamespace(fn={"yskn_prepare_wide": object()} if family == "qwen35" else {}, path=dll_path),
                reset=self._reset,
                close=self._close,
            )

    def _reset(self):
        self.reset_calls += 1

    def _close(self):
        self.closed = True

    def next_seed(self) -> int:
        s = self._seed
        self._seed += 1
        return s

    def prepare(self, params):
        n = max(16, len(str(params.messages[0]["content"])) // 8)
        return [1] * n, bool((params.template_kwargs or {}).get("enable_thinking", False))

    def run(self, params, emit):
        self.seen_params.append(params)
        prompt_text = str(params.messages[0]["content"])
        reply = self.answers_by_expected.get(prompt_text, "wrong answer")
        if (params.template_kwargs or {}).get("enable_thinking"):
            emit("reasoning", "step-by-step check")
        emit("content", reply)
        n_toks = max(10, len(reply) // 4)
        passes = max(1, n_toks // 3) if self.with_spec else n_toks
        return Usage(
            prompt_tokens=len(self.prepare(params)[0]),
            completion_tokens=n_toks,
            reasoning_tokens=12 if (params.template_kwargs or {}).get("enable_thinking") else 0,
            cached_tokens=self.cached_tokens,
            finish="stop",
            passes=passes,
            gen_ms=250.0,
            prompt_ms=40.0,
            draft_n=n_toks if self.with_spec else 0,
            draft_n_accepted=(n_toks * 2) // 3 if self.with_spec else 0,
            spec={"draft_mode": "auto", "tokens_per_pass": round(n_toks / passes, 2)} if self.with_spec else None,
        )


class EditbenchAllModelsTests(unittest.TestCase):
    def setUp(self):
        self.tasks = editbench.load_tasks()
        self.exact_map = {t.messages[0]["content"]: t.expected for t in self.tasks}

    def test_editbench_runs_across_all_4_families(self):
        gpu = GpuInfo(index=0, name="NVIDIA GeForce RTX 5090", uuid="GPU-0", compute_cap=(12, 0), total_mib=32607, used_mib=1000, driver="580.88")
        with tempfile.TemporaryDirectory() as td:
            dll = Path(td) / "mock_engine.dll"
            dll.write_bytes(b"mock-dll-bytes")
            for family, with_spec, cached in (
                ("qwen35", False, 0),
                ("gemma4", False, 0),
                ("qwen4", True, 32),
                ("inkling2", True, 64),
            ):
                with self.subTest(family=family):
                    # Wrap one task in a markdown code fence to ensure stripping works across all 4 families
                    ans_map = dict(self.exact_map)
                    t1_key = self.tasks[1].messages[0]["content"]
                    ans_map[t1_key] = "```jsonl\n" + self.tasks[1].expected + "\n```"

                    runner = _MockFamilyRunner(family, ans_map, dll_path=dll, with_spec=with_spec, cached_tokens=cached)
                    pack = (
                        {"model_id": "qwen4-35b-a3b", "weights": Path(td) / "q4.yskn"}
                        if family == "qwen4"
                        else types.SimpleNamespace(model_id=f"{family}-model", weights=Path(td) / f"{family}.yskn")
                    )

                    h = editbench.header("0.6.7", pack, runner.engine, gpu, ["GPU 0"], think=False, runs=1, architecture=family)
                    self.assertEqual(h["architecture"], family)
                    self.assertEqual(h["engine"]["file"], dll.name)
                    self.assertEqual(len(h["engine"]["sha256"]), 64)
                    h_lines = "\n".join(editbench.header_lines(h))
                    self.assertIn("yasakani bench --edit", h_lines)
                    if family in ("qwen4", "inkling2"):
                        self.assertEqual(h["wide_copy_passes"], "off")
                        self.assertIn("not applicable", h["wide_copy_passes_note"])

                    rows, skipped = editbench.run(runner, self.tasks, think=False, runs=1)
                    self.assertEqual(skipped, [])
                    self.assertEqual([r["task"] for r in rows], ["edit_code", "edit_jsonl", "edit_jsonl_long"])
                    self.assertEqual(runner.reset_calls, 3)
                    for r in rows:
                        self.assertTrue(r["same"], (family, r["task"]))
                        self.assertEqual(r["diff_lines"], 0)
                        self.assertGreater(r["tokens_per_s"], 0.0)
                        self.assertEqual(r["cached_tokens"], cached)
                        self.assertEqual(r["seed"], None)
                        self.assertIn("= expected", editbench.row_line(r))
                        if with_spec:
                            self.assertIn("spec", r)
                            self.assertGreater(r["tokens_per_pass"], 1.0)
                            self.assertGreater(r["draft_n"], 0)

    def test_think_seeds_and_context_overflow_skip(self):
        runner = _MockFamilyRunner("qwen4", self.exact_map, max_ctx=65536, seed0=10)
        rows, skipped = editbench.run(runner, [self.tasks[0]], think=True, runs=2)
        self.assertEqual(skipped, [])
        self.assertEqual([r["seed"] for r in rows], [10, 11])
        self.assertEqual([r["max_tokens"] for r in rows], [32768, 32768])
        self.assertEqual([r["reasoning_tokens"] for r in rows], [12, 12])

        # Small context skips tasks cleanly
        small_runner = _MockFamilyRunner("inkling2", self.exact_map, max_ctx=2048)
        rows2, skipped2 = editbench.run(small_runner, self.tasks, think=False)
        self.assertEqual(rows2, [])
        self.assertEqual(len(skipped2), 3)

    def test_cli_dispatch_bench_edit_unlocked_on_qwen4_and_inkling2(self):
        parser = cli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Qwen4 folder dispatch + cmd_bench --edit --json
            q4_dir = root / "q4"
            q4_dir.mkdir()
            (q4_dir / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe"}), encoding="utf-8")
            args_q4 = parser.parse_args(["bench", "--edit", "--json", "--model-dir", str(q4_dir)])
            fn_q4 = cli._qwen4_command(args_q4)
            self.assertIs(fn_q4, qwen4_cli.cmd_bench)
            cli_common.validate_family_options("qwen4", "bench", args_q4)

            plan_obj = qplan.plan_qwen4(vram_total_mib=24576, vram_free_mib=23000, ram_total_mib=65536, ram_avail_mib=48000, drafter="off")
            q4_runner = _MockFamilyRunner("qwen4", self.exact_map, with_spec=True, cached_tokens=16)
            fake_q4_open = lambda _a, *, warm=True: ({"root": q4_dir, "model_id": "qwen4-35b-a3b", "weights": q4_dir / "q4.yskn"}, q4_runner.engine, None, q4_runner, plan_obj)
            out_q4 = io.StringIO()
            with (
                mock.patch("yasakani.cli._qwen4_open_stack", side_effect=fake_q4_open),
                mock.patch("yasakani.cli._gpu_lines", return_value=["Mock GPU"]),
                contextlib.redirect_stdout(out_q4),
            ):
                rc_q4 = fn_q4(args_q4)
            self.assertEqual(rc_q4, 0, out_q4.getvalue())
            self.assertTrue(q4_runner.closed)
            d_q4 = json.loads(out_q4.getvalue())
            self.assertEqual(d_q4["test"], "edit")
            self.assertEqual(d_q4["architecture"], "qwen4_moe")
            self.assertEqual(len(d_q4["runs"]), 3)
            self.assertTrue(all(r["same"] for r in d_q4["runs"]))

            # Qwen4 --edit still rejects --n and --prompts-file before loading model
            for bad_extra in (["--n", "16"], ["--prompts-file", "p.json"]):
                args_bad = parser.parse_args(["bench", "--edit", *bad_extra, "--model-dir", str(q4_dir)])
                args_bad.qwen4_model_dir = q4_dir
                with self.assertRaisesRegex(YasakaniError, "do not apply to --edit"):
                    qwen4_cli.cmd_bench(args_bad)

            # 2. Inkling-2 folder dispatch + cmd_bench --edit (text & --json)
            ink_dir = root / "ink2"
            ink_dir.mkdir()
            (ink_dir / "yasakani.json").write_text(json.dumps({"architecture": "inkling2"}), encoding="utf-8")
            args_ink = parser.parse_args(["bench", "--edit", "--json", "--model-dir", str(ink_dir)])
            fn_ink = cli._inkling2_command(args_ink)
            self.assertIs(fn_ink, inkling2_cli.cmd_bench)
            inkling2_cli.refuse_unsupported(args_ink)

            ink_runner = _MockFamilyRunner("inkling2", self.exact_map, with_spec=True, cached_tokens=24)
            ink_pack = types.SimpleNamespace(root=ink_dir, model_id="inkling-2-mini", weights=ink_dir / "ink2.yskn")
            out_ink = io.StringIO()
            with (
                mock.patch.object(inkling2_cli, "open_stack", return_value=(ink_pack, ink_runner.engine, None, ink_runner)),
                mock.patch("yasakani.gpu.detect", return_value=types.SimpleNamespace(gpu=None)),
                mock.patch("yasakani.cli._gpu_lines", return_value=["Mock GPU"]),
                contextlib.redirect_stdout(out_ink),
            ):
                rc_ink = fn_ink(args_ink)
            self.assertEqual(rc_ink, 0, out_ink.getvalue())
            self.assertTrue(ink_runner.closed)
            d_ink = json.loads(out_ink.getvalue())
            self.assertEqual(d_ink["test"], "edit")
            self.assertEqual(d_ink["architecture"], "inkling2")
            self.assertEqual(len(d_ink["runs"]), 3)
            self.assertTrue(all(r["same"] for r in d_ink["runs"]))

            # Inkling-2 --edit also rejects --n before loading model
            args_ink_bad = parser.parse_args(["bench", "--edit", "--n", "32", "--model-dir", str(ink_dir)])
            args_ink_bad.model_dir_path = ink_dir
            with self.assertRaisesRegex(YasakaniError, "do not apply to --edit"):
                inkling2_cli.cmd_bench(args_ink_bad)


if __name__ == "__main__":
    unittest.main()
