# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit tests for unified ``cli_common`` (declarative options, CLI bug fixes, shared runners)
and ``api_common`` (``parse_sampling_and_limits``, ``make_tool_call_id``, ``SingleToolGate``,
unified ``AnthropicResponder``, and ``ResponsesResponder``/``_ChatResponder`` single-tool cancellation)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

PYTHON_ROOT = Path(__file__).resolve().parent.parent
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from yasakani import anthropic, api_common, cli, cli_common, inkling2_cli, qwen4_cli, responses, runtime, server
from yasakani._native import YasakaniError
from yasakani.chat import RequestError, Usage


class _FakeSseHandler:
    """Minimal HTTP handler stub recording ``_start_sse``, ``_json``, and raw SSE bytes."""

    def __init__(self) -> None:
        self.wfile = io.BytesIO()
        self.sse_started = 0
        self.json_replies: list[tuple[int, dict]] = []
        self.close_connection = False

    def _start_sse(self) -> None:
        self.sse_started += 1

    def _json(self, code: int, obj: dict, close: bool = False, headers=None) -> None:
        self.json_replies.append((code, obj))


def _parse_named_sse(raw: bytes) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for block in raw.decode("utf-8").split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        ev = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data = line[len("data: "):]
        if data:
            out.append((ev, json.loads(data)))
    return out


class DeclarativeSupportedOptionsTests(unittest.TestCase):
    def test_qwen4_rejects_previously_ignored_non_qwen4_flags(self):
        parser = cli.build_parser()
        rejected_serve = (
            (["--yarn2"], "--yarn2"),
            (["--prefill", "new"], "--prefill"),
            (["--edit-copy", "on"], "--edit-copy"),
            (["--wide", "on"], "--wide"),
            (["--wide-recheck"], "--wide-recheck"),
            (["--fast", "on"], "--fast"),
            (["--draft-depth", "4"], "--draft-depth"),
            (["--copy", "auto"], "--copy"),
            (["--copy-min", "8"], "--copy-min"),
            (["--dflash-dir", "df"], "--dflash-dir"),
            (["--mmproj", "mm.gguf"], "--mmproj"),
            (["--llama-dir", "ll"], "--llama-dir"),
            (["--vision-model", "vm.gguf"], "--vision-model"),
            (["--vision-threads", "4"], "--vision-threads"),
            (["--parallel", "2"], "--parallel"),
            (["--keep-turn", "5"], "--keep-turn"),
            (["--max-wait", "5"], "--max-wait"),
            (["--conv-cache-mib", "1024"], "--conv-cache-mib"),
            (["--parallel-rows", "8"], "--parallel-rows"),
            (["--no-slot-reuse"], "--no-slot-reuse"),
            (["--parallel-check", "always"], "--parallel-check"),
        )
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("YASAKANI_MMPROJ", "YASAKANI_LLAMA_DIR", "YASAKANI_VISION_MODEL")
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            for extra, flag in rejected_serve:
                with self.subTest(extra=extra):
                    args = parser.parse_args(["serve", *extra])
                    with self.assertRaisesRegex(YasakaniError, flag):
                        cli_common.validate_family_options("qwen4", "serve", args)
                    with self.assertRaisesRegex(YasakaniError, flag):
                        qwen4_cli.cmd_serve(args)

        # Bench-only rejections on Qwen4 (--edit is now unlocked across all 4 families!)
        cli_common.validate_family_options("qwen4", "bench", parser.parse_args(["bench", "--edit"]))
        cli_common.validate_family_options("inkling2", "bench", parser.parse_args(["bench", "--edit"]))
        cli_common.validate_family_options("inkling2", "selfcheck", parser.parse_args(["selfcheck", "--write", "ref.json"]))
        for extra, flag in ((["--concurrency", "2"], "--concurrency"), (["--yarn2"], "--yarn2")):
            with self.subTest(bench=extra):
                args = parser.parse_args(["bench", *extra])
                with self.assertRaisesRegex(YasakaniError, flag):
                    qwen4_cli.cmd_bench(args)

    def test_qwen4_accepts_valid_flags_and_notes_env_mmproj(self):
        parser = cli.build_parser()
        args = parser.parse_args([
            "serve", "--ple-mode", "q4_pinned", "--kv-mode", "rotg4",
            "--dflash2", "df.yskn", "--vision-file", "vis.yskn",
            "--draft", "auto", "--vision", "auto", "--loop", "2",
            "--steer", "s.f32", "--suppress-tokens", "m.json",
        ])
        cli_common.validate_family_options("qwen4", "serve", args)

        # Inherited env YASAKANI_MMPROJ emits a one-time note instead of crashing Qwen4
        err_msgs: list[str] = []
        with mock.patch.dict(os.environ, {"YASAKANI_MMPROJ": "env_mm.gguf"}):
            args_env = cli.build_parser().parse_args(["serve"])
            self.assertEqual(args_env.mmproj, "env_mm.gguf")
            cli_common.validate_family_options("qwen4", "serve", args_env, say=lambda *a: err_msgs.append(" ".join(map(str, a))))
            cli_common.validate_family_options("qwen4", "serve", args_env, say=lambda *a: err_msgs.append(" ".join(map(str, a))))
        self.assertEqual(len(err_msgs), 1)
        self.assertIn("ignoring YASAKANI_MMPROJ", err_msgs[0])

    def test_qwen35_gemma4_and_inkling2_option_boundaries(self):
        parser = cli.build_parser()
        # Qwen3.8 rejects Qwen4 & Inkling-2-only flags
        for extra, flag in (
            (["--ple-mode", "mmap"], "--ple-mode"),
            (["--kv-mode", "bf16"], "--kv-mode"),
            (["--dflash2", "d.yskn"], "--dflash2"),
            (["--vision-file", "v.yskn"], "--vision-file"),
            (["--fast", "on"], "--fast"),
            (["--draft", "off"], "--draft"),
            (["--no-draft"], "--no-draft"),
            (["--draft-depth", "4"], "--draft-depth"),
            (["--copy", "auto"], "--copy"),
            (["--copy-min", "8"], "--copy-min"),
            (["--dflash-dir", "df"], "--dflash-dir"),
            (["--steer", "s.f32"], "--steer"),
            (["--vision", "on"], "--vision"),
        ):
            with self.subTest(q35=extra):
                args = parser.parse_args(["serve", *extra])
                with self.assertRaisesRegex(YasakaniError, flag):
                    cli_common.validate_family_options("qwen35", "serve", args)

        # Gemma 4 accepts plain serve (including default vision_max_image_tokens=1024), --edit-copy, --wide, --edit
        cli_common.validate_family_options("gemma4", "serve", parser.parse_args(["serve", "--edit-copy", "on", "--wide", "off"]))
        cli_common.validate_family_options("gemma4", "bench", parser.parse_args(["bench", "--edit"]))
        # Gemma 4 rejects --prefill, --yarn2, --loop, --parallel, --fast, --ple-mode, --concurrency
        for cmd_name, extra, flag in (
            ("serve", ["--prefill", "new"], "--prefill"),
            ("serve", ["--yarn2"], "--yarn2"),
            ("serve", ["--loop", "2"], "--loop"),
            ("serve", ["--parallel", "2"], "--parallel"),
            ("serve", ["--fast", "on"], "--fast"),
            ("serve", ["--ple-mode", "mmap"], "--ple-mode"),
            ("bench", ["--concurrency", "2"], "--concurrency"),
        ):
            with self.subTest(gemma4=(cmd_name, extra)):
                args = parser.parse_args([cmd_name, *extra])
                with self.assertRaisesRegex(YasakaniError, flag):
                    cli_common.validate_family_options("gemma4", cmd_name, args)

        # HF Inkling-2 accepts --dflash-dir, --draft-depth, --suppress-tokens, --vision-cache; rejects --fast, --copy
        cli_common.validate_family_options(
            "inkling2_hf", "serve",
            parser.parse_args(["serve", "--dflash-dir", "df", "--draft-depth", "5", "--suppress-tokens", "m.json", "--vision-cache", "c"]),
        )
        for extra, flag in ((["--fast", "on"], "--fast"), (["--copy", "auto"], "--copy"), (["--prefill", "new"], "--prefill")):
            with self.assertRaisesRegex(YasakaniError, flag):
                cli_common.validate_family_options("inkling2_hf", "serve", parser.parse_args(["serve", *extra]))

    def test_qwen4_cli_has_no_legacy_orig_hooks_magic(self):
        self.assertFalse(hasattr(qwen4_cli, "_ORIG_HOOKS"))
        self.assertFalse(hasattr(qwen4_cli, "_hook"))
        captured: list[str] = []
        with mock.patch("yasakani.cli._say", side_effect=lambda *a: captured.append(" ".join(map(str, a)))):
            hooks = cli_common.hooks_from_cli_module()
            hooks.say("hello", "hooks")
        self.assertEqual(captured, ["hello hooks"])


class CliBugFixTests(unittest.TestCase):
    def test_inkling2_cmd_serve_closes_runner_and_drops_dead_no_response_format(self):
        parser = cli.build_parser()
        args = parser.parse_args(["serve", "--port", "0", "--no-warmup"])
        args.model_dir_path = Path(".")

        fake_pack = types.SimpleNamespace(
            model_id="inkling-2-mini-test",
            sampling={"temperature": 1.0, "top_p": 1.0, "top_k": 0},
            max_ctx=32768,
            default_ctx=32768,
        )
        calls: list[str] = []
        fake_eng = types.SimpleNamespace(
            vision_problem="",
            cancel=lambda: calls.append("eng.cancel"),
            close=lambda: calls.append("eng.close"),
        )
        fake_runner = types.SimpleNamespace(
            vision=None,
            close=lambda: calls.append("runner.close"),
        )
        seen_cfgs: list[server.ServerConfig] = []
        real_bind = server.bind

        def spy_bind(st):
            seen_cfgs.append(st.cfg)
            return real_bind(st)

        with (
            mock.patch.object(inkling2_cli.ink.Ink2Pack, "load", return_value=fake_pack),
            mock.patch.object(inkling2_cli, "context_of", return_value=8192),
            mock.patch.object(inkling2_cli, "open_stack", return_value=(fake_pack, fake_eng, None, fake_runner)),
            mock.patch("yasakani.server.bind", side_effect=spy_bind),
            mock.patch("yasakani.cli._stop_on_signals"),
            mock.patch("yasakani.cli.time.sleep", side_effect=KeyboardInterrupt),
            mock.patch("yasakani.cli._say", lambda *a: None),
        ):
            rc = inkling2_cli.cmd_serve(args)

        self.assertEqual(rc, 0)
        self.assertEqual(calls, ["eng.cancel", "runner.close", "eng.close"])
        self.assertEqual(len(seen_cfgs), 1)
        self.assertFalse(hasattr(seen_cfgs[0], "no_response_format"))
        self.assertTrue(seen_cfgs[0].hf_inkling2)
        self.assertFalse(seen_cfgs[0].supports_response_format)
        self.assertTrue(server.ServerConfig().supports_response_format)

    def test_cli_chat_ctrl_c_reset_effort_high_and_image_commands(self):
        parser = cli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            img1 = Path(td) / "a.png"
            img2 = Path(td) / "b.png"
            img1.write_bytes(b"PNG1")
            img2.write_bytes(b"PNG2")

            # 1. Qwen3.8 chat: /effort high -> xhigh, /effort off -> enable_thinking=False,
            #    Ctrl+C -> eng.cancel() + eng.reset(), /reset -> eng.reset(), /image refused cleanly.
            eng_events: list[str] = []
            seen_params: list = []

            class _FakeEng:
                def cancel(self):
                    eng_events.append("cancel")

                def reset(self):
                    eng_events.append("reset")

                def close(self):
                    eng_events.append("close")

            class _FakeRunner:
                vision = None

                def __init__(self):
                    self.calls = 0

                def run(self, params, emit):
                    seen_params.append(params)
                    self.calls += 1
                    if self.calls == 1:
                        raise KeyboardInterrupt
                    emit("content", "ok")
                    return Usage(prompt_tokens=4, completion_tokens=1, gen_ms=10.0, finish="stop")

            fake_pack_q38 = types.SimpleNamespace(is_hf_inkling2=False, is_gemma4=False, sampling_defaults={})
            script_q38 = iter([
                "/effort high",
                "first interrupted",
                "second succeeds",
                "/effort off",
                "third no think",
                f"/image {img1}",
                "/reset",
                "/exit",
            ])
            args_q38 = parser.parse_args(["chat", "--model-dir", td])
            out_q38 = io.StringIO()
            with (
                mock.patch.object(cli, "_published_inkling2", return_value=False),
                mock.patch.object(cli, "_open_stack", return_value=(fake_pack_q38, _FakeEng(), None, _FakeRunner())),
                mock.patch.object(cli, "_use_color", return_value=False),
                mock.patch("builtins.input", side_effect=lambda _p="": next(script_q38)),
                contextlib.redirect_stdout(out_q38),
            ):
                rc = cli.cmd_chat(args_q38)

            self.assertEqual(rc, 0, out_q38.getvalue())
            self.assertEqual(eng_events, ["cancel", "reset", "reset", "close"])
            self.assertEqual(seen_params[0].template_kwargs.get("reasoning_effort"), "xhigh")
            # Interrupted turn was popped, so second turn sees only its own user message
            self.assertEqual([m["content"] for m in seen_params[1].messages], ["second succeeds"])
            self.assertEqual(seen_params[2].template_kwargs.get("enable_thinking"), False)
            self.assertIn("cannot do that:", out_q38.getvalue())

            # 2. HF Inkling-2 chat: /effort max, /image PATH, Ctrl+C restores pending_images, /image clear clears them.
            eng2_events: list[str] = []
            seen_params2: list = []

            class _FakeEng2:
                def cancel(self):
                    eng2_events.append("cancel")

                def reset(self):
                    eng2_events.append("reset")

                def close(self):
                    eng2_events.append("close")

            class _FakeVisionRunner:
                vision = object()

                def __init__(self):
                    self.calls = 0

                def run(self, params, emit):
                    seen_params2.append(params)
                    self.calls += 1
                    if self.calls == 1:
                        raise KeyboardInterrupt
                    emit("content", "saw it")
                    return Usage(prompt_tokens=10, completion_tokens=2, gen_ms=10.0, finish="stop")

            fake_pack_ink = types.SimpleNamespace(
                is_hf_inkling2=True,
                is_gemma4=False,
                sampling_defaults={"temperature": 1.0, "top_p": 1.0, "top_k": 0},
            )
            script_ink = iter([
                "/effort max",
                f"/image {img1}",
                "describe interrupted",
                "describe retry",
                f"/image {img2}",
                "/image clear",
                "plain text after clear",
                "/exit",
            ])
            args_ink = parser.parse_args(["chat", "--model-dir", td])
            out_ink = io.StringIO()
            with (
                mock.patch.object(cli, "_published_inkling2", return_value=True),
                mock.patch.object(cli, "_open_stack", return_value=(fake_pack_ink, _FakeEng2(), None, _FakeVisionRunner())),
                mock.patch.object(cli, "_use_color", return_value=False),
                mock.patch("builtins.input", side_effect=lambda _p="": next(script_ink)),
                contextlib.redirect_stdout(out_ink),
            ):
                rc2 = cli.cmd_chat(args_ink)

            self.assertEqual(rc2, 0, out_ink.getvalue())
            self.assertEqual(eng2_events, ["cancel", "reset", "close"])
            self.assertEqual(seen_params2[0].template_kwargs.get("reasoning_effort"), "max")
            # Pending image was restored after KeyboardInterrupt and attached to retry turn!
            retry_content = seen_params2[1].messages[-1]["content"]
            self.assertIsInstance(retry_content, list)
            self.assertEqual(retry_content[0]["type"], "image_url")
            self.assertEqual(retry_content[0]["image_url"]["url"], str(img1.resolve()))
            self.assertEqual(retry_content[1], {"type": "text", "text": "describe retry"})
            # After /image clear, the next turn is plain text without img2
            self.assertEqual(seen_params2[2].messages[-1]["content"], "plain text after clear")
            self.assertIn("(pending images cleared)", out_ink.getvalue())

    def test_qwen4_verify_and_run_verify_call_drop_page_cache(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f1 = d / "qwen4.yskn"
            f2 = d / "qwen4.ple4"
            f1.write_bytes(b"YQK4data")
            f2.write_bytes(b"PLE4data")
            sums = {
                f1.name: hashlib.sha256(f1.read_bytes()).hexdigest(),
                f2.name: hashlib.sha256(f2.read_bytes()).hexdigest(),
            }
            (d / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe", "sha256": sums}), encoding="utf-8")
            args = cli.build_parser().parse_args(["verify", str(d)])
            args.qwen4_model_dir = d

            dropped: list[Path] = []
            buf = io.StringIO()
            with mock.patch.object(runtime, "drop_page_cache", side_effect=lambda p: dropped.append(Path(p))), \
                    contextlib.redirect_stdout(buf):
                rc = qwen4_cli.cmd_verify(args)
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertEqual({p.name for p in dropped}, {"qwen4.yskn", "qwen4.ple4"})

    def test_run_selfcheck_compare_write_pass_and_diff(self):
        cases = [{"name": "c1", "prompt_ids": [1, 2]}, {"name": "c2", "prompt_ids": [3, 4]}]
        outputs = {"c1": [10, 20, 30], "c2": [40, 50, 60]}
        with tempfile.TemporaryDirectory() as td:
            ref = Path(td) / "ref.json"
            logs: list[str] = []
            rc_w = cli_common.run_selfcheck_compare(
                cases,
                lambda c: (outputs[c["name"]], {}),
                write_path=ref,
                expected_format="test-fmt-v1",
                say=logs.append,
            )
            self.assertEqual(rc_w, 0)
            self.assertTrue(ref.is_file())

            logs.clear()
            rc_ok = cli_common.run_selfcheck_compare(
                cases,
                lambda c: (outputs[c["name"]], {}),
                ref_path=ref,
                expected_format="test-fmt-v1",
                say=logs.append,
            )
            self.assertEqual(rc_ok, 0, logs)
            self.assertEqual(sum("PASS" in ln for ln in logs), 2)

            logs.clear()
            rc_fail = cli_common.run_selfcheck_compare(
                cases,
                lambda c: ([10, 99, 30] if c["name"] == "c1" else outputs[c["name"]], {}),
                ref_path=ref,
                expected_format="test-fmt-v1",
                say=logs.append,
            )
            self.assertEqual(rc_fail, 1, logs)
            self.assertTrue(any("first different token: #2" in ln for ln in logs), logs)

            logs.clear()
            rc_missing = cli_common.run_selfcheck_compare(
                cases,
                lambda c: (outputs[c["name"]], {}),
                ref_path=Path(td) / "missing.json",
                say=logs.append,
            )
            self.assertEqual(rc_missing, 2)


class ApiCommonTests(unittest.TestCase):
    def test_parse_sampling_and_limits_defaults_caps_and_validation(self):
        cfg = server.ServerConfig(default_max_tokens=2048, max_tokens_cap=512, default_seed=77)
        cfg.sampling_defaults = {"temperature": 0.6, "top_p": 0.85, "top_k": 40}

        # Defaults inherited & capped by max_tokens_cap
        lim = api_common.parse_sampling_and_limits({}, cfg)
        self.assertEqual(lim.max_tokens, 512)
        self.assertEqual(lim.temperature, 0.6)
        self.assertEqual(lim.top_p, 0.85)
        self.assertEqual(lim.top_k, 40)
        self.assertEqual(lim.min_p, 0.0)
        self.assertEqual(lim.seed, 77)
        self.assertFalse(lim.ignore_eos)
        self.assertTrue(lim.loop_guard)

        # Priority order: max_completion_tokens > max_tokens
        lim2 = api_common.parse_sampling_and_limits({"max_completion_tokens": 120, "max_tokens": 300, "seed": 5}, cfg)
        self.assertEqual(lim2.max_tokens, 120)
        self.assertEqual(lim2.seed, 5)

        # Required max_tokens (Anthropic) & max_output_tokens (Responses)
        with self.assertRaisesRegex(RequestError, "max_tokens is required"):
            api_common.parse_sampling_and_limits({}, cfg, max_token_keys=("max_tokens",), max_tokens_required=True)
        lim_r = api_common.parse_sampling_and_limits({"max_output_tokens": 99}, cfg, max_token_keys=("max_output_tokens",))
        self.assertEqual(lim_r.max_tokens, 99)

        # Feature switches
        lim_off = api_common.parse_sampling_and_limits(
            {"min_p": 0.5, "ignore_eos": True, "loop_guard": False},
            cfg,
            allow_min_p=False,
            allow_ignore_eos=False,
            allow_loop_guard=False,
        )
        self.assertEqual((lim_off.min_p, lim_off.ignore_eos, lim_off.loop_guard), (0.0, False, True))

        # Invalid values rejected with RequestError (or custom error_cls)
        class _CustomErr(ValueError):
            pass

        for bad in (
            {"max_tokens": 0},
            {"max_tokens": -5},
            {"max_tokens": True},
            {"max_tokens": 12.5},
            {"temperature": -0.1},
            {"temperature": 2.5},
            {"temperature": True},
            {"temperature": float("nan")},
            {"top_p": 0.0},
            {"top_p": 1.1},
            {"top_k": -1},
            {"top_k": False},
            {"min_p": -0.01},
            {"min_p": 1.2},
            {"seed": True},
            {"seed": 1.5},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(_CustomErr):
                    api_common.parse_sampling_and_limits(bad, cfg, error_cls=_CustomErr)

    def test_make_tool_call_id_and_compat_wrappers(self):
        exp_call = "call_" + hashlib.sha256(b"42:3").hexdigest()[:16]
        exp_toolu = "toolu_" + hashlib.sha256(b"42:3").hexdigest()[:16]
        self.assertEqual(api_common.make_tool_call_id("call_", 42, 3), exp_call)
        self.assertEqual(server.seeded_tool_call_id(42, 3), exp_call)
        self.assertEqual(responses.make_call_id(42, 3), exp_call)
        self.assertEqual(anthropic.tool_use_id(42, 3), exp_toolu)

        r1 = api_common.make_tool_call_id("call_", None, 0)
        r2 = api_common.make_tool_call_id("call_", None, 0)
        self.assertTrue(r1.startswith("call_") and len(r1) == len("call_") + 24)
        self.assertNotEqual(r1, r2)

    def test_anthropic_responder_stream_and_nonstream_and_unification(self):
        # Legacy split classes removed
        self.assertFalse(hasattr(anthropic, "AnthropicStream"))
        self.assertFalse(hasattr(anthropic, "AnthropicCollector"))
        self.assertFalse(hasattr(anthropic, "_SingleToolGate"))

        # 1. Non-streaming with omitted_thinking + SingleToolGate cancel + finish_reason preservation
        h_ns = _FakeSseHandler()
        cancelled: list[bool] = []
        gate_ns = api_common.SingleToolGate(enabled=True, on_limit=lambda: cancelled.append(True))
        resp_ns = anthropic.AnthropicResponder(
            h_ns, stream=False, msg_id="msg_unit1", model="qwen4", prompt_tokens=15,
            seed=7, omitted_thinking=True, single_tool_gate=gate_ns,
        )
        resp_ns.on_event("reasoning", "hidden")
        resp_ns.on_event("content", "Calling tool.")
        resp_ns.on_event("tool_call", {"name": "search", "arguments": {"q": "yasakani"}})
        resp_ns.on_event("tool_call", {"name": "search", "arguments": {"q": "dropped"}})
        resp_ns.on_event("content", "dropped text")
        resp_ns.finish(Usage(prompt_tokens=15, completion_tokens=8, cached_tokens=5, finish="length"))

        self.assertEqual(cancelled, [True])
        self.assertEqual(len(h_ns.json_replies), 1)
        code, payload = h_ns.json_replies[0]
        self.assertEqual(code, 200)
        self.assertEqual(payload["stop_reason"], "tool_use")
        self.assertEqual([b["type"] for b in payload["content"]], ["thinking", "text", "tool_use"])
        self.assertEqual(payload["content"][0]["thinking"], "")
        self.assertEqual(payload["content"][2]["id"], anthropic.tool_use_id(7, 0))
        self.assertEqual(payload["content"][2]["input"], {"q": "yasakani"})
        self.assertEqual(payload["usage"], {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 8})

        # 2. Streaming SSE lifecycle + SingleToolGate
        h_st = _FakeSseHandler()
        cancelled_st: list[bool] = []
        gate_st = api_common.SingleToolGate(enabled=True, on_limit=lambda: cancelled_st.append(True))
        resp_st = anthropic.AnthropicResponder(
            h_st, stream=True, msg_id="msg_unit2", model="qwen4", prompt_tokens=12,
            seed=9, single_tool_gate=gate_st,
        )
        resp_st.on_event("reasoning", "step1")
        resp_st.on_event("tool_call", {"name": "ping", "arguments": {"x": 1}})
        resp_st.on_event("tool_call", {"name": "ping", "arguments": {"x": 2}})
        resp_st.finish(Usage(prompt_tokens=12, completion_tokens=5, finish="length"))

        self.assertEqual(h_st.sse_started, 1)
        self.assertTrue(resp_st.started)
        self.assertTrue(h_st.close_connection)
        self.assertEqual(cancelled_st, [True])
        evs = _parse_named_sse(h_st.wfile.getvalue())
        self.assertEqual(evs[0][0], "message_start")
        self.assertEqual(evs[-2][0], "message_delta")
        self.assertEqual(evs[-2][1]["delta"]["stop_reason"], "tool_use")
        self.assertEqual(evs[-1][0], "message_stop")
        tool_starts = [p for ev, p in evs if ev == "content_block_start" and p["content_block"]["type"] == "tool_use"]
        self.assertEqual(len(tool_starts), 1)
        self.assertEqual(tool_starts[0]["content_block"]["id"], anthropic.tool_use_id(9, 0))

    def test_single_tool_gate_cancels_active_in_responses_and_chat_responders(self):
        # 1. Direct unit test: ResponsesResponder uses handler._start_sse() and fires on_limit once on 1st tool_call
        h = _FakeSseHandler()
        state = server.ApiState(server.ServerConfig(model_id="m"))
        ctx = responses.ResponsesContext(
            response_id="resp_test1", hex_id="test1", created_at=1, model_id="m", store=False,
            previous_response_id=None, instructions=None, input_items=[], parallel_tool_calls=False,
            tools_echo=[], tool_choice_echo="auto", text_echo={"format": {"type": "text"}},
            reasoning_echo=None, metadata={}, max_output_tokens=64, seed=5, temperature=0.0, top_p=1.0,
        )
        fired: list[bool] = []
        rr = responses.ResponsesResponder(
            h, state, ctx, stream=True, timings_fn=server.timings_json,
            single_tool_gate=api_common.SingleToolGate(enabled=True, on_limit=lambda: fired.append(True)),
        )
        rr.on_event("tool_call", {"name": "f", "arguments": {"a": 1}})
        rr.on_event("tool_call", {"name": "f", "arguments": {"a": 2}})
        rr.on_event("content", "should be blocked")
        rr.finish(Usage(prompt_tokens=4, completion_tokens=2, finish="length"))

        self.assertEqual(h.sse_started, 1)
        self.assertEqual(fired, [True])
        evs = _parse_named_sse(h.wfile.getvalue())
        self.assertEqual(evs[-1][0], "response.completed")
        final_resp = evs[-1][1]["response"]
        self.assertEqual(final_resp["status"], "completed")
        self.assertEqual(len(final_resp["output"]), 1)
        self.assertEqual(final_resp["output"][0]["arguments"], '{"a": 1}')

        # 2. Live HTTP server test across BOTH /v1/responses and /v1/chat/completions (stream=False & True)
        #    with a mock runner that ignores params.parallel_tool_calls and emits 2 tool calls + finish="length".
        class _TwoToolEngine:
            max_ctx = 4096

            def __init__(self) -> None:
                self.cancel_calls = 0

            def cancel(self) -> None:
                self.cancel_calls += 1

            def reset(self) -> None:
                pass

        class _TwoToolRunner:
            vision = None
            sampling_defaults = {}

            def __init__(self, eng: _TwoToolEngine) -> None:
                self.engine = eng

            def prepare_checked(self, params):
                return ([1, 2, 3], False)

            def run(self, params, emit, prepared=None, eng=None):
                emit("tool_call", {"name": "get_weather", "arguments": {"city": "Osaka"}})
                emit("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})
                emit("content", "trailing text after single tool")
                return Usage(prompt_tokens=3, completion_tokens=6, finish="length")

        eng = _TwoToolEngine()
        cfg = server.ServerConfig(host="127.0.0.1", port=0, model_id="m")
        st = server.ApiState(cfg)
        st.runner = _TwoToolRunner(eng)
        httpd = server.bind(st)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3.0)))

        def _post(path: str, body: dict) -> tuple[int, bytes]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            self.addCleanup(conn.close)
            conn.request(
                "POST", path,
                body=json.dumps(body).encode("utf-8"),
                headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
            )
            r = conn.getresponse()
            return r.status, r.read()

        # 2a. /v1/responses non-stream & stream
        resp_tools = [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
        for is_stream in (False, True):
            eng.cancel_calls = 0
            code, raw = _post("/v1/responses", {
                "input": "weather?", "tools": resp_tools, "parallel_tool_calls": False, "stream": is_stream, "seed": 11,
            })
            self.assertEqual(code, 200, raw)
            self.assertEqual(eng.cancel_calls, 1, f"/v1/responses stream={is_stream} must call engine.cancel() once")
            obj = _parse_named_sse(raw)[-1][1]["response"] if is_stream else json.loads(raw.decode("utf-8"))
            self.assertEqual(obj["status"], "completed")
            self.assertEqual(len(obj["output"]), 1)
            self.assertEqual(json.loads(obj["output"][0]["arguments"]), {"city": "Osaka"})

        # 2b. /v1/chat/completions non-stream & stream
        chat_tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        for is_stream in (False, True):
            eng.cancel_calls = 0
            code, raw = _post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": chat_tools,
                "parallel_tool_calls": False,
                "stream": is_stream,
                "seed": 11,
            })
            self.assertEqual(code, 200, raw)
            self.assertEqual(eng.cancel_calls, 1, f"/v1/chat/completions stream={is_stream} must call engine.cancel() once")
            if is_stream:
                chunks = [
                    json.loads(ln[6:])
                    for ln in raw.decode("utf-8").splitlines()
                    if ln.startswith("data: {")
                ]
                tc_deltas = [c["choices"][0]["delta"]["tool_calls"] for c in chunks if c.get("choices") and c["choices"][0]["delta"].get("tool_calls")]
                self.assertEqual(len(tc_deltas), 1)
                self.assertEqual(json.loads(tc_deltas[0][0]["function"]["arguments"]), {"city": "Osaka"})
                content_deltas = [c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices")]
                self.assertEqual("".join(content_deltas), "")
                finishes = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0].get("finish_reason")]
                self.assertEqual(finishes, ["tool_calls"])
            else:
                obj = json.loads(raw.decode("utf-8"))
                self.assertEqual(obj["choices"][0]["finish_reason"], "tool_calls")
                tcs = obj["choices"][0]["message"]["tool_calls"]
                self.assertEqual(len(tcs), 1)
                self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"city": "Osaka"})
                self.assertIsNone(obj["choices"][0]["message"]["content"])


if __name__ == "__main__":
    unittest.main()
