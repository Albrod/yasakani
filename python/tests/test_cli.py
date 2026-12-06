# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import unittest
import unittest.mock
import urllib.request
from pathlib import Path

from tests import support

ROOT = Path(__file__).resolve().parent.parent
HAVE_TOK = support.tokenizer_dir() is not None
IS_POSIX = os.name == "posix"


def run_cli(*args, input_text=None, timeout=60):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1")
    env.pop("YASAKANI_DLL", None)
    env.pop("YASAKANI_MODEL_DIR", None)
    return subprocess.run([sys.executable, "-m", "yasakani", *args], input=input_text, capture_output=True, text=True,
                          timeout=timeout, cwd=str(ROOT), env=env)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class PrefillOptionTests(unittest.TestCase):
    """--prefill auto | new | old on the commands that open the engine; not given = None (then YASAKANI_PREFILL, else auto)."""

    def test_option(self):
        from yasakani import cli
        p = cli.build_parser()
        for cmd in ("chat", "serve", "bench", "selfcheck"):
            self.assertIsNone(p.parse_args([cmd]).prefill, cmd)
            for mode in ("auto", "new", "old"):
                self.assertEqual(p.parse_args([cmd, "--prefill", mode]).prefill, mode, cmd)
        with open(os.devnull, "w") as null, unittest.mock.patch("sys.stderr", null), self.assertRaises(SystemExit):
            p.parse_args(["chat", "--prefill", "fast"])

    def test_edit_copy_option(self):
        """--edit-copy on | off on the commands that open the engine; not given = None (then YASAKANI_EDIT_COPY, else the default)."""
        from yasakani import cli
        p = cli.build_parser()
        for cmd in ("chat", "serve", "bench", "selfcheck"):
            self.assertIsNone(p.parse_args([cmd]).edit_copy, cmd)
            for mode in ("on", "off"):
                self.assertEqual(p.parse_args([cmd, "--edit-copy", mode]).edit_copy, mode, cmd)
        with open(os.devnull, "w") as null, unittest.mock.patch("sys.stderr", null), self.assertRaises(SystemExit):
            p.parse_args(["chat", "--edit-copy", "auto"])

    def test_wrong_value_fails_first(self):
        """A wrong YASAKANI_PREFILL / YASAKANI_EDIT_COPY / option is reported before anything else can fail (here: no model folder)."""
        from yasakani import cli
        from yasakani._native import YasakaniError
        missing = os.path.join(os.path.dirname(os.path.abspath(__file__)), "no such model folder")
        p = cli.build_parser()
        cases = ((["--prefill", "new"], {"YASAKANI_PREFILL": "", "YASAKANI_EDIT_COPY": "yes"}, "--edit-copy must be one of on, off"),
                 ([], {"YASAKANI_PREFILL": "fast", "YASAKANI_EDIT_COPY": ""}, "--prefill must be one of auto, new, old"),
                 (["--edit-copy", "on"], {"YASAKANI_PREFILL": "0", "YASAKANI_EDIT_COPY": ""}, "--prefill must be one of auto, new, old"),
                 ([], {"YASAKANI_PREFILL": "", "YASAKANI_EDIT_COPY": ""}, "model folder not found"))
        for extra, env, want in cases:
            args = p.parse_args(["chat", "--model-dir", missing, "--dll", "none"] + extra)
            with unittest.mock.patch.dict(os.environ, env), self.assertRaises(YasakaniError) as cm:
                cli._open_stack(args, warm=False)
            self.assertIn(want, str(cm.exception), (extra, env))

    def test_info_lines(self):
        """yasakani info: the setting, and per GPU the line the start would print."""
        from yasakani import cli
        from yasakani import gpu as G
        found = G.parse("0, GPU-0, NVIDIA GeForce RTX 5090, 12.0, 32607, 1000, 616.92\n"
                        "1, GPU-1, NVIDIA GeForce RTX 4090, 8.9, 24564, 1000, 616.92\n")
        with unittest.mock.patch.dict(os.environ, {"YASAKANI_PREFILL": ""}):
            lines = cli._prefill_info_lines(found)
        self.assertEqual(lines[0], "prefill  prompt reading: setting auto (YASAKANI_PREFILL / --prefill)")
        self.assertEqual(lines[1], "         GPU 0: prompt reading: new (setting auto: 32607 MiB card)")
        self.assertTrue(lines[2].startswith("         GPU 1: prompt reading: as in 0.1.7 (setting auto: 24564 MiB card"))
        with unittest.mock.patch.dict(os.environ, {"YASAKANI_PREFILL": "new"}):
            self.assertEqual(cli._prefill_info_lines(found)[2],
                             "         GPU 1: prompt reading: new (setting new; 24564 MiB card, so prompt sizes of 0.1.7)")
        with unittest.mock.patch.dict(os.environ, {"YASAKANI_PREFILL": "fast", "YASAKANI_EDIT_COPY": ""}):
            lines = cli._prefill_info_lines(found)
        self.assertEqual(len(lines), 2)
        self.assertIn("--prefill must be one of auto, new, old", lines[0])
        self.assertEqual(lines[1], "edit     edit copy: setting %s (YASAKANI_EDIT_COPY / --edit-copy)" % G.EDIT_COPY_DEFAULT)
        with unittest.mock.patch.dict(os.environ, {"YASAKANI_PREFILL": "", "YASAKANI_EDIT_COPY": "on"}):
            self.assertEqual(cli._prefill_info_lines(found)[-1], "edit     edit copy: setting on (YASAKANI_EDIT_COPY / --edit-copy)")
        with unittest.mock.patch.dict(os.environ, {"YASAKANI_PREFILL": "", "YASAKANI_EDIT_COPY": "yes"}):
            self.assertIn("--edit-copy must be one of on, off", cli._prefill_info_lines(found)[-1])

    def test_report_row(self):
        """yasakani report: the prompt reading row under the wide passes, when the plan is known."""
        from yasakani import report
        m = dict(package="yasakani x", os="o", python="3",
                 library=dict(file="yskn.dll", sha256="0" * 16, build_info="b"),
                 gpu=dict(name="g", cc="12.0", total_mib=32607, sms=170, code="sm_120", driver="d", driver_model=None, power_limit_w=None,
                          max_sm_mhz=None, max_mem_mhz=None, display_attached=None, display_active=None, pstate=None, temperature_c=None,
                          sm_mhz=None, slowdown_reasons=None, free_mib_now=None),
                 model=dict(id="m", weights="w", context=1),
                 wide=dict(setting="on", status="-", mask=0, widths="-", reason="", cache="-", check_seconds=0.0, free_after_mib=None))
        self.assertNotIn("Prompt reading", report.render(dict(machine=dict(m))))
        self.assertNotIn("Prompt reading", report.render(dict(machine=dict(m, prefill=None))))
        row = "| Prompt reading | prompt reading: new (setting auto: 32607 MiB card) |"
        rows = report.render(dict(machine=dict(m, prefill=dict(reading="new", line="prompt reading: new (setting auto: 32607 MiB card)")))).split("\n")
        self.assertIn(row, rows)
        self.assertTrue(rows[rows.index(row) - 1].startswith("| Wide passes"))
        self.assertNotIn("Edit copy", "\n".join(rows))
        for mode in ("on", "off"):
            self.assertIn("| Edit copy | %s |" % mode, report.render(dict(machine=dict(m, edit_copy=mode))))


@unittest.skipUnless(HAVE_TOK and IS_POSIX, "needs the Qwen3.8 tokenizer files (YASAKANI_TEST_MODEL_DIR) and a POSIX test machine")
class CliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dll = str(support.stub_path())
        cls.folder = support.make_real_folder()
        cls.addClassCleanup(shutil.rmtree, cls.folder.parent, True)

    def test_help_and_version(self):
        r = run_cli("--version")
        self.assertEqual(r.returncode, 0)
        self.assertIn("yasakani", r.stdout)
        r = run_cli("serve", "--help")
        self.assertIn("--port", r.stdout)
        r = run_cli()
        self.assertNotEqual(r.returncode, 0)

    def test_info(self):
        r = run_cli("info", "--dll", self.dll, "--model-dir", str(self.folder))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("tokenizer  ok", r.stdout)
        self.assertIn("weights", r.stdout)
        r = run_cli("info", "--dll", "/nonexistent/yskn.dll")
        self.assertEqual(r.returncode, 1)
        self.assertIn("NOT FOUND", r.stdout)
        r = run_cli("info", "--dll", self.dll, "--model-dir", str(self.folder.parent / "missing"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("PROBLEM", r.stdout)

    def test_verify(self):
        d = self.folder.parent / "verify"
        shutil.copytree(self.folder, d, dirs_exist_ok=True)
        sums = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in ("bdraft2_k8.yskn", "kvq_u5.bin")}
        (d / "yasakani.json").write_text(json.dumps({"sha256": sums}), encoding="utf-8")
        r = run_cli("verify", "--model-dir", str(d))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("all files match", r.stdout)
        (d / "kvq_u5.bin").write_bytes(b"changed")
        r = run_cli("verify", "--model-dir", str(d))
        self.assertEqual(r.returncode, 1)
        self.assertIn("DIFFERENT", r.stdout)
        (d / "yasakani.json").unlink()
        r = run_cli("verify", "--model-dir", str(d))
        self.assertEqual(r.returncode, 2)

    def test_chat(self):
        r = run_cli("chat", "--model-dir", str(self.folder), "--dll", self.dll, "--max-ctx", "4096",
                    input_text="/think off\nhello\n/reset\n/bogus\n/exit\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("(thinking off)", r.stdout)
        self.assertIn("tokens/s", r.stdout)
        self.assertIn("complete", r.stdout)
        self.assertIn("(conversation cleared)", r.stdout)
        self.assertIn("commands:", r.stdout)

    def test_chat_ends_on_end_of_input(self):
        r = run_cli("chat", "--model-dir", str(self.folder), "--dll", self.dll, "--max-ctx", "4096", "--no-think", input_text="hi\n")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("complete", r.stdout)

    def test_bench(self):
        pf = self.folder.parent / "prompts.json"
        pf.write_text(json.dumps(["one", {"name": "two", "prompt": "second"}]), encoding="utf-8")
        r = run_cli("bench", "--model-dir", str(self.folder), "--dll", self.dll, "--max-ctx", "4096", "--prompts-file", str(pf), "--n", "16",
                    "--runs", "2", "--json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual(len(d["runs"]), 4)
        self.assertTrue(all(x["tokens"] == 16 for x in d["runs"]), d["runs"])
        self.assertEqual({x["test"] for x in d["runs"]}, {"test1", "two"})
        self.assertGreater(d["mean_tokens_per_s"], 0)
        r = run_cli("bench", "--model-dir", str(self.folder), "--dll", self.dll, "--max-ctx", "4096", "--n", "8")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("mean over 4 run(s)", r.stdout)

    def test_selfcheck_roundtrip(self):
        ref = self.folder.parent / "ref.json"
        common = ["--model-dir", str(self.folder), "--dll", self.dll, "--max-ctx", "4096"]
        r = run_cli("selfcheck", *common, "--write", str(ref))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(ref.read_text(encoding="utf-8"))
        self.assertEqual([c["name"] for c in d["cases"]], ["short-answer", "thinking", "plain-text"])
        r = run_cli("selfcheck", *common, "--reference", str(ref))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.count("PASS"), 3)
        d["cases"][1]["sha256"] = "0" * 64                          # a different output
        d["cases"][2]["prompt_sha256"] = "1" * 64                   # a different prompt
        ref.write_text(json.dumps(d), encoding="utf-8")
        r = run_cli("selfcheck", *common, "--reference", str(ref))
        self.assertEqual(r.returncode, 1)
        self.assertIn("output differs", r.stdout)
        self.assertIn("prompt ids differ", r.stdout)
        self.assertIn("FAILED for 2 case(s)", r.stdout)
        r = run_cli("selfcheck", *common)                           # no selfcheck.json in the folder
        self.assertEqual(r.returncode, 2)

    def test_gpu_memory_warning(self):
        from unittest import mock
        from yasakani import cli

        def smi(text):
            return mock.patch.object(cli.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=text, stderr=""))

        with mock.patch.object(cli.shutil, "which", return_value="nvidia-smi"):
            with smi("32607, 22003\n"):
                self.assertIsNone(cli._gpu_memory_warning())
            with smi("32607, 31880\n"):
                self.assertIn("almost full (31880 of 32607 MiB", cli._gpu_memory_warning())
                self.assertIn("Windows keeps part of it in ordinary memory", cli._gpu_memory_warning(os_name="nt"))
                self.assertNotIn("Windows", cli._gpu_memory_warning(os_name="posix"))
                self.assertIn("CUDA graph", cli._gpu_memory_warning(os_name="posix"))
            with smi("24564, 24000\n32607, 22003\n"):               # two GPUs: the one the engine was opened on
                self.assertIsNone(cli._gpu_memory_warning(1))
                self.assertIn("almost full", cli._gpu_memory_warning(0))
            with smi("no devices were found\n"):
                self.assertIsNone(cli._gpu_memory_warning())
        with mock.patch.object(cli.shutil, "which", return_value=None):
            self.assertIsNone(cli._gpu_memory_warning())

    def test_bad_inputs(self):
        r = run_cli("chat", "--dll", self.dll)
        self.assertEqual(r.returncode, 1)
        self.assertIn("--model-dir", r.stderr)
        r = run_cli("serve", "--model-dir", str(self.folder), "--dll", self.dll, "--host", "0.0.0.0", "--port", str(free_port()))
        self.assertEqual(r.returncode, 1)
        self.assertIn("without --api-key", r.stderr)
        bad = self.folder.parent / "nofiles"
        bad.mkdir()
        r = run_cli("chat", "--model-dir", str(bad), "--dll", self.dll)
        self.assertEqual(r.returncode, 1)
        self.assertIn("missing", r.stderr)

    def test_serve_port_in_use(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            r = run_cli("serve", "--model-dir", str(self.folder), "--dll", self.dll, "--port", str(port))
        self.assertEqual(r.returncode, 1)
        self.assertIn("cannot listen", r.stderr)

    def test_serve_end_to_end(self):
        port = free_port()
        env = {k: v for k, v in os.environ.items() if not k.startswith("YSKN_")}
        env.update(PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1", YSKN_STALE_SETTING="1")
        env.pop("YASAKANI_DLL", None)
        proc = subprocess.Popen([sys.executable, "-m", "yasakani", "serve", "--model-dir", str(self.folder), "--dll", self.dll, "--port", str(port),
                                 "--max-ctx", "4096", "--api-key", "k3y"], cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            base = "http://127.0.0.1:%d" % port
            status = None
            t0 = time.time()
            while time.time() - t0 < 40:
                try:
                    with urllib.request.urlopen(base + "/health", timeout=2) as resp:
                        status = json.loads(resp.read())["status"]
                except Exception:                                   # noqa: BLE001  (not up yet / loading: 503)
                    status = None
                if status == "ok":
                    break
                time.sleep(0.2)
            self.assertEqual(status, "ok", "server did not become ready")
            req = urllib.request.Request(base + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json", "Authorization": "Bearer k3y"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
                                                          "chat_template_kwargs": {"enable_thinking": False}}).encode())
            with urllib.request.urlopen(req, timeout=20) as resp:
                d = json.loads(resp.read())
            self.assertEqual(d["choices"][0]["finish_reason"], "length")
            self.assertEqual(d["usage"]["completion_tokens"], 8)
            req = urllib.request.Request(base + "/v1/models")
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(cm.exception.code, 401)
            proc.send_signal(signal.SIGINT)
            out, err = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 0, err)
            self.assertIn("stopping", err)
            self.assertIn("ignored 1 YSKN_* setting", err)           # the stale setting from the shell was dropped
            self.assertIn("API key required", err)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()


class V063CliRegressionTests(unittest.TestCase):
    """v0.6.3 regression tests for positional MODEL_DIR, Qwen4 CLI fixes, bench validation, report guard, and ROCm fallback."""

    def test_positional_model_dir_and_conflict(self):
        from yasakani import cli
        from yasakani._native import YasakaniError
        p = cli.build_parser()
        for cmd in ("serve", "chat", "bench", "info", "verify", "selfcheck", "report"):
            a = p.parse_args([cmd, "./my-model"])
            self.assertEqual(cli._effective_model_dir(a), "./my-model", cmd)
            b = p.parse_args([cmd, "--model-dir", "./my-model"])
            self.assertEqual(cli._effective_model_dir(b), "./my-model", cmd)
            same = p.parse_args([cmd, "./my-model", "--model-dir", "./my-model"])
            self.assertEqual(cli._effective_model_dir(same), "./my-model", cmd)
            diff = p.parse_args([cmd, "./dir_a", "--model-dir", "./dir_b"])
            with self.assertRaisesRegex(YasakaniError, "different paths"):
                cli._effective_model_dir(diff)

    def test_qwen4_verify_falls_back_to_sha256sums_txt(self):
        import contextlib
        import io
        import tempfile
        from yasakani import cli

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            f1 = d / "qwen4-quality.yskn"
            f2 = d / "qwen4.ple8"
            f1.write_bytes(b"YQK4hello")
            f2.write_bytes(b"ple-data")
            h1 = hashlib.sha256(f1.read_bytes()).hexdigest()
            h2 = hashlib.sha256(f2.read_bytes()).hexdigest()
            (d / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe", "model_id": "q4"}), encoding="utf-8")
            # Neither sha256 nor SHA256SUMS.txt -> exit 2
            args = cli.build_parser().parse_args(["verify", str(d)])
            args.qwen4_model_dir = d
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli._qwen4_cmd_verify(args)
            self.assertEqual(rc, 2)

            # With SHA256SUMS.txt (including an optional variant not downloaded locally) -> exit 0
            (d / "SHA256SUMS.txt").write_text(
                f"{h1}  qwen4-quality.yskn\n{h2} *qwen4.ple8\n{'0'*64}  qwen4-other-variant.yskn\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli._qwen4_cmd_verify(args)
            self.assertEqual(rc, 0, buf.getvalue())
            self.assertIn("all files match", buf.getvalue())

            # Tamper with file -> exit 1 + DIFFERENT
            f2.write_bytes(b"corrupted")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli._qwen4_cmd_verify(args)
            self.assertEqual(rc, 1)
            self.assertIn("DIFFERENT", buf.getvalue())

    def test_qwen4_resolve_files_cli_off_overrides_env_and_warns_multi_weights(self):
        import contextlib
        import io
        import tempfile
        from yasakani import cli

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a_p1.yskn").write_bytes(b"YQK4" + b"\x00" * 12)
            (d / "b_p3.yskn").write_bytes(b"YQK4" + b"\x00" * 12)
            df = d / "env_draft.yskn"
            vs = d / "env_vis.yskn"
            df.write_bytes(b"YQD2" + b"\x00" * 12)
            vs.write_bytes(b"YQV4" + b"\x00" * 12)
            p = cli.build_parser()
            args = p.parse_args(["serve", str(d), "--draft", "off", "--vision", "off"])
            err = io.StringIO()
            with unittest.mock.patch.dict(os.environ, {"YASAKANI_Q4_DFLASH2": str(df), "YASAKANI_Q4_VISION_FILE": str(vs)}), \
                    contextlib.redirect_stderr(err):
                info = cli._qwen4_resolve_files(d, {}, args)
            self.assertIsNone(info["draft"])
            self.assertIsNone(info["vision"])
            self.assertIn("multiple Qwen4 weight files", err.getvalue())
            self.assertEqual(info["weights"].name, "a_p1.yskn")

    def test_qwen4_open_stack_auto_unload_and_supports_vision_guard(self):
        import tempfile
        from types import SimpleNamespace
        from yasakani import cli
        from yasakani import qwen4_native, qwen4_runner, qwen4_tokenizer

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "w.yskn").write_bytes(b"YQK4" + b"\x00" * 16)
            (d / "q.ple4").write_bytes(b"ple4")
            (d / "v.yskn").write_bytes(b"YQV4" + b"\x00" * 16)
            (d / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe", "max_ctx": 65536}), encoding="utf-8")

            seen_runner_kw = {}

            class FakeEng:
                supports_vision = False
                max_ctx = 65536
                kv_bytes_per_tok = 5760
                ple_mode_name = "mmap"
                def __init__(self, *a, **kw):
                    pass
                def close(self):
                    pass

            class FakeRunner:
                def __init__(self, eng, fmt, **kw):
                    seen_runner_kw.update(kw)
                def warmup(self, say=None):
                    pass

            args = cli.build_parser().parse_args(["serve", str(d)])
            args.qwen4_model_dir = d
            with unittest.mock.patch.dict(os.environ, {"YASAKANI_NVIDIA_SMI": "none"}), \
                    unittest.mock.patch.object(qwen4_native, "Qwen4Engine", FakeEng), \
                    unittest.mock.patch.object(qwen4_runner, "Qwen4Runner", FakeRunner), \
                    unittest.mock.patch.object(qwen4_tokenizer, "Qwen4ChatFormatter", lambda r: SimpleNamespace()), \
                    unittest.mock.patch.object(cli, "_say", lambda *a: None):
                _, eng, _, _, _ = cli._qwen4_open_stack(args, warm=False)
            self.assertTrue(seen_runner_kw.get("vision_auto_unload"))
            self.assertIsNone(seen_runner_kw.get("vision_path"))
            self.assertIsNone(eng.vision_file)

    def test_qwen4_plan_clamping_recomputes_cache_and_vram(self):
        from yasakani import cli
        from yasakani import gpu as G

        g = G.GpuInfo(index=0, name="NVIDIA GeForce RTX 5090", uuid="GPU-1", compute_cap=(12, 0),
                      total_mib=32607, used_mib=500, driver="580.88")
        det = G.Detected(gpus=[g], candidates=[g], device=0, numbered=True)
        args = cli.build_parser().parse_args(["serve"])
        info_big = dict(profile="P1", weights=None, ple_by_suffix={}, draft=None, vision=None, max_ctx=1048576)
        info_small = dict(info_big, max_ctx=32768)
        p_big, _, _, _ = cli._qwen4_plan(info_big, args, det=det)
        p_small, _, _, _ = cli._qwen4_plan(info_small, args, det=det)
        self.assertEqual(p_small.max_ctx, 32768)
        self.assertLess(p_small.cache_gib, p_big.cache_gib)
        self.assertLess(p_small.estimated_vram_gib, p_big.estimated_vram_gib)

    def test_bench_validates_runs_and_n_before_model_load(self):
        from yasakani import cli
        from yasakani._native import YasakaniError
        p = cli.build_parser()
        for argv, pat in (
            (["bench", "--runs", "0"], "--runs"),
            (["bench", "--runs", "-2"], "--runs"),
            (["bench", "--n", "0"], "--n"),
            (["bench", "--n", "-5"], "--n"),
        ):
            args = p.parse_args(argv)
            with self.assertRaisesRegex(YasakaniError, pat):
                cli.cmd_bench(args)
            with self.assertRaisesRegex(YasakaniError, pat):
                cli._qwen4_cmd_bench(args)

    def test_report_rejects_non_qwen38_models_and_gemma4_rejects_qwen_vision(self):
        import tempfile
        from yasakani import cli, report
        from yasakani._native import YasakaniError

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Qwen4 folder is unlocked for report (widecheck capability marked skipped, not rejected as Qwen3.8-only)
            q4 = root / "q4"
            q4.mkdir()
            (q4 / "yasakani.json").write_text(json.dumps({"architecture": "qwen4_moe"}), encoding="utf-8")
            self.assertEqual(report._detect_report_target(q4), ("qwen4", "qwen4"))
            spec_q4, caps_q4 = report.capabilities_for("qwen4")
            self.assertFalse(spec_q4.supports_wide)
            self.assertTrue(caps_q4["supports_editbench"])

            # Gemma 4 folder is unlocked for report (widecheck skipped) AND still rejects --mmproj in _open_stack
            g4 = root / "g4"
            g4.mkdir()
            for fn in ("gemma4_31b_k6.yskn", "gemma4_bdraft2_k8.yskn", "tokenizer.json", "tokenizer_config.json"):
                (g4 / fn).write_bytes(b"x")
            (g4 / "yasakani.json").write_text(json.dumps({"architecture": "gemma4"}), encoding="utf-8")
            self.assertEqual(report._detect_report_target(g4), ("gemma4", "gemma4"))
            spec_g4, caps_g4 = report.capabilities_for("gemma4")
            self.assertFalse(spec_g4.supports_wide)
            self.assertTrue(caps_g4["supports_editbench"])
            args_v = cli.build_parser().parse_args(["serve", str(g4), "--mmproj", "mm.gguf"])
            with self.assertRaisesRegex(YasakaniError, "Gemma 4"):
                cli._open_stack(args_v, warm=False)

    def test_gpu_lines_falls_back_to_rocm_query(self):
        from yasakani import cli
        from yasakani import gpu as G
        rocm_gpu = G.GpuInfo(index=0, name="AMD Radeon AI PRO R9700", total_mib=32768, used_mib=512, driver="ROCm")
        with unittest.mock.patch.object(G, "smi_path", return_value=None), \
                unittest.mock.patch.object(G, "query", return_value=[rocm_gpu]):
            lines = cli._gpu_lines()
        self.assertEqual(len(lines), 1)
        self.assertIn("AMD Radeon AI PRO R9700", lines[0])
        self.assertIn("ROCm", lines[0])

    def test_effort_choices_include_off_and_high(self):
        from yasakani import cli
        p = cli.build_parser()
        for eff in ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max"):
            self.assertEqual(p.parse_args(["chat", "--effort", eff]).effort, eff)


if __name__ == "__main__":
    unittest.main()
