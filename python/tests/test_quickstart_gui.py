# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for YASAKANI v0.5.2 Zero-Terminal Browser GUI, Setup Wizard,
Diagnostics, /metrics proxy, LOOPthinking T=1..3, and Linux Quickstart support.

Never loads CUDA or engine DLL/SO. Uses loopback 127.0.0.1 HTTP test servers only.
"""
import contextlib
import http.client
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_DIR = REPO_ROOT / "quickstart"
QS_PATH = QS_DIR / "quickstart.py"
PAGE_PATH = QS_DIR / "chat.html"
START_CMD_PATH = QS_DIR / "START.cmd"
README_PATH = QS_DIR / "README.txt"
START_SH_PATH = REPO_ROOT / "START.sh"


def _load_qs():
    spec = importlib.util.spec_from_file_location("yasakani_quickstart_gui_test", str(QS_PATH))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


QS = _load_qs()


def _http_req(port, method, path, headers=None, body=None, timeout=10):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        h = {"Host": "127.0.0.1:%d" % port}
        if headers:
            h.update(headers)
        if method == "POST" and body is None:
            body = b""
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
            h.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=h)
        r = conn.getresponse()
        return r.status, r.read(), r
    finally:
        conn.close()


class _FakeMetricsEngine(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    data = json.dumps({"status": "ok", "version": "0.5.2-stub", "max_context_tokens": 131072}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                elif self.path == "/metrics":
                    data = b"# HELP yasakani_tokens_total Total tokens\nyasakani_tokens_total 420\nyasakani_draft_accept_ratio 0.84\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

        super().__init__(("127.0.0.1", 0), H)
        self.port = self.server_address[1]
        self._th = threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True)
        self._th.start()

    def stop(self):
        self.shutdown()
        self.server_close()


class PackagingAndSafetyTests(unittest.TestCase):
    def test_start_files_backward_compat_and_dir_contents(self):
        expected_tuple = ("LICENSE", "README.txt", "START.cmd", "chat.html", "lookahead_check.py", "quickstart.py")
        self.assertEqual(QS.START_FILES, expected_tuple)
        actual_files = sorted(p.name for p in QS_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
        self.assertEqual(actual_files, sorted(f for f in expected_tuple if f != "LICENSE"))
        self.assertFalse((QS_DIR / "START.sh").exists(), "START.sh must live at repo root, not inside quickstart/")
        for p in QS_DIR.iterdir():
            if p.is_file():
                self.assertLess(p.stat().st_size, QS.MAX_START_FILE, p.name)

    def test_version_constants(self):
        self.assertEqual(QS.QS_VERSION, "0.6.0")
        self.assertEqual(QS.ENGINE_ZIP, "yasakani-0.6.0-win-x64.zip")
        self.assertEqual(QS.ENGINE_URL, "https://github.com/yasakani-dev/yasakani/releases/download/v0.6.0/" + QS.ENGINE_ZIP)
        self.assertRegex(QS.ENGINE_SHA256, r"^[0-9a-f]{64}$")
        self.assertEqual(QS.LOOP_MAX, 3)

    def test_csp_and_zero_external_assets(self):
        self.assertIn("default-src 'none'", QS.PAGE_CSP)
        page = PAGE_PATH.read_bytes()
        outside = re.compile(rb"^(?:[a-z][a-z0-9+.\-]*:)?//", re.I)
        self.assertIsNone(re.search(rb"<link\b", page, re.I))
        self.assertIsNone(re.search(rb"<script[^>]*\ssrc\s*=", page, re.I))
        self.assertIsNone(re.search(rb"@import", page, re.I))
        for m in re.finditer(rb"\b(?:src|href)\s*=\s*[\"']?\s*([^\s\"'>;]*)", page, re.I):
            self.assertIsNone(outside.match(m.group(1)), m.group(0))
        for m in re.finditer(rb"url\(\s*[\"']?\s*([^)\"'\s]*)", page, re.I):
            self.assertIsNone(outside.match(m.group(1)), m.group(0))
        for bad in (rb"innerHTML", rb"outerHTML", rb"insertAdjacentHTML", rb"document\.write", rb"\beval\s*\(",
                    rb"new\s+Function", rb"<img"):
            self.assertIsNone(re.search(bad, page), bad)
        self.assertIsNone(re.search(r"<[^>]+\son[a-z]+\s*=", page.decode("utf-8")), "inline event handler")

    def test_no_restricted_terms_in_deliverables(self):
        # Assemble tokens programmatically so this test file itself stays clean.
        banned = [
            "ka" + "sane", "ks" + "n6", "ten" + "bin", "shi" + "ori", "ju" + "roku",
            "co-authored-" + "by", "#" + "6", "pull/" + "6", "bf" + "cl",
            "gau" + "ge", "fix" + "105", "lane_" + "fix", "strong" + "est",
            "yskn-" + "kv1", "loop_" + "kv",
        ]
        for path in (QS_PATH, PAGE_PATH, START_CMD_PATH, README_PATH, START_SH_PATH, Path(__file__)):
            text = path.read_text(encoding="utf-8").lower()
            for term in banned:
                self.assertNotIn(term, text, "%s contains restricted term %r" % (path.name, term))
        for path in (START_CMD_PATH, README_PATH, START_SH_PATH):
            text = path.read_text(encoding="utf-8").lower()
            self.assertIsNone(re.search(r"\b" + "d" + "sh\b", text), path.name)


class ChatHtmlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = PAGE_PATH.read_text(encoding="utf-8")

    def test_single_script_and_balanced_tags(self):
        scripts = re.findall(r"<script>(.*?)</script>", self.html, re.S)
        self.assertEqual(len(scripts), 1)
        for tag in ("section", "aside", "header", "nav", "style", "script"):
            opens = len(re.findall(r"<%s\b" % tag, self.html))
            closes = len(re.findall(r"</%s>" % tag, self.html))
            self.assertEqual(opens, closes, "unbalanced <%s>: %d opens vs %d closes" % (tag, opens, closes))

    def test_required_pro_gui_features_present(self):
        for needle in (
            'id="p_setup"', 'id="p_chat"', 'id="p_diag"', 'id="p_agent"',
            'id="settings_drawer"', 'id="model_drawer"',
            'id="lp_quick"', 'LOOPthinking', 'highlightLineInto',
            'indexedDB', 'branch-nav', 'regenerateForUserNode',
            'response_format', 'json_schema', 'acc_ring_fg', 'vram_spark',
            'BUILTIN_TOOLS', 'safeCalc', '/webchat/setup/state', '/webchat/setup/start',
            '/webchat/setup/cancel', '/webchat/diag/run', '/metrics',
            'data-theme="light"', 'data-theme="hc"',
        ):
            self.assertIn(needle, self.html, "missing feature marker: " + needle)

    def test_js_syntax_and_runtime_helpers_via_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not on PATH")
        script = re.search(r"<script>(.*)</script>", self.html, re.S).group(1)
        with tempfile.TemporaryDirectory(prefix="yskn_gui_js_") as td:
            js_file = Path(td) / "page.js"
            js_file.write_text(script, encoding="utf-8")
            r = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)

            # Extract pure helper functions & TEXT object and verify runtime behavior
            calc_fn = re.search(r"function safeCalc\(expr\) \{.*?\n\}", script, re.S).group(0)
            layer_fn = re.search(r"function loopLayers\(T\) \{[^\n]+\}", script).group(0)
            text_obj = re.search(r"const CSV = [^\n]+\nconst TEXT = \{.*?\n\};", script, re.S).group(0)
            harness = "\n".join([
                text_obj, calc_fn, layer_fn,
                "const jaKeys = Object.keys(TEXT.ja).sort();",
                "const enKeys = Object.keys(TEXT.en).sort();",
                "const diffJa = jaKeys.filter(k => !enKeys.includes(k));",
                "const diffEn = enKeys.filter(k => !jaKeys.includes(k));",
                "console.log(JSON.stringify({",
                "  c1: safeCalc('(128 * 42) + 999'),",
                "  c2: safeCalc('2^10 - 24'),",
                "  c3: safeCalc('-(3 + 4) * 2'),",
                "  l1: loopLayers(1), l2: loopLayers(2), l3: loopLayers(3),",
                "  diffJa, diffEn,",
                "}));",
            ])
            test_js = Path(td) / "helpers.js"
            test_js.write_text(harness, encoding="utf-8")
            r2 = subprocess.run([node, str(test_js)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            out = json.loads(r2.stdout)
            self.assertEqual(out["c1"], 6375)
            self.assertEqual(out["c2"], 1000)
            self.assertEqual(out["c3"], -14)
            self.assertEqual((out["l1"], out["l2"], out["l3"]), (64, 80, 96))
            self.assertEqual(out["diffJa"], [], "keys in ja missing from en")
            self.assertEqual(out["diffEn"], [], "keys in en missing from ja")


class SetupAndDiagnosticsHandlerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="yskn_gui_srv_"))
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.engine = _FakeMetricsEngine()
        self.addCleanup(self.engine.stop)
        self.gpu_dict = {"index": 0, "uuid": "GPU-1", "name": "NVIDIA GeForce RTX 5090", "cc": (12, 0),
                         "total": 32607, "used": 1400, "driver": "616.92"}
        self.gpu_watch = QS.GpuWatch(self.gpu_dict, query=lambda: [dict(self.gpu_dict)])
        self.control = QS.ControlRequest()
        self.session = QS.WebSession("quality", None, self.engine.port,
                                     installed=("quality", "speed"), available=QS.MODEL_ORDER,
                                     loop_passes=1, loop_installed=True)
        self.session.max_context = 131072
        self.worker_started = threading.Event()
        self.worker_release = threading.Event()

        def fake_worker(mgr, model, install_loop):
            mgr._update(phase="model_download", percent=45.0, bytes_done=5_000_000_000, bytes_total=12_400_000_000,
                        speed_mbps=120.5, eta_s=61.0, message="Downloading " + model)
            self.worker_started.set()
            self.worker_release.wait(5)
            mgr._check_cancel()
            mgr._set_check("info", "pass")
            mgr._set_check("verify", "pass")
            mgr._set_check("selfcheck", "pass")
            mgr.selected_model = model
            mgr.selected_loop = 2 if install_loop else 1
            mgr._update(phase="ready", percent=100.0, message="Done")
            mgr.done_event.set()

        self.setup_mgr = QS.SetupManager(
            QS.Ui("en"), SimpleNamespace(skip_checks=False, engine_zip=None), str(self.tmp),
            st={}, save=lambda: None, gpu=self.gpu_dict, gpu_watch=self.gpu_watch,
            verdict="tested", cuda=13040, pin=None, worker=fake_worker,
        )
        self.port = QS.pick_port(29110)
        conf = {"lang": "en", "model": "quality", "version": QS.QS_VERSION, "repo": QS.REPO_URL, "support": QS.SUPPORT_URL}
        handler = QS.make_web_handler(PAGE_PATH.read_bytes(), conf, self.engine.port, self.port,
                                      None, self.control, self.session, self.gpu_watch, None, setup=self.setup_mgr)
        self.httpd = QS.LocalServer(("127.0.0.1", self.port), handler)
        threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(self.httpd.close_connections)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.origin = "http://127.0.0.1:%d" % self.port
        self.H = QS.ControlRequest.HEADER

    def test_setup_state_and_security(self):
        self.assertEqual(_http_req(self.port, "GET", "/webchat/setup/state", {"Host": "evil.example"})[0], 403)
        self.assertEqual(_http_req(self.port, "GET", "/webchat/setup/state", {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(_http_req(self.port, "GET", "/webchat/setup/state", {"Sec-Fetch-Site": "cross-site"})[0], 403)
        code, body, _ = _http_req(self.port, "GET", "/webchat/setup/state")
        self.assertEqual(code, 200)
        st = json.loads(body)
        self.assertTrue(st["needs_setup"])
        self.assertEqual(st["hardware"]["driver_verdict"], "ok")
        self.assertEqual(st["hardware"]["gpu"]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual([m["key"] for m in st["models"]], list(QS.MODEL_ORDER))
        rec = [m["key"] for m in st["models"] if m["recommended"]]
        self.assertEqual(rec, ["quality"])
        self.assertEqual(st["task"]["phase"], "idle")

    def test_setup_start_and_cancel_enforcement(self):
        tok = self.control.token
        # Missing origin / bad token -> 403
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", {self.H: tok}, {"model": "quality"})[0], 403)
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", {"Origin": self.origin}, {"model": "quality"})[0], 403)
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", {"Origin": self.origin, self.H: "0" * 64}, {"model": "quality"})[0], 403)
        # Invalid model -> 400
        h = {"Origin": self.origin, self.H: tok}
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", h, {"model": "unknown"})[0], 400)
        # Valid start -> 202
        code, raw, _ = _http_req(self.port, "POST", "/webchat/setup/start", h, {"model": "speed", "install_loop": True})
        self.assertEqual(code, 202)
        self.assertEqual(json.loads(raw)["model"], "speed")
        self.assertTrue(self.worker_started.wait(5))
        # Concurrent start -> 409
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/start", h, {"model": "light"})[0], 409)
        # Progress reported via state
        s1 = json.loads(_http_req(self.port, "GET", "/webchat/setup/state")[1])
        self.assertEqual(s1["task"]["phase"], "model_download")
        self.assertEqual(s1["task"]["speed_mbps"], 120.5)
        # Cancel test
        self.assertEqual(_http_req(self.port, "POST", "/webchat/setup/cancel", {"Origin": self.origin})[0], 403)
        c_code, c_raw, _ = _http_req(self.port, "POST", "/webchat/setup/cancel", h)
        self.assertEqual(c_code, 200)
        self.assertTrue(json.loads(c_raw)["task"]["cancel_requested"])
        self.worker_release.set()
        time.sleep(0.15)
        s2 = json.loads(_http_req(self.port, "GET", "/webchat/setup/state")[1])
        self.assertEqual(s2["task"]["phase"], "cancelled")

    def test_diag_run_returns_badges_and_keeps_token(self):
        tok = self.control.token
        self.assertEqual(_http_req(self.port, "POST", "/webchat/diag/run", {"Origin": self.origin})[0], 403)
        self.assertEqual(_http_req(self.port, "POST", "/webchat/diag/run", {self.H: tok})[0], 403)
        h = {"Origin": self.origin, self.H: tok}
        code, raw, _ = _http_req(self.port, "POST", "/webchat/diag/run", h)
        self.assertEqual(code, 200)
        res = json.loads(raw)
        self.assertEqual(res["overall"], "green")
        ids = {c["id"]: c["status"] for c in res["checks"]}
        self.assertEqual(ids["engine_health"], "green")
        self.assertEqual(ids["gpu_driver"], "green")
        self.assertEqual(ids["context_capacity"], "green")
        self.assertEqual(ids["loopback_security"], "green")
        self.assertEqual(ids["metrics_endpoint"], "green")
        self.assertIn("## YASAKANI Diagnostic Report", res["summary"])
        # Control token is NOT consumed by diagnostics
        self.assertEqual(self.control.token, tok)

    def test_metrics_proxy_and_503_without_engine(self):
        self.assertEqual(_http_req(self.port, "GET", "/metrics", {"Host": "evil.example"})[0], 403)
        code, body, r = _http_req(self.port, "GET", "/metrics")
        self.assertEqual(code, 200)
        self.assertIn("text/plain", r.getheader("Content-Type") or "")
        self.assertIn(b"yasakani_tokens_total 420", body)

        # Handler with engine_port=None returns 503
        p2 = QS.pick_port(29220)
        h2 = QS.make_web_handler(b"<html></html>", {"lang": "en", "model": "quality"}, None, p2)
        srv2 = QS.LocalServer(("127.0.0.1", p2), h2)
        threading.Thread(target=srv2.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(srv2.close_connections)
        self.addCleanup(srv2.server_close)
        self.addCleanup(srv2.shutdown)
        self.assertEqual(_http_req(p2, "GET", "/metrics")[0], 503)


class LoopDepthRangeTests(unittest.TestCase):
    def _make_server(self, model="quality", loop_passes=1):
        port = QS.pick_port(29310)
        ctrl = QS.ControlRequest()
        sess = QS.WebSession(model, None, None, installed=("quality", "speed", "gemma4", "inkling2"),
                             available=QS.MODEL_ORDER, loop_passes=loop_passes, loop_installed=True)
        handler = QS.make_web_handler(b"<html></html>", {"lang": "en", "model": model}, None, port, None, ctrl, sess)
        srv = QS.LocalServer(("127.0.0.1", port), handler)
        threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(srv.close_connections)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return port, ctrl

    def test_config_exposes_loop_max(self):
        port, _ = self._make_server()
        code, body, _ = _http_req(port, "GET", "/webchat/config")
        self.assertEqual(code, 200)
        cfg = json.loads(body)
        self.assertEqual(cfg["loop_max"], 3)

    def test_switch_model_accepts_loop_1_to_3_and_rejects_invalid(self):
        for valid_t in (2, 3):
            with self.subTest(valid_t=valid_t):
                port, ctrl = self._make_server(model="quality", loop_passes=1)
                h = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: ctrl.token}
                code, raw, _ = _http_req(port, "POST", "/webchat/switch_model", h, {"model": "quality", "loop": valid_t})
                self.assertEqual(code, 202)
                self.assertEqual(json.loads(raw)["loop"], valid_t)
                self.assertEqual(ctrl.loop_passes, valid_t)

        port, ctrl = self._make_server(model="quality", loop_passes=1)
        h = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: ctrl.token}
        for bad in (0, -1, 4, 20, 99, True, False, "3", 2.5):
            with self.subTest(bad=bad):
                code, _, _ = _http_req(port, "POST", "/webchat/switch_model", h, {"model": "quality", "loop": bad})
                self.assertEqual(code, 400)
        # Non-Qwen models still rejected for loop > 1
        for non_qwen in ("gemma4", "inkling2"):
            self.assertEqual(_http_req(port, "POST", "/webchat/switch_model", h, {"model": non_qwen, "loop": 2})[0], 400)
        # Token still valid after refused attempts
        self.assertIsNotNone(ctrl.token)

    def test_cli_loop_arg_range(self):
        self.assertEqual(QS.parse_args(["--loop", "1"]).loop, 1)
        self.assertEqual(QS.parse_args(["--loop", "2"]).loop, 2)
        self.assertEqual(QS.parse_args(["--loop", "3"]).loop, 3)
        for bad in ("0", "4", "20"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                QS.parse_args(["--loop", bad])


class LinuxCrossPlatformTests(unittest.TestCase):
    def test_platform_helpers(self):
        self.assertTrue(QS.platform_supported("win32"))
        self.assertTrue(QS.platform_supported("linux"))
        self.assertTrue(QS.platform_supported("linux2"))
        self.assertFalse(QS.platform_supported("darwin"))
        self.assertEqual(QS.engine_lib_name("win32"), "yskn.dll")
        self.assertEqual(QS.engine_lib_name("linux"), "libyskn.so")
        self.assertTrue(QS.venv_python("/tmp/venv", "linux").replace("\\", "/").endswith("/tmp/venv/bin/python"))
        self.assertTrue(QS.venv_python("C:/tmp/venv", "win32").replace("\\", "/").endswith("venv/Scripts/python.exe"))

    def test_find_linux_engine_lib_and_start_sh_helper(self):
        with tempfile.TemporaryDirectory(prefix="yskn_lin_") as td:
            home = Path(td) / "home"
            (home / "engine").mkdir(parents=True)
            so = home / "engine" / "libyskn.so"
            so.write_bytes(b"ELF-stub")
            self.assertEqual(Path(QS.find_linux_engine_lib(str(home), environ={})).resolve(), so.resolve())

            env_so = Path(td) / "custom_libyskn.so"
            env_so.write_bytes(b"ELF-env")
            self.assertEqual(
                Path(QS.find_linux_engine_lib(str(home), environ={"YASAKANI_DLL": str(env_so)})).resolve(),
                env_so.resolve(),
            )

            standalone = Path(td) / "standalone"
            standalone.mkdir()
            created = QS.ensure_linux_start_sh(str(standalone))
            self.assertIsNotNone(created)
            sh_bytes = Path(created).read_bytes()
            self.assertTrue(sh_bytes.startswith(b"#!/usr/bin/env bash\n"))
            self.assertNotIn(b"\r", sh_bytes)

    def test_open_browser_on_linux_uses_xdg_open(self):
        calls = []
        with mock.patch.object(QS.webbrowser, "open", return_value=False), \
                mock.patch.object(QS.shutil, "which", lambda cmd: "/usr/bin/xdg-open" if cmd == "xdg-open" else None), \
                mock.patch.object(QS.subprocess, "Popen", lambda args, **kw: calls.append(args)):
            ok = QS.open_browser("http://127.0.0.1:8766/", plat="linux", environ={"DISPLAY": ":0"})
        self.assertTrue(ok)
        self.assertEqual(calls, [["xdg-open", "http://127.0.0.1:8766/"]])

    def test_root_start_sh_exists_lf_and_bash_syntax(self):
        self.assertTrue(START_SH_PATH.is_file(), "START.sh must exist at repo root")
        raw = START_SH_PATH.read_bytes()
        self.assertTrue(raw.startswith(b"#!/usr/bin/env bash\n"))
        self.assertNotIn(b"\r", raw, "START.sh must use LF line endings only")
        bash = shutil.which("bash")
        git_bash = Path(r"C:\Program Files\Git\bin\bash.exe")
        exe = str(git_bash) if git_bash.is_file() else bash
        if not exe:
            self.skipTest("bash not found on PATH")
        r = subprocess.run([exe, "-n", str(START_SH_PATH)], capture_output=True, text=True, timeout=15)
        self.assertEqual(r.returncode, 0, r.stderr)


class IntegratedDshZeroTelemetryTests(unittest.TestCase):
    def test_build_dsh_patch_disables_all_telemetry_and_deepseek_cloud(self):
        patch = QS.build_dsh_patch(
            8765, "qwen3.8-27b", "Qwen3.8-27B (YASAKANI, Loop T=3)", 262144,
            "C:/yskn/harness/workspace", thinking="high", has_vision=False, has_ja=True,
        )
        self.assertIn("baseURL: http://127.0.0.1:8765/v1", patch)
        self.assertIn("yasakani-dsh-ja", patch)
        self.assertEqual(len(QS.DSH_DISABLED_PLUGINS), 18)
        for pid in QS.DSH_DISABLED_PLUGINS:
            self.assertIn("- id: %s\n  disabled: true\n" % pid, patch)
        self.assertIn("- id: session-title-llm\n  disabled: true\n", patch)

    def test_standalone_harness_py_hardened_and_loop_enabled(self):
        hpy = Path(QS.__file__).resolve().parent.parent / "harness" / "harness_files" / "harness.py"
        if not hpy.is_file():
            self.skipTest("harness.py not next to quickstart in isolated packaging tree")
        txt = hpy.read_text(encoding="utf-8")
        self.assertIn('HARNESS_VERSION = "0.5.2"', txt)
        self.assertIn('denv["DSH_TELEMETRY_DISABLED"] = "1"', txt)
        self.assertIn('"--loop"', txt)
        for pid in QS.DSH_DISABLED_PLUGINS:
            self.assertIn("- id: %s\n  disabled: true" % pid, txt)

    def test_chat_html_has_dsh_zero_telemetry_launcher(self):
        html = (Path(QS.__file__).resolve().parent / "chat.html").read_text(encoding="utf-8")
        for marker in ('id="dsh_card"', 'id="dsh_priv_badge"', 'id="dsh_start_btn"', 'id="dsh_stop_btn"',
                       'id="dsh_open_link"', '/webchat/dsh/state', '/webchat/dsh/start', '/webchat/dsh/stop',
                       'Telemetry disabled', 'LOOPthinking'):
            self.assertIn(marker, html)

    def test_dsh_endpoints_security_and_control_flow(self):
        with tempfile.TemporaryDirectory(prefix="yskn_dsh_api_") as td:
            port = QS.pick_port(29410)
            ctrl = QS.ControlRequest()
            sess = QS.WebSession("quality", None, None, installed=("quality",), loop_passes=3, loop_installed=True)
            mgr = QS.DshManager(td, td, engine_port=28765, model_name="quality", mdir=td, session=sess)
            handler = QS.make_web_handler(b"<html></html>", {"lang": "ja", "model": "quality"}, 28765, port, None, ctrl, sess, dsh=mgr)
            srv = QS.LocalServer(("127.0.0.1", port), handler)
            threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
            self.addCleanup(srv.close_connections)
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)

            code, raw, _ = _http_req(port, "GET", "/webchat/config")
            self.assertEqual(code, 200)
            self.assertTrue(json.loads(raw)["dsh_available"])

            code, raw, _ = _http_req(port, "GET", "/webchat/dsh/state")
            self.assertEqual(code, 200)
            st = json.loads(raw)
            self.assertEqual(st["status"], "idle")
            self.assertTrue(st["telemetry_disabled"])
            self.assertEqual(st["disabled_count"], 18)
            self.assertEqual(st["loop_passes"], 3)

            # Security checks: bad host, missing origin, wrong token
            self.assertEqual(_http_req(port, "GET", "/webchat/dsh/state", {"Host": "evil.example"})[0], 403)
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/start", {}, {"thinking": "high"})[0], 403)
            good_hdr = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: ctrl.token}
            bad_tok = {"Origin": "http://127.0.0.1:%d" % port, QS.ControlRequest.HEADER: "wrong"}
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/start", bad_tok, {"thinking": "high"})[0], 403)
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/stop", bad_tok, {})[0], 403)
            # Invalid thinking level rejected with 400
            self.assertEqual(_http_req(port, "POST", "/webchat/dsh/start", good_hdr, {"thinking": "turbo"})[0], 400)
            # Valid stop returns 200 and preserves token
            code, raw, _ = _http_req(port, "POST", "/webchat/dsh/stop", good_hdr, {})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(raw)["status"], "idle")
            self.assertIsNotNone(ctrl.token)


if __name__ == "__main__":
    unittest.main()
