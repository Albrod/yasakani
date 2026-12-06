# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for server & Qwen4 runner type unification, disconnect watchdog, and observability.

Verifies:
  1. Unified canonical types between ``yasakani.qwen4_runner`` and ``yasakani.chat``
     (``ChatParams``, ``RequestError``, ``ContextLengthError``, ``Usage``, ``StopFilter``),
     including ``parallel_tool_calls`` and cross-module exception handling.
  2. Unified ``_RequestWatchdog`` for both streaming and non-streaming requests:
     - cancels blocking non-streaming (``stream=False``) requests on ``/v1/chat/completions``,
       ``/v1/messages``, and ``/v1/responses`` when a loopback TCP client disconnects;
     - never false-triggers on healthy keep-alive requests or consumes unread pipelined bytes;
     - gracefully no-ops on mock/non-socket objects.
  3. Observability & telemetry additions:
     - ``GET /health`` exposes ``"loaded": False`` while loading (503) and ``"loaded": True`` when ready (200);
     - ``GET /v1/models`` / ``model_json`` exposes ``"context_length"`` when a runner provides positive int
       ``engine.max_ctx`` / ``eng.max_ctx`` / ``max_ctx`` and omits it when no runner is attached;
     - ``PrefixCacheIndex`` tracks and exposes ``yasakani_prefix_cache_matched_tokens_total`` in ``/metrics``.
"""
from __future__ import annotations

import http.client
import io
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import chat as ychat
from yasakani import qwen4_runner as qrun
from yasakani import server as ysrv
from yasakani.chat import Usage
from yasakani.server import ApiState, PrefixCacheIndex, ServerConfig, _RequestWatchdog, bind, client_gone, model_json


class _BlockingEngine:
    def __init__(self, max_ctx: int = 32768):
        self.max_ctx = max_ctx
        self.cancel_event = threading.Event()
        self.cancel_calls = 0
        self.reset_calls = 0
        self._lock = threading.Lock()

    def cancel(self) -> None:
        with self._lock:
            self.cancel_calls += 1
        self.cancel_event.set()

    def reset(self) -> None:
        with self._lock:
            self.reset_calls += 1


class _NonCancelCbRunner:
    """Runner intentionally WITHOUT supports_cancel_cb so disconnect must be driven by _RequestWatchdog."""

    supports_cancel_cb = False

    def __init__(self, engine: _BlockingEngine, run_fn):
        self.engine = engine
        self.vision = None
        self.sampling_defaults = {}
        self._run_fn = run_fn

    def prepare_checked(self, params):
        ids = [10, 20, 30]
        for msg in params.messages:
            ids.append(100 + len(str(msg.get("content") or "")))
        return (ids, False)

    def run(self, params, emit, prepared=None, eng=None):
        return self._run_fn(self.engine, params, emit, prepared, eng)


def _send_raw_post(port: int, path: str, payload: dict) -> socket.socket:
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    ).encode("ascii") + body
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock.sendall(req)
    return sock


def _force_abort_socket(sock: socket.socket) -> None:
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


class Qwen4ChatTypeUnificationTests(unittest.TestCase):
    def test_canonical_types_are_identical_objects(self):
        self.assertIs(qrun.ChatParams, ychat.ChatParams)
        self.assertIs(qrun.RequestError, ychat.RequestError)
        self.assertIs(qrun.ContextLengthError, ychat.ContextLengthError)
        self.assertIs(qrun.Usage, ychat.Usage)
        self.assertIs(qrun.StopFilter, ychat.StopFilter)
        self.assertIs(qrun.context_length_error, ychat.context_length_error)

    def test_parallel_tool_calls_and_usage_vision_fields_preserved(self):
        p_default = qrun.ChatParams(messages=[{"role": "user", "content": "hi"}])
        self.assertIsInstance(p_default, ychat.ChatParams)
        self.assertTrue(p_default.parallel_tool_calls)

        p_single = qrun.ChatParams(
            messages=[{"role": "user", "content": "call one tool"}],
            parallel_tool_calls=False,
        )
        self.assertIsInstance(p_single, ychat.ChatParams)
        self.assertFalse(p_single.parallel_tool_calls)

        u = qrun.Usage(prompt_tokens=12, completion_tokens=5, vision={"images": 2, "image_tokens": 16})
        self.assertIsInstance(u, ychat.Usage)
        self.assertEqual(u.vision, {"images": 2, "image_tokens": 16})

    def test_cross_module_request_and_context_length_errors(self):
        bad_msgs = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "clip.mp4"}}]}]
        with self.assertRaises(ychat.RequestError) as cm_chat:
            qrun.extract_qwen4_images(bad_msgs)
        self.assertIsInstance(cm_chat.exception, qrun.RequestError)
        self.assertIsInstance(cm_chat.exception, ychat.RequestError)

        with self.assertRaises(qrun.RequestError) as cm_qrun:
            qrun.extract_qwen4_images(bad_msgs)
        self.assertIsInstance(cm_qrun.exception, ychat.RequestError)

        ctx_err = qrun.context_length_error(5000, 4096)
        self.assertIsInstance(ctx_err, ychat.ContextLengthError)
        self.assertIsInstance(ctx_err, qrun.ContextLengthError)
        self.assertIsInstance(ctx_err, ychat.RequestError)
        self.assertIsInstance(ctx_err, qrun.RequestError)
        self.assertEqual(ctx_err.code, "context_length_exceeded")

    def test_import_order_independence_in_fresh_interpreter(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(PKG_PYTHON))
        code = (
            "from yasakani import qwen4_runner, chat; "
            "assert qwen4_runner.ChatParams is chat.ChatParams; "
            "assert qwen4_runner.RequestError is chat.RequestError; "
            "assert qwen4_runner.ContextLengthError is chat.ContextLengthError; "
            "assert qwen4_runner.Usage is chat.Usage; "
            "p = qwen4_runner.ChatParams(messages=[{'role': 'user', 'content': 'hi'}], parallel_tool_calls=False); "
            "assert p.parallel_tool_calls is False"
        )
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", code],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class RequestWatchdogTests(unittest.TestCase):
    def _start_server(self, run_fn, *, max_ctx: int = 32768):
        engine = _BlockingEngine(max_ctx=max_ctx)
        cfg = ServerConfig(host="127.0.0.1", port=0, model_id="test-model")
        state = ApiState(cfg)
        state.version = "0.6.7"
        state.runner = _NonCancelCbRunner(engine, run_fn)
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()

        def _cleanup():
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=3.0)

        self.addCleanup(_cleanup)
        return state, engine, port

    def test_watchdog_gracefully_noops_on_mock_and_non_socket_objects(self):
        class _BadFileno:
            def fileno(self):
                raise OSError("not a socket")

            def recv(self, *_a):
                return b""

        class _ClosedFd:
            def fileno(self):
                return -1

            def recv(self, *_a):
                return b""

        cancel_calls = []
        for fake in (None, object(), io.BytesIO(b"abc"), mock.MagicMock(), _BadFileno(), _ClosedFd()):
            self.assertFalse(client_gone(fake), f"client_gone false-positive on {fake!r}")
            with _RequestWatchdog(fake, lambda: cancel_calls.append(True), poll_interval=0.01) as wd:
                self.assertIsNone(wd._thread, f"watchdog should no-op without spawning a thread for {fake!r}")
                time.sleep(0.03)
                self.assertFalse(wd.triggered.is_set())
        self.assertEqual(cancel_calls, [])

    def test_watchdog_healthy_socket_does_not_trigger_or_consume_unread_bytes(self):
        server_sock, client_sock = socket.socketpair()
        self.addCleanup(server_sock.close)
        self.addCleanup(client_sock.close)
        client_sock.sendall(b"PIPELINED")
        time.sleep(0.02)

        cancel_calls = []
        with _RequestWatchdog(server_sock, lambda: cancel_calls.append(True), poll_interval=0.02) as wd:
            self.assertIsNotNone(wd._thread)
            time.sleep(0.08)
            self.assertFalse(wd.triggered.is_set())
        self.assertEqual(cancel_calls, [])
        # Unread pipelined bytes must remain intact (MSG_PEEK never consumes bytes).
        server_sock.settimeout(1.0)
        self.assertEqual(server_sock.recv(9), b"PIPELINED")

    def test_watchdog_socket_peer_close_triggers_cancel_once(self):
        server_sock, client_sock = socket.socketpair()
        self.addCleanup(server_sock.close)
        fired = threading.Event()
        calls = []

        def on_cancel():
            calls.append(True)
            fired.set()

        with _RequestWatchdog(server_sock, on_cancel, poll_interval=0.02) as wd:
            client_sock.close()
            self.assertTrue(fired.wait(timeout=1.5), "watchdog did not fire cancel_fn on peer close")
            self.assertTrue(wd.triggered.is_set())
            time.sleep(0.05)
        self.assertEqual(len(calls), 1)

    def test_non_stream_http_disconnect_cancels_blocking_generation_across_endpoints(self):
        endpoints = (
            (
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "block"}], "stream": False},
                False,
            ),
            (
                "/v1/messages",
                {
                    "model": "test-model",
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "block"}],
                    "stream": False,
                },
                True,
            ),
            (
                "/v1/responses",
                {"model": "test-model", "input": "block", "stream": False},
                False,
            ),
        )
        for path, payload, use_rst in endpoints:
            with self.subTest(path=path, use_rst=use_rst):
                entered = threading.Event()
                exited = threading.Event()

                def blocking_run(engine, params, emit, prepared, eng):
                    entered.set()
                    try:
                        engine.cancel_event.wait(timeout=10.0)
                        if engine.cancel_event.is_set():
                            return Usage(prompt_tokens=4, completion_tokens=0, finish="stop")
                        emit("content", "too-late")
                        return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")
                    finally:
                        exited.set()

                state, engine, port = self._start_server(blocking_run)
                with mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 0.05):
                    sock = _send_raw_post(port, path, payload)
                    self.assertTrue(entered.wait(timeout=3.0), f"runner did not start for {path}")

                    t0 = time.monotonic()
                    if use_rst:
                        _force_abort_socket(sock)
                    else:
                        sock.close()

                    self.assertTrue(
                        engine.cancel_event.wait(timeout=1.5),
                        f"engine.cancel() was not triggered for non-stream {path}",
                    )
                    self.assertGreaterEqual(engine.cancel_calls, 1)
                    self.assertTrue(exited.wait(timeout=1.5), f"runner did not exit after cancel for {path}")

                    # Wait until gen_lock is released so cleanup/reset has completed.
                    acquired = False
                    deadline = t0 + 1.5
                    while time.monotonic() < deadline:
                        if state.gen_lock.acquire(blocking=False):
                            acquired = True
                            state.gen_lock.release()
                            break
                        time.sleep(0.02)
                    self.assertTrue(acquired, f"gen_lock not released promptly for {path}")
                    self.assertGreaterEqual(engine.reset_calls, 1)
                    self.assertEqual(state.metrics.snapshot()["requests_error_total"], 1)

                    # Follow-up healthy non-streaming request must succeed cleanly on the recovered server.
                    engine.cancel_event.clear()
                    state.runner._run_fn = lambda e, p, emit, prep, eng: (
                        emit("content", "recovered"),
                        Usage(prompt_tokens=4, completion_tokens=1, finish="stop"),
                    )[1]
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                    self.addCleanup(conn.close)
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps({"messages": [{"role": "user", "content": "ok"}], "stream": False}).encode("utf-8"),
                        headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(data["choices"][0]["message"]["content"], "recovered")

    def test_non_stream_default_poll_interval_cancels_within_1_5s(self):
        entered = threading.Event()

        def blocking_run(engine, params, emit, prepared, eng):
            entered.set()
            engine.cancel_event.wait(timeout=10.0)
            return Usage(prompt_tokens=4, completion_tokens=0, finish="stop")

        _, engine, port = self._start_server(blocking_run)
        self.assertEqual(ysrv.SSE_CANCEL_POLL_S, 0.5)
        sock = _send_raw_post(
            port,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "slow"}], "stream": False},
        )
        self.assertTrue(entered.wait(timeout=3.0))
        sock.close()
        self.assertTrue(engine.cancel_event.wait(timeout=1.5))

    def test_non_stream_healthy_keepalive_requests_do_not_false_trigger(self):
        def slow_healthy_run(engine, params, emit, prepared, eng):
            time.sleep(0.08)
            emit("content", "healthy")
            return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")

        _, engine, port = self._start_server(slow_healthy_run)
        with mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 0.02):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
            self.addCleanup(conn.close)
            for idx in range(2):
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(
                        {"messages": [{"role": "user", "content": f"ping {idx}"}], "stream": False}
                    ).encode("utf-8"),
                    headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(body["choices"][0]["message"]["content"], "healthy")
        self.assertEqual(engine.cancel_calls, 0)


class ObservabilityAndPrefixCacheTests(unittest.TestCase):
    def _start_state_server(self, state: ApiState) -> int:
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()

        def _cleanup():
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=3.0)

        self.addCleanup(_cleanup)
        return port

    def _get(self, port: int, path: str) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        self.addCleanup(conn.close)
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
        resp = conn.getresponse()
        return resp.status, resp.read()

    def test_health_loaded_flag_before_and_after_load(self):
        cfg = ServerConfig(host="127.0.0.1", port=0, model_id="qwen4-35b-a3b")
        state = ApiState(cfg)
        state.version = "0.6.7"
        port = self._start_state_server(state)

        # Before load: 503, status="loading", loaded=False
        code, raw = self._get(port, "/health")
        h_loading = json.loads(raw.decode("utf-8"))
        self.assertEqual(code, 503)
        self.assertEqual(h_loading["status"], "loading")
        self.assertIs(h_loading["loaded"], False)
        self.assertNotIn("max_context_tokens", h_loading)

        # After load: 200, status="ok", loaded=True, max_context_tokens present
        state.runner = types.SimpleNamespace(engine=types.SimpleNamespace(max_ctx=65536), vision=None)
        code, raw = self._get(port, "/health")
        h_ready = json.loads(raw.decode("utf-8"))
        self.assertEqual(code, 200)
        self.assertEqual(h_ready["status"], "ok")
        self.assertIs(h_ready["loaded"], True)
        self.assertEqual(h_ready["max_context_tokens"], 65536)

    def test_models_context_length_with_and_without_runner(self):
        cfg = ServerConfig(host="127.0.0.1", port=0, model_id="qwen4-35b-a3b")
        state = ApiState(cfg)
        port = self._start_state_server(state)

        # No runner -> context_length omitted cleanly (ServerConfig-only compatibility)
        self.assertNotIn("context_length", model_json(state))
        code, raw = self._get(port, "/v1/models")
        self.assertEqual(code, 200)
        self.assertNotIn("context_length", json.loads(raw.decode("utf-8"))["data"][0])

        # Runner with runner.engine.max_ctx
        state.runner = types.SimpleNamespace(engine=types.SimpleNamespace(max_ctx=65536), vision=None)
        self.assertEqual(model_json(state)["context_length"], 65536)
        code, raw = self._get(port, "/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw.decode("utf-8"))["data"][0]["context_length"], 65536)
        code, raw = self._get(port, "/v1/models/qwen4-35b-a3b")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw.decode("utf-8"))["context_length"], 65536)

        # Runner with runner.eng.max_ctx (no .engine attribute)
        state.runner = types.SimpleNamespace(eng=types.SimpleNamespace(max_ctx=131072), vision=None)
        self.assertEqual(model_json(state)["context_length"], 131072)
        code, raw = self._get(port, "/health")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw.decode("utf-8"))["max_context_tokens"], 131072)

        # Runner with runner.max_ctx directly
        state.runner = types.SimpleNamespace(max_ctx=16384, vision=None)
        self.assertEqual(model_json(state)["context_length"], 16384)

        # Non-positive or non-int max_ctx values are safely omitted
        for bad_val in (0, -100, True, False, None, "65536"):
            state.runner = types.SimpleNamespace(engine=types.SimpleNamespace(max_ctx=bad_val), vision=None)
            self.assertNotIn("context_length", model_json(state), f"should omit for max_ctx={bad_val!r}")

    def test_prefix_cache_telemetry_matched_tokens_exposed_in_metrics(self):
        pc = PrefixCacheIndex(max_mb=1)
        self.assertEqual(pc.record([1, 2, 3, 4]), 0)
        self.assertEqual(pc.record([1, 2, 3, 4, 5, 6]), 4)
        self.assertEqual(pc.record([1, 2, 99]), 2)
        snap = pc.snapshot()
        self.assertEqual(snap["prefix_cache_hits_total"], 2)
        self.assertEqual(snap["prefix_cache_matched_tokens_total"], 6)

        cfg = ServerConfig(host="127.0.0.1", port=0, model_id="test-model")
        state = ApiState(cfg)
        state.prefix_cache.record([10, 20, 30])
        state.prefix_cache.record([10, 20, 30, 40, 50])
        port = self._start_state_server(state)
        code, raw = self._get(port, "/metrics")
        self.assertEqual(code, 200)
        text = raw.decode("utf-8")
        self.assertIn("yasakani_prefix_cache_hits_total 1", text)
        self.assertIn("yasakani_prefix_cache_matched_tokens_total 3", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
