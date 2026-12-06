# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only TCP loopback tests for SSE keepalive and prefill disconnect cancellation in yasakani.server."""
from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import server as ysrv
from yasakani.chat import Usage
from yasakani.server import ApiState, ServerConfig, bind


class _FakeEngine:
    def __init__(self, max_ctx: int = 16384):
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


class _FakeRunner:
    supports_cancel_cb = True

    def __init__(self, engine: _FakeEngine, run_fn):
        self.engine = engine
        self.vision = None
        self.sampling_defaults = {}
        self._run_fn = run_fn

    def prepare_checked(self, params):
        return ([1, 2, 3, 4], False)

    def run(self, params, emit, prepared=None, eng=None, cancel_cb=None):
        return self._run_fn(self.engine, params, emit, prepared, eng, cancel_cb)


def _send_raw_post(port: int, payload: dict) -> socket.socket:
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    ).encode("ascii") + body
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock.sendall(req)
    return sock


def _read_all(sock: socket.socket, timeout: float = 5.0) -> bytes:
    sock.settimeout(timeout)
    buf = bytearray()
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _read_headers_and_first_chunk(sock: socket.socket, timeout: float = 5.0) -> bytes:
    sock.settimeout(timeout)
    buf = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        part = sock.recv(4096)
        if not part:
            break
        buf.extend(part)
        if b"\r\n\r\n" in buf:
            _, rest = bytes(buf).split(b"\r\n\r\n", 1)
            if b"\n\n" in rest:
                return bytes(buf)
    return bytes(buf)


def _force_abort_socket(sock: socket.socket) -> None:
    """Close socket immediately with TCP RST (SO_LINGER=1,0) to simulate abrupt client disconnect."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


class TestServerKeepaliveAndCancel(unittest.TestCase):
    def _start_server(self, run_fn):
        engine = _FakeEngine()
        cfg = ServerConfig(host="127.0.0.1", port=0, model_id="test-model")
        state = ApiState(cfg)
        state.runner = _FakeRunner(engine, run_fn)
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()

        def _cleanup():
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=3.0)

        self.addCleanup(_cleanup)
        return state, engine, port

    def test_long_prefill_emits_multiple_keepalives_without_corruption(self):
        def run_long_prefill(engine, params, emit, prepared, eng, cancel_cb):
            # Simulate a long silent prefill (~0.32 s)
            time.sleep(0.32)
            # Emit interleaved chunks with another silent gap to exercise lock serialization
            for i in range(12):
                emit("content", f"tok{i} ")
                if i == 5:
                    time.sleep(0.14)
                else:
                    time.sleep(0.005)
            return Usage(prompt_tokens=4, completion_tokens=12, finish="stop")

        state, engine, port = self._start_server(run_long_prefill)
        with mock.patch.object(ysrv, "SSE_KEEPALIVE_INTERVAL_S", 0.06), \
             mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 0.05):
            sock = _send_raw_post(port, {
                "messages": [{"role": "user", "content": "continue"}],
                "stream": True,
            })
            self.addCleanup(sock.close)
            raw = _read_all(sock, timeout=5.0)

        header_bytes, body_bytes = raw.split(b"\r\n\r\n", 1)
        self.assertIn(b"HTTP/1.1 200", header_bytes)
        self.assertIn(b"text/event-stream", header_bytes.lower())
        self.assertTrue(body_bytes.endswith(b"data: [DONE]\n\n"), f"unexpected tail: {body_bytes[-80:]!r}")

        frames = [f for f in body_bytes.decode("utf-8").split("\n\n") if f]
        keepalives = [f for f in frames if f == ": keepalive"]
        data_frames = [f for f in frames if f.startswith("data: ")]
        other_frames = [f for f in frames if f != ": keepalive" and not f.startswith("data: ")]

        self.assertEqual(other_frames, [], f"unexpected/corrupted SSE frames: {other_frames!r}")
        self.assertGreaterEqual(len(keepalives), 3, f"expected multiple keepalives, got {len(keepalives)}")
        self.assertEqual(frames[-1], "data: [DONE]")
        self.assertEqual(data_frames[-1], "data: [DONE]")

        # Every JSON data frame must parse cleanly with no interleaved keepalive text
        pieces = []
        for df in data_frames[:-1]:
            obj = json.loads(df[len("data: "):])
            self.assertEqual(obj["object"], "chat.completion.chunk")
            delta = obj["choices"][0]["delta"]
            if "content" in delta:
                pieces.append(delta["content"])
        self.assertEqual("".join(pieces), "".join(f"tok{i} " for i in range(12)))
        self.assertEqual(engine.cancel_calls, 0)

    def test_client_disconnect_during_prefill_cancels_engine_and_releases_gen_lock(self):
        prefill_entered = threading.Event()
        run_exited = threading.Event()

        def run_blocking_prefill(engine, params, emit, prepared, eng, cancel_cb):
            prefill_entered.set()
            try:
                # Simulate a long C++ prefill that only returns early when engine.cancel() is invoked
                engine.cancel_event.wait(timeout=10.0)
                if engine.cancel_event.is_set():
                    return Usage(prompt_tokens=4, completion_tokens=0, finish="stop")
                emit("content", "too-late")
                return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")
            finally:
                run_exited.set()

        state, engine, port = self._start_server(run_blocking_prefill)
        # Keep defaults (15s keepalive, 0.5s cancel poll) to verify default latency is well under 1.5s
        self.assertEqual(ysrv.SSE_KEEPALIVE_INTERVAL_S, 15.0)
        self.assertEqual(ysrv.SSE_CANCEL_POLL_S, 0.5)

        sock = _send_raw_post(port, {
            "messages": [{"role": "user", "content": "continue"}],
            "stream": True,
        })
        head = _read_headers_and_first_chunk(sock, timeout=3.0)
        self.assertIn(b"HTTP/1.1 200", head)
        self.assertIn(b'"role": "assistant"', head)
        self.assertTrue(prefill_entered.wait(timeout=3.0))

        t0 = time.monotonic()
        _force_abort_socket(sock)

        cancelled = engine.cancel_event.wait(timeout=1.5)
        elapsed_cancel = time.monotonic() - t0
        self.assertTrue(cancelled, f"engine.cancel() was not called within 1.5s (elapsed={elapsed_cancel:.3f}s)")
        self.assertGreaterEqual(engine.cancel_calls, 1)
        self.assertTrue(run_exited.wait(timeout=1.5))

        # Verify state.gen_lock is released within 1.5s of disconnect
        acquired = False
        deadline = t0 + 1.5
        while time.monotonic() < deadline:
            if state.gen_lock.acquire(blocking=False):
                acquired = True
                state.gen_lock.release()
                break
            time.sleep(0.02)
        self.assertTrue(acquired, "state.gen_lock was not released within 1.5s after client disconnect")
        self.assertGreaterEqual(engine.reset_calls, 1)

        # Follow-up healthy request must still succeed cleanly
        engine.cancel_event.clear()
        state.runner._run_fn = lambda e, p, emit, prep, eng, cb: (
            emit("content", "recovered"),
            Usage(prompt_tokens=4, completion_tokens=1, finish="stop"),
        )[1]
        sock2 = _send_raw_post(port, {
            "messages": [{"role": "user", "content": "ping"}],
            "stream": True,
        })
        self.addCleanup(sock2.close)
        raw2 = _read_all(sock2, timeout=3.0)
        self.assertIn(b"HTTP/1.1 200", raw2)
        self.assertIn(b"recovered", raw2)
        self.assertTrue(raw2.endswith(b"data: [DONE]\n\n"))

    def test_client_disconnect_via_keepalive_write_error_cancels_engine(self):
        prefill_entered = threading.Event()

        def run_blocking_prefill(engine, params, emit, prepared, eng, cancel_cb):
            prefill_entered.set()
            engine.cancel_event.wait(timeout=10.0)
            return Usage(prompt_tokens=4, completion_tokens=0, finish="stop")

        state, engine, port = self._start_server(run_blocking_prefill)
        # Disable poll (60s) so cancellation must come from keepalive write error
        with mock.patch.object(ysrv, "SSE_KEEPALIVE_INTERVAL_S", 0.05), \
             mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 60.0):
            sock = _send_raw_post(port, {
                "messages": [{"role": "user", "content": "continue"}],
                "stream": True,
            })
            head = _read_headers_and_first_chunk(sock, timeout=3.0)
            self.assertIn(b"HTTP/1.1 200", head)
            self.assertTrue(prefill_entered.wait(timeout=3.0))

            t0 = time.monotonic()
            _force_abort_socket(sock)

            self.assertTrue(engine.cancel_event.wait(timeout=1.5))
            self.assertGreaterEqual(engine.cancel_calls, 1)
            deadline = t0 + 1.5
            acquired = False
            while time.monotonic() < deadline:
                if state.gen_lock.acquire(blocking=False):
                    acquired = True
                    state.gen_lock.release()
                    break
                time.sleep(0.02)
            self.assertTrue(acquired, "state.gen_lock not released promptly after keepalive write failure")

    def test_short_stream_never_leaks_keepalive_after_done(self):
        def run_fast(engine, params, emit, prepared, eng, cancel_cb):
            emit("content", "ok")
            return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")

        _, _, port = self._start_server(run_fast)
        with mock.patch.object(ysrv, "SSE_KEEPALIVE_INTERVAL_S", 0.02), \
             mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 0.02):
            for _ in range(6):
                sock = _send_raw_post(port, {
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                })
                raw = _read_all(sock, timeout=3.0)
                sock.close()
                _, body = raw.split(b"\r\n\r\n", 1)
                self.assertTrue(body.endswith(b"data: [DONE]\n\n"), f"trailing data after [DONE]: {body!r}")
                # Ensure no ': keepalive' appears anywhere after 'data: [DONE]'
                done_idx = body.index(b"data: [DONE]\n\n")
                self.assertEqual(body[done_idx + len(b"data: [DONE]\n\n"):], b"")

    def test_client_graceful_close_during_prefill_cancels_engine(self):
        prefill_entered = threading.Event()

        def run_blocking_prefill(engine, params, emit, prepared, eng, cancel_cb):
            prefill_entered.set()
            engine.cancel_event.wait(timeout=10.0)
            return Usage(prompt_tokens=4, completion_tokens=0, finish="stop")

        state, engine, port = self._start_server(run_blocking_prefill)
        sock = _send_raw_post(port, {
            "messages": [{"role": "user", "content": "continue"}],
            "stream": True,
        })
        head = _read_headers_and_first_chunk(sock, timeout=3.0)
        self.assertIn(b"HTTP/1.1 200", head)
        self.assertTrue(prefill_entered.wait(timeout=3.0))

        t0 = time.monotonic()
        sock.close()  # graceful FIN close (client timeout)

        self.assertTrue(engine.cancel_event.wait(timeout=1.5))
        deadline = t0 + 1.5
        acquired = False
        while time.monotonic() < deadline:
            if state.gen_lock.acquire(blocking=False):
                acquired = True
                state.gen_lock.release()
                break
            time.sleep(0.02)
        self.assertTrue(acquired, "state.gen_lock not released promptly after graceful client close")

    def test_scheduled_path_waits_for_start_and_cancels_scheduled_eng_only(self):
        queued_entered = threading.Event()
        sched_cancel_event = threading.Event()
        sched_cancel_calls = []

        class _FakeScheduledEngine:
            def __init__(self, sched, client_gone=None, **_kw):
                self.client_gone = client_gone
                self.closed = False

            def cancel(self):
                sched_cancel_calls.append(True)
                sched_cancel_event.set()

            def close(self, next_turn=False):
                self.closed = True

        def run_scheduled(engine, params, emit, prepared, eng, cancel_cb):
            # Stay unstarted (simulating queue wait) longer than keepalive interval;
            # must NOT write ': keepalive' before HTTP headers.
            time.sleep(0.18)
            if params.messages[-1]["content"] == "disconnect":
                queued_entered.set()
                sched_cancel_event.wait(timeout=5.0)
                return Usage(prompt_tokens=4, completion_tokens=0, finish="stop")
            emit("content", "first ")
            # Now headers are sent; silent gap should emit keepalive cleanly
            time.sleep(0.18)
            emit("content", "second")
            return Usage(prompt_tokens=4, completion_tokens=2, finish="stop")

        state, engine, port = self._start_server(run_scheduled)
        state.sched = object()

        from yasakani import sched as ysched

        with mock.patch.object(ysched, "ScheduledEngine", _FakeScheduledEngine), \
             mock.patch.object(ysrv, "SSE_KEEPALIVE_INTERVAL_S", 0.05), \
             mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 0.05):
            # 1. Healthy scheduled stream: headers intact (no keepalive before HTTP/1.1 200), keepalive after first emit
            sock = _send_raw_post(port, {
                "messages": [{"role": "user", "content": "ok"}],
                "stream": True,
            })
            self.addCleanup(sock.close)
            raw = _read_all(sock, timeout=5.0)
            self.assertTrue(raw.startswith(b"HTTP/1.1 200"), f"keepalive leaked before HTTP headers: {raw[:60]!r}")
            _, body = raw.split(b"\r\n\r\n", 1)
            self.assertIn(b": keepalive\n\n", body)
            self.assertTrue(body.endswith(b"data: [DONE]\n\n"))

            # 2. Client disconnects while queued: cancels ScheduledEngine (not shared carrier engine)
            sock2 = _send_raw_post(port, {
                "messages": [{"role": "user", "content": "disconnect"}],
                "stream": True,
            })
            self.assertTrue(queued_entered.wait(timeout=3.0))
            _force_abort_socket(sock2)
            self.assertTrue(sched_cancel_event.wait(timeout=1.5))
            self.assertGreaterEqual(len(sched_cancel_calls), 1)
            self.assertEqual(engine.cancel_calls, 0)


if __name__ == "__main__":
    unittest.main()
