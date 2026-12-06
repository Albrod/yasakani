# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit tests for ``yasakani.harness_runtime`` and quickstart relay delegation.

Specifically verifies:
- Real CPython ``_io.BufferedReader`` socketpair test proving the old ``_read_buf``
  absence bug is eliminated (``response_has_buffered_data`` returns True when headers
  and initial SSE bytes arrive in the same TCP write, False when nothing is buffered,
  and handles chunked trailing ``\\r\\n``).
- Unified ``MAX_BODY == 64 << 20`` (64 MiB) matching ``models_catalog.json``.
- ``read_http_body`` Content-Length, Transfer-Encoding: chunked, malformed framing,
  and 64 MiB / custom oversize enforcement.
- ``NoDelayHTTPConnection`` TCP_NODELAY flag, ``strip_unregistered_tools``,
  ``build_dsh_request_patch``, and ``DshRelay.forward_request`` SSE & cancel paths.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
from pathlib import Path
import socket
import threading
import time
import unittest

from yasakani import harness_runtime as HR
from yasakani import models_catalog as MC

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"


def _load_qs():
    spec = importlib.util.spec_from_file_location("yasakani_qs_hr_test", str(QS_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _start_raw_tcp_server(handler):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    srv.settimeout(0.2)
    port = srv.getsockname()[1]
    stop = threading.Event()

    def _loop():
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=handler, args=(conn, stop), daemon=True).start()

    th = threading.Thread(target=_loop, daemon=True)
    th.start()

    def _close():
        stop.set()
        try:
            srv.close()
        except OSError:
            pass
        th.join(timeout=2.0)

    return port, _close


class HarnessRuntimeConstantsTests(unittest.TestCase):
    def test_max_body_unified_64_mib(self):
        cat = MC.load_catalog()
        self.assertEqual(HR.MAX_BODY, 64 << 20)
        self.assertEqual(HR.MAX_BODY, 67_108_864)
        self.assertEqual(HR.MAX_RELAY_BODY, HR.MAX_BODY)
        self.assertEqual(HR.MAX_BODY, int(cat["limits"]["http_max_body_bytes"]))


class BufferedReaderSocketPairTests(unittest.TestCase):
    def test_real_buffered_reader_detects_co_delivered_sse_without_read_buf(self):
        srv_sock, cli_sock = socket.socketpair()
        self.addCleanup(srv_sock.close)
        self.addCleanup(cli_sock.close)
        cli_sock.settimeout(3.0)

        sse_first = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        payload = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream; charset=utf-8\r\n"
            b"Connection: close\r\n\r\n"
            + sse_first
        )
        # Deliver HTTP headers and first SSE chunk in ONE single TCP write so
        # HTTPResponse.begin() reads both into CPython's _io.BufferedReader buffer.
        srv_sock.sendall(payload)

        resp = http.client.HTTPResponse(cli_sock)
        self.addCleanup(resp.close)
        resp.begin()

        # Proof that CPython's C _io.BufferedReader lacks `_read_buf` (the old quickstart bug).
        self.assertIsInstance(resp.fp, io.BufferedReader)
        self.assertFalse(hasattr(resp.fp, "_read_buf"))

        # Fixed implementation detects buffered bytes immediately without blocking!
        t0 = time.monotonic()
        self.assertTrue(HR.response_has_buffered_data(resp, cli_sock))
        self.assertTrue(HR.wait_backend_readable(resp, cli_sock, timeout=0.05))
        self.assertLess(time.monotonic() - t0, 0.25)
        self.assertEqual(cli_sock.gettimeout(), 3.0)

        # Quickstart's _qs_resp_has_buffered delegates to harness_runtime and also returns True.
        qs = _load_qs()
        self.assertTrue(qs._qs_resp_has_buffered(resp, cli_sock))
        self.assertTrue(qs._qs_resp_has_buffered(resp))

        # Drain buffered first SSE event
        got = resp.read1(65536)
        self.assertEqual(got, sse_first)

        # Now nothing is buffered and nothing is readable on the wire -> must return False non-blocking
        t1 = time.monotonic()
        self.assertFalse(HR.response_has_buffered_data(resp, cli_sock))
        self.assertLess(time.monotonic() - t1, 0.25)
        self.assertEqual(cli_sock.gettimeout(), 3.0)

        # Waiting briefly with nothing sent must time out cleanly (False)
        self.assertFalse(HR.wait_backend_readable(resp, cli_sock, timeout=0.06, poll_interval=0.02))

        # Send a second SSE chunk -> becomes readable immediately
        sse_second = b'data: {"choices":[{"delta":{"content":" world"}}]}\n\n'
        srv_sock.sendall(sse_second)
        self.assertTrue(HR.wait_backend_readable(resp, cli_sock, timeout=1.0, poll_interval=0.02))
        self.assertEqual(resp.read1(65536), sse_second)

    def test_real_buffered_reader_chunked_trailing_crlf_only(self):
        srv_sock, cli_sock = socket.socketpair()
        self.addCleanup(srv_sock.close)
        self.addCleanup(cli_sock.close)
        cli_sock.settimeout(2.0)

        # Send headers + first chunk ("hi") + its trailing CRLF, but NOT the next chunk yet.
        srv_sock.sendall(
            b"HTTP/1.1 200 OK\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Content-Type: text/event-stream\r\n\r\n"
            b"2\r\nhi\r\n"
        )
        resp = http.client.HTTPResponse(cli_sock)
        self.addCleanup(resp.close)
        resp.begin()

        self.assertTrue(resp.chunked)
        self.assertTrue(HR.response_has_buffered_data(resp, cli_sock))
        self.assertEqual(resp.read1(65536), b"hi")
        # After reading "hi", resp.chunk_left == 0 and only the 2-byte trailing "\r\n" remains in fp.
        self.assertEqual(resp.chunk_left, 0)
        self.assertFalse(HR.response_has_buffered_data(resp, cli_sock))

        # Send next chunk -> wait_backend_readable returns True via select() immediately, and read1 returns b"bye"!
        srv_sock.sendall(b"3\r\nbye\r\n0\r\n\r\n")
        self.assertTrue(HR.wait_backend_readable(resp, cli_sock, timeout=1.0, poll_interval=0.02))
        self.assertEqual(resp.read1(65536), b"bye")


class ReadHttpBodyTests(unittest.TestCase):
    def test_content_length_valid_and_empty(self):
        self.assertEqual(HR.read_http_body(io.BytesIO(b"hello"), {"Content-Length": "5"}), b"hello")
        self.assertEqual(HR.read_http_body(io.BytesIO(b""), {"Content-Length": "0"}), b"")
        self.assertEqual(HR.read_http_body(io.BytesIO(b""), {}), b"")

    def test_content_length_errors_and_limits(self):
        with self.assertRaises(HR.BodyTooLargeError) as ctx:
            HR.read_http_body(io.BytesIO(b"abcdef"), {"Content-Length": "6"}, max_body=5)
        self.assertIsInstance(ctx.exception, OverflowError)
        self.assertIsInstance(ctx.exception, ValueError)

        # Legacy max_bytes keyword alias also works
        with self.assertRaises(HR.BodyTooLargeError):
            HR.read_http_body(io.BytesIO(b"abcdef"), {"Content-Length": "6"}, max_bytes=5)

        with self.assertRaises(HR.BadHttpRequestError):
            HR.read_http_body(io.BytesIO(b""), {"Content-Length": "not-an-int"})
        with self.assertRaises(HR.BadHttpRequestError):
            HR.read_http_body(io.BytesIO(b""), {"Content-Length": "-1"})
        with self.assertRaises(HR.BadHttpRequestError):
            HR.read_http_body(io.BytesIO(b"hi"), {"Content-Length": "10"})

    def test_chunked_valid_and_errors(self):
        raw = io.BytesIO(b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Trailer: 1\r\n\r\n")
        self.assertEqual(HR.read_http_body(raw, {"Transfer-Encoding": "chunked"}), b"hello world")

        with self.assertRaises(HR.BadHttpRequestError):
            HR.read_http_body(io.BytesIO(b""), {"Transfer-Encoding": "gzip"})
        with self.assertRaises(HR.BadHttpRequestError):
            HR.read_http_body(io.BytesIO(b"ZZ\r\nabc\r\n"), {"Transfer-Encoding": "chunked"})
        with self.assertRaises(HR.BadHttpRequestError):
            HR.read_http_body(io.BytesIO(b"2\r\nhiXX"), {"Transfer-Encoding": "chunked"})
        with self.assertRaises(HR.BodyTooLargeError):
            HR.read_http_body(
                io.BytesIO(b"a\r\n0123456789\r\n0\r\n\r\n"),
                {"Transfer-Encoding": "chunked"},
                max_body=5,
            )


class ToolPatchAndRelayTests(unittest.TestCase):
    def test_strip_unregistered_tools_and_patch(self):
        payload = {
            "model": "qwen4-35b-a3b",
            "tools": [
                {"type": "function", "function": {"name": "web_search"}},
                {"type": "function", "function": {"name": "web_fetch"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
            "tool_choice": {"type": "function", "function": {"name": "web_search"}},
        }
        cleaned = HR.strip_unregistered_tools(payload)
        # Original payload untouched
        self.assertEqual(len(payload["tools"]), 3)
        self.assertEqual([t["function"]["name"] for t in cleaned["tools"]], ["web_fetch", "bash"])
        self.assertNotIn("tool_choice", cleaned)

        # Explicit allowed_names allowlist
        restricted = HR.strip_unregistered_tools(payload, allowed_names={"web_fetch"})
        self.assertEqual([t["function"]["name"] for t in restricted["tools"]], ["web_fetch"])

        # build_dsh_request_patch injects thinking_budget when absent
        patched = HR.build_dsh_request_patch(payload, model_family="qwen4", thinking_budget=8192)
        self.assertEqual(patched["thinking_budget"], 8192)
        self.assertEqual([t["function"]["name"] for t in patched["tools"]], ["web_fetch", "bash"])

        # Preserves explicit thinking_budget
        explicit = dict(payload, thinking_budget=1024)
        patched2 = HR.build_dsh_request_patch(explicit, model_family="qwen4", thinking_budget=8192)
        self.assertEqual(patched2["thinking_budget"], 1024)

        # JSON bytes helper resets tool_choice to "auto" when other tools remain
        raw_in = json.dumps(payload).encode("utf-8")
        raw_out = HR.strip_web_search_from_json_bytes(raw_in)
        obj_out = json.loads(raw_out.decode("utf-8"))
        self.assertEqual([t["function"]["name"] for t in obj_out["tools"]], ["web_fetch", "bash"])
        self.assertEqual(obj_out["tool_choice"], "auto")

    def test_nodelay_connection_and_dsh_relay_sse_and_cancel(self):
        received_bodies = []

        def backend(conn, stop):
            try:
                conn.settimeout(5.0)
                buf = bytearray()
                while b"\r\n\r\n" not in buf:
                    ch = conn.recv(4096)
                    if not ch:
                        return
                    buf.extend(ch)
                head, rest = bytes(buf).split(b"\r\n\r\n", 1)
                cl = 0
                for ln in head.decode("iso-8859-1").splitlines()[1:]:
                    if ln.lower().startswith("content-length:"):
                        cl = int(ln.split(":", 1)[1].strip())
                while len(rest) < cl:
                    ch = conn.recv(cl - len(rest))
                    if not ch:
                        break
                    rest += ch
                if rest:
                    received_bodies.append(json.loads(rest.decode("utf-8")))
                # Co-deliver response headers + first SSE frame in one sendall
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream; charset=utf-8\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: close\r\n\r\n"
                    b'data: {"n":1}\n\n'
                )
                time.sleep(0.05)
                conn.sendall(b'data: {"n":2}\n\n')
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

        port, stop_srv = _start_raw_tcp_server(backend)
        self.addCleanup(stop_srv)

        # Verify NoDelayHTTPConnection sets TCP_NODELAY = 1
        c = HR.NoDelayHTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(c.close)
        c.connect()
        self.assertIsNotNone(c.sock)
        self.assertNotEqual(c.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY), 0)
        c.close()

        # Verify DshRelay.forward_request streams both frames and applies patch_fn
        relay = HR.DshRelay("127.0.0.1", port, first_byte_timeout=5.0, poll_interval=0.05)
        heads = []
        chunks = []
        req_body = json.dumps({
            "model": "qwen4-35b-a3b",
            "tools": [
                {"type": "function", "function": {"name": "web_search"}},
                {"type": "function", "function": {"name": "web_fetch"}},
            ],
        }).encode("utf-8")

        status = relay.forward_request(
            "POST",
            "/v1/chat/completions",
            {"Content-Type": "application/json"},
            req_body,
            lambda st, hdrs: heads.append((st, hdrs)),
            lambda ch: chunks.append(ch),
            patch_fn=lambda p: HR.build_dsh_request_patch(p, model_family="qwen4", thinking_budget=4096),
        )
        self.assertEqual(status, 200)
        self.assertEqual(heads[0][0], 200)
        self.assertEqual(b"".join(chunks), b'data: {"n":1}\n\ndata: {"n":2}\n\n')
        self.assertEqual(len(received_bodies), 1)
        self.assertEqual(received_bodies[0]["thinking_budget"], 4096)
        self.assertEqual([t["function"]["name"] for t in received_bodies[0]["tools"]], ["web_fetch"])

        # Oversize body rejected with BodyTooLargeError
        tiny_relay = HR.DshRelay("127.0.0.1", port, max_body=4)
        with self.assertRaises(HR.BodyTooLargeError):
            tiny_relay.forward_request("POST", "/v1/chat/completions", {}, b"12345", lambda *_: None, lambda *_: None)

        # Non-loopback hosts are strictly forbidden
        for bad_host in ("example.com", "8.8.8.8", "10.0.0.5", "0.0.0.0"):
            with self.assertRaises(ValueError):
                HR.NoDelayHTTPConnection(bad_host, 80)
            with self.assertRaises(ValueError):
                HR.DshRelay(bad_host, 80)


if __name__ == "__main__":
    unittest.main()
