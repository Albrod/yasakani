# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Shared pure-stdlib HTTP relay and DeepSeek Harness runtime utilities.

Used directly by ``harness/harness_files/harness.py`` and ``quickstart/quickstart.py``
(with identical source embedded as a standalone fallback by ``tools/build_quickstart.py``
for pre-venv execution).

Key guarantees:
- Unified ``MAX_BODY = 64 << 20`` (64 MiB), matching ``models_catalog.json`` and ``server.py``.
- Safe non-blocking ``response_has_buffered_data()`` via ``_io.BufferedReader.peek(3)``
  (avoids CPython ``_read_buf`` absence bug where initial SSE chunks co-delivered with
  HTTP headers would otherwise deadlock in ``select()``).
- Strict HTTP/1.1 body reader supporting ``Content-Length`` and ``Transfer-Encoding: chunked``.
- ``NoDelayHTTPConnection`` (``TCP_NODELAY = 1``) for low-latency SSE token streaming.
"""

from __future__ import annotations

import http.client
import json
import select
import socket
import threading
import time
from typing import (
    AbstractSet,
    Any,
    BinaryIO,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
)

MAX_BODY: int = 64 << 20  # 67,108,864 bytes (64 MiB; matches models_catalog.json & server.py)
MAX_RELAY_BODY: int = MAX_BODY
RELAY_POLL_INTERVAL: float = 0.5
RELAY_BACKEND_TIMEOUT: float = 1800.0
DEFAULT_BLOCKED_TOOLS: AbstractSet[str] = frozenset({"web_search"})
LOOPBACK_HOSTS: AbstractSet[str] = frozenset({"127.0.0.1", "localhost", "::1"})

FORWARDED_RESPONSE_HEADERS: Tuple[str, ...] = (
    "Retry-After",
    "Cache-Control",
    "X-Content-Type-Options",
    "Referrer-Policy",
    "X-Frame-Options",
)


class BodyTooLargeError(OverflowError, ValueError):
    """Raised when an HTTP request body exceeds ``MAX_BODY``."""


class BadHttpRequestError(ValueError):
    """Raised when an HTTP request has malformed framing or unsupported Transfer-Encoding."""


def assert_loopback_host(host: str) -> str:
    """Validate that ``host`` targets local loopback only (``127.0.0.1``, ``localhost``, ``::1``)."""
    raw = str(host or "").strip()
    norm = raw.lower()
    if norm.startswith("[") and norm.endswith("]"):
        norm = norm[1:-1]
    if norm not in LOOPBACK_HOSTS:
        raise ValueError(f"non-loopback relay host is forbidden: {host!r}")
    return raw


class NoDelayHTTPConnection(http.client.HTTPConnection):
    """Loopback-only ``HTTPConnection`` that disables Nagle's algorithm (``TCP_NODELAY = 1``)."""

    def __init__(self, host: str, port: Optional[int] = None, *args: Any, **kwargs: Any) -> None:
        assert_loopback_host(host)
        super().__init__(host, port, *args, **kwargs)

    def connect(self) -> None:
        assert_loopback_host(self.host)
        super().connect()
        try:
            if self.sock is not None:
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass


def _read_exact(rfile: BinaryIO, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = rfile.read(n - len(buf))
        if not chunk:
            raise BadHttpRequestError("truncated request body")
        buf.extend(chunk)
    return bytes(buf)


def read_http_body(
    rfile: BinaryIO,
    headers: Mapping[str, str],
    *,
    max_body: int = MAX_BODY,
    max_bytes: Optional[int] = None,
) -> bytes:
    """Read an HTTP/1.1 request body supporting ``Transfer-Encoding: chunked`` and ``Content-Length``.

    Raises ``BadHttpRequestError`` (subclass of ``ValueError``) on invalid framing/TE and
    ``BodyTooLargeError`` (subclass of ``OverflowError`` and ``ValueError``) when exceeding limit.
    """
    limit = int(max_bytes) if max_bytes is not None else int(max_body)
    te = (headers.get("Transfer-Encoding") or "").strip().lower()
    if te and te != "identity" and "chunked" not in te:
        raise BadHttpRequestError("unsupported Transfer-Encoding")
    if "chunked" in te:
        buf = bytearray()
        while True:
            line = rfile.readline(65536)
            if not line or not line.endswith(b"\n"):
                raise BadHttpRequestError("malformed chunk header")
            size_part = line.split(b";", 1)[0].strip()
            if not size_part:
                raise BadHttpRequestError("empty chunk size")
            try:
                size = int(size_part, 16)
            except ValueError as ex:
                raise BadHttpRequestError("invalid chunk size") from ex
            if size < 0:
                raise BadHttpRequestError("negative chunk size")
            if size == 0:
                while True:
                    tr = rfile.readline(65536)
                    if tr in (b"", b"\r\n", b"\n"):
                        break
                return bytes(buf)
            if len(buf) + size > limit:
                raise BodyTooLargeError("request body exceeds limit")
            buf.extend(_read_exact(rfile, size))
            crlf = rfile.readline(4)
            if crlf not in (b"\r\n", b"\n"):
                raise BadHttpRequestError("missing chunk CRLF")

    cl_raw = headers.get("Content-Length")
    if cl_raw is None or not str(cl_raw).strip():
        return b""
    try:
        n = int(str(cl_raw).strip())
    except ValueError as ex:
        raise BadHttpRequestError("invalid Content-Length") from ex
    if n < 0:
        raise BadHttpRequestError("negative Content-Length")
    if n > limit:
        raise BodyTooLargeError("request body exceeds limit")
    return _read_exact(rfile, n) if n > 0 else b""


def client_disconnected(sock: Optional[socket.socket], *, select_mod: Any = None) -> bool:
    """Non-blocking check whether a client TCP socket has already received FIN/RST."""
    if sock is None:
        return True
    sel = select_mod if select_mod is not None else select
    try:
        if sock.fileno() < 0:
            return True
        if hasattr(sel, "poll"):
            p = sel.poll()
            p.register(sock, sel.POLLIN | sel.POLLPRI)
            ev = p.poll(0)
            if not ev:
                return False
            mask = ev[0][1]
            if mask & (sel.POLLERR | sel.POLLNVAL):
                return True
            if (mask & sel.POLLHUP) and not (mask & (sel.POLLIN | sel.POLLPRI)):
                return True
            peek = sock.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0))
            if not peek:
                return True
            return bool(mask & sel.POLLHUP)
        r, _, err = sel.select([sock], [], [sock], 0)
        if err:
            return True
        if r:
            peek = sock.recv(1, socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0))
            if not peek:
                return True
    except (BlockingIOError, InterruptedError):
        return False
    except (OSError, ValueError):
        return True
    return False


def response_socket(
    conn: Optional[http.client.HTTPConnection],
    resp: Optional[http.client.HTTPResponse],
) -> Optional[socket.socket]:
    """Return the underlying socket for an ``HTTPResponse`` (even if ``Connection: close`` detached ``conn.sock``)."""
    fp = getattr(resp, "fp", None) if resp is not None else None
    raw = getattr(fp, "raw", None) if fp is not None else None
    sock = getattr(raw, "_sock", None) if raw is not None else None
    if sock is not None:
        return sock
    return getattr(conn, "sock", None) if conn is not None else None


def response_has_buffered_data(
    resp: http.client.HTTPResponse,
    back_sock: Optional[socket.socket] = None,
) -> bool:
    """True when ``resp.fp`` already has unread body bytes buffered without blocking on ``back_sock``.

    Uses non-blocking ``_io.BufferedReader.peek(3)`` while temporarily setting ``back_sock``
    non-blocking in a ``try/finally`` block (restoring the previous timeout unconditionally).
    """
    fp = getattr(resp, "fp", None)
    if back_sock is None:
        back_sock = response_socket(None, resp)
    if fp is None or back_sock is None:
        return True
    try:
        old_timeout = back_sock.gettimeout()
    except OSError:
        return True
    try:
        back_sock.setblocking(False)
        try:
            peeked = fp.peek(3)
        except BlockingIOError:
            return False
        if not peeked:
            return False
        if getattr(resp, "chunked", False) and getattr(resp, "chunk_left", None) == 0:
            return len(peeked) > 2
        return True
    except (OSError, ValueError):
        return True
    finally:
        try:
            back_sock.settimeout(old_timeout)
        except OSError:
            pass


def wait_backend_readable_status(
    back_sock: Optional[socket.socket],
    client_sock: Optional[socket.socket],
    deadline: float,
    *,
    stop_check: Optional[Callable[[], bool]] = None,
    poll_interval: float = RELAY_POLL_INTERVAL,
    select_mod: Any = None,
) -> str:
    """Wait until ``back_sock`` is readable while watching ``client_sock`` for disconnect.

    Returns one of ``"ready"``, ``"client_gone"``, ``"stopping"``, or ``"timeout"``.
    Uses ``select.poll`` on POSIX (no 1024-fd cap) and ``select.select`` on Windows,
    never triggering ``SocketIO`` timeout poisoning on the backend stream.
    """
    sel = select_mod if select_mod is not None else select
    watch_client = client_sock is not None
    while True:
        if stop_check is not None and stop_check():
            return "stopping"
        if watch_client and client_disconnected(client_sock, select_mod=sel):
            return "client_gone"
        rem = deadline - time.monotonic()
        if rem <= 0:
            return "timeout"
        wait = min(poll_interval, rem)
        if back_sock is None:
            return "ready"
        try:
            if back_sock.fileno() < 0:
                return "ready"
            if hasattr(sel, "poll"):
                p = sel.poll()
                b_fd = back_sock.fileno()
                p.register(b_fd, sel.POLLIN | sel.POLLPRI)
                c_fd = None
                if watch_client and client_sock is not None:
                    try:
                        c_fd = client_sock.fileno()
                        if c_fd >= 0:
                            p.register(c_fd, sel.POLLIN | sel.POLLPRI)
                        else:
                            return "client_gone"
                    except OSError:
                        return "client_gone"
                events = p.poll(int(max(1, wait * 1000)))
                if not events:
                    continue
                b_ready = False
                c_ready = False
                for fd, _mask in events:
                    if fd == b_fd:
                        b_ready = True
                    elif c_fd is not None and fd == c_fd:
                        c_ready = True
                if c_ready:
                    if client_disconnected(client_sock, select_mod=sel):
                        return "client_gone"
                    watch_client = False
                if b_ready:
                    return "ready"
                continue

            rlist = [back_sock]
            xlist = [back_sock]
            if watch_client and client_sock is not None:
                rlist.append(client_sock)
                xlist.append(client_sock)
            rd, _, xr = sel.select(rlist, [], xlist, wait)
            if watch_client and client_sock is not None and (client_sock in rd or client_sock in xr):
                if client_disconnected(client_sock, select_mod=sel):
                    return "client_gone"
                watch_client = False
            if back_sock in rd or back_sock in xr:
                return "ready"
        except InterruptedError:
            continue
        except (OSError, ValueError):
            if watch_client and client_disconnected(client_sock, select_mod=sel):
                return "client_gone"
            return "ready"


def wait_backend_readable(
    resp: Optional[http.client.HTTPResponse],
    back_sock: Optional[socket.socket],
    timeout: float,
    *,
    client_sock: Optional[socket.socket] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    poll_interval: float = RELAY_POLL_INTERVAL,
    select_mod: Any = None,
) -> bool:
    """Return ``True`` immediately if ``resp`` has buffered bytes, else wait until ``back_sock`` is readable."""
    if resp is not None and response_has_buffered_data(resp, back_sock):
        return True
    deadline = time.monotonic() + max(0.0, float(timeout))
    status = wait_backend_readable_status(
        back_sock,
        client_sock,
        deadline,
        stop_check=stop_check,
        poll_interval=poll_interval,
        select_mod=select_mod,
    )
    return status == "ready"


def _extract_tool_name(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    fn = item.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    if isinstance(item.get("name"), str):
        return item["name"]
    return ""


def strip_unregistered_tools_inplace(
    payload: Dict[str, Any],
    allowed_names: Optional[AbstractSet[str]] = None,
    *,
    blocked_names: AbstractSet[str] = DEFAULT_BLOCKED_TOOLS,
    fallback_tool_choice: Optional[str] = None,
) -> bool:
    """Mutate ``payload`` in place to strip blocked/unregistered tools; return ``True`` if modified."""
    if not isinstance(payload, dict):
        return False
    tools = payload.get("tools")
    if not isinstance(tools, list):
        return False

    blocked_norm = {str(n).strip().lower() for n in blocked_names}
    allowed_norm = (
        {str(n).strip().lower() for n in allowed_names}
        if allowed_names is not None
        else None
    )

    def _keep(item: Any) -> bool:
        name = _extract_tool_name(item).strip().lower()
        if name and name in blocked_norm:
            return False
        if allowed_norm is not None:
            return bool(name) and name in allowed_norm
        return True

    filtered = [item for item in tools if _keep(item)]
    if len(filtered) == len(tools):
        return False

    if filtered:
        payload["tools"] = filtered
        tc = payload.get("tool_choice")
        if isinstance(tc, dict):
            fn = tc.get("function")
            tname = (fn.get("name") if isinstance(fn, dict) else tc.get("name")) or ""
            tnorm = str(tname).strip().lower() if isinstance(tname, str) else ""
            removed = (tnorm in blocked_norm) or (allowed_norm is not None and tnorm not in allowed_norm)
            if removed:
                if fallback_tool_choice is not None:
                    payload["tool_choice"] = fallback_tool_choice
                else:
                    payload.pop("tool_choice", None)
    else:
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
    return True


def strip_unregistered_tools(
    payload: Dict[str, Any],
    allowed_names: Optional[AbstractSet[str]] = None,
    *,
    blocked_names: AbstractSet[str] = DEFAULT_BLOCKED_TOOLS,
    fallback_tool_choice: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a copy of ``payload`` with blocked/unregistered tools stripped."""
    if not isinstance(payload, dict):
        return payload
    out = dict(payload)
    strip_unregistered_tools_inplace(
        out,
        allowed_names=allowed_names,
        blocked_names=blocked_names,
        fallback_tool_choice=fallback_tool_choice,
    )
    return out


def strip_web_search_from_json_bytes(
    body_bytes: bytes,
    *,
    allowed_names: Optional[AbstractSet[str]] = None,
    blocked_names: AbstractSet[str] = DEFAULT_BLOCKED_TOOLS,
    fallback_tool_choice: Optional[str] = "auto",
) -> bytes:
    """Strip DeepSeek cloud ``web_search`` from UTF-8 JSON request bytes while keeping local tools intact."""
    if not body_bytes:
        return body_bytes
    try:
        obj = json.loads(body_bytes.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return body_bytes
    if not isinstance(obj, dict):
        return body_bytes
    if not strip_unregistered_tools_inplace(
        obj,
        allowed_names=allowed_names,
        blocked_names=blocked_names,
        fallback_tool_choice=fallback_tool_choice,
    ):
        return body_bytes
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def build_dsh_request_patch(
    payload: Dict[str, Any],
    *,
    model_family: str = "qwen35",
    thinking_budget: Optional[int] = None,
    allowed_tools: Optional[AbstractSet[str]] = None,
    blocked_tools: AbstractSet[str] = DEFAULT_BLOCKED_TOOLS,
    fallback_tool_choice: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalize an OpenAI chat request payload for local YASAKANI serving."""
    _ = model_family  # reserved for family-specific request hooks
    out = strip_unregistered_tools(
        payload,
        allowed_names=allowed_tools,
        blocked_names=blocked_tools,
        fallback_tool_choice=fallback_tool_choice,
    )
    if isinstance(out, dict) and thinking_budget is not None:
        tb = int(thinking_budget)
        if tb > 0 and "thinking_budget" not in out:
            out["thinking_budget"] = tb
    return out


class DshRelay:
    """Reusable HTTP/SSE relay client targeting a local ``yasakani serve`` backend."""

    def __init__(
        self,
        backend_host: str,
        backend_port: int,
        *,
        max_body: int = MAX_BODY,
        connect_timeout: float = 10.0,
        first_byte_timeout: float = 600.0,
        poll_interval: float = RELAY_POLL_INTERVAL,
    ) -> None:
        self.backend_host = assert_loopback_host(str(backend_host))
        self.backend_port = int(backend_port)
        self.max_body = int(max_body)
        self.connect_timeout = float(connect_timeout)
        self.first_byte_timeout = float(first_byte_timeout)
        self.poll_interval = float(poll_interval)

    def forward_request(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes,
        write_head: Callable[[int, List[Tuple[str, str]]], None],
        write_chunk: Callable[[bytes], None],
        *,
        cancel_event: Optional[threading.Event] = None,
        client_sock: Optional[socket.socket] = None,
        patch_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        select_mod: Any = None,
    ) -> int:
        """Forward an HTTP request to the backend and stream the response via callbacks.

        Returns the backend HTTP status code (or ``499`` if cancelled/client disconnected
        before headers were sent).
        """
        raw = bytes(body) if body else b""
        if len(raw) > self.max_body:
            raise BodyTooLargeError("request body exceeds limit")

        if patch_fn is not None and raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict):
                    patched = patch_fn(parsed)
                    if isinstance(patched, dict):
                        raw = json.dumps(patched, ensure_ascii=False).encode("utf-8")
            except (ValueError, UnicodeDecodeError):
                pass

        stop_check = cancel_event.is_set if cancel_event is not None else None
        conn = NoDelayHTTPConnection(self.backend_host, self.backend_port, timeout=self.connect_timeout)
        resp: Optional[http.client.HTTPResponse] = None
        deadline = time.monotonic() + self.first_byte_timeout
        try:
            fwd_hdrs: Dict[str, str] = {}
            accept = headers.get("Accept")
            if accept:
                fwd_hdrs["Accept"] = accept
            auth = headers.get("Authorization")
            if auth:
                fwd_hdrs["Authorization"] = auth
            if raw:
                fwd_hdrs["Content-Type"] = headers.get("Content-Type") or "application/json"
                fwd_hdrs["Content-Length"] = str(len(raw))
            conn.request(method, path, body=raw if raw else None, headers=fwd_hdrs)
            if conn.sock is not None:
                try:
                    conn.sock.settimeout(self.first_byte_timeout)
                except OSError:
                    pass

            wait_res = wait_backend_readable_status(
                conn.sock,
                client_sock,
                deadline,
                stop_check=stop_check,
                poll_interval=self.poll_interval,
                select_mod=select_mod,
            )
            if wait_res in ("client_gone", "stopping"):
                return 499
            if wait_res == "timeout":
                raise TimeoutError("backend response headers timed out")

            resp = conn.getresponse()
            if (stop_check is not None and stop_check()) or (
                client_sock is not None and client_disconnected(client_sock, select_mod=select_mod)
            ):
                return 499

            out_headers: List[Tuple[str, str]] = [
                ("Content-Type", resp.getheader("Content-Type") or "application/json"),
            ]
            saw_nosniff = False
            for hname in FORWARDED_RESPONSE_HEADERS:
                hval = resp.getheader(hname)
                if hval is not None:
                    out_headers.append((hname, hval))
                    if hname.lower() == "x-content-type-options":
                        saw_nosniff = True
            if not saw_nosniff:
                out_headers.append(("X-Content-Type-Options", "nosniff"))
            length = resp.getheader("Content-Length")
            if length is not None:
                out_headers.append(("Content-Length", length))
            else:
                out_headers.append(("Connection", "close"))

            write_head(resp.status, out_headers)

            back_sock = response_socket(conn, resp)
            while True:
                if resp.fp is None or (not resp.chunked and resp.length == 0):
                    break
                if stop_check is not None and stop_check():
                    break
                if client_sock is not None and client_disconnected(client_sock, select_mod=select_mod):
                    break
                if back_sock is not None and not response_has_buffered_data(resp, back_sock):
                    wait_res = wait_backend_readable_status(
                        back_sock,
                        client_sock,
                        deadline,
                        stop_check=stop_check,
                        poll_interval=self.poll_interval,
                        select_mod=select_mod,
                    )
                    if wait_res != "ready":
                        break
                chunk = resp.read1(65536)
                if not chunk:
                    break
                write_chunk(chunk)
            return resp.status
        finally:
            if resp is not None:
                try:
                    resp.close()
                except OSError:
                    pass
            try:
                conn.close()
            except OSError:
                pass


__all__ = [
    "MAX_BODY",
    "MAX_RELAY_BODY",
    "RELAY_POLL_INTERVAL",
    "RELAY_BACKEND_TIMEOUT",
    "DEFAULT_BLOCKED_TOOLS",
    "LOOPBACK_HOSTS",
    "FORWARDED_RESPONSE_HEADERS",
    "BodyTooLargeError",
    "BadHttpRequestError",
    "assert_loopback_host",
    "NoDelayHTTPConnection",
    "read_http_body",
    "client_disconnected",
    "response_socket",
    "response_has_buffered_data",
    "wait_backend_readable_status",
    "wait_backend_readable",
    "strip_unregistered_tools_inplace",
    "strip_unregistered_tools",
    "strip_web_search_from_json_bytes",
    "build_dsh_request_patch",
    "DshRelay",
]
