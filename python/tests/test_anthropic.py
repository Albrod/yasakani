# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit and HTTP/SSE integration tests for the Anthropic Messages API dialect (/v1/messages)."""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import socket
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from unittest import mock

import numpy as np
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

from tests import support
from yasakani import anthropic
from yasakani import server as ysrv
from yasakani.chat import ChatRunner, RequestError, Usage
from yasakani.runtime import EOS_IDS, IM_START
from yasakani.sched import QueueFull, Scheduler
from yasakani.server import MAX_BODY, ApiState, ServerConfig, bind

EOS = EOS_IDS[0]
HAVE_TOK = support.tokenizer_dir() is not None

_SPECIAL_TOKENS: Dict[str, int] = {
    "<|endoftext|>": EOS_IDS[1],
    "<|im_start|>": IM_START,
    "<|im_end|>": EOS_IDS[0],
    "<think>": 248068,
    "</think>": 248069,
}
_SPECIAL_REV: Dict[int, str] = {v: k for k, v in _SPECIAL_TOKENS.items()}
_SPECIAL_RE = re.compile("|".join(re.escape(k) for k in _SPECIAL_TOKENS))

_QWEN38_LIKE_TEMPLATE = r"""
{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if messages and messages[0].role == 'system' %}{{- messages[0].content + '\n\n' }}{%- endif %}
{{- '<tools>\n' }}
{%- for tool in tools %}{{- tool | tojson + '\n' }}{%- endfor %}
{{- '</tools><|im_end|>\n' }}
{%- else %}
{%- if messages and messages[0].role == 'system' %}{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}{%- endif %}
{%- endif %}
{%- for m in messages %}
{%- if m.role == 'system' and loop.first %}{% continue %}{% endif %}
{%- if m.role == 'user' or m.role == 'system' %}
{{- '<|im_start|>' + m.role + '\n' -}}
{%- if m.content is string %}{{- m.content }}{%- else %}{{- m.content | tojson }}{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif m.role == 'tool' %}
{{- '<|im_start|>tool\n' -}}
{%- if m.tool_call_id %}{{- '[call:' + m.tool_call_id + '] ' }}{%- endif %}
{%- if m.content is string %}{{- m.content }}{%- else %}{{- m.content | tojson }}{%- endif %}
{{- '<|im_end|>\n' }}
{%- elif m.role == 'assistant' %}
{{- '<|im_start|>assistant\n' -}}
{%- if m.reasoning_content %}{{- '<think>' + m.reasoning_content + '</think>' }}{%- endif %}
{{- m.content or '' -}}
{%- for tc in m.tool_calls or [] %}
{{- '<tool_call><function=' + tc.function.name + '>' + (tc.function.arguments | tojson) + '</function></tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is defined and not enable_thinking -%}
{{- '<think>\n\n</think>\n\n' -}}
{%- else -%}
{%- if reasoning_effort is defined %}{{- '[effort=' + reasoning_effort + ']' }}{%- endif -%}
{{- '<think>\n' -}}
{%- endif %}
{%- endif %}
""".lstrip()


class _ByteTok:
    """Minimal byte-level + special-token tokenizer compatible with ``StreamDecoder`` and ``ChatFormatter``."""

    def encode_ids(self, text: str) -> List[int]:
        ids: List[int] = []
        pos = 0
        for m in _SPECIAL_RE.finditer(text):
            if m.start() > pos:
                ids.extend(1000 + b for b in text[pos:m.start()].encode("utf-8"))
            ids.append(_SPECIAL_TOKENS[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(1000 + b for b in text[pos:].encode("utf-8"))
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out: List[str] = []
        buf = bytearray()

        def flush_buf():
            if buf:
                out.append(bytes(buf).decode("utf-8", errors="replace"))
                buf.clear()

        for tid in ids:
            t = int(tid)
            if t in _SPECIAL_REV:
                if not skip_special_tokens:
                    flush_buf()
                    out.append(_SPECIAL_REV[t])
            elif 1000 <= t <= 1255:
                buf.append(t - 1000)
        flush_buf()
        return "".join(out)


class _StubFormatter:
    """Self-contained Jinja-backed ``ChatFormatter`` substitute requiring no external tokenizer files."""

    def __init__(self):
        self.tok = _ByteTok()
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        self.template = env.from_string(_QWEN38_LIKE_TEMPLATE)
        self.hf_inkling2 = False
        self.is_gemma4 = False
        self.arch = "qwen35"
        self.im_start = IM_START
        self.im_end = EOS_IDS[0]
        self.think_start = _SPECIAL_TOKENS["<think>"]
        self.think_end = _SPECIAL_TOKENS["</think>"]
        self.digit_ids = np.array([1000 + ord(str(i)) for i in range(10)], dtype=np.int32)

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(self.tok.encode_ids(text), dtype=np.int32)

    def decode(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def render(self, messages, *, add_generation_prompt: bool = True, **template_kwargs) -> str:
        return self.template.render(messages=list(messages), add_generation_prompt=add_generation_prompt, **template_kwargs)

    def prompt(self, messages, **template_kwargs) -> Tuple[np.ndarray, bool]:
        text = self.render(messages, add_generation_prompt=True, **template_kwargs)
        return self.encode(text), text.rstrip().endswith("<think>")


def _parse_sse(raw: bytes) -> List[Tuple[str, dict]]:
    text = raw.decode("utf-8")
    events: List[Tuple[str, dict]] = []
    for frame in text.strip().split("\n\n"):
        if not frame.strip():
            continue
        ev_name = None
        ev_data = None
        for line in frame.splitlines():
            if line.startswith("event: "):
                ev_name = line[len("event: "):]
            elif line.startswith("data: "):
                ev_data = line[len("data: "):]
        if ev_name is not None and ev_data is not None:
            events.append((ev_name, json.loads(ev_data)))
    return events


def _read_http_response(sock: socket.socket, buf: bytearray) -> Tuple[int, dict, bytes]:
    """Read one complete HTTP/1.1 response (status, headers, Content-Length body) from ``sock``."""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise AssertionError(f"unexpected EOF reading HTTP headers; buffer={bytes(buf)!r}")
        buf.extend(chunk)
    head_end = buf.index(b"\r\n\r\n")
    head_bytes = bytes(buf[:head_end])
    del buf[: head_end + 4]
    lines = head_bytes.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    cl = int(headers.get("content-length", "0"))
    while len(buf) < cl:
        chunk = sock.recv(4096)
        if not chunk:
            raise AssertionError(f"unexpected EOF reading HTTP body ({len(buf)}/{cl} bytes)")
        buf.extend(chunk)
    body = bytes(buf[:cl])
    del buf[:cl]
    return status, headers, body


class AnthropicStubIntegrationTests(unittest.TestCase):
    """End-to-end tests running ``SingleServer`` + ``ChatRunner`` + C ``Stub`` engine."""

    @classmethod
    def setUpClass(cls):
        cls.stub = support.Stub()
        cls.fmt = _StubFormatter()

    def start(self, *, max_ctx: int = 20000, **cfg_kw):
        self.tmp = tempfile.TemporaryDirectory()
        self.stub.clear_scripts()
        self.stub.delay_us(0)
        self.engine = support.open_engine(Path(self.tmp.name), self.stub, max_ctx=max_ctx)
        cfg = ServerConfig(port=0, **cfg_kw)
        self.state = ApiState(cfg)
        self.state.runner = ChatRunner(self.engine, self.fmt, seed0=1)
        self.httpd = bind(self.state)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        if getattr(self, "httpd", None):
            self.httpd.shutdown()
            self.httpd.server_close()
            self.engine.close()
            self.tmp.cleanup()
            self.httpd = None

    def ids(self, text: str) -> List[int]:
        return self.fmt.encode(text).tolist()

    def post(self, path: str, body: dict, headers: Optional[Dict[str, str]] = None) -> Tuple[int, http.client.HTTPResponse, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.addCleanup(conn.close)
        hdrs = {"Host": f"127.0.0.1:{self.port}", "Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, resp, data

    def test_nonstream_and_stream_text(self):
        self.start()
        self.stub.push(self.ids("Hello from Yasakani!") + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Say hi"}],
        })
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertTrue(msg["id"].startswith("msg_"))
        self.assertEqual(msg["type"], "message")
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["model"], "qwen3.8-27b")
        self.assertEqual(msg["content"], [{"type": "text", "text": "Hello from Yasakani!"}])
        self.assertEqual(msg["stop_reason"], "end_turn")
        self.assertIsNone(msg["stop_sequence"])
        self.assertGreater(msg["usage"]["input_tokens"], 0)
        self.assertGreater(msg["usage"]["output_tokens"], 0)
        self.assertEqual(msg["usage"]["cache_read_input_tokens"], 0)

        self.stub.push(self.ids("Streamed text.") + [EOS])
        status, resp, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 128,
            "stream": True,
            "messages": [{"role": "user", "content": "Stream hi"}],
        })
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", resp.getheader("Content-Type"))
        self.assertNotIn(b"[DONE]", raw)
        events = _parse_sse(raw)
        self.assertEqual(events[0][0], "message_start")
        self.assertEqual(events[1][0], "content_block_start")
        self.assertEqual(events[1][1]["content_block"], {"type": "text", "text": ""})
        deltas = [p["delta"]["text"] for ev, p in events if ev == "content_block_delta" and p["delta"]["type"] == "text_delta"]
        self.assertEqual("".join(deltas), "Streamed text.")
        self.assertEqual(events[-3][0], "content_block_stop")
        self.assertEqual(events[-2][0], "message_delta")
        self.assertEqual(events[-2][1]["delta"], {"stop_reason": "end_turn", "stop_sequence": None})
        self.assertGreater(events[-2][1]["usage"]["output_tokens"], 0)
        self.assertEqual(events[-1], ("message_stop", {"type": "message_stop"}))

    def test_thinking_and_text_nonstream_and_stream(self):
        self.start()
        self.stub.push(self.ids("Step 1. Step 2.") + [self.fmt.think_end] + self.ids("\n\nFinal answer.") + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": "Think carefully"}],
        })
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(msg["content"]), 2)
        self.assertEqual(msg["content"][0]["type"], "thinking")
        self.assertEqual(msg["content"][0]["thinking"], "Step 1. Step 2.")
        self.assertIn("signature", msg["content"][0])
        self.assertEqual(msg["content"][1], {"type": "text", "text": "Final answer."})
        self.assertEqual(msg["stop_reason"], "end_turn")

        # Streaming thinking + text
        self.stub.push(self.ids("Reasoning...") + [self.fmt.think_end] + self.ids("\n\nDone.") + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 256,
            "stream": True,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": "Adaptive think"}],
        })
        self.assertEqual(status, 200)
        events = _parse_sse(raw)
        names = [ev for ev, _ in events]
        self.assertEqual(names[0], "message_start")
        self.assertEqual(names[-2:], ["message_delta", "message_stop"])
        starts = [p for ev, p in events if ev == "content_block_start"]
        self.assertEqual([s["index"] for s in starts], [0, 1])
        self.assertEqual([s["content_block"]["type"] for s in starts], ["thinking", "text"])
        think_txt = "".join(p["delta"]["thinking"] for ev, p in events if ev == "content_block_delta" and p["delta"]["type"] == "thinking_delta")
        body_txt = "".join(p["delta"]["text"] for ev, p in events if ev == "content_block_delta" and p["delta"]["type"] == "text_delta")
        self.assertEqual(think_txt, "Reasoning...")
        self.assertEqual(body_txt, "Done.")
        stops = [p["index"] for ev, p in events if ev == "content_block_stop"]
        self.assertEqual(stops, [0, 1])

    def test_single_and_multi_tool_use_and_seeded_ids(self):
        self.start()
        tools = [
            {
                "name": "get_weather",
                "description": "Get city weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                    "required": ["city"],
                },
                "cache_control": {"type": "ephemeral"},
            }
        ]
        two_calls = (
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n"
            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
        )
        expected_id0 = "toolu_" + hashlib.sha256(b"42:0").hexdigest()[:16]
        expected_id1 = "toolu_" + hashlib.sha256(b"42:1").hexdigest()[:16]

        # Seeded non-streaming multi tool_use
        self.stub.push(self.ids("Let me check.") + [self.fmt.think_end] + self.ids("\n\nI will check.\n\n" + two_calls) + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 512,
            "seed": 42,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "tools": tools,
            "messages": [{"role": "user", "content": "Weather in Osaka and Tokyo?"}],
        })
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertIsNone(msg["stop_sequence"])
        self.assertEqual([b["type"] for b in msg["content"]], ["thinking", "text", "tool_use", "tool_use"])
        self.assertEqual(msg["content"][1]["text"], "I will check.")
        self.assertEqual(msg["content"][2], {
            "type": "tool_use",
            "id": expected_id0,
            "name": "get_weather",
            "input": {"city": "Osaka", "days": 3},
        })
        self.assertEqual(msg["content"][3], {
            "type": "tool_use",
            "id": expected_id1,
            "name": "get_weather",
            "input": {"city": "Tokyo"},
        })

        # Seeded SSE streaming produces identical deterministic toolu_ IDs and valid input_json_delta
        self.stub.push(self.ids(two_calls) + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 512,
            "seed": 42,
            "stream": True,
            "tools": tools,
            "messages": [{"role": "user", "content": "Weather in Osaka and Tokyo?"}],
        })
        self.assertEqual(status, 200)
        events = _parse_sse(raw)
        starts = [p for ev, p in events if ev == "content_block_start"]
        self.assertEqual(len(starts), 2)
        self.assertEqual(starts[0]["content_block"]["id"], expected_id0)
        self.assertEqual(starts[1]["content_block"]["id"], expected_id1)
        deltas = [p for ev, p in events if ev == "content_block_delta"]
        self.assertEqual(deltas[0]["delta"]["type"], "input_json_delta")
        self.assertEqual(json.loads(deltas[0]["delta"]["partial_json"]), {"city": "Osaka", "days": 3})
        self.assertEqual(json.loads(deltas[1]["delta"]["partial_json"]), {"city": "Tokyo"})
        self.assertEqual(events[-2][1]["delta"]["stop_reason"], "tool_use")

        # Unseeded requests generate distinct random toolu_ IDs
        single_call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTaipei\n</parameter>\n</function>\n</tool_call>"
        self.stub.push(self.ids(single_call) + [EOS])
        _, _, r1 = self.post("/v1/messages", {
            "model": "qwen3.8-27b", "max_tokens": 256, "tools": tools,
            "messages": [{"role": "user", "content": "Taipei?"}],
        })
        self.stub.push(self.ids(single_call) + [EOS])
        _, _, r2 = self.post("/v1/messages", {
            "model": "qwen3.8-27b", "max_tokens": 256, "tools": tools,
            "messages": [{"role": "user", "content": "Taipei?"}],
        })
        id_a = json.loads(r1)["content"][0]["id"]
        id_b = json.loads(r2)["content"][0]["id"]
        self.assertTrue(id_a.startswith("toolu_") and id_b.startswith("toolu_"))
        self.assertNotEqual(id_a, id_b)
        self.assertNotEqual(id_a, expected_id0)

    def test_multiturn_tool_result_and_system_blocks_with_cache_control(self):
        self.start()
        self.stub.push(self.ids("Osaka is sunny; Tokyo call failed.") + [EOS])
        req = {
            "model": "qwen3.8-27b",
            "max_tokens": 256,
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1;", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}},
            ],
            "tools": [{"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Compare Osaka and Tokyo.", "cache_control": {"type": "ephemeral"}}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Need both cities.", "signature": "sig1"},
                        {"type": "text", "text": "Checking both."},
                        {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Osaka"}, "cache_control": {"type": "ephemeral"}},
                        {"type": "tool_use", "id": "toolu_2", "name": "get_weather", "input": {"city": "Tokyo"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "24C sunny", "cache_control": {"type": "ephemeral"}},
                        {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True, "content": [{"type": "text", "text": "timeout"}]},
                        {"type": "text", "text": "Summarize now."},
                    ],
                },
            ],
        }
        status, _, raw = self.post("/v1/messages", req)
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["content"], [{"type": "text", "text": "Osaka is sunny; Tokyo call failed."}])

        # Also verify count_tokens renders the exact same prompt and ignores billing header
        c_status, _, c_raw = self.post("/v1/messages/count_tokens", req)
        self.assertEqual(c_status, 200, c_raw)
        c_obj = json.loads(c_raw.decode("utf-8"))
        self.assertEqual(c_obj["input_tokens"], msg["usage"]["input_tokens"])

        # Verify billing header omitted and system + tool_result text included
        params, _ = anthropic.parse_messages_request(req, self.state.cfg)
        rendered = self.fmt.render(params.messages, tools=params.tools, **params.template_kwargs)
        self.assertNotIn("x-anthropic-billing-header", rendered)
        self.assertIn("Be concise.", rendered)
        self.assertIn("Tool execution failed:\ntimeout", rendered)
        self.assertIn("Summarize now.", rendered)

    def test_stop_sequences_and_max_tokens_stop_reasons(self):
        self.start()
        # Non-stream stop_sequence
        self.stub.push(self.ids("Alpha STOP Omega") + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 128,
            "stop_sequences": ["END", "STOP"],
            "messages": [{"role": "user", "content": "Stop test"}],
        })
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["content"], [{"type": "text", "text": "Alpha "}])
        self.assertEqual(msg["stop_reason"], "stop_sequence")
        self.assertEqual(msg["stop_sequence"], "STOP")

        # Streaming stop_sequence
        self.stub.push(self.ids("Part1 END Part2") + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 128,
            "stream": True,
            "stop_sequences": ["END", "STOP"],
            "messages": [{"role": "user", "content": "Stop stream"}],
        })
        self.assertEqual(status, 200)
        events = _parse_sse(raw)
        text = "".join(p["delta"]["text"] for ev, p in events if ev == "content_block_delta" and p["delta"]["type"] == "text_delta")
        self.assertEqual(text, "Part1 ")
        self.assertEqual(events[-2][1]["delta"], {"stop_reason": "stop_sequence", "stop_sequence": "END"})

        # max_tokens cutoff
        self.stub.push(self.ids("One Two Three Four Five") + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 3,
            "messages": [{"role": "user", "content": "Short limit"}],
        })
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["stop_reason"], "max_tokens")
        self.assertIsNone(msg["stop_sequence"])

    def test_count_tokens_exceeding_max_ctx_still_counts(self):
        self.start(max_ctx=256)
        long_text = "word " * 400
        status, _, raw = self.post("/v1/messages/count_tokens", {
            "model": "qwen3.8-27b",
            "system": "System text",
            "messages": [{"role": "user", "content": long_text}],
        })
        self.assertEqual(status, 200, raw)
        n = json.loads(raw.decode("utf-8"))["input_tokens"]
        self.assertGreater(n, 256)

        # Whereas POST /v1/messages cleanly rejects over-context with Anthropic 400 envelope
        status2, _, raw2 = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 32,
            "system": "System text",
            "messages": [{"role": "user", "content": long_text}],
        })
        self.assertEqual(status2, 400, raw2)
        err = json.loads(raw2.decode("utf-8"))
        self.assertEqual(err["type"], "error")
        self.assertEqual(err["error"]["type"], "invalid_request_error")
        self.assertIn("maximum context length", err["error"]["message"])

    def test_system_string_empty_tool_args_prefix_cache_and_metrics(self):
        self.start()
        no_arg_call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
        tools = [{"name": "ping", "input_schema": {"type": "object", "properties": {}}}]

        # count_tokens must NOT mutate prefix cache or request counters
        c_status, _, c_raw = self.post("/v1/messages/count_tokens", {
            "model": "qwen3.8-27b",
            "system": "Plain string system",
            "tools": tools,
            "messages": [{"role": "user", "content": "ping now"}],
        })
        self.assertEqual(c_status, 200, c_raw)
        self.assertEqual(self.state.prefix_cache.snapshot()["prefix_cache_entries"], 0)
        self.assertEqual(self.state.metrics.snapshot()["requests_total"], 0)

        # Turn 1 with empty tool input {} and string system
        self.stub.push(self.ids(no_arg_call) + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 128,
            "system": "Plain string system",
            "tools": tools,
            "messages": [{"role": "user", "content": "ping now"}],
        })
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["content"], [{"type": "tool_use", "id": msg["content"][0]["id"], "name": "ping", "input": {}}])
        self.assertEqual(self.state.prefix_cache.snapshot()["prefix_cache_entries"], 1)
        self.assertEqual(self.state.metrics.snapshot()["requests_total"], 1)

        # Turn 2 extends the prefix -> host-RAM prefix cache records a hit
        self.stub.push(self.ids("pong!") + [EOS])
        status2, _, _ = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 128,
            "system": "Plain string system",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "ping now"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": msg["content"][0]["id"], "name": "ping", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": msg["content"][0]["id"], "content": "ok"}]},
            ],
        })
        self.assertEqual(status2, 200)
        self.assertEqual(self.state.prefix_cache.snapshot()["prefix_cache_hits_total"], 1)
        self.assertEqual(self.state.metrics.snapshot()["requests_total"], 2)

    def test_client_disconnect_cancels_anthropic_stream(self):
        self.start()
        self.stub.push(self.ids("endless text goes on ") * 3, loop_from=0)
        self.stub.delay_us(1000)
        body = json.dumps({
            "model": "qwen3.8-27b",
            "max_tokens": 100000,
            "stream": True,
            "loop_guard": False,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8")
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        s.sendall((
            f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode("ascii") + body)
        got = b""
        while got.count(b"event: content_block_delta") < 2:
            chunk = s.recv(4096)
            self.assertTrue(chunk, f"unexpected EOF waiting for SSE deltas; received={got!r}")
            got += chunk
        s.close()

        t0 = time.time()
        self.stub.clear_scripts()
        self.stub.push(self.ids("back") + [EOS])
        status = None
        while time.time() - t0 < 10:
            status, _, _ = self.post("/v1/messages", {
                "model": "qwen3.8-27b",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "again"}],
            })
            if status == 200:
                break
        self.assertEqual(status, 200)
        self.assertLess(time.time() - t0, 8)

    def test_parallel_scheduler_messages_nonstream_and_stream(self):
        self.start()
        self.stub.model(self.engine, on=True, eos_every=6, vocab=64)
        sched = Scheduler(self.engine, 2, max_queue=16)
        self.state.sched = sched
        self.addCleanup(sched.close)

        st1, _, raw1 = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 16,
            "seed": 7,
            "messages": [{"role": "user", "content": "parallel nonstream"}],
        })
        self.assertEqual(st1, 200, raw1)
        m1 = json.loads(raw1.decode("utf-8"))
        self.assertEqual(m1["type"], "message")

        st2, _, raw2 = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 16,
            "seed": 7,
            "stream": True,
            "messages": [{"role": "user", "content": "parallel stream"}],
        })
        self.assertEqual(st2, 200, raw2)
        evs = _parse_sse(raw2)
        self.assertEqual(evs[0][0], "message_start")
        self.assertEqual(evs[-1][0], "message_stop")
        self.stub.model(self.engine, on=False, eos_every=0, vocab=64)

    def test_disable_parallel_tool_use_enforces_single_call(self):
        self.start()
        tools = [
            {
                "name": "get_weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ]
        two_calls = (
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
        )

        # Non-streaming with disable_parallel_tool_use=True stops after the first call
        self.stub.push(self.ids(two_calls) + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 512,
            "seed": 42,
            "tools": tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "messages": [{"role": "user", "content": "Weather in Osaka and Tokyo?"}],
        })
        self.assertEqual(status, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertIsNone(msg["stop_sequence"])
        self.assertEqual(len(msg["content"]), 1)
        self.assertEqual(msg["content"][0]["name"], "get_weather")
        self.assertEqual(msg["content"][0]["input"], {"city": "Osaka"})

        # Streaming with disable_parallel_tool_use=True emits only the first tool_use block
        self.stub.clear_scripts()
        self.stub.push(self.ids(two_calls) + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 512,
            "seed": 42,
            "stream": True,
            "tools": tools,
            "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
            "messages": [{"role": "user", "content": "Weather in Osaka and Tokyo?"}],
        })
        self.assertEqual(status, 200, raw)
        events = _parse_sse(raw)
        starts = [p for ev, p in events if ev == "content_block_start"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(starts[0]["content_block"]["name"], "get_weather")
        self.assertEqual(events[-2][1]["delta"]["stop_reason"], "tool_use")

        # disable_parallel_tool_use=True with type="auto" and plain text still ends normally
        self.stub.clear_scripts()
        self.stub.push(self.ids("No tool needed.") + [EOS])
        status, _, raw = self.post("/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 128,
            "tools": tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "messages": [{"role": "user", "content": "Just say hi"}],
        })
        self.assertEqual(status, 200, raw)
        msg_text = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg_text["stop_reason"], "end_turn")
        self.assertEqual(msg_text["content"], [{"type": "text", "text": "No tool needed."}])

    def test_sse_keepalive_comments_on_messages_stream(self):
        self.start()
        self.stub.push(self.ids("hi") + self.ids("!") + [EOS])
        self.stub.delay_us(60000)
        with mock.patch.object(ysrv, "SSE_KEEPALIVE_INTERVAL_S", 0.03), \
             mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 0.03):
            status, _, raw = self.post("/v1/messages", {
                "model": "qwen3.8-27b",
                "max_tokens": 32,
                "stream": True,
                "messages": [{"role": "user", "content": "slow stream"}],
            })
        self.assertEqual(status, 200, raw)
        frames = [f for f in raw.decode("utf-8").split("\n\n") if f]
        keepalives = [f for f in frames if f == ": keepalive"]
        self.assertGreaterEqual(len(keepalives), 1, frames)
        self.assertTrue(frames[-1].startswith("event: message_stop\n"), frames[-1])
        events = _parse_sse(raw)
        self.assertEqual(events[0][0], "message_start")
        self.assertEqual(events[-1][0], "message_stop")
        deltas = [p["delta"]["text"] for ev, p in events if ev == "content_block_delta"]
        self.assertEqual("".join(deltas), "hi!")


class AnthropicTranslationAndErrorTests(unittest.TestCase):
    """Focused tests for translation edge cases, vision blocks, auth, error envelopes, and caching."""

    def _start_mock_server(self, *, api_key: Optional[str] = None, vision: bool = False,
                           keep_tool_ids: bool = False, cached_tokens: int = 0, fail_on_run: bool = False):
        seen_params = []

        class _FakeEngine:
            max_ctx = 8192

            def __init__(self):
                self.resets = 0

            def reset(self):
                self.resets += 1

        class _FakeRunner:
            def __init__(self):
                self.engine = _FakeEngine()
                self.vision = object() if vision else None

            def prepare(self, params):
                seen_params.append(params)
                return [1, 2, 3, 4, 5], False

            def prepare_checked(self, params):
                return self.prepare(params)

            def run(self, params, emit, prepared=None, eng=None):
                seen_params.append(params)
                if fail_on_run:
                    if getattr(self, "emit_before_fail", False):
                        emit("content", "partial ")
                    raise RuntimeError("boom mid-generation")
                emit("content", "ok")
                return Usage(prompt_tokens=100, completion_tokens=7, cached_tokens=cached_tokens, finish="stop")

        cfg = ServerConfig(port=0, api_key=api_key)
        cfg.keep_tool_ids = keep_tool_ids
        cfg.vision_parts = keep_tool_ids
        state = ApiState(cfg)
        state.runner = _FakeRunner()
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.02), daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3)))
        return state, state.runner, seen_params, port

    def _req(self, port: int, method: str, path: str, body=None, headers=None, host=None) -> Tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(conn.close)
        hdrs = {"Host": host or f"127.0.0.1:{port}"}
        raw = None
        if body is not None:
            hdrs["Content-Type"] = "application/json"
            raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
        if headers:
            hdrs.update(headers)
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()

    def test_x_api_key_and_bearer_auth_and_error_envelopes(self):
        state, _, _, port = self._start_mock_server(api_key="s3cret")
        valid_body = {"model": "qwen3.8-27b", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}

        # Missing / invalid key -> 401 Anthropic envelope
        for hdrs in ({}, {"x-api-key": "wrong"}, {"Authorization": "Bearer wrong"}):
            code, raw = self._req(port, "POST", "/v1/messages", valid_body, headers=hdrs)
            self.assertEqual(code, 401)
            err = json.loads(raw.decode("utf-8"))
            self.assertEqual(err["type"], "error")
            self.assertEqual(err["error"]["type"], "authentication_error")

        code, raw = self._req(port, "POST", "/v1/messages/count_tokens", valid_body, headers={"x-api-key": "wrong"})
        self.assertEqual(code, 401)
        self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")

        # Valid x-api-key accepted on /v1/messages and /v1/messages/count_tokens
        code, raw = self._req(port, "POST", "/v1/messages", valid_body, headers={"x-api-key": "s3cret"})
        self.assertEqual(code, 200, raw)
        code, raw = self._req(port, "POST", "/v1/messages/count_tokens", valid_body, headers={"X-API-Key": "s3cret"})
        self.assertEqual(code, 200, raw)
        self.assertEqual(json.loads(raw), {"input_tokens": 5})

        # Valid Authorization: Bearer also accepted on /v1/messages
        code, raw = self._req(port, "POST", "/v1/messages", valid_body, headers={"Authorization": "Bearer s3cret"})
        self.assertEqual(code, 200, raw)

        # OpenAI /v1/chat/completions still requires Authorization: Bearer (x-api-key alone stays rejected)
        code, _ = self._req(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]},
                            headers={"x-api-key": "s3cret"})
        self.assertEqual(code, 401)

        # Keep-alive drain after 401 on /v1/messages
        payload = json.dumps(valid_body).encode("utf-8")
        unauth = (
            f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n"
        ).encode("ascii") + payload
        authed = (
            f"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"x-api-key: s3cret\r\nContent-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n"
        ).encode("ascii") + payload
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            buf = bytearray()
            s.sendall(unauth)
            st1, _, b1 = _read_http_response(s, buf)
            self.assertEqual(st1, 401)
            self.assertEqual(json.loads(b1.decode("utf-8"))["error"]["type"], "authentication_error")
            s.sendall(authed)
            st2, _, b2 = _read_http_response(s, buf)
            self.assertEqual(st2, 200)
            self.assertEqual(json.loads(b2.decode("utf-8"))["type"], "message")

        # Other Anthropic error statuses: 403, 404, 413, 503 loading
        code, raw = self._req(port, "POST", "/v1/messages", valid_body, headers={"x-api-key": "s3cret"}, host=f"evil.example:{port}")
        self.assertEqual(code, 403)
        self.assertEqual(json.loads(raw)["error"]["type"], "permission_error")

        code, raw = self._req(port, "POST", "/v1/messages/unknown", valid_body, headers={"x-api-key": "s3cret"})
        self.assertEqual(code, 404)
        self.assertEqual(json.loads(raw)["error"]["type"], "not_found_error")

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/messages", body=b"",
                     headers={"Host": f"127.0.0.1:{port}", "x-api-key": "s3cret", "Content-Length": str(MAX_BODY + 1)})
        r413 = conn.getresponse()
        self.assertEqual(r413.status, 413)
        self.assertEqual(json.loads(r413.read())["error"]["type"], "request_too_large")

        state.runner = None
        code, raw = self._req(port, "POST", "/v1/messages", valid_body, headers={"x-api-key": "s3cret"})
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(raw)["error"]["type"], "overloaded_error")

    def test_mid_run_500_and_streaming_error_event(self):
        _, runner, _, port = self._start_mock_server(fail_on_run=True)
        req = {"model": "qwen3.8-27b", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}]}
        code, raw = self._req(port, "POST", "/v1/messages", req)
        self.assertEqual(code, 500)
        err = json.loads(raw.decode("utf-8"))
        self.assertEqual(err["type"], "error")
        self.assertEqual(err["error"]["type"], "api_error")
        self.assertEqual(runner.engine.resets, 1)

        runner.emit_before_fail = True
        code, raw = self._req(port, "POST", "/v1/messages", dict(req, stream=True))
        self.assertEqual(code, 200)
        events = _parse_sse(raw)
        self.assertEqual(events[-1][0], "error")
        self.assertEqual(events[-1][1]["error"]["type"], "api_error")

    def test_queue_full_503_overloaded_error_and_omitted_thinking(self):
        state, runner, _, port = self._start_mock_server()
        state.sched = types.SimpleNamespace(engine=runner.engine, _released=lambda *a, **kw: None)

        def fail_queue(params, emit, prepared=None, eng=None):
            raise QueueFull("queue is full")

        runner.run = fail_queue
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/messages", body=json.dumps({
            "model": "qwen3.8-27b",
            "max_tokens": 32,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8"), headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(resp.status, 503)
        self.assertEqual(resp.getheader("Retry-After"), "2")
        self.assertEqual(body["type"], "error")
        self.assertEqual(body["error"]["type"], "overloaded_error")

        state.sched = None
        # thinking.display = omitted suppresses thinking text in collector & stream
        def emit_think_and_text(params, emit, prepared=None, eng=None):
            emit("reasoning", "secret chain")
            emit("content", "public answer")
            return Usage(prompt_tokens=10, completion_tokens=5, finish="stop")

        runner.run = emit_think_and_text
        code, raw = self._req(port, "POST", "/v1/messages", {
            "model": "qwen3.8-27b",
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "omitted"},
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(code, 200)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["content"][0], {"type": "thinking", "thinking": "", "signature": ""})
        self.assertEqual(msg["content"][1], {"type": "text", "text": "public answer"})

    def test_json_null_and_non_object_bodies_return_400_without_hanging(self):
        _, _, _, port = self._start_mock_server()
        for path in ("/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions"):
            for payload in (b"null", b"[]", b"123", b'"str"'):
                code, raw = self._req(port, "POST", path, payload)
                self.assertEqual(code, 400, (path, payload, raw))
                err = json.loads(raw.decode("utf-8"))
                self.assertIn("JSON object", err["error"]["message"])
                if path.startswith("/v1/messages"):
                    self.assertEqual(err["type"], "error")
                    self.assertEqual(err["error"]["type"], "invalid_request_error")

    def test_base64_and_url_images_and_tool_result_images(self):
        # Vision off -> 400 Anthropic error
        _, _, _, port_no_vis = self._start_mock_server(vision=False)
        img_req = {
            "model": "qwen3.8-27b",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                ],
            }],
        }
        code, raw = self._req(port_no_vis, "POST", "/v1/messages", img_req)
        self.assertEqual(code, 400)
        self.assertEqual(json.loads(raw)["error"]["type"], "invalid_request_error")

        # Vision on -> image translated to OpenAI image_url (both base64 and url, and inside tool_result)
        _, _, seen, port_vis = self._start_mock_server(vision=True, keep_tool_ids=True, cached_tokens=40)
        rich_req = {
            "model": "qwen4-35b-a3b",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_abc", "name": "crop", "input": {"x": 0}}],
                },
                {
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": "toolu_abc",
                        "content": [
                            {"type": "text", "text": "Cropped:"},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQ"}},
                        ],
                    }],
                },
            ],
        }
        code, raw = self._req(port_vis, "POST", "/v1/messages", rich_req)
        self.assertEqual(code, 200, raw)
        msg = json.loads(raw.decode("utf-8"))
        self.assertEqual(msg["usage"], {"input_tokens": 60, "cache_read_input_tokens": 40, "output_tokens": 7})

        params = seen[-1]
        self.assertEqual(params.messages[0]["content"], [
            {"type": "text", "text": "Inspect"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
        ])
        self.assertEqual(params.messages[1]["tool_calls"][0]["id"], "toolu_abc")
        self.assertEqual(params.messages[2]["role"], "tool")
        self.assertEqual(params.messages[2]["tool_call_id"], "toolu_abc")
        self.assertEqual(params.messages[2]["name"], "crop")
        self.assertEqual(params.messages[2]["content"], [
            {"type": "text", "text": "Cropped:"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
        ])

    def test_tool_choice_thinking_and_effort_mapping_and_validation(self):
        tools = [
            {"name": "alpha", "description": "A", "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}},
            {"name": "beta", "input_schema": {"type": "object", "properties": {}}},
        ]
        base = {"model": "qwen3.8-27b", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], "tools": tools}

        cfg_q38 = ServerConfig()
        p_auto, _ = anthropic.parse_messages_request(dict(base, tool_choice={"type": "auto"}), cfg_q38)
        self.assertEqual(len(p_auto.tools), 2)
        self.assertIsNone(p_auto.tool_choice)

        p_any, _ = anthropic.parse_messages_request(dict(base, tool_choice={"type": "any"}), cfg_q38)
        self.assertEqual(len(p_any.tools), 2)
        self.assertEqual(p_any.tool_choice, "required")

        p_one, _ = anthropic.parse_messages_request(dict(base, tool_choice={"type": "tool", "name": "beta"}), cfg_q38)
        self.assertEqual([t["function"]["name"] for t in p_one.tools], ["beta"])
        self.assertEqual(p_one.tool_choice, "required")

        p_none, _ = anthropic.parse_messages_request(dict(base, tool_choice={"type": "none"}), cfg_q38)
        self.assertIsNone(p_none.tools)
        self.assertIsNone(p_none.tool_choice)

        # Thinking + output_config.effort across Qwen3.8, Qwen4, and Inkling-2
        cfg_q4 = ServerConfig(qwen4=True)
        cfg_ink2 = ServerConfig(hf_inkling2=True)
        p_dis, _ = anthropic.parse_messages_request(
            {"model": "m", "max_tokens": 32, "thinking": {"type": "disabled"}, "output_config": {"effort": "high"},
             "messages": [{"role": "user", "content": "hi"}]},
            cfg_q4,
        )
        self.assertEqual(p_dis.template_kwargs, {"enable_thinking": False})
        self.assertEqual(p_dis.thinking_budget, 0)

        p_en, _ = anthropic.parse_messages_request(
            {"model": "m", "max_tokens": 32, "thinking": {"type": "enabled", "budget_tokens": 512},
             "output_config": {"effort": "max"}, "messages": [{"role": "user", "content": "hi"}]},
            cfg_q38,
        )
        self.assertEqual(p_en.thinking_budget, 512)
        self.assertEqual(p_en.template_kwargs, {"enable_thinking": True, "reasoning_effort": "xhigh"})

        p_ink, _ = anthropic.parse_messages_request(
            {"model": "m", "max_tokens": 32, "thinking": {"type": "adaptive"},
             "output_config": {"effort": "max"}, "messages": [{"role": "user", "content": "hi"}]},
            cfg_ink2,
        )
        self.assertEqual(p_ink.template_kwargs, {"enable_thinking": True, "reasoning_effort": "max"})

        p_fmt, _ = anthropic.parse_messages_request(
            {
                "model": "m",
                "max_tokens": 32,
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
                    }
                },
                "messages": [{"role": "user", "content": "hi"}],
            },
            cfg_q38,
        )
        self.assertIsNotNone(p_fmt.response_format)
        self.assertEqual(p_fmt.response_format["type"], "json_schema")

        # Invalid payloads rejected with RequestError
        for bad in (
            {"max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]},
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            {"model": "m", "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]},
            {"model": "m", "max_tokens": True, "messages": [{"role": "user", "content": "hi"}]},
            {"model": "m", "max_tokens": 10, "messages": []},
            {"model": "m", "max_tokens": 10, "messages": [{"role": "system", "content": "x"}]},
            {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "enabled", "budget_tokens": 0}},
            {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "bogus"}},
            {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "output_config": {"effort": "ultra"}},
            {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "tool_choice": {"type": "any"}},
            {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "tools": tools,
             "tool_choice": {"type": "tool", "name": "missing"}},
            {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}], "stop_sequences": [""]},
        ):
            with self.assertRaises(RequestError, msg=f"should reject {bad!r}"):
                anthropic.parse_messages_request(bad, cfg_q38)

    def test_default_seed_inheritance_and_parallel_tool_calls_unification(self):
        tools = [
            {
                "name": "get_weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            }
        ]
        cfg = ServerConfig(default_seed=12345)
        body = {
            "model": "qwen4-35b-a3b",
            "max_tokens": 64,
            "tools": tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "messages": [{"role": "user", "content": "Hi"}],
        }
        p, opts = anthropic.parse_messages_request(body, cfg)
        self.assertEqual(p.seed, 12345)
        self.assertFalse(p.parallel_tool_calls)
        self.assertTrue(opts["disable_parallel_tool_use"])

        p_override, opts_override = anthropic.parse_messages_request(
            dict(body, seed=999, tool_choice={"type": "auto", "disable_parallel_tool_use": False}),
            cfg,
        )
        self.assertEqual(p_override.seed, 999)
        self.assertTrue(p_override.parallel_tool_calls)
        self.assertFalse(opts_override["disable_parallel_tool_use"])


if __name__ == "__main__":
    unittest.main()
