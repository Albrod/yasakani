# SPDX-License-Identifier: Apache-2.0
"""OpenAI Responses API tests (``/v1/responses``): request/response translation,
bounded LRU store, SSE lifecycle, deterministic seeded call IDs, constrained
JSON schema, tool calling, vision input, error envelopes, and CPU stub runs.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import support
from tests.test_grammar import MockEngine, MockFormatter, MockTokenizer
from yasakani import _mtmd, sched as ysched
from yasakani.chat import ChatRunner, RequestError, Usage
from yasakani.responses import (
    DEFAULT_STORE_ENTRIES,
    DEFAULT_STORE_ENTRY_BYTES,
    DEFAULT_STORE_MAX_BYTES,
    ResponseNotFoundError,
    ResponseStore,
    canonical_input,
    make_call_id,
    normalize_input,
    parse_request,
    parse_response_id,
)
from yasakani.runtime import EOS_IDS
from yasakani.sched import Scheduler
from yasakani.server import ApiState, ServerConfig, bind, parse_chat_request
from yasakani.textio import ChatFormatter
from yasakani.vision import VisionProcessor

EOS = EOS_IDS[0]
HAVE_TOK = support.tokenizer_dir() is not None


def _parse_responses_sse(raw: bytes):
    """Decode Responses SSE frames into ``[(event_name, payload_dict), ...]``."""
    text = raw.decode("utf-8")
    events = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = None
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
        if not data_lines:
            continue
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


class ResponseStoreTests(unittest.TestCase):
    def test_lru_eviction_and_immutability(self):
        store = ResponseStore(max_entries=3)
        self.assertEqual(DEFAULT_STORE_ENTRIES, 256)
        for i in range(1, 4):
            self.assertTrue(store.put({"id": f"resp_{i}", "output": []}, [{"type": "message", "role": "user", "content": f"q{i}"}]))
        self.assertEqual(len(store), 3)

        # Touch resp_1 so resp_2 becomes least recently used.
        got = store.get("resp_1")
        self.assertIsNotNone(got)
        got["output"].append({"mutated": True})
        self.assertEqual(store.get("resp_1")["output"], [])

        store.put({"id": "resp_4", "output": []}, [])
        self.assertEqual(len(store), 3)
        self.assertIsNone(store.get("resp_2"))
        self.assertIsNotNone(store.get("resp_1"))
        self.assertIsNotNone(store.get("resp_3"))
        self.assertIsNotNone(store.get("resp_4"))

        self.assertTrue(store.delete("resp_3"))
        self.assertFalse(store.delete("resp_3"))
        self.assertIsNone(store.get("resp_3"))

    def test_zero_capacity_and_concurrent_access(self):
        off = ResponseStore(max_entries=0)
        self.assertFalse(off.put({"id": "resp_0"}, []))
        self.assertEqual(len(off), 0)

        store = ResponseStore(max_entries=16)
        errors = []

        def worker(tid: int):
            try:
                for k in range(30):
                    rid = f"resp_{tid}_{k}"
                    store.put({"id": rid, "v": k}, [{"type": "message", "role": "user", "content": rid}])
                    store.get(rid)
                    if k % 3 == 0:
                        store.delete(rid)
            except Exception as ex:  # noqa: BLE001
                errors.append(ex)

        ths = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for th in ths:
            th.start()
        for th in ths:
            th.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertLessEqual(len(store), 16)

    def test_byte_limits_oversized_rejection_and_history_pruning(self):
        self.assertEqual(DEFAULT_STORE_MAX_BYTES, 128 * 1024 * 1024)
        self.assertEqual(DEFAULT_STORE_ENTRY_BYTES, 40 * 1024 * 1024)

        store = ResponseStore(max_entries=16, max_bytes=450, max_entry_bytes=220)
        self.assertTrue(
            store.put(
                {"id": "resp_1", "output": []},
                [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hi", "unused_part_blob": "Z" * 1024}],
                        "unused_item_blob": "X" * 2048,
                    }
                ],
            )
        )
        _, hist1 = store.get_with_history("resp_1")
        self.assertEqual(hist1, [{"type": "message", "role": "user", "content": "hi"}])
        bytes_after_1 = store.total_bytes
        self.assertGreater(bytes_after_1, 0)

        # Oversized single entry (> max_entry_bytes) is rejected without evicting existing entries.
        self.assertFalse(
            store.put(
                {"id": "resp_huge", "output": []},
                [{"type": "message", "role": "user", "content": "A" * 300}],
            )
        )
        self.assertIsNone(store.get("resp_huge"))
        self.assertIsNotNone(store.get("resp_1"))
        self.assertEqual(store.total_bytes, bytes_after_1)

        # Adding medium entries within max_entry_bytes triggers total_bytes LRU eviction cleanly.
        for i in (2, 3, 4):
            self.assertTrue(
                store.put(
                    {"id": f"resp_{i}", "output": []},
                    [{"type": "message", "role": "user", "content": f"m{i}:" + ("b" * 70)}],
                )
            )
        self.assertLessEqual(store.total_bytes, 450)
        self.assertIsNone(store.get("resp_1"))
        self.assertIsNotNone(store.get("resp_4"))
        self.assertTrue(store.delete("resp_4"))
        self.assertLess(store.total_bytes, 450)


class ResponsesTranslationTests(unittest.TestCase):
    def test_path_parsing_and_seeded_call_id(self):
        self.assertEqual(parse_response_id("/v1/responses/resp_abc123"), "resp_abc123")
        self.assertEqual(parse_response_id("/v1/responses/missing"), "missing")
        self.assertIsNone(parse_response_id("/v1/responses"))
        self.assertIsNone(parse_response_id("/v1/responses/"))
        self.assertIsNone(parse_response_id("/v1/responses/a/b"))

        want0 = "call_" + hashlib.sha256(b"42:0").hexdigest()[:16]
        want1 = "call_" + hashlib.sha256(b"42:1").hexdigest()[:16]
        want_zero = "call_" + hashlib.sha256(b"0:0").hexdigest()[:16]
        self.assertEqual(make_call_id(42, 0), want0)
        self.assertEqual(make_call_id(42, 1), want1)
        self.assertEqual(make_call_id(0, 0), want_zero)
        r1, r2 = make_call_id(None, 0), make_call_id(None, 0)
        self.assertTrue(r1.startswith("call_") and r2.startswith("call_") and r1 != r2)

    def test_input_normalization_and_assistant_turn_merging(self):
        items = [
            {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Be concise."}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checking Osaka."}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Calling tool."}]},
            {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": '{"city":"Osaka"}'},
            {"type": "function_call_output", "call_id": "call_1", "output": "Sunny, 22 C"},
        ]
        msgs = normalize_input("System rule.", items)
        self.assertEqual(msgs[0], {"role": "system", "content": "System rule.\n\nBe concise."})
        self.assertEqual(msgs[1], {"role": "user", "content": "Weather?"})
        self.assertEqual(
            msgs[2],
            {
                "role": "assistant",
                "content": "Calling tool.",
                "reasoning_content": "Checking Osaka.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city":"Osaka"}'},
                    }
                ],
            },
        )
        self.assertEqual(
            msgs[3],
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22 C", "name": "get_weather"},
        )

    def test_parse_request_mappings_and_validation(self):
        cfg = ServerConfig(port=0)
        store = ResponseStore()

        # Reasoning effort mappings (none -> enable_thinking=False; high -> xhigh on Qwen3.8 + enable_thinking=True)
        p_none, _ = parse_request({"input": "hi", "reasoning": {"effort": "none", "summary": "concise"}}, cfg, store)
        self.assertEqual(p_none.template_kwargs.get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", p_none.template_kwargs)

        p_high, _ = parse_request({"input": "hi", "reasoning": {"effort": "high"}}, cfg, store)
        self.assertEqual(p_high.template_kwargs.get("enable_thinking"), True)
        self.assertEqual(p_high.template_kwargs.get("reasoning_effort"), "xhigh")

        # reasoning.effort="off" must work on default Qwen3.8 config (cfg.effort_aliases is None) as well as Qwen4.
        self.assertIsNone(cfg.effort_aliases)
        p_off, _ = parse_request({"input": "hi", "reasoning": {"effort": "off"}}, cfg, store)
        self.assertEqual(p_off.template_kwargs.get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", p_off.template_kwargs)
        with self.assertRaises(RequestError):
            parse_request(
                {"input": "hi", "reasoning": {"effort": "off"}, "chat_template_kwargs": {"enable_thinking": True}},
                cfg,
                store,
            )

        cfg_q4 = ServerConfig(port=0, qwen4=True)
        p_q4, _ = parse_request({"input": "hi", "reasoning": {"effort": "medium"}}, cfg_q4, store)
        self.assertEqual(p_q4.template_kwargs.get("reasoning_effort"), "high")
        self.assertEqual(p_q4.template_kwargs.get("enable_thinking"), True)
        self.assertEqual(p_q4.temperature, 0.0)

        p_q4_off, _ = parse_request({"input": "hi", "reasoning": {"effort": "off"}}, cfg_q4, store)
        self.assertEqual(p_q4_off.template_kwargs.get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", p_q4_off.template_kwargs)
        from yasakani.qwen4_tokenizer import Qwen4ChatEncoder
        self.assertEqual(
            Qwen4ChatEncoder.normalize_thinking_controls(
                p_q4_off.template_kwargs.get("enable_thinking"),
                p_q4_off.template_kwargs.get("reasoning_effort"),
            ),
            "off",
        )
        with self.assertRaises(RequestError):
            parse_request(
                {"input": "hi", "reasoning": {"effort": "off"}, "chat_template_kwargs": {"enable_thinking": True}},
                cfg_q4,
                store,
            )

        # Flat tool + named tool_choice + text.format json_schema + max_output_tokens + seed=0
        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "City weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
            {
                "type": "function",
                "name": "get_time",
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}},
            },
        ]
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
        p_full, ctx = parse_request(
            {
                "model": "qwen3.8-27b",
                "instructions": "Be factual.",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "look"},
                            {"type": "input_image", "image_url": "data:image/png;base64,AAA=", "detail": "high"},
                        ],
                    }
                ],
                "tools": tools,
                "tool_choice": {"type": "function", "name": "get_weather"},
                "text": {"format": {"type": "json_schema", "name": "out", "schema": schema, "strict": True}},
                "max_output_tokens": 128,
                "temperature": 0.3,
                "top_p": 0.9,
                "top_k": 10,
                "stop": ["END"],
                "seed": 0,
                "store": False,
            },
            cfg,
            store,
            images=True,
        )
        self.assertEqual(p_full.max_tokens, 128)
        self.assertEqual(p_full.seed, 0)
        self.assertEqual(p_full.stop, ["END"])
        self.assertEqual(p_full.tool_choice, "required")
        self.assertEqual([t["function"]["name"] for t in p_full.tools], ["get_weather"])
        self.assertEqual(p_full.response_format["type"], "json_schema")
        self.assertEqual(p_full.messages[1]["content"][1], {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA=", "detail": "high"}})
        self.assertFalse(ctx.store)

        # Unconsumed fields on input items / content parts / reasoning items are discarded before storing history.
        p_prune, ctx_prune = parse_request(
            {
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hi", "huge_part_extra": "A" * 1000}],
                        "huge_item_extra": "B" * 1000,
                    },
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": "dup summary", "junk": "C" * 500}],
                        "content": [{"type": "reasoning_text", "text": "reasoned", "junk": "D" * 500}],
                        "encrypted_content": "E" * 1000,
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_x",
                        "name": "f",
                        "arguments": "{}",
                        "extra_fc": "F" * 500,
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_x",
                        "output": {"content": "ok", "extra_out": "G" * 500},
                        "status": "completed",
                    },
                ],
                "parallel_tool_calls": False,
            },
            cfg,
            store,
        )
        self.assertFalse(p_prune.parallel_tool_calls)
        self.assertFalse(ctx_prune.parallel_tool_calls)
        self.assertEqual(
            ctx_prune.input_items,
            [
                {"type": "message", "role": "user", "content": "hi"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "reasoned"}]},
                {"type": "function_call", "call_id": "call_x", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_x", "output": "ok"},
            ],
        )
        self.assertFalse(parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "parallel_tool_calls": False}, cfg).parallel_tool_calls)
        with self.assertRaises(RequestError):
            parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "parallel_tool_calls": "no"}, cfg)

        # Missing previous_response_id raises ResponseNotFoundError (404)
        with self.assertRaises(ResponseNotFoundError) as cm:
            parse_request({"input": "hi", "previous_response_id": "resp_missing"}, cfg, store)
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(cm.exception.code, "previous_response_not_found")

        # 400 validation errors
        for bad in (
            "not-a-dict",
            {},
            {"input": []},
            {"input": "hi", "store": "yes"},
            {"input": "hi", "stream": 1},
            {"input": "hi", "max_output_tokens": 0},
            {"input": "hi", "max_output_tokens": True},
            {"input": "hi", "instructions": 123},
            {"input": "hi", "background": True},
            {"input": "hi", "conversation": "conv_1"},
            {"input": "hi", "truncation": "auto"},
            {"input": "hi", "reasoning": "high"},
            {"input": "hi", "reasoning": {"effort": "extreme"}},
            {"input": "hi", "reasoning": {"effort": "none"}, "chat_template_kwargs": {"enable_thinking": True}},
            {"input": "hi", "reasoning": {"effort": "high"}, "chat_template_kwargs": {"thinking": {"type": "disabled"}}},
            {"input": "hi", "tools": [{"type": "web_search"}]},
            {"input": "hi", "tool_choice": {"type": "function", "name": ""}},
            {"input": "hi", "tool_choice": "required"},
            {"input": "hi", "text": {"format": {"type": "xml"}}},
            {"input": "hi", "text": {"format": {"type": "json_schema", "name": "bad", "schema": {"type": "bogus"}}}},
            {"input": [{"type": "unknown_item"}]},
            {"input": [{"type": "function_call", "call_id": "c1", "name": "f", "arguments": 123}]},
            {"input": [{"type": "function_call_output", "call_id": "", "output": "x"}]},
        ):
            with self.assertRaises(RequestError, msg=f"expected RequestError for {bad!r}"):
                parse_request(bad, cfg, store)
        with self.assertRaises(RequestError):
            canonical_input(123)


class ResponsesHttpTests(unittest.TestCase):
    """End-to-end HTTP & SSE tests against real server.py (no external model dir needed)."""

    def _start_scripted(self, events_fn=None, *, api_key=None, max_ctx=4096, runner_override=None):
        class _FakeEngine:
            def __init__(self, mctx):
                self.max_ctx = mctx
                self.resets = 0

            def reset(self):
                self.resets += 1

        class _ScriptedRunner:
            def __init__(self, mctx):
                self.engine = _FakeEngine(mctx)
                self.vision = None
                self.calls = []

            def prepare_checked(self, params):
                self.calls.append(params)
                ids = list(range(1, 1 + len(params.messages) * 4))
                return ids, False

            def run(self, params, emit, prepared=None, eng=None):
                if events_fn is None:
                    emit("content", "ok")
                    return Usage(prompt_tokens=len(prepared[0]), completion_tokens=2, finish="stop")
                return events_fn(params, emit, prepared)

        cfg = ServerConfig(port=0, api_key=api_key, model_id="test-model")
        state = ApiState(cfg)
        state.version = "0.6.5"
        runner = runner_override if runner_override is not None else _ScriptedRunner(max_ctx)
        state.runner = runner
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3)))
        return state, runner, port

    def _req(self, port, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
        self.addCleanup(c.close)
        h = {"Host": host or f"127.0.0.1:{port}"}
        raw = None
        if body is not None:
            h["Content-Type"] = "application/json"
            raw = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
        h.update(headers or {})
        c.request(method, path, body=raw, headers=h)
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    def test_nonstream_reasoning_and_text_plus_get_delete_and_store_false(self):
        def run_fn(params, emit, prepared):
            emit("reasoning", "Step 1. ")
            emit("reasoning", "Step 2.")
            emit("content", "Final ")
            emit("content", "answer.")
            return Usage(prompt_tokens=15, completion_tokens=9, reasoning_tokens=4, cached_tokens=5, finish="stop", prefill_ms=10.0, prompt_ms=10.0, gen_ms=20.0)

        state, _, port = self._start_scripted(run_fn)
        code, _, raw = self._req(port, "POST", "/v1/responses", {"model": "test-model", "input": "Hi", "instructions": "Be brief."})
        self.assertEqual(code, 200, raw)
        resp = json.loads(raw.decode("utf-8"))
        self.assertTrue(resp["id"].startswith("resp_"))
        self.assertEqual(resp["object"], "response")
        self.assertEqual(resp["status"], "completed")
        self.assertIsNone(resp["incomplete_details"])
        self.assertEqual(resp["model"], "test-model")
        self.assertEqual(resp["output_text"], "Final answer.")
        self.assertEqual(len(resp["output"]), 2)
        rs, msg = resp["output"]
        self.assertEqual(rs["type"], "reasoning")
        self.assertEqual(rs["summary"], [{"type": "summary_text", "text": "Step 1. Step 2."}])
        self.assertEqual(rs["content"], [{"type": "reasoning_text", "text": "Step 1. Step 2."}])
        self.assertEqual(msg["type"], "message")
        self.assertEqual(msg["role"], "assistant")
        self.assertEqual(msg["content"], [{"type": "output_text", "text": "Final answer.", "annotations": []}])
        self.assertEqual(
            resp["usage"],
            {
                "input_tokens": 15,
                "input_tokens_details": {"cached_tokens": 5},
                "output_tokens": 9,
                "output_tokens_details": {"reasoning_tokens": 4},
                "total_tokens": 24,
            },
        )
        self.assertIn("timings", resp)

        # GET /v1/responses/{id}
        code, _, raw_get = self._req(port, "GET", f"/v1/responses/{resp['id']}")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw_get.decode("utf-8"))["output_text"], "Final answer.")

        # DELETE /v1/responses/{id} -> 200, then 404 on GET/DELETE/previous_response_id
        code, _, raw_del = self._req(port, "DELETE", f"/v1/responses/{resp['id']}")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw_del.decode("utf-8")), {"id": resp["id"], "object": "response", "deleted": True})
        self.assertEqual(self._req(port, "GET", f"/v1/responses/{resp['id']}")[0], 404)
        self.assertEqual(self._req(port, "DELETE", f"/v1/responses/{resp['id']}")[0], 404)
        code_prev, _, raw_prev = self._req(port, "POST", "/v1/responses", {"input": "again", "previous_response_id": resp["id"]})
        self.assertEqual(code_prev, 404)
        self.assertEqual(json.loads(raw_prev.decode("utf-8"))["error"]["code"], "previous_response_not_found")

        # store=False does not persist
        code, _, raw_ns = self._req(port, "POST", "/v1/responses", {"input": "ephemeral", "store": False})
        self.assertEqual(code, 200)
        ns = json.loads(raw_ns.decode("utf-8"))
        self.assertFalse(ns["store"])
        self.assertEqual(self._req(port, "GET", f"/v1/responses/{ns['id']}")[0], 404)
        self.assertEqual(self._req(port, "POST", "/v1/responses", {"input": "follow", "previous_response_id": ns["id"]})[0], 404)
        self.assertEqual(state.metrics.snapshot()["requests_total"], 4)

    def test_streaming_sse_lifecycle_reasoning_text_and_incomplete(self):
        def run_fn(params, emit, prepared):
            emit("reasoning", "Think")
            emit("content", "Hello")
            emit("content", " world")
            finish = "length" if params.max_tokens == 5 else "stop"
            return Usage(prompt_tokens=10, completion_tokens=5, reasoning_tokens=2, finish=finish)

        _, _, port = self._start_scripted(run_fn)
        code, hdrs, raw = self._req(port, "POST", "/v1/responses", {"input": "hi", "stream": True})
        self.assertEqual(code, 200)
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
        self.assertNotIn("data: [DONE]", raw.decode("utf-8"))
        events = _parse_responses_sse(raw)
        types = [ev for ev, _ in events]
        self.assertEqual(
            types,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ],
        )
        self.assertEqual([p["sequence_number"] for _, p in events], list(range(len(events))))
        done_resp = events[-1][1]["response"]
        self.assertEqual(done_resp["status"], "completed")
        self.assertEqual(done_resp["output_text"], "Hello world")
        self.assertEqual(self._req(port, "GET", f"/v1/responses/{done_resp['id']}")[0], 200)

        # max_output_tokens cutoff -> response.incomplete
        code2, _, raw2 = self._req(port, "POST", "/v1/responses", {"input": "hi", "stream": True, "max_output_tokens": 5})
        self.assertEqual(code2, 200)
        events2 = _parse_responses_sse(raw2)
        self.assertEqual(events2[-1][0], "response.incomplete")
        inc = events2[-1][1]["response"]
        self.assertEqual(inc["status"], "incomplete")
        self.assertEqual(inc["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual(inc["output"][-1]["status"], "incomplete")

    def test_function_call_seeded_ids_streaming_and_multiturn_continuation(self):
        def run_fn(params, emit, prepared):
            if any(m["role"] == "tool" for m in params.messages):
                emit("content", "It is 22 C in Osaka and 18 C in Tokyo.")
                return Usage(prompt_tokens=24, completion_tokens=8, finish="stop")
            emit("reasoning", "Need weather.")
            emit("tool_call", {"name": "get_weather", "arguments": {"city": "Osaka"}})
            emit("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})
            return Usage(prompt_tokens=12, completion_tokens=10, reasoning_tokens=3, finish="tool_calls", tool_calls=2)

        _, runner, port = self._start_scripted(run_fn)
        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }
        ]
        # Two separate seeded calls (non-stream + stream) yield identical deterministic call_id values.
        code1, _, raw1 = self._req(
            port, "POST", "/v1/responses", {"input": "Weather?", "tools": tools, "seed": 42, "instructions": "Sys."}
        )
        self.assertEqual(code1, 200, raw1)
        r1 = json.loads(raw1.decode("utf-8"))
        want0 = "call_" + hashlib.sha256(b"42:0").hexdigest()[:16]
        want1 = "call_" + hashlib.sha256(b"42:1").hexdigest()[:16]
        fc_items1 = [x for x in r1["output"] if x["type"] == "function_call"]
        self.assertEqual([x["call_id"] for x in fc_items1], [want0, want1])
        self.assertEqual(json.loads(fc_items1[0]["arguments"]), {"city": "Osaka"})

        code2, _, raw2 = self._req(
            port, "POST", "/v1/responses", {"input": "Weather?", "tools": tools, "seed": 42, "stream": True}
        )
        self.assertEqual(code2, 200)
        events = _parse_responses_sse(raw2)
        ev_types = [e for e, _ in events]
        self.assertIn("response.function_call_arguments.delta", ev_types)
        self.assertIn("response.function_call_arguments.done", ev_types)
        r2 = events[-1][1]["response"]
        self.assertEqual([x["call_id"] for x in r2["output"] if x["type"] == "function_call"], [want0, want1])

        # Turn 2 via previous_response_id + function_call_output
        code3, _, raw3 = self._req(
            port,
            "POST",
            "/v1/responses",
            {
                "previous_response_id": r1["id"],
                "instructions": "Sys.",
                "tools": tools,
                "input": [
                    {"type": "function_call_output", "call_id": want0, "output": "22 C"},
                    {"type": "function_call_output", "call_id": want1, "output": "18 C"},
                ],
            },
        )
        self.assertEqual(code3, 200, raw3)
        r3 = json.loads(raw3.decode("utf-8"))
        self.assertEqual(r3["output_text"], "It is 22 C in Osaka and 18 C in Tokyo.")
        self.assertEqual(r3["previous_response_id"], r1["id"])
        seen_msgs = runner.calls[-1].messages
        self.assertEqual([m["role"] for m in seen_msgs], ["system", "user", "assistant", "tool", "tool"])
        self.assertEqual(seen_msgs[2]["reasoning_content"], "Need weather.")
        self.assertEqual(len(seen_msgs[2]["tool_calls"]), 2)

    def test_constrained_json_schema_and_tool_choice_with_mock_grammar(self):
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        eng = MockEngine(tok, preferred_target='{"city":"Tokyo"}')
        runner = ChatRunner(eng, fmt, seed0=1)
        _, _, port = self._start_scripted(runner_override=runner)

        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        }
        code, _, raw = self._req(
            port,
            "POST",
            "/v1/responses",
            {
                "input": "Return JSON",
                "reasoning": {"effort": "none"},
                "text": {"format": {"type": "json_schema", "name": "city_schema", "schema": schema, "strict": True}},
                "max_output_tokens": 32,
                "temperature": 0,
            },
        )
        self.assertEqual(code, 200, raw)
        resp = json.loads(raw.decode("utf-8"))
        self.assertEqual(json.loads(resp["output_text"]), {"city": "Tokyo"})
        self.assertEqual(resp["text"]["format"]["type"], "json_schema")
        self.assertEqual(resp["text"]["format"]["name"], "city_schema")

        # text.format = json_object + tool_choice = "none" suppresses tool calling
        eng2 = MockEngine(tok, preferred_target='{"ok":true}')
        runner2 = ChatRunner(eng2, fmt, seed0=1)
        _, _, port2 = self._start_scripted(runner_override=runner2)
        tools = [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
        code_jo, _, raw_jo = self._req(
            port2,
            "POST",
            "/v1/responses",
            {
                "input": "Return JSON",
                "reasoning": {"effort": "none"},
                "tools": tools,
                "tool_choice": "none",
                "text": {"format": {"type": "json_object"}},
                "max_output_tokens": 32,
                "temperature": 0,
            },
        )
        self.assertEqual(code_jo, 200, raw_jo)
        jo_resp = json.loads(raw_jo.decode("utf-8"))
        self.assertEqual(json.loads(jo_resp["output_text"]), {"ok": True})
        self.assertEqual(jo_resp["tool_choice"], "none")
        self.assertEqual(jo_resp["text"]["format"], {"type": "json_object"})

        # tool_choice="required" forced via Qwen3.8 XML grammar fallback
        eng.spec_script = tok.encode_chars("Tokyo") + [tok.str_to_id["<|im_end|>"]]
        eng.target_ids = tok.encode_chars('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>') + [
            tok.str_to_id["<|im_end|>"]
        ]
        code_tc, _, raw_tc = self._req(
            port,
            "POST",
            "/v1/responses",
            {
                "input": "Weather?",
                "reasoning": {"effort": "none"},
                "tools": tools,
                "tool_choice": {"type": "function", "name": "get_weather"},
                "max_output_tokens": 64,
                "temperature": 0,
            },
        )
        self.assertEqual(code_tc, 200, raw_tc)
        tc_resp = json.loads(raw_tc.decode("utf-8"))
        self.assertEqual(tc_resp["output"][0]["type"], "function_call")
        self.assertEqual(tc_resp["output"][0]["name"], "get_weather")
        self.assertEqual(json.loads(tc_resp["output"][0]["arguments"]), {"city": "Tokyo"})

    def test_security_loading_bad_json_and_stream_error(self):
        state, runner, port = self._start_scripted(api_key="s3cret")

        # 401 on POST / GET / DELETE without Bearer token
        self.assertEqual(self._req(port, "POST", "/v1/responses", {"input": "hi"})[0], 401)
        self.assertEqual(self._req(port, "GET", "/v1/responses/resp_x")[0], 401)
        self.assertEqual(self._req(port, "DELETE", "/v1/responses/resp_x")[0], 401)

        auth = {"Authorization": "Bearer s3cret"}
        # 403 Host / Origin / Sec-Fetch-Site checks
        self.assertEqual(self._req(port, "GET", "/v1/responses/resp_x", host=f"evil.example:{port}", headers=auth)[0], 403)
        self.assertEqual(self._req(port, "POST", "/v1/responses", {"input": "hi"}, headers={**auth, "Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self._req(port, "DELETE", "/v1/responses/resp_x", headers={**auth, "Sec-Fetch-Site": "cross-site"})[0], 403)

        # 400 malformed JSON, JSON null, and invalid body
        self.assertEqual(self._req(port, "POST", "/v1/responses", b"{bad", headers=auth)[0], 400)
        self.assertEqual(self._req(port, "POST", "/v1/responses", b"null", headers=auth)[0], 400)
        self.assertEqual(self._req(port, "POST", "/v1/responses", {"input": "hi", "tools": [{"type": "web_search"}]}, headers=auth)[0], 400)

        # 404 missing route / id
        self.assertEqual(self._req(port, "GET", "/v1/responses/resp_missing", headers=auth)[0], 404)
        self.assertEqual(self._req(port, "DELETE", "/v1/responses/resp_missing", headers=auth)[0], 404)

        # 503 when loading
        saved_runner = state.runner
        state.runner = None
        self.assertEqual(self._req(port, "POST", "/v1/responses", {"input": "hi"}, headers=auth)[0], 503)
        state.runner = saved_runner

        # Mid-stream failure emits response.failed and resets single-request engine
        def failing_run(params, emit, prepared=None, eng=None):
            emit("content", "partial")
            raise RuntimeError("engine exploded")

        runner.run = failing_run
        code, _, raw = self._req(port, "POST", "/v1/responses", {"input": "hi", "stream": True}, headers=auth)
        self.assertEqual(code, 200)
        events = _parse_responses_sse(raw)
        self.assertEqual(events[-1][0], "response.failed")
        self.assertIn("engine exploded", events[-1][1]["response"]["error"]["message"])
        self.assertEqual(runner.engine.resets, 1)

    def test_input_image_rejected_when_text_only_and_queue_full_returns_503(self):
        state, _, port = self._start_scripted()
        code, _, raw = self._req(
            port,
            "POST",
            "/v1/responses",
            {
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "describe"},
                            {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                        ],
                    }
                ]
            },
        )
        self.assertEqual(code, 400, raw)
        self.assertIn("text content", json.loads(raw.decode("utf-8"))["error"]["message"])

        # Scheduler QueueFull before stream headers -> HTTP 503 + Retry-After
        class _FullScheduledEngine:
            max_ctx = 4096
            pack = None
            supports_visual = False

            def __init__(self, sched, client_gone=None):
                pass

            def set_sampling(self, s):
                return s

            def generate(self, *a, **kw):
                raise ysched.QueueFull("server busy")

            def close(self, *a, **kw):
                pass

        state.sched = object()
        with mock.patch.object(ysched, "ScheduledEngine", _FullScheduledEngine):
            tok = MockTokenizer()
            fmt = MockFormatter(tok, is_gemma4=False)
            state.runner = ChatRunner(MockEngine(tok), fmt, seed0=1)
            code_q, hdrs_q, raw_q = self._req(
                port,
                "POST",
                "/v1/responses",
                {"input": "hi", "reasoning": {"effort": "none"}, "stream": True},
            )
        self.assertEqual(code_q, 503, raw_q)
        self.assertEqual(hdrs_q.get("Retry-After"), str(int(ysched.RETRY_AFTER_S)))

    def test_stateless_multiturn_input_with_output_text_and_reasoning_items(self):
        def run_fn(params, emit, prepared):
            emit("content", "Follow-up ok.")
            return Usage(prompt_tokens=20, completion_tokens=4, finish="stop")

        _, runner, port = self._start_scripted(run_fn)
        tools = [{"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        code, _, raw = self._req(
            port,
            "POST",
            "/v1/responses",
            {
                "store": False,
                "tools": tools,
                "instructions": "Be helpful.",
                "input": [
                    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Look up x"}]},
                    {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need lookup."}]},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Searching."}]},
                    {"type": "function_call", "call_id": "call_stateless", "name": "lookup", "arguments": '{"q":"x"}'},
                    {"type": "function_call_output", "call_id": "call_stateless", "output": [{"type": "input_text", "text": "found"}]},
                ],
            },
        )
        self.assertEqual(code, 200, raw)
        resp = json.loads(raw.decode("utf-8"))
        self.assertEqual(resp["output_text"], "Follow-up ok.")
        msgs = runner.calls[-1].messages
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "tool"])
        self.assertEqual(msgs[2]["content"], "Searching.")
        self.assertEqual(msgs[2]["reasoning_content"], "Need lookup.")
        self.assertEqual(msgs[2]["tool_calls"][0]["function"]["arguments"], {"q": "x"})

    def test_parallel_tool_calls_false_enforced_in_runner_and_http(self):
        tools = [
            {
                "type": "function",
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            }
        ]
        # 1. ChatRunner enforces parallel_tool_calls=False directly against streamed token batches (no leakage, stops at call 1).
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        two_calls_txt = (
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Osaka"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'
        )
        eng = MockEngine(tok, spec_script=tok.encode_chars(two_calls_txt) + [tok.str_to_id["<|im_end|>"]])
        runner = ChatRunner(eng, fmt, seed0=1)
        events = []
        usage = runner.run(
            parse_chat_request(
                {
                    "messages": [{"role": "user", "content": "Weather?"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": tools[0]["parameters"]}}],
                    "parallel_tool_calls": False,
                    "enable_thinking": False,
                    "temperature": 0,
                },
                ServerConfig(port=0),
            ),
            lambda k, v: events.append((k, v)),
        )
        self.assertEqual(usage.finish, "tool_calls")
        self.assertEqual(usage.tool_calls, 1)
        self.assertEqual(events, [("tool_call", {"name": "get_weather", "arguments": {"city": "Osaka"}})])

        # 2. HTTP /v1/responses (non-stream + stream) via real ChatRunner drops second call cleanly and returns completed.
        eng2 = MockEngine(tok, spec_script=tok.encode_chars(two_calls_txt) + [tok.str_to_id["<|im_end|>"]])
        runner2 = ChatRunner(eng2, fmt, seed0=1)
        _, _, port = self._start_scripted(runner_override=runner2)
        for is_stream in (False, True):
            code, _, raw = self._req(
                port,
                "POST",
                "/v1/responses",
                {
                    "input": "Weather?",
                    "tools": tools,
                    "parallel_tool_calls": False,
                    "reasoning": {"effort": "none"},
                    "stream": is_stream,
                    "temperature": 0,
                },
            )
            self.assertEqual(code, 200, raw)
            resp = _parse_responses_sse(raw)[-1][1]["response"] if is_stream else json.loads(raw.decode("utf-8"))
            self.assertEqual(resp["status"], "completed")
            self.assertFalse(resp["parallel_tool_calls"])
            fc_items = [x for x in resp["output"] if x["type"] == "function_call"]
            self.assertEqual(len(fc_items), 1)
            self.assertEqual(json.loads(fc_items[0]["arguments"]), {"city": "Osaka"})
            self.assertEqual(resp["output_text"], "")

        # 3. Oversized store entry reflects store=False honestly and preserves existing small cached entries.
        state2, _, port2 = self._start_scripted(
            lambda params, emit, prepared: (emit("content", "X" * 512), Usage(prompt_tokens=4, completion_tokens=10, finish="stop"))[1]
        )
        state2.response_store = ResponseStore(max_entries=8, max_bytes=2048, max_entry_bytes=300)
        state2.response_store.put({"id": "resp_keep", "output": []}, [{"type": "message", "role": "user", "content": "small"}])
        code_ov, _, raw_ov = self._req(port2, "POST", "/v1/responses", {"input": "hi", "store": True})
        self.assertEqual(code_ov, 200, raw_ov)
        ov = json.loads(raw_ov.decode("utf-8"))
        self.assertFalse(ov["store"])
        self.assertEqual(self._req(port2, "GET", f"/v1/responses/{ov['id']}")[0], 404)
        self.assertEqual(self._req(port2, "GET", "/v1/responses/resp_keep")[0], 200)

    def test_streaming_keepalive_and_prefill_disconnect_cancel(self):
        from yasakani import server as ysrv

        class _SlowPrefillRunner:
            supports_cancel_cb = True

            def __init__(self):
                class _Eng:
                    max_ctx = 4096

                    def __init__(self):
                        self.cancel_event = threading.Event()

                    def cancel(self):
                        self.cancel_event.set()

                    def reset(self):
                        pass

                self.engine = _Eng()
                self.vision = None

            def prepare_checked(self, params):
                return ([1, 2, 3], False)

            def run(self, params, emit, prepared=None, eng=None, cancel_cb=None):
                time.sleep(0.18)
                emit("content", "done")
                return Usage(prompt_tokens=3, completion_tokens=1, finish="stop")

        _, _, port = self._start_scripted(runner_override=_SlowPrefillRunner())
        with mock.patch.object(ysrv, "SSE_KEEPALIVE_INTERVAL_S", 0.05), mock.patch.object(ysrv, "SSE_CANCEL_POLL_S", 0.02):
            code, _, raw = self._req(port, "POST", "/v1/responses", {"input": "hi", "stream": True})
        self.assertEqual(code, 200)
        self.assertIn(b": keepalive\n\n", raw)
        self.assertIn(b"event: response.completed", raw)


@unittest.skipUnless(HAVE_TOK, "set YASAKANI_TEST_MODEL_DIR to a folder with the Qwen3.8 tokenizer files")
class ResponsesRealStubAndVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = support.Stub()
        cls.fmt = ChatFormatter(support.tokenizer_dir())

    def start(self, *, vision=False):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = Path(self.tmp.name)
        self.stub.delay_us(0)
        self.engine = support.open_engine(t / "engine", self.stub, max_ctx=20000)
        self.addCleanup(self.engine.close)
        vp = None
        if vision:
            from tests.test_vision import FakeEncoder, need_pillow

            need_pillow()
            (t / "llama").mkdir()
            for fn in map(_mtmd.lib_name, ("llama", "mtmd", "ggml", "ggml-base")):
                (t / "llama" / fn).write_bytes(b"x")
            for fn in ("mmproj.gguf", "text.gguf"):
                (t / fn).write_bytes(b"GGUF")
            FakeEncoder.GRID[:] = [2, 3]
            FakeEncoder.fail = None
            del FakeEncoder.jobs[:], FakeEncoder.encoded[:]
            patcher = mock.patch.object(_mtmd, "MtmdEncoder", FakeEncoder)
            patcher.start()
            self.addCleanup(patcher.stop)
            self.engine._f = dict(self.engine._f, yskn_set_visual=lambda *a: 0)
            vp = VisionProcessor(mmproj=t / "mmproj.gguf", llama_dir=t / "llama", model=t / "text.gguf", cache=t / "cache")

        self.state = ApiState(ServerConfig(port=0, default_thinking_budget=0))
        self.state.runner = ChatRunner(self.engine, self.fmt, seed0=1, vision=vp)
        self.httpd = bind(self.state)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.addCleanup(lambda: (self.httpd.shutdown(), self.httpd.server_close()))

    def ids(self, text: str):
        return self.fmt.encode(text).tolist()

    def post(self, body: dict):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.addCleanup(c.close)
        c.request("POST", "/v1/responses", body=json.dumps(body), headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}"})
        r = c.getresponse()
        return r.status, r.read()

    def test_qwen38_stub_stream_and_multiturn_tool_call(self):
        self.start()
        call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nOsaka\n</parameter>\n</function>\n</tool_call>"
        self.stub.push(self.ids("Thinking.") + [self.fmt.think_end] + self.ids("\n\n" + call) + [EOS])
        tools = [{"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
        status, raw = self.post({"input": "Weather in Osaka?", "tools": tools, "seed": 7, "stream": True})
        self.assertEqual(status, 200, raw)
        events = _parse_responses_sse(raw)
        self.assertEqual(events[-1][0], "response.completed")
        resp1 = events[-1][1]["response"]
        self.assertEqual(self.stub.opt(self.engine, 13), 7)
        fc = [x for x in resp1["output"] if x["type"] == "function_call"][0]
        self.assertEqual(fc["call_id"], "call_" + hashlib.sha256(b"7:0").hexdigest()[:16])

        # Multi-turn continuation with previous_response_id + reasoning.effort='none'
        self.stub.push(self.ids("Osaka is sunny, 22 C.") + [EOS])
        status2, raw2 = self.post(
            {
                "previous_response_id": resp1["id"],
                "reasoning": {"effort": "none"},
                "tools": tools,
                "input": [{"type": "function_call_output", "call_id": fc["call_id"], "output": "sunny, 22 C"}],
            }
        )
        self.assertEqual(status2, 200, raw2)
        resp2 = json.loads(raw2.decode("utf-8"))
        self.assertEqual(resp2["output_text"], "Osaka is sunny, 22 C.")

        # parallel_tool_calls=False stops after the first tool call on the real Qwen3.8 stub.
        call2 = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
        self.stub.push([self.fmt.think_end] + self.ids("\n\n" + call + "\n" + call2) + [EOS])
        status3, raw3 = self.post(
            {
                "input": "Weather in Osaka and Tokyo?",
                "tools": tools,
                "parallel_tool_calls": False,
                "reasoning": {"effort": "none"},
                "seed": 9,
            }
        )
        self.assertEqual(status3, 200, raw3)
        resp3 = json.loads(raw3.decode("utf-8"))
        self.assertEqual(resp3["status"], "completed")
        self.assertFalse(resp3["parallel_tool_calls"])
        fc3 = [x for x in resp3["output"] if x["type"] == "function_call"]
        self.assertEqual(len(fc3), 1)
        self.assertEqual(json.loads(fc3[0]["arguments"]), {"city": "Osaka"})

    def test_input_image_rejected_when_text_only_and_accepted_with_vision(self):
        from tests.test_vision import png_uri

        uri = png_uri((5, 3))
        req = {
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "describe"}, {"type": "input_image", "image_url": uri}],
                }
            ],
            "max_output_tokens": 8,
            "temperature": 0,
        }

        self.start(vision=False)
        status, raw = self.post(req)
        self.assertEqual(status, 400, raw)
        self.assertIn("text content", json.loads(raw.decode("utf-8"))["error"]["message"])

        self.start(vision=True)
        self.stub.push([self.fmt.think_end] + self.ids("ok") + [EOS])
        status2, raw2 = self.post(req)
        self.assertEqual(status2, 200, raw2)
        d2 = json.loads(raw2.decode("utf-8"))
        self.assertEqual(d2["output_text"], "ok")
        self.assertGreater(d2["usage"]["input_tokens"], 10)

    def test_client_disconnect_cancels_stub(self):
        self.start()
        self.stub.push(self.ids("endless output ") * 3, loop_from=0)
        self.stub.delay_us(1000)
        body = json.dumps({"input": "hi", "stream": True, "max_output_tokens": 100000, "reasoning": {"effort": "none"}, "loop_guard": False}).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        s.sendall(
            (f"POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
             f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body
        )
        got = b""
        while got.count(b"event: response.output_text.delta") < 2:
            chunk = s.recv(4096)
            if not chunk:
                self.fail(f"stream closed before two output_text deltas: {got!r}")
            got += chunk
        s.close()

        t0 = time.time()
        self.stub.push(self.ids("ok") + [EOS])
        status = None
        while time.time() - t0 < 10:
            status, _ = self.post({"input": "again", "max_output_tokens": 20, "reasoning": {"effort": "none"}})
            if status == 200:
                break
        self.assertEqual(status, 200)
        self.assertLess(time.time() - t0, 8)

    def test_parallel_scheduler_with_real_stub(self):
        self.start()
        self.stub.model(self.engine, True, eos_every=40, vocab=64)
        sched = Scheduler(self.engine, 2)
        self.addCleanup(sched.close)
        self.state.sched = sched
        status, raw = self.post({"input": "hi", "reasoning": {"effort": "none"}, "stream": True, "max_output_tokens": 20, "temperature": 0})
        self.assertEqual(status, 200, raw)
        events = _parse_responses_sse(raw)
        self.assertEqual(events[-1][0], "response.completed")
        self.assertGreater(len(events[-1][1]["response"]["output_text"]), 0)


if __name__ == "__main__":
    unittest.main()
