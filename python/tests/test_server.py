# SPDX-License-Identifier: Apache-2.0
import http.client
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import support
from yasakani import cli
from yasakani.chat import ChatRunner, Usage
from yasakani.runtime import EOS_IDS
import hashlib
import os
from unittest import mock
from yasakani._native import YasakaniError
from yasakani.server import (MAX_BODY, ApiState, PrefixCacheIndex, ServerConfig, bind,
                             parse_chat_request, seeded_tool_call_id, timings_json, tool_call_json)
from yasakani.textio import ChatFormatter

EOS = EOS_IDS[0]
HAVE_TOK = support.tokenizer_dir() is not None


class TimingsTests(unittest.TestCase):
    LAYOUT = ["cache_n", "prompt_n", "prompt_ms", "prompt_per_token_ms", "prompt_per_second",
              "predicted_n", "predicted_ms", "predicted_per_token_ms", "predicted_per_second"]   # the llama.cpp server's fields

    def test_llama_cpp_layout(self):
        t = timings_json(Usage(prompt_tokens=120, cached_tokens=20, completion_tokens=50, passes=10, prefill_ms=200.0, prompt_ms=200.0,
                               gen_ms=250.0, draft_n=60, draft_n_accepted=39))
        self.assertEqual(list(t), self.LAYOUT + ["draft_n", "draft_n_accepted"])
        self.assertEqual((t["cache_n"], t["prompt_n"], t["prompt_ms"], t["prompt_per_token_ms"], t["prompt_per_second"]),
                         (20, 100, 200.0, 2.0, 500.0))
        self.assertEqual((t["predicted_n"], t["predicted_ms"], t["predicted_per_token_ms"], t["predicted_per_second"]), (50, 250.0, 5.0, 200.0))
        self.assertEqual((t["draft_n"], t["draft_n_accepted"]), (60, 39))

    def test_later_readings_count_as_generation(self):
        # a second stage (thinking budget, loop guard) reads its prompt again: that time comes after the first token
        t = timings_json(Usage(prompt_tokens=100, completion_tokens=40, prefill_ms=130.0, prompt_ms=100.0, gen_ms=170.0))
        self.assertEqual((t["prompt_ms"], t["predicted_ms"], t["predicted_per_token_ms"]), (100.0, 200.0, 5.0))
        self.assertEqual(list(t), self.LAYOUT)                                  # no look-ahead counts when nothing was proposed

    def test_no_time_measured(self):
        t = timings_json(Usage(prompt_tokens=5, cached_tokens=5))            # everything from the cache, nothing generated
        self.assertEqual((t["prompt_n"], t["prompt_per_token_ms"], t["prompt_per_second"]), (0, 0.0, 0.0))
        self.assertEqual((t["predicted_n"], t["predicted_per_token_ms"], t["predicted_per_second"]), (0, 0.0, 0.0))


@unittest.skipUnless(HAVE_TOK, "set YASAKANI_TEST_MODEL_DIR to a folder with the Qwen3.8 tokenizer files")
class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = support.Stub()
        cls.fmt = ChatFormatter(support.tokenizer_dir())

    def start(self, **cfg_kw):
        self.tmp = tempfile.TemporaryDirectory()
        self.stub.delay_us(0)
        self.engine = support.open_engine(Path(self.tmp.name), self.stub, max_ctx=20000)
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

    def ids(self, text):
        return self.fmt.encode(text).tolist()

    def request(self, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        self.addCleanup(c.close)
        h = {"Host": host or "127.0.0.1:%d" % self.port}
        if body is not None:
            h["Content-Type"] = "application/json"
            body = json.dumps(body)
        h.update(headers or {})
        c.request(method, path, body=body, headers=h)
        return c, c.getresponse()

    def chat(self, **body):
        body.setdefault("messages", [{"role": "user", "content": "hi"}])
        c, r = self.request("POST", "/v1/chat/completions", body)
        data = r.read()
        c.close()
        return r.status, json.loads(data)

    def test_health_and_models(self):
        self.start()
        c, r = self.request("GET", "/health")
        self.assertEqual(r.status, 200)
        self.assertEqual(json.loads(r.read())["status"], "ok")
        c, r = self.request("GET", "/v1/models")
        self.assertEqual(json.loads(r.read())["data"][0]["id"], "qwen3.8-27b")
        self.assertEqual(r.getheader("X-Frame-Options"), "DENY")
        c, r = self.request("GET", "/nope")
        self.assertEqual(r.status, 404)

    def test_loading_state(self):
        self.start()
        self.state.runner = None
        c, r = self.request("GET", "/health")
        self.assertEqual((r.status, json.loads(r.read())["status"]), (503, "loading"))
        status, body = self.chat()
        self.assertEqual(status, 503)

    def test_completion(self):
        self.start()
        self.stub.push(self.ids("Thinking it over.") + [self.fmt.think_end] + self.ids("\n\nThe answer is 4.") + [EOS])
        status, d = self.chat(max_tokens=200, seed=5)
        self.assertEqual(status, 200)
        m = d["choices"][0]["message"]
        self.assertEqual((m["content"], m["reasoning_content"]), ("The answer is 4.", "Thinking it over."))
        self.assertEqual(d["choices"][0]["finish_reason"], "stop")
        u = d["usage"]
        self.assertEqual(u["total_tokens"], u["prompt_tokens"] + u["completion_tokens"])
        self.assertEqual(u["prompt_tokens_details"]["cached_tokens"], 0)
        t = d["timings"]
        self.assertEqual((t["prompt_n"], t["predicted_n"]), (u["prompt_tokens"], u["completion_tokens"]))
        # the stub proposes 4 tokens per pass after the prompt pass and confirms all but the last token it writes in a pass
        passes = t["draft_n"] // 4
        self.assertEqual((t["draft_n"] % 4, t["draft_n_accepted"]), (0, u["completion_tokens"] - 1 - passes))
        self.assertEqual(self.stub.opt(self.engine, 13), 5)

    def test_streaming(self):
        self.start()
        self.stub.push(self.ids("Let me see.") + [self.fmt.think_end] + self.ids("\n\nHello, world.") + [EOS])
        self.stub.delay_us(2000)
        c, r = self.request("POST", "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "hi"}], "stream": True, "stream_options": {"include_usage": True}})
        self.assertEqual(r.status, 200)
        self.assertIn("text/event-stream", r.getheader("Content-Type"))
        raw = r.read().decode("utf-8")
        events = [e[len("data: "):] for e in raw.split("\n\n") if e.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        objs = [json.loads(e) for e in events[:-1]]
        self.assertEqual(objs[0]["choices"][0]["delta"], {"role": "assistant"})
        reasoning = "".join(o["choices"][0]["delta"].get("reasoning_content", "") for o in objs if o["choices"])
        content = "".join(o["choices"][0]["delta"].get("content", "") for o in objs if o["choices"])
        self.assertEqual((reasoning, content), ("Let me see.", "Hello, world."))
        finals = [o for o in objs if o["choices"] and o["choices"][0]["finish_reason"]]
        self.assertEqual(finals[0]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(objs[-1]["choices"], [])
        self.assertEqual(objs[-1]["usage"]["completion_tokens"] > 0, True)
        self.assertEqual(objs[-1]["timings"]["predicted_n"], objs[-1]["usage"]["completion_tokens"])
        self.assertEqual([o for o in objs[:-1] if "timings" in o], [])          # only the last chunk carries them

    def test_streaming_without_usage_has_timings_in_the_last_chunk(self):
        self.start()
        self.stub.push(self.ids("Let me see.") + [self.fmt.think_end] + self.ids("\n\nHello, world.") + [EOS])
        c, r = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        raw = r.read().decode("utf-8")
        objs = [json.loads(e[len("data: "):]) for e in raw.split("\n\n") if e.startswith("data: ") and not e.endswith("[DONE]")]
        self.assertEqual(objs[-1]["choices"][0]["finish_reason"], "stop")    # as the llama.cpp server: the finish chunk, no usage chunk
        self.assertNotIn("usage", objs[-1])
        self.assertGreater(objs[-1]["timings"]["predicted_n"], 0)
        self.assertEqual([o for o in objs[:-1] if "timings" in o], [])

    def test_stream_has_one_chunk_per_token(self):
        self.start()
        text = "The quick brown fox jumps over the lazy dog, again and again."
        answer = self.ids(text)
        self.stub.push([self.fmt.think_end] + answer + [EOS])        # the stub writes one to four ids per pass
        self.stub.delay_us(3000)
        c, r = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        raw = r.read().decode("utf-8")
        objs = [json.loads(e[len("data: "):]) for e in raw.split("\n\n") if e.startswith("data: ") and not e.endswith("[DONE]")]
        pieces = [o["choices"][0]["delta"]["content"] for o in objs if o["choices"] and o["choices"][0]["delta"].get("content")]
        self.assertEqual("".join(pieces), text)
        self.assertEqual(len(pieces), len(answer))                   # a client that counts chunks counts tokens

    def test_rejections(self):
        self.start()
        for body, text in (({"messages": []}, "messages"), ({"messages": [{"role": "user", "content": "x"}], "tools": [{"type": "function"}]}, "tools"),
                           ({"messages": [{"role": "user", "content": "x"}], "n": 2}, "n must"),
                           ({"messages": [{"role": "user", "content": "x"}], "temperature": 5}, "temperature"),
                           ({"messages": [{"role": "user", "content": "x"}], "stop": ["a"] * 5}, "stop"),
                           ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "text content")):
            status, d = self.chat(**body)
            self.assertEqual(status, 400, body)
            self.assertIn(text, d["error"]["message"])
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        c.request("POST", "/v1/chat/completions", body=b"", headers={"Content-Length": str(MAX_BODY + 1), "Host": "127.0.0.1:%d" % self.port})
        self.assertEqual(c.getresponse().status, 413)                # refused from the header alone (the body is never read)
        c.close()

    def test_bad_json(self):
        self.start()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        c.request("POST", "/v1/chat/completions", body=b"{not json", headers={"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 400)
        c.close()

    def test_host_and_origin_checks(self):
        self.start()
        c, r = self.request("GET", "/health", host="evil.example:%d" % self.port)
        self.assertEqual(r.status, 403)
        c, r = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
                            {"Origin": "http://evil.example"})
        self.assertEqual(r.status, 403)
        c, r = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
                            {"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(r.status, 403)

    def test_api_key(self):
        self.start(api_key="s3cret")
        self.stub.push([1000, EOS])
        status, d = self.chat()
        self.assertEqual(status, 401)
        c, r = self.request("GET", "/v1/models")
        self.assertEqual(r.status, 401)
        c, r = self.request("GET", "/health")                    # health needs no key
        self.assertEqual(r.status, 200)
        c, r = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
                            {"Authorization": "Bearer s3cret"})
        self.assertEqual(r.status, 200)
        r.read()

    def test_engine_failure_is_a_500(self):
        self.start()
        # a prompt whose first id is 7 makes the stub fail; render by raw messages is not possible, so fail via the runner
        orig = self.state.runner.engine.generate

        def failing(*a, **k):
            from yasakani._native import YasakaniError
            raise YasakaniError("CUDA error: something")
        self.state.runner.engine.generate = failing
        status, d = self.chat()
        self.assertEqual(status, 500)
        self.assertIn("CUDA error", d["error"]["message"])
        self.state.runner.engine.generate = orig

    def test_client_disconnect_stops_the_engine(self):
        self.start()
        self.stub.push(self.ids("endless text goes on ") * 3, loop_from=0)
        self.stub.delay_us(1000)
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 1_000_000,
                           "chat_template_kwargs": {"enable_thinking": False}, "loop_guard": False}).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:%d\r\nContent-Type: application/json\r\n"
                  b"Content-Length: %d\r\n\r\n" % (self.port, len(body)) + body)
        got = b""
        while got.count(b"data: ") < 3:                         # headers, the role chunk and some text
            got += s.recv(4096)
        s.close()                                              # the client goes away mid-stream
        t0 = time.time()
        self.stub.push([1000, EOS])
        status = None
        while time.time() - t0 < 10:
            c2, r2 = self.request("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "again"}], "max_tokens": 20})
            status = r2.status
            r2.read()
            c2.close()
            if status == 200:
                break
        self.assertEqual(status, 200)                           # the engine was cancelled and the lock released
        self.assertLess(time.time() - t0, 8)


class MetricsAndPrefixCacheTests(unittest.TestCase):
    """0.5.2: Host-RAM LRU prefix cache metadata, GET /metrics Prometheus endpoint, and GET /health telemetry."""

    def _start_mock_server(self, *, api_key=None, prefix_cache_mb=512):
        class _FakeEngine:
            max_ctx = 4096

        class _FakeRunner:
            engine = _FakeEngine()
            vision = None

            def prepare_checked(self, params):
                # Deterministic synthetic token sequence per conversation length so multi-turn prompts share a prefix.
                ids = []
                for m in params.messages:
                    role_id = {"system": 1, "user": 2, "assistant": 3, "tool": 4}.get(m["role"], 9)
                    ids.append(role_id)
                    for ch in str(m.get("content") or ""):
                        ids.append(100 + (ord(ch) % 200))
                return ids, False

            def run(self, params, emit, prepared=None, eng=None):
                prompt_ids, _ = prepared
                emit("content", "ok")
                return Usage(
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=4,
                    reasoning_tokens=1,
                    cached_tokens=max(0, len(prompt_ids) - 5),
                    finish="stop",
                    passes=2,
                    prefill_ms=12.5,
                    gen_ms=25.0,
                    prompt_ms=12.5,
                    draft_n=10,
                    draft_n_accepted=7,
                )

        cfg = ServerConfig(port=0, api_key=api_key, prefix_cache_mb=prefix_cache_mb)
        state = ApiState(cfg)
        state.version = "0.5.2"
        state.runner = _FakeRunner()
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
        th.start()

        def cleanup():
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=3)

        self.addCleanup(cleanup)
        return state, port

    def _req(self, port, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(c.close)
        h = {"Host": host or ("127.0.0.1:%d" % port)}
        raw = None
        if body is not None:
            h["Content-Type"] = "application/json"
            raw = json.dumps(body).encode("utf-8")
        h.update(headers or {})
        c.request(method, path, body=raw, headers=h)
        r = c.getresponse()
        data = r.read()
        return r.status, dict(r.getheaders()), data

    def test_prefix_cache_lru_multiturn_and_eviction(self):
        pc = PrefixCacheIndex(max_mb=1)
        # Turn 1 of conversation A
        self.assertEqual(pc.record([1, 2, 3, 4, 5]), 0)
        self.assertEqual(pc.snapshot()["prefix_cache_entries"], 1)
        self.assertEqual(pc.snapshot()["prefix_cache_hits_total"], 0)
        # Turn 2 of conversation A extends Turn 1 in-place
        self.assertEqual(pc.record([1, 2, 3, 4, 5, 6, 7, 8]), 5)
        self.assertEqual(pc.snapshot()["prefix_cache_entries"], 1)
        self.assertEqual(pc.snapshot()["prefix_cache_hits_total"], 1)
        # Interleaved conversation B shares system prefix [1, 2] and keeps both sessions
        self.assertEqual(pc.record([1, 2, 99, 100]), 2)
        self.assertEqual(pc.snapshot()["prefix_cache_entries"], 2)
        self.assertEqual(pc.snapshot()["prefix_cache_hits_total"], 2)
        # Turn 3 of conversation A still hits A's 8-token prefix
        self.assertEqual(pc.record([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 8)
        self.assertEqual(pc.snapshot()["prefix_cache_entries"], 2)
        self.assertEqual(pc.snapshot()["prefix_cache_hits_total"], 3)

        # Tiny byte budget enforces LRU eviction
        tiny = PrefixCacheIndex(max_mb=0)
        tiny.max_bytes = 32  # room for at most 8 int32 tokens total
        tiny.record([10, 11, 12, 13])     # 16 bytes
        tiny.record([20, 21, 22, 23])     # 16 bytes -> 32 bytes total
        self.assertEqual(tiny.snapshot()["prefix_cache_entries"], 2)
        tiny.record([30, 31, 32, 33])     # evicts [10..13]
        snap = tiny.snapshot()
        self.assertEqual(snap["prefix_cache_entries"], 2)
        self.assertLessEqual(snap["prefix_cache_bytes"], 32)
        self.assertEqual(tiny.record([10, 11, 12, 13]), 0)  # evicted

        # max_mb=0 disables tracking cleanly
        off = PrefixCacheIndex(max_mb=0)
        self.assertEqual(off.record([1, 2, 3]), 0)
        self.assertEqual(off.snapshot()["prefix_cache_entries"], 0)

    def test_metrics_endpoint_health_telemetry_and_security(self):
        state, port = self._start_mock_server(api_key="topsecret")

        # Host check (403) and API key check (401) on /metrics
        code, _, _ = self._req(port, "GET", "/metrics", host="evil.example:%d" % port)
        self.assertEqual(code, 403)
        code, _, _ = self._req(port, "GET", "/metrics")
        self.assertEqual(code, 401)

        auth = {"Authorization": "Bearer topsecret"}
        # Turn 1 + Turn 2 + an invalid request (400)
        c1, _, _ = self._req(port, "POST", "/v1/chat/completions",
                             {"messages": [{"role": "user", "content": "hello"}]}, headers=auth)
        self.assertEqual(c1, 200)
        c2, _, _ = self._req(port, "POST", "/v1/chat/completions",
                             {"messages": [{"role": "user", "content": "hello"},
                                           {"role": "assistant", "content": "ok"},
                                           {"role": "user", "content": "next"}]}, headers=auth)
        self.assertEqual(c2, 200)
        c3, _, _ = self._req(port, "POST", "/v1/chat/completions",
                             {"messages": [{"role": "user", "content": "x"}], "response_format": {"type": "xml"}}, headers=auth)
        self.assertEqual(c3, 400)

        # GET /metrics returns standard Prometheus 0.0.4 exposition text
        code, hdrs, raw = self._req(port, "GET", "/metrics", headers=auth)
        self.assertEqual(code, 200)
        ctype = hdrs.get("Content-Type", "")
        self.assertIn("text/plain", ctype)
        self.assertIn("version=0.0.4", ctype)
        text = raw.decode("utf-8")
        for line in (
            "yasakani_requests_total 3",
            "yasakani_requests_error_total 1",
            "yasakani_requests_inflight 0",
            "yasakani_completion_tokens_total 8",
            "yasakani_reasoning_tokens_total 2",
            "yasakani_draft_proposed_total 20",
            "yasakani_draft_accepted_total 14",
            "yasakani_prefix_cache_entries 1",
            "yasakani_prefix_cache_hits_total 1",
        ):
            self.assertIn(line, text)
        self.assertIn("yasakani_prefill_seconds_total 0.025000", text)
        self.assertIn("yasakani_generation_seconds_total 0.050000", text)

        # GET /health needs no API key and exposes compact telemetry counters
        code, _, hraw = self._req(port, "GET", "/health")
        self.assertEqual(code, 200)
        h = json.loads(hraw.decode("utf-8"))
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["requests_total"], 3)
        self.assertGreater(h["cached_tokens_total"], 0)
        self.assertAlmostEqual(h["draft_accept_rate"], 0.7)

    def test_cli_prefix_cache_mb_option(self):
        p = cli.build_parser()
        self.assertEqual(p.parse_args(["serve"]).prefix_cache_mb, 512)
        self.assertEqual(p.parse_args(["serve", "--prefix-cache-mb", "1024"]).prefix_cache_mb, 1024)
        self.assertEqual(p.parse_args(["serve", "--prefix-cache-mb", "0"]).prefix_cache_mb, 0)

    def test_inkling2_tools_three_tuple_prepared_nonstream_and_stream(self):
        """Regression test (v0.6.1): Ink2Runner.prepare() returns a 3-tuple (ids, start, plan) when tools are set.
        Both non-streaming and streaming /v1/chat/completions must return HTTP 200 (never 500)."""
        class _FakeInk2Engine:
            max_ctx = 4096

        class _FakeInk2Runner:
            engine = _FakeInk2Engine()
            vision = None

            def prepare_checked(self, params):
                ids = [10, 20, 30, 40]
                if params.tools:
                    return ids, "free", dict(call=None, ban_first=[], trie=None)
                return ids, False

            def run(self, params, emit, prepared=None, eng=None):
                prompt_ids = prepared[0]
                if params.tools:
                    emit("tool_call", {"name": params.tools[0]["function"]["name"], "arguments": {"q": "tokyo"}})
                    return Usage(prompt_tokens=len(prompt_ids), completion_tokens=6, finish="tool_calls", tool_calls=1)
                emit("content", "plain")
                return Usage(prompt_tokens=len(prompt_ids), completion_tokens=2, finish="stop")

        cfg = ServerConfig(port=0, hf_inkling2=True)
        state = ApiState(cfg)
        state.version = "0.6.1"
        state.runner = _FakeInk2Runner()
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3)))

        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        # Non-streaming with tools -> HTTP 200 + tool_calls + prefix cache recorded
        code, _, raw = self._req(port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": tools,
            "stream": False,
        })
        self.assertEqual(code, 200, raw.decode("utf-8", "replace"))
        body = json.loads(raw.decode("utf-8"))
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(body["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(state.prefix_cache.snapshot()["prefix_cache_entries"], 1)

        # Streaming with tools -> HTTP 200 + tool_calls delta + [DONE] (no server_error)
        code, _, raw = self._req(port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "weather?"}],
            "tools": tools,
            "stream": True,
        })
        self.assertEqual(code, 200, raw.decode("utf-8", "replace"))
        text = raw.decode("utf-8")
        self.assertNotIn("server_error", text)
        self.assertIn("get_weather", text)
        self.assertIn("data: [DONE]", text)
        self.assertEqual(state.prefix_cache.snapshot()["prefix_cache_hits_total"], 1)


class ServerHttpFramingAndValidationTests(unittest.TestCase):
    """v0.6.3 regressions (H-6, H-7, C-3): MAX_BODY=64 MiB, chunked POST, drain before 401, input validation, reset on error."""

    def _start_server(self, *, api_key=None, fail_on_run=False):
        class _TrackEngine:
            max_ctx = 4096

            def __init__(self):
                self.resets = 0

            def reset(self):
                self.resets += 1

        class _TrackRunner:
            def __init__(self):
                self.engine = _TrackEngine()
                self.vision = None
                self.last_params = None

            def prepare_checked(self, params):
                self.last_params = params
                return [1, 2, 3], False

            def run(self, params, emit, prepared=None, eng=None):
                self.last_params = params
                if fail_on_run:
                    raise RuntimeError("boom mid-generation")
                emit("content", "ok")
                return Usage(prompt_tokens=3, completion_tokens=2, finish="stop")

        cfg = ServerConfig(port=0, api_key=api_key, default_max_tokens=32768)
        state = ApiState(cfg)
        state.version = "0.6.3"
        runner = _TrackRunner()
        state.runner = runner
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.02), daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3)))
        return state, runner, port

    def _raw_exchange(self, sock: socket.socket, payload: bytes) -> bytes:
        sock.sendall(payload)
        buf = b""
        while b"\r\n\r\n" not in buf:
            part = sock.recv(4096)
            if not part:
                break
            buf += part
        head, _, rest = buf.partition(b"\r\n\r\n")
        cl = 0
        for line in head.split(b"\r\n")[1:]:
            if line.lower().startswith(b"content-length:"):
                cl = int(line.split(b":", 1)[1].strip())
        while len(rest) < cl:
            part = sock.recv(4096)
            if not part:
                break
            rest += part
        return head + b"\r\n\r\n" + rest

    def test_max_body_64_mib_and_parse_validation(self):
        self.assertEqual(MAX_BODY, 64 * 1024 * 1024)
        cfg = ServerConfig(port=0, default_max_tokens=32768)

        # max_completion_tokens: null falls back to max_tokens; thinking_budget: null falls back to chat_template_kwargs
        p = parse_chat_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": None,
                "max_tokens": 77,
                "thinking_budget": None,
                "chat_template_kwargs": {"thinking_budget": 123},
            },
            cfg,
        )
        self.assertEqual(p.max_tokens, 77)
        self.assertEqual(p.thinking_budget, 123)
        self.assertNotIn("thinking_budget", p.template_kwargs)

        # NaN / Inf / bool rejected in _num -> RequestError (HTTP 400)
        from yasakani.chat import RequestError
        for bad_body in (
            {"messages": [{"role": "user", "content": "hi"}], "temperature": float("nan")},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": float("inf")},
            {"messages": [{"role": "user", "content": "hi"}], "top_p": float("-inf")},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": True},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": ["not", "a", "dict"]},
            {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "nope"},
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": ["high"]},
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": {"level": "high"}},
            {"messages": [{"role": "user", "content": "hi"}], "stream_options": ["include_usage"]},
            {"messages": [{"role": "user", "content": "hi"}], "stream_options": True},
        ):
            with self.assertRaises(RequestError, msg=f"should reject {bad_body!r}"):
                parse_chat_request(bad_body, cfg)

    def test_chunked_post_keepalive_malformed_and_oversize(self):
        _, _, port = self._start_server()
        body = json.dumps({"messages": [{"role": "user", "content": "chunked"}]}).encode("utf-8")
        p1, p2 = body[:11], body[11:]
        req1 = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n\r\n"
        ).encode("ascii") + (
            f"{len(p1):x}\r\n".encode("ascii") + p1 + b"\r\n"
            + f"{len(p2):x}\r\n".encode("ascii") + p2 + b"\r\n"
            + b"0\r\n\r\n"
        )
        req2 = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("ascii") + body

        # Keep-alive: chunked request followed by Content-Length request on the SAME socket
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            r1 = self._raw_exchange(s, req1)
            self.assertTrue(r1.startswith(b"HTTP/1.1 200"), r1[:200])
            r2 = self._raw_exchange(s, req2)
            self.assertTrue(r2.startswith(b"HTTP/1.1 200"), r2[:200])

        # Oversize chunked body (> MAX_BODY) -> 413 + Connection: close
        oversize = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Transfer-Encoding: chunked\r\n\r\n"
            f"{MAX_BODY + 1:x}\r\n"
        ).encode("ascii")
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            r_big = self._raw_exchange(s, oversize)
            self.assertTrue(r_big.startswith(b"HTTP/1.1 413"), r_big[:200])
            self.assertIn(b"Connection: close", r_big)

        # Malformed chunked size -> 400 + Connection: close
        bad_chunk = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Transfer-Encoding: chunked\r\n\r\n"
            f"ZZZZ\r\n"
        ).encode("ascii")
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            r_bad = self._raw_exchange(s, bad_chunk)
            self.assertTrue(r_bad.startswith(b"HTTP/1.1 400"), r_bad[:200])
            self.assertIn(b"Connection: close", r_bad)

    def test_unauthorized_drains_before_401_and_invalid_utf8_returns_400(self):
        _, _, port = self._start_server(api_key="mykey")
        body = json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode("utf-8")

        # Keep-alive: unauthorized POST with body is drained before 401, so next request on same socket gets 200!
        unauth = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("ascii") + body
        authed = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Authorization: Bearer mykey\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode("ascii") + body
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            r1 = self._raw_exchange(s, unauth)
            self.assertTrue(r1.startswith(b"HTTP/1.1 401"), r1[:200])
            r2 = self._raw_exchange(s, authed)
            self.assertTrue(r2.startswith(b"HTTP/1.1 200"), r2[:200])

        # Unauthorized chunked POST sets Connection: close so framing is never corrupted
        unauth_chunked = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        ).encode("ascii")
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            rc = self._raw_exchange(s, unauth_chunked)
            self.assertTrue(rc.startswith(b"HTTP/1.1 401"), rc[:200])
            self.assertIn(b"Connection: close", rc)

        # Invalid UTF-8 bytes -> HTTP 400 (never 500 UnicodeDecodeError)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(c.close)
        c.request(
            "POST",
            "/v1/chat/completions",
            body=b"\xff\xfe\xfd",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Authorization": "Bearer mykey",
                "Content-Type": "application/json",
            },
        )
        r_utf = c.getresponse()
        self.assertEqual(r_utf.status, 400)
        r_utf.read()

    def test_mid_generation_error_resets_single_request_engine(self):
        _, runner, port = self._start_server(fail_on_run=True)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(c.close)
        body = json.dumps({"messages": [{"role": "user", "content": "boom"}]}).encode("utf-8")
        c.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
        )
        r = c.getresponse()
        self.assertEqual(r.status, 500)
        r.read()
        self.assertEqual(runner.engine.resets, 1)



class DeterministicSeedAndToolCallIdTests(unittest.TestCase):
    """Fixed --seed default on serve + deterministic SHA-256 seeded tool-call IDs."""

    def _start_tool_server(self, *, default_seed=None):
        class _ToolEngine:
            max_ctx = 4096

            def reset(self):
                pass

        class _ToolRunner:
            def __init__(self):
                self.engine = _ToolEngine()
                self.vision = None
                self.seen_seeds = []
                self._next = 1

            def prepare_checked(self, params):
                return [1, 2, 3], False

            def run(self, params, emit, prepared=None, eng=None):
                effective_seed = params.seed
                if effective_seed is None:
                    effective_seed = self._next
                    self._next += 1
                self.seen_seeds.append((params.seed, effective_seed))
                emit("tool_call", {"name": "alpha", "arguments": {"x": 1}})
                emit("tool_call", {"name": "beta", "arguments": {"y": 2}})
                return Usage(prompt_tokens=3, completion_tokens=8, finish="tool_calls", tool_calls=2)

        cfg = ServerConfig(port=0, default_max_tokens=256, default_seed=default_seed)
        state = ApiState(cfg)
        state.version = "0.6.5"
        runner = _ToolRunner()
        state.runner = runner
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.02), daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3)))
        return runner, port

    def _post(self, port: int, payload: dict):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(c.close)
        c.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"},
        )
        r = c.getresponse()
        return r.status, r.read()

    def test_tool_call_json_seeded_and_unseeded(self):
        c0 = {"name": "get_weather", "arguments": {"city": "Taipei"}}
        want_42_0 = "call_" + hashlib.sha256(b"42:0").hexdigest()[:16]
        want_42_1 = "call_" + hashlib.sha256(b"42:1").hexdigest()[:16]
        want_0_0 = "call_" + hashlib.sha256(b"0:0").hexdigest()[:16]

        self.assertEqual(seeded_tool_call_id(42, 0), want_42_0)
        self.assertEqual(tool_call_json(c0, 0, seed=42), {
            "index": 0,
            "id": want_42_0,
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Taipei"}'},
        })
        self.assertEqual(tool_call_json(c0, seed=42, call_index=1), {
            "id": want_42_1,
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Taipei"}'},
        })
        # seed=0 is a valid fixed seed (not treated as falsy)
        self.assertEqual(tool_call_json(c0, 0, seed=0)["id"], want_0_0)
        # unseeded falls back to random uuid4 (24 hex chars)
        u1 = tool_call_json(c0)["id"]
        u2 = tool_call_json(c0)["id"]
        self.assertRegex(u1, r"^call_[0-9a-f]{24}$")
        self.assertNotEqual(u1, u2)

    def test_http_fixed_server_seed_and_explicit_seed_replay(self):
        tools = [
            {"type": "function", "function": {"name": "alpha", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "beta", "parameters": {"type": "object"}}},
        ]
        # 1. Server started with default_seed=42: requests omitting "seed" replay identically (stream & non-stream)
        runner, port = self._start_tool_server(default_seed=42)
        want_0 = "call_" + hashlib.sha256(b"42:0").hexdigest()[:16]
        want_1 = "call_" + hashlib.sha256(b"42:1").hexdigest()[:16]

        for _ in range(2):
            code, raw = self._post(port, {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "stream": False})
            self.assertEqual(code, 200)
            tcs = json.loads(raw)["choices"][0]["message"]["tool_calls"]
            self.assertEqual([t["id"] for t in tcs], [want_0, want_1])
            self.assertNotIn("index", tcs[0])

        code, raw = self._post(port, {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "stream": True})
        self.assertEqual(code, 200)
        stream_ids = []
        for line in raw.decode("utf-8").splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                ev = json.loads(line[6:])
                delta = ev["choices"][0]["delta"] if ev.get("choices") else {}
                if "tool_calls" in delta:
                    stream_ids.append(delta["tool_calls"][0]["id"])
        self.assertEqual(stream_ids, [want_0, want_1])

        # Explicit request seed overrides server default_seed
        code, raw = self._post(port, {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "seed": 99})
        self.assertEqual(code, 200)
        tcs_99 = json.loads(raw)["choices"][0]["message"]["tool_calls"]
        self.assertEqual([t["id"] for t in tcs_99], [
            "call_" + hashlib.sha256(b"99:0").hexdigest()[:16],
            "call_" + hashlib.sha256(b"99:1").hexdigest()[:16],
        ])
        self.assertEqual(runner.seen_seeds, [(42, 42), (42, 42), (42, 42), (99, 99)])

        # 2. Unseeded server: omitted seed uses random uuid4 IDs + auto-increment seed0; explicit seed is deterministic
        runner2, port2 = self._start_tool_server(default_seed=None)
        _, r_u1 = self._post(port2, {"messages": [{"role": "user", "content": "hi"}], "tools": tools})
        _, r_u2 = self._post(port2, {"messages": [{"role": "user", "content": "hi"}], "tools": tools})
        ids_u1 = [t["id"] for t in json.loads(r_u1)["choices"][0]["message"]["tool_calls"]]
        ids_u2 = [t["id"] for t in json.loads(r_u2)["choices"][0]["message"]["tool_calls"]]
        self.assertNotEqual(ids_u1, ids_u2)
        self.assertRegex(ids_u1[0], r"^call_[0-9a-f]{24}$")

        _, r_s1 = self._post(port2, {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "seed": 7})
        _, r_s2 = self._post(port2, {"messages": [{"role": "user", "content": "hi"}], "tools": tools, "seed": 7})
        ids_s1 = [t["id"] for t in json.loads(r_s1)["choices"][0]["message"]["tool_calls"]]
        ids_s2 = [t["id"] for t in json.loads(r_s2)["choices"][0]["message"]["tool_calls"]]
        self.assertEqual(ids_s1, ids_s2)
        self.assertEqual(ids_s1[0], "call_" + hashlib.sha256(b"7:0").hexdigest()[:16])
        self.assertEqual(runner2.seen_seeds, [(None, 1), (None, 2), (7, 7), (7, 7)])

    def test_cli_serve_seed_flag_and_env(self):
        ap = cli.build_parser()
        args = ap.parse_args(["serve", "--seed", "42", "--seed0", "9"])
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.seed0, 9)
        self.assertEqual(cli._serve_default_seed(args), 42)

        args_none = ap.parse_args(["serve"])
        with mock.patch.dict(os.environ, {"YASAKANI_SEED": "123"}, clear=False):
            self.assertEqual(cli._serve_default_seed(args_none), 123)
        with mock.patch.dict(os.environ, {"YASAKANI_SEED": "bad"}, clear=False):
            with self.assertRaisesRegex(YasakaniError, "YASAKANI_SEED"):
                cli._serve_default_seed(args_none)

    def test_health_reset_cast_auth_exact_query_and_nonblocking_snapshot(self):
        class _BlockingCastEngine:
            def __init__(self):
                self._lock = threading.Lock()
                self.resets = 0
                self.blocking_calls = 0

            def steer_count(self):
                self.blocking_calls += 1
                return 1

            def steer_stats(self):
                self.blocking_calls += 1
                return (3, 10)

            def steer_stats_snapshot(self):
                if not self._lock.acquire(blocking=False):
                    return (1, 3, 10)
                try:
                    return (1, 3, 10)
                finally:
                    self._lock.release()

            def steer_reset_stats(self):
                self.resets += 1

        class _FakeRunner:
            def __init__(self, eng):
                self.engine = eng
                self.vision = None

        eng = _BlockingCastEngine()
        cfg = ServerConfig(port=0, api_key="topsecret")
        state = ApiState(cfg)
        state.version = "0.6.9"
        state.runner = _FakeRunner(eng)
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
        th.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), th.join(timeout=3)))

        def _get(path, hdrs=None):
            import http.client
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", path, headers=hdrs or {})
            resp = conn.getresponse()
            data = resp.read()
            conn.close()
            return resp.status, data

        # Unauthenticated /health still reads non-blocking cached stats even when inference lock is held.
        with eng._lock:
            code, raw = _get("/health")
        self.assertEqual(code, 200)
        body = json.loads(raw.decode("utf-8"))
        self.assertEqual((body["cast_fired"], body["cast_total"]), (3, 10))
        self.assertEqual(eng.blocking_calls, 0)

        # Substring lookalikes must NOT reset counters (nor trigger auth).
        for path in ("/health?reset_cast=10", "/health?not_reset_cast=1"):
            code, _ = _get(path)
            self.assertEqual(code, 200)
        self.assertEqual(eng.resets, 0)

        # Exact ?reset_cast=1 enforces cross-site checks and API key auth before resetting.
        code, _ = _get("/health?reset_cast=1")
        self.assertEqual(code, 401)
        self.assertEqual(eng.resets, 0)

        code, _ = _get(
            "/health?reset_cast=1",
            hdrs={"Authorization": "Bearer topsecret", "Origin": "https://evil.example"},
        )
        self.assertEqual(code, 403)
        self.assertEqual(eng.resets, 0)

        code, _ = _get(
            "/health?reset_cast=1",
            hdrs={"Authorization": "Bearer topsecret"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(eng.resets, 1)

if __name__ == "__main__":
    unittest.main()
