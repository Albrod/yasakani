# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only: a request whose client went away must not cost the conversation that the engine holds (one request at a time).

With the conversation cache the engine holds another client's conversation between requests.  A request whose client left while
it waited for the engine (or whose answer headers cannot go out) must not touch the engine at all: no run, no reset.  A request
that is cut once it runs still resets the engine as before (the Qwen4 cache saved the conversation held before it already).
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

PKG_PYTHON = Path(__file__).resolve().parent.parent
if str(PKG_PYTHON) not in sys.path:
    sys.path.insert(0, str(PKG_PYTHON))

from yasakani import server as ysrv  # noqa: E402
from yasakani.chat import Usage  # noqa: E402
from yasakani.server import ApiState, ServerConfig, bind  # noqa: E402

from tests.test_server_keepalive_and_cancel import (  # noqa: E402
    _FakeEngine, _FakeRunner, _force_abort_socket, _read_all, _send_raw_post,
)


class TestClientGoneKeepsTheConversation(unittest.TestCase):
    def _start(self, engine, run_fn):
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
        return state, port

    def _healthy(self, port: int) -> bytes:
        s = _send_raw_post(port, {"messages": [{"role": "user", "content": "ping"}], "stream": True})
        try:
            return _read_all(s, timeout=5.0)
        finally:
            s.close()

    def _queued_then_gone(self, engine, *, patch_gone_false: bool):
        """A request waits for the engine, its client leaves, then the engine frees.  Returns the names of the runs."""
        runs = []

        def run(eng_, params, emit, prepared, eng, cancel_cb):
            runs.append(params.messages[-1]["content"])
            emit("content", "ok")
            return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")

        state, port = self._start(engine, run)
        state.gen_lock.acquire()                         # another request holds the engine
        try:
            s = _send_raw_post(port, {"messages": [{"role": "user", "content": "gone"}], "stream": True})
            time.sleep(0.3)                              # the handler waits on the lock
            _force_abort_socket(s)
            time.sleep(0.3)
        finally:
            if patch_gone_false:                         # the client leaves after the look (headers then fail to go out)
                with mock.patch.object(ysrv, "client_gone", return_value=False):
                    state.gen_lock.release()
                    time.sleep(0.5)
            else:
                state.gen_lock.release()
        out = self._healthy(port)
        self.assertIn(b"[DONE]", out)
        return runs

    def test_a_request_whose_client_left_while_queued_does_not_touch_the_engine(self):
        engine = _FakeEngine()
        runs = self._queued_then_gone(engine, patch_gone_false=False)
        self.assertEqual(runs, ["ping"])                 # the abandoned request was never run
        self.assertEqual(engine.reset_calls, 0)          # and the conversation in the engine was not dropped
        self.assertEqual(engine.cancel_calls, 0)

    def test_headers_that_cannot_go_out_before_the_run_do_not_reset_the_engine(self):
        engine = _FakeEngine()
        runs = self._queued_then_gone(engine, patch_gone_false=True)
        self.assertEqual(runs, ["ping"])
        self.assertEqual(engine.reset_calls, 0)

    def test_a_request_cut_while_it_generates_still_resets_the_engine(self):
        engine = _FakeEngine()
        started = threading.Event()

        def run(eng_, params, emit, prepared, eng, cancel_cb):
            if params.messages[-1]["content"] == "ping":
                emit("content", "ok")
                return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")
            emit("content", "first")
            started.set()
            eng_.cancel_event.wait(timeout=5.0)
            return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")

        state, port = self._start(engine, run)
        s = _send_raw_post(port, {"messages": [{"role": "user", "content": "long"}], "stream": True})
        self.assertTrue(started.wait(timeout=3.0))
        _force_abort_socket(s)
        self.assertTrue(engine.cancel_event.wait(timeout=2.0))
        self.assertIn(b"[DONE]", self._healthy(port))
        self.assertGreaterEqual(engine.reset_calls, 1)


if __name__ == "__main__":
    unittest.main()
