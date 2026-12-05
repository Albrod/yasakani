# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
from __future__ import annotations

import os
import unittest
from pathlib import Path

import numpy as np

from yasakani.chat import ChatParams, ChatRunner, ContextLengthError, clean_messages
from yasakani.runtime import ModelPack
from yasakani.textio import ChatFormatter, Inkling2OutputStream

# A folder of the published Inkling-2 Mini download (without yasakani.json); the second test is skipped when it is not set.
INK2_DIR_ENV = "YASAKANI_TEST_INK2_HF_DIR"


def _model_dir() -> Path | None:
    v = os.environ.get(INK2_DIR_ENV)
    p = Path(v) if v else None
    if p is not None and (p / "tokenizer.json").is_file() and (p / "chat_template.jinja").is_file():
        return p
    return None


class Inkling2TextIoTest(unittest.TestCase):
    def test_clean_messages_preserves_tool_ids_and_names(self) -> None:
        msgs = [
            {"role": "assistant", "name": "get_weather", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Taipei"}'}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp":24}'},
        ]
        cleaned = clean_messages(msgs, tool_ids=True)
        self.assertEqual(cleaned[0]["name"], "get_weather")
        self.assertEqual(cleaned[0]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(cleaned[1]["tool_call_id"], "call_1")

    def test_formatter_and_stream_against_model_files(self) -> None:
        mdir = _model_dir()
        if mdir is None:
            self.skipTest("set %s to a folder of the Inkling-2 Mini download" % INK2_DIR_ENV)
        pack = ModelPack.load(mdir, hf_inkling2=True)
        self.assertTrue(pack.is_hf_inkling2)
        self.assertEqual(pack.vocab_size, 200058)
        self.assertEqual(pack.eos_ids, (200006, 199999))

        fmt = ChatFormatter(mdir)
        self.assertTrue(fmt.hf_inkling2)

        r1 = fmt.render([{"role": "user", "content": "Hello!"}], add_generation_prompt=False, reasoning_effort="high")
        self.assertEqual(
            r1,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
            "<|message_user|><|content_text|>Hello!<|end_message|>",
        )

        msgs2 = [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Reply with one word: 2+2="},
        ]
        rendered2 = fmt.render(msgs2, add_generation_prompt=False, reasoning_effort="none")
        self.assertEqual(
            rendered2,
            "<|message_system|><|content_text|>You are terse.<|end_message|>"
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Reply with one word: 2+2=<|end_message|>",
        )
        ids, in_reasoning = fmt.prompt(msgs2, enable_thinking=False)
        self.assertFalse(in_reasoning)
        self.assertEqual(ids.tolist(), fmt.encode(rendered2).tolist())

        stream = Inkling2OutputStream(fmt, hidden_ids=pack.eos_ids)
        sample_toks = fmt.encode(
            "<|message_model|><|content_thinking|>Need weather.<|end_message|>"
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Taipei\"}}<|end_message|>"
            "<|message_model|><|content_text|> 台灣<|end_message|><|content_model_end_sampling|>"
        )
        events = []
        for i in range(len(sample_toks)):
            events.extend(stream.feed(sample_toks[: i + 1], final=(i + 1 == len(sample_toks))))
        reasoning = "".join(v for k, v in events if k == "reasoning")
        content = "".join(v for k, v in events if k == "content")
        calls = [v for k, v in events if k == "tool_call"]
        self.assertEqual(reasoning, "Need weather.")
        self.assertEqual(content, " 台灣")
        self.assertEqual(calls, [{"name": "get_weather", "arguments": {"city": "Taipei"}}])
        self.assertGreater(stream.reasoning_tokens, 0)

    def test_truncated_tool_call_and_header_do_not_leak_as_content(self) -> None:
        mdir = _model_dir()
        if mdir is None:
            self.skipTest("set %s to a folder of the Inkling-2 Mini download" % INK2_DIR_ENV)
        pack = ModelPack.load(mdir, hf_inkling2=True)
        fmt = ChatFormatter(mdir)

        def run_stream(raw_text: str, *, tools: bool = True):
            stream = Inkling2OutputStream(fmt, hidden_ids=pack.eos_ids, tools=tools)
            toks = fmt.encode(raw_text)
            events = []
            for i in range(len(toks)):
                events.extend(stream.feed(toks[: i + 1], final=(i + 1 == len(toks))))
            return events

        # Exact truncated tool call reproducer at final=True emits neither tool_call nor content
        repro = (
            "<|message_model|>read<|content_invoke_tool_json|>"
            "{\"name\":\"read\",\"args\":{\"limit\":130,\"offset\":370,\"path\":\"notes/areas/briefs/1204-新加坡開幕/00-主稿/1204-紙即Kami"
        )
        ev = run_stream(repro, tools=True)
        self.assertEqual([v for k, v in ev if k == "tool_call"], [])
        self.assertEqual("".join(v for k, v in ev if k == "content"), "")

        # Complete valid tool JSON at final=True (no <|end_message|>) still emits tool_call
        complete = "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a.txt\"}}"
        ev = run_stream(complete, tools=True)
        self.assertEqual([v for k, v in ev if k == "tool_call"], [{"name": "read", "arguments": {"path": "a.txt"}}])
        self.assertEqual("".join(v for k, v in ev if k == "content"), "")

        # Truncated header <|message_model|>read at final=True emits zero content
        ev = run_stream("<|message_model|>read", tools=True)
        self.assertEqual("".join(v for k, v in ev if k == "content"), "")

        # Closed malformed tool block: suppressed when tools=True, preserved when tools=False
        closed_bad = "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{<|end_message|>"
        ev_tools = run_stream(closed_bad, tools=True)
        self.assertEqual("".join(v for k, v in ev_tools if k == "content"), "")
        self.assertEqual([v for k, v in ev_tools if k == "tool_call"], [])
        ev_notools = run_stream(closed_bad, tools=False)
        self.assertEqual("".join(v for k, v in ev_notools if k == "content"), "{\"name\":\"read\",\"args\":{")

        # Preceding text block is preserved while trailing truncated tool JSON is dropped
        mixed = (
            "<|message_model|><|content_text|>Checking now.<|end_message|>"
            + repro
        )
        ev = run_stream(mixed, tools=True)
        self.assertEqual("".join(v for k, v in ev if k == "content"), "Checking now.")
        self.assertEqual([v for k, v in ev if k == "tool_call"], [])

    def test_prepare_checked_rejects_dead_zone_near_max_ctx(self) -> None:
        class _FakeEngine:
            def __init__(self, max_ctx: int):
                self.max_ctx = max_ctx

        class _FakeFmt:
            hf_inkling2 = True

        def make_runner(max_ctx: int, prompt_len: int) -> ChatRunner:
            r = ChatRunner(_FakeEngine(max_ctx), _FakeFmt(), seed0=1)
            r.prepare = lambda p: (np.zeros(prompt_len, dtype=np.int32), False)
            return r

        dummy_tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
        msgs = [{"role": "user", "content": "hi"}]

        # With tools=True and max_tokens=16384 at prompt_len=199402 (room=534 < 2048): raises ContextLengthError
        with self.assertRaises(ContextLengthError) as cm:
            make_runner(200000, 199402).prepare_checked(ChatParams(messages=msgs, max_tokens=16384, tools=dummy_tools))
        self.assertEqual(cm.exception.code, "context_length_exceeded")

        # Without tools and max_tokens=16384: fails at 199402 (room=534 < 1024), succeeds at 198000 (room=1936 >= 1024)
        with self.assertRaises(ContextLengthError):
            make_runner(200000, 199402).prepare_checked(ChatParams(messages=msgs, max_tokens=16384))
        prompt, _ = make_runner(200000, 198000).prepare_checked(ChatParams(messages=msgs, max_tokens=16384))
        self.assertEqual(len(prompt), 198000)

        # With tools=True and small explicit max_tokens=16 at 199402: succeeds (room=534 >= 16)
        prompt, _ = make_runner(200000, 199402).prepare_checked(
            ChatParams(messages=msgs, max_tokens=16, tools=dummy_tools)
        )
        self.assertEqual(len(prompt), 199402)

        # Small max_ctx=256 (usable=192, usable//4=48) at prompt_len=100: succeeds (room=92 >= 48)
        prompt, _ = make_runner(256, 100).prepare_checked(ChatParams(messages=msgs, max_tokens=16384))
        self.assertEqual(len(prompt), 100)

    def test_inkling2_output_stream_header_tool_name_fallback(self) -> None:
        """Inkling2OutputStream falls back to the block header name when the JSON body omits 'name'."""
        vocab = [
            "<|message_model|>",          # 0
            "<|content_invoke_tool_json|>",  # 1
            "<|end_message|>",            # 2
            "<|content_model_end_sampling|>",  # 3
            "get_weather",                # 4
            '{"args":{"city":"Tokyo"}}',  # 5
            '{"city":"Osaka"}',           # 6
        ]

        class _Tok:
            def decode(self, ids, skip_special_tokens=False):
                return "".join(vocab[i] for i in ids)

        class _Fmt:
            tok = _Tok()
            msg_model = 0
            tool_call_open = 1
            im_end = 2
            think_start = -1
            content_text = -1
            def decode(self, ids):
                return self.tok.decode(ids)

        # Case 1: {"args": ...} without "name"
        st1 = Inkling2OutputStream(_Fmt(), hidden_ids=(3,))
        evs1 = st1.feed(np.array([0, 4, 1, 5, 2, 3], np.int32), final=True)
        self.assertEqual(evs1, [("tool_call", {"name": "get_weather", "arguments": {"city": "Tokyo"}})])

        # Case 2: bare arguments object {"city": "Osaka"} without "name" or "args"
        st2 = Inkling2OutputStream(_Fmt(), hidden_ids=(3,))
        evs2 = st2.feed(np.array([0, 4, 1, 6, 2, 3], np.int32), final=True)
        self.assertEqual(evs2, [("tool_call", {"name": "get_weather", "arguments": {"city": "Osaka"}})])


if __name__ == "__main__":
    unittest.main()
