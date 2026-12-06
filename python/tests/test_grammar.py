# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit tests for constrained decoding (JSON, JSON Schema, tool_choice='required') and D-1a stop-string pruning."""
from __future__ import annotations

import http.client
import json
import threading
import unittest
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import numpy as np

from yasakani import grammar
from yasakani.chat import ChatParams, ChatRunner, RequestError, StopFilter
from yasakani.engine import GenResult, Sampling
from yasakani.server import ApiState, ServerConfig, bind, parse_chat_request
from yasakani.textio import ToolCallFilter


# ---- Lightweight CPU-only mock tokenizer, formatter and engine for end-to-end tests ---------------------------------
class MockTokenizer:
    """Small deterministic vocabulary covering ASCII characters plus multi-char JSON / tool BPE tokens."""

    def __init__(self, extra_tokens: Sequence[str] = ()):
        base = [
            "<|im_start|>",   # 0
            "<|im_end|>",     # 1 (EOS)
            "<|endoftext|>",  # 2 (EOS2)
            "<think>",        # 3
            "</think>",       # 4
            "<|turn>",        # 5
            "<turn|>",        # 6 (Gemma 4 EOS)
            "<|channel>",     # 7
            "<channel|>",     # 8
            "<tool_call>",    # 9
            "</tool_call>",   # 10
            "<|call>",        # 11
            "<call|>",        # 12
            "<|tool_call>",   # 13
            "<tool_call|>",   # 14
            '<|"|>',          # 15
        ]
        # Printable ASCII + JSON whitespace + a raw control char (invalid everywhere in JSON)
        chars = ["\x01", "\n", "\t", " "] + [chr(c) for c in range(0x21, 0x7F)]
        multi = [
            "Hello", " world", "STOP", "END", " extra", " junk", "ok", "Step", "thought\n",
            '{"name": "', '", "arguments": {', '"city": "', '"days": ', '}\n</tool_call>',
            "get_weather", "write_file", "Osaka", "Tokyo", "sunny", "cloudy", "rainy",
            "true", "false", "null", "call:", "\n\n", "  ", '", "', '": ', "}\n",
        ]
        seen = set()
        self.id_to_str: List[str] = []
        self.str_to_id: Dict[str, int] = {}
        for tok in list(base) + chars + multi + list(extra_tokens):
            if tok not in seen:
                seen.add(tok)
                self.str_to_id[tok] = len(self.id_to_str)
                self.id_to_str.append(tok)

    def get_vocab(self) -> Dict[str, int]:
        return dict(self.str_to_id)

    def get_vocab_size(self, with_added_tokens: bool = True) -> int:
        return len(self.id_to_str)

    def token_to_id(self, s: str) -> Optional[int]:
        return self.str_to_id.get(s)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.id_to_str[int(i)] for i in ids if 0 <= int(i) < len(self.id_to_str))

    def encode_chars(self, text: str) -> List[int]:
        out: List[int] = []
        i = 0
        # Prefer special tags as single tokens when present
        tags = ("<tool_call>", "</tool_call>", "<|tool_call>", "<tool_call|>", '<|"|>',
                "<|call>", "<call|>", "</think>", "<think>", "<channel|>", "<|channel>", "<turn|>", "thought\n")
        while i < len(text):
            matched = False
            for tg in tags:
                if text.startswith(tg, i) and tg in self.str_to_id:
                    out.append(self.str_to_id[tg])
                    i += len(tg)
                    matched = True
                    break
            if not matched:
                out.append(self.str_to_id[text[i]])
                i += 1
        return out


class MockFormatter:
    """Minimal ChatFormatter stand-in supporting Qwen3.8 and Gemma 4 modes."""

    def __init__(self, tok: MockTokenizer, *, is_gemma4: bool = False):
        self.tok = tok
        self.hf_inkling2 = False
        self.is_gemma4 = bool(is_gemma4)
        self.arch = "gemma4" if is_gemma4 else "qwen35"
        if is_gemma4:
            self.im_start = tok.token_id("<|turn>") if hasattr(tok, "token_id") else tok.str_to_id["<|turn>"]
            self.im_end = tok.str_to_id["<turn|>"]
            self.think_start = tok.str_to_id["<|channel>"]
            self.think_end = tok.str_to_id["<channel|>"]
        else:
            self.im_start = tok.str_to_id["<|im_start|>"]
            self.im_end = tok.str_to_id["<|im_end|>"]
            self.think_start = tok.str_to_id["<think>"]
            self.think_end = tok.str_to_id["</think>"]
        self.digit_ids = np.array([tok.str_to_id[str(d)] for d in range(10)], dtype=np.int32)

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(self.tok.encode_chars(text), dtype=np.int32)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(ids)

    def prompt(self, messages: Sequence[dict], **kw):
        body = "|".join(f"{m['role']}:{m.get('content', '')}" for m in messages)
        en_think = kw.get("enable_thinking", not self.is_gemma4)
        ids = self.encode(body if body else "hi")
        if self.is_gemma4:
            return ids, False
        return ids, bool(en_think)


class MockEngine:
    """CPU mock engine supporting both speculative generate() and step-by-step prefill_logits()/step_logits()."""

    def __init__(self, tok: MockTokenizer, *, is_gemma4: bool = False,
                 spec_script: Optional[List[int]] = None,
                 preferred_target: str = "",
                 adversarial_logits: bool = True):
        self.tok = tok
        self.max_ctx = 4096
        self.is_gemma4 = bool(is_gemma4)
        self.eos_ids = (tok.str_to_id["<turn|>"],) if is_gemma4 else (tok.str_to_id["<|im_end|>"], tok.str_to_id["<|endoftext|>"])
        self.pack = SimpleNamespace(eos_ids=self.eos_ids, vocab_size=tok.get_vocab_size(), padded_vocab_size=tok.get_vocab_size())
        self.spec_script = list(spec_script or [])
        self.target_ids = tok.encode_chars(preferred_target) + [self.eos_ids[0]] if preferred_target else []
        self.adversarial_logits = adversarial_logits
        self.supports_logits = True
        self.supports_visual = False
        self.supports_wide_check = False
        self._cancelled = False
        self.generate_calls = 0
        self.prefill_calls = 0
        self.step_calls = 0
        self._step_idx = 0
        self.sampling = None

    def set_sampling(self, s: Sampling) -> Sampling:
        self.sampling = s
        return s

    def cancel(self) -> None:
        self._cancelled = True

    def generate(self, prompt, max_new, *, stop_ids=None, on_tokens=None, spec=None, poll_s=0.001, frontier=False) -> GenResult:
        self.generate_calls += 1
        self._cancelled = False
        ids = list(self.spec_script[:max_new])
        finish = "length"
        if stop_ids:
            stop_set = set(int(x) for x in stop_ids)
            for idx, tid in enumerate(ids):
                if tid in stop_set:
                    ids = ids[:idx + 1]
                    finish = "stop"
                    break
        arr = np.asarray(ids, dtype=np.int32)
        if on_tokens is not None and arr.size > 0:
            on_tokens(arr)
        return GenResult(ids=ids, finish="cancelled" if self._cancelled and finish != "stop" else finish,
                         prompt_tokens=len(prompt), cached_tokens=0, snap_mode=0, passes=max(1, len(ids) // 4),
                         prefill_ms=5.0, gen_ms=10.0, draft_n=8, draft_n_accepted=6)

    def _make_logits(self, step_idx: int) -> np.ndarray:
        v = self.tok.get_vocab_size()
        lg = np.zeros(v, dtype=np.float32)
        if self.adversarial_logits:
            # Strongly favor invalid tokens (control char 0x01, special tags, and prose "Hello" at step 0)
            # so the grammar mask must override them at every step.
            bad_toks = ("\x01", "<|channel>", "<channel|>") if self.is_gemma4 else ("\x01", "<think>", "</think>")
            for bad_tok in bad_toks:
                if bad_tok in self.tok.str_to_id:
                    lg[self.tok.str_to_id[bad_tok]] = 50.0
            if step_idx == 0 and "Hello" in self.tok.str_to_id:
                lg[self.tok.str_to_id["Hello"]] = 50.0
        if step_idx < len(self.target_ids):
            lg[self.target_ids[step_idx]] = 10.0
        else:
            lg[self.eos_ids[0]] = 8.0
        return lg

    def prefill_logits(self, ids: Sequence[int], *, reset: bool = True) -> np.ndarray:
        self.prefill_calls += 1
        self._step_idx = 0
        return self._make_logits(0)

    def step_logits(self, token_id: int) -> np.ndarray:
        self.step_calls += 1
        self._step_idx += 1
        return self._make_logits(self._step_idx)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get city weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a text file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
]


class JsonAndSchemaGrammarTests(unittest.TestCase):
    def test_json_object_grammar(self):
        g = grammar.JsonGrammar()
        for good in (
            "{}",
            '{"a": 1, "b": -2.5e+3, "c": true, "d": false, "e": null}',
            '{"nested": {"arr": [1, "x\\"y\\\\z\\n\\u0041", [], {}]}}',
            '{"k": 0}\n',
        ):
            self.assertTrue(g.accepts(good), good)
        for bad in (
            "",
            "[]",
            '"str"',
            "42",
            "true",
            "{a: 1}",
            '{"a": 01}',
            '{"a": 1,}',
            '{"a": "unterminated}',
            '{"a": "raw\nnewline"}',
            '{"a": 1} trailing',
            '{"a": -}',
            '{"a": 1.}',
        ):
            self.assertFalse(g.accepts(bad), bad)

    def test_nested_schema_all_types_enum_const_required_addl_items(self):
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "status": {"enum": ["ok", "error", 200, True, None]},
                "kind": {"const": "report"},
                "score": {"type": "number"},
                "count": {"type": "integer"},
                "active": {"type": "boolean"},
                "note": {"type": ["string", "null"]},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
                "meta": {
                    "type": "object",
                    "properties": {"source": {"type": "string"}},
                    "required": ["source"],
                    "additionalProperties": {"type": "integer"},
                },
            },
            "required": ["name", "status", "kind", "tags"],
            "additionalProperties": False,
        }
        g = grammar.SchemaGrammar(schema)

        valid_doc = json.dumps({
            "name": "alice",
            "status": "ok",
            "kind": "report",
            "score": 98.5,
            "count": -3,
            "active": False,
            "note": None,
            "tags": ["a", "b"],
            "meta": {"source": "api", "extra_num": 7},
        })
        self.assertTrue(g.accepts(valid_doc))
        # Different key order + optional fields omitted + null/string union
        self.assertTrue(g.accepts('{"tags":["x"],"kind":"report","status":200,"name":"bob","note":"hi"}'))
        self.assertTrue(g.accepts('{"name":"c","status":null,"kind":"report","tags":["a","b","c"]}'))

        # Missing required key -> rejected
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"report"}'))
        # Additional property when additionalProperties=false -> rejected
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"report","tags":["x"],"extra":1}'))
        # Duplicate key when additionalProperties=false -> rejected
        self.assertFalse(g.accepts('{"name":"a","name":"b","status":"ok","kind":"report","tags":["x"]}'))
        # Wrong enum / const -> rejected
        self.assertFalse(g.accepts('{"name":"a","status":"pending","kind":"report","tags":["x"]}'))
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"other","tags":["x"]}'))
        # Float in integer field -> rejected
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"report","tags":["x"],"count":1.5}'))
        # Array minItems / maxItems violations -> rejected
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"report","tags":[]}'))
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"report","tags":["1","2","3","4"]}'))
        # additionalProperties subschema violation in nested meta -> rejected
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"report","tags":["x"],"meta":{"source":"s","bad":"str"}}'))
        # Wrong type in union ["string", "null"] -> rejected
        self.assertFalse(g.accepts('{"name":"a","status":"ok","kind":"report","tags":["x"],"note":123}'))

    def test_defs_and_ref(self):
        schema = {
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {"item": {"$ref": "#/$defs/Item"}},
            "required": ["item"],
            "additionalProperties": False,
        }
        g = grammar.SchemaGrammar(schema)
        self.assertTrue(g.accepts('{"item": {"id": 42}}'))
        self.assertFalse(g.accepts('{"item": {"id": "nope"}}'))
        self.assertFalse(g.accepts('{"item": {}}'))

    def test_tool_choice_grammar_qwen38_and_gemma4(self):
        gq = grammar.tool_choice_grammar(TOOLS, "required", is_gemma4=False)
        self.assertTrue(gq.accepts('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}}\n</tool_call>'))
        self.assertTrue(gq.accepts('<tool_call>\n{"name": "write_file", "arguments": {"path": "a.txt", "content": "hi"}}\n</tool_call>'))
        self.assertFalse(gq.accepts("I will check the weather."))
        self.assertFalse(gq.accepts('<tool_call>\n{"name": "unknown", "arguments": {}}\n</tool_call>'))
        self.assertFalse(gq.accepts('<tool_call>\n{"name": "get_weather", "arguments": {}}\n</tool_call>'))
        self.assertFalse(gq.accepts('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Osaka", "days": "three"}}\n</tool_call>'))

        # Forced named function on Qwen3.8
        gq_forced = grammar.tool_choice_grammar(TOOLS, {"type": "function", "function": {"name": "get_weather"}}, is_gemma4=False)
        self.assertTrue(gq_forced.accepts('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'))
        self.assertFalse(gq_forced.accepts('<tool_call>\n{"name": "write_file", "arguments": {"path": "a", "content": "b"}}\n</tool_call>'))

        # Gemma 4 required and forced function (real Gemma 4 <|tool_call>call:fn{key:<|"|>val<|"|>}<tool_call|> syntax)
        gg = grammar.tool_choice_grammar(TOOLS, "required", is_gemma4=True)
        self.assertTrue(gg.accepts('<|tool_call>call:get_weather{city:<|"|>Osaka<|"|>,days:2}<tool_call|>'))
        self.assertTrue(gg.accepts('<|tool_call>call:write_file{path:<|"|>f.py<|"|>,content:<|"|>x<|"|>,overwrite:true}<tool_call|>'))
        self.assertTrue(gg.accepts('<|tool_call>call:write_file{path:<|"|>f.py<|"|>,content:<|"|>line1\n"q"<|"|>}<tool_call|>'))
        self.assertFalse(gg.accepts("plain text"))
        self.assertFalse(gg.accepts('<|tool_call>call:unknown{}<tool_call|>'))
        self.assertFalse(gg.accepts('<|tool_call>call:get_weather{days:2}<tool_call|>'))
        self.assertFalse(gg.accepts('<|tool_call>call:write_file{path:<|"|>a<tool_call|>b<|"|>,content:<|"|>c<|"|>}<tool_call|>'))

        gg_forced = grammar.tool_choice_grammar(TOOLS, {"type": "function", "function": {"name": "write_file"}}, is_gemma4=True)
        self.assertTrue(gg_forced.accepts('<|tool_call>call:write_file{path:<|"|>p<|"|>,content:<|"|>c<|"|>}<tool_call|>'))
        self.assertFalse(gg_forced.accepts('<|tool_call>call:get_weather{city:<|"|>Osaka<|"|>}<tool_call|>'))

        # Gemma 4 ToolCallFilter parses both real <|tool_call>...<tool_call|> and legacy <|call>...<call|> cleanly
        tf = ToolCallFilter(TOOLS, is_gemma4=True)
        evs = tf.push('<|tool_call>call:get_weather{city:<|"|>Osaka<|"|>,days:3}<tool_call|>') + tf.flush()
        self.assertEqual(evs, [("tool_call", {"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}})])
        self.assertEqual(tf.calls, 1)

        tf_legacy = ToolCallFilter(TOOLS, is_gemma4=True)
        evs_l = tf_legacy.push('<|call>call:get_weather{"city": "Osaka", "days": 3}<call|>') + tf_legacy.flush()
        self.assertEqual(evs_l, [("tool_call", {"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}})])
        self.assertEqual(tf_legacy.calls, 1)

    def test_weakref_state_cache_no_id_reuse_collision(self):
        import gc
        tok = MockTokenizer()
        cache = grammar.TokenMaskCache(tok, special_ids=(0, 1, 2, 3, 4))
        eos = (tok.str_to_id["<|im_end|>"],)
        # Create and discard many temporary grammars with distinct schemas to exercise memory address reuse.
        for i in range(60):
            want = "A" if (i % 2 == 0) else "B"
            g = grammar.SchemaGrammar({"type": "object", "properties": {"v": {"const": want}},
                                       "required": ["v"], "additionalProperties": False})
            st = g.advance(g.initial_state(), '{"v":"')
            ids = cache.allowed_token_ids(g, st, eos_ids=eos)
            texts = {tok.decode([int(tid)]) for tid in ids}
            self.assertIn(want, texts)
            self.assertNotIn("B" if want == "A" else "A", texts)
            del g
            if i % 10 == 0:
                gc.collect()
        gc.collect()
        self.assertEqual(len(cache._state_cache), 0)

    def test_non_ascii_object_keys_raw_and_escaped(self):
        schema = {
            "type": "object",
            "properties": {"都市": {"type": "string"}, "数": {"type": "integer"}},
            "required": ["都市"],
            "additionalProperties": False,
        }
        g = grammar.SchemaGrammar(schema)
        self.assertTrue(g.accepts('{"都市": "東京", "数": 2}'))
        self.assertTrue(g.accepts('{"\\u90fd\\u5e02": "\\u6771\\u4eac", "\\u6570": 2}'))
        self.assertTrue(g.accepts('{"\\u90fd\\u5e02": "東京"}'))
        self.assertFalse(g.accepts('{"other": "x"}'))

    def test_gemma4_token_mask_cache_matches_bruteforce(self):
        tok = MockTokenizer(extra_tokens=['<|"|>,', '<|"', 'a<|"|>', 'x<tool_call|>', '"|>,', 't_val', 'city:'])
        special = {0, 1, 2, 3, 4, 5, 6, 7, 8}
        cache = grammar.TokenMaskCache(tok, special_ids=special)
        eos = (tok.str_to_id["<turn|>"],)
        gg = grammar.tool_choice_grammar(TOOLS, "required", is_gemma4=True)
        # Include literal "<", "<|", "<t" inside a Gemma 4 string to test conflict-char handling
        sample = '<|tool_call>call:write_file{path:<|"|>a<|b<t_val<|"|>,content:<|"|>hi<|"|>,overwrite:true}<tool_call|>'
        st = gg.initial_state()
        for ch in sample:
            fast = set(int(x) for x in cache.allowed_token_ids(gg, st, eos_ids=eos))
            brute = set()
            for tid in range(tok.get_vocab_size()):
                if tid in special:
                    continue
                s = tok.decode([tid])
                if s and "\ufffd" not in s and gg.advance(st, s) is not None:
                    brute.add(tid)
            if gg.is_accepting(st):
                brute.update(eos)
            self.assertEqual(fast, brute, f"mismatch before char {ch!r}")
            st = gg.advance_char(st, ch)
            self.assertIsNotNone(st)
        self.assertTrue(gg.is_accepting(st))

    def test_token_mask_cache_matches_bruteforce_and_sample_masked(self):
        tok = MockTokenizer(extra_tokens=['a"', 'b\\n"', 'hello"\n}', '  "city": "'])
        cache = grammar.get_token_mask_cache(tok, special_ids=(0, 1, 2, 3, 4))
        self.assertIs(grammar.get_token_mask_cache(tok, special_ids=(0, 1, 2, 3, 4)), cache)

        schema = {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
            "additionalProperties": False,
        }
        g = grammar.SchemaGrammar(schema)
        st = g.initial_state()
        sample_text = '{"city": "Osaka", "days": 3}'
        eos = (tok.str_to_id["<|im_end|>"],)
        special = {0, 1, 2, 3, 4}

        for ch in sample_text:
            got = set(cache.allowed_token_ids(g, st, eos_ids=eos).tolist())
            # Brute-force reference over entire vocab
            want = set()
            for tid, text in enumerate(cache.texts):
                if tid in special or not text:
                    continue
                if g.advance(st, text) is not None:
                    want.add(tid)
            if g.is_accepting(st):
                want.add(eos[0])
            self.assertEqual(got, want, f"mismatch before char {ch!r}")
            st = g.advance(st, ch)
            self.assertIsNotNone(st)

        # Final accepting state allows EOS
        final_allowed = set(cache.allowed_token_ids(g, st, eos_ids=eos).tolist())
        self.assertIn(eos[0], final_allowed)

        # sample_masked greedy and stochastic with top_k / top_p / min_p
        logits = np.array([100.0, 2.0, 5.0, 1.0, float("nan"), -10.0], dtype=np.float32)
        self.assertEqual(grammar.sample_masked(logits, [1, 2, 3], Sampling(temperature=0.0)), 2)
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        s = Sampling(temperature=0.8, top_p=0.9, top_k=2, min_p=0.05, seed=42)
        t1 = grammar.sample_masked(logits, [1, 2, 3, 4], s, rng1)
        t2 = grammar.sample_masked(logits, [1, 2, 3, 4], s, rng2)
        self.assertEqual(t1, t2)
        self.assertIn(t1, (1, 2))


class ConstrainedRunnerAndStopPruningTests(unittest.TestCase):
    def test_unconstrained_uses_fast_speculative_path_only(self):
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        eng = MockEngine(tok, spec_script=tok.encode_chars("Hello") + [tok.str_to_id["<|im_end|>"]])
        runner = ChatRunner(eng, fmt, seed0=1)
        ev = []
        u = runner.run(ChatParams(messages=[{"role": "user", "content": "hi"}], template_kwargs={"enable_thinking": False}),
                       lambda k, v: ev.append((k, v)))
        self.assertEqual("".join(v for k, v in ev if k == "content"), "Hello")
        self.assertEqual(eng.generate_calls, 1)
        self.assertEqual(eng.prefill_calls, 0)
        self.assertEqual(eng.step_calls, 0)
        self.assertEqual(u.finish, "stop")

    def test_constrained_json_schema_end_to_end_and_with_thinking(self):
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "weather": {"enum": ["sunny", "rainy"]},
            },
            "required": ["city", "days", "weather"],
            "additionalProperties": False,
        }
        target = '{"city": "Osaka", "days": 3, "weather": "sunny"}'

        # 1) Thinking disabled -> pure constrained decode overriding adversarial logits
        eng = MockEngine(tok, preferred_target=target, adversarial_logits=True)
        runner = ChatRunner(eng, fmt, seed0=7)
        ev = []
        u = runner.run(
            ChatParams(
                messages=[{"role": "user", "content": "json please"}],
                temperature=0.0,
                template_kwargs={"enable_thinking": False},
                response_format={"type": "json_schema", "json_schema": {"name": "weather", "schema": schema}},
            ),
            lambda k, v: ev.append((k, v)),
        )
        content = "".join(v for k, v in ev if k == "content")
        self.assertEqual(json.loads(content), {"city": "Osaka", "days": 3, "weather": "sunny"})
        self.assertEqual(u.finish, "stop")
        self.assertEqual(eng.generate_calls, 0)
        self.assertEqual(eng.prefill_calls, 1)
        self.assertGreater(eng.step_calls, 0)

        # 2) Thinking enabled -> stage 1 fast speculative thinking until </think>, stage 2 constrained JSON
        think_script = tok.encode_chars("Step 1") + [tok.str_to_id["</think>"]] + tok.encode_chars("ignored speculative tail")
        eng2 = MockEngine(tok, spec_script=think_script, preferred_target=target, adversarial_logits=True)
        runner2 = ChatRunner(eng2, fmt, seed0=7)
        ev2 = []
        u2 = runner2.run(
            ChatParams(
                messages=[{"role": "user", "content": "think then json"}],
                temperature=0.0,
                template_kwargs={"enable_thinking": True},
                response_format={"type": "json_schema", "json_schema": {"name": "weather", "schema": schema}},
            ),
            lambda k, v: ev2.append((k, v)),
        )
        reasoning = "".join(v for k, v in ev2 if k == "reasoning")
        content2 = "".join(v for k, v in ev2 if k == "content")
        self.assertEqual(reasoning, "Step 1")
        self.assertEqual(json.loads(content2), {"city": "Osaka", "days": 3, "weather": "sunny"})
        self.assertEqual(eng2.generate_calls, 1)
        self.assertEqual(eng2.prefill_calls, 1)
        self.assertEqual(u2.reasoning_tokens, len(tok.encode_chars("Step 1")))
        self.assertEqual(u2.finish, "stop")

        # 3) Random noisy logits (no target script) still produce 100% schema-valid JSON!
        strict_schema = {
            "type": "object",
            "properties": {
                "flag": {"type": "boolean"},
                "mode": {"enum": ["sunny", "rainy"]},
                "n": {"type": "integer"},
            },
            "required": ["flag", "mode", "n"],
            "additionalProperties": False,
        }
        noise_rng = np.random.default_rng(123)

        class _NoisyEngine(MockEngine):
            def _make_logits(self, step_idx: int) -> np.ndarray:
                lg = noise_rng.standard_normal(self.tok.get_vocab_size()).astype(np.float32)
                lg[self.eos_ids[0]] = 4.0  # prefer stopping as soon as schema accepts
                return lg

        eng3 = _NoisyEngine(tok)
        runner3 = ChatRunner(eng3, fmt, seed0=9)
        ev3 = []
        u3 = runner3.run(
            ChatParams(
                messages=[{"role": "user", "content": "noisy"}],
                max_tokens=128,
                temperature=0.0,
                template_kwargs={"enable_thinking": False},
                response_format={"type": "json_schema", "json_schema": {"name": "strict", "schema": strict_schema}},
            ),
            lambda k, v: ev3.append((k, v)),
        )
        doc3 = json.loads("".join(v for k, v in ev3 if k == "content"))
        self.assertEqual(set(doc3.keys()), {"flag", "mode", "n"})
        self.assertIsInstance(doc3["flag"], bool)
        self.assertIn(doc3["mode"], ("sunny", "rainy"))
        self.assertIsInstance(doc3["n"], int)
        self.assertEqual(u3.finish, "stop")

    def test_constrained_tool_choice_required_qwen38_and_gemma4(self):
        tok = MockTokenizer()
        # Qwen3.8 required tool call
        fmt_q = MockFormatter(tok, is_gemma4=False)
        target_q = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}}\n</tool_call>'
        eng_q = MockEngine(tok, preferred_target=target_q, adversarial_logits=True)
        runner_q = ChatRunner(eng_q, fmt_q, seed0=1)
        ev_q = []
        uq = runner_q.run(
            ChatParams(messages=[{"role": "user", "content": "weather?"}], temperature=0.0,
                       template_kwargs={"enable_thinking": False}, tools=TOOLS, tool_choice="required"),
            lambda k, v: ev_q.append((k, v)),
        )
        calls_q = [v for k, v in ev_q if k == "tool_call"]
        self.assertEqual(calls_q, [{"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}}])
        self.assertEqual((uq.finish, uq.tool_calls), ("tool_calls", 1))

        # Gemma 4 required tool call (canonical <|tool_call>call:fn{key:<|"|>val<|"|>}<tool_call|> syntax)
        fmt_g = MockFormatter(tok, is_gemma4=True)
        target_g = '<|tool_call>call:write_file{path:<|"|>a.txt<|"|>,content:<|"|>ok<|"|>}<tool_call|>'
        eng_g = MockEngine(tok, is_gemma4=True, preferred_target=target_g, adversarial_logits=True)
        runner_g = ChatRunner(eng_g, fmt_g, seed0=1)
        ev_g = []
        ug = runner_g.run(
            ChatParams(messages=[{"role": "user", "content": "write a file"}], temperature=0.0,
                       tools=TOOLS, tool_choice="required"),
            lambda k, v: ev_g.append((k, v)),
        )
        calls_g = [v for k, v in ev_g if k == "tool_call"]
        self.assertEqual(calls_g, [{"name": "write_file", "arguments": {"path": "a.txt", "content": "ok"}}])
        self.assertEqual((ug.finish, ug.tool_calls), ("tool_calls", 1))

    def test_invalid_response_format_http_400_and_valid_200(self):
        cfg = ServerConfig(port=0)
        for bad_rf in (
            "json_object",
            {"type": "xml"},
            {"type": "json_schema"},
            {"type": "json_schema", "json_schema": {"name": ""}},
            {"type": "json_schema", "json_schema": {"name": "x", "schema": "not_a_dict"}},
            {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "unknown_type"}}},
            {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "array", "minItems": 4, "maxItems": 2}}},
            {"type": "json_schema", "json_schema": {"name": "x", "schema": {"enum": []}}},
        ):
            with self.assertRaises(RequestError, msg=repr(bad_rf)):
                parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "response_format": bad_rf}, cfg)

        # Valid text / json_object / json_schema parse cleanly
        self.assertIsNone(parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "text"}}, cfg).response_format)
        p_obj = parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}}, cfg)
        self.assertEqual(p_obj.response_format, {"type": "json_object"})

        # HTTP round-trip: 400 on invalid response_format, 200 with valid JSON on json_schema
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        eng = MockEngine(tok, preferred_target='{"ok": true}', adversarial_logits=True)
        state = ApiState(cfg)
        state.runner = ChatRunner(eng, fmt, seed0=1)
        httpd = bind(state)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True)
        th.start()
        try:
            def post(body):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    raw = json.dumps(body).encode("utf-8")
                    c.request("POST", "/v1/chat/completions", body=raw,
                              headers={"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"})
                    r = c.getresponse()
                    return r.status, json.loads(r.read())
                finally:
                    c.close()

            st400, err = post({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "yaml"}})
            self.assertEqual(st400, 400)
            self.assertIn("response_format", err["error"]["message"])

            st200, ok = post({
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.0,
                "enable_thinking": False,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "flag",
                        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False},
                    },
                },
            })
            self.assertEqual(st200, 200)
            self.assertEqual(json.loads(ok["choices"][0]["message"]["content"]), {"ok": True})
        finally:
            httpd.shutdown()
            httpd.server_close()
            th.join(timeout=3)

    def test_d1a_stop_string_early_pruning_exact_token_count(self):
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        eos = tok.str_to_id["<|im_end|>"]

        # Speculative chunk has 9 tokens: ["Hello", " ", "STOP", " ", "extra", " ", "junk", " ", EOS]
        # Stop boundary occurs at token index 2 ("STOP") -> pruned completion_tokens MUST be 3 (not 9)!
        script = [
            tok.str_to_id["Hello"],
            tok.str_to_id[" "],
            tok.str_to_id["STOP"],
            tok.str_to_id[" "],
            tok.str_to_id[" extra"],
            tok.str_to_id[" junk"],
            tok.str_to_id[" extra"],
            tok.str_to_id[" junk"],
            eos,
        ]
        eng = MockEngine(tok, spec_script=script)
        runner = ChatRunner(eng, fmt, seed0=1)
        ev = []
        u = runner.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], stop=["STOP"], template_kwargs={"enable_thinking": False}),
            lambda k, v: ev.append((k, v)),
        )
        self.assertEqual("".join(v for k, v in ev if k == "content"), "Hello ")
        self.assertEqual(u.finish, "stop")
        self.assertEqual(u.completion_tokens, 3)

        # Split stop string across 2 tokens ("E" + "ND") followed by 5 surplus tokens -> exact pruned count = 3
        script2 = [
            tok.str_to_id["Hello"],
            tok.str_to_id["E"],
            tok.str_to_id["N"],
            tok.str_to_id["D"],
            tok.str_to_id[" extra"],
            tok.str_to_id[" junk"],
            eos,
        ]
        eng2 = MockEngine(tok, spec_script=script2)
        runner2 = ChatRunner(eng2, fmt, seed0=1)
        ev2 = []
        u2 = runner2.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], stop=["END"], template_kwargs={"enable_thinking": False}),
            lambda k, v: ev2.append((k, v)),
        )
        self.assertEqual("".join(v for k, v in ev2 if k == "content"), "Hello")
        self.assertEqual(u2.finish, "stop")
        self.assertEqual(u2.completion_tokens, 4)

        # Thinking (2 tokens) + </think> (1) + "\n\n" (1) + "ok" (1) + "STOP" (1) + 4 surplus tokens -> 6 tokens total, 2 reasoning
        script3 = [
            tok.str_to_id["Step"],
            tok.str_to_id["1"],
            tok.str_to_id["</think>"],
            tok.str_to_id["\n\n"],
            tok.str_to_id["ok"],
            tok.str_to_id["STOP"],
            tok.str_to_id[" extra"],
            tok.str_to_id[" junk"],
            tok.str_to_id[" extra"],
            eos,
        ]
        eng3 = MockEngine(tok, spec_script=script3)
        runner3 = ChatRunner(eng3, fmt, seed0=1)
        ev3 = []
        u3 = runner3.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], stop=["STOP"], template_kwargs={"enable_thinking": True}),
            lambda k, v: ev3.append((k, v)),
        )
        self.assertEqual("".join(v for k, v in ev3 if k == "reasoning"), "Step1")
        self.assertEqual("".join(v for k, v in ev3 if k == "content"), "ok")
        self.assertEqual(u3.reasoning_tokens, 2)
        self.assertEqual(u3.completion_tokens, 6)
        self.assertEqual(u3.finish, "stop")

    def test_gemma4_constrained_strips_thought_header(self):
        """Gemma 4 _run_constrained entering <|channel> must strip 'thought\\n' from reasoning_content."""
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=True)
        # First prefill favors <|channel>, speculative thinking outputs thought\nStep 1.<channel|>, then second prefill outputs {"ok":true}
        spec_think = tok.encode_chars("thought\nStep1<channel|>")
        eng = MockEngine(tok, is_gemma4=True, spec_script=spec_think, preferred_target='{"ok":true}', adversarial_logits=False)
        orig_prefill = eng.prefill_logits

        def prefill_with_think(ids, *, reset=True):
            lg = orig_prefill(ids, reset=reset)
            if eng.prefill_calls == 1:
                lg[:] = 0.0
                lg[tok.str_to_id["<|channel>"]] = 100.0
            return lg

        eng.prefill_logits = prefill_with_think
        runner = ChatRunner(eng, fmt, seed0=1)
        ev = []
        u = runner.run(
            ChatParams(messages=[{"role": "user", "content": "json"}], temperature=0.0,
                       template_kwargs={"enable_thinking": True},
                       response_format={"type": "json_object"}),
            lambda k, v: ev.append((k, v)),
        )
        reason = "".join(v for k, v in ev if k == "reasoning")
        content = "".join(v for k, v in ev if k == "content")
        self.assertEqual(reason, "Step1")
        self.assertNotIn("thought", reason)
        self.assertEqual(json.loads(content), {"ok": True})
        self.assertEqual(u.finish, "stop")

    def test_constrained_applies_suppressed_tokens(self):
        """Engine.suppressed_ids must be masked out during constrained decoding too."""
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        schema = {"type": "object", "properties": {"mode": {"enum": ["sunny", "rainy"]}},
                  "required": ["mode"], "additionalProperties": False}
        eng = MockEngine(tok, preferred_target='{"mode":"sunny"}', adversarial_logits=False)
        # Suppress both "sunny" and "s" so the grammar MUST pick "rainy" instead.
        eng.suppressed_ids = frozenset({tok.str_to_id["sunny"], tok.str_to_id["s"]})
        runner = ChatRunner(eng, fmt, seed0=1)
        ev = []
        u = runner.run(
            ChatParams(messages=[{"role": "user", "content": "pick"}], temperature=0.0,
                       template_kwargs={"enable_thinking": False},
                       response_format={"type": "json_schema", "json_schema": {"name": "m", "schema": schema}}),
            lambda k, v: ev.append((k, v)),
        )
        doc = json.loads("".join(v for k, v in ev if k == "content"))
        self.assertEqual(doc["mode"], "rainy")
        self.assertEqual(u.finish, "stop")

    def test_gemma4_tool_choice_required_fallback_no_double_think_and_exact_tokens(self):
        """Gemma 4 enable_thinking=True stage 1 thinks and skips tool call -> fallback must not re-think and must honor max_tokens."""
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=True)
        # Stage 1 emits <|channel>thought\nStep1<channel|>No tool<turn|>
        stage1 = tok.encode_chars("<|channel>thought\nStep1<channel|>No tool<turn|>")
        target_call = '<|tool_call>call:get_weather{city:<|"|>Osaka<|"|>}<tool_call|>'
        eng = MockEngine(tok, is_gemma4=True, spec_script=stage1, preferred_target=target_call, adversarial_logits=True)
        runner = ChatRunner(eng, fmt, seed0=1)
        ev = []
        u = runner.run(
            ChatParams(messages=[{"role": "user", "content": "weather"}], max_tokens=128, temperature=0.0,
                       template_kwargs={"enable_thinking": True}, tools=TOOLS, tool_choice="required"),
            lambda k, v: ev.append((k, v)),
        )
        reason = "".join(v for k, v in ev if k == "reasoning")
        calls = [v for k, v in ev if k == "tool_call"]
        self.assertEqual(reason, "Step1")  # emitted ONCE (no double-thinking!)
        self.assertEqual(calls, [{"name": "get_weather", "arguments": {"city": "Osaka"}}])
        self.assertEqual(u.finish, "tool_calls")
        # completion_tokens includes stage 1 thinking prefix (up to <channel|>) + constrained tool call tokens
        think_prefix_len = stage1.index(tok.str_to_id["<channel|>"]) + 1
        self.assertGreater(u.completion_tokens, think_prefix_len)
        self.assertLessEqual(u.completion_tokens, 128)

    def test_run_constrained_calls_end_logits_in_finally_on_all_exit_paths(self):
        """ChatRunner._run_constrained must call eng.end_logits() on normal return, zero-logits fallback, and exception."""
        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)

        # 1) Normal response_format completion
        eng = MockEngine(tok, preferred_target='{"ok": true}', adversarial_logits=True)
        end_calls = [0]
        eng.end_logits = lambda: end_calls.__setitem__(0, end_calls[0] + 1)
        ev = []
        u = ChatRunner(eng, fmt, seed0=1).run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], temperature=0.0,
                       template_kwargs={"enable_thinking": False}, response_format={"type": "json_object"}),
            lambda k, v: ev.append((k, v)),
        )
        self.assertEqual(json.loads("".join(v for k, v in ev if k == "content")), {"ok": True})
        self.assertEqual(u.finish, "stop")
        self.assertEqual(end_calls[0], 1)

        # 2) Zero-logits fallback early return (allow_zero_fallback=True -> returns None)
        eng_zero = MockEngine(tok, spec_script=tok.encode_chars("plain") + [tok.str_to_id["<|im_end|>"]],
                              adversarial_logits=False)
        eng_zero.prefill_logits = lambda ids, *, reset=True: np.zeros(tok.get_vocab_size(), dtype=np.float32)
        zero_ends = [0]
        eng_zero.end_logits = lambda: zero_ends.__setitem__(0, zero_ends[0] + 1)
        ev_z = []
        ChatRunner(eng_zero, fmt, seed0=1).run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], temperature=0.0,
                       template_kwargs={"enable_thinking": False}, tools=TOOLS, tool_choice="required"),
            lambda k, v: ev_z.append((k, v)),
        )
        self.assertEqual("".join(v for k, v in ev_z if k == "content"), "plain")
        self.assertEqual(zero_ends[0], 1)

        # 3) Exception mid-step_logits still calls end_logits()
        eng_err = MockEngine(tok, preferred_target='{"ok": true}', adversarial_logits=False)
        err_ends = [0]
        eng_err.end_logits = lambda: err_ends.__setitem__(0, err_ends[0] + 1)

        def boom(token_id):
            raise RuntimeError("boom")

        eng_err.step_logits = boom
        with self.assertRaisesRegex(RuntimeError, "boom"):
            ChatRunner(eng_err, fmt, seed0=1).run(
                ChatParams(messages=[{"role": "user", "content": "hi"}], temperature=0.0,
                           template_kwargs={"enable_thinking": False}, response_format={"type": "json_object"}),
                lambda k, v: None,
            )
        self.assertEqual(err_ends[0], 1)

    def test_constrained_over_scheduled_engine_thinking_and_single_tool(self):
        """ChatRunner works over ScheduledEngine for enable_thinking + json_schema and single-tool required call."""
        from yasakani.sched import ScheduledEngine, Scheduler

        tok = MockTokenizer()
        fmt = MockFormatter(tok, is_gemma4=False)
        think_script = tok.encode_chars("Step 1") + [tok.str_to_id["</think>"]] + tok.encode_chars("ignored")
        target_call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}}\n</tool_call>'

        class _SchedMockEngine(MockEngine):
            ms_drafter = False
            supports_save = False

            def plan(self, n_prompt, max_new):
                return max(0, min(int(max_new) - 1, self.max_ctx - int(n_prompt) - 64))

            def ms_open(self, n_slots, *, drafter=True):
                return SimpleNamespace(max_rows=16, drafter=False, max_ctx=self.max_ctx, unsupported=0)

            def ms_load(self, slot):
                pass

            def ms_unload(self, slot, ids):
                pass

            def ms_pass(self, slots, toks, dev=None, *, tops=False):
                from yasakani.engine import MsPass
                return MsPass(argmax=[self.eos_ids[0]] * len(slots), toks=list(toks))

            def ms_commit(self, slots, n_accept):
                pass

            def ms_flush(self):
                pass

            def live_drop(self):
                pass

            def reset(self):
                pass

        eng = _SchedMockEngine(tok, spec_script=think_script, preferred_target=target_call, adversarial_logits=True)
        sched = Scheduler(eng, 2, drafter=False)
        self.addCleanup(sched.close)
        runner = ChatRunner(eng, fmt, seed0=1)
        ev = []
        with ScheduledEngine(sched) as se:
            u = runner.run(
                ChatParams(messages=[{"role": "user", "content": "weather?"}], temperature=0.0,
                           template_kwargs={"enable_thinking": True}, tools=TOOLS, tool_choice="required",
                           parallel_tool_calls=False),
                lambda k, v: ev.append((k, v)),
                eng=se,
            )
        self.assertEqual("".join(v for k, v in ev if k == "reasoning"), "Step 1")
        self.assertEqual([v for k, v in ev if k == "tool_call"],
                         [{"name": "get_weather", "arguments": {"city": "Osaka", "days": 3}}])
        self.assertEqual((u.finish, u.tool_calls), ("tool_calls", 1))
        self.assertIsNone(sched._excl)
        self.assertFalse(sched._excl_logits)


if __name__ == "__main__":
    unittest.main()
