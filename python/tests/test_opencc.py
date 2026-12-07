# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
from __future__ import annotations

import argparse
import os
import random
import types
import unittest
from unittest import mock

import numpy as np

from yasakani import cli, cli_common, inkling2_cli
from yasakani._native import YasakaniError
from yasakani.families.inkling2 import Inkling2BlockStream
from yasakani.opencc_filter import (
    OpenCCError,
    OpenCCStreamFilter,
    libopencc_available,
    open_converter,
    parse_opencc_config,
    resolve_opencc_config,
    should_convert_answer,
)
from yasakani.qwen4_tokenizer import (
    IM_END,
    IM_END_ID,
    IM_START,
    IM_START_ID,
    THINK_C,
    THINK_CLOSE_ID,
    THINK_O,
    THINK_OPEN_ID,
    TOOL_CALL_C,
    TOOL_CALL_CLOSE_ID,
    TOOL_CALL_O,
    TOOL_CALL_OPEN_ID,
    Qwen4OutputStream,
)
from yasakani.textio import OutputStream


class _FakeGreedyConverter:
    """Deterministic greedy longest-match converter for offline CI tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.rules = {
            "皇后": "皇后",
            "太后": "太后",
            "王后": "王后",
            "后来": "後來",
            "后山": "後山",
            "后": "後",
            "来": "來",
            "胜": "勝",
            "发": "發",
            "碎发": "碎髮",
            "极": "極",
            "L型": "L形",
        }
        self._max_len = max(len(k) for k in self.rules)

    def convert(self, text: str) -> str:
        self.calls.append(text)
        out = []
        i = 0
        while i < len(text):
            for length in range(min(self._max_len, len(text) - i), 0, -1):
                sub = text[i : i + length]
                if sub in self.rules:
                    out.append(self.rules[sub])
                    i += length
                    break
            else:
                out.append(text[i])
                i += 1
        return "".join(out)


class _FakeQwen4Tokenizer:
    def __init__(self, pieces: dict[int, str]) -> None:
        self.pieces = dict(pieces)
        self.opencc = None
        self.special_tokens = {
            IM_START: IM_START_ID,
            IM_END: IM_END_ID,
            THINK_O: THINK_OPEN_ID,
            THINK_C: THINK_CLOSE_ID,
            TOOL_CALL_O: TOOL_CALL_OPEN_ID,
            TOOL_CALL_C: TOOL_CALL_CLOSE_ID,
        }

    def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
        out = []
        for tid in ids:
            t = int(tid)
            if t in self.pieces:
                out.append(self.pieces[t])
        return "".join(out)

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return self.pieces.get(int(token_id), "").encode("utf-8")


class _FakePackTok:
    def __init__(self, pieces: dict[int, str]) -> None:
        self.pieces = dict(pieces)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self.pieces.get(int(tid), "") for tid in ids)


class OpenCCConfigAndFilterTests(unittest.TestCase):
    def test_parse_and_resolve_config(self):
        self.assertIsNone(parse_opencc_config(None))
        self.assertIsNone(parse_opencc_config("none"))
        self.assertIsNone(parse_opencc_config("OFF"))
        self.assertEqual(parse_opencc_config("s2tw"), "s2tw")
        self.assertEqual(parse_opencc_config("s2twp"), "s2twp")
        self.assertEqual(parse_opencc_config("/srv/custom.json"), "/srv/custom.json")
        self.assertEqual(parse_opencc_config("/srv/OpenCC configs/custom.json"), "/srv/OpenCC configs/custom.json")
        with self.assertRaises(YasakaniError):
            parse_opencc_config("bogus")
        with self.assertRaises(YasakaniError):
            parse_opencc_config("bad config")
        with self.assertRaises(YasakaniError):
            parse_opencc_config("/srv/bad\tconfig.json")

        with mock.patch.dict(os.environ, {"YASAKANI_OPENCC": "s2tw"}):
            self.assertEqual(resolve_opencc_config(argparse.Namespace(opencc=None)), "s2tw")
            self.assertIsNone(resolve_opencc_config(argparse.Namespace(opencc="none")))

    def test_stream_filter_ascii_bypass_and_boundary_invariance(self):
        conv = _FakeGreedyConverter()
        filt = OpenCCStreamFilter(conv)
        self.assertEqual(filt.feed("Hello, world!\n"), "Hello, world!\n")
        self.assertEqual(conv.calls, [])

        samples = [
            "皇后后来在后山。",
            "后" * 40 + "山" + "来" * 35 + "。",
            "后は",
            "后🎉",
        ]
        for text in samples:
            c = _FakeGreedyConverter()
            expected = c.convert(text)
            for size in (1, 2, 5):
                f = OpenCCStreamFilter(c)
                out = "".join(f.feed(text[i : i + size]) for i in range(0, len(text), size)) + f.flush()
                self.assertEqual(out, expected)

    def test_custom_non_preset_dict_handles_mixed_script_keys(self):
        class _CustomConv(_FakeGreedyConverter):
            is_builtin_preset = False

            def __init__(self):
                super().__init__()
                self.rules["学会"] = "學會"
                self.rules["3D打印"] = "3D列印"
                self._max_len = max(len(k) for k in self.rules)

        conv = _CustomConv()
        text = "后来学会3D打印。"
        for size in (1, 2, 4):
            filt = OpenCCStreamFilter(conv)
            out = "".join(filt.feed(text[i : i + size]) for i in range(0, len(text), size)) + filt.flush()
            self.assertEqual(out, "後來學會3D列印。")


class StreamIntegrationTests(unittest.TestCase):
    def test_qwen4_output_stream_converts_prose_and_preserves_tool_call(self):
        pieces = {
            1: "之",
            2: "后",
            3: "\n\n",
            4: "皇",
            5: "后",
            6: "，",
            7: "后",
            8: "山",
            9: "<function=read>\n<parameter=path>\n后山/碎发.txt\n</parameter>\n</function>\n",
            10: "极",
            11: "好",
        }
        tok = _FakeQwen4Tokenizer(pieces)
        conv = _FakeGreedyConverter()
        tok.opencc = conv
        tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        st = Qwen4OutputStream(tok, in_reasoning=True, tools=tools, strip_leading_answer_newlines=True)

        seq = [1, 2, THINK_CLOSE_ID, 3, 4, 5, 6, 7, 8, TOOL_CALL_OPEN_ID, 9, TOOL_CALL_CLOSE_ID, 10, 11, IM_END_ID]
        events = []
        for i in range(1, len(seq) + 1):
            events.extend(st.feed(seq[:i], final=(i == len(seq))))

        reasoning = "".join(v for k, v in events if k == "reasoning")
        content = "".join(v for k, v in events if k == "content")
        calls = [v for k, v in events if k == "tool_call"]
        self.assertEqual(reasoning, "之後")
        self.assertEqual(content, "皇后，後山極好")
        self.assertEqual(calls, [{"name": "read", "arguments": {"path": "后山/碎发.txt"}}])

        # opencc=False explicitly disables tok.opencc inheritance
        st_raw = Qwen4OutputStream(tok, in_reasoning=False, opencc=False)
        raw_ev = st_raw.feed([7, 8, IM_END_ID], final=True)
        self.assertEqual("".join(v for k, v in raw_ev if k == "content"), "后山")

        # tools=None (parse_tools=False): raw <tool_call>...</tool_call> stays verbatim while surrounding prose converts
        st_no_tools = Qwen4OutputStream(tok, in_reasoning=False, tools=None)
        ev_nt = st_no_tools.feed([4, 5, 6, 7, 8, TOOL_CALL_OPEN_ID, 9, TOOL_CALL_CLOSE_ID, 10, 11, IM_END_ID], final=True)
        self.assertEqual(
            "".join(v for k, v in ev_nt if k == "content"),
            "皇后，後山<tool_call><function=read>\n<parameter=path>\n后山/碎发.txt\n</parameter>\n</function>\n</tool_call>極好",
        )

        # convert_answer=False (structured response_format) bypasses answer conversion while preserving reasoning
        st_struct = Qwen4OutputStream(tok, in_reasoning=True, tools=None, convert_answer=False)
        ev_st = st_struct.feed([1, 2, THINK_CLOSE_ID, 7, 8, IM_END_ID], final=True)
        self.assertEqual("".join(v for k, v in ev_st if k == "reasoning"), "之後")
        self.assertEqual("".join(v for k, v in ev_st if k == "content"), "后山")

        self.assertFalse(should_convert_answer(types.SimpleNamespace(response_format={"type": "json_schema"})))
        self.assertFalse(should_convert_answer(types.SimpleNamespace(response_format={"type": "json_object"})))
        self.assertTrue(should_convert_answer(types.SimpleNamespace(response_format={"type": "text"})))
        self.assertTrue(should_convert_answer(types.SimpleNamespace(response_format=None)))

    def test_textio_output_stream_preserves_tool_block_and_gemma4_header(self):
        pieces = {
            1: "之",
            2: "后",
            3: "</think>",
            4: "\n\n",
            5: "后",
            6: "来",
            7: "<tool_",
            8: "call>",
            9: "<function=r><parameter=q>后山/碎发</parameter></function>",
            10: "</tool_call>",
            11: "极",
            12: "好",
        }
        tok = _FakePackTok(pieces)
        conv = _FakeGreedyConverter()
        fmt = types.SimpleNamespace(tok=tok, is_gemma4=False, think_start=90, think_end=3, opencc=conv)
        st = OutputStream(fmt, in_reasoning=True)
        seq = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, IM_END_ID], dtype=np.int32)
        ev = []
        for k in range(1, len(seq) + 1):
            ev.extend(st.feed(seq[:k], final=(k == len(seq))))
        self.assertEqual("".join(v for k, v in ev if k == "reasoning"), "之後")
        self.assertEqual(
            "".join(v for k, v in ev if k == "content"),
            "後來<tool_call><function=r><parameter=q>后山/碎发</parameter></function></tool_call>極好",
        )

        # Gemma 4 header stripping + short non-header text flush cleanly without double-feeding OpenCC
        g4_pieces = {1: "thou", 2: "后", 3: "ght\n", 4: "后", 5: "山", 99: "<channel|>"}
        g4_fmt = types.SimpleNamespace(tok=_FakePackTok(g4_pieces), is_gemma4=True, think_start=98, think_end=99, opencc=conv)
        st_inc = OutputStream(g4_fmt, in_reasoning=True, g4_strip_header=True)
        ev_inc = st_inc.feed(np.array([1, 2, 99], dtype=np.int32), final=True)
        self.assertEqual("".join(v for k, v in ev_inc if k == "reasoning"), "thou後")

        st_ok = OutputStream(g4_fmt, in_reasoning=True, g4_strip_header=True)
        ev_ok = st_ok.feed(np.array([1, 3, 4, 5, 99], dtype=np.int32), final=True)
        self.assertEqual("".join(v for k, v in ev_ok if k == "reasoning"), "後山")

    def test_inkling2_block_stream_converts_text_and_keeps_call_verbatim(self):
        pieces = {
            200001: "<|message_model|>",
            200008: "<|content_thinking|>",
            200009: "<|content_text|>",
            200010: "<|end_message|>",
            200011: "<|content_invoke_tool_json|>",
            1: "后",
            2: "来",
            3: "read",
            4: '{"name":"read","args":{"p":"后山/碎发"}}',
        }
        tok = _FakePackTok(pieces)

        class _FakeInkFmt:
            def __init__(self, opencc):
                self.tok = tok
                self.opencc = opencc
                self.msg_model = 200001
                self.think_start = 200008
                self.content_text = 200009
                self.im_end = 200010
                self.model_end_sampling = 200006
                self.tool_call_open = 200011

            def decode(self, ids) -> str:
                return tok.decode(ids)

        conv = _FakeGreedyConverter()
        fmt = _FakeInkFmt(conv)
        st = Inkling2BlockStream(fmt, mode="hf", hidden_ids=(200006,), tools=True)
        seq = [200001, 200008, 1, 2, 200010, 200001, 200009, 1, 2, 200010, 200001, 3, 200011, 4, 200010]
        ev = st.feed(seq, final=True)
        self.assertEqual("".join(v for k, v in ev if k == "reasoning"), "後來")
        self.assertEqual("".join(v for k, v in ev if k == "content"), "後來")
        calls = [v for k, v in ev if k == "tool_call"]
        self.assertEqual(calls, [{"name": "read", "arguments": {"p": "后山/碎发"}}])

        # pack mode with tools=False emits call block as content verbatim without OpenCC mutation
        pack_pieces = {
            200001: "<|message_model|>",
            200008: "<|content_thinking|>",
            200009: "<|content_text|>",
            200010: "<|end_message|>",
            200011: "<|content_invoke_tool_json|>",
            1: "后",
            2: "来",
            4: '{"name":"read","args":{"p":"后山/碎发"}}',
        }
        pack_tok = _FakePackTok(pack_pieces)
        pack_fmt = types.SimpleNamespace(
            tok=pack_tok,
            opencc=conv,
            msg_model=200001,
            think_start=200008,
            content_text=200009,
            im_end=200010,
            model_end_sampling=200006,
            tool_call_open=200011,
            decode=pack_tok.decode,
        )
        st_pack = Inkling2BlockStream(pack_fmt, mode="pack", hidden_ids=(200006,), tools=False)
        ev_pk = st_pack.feed([200001, 200009, 1, 2, 200010, 200001, 200011, 4, 200010], final=True)
        self.assertEqual("".join(v for k, v in ev_pk if k == "content"), '後來{"name":"read","args":{"p":"后山/碎发"}}')

        # OutputStream convert_answer=False keeps reasoning converted and answer untouched
        out_fmt = types.SimpleNamespace(
            tok=_FakePackTok({1: "之", 2: "后", 3: "</think>", 4: "后", 5: "山"}),
            is_gemma4=False,
            think_start=90,
            think_end=3,
            opencc=conv,
        )
        st_textio = OutputStream(out_fmt, in_reasoning=True, convert_answer=False)
        ev_tio = st_textio.feed(np.array([1, 2, 3, 4, 5, IM_END_ID], dtype=np.int32), final=True)
        self.assertEqual("".join(v for k, v in ev_tio if k == "reasoning"), "之後")
        self.assertEqual("".join(v for k, v in ev_tio if k == "content"), "后山")


class OpenCCCliValidationTests(unittest.TestCase):
    def test_cli_accepts_serve_chat_and_refuses_selfcheck_bench(self):
        parser = cli.build_parser()
        args = parser.parse_args(["serve", "--opencc", "s2tw"])
        self.assertEqual(args.opencc, "s2tw")
        cli_common.validate_family_options("qwen4", "serve", args)
        cli_common.validate_family_options("inkling2", "chat", parser.parse_args(["chat", "--opencc", "s2tw"]))
        inkling2_cli.refuse_unsupported(args)

        for cmd in ("selfcheck", "bench"):
            ns = argparse.Namespace(cmd=cmd, opencc="s2tw")
            with self.assertRaisesRegex(YasakaniError, "--opencc"):
                cli_common.validate_family_options("qwen4", cmd, ns)


@unittest.skipUnless(libopencc_available(), "libopencc shared library not installed")
class LiveLibOpenCCTests(unittest.TestCase):
    def test_s2tw_live_cases_and_random_chunks(self):
        with open_converter("s2tw") as conv:
            text = (
                "他站在后山，后来白衣胜雪，额前碎发微扬，极好。"
                "皇后、太后、王后、母后、影后、歌后、后羿皆在。後発・開発。"
            )
            expected = (
                "他站在後山，後來白衣勝雪，額前碎髮微揚，極好。"
                "皇后、太后、王后、母后、影后、歌后、后羿皆在。後発・開発。"
            )
            self.assertEqual(conv.convert(text), expected)
            rng = random.Random(7)
            for _ in range(15):
                filt = OpenCCStreamFilter(conv)
                out, i = [], 0
                while i < len(text):
                    step = rng.randint(1, 4)
                    out.append(filt.feed(text[i : i + step]))
                    i += step
                out.append(filt.flush())
                self.assertEqual("".join(out), expected)

    def test_missing_config_raises_opencc_error(self):
        with self.assertRaises(OpenCCError):
            open_converter("/nonexistent/opencc_missing.json")


if __name__ == "__main__":
    unittest.main()
