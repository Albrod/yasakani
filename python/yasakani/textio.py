# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Text <-> ids: the chat template, the tokenizer, and incremental decoding of the output stream.

Only ``tokenizers`` and ``jinja2`` are needed (no torch, no transformers).  The chat template is the model's own
(``chat_template.jinja`` or the ``chat_template`` entry of ``tokenizer_config.json``) and is rendered the way Hugging Face does.
"""
from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ._native import YasakaniError
from .runtime import EOS_IDS, GEMMA4_ARCH, HF_INKLING2_ARCH, IM_START, is_gemma4_folder, is_hf_inkling2_folder


def _raise_exception(message):
    from jinja2.exceptions import TemplateError
    raise TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class ChatFormatter:
    """Chat template + tokenizer of one model folder."""

    def __init__(self, folder):
        from jinja2.ext import loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
        d = Path(folder)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        cfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
        tpl_file = d / "chat_template.jinja"
        template = tpl_file.read_text(encoding="utf-8") if tpl_file.is_file() else cfg.get("chat_template")
        if isinstance(template, list):                               # named templates: use "default"
            template = {t.get("name"): t.get("template") for t in template}.get("default")
        if not isinstance(template, str) or not template.strip():
            raise YasakaniError("no chat template found in " + str(d))
        # a folder of the published Inkling-2 weights without yasakani.json (the engine of #28; runtime.is_hf_inkling2_folder)
        self.hf_inkling2 = is_hf_inkling2_folder(d)
        self.is_gemma4 = (not self.hf_inkling2) and is_gemma4_folder(d)
        self.arch = HF_INKLING2_ARCH if self.hf_inkling2 else (GEMMA4_ARCH if self.is_gemma4 else "qwen35")
        if self.hf_inkling2:
            template = template.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", "")
            template = template.replace("{% generation %}", "").replace("{% endgeneration %}", "")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise_exception
        env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
        self.template = env.from_string(template)
        self.bos_token = cfg.get("bos_token")
        self.eos_token = cfg.get("eos_token")
        if self.hf_inkling2:
            self.im_start = self.token_id("<|message_user|>")
            self.im_end = self.token_id("<|end_message|>")
            self.think_start = self.token_id("<|content_thinking|>")
            self.think_end = self.token_id("<|end_message|>")
            self.msg_model = self.token_id("<|message_model|>")
            self.content_text = self.token_id("<|content_text|>")
            self.tool_call_open = self.token_id("<|content_invoke_tool_json|>")
            self.model_end_sampling = self.token_id("<|content_model_end_sampling|>")
        elif self.is_gemma4:
            self.im_start = self.token_id("<|turn>")
            self.im_end = self.token_id("<turn|>")
            self.think_start = self.token_id("<|channel>")
            self.think_end = self.token_id("<channel|>")
            self.msg_model = -1
            self.content_text = -1
            self.tool_call_open = self.token_id("<|tool_call>")
            self.model_end_sampling = -1
        else:
            self.im_start = self.token_id("<|im_start|>")
            self.im_end = self.token_id("<|im_end|>")
            self.think_start = self.token_id("<think>")
            self.think_end = self.token_id("</think>")
            self.msg_model = -1
            self.content_text = -1
            self.tool_call_open = -1
            self.model_end_sampling = -1
            if self.im_start != IM_START or self.im_end != EOS_IDS[0]:
                raise YasakaniError("this tokenizer does not match the engine (<|im_start|>=%s, <|im_end|>=%s)" % (self.im_start, self.im_end))
        self.digit_ids = np.array([self.token_id(str(i)) for i in range(10)], np.int32)

    def token_id(self, token: str) -> int:
        i = self.tok.token_to_id(token)
        if i is None:
            raise YasakaniError("the tokenizer has no token " + token)
        return int(i)

    def render(self, messages: Sequence[dict], *, add_generation_prompt: bool = True, **template_kwargs) -> str:
        return self.template.render(messages=list(messages), add_generation_prompt=add_generation_prompt, bos_token=self.bos_token,
                                    eos_token=self.eos_token, **template_kwargs)

    def encode(self, text: str) -> np.ndarray:
        return np.asarray(self.tok.encode(text, add_special_tokens=False).ids, np.int32)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def prompt(self, messages: Sequence[dict], **template_kwargs) -> Tuple[np.ndarray, bool]:
        """(prompt ids, starts inside the thinking block).  The model's template ends an open thinking block with ``<think>``."""
        if self.hf_inkling2:
            kw = dict(template_kwargs)
            en_think = kw.pop("enable_thinking", None)
            if en_think is False and "reasoning_effort" not in kw:
                kw["reasoning_effort"] = "none"
            text = self.render(messages, add_generation_prompt=False, **kw)
            return self.encode(text), False
        text = self.render(messages, add_generation_prompt=True, **template_kwargs)
        if self.is_gemma4:
            return self.encode(text), text.endswith("<|channel>thought\n")
        return self.encode(text), text.rstrip().endswith("<think>")


class StreamDecoder:
    """Incremental detokenizer: ``push(new_ids)`` returns the text that became complete (a character split over several ids is held
    back until it is whole).  ``flush()`` returns whatever is left.  Work per call is bounded by the held-back window."""

    def __init__(self, tok):
        self.tok = tok
        self.ids: List[int] = []
        self.prefix = 0                  # start of the window that is decoded again
        self.read = 0                    # ids before this are already emitted

    def _dec(self, a: int, b: Optional[int] = None) -> str:
        return self.tok.decode(self.ids[a:b], skip_special_tokens=False)

    def push(self, new_ids: Iterable[int]) -> str:
        self.ids.extend(int(i) for i in new_ids)
        if len(self.ids) == self.read:
            return ""
        old = self._dec(self.prefix, self.read)
        new = self._dec(self.prefix)
        if len(new) > len(old) and not new.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return new[len(old):]
        return ""

    def flush(self) -> str:
        if len(self.ids) == self.read:
            return ""
        old = self._dec(self.prefix, self.read)
        new = self._dec(self.prefix)
        self.prefix = self.read = len(self.ids)
        return new[len(old):]


class OutputStream:
    """Turns the growing id array of one generation into ``("reasoning", text)`` / ``("content", text)`` pieces, one piece per id
    that completes some text.  Ids before the ``</think>`` id are the reasoning, ids after it the answer; stop ids are never shown."""

    def __init__(self, fmt: ChatFormatter, in_reasoning: bool, hidden_ids: Sequence[int] = EOS_IDS,
                 *, g4_strip_header: Optional[bool] = None):
        self.fmt = fmt
        self.in_reasoning = in_reasoning
        self.hidden = frozenset(int(i) for i in hidden_ids)
        self.reason = StreamDecoder(fmt.tok)
        self.answer = StreamDecoder(fmt.tok)
        self.seen = 0
        self._lead = True                # drop the newlines the model writes after </think>
        if not getattr(fmt, "is_gemma4", False):
            self._g4_hdr = ""
        elif g4_strip_header is True:
            self._g4_hdr = "strip"
        elif g4_strip_header is False:
            self._g4_hdr = "done"
        else:
            self._g4_hdr = "done" if in_reasoning else "wait"
        self._g4_hdr_buf = ""
        self.think_start_at: Optional[int] = None
        self.think_end_at: Optional[int] = None

    def _reason_text(self, text: str) -> str:
        if self._g4_hdr == "strip":
            self._g4_hdr_buf = getattr(self, "_g4_hdr_buf", "") + text
            if len(self._g4_hdr_buf) < len("thought\n") and "thought\n".startswith(self._g4_hdr_buf):
                return ""
            self._g4_hdr = "done"
            out = self._g4_hdr_buf
            if out.startswith("thought\n"):
                out = out[len("thought\n"):]
            self._g4_hdr_buf = ""
            return out
        return text

    def _flush_reason(self) -> str:
        tail = self._reason_text(self.reason.flush())
        if self._g4_hdr == "strip":
            self._g4_hdr = "done"
            buf = getattr(self, "_g4_hdr_buf", "")
            self._g4_hdr_buf = ""
            if buf and not "thought\n".startswith(buf):
                tail = buf + tail
        return tail

    def _answer_text(self, text: str) -> str:
        if self._lead:
            text = text.lstrip("\n")
            if text:
                self._lead = False
        return text

    def feed(self, ids: np.ndarray, final: bool = False) -> List[Tuple[str, str]]:
        events: List[Tuple[str, str]] = []
        new = [int(x) for x in ids[self.seen:]]
        base = self.seen
        self.seen = len(ids)
        run: List[int] = []

        def emit_run():
            # one piece per id, so that a client that counts the pieces of a stream counts tokens, as with other servers
            # (an id that does not complete a character gives no piece: its text comes with the id that completes it)
            nonlocal run
            for t in run:
                if self.in_reasoning:
                    piece = self._reason_text(self.reason.push((t,)))
                    if piece:
                        events.append(("reasoning", piece))
                else:
                    piece = self._answer_text(self.answer.push((t,)))
                    if piece:
                        events.append(("content", piece))
            run = []

        is_g4 = bool(getattr(self.fmt, "is_gemma4", False))
        for k, t in enumerate(new):
            if t in self.hidden:
                continue
            if is_g4 and not self.in_reasoning and t == self.fmt.think_start:
                emit_run()
                self.in_reasoning = True
                if self.think_start_at is None:
                    self.think_start_at = base + k
                self._g4_hdr = "strip"
                self._g4_hdr_buf = ""
                continue
            if self.in_reasoning and t == self.fmt.think_end:
                emit_run()
                tail = self._flush_reason()
                if tail:
                    events.append(("reasoning", tail))
                self.in_reasoning = False
                self.think_end_at = base + k
                continue
            run.append(t)
        emit_run()
        if final:
            tail = self._flush_reason() if self.in_reasoning else ""
            if tail:
                events.append(("reasoning", tail))
            tail = self._answer_text(self.answer.flush())
            if tail:
                events.append(("content", tail))
        return events


class Inkling2OutputStream:
    """Incremental parser for Inkling-2 structured message blocks (thinking, text, and JSON tool invocations)."""

    def __init__(self, fmt: ChatFormatter, hidden_ids: Sequence[int] = (200006, 199999), tools: bool = True):
        self.fmt = fmt
        self.hidden = frozenset(int(i) for i in hidden_ids)
        self.tools = bool(tools)
        self.reason = StreamDecoder(fmt.tok)
        self.answer = StreamDecoder(fmt.tok)
        self.tool = StreamDecoder(fmt.tok)
        self.tool_parts: List[str] = []
        self.tool_name: str = ""
        self.hdr_ids: List[int] = []
        self.state = "header"
        self.seen = 0
        self.reasoning_tokens = 0
        self.in_reasoning = False
        self.think_end_at: Optional[int] = None

    def _emit_tool(self, events: List[Tuple[str, object]], *, allow_text_fallback: bool = True) -> None:
        header_name = self.tool_name
        self.tool_name = ""
        tail = self.tool.flush()
        if tail:
            self.tool_parts.append(tail)
        raw = "".join(self.tool_parts).strip()
        self.tool_parts.clear()
        if not raw:
            return
        try:
            obj = json.loads(raw)
        except ValueError:
            if allow_text_fallback:
                events.append(("content", raw))
            return
        if not isinstance(obj, dict):
            if allow_text_fallback:
                events.append(("content", raw))
            return
        name = obj.get("name") if isinstance(obj.get("name"), str) and obj.get("name") else header_name
        if not name:
            if allow_text_fallback:
                events.append(("content", raw))
            return
        if "args" in obj or "arguments" in obj:
            args = obj.get("args", obj.get("arguments"))
        elif "name" not in obj:
            args = obj
        else:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"raw": args}
        if not isinstance(args, dict):
            args = {}
        events.append(("tool_call", {"name": name, "arguments": args}))

    def feed(self, ids: np.ndarray, final: bool = False) -> List[Tuple[str, object]]:
        events: List[Tuple[str, object]] = []
        new = [int(x) for x in ids[self.seen:]]
        self.seen = len(ids)

        def push_token(tok_id: int) -> None:
            if self.state == "thinking":
                self.reasoning_tokens += 1
                piece = self.reason.push((tok_id,))
                if piece:
                    events.append(("reasoning", piece))
            elif self.state == "text" or self.state == "idle":
                piece = self.answer.push((tok_id,))
                if piece:
                    events.append(("content", piece))
            elif self.state == "tool":
                piece = self.tool.push((tok_id,))
                if piece:
                    self.tool_parts.append(piece)
            elif self.state == "header":
                self.hdr_ids.append(tok_id)

        for t in new:
            if t in self.hidden:
                if self.state == "tool":
                    self._emit_tool(events, allow_text_fallback=False)
                    self.state = "idle"
                continue
            if t == self.fmt.msg_model:
                if self.state == "tool":
                    self._emit_tool(events, allow_text_fallback=not self.tools)
                elif self.state == "thinking":
                    tail = self.reason.flush()
                    if tail:
                        events.append(("reasoning", tail))
                elif self.state in ("text", "idle"):
                    tail = self.answer.flush()
                    if tail:
                        events.append(("content", tail))
                elif self.state == "header" and self.hdr_ids:
                    txt = self.fmt.decode(self.hdr_ids)
                    if txt:
                        events.append(("content", txt))
                self.hdr_ids.clear()
                self.state = "header"
                self.in_reasoning = False
                continue
            if t == self.fmt.think_start:
                self.hdr_ids.clear()
                self.reason = StreamDecoder(self.fmt.tok)
                self.state = "thinking"
                self.in_reasoning = True
                continue
            if t == self.fmt.content_text:
                self.hdr_ids.clear()
                self.answer = StreamDecoder(self.fmt.tok)
                self.state = "text"
                self.in_reasoning = False
                continue
            if t == self.fmt.tool_call_open:
                self.tool_name = self.fmt.decode(self.hdr_ids).strip() if self.hdr_ids else ""
                self.hdr_ids.clear()
                self.tool = StreamDecoder(self.fmt.tok)
                self.tool_parts.clear()
                self.state = "tool"
                self.in_reasoning = False
                continue
            if t == self.fmt.im_end:
                if self.state == "thinking":
                    tail = self.reason.flush()
                    if tail:
                        events.append(("reasoning", tail))
                    self.think_end_at = self.seen
                elif self.state == "text" or self.state == "idle":
                    tail = self.answer.flush()
                    if tail:
                        events.append(("content", tail))
                elif self.state == "tool":
                    self._emit_tool(events, allow_text_fallback=not self.tools)
                elif self.state == "header" and self.hdr_ids:
                    txt = self.fmt.decode(self.hdr_ids)
                    if txt:
                        events.append(("content", txt))
                self.hdr_ids.clear()
                self.state = "idle"
                self.in_reasoning = False
                continue
            push_token(t)

        if final:
            if self.state == "thinking":
                tail = self.reason.flush()
                if tail:
                    events.append(("reasoning", tail))
            elif self.state in ("text", "idle"):
                tail = self.answer.flush()
                if tail:
                    events.append(("content", tail))
            elif self.state == "tool":
                self._emit_tool(events, allow_text_fallback=False)
            self.hdr_ids.clear()
            self.state = "idle"
        return events


# ---- tool calls -------------------------------------------------------------------------------------------------------------------
# The model's chat template asks for tool calls in this form (text inside the answer):
#
#     <tool_call>
#     <function=NAME>
#     <parameter=KEY>
#     value (may span several lines)
#     </parameter>
#     </function>
#     </tool_call>
#
# ToolCallFilter takes the answer text as it is streamed and splits it into plain text and complete tool calls.
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
GEMMA4_TOOL_OPEN, GEMMA4_TOOL_CLOSE = "<|tool_call>", "<tool_call|>"
_GEMMA4_LEGACY_OPEN, _GEMMA4_LEGACY_CLOSE = "<|call>", "<call|>"
_GEMMA4_QUOTE = '<|"|>'
_FUNCTION = re.compile(r"<function=([^>\n]+)>")
_PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)
_PARAMETER_OPEN = re.compile(r"<parameter=([^>\n]+)>")
_GEMMA4_CALL = re.compile(r"^\s*call:([^\s{]+)\s*(\{.*\})\s*$", re.S)
_G4_NUM_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")


def tool_schemas(tools: Optional[Sequence[dict]]) -> Dict[str, dict]:
    """name -> {parameter name: JSON schema} of OpenAI-style tool definitions."""
    out: Dict[str, dict] = {}
    for t in tools or ():
        f = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if isinstance(f, dict) and isinstance(f.get("name"), str):
            params = f.get("parameters") if isinstance(f.get("parameters"), dict) else {}
            props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
            out[f["name"]] = props
    return out


def _is_string_schema(schema) -> bool:
    if not isinstance(schema, dict):
        return False
    t = schema.get("type")
    if isinstance(t, str):
        return t == "string"
    if isinstance(t, list):
        return bool(t) and all(x in ("string", "null") for x in t) and "string" in t
    for comb in ("anyOf", "oneOf"):
        branches = schema.get(comb)
        if isinstance(branches, list) and branches and all(isinstance(b, dict) for b in branches):
            btypes: List[Optional[str]] = []
            for b in branches:
                bt = b.get("type")
                if isinstance(bt, str):
                    btypes.append(bt)
                elif isinstance(bt, list) and all(isinstance(x, str) for x in bt):
                    btypes.extend(bt)
                else:
                    btypes.append(None)
            if btypes and all(x in ("string", "null") for x in btypes) and "string" in btypes:
                return True
    return False


def convert_parameter(value: str, schema) -> object:
    """The text of one <parameter> block as a JSON value.  A parameter declared as a string stays text; anything else is read as
    JSON when it is JSON (numbers, booleans, lists, objects) and stays text when it is not.  A parameter declared as a boolean
    (or one that may be null) also takes Python's spelling, which the model sometimes writes: True, False, None."""
    if _is_string_schema(schema):
        return value
    if isinstance(schema, dict):
        t = schema.get("type")
        types = [t] if isinstance(t, str) else t if isinstance(t, list) else []
        word = value.strip()
        if word in ("True", "False") and "boolean" in types:
            return word == "True"
        if word == "None" and "null" in types:
            return None
    try:
        v = json.loads(value)
    except (ValueError, TypeError):
        return value
    if isinstance(v, str) and not isinstance(schema, dict):
        return value                                   # no declaration: keep what the model wrote, quotes included
    return v


def parse_tool_call(block: str, schemas: Dict[str, dict]) -> Optional[dict]:
    """The inside of one <tool_call> block -> {"name": ..., "arguments": {...}}, or None when it is not a call."""
    # A block that starts with "{" is the JSON form only, so a <function=...> inside one of its values is not a call.  Other
    # blocks may have text before the tag (a sentence, a second <tool_call>), as before.
    m = None if block.lstrip().startswith("{") else _FUNCTION.search(block)
    if m:
        name = m.group(1).strip()
        props = schemas.get(name) or {}
        args = {}
        for key, value in _PARAMETER.findall(block[m.end():]):
            key = key.strip()
            args[key] = convert_parameter(value, props.get(key))
        return {"name": name, "arguments": args} if name else None
    text = block.strip()
    if text.startswith("{"):                              # the JSON form some models fall back to
        try:
            d = json.loads(text)
        except ValueError:
            return None
        if isinstance(d, dict) and isinstance(d.get("name"), str) and d["name"]:
            args = d.get("arguments", d.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    return None
            if args is None:
                args = {}
            if isinstance(args, dict):
                return {"name": d["name"], "arguments": args}
    return None


def _parse_gemma4_object(text: str) -> Optional[dict]:
    """Recursive-descent parser for Gemma 4 argument objects: ``{key:<|"|>val<|"|>,num:2,nested:{a:true},arr:[1,<|"|>x<|"|>]}``."""
    n = len(text)
    dec = json.JSONDecoder()

    def skip_ws(pos: int) -> int:
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        return pos

    def parse_key(pos: int) -> Tuple[Optional[str], int]:
        pos = skip_ws(pos)
        if pos >= n:
            return None, pos
        if text.startswith(_GEMMA4_QUOTE, pos):
            start = pos + len(_GEMMA4_QUOTE)
            end = text.find(_GEMMA4_QUOTE, start)
            if end < 0:
                return None, pos
            return text[start:end], end + len(_GEMMA4_QUOTE)
        if text[pos] == '"':
            try:
                val, nxt = dec.raw_decode(text, pos)
            except ValueError:
                return None, pos
            return (val, nxt) if isinstance(val, str) else (None, pos)
        start = pos
        while pos < n and text[pos] not in ":{}[], \t\r\n":
            pos += 1
        if pos == start:
            return None, pos
        return text[start:pos], pos

    def parse_val(pos: int) -> Tuple[bool, object, int]:
        pos = skip_ws(pos)
        if pos >= n:
            return False, None, pos
        if text.startswith(_GEMMA4_QUOTE, pos):
            start = pos + len(_GEMMA4_QUOTE)
            end = text.find(_GEMMA4_QUOTE, start)
            if end < 0:
                return False, None, pos
            return True, text[start:end], end + len(_GEMMA4_QUOTE)
        ch = text[pos]
        if ch == '"':
            try:
                val, nxt = dec.raw_decode(text, pos)
            except ValueError:
                return False, None, pos
            return True, val, nxt
        if ch == "{":
            return parse_obj(pos)
        if ch == "[":
            return parse_arr(pos)
        for lit, val in (("true", True), ("false", False), ("null", None)):
            if text.startswith(lit, pos):
                end = pos + len(lit)
                if end == n or text[end] in ",}] \t\r\n":
                    return True, val, end
        m = _G4_NUM_RE.match(text, pos)
        if m:
            end = m.end()
            if end == n or text[end] in ",}] \t\r\n":
                try:
                    return True, json.loads(m.group(0)), end
                except ValueError:
                    return False, None, pos
        return False, None, pos

    def parse_arr(pos: int) -> Tuple[bool, list, int]:
        pos = skip_ws(pos)
        if pos >= n or text[pos] != "[":
            return False, [], pos
        pos = skip_ws(pos + 1)
        out: list = []
        if pos < n and text[pos] == "]":
            return True, out, pos + 1
        while pos < n:
            ok, val, pos = parse_val(pos)
            if not ok:
                return False, [], pos
            out.append(val)
            pos = skip_ws(pos)
            if pos < n and text[pos] == ",":
                pos += 1
                continue
            if pos < n and text[pos] == "]":
                return True, out, pos + 1
            return False, [], pos
        return False, [], pos

    def parse_obj(pos: int) -> Tuple[bool, dict, int]:
        pos = skip_ws(pos)
        if pos >= n or text[pos] != "{":
            return False, {}, pos
        pos = skip_ws(pos + 1)
        out: dict = {}
        if pos < n and text[pos] == "}":
            return True, out, pos + 1
        while pos < n:
            key, pos = parse_key(pos)
            if key is None:
                return False, {}, pos
            pos = skip_ws(pos)
            if pos >= n or text[pos] != ":":
                return False, {}, pos
            ok, val, pos = parse_val(pos + 1)
            if not ok:
                return False, {}, pos
            out[key] = val
            pos = skip_ws(pos)
            if pos < n and text[pos] == ",":
                pos += 1
                continue
            if pos < n and text[pos] == "}":
                return True, out, pos + 1
            return False, {}, pos
        return False, {}, pos

    ok, obj, end = parse_obj(0)
    if ok and skip_ws(end) == n and isinstance(obj, dict):
        return obj
    return None


def parse_gemma4_tool_call(block: str) -> Optional[dict]:
    """Parse the inside of a Gemma 4 ``<|tool_call>call:<name>{...}<tool_call|>`` block."""
    m = _GEMMA4_CALL.match(block)
    if not m:
        return None
    name = m.group(1).strip()
    if not name:
        return None
    body = m.group(2)
    args = _parse_gemma4_object(body)
    if args is None:
        try:
            parsed = json.loads(body)
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        args = parsed
    return {"name": name, "arguments": args}


def _in_json_string(s: str) -> bool:
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
    return in_str


def _is_close_inside_value(candidate: str, *, is_gemma4: bool) -> bool:
    """Return True if a candidate close tag falls inside an open parameter/string value rather than ending the call."""
    if is_gemma4:
        return (candidate.count(_GEMMA4_QUOTE) % 2) == 1
    if candidate.lstrip().startswith("{"):
        return _in_json_string(candidate)
    m = _FUNCTION.search(candidate)
    if m is None:
        return False
    body = candidate[m.end():]
    last_open = -1
    for pm in _PARAMETER_OPEN.finditer(body):
        last_open = pm.end()
    if last_open < 0:
        return False
    return body.find("</parameter>", last_open) < 0


class ToolCallFilter:
    """``push(text)`` returns a list of ``("content", text)`` and ``("tool_call", {"name", "arguments"})`` items.  Text that might be
    the start of a tool call (and white space that might only separate the text from a call) is held back until it is decided.
    ``flush()`` returns what is left: an unfinished or unreadable call comes back as text, so nothing the model wrote is lost."""

    def __init__(self, tools: Optional[Sequence[dict]], *, is_gemma4: bool = False):
        self.schemas = tool_schemas(tools)
        self.is_gemma4 = bool(is_gemma4)
        self.open_tag = GEMMA4_TOOL_OPEN if self.is_gemma4 else TOOL_OPEN
        self.close_tag = GEMMA4_TOOL_CLOSE if self.is_gemma4 else TOOL_CLOSE
        self._tag_pairs = (
            ((GEMMA4_TOOL_OPEN, GEMMA4_TOOL_CLOSE), (_GEMMA4_LEGACY_OPEN, _GEMMA4_LEGACY_CLOSE))
            if self.is_gemma4 else ((TOOL_OPEN, TOOL_CLOSE),)
        )
        self._active_open = self.open_tag
        self._active_close = self.close_tag
        self.buf = ""
        self.inside = False
        self.gap = ""                    # white space that stood between the text and the <tool_call> being read
        self.calls = 0

    def _text(self, text: str, out: list) -> None:
        if text and (text.strip() or not self.calls):
            out.append(("content", text))

    def _parse(self, block: str) -> Optional[dict]:
        return parse_gemma4_tool_call(block) if self.is_gemma4 else parse_tool_call(block, self.schemas)

    def _find_open(self, s: str) -> Tuple[int, str, str]:
        best_i = -1
        best_o, best_c = self.open_tag, self.close_tag
        for otag, ctag in self._tag_pairs:
            idx = s.find(otag)
            if idx >= 0 and (best_i < 0 or idx < best_i):
                best_i, best_o, best_c = idx, otag, ctag
        return best_i, best_o, best_c

    def _find_close(self, s: str, close_tag: str) -> int:
        pos = 0
        while True:
            j = s.find(close_tag, pos)
            if j < 0:
                return -1
            if not _is_close_inside_value(s[:j], is_gemma4=self.is_gemma4):
                return j
            pos = j + len(close_tag)

    def _emit_block(self, block: str, open_tag: str, close_tag: str, out: list) -> None:
        call = self._parse(block)
        if call is not None:
            self.calls += 1
            out.append(("tool_call", call))
            return
        # If an earlier unclosed open_tag appeared in prose before a valid tool call, recover the inner call
        # while preserving the prose before it.
        search_pos = 0
        while True:
            inner_i, inner_o, inner_c = self._find_open(block[search_pos:])
            if inner_i < 0:
                break
            abs_i = search_pos + inner_i
            if inner_c == close_tag:
                inner_block = block[abs_i + len(inner_o):]
                inner_call = self._parse(inner_block)
                if inner_call is not None:
                    prefix = self.gap + open_tag + block[:abs_i]
                    self._text(prefix.rstrip(), out)
                    self.calls += 1
                    out.append(("tool_call", inner_call))
                    return
            search_pos = abs_i + len(inner_o)
        out.append(("content", self.gap + open_tag + block + close_tag))

    def push(self, text: str) -> list:
        out: list = []
        self.buf += text
        while True:
            if self.inside:
                j = self._find_close(self.buf, self._active_close)
                if j < 0:
                    return out
                block, self.buf, self.inside = self.buf[:j], self.buf[j + len(self._active_close):], False
                self._emit_block(block, self._active_open, self._active_close, out)
                self.gap = ""
                continue
            i, otag, ctag = self._find_open(self.buf)
            if i >= 0:
                before = self.buf[:i]
                self._text(before.rstrip(), out)
                self.gap = before[len(before.rstrip()):]
                self._active_open, self._active_close = otag, ctag
                self.buf, self.inside = self.buf[i + len(otag):], True
                continue
            keep = 0                                       # a tail that may be the start of <tool_call> ...
            for otag, _ in self._tag_pairs:
                for k in range(min(len(otag) - 1, len(self.buf)), 0, -1):
                    if self.buf.endswith(otag[:k]):
                        keep = max(keep, k)
                        break
            head = self.buf[:len(self.buf) - keep]
            cut = len(head.rstrip())                        # ... and the white space before it
            if cut:
                self._text(self.buf[:cut], out)
                self.buf = self.buf[cut:]
            return out

    def flush(self) -> list:
        out: list = []
        rest, self.buf = self.buf, ""
        if self.inside:
            self.inside = False
            out.append(("content", self.gap + self._active_open + rest))
            self.gap = ""
        elif rest.strip() or (rest and not self.calls):
            out.append(("content", rest))
        return out

