# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""One chat request, end to end: messages (and tool definitions) -> prompt ids -> streamed generation -> reasoning / answer text
and tool calls."""
from __future__ import annotations

import json
import math
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import textio as _textio
from ._native import YasakaniError
from .core.dialect import PreparedTurn
from .core.draft_policy import NativeBatchDraftPolicy
from .core.orchestrator import TurnOrchestrator, _note_parallel
from .core.types import (
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    ChatParams,
    ContextLengthError,
    RequestError,
    StopFilter,
    Usage,
    context_length_error,
)
from .engine import CONTEXT_MARGIN, Engine
from .runtime import EOS_IDS
from .textio import ChatFormatter, Inkling2OutputStream, OutputStream

# defaults of the model (generation_config.json of Qwen3.8)
REASONING_EFFORT_ALIASES = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"}
MIN_OUTPUT_ROOM = 1024
MIN_TOOL_OUTPUT_ROOM = 2048
_ORIG_OUTPUT_STREAM = OutputStream


def _stop_prefix_tokens(fmt, ids, in_reasoning: bool, eos_ids, stops: Sequence[str], *, is_ink2: bool = False) -> int:
    """Exact prefix token count in ``ids`` up to and including the token where :class:`StopFilter` first triggers."""
    arr = np.asarray(ids, np.int32)
    if not stops or arr.size == 0:
        return int(arr.size)
    sf = StopFilter(stops)
    st = Inkling2OutputStream(fmt, hidden_ids=eos_ids, opencc=False) if is_ink2 else OutputStream(fmt, in_reasoning, hidden_ids=eos_ids, opencc=False)
    for i in range(int(arr.size)):
        for kind, text in st.feed(arr[:i + 1]):
            if kind == "content":
                sf.push(text)
                if sf.hit:
                    return i + 1
    return int(arr.size)


def parse_num(body: dict, key: str, default, lo=None, hi=None, kind=float):
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool):
        raise RequestError("%s must be a number" % key)
    try:
        v = kind(v)
    except (TypeError, ValueError, OverflowError):
        raise RequestError("%s must be a number" % key)
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        raise RequestError("%s must be a finite number" % key)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise RequestError("%s must be between %s and %s" % (key, lo, hi))
    return v


IMAGE_PART_TYPES = ("image_url", "input_image", "image")      # content parts that carry a still image
VIDEO_PART_TYPES = ("video", "video_url", "input_video")      # content parts that carry a video (never accepted)


def _image_part(p, i: int) -> dict:
    """An image or video part of a model that checks its parts itself (Inkling-2): the shape is checked here, the image later."""
    t = p["type"]
    if t == "image_url":
        value = p.get("image_url")
        if isinstance(value, str) and value:                   # a bare string, as some clients send it
            value = {"url": value}
        if not isinstance(value, dict) or not isinstance(value.get("url"), str) or not value["url"]:
            raise RequestError("messages[%d]: image_url needs a nonempty url string" % i)
        if value.get("detail", "auto") not in ("auto", "low", "high"):
            raise RequestError("messages[%d]: invalid image detail" % i)
        return {"type": "image_url", "image_url": dict(value)}
    return dict(p)


def _clean_content(c, i: int, images: bool = False, vision_parts: bool = False):
    if isinstance(c, list):
        parts = []
        for p in c:
            if vision_parts and isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES + VIDEO_PART_TYPES:
                parts.append(_image_part(p, i))
                continue
            if images and isinstance(p, dict) and p.get("type") == "image_url":
                value = p.get("image_url")
                if not isinstance(value, dict) or not isinstance(value.get("url"), str) or not value["url"]:
                    raise RequestError("messages[%d]: image_url needs a nonempty url string" % i)
                if value.get("detail", "auto") not in ("auto", "low", "high"):
                    raise RequestError("messages[%d]: invalid image detail" % i)
                parts.append({"type": "image_url", "image_url": dict(value)})
                continue
            if not isinstance(p, dict) or p.get("type") not in ("text", None) or "text" not in p:
                raise RequestError("messages[%d]: only text content is supported" % i)
            parts.append({"type": "text", "text": str(p["text"])})
        return parts
    if c is None:
        return ""
    if not isinstance(c, str):
        raise RequestError("messages[%d]: content must be a string or a list of text parts" % i)
    return c


def _clean_tool_calls(calls, i: int, *, tool_ids: bool = False) -> List[dict]:
    """The tool calls of an assistant message, in the form the chat template reads: the arguments as an object.  ``tool_ids``: the
    call's ``id`` is kept (a chat template that finds the function of a tool result through its ``tool_call_id`` needs it)."""
    if not isinstance(calls, list):
        raise RequestError("messages[%d]: tool_calls must be a list" % i)
    out = []
    for k, c in enumerate(calls):
        f = c.get("function") if isinstance(c, dict) else None
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"]:
            raise RequestError("messages[%d].tool_calls[%d]: a function call with a name is expected" % (i, k))
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                raise RequestError("messages[%d].tool_calls[%d]: arguments is not valid JSON" % (i, k))
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise RequestError("messages[%d].tool_calls[%d]: arguments must be a JSON object" % (i, k))
        item = {"type": "function", "function": {"name": f["name"], "arguments": args}}
        if tool_ids and isinstance(c.get("id"), str) and c["id"]:
            item["id"] = c["id"]
        out.append(item)
    return out


def _check_vision_parts(msg: dict, i: int, images: bool, problem: str) -> None:
    """The rules of an Inkling-2 message with image or video parts that need no image to be read (the same messages as the runner's)."""
    content = msg["content"]
    if not isinstance(content, list):
        return
    kinds = [p.get("type") for p in content if isinstance(p, dict)]
    if any(k in VIDEO_PART_TYPES for k in kinds):
        raise RequestError("messages[%d]: video is not supported (only still images)" % i)
    if not any(k in IMAGE_PART_TYPES for k in kinds):
        return
    if msg["role"] not in ("user", "tool"):
        raise RequestError("messages[%d]: images are supported only in user and tool messages" % i)
    if not images:
        raise RequestError("image input is not available: %s" % (problem or "this model does not read images"))


def clean_messages(messages, *, images: bool = False, tool_ids: bool = False, vision_parts: bool = False,
                   vision_problem: str = "") -> List[dict]:
    """Validate OpenAI-style messages and return plain dicts.  ``developer`` is read as
    ``system``; an assistant message may carry ``tool_calls`` and a ``tool`` message carries the result of one call.
    ``image_url`` parts are kept only with ``images`` (image input configured); otherwise they are refused as in 0.1.1.
    ``tool_ids`` (Inkling-2 model folders): the ``id`` of each tool call, and ``tool_call_id`` and ``name`` of a tool message, are
    kept for the chat template (the Qwen3.8 template does not read them, so they are left out there as before).
    ``vision_parts`` (Inkling-2 model folders): image parts (``image_url``, ``input_image``, ``image``) are kept in user and tool
    messages and checked by the model's runner; a video part, an image in a system or assistant message, and (without
    ``images``) any image are refused here with the reason ``vision_problem``."""
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    out = []
    for i, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else None
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise RequestError("messages[%d]: role must be system, user, assistant or tool" % i)
        msg = {"role": role, "content": _clean_content(m.get("content"), i, images, vision_parts)}
        if vision_parts:
            _check_vision_parts(msg, i, images, vision_problem)
        else:
            allow_tool_img = bool(images or tool_ids)
            allowed_img_roles = ("user", "tool") if allow_tool_img else ("user",)
            if role not in allowed_img_roles and isinstance(msg["content"], list) and any(p["type"] == "image_url" for p in msg["content"]):
                raise RequestError("messages[%d]: images are supported only in %s messages" % (i, "user and tool" if allow_tool_img else "user"))
        if role == "assistant":
            if tool_ids and isinstance(m.get("name"), str) and m["name"]:
                msg["name"] = m["name"]
            raw_r = m.get("reasoning_content")
            if raw_r is None and "reasoning" in m:
                raw_r = m.get("reasoning")
            if isinstance(raw_r, str):
                msg["reasoning_content"] = raw_r
            elif isinstance(raw_r, list):
                r_parts = []
                for part in raw_r:
                    if isinstance(part, str):
                        r_parts.append(part)
                    elif isinstance(part, dict) and part.get("type") in (None, "text") and isinstance(part.get("text"), str):
                        r_parts.append(part["text"])
                    else:
                        raise RequestError("messages[%d]: reasoning_content list items must be strings or text objects" % i)
                msg["reasoning_content"] = "".join(r_parts)
            if m.get("tool_calls"):
                msg["tool_calls"] = _clean_tool_calls(m["tool_calls"], i, tool_ids=tool_ids)
        elif role == "tool" and tool_ids:
            for key in ("tool_call_id", "name"):
                if isinstance(m.get(key), str) and m[key]:
                    msg[key] = m[key]
        out.append(msg)
    return out


def clean_tools(tools) -> Optional[List[dict]]:
    """Validate OpenAI-style tool definitions (functions only).  None or an empty list means: no tools."""
    if tools is None or tools == []:
        return None
    if not isinstance(tools, list):
        raise RequestError("tools must be a list")
    out = []
    for i, t in enumerate(tools):
        f = t.get("function") if isinstance(t, dict) else None
        if not isinstance(t, dict) or t.get("type", "function") != "function" or not isinstance(f, dict):
            raise RequestError("tools[%d]: only tools of type \"function\" are supported" % i)
        if not isinstance(f.get("name"), str) or not f["name"] or any(ch in f["name"] for ch in "<>\n"):
            raise RequestError("tools[%d]: the function needs a name (without <, > or line breaks)" % i)
        if f.get("parameters") is not None and not isinstance(f["parameters"], dict):
            raise RequestError("tools[%d]: parameters must be a JSON schema object" % i)
        fn = {"name": f["name"]}
        if isinstance(f.get("description"), str):
            fn["description"] = f["description"]
        fn["parameters"] = f.get("parameters") or {"type": "object", "properties": {}}
        out.append({"type": "function", "function": fn})
    return out


class _SuppressedArray(np.ndarray):
    """1-D int32 ndarray with unambiguous truthiness (``size > 0``) for orchestrator ``arr or fallback`` expressions."""

    def __bool__(self) -> bool:
        return bool(self.size > 0)


class _CheckedVision:
    """Wrap a vision processor so ``engine.supports_visual`` is checked before image preparation."""

    def __init__(self, vision, engine):
        self._vision = vision
        self._engine = engine

    def prepare(self, prompt, sources, fmt, max_tokens, max_ctx=None):
        if not self._engine.supports_visual:
            raise RequestError("the engine library does not support image input (yskn_set_visual is missing)")
        return self._vision.prepare(prompt, sources, fmt, max_tokens, max_ctx)


def _make_chat_adapter_and_dialect(engine: Engine, fmt: ChatFormatter):
    """Build the family dialect and LibYsknEngineAdapter lazily (avoids circular imports with ``families``)."""
    from .families.gemma4 import Gemma4Dialect
    from .families.inkling2 import Inkling2Dialect
    from .families.qwen38 import LibYsknEngineAdapter, Qwen38Dialect, _TextOutputStreamAdapter

    class _ChatOutputStreamAdapter(_TextOutputStreamAdapter):
        def __init__(
            self,
            fmt_,
            in_reasoning: bool,
            *,
            hidden_ids=EOS_IDS,
            g4_strip_header=None,
            convert_answer: bool = True,
        ) -> None:
            cls = OutputStream if OutputStream is not _ORIG_OUTPUT_STREAM else _textio.OutputStream
            if cls is _ORIG_OUTPUT_STREAM:
                super().__init__(
                    fmt_,
                    in_reasoning,
                    hidden_ids=hidden_ids,
                    g4_strip_header=g4_strip_header,
                    convert_answer=convert_answer,
                )
                return
            try:
                self._inner = cls(
                    fmt_,
                    in_reasoning,
                    hidden_ids=hidden_ids,
                    g4_strip_header=g4_strip_header,
                    convert_answer=convert_answer,
                )
            except TypeError:
                try:
                    self._inner = cls(fmt_, in_reasoning, hidden_ids=hidden_ids, g4_strip_header=g4_strip_header)
                except TypeError:
                    self._inner = cls(fmt_, in_reasoning, hidden_ids=hidden_ids)
            self._ids = []
            self._flushed = False
            self.reasoning_tokens = 0
            self.tool_calls = 0

    class _ChatEngineAdapter(LibYsknEngineAdapter):
        def wrap_peer(self, peer_engine):
            return _ChatEngineAdapter(peer_engine)

        @property
        def suppressed_array(self):
            arr = super().suppressed_array
            return None if arr is None else arr.view(_SuppressedArray)

    class _ChatQwen38Dialect(Qwen38Dialect):
        def create_output_stream(
            self, prepared: PreparedTurn, params: ChatParams, *, eos_ids, force_answer_mode: bool = False, strip_g4_header=None
        ):
            from .opencc_filter import should_convert_answer

            in_r = False if force_answer_mode else bool(prepared.in_reasoning)
            return _ChatOutputStreamAdapter(
                self.fmt,
                in_r,
                hidden_ids=eos_ids,
                g4_strip_header=strip_g4_header,
                convert_answer=should_convert_answer(params),
            )

    class _ChatGemma4Dialect(Gemma4Dialect):
        def prepare_turn(self, params: ChatParams, *, vision=None, max_ctx: int = 0) -> PreparedTurn:
            turn = Qwen38Dialect.prepare_turn(self, params, vision=vision, max_ctx=max_ctx)
            g4_can_think = (
                not bool(turn.in_reasoning)
                and bool(params.template_kwargs.get("enable_thinking"))
                and self.think_start_id >= 0
            )
            return PreparedTurn(
                prompt_ids=turn.prompt_ids,
                in_reasoning=turn.in_reasoning,
                start_mode=turn.start_mode,
                g4_can_think=g4_can_think,
                visual=turn.visual,
                tool_plan=turn.tool_plan,
                legacy_tuple=turn.legacy_tuple,
            )

        def normalize_prepared(self, prepared: tuple, params: ChatParams) -> PreparedTurn:
            ids_raw, flag = prepared[0], prepared[1]
            arr = np.ascontiguousarray(np.asarray(ids_raw, dtype=np.int32).ravel())
            in_r = bool(flag)
            g4_can_think = (
                not in_r
                and bool(params.template_kwargs.get("enable_thinking"))
                and self.think_start_id >= 0
            )
            return PreparedTurn(
                prompt_ids=arr,
                in_reasoning=in_r,
                g4_can_think=g4_can_think,
                visual=getattr(prepared, "visual", None),
                legacy_tuple=prepared,
            )

        def create_output_stream(
            self, prepared: PreparedTurn, params: ChatParams, *, eos_ids, force_answer_mode: bool = False, strip_g4_header=None
        ):
            from .opencc_filter import should_convert_answer

            in_r = False if force_answer_mode else bool(prepared.in_reasoning)
            return _ChatOutputStreamAdapter(
                self.fmt,
                in_r,
                hidden_ids=eos_ids,
                g4_strip_header=strip_g4_header,
                convert_answer=should_convert_answer(params),
            )

    adapter = _ChatEngineAdapter(engine)
    pack_eos = getattr(getattr(engine, "pack", None), "eos_ids", None)
    is_ink2 = bool(getattr(fmt, "hf_inkling2", False) or getattr(fmt, "is_inkling2", False))
    if is_ink2:
        dialect = Inkling2Dialect(fmt, mode="hf", eos_ids=pack_eos)
        bridge = np.zeros(0, np.int32)
    elif getattr(fmt, "is_gemma4", False):
        dialect = _ChatGemma4Dialect(fmt, eos_ids=pack_eos)
        bridge = dialect.bridge
    else:
        dialect = _ChatQwen38Dialect(fmt, eos_ids=pack_eos)
        bridge = dialect.bridge
    return adapter, dialect, bridge, is_ink2


class ChatRunner:
    """Runs chat requests on one engine, one at a time (or, with ``eng`` given to :meth:`run`, on that engine: the server's
    :class:`yasakani.sched.ScheduledEngine` when it serves several requests at once).

    Thin backward-compatible shim over :class:`yasakani.core.orchestrator.TurnOrchestrator`.
    """

    def __init__(self, engine: Engine, fmt: ChatFormatter, seed0: int = 1, *, vision=None):
        self.engine = engine
        self.fmt = fmt
        self._vision = vision
        self._adapter, self._dialect, self.bridge, self._is_ink2 = _make_chat_adapter_and_dialect(engine, fmt)
        self._orch = TurnOrchestrator(
            self._adapter,
            self._dialect,
            draft_policy=NativeBatchDraftPolicy(),
            vision=vision,
            seed0=seed0,
            context_margin=CONTEXT_MARGIN,
            min_output_room=MIN_OUTPUT_ROOM,
            min_tool_output_room=MIN_TOOL_OUTPUT_ROOM,
            full_vocab_sampling=self._is_ink2,
            supports_response_format=not self._is_ink2,
        )

    @property
    def vision(self):
        return self._vision

    @vision.setter
    def vision(self, value) -> None:
        self._vision = value
        self._orch.vision = value

    def next_seed(self) -> int:
        return self._orch.next_seed()

    def warmup(self, say=None, check: bool = True) -> None:
        """Short generations, then (0.1.7) the widths of the wide copy passes on this GPU (yasakani/widecheck.py); ``check=False``
        uses a kept result only.  ``say`` gets the one-line summary of the wide passes."""
        self._orch.warmup(say=say, check=check)

    def prepare(self, p: ChatParams):
        checked_vis = _CheckedVision(self._vision, self.engine) if self._vision is not None else None
        turn = self._dialect.prepare_turn(p, vision=checked_vis, max_ctx=self.engine.max_ctx)
        return turn.legacy_tuple

    def prepare_checked(self, p: ChatParams):
        """``prepare`` plus the length check: ``ContextLengthError`` if the input leaves no room for an answer.  The message uses
        the words programs look for ("exceeds the model's maximum context length of N tokens"): an agent program that sees them
        shortens the conversation and tries again."""
        prepared = self.prepare(p)
        prompt, _ = prepared
        usable = self.engine.max_ctx - CONTEXT_MARGIN
        room = usable - len(prompt)
        want = max(1, int(p.max_tokens))
        floor = MIN_TOOL_OUTPUT_ROOM if p.tools else MIN_OUTPUT_ROOM
        min_room = min(want, floor, max(1, usable // 4))
        if room < min_room:
            raise context_length_error(len(prompt), self.engine.max_ctx)
        return prepared

    def run(self, p: ChatParams, emit: Callable[[str, str], None], prepared=None, eng=None) -> Usage:
        """Generate the reply, calling ``emit("reasoning" | "content", text)`` as text becomes available.  Raises ``RequestError`` for
        a request that cannot be served, ``YasakaniError`` for an engine failure.  ``prepared`` is the result of ``prepare_checked``
        when the caller has already made it (the server does, to answer a request it cannot serve before it starts a stream).
        ``eng``: what generates (default: this runner's engine); every call of the request, image input included, goes to it."""
        if prepared is None:
            prepared = self.prepare_checked(p)
        return self._orch.run(p, emit, prepared=prepared, eng=eng)

    def close(self):
        self._orch.close()


def __getattr__(name: str):
    if name == "_Gemma4LoopWatch":
        from .families.gemma4 import _Gemma4LoopWatch

        globals()["_Gemma4LoopWatch"] = _Gemma4LoopWatch
        return _Gemma4LoopWatch
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
