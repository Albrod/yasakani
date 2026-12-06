# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""One chat request, end to end: messages (and tool definitions) -> prompt ids -> streamed generation -> reasoning / answer text
and tool calls."""
from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import grammar, loopguard
from ._native import YasakaniError
from .engine import CONTEXT_MARGIN, Engine, GenResult, Sampling
from .runtime import EOS_IDS
from .textio import ChatFormatter, Inkling2OutputStream, OutputStream, ToolCallFilter

# defaults of the model (generation_config.json of Qwen3.8)
DEFAULT_TEMPERATURE, DEFAULT_TOP_P, DEFAULT_TOP_K = 1.0, 0.95, 20
REASONING_EFFORT_ALIASES = {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"}
MIN_OUTPUT_ROOM = 1024
MIN_TOOL_OUTPUT_ROOM = 2048


class RequestError(ValueError):
    """The request cannot be served as asked (maps to HTTP 400)."""


class ContextLengthError(RequestError):
    """The input does not fit into the context (HTTP 400 with the error code ``context_length_exceeded``)."""
    code = "context_length_exceeded"


def context_length_error(n_tokens: int, max_ctx: int) -> ContextLengthError:
    """The error for an input of ``n_tokens`` tokens (images included) that leaves no room for an answer."""
    return ContextLengthError("the input is too long: %d tokens exceeds the model's maximum context length of %d tokens "
                              "(input, thinking and answer together)" % (n_tokens, max_ctx))


@dataclass
class ChatParams:
    messages: List[dict]
    max_tokens: int = 32768
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    min_p: float = 0.0
    seed: Optional[int] = None
    stop: List[str] = field(default_factory=list)
    ignore_eos: bool = False
    loop_guard: bool = True
    thinking_budget: int = 0                   # > 0: cut the thinking after this many tokens and go on to the answer (0 = no limit)
    template_kwargs: Dict[str, object] = field(default_factory=dict)
    tools: Optional[List[dict]] = None            # OpenAI-style tool definitions; None = a plain chat request
    tool_choice: Optional[str] = None             # "required": a call must be made (tool_choice "required" or a named function; the
                                                  # server then offers only that function); enforced via constrained decoding on
                                                  # Qwen3.8, Gemma 4 and Inkling-2
    response_format: Optional[dict] = None        # OpenAI response_format: {"type": "json_object"} or {"type": "json_schema", ...}
    parallel_tool_calls: bool = True              # False: stop after emitting the first valid tool call


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    finish: str = "stop"
    passes: int = 0
    prefill_ms: float = 0.0                       # every reading of a prompt (the first one, and those of a second or third stage)
    gen_ms: float = 0.0
    prompt_ms: float = 0.0                        # the first reading only: the request's prompt, up to its first generated token
    draft_n: int = 0                              # tokens proposed by the look-ahead, all stages
    draft_n_accepted: int = 0
    snap_mode: int = 0
    loop_guard: Optional[dict] = None
    tool_calls: int = 0
    queue_ms: Optional[float] = None              # served in parallel (serve --parallel): time the request waited for a stream slot
    parallel_avg: Optional[float] = None          # served in parallel: streams that shared its passes, on average
    ms_passes: int = 0                            # served in parallel: passes of the request in the multi-stream pass
    spec: Optional[dict] = None                   # Inkling-2 with its drafter: draft_mode, draft_passes, tokens_per_pass
    stop_sequence: Optional[str] = None
    vision: Optional[dict] = None                 # multimodal request: {"images": N, "image_tokens": M}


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


class StopFilter:
    """Holds back text that might be the start of a stop string; cuts at the first complete one."""

    def __init__(self, stops: Sequence[str]):
        self.stops = [s for s in stops if s]
        self.buf = ""
        self.hit = False
        self.hit_sequence: Optional[str] = None

    def push(self, text: str) -> str:
        if not self.stops or self.hit:
            return "" if self.hit else text
        self.buf += text
        cuts = [(self.buf.find(s), idx, s) for idx, s in enumerate(self.stops) if s in self.buf]
        if cuts:
            pos, _, hit_seq = min(cuts)
            out = self.buf[:pos]
            self.buf, self.hit, self.hit_sequence = "", True, hit_seq
            return out
        keep = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.buf)), 0, -1):
                if self.buf.endswith(s[:k]):
                    keep = max(keep, k)
                    break
        cut = len(self.buf) - keep
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


def _stop_prefix_tokens(fmt, ids, in_reasoning: bool, eos_ids, stops: Sequence[str], *, is_ink2: bool = False) -> int:
    """Exact prefix token count in ``ids`` up to and including the token where :class:`StopFilter` first triggers."""
    arr = np.asarray(ids, np.int32)
    if not stops or arr.size == 0:
        return int(arr.size)
    sf = StopFilter(stops)
    st = Inkling2OutputStream(fmt, hidden_ids=eos_ids) if is_ink2 else OutputStream(fmt, in_reasoning, hidden_ids=eos_ids)
    for i in range(int(arr.size)):
        for kind, text in st.feed(arr[:i + 1]):
            if kind == "content":
                sf.push(text)
                if sf.hit:
                    return i + 1
    return int(arr.size)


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
            allowed_img_roles = ("user", "tool") if tool_ids else ("user",)
            if role not in allowed_img_roles and isinstance(msg["content"], list) and any(p["type"] == "image_url" for p in msg["content"]):
                raise RequestError("messages[%d]: images are supported only in %s messages" % (i, "user and tool" if tool_ids else "user"))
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


def _note_parallel(usage: Usage, r: GenResult) -> None:
    """A stage served by the scheduler (serve --parallel) reports its wait and the streams that shared its passes; the request's
    values sum the waits and average the streams over the passes of all of its stages.  Nothing changes for a stage of the engine."""
    st = r.stats or {}
    if "queue_ms" not in st:
        return
    passes = int(st.get("ms_passes", 0))
    shared = (usage.parallel_avg or 0.0) * usage.ms_passes + float(st.get("parallel_avg", 1.0)) * passes
    usage.queue_ms = (usage.queue_ms or 0.0) + float(st["queue_ms"])
    usage.ms_passes += passes
    usage.parallel_avg = shared / usage.ms_passes if usage.ms_passes else 1.0


class _Gemma4LoopWatch:
    """Tracks Gemma 4 standard turns (starting outside ``<|channel>thought\\n``) so thinking budget and reasoning loop detection
    activate as soon as ``<|channel>`` is emitted."""

    def __init__(self, think_start: int, think_end: int, digit_ids, *, budget: int = 0, loops: bool = True):
        self.think_start = int(think_start)
        self.think_end = int(think_end)
        self.digit_ids = digit_ids
        self.budget = max(0, int(budget))
        self.loops = bool(loops)
        self._pre = loopguard.LoopWatch(think_end, digit_ids, False, budget=0, loops=loops) if loops else None
        self._inner = None
        self._think_base: Optional[int] = None

    def check(self, ids) -> Optional[loopguard.LoopHit]:
        arr = np.asarray(ids, np.int32)
        if self._think_base is None:
            pos = np.flatnonzero(arr == self.think_start)
            if pos.size:
                self._think_base = int(pos[0]) + 1
                self._inner = loopguard.LoopWatch(self.think_end, self.digit_ids, True,
                                                  budget=self.budget, loops=self.loops)
            else:
                return self._pre.check(arr) if self._pre is not None else None
        h = self._inner.check(arr[self._think_base:])
        if h is None:
            return None
        return loopguard.LoopHit(where=h.where, kind=h.kind, period=h.period, run=h.run, at=self._think_base + h.at)


class ChatRunner:
    """Runs chat requests on one engine, one at a time (or, with ``eng`` given to :meth:`run`, on that engine: the server's
    :class:`yasakani.sched.ScheduledEngine` when it serves several requests at once)."""

    def __init__(self, engine: Engine, fmt: ChatFormatter, seed0: int = 1, *, vision=None):
        self.engine = engine
        self.fmt = fmt
        self.vision = vision
        self._seed = int(seed0)
        self._seed_lock = threading.Lock()
        if getattr(fmt, "hf_inkling2", False):
            self.bridge = np.zeros(0, np.int32)
        elif getattr(fmt, "is_gemma4", False):
            self.bridge = fmt.encode("\n<channel|>")
        else:
            self.bridge = fmt.encode(loopguard.BRIDGE)
            if fmt.think_end not in self.bridge.tolist():
                raise YasakaniError("tokenizer: </think> is not a single id in the loop-guard bridge")

    def next_seed(self) -> int:
        with self._seed_lock:
            s = self._seed
            self._seed += 1
            return s

    def warmup(self, say=None, check: bool = True) -> None:
        """Short generations, then (0.1.7) the widths of the wide copy passes on this GPU (yasakani/widecheck.py); ``check=False``
        uses a kept result only.  ``say`` gets the one-line summary of the wide passes."""
        from . import widecheck
        plain = self.fmt.encode("warm-up")
        chat, _ = self.fmt.prompt([{"role": "user", "content": "warm-up"}])
        ids = None
        if check and self.engine.supports_wide_check:
            try:
                ids = widecheck.check_ids(self.fmt)
            except YasakaniError:
                ids = None
        self.engine.warmup([plain, chat], n_gen=32, wide_ids=ids, say=say)

    def prepare(self, p: ChatParams):
        from .vision import split_images, PreparedVisual
        is_ink2 = bool(getattr(self.fmt, "hf_inkling2", False) or getattr(self.fmt, "is_inkling2", False))
        messages, sources = split_images(p.messages, is_inkling2=is_ink2)
        if sources and self.vision is None:
            hint = ("(the Inkling-2 image encoder needs the Linux engine library built with YSKN_WITH_INK2 and a model "
                    "folder with its image tower)"
                    if is_ink2 else "(start the server with --mmproj, --llama-dir and --vision-model)")
            raise RequestError("only text content is supported: image input is not configured " + hint)
        kw = dict(p.template_kwargs)
        if p.tools:
            kw["tools"] = p.tools
        try:
            from jinja2.exceptions import TemplateError
            prompt, in_reasoning = self.fmt.prompt(messages, **kw)
        except TemplateError as ex:                  # e.g. a tool result without a user message before it
            raise RequestError("the chat template does not accept these messages: %s" % ex)
        if sources:
            if not self.engine.supports_visual:
                raise RequestError("the engine library does not support image input (yskn_set_visual is missing)")
            from .vision import error_text
            try:                                            # reads and encodes the images: the caller holds the generation lock
                prompt, visual = self.vision.prepare(prompt, sources, self.fmt, self.engine.max_ctx - CONTEXT_MARGIN,
                                                     self.engine.max_ctx)
            except RequestError:
                raise                                       # a 400 as it is (ContextLengthError keeps its error code)
            except ValueError as ex:                        # an image that cannot be used
                raise RequestError("image input: %s" % error_text(ex)) from ex
            except Exception as ex:                         # noqa: BLE001 - the image encoder failed: a 500, not a lost connection
                raise YasakaniError("image input failed: %s" % error_text(ex)) from ex
            return PreparedVisual(prompt, in_reasoning, visual)
        return prompt, in_reasoning

    def prepare_checked(self, p: ChatParams):
        """``prepare`` plus the length check: ``ContextLengthError`` if the input leaves no room for an answer.  The message uses
        the words programs look for ("exceeds the model's maximum context length of N tokens"): an agent program that sees them
        shortens the conversation and tries again."""
        prepared = self.prepare(p)
        prompt, in_reasoning = prepared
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
        if eng is None:
            eng = self.engine
        if prepared is None:
            prepared = self.prepare_checked(p)
        visual = getattr(prepared, "visual", None)
        if visual is not None:
            with eng.visual_input(**visual):
                return self._run(p, emit, prepared, eng)
        return self._run(p, emit, prepared, eng)

    def close(self):
        if self.vision is not None:
            self.vision.close()

    def _run(self, p, emit, prepared, eng=None):
        eng = self.engine if eng is None else eng
        prompt, in_reasoning = prepared if prepared is not None else self.prepare_checked(p)
        max_new = max(1, int(p.max_tokens))
        seed = p.seed if p.seed is not None else self.next_seed()
        eng.set_sampling(Sampling(p.temperature, p.top_p, p.top_k, p.min_p, seed))
        is_ink2 = bool(getattr(self.fmt, "hf_inkling2", False))
        is_gemma4 = bool(getattr(self.fmt, "is_gemma4", False))
        eos_ids = getattr(getattr(eng, "pack", None), "eos_ids", EOS_IDS)
        stops = None if p.ignore_eos else eos_ids
        usage = Usage(prompt_tokens=len(prompt))
        stopf = StopFilter(p.stop)
        toolf = ToolCallFilter(p.tools, is_gemma4=is_gemma4) if (p.tools and not is_ink2) else None
        guard_on = p.loop_guard and not p.ignore_eos and not is_ink2

        rf = p.response_format if isinstance(p.response_format, dict) else None
        rf_type = rf.get("type") if rf is not None else None
        want_rf = rf_type in ("json_object", "json_schema")
        want_tool_req = (p.tool_choice == "required" and bool(p.tools))
        has_logits = (callable(getattr(eng, "prefill_logits", None))
                      and callable(getattr(eng, "step_logits", None))
                      and bool(getattr(eng, "supports_logits", True)))
        if not is_ink2 and want_rf:
            if has_logits:
                return self._run_constrained(p, emit, prompt, in_reasoning, eng, seed, eos_ids, usage, stopf, toolf,
                                             guard_on, is_gemma4, rf, False)
            raise RequestError("response_format constrained decoding requires single-stream engine logits support")

        # For tool_choice="required" without response_format, run the fast speculative path first while buffering answer
        # text until a tool call appears; if the model complies naturally we keep full speculative speed, and only if it
        # finishes without any tool call do we fall back to grammar-constrained tool enforcement.
        tool_req_fallback = (not is_ink2 and want_tool_req and has_logits)
        single_tool = not getattr(p, "parallel_tool_calls", True)
        buffered_answer: List[Tuple[str, object]] = []
        seen_tool_call = [False]
        single_tool_stop = [False]

        def emit_or_buf(kind, item):
            if single_tool_stop[0]:
                return
            if not tool_req_fallback:
                emit(kind, item)
            elif kind == "tool_call":
                seen_tool_call[0] = True
                if buffered_answer:
                    for bk, bi in buffered_answer:
                        emit(bk, bi)
                    buffered_answer.clear()
                emit(kind, item)
            elif kind == "content" and not seen_tool_call[0]:
                buffered_answer.append((kind, item))
            else:
                emit(kind, item)
            if kind == "tool_call" and single_tool:
                single_tool_stop[0] = True
                eng.cancel()

        def answer(text):
            if single_tool_stop[0]:
                return
            if toolf is None:
                emit_or_buf("content", text)
            else:
                for kind, item in toolf.push(text):          # ("content", text) or ("tool_call", {"name", "arguments"})
                    if single_tool_stop[0]:
                        break
                    emit_or_buf(kind, item)
                    if single_tool_stop[0]:
                        break

        def deliver(events):
            for kind, text in events:
                if single_tool_stop[0]:
                    break
                if kind == "tool_call":
                    emit_or_buf("tool_call", text)
                    usage.tool_calls += 1
                elif kind == "content":
                    text = stopf.push(text)
                    if text:
                        answer(text)
                elif text:
                    emit_or_buf(kind, text)
            if stopf.hit or single_tool_stop[0]:
                eng.cancel()

        # ---- stage 1: the request as asked ----------------------------------------------------------------------------
        g4_can_think = (is_gemma4 and not in_reasoning and bool(p.template_kwargs.get("enable_thinking"))
                        and getattr(self.fmt, "think_start", -1) >= 0)
        if is_ink2:
            stream = Inkling2OutputStream(self.fmt, hidden_ids=eos_ids, tools=bool(p.tools))
            budget = 0
            watch = None
        else:
            stream = OutputStream(self.fmt, in_reasoning, hidden_ids=eos_ids)
            budget = max(0, int(p.thinking_budget)) if ((in_reasoning or g4_can_think) and not p.ignore_eos) else 0
            if g4_can_think and (guard_on or budget):
                watch = _Gemma4LoopWatch(self.fmt.think_start, self.fmt.think_end, self.fmt.digit_ids,
                                         budget=budget, loops=guard_on)
            else:
                watch = (loopguard.LoopWatch(self.fmt.think_end, self.fmt.digit_ids, in_reasoning, budget=budget, loops=guard_on)
                         if (guard_on or budget) else None)
        state: Dict[str, object] = {"hit": None}

        def look(ids):
            if watch is not None and state["hit"] is None and not stopf.hit:
                hit = watch.check(ids)
                if hit is not None:
                    state["hit"] = hit
                    eng.cancel()

        def on_tokens(ids):
            # look before showing: a cut by the loop guard or the thinking budget keeps ``hit.at`` ids (clamped to ``stream.seen``
            # if a periodic long-period scan matched slightly behind already-streamed tokens), and nothing after it is shown
            look(ids)
            h = state["hit"]
            deliver(stream.feed(ids[:max(stream.seen, h.at)] if h is not None else ids))

        # with a thinking budget, stage 1 asks for at most ``budget`` ids, so a cut at the budget never has ids after it that the
        # engine would have to forget; when the thinking ends inside the budget, the answer goes on from where the engine stopped
        n1 = min(max_new, budget + (1 if g4_can_think else 0)) if budget else max_new
        r1 = eng.generate(prompt, n1, stop_ids=stops, on_tokens=on_tokens)
        out_ids = np.asarray(r1.ids, np.int32)
        look(out_ids)                                   # the engine's final ids may include ones committed after the last poll
        finish = r1.finish
        usage.cached_tokens, usage.snap_mode = r1.cached_tokens, r1.snap_mode
        usage.passes, usage.prefill_ms, usage.gen_ms = r1.passes, r1.prefill_ms, r1.gen_ms
        usage.prompt_ms, usage.draft_n, usage.draft_n_accepted = r1.prefill_ms, r1.draft_n, r1.draft_n_accepted
        _note_parallel(usage, r1)
        if (n1 < max_new and state["hit"] is None and not stopf.hit and finish == "length" and len(out_ids) == n1
                and len(prompt) + n1 < eng.max_ctx - CONTEXT_MARGIN):
            head = out_ids
            r1b = eng.generate(np.concatenate([prompt, head]).astype(np.int32), max_new - n1, stop_ids=stops,
                               on_tokens=lambda ids: on_tokens(np.concatenate([head, ids])))
            out_ids = np.concatenate([head, np.asarray(r1b.ids, np.int32)])
            look(out_ids)
            finish = r1b.finish
            usage.passes, usage.prefill_ms, usage.gen_ms = usage.passes + r1b.passes, usage.prefill_ms + r1b.prefill_ms, usage.gen_ms + r1b.gen_ms
            usage.draft_n, usage.draft_n_accepted = usage.draft_n + r1b.draft_n, usage.draft_n_accepted + r1b.draft_n_accepted
            _note_parallel(usage, r1b)
        hit = state["hit"]
        produced = len(out_ids)
        if hit is not None:
            cut_at = max(stream.seen, hit.at)
            out_ids = out_ids[:cut_at]
        deliver(stream.feed(out_ids, final=True))      # feed the complete array once more, then flush
        if stopf.hit:
            n_out = _stop_prefix_tokens(self.fmt, out_ids, in_reasoning, eos_ids, p.stop, is_ink2=is_ink2)
            out_ids = out_ids[:n_out]
        else:
            n_out = len(out_ids)
        if is_ink2:
            usage.reasoning_tokens = stream.reasoning_tokens
        else:
            reasoning_end = stream.think_end_at
            r_start = (stream.think_start_at + 1) if getattr(stream, "think_start_at", None) is not None else 0
            if reasoning_end is not None:
                usage.reasoning_tokens = max(0, reasoning_end - r_start)
            elif stream.in_reasoning:
                usage.reasoning_tokens = max(0, n_out - r_start)
            else:
                usage.reasoning_tokens = 0
        if hit is not None:
            info = dict(where=hit.where, kind=hit.kind, period=hit.period, run=hit.run, at=hit.at, tokens_before=n_out)
            usage.loop_guard = info
            ended = finish == "stop" and n_out == produced          # the model's own end of text is among the ids kept
            if hit.where == "reasoning" and not ended and not stopf.hit and not single_tool_stop[0]:
                finish = self._finish_after_loop(p, prompt, out_ids, usage, stops, stopf, emit, deliver, info, max_new, eng)
            else:
                finish = "length" if (not stopf.hit and not single_tool_stop[0]) else "stop"
        if stopf.hit or single_tool_stop[0]:
            finish = "stop"
        if single_tool_stop[0]:
            usage.tool_calls = 1
        else:
            tail = stopf.flush()
            if tail:
                answer(tail)
            if single_tool_stop[0]:
                finish = "stop"
                usage.tool_calls = 1
            elif toolf is not None:
                for kind, item in toolf.flush():
                    if single_tool_stop[0]:
                        break
                    emit_or_buf(kind, item)
                if single_tool_stop[0]:
                    finish = "stop"
                    usage.tool_calls = 1
                else:
                    usage.tool_calls = toolf.calls
        if tool_req_fallback and usage.tool_calls == 0 and not stopf.hit:
            # Model tried to skip calling a tool despite tool_choice="required": enforce a valid tool call via
            # constrained logits decoding from the end of thinking (if any).  If the engine returns dummy all-zero
            # logits (e.g. a C test stub without a model), keep the buffered plain text.
            fb_prompt = np.asarray(prompt, np.int32)
            fb_in_reasoning = False
            prior_gen = 0
            skip_fb = False
            if not is_ink2:
                re_end = stream.think_end_at
                if re_end is not None and re_end < len(out_ids):
                    fb_prompt = np.concatenate([fb_prompt, out_ids[:re_end + 1]]).astype(np.int32)
                    prior_gen = re_end + 1
                elif (usage.loop_guard and usage.loop_guard.get("where") == "reasoning"
                      and len(self.bridge) > 0 and usage.loop_guard.get("extra_tokens", 0) > 0):
                    fb_prompt = np.concatenate([fb_prompt, out_ids, self.bridge]).astype(np.int32)
                    prior_gen = len(out_ids) + len(self.bridge)
                elif stream.in_reasoning:
                    skip_fb = True
            if not skip_fb and prior_gen < max_new:
                fb_stopf = StopFilter(p.stop)
                fb_toolf = ToolCallFilter(p.tools, is_gemma4=is_gemma4)
                res = self._run_constrained(p, emit, fb_prompt, fb_in_reasoning, eng, seed, eos_ids, usage, fb_stopf, fb_toolf,
                                            guard_on, is_gemma4, None, True, allow_zero_fallback=True,
                                            prior_gen_tokens=prior_gen, allow_think=False)
                if res is not None:
                    buffered_answer.clear()
                    return res
        if buffered_answer:
            for bk, bi in buffered_answer:
                emit(bk, bi)
            buffered_answer.clear()
        usage.completion_tokens = n_out + (usage.loop_guard or {}).get("extra_tokens", 0)
        usage.finish = "stop" if finish == "stop" else "length"
        if usage.tool_calls and usage.finish == "stop":
            usage.finish = "tool_calls"
        elif stopf.hit:
            usage.stop_sequence = stopf.hit_sequence
        return usage

    def _finish_after_loop(self, p, prompt, out_ids, usage, stops, stopf, emit, deliver, info, max_new, eng=None) -> str:
        """The thinking looped: close it with the bridge sentence and let the model write the answer on the same sequence."""
        eng = self.engine if eng is None else eng
        gen = len(out_ids)
        seq = np.concatenate([prompt, out_ids, self.bridge]).astype(np.int32)
        n2 = min(max_new - 1 - gen - len(self.bridge), eng.max_ctx - len(seq) - CONTEXT_MARGIN)
        if n2 < 16:
            info["answer_tokens"] = 0                      # no budget left for an answer
            return "length"
        emit("reasoning", loopguard.BUDGET_NOTICE if info.get("kind") == "budget" else loopguard.NOTICE)
        eos_ids = getattr(getattr(eng, "pack", None), "eos_ids", EOS_IDS)
        stream = OutputStream(self.fmt, False, hidden_ids=eos_ids)
        watch = loopguard.LoopWatch(self.fmt.think_end, self.fmt.digit_ids, False, loops=p.loop_guard and not p.ignore_eos)
        hit2: Dict[str, object] = {"hit": None}

        def look(ids):
            if hit2["hit"] is None and not stopf.hit:
                h = watch.check(ids)
                if h is not None:
                    hit2["hit"] = h
                    eng.cancel()

        def on_tokens(ids):
            look(ids)
            h = hit2["hit"]
            deliver(stream.feed(ids[:max(stream.seen, h.at)] if h is not None else ids))

        r2 = eng.generate(seq, n2 + 1, stop_ids=stops, on_tokens=on_tokens)
        ids2 = np.asarray(r2.ids, np.int32)
        look(ids2)
        if hit2["hit"] is not None:
            ids2 = ids2[:max(stream.seen, hit2["hit"].at)]
        deliver(stream.feed(ids2, final=True))
        if stopf.hit:
            eos_ids = getattr(getattr(eng, "pack", None), "eos_ids", EOS_IDS)
            ids2 = ids2[:_stop_prefix_tokens(self.fmt, ids2, False, eos_ids, p.stop, is_ink2=False)]
        info.update(answer_tokens=len(ids2), answer_cached=r2.cached_tokens, extra_tokens=len(self.bridge) + len(ids2))
        usage.passes += r2.passes
        usage.prefill_ms += r2.prefill_ms
        usage.gen_ms += r2.gen_ms
        usage.draft_n += r2.draft_n
        usage.draft_n_accepted += r2.draft_n_accepted
        _note_parallel(usage, r2)
        if hit2["hit"] is not None:
            info["answer_loop"] = dict(kind=hit2["hit"].kind, period=hit2["hit"].period, at=hit2["hit"].at)
            return "length"
        return r2.finish

    def _run_constrained(self, p, emit, prompt, in_reasoning, eng, seed, eos_ids, usage, stopf, toolf,
                         guard_on, is_gemma4, rf, want_tool_req, *, allow_zero_fallback: bool = False,
                         prior_gen_tokens: int = 0, allow_think: bool = True) -> Optional[Usage]:
        """Two-stage constrained decoding: fast speculative thinking until ``think_end``, then grammar-masked logits decode."""
        max_new = max(1, int(p.max_tokens))
        gram = (grammar.tool_choice_grammar(p.tools, p.tool_choice, is_gemma4=is_gemma4)
                if want_tool_req else grammar.response_format_grammar(rf))
        single_tool = not getattr(p, "parallel_tool_calls", True)
        single_tool_stop = [False]

        def answer(text):
            if single_tool_stop[0]:
                return
            if toolf is None:
                emit("content", text)
            else:
                for kind, item in toolf.push(text):
                    if single_tool_stop[0]:
                        break
                    emit(kind, item)
                    if kind == "tool_call" and single_tool:
                        single_tool_stop[0] = True
                        eng.cancel()
                        break

        def deliver(events):
            for kind, text in events:
                if single_tool_stop[0]:
                    break
                if kind == "tool_call":
                    emit("tool_call", text)
                    usage.tool_calls += 1
                    if single_tool:
                        single_tool_stop[0] = True
                        break
                elif kind == "content":
                    text = stopf.push(text)
                    if text:
                        answer(text)
                elif text:
                    emit(kind, text)
            if stopf.hit or single_tool_stop[0]:
                eng.cancel()

        prefix = np.asarray(prompt, np.int32)
        n_prefix_gen = int(prior_gen_tokens)
        had_think_stage = n_prefix_gen > 0

        def run_spec_thinking(cur_prefix: np.ndarray, cur_in_reasoning: bool, limit: int,
                              *, strip_g4_hdr: bool = False) -> Tuple[np.ndarray, int, bool]:
            """Run fast speculative generation until ``think_end`` (or budget / loop guard).

            Returns ``(next_prefix, tokens_consumed, closed_for_answer)``.
            """
            nonlocal had_think_stage
            had_think_stage = True
            stream = OutputStream(self.fmt, cur_in_reasoning, hidden_ids=eos_ids,
                                  g4_strip_header=True if strip_g4_hdr else None)
            budget = max(0, int(p.thinking_budget)) if (cur_in_reasoning and not p.ignore_eos) else 0
            watch = (loopguard.LoopWatch(self.fmt.think_end, self.fmt.digit_ids, cur_in_reasoning, budget=budget, loops=guard_on)
                     if (guard_on or budget) else None)
            st: Dict[str, object] = {"hit": None}

            def look(ids):
                if watch is not None and st["hit"] is None:
                    h = watch.check(ids)
                    if h is not None:
                        st["hit"] = h
                        eng.cancel()

            def on_tokens(ids):
                look(ids)
                h = st["hit"]
                arr = ids[:max(stream.seen, h.at)] if h is not None else ids
                if self.fmt.think_end in arr.tolist():
                    pos = arr.tolist().index(self.fmt.think_end)
                    deliver(stream.feed(arr[:pos + 1]))
                    eng.cancel()
                else:
                    deliver(stream.feed(arr))

            think_stops = (self.fmt.think_end, eos_ids[0]) if eos_ids else (self.fmt.think_end,)
            n1 = min(limit, budget) if budget else limit
            r1 = eng.generate(cur_prefix, n1, stop_ids=think_stops, on_tokens=on_tokens)
            out_ids = np.asarray(r1.ids, np.int32)
            look(out_ids)
            usage.cached_tokens = r1.cached_tokens
            usage.snap_mode = r1.snap_mode
            usage.passes += r1.passes
            usage.prefill_ms += r1.prefill_ms
            if usage.prompt_ms == 0.0:
                usage.prompt_ms = r1.prefill_ms
            usage.gen_ms += r1.gen_ms
            usage.draft_n += r1.draft_n
            usage.draft_n_accepted += r1.draft_n_accepted
            _note_parallel(usage, r1)

            hit = st["hit"]
            if hit is not None:
                out_ids = out_ids[:max(stream.seen, hit.at)]
            id_list = out_ids.tolist()
            if self.fmt.think_end in id_list:
                pos = id_list.index(self.fmt.think_end)
                kept = out_ids[:pos + 1]
                deliver(stream.feed(kept, final=True))
                usage.reasoning_tokens += pos
                return np.concatenate([cur_prefix, kept]).astype(np.int32), len(kept), True
            deliver(stream.feed(out_ids, final=True))
            if hit is not None and hit.where == "reasoning":
                info = dict(where=hit.where, kind=hit.kind, period=hit.period, run=hit.run, at=hit.at, tokens_before=len(out_ids))
                usage.loop_guard = info
                usage.reasoning_tokens += len(out_ids)
                if len(out_ids) + len(self.bridge) >= limit:
                    return np.concatenate([cur_prefix, out_ids]).astype(np.int32), len(out_ids), False
                emit("reasoning", loopguard.BUDGET_NOTICE if info.get("kind") == "budget" else loopguard.NOTICE)
                nxt = np.concatenate([cur_prefix, out_ids, self.bridge]).astype(np.int32)
                return nxt, len(out_ids) + len(self.bridge), True
            usage.reasoning_tokens += len(out_ids)
            return np.concatenate([cur_prefix, out_ids]).astype(np.int32), len(out_ids), False

        if in_reasoning and allow_think:
            prefix, n_th, closed = run_spec_thinking(prefix, True, max_new - n_prefix_gen)
            n_prefix_gen += n_th
            if not closed:
                usage.completion_tokens = n_prefix_gen
                usage.finish = "length"
                return usage

        rem = min(max_new - n_prefix_gen, eng.max_ctx - len(prefix) - CONTEXT_MARGIN)
        if rem <= 0:
            usage.completion_tokens = n_prefix_gen
            usage.finish = "length"
            return usage

        suppressed = frozenset(int(x) for x in (getattr(eng, "suppressed_ids", ()) or ()))
        special = set(int(x) for x in eos_ids) | set(suppressed)
        for sp_tok in (getattr(self.fmt, "think_start", -1), getattr(self.fmt, "think_end", -1),
                       getattr(self.fmt, "im_start", -1), getattr(self.fmt, "im_end", -1)):
            if isinstance(sp_tok, int) and sp_tok >= 0:
                special.add(sp_tok)
        vocab_size = getattr(getattr(eng, "pack", None), "vocab_size", None)
        mask_cache = grammar.get_token_mask_cache(self.fmt, vocab_size=vocab_size, special_ids=special)

        if hasattr(eng, "_cancelled"):
            eng._cancelled = False
        t0 = time.perf_counter()
        logits = eng.prefill_logits(prefix, reset=True)
        if allow_zero_fallback and not np.any(logits):
            return None
        pre_ms = (time.perf_counter() - t0) * 1000.0
        usage.prefill_ms += pre_ms
        if not had_think_stage:
            usage.prompt_ms = pre_ms

        smp = Sampling(p.temperature, p.top_p, p.top_k, p.min_p, seed)
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        gstate = gram.initial_state()

        # Gemma 4 with enable_thinking=True starts outside <|channel>thought\n; allow clean entry into thinking at step 0.
        first_tok: Optional[int] = None
        g4_can_think = (allow_think and is_gemma4 and not in_reasoning and bool(p.template_kwargs.get("enable_thinking"))
                        and getattr(self.fmt, "think_start", -1) >= 0 and self.fmt.think_start not in suppressed)
        if g4_can_think and rem > 1:
            extra0 = (self.fmt.think_start,)
            allowed0 = mask_cache.allowed_token_ids(gram, gstate, eos_ids=eos_ids, ignore_eos=p.ignore_eos, extra_ids=extra0)
            if allowed0.size > 0:
                tok0 = grammar.sample_masked(logits, allowed0, smp, rng)
                if tok0 == self.fmt.think_start:
                    prefix_with_start = np.concatenate([prefix, np.asarray([tok0], np.int32)]).astype(np.int32)
                    prefix, n_th, closed = run_spec_thinking(prefix_with_start, True, rem - 1, strip_g4_hdr=True)
                    n_prefix_gen += 1 + n_th
                    if not closed:
                        usage.completion_tokens = n_prefix_gen
                        usage.finish = "length"
                        return usage
                    rem = min(max_new - n_prefix_gen, eng.max_ctx - len(prefix) - CONTEXT_MARGIN)
                    if rem <= 0:
                        usage.completion_tokens = n_prefix_gen
                        usage.finish = "length"
                        return usage
                    if hasattr(eng, "_cancelled"):
                        eng._cancelled = False
                    t1 = time.perf_counter()
                    logits = eng.prefill_logits(prefix, reset=True)
                    usage.prefill_ms += (time.perf_counter() - t1) * 1000.0
                else:
                    first_tok = tok0

        ans_stream = OutputStream(self.fmt, False, hidden_ids=eos_ids)
        ans_stream._lead = False
        gen_ids: List[int] = []
        finish = "length"
        eos_set = frozenset(int(x) for x in eos_ids)
        for step in range(rem):
            if step == 0 and first_tok is not None:
                tok = first_tok
            else:
                allowed = mask_cache.allowed_token_ids(gram, gstate, eos_ids=eos_ids, ignore_eos=p.ignore_eos)
                if allowed.size == 0:
                    break
                tok = grammar.sample_masked(logits, allowed, smp, rng)
            gen_ids.append(tok)
            deliver(ans_stream.feed(np.asarray(gen_ids, np.int32)))
            if not p.ignore_eos and tok in eos_set:
                finish = "stop"
                break
            if stopf.hit or single_tool_stop[0]:
                finish = "stop"
                break
            nxt = gram.advance(gstate, mask_cache.token_text(tok))
            if nxt is None:
                break
            gstate = nxt
            if step + 1 < rem:
                if getattr(eng, "_cancelled", False):
                    finish = "cancelled"
                    break
                ts = time.perf_counter()
                logits = eng.step_logits(tok)
                usage.gen_ms += (time.perf_counter() - ts) * 1000.0
                usage.passes += 1

        deliver(ans_stream.feed(np.asarray(gen_ids, np.int32), final=True))
        if stopf.hit or single_tool_stop[0]:
            finish = "stop"
        if single_tool_stop[0]:
            usage.tool_calls = 1
        else:
            tail = stopf.flush()
            if tail:
                answer(tail)
            if single_tool_stop[0]:
                finish = "stop"
                usage.tool_calls = 1
            elif toolf is not None:
                for kind, item in toolf.flush():
                    if single_tool_stop[0]:
                        break
                    emit(kind, item)
                    if kind == "tool_call" and single_tool:
                        single_tool_stop[0] = True
                        break
                if single_tool_stop[0]:
                    finish = "stop"
                    usage.tool_calls = 1
                else:
                    usage.tool_calls = toolf.calls
        if usage.loop_guard is not None:
            usage.loop_guard.update(answer_tokens=len(gen_ids), extra_tokens=len(self.bridge) + len(gen_ids))
        usage.completion_tokens = n_prefix_gen + len(gen_ids)
        usage.finish = "stop" if finish == "stop" else "length"
        if usage.tool_calls and usage.finish == "stop":
            usage.finish = "tool_calls"
        elif stopf.hit:
            usage.stop_sequence = stopf.hit_sequence
        return usage
