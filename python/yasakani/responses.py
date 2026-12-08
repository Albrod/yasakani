# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""OpenAI Responses API dialect (``/v1/responses``) layered over YASAKANI's chat runner.

Translates OpenAI Responses requests (``input`` strings/items, ``instructions``,
``reasoning.effort``, flat function ``tools``, ``tool_choice``, ``text.format``,
and ``previous_response_id`` chains) into :class:`yasakani.chat.ChatParams`,
tracks stored responses in a thread-safe bounded LRU cache, and formats
non-streaming JSON responses and Responses SSE lifecycles.
"""
from __future__ import annotations

import collections
import json
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .api_common import SingleToolGate, make_tool_call_id, message_turn_salt, parse_sampling_and_limits
from .chat import ChatParams, RequestError, Usage

DEFAULT_STORE_ENTRIES = 256
DEFAULT_STORE_MAX_BYTES = 128 * 1024 * 1024
DEFAULT_STORE_ENTRY_BYTES = 40 * 1024 * 1024
_REASONING_EFFORTS = ("none", "off", "minimal", "low", "medium", "high", "xhigh")
_REASONING_SUMMARIES = ("auto", "concise", "detailed")
_TEXT_PART_TYPES = ("input_text", "output_text", "text")
_IMAGE_PART_TYPES = ("input_image", "image_url")


class ResponseNotFoundError(RequestError):
    """Missing response or ``previous_response_id`` (maps to HTTP 404)."""

    status_code = 404

    def __init__(self, message: str, code: str = "response_not_found"):
        super().__init__(message)
        self.code = code


class ResponseStore:
    """Thread-safe bounded in-memory LRU store for ``/v1/responses/{id}`` and continuation state."""

    def __init__(
        self,
        max_entries: int = DEFAULT_STORE_ENTRIES,
        max_bytes: int = DEFAULT_STORE_MAX_BYTES,
        max_entry_bytes: Optional[int] = None,
    ):
        self.max_entries = max(0, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        if max_entry_bytes is None:
            self.max_entry_bytes = min(DEFAULT_STORE_ENTRY_BYTES, self.max_bytes)
        else:
            self.max_entry_bytes = min(max(0, int(max_entry_bytes)), self.max_bytes)
        self._lock = threading.Lock()
        self._entries: "collections.OrderedDict[str, tuple[bytes, bytes]]" = collections.OrderedDict()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        """Total serialized bytes currently retained across response and history payloads."""
        with self._lock:
            return self._total_bytes

    def get(self, response_id: str) -> Optional[dict]:
        """Return a fresh copy of the stored response object, or ``None`` if absent."""
        pair = self.get_with_history(response_id)
        return None if pair is None else pair[0]

    def get_with_history(self, response_id: str) -> Optional[Tuple[dict, List[dict]]]:
        """Return ``(response, history_items)`` and refresh LRU recency, or ``None`` if absent."""
        with self._lock:
            raw = self._entries.get(response_id)
            if raw is None:
                return None
            self._entries.move_to_end(response_id)
            resp_bytes, hist_bytes = raw
        return json.loads(resp_bytes.decode("utf-8")), json.loads(hist_bytes.decode("utf-8"))

    def put(self, response: dict, history_items: Sequence[dict]) -> bool:
        """Persist an immutable snapshot of ``response`` and sanitized ``history_items`` within size limits."""
        if self.max_entries <= 0 or self.max_bytes <= 0 or self.max_entry_bytes <= 0:
            return False
        rid = response["id"]
        pruned_history = _prune_history_items(history_items)
        resp_bytes = json.dumps(response, ensure_ascii=False).encode("utf-8")
        hist_bytes = json.dumps(pruned_history, ensure_ascii=False).encode("utf-8")
        entry_bytes = len(resp_bytes) + len(hist_bytes)
        if len(hist_bytes) > self.max_entry_bytes or entry_bytes > self.max_entry_bytes or entry_bytes > self.max_bytes:
            compacted, changed = _compact_data_image_history(pruned_history)
            if changed:
                hist_bytes = json.dumps(compacted, ensure_ascii=False).encode("utf-8")
                entry_bytes = len(resp_bytes) + len(hist_bytes)
        if len(hist_bytes) > self.max_entry_bytes or entry_bytes > self.max_entry_bytes or entry_bytes > self.max_bytes:
            return False
        with self._lock:
            old = self._entries.get(rid)
            if old is not None:
                self._total_bytes -= len(old[0]) + len(old[1])
            self._entries[rid] = (resp_bytes, hist_bytes)
            self._total_bytes += entry_bytes
            self._entries.move_to_end(rid)
            while self._entries and (len(self._entries) > self.max_entries or self._total_bytes > self.max_bytes):
                _, (ev_resp, ev_hist) = self._entries.popitem(last=False)
                self._total_bytes -= len(ev_resp) + len(ev_hist)
        return True

    def delete(self, response_id: str) -> bool:
        """Remove ``response_id`` if present and report whether an entry was deleted."""
        with self._lock:
            old = self._entries.pop(response_id, None)
            if old is None:
                return False
            self._total_bytes -= len(old[0]) + len(old[1])
            return True

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


@dataclass
class ResponsesContext:
    """Per-request Responses metadata needed after generation completes."""

    response_id: str
    hex_id: str
    created_at: int
    model_id: str
    store: bool
    previous_response_id: Optional[str]
    instructions: Optional[str]
    input_items: List[dict]
    parallel_tool_calls: bool
    tools_echo: List[dict]
    tool_choice_echo: object
    text_echo: dict
    reasoning_echo: Optional[dict]
    metadata: dict
    max_output_tokens: Optional[int]
    seed: Optional[int]
    temperature: float
    top_p: float
    turn_salt: int = 0


def parse_response_id(path: str) -> Optional[str]:
    """Extract ``{response_id}`` from ``/v1/responses/{response_id}``, or return ``None``."""
    prefix = "/v1/responses/"
    if not path.startswith(prefix):
        return None
    rid = path[len(prefix):]
    if not rid or "/" in rid:
        return None
    return rid


def make_call_id(seed: Optional[int], index: int, *, turn_salt: Optional[int] = None) -> str:
    """Return a deterministic ``call_<sha256>`` when ``seed`` is fixed, else random ``call_<uuid>``."""
    return make_tool_call_id("call_", seed, index, turn_salt=turn_salt)


def _extract_text(value: Any, allowed_types: Tuple[str, ...] = _TEXT_PART_TYPES) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise RequestError("content must be a string or a list of content parts")
    chunks: List[str] = []
    for part in value:
        if not isinstance(part, dict) or part.get("type") not in allowed_types or not isinstance(part.get("text"), str):
            raise RequestError("only text content parts are supported here")
        chunks.append(part["text"])
    return "".join(chunks)


def _image_part_from_responses(part: dict) -> Tuple[dict, dict]:
    kind = part.get("type")
    raw = part.get("image_url")
    if isinstance(raw, dict):
        url = raw.get("url")
        detail = raw.get("detail")
    else:
        url = raw
        detail = part.get("detail")
    if not isinstance(url, str) or not url:
        raise RequestError("%s requires a non-empty image_url" % kind)
    if detail is not None and not isinstance(detail, str):
        raise RequestError("%s detail must be a string" % kind)
    image_obj: Dict[str, Any] = {"url": url}
    clean_part: Dict[str, Any] = {"type": "input_image", "image_url": url}
    if detail is not None:
        image_obj["detail"] = detail
        clean_part["detail"] = detail
    return {"type": "image_url", "image_url": image_obj}, clean_part


def _convert_and_sanitize_content(value: Any) -> Tuple[Any, Any]:
    """Convert Responses string/part list into Chat Completions content and sanitized Responses content."""
    if value is None:
        return "", ""
    if isinstance(value, str):
        return value, value
    if not isinstance(value, list):
        raise RequestError("content must be a string or a list of content parts")
    chat_parts: List[dict] = []
    clean_parts: List[dict] = []
    has_image = False
    for part in value:
        if not isinstance(part, dict):
            raise RequestError("each content part must be a JSON object")
        kind = part.get("type")
        if kind in _TEXT_PART_TYPES:
            text = part.get("text")
            if not isinstance(text, str):
                raise RequestError("content part %r requires a string 'text' field" % (kind,))
            chat_parts.append({"type": "text", "text": text})
            clean_parts.append({"type": kind, "text": text})
        elif kind in _IMAGE_PART_TYPES:
            has_image = True
            chat_img, clean_img = _image_part_from_responses(part)
            chat_parts.append(chat_img)
            clean_parts.append(clean_img)
        else:
            raise RequestError("unsupported Responses content part type %r" % (kind,))
    if not has_image:
        joined = "".join(p["text"] for p in chat_parts)
        return joined, joined
    return chat_parts, clean_parts


def _convert_content(value: Any):
    """Convert Responses string or part list into Chat Completions message content."""
    return _convert_and_sanitize_content(value)[0]


def _sanitize_history_item(item: dict) -> Optional[dict]:
    """Project a single Responses history item to only the fields consumed on continuation."""
    kind = item.get("type", "message")
    if kind == "message":
        role = item.get("role")
        if role in ("user", "system", "developer"):
            _, clean_c = _convert_and_sanitize_content(item.get("content"))
            return {"type": "message", "role": role, "content": clean_c}
        if role == "assistant":
            return {"type": "message", "role": "assistant", "content": _extract_text(item.get("content"))}
        raise RequestError("unsupported message role: %r" % (role,))
    if kind == "reasoning":
        content = item.get("content")
        text = _extract_text(content, ("reasoning_text", "text")) if content is not None else ""
        if text:
            return {"type": "reasoning", "content": [{"type": "reasoning_text", "text": text}]}
        summary = item.get("summary")
        if summary is not None:
            text = _extract_text(summary, ("summary_text", "text"))
        if text:
            return {"type": "reasoning", "summary": [{"type": "summary_text", "text": text}]}
        return {"type": "reasoning"}
    if kind == "function_call":
        call_id = item.get("call_id")
        name = item.get("name")
        arguments = item.get("arguments")
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
            raise RequestError("function_call requires non-empty 'call_id' and 'name'")
        if not isinstance(arguments, str):
            raise RequestError("function_call arguments must be a JSON string")
        return {"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments}
    if kind == "function_call_output":
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise RequestError("function_call_output requires a non-empty 'call_id'")
        raw_out = item.get("output")
        if isinstance(raw_out, dict) and "content" in raw_out:
            raw_out = raw_out["content"]
        elif isinstance(raw_out, dict):
            raise RequestError("function_call_output output must be a string or content list")
        _, clean_c = _convert_and_sanitize_content(raw_out)
        return {"type": "function_call_output", "call_id": call_id, "output": clean_c}
    raise RequestError("unsupported input item type %r" % (kind,))


def _compact_data_image_parts(content: Any) -> Tuple[Any, bool]:
    if not isinstance(content, list):
        return content, False
    out: List[dict] = []
    changed = False
    for p in content:
        if isinstance(p, dict) and p.get("type") in _IMAGE_PART_TYPES:
            raw_url = p.get("image_url")
            url_s = raw_url.get("url") if isinstance(raw_url, dict) else raw_url
            if isinstance(url_s, str) and url_s.startswith("data:image/"):
                out.append({"type": "input_text", "text": "[image]"})
                changed = True
                continue
        out.append(p)
    return (out if changed else content), changed


def _compact_data_image_history(history_items: Sequence[dict]) -> Tuple[List[dict], bool]:
    """Strip bulky ``data:image/...;base64`` payloads when an entry exceeds ``max_entry_bytes``."""
    out: List[dict] = []
    any_changed = False
    for item in history_items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type", "message")
        if kind == "message":
            comp_c, ch = _compact_data_image_parts(item.get("content"))
            if ch:
                any_changed = True
                out.append({**item, "content": comp_c})
                continue
        elif kind == "function_call_output":
            comp_o, ch = _compact_data_image_parts(item.get("output"))
            if ch:
                any_changed = True
                out.append({**item, "output": comp_o})
                continue
        out.append(item)
    return out, any_changed


def _prune_history_items(history_items: Sequence[dict]) -> List[dict]:
    """Strip unused fields from history items before storing in :class:`ResponseStore`."""
    pruned: List[dict] = []
    for item in history_items:
        if not isinstance(item, dict):
            continue
        try:
            clean = _sanitize_history_item(item)
        except RequestError:
            continue
        if clean is not None:
            pruned.append(clean)
    return pruned


def canonical_input(raw_input: Any) -> List[dict]:
    """Normalize ``input`` (string or list of item objects) into a list of canonical items."""
    if raw_input is None:
        raise RequestError("input is required")
    if isinstance(raw_input, str):
        return [{"type": "message", "role": "user", "content": raw_input}]
    if isinstance(raw_input, list):
        for i, item in enumerate(raw_input):
            if not isinstance(item, dict):
                raise RequestError("input[%d] must be a JSON object" % i)
        return list(raw_input)
    raise RequestError("input must be a string or an array of input items")


def _normalize_input_with_history(instructions: Optional[str], items: Sequence[dict]) -> Tuple[List[dict], List[dict]]:
    """Convert Responses ``instructions`` + ``items`` into ``(chat_messages, sanitized_history_items)``."""
    if instructions is not None and not isinstance(instructions, str):
        raise RequestError("instructions must be a string")
    if not items:
        raise RequestError("input must be a non-empty string or array")

    messages: List[dict] = []
    clean_items: List[dict] = []
    if instructions:
        messages.append({"role": "system", "content": instructions})

    pending: Optional[dict] = None
    call_names: Dict[str, str] = {}

    def assistant() -> dict:
        nonlocal pending
        if pending is None:
            pending = {"role": "assistant", "content": []}
        return pending

    def flush() -> None:
        nonlocal pending
        if pending is None:
            return
        pending["content"] = "".join(pending["content"])
        if "reasoning_content" in pending:
            pending["reasoning_content"] = "".join(pending["reasoning_content"])
        messages.append(pending)
        pending = None

    def append_system(text: str) -> None:
        flush()
        # Qwen3.8 templates reject a second leading system message; merge consecutive leading system messages cleanly.
        if len(messages) == 1 and messages[0]["role"] == "system":
            if text:
                messages[0]["content"] = (messages[0]["content"] + "\n\n" + text) if messages[0]["content"] else text
            return
        messages.append({"role": "system", "content": text})

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise RequestError("input[%d] must be a JSON object" % i)
        kind = item.get("type", "message")
        if kind == "message":
            role = item.get("role")
            if role == "user":
                flush()
                chat_c, clean_c = _convert_and_sanitize_content(item.get("content"))
                messages.append({"role": "user", "content": chat_c})
                clean_items.append({"type": "message", "role": "user", "content": clean_c})
            elif role in ("system", "developer"):
                chat_c, clean_c = _convert_and_sanitize_content(item.get("content"))
                if isinstance(chat_c, list):
                    flush()
                    messages.append({"role": "system", "content": chat_c})
                else:
                    append_system(chat_c)
                clean_items.append({"type": "message", "role": role, "content": clean_c})
            elif role == "assistant":
                text = _extract_text(item.get("content"))
                assistant()["content"].append(text)
                clean_items.append({"type": "message", "role": "assistant", "content": text})
            else:
                raise RequestError("unsupported message role: %r" % (role,))
        elif kind == "reasoning":
            content = item.get("content")
            text = _extract_text(content, ("reasoning_text", "text")) if content is not None else ""
            from_content = bool(text)
            if not text:
                summary = item.get("summary")
                if summary is not None:
                    text = _extract_text(summary, ("summary_text", "text"))
            if text:
                assistant().setdefault("reasoning_content", []).append(text)
                if from_content:
                    clean_items.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": text}]})
                else:
                    clean_items.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": text}]})
            else:
                clean_items.append({"type": "reasoning"})
        elif kind == "function_call":
            call_id = item.get("call_id")
            name = item.get("name")
            arguments = item.get("arguments")
            if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                raise RequestError("function_call requires non-empty 'call_id' and 'name'")
            if not isinstance(arguments, str):
                raise RequestError("function_call arguments must be a JSON string")
            call_names[call_id] = name
            assistant().setdefault("tool_calls", []).append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
            clean_items.append({"type": "function_call", "call_id": call_id, "name": name, "arguments": arguments})
        elif kind == "function_call_output":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                raise RequestError("function_call_output requires a non-empty 'call_id'")
            raw_out = item.get("output")
            if isinstance(raw_out, dict) and "content" in raw_out:
                raw_out = raw_out["content"]
            elif isinstance(raw_out, dict):
                raise RequestError("function_call_output output must be a string or content list")
            flush()
            chat_c, clean_c = _convert_and_sanitize_content(raw_out)
            msg: Dict[str, Any] = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": chat_c,
            }
            if call_id in call_names:
                msg["name"] = call_names[call_id]
            messages.append(msg)
            clean_items.append({"type": "function_call_output", "call_id": call_id, "output": clean_c})
        else:
            raise RequestError("unsupported input item type %r" % (kind,))

    flush()
    return messages, clean_items


def normalize_input(instructions: Optional[str], items: Sequence[dict]) -> List[dict]:
    """Convert Responses ``instructions`` + ``items`` into Chat Completions messages."""
    return _normalize_input_with_history(instructions, items)[0]


def _translate_tools(raw_tools: Any) -> Tuple[Optional[List[dict]], List[dict]]:
    if raw_tools is None:
        return None, []
    if not isinstance(raw_tools, list):
        raise RequestError("tools must be a list")
    if not raw_tools:
        return None, []
    chat_tools: List[dict] = []
    echo_tools: List[dict] = []
    for i, tool in enumerate(raw_tools):
        if not isinstance(tool, dict):
            raise RequestError("tools[%d] must be a JSON object" % i)
        if tool.get("type") != "function":
            raise RequestError("only tools of type \"function\" are supported (got %r)" % (tool.get("type"),))
        desc = tool.get("description")
        if desc is not None and not isinstance(desc, str):
            raise RequestError("tools[%d].description must be a string" % i)
        fn: Dict[str, Any] = {}
        if "name" in tool:
            fn["name"] = tool["name"]
        if desc is not None:
            fn["description"] = desc
        if "parameters" in tool:
            fn["parameters"] = tool["parameters"]
        chat_tools.append({"type": "function", "function": fn})

        echo: Dict[str, Any] = {"type": "function", "name": tool.get("name")}
        if desc is not None:
            echo["description"] = desc
        echo["parameters"] = tool.get("parameters") or {"type": "object", "properties": {}}
        if "strict" in tool and tool["strict"] is not None:
            echo["strict"] = bool(tool["strict"])
        echo_tools.append(echo)
    return chat_tools, echo_tools


def _translate_tool_choice(choice: Any) -> Tuple[Any, Any]:
    if choice is None:
        return None, "auto"
    if isinstance(choice, str):
        if choice not in ("auto", "none", "required"):
            raise RequestError("tool_choice %r is not supported; use 'auto', 'none', 'required' or a function" % (choice,))
        return choice, choice
    if isinstance(choice, dict):
        if choice.get("type") != "function" or not isinstance(choice.get("name"), str) or not choice["name"]:
            raise RequestError("tool_choice of type 'function' requires a non-empty 'name'")
        name = choice["name"]
        return {"type": "function", "function": {"name": name}}, {"type": "function", "name": name}
    raise RequestError("invalid tool_choice")


def _translate_text_format(text_cfg: Any) -> Tuple[Optional[dict], dict]:
    if text_cfg is None:
        return None, {"format": {"type": "text"}}
    if not isinstance(text_cfg, dict):
        raise RequestError("text must be a JSON object")
    verbosity = text_cfg.get("verbosity")
    if verbosity is not None and (not isinstance(verbosity, str) or verbosity not in ("low", "medium", "high")):
        raise RequestError("text.verbosity must be one of 'low', 'medium', 'high'")
    fmt = text_cfg.get("format")
    if fmt is None:
        echo: Dict[str, Any] = {"format": {"type": "text"}}
        if verbosity is not None:
            echo["verbosity"] = verbosity
        return None, echo
    if not isinstance(fmt, dict):
        raise RequestError("text.format must be a JSON object")
    ftype = fmt.get("type")
    if ftype == "text":
        echo = {"format": {"type": "text"}}
        if verbosity is not None:
            echo["verbosity"] = verbosity
        return None, echo
    if ftype == "json_object":
        echo = {"format": {"type": "json_object"}}
        if verbosity is not None:
            echo["verbosity"] = verbosity
        return {"type": "json_object"}, echo
    if ftype == "json_schema":
        js = {k: fmt[k] for k in ("name", "description", "schema", "strict") if k in fmt}
        rf = {"type": "json_schema", "json_schema": js}
        echo_fmt: Dict[str, Any] = {"type": "json_schema"}
        echo_fmt.update(js)
        echo = {"format": echo_fmt}
        if verbosity is not None:
            echo["verbosity"] = verbosity
        return rf, echo
    raise RequestError("text.format.type %r is not supported; use 'text', 'json_object' or 'json_schema'" % (ftype,))


def _apply_reasoning(body: dict, chat_body: dict, cfg) -> Optional[dict]:
    reasoning = body.get("reasoning")
    if reasoning is None:
        return None
    if not isinstance(reasoning, dict):
        raise RequestError("reasoning must be a JSON object")
    effort = reasoning.get("effort")
    summary = reasoning.get("summary")
    if summary is not None and (not isinstance(summary, str) or summary not in _REASONING_SUMMARIES):
        raise RequestError("reasoning.summary must be one of auto, concise, detailed")

    kw = dict(chat_body.get("chat_template_kwargs") or {})
    kw_thinking = kw.get("thinking")
    kw_thinking_type = kw_thinking.get("type") if isinstance(kw_thinking, dict) else None
    if effort is not None:
        allowed = set(_REASONING_EFFORTS)
        aliases = getattr(cfg, "effort_aliases", None)
        if aliases:
            allowed.update(aliases)
        if getattr(cfg, "hf_inkling2", False):
            allowed.add("max")
        if not isinstance(effort, str) or effort not in allowed:
            raise RequestError("reasoning.effort must be one of " + ", ".join(_REASONING_EFFORTS))
        if effort in ("none", "off"):
            if kw.get("enable_thinking") is True or kw_thinking_type == "enabled":
                raise RequestError("conflicting reasoning.effort=%r and enable_thinking=True" % (effort,))
            chat_body["enable_thinking"] = False
        else:
            if kw.get("enable_thinking") is False or kw_thinking_type == "disabled":
                raise RequestError("conflicting reasoning.effort=%r and enable_thinking=False" % (effort,))
            chat_body["reasoning_effort"] = effort
            chat_body["enable_thinking"] = True

    out: Dict[str, Any] = {}
    if effort is not None:
        out["effort"] = effort
    if summary is not None:
        out["summary"] = summary
    return out or {}


def parse_request(
    body: Any,
    cfg,
    store: ResponseStore,
    *,
    images: bool = False,
) -> Tuple[ChatParams, ResponsesContext]:
    """Validate and translate a ``POST /v1/responses`` JSON body into ``(ChatParams, ResponsesContext)``."""
    from .server import parse_chat_request

    if not isinstance(body, dict):
        raise RequestError("the request body must be a JSON object")
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        raise RequestError("model must be a string")
    if body.get("conversation") is not None:
        raise RequestError("conversation is not supported")
    if body.get("background") not in (None, False):
        raise RequestError("background responses are not supported")
    if body.get("truncation") not in (None, "disabled"):
        raise RequestError("only disabled truncation is supported")

    store_flag = body.get("store")
    if store_flag is not None and not isinstance(store_flag, bool):
        raise RequestError("store must be a boolean")
    want_store = True if store_flag is None else store_flag

    stream_flag = body.get("stream")
    if stream_flag is not None and not isinstance(stream_flag, bool):
        raise RequestError("stream must be a boolean")

    parallel_tc = body.get("parallel_tool_calls")
    if parallel_tc is not None and not isinstance(parallel_tc, bool):
        raise RequestError("parallel_tool_calls must be a boolean")
    parallel_echo = True if parallel_tc is None else parallel_tc

    metadata = body.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise RequestError("metadata must be a JSON object")

    include = body.get("include")
    if include is not None and (not isinstance(include, list) or not all(isinstance(x, str) for x in include)):
        raise RequestError("include must be a list of strings")

    previous_id = body.get("previous_response_id")
    previous_items: List[dict] = []
    prev_instructions: Optional[str] = None
    if previous_id is not None:
        if not isinstance(previous_id, str) or not previous_id:
            raise RequestError("previous_response_id must be a non-empty string")
        prev = store.get_with_history(previous_id)
        if prev is None:
            raise ResponseNotFoundError("previous response not found", code="previous_response_not_found")
        prev_resp, previous_items = prev
        if isinstance(prev_resp.get("instructions"), str):
            prev_instructions = prev_resp["instructions"]

    new_items = canonical_input(body.get("input"))
    combined_items = [*previous_items, *new_items]
    raw_instructions = body.get("instructions")
    instructions = prev_instructions if ("instructions" not in body or raw_instructions is None) else raw_instructions
    messages, clean_items = _normalize_input_with_history(instructions, combined_items)

    chat_tools, tools_echo = _translate_tools(body.get("tools"))
    chat_tool_choice, tool_choice_echo = _translate_tool_choice(body.get("tool_choice"))
    response_format, text_echo = _translate_text_format(body.get("text"))

    limits = parse_sampling_and_limits(body, cfg, max_token_keys=("max_output_tokens",))

    raw_kw = body.get("chat_template_kwargs")
    if raw_kw is not None and not isinstance(raw_kw, dict):
        raise RequestError("chat_template_kwargs must be an object")

    chat_body: Dict[str, Any] = {
        "messages": messages,
        "tools": chat_tools,
        "tool_choice": chat_tool_choice,
        "response_format": response_format,
        "parallel_tool_calls": parallel_echo,
    }
    if raw_kw is not None:
        chat_body["chat_template_kwargs"] = dict(raw_kw)

    for key in ("stop", "thinking_budget"):
        if key in body:
            chat_body[key] = body[key]

    reasoning_echo = _apply_reasoning(body, chat_body, cfg)
    params = parse_chat_request(chat_body, cfg, images=images, _limits=limits)

    if response_format is not None and response_format.get("type") == "json_schema" and params.response_format:
        text_echo["format"] = {"type": "json_schema", **params.response_format["json_schema"]}

    hex_id = uuid.uuid4().hex[:24]
    ctx = ResponsesContext(
        response_id=f"resp_{hex_id}",
        hex_id=hex_id,
        created_at=int(time.time()),
        model_id=cfg.model_id,
        store=want_store,
        previous_response_id=previous_id,
        instructions=instructions,
        input_items=clean_items,
        parallel_tool_calls=parallel_echo,
        tools_echo=tools_echo,
        tool_choice_echo=tool_choice_echo,
        text_echo=text_echo,
        reasoning_echo=reasoning_echo,
        metadata=dict(metadata) if metadata is not None else {},
        max_output_tokens=params.max_tokens,
        seed=params.seed,
        temperature=params.temperature,
        top_p=params.top_p,
        turn_salt=message_turn_salt(params.messages),
    )
    return params, ctx


def usage_payload(u: Usage) -> dict:
    """Format :class:`yasakani.chat.Usage` as an OpenAI Responses ``usage`` object."""
    in_details: Dict[str, Any] = {"cached_tokens": max(0, int(u.cached_tokens))}
    vis = getattr(u, "vision", None)
    if isinstance(vis, dict) and vis.get("images"):
        in_details["image_tokens"] = int(vis.get("image_tokens", 0))
    return {
        "input_tokens": max(0, int(u.prompt_tokens)),
        "input_tokens_details": in_details,
        "output_tokens": max(0, int(u.completion_tokens)),
        "output_tokens_details": {"reasoning_tokens": max(0, int(u.reasoning_tokens))},
        "total_tokens": max(0, int(u.prompt_tokens) + int(u.completion_tokens)),
    }


def _output_text_from_items(output: Sequence[dict]) -> str:
    chunks: List[str] = []
    for item in output:
        if item.get("type") == "message":
            for part in item.get("content") or ():
                if isinstance(part, dict) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    chunks.append(part["text"])
    return "".join(chunks)


def build_response_object(
    ctx: ResponsesContext,
    status: str,
    output: List[dict],
    *,
    usage: Optional[Usage] = None,
    error: Optional[dict] = None,
    timings: Optional[dict] = None,
) -> dict:
    """Build a complete OpenAI Responses API ``response`` object."""
    obj: Dict[str, Any] = {
        "id": ctx.response_id,
        "object": "response",
        "created_at": ctx.created_at,
        "status": status,
        "error": error,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "instructions": ctx.instructions,
        "max_output_tokens": ctx.max_output_tokens,
        "model": ctx.model_id,
        "output": output,
        "output_text": _output_text_from_items(output),
        "parallel_tool_calls": ctx.parallel_tool_calls,
        "previous_response_id": ctx.previous_response_id,
        "reasoning": ctx.reasoning_echo,
        "store": ctx.store,
        "temperature": ctx.temperature,
        "text": ctx.text_echo,
        "tool_choice": ctx.tool_choice_echo,
        "tools": ctx.tools_echo,
        "top_p": ctx.top_p,
        "truncation": "disabled",
        "usage": usage_payload(usage) if usage is not None else None,
        "metadata": ctx.metadata,
    }
    if timings is not None:
        obj["timings"] = timings
    return obj


class ResponsesResponder:
    """Stream/non-stream Responses lifecycle driver shared with :mod:`yasakani.server`."""

    def __init__(
        self,
        handler,
        state,
        ctx: ResponsesContext,
        *,
        stream: bool,
        timings_fn: Callable[[Usage], dict],
        write_lock: Optional[threading.Lock] = None,
        on_write: Optional[Callable[[], None]] = None,
        single_tool_gate: Optional[SingleToolGate] = None,
        on_tool_limit: Optional[Callable[[], None]] = None,
    ):
        self._handler = handler
        self._state = state
        self._ctx = ctx
        self.stream = bool(stream)
        self._timings_fn = timings_fn
        self._write_lock = write_lock if write_lock is not None else threading.Lock()
        self._on_write = on_write
        self._gate = (
            single_tool_gate
            if single_tool_gate is not None
            else SingleToolGate(enabled=not ctx.parallel_tool_calls, on_limit=on_tool_limit)
        )
        self.started = False
        self._seq = 0
        self._output: List[dict] = []
        self._call_idx = 0
        self._active_kind: Optional[str] = None
        self._active_id: Optional[str] = None
        self._active_idx: int = 0
        self._active_buf: List[str] = []

    def _send_sse_locked(self, event: str, **payload) -> None:
        data = {"type": event, "sequence_number": self._seq, **payload}
        self._seq += 1
        frame = (
            f"event: {event}\n"
            f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
        ).encode("utf-8")
        self._handler.wfile.write(frame)
        self._handler.wfile.flush()
        if self._on_write is not None:
            self._on_write()

    def _snapshot(self, status: str, output: Optional[List[dict]] = None, **extra) -> dict:
        return build_response_object(self._ctx, status, list(self._output if output is None else output), **extra)

    def _start_locked(self) -> None:
        if not self.stream or self.started:
            return
        self.started = True
        self._handler._start_sse()
        self._send_sse_locked("response.created", response=self._snapshot("in_progress", []))
        self._send_sse_locked("response.in_progress", response=self._snapshot("in_progress", []))

    def start(self) -> None:
        with self._write_lock:
            self._start_locked()

    def _item_id(self, prefix: str, index: int) -> str:
        return f"{prefix}_{self._ctx.hex_id}_{index}"

    def _close_active_locked(self, item_status: str = "completed") -> None:
        kind = self._active_kind
        if kind is None:
            return
        idx = self._active_idx
        item_id = self._active_id
        text = "".join(self._active_buf)
        self._active_kind = None
        self._active_id = None
        self._active_buf = []

        if kind == "reasoning":
            item = {
                "id": item_id,
                "type": "reasoning",
                "status": item_status,
                "summary": [{"type": "summary_text", "text": text}] if text else [],
                "content": [{"type": "reasoning_text", "text": text}] if text else [],
            }
            if self.stream:
                self._send_sse_locked(
                    "response.reasoning_summary_text.done",
                    item_id=item_id,
                    output_index=idx,
                    summary_index=0,
                    text=text,
                )
                self._send_sse_locked(
                    "response.reasoning_summary_part.done",
                    item_id=item_id,
                    output_index=idx,
                    summary_index=0,
                    part={"type": "summary_text", "text": text},
                )
                self._send_sse_locked("response.output_item.done", output_index=idx, item=item)
        else:
            part = {"type": "output_text", "text": text, "annotations": []}
            item = {
                "id": item_id,
                "type": "message",
                "status": item_status,
                "role": "assistant",
                "content": [part],
            }
            if self.stream:
                self._send_sse_locked(
                    "response.output_text.done",
                    item_id=item_id,
                    output_index=idx,
                    content_index=0,
                    text=text,
                    logprobs=[],
                )
                self._send_sse_locked(
                    "response.content_part.done",
                    item_id=item_id,
                    output_index=idx,
                    content_index=0,
                    part=part,
                )
                self._send_sse_locked("response.output_item.done", output_index=idx, item=item)
        self._output.append(item)

    def _open_text_item_locked(self, kind: str) -> None:
        idx = len(self._output)
        prefix = "rs" if kind == "reasoning" else "msg"
        item_id = self._item_id(prefix, idx)
        self._active_kind = kind
        self._active_id = item_id
        self._active_idx = idx
        self._active_buf = []
        if not self.stream:
            return
        if kind == "reasoning":
            item = {
                "id": item_id,
                "type": "reasoning",
                "status": "in_progress",
                "summary": [],
                "content": [],
            }
            self._send_sse_locked("response.output_item.added", output_index=idx, item=item)
            self._send_sse_locked(
                "response.reasoning_summary_part.added",
                item_id=item_id,
                output_index=idx,
                summary_index=0,
                part={"type": "summary_text", "text": ""},
            )
        else:
            item = {
                "id": item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            }
            self._send_sse_locked("response.output_item.added", output_index=idx, item=item)
            self._send_sse_locked(
                "response.content_part.added",
                item_id=item_id,
                output_index=idx,
                content_index=0,
                part={"type": "output_text", "text": "", "annotations": []},
            )

    def _on_event_locked(self, kind: str, item: Any) -> None:
        if self.stream:
            self._start_locked()
        if kind == "tool_call":
            self._close_active_locked("completed")
            idx = len(self._output)
            item_id = self._item_id("fc", idx)
            call_id = make_call_id(self._ctx.seed, self._call_idx, turn_salt=self._ctx.turn_salt)
            self._call_idx += 1
            name = item["name"]
            args_str = json.dumps(item["arguments"], ensure_ascii=False)
            done_item = {
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": args_str,
            }
            if self.stream:
                pending_item = {
                    "id": item_id,
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call_id,
                    "name": name,
                    "arguments": "",
                }
                self._send_sse_locked("response.output_item.added", output_index=idx, item=pending_item)
                self._send_sse_locked(
                    "response.function_call_arguments.delta",
                    item_id=item_id,
                    output_index=idx,
                    delta=args_str,
                )
                self._send_sse_locked(
                    "response.function_call_arguments.done",
                    item_id=item_id,
                    output_index=idx,
                    name=name,
                    arguments=args_str,
                )
                self._send_sse_locked("response.output_item.done", output_index=idx, item=done_item)
            self._output.append(done_item)
            return

        if not item:
            return
        text_kind = "reasoning" if kind == "reasoning" else "content"
        if self._active_kind != text_kind:
            self._close_active_locked("completed")
            self._open_text_item_locked(text_kind)
        self._active_buf.append(item)
        if self.stream:
            if text_kind == "reasoning":
                self._send_sse_locked(
                    "response.reasoning_summary_text.delta",
                    item_id=self._active_id,
                    output_index=self._active_idx,
                    summary_index=0,
                    delta=item,
                )
            else:
                self._send_sse_locked(
                    "response.output_text.delta",
                    item_id=self._active_id,
                    output_index=self._active_idx,
                    content_index=0,
                    delta=item,
                    logprobs=[],
                )

    def on_event(self, kind: str, item: Any) -> None:
        if not self._gate.allow(kind):
            return
        if self.stream:
            with self._write_lock:
                self._on_event_locked(kind, item)
        else:
            self._on_event_locked(kind, item)
        if kind == "tool_call":
            self._gate.after_tool_call()

    def finish(self, u: Usage) -> None:
        status = "completed" if (self._gate.fired and self._call_idx > 0) else ("incomplete" if u.finish == "length" else "completed")
        item_status = "incomplete" if status == "incomplete" else "completed"
        if self.stream:
            with self._write_lock:
                self._start_locked()
                self._close_active_locked(item_status)
                response = self._snapshot(status, usage=u, timings=self._timings_fn(u))
                if self._ctx.store:
                    if not self._state.response_store.put(response, [*self._ctx.input_items, *self._output]):
                        response["store"] = False
                self._send_sse_locked(f"response.{status}", response=response)
                self._handler.close_connection = True
        else:
            self._close_active_locked(item_status)
            response = self._snapshot(status, usage=u, timings=self._timings_fn(u))
            if self._ctx.store:
                if not self._state.response_store.put(response, [*self._ctx.input_items, *self._output]):
                    response["store"] = False
            self._handler._json(200, response)

    def stream_error(self, code: int, message: str) -> None:
        with self._write_lock:
            self._close_active_locked("incomplete")
            response = self._snapshot("failed", error={"code": str(code), "message": message})
            self._send_sse_locked("response.failed", response=response)
            self._handler.close_connection = True


def handle_get(handler, state, response_id: str, *, close: bool = False) -> None:
    """Serve ``GET /v1/responses/{response_id}``."""
    stored = state.response_store.get(response_id)
    if stored is None:
        handler._error(404, "response not found", "not_found_error", close=close, err_code="response_not_found")
        return
    handler._json(200, stored, close=close)


def handle_delete(handler, state, response_id: str, *, close: bool = False) -> None:
    """Serve ``DELETE /v1/responses/{response_id}``."""
    if not state.response_store.delete(response_id):
        handler._error(404, "response not found", "not_found_error", close=close, err_code="response_not_found")
        return
    handler._json(200, {"id": response_id, "object": "response", "deleted": True}, close=close)
