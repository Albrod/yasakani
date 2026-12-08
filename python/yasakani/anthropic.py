# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Anthropic Messages API dialect (``POST /v1/messages`` and ``POST /v1/messages/count_tokens``)."""
from __future__ import annotations

import json
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import grammar
from .api_common import SingleToolGate, make_tool_call_id, message_turn_salt, parse_sampling_and_limits
from .chat import (
    REASONING_EFFORT_ALIASES,
    ChatParams,
    RequestError,
    Usage,
    clean_messages,
    clean_tools,
)

ERROR_TYPES: Dict[int, str] = {
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    408: "timeout_error",
    413: "request_too_large",
    429: "rate_limit_error",
    503: "overloaded_error",
    504: "timeout_error",
}

_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


def error_type_for_status(status: int) -> str:
    """Map an HTTP status code to an Anthropic error ``type`` string."""
    return ERROR_TYPES.get(status, "api_error" if status >= 500 else "invalid_request_error")


def error_payload(status: int, message: str) -> dict:
    """Build an Anthropic-shaped JSON error envelope."""
    return {"type": "error", "error": {"type": error_type_for_status(status), "message": message}}


def tool_use_id(seed: Optional[int], index: int, *, turn_salt: Optional[int] = None) -> str:
    """Return a deterministic ``toolu_`` ID when ``seed`` is set, else a random UUID-derived ID."""
    return make_tool_call_id("toolu_", seed, index, turn_salt=turn_salt)


def usage_payload(prompt_tokens: int, output_tokens: int, cached_tokens: int) -> dict:
    """Format token accounting in Anthropic's ``usage`` layout (uncached input + cache_read)."""
    pt = max(0, int(prompt_tokens))
    cached = min(max(0, int(cached_tokens)), pt)
    uncached = pt - cached
    return {
        "input_tokens": uncached,
        "cache_read_input_tokens": cached,
        "output_tokens": max(0, int(output_tokens)),
    }


def stop_reason_and_sequence(
    usage: Usage,
    *,
    has_tool_calls: bool = False,
    single_tool_stopped: bool = False,
) -> Tuple[str, Optional[str]]:
    """Map YASAKANI ``Usage`` to Anthropic ``(stop_reason, stop_sequence)``."""
    if single_tool_stopped and has_tool_calls:
        return "tool_use", None
    if usage.finish == "length":
        return "max_tokens", None
    if usage.finish == "tool_calls" or (has_tool_calls and usage.finish == "stop"):
        return "tool_use", None
    seq = getattr(usage, "stop_sequence", None)
    if seq is not None:
        return "stop_sequence", seq
    return "end_turn", None


def _image_part(block: dict, label: str) -> dict:
    source = block.get("source")
    if not isinstance(source, dict):
        raise RequestError(f"{label}: image block requires a source object")
    stype = source.get("type")
    if stype == "base64":
        media_type = source.get("media_type")
        data = source.get("data")
        if not isinstance(media_type, str) or not media_type.strip() or not isinstance(data, str) or not data:
            raise RequestError(f"{label}: base64 image source requires media_type and data")
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}
    if stype == "url":
        url = source.get("url")
        if not isinstance(url, str) or not url.strip():
            raise RequestError(f"{label}: url image source requires a non-empty url")
        return {"type": "image_url", "image_url": {"url": url}}
    raise RequestError(f"{label}: image source type must be 'base64' or 'url'")


def _content_parts(value: Any, label: str, *, allow_images: bool) -> Any:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise RequestError(f"{label}: content must be a string or a list of blocks")
    parts: List[dict] = []
    has_image = False
    for block in value:
        if not isinstance(block, dict):
            raise RequestError(f"{label}: content blocks must be objects")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RequestError(f"{label}: text block requires a string 'text' field")
            parts.append({"type": "text", "text": text})
        elif kind == "image" and allow_images:
            parts.append(_image_part(block, label))
            has_image = True
        else:
            raise RequestError(f"{label}: unsupported content block type {kind!r}")
    if not has_image:
        return "".join(p["text"] for p in parts)
    return parts


def _system_text(system: Any) -> Optional[str]:
    if system is None:
        return None
    if isinstance(system, str):
        return system or None
    if not isinstance(system, list):
        raise RequestError("system must be a string or a list of text blocks")
    parts: List[str] = []
    for part in system:
        if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
            raise RequestError("system blocks must be text objects with a string 'text' field")
        # Claude Code prepends a billing-header block in system[0]; omit it from the model prompt.
        if not part["text"].startswith("x-anthropic-billing-header"):
            parts.append(part["text"])
    return "".join(parts) or None


def _translate_assistant_message(msg: dict, i: int, tool_names_by_id: Dict[str, str]) -> dict:
    content = msg.get("content")
    if isinstance(content, str):
        return {"role": "assistant", "content": content}
    if not isinstance(content, list):
        raise RequestError(f"messages[{i}]: content must be a string or a list of blocks")
    text_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls: List[dict] = []
    for block in content:
        if not isinstance(block, dict):
            raise RequestError(f"messages[{i}]: content blocks must be objects")
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if not isinstance(text, str):
                raise RequestError(f"messages[{i}]: text block requires a string 'text' field")
            text_parts.append(text)
        elif kind == "thinking":
            thinking = block.get("thinking")
            if not isinstance(thinking, str):
                raise RequestError(f"messages[{i}]: thinking block requires a string 'thinking' field")
            sig = block.get("signature")
            if sig is not None and not isinstance(sig, str):
                raise RequestError(f"messages[{i}]: thinking signature must be a string")
            reasoning_parts.append(thinking)
        elif kind == "redacted_thinking":
            data = block.get("data")
            if not isinstance(data, str) or not data:
                raise RequestError(f"messages[{i}]: redacted_thinking block requires non-empty data")
        elif kind == "tool_use":
            tid = block.get("id")
            name = block.get("name")
            inp = block.get("input")
            if not isinstance(tid, str) or not tid or not isinstance(name, str) or not name or not isinstance(inp, dict):
                raise RequestError(f"messages[{i}]: tool_use block requires id, name, and input object")
            tool_names_by_id[tid] = name
            tool_calls.append({"id": tid, "type": "function", "function": {"name": name, "arguments": inp}})
        else:
            raise RequestError(f"messages[{i}]: unsupported assistant content block type {kind!r}")
    item: dict = {"role": "assistant", "content": "".join(text_parts)}
    if reasoning_parts:
        item["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls:
        item["tool_calls"] = tool_calls
    return item


def _translate_user_message(msg: dict, i: int, tool_names_by_id: Dict[str, str]) -> List[dict]:
    content = msg.get("content")
    if isinstance(content, str):
        return [{"role": "user", "content": content}]
    if not isinstance(content, list):
        raise RequestError(f"messages[{i}]: content must be a string or a list of blocks")
    tool_results: List[dict] = []
    user_blocks: List[dict] = []
    for block in content:
        if not isinstance(block, dict):
            raise RequestError(f"messages[{i}]: content blocks must be objects")
        kind = block.get("type")
        if kind in ("text", "image"):
            user_blocks.append(block)
        elif kind == "tool_result":
            tid = block.get("tool_use_id")
            if not isinstance(tid, str) or not tid:
                raise RequestError(f"messages[{i}]: tool_result requires a non-empty tool_use_id")
            is_error = block.get("is_error", False)
            if not isinstance(is_error, bool):
                raise RequestError(f"messages[{i}]: tool_result.is_error must be a boolean")
            tr_content = _content_parts(block.get("content", ""), f"messages[{i}].tool_result", allow_images=True)
            if is_error:
                prefix = "Tool execution failed:\n"
                if isinstance(tr_content, str):
                    tr_content = prefix + tr_content
                else:
                    tr_content = [{"type": "text", "text": prefix}, *tr_content]
            tmsg: dict = {"role": "tool", "tool_call_id": tid, "content": tr_content}
            if tid in tool_names_by_id:
                tmsg["name"] = tool_names_by_id[tid]
            tool_results.append(tmsg)
        else:
            raise RequestError(f"messages[{i}]: unsupported user content block type {kind!r}")
    if user_blocks or not tool_results:
        u_content = _content_parts(user_blocks, f"messages[{i}]", allow_images=True)
        return [*tool_results, {"role": "user", "content": u_content}]
    return tool_results


def _translate_messages(messages: Any, system_text: Optional[str]) -> List[dict]:
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages must be a non-empty list")
    out: List[dict] = [{"role": "system", "content": system_text}] if system_text else []
    tool_names_by_id: Dict[str, str] = {}
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise RequestError(f"messages[{i}] must be an object")
        role = msg.get("role")
        if role == "assistant":
            out.append(_translate_assistant_message(msg, i, tool_names_by_id))
        elif role == "user":
            out.extend(_translate_user_message(msg, i, tool_names_by_id))
        else:
            raise RequestError(f"messages[{i}]: role must be 'user' or 'assistant'")
    return out


def _translate_tools(tools: Any, tool_choice: Any) -> Tuple[Optional[List[dict]], Optional[str], bool]:
    cleaned: Optional[List[dict]] = None
    if tools is not None:
        if not isinstance(tools, list):
            raise RequestError("tools must be a list")
        raw_tools: List[dict] = []
        for i, tool in enumerate(tools):
            if not isinstance(tool, dict):
                raise RequestError(f"tools[{i}] must be an object")
            if tool.get("type", "custom") != "custom":
                raise RequestError(f"tools[{i}]: only custom tools are supported")
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                raise RequestError(f"tools[{i}]: tool needs a non-empty name")
            schema = tool.get("input_schema")
            if schema is not None and not isinstance(schema, dict):
                raise RequestError(f"tools[{i}]: input_schema must be a JSON schema object")
            desc = tool.get("description")
            if desc is not None and not isinstance(desc, str):
                raise RequestError(f"tools[{i}]: description must be a string")
            fn: dict = {"name": name}
            if desc is not None:
                fn["description"] = desc
            fn["parameters"] = schema if schema is not None else {"type": "object", "properties": {}}
            raw_tools.append({"type": "function", "function": fn})
        cleaned = clean_tools(raw_tools)

    if tool_choice is None:
        return cleaned, None, False
    if not isinstance(tool_choice, dict):
        raise RequestError("tool_choice must be an object")
    disable_parallel = tool_choice.get("disable_parallel_tool_use", False)
    if not isinstance(disable_parallel, bool):
        raise RequestError("tool_choice.disable_parallel_tool_use must be a boolean")
    kind = tool_choice.get("type")
    if kind == "auto":
        return cleaned, None, disable_parallel
    if kind == "none":
        return None, None, False
    if kind == "any":
        if not cleaned:
            raise RequestError("tool_choice 'any' needs tools")
        return cleaned, "required", disable_parallel
    if kind == "tool":
        name = tool_choice.get("name")
        if not isinstance(name, str) or not name:
            raise RequestError("tool_choice of type 'tool' requires a non-empty name")
        filtered = [t for t in (cleaned or []) if t["function"]["name"] == name]
        if not filtered:
            raise RequestError(f"tool_choice names a tool that is not in tools: {json.dumps(name)[:80]}")
        return filtered, "required", disable_parallel
    raise RequestError("tool_choice.type must be auto, any, none, or tool")


def _map_effort(effort: Any, cfg: Any) -> Optional[str]:
    if effort is None:
        return None
    if not isinstance(effort, str) or effort not in _EFFORT_LEVELS:
        raise RequestError("output_config.effort must be one of low, medium, high, xhigh, max")
    if getattr(cfg, "hf_inkling2", False):
        return effort
    aliases = getattr(cfg, "effort_aliases", None) or REASONING_EFFORT_ALIASES
    if effort in aliases:
        return aliases[effort]
    if effort == "max":
        return aliases.get("xhigh", "xhigh")
    raise RequestError(f"output_config.effort {effort!r} is not supported for this model")


def _translate_output_format(output_config: dict, cfg: Any) -> Optional[dict]:
    fmt = output_config.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
        raise RequestError("output_config.format must be a json_schema object with a schema object")
    rf_raw = {"type": "json_schema", "json_schema": {"schema": fmt["schema"], "strict": True}}
    try:
        response_format = grammar.validate_response_format(rf_raw)
    except ValueError as ex:
        raise RequestError(str(ex)) from ex
    if response_format is not None and not getattr(cfg, "supports_response_format", not getattr(cfg, "hf_inkling2", False)):
        raise RequestError("output_config.format is not supported for Inkling-2")
    return response_format


def _translate_thinking_and_output(body: dict, cfg: Any) -> Tuple[int, Dict[str, object], Optional[dict], bool]:
    output_config = body.get("output_config")
    if output_config is None:
        output_config = {}
    elif not isinstance(output_config, dict):
        raise RequestError("output_config must be an object")

    mapped_effort = _map_effort(output_config.get("effort"), cfg)
    response_format = _translate_output_format(output_config, cfg)

    thinking = body.get("thinking")
    omitted_thinking = False
    kw: Dict[str, object] = {}
    thinking_budget = 0

    if thinking is not None:
        if not isinstance(thinking, dict):
            raise RequestError("thinking must be an object")
        ttype = thinking.get("type")
        if ttype not in ("enabled", "disabled", "adaptive"):
            raise RequestError("thinking.type must be enabled, disabled, or adaptive")
        display = thinking.get("display")
        if display is not None:
            if ttype == "disabled":
                raise RequestError("thinking.display requires enabled or adaptive thinking")
            if display not in ("summarized", "omitted"):
                raise RequestError("thinking.display must be summarized or omitted")
            omitted_thinking = display == "omitted"
        if ttype == "disabled":
            kw["enable_thinking"] = False
        elif ttype == "enabled":
            budget = thinking.get("budget_tokens")
            if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
                raise RequestError("thinking.budget_tokens must be a positive integer")
            kw["enable_thinking"] = True
            thinking_budget = budget
            if mapped_effort is not None:
                kw["reasoning_effort"] = mapped_effort
        else:
            kw["enable_thinking"] = True
            thinking_budget = int(getattr(cfg, "default_thinking_budget", 0) or 0)
            if mapped_effort is not None:
                kw["reasoning_effort"] = mapped_effort
    elif mapped_effort is not None:
        kw["reasoning_effort"] = mapped_effort
        thinking_budget = int(getattr(cfg, "default_thinking_budget", 0) or 0)
    else:
        kw["enable_thinking"] = False

    return thinking_budget, kw, response_format, omitted_thinking


def parse_messages_request(
    body: dict,
    cfg: Any,
    *,
    images: bool = False,
    require_max_tokens: bool = True,
) -> Tuple[ChatParams, Dict[str, Any]]:
    """Translate an Anthropic ``/v1/messages`` (or ``count_tokens``) body into ``(ChatParams, options)``."""
    if not isinstance(body, dict):
        raise RequestError("the request body must be a JSON object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise RequestError("model must be a non-empty string")

    limits = parse_sampling_and_limits(
        body,
        cfg,
        max_token_keys=("max_tokens",),
        max_tokens_required=require_max_tokens,
    )

    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise RequestError("stream must be a boolean")

    raw_stops = body.get("stop_sequences")
    stops: List[str] = []
    if raw_stops is not None:
        if not isinstance(raw_stops, list) or not all(isinstance(s, str) and s for s in raw_stops):
            raise RequestError("stop_sequences must be a list of non-empty strings")
        stops = list(raw_stops)

    system_text = _system_text(body.get("system"))
    translated_msgs = _translate_messages(body.get("messages"), system_text)
    messages = clean_messages(
        translated_msgs,
        images=images,
        tool_ids=bool(getattr(cfg, "keep_tool_ids", False)),
        vision_parts=bool(getattr(cfg, "vision_parts", False)),
        vision_problem=getattr(cfg, "vision_problem", ""),
    )

    tools, tool_choice, disable_parallel_tool_use = _translate_tools(body.get("tools"), body.get("tool_choice"))
    thinking_budget, kw, response_format, omitted_thinking = _translate_thinking_and_output(body, cfg)

    params = ChatParams(
        messages=messages,
        max_tokens=limits.max_tokens,
        temperature=limits.temperature,
        top_p=limits.top_p,
        top_k=limits.top_k,
        min_p=limits.min_p,
        seed=limits.seed,
        stop=stops,
        ignore_eos=limits.ignore_eos,
        loop_guard=limits.loop_guard,
        thinking_budget=thinking_budget,
        template_kwargs=kw,
        tools=tools,
        tool_choice=tool_choice,
        response_format=response_format,
        parallel_tool_calls=not disable_parallel_tool_use,
    )
    opts = {
        "stream": stream,
        "omitted_thinking": omitted_thinking,
        "disable_parallel_tool_use": disable_parallel_tool_use,
        "model": model,
    }
    return params, opts


def parse_count_tokens_request(body: dict, cfg: Any, *, images: bool = False) -> ChatParams:
    """Translate an Anthropic ``/v1/messages/count_tokens`` request body into ``ChatParams``."""
    params, _ = parse_messages_request(body, cfg, images=images, require_max_tokens=False)
    return params


def count_input_tokens(runner: Any, params: ChatParams) -> int:
    """Compute exact prompt token count using the active runner/formatter."""
    prepare_fn = getattr(runner, "prepare", None)
    if callable(prepare_fn):
        prepared = prepare_fn(params)
        return int(len(prepared[0]))
    fmt = getattr(runner, "fmt", None)
    if fmt is not None and callable(getattr(fmt, "prompt", None)):
        kw = dict(params.template_kwargs)
        if params.tools:
            kw["tools"] = params.tools
        prompt, _ = fmt.prompt(params.messages, **kw)
        return int(len(prompt))
    prepare_checked_fn = getattr(runner, "prepare_checked", None)
    if callable(prepare_checked_fn):
        prepared = prepare_checked_fn(params)
        return int(len(prepared[0]))
    raise RuntimeError("runner does not support token counting")


def _tool_args_dict(item: dict) -> dict:
    args = item.get("arguments")
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args) if args.strip() else {}
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
        return {"raw": args}
    return {}


class AnthropicResponder:
    """Unified stream / non-stream Responder for Anthropic Messages API (``/v1/messages``)."""

    defer_message_start: bool = True

    def __init__(
        self,
        handler: Any = None,
        *,
        stream: bool = False,
        msg_id: Optional[str] = None,
        model: str = "",
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        seed: Optional[int] = None,
        turn_salt: Optional[int] = None,
        omitted_thinking: bool = False,
        single_tool_gate: Optional[SingleToolGate] = None,
        disable_parallel_tool_use: bool = False,
        on_tool_limit: Optional[Callable[[], None]] = None,
        write_lock: Optional[threading.RLock] = None,
        on_write: Optional[Callable[[], None]] = None,
    ) -> None:
        self._handler = handler
        self.stream = bool(stream)
        self._msg_id = msg_id or ("msg_" + uuid.uuid4().hex[:24])
        self._model = model
        self._prompt_tokens = max(0, int(prompt_tokens))
        self._cached_tokens = min(max(0, int(cached_tokens)), self._prompt_tokens)
        self._seed = seed
        self._turn_salt = turn_salt
        self._omitted_thinking = bool(omitted_thinking)
        self._gate = (
            single_tool_gate
            if single_tool_gate is not None
            else SingleToolGate(enabled=disable_parallel_tool_use, on_limit=on_tool_limit)
        )
        self._write_lock = write_lock if write_lock is not None else threading.RLock()
        self._on_write = on_write
        self._started = False
        self._next_index = 0
        self._open_kind: Optional[str] = None
        self._open_index: Optional[int] = None
        self._tool_idx = 0
        self._blocks: List[dict] = []

    @property
    def started(self) -> bool:
        return self._started

    def _write_sse_locked(self, event: str, payload: dict) -> None:
        data = json.dumps({"type": event, **payload}, ensure_ascii=False)
        raw = f"event: {event}\ndata: {data}\n\n".encode("utf-8")
        self._handler.wfile.write(raw)
        self._handler.wfile.flush()
        if self._on_write is not None:
            self._on_write()

    def _start_locked(self) -> None:
        if not self.stream or self._started:
            return
        self._started = True
        self._handler._start_sse()
        self._write_sse_locked(
            "message_start",
            {
                "message": {
                    "id": self._msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self._model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": usage_payload(self._prompt_tokens, 0, self._cached_tokens),
                }
            },
        )

    def on_prefill(self, prompt_tokens: int, cached_tokens: int) -> None:
        """Record true post-prefill prompt & cached token counts and emit deferred SSE ``message_start``."""
        pt = max(0, int(prompt_tokens))
        with self._write_lock:
            if pt > 0:
                self._prompt_tokens = pt
            self._cached_tokens = min(max(0, int(cached_tokens)), self._prompt_tokens)
            if self.stream and self._handler is not None:
                self._start_locked()

    def start(self) -> None:
        with self._write_lock:
            self._start_locked()

    def _close_open_locked(self) -> None:
        if self._open_kind is not None and self._open_index is not None:
            self._write_sse_locked("content_block_stop", {"index": self._open_index})
            self._open_kind = None
            self._open_index = None

    def _ensure_block_locked(self, kind: str) -> int:
        if self._open_kind == kind and self._open_index is not None:
            return self._open_index
        self._close_open_locked()
        idx = self._next_index
        self._next_index += 1
        block = {"type": "thinking", "thinking": "", "signature": ""} if kind == "thinking" else {"type": "text", "text": ""}
        self._write_sse_locked("content_block_start", {"index": idx, "content_block": block})
        self._open_kind = kind
        self._open_index = idx
        return idx

    def _emit_stream_locked(self, kind: str, item: Any) -> None:
        if kind == "reasoning":
            if not item:
                return
            is_new = self._open_kind != "thinking"
            idx = self._ensure_block_locked("thinking")
            if self._omitted_thinking:
                if is_new:
                    self._write_sse_locked("content_block_delta", {"index": idx, "delta": {"type": "thinking_delta", "thinking": ""}})
            else:
                self._write_sse_locked("content_block_delta", {"index": idx, "delta": {"type": "thinking_delta", "thinking": str(item)}})
        elif kind == "content":
            if not item:
                return
            idx = self._ensure_block_locked("text")
            self._write_sse_locked("content_block_delta", {"index": idx, "delta": {"type": "text_delta", "text": str(item)}})
        elif kind == "tool_call":
            self._close_open_locked()
            idx = self._next_index
            self._next_index += 1
            tid = tool_use_id(self._seed, self._tool_idx, turn_salt=self._turn_salt)
            self._tool_idx += 1
            name = item["name"]
            args = _tool_args_dict(item)
            self._write_sse_locked(
                "content_block_start",
                {"index": idx, "content_block": {"type": "tool_use", "id": tid, "name": name, "input": {}}},
            )
            self._write_sse_locked(
                "content_block_delta",
                {"index": idx, "delta": {"type": "input_json_delta", "partial_json": json.dumps(args, ensure_ascii=False)}},
            )
            self._write_sse_locked("content_block_stop", {"index": idx})

    def _emit_collect(self, kind: str, item: Any) -> None:
        if kind == "reasoning":
            if not item:
                return
            text = "" if self._omitted_thinking else str(item)
            if self._blocks and self._blocks[-1]["type"] == "thinking":
                self._blocks[-1]["thinking"] += text
            else:
                self._blocks.append({"type": "thinking", "thinking": text, "signature": ""})
        elif kind == "content":
            if not item:
                return
            text = str(item)
            if self._blocks and self._blocks[-1]["type"] == "text":
                self._blocks[-1]["text"] += text
            else:
                self._blocks.append({"type": "text", "text": text})
        elif kind == "tool_call":
            tid = tool_use_id(self._seed, self._tool_idx, turn_salt=self._turn_salt)
            self._tool_idx += 1
            self._blocks.append(
                {
                    "type": "tool_use",
                    "id": tid,
                    "name": item["name"],
                    "input": _tool_args_dict(item),
                }
            )

    def on_event(self, kind: str, item: Any) -> None:
        if not self._gate.allow(kind):
            return
        if self.stream:
            with self._write_lock:
                self._start_locked()
                self._emit_stream_locked(kind, item)
        else:
            self._emit_collect(kind, item)
        if kind == "tool_call":
            self._gate.after_tool_call()

    def build_message(self, usage: Usage) -> dict:
        """Assemble the non-streaming Anthropic ``message`` JSON object."""
        stop_reason, stop_seq = stop_reason_and_sequence(
            usage,
            has_tool_calls=self._tool_idx > 0,
            single_tool_stopped=self._gate.fired,
        )
        return {
            "id": self._msg_id,
            "type": "message",
            "role": "assistant",
            "model": self._model,
            "content": list(self._blocks),
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
            "usage": usage_payload(usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens),
        }

    def finish(self, usage: Usage) -> None:
        if self.stream:
            with self._write_lock:
                if not self._started:
                    if usage.prompt_tokens > 0:
                        self._prompt_tokens = max(0, int(usage.prompt_tokens))
                    self._cached_tokens = min(max(0, int(usage.cached_tokens)), self._prompt_tokens)
                self._start_locked()
                self._close_open_locked()
                stop_reason, stop_seq = stop_reason_and_sequence(
                    usage,
                    has_tool_calls=self._tool_idx > 0,
                    single_tool_stopped=self._gate.fired,
                )
                self._write_sse_locked(
                    "message_delta",
                    {
                        "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq},
                        "usage": usage_payload(usage.prompt_tokens, usage.completion_tokens, usage.cached_tokens),
                    },
                )
                self._write_sse_locked("message_stop", {})
                self._handler.wfile.flush()
            self._handler.close_connection = True
        else:
            self._handler._json(200, self.build_message(usage))

    def stream_error(self, code: int, msg: str) -> None:
        with self._write_lock:
            self._write_sse_locked("error", {"error": error_payload(code, msg)["error"]})
            self._handler.wfile.flush()
        self._handler.close_connection = True


AnthropicStreamResponder = AnthropicResponder
