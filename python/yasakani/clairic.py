# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Clairic-compatible typed value extraction (`POST /v1/clairic`, `POST /v1/extract`).

Implements Cloudflare Clairic's wire contract (scalar types, exact Unicode
code-point spans with repeated-mention disambiguation, Chinese & formatted
number normalization, list extraction, estimate/forecast CDF quantiles,
0-token p_null gating + null_threshold + guess preservation, verification
confidence scoring, and multimodal images) over YASAKANI's native System One
engine and grammar-constrained JSON decoder.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import systemone
from .core.types import ChatParams
from .systemone import (
    SystemOneAPIError,
    SystemOneValidationError,
    _normalize_image_item,
    field_error,
)

_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_SCALAR_TYPES = frozenset({"text", "number", "date", "time", "datetime", "duration"})
_ALL_TYPES = _SCALAR_TYPES | {"list", "estimate", "forecast"}
_LIST_ITEM_TYPES = frozenset({"text", "number", "date"})
_QUANT_BUCKETS = 12
_VERBATIM_GRAMMAR_MAX_CHARS = 4096
_MISSING = object()

_SYSTEM_PROMPT = (
    "You are a precise structured value extractor. Extract ONLY values "
    "explicitly present in or directly computable from the provided evidence. "
    "For text fields (including list of text), copy exact verbatim "
    "substrings character-for-character from evidence without paraphrasing or "
    "translating. For number fields, normalize written or formatted numbers "
    "(e.g. '兩千三百元' -> 2300, '$1,250.50' -> 1250.5) to JSON numbers. "
    "For date fields, normalize to ISO YYYY-MM-DD using reference_date if "
    "provided; time to HH:MM or HH:MM:SS; datetime to ISO-8601. Return null "
    "for any field not supported by the evidence."
)

_IMAGE_SYSTEM_PROMPT = (
    "You are a precise structured value extractor for images and text. "
    "Examine BOTH the attached image(s) AND any text in state. Visual values "
    "such as colors, labels, text, numbers, dates, or objects visible in the "
    "image(s) DO NOT need to appear in state. "
    "For each field output an object with: "
    "(1) present (boolean): true if determinable from image(s) or state, false otherwise; "
    "(2) value: the normalized extracted value matching the field type, or null if present is false; "
    "(3) present_probability (number in 0.0..1.0): probability the field IS actually present "
    "(e.g. ~0.95 when clearly visible in the image/text, ~0.05 when clearly absent); "
    "(4) guess: best-effort candidate value matching the field type (never diagnostic words "
    "or confidence labels), or null if no reasonable guess exists. "
    "When a text field comes from state text, copy an exact verbatim substring."
)

_ZH_DIGITS: Dict[str, int] = {
    "零": 0, "〇": 0,
    "一": 1, "壹": 1,
    "二": 2, "貳": 2, "兩": 2, "两": 2,
    "三": 3, "參": 3, "叁": 3,
    "四": 4, "肆": 4,
    "五": 5, "伍": 5,
    "六": 6, "陸": 6, "陆": 6,
    "七": 7, "柒": 7,
    "八": 8, "捌": 8,
    "九": 9, "玖": 9,
}
_ZH_SMALL_UNITS: Dict[str, int] = {
    "十": 10, "拾": 10,
    "百": 100, "佰": 100,
    "千": 1000, "仟": 1000,
}
_ZH_BIG_UNITS: Dict[str, int] = {
    "萬": 10_000, "万": 10_000,
    "億": 100_000_000, "亿": 100_000_000,
}


def _is_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _field_desc(spec: Mapping[str, Any]) -> Optional[str]:
    val = spec.get("instructions")
    if isinstance(val, str) and val.strip():
        return val
    alt = spec.get("description")
    if isinstance(alt, str) and alt.strip():
        return alt
    return None


def _validate_request(
    body: Mapping[str, Any],
    *,
    model_id: str,
    vision_enabled: bool,
) -> Tuple[str, List[Tuple[str, Dict[str, Any]]], List[str], Optional[str], Dict[str, Any]]:
    details: List[Dict[str, Any]] = []

    model = body.get("model")
    if model is not None and not isinstance(model, str):
        details.append(field_error(["model"], "model must be a string"))
    elif isinstance(model, str) and model and model != "clairic" and model != model_id:
        raise SystemOneAPIError(404, f"model {model} not found", "not_found_error", "model_not_found")

    images_out: List[str] = []
    raw_images = body.get("images")
    if raw_images is not None:
        if not isinstance(raw_images, list):
            details.append(field_error(["images"], "images must be a list of data URL strings"))
        elif len(raw_images) > 4:
            details.append(field_error(["images"], "at most 4 images are allowed"))
        else:
            for idx, item in enumerate(raw_images):
                norm = _normalize_image_item(item)
                if norm is None:
                    details.append(
                        field_error(["images", idx], "images must be a list of non-empty data URL strings")
                    )
                else:
                    images_out.append(norm)

    state = body.get("state", "" if images_out else _MISSING)
    if state is _MISSING:
        details.append(field_error(["state"], "field required", "missing"))
    elif not isinstance(state, str):
        details.append(field_error(["state"], "state must be a string"))
    elif not state and not images_out:
        details.append(field_error(["state"], "state must be non-empty when images are absent"))

    reference_date = body.get("reference_date")
    if reference_date is not None and not isinstance(reference_date, str):
        details.append(field_error(["reference_date"], "reference_date must be a string"))

    options = body.get("options")
    if options is not None and not isinstance(options, dict):
        details.append(field_error(["options"], "options must be an object"))

    fields = body.get("fields", _MISSING)
    parsed_fields: List[Tuple[str, Dict[str, Any]]] = []
    if fields is _MISSING:
        details.append(field_error(["fields"], "field required", "missing"))
    elif not isinstance(fields, dict) or not fields:
        details.append(field_error(["fields"], "fields must be a nonempty object"))
    else:
        for name, spec in fields.items():
            loc = ["fields", str(name)]
            if not isinstance(name, str) or not _FIELD_NAME_RE.fullmatch(name):
                details.append(
                    field_error(loc, "field name must match ^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
                )
                continue
            if not isinstance(spec, dict):
                details.append(field_error(loc, "field spec must be an object"))
                continue
            for key in ("instructions", "description"):
                if key in spec and spec[key] is not None and not isinstance(spec[key], str):
                    details.append(field_error([*loc, key], f"{key} must be a string"))
            ftype = spec.get("type")
            if not isinstance(ftype, str) or ftype not in _ALL_TYPES:
                details.append(
                    field_error([*loc, "type"], f"type must be one of {sorted(_ALL_TYPES)}")
                )
                continue
            threshold = spec.get("null_threshold", 0.5)
            if not _is_finite(threshold) or not 0.0 <= float(threshold) <= 1.0:
                details.append(
                    field_error([*loc, "null_threshold"], "null_threshold must be a number in [0, 1]")
                )
            if ftype == "list":
                items = spec.get("items", "text")
                if not isinstance(items, str) or items not in _LIST_ITEM_TYPES:
                    details.append(
                        field_error([*loc, "items"], "list items must be text, number, or date")
                    )
            if ftype in ("estimate", "forecast"):
                lo = spec.get("min")
                hi = spec.get("max")
                if not _is_finite(lo) or not _is_finite(hi) or float(lo) >= float(hi):
                    details.append(field_error(loc, f"{ftype} requires finite min < max bounds"))
                scale = spec.get("scale", "linear")
                if scale not in ("linear", "log"):
                    details.append(field_error([*loc, "scale"], "scale must be linear or log"))
                elif scale == "log" and _is_finite(lo) and float(lo) <= 0.0:
                    details.append(field_error([*loc, "min"], "log scale requires min > 0"))
                if ftype == "forecast":
                    horizon = spec.get("horizon", 1)
                    if isinstance(horizon, bool) or not isinstance(horizon, int) or not 1 <= horizon <= 64:
                        details.append(
                            field_error(
                                [*loc, "horizon"], "forecast horizon must be an integer in [1, 64]"
                            )
                        )
            parsed_fields.append((name, spec))

    if details:
        raise SystemOneValidationError(details)
    if images_out and not vision_enabled:
        raise SystemOneAPIError(400, "images are not supported by this model")
    return str(state), parsed_fields, images_out, reference_date, dict(options or {})


def _scalar_json_schema(spec: Mapping[str, Any], *, verbatim_state: Optional[str] = None) -> Dict[str, Any]:
    ftype = spec["type"]
    if ftype == "number":
        if spec.get("integer") is True or spec.get("decimals") == 0:
            return {"type": ["integer", "null"]}
        return {"type": ["number", "null"]}
    if ftype == "text" and verbatim_state:
        return {"anyOf": [{"type": "string", "x-verbatim-in": verbatim_state}, {"type": "null"}]}
    return {"type": ["string", "null"]}


def _field_json_schema(spec: Mapping[str, Any], *, verbatim_state: Optional[str] = None) -> Dict[str, Any]:
    ftype = spec["type"]
    if ftype == "list":
        item_type = spec.get("items", "text")
        if item_type == "number":
            item_schema: Dict[str, Any] = {"type": "number"}
        elif item_type == "text" and verbatim_state:
            item_schema = {"type": "string", "x-verbatim-in": verbatim_state}
        else:
            item_schema = {"type": "string"}
        return {"type": "array", "items": item_schema}
    return _scalar_json_schema(spec, verbatim_state=verbatim_state)


def _find_all_occurrences(haystack: str, needle: str) -> List[Tuple[int, int]]:
    if not haystack or not needle:
        return []
    spans: List[Tuple[int, int]] = []
    start = 0
    step = len(needle)
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            break
        spans.append((idx, idx + step))
        start = idx + step
    if spans:
        return spans
    parts = [re.escape(part) for part in needle.split()]
    if parts:
        pat = r"\s+".join(parts)
        for flags in (0, re.IGNORECASE):
            found = [m.span() for m in re.finditer(pat, haystack, flags)]
            if found:
                return found
    return []


def _snippet(state: str, lo: int, hi: int, window: int = 48) -> str:
    left = max(0, lo - window)
    right = min(len(state), hi + window)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(state) else ""
    return f"{prefix}{state[left:lo]}>>>{state[lo:hi]}<<<{state[hi:right]}{suffix}"


def _disambiguate_span(
    runner: Any,
    model_id: str,
    state: str,
    name: str,
    instructions: Optional[str],
    spans: Sequence[Tuple[int, int]],
) -> Tuple[Optional[Tuple[int, int]], int, int]:
    if not spans:
        return None, 0, 0
    if len(spans) == 1:
        return spans[0], 0, 0
    chosen = list(spans[:16])
    criteria = {str(idx): _snippet(state, lo, hi) for idx, (lo, hi) in enumerate(chosen)}
    desc = instructions or f"value for {name}"
    sys1_body = {
        "model": model_id,
        "state": state,
        "debias": "reverse",
        "questions": {
            "pick": {
                "type": "choice",
                "instructions": (
                    f"Which highlighted occurrence best matches field '{name}' ({desc})?"
                ),
                "criteria": criteria,
            }
        },
    }
    res = systemone.run_systemone(runner, sys1_body, model_id=model_id)
    idx = int(res["answers"]["pick"]["choice"])
    return chosen[idx], int(res["usage"]["input_tokens"]), 1


def _parse_chinese_number(raw: str) -> Optional[float]:
    """Parse Chinese and mixed Arabic-Chinese numbers such as `兩千三百` -> `2300`,
    `兩千三` -> `2300`, `一萬五千` -> `15000`, `2.5萬` -> `25000`, `三點一四` -> `3.14`."""
    s = raw.strip()
    if not s:
        return None
    # Strip common currency / trailing unit markers
    s = re.sub(r"^(?:NT\$|US\$|HK\$|RMB|CNY|USD|TWD|[$€£¥￥])+", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"(?:新[臺台]幣|[美歐日港人民]幣|元整?|塊錢?|圓|台幣|臺幣|%|％)$", "", s).strip()
    if not s:
        return None

    sign = 1.0
    if s[0] in ("-", "負", "负"):
        sign = -1.0
        s = s[1:].strip()
    elif s[0] in ("+", "正"):
        s = s[1:].strip()
    if not s:
        return None

    # Mixed Arabic + single trailing Chinese multiplier (e.g. "2.5萬", "1.2億", "3千")
    m_mix = re.fullmatch(r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*([十拾百佰千仟萬万億亿])", s)
    if m_mix:
        base = float(m_mix.group(1).replace(",", ""))
        u = m_mix.group(2)
        mult = _ZH_SMALL_UNITS.get(u) or _ZH_BIG_UNITS.get(u) or 1
        return sign * base * mult

    # Split decimal part (`點` / `点` / `.`)
    int_part = s
    frac_part = ""
    for sep in ("點", "点", "."):
        if sep in s:
            int_part, frac_part = s.split(sep, 1)
            break

    # Check if every char is valid Chinese/Arabic numeral syntax
    valid_chars = set(_ZH_DIGITS) | set(_ZH_SMALL_UNITS) | set(_ZH_BIG_UNITS) | set("0123456789")
    if not int_part and not frac_part:
        return None
    if any(ch not in valid_chars for ch in int_part) or any(
        ch not in _ZH_DIGITS and ch not in "0123456789" for ch in frac_part
    ):
        return None

    total = 0.0
    section = 0.0
    num = 0.0
    has_num = False
    last_unit = 0
    saw_zero = False

    for ch in int_part:
        if ch in "0123456789":
            num = num * 10.0 + float(ord(ch) - ord("0"))
            has_num = True
            saw_zero = (ch == "0")
        elif ch in _ZH_DIGITS:
            d = _ZH_DIGITS[ch]
            if d == 0:
                saw_zero = True
                if has_num:
                    section += num
                    num = 0.0
                    has_num = False
            else:
                num = float(d)
                has_num = True
        elif ch in _ZH_SMALL_UNITS:
            u = _ZH_SMALL_UNITS[ch]
            if not has_num:
                num = 1.0
            section += num * u
            num = 0.0
            has_num = False
            last_unit = u
            saw_zero = False
        elif ch in _ZH_BIG_UNITS:
            u = _ZH_BIG_UNITS[ch]
            if has_num:
                section += num
                num = 0.0
                has_num = False
            if section == 0.0:
                section = 1.0
            total += section * u
            section = 0.0
            last_unit = u
            saw_zero = False

    if has_num:
        # Handle colloquial Chinese shorthand: "兩千三" -> 2300, "三百五" -> 350, "一萬二" -> 12000
        if not saw_zero and last_unit >= 100 and 1.0 <= num <= 9.0:
            section += num * (last_unit // 10)
        else:
            section += num
    total += section

    if frac_part:
        frac_digits = []
        for ch in frac_part:
            if ch in "0123456789":
                frac_digits.append(ch)
            else:
                frac_digits.append(str(_ZH_DIGITS[ch]))
        total += float("0." + "".join(frac_digits))

    return sign * total


def _normalize_number(value: Any, spec: Mapping[str, Any]) -> Optional[int | float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        cleaned = re.sub(r"^(?:NT\$|US\$|HK\$|[$€£¥￥])+", "", value.strip(), flags=re.IGNORECASE)
        cleaned = re.sub(r"[,$€£¥￥\s]", "", cleaned)
        cleaned = re.sub(r"[%％元塊圓]$", "", cleaned)
        try:
            num = float(cleaned)
        except ValueError:
            parsed_zh = _parse_chinese_number(value)
            if parsed_zh is None:
                return None
            num = parsed_zh
    else:
        return None
    if not math.isfinite(num):
        return None
    if spec.get("integer") is True or spec.get("decimals") == 0:
        return int(round(num))
    if isinstance(spec.get("decimals"), int) and spec["decimals"] > 0:
        return round(num, spec["decimals"])
    if num.is_integer():
        return int(num)
    return num


def _bucket_edges(lo: float, hi: float, scale: str, count: int = _QUANT_BUCKETS) -> List[float]:
    lo_f, hi_f = float(lo), float(hi)
    if scale == "log":
        a, b = math.log(lo_f), math.log(hi_f)
        return [math.exp(a + (b - a) * i / count) for i in range(count + 1)]
    return [lo_f + (hi_f - lo_f) * i / count for i in range(count + 1)]


def _cdf_quantile(edges: Sequence[float], probs: Sequence[float], scale: str, target_q: float) -> float:
    p_below = probs[0]
    p_above = probs[-1]
    if target_q <= p_below:
        return float(edges[0])
    if target_q >= 1.0 - p_above:
        return float(edges[-1])
    cdf = p_below
    for i in range(len(edges) - 1):
        p = probs[i + 1]
        if cdf + p >= target_q and p > 0.0:
            frac = (target_q - cdf) / p
            a, b = edges[i], edges[i + 1]
            if scale == "log":
                return math.exp(math.log(a) + frac * (math.log(b) - math.log(a)))
            return a + frac * (b - a)
        cdf += p
    return float(edges[-1])


def _fmt_bound(val: float) -> str:
    if abs(val) >= 100 or float(val).is_integer():
        return f"{val:.4g}" if not float(val).is_integer() else str(int(val))
    return f"{val:.4g}"


def _run_chat_json(
    runner: Any,
    messages: List[Dict[str, Any]],
    schema: Dict[str, Any],
    max_tokens: int,
    *,
    fallback_schema: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], int, int]:
    """Run grammar-constrained strict JSON extraction via `runner.run`."""

    def _exec(active_schema: Dict[str, Any]) -> Tuple[str, int, int]:
        rf = {
            "type": "json_schema",
            "json_schema": {
                "name": "clairic_extract",
                "strict": True,
                "schema": active_schema,
            },
        }
        params = ChatParams(
            messages=messages,
            max_tokens=int(max_tokens),
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            seed=42,
            stop=[],
            ignore_eos=False,
            loop_guard=False,
            thinking_budget=0,
            template_kwargs={"reasoning_effort": "off"},
            tools=None,
            tool_choice=None,
            response_format=rf,
        )
        chunks: List[str] = []

        def emit(kind: str, item: Any) -> None:
            if kind == "content" and isinstance(item, str):
                chunks.append(item)

        prepared = runner.prepare_checked(params)
        usage = runner.run(params, emit, prepared)
        return "".join(chunks), int(usage.prompt_tokens), int(usage.completion_tokens)

    text, in_tok, out_tok = _exec(schema)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, in_tok, out_tok
    except json.JSONDecodeError:
        pass
    if fallback_schema is not None:
        text2, in_tok2, out_tok2 = _exec(fallback_schema)
        parsed2 = json.loads(text2)
        if isinstance(parsed2, dict):
            return parsed2, in_tok + in_tok2, out_tok + out_tok2
    raise SystemOneAPIError(500, "clairic JSON extraction failed to parse valid object", "server_error")


def _extract_images_mode(
    runner: Any,
    model_id: str,
    state: str,
    parsed_fields: Sequence[Tuple[str, Dict[str, Any]]],
    images: Sequence[str],
    reference_date: Optional[str],
) -> Tuple[Dict[str, Any], int, int, int]:
    """Multimodal Clairic path over Vision-enabled runner + strict JSON schema."""
    props: Dict[str, Any] = {}
    req: List[str] = []
    field_hints: List[Dict[str, Any]] = []
    for name, spec in parsed_fields:
        ftype = spec["type"]
        req.append(name)
        desc = _field_desc(spec)
        field_hints.append(
            {
                "field": name,
                "type": ftype,
                **({"items": spec.get("items", "text")} if ftype == "list" else {}),
                **({"instructions": desc} if desc else {}),
            }
        )
        if ftype in ("estimate", "forecast"):
            props[name] = {
                "type": "object",
                "properties": {
                    "median": {"type": "number"},
                    "p10": {"type": "number"},
                    "p90": {"type": "number"},
                    "p_below": {"type": "number"},
                    "p_above": {"type": "number"},
                    "confidence": {"type": "number"},
                },
                "required": ["median", "p10", "p90", "p_below", "p_above", "confidence"],
                "additionalProperties": False,
            }
        else:
            props[name] = {
                "type": "object",
                "properties": {
                    "present": {"type": "boolean"},
                    "value": _field_json_schema(spec),
                    "present_probability": {"type": "number"},
                    "guess": _field_json_schema(spec),
                },
                "required": ["present", "value", "present_probability", "guess"],
                "additionalProperties": False,
            }

    schema = {
        "type": "object",
        "properties": props,
        "required": req,
        "additionalProperties": False,
    }
    user_parts: List[Dict[str, Any]] = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    user_payload = {
        **({"state": state} if state else {}),
        **({"reference_date": reference_date} if reference_date else {}),
        "fields": field_hints,
    }
    user_parts.append({"type": "text", "text": json.dumps(user_payload, ensure_ascii=False)})
    messages = [
        {"role": "system", "content": _IMAGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]
    extracted, in_tok, out_tok = _run_chat_json(
        runner,
        messages,
        schema,
        min(4096, max(256, 160 * len(parsed_fields))),
    )
    answers: Dict[str, Any] = {}
    for name, spec in parsed_fields:
        ftype = spec["type"]
        raw = extracted[name]
        if ftype in ("estimate", "forecast"):
            med = float(raw["median"])
            p10 = min(med, float(raw["p10"]))
            p90 = max(med, float(raw["p90"]))
            conf = min(1.0, max(0.0, float(raw["confidence"])))
            p_below = min(1.0, max(0.0, float(raw["p_below"])))
            p_above = min(1.0, max(0.0, float(raw["p_above"])))
            if ftype == "forecast" and spec.get("horizon", 1) > 1:
                h = int(spec["horizon"])
                answers[name] = {
                    "type": "forecast",
                    "value": [med] * h,
                    "median": [med] * h,
                    "p10": [p10] * h,
                    "p90": [p90] * h,
                    "confidence": conf,
                }
            elif ftype == "forecast":
                answers[name] = {
                    "type": "forecast",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "confidence": conf,
                }
            else:
                answers[name] = {
                    "type": "estimate",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "p_below": p_below,
                    "p_above": p_above,
                    "confidence": conf,
                }
            continue

        p_present = min(1.0, max(0.0, float(raw["present_probability"])))
        p_null = max(0.0, min(1.0, 1.0 - p_present))
        threshold = float(spec.get("null_threshold", 0.5))
        val = raw.get("value")
        guess = raw.get("guess")
        if ftype == "number":
            val = _normalize_number(val, spec)
            guess = _normalize_number(guess, spec)
        if ftype == "list":
            items_out = val if isinstance(val, list) else []
            if spec.get("items", "text") == "number":
                items_out = [
                    n for n in (_normalize_number(x, spec) for x in items_out) if n is not None
                ]
            present = bool(raw.get("present")) and len(items_out) > 0
            if not present and p_null < 0.5:
                p_null = max(p_null, 0.85)
            absent = (not present) or p_null >= threshold
            final_items = [] if absent else items_out
            conf = p_null if absent else max(0.0, min(1.0, 1.0 - p_null))
            ans: Dict[str, Any] = {"type": "list", "value": final_items, "confidence": conf}
            if spec.get("items", "text") == "text" and state:
                spans_out: List[Optional[List[int]]] = []
                for elem in final_items:
                    found = _find_all_occurrences(state, str(elem))
                    spans_out.append(list(found[0]) if found else None)
                ans["spans"] = spans_out
            answers[name] = ans
            continue

        present = bool(raw.get("present")) and val is not None
        if not present and p_null < 0.5:
            p_null = max(p_null, 0.85)
        absent = (not present) or val is None or p_null >= threshold
        conf = p_null if absent else max(0.0, min(1.0, 1.0 - p_null))
        if guess is None and not absent:
            guess = val
        elif isinstance(guess, str) and "confidence" in guess.lower() and not (state and guess in state):
            guess = None if absent else val
        ans = {
            "type": ftype,
            "value": None if absent else val,
            "guess": guess,
            "confidence": conf,
            "p_null": p_null,
        }
        if ftype == "text" and not absent and isinstance(val, str) and state:
            found = _find_all_occurrences(state, val)
            if found:
                lo, hi = found[0]
                ans["value"] = state[lo:hi]
                ans["guess"] = ans["value"]
                ans["span"] = [lo, hi]
        if ftype in ("number", "duration") and spec.get("unit") and not absent:
            ans["unit"] = spec["unit"]
        answers[name] = ans
    return answers, in_tok, out_tok, 1


def run_clairic(
    runner: Any,
    body: Mapping[str, Any],
    *,
    model_id: str,
) -> Dict[str, Any]:
    """Execute one `/v1/clairic` or `/v1/extract` request synchronously (caller holds `gen_lock`)."""
    vision_enabled = getattr(runner, "vision", None) is not None
    state, parsed_fields, images, reference_date, options = _validate_request(
        body,
        model_id=model_id,
        vision_enabled=vision_enabled,
    )

    if images:
        answers, in_tok, out_tok, passes = _extract_images_mode(
            runner, model_id, state, parsed_fields, images, reference_date
        )
        payload: Dict[str, Any] = {
            "model": model_id,
            "answers": answers,
            "usage": {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "passes": passes,
            },
        }
        if options.get("return_state_text"):
            payload["state_text"] = state
        return payload

    value_fields = [
        (name, spec)
        for name, spec in parsed_fields
        if spec["type"] not in ("estimate", "forecast")
    ]
    quant_fields = [
        (name, spec)
        for name, spec in parsed_fields
        if spec["type"] in ("estimate", "forecast")
    ]

    input_tokens = 0
    output_tokens = 0
    passes = 0
    answers = {}

    # 1. Zero-token p_null gate (batched off the shared state prefix snapshot).
    p_null_map: Dict[str, float] = {}
    if value_fields:
        pnull_questions: Dict[str, Any] = {}
        for name, spec in value_fields:
            desc = _field_desc(spec) or name.replace("_", " ")
            ref_hint = (
                f" (reference date: {reference_date})"
                if reference_date and spec["type"] in ("date", "datetime", "duration")
                else ""
            )
            pnull_questions[f"pnull_{name}"] = {
                "type": "noul",
                "instructions": (
                    f"Does the evidence explicitly specify or provide enough facts "
                    f"to determine field '{name}' ({desc})?{ref_hint}"
                ),
                "criteria": {
                    "true": f"Present — evidence explicitly states or determines '{name}'.",
                    "false": f"Absent — evidence does not provide '{name}'.",
                },
            }
        sys1_pnull = systemone.run_systemone(
            runner,
            {
                "model": model_id,
                "state": state,
                "debias": "reverse",
                "questions": pnull_questions,
            },
            model_id=model_id,
        )
        input_tokens += int(sys1_pnull["usage"]["input_tokens"])
        passes += 1
        for name, _ in value_fields:
            p_present = float(sys1_pnull["answers"][f"pnull_{name}"]["noul"])
            p_null_map[name] = max(0.0, min(1.0, 1.0 - p_present))

    # 2. Zero-token CDF quantile scoring for estimate & forecast fields
    #    (run right after p_null so it gets an instant 100% prefix cache hit on `state`!).
    if quant_fields:
        q_questions: Dict[str, Any] = {}
        q_meta: Dict[str, Tuple[str, Dict[str, Any], List[float], str, int]] = {}
        for name, spec in quant_fields:
            ftype = spec["type"]
            lo = float(spec["min"])
            hi = float(spec["max"])
            scale = spec.get("scale", "linear")
            edges = _bucket_edges(lo, hi, scale, _QUANT_BUCKETS)
            criteria = {
                "below": f"Strictly below {_fmt_bound(lo)}",
                **{
                    f"b{i}": f"Between {_fmt_bound(edges[i])} and {_fmt_bound(edges[i + 1])}"
                    for i in range(_QUANT_BUCKETS)
                },
                "above": f"Strictly above {_fmt_bound(hi)}",
            }
            desc = _field_desc(spec) or name.replace("_", " ")
            horizon = int(spec.get("horizon", 1)) if ftype == "forecast" else 1
            for h in range(horizon):
                qid = f"q_{name}_{h}"
                step_hint = (
                    f" (step {h + 1} of {horizon})"
                    if ftype == "forecast" and horizon > 1
                    else ""
                )
                q_questions[qid] = {
                    "type": "choice",
                    "instructions": f"Estimate the numeric range for '{name}'{step_hint}: {desc}",
                    "criteria": criteria,
                }
                q_meta[qid] = (name, spec, edges, scale, horizon)

        sys1_quant = systemone.run_systemone(
            runner,
            {
                "model": model_id,
                "state": state,
                "questions": q_questions,
            },
            model_id=model_id,
        )
        input_tokens += int(sys1_quant["usage"]["input_tokens"])
        passes += 1

        grouped: Dict[str, List[Tuple[Any, ...]]] = {}
        include_q = bool(options.get("include_quantiles"))
        for qid, (name, spec, edges, scale, horizon) in q_meta.items():
            prob_map = sys1_quant["answers"][qid]["probabilities"]
            probs = (
                [prob_map["below"]]
                + [prob_map[f"b{i}"] for i in range(_QUANT_BUCKETS)]
                + [prob_map["above"]]
            )
            med = _cdf_quantile(edges, probs, scale, 0.50)
            p10 = _cdf_quantile(edges, probs, scale, 0.10)
            p90 = _cdf_quantile(edges, probs, scale, 0.90)
            p_below = float(probs[0])
            p_above = float(probs[-1])
            conf = float(sys1_quant["answers"][qid]["confidence"])
            qs99 = (
                [_cdf_quantile(edges, probs, scale, q / 100.0) for q in range(1, 100)]
                if include_q
                else None
            )
            grouped.setdefault(name, []).append(
                (med, p10, p90, p_below, p_above, conf, spec, horizon, qs99)
            )

        for name, items in grouped.items():
            spec = items[0][6]
            horizon = items[0][7]
            if spec["type"] == "forecast" and horizon > 1:
                meds = [it[0] for it in items]
                answers[name] = {
                    "type": "forecast",
                    "value": meds,
                    "median": meds,
                    "p10": [it[1] for it in items],
                    "p90": [it[2] for it in items],
                    "confidence": sum(it[5] for it in items) / len(items),
                }
            elif spec["type"] == "forecast":
                med, p10, p90, _, _, conf, _, _, _ = items[0]
                answers[name] = {
                    "type": "forecast",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "confidence": conf,
                }
            else:
                med, p10, p90, p_below, p_above, conf, _, _, qs99 = items[0]
                ans_e: Dict[str, Any] = {
                    "type": "estimate",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "p_below": p_below,
                    "p_above": p_above,
                    "confidence": conf,
                }
                if qs99 is not None:
                    ans_e["quantiles"] = qs99
                answers[name] = ans_e

    # 3. Grammar-constrained strict JSON extraction (+ verbatim substring constraint for text fields).
    extracted: Dict[str, Any] = {}
    if value_fields:
        use_verbatim = bool(state) and len(state) <= _VERBATIM_GRAMMAR_MAX_CHARS
        v_state = state if use_verbatim else None
        props_strict: Dict[str, Any] = {}
        props_plain: Dict[str, Any] = {}
        req_keys: List[str] = []
        field_hints = []
        for name, spec in value_fields:
            props_strict[name] = _field_json_schema(spec, verbatim_state=v_state)
            props_plain[name] = _field_json_schema(spec, verbatim_state=None)
            req_keys.append(name)
            desc = _field_desc(spec)
            hint: Dict[str, Any] = {
                "field": name,
                "type": spec["type"],
                **({"items": spec.get("items", "text")} if spec["type"] == "list" else {}),
                **({"instructions": desc} if desc else {}),
                **({"unit": spec["unit"]} if spec.get("unit") else {}),
            }
            field_hints.append(hint)
        schema_strict = {
            "type": "object",
            "properties": props_strict,
            "required": req_keys,
            "additionalProperties": False,
        }
        schema_plain = {
            "type": "object",
            "properties": props_plain,
            "required": req_keys,
            "additionalProperties": False,
        }
        user_payload = {
            "evidence": state,
            **({"reference_date": reference_date} if reference_date else {}),
            "fields": field_hints,
        }
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        extracted, in_t, out_t = _run_chat_json(
            runner,
            messages,
            schema_strict,
            min(2048, max(256, 96 * len(value_fields))),
            fallback_schema=(schema_plain if use_verbatim else None),
        )
        input_tokens += in_t
        output_tokens += out_t
        passes += 1

    # 4. Resolve exact Unicode code-point spans (with 0-token disambiguation if repeated).
    normalized_candidates: Dict[str, Any] = {}
    span_candidates: Dict[str, Any] = {}
    for name, spec in value_fields:
        ftype = spec["type"]
        raw = extracted.get(name)
        if ftype == "number":
            normalized_candidates[name] = _normalize_number(raw, spec)
        elif ftype == "list":
            items_in = raw if isinstance(raw, list) else []
            item_type = spec.get("items", "text")
            if item_type == "number":
                normalized_candidates[name] = [
                    n for n in (_normalize_number(x, spec) for x in items_in) if n is not None
                ]
            elif item_type == "text":
                fixed_vals: List[str] = []
                spans_list: List[Optional[List[int]]] = []
                used_spans: set[Tuple[int, int]] = set()
                for elem in items_in:
                    s_val = "" if elem is None else str(elem)
                    matches = _find_all_occurrences(state, s_val)
                    picked = None
                    for sp in matches:
                        if sp not in used_spans:
                            picked = sp
                            break
                    if picked is not None:
                        used_spans.add(picked)
                        fixed_vals.append(state[picked[0] : picked[1]])
                        spans_list.append([picked[0], picked[1]])
                    else:
                        fixed_vals.append(s_val)
                        spans_list.append(None)
                normalized_candidates[name] = fixed_vals
                span_candidates[name] = spans_list
            else:
                normalized_candidates[name] = [str(x) for x in items_in if x is not None]
        elif ftype == "text" and isinstance(raw, str):
            matches = _find_all_occurrences(state, raw)
            if len(matches) == 1:
                lo, hi = matches[0]
                normalized_candidates[name] = state[lo:hi]
                span_candidates[name] = [lo, hi]
            elif len(matches) > 1:
                picked_span, tok_d, p_d = _disambiguate_span(
                    runner,
                    model_id,
                    state,
                    name,
                    _field_desc(spec),
                    matches,
                )
                input_tokens += tok_d
                passes += p_d
                if picked_span is not None:
                    lo, hi = picked_span
                    normalized_candidates[name] = state[lo:hi]
                    span_candidates[name] = [lo, hi]
                else:
                    normalized_candidates[name] = raw
            else:
                normalized_candidates[name] = raw
        else:
            normalized_candidates[name] = raw

    # 5. Zero-token verification pass for non-null extracted values -> calibrated confidence.
    verify_questions: Dict[str, Any] = {}
    for name, spec in value_fields:
        cand = normalized_candidates[name]
        if cand is None:
            continue
        if spec["type"] == "list" and len(cand) == 0:
            continue
        desc = _field_desc(spec) or name.replace("_", " ")
        ref_hint = f" (reference_date={reference_date})" if reference_date else ""
        verify_questions[f"verify_{name}"] = {
            "type": "noul",
            "instructions": (
                f"Given the evidence{ref_hint}, is {json.dumps(cand, ensure_ascii=False)} "
                f"the exact and faithful extracted value for field '{name}' ({desc})?"
            ),
            "criteria": {
                "true": "Yes, accurate and supported by the evidence.",
                "false": "No, inaccurate or unsupported.",
            },
        }
    verify_scores: Dict[str, float] = {}
    if verify_questions:
        sys1_ver = systemone.run_systemone(
            runner,
            {
                "model": model_id,
                "state": state,
                "questions": verify_questions,
            },
            model_id=model_id,
        )
        input_tokens += int(sys1_ver["usage"]["input_tokens"])
        passes += 1
        for name, _ in value_fields:
            key = f"verify_{name}"
            if key in sys1_ver["answers"]:
                verify_scores[name] = float(sys1_ver["answers"][key]["noul"])

    for name, spec in value_fields:
        ftype = spec["type"]
        p_null = p_null_map[name]
        threshold = float(spec.get("null_threshold", 0.5))
        cand = normalized_candidates[name]
        if ftype == "list":
            if cand and name in verify_scores:
                conf = min(1.0 - p_null, verify_scores[name])
            elif p_null >= threshold:
                conf = p_null
            else:
                conf = max(0.0, 1.0 - p_null)
            ans_l: Dict[str, Any] = {
                "type": "list",
                "value": [] if p_null >= threshold else cand,
                "confidence": conf,
            }
            if spec.get("items", "text") == "text":
                ans_l["spans"] = [] if p_null >= threshold else span_candidates.get(name, [])
            answers[name] = ans_l
            continue

        absent = cand is None or p_null >= threshold
        if cand is None:
            conf = p_null
        else:
            p_ver = verify_scores.get(name, 1.0 - p_null)
            conf = min(1.0 - p_null, p_ver)
        ans_s: Dict[str, Any] = {
            "type": ftype,
            "value": None if absent else cand,
            "guess": cand,
            "confidence": conf,
            "p_null": p_null,
        }
        if ftype == "text" and not absent and name in span_candidates:
            ans_s["span"] = span_candidates[name]
        if ftype in ("number", "duration") and spec.get("unit") and not absent:
            ans_s["unit"] = spec["unit"]
        answers[name] = ans_s

    out: Dict[str, Any] = {
        "model": model_id,
        "answers": answers,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "passes": passes,
        },
    }
    if options.get("return_state_text"):
        out["state_text"] = state
    return out
