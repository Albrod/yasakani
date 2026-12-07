# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Dependency-free constrained decoding for JSON, JSON Schema, and required tool calls.

Implements an immutable-state incremental character FSM (Python stdlib + numpy only)
covering ``response_format`` (``json_object`` and ``json_schema``) as well as forced /
``tool_choice="required"`` tool calls on Qwen3.8 and Gemma 4.  A per-tokenizer
:class:`TokenMaskCache` indexes decoded vocabulary strings by first character and safe
string interiors so token-mask construction stays fast even for 250K+ token vocabularies.
"""
from __future__ import annotations

import json
import threading
import weakref
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

_WS_CHARS = frozenset(" \t\r\n")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_DIGIT_CHARS = frozenset("0123456789")
_NONZERO_DIGITS = frozenset("123456789")
_ESC_SIMPLE = frozenset('"\\/bfnrt')
_ESC_MAP = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_VALID_SCHEMA_TYPES = frozenset(("object", "array", "string", "number", "integer", "boolean", "null"))
_NUM_FINISHABLE = frozenset(("zero", "int", "frac", "exp_dig"))
_G4_QUOTE = '<|"|>'
_G4_FORBID = "<tool_call|>"
_G4_BARE_KEY_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
_G4_KEY_BAD_CHARS = frozenset('{}[]:,"\'< \t\r\n')


def _is_g4_bare_key(k: str) -> bool:
    return bool(k) and all(ord(c) >= 0x21 and c not in _G4_KEY_BAD_CHARS for c in k)


def _g4_pend_next_chars(pend: str) -> Set[str]:
    out: Set[str] = set()
    if pend:
        if _G4_QUOTE.startswith(pend) and len(pend) < len(_G4_QUOTE):
            out.add(_G4_QUOTE[len(pend)])
        if _G4_FORBID.startswith(pend) and len(pend) < len(_G4_FORBID):
            out.add(_G4_FORBID[len(pend)])
    return out

MAX_STRUCT_WS = 16
MAX_TRAILING_WS = 2
MAX_NEST_DEPTH = 32

# Immutable grammar state: frozenset of active parser threads.
# Each thread is a 2-tuple ``(frame, cont_stack)``.
GrammarState = FrozenSet[tuple]


def _resolve_ref(root: dict, ref: str) -> dict:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError("only local JSON Pointer $ref ('#/...') is supported, got %r" % (ref,))
    cur = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(cur, dict) or key not in cur:
            raise ValueError("unresolved $ref %r" % (ref,))
        cur = cur[key]
    if not isinstance(cur, dict):
        raise ValueError("$ref %r does not resolve to a schema object" % (ref,))
    return cur


class SchemaGrammar:
    """Incremental character-level FSM for JSON, JSON Schema, and tool-call grammars."""

    def __init__(self, schema: Optional[dict] = None, *, root_node: Optional[int] = None,
                 nodes: Optional[Sequence[tuple]] = None, trailing_ws: int = MAX_TRAILING_WS):
        self._nodes_list: List[tuple] = list(nodes) if nodes is not None else []
        self._obj_props: Dict[int, Dict[str, int]] = {}
        self._ref_cache: Dict[str, int] = {}
        self._any_id: Optional[int] = None
        self._g4_any_id: Optional[int] = None
        self._trailing_ws = max(0, int(trailing_ws))
        if root_node is not None:
            self._root_id = int(root_node)
            for nid, nd in enumerate(self._nodes_list):
                if nd[0] in ("obj", "g4_obj"):
                    self._obj_props[nid] = dict(nd[1])
        else:
            if schema is None:
                schema = {"type": "object"}
            if not isinstance(schema, dict):
                raise ValueError("JSON schema must be an object")
            self._root_schema = schema
            body = self._compile_schema(schema)
            if self._trailing_ws > 0:
                ws_end = self._add_node(("ws", self._trailing_ws))
                self._root_id = self._add_node(("seq", (body, ws_end)))
            else:
                self._root_id = body
        self._nodes: Tuple[tuple, ...] = tuple(self._nodes_list)
        self._initial: GrammarState = frozenset(self._enter_node(self._root_id, (), set()))

    def _add_node(self, node: tuple) -> int:
        nid = len(self._nodes_list)
        self._nodes_list.append(node)
        if node[0] in ("obj", "g4_obj"):
            self._obj_props[nid] = dict(node[1])
        return nid

    def _get_any_node(self, *, g4: bool = False) -> int:
        if g4:
            if self._g4_any_id is not None:
                return self._g4_any_id
            nid = self._add_node(("union", ()))
            self._g4_any_id = nid
            str_id = self._add_node(("g4_str",))
            num_id = self._add_node(("num", False))
            t_id = self._add_node(("lit", "true"))
            f_id = self._add_node(("lit", "false"))
            n_id = self._add_node(("lit", "null"))
            arr_id = self._add_node(("arr", nid, 0, None))
            obj_id = self._add_node(("g4_obj", (), frozenset(), nid))
            self._nodes_list[nid] = ("union", (obj_id, arr_id, str_id, num_id, t_id, f_id, n_id))
            return nid
        if self._any_id is not None:
            return self._any_id
        # Reserve slot first so nested array/object refer back to it cleanly.
        nid = self._add_node(("union", ()))
        self._any_id = nid
        str_id = self._add_node(("str",))
        num_id = self._add_node(("num", False))
        t_id = self._add_node(("lit", "true"))
        f_id = self._add_node(("lit", "false"))
        n_id = self._add_node(("lit", "null"))
        arr_id = self._add_node(("arr", nid, 0, None))
        obj_id = self._add_node(("obj", (), frozenset(), nid))
        self._nodes_list[nid] = ("union", (obj_id, arr_id, str_id, num_id, t_id, f_id, n_id))
        return nid

    def _compile_const_value(self, value, *, g4: bool = False) -> int:
        if value is None:
            return self._add_node(("lit", "null"))
        if isinstance(value, bool):
            return self._add_node(("lit", "true" if value else "false"))
        if isinstance(value, (int, float)):
            return self._add_node(("lit", json.dumps(value)))
        if isinstance(value, str):
            if g4:
                return self._add_node(("lit", _G4_QUOTE + value + _G4_QUOTE))
            raw = json.dumps(value, ensure_ascii=False)
            asc = json.dumps(value, ensure_ascii=True)
            if raw == asc:
                return self._add_node(("lit", raw))
            return self._add_node(("union", (self._add_node(("lit", raw)), self._add_node(("lit", asc)))))
        if isinstance(value, list):
            parts: List[int] = [self._add_node(("char", "["))]
            ws = self._add_node(("ws", MAX_STRUCT_WS))
            parts.append(ws)
            for i, item in enumerate(value):
                if i > 0:
                    parts.extend((ws, self._add_node(("char", ",")), ws))
                parts.append(self._compile_const_value(item, g4=g4))
            parts.extend((ws, self._add_node(("char", "]"))))
            return self._add_node(("seq", tuple(parts)))
        if isinstance(value, dict):
            props = tuple((str(k), self._compile_const_value(v, g4=g4)) for k, v in value.items())
            req = frozenset(str(k) for k in value.keys())
            return self._add_node(("g4_obj" if g4 else "obj", props, req, None))
        raise ValueError("unsupported constant value in schema: %r" % (value,))

    def _compile_schema(self, schema: dict, *, g4: bool = False) -> int:
        if not isinstance(schema, dict):
            raise ValueError("schema must be a JSON object")
        if "$ref" in schema:
            ref = schema["$ref"]
            ref_key = ("g4:" + ref) if g4 else ref
            if ref_key in self._ref_cache:
                return self._ref_cache[ref_key]
            slot = self._add_node(("union", ()))
            self._ref_cache[ref_key] = slot
            target = _resolve_ref(self._root_schema, ref)
            compiled = self._compile_schema(target, g4=g4)
            self._nodes_list[slot] = ("union", (compiled,))
            return slot
        if "const" in schema:
            return self._compile_const_value(schema["const"], g4=g4)
        if "enum" in schema:
            vals = schema["enum"]
            if not isinstance(vals, list) or not vals:
                raise ValueError("schema 'enum' must be a non-empty list")
            alts = tuple(self._compile_const_value(v, g4=g4) for v in vals)
            return alts[0] if len(alts) == 1 else self._add_node(("union", alts))
        for comb in ("anyOf", "oneOf"):
            if comb in schema:
                branches = schema[comb]
                if not isinstance(branches, list) or not branches:
                    raise ValueError("schema %r must be a non-empty list" % comb)
                alts = tuple(self._compile_schema(b, g4=g4) for b in branches)
                return alts[0] if len(alts) == 1 else self._add_node(("union", alts))

        stype = schema.get("type")
        if stype is None:
            if "properties" in schema or "required" in schema or "additionalProperties" in schema:
                stype = "object"
            elif "items" in schema or "minItems" in schema or "maxItems" in schema:
                stype = "array"
            else:
                return self._get_any_node(g4=g4)

        if isinstance(stype, list):
            if not stype:
                raise ValueError("schema 'type' union list must be non-empty")
            alts = []
            for t in stype:
                if not isinstance(t, str) or t not in _VALID_SCHEMA_TYPES:
                    raise ValueError("unsupported schema type %r" % (t,))
                sub = dict(schema)
                sub["type"] = t
                alts.append(self._compile_schema(sub, g4=g4))
            return alts[0] if len(alts) == 1 else self._add_node(("union", tuple(alts)))

        if not isinstance(stype, str) or stype not in _VALID_SCHEMA_TYPES:
            raise ValueError("unsupported schema type %r" % (stype,))

        if stype == "null":
            return self._add_node(("lit", "null"))
        if stype == "boolean":
            return self._add_node(("union", (self._add_node(("lit", "true")), self._add_node(("lit", "false")))))
        if stype == "string":
            if not g4 and isinstance(schema.get("x-verbatim-in"), str) and schema["x-verbatim-in"]:
                return self._add_node(("substr", schema["x-verbatim-in"]))
            return self._add_node(("g4_str",) if g4 else ("str",))
        if stype == "integer":
            return self._add_node(("num", True))
        if stype == "number":
            return self._add_node(("num", False))
        if stype == "array":
            raw_min = schema.get("minItems", 0)
            raw_max = schema.get("maxItems", None)
            if isinstance(raw_min, bool) or not isinstance(raw_min, int) or raw_min < 0:
                raise ValueError("schema 'minItems' must be a non-negative integer")
            if raw_max is not None and (isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max < 0):
                raise ValueError("schema 'maxItems' must be a non-negative integer")
            if raw_max is not None and raw_min > raw_max:
                raise ValueError("schema 'minItems' (%d) exceeds 'maxItems' (%d)" % (raw_min, raw_max))
            items = schema.get("items")
            if items is None or items is True:
                item_id = self._get_any_node(g4=g4)
            elif items is False:
                if raw_min > 0:
                    raise ValueError("schema with items=false and minItems>0 is unsatisfiable")
                raw_max = 0
                item_id = self._get_any_node(g4=g4)
            elif isinstance(items, dict):
                item_id = self._compile_schema(items, g4=g4)
            else:
                raise ValueError("schema 'items' must be a schema object or boolean")
            return self._add_node(("arr", item_id, raw_min, raw_max))
        if stype == "object":
            raw_props = schema.get("properties")
            if raw_props is None:
                raw_props = {}
            if not isinstance(raw_props, dict):
                raise ValueError("schema 'properties' must be an object")
            raw_req = schema.get("required")
            if raw_req is None:
                raw_req = []
            if not isinstance(raw_req, list) or not all(isinstance(k, str) for k in raw_req):
                raise ValueError("schema 'required' must be a list of strings")
            req_set = frozenset(raw_req)
            addl = schema.get("additionalProperties", True)
            if addl is False:
                addl_id: Optional[int] = None
            elif addl is True or addl is None:
                addl_id = self._get_any_node(g4=g4)
            elif isinstance(addl, dict):
                addl_id = self._compile_schema(addl, g4=g4)
            else:
                raise ValueError("schema 'additionalProperties' must be a boolean or schema object")
            prop_items: List[Tuple[str, int]] = []
            prop_names: Set[str] = set()
            for k, v in raw_props.items():
                if not isinstance(k, str):
                    raise ValueError("property names must be strings")
                prop_items.append((k, self._compile_schema(v, g4=g4) if isinstance(v, dict) else self._get_any_node(g4=g4)))
                prop_names.add(k)
            for rk in raw_req:
                if rk not in prop_names:
                    prop_items.append((rk, addl_id if addl_id is not None else self._get_any_node(g4=g4)))
                    prop_names.add(rk)
            return self._add_node(("g4_obj" if g4 else "obj", tuple(prop_items), req_set, addl_id))
        raise ValueError("unsupported schema type %r" % (stype,))

    # ---- FSM expansion & stepping ----------------------------------------------------------------------------------
    def initial_state(self) -> GrammarState:
        return self._initial

    def _enter_node(self, node_id: int, cont: tuple, visited: Set[tuple]) -> List[tuple]:
        if len(cont) > MAX_NEST_DEPTH * 3:
            return []
        key = ("node", node_id, cont)
        if key in visited:
            return []
        visited.add(key)
        nd = self._nodes_list[node_id]
        kind = nd[0]
        if kind == "lit":
            text = nd[1]
            if not text:
                return self._finish_cont(cont, None, visited)
            return [(("LIT", text, 0), cont)]
        if kind == "char":
            return [(("CHAR", nd[1]), cont)]
        if kind == "str":
            return [(("STR_OPEN", False), cont)]
        if kind == "substr":
            return [(("SUBSTR_OPEN", node_id), cont)]
        if kind == "g4_str":
            return [(("LIT", _G4_QUOTE, 0), (("G4_STR_ENTER", False),) + cont)]
        if kind == "num":
            return [(("NUM", nd[1], "start"), cont)]
        if kind == "ws":
            rem = nd[1]
            out = self._finish_cont(cont, None, visited)
            if rem > 0:
                out.append((("WS_CHAR", rem), cont))
            return out
        if kind == "seq":
            parts = nd[1]
            if not parts:
                return self._finish_cont(cont, None, visited)
            nxt = cont if len(parts) == 1 else (("SEQ", node_id, 1),) + cont
            return self._enter_node(parts[0], nxt, visited)
        if kind == "union":
            out: List[tuple] = []
            for alt in nd[1]:
                out.extend(self._enter_node(alt, cont, visited))
            return out
        if kind == "arr":
            return [(("CHAR", "["), (("ARR_FIRST", node_id),) + cont)]
        if kind in ("obj", "g4_obj"):
            return [(("CHAR", "{"), (("OBJ_FIRST", node_id),) + cont)]
        return []

    def _expand_ws_then(self, rem_ws: int, next_cont: tuple, visited: Set[tuple]) -> List[tuple]:
        out = self._finish_cont(next_cont, None, visited)
        if rem_ws > 0:
            out.append((("WS_CHAR", rem_ws), next_cont))
        return out

    def _emit_obj_key(self, node_id: int, seen: FrozenSet[str], cont: tuple, visited: Set[tuple]) -> List[tuple]:
        kind, props, req, addl_id = self._nodes_list[node_id]
        if kind == "g4_obj":
            if addl_id is None:
                out: List[tuple] = []
                for k, _ in props:
                    if k not in seen:
                        kcont = (("OBJ_FIXED_KEY", node_id, seen, k),) + cont
                        if _is_g4_bare_key(k):
                            out.append((("LIT", k, 0), kcont))
                        if _G4_QUOTE not in k and _G4_FORBID not in k:
                            out.append((("LIT", _G4_QUOTE + k + _G4_QUOTE, 0), kcont))
                return out
            capture = bool(props) or bool(req)
            done_cont = (("OBJ_KEY_DONE", node_id, seen),) + cont
            return [
                (("G4_KEY_START", capture), done_cont),
                (("LIT", _G4_QUOTE, 0), (("G4_STR_ENTER", capture),) + done_cont),
            ]
        if addl_id is None:
            out = []
            for k, _ in props:
                if k not in seen:
                    kcont = (("OBJ_FIXED_KEY", node_id, seen, k),) + cont
                    raw = json.dumps(k, ensure_ascii=False)
                    asc = json.dumps(k, ensure_ascii=True)
                    out.append((("LIT", raw, 0), kcont))
                    if asc != raw:
                        out.append((("LIT", asc, 0), kcont))
            return out
        capture = bool(props) or bool(req)
        return [(("STR_OPEN", capture), (("OBJ_KEY_DONE", node_id, seen),) + cont)]

    def _finish_cont(self, cont: tuple, value: Optional[str], visited: Set[tuple]) -> List[tuple]:
        if not cont:
            return [(("DONE",), ())]
        top = cont[0]
        rest = cont[1:]
        tag = top[0]
        if tag == "SEQ":
            _, node_id, idx = top
            parts = self._nodes_list[node_id][1]
            nxt = rest if idx + 1 >= len(parts) else (("SEQ", node_id, idx + 1),) + rest
            return self._enter_node(parts[idx], nxt, visited)
        if tag == "WS_ENTER":
            _, node_id = top
            return self._enter_node(node_id, rest, visited)
        if tag == "G4_STR_ENTER":
            cap = bool(top[1])
            return [(("G4_STR_BODY", cap, "" if cap else None, ""), rest)]
        if tag == "CHAR_THEN":
            _, ch, next_action = top
            return [(("CHAR", ch), (next_action,) + rest)]
        if tag == "ARR_FIRST":
            _, node_id = top
            return self._expand_ws_then(MAX_STRUCT_WS, (("ARR_FIRST_BODY", node_id),) + rest, visited)
        if tag == "ARR_FIRST_BODY":
            _, node_id = top
            _, item_id, min_items, max_items = self._nodes_list[node_id]
            out: List[tuple] = []
            if min_items == 0:
                out.append((("CHAR", "]"), rest))
            if max_items is None or max_items > 0:
                out.extend(self._enter_node(item_id, (("ARR_AFTER", node_id, 1),) + rest, visited))
            return out
        if tag == "ARR_AFTER":
            _, node_id, count = top
            return self._expand_ws_then(MAX_STRUCT_WS, (("ARR_AFTER_BODY", node_id, count),) + rest, visited)
        if tag == "ARR_AFTER_BODY":
            _, node_id, count = top
            _, item_id, min_items, max_items = self._nodes_list[node_id]
            out = []
            if count >= min_items:
                out.append((("CHAR", "]"), rest))
            if max_items is None or count < max_items:
                out.append((("CHAR", ","), (("ARR_NEXT_ITEM", node_id, count + 1),) + rest))
            return out
        if tag == "ARR_NEXT_ITEM":
            _, node_id, next_count = top
            item_id = self._nodes_list[node_id][1]
            return self._expand_ws_then(MAX_STRUCT_WS, (("WS_ENTER", item_id), ("ARR_AFTER", node_id, next_count)) + rest, visited)
        if tag == "OBJ_FIRST":
            _, node_id = top
            return self._expand_ws_then(MAX_STRUCT_WS, (("OBJ_FIRST_BODY", node_id),) + rest, visited)
        if tag == "OBJ_FIRST_BODY":
            _, node_id = top
            _, props, req, addl_id = self._nodes_list[node_id]
            out = []
            if not req:
                out.append((("CHAR", "}"), rest))
            if addl_id is not None or props:
                out.extend(self._emit_obj_key(node_id, frozenset(), rest, visited))
            return out
        if tag == "OBJ_FIXED_KEY":
            _, node_id, seen, k = top
            val_id = self._obj_props[node_id][k]
            new_seen = seen | {k}
            return self._expand_ws_then(
                MAX_STRUCT_WS,
                (("CHAR_THEN", ":", ("OBJ_AFTER_COLON", node_id, val_id, new_seen)),) + rest,
                visited,
            )
        if tag == "OBJ_KEY_DONE":
            _, node_id, seen = top
            _, props, req, addl_id = self._nodes_list[node_id]
            pdict = self._obj_props[node_id]
            if value is None:
                val_id = addl_id
                new_seen = seen
            else:
                if value in pdict:
                    val_id = pdict[value]
                elif addl_id is not None:
                    val_id = addl_id
                else:
                    return []
                new_seen = (seen | {value}) if (value in req or value in pdict) else seen
            if val_id is None:
                return []
            return self._expand_ws_then(
                MAX_STRUCT_WS,
                (("CHAR_THEN", ":", ("OBJ_AFTER_COLON", node_id, val_id, new_seen)),) + rest,
                visited,
            )
        if tag == "OBJ_AFTER_COLON":
            _, node_id, val_id, new_seen = top
            return self._expand_ws_then(
                MAX_STRUCT_WS,
                (("WS_ENTER", val_id), ("OBJ_AFTER", node_id, new_seen)) + rest,
                visited,
            )
        if tag == "OBJ_AFTER":
            _, node_id, seen = top
            return self._expand_ws_then(MAX_STRUCT_WS, (("OBJ_AFTER_BODY", node_id, seen),) + rest, visited)
        if tag == "OBJ_AFTER_BODY":
            _, node_id, seen = top
            _, props, req, addl_id = self._nodes_list[node_id]
            out = []
            if req.issubset(seen):
                out.append((("CHAR", "}"), rest))
            can_more = (addl_id is not None) or any(k not in seen for k, _ in props)
            if can_more:
                out.append((("CHAR", ","), (("OBJ_NEXT_KEY", node_id, seen),) + rest))
            return out
        if tag == "OBJ_NEXT_KEY":
            _, node_id, seen = top
            return self._expand_ws_then(MAX_STRUCT_WS, (("OBJ_NEXT_KEY_BODY", node_id, seen),) + rest, visited)
        if tag == "OBJ_NEXT_KEY_BODY":
            _, node_id, seen = top
            return self._emit_obj_key(node_id, seen, rest, visited)
        return []

    def _step_thread(self, thread: tuple, ch: str, visited: Set[tuple]) -> List[tuple]:
        frame, cont = thread
        ft = frame[0]
        if ft == "DONE":
            return []
        if ft == "LIT":
            _, text, pos = frame
            if ch != text[pos]:
                return []
            if pos + 1 == len(text):
                return self._finish_cont(cont, None, visited)
            return [(("LIT", text, pos + 1), cont)]
        if ft == "CHAR":
            if ch != frame[1]:
                return []
            return self._finish_cont(cont, None, visited)
        if ft == "WS_CHAR":
            if ch not in _WS_CHARS:
                return []
            rem = frame[1] - 1
            out = self._finish_cont(cont, None, visited)
            if rem > 0:
                out.append((("WS_CHAR", rem), cont))
            return out
        if ft == "STR_OPEN":
            if ch != '"':
                return []
            cap = frame[1]
            return [(("STR_BODY", cap, "" if cap else None), cont)]
        if ft == "STR_BODY":
            _, cap, buf = frame
            if ch == '"':
                return self._finish_cont(cont, buf if cap else None, visited)
            if ch == "\\":
                return [(("STR_ESC", cap, buf), cont)]
            if ord(ch) < 0x20:
                return []
            return [(("STR_BODY", cap, (buf + ch) if cap else None), cont)]
        if ft == "STR_ESC":
            _, cap, buf = frame
            if ch in _ESC_SIMPLE:
                return [(("STR_BODY", cap, (buf + _ESC_MAP[ch]) if cap else None), cont)]
            if ch == "u":
                return [(("STR_HEX", cap, buf, ""), cont)]
            return []
        if ft == "STR_HEX":
            _, cap, buf, hx = frame
            if ch not in _HEX_CHARS:
                return []
            nhx = hx + ch
            if len(nhx) == 4:
                return [(("STR_BODY", cap, (buf + chr(int(nhx, 16))) if cap else None), cont)]
            return [(("STR_HEX", cap, buf, nhx), cont)]
        if ft == "SUBSTR_OPEN":
            if ch != '"':
                return []
            return [(("SUBSTR_BODY", frame[1], ""), cont)]
        if ft == "SUBSTR_BODY":
            _, node_id, buf = frame
            hay = self._nodes_list[node_id][1]
            if ch == '"':
                if not buf:
                    return []
                return self._finish_cont(cont, buf, visited)
            if ch == "\\":
                return [(("SUBSTR_ESC", node_id, buf), cont)]
            if ord(ch) < 0x20:
                return []
            nbuf = buf + ch
            if nbuf in hay:
                return [(("SUBSTR_BODY", node_id, nbuf), cont)]
            return []
        if ft == "SUBSTR_ESC":
            _, node_id, buf = frame
            hay = self._nodes_list[node_id][1]
            if ch in _ESC_SIMPLE:
                nbuf = buf + _ESC_MAP[ch]
                if nbuf in hay:
                    return [(("SUBSTR_BODY", node_id, nbuf), cont)]
                return []
            if ch == "u":
                return [(("SUBSTR_HEX", node_id, buf, "", 0), cont)]
            return []
        if ft == "SUBSTR_HEX":
            _, node_id, buf, hx, hi_sur = frame
            if ch not in _HEX_CHARS:
                return []
            nhx = hx + ch
            if len(nhx) < 4:
                return [(("SUBSTR_HEX", node_id, buf, nhx, hi_sur), cont)]
            code = int(nhx, 16)
            hay = self._nodes_list[node_id][1]
            if hi_sur == 0:
                if 0xD800 <= code <= 0xDBFF:
                    # UTF-16 high surrogate: verify at least one astral char with this high surrogate follows buf.
                    start = 0
                    found = False
                    while True:
                        idx = hay.find(buf, start) if buf else start
                        if idx < 0 or idx + len(buf) >= len(hay):
                            break
                        nxt_cp = ord(hay[idx + len(buf)])
                        if nxt_cp >= 0x10000 and (0xD800 + ((nxt_cp - 0x10000) >> 10)) == code:
                            found = True
                            break
                        start = idx + 1
                    return [(("SUBSTR_SUR_BS", node_id, buf, code), cont)] if found else []
                if 0xDC00 <= code <= 0xDFFF:
                    return []
                nbuf = buf + chr(code)
                return [(("SUBSTR_BODY", node_id, nbuf), cont)] if nbuf in hay else []
            if not (0xDC00 <= code <= 0xDFFF):
                return []
            cp = 0x10000 + ((hi_sur - 0xD800) << 10) + (code - 0xDC00)
            nbuf = buf + chr(cp)
            return [(("SUBSTR_BODY", node_id, nbuf), cont)] if nbuf in hay else []
        if ft == "SUBSTR_SUR_BS":
            _, node_id, buf, hi_sur = frame
            if ch != "\\":
                return []
            return [(("SUBSTR_SUR_U", node_id, buf, hi_sur), cont)]
        if ft == "SUBSTR_SUR_U":
            _, node_id, buf, hi_sur = frame
            if ch != "u":
                return []
            return [(("SUBSTR_HEX", node_id, buf, "", hi_sur), cont)]
        if ft == "G4_STR_BODY":
            _, cap, buf, pend = frame
            if ord(ch) < 0x20 and ch not in "\t\r\n":
                return []
            s = pend + ch
            if s == _G4_QUOTE:
                return self._finish_cont(cont, buf if cap else None, visited)
            if s == _G4_FORBID:
                return []
            if _G4_QUOTE.startswith(s) or _G4_FORBID.startswith(s):
                return [(("G4_STR_BODY", cap, buf, s), cont)]
            if ch == "<":
                return [(("G4_STR_BODY", cap, (buf + pend) if cap else None, "<"), cont)]
            return [(("G4_STR_BODY", cap, (buf + s) if cap else None, ""), cont)]
        if ft == "G4_KEY_START":
            if ch not in _G4_BARE_KEY_CHARS:
                return []
            cap = frame[1]
            return [(("G4_KEY_BODY", cap, ch if cap else None), cont)]
        if ft == "G4_KEY_BODY":
            _, cap, buf = frame
            out = []
            if ch in _G4_BARE_KEY_CHARS:
                out.append((("G4_KEY_BODY", cap, (buf + ch) if cap else None), cont))
            for nxt in self._finish_cont(cont, buf if cap else None, set()):
                out.extend(self._step_thread(nxt, ch, visited))
            return out
        if ft == "NUM":
            _, int_only, sub = frame
            out: List[tuple] = []
            if sub == "start":
                if ch == "-":
                    out.append((("NUM", int_only, "neg"), cont))
                elif ch == "0":
                    out.append((("NUM", int_only, "zero"), cont))
                elif ch in _NONZERO_DIGITS:
                    out.append((("NUM", int_only, "int"), cont))
            elif sub == "neg":
                if ch == "0":
                    out.append((("NUM", int_only, "zero"), cont))
                elif ch in _NONZERO_DIGITS:
                    out.append((("NUM", int_only, "int"), cont))
            elif sub == "zero":
                if not int_only:
                    if ch == ".":
                        out.append((("NUM", int_only, "dot"), cont))
                    elif ch in ("e", "E"):
                        out.append((("NUM", int_only, "exp"), cont))
            elif sub == "int":
                if ch in _DIGIT_CHARS:
                    out.append((("NUM", int_only, "int"), cont))
                elif not int_only:
                    if ch == ".":
                        out.append((("NUM", int_only, "dot"), cont))
                    elif ch in ("e", "E"):
                        out.append((("NUM", int_only, "exp"), cont))
            elif sub == "dot":
                if ch in _DIGIT_CHARS:
                    out.append((("NUM", int_only, "frac"), cont))
            elif sub == "frac":
                if ch in _DIGIT_CHARS:
                    out.append((("NUM", int_only, "frac"), cont))
                elif ch in ("e", "E"):
                    out.append((("NUM", int_only, "exp"), cont))
            elif sub == "exp":
                if ch in ("+", "-"):
                    out.append((("NUM", int_only, "exp_sign"), cont))
                elif ch in _DIGIT_CHARS:
                    out.append((("NUM", int_only, "exp_dig"), cont))
            elif sub == "exp_sign":
                if ch in _DIGIT_CHARS:
                    out.append((("NUM", int_only, "exp_dig"), cont))
            elif sub == "exp_dig":
                if ch in _DIGIT_CHARS:
                    out.append((("NUM", int_only, "exp_dig"), cont))
            if sub in _NUM_FINISHABLE:
                for nxt in self._finish_cont(cont, None, set()):
                    out.extend(self._step_thread(nxt, ch, visited))
            return out
        return []

    def advance_char(self, state: GrammarState, ch: str) -> Optional[GrammarState]:
        if not state:
            return None
        nxt: Set[tuple] = set()
        for th in state:
            for res in self._step_thread(th, ch, set()):
                nxt.add(res)
        return frozenset(nxt) if nxt else None

    def advance(self, state: GrammarState, text: str) -> Optional[GrammarState]:
        cur: Optional[GrammarState] = state
        for ch in text:
            if cur is None:
                return None
            cur = self.advance_char(cur, ch)
        return cur

    def is_accepting(self, state: Optional[GrammarState]) -> bool:
        if not state:
            return False
        for frame, cont in state:
            ft = frame[0]
            if ft == "DONE":
                return True
            if ft == "NUM" and frame[2] in _NUM_FINISHABLE:
                for nxt_frame, _ in self._finish_cont(cont, None, set()):
                    if nxt_frame[0] == "DONE":
                        return True
        return False

    def accepts(self, text: str) -> bool:
        st = self.advance(self.initial_state(), text)
        return self.is_accepting(st)

    def _thread_first_chars(self, thread: tuple, chars: Set[str]) -> Tuple[bool, bool]:
        """Return ``(allows_safe_str, needs_key_capture)`` while adding exact next chars to ``chars``."""
        frame, cont = thread
        ft = frame[0]
        if ft == "DONE":
            return False, False
        if ft == "LIT":
            chars.add(frame[1][frame[2]])
            return False, False
        if ft == "CHAR":
            chars.add(frame[1])
            return False, False
        if ft == "WS_CHAR":
            chars.update(_WS_CHARS)
            return False, False
        if ft == "STR_OPEN":
            chars.add('"')
            return False, False
        if ft == "STR_BODY":
            chars.add('"')
            chars.add("\\")
            return True, bool(frame[1])
        if ft == "STR_ESC":
            chars.update(_ESC_SIMPLE)
            chars.add("u")
            return False, False
        if ft == "STR_HEX":
            chars.update(_HEX_CHARS)
            return False, False
        if ft == "SUBSTR_OPEN":
            chars.add('"')
            return False, False
        if ft == "SUBSTR_BODY":
            if frame[2]:
                chars.add('"')
            return False, False
        if ft == "SUBSTR_ESC":
            chars.update(_ESC_SIMPLE)
            chars.add("u")
            return False, False
        if ft == "SUBSTR_HEX":
            chars.update(_HEX_CHARS)
            return False, False
        if ft == "SUBSTR_SUR_BS":
            chars.add("\\")
            return False, False
        if ft == "SUBSTR_SUR_U":
            chars.add("u")
            return False, False
        if ft == "G4_STR_BODY":
            chars.add("<")
            chars.update(_g4_pend_next_chars(frame[3]))
            return False, False
        if ft == "G4_KEY_START":
            chars.update(_G4_BARE_KEY_CHARS)
            return False, False
        if ft == "G4_KEY_BODY":
            chars.update(_G4_BARE_KEY_CHARS)
            any_str = False
            any_cap = False
            for nxt in self._finish_cont(cont, None, set()):
                s, c = self._thread_first_chars(nxt, chars)
                any_str = any_str or s
                any_cap = any_cap or c
            return any_str, any_cap
        if ft == "NUM":
            _, int_only, sub = frame
            if sub == "start":
                chars.add("-")
                chars.update(_DIGIT_CHARS)
            elif sub == "neg":
                chars.update(_DIGIT_CHARS)
            elif sub == "zero":
                if not int_only:
                    chars.update((".","e","E"))
            elif sub == "int":
                chars.update(_DIGIT_CHARS)
                if not int_only:
                    chars.update((".","e","E"))
            elif sub == "dot":
                chars.update(_DIGIT_CHARS)
            elif sub == "frac":
                chars.update(_DIGIT_CHARS)
                chars.update(("e", "E"))
            elif sub == "exp":
                chars.update(("+", "-"))
                chars.update(_DIGIT_CHARS)
            elif sub in ("exp_sign", "exp_dig"):
                chars.update(_DIGIT_CHARS)
            if sub in _NUM_FINISHABLE:
                any_str = False
                any_cap = False
                for nxt in self._finish_cont(cont, None, set()):
                    s, c = self._thread_first_chars(nxt, chars)
                    any_str = any_str or s
                    any_cap = any_cap or c
                return any_str, any_cap
            return False, False
        return False, False

    def state_first_chars(self, state: GrammarState) -> Tuple[FrozenSet[str], bool, bool]:
        """Return ``(specific_first_chars, allows_any_safe_str_char, any_key_capture)``."""
        chars: Set[str] = set()
        any_str = False
        any_cap = False
        for th in state:
            s, c = self._thread_first_chars(th, chars)
            any_str = any_str or s
            any_cap = any_cap or c
        return frozenset(chars), any_str, any_cap

    def state_g4_str_info(self, state: GrammarState) -> Tuple[bool, FrozenSet[str], bool]:
        """Return ``(allows_g4_str_body, conflict_first_chars, pure_uncaptured_g4_str)``."""
        any_g4 = False
        conflicts: Set[str] = set()
        pure = bool(state)
        for frame, _ in state:
            if frame[0] == "G4_STR_BODY":
                any_g4 = True
                if frame[1] or frame[3]:
                    pure = False
                    conflicts.update(_g4_pend_next_chars(frame[3]))
            else:
                pure = False
        return any_g4, frozenset(conflicts), (pure and any_g4)

    def state_substr_info(self, state: GrammarState) -> Tuple[Tuple[str, str], ...]:
        """Return deduplicated ``(haystack, buf)`` pairs for active ``SUBSTR_BODY`` threads."""
        out: List[Tuple[str, str]] = []
        seen: Set[Tuple[int, str]] = set()
        for frame, _ in state:
            if frame[0] == "SUBSTR_BODY":
                key = (frame[1], frame[2])
                if key not in seen:
                    seen.add(key)
                    out.append((self._nodes_list[frame[1]][1], frame[2]))
        return tuple(out)


class JsonGrammar(SchemaGrammar):
    """Grammar accepting any valid JSON object ``{...}`` (for ``response_format: {"type": "json_object"}``)."""

    def __init__(self, schema: Optional[dict] = None):
        super().__init__(schema if schema is not None else {"type": "object"})


def tool_choice_grammar(tools: Sequence[dict], tool_choice: Optional[object] = "required",
                        *, is_gemma4: bool = False) -> SchemaGrammar:
    """Build a constrained grammar enforcing a valid tool call for ``tools``.

    - Qwen3.8 (``is_gemma4=False``): ``<tool_call>\\n{"name": "<allowed>", "arguments": {...}}\\n</tool_call>``
    - Gemma 4 (``is_gemma4=True``): ``<|tool_call>call:<name>{key:<|"|>val<|"|>,...}<tool_call|>``
    """
    if not tools:
        raise ValueError("tool_choice_grammar requires at least one tool")
    forced_name: Optional[str] = None
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            forced_name = fn["name"]
    elif isinstance(tool_choice, str) and tool_choice not in ("required", "auto", "none"):
        forced_name = tool_choice

    selected = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            continue
        if forced_name is not None and fn["name"] != forced_name:
            continue
        selected.append(fn)
    if not selected:
        raise ValueError("no matching tool found for tool_choice %r" % (tool_choice,))

    # Build a combined SchemaGrammar sharing one node table.
    builder = SchemaGrammar.__new__(SchemaGrammar)
    builder._nodes_list = []
    builder._obj_props = {}
    builder._ref_cache = {}
    builder._any_id = None
    builder._g4_any_id = None
    builder._trailing_ws = 0
    builder._root_schema = {}

    ws = builder._add_node(("ws", MAX_STRUCT_WS))
    branches: List[int] = []
    for fn in selected:
        name = fn["name"]
        params = fn.get("parameters")
        if isinstance(params, dict) and params:
            p_schema = dict(params)
            if "type" not in p_schema:
                p_schema["type"] = "object"
            builder._root_schema = p_schema
            builder._ref_cache = {}
            args_id = builder._compile_schema(p_schema, g4=is_gemma4)
        else:
            args_id = builder._compile_schema({"type": "object"}, g4=is_gemma4)

        if is_gemma4:
            parts = (
                builder._add_node(("lit", "<|tool_call>call:" + name)),
                args_id,
                builder._add_node(("lit", "<tool_call|>")),
            )
            branches.append(builder._add_node(("seq", parts)))
        else:
            name_node = builder._compile_const_value(name)
            parts = (
                builder._add_node(("lit", "<tool_call>\n")),
                ws,
                builder._add_node(("char", "{")),
                ws,
                builder._add_node(("lit", '"name"')),
                ws,
                builder._add_node(("char", ":")),
                ws,
                name_node,
                ws,
                builder._add_node(("char", ",")),
                ws,
                builder._add_node(("lit", '"arguments"')),
                ws,
                builder._add_node(("char", ":")),
                ws,
                args_id,
                ws,
                builder._add_node(("char", "}")),
                builder._add_node(("lit", "\n</tool_call>")),
            )
            branches.append(builder._add_node(("seq", parts)))

    root_id = branches[0] if len(branches) == 1 else builder._add_node(("union", tuple(branches)))
    return SchemaGrammar(root_node=root_id, nodes=builder._nodes_list, trailing_ws=0)


def validate_response_format(rf) -> Optional[dict]:
    """Validate OpenAI ``response_format``.  Returns None for ``None`` / ``text``, else a normalized dict.

    Raises :class:`ValueError` for unsupported or malformed specs.
    """
    if rf is None:
        return None
    if not isinstance(rf, dict):
        raise ValueError("response_format must be a JSON object")
    kind = rf.get("type")
    if kind in (None, "text"):
        return None
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        js = rf.get("json_schema")
        if not isinstance(js, dict):
            raise ValueError("response_format json_schema requires a 'json_schema' object")
        name = js.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("response_format json_schema.name must be a non-empty string")
        schema = js.get("schema")
        if not isinstance(schema, dict):
            raise ValueError("response_format json_schema requires a 'schema' object")
        # Compile eagerly so invalid schemas fail fast with HTTP 400.
        SchemaGrammar(schema)
        out = {"type": "json_schema", "json_schema": {"schema": schema}}
        if name is not None:
            out["json_schema"]["name"] = name
        if "strict" in js:
            out["json_schema"]["strict"] = bool(js["strict"])
        return out
    raise ValueError("response_format %r is not supported; use 'text', 'json_object' or 'json_schema'" % (kind,))


def response_format_grammar(rf: dict) -> SchemaGrammar:
    """Build a :class:`SchemaGrammar` for a validated ``response_format`` dict."""
    kind = rf.get("type")
    if kind == "json_object":
        return JsonGrammar()
    if kind == "json_schema":
        return SchemaGrammar(rf["json_schema"]["schema"])
    raise ValueError("unsupported response_format type %r" % (kind,))


# ---- Vocabulary token-mask builder & masked sampler -----------------------------------------------------------------
def _extract_vocab_texts(tokenizer, vocab_size: Optional[int] = None) -> Tuple[List[str], int]:
    """Decode every token id ``0..V-1`` once into its string representation."""
    raw = getattr(tokenizer, "tok", tokenizer)
    if vocab_size is None:
        if hasattr(raw, "get_vocab_size"):
            vocab_size = int(raw.get_vocab_size(with_added_tokens=True))
        elif hasattr(raw, "get_vocab"):
            v = raw.get_vocab()
            vocab_size = (max(v.values()) + 1) if v else 0
        elif hasattr(raw, "vocab_size"):
            vocab_size = int(raw.vocab_size)
        else:
            raise ValueError("cannot determine vocabulary size of tokenizer %r" % (type(raw).__name__,))
    v = int(vocab_size)
    if v <= 0:
        return [], 0
    if hasattr(raw, "decode_batch"):
        try:
            texts = list(raw.decode_batch([[i] for i in range(v)], skip_special_tokens=False))
            return [t if isinstance(t, str) else "" for t in texts], v
        except TypeError:
            texts = list(raw.decode_batch([[i] for i in range(v)]))
            return [t if isinstance(t, str) else "" for t in texts], v
    texts = []
    for i in range(v):
        try:
            t = raw.decode([i], skip_special_tokens=False)
        except TypeError:
            t = raw.decode([i])
        texts.append(t if isinstance(t, str) else "")
    return texts, v


def _find_first_quote_or_bs(s: str) -> int:
    q = s.find('"')
    b = s.find("\\")
    if q < 0:
        return b
    if b < 0:
        return q
    return q if q < b else b


class TokenMaskCache:
    """Per-tokenizer decoded vocabulary index for fast grammar-constrained token masking."""

    def __init__(self, tokenizer, *, vocab_size: Optional[int] = None, special_ids: Iterable[int] = ()):
        self.texts, self.vocab_size = _extract_vocab_texts(tokenizer, vocab_size=vocab_size)
        special = frozenset(int(i) for i in special_ids)
        self.by_first_char: Dict[str, List[Tuple[int, str]]] = {}
        self.text_to_ids: Dict[str, List[int]] = {}
        safe_str: List[int] = []
        str_special: List[Tuple[int, str]] = []
        str_special_by_suffix: Dict[str, List[int]] = {}
        safe_g4: List[int] = []
        g4_angle: List[Tuple[int, str]] = []
        g4_angle_by_suffix: Dict[str, List[int]] = {}
        max_tok_len = 1
        for tid, s in enumerate(self.texts):
            if tid in special or not s or "\ufffd" in s:
                continue
            self.by_first_char.setdefault(s[0], []).append((tid, s))
            self.text_to_ids.setdefault(s, []).append(tid)
            if len(s) > max_tok_len:
                max_tok_len = len(s)
            idx = _find_first_quote_or_bs(s)
            if idx < 0:
                if all(ord(c) >= 0x20 for c in s):
                    safe_str.append(tid)
            else:
                if all(ord(c) >= 0x20 for c in s[:idx]):
                    str_special.append((tid, s))
                    suf = s[idx:]
                    str_special_by_suffix.setdefault(suf, []).append(tid)
            aidx = s.find("<")
            if aidx < 0:
                if all(ord(c) >= 0x20 or c in "\t\r\n" for c in s):
                    safe_g4.append(tid)
            else:
                if all(ord(c) >= 0x20 or c in "\t\r\n" for c in s[:aidx]):
                    g4_angle.append((tid, s))
                    g4_angle_by_suffix.setdefault(s[aidx:], []).append(tid)
        self.safe_str_char_ids = np.asarray(safe_str, dtype=np.int32)
        self.str_special = str_special
        self.str_special_by_suffix = [(suf, np.asarray(ids, dtype=np.int32)) for suf, ids in str_special_by_suffix.items()]
        self.safe_g4_str_ids = np.asarray(safe_g4, dtype=np.int32)
        self.g4_str_angle = g4_angle
        self.g4_str_angle_by_suffix = [(suf, np.asarray(ids, dtype=np.int32)) for suf, ids in g4_angle_by_suffix.items()]
        self._max_tok_len = min(24, max_tok_len)
        self._cache_lock = threading.Lock()
        self._state_cache: "weakref.WeakKeyDictionary[object, Dict[Tuple[GrammarState, Tuple[int, ...], bool], np.ndarray]]" = weakref.WeakKeyDictionary()
        self._cache_limit = 4096

    def token_text(self, token_id: int) -> str:
        tid = int(token_id)
        return self.texts[tid] if 0 <= tid < len(self.texts) else ""

    def allowed_token_ids(self, grammar: SchemaGrammar, state: GrammarState, *,
                          eos_ids: Sequence[int] = (), ignore_eos: bool = False,
                          extra_ids: Sequence[int] = ()) -> np.ndarray:
        """Return sorted unique int32 token IDs that validly advance ``state`` (plus EOS when accepting)."""
        eos_key = tuple(int(x) for x in eos_ids)
        subkey = (state, eos_key, bool(ignore_eos))
        if not extra_ids:
            with self._cache_lock:
                try:
                    bucket = self._state_cache.get(grammar)
                except TypeError:
                    bucket = None
                if bucket is not None:
                    cached = bucket.get(subkey)
                    if cached is not None:
                        return cached

        specific, any_safe_str, any_cap = grammar.state_first_chars(state)
        specific_mut: Optional[Set[str]] = None
        g4_info_fn = getattr(grammar, "state_g4_str_info", None)
        if g4_info_fn is not None:
            any_g4_str, g4_conflict_chars, pure_uncaptured_g4 = g4_info_fn(state)
        else:
            any_g4_str, g4_conflict_chars, pure_uncaptured_g4 = False, frozenset(), False
        substr_info_fn = getattr(grammar, "state_substr_info", None)
        substr_pairs = substr_info_fn(state) if substr_info_fn is not None else ()
        parts: List[np.ndarray] = []
        picked: List[int] = []
        seen_tids: Set[int] = set()

        if substr_pairs:
            t2i = self.text_to_ids
            max_k = self._max_tok_len
            close_tails = ('"', '",', '"}', '"]' , '"\n', '", ', '"} ', '"\r\n')
            need_bs = False
            for hay, buf in substr_pairs:
                blen = len(buf)
                hlen = len(hay)
                if blen == 0:
                    afters = range(hlen)
                else:
                    occs: List[int] = []
                    pos = 0
                    while True:
                        idx = hay.find(buf, pos)
                        if idx < 0:
                            break
                        occs.append(idx + blen)
                        pos = idx + 1
                    afters = occs
                for after in afters:
                    if after >= hlen:
                        continue
                    c0 = hay[after]
                    if ord(c0) >= 0x10000 or c0 in '"\\\n\r\t\b\f' or ord(c0) < 0x20:
                        need_bs = True
                    lim = min(max_k, hlen - after)
                    for k in range(1, lim + 1):
                        sub = hay[after : after + k]
                        cands = (sub,)
                        if any(ch in '"\\\n\r\t\b\f' or ord(ch) < 0x20 for ch in sub):
                            cands = (json.dumps(sub, ensure_ascii=False)[1:-1],)
                        for tok_txt in cands:
                            tids = t2i.get(tok_txt)
                            if tids:
                                for tid in tids:
                                    if tid not in seen_tids and grammar.advance(state, tok_txt) is not None:
                                        picked.append(tid)
                                        seen_tids.add(tid)
                            for tail in close_tails:
                                merged = tok_txt + tail
                                mtids = t2i.get(merged)
                                if mtids:
                                    for tid in mtids:
                                        if tid not in seen_tids and grammar.advance(state, merged) is not None:
                                            picked.append(tid)
                                            seen_tids.add(tid)
            if need_bs:
                if specific_mut is None:
                    specific_mut = set(specific)
                specific_mut.add("\\")
        iter_specific = specific_mut if specific_mut is not None else specific

        if any_safe_str:
            if self.safe_str_char_ids.size:
                parts.append(self.safe_str_char_ids)
            pure_uncaptured_str = (not any_cap) and all(th[0][0] == "STR_BODY" and not th[0][1] for th in state)
            if pure_uncaptured_str:
                for suf, arr in self.str_special_by_suffix:
                    if grammar.advance(state, suf) is not None:
                        parts.append(arr)
            else:
                for tid, text in self.str_special:
                    if grammar.advance(state, text) is not None:
                        picked.append(tid)
                        seen_tids.add(tid)

        if any_g4_str:
            if self.safe_g4_str_ids.size:
                if not g4_conflict_chars:
                    parts.append(self.safe_g4_str_ids)
                else:
                    conflict_tids = [tid for ch in g4_conflict_chars for tid, _ in self.by_first_char.get(ch, ())]
                    if conflict_tids:
                        parts.append(np.setdiff1d(self.safe_g4_str_ids, np.asarray(conflict_tids, dtype=np.int32), assume_unique=False))
                    else:
                        parts.append(self.safe_g4_str_ids)
            if pure_uncaptured_g4:
                for suf, arr in self.g4_str_angle_by_suffix:
                    if grammar.advance(state, suf) is not None:
                        parts.append(arr)
            else:
                for tid, text in self.g4_str_angle:
                    if grammar.advance(state, text) is not None:
                        picked.append(tid)
                        seen_tids.add(tid)

        for ch in iter_specific:
            if any_safe_str and ch in ('"', "\\"):
                # Tokens starting with '"' or '\\' are already covered by str_special / str_special_by_suffix
                # unless another non-string branch also accepts them with control chars, which str_special includes too
                # because s[:0] == "" has no control chars!
                continue
            if any_g4_str and ch == "<":
                continue
            for tid, text in self.by_first_char.get(ch, ()):
                if tid in seen_tids:
                    continue
                if grammar.advance(state, text) is not None:
                    picked.append(tid)
                    seen_tids.add(tid)

        if not ignore_eos and eos_key and grammar.is_accepting(state):
            for eid in eos_key:
                if 0 <= eid < self.vocab_size and eid not in seen_tids:
                    picked.append(eid)
                    seen_tids.add(eid)

        if extra_ids:
            for xid in extra_ids:
                ix = int(xid)
                if 0 <= ix < self.vocab_size and ix not in seen_tids:
                    picked.append(ix)
                    seen_tids.add(ix)

        if picked:
            parts.append(np.asarray(picked, dtype=np.int32))
        if not parts:
            res = np.zeros(0, dtype=np.int32)
        elif len(parts) == 1:
            res = parts[0]
        else:
            res = np.unique(np.concatenate(parts))

        if not extra_ids:
            with self._cache_lock:
                try:
                    total = sum(len(b) for b in self._state_cache.values())
                    if total >= self._cache_limit:
                        self._state_cache.clear()
                    bucket = self._state_cache.get(grammar)
                    if bucket is None:
                        bucket = {}
                        self._state_cache[grammar] = bucket
                    bucket[subkey] = res
                except TypeError:
                    pass
        return res


_TOKEN_CACHE_LOCK = threading.Lock()
_TOKEN_CACHES: "weakref.WeakKeyDictionary[object, Dict[Tuple[Optional[int], FrozenSet[int]], TokenMaskCache]]" = weakref.WeakKeyDictionary()
_STRONG_FALLBACK_CACHES: Dict[Tuple[int, Optional[int], FrozenSet[int]], TokenMaskCache] = {}


def get_token_mask_cache(tokenizer, *, vocab_size: Optional[int] = None,
                         special_ids: Iterable[int] = ()) -> TokenMaskCache:
    """Return a cached :class:`TokenMaskCache` keyed by ``tokenizer``."""
    sp_key = frozenset(int(i) for i in special_ids)
    sub_key = (None if vocab_size is None else int(vocab_size), sp_key)
    with _TOKEN_CACHE_LOCK:
        try:
            bucket = _TOKEN_CACHES.get(tokenizer)
            if bucket is None:
                bucket = {}
                _TOKEN_CACHES[tokenizer] = bucket
            cache = bucket.get(sub_key)
            if cache is None:
                cache = TokenMaskCache(tokenizer, vocab_size=vocab_size, special_ids=sp_key)
                bucket[sub_key] = cache
            return cache
        except TypeError:
            key = (id(tokenizer), sub_key[0], sub_key[1])
            cache = _STRONG_FALLBACK_CACHES.get(key)
            if cache is None:
                cache = TokenMaskCache(tokenizer, vocab_size=vocab_size, special_ids=sp_key)
                _STRONG_FALLBACK_CACHES[key] = cache
            return cache


def sample_masked(logits: np.ndarray, allowed_ids: Sequence[int], sampling=None,
                  rng: Optional[np.random.Generator] = None) -> int:
    """Sample one token strictly from ``allowed_ids`` using temperature, top_k, top_p and min_p."""
    lg = np.asarray(logits, dtype=np.float64)
    cand = np.asarray(allowed_ids, dtype=np.int32)
    cand = cand[(cand >= 0) & (cand < lg.shape[0])]
    if cand.size == 0:
        raise ValueError("sample_masked received no valid allowed token IDs")
    if cand.size == 1:
        return int(cand[0])

    scores = lg[cand]
    finite = np.isfinite(scores)
    if not np.any(finite):
        scores = np.zeros_like(scores)
    elif not np.all(finite):
        floor = float(np.min(scores[finite])) - 1e6
        scores = np.where(finite, scores, floor)

    temp = float(getattr(sampling, "temperature", 0.0)) if sampling is not None else 0.0
    if temp <= 0.0:
        return int(cand[int(np.argmax(scores))])

    scaled = scores / temp
    top_k = int(getattr(sampling, "top_k", 0) or 0)
    if 0 < top_k < cand.size:
        idx = np.argpartition(scaled, -top_k)[-top_k:]
        cand = cand[idx]
        scaled = scaled[idx]

    scaled = scaled - float(np.max(scaled))
    probs = np.exp(scaled)
    psum = float(probs.sum())
    if not np.isfinite(psum) or psum <= 0.0:
        return int(cand[int(np.argmax(scaled))])
    probs = probs / psum

    min_p = float(getattr(sampling, "min_p", 0.0) or 0.0)
    if min_p > 0.0:
        thresh = min_p * float(np.max(probs))
        keep = probs >= thresh
        if np.any(keep):
            cand = cand[keep]
            probs = probs[keep]
            probs = probs / float(probs.sum())

    top_p = float(getattr(sampling, "top_p", 1.0) if getattr(sampling, "top_p", None) is not None else 1.0)
    if 0.0 < top_p < 1.0 and cand.size > 1:
        order = np.argsort(-probs, kind="mergesort")
        cand = cand[order]
        probs = probs[order]
        csum = np.cumsum(probs)
        cutoff = int(np.searchsorted(csum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, cand.size))
        cand = cand[:cutoff]
        probs = probs[:cutoff]
        probs = probs / float(probs.sum())

    if rng is None:
        seed = getattr(sampling, "seed", None) if sampling is not None else None
        rng = np.random.default_rng(int(seed) if seed is not None else None)
    return int(rng.choice(cand, p=probs))
