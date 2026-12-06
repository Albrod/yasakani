#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""One-command CPU-only local & CI verification tool for YASAKANI.

Pure Python standard library (Windows + Linux, zero GPU usage).

Usage:
    python -B -X utf8 tools/ci/run_ci.py --full      # default: syntax + ABI parity + version + all CPU tests
    python -B -X utf8 tools/ci/run_ci.py --fast      # syntax + ABI parity + version + quick CPU test subset
    python -B -X utf8 tools/ci/run_ci.py --abi-only  # C99 ABI <-> Python ctypes parity only (zero third-party deps)
    python -B -X utf8 tools/ci/run_ci.py --abi-only --json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Guarantee zero GPU interaction for this process and all child processes.
_CPU_ONLY_ENV: Dict[str, str] = {
    "CUDA_VISIBLE_DEVICES": "",
    "HIP_VISIBLE_DEVICES": "",
    "ROCR_VISIBLE_DEVICES": "",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUTF8": "1",
}

SYNTAX_DIRS: Tuple[str, ...] = (
    "python/yasakani",
    "python/tests",
    "quickstart",
    "tools/ci",
)

# Curated fast CPU-only test subset (completes in a few seconds during local iteration).
FAST_TEST_MODULES: Tuple[str, ...] = (
    "test_native.py",
    "test_runtime.py",
    "test_steer.py",
    "test_suppress.py",
    "test_loop_adapter.py",
    "test_qwen4_pkg.py",
    "test_qwen4_suppress.py",
    "test_qwen4_h2d_stage.py",
    "test_anthropic.py",
    "test_responses.py",
    "test_ci_tools.py",
)

QWEN4_STRUCT_MAP: Tuple[Tuple[str, str], ...] = (
    ("yskn_q4_create_params", "Qwen4CreateParams"),
    ("yskn_q4_layer_checksum", "Qwen4LayerChecksum"),
    ("yskn_q4_draft_out", "Qwen4DraftOut"),
    ("yskn_q4_info", "Qwen4Info"),
)


@dataclass(frozen=True)
class FuncSig:
    """Normalized C / ctypes function signature for cross-language parity checks."""

    name: str
    argc: int
    ret: str
    source: str


def default_repo_root() -> Path:
    """Resolve repository root from ``tools/ci/run_ci.py``."""
    return Path(__file__).resolve().parents[2]


def _cpu_env(repo_root: Path) -> Dict[str, str]:
    env = dict(os.environ)
    env.update(_CPU_ONLY_ENV)
    py_dir = str(repo_root / "python")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = py_dir if not existing_pp else (py_dir + os.pathsep + existing_pp)
    return env


# ---------------------------------------------------------------------------
# (a) Python syntax compile check (py_compile into temporary directory)
# ---------------------------------------------------------------------------
def check_syntax(repo_root: Path, dirs: Sequence[str] = SYNTAX_DIRS) -> Dict[str, Any]:
    """Compile every Python file under ``dirs`` without creating repo ``__pycache__`` artifacts."""
    t0 = time.monotonic()
    checked = 0
    errors: List[Dict[str, Any]] = []
    missing_dirs: List[str] = []

    with tempfile.TemporaryDirectory(prefix="yskn_ci_pyc_") as tmpdir:
        tmp_path = Path(tmpdir)
        for rel_dir in dirs:
            base = repo_root / rel_dir
            if not base.is_dir():
                missing_dirs.append(rel_dir)
                continue
            py_files = sorted(
                p for p in base.rglob("*.py")
                if "__pycache__" not in p.parts
            )
            for idx, py_file in enumerate(py_files):
                checked += 1
                cfile = tmp_path / f"f_{checked}_{idx}.pyc"
                try:
                    py_compile.compile(str(py_file), cfile=str(cfile), doraise=True)
                except py_compile.PyCompileError as ex:
                    rel = py_file.relative_to(repo_root).as_posix()
                    errors.append({"file": rel, "error": str(ex.msg)})
                except OSError as ex:
                    rel = py_file.relative_to(repo_root).as_posix()
                    errors.append({"file": rel, "error": str(ex)})

    if missing_dirs:
        for md in missing_dirs:
            errors.append({"file": md, "error": "expected source directory not found"})

    return {
        "ok": len(errors) == 0 and checked > 0,
        "files_checked": checked,
        "errors": errors,
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# (b) C99 ABI <-> Python ctypes parity check (pure stdlib C + Python AST)
# ---------------------------------------------------------------------------
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_PREPROC_CONT_RE = re.compile(r"\\\r?\n")
_PREPROC_LINE_RE = re.compile(r"^[ \t]*#[^\n]*", re.M)
_NAME_SPLIT_RE = re.compile(r"^(.*?)([A-Za-z_][A-Za-z0-9_]*)\s*$", re.S)


def _strip_c_comments_and_preproc(text: str) -> str:
    text = _BLOCK_COMMENT_RE.sub(" ", text)
    text = _LINE_COMMENT_RE.sub(" ", text)
    text = _PREPROC_CONT_RE.sub(" ", text)
    text = _PREPROC_LINE_RE.sub(" ", text)
    return text


def _count_c_params(param_str: str) -> int:
    s = " ".join(param_str.split()).strip()
    if not s or s == "void":
        return 0
    count = 1
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            count += 1
    return count


def _norm_c_ret(raw: str) -> str:
    s = " ".join(raw.replace("*", " * ").split()).strip()
    # Drop leading storage/export qualifiers
    tokens = [
        t for t in s.split()
        if t not in ("extern", "static", "inline", "YSKN_API", "YSKN_Q4_API", "YSKN_TEST_API")
    ]
    joined = " ".join(tokens)
    if joined == "void":
        return "void"
    if joined in ("const char *", "char *"):
        return "cstr"
    if "*" in tokens:
        return "ptr"
    if joined == "int32_t":
        return "i32"
    if joined == "int64_t":
        return "i64"
    if joined == "uint64_t":
        return "u64"
    if joined == "uint32_t":
        return "u32"
    if joined == "float":
        return "f32"
    if joined == "double":
        return "f64"
    if joined == "int":
        return "int"
    if joined in ("unsigned", "unsigned int"):
        return "uint"
    return joined


def parse_c_header_exports(path: Path, api_macro: str) -> Dict[str, FuncSig]:
    """Extract ``<api_macro> <ret> <name>(<params>);`` declarations from a C header."""
    cleaned = _strip_c_comments_and_preproc(path.read_text(encoding="utf-8", errors="replace"))
    pat = re.compile(
        r"\b" + re.escape(api_macro) + r"\s+([^;{}()]+?)\s*\(\s*([^;{}()]*?)\s*\)\s*;",
        re.S,
    )
    out: Dict[str, FuncSig] = {}
    for m in pat.finditer(cleaned):
        head = " ".join(m.group(1).split())
        split = _NAME_SPLIT_RE.match(head)
        if not split:
            continue
        ret_raw, name = split.group(1).strip(), split.group(2).strip()
        argc = _count_c_params(m.group(2))
        out[name] = FuncSig(name=name, argc=argc, ret=_norm_c_ret(ret_raw), source=path.name)
    return out


def parse_c_cpp_definitions(path: Path, *, mode: str) -> Dict[str, FuncSig]:
    """Extract exported C function definitions from ``c_api.cpp`` or ``qwen4_capi.cpp``."""
    cleaned = _strip_c_comments_and_preproc(path.read_text(encoding="utf-8", errors="replace"))
    if mode == "qwen4":
        pat = re.compile(
            r"\bYSKN_Q4_API\s+([^;{}()]+?)\s*\(\s*([^;{}()]*?)\s*\)\s*\{",
            re.S,
        )
    elif mode == "yskn":
        pat = re.compile(
            r'\bextern\s+"C"\s+(?:(?:YSKN_API|YSKN_TEST_API)\s+)?([^;{}()]+?)\s*\(\s*([^;{}()]*?)\s*\)\s*\{',
            re.S,
        )
    else:
        raise ValueError(f"unsupported definition parse mode: {mode}")

    out: Dict[str, FuncSig] = {}
    for m in pat.finditer(cleaned):
        head = " ".join(m.group(1).split())
        split = _NAME_SPLIT_RE.match(head)
        if not split:
            continue
        ret_raw, name = split.group(1).strip(), split.group(2).strip()
        argc = _count_c_params(m.group(2))
        out[name] = FuncSig(name=name, argc=argc, ret=_norm_c_ret(ret_raw), source=path.name)
    return out


def parse_c_struct_fields(path: Path) -> Dict[str, List[str]]:
    """Extract field names in declaration order for ``typedef struct <name> { ... }`` blocks."""
    cleaned = _strip_c_comments_and_preproc(path.read_text(encoding="utf-8", errors="replace"))
    pat = re.compile(r"\btypedef\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", re.S)
    structs: Dict[str, List[str]] = {}
    for m in pat.finditer(cleaned):
        sname = m.group(1).strip()
        body = m.group(2)
        fields: List[str] = []
        for stmt in body.split(";"):
            s = " ".join(stmt.split()).strip()
            if not s:
                continue
            # Drop array suffix e.g. `float head4[4]` -> `float head4`
            s = re.sub(r"\[[^\]]*\]", "", s).strip()
            fm = _NAME_SPLIT_RE.match(s)
            if fm:
                fields.append(fm.group(2))
        structs[sname] = fields
    return structs


def _norm_py_ctype_expr(node: ast.AST, aliases: Dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and node.value is None:
        return "void"
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        attr = node.attr
        mapping = {
            "c_void_p": "ptr",
            "c_char_p": "cstr",
            "c_int": "int",
            "c_int32": "i32",
            "c_int64": "i64",
            "c_uint32": "u32",
            "c_uint64": "u64",
            "c_float": "f32",
            "c_double": "f64",
            "c_uint": "uint",
        }
        return mapping.get(attr, attr)
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr == "POINTER":
            return "ptr"
        if isinstance(fn, ast.Name) and fn.id == "POINTER":
            return "ptr"
    return "unknown"


def _extract_sig_tuple(node: ast.AST, aliases: Dict[str, str]) -> Optional[Tuple[int, str]]:
    if not isinstance(node, (ast.Tuple, ast.List)) or len(node.elts) != 2:
        return None
    arg_node, ret_node = node.elts
    if not isinstance(arg_node, (ast.List, ast.Tuple)):
        return None
    return len(arg_node.elts), _norm_py_ctype_expr(ret_node, aliases)


def parse_python_ctypes_bindings(path: Path) -> Tuple[Dict[str, FuncSig], Dict[str, List[str]]]:
    """Parse ``*_SIGNATURES`` dicts, inline ``NativeLib.__init__`` bindings, and ``ctypes.Structure`` fields via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    aliases: Dict[str, str] = {}
    sig_dicts: Dict[str, Dict[str, FuncSig]] = {}
    bindings: Dict[str, FuncSig] = {}
    structs: Dict[str, List[str]] = {}

    # Pass 1: resolve top-level ctypes aliases (e.g., P = C.c_void_p, I32 = C.c_int32)
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tname = node.targets[0].id
            norm = _norm_py_ctype_expr(node.value, aliases)
            if norm != "unknown" and norm != tname:
                aliases[tname] = norm

    # Pass 2: collect all top-level *_SIGNATURES / SIGNATURES dicts (supporting **unpacking)
    for node in tree.body:
        target_name: Optional[str] = None
        value: Optional[ast.AST] = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target_name, value = node.target.id, node.value

        if target_name and (target_name == "SIGNATURES" or target_name.endswith("_SIGNATURES")):
            if isinstance(value, ast.Dict):
                parsed: Dict[str, FuncSig] = {}
                for k, v in zip(value.keys, value.values):
                    if k is None and isinstance(v, ast.Name) and v.id in sig_dicts:
                        parsed.update(sig_dicts[v.id])
                    elif isinstance(k, ast.Constant) and isinstance(k.value, str):
                        sig_info = _extract_sig_tuple(v, aliases)
                        if sig_info is not None:
                            argc, ret = sig_info
                            parsed[k.value] = FuncSig(name=k.value, argc=argc, ret=ret, source=f"{path.name}:{target_name}")
                sig_dicts[target_name] = parsed
                bindings.update(parsed)

        # Collect ctypes.Structure subclass _fields_ lists
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if (
                    isinstance(item, ast.Assign)
                    and len(item.targets) == 1
                    and isinstance(item.targets[0], ast.Name)
                    and item.targets[0].id == "_fields_"
                    and isinstance(item.value, (ast.List, ast.Tuple))
                ):
                    fnames: List[str] = []
                    for elt in item.value.elts:
                        if (
                            isinstance(elt, (ast.Tuple, ast.List))
                            and len(elt.elts) >= 1
                            and isinstance(elt.elts[0], ast.Constant)
                            and isinstance(elt.elts[0].value, str)
                        ):
                            fnames.append(elt.elts[0].value)
                    if fnames:
                        structs[node.name] = fnames

    # Pass 3: collect inline optional bindings in NativeLib.__init__ (used by _native.py)
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "NativeLib":
            continue
        for fn in node.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name != "__init__":
                continue
            last_getattr_name: Optional[str] = None
            for stmt in fn.body:
                # Pattern A: f = getattr(self.dll, "yskn_...", None)
                if (
                    isinstance(stmt, ast.Assign)
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "getattr"
                    and len(stmt.value.args) >= 2
                    and isinstance(stmt.value.args[1], ast.Constant)
                    and isinstance(stmt.value.args[1].value, str)
                ):
                    last_getattr_name = stmt.value.args[1].value
                    continue
                if isinstance(stmt, ast.If) and last_getattr_name:
                    for sub in stmt.body:
                        if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                            t = sub.targets[0]
                            if isinstance(t, (ast.Tuple, ast.List)) and len(t.elts) == 2:
                                sig_info = _extract_sig_tuple(sub.value, aliases)
                                if sig_info is not None:
                                    argc, ret = sig_info
                                    bindings[last_getattr_name] = FuncSig(
                                        name=last_getattr_name,
                                        argc=argc,
                                        ret=ret,
                                        source=f"{path.name}:NativeLib.__init__",
                                    )
                    last_getattr_name = None
                    continue
                last_getattr_name = None
                # Pattern B: for name, sig in (("yskn_...", ([...], ret)), ...):
                if isinstance(stmt, ast.For) and isinstance(stmt.iter, (ast.Tuple, ast.List)):
                    for elt in stmt.iter.elts:
                        if (
                            isinstance(elt, (ast.Tuple, ast.List))
                            and len(elt.elts) == 2
                            and isinstance(elt.elts[0], ast.Constant)
                            and isinstance(elt.elts[0].value, str)
                        ):
                            sig_info = _extract_sig_tuple(elt.elts[1], aliases)
                            if sig_info is not None:
                                argc, ret = sig_info
                                sname = elt.elts[0].value
                                bindings[sname] = FuncSig(
                                    name=sname,
                                    argc=argc,
                                    ret=ret,
                                    source=f"{path.name}:NativeLib.__init__",
                                )

    return bindings, structs


def _ret_compatible(c_ret: str, py_ret: str) -> bool:
    if c_ret == py_ret:
        return True
    # Standard C `int` and `int32_t` have identical ABI width on all supported 64-bit targets.
    if {c_ret, py_ret} == {"int", "i32"}:
        return True
    if {c_ret, py_ret} == {"uint", "u32"}:
        return True
    return False


def check_abi_parity(repo_root: Path) -> Dict[str, Any]:
    """Verify C99 ABI headers, C++ C-API implementations, and Python ctypes bindings match."""
    t0 = time.monotonic()
    issues: List[str] = []

    # ---- 1. Qwen4 C99 ABI (strict bidirectional parity + struct field parity) ----
    q4_hdr = repo_root / "include" / "yskn_qwen4_abi.h"
    q4_py = repo_root / "python" / "yasakani" / "qwen4_native.py"
    q4_cpp = repo_root / "src" / "qwen4" / "qwen4_capi.cpp"

    q4_summary: Dict[str, Any] = {}
    if not q4_hdr.is_file():
        issues.append("missing include/yskn_qwen4_abi.h")
    if not q4_py.is_file():
        issues.append("missing python/yasakani/qwen4_native.py")

    if q4_hdr.is_file() and q4_py.is_file():
        hdr_sigs = parse_c_header_exports(q4_hdr, "YSKN_Q4_API")
        py_sigs, py_structs = parse_python_ctypes_bindings(q4_py)
        hdr_structs = parse_c_struct_fields(q4_hdr)

        missing_in_py = sorted(set(hdr_sigs) - set(py_sigs))
        missing_in_hdr = sorted(set(py_sigs) - set(hdr_sigs))
        for sym in missing_in_py:
            issues.append(f"qwen4 ABI: {sym} declared in include/yskn_qwen4_abi.h but missing in python/yasakani/qwen4_native.py")
        for sym in missing_in_hdr:
            issues.append(f"qwen4 ABI: {sym} bound in python/yasakani/qwen4_native.py but missing in include/yskn_qwen4_abi.h")

        for sym in sorted(set(hdr_sigs) & set(py_sigs)):
            h, p = hdr_sigs[sym], py_sigs[sym]
            if h.argc != p.argc:
                issues.append(f"qwen4 ABI argc mismatch for {sym}: header={h.argc} python={p.argc}")
            if not _ret_compatible(h.ret, p.ret):
                issues.append(f"qwen4 ABI restype mismatch for {sym}: header={h.ret} python={p.ret}")

        for c_struct, py_struct in QWEN4_STRUCT_MAP:
            c_fields = hdr_structs.get(c_struct)
            p_fields = py_structs.get(py_struct)
            if c_fields is None:
                issues.append(f"qwen4 ABI: struct {c_struct} not found in include/yskn_qwen4_abi.h")
            elif p_fields is None:
                issues.append(f"qwen4 ABI: class {py_struct} not found in python/yasakani/qwen4_native.py")
            elif c_fields != p_fields:
                issues.append(
                    f"qwen4 ABI struct mismatch {c_struct} vs {py_struct}: header={c_fields} python={p_fields}"
                )

        cpp_count = 0
        if q4_cpp.is_file():
            cpp_sigs = parse_c_cpp_definitions(q4_cpp, mode="qwen4")
            cpp_count = len(cpp_sigs)
            for sym in sorted(set(hdr_sigs) - set(cpp_sigs)):
                issues.append(f"qwen4 ABI: {sym} declared in header but not defined in src/qwen4/qwen4_capi.cpp")
            for sym in sorted(set(hdr_sigs) & set(cpp_sigs)):
                h, c = hdr_sigs[sym], cpp_sigs[sym]
                if h.argc != c.argc:
                    issues.append(f"qwen4 CAPI argc mismatch for {sym}: header={h.argc} cpp={c.argc}")
                if not _ret_compatible(h.ret, c.ret):
                    issues.append(f"qwen4 CAPI restype mismatch for {sym}: header={h.ret} cpp={c.ret}")

        q4_summary = {
            "header_exports": len(hdr_sigs),
            "python_bindings": len(py_sigs),
            "cpp_definitions": cpp_count,
            "structs_checked": len(QWEN4_STRUCT_MAP),
        }

    # ---- 2. Main yskn C99 ABI (header + ms.h + c_api.cpp <-> _native.py) ----
    yskn_hdr = repo_root / "include" / "yskn_abi.h"
    yskn_ms_hdr = repo_root / "src" / "yskn_ms.h"
    yskn_cpp = repo_root / "src" / "c_api.cpp"
    yskn_py = repo_root / "python" / "yasakani" / "_native.py"

    yskn_summary: Dict[str, Any] = {}
    if not yskn_hdr.is_file():
        issues.append("missing include/yskn_abi.h")
    if not yskn_py.is_file():
        issues.append("missing python/yasakani/_native.py")

    if yskn_hdr.is_file() and yskn_py.is_file():
        abi_sigs = parse_c_header_exports(yskn_hdr, "YSKN_API")
        ms_sigs = parse_c_header_exports(yskn_ms_hdr, "YSKN_API") if yskn_ms_hdr.is_file() else {}
        cpp_sigs = parse_c_cpp_definitions(yskn_cpp, mode="yskn") if yskn_cpp.is_file() else {}
        py_sigs, _ = parse_python_ctypes_bindings(yskn_py)

        # Combined authoritative C export table: public header > ms header > c_api.cpp exports
        c_exports: Dict[str, FuncSig] = {}
        c_exports.update(cpp_sigs)
        c_exports.update(ms_sigs)
        c_exports.update(abi_sigs)

        # Every symbol bound in _native.py must exist in C exports with matching argc & return type.
        for sym, p in sorted(py_sigs.items()):
            c = c_exports.get(sym)
            if c is None:
                issues.append(f"yskn ABI: {sym} bound in python/yasakani/_native.py but not found in C ABI headers or src/c_api.cpp")
                continue
            if c.argc != p.argc:
                issues.append(f"yskn ABI argc mismatch for {sym}: c={c.argc} ({c.source}) python={p.argc}")
            if not _ret_compatible(c.ret, p.ret):
                issues.append(f"yskn ABI restype mismatch for {sym}: c={c.ret} ({c.source}) python={p.ret}")

        # Every YSKN_API header symbol must have a matching definition in src/c_api.cpp.
        if cpp_sigs:
            header_all = dict(ms_sigs)
            header_all.update(abi_sigs)
            for sym, h in sorted(header_all.items()):
                c = cpp_sigs.get(sym)
                if c is None:
                    issues.append(f"yskn ABI: {sym} declared in {h.source} but not defined in src/c_api.cpp")
                    continue
                if h.argc != c.argc:
                    issues.append(f"yskn CAPI argc mismatch for {sym}: {h.source}={h.argc} c_api.cpp={c.argc}")
                if not _ret_compatible(h.ret, c.ret):
                    issues.append(f"yskn CAPI restype mismatch for {sym}: {h.source}={h.ret} c_api.cpp={c.ret}")

        yskn_summary = {
            "abi_header_exports": len(abi_sigs),
            "ms_header_exports": len(ms_sigs),
            "cpp_definitions": len(cpp_sigs),
            "python_bindings": len(py_sigs),
        }

    return {
        "ok": len(issues) == 0,
        "qwen4": q4_summary,
        "yskn": yskn_summary,
        "issues": issues,
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# (c) Version consistency check (__version__ == QS_VERSION)
# ---------------------------------------------------------------------------
def _extract_string_constant(path: Path, var_name: str) -> Optional[str]:
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == var_name:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == var_name:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return node.value.value
    return None


def check_version_consistency(repo_root: Path) -> Dict[str, Any]:
    """Verify ``python/yasakani/__init__.py`` ``__version__`` matches ``quickstart/quickstart.py`` ``QS_VERSION``."""
    t0 = time.monotonic()
    pkg_init = repo_root / "python" / "yasakani" / "__init__.py"
    qs_py = repo_root / "quickstart" / "quickstart.py"
    issues: List[str] = []

    pkg_ver: Optional[str] = None
    qs_ver: Optional[str] = None

    if not pkg_init.is_file():
        issues.append("missing python/yasakani/__init__.py")
    else:
        pkg_ver = _extract_string_constant(pkg_init, "__version__")
        if not pkg_ver:
            issues.append("could not find string literal __version__ in python/yasakani/__init__.py")

    if not qs_py.is_file():
        issues.append("missing quickstart/quickstart.py")
    else:
        qs_ver = _extract_string_constant(qs_py, "QS_VERSION")
        if not qs_ver:
            issues.append("could not find string literal QS_VERSION in quickstart/quickstart.py")

    if pkg_ver and qs_ver and pkg_ver != qs_ver:
        issues.append(f"version mismatch: yasakani.__version__={pkg_ver!r} != quickstart.QS_VERSION={qs_ver!r}")

    return {
        "ok": len(issues) == 0,
        "package_version": pkg_ver,
        "quickstart_version": qs_ver,
        "issues": issues,
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# (d) CPU-only unittest runner (isolated subprocess with CUDA_VISIBLE_DEVICES="")
# ---------------------------------------------------------------------------
_UNITTEST_SUBPROCESS_SCRIPT = r"""
import io
import json
import os
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ["ROCR_VISIBLE_DEVICES"] = ""

result_path = sys.argv[1]
tests_dir = sys.argv[2]
quiet = sys.argv[3] == "1"
verbosity = int(sys.argv[4])
explicit_files = sys.argv[5:]

loader = unittest.TestLoader()
if explicit_files:
    suite = unittest.TestSuite()
    for fname in explicit_files:
        suite.addTests(loader.discover(start_dir=tests_dir, pattern=fname, top_level_dir=tests_dir))
else:
    suite = loader.discover(start_dir=tests_dir, pattern="test_*.py", top_level_dir=tests_dir)

stream = io.StringIO() if quiet else sys.stderr
runner = unittest.TextTestRunner(stream=stream, verbosity=verbosity)
res = runner.run(suite)

total = res.testsRun
failed = len(res.failures)
errors = len(res.errors)
skipped = len(res.skipped)
xfail = len(res.expectedFailures)
xpass = len(res.unexpectedSuccesses)
passed = max(0, total - failed - errors - skipped - xfail - xpass)

payload = {
    "ok": res.wasSuccessful(),
    "total": total,
    "passed": passed,
    "skipped": skipped,
    "failed": failed,
    "errors": errors,
    "expected_failures": xfail,
    "unexpected_successes": xpass,
    "failures": [str(t) for t, _ in res.failures],
    "error_tests": [str(t) for t, _ in res.errors],
}
if quiet and not res.wasSuccessful():
    payload["output_tail"] = stream.getvalue()[-4000:]

with open(result_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh)

sys.exit(0 if res.wasSuccessful() else 1)
"""


def run_unit_tests(
    repo_root: Path,
    *,
    fast: bool = False,
    json_mode: bool = False,
    verbose: bool = False,
    tests_dir: Optional[Path] = None,
    explicit_files: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run CPU-only Python ``unittest`` suite in a clean subprocess with ``CUDA_VISIBLE_DEVICES=""``."""
    t0 = time.monotonic()
    tdir = tests_dir if tests_dir is not None else (repo_root / "python" / "tests")
    if not tdir.is_dir():
        return {
            "ok": False,
            "total": 0,
            "passed": 0,
            "skipped": 0,
            "failed": 0,
            "errors": 1,
            "error_message": f"tests directory not found: {tdir}",
            "seconds": round(time.monotonic() - t0, 3),
        }

    selected: List[str] = []
    if explicit_files is not None:
        selected = list(explicit_files)
    elif fast:
        selected = [f for f in FAST_TEST_MODULES if (tdir / f).is_file()]

    with tempfile.TemporaryDirectory(prefix="yskn_ci_ut_") as tmpdir:
        res_file = Path(tmpdir) / "result.json"
        verbosity = 2 if verbose else 1
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-c",
            _UNITTEST_SUBPROCESS_SCRIPT,
            str(res_file),
            str(tdir),
            "1" if json_mode else "0",
            str(verbosity),
            *selected,
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=_cpu_env(repo_root),
            capture_output=json_mode,
            text=True,
        )
        elapsed = round(time.monotonic() - t0, 3)
        if res_file.is_file():
            data = json.loads(res_file.read_text(encoding="utf-8"))
            data["seconds"] = elapsed
            data["subset"] = "fast" if (fast and explicit_files is None) else ("explicit" if explicit_files else "full")
            data["returncode"] = proc.returncode
            data["ok"] = bool(data.get("ok")) and proc.returncode == 0
            return data

        err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-2000:]
        return {
            "ok": False,
            "total": 0,
            "passed": 0,
            "skipped": 0,
            "failed": 0,
            "errors": 1,
            "returncode": proc.returncode,
            "error_message": err_tail or f"unittest runner exited {proc.returncode} without producing summary",
            "seconds": elapsed,
        }


# ---------------------------------------------------------------------------
# Orchestration & CLI
# ---------------------------------------------------------------------------
def run_ci(
    repo_root: Path,
    *,
    mode: str = "full",
    json_mode: bool = False,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Execute the requested CI mode (``full``, ``fast``, or ``abi-only``) and return structured results."""
    for k, v in _CPU_ONLY_ENV.items():
        os.environ[k] = v

    t0 = time.monotonic()
    checks: Dict[str, Any] = {}

    if mode == "abi-only":
        checks["abi_parity"] = check_abi_parity(repo_root)
    elif mode in ("fast", "full"):
        checks["syntax"] = check_syntax(repo_root)
        checks["abi_parity"] = check_abi_parity(repo_root)
        checks["version"] = check_version_consistency(repo_root)
        checks["unit_tests"] = run_unit_tests(
            repo_root,
            fast=(mode == "fast"),
            json_mode=json_mode,
            verbose=verbose,
        )
    else:
        raise ValueError(f"unsupported mode: {mode}")

    all_ok = all(bool(c.get("ok")) for c in checks.values())
    return {
        "ok": all_ok,
        "mode": mode,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "cpu_only": True,
        "checks": checks,
        "seconds": round(time.monotonic() - t0, 3),
    }


def _print_human_report(report: Dict[str, Any]) -> None:
    checks = report["checks"]
    print(f"YASAKANI CI ({report['mode']}, CPU-only, Python {report['python']}, {report['platform']})")

    if "syntax" in checks:
        c = checks["syntax"]
        st = "PASS" if c["ok"] else "FAIL"
        print(f"  [syntax]   {st}  ({c['files_checked']} files, {len(c['errors'])} errors, {c['seconds']}s)")
        for err in c["errors"]:
            print(f"    - {err['file']}: {err['error']}")

    if "abi_parity" in checks:
        c = checks["abi_parity"]
        st = "PASS" if c["ok"] else "FAIL"
        q4 = c.get("qwen4", {})
        yk = c.get("yskn", {})
        detail = (
            f"qwen4={q4.get('header_exports', 0)}/{q4.get('python_bindings', 0)}/{q4.get('cpp_definitions', 0)} "
            f"yskn_py={yk.get('python_bindings', 0)} issues={len(c['issues'])}"
        )
        print(f"  [abi]      {st}  ({detail}, {c['seconds']}s)")
        for issue in c["issues"]:
            print(f"    - {issue}")

    if "version" in checks:
        c = checks["version"]
        st = "PASS" if c["ok"] else "FAIL"
        print(
            f"  [version]  {st}  (pkg={c['package_version']} quickstart={c['quickstart_version']}, {c['seconds']}s)"
        )
        for issue in c["issues"]:
            print(f"    - {issue}")

    if "unit_tests" in checks:
        c = checks["unit_tests"]
        st = "PASS" if c["ok"] else "FAIL"
        print(
            f"  [unittest] {st}  (passed={c.get('passed', 0)} skipped={c.get('skipped', 0)} "
            f"failed={c.get('failed', 0)} errors={c.get('errors', 0)} total={c.get('total', 0)}, {c['seconds']}s)"
        )
        if c.get("error_message"):
            print(f"    - {c['error_message']}")
        for name in c.get("failures", []):
            print(f"    - FAIL: {name}")
        for name in c.get("error_tests", []):
            print(f"    - ERROR: {name}")

    overall = "PASS" if report["ok"] else "FAIL"
    print(f"RESULT: {overall} ({report['seconds']}s)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only local and CI verifier for YASAKANI.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--full", action="store_true", help="syntax + ABI parity + version + full unittest suite (default)")
    mode_group.add_argument("--fast", action="store_true", help="syntax + ABI parity + version + quick CPU unittest subset")
    mode_group.add_argument("--abi-only", action="store_true", help="C99 ABI <-> Python ctypes parity check only")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON report to stdout")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose unittest output")
    parser.add_argument("--repo-root", type=Path, default=None, help="override repository root path")
    args = parser.parse_args(argv)

    mode = "abi-only" if args.abi_only else ("fast" if args.fast else "full")
    root = args.repo_root.resolve() if args.repo_root is not None else default_repo_root()
    report = run_ci(root, mode=mode, json_mode=args.json, verbose=args.verbose)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
