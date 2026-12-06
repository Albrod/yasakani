#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""One-command CPU-only local & CI verification tool for YASAKANI.

Pure Python standard library (Windows + Linux, zero GPU usage).

Usage:
    python -B -X utf8 tools/ci/run_ci.py --full      # default: syntax + ABI parity + cleanroom + version + quickstart bundle + all CPU tests
    python -B -X utf8 tools/ci/run_ci.py --fast      # syntax + ABI parity + cleanroom + version + quickstart bundle + quick CPU test subset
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
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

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
    "quickstart_src/py",
    "harness/harness_files",
    "tools",
    "tools/ci",
    "tools/convert",
)

# Optional directories checked automatically once created and skipped cleanly when absent.
OPTIONAL_SYNTAX_DIRS: FrozenSet[str] = frozenset({"quickstart_src/py"})

# Directories scanned non-recursively (top-level .py only) so explicitly listed subdirs are not double-scanned.
TOPLEVEL_ONLY_SYNTAX_DIRS: FrozenSet[str] = frozenset({"tools"})

INK2_MAIN_STRUCTS: Tuple[Tuple[str, str], ...] = (
    ("Ink2Config", "Ink2Config"),
    ("Ink2VisionConfig", "Ink2VisionConfig"),
)

INK2_DRAFTER_STRUCTS: Tuple[Tuple[str, str], ...] = (
    ("Ink2DraftConfig", "Ink2DraftConfig"),
)

CLEANROOM_DIR_PREFIXES: Tuple[str, ...] = (
    "python/yasakani/",
    "include/",
    "src/",
    "quickstart/",
    "quickstart_src/",
    "harness/",
    "tools/",
    "docs/",
)
CLEANROOM_ROOT_FILES: Tuple[str, ...] = ("CMakeLists.txt",)
CLEANROOM_ROOT_PREFIXES: Tuple[str, ...] = ("README", "START.")
CLEANROOM_EXCLUDED_FILES: FrozenSet[str] = frozenset({
    "python/tests/test_quickstart_gui.py",
    "python/tests/test_ci_tools.py",
})
CLEANROOM_START_DOC_FILES: FrozenSet[str] = frozenset({
    "START.cmd",
    "START.sh",
    "quickstart/START.cmd",
    "quickstart/README.txt",
})
_BINARY_EXTS: FrozenSet[str] = frozenset({
    ".a", ".bin", ".dll", ".dylib", ".exe", ".gif", ".gz", ".ico", ".jpeg", ".jpg",
    ".lib", ".o", ".obj", ".pdf", ".png", ".pyc", ".pyd", ".safetensors", ".so",
    ".tar", ".ttf", ".webp", ".woff", ".woff2", ".yq4", ".yskn", ".zip",
})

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
    skipped_optional_dirs: List[str] = []
    seen_files: Set[Path] = set()

    with tempfile.TemporaryDirectory(prefix="yskn_ci_pyc_") as tmpdir:
        tmp_path = Path(tmpdir)
        for rel_dir in dirs:
            rel_norm = rel_dir.replace("\\", "/").strip("/")
            base = repo_root / rel_dir
            if not base.is_dir():
                if rel_norm in OPTIONAL_SYNTAX_DIRS:
                    skipped_optional_dirs.append(rel_norm)
                else:
                    missing_dirs.append(rel_dir)
                continue
            if rel_norm in TOPLEVEL_ONLY_SYNTAX_DIRS:
                py_files = sorted(p for p in base.glob("*.py") if p.is_file())
            else:
                py_files = sorted(
                    p for p in base.rglob("*.py")
                    if p.is_file() and "__pycache__" not in p.relative_to(base).parts
                )
            for idx, py_file in enumerate(py_files):
                resolved = py_file.resolve()
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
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
        "skipped_optional_dirs": skipped_optional_dirs,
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
# (b2) Typed C / Python AST parsers + Inkling-2 3-way ABI parity check
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TypedFuncSig:
    """Typed C / ctypes function signature for strict 3-way ABI parity checks."""

    name: str
    args: Optional[Tuple[str, ...]]
    ret: str
    source: str


_C_TYPE_KEYWORDS: FrozenSet[str] = frozenset({
    "void", "char", "short", "int", "long", "float", "double", "signed", "unsigned",
    "const", "volatile", "struct", "bool", "size_t", "ssize_t",
    "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
})

_PY_CTYPE_MAP: Dict[str, str] = {
    "c_void_p": "ptr",
    "c_char_p": "cstr",
    "c_int": "int",
    "c_int8": "i8",
    "c_int16": "i16",
    "c_int32": "i32",
    "c_int64": "i64",
    "c_longlong": "i64",
    "c_uint": "uint",
    "c_ubyte": "u8",
    "c_uint8": "u8",
    "c_ushort": "u16",
    "c_uint16": "u16",
    "c_uint32": "u32",
    "c_uint64": "u64",
    "c_ulonglong": "u64",
    "c_size_t": "u64",
    "c_float": "f32",
    "c_double": "f64",
    "c_bool": "bool",
}


def _split_c_params(param_str: str) -> List[str]:
    s = " ".join(param_str.split()).strip()
    if not s or s == "void":
        return []
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _norm_c_type(raw: str) -> str:
    s = " ".join(raw.replace("*", " * ").split()).strip()
    tokens = [
        t for t in s.split()
        if t not in ("extern", "static", "inline", "INK2_API", "YSKN_API", "YSKN_Q4_API", "YSKN_TEST_API", "YSKN_V2_API")
    ]
    joined = " ".join(tokens)
    if joined == "void":
        return "void"
    if joined in ("const char *", "char *"):
        return "cstr"
    if "*" in tokens:
        return "ptr"
    tokens = [t for t in tokens if t not in ("const", "volatile")]
    joined = " ".join(tokens)
    mapping = {
        "int": "int",
        "signed int": "int",
        "int32_t": "i32",
        "unsigned": "uint",
        "unsigned int": "uint",
        "uint32_t": "u32",
        "long long": "i64",
        "long long int": "i64",
        "signed long long": "i64",
        "int64_t": "i64",
        "unsigned long long": "u64",
        "unsigned long long int": "u64",
        "uint64_t": "u64",
        "size_t": "u64",
        "int16_t": "i16",
        "short": "i16",
        "uint16_t": "u16",
        "unsigned short": "u16",
        "int8_t": "i8",
        "signed char": "i8",
        "uint8_t": "u8",
        "unsigned char": "u8",
        "float": "f32",
        "double": "f64",
        "bool": "bool",
    }
    return mapping.get(joined, joined)


def _parse_c_param_type(param: str) -> str:
    is_array = "[" in param
    cleaned = re.sub(r"\[[^\]]*\]", "", param).strip()
    if is_array:
        return "ptr"
    spaced = " ".join(cleaned.replace("*", " * ").split()).strip()
    if not spaced:
        return "void"
    tokens = spaced.split()
    if tokens[-1] == "*" or tokens[-1] in _C_TYPE_KEYWORDS:
        return _norm_c_type(spaced)
    if len(tokens) == 1:
        return _norm_c_type(spaced)
    return _norm_c_type(" ".join(tokens[:-1]))


def parse_c_typed_functions(
    path: Path,
    api_macro: str,
    *,
    definitions: bool = False,
) -> Dict[str, TypedFuncSig]:
    """Extract typed ``<api_macro> <ret> <name>(<params>)`` declarations or definitions."""
    cleaned = _strip_c_comments_and_preproc(path.read_text(encoding="utf-8", errors="replace"))
    end_tok = r"\{" if definitions else r";"
    pat = re.compile(
        r"\b" + re.escape(api_macro) + r"\s+([^;{}()]+?)\s*\(\s*([^;{}()]*?)\s*\)\s*" + end_tok,
        re.S,
    )
    out: Dict[str, TypedFuncSig] = {}
    for m in pat.finditer(cleaned):
        head = " ".join(m.group(1).split())
        split = _NAME_SPLIT_RE.match(head)
        if not split:
            continue
        ret_raw, name = split.group(1).strip(), split.group(2).strip()
        params = tuple(_parse_c_param_type(p) for p in _split_c_params(m.group(2)))
        out[name] = TypedFuncSig(name=name, args=params, ret=_norm_c_type(ret_raw), source=path.name)
    return out


def parse_c_struct_typed_fields(path: Path) -> Dict[str, List[Tuple[str, str]]]:
    """Extract ``(field_name, normalized_type)`` lists for ``typedef struct`` blocks (including multi-declarators & arrays)."""
    cleaned = _strip_c_comments_and_preproc(path.read_text(encoding="utf-8", errors="replace"))
    pat = re.compile(
        r"\btypedef\s+struct(?:\s+([A-Za-z_][A-Za-z0-9_]*))?\s*\{([^}]*)\}\s*([A-Za-z_][A-Za-z0-9_]*)\s*;",
        re.S,
    )
    structs: Dict[str, List[Tuple[str, str]]] = {}
    for m in pat.finditer(cleaned):
        tag_name = (m.group(1) or "").strip()
        alias_name = m.group(3).strip()
        body = m.group(2)
        fields: List[Tuple[str, str]] = []
        for stmt in body.split(";"):
            s = " ".join(stmt.split()).strip()
            if not s:
                continue
            parts = [p.strip() for p in s.split(",") if p.strip()]
            first = parts[0]
            arr_m = re.search(r"\[\s*(\d+)\s*\]\s*$", first)
            arr_len = int(arr_m.group(1)) if arr_m else None
            first_no_arr = re.sub(r"\[[^\]]*\]", "", first).strip()
            fm = _NAME_SPLIT_RE.match(first_no_arr)
            if not fm:
                continue
            base_raw = fm.group(1).strip()
            # Keep non-pointer base for comma-separated sibling declarators (e.g. `int a, b, c;`)
            scalar_base_raw = base_raw.replace("*", " ").strip()
            first_ty = _norm_c_type(base_raw)
            fields.append((fm.group(2), f"{first_ty}[{arr_len}]" if arr_len is not None else first_ty))
            for extra in parts[1:]:
                ea = re.search(r"\[\s*(\d+)\s*\]\s*$", extra)
                elen = int(ea.group(1)) if ea else None
                en = re.sub(r"\[[^\]]*\]", "", extra).strip()
                if en.startswith("*"):
                    stars = len(en) - len(en.lstrip("*"))
                    ename = en.lstrip("* ").strip()
                    ety = _norm_c_type(scalar_base_raw + " " + ("*" * stars))
                else:
                    ename = en
                    ety = _norm_c_type(scalar_base_raw)
                fields.append((ename, f"{ety}[{elen}]" if elen is not None else ety))
        structs[alias_name] = fields
        if tag_name and tag_name != alias_name:
            structs[tag_name] = fields
    return structs


def _norm_py_ctype_full(node: ast.AST, aliases: Dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and node.value is None:
        return "void"
    if isinstance(node, ast.Name):
        if node.id in aliases:
            return aliases[node.id]
        return _PY_CTYPE_MAP.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return _PY_CTYPE_MAP.get(node.attr, node.attr)
    if isinstance(node, ast.Call):
        fn = node.func
        fname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if fname == "POINTER":
            return "ptr"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
            base = _norm_py_ctype_full(node.left, aliases)
            return f"{base}[{node.right.value}]"
        if isinstance(node.left, ast.Constant) and isinstance(node.left.value, int):
            base = _norm_py_ctype_full(node.right, aliases)
            return f"{base}[{node.left.value}]"
    return "unknown"


def _eval_struct_fields_ast(node: ast.AST, aliases: Dict[str, str]) -> List[Tuple[str, str]]:
    """Evaluate ``ctypes.Structure._fields_`` AST expressions including list comprehensions & ``+`` concatenation."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _eval_struct_fields_ast(node.left, aliases) + _eval_struct_fields_ast(node.right, aliases)
    if isinstance(node, (ast.List, ast.Tuple)):
        out: List[Tuple[str, str]] = []
        for elt in node.elts:
            if (
                isinstance(elt, (ast.Tuple, ast.List))
                and len(elt.elts) >= 2
                and isinstance(elt.elts[0], ast.Constant)
                and isinstance(elt.elts[0].value, str)
            ):
                out.append((elt.elts[0].value, _norm_py_ctype_full(elt.elts[1], aliases)))
        return out
    if isinstance(node, ast.ListComp) and len(node.generators) == 1:
        gen = node.generators[0]
        if isinstance(gen.target, ast.Name) and not gen.ifs:
            var = gen.target.id
            try:
                seq = ast.literal_eval(gen.iter)
            except (ValueError, SyntaxError):
                return []
            if isinstance(seq, (list, tuple)) and isinstance(node.elt, (ast.Tuple, ast.List)) and len(node.elt.elts) >= 2:
                name_node, type_node = node.elt.elts[0], node.elt.elts[1]
                ty = _norm_py_ctype_full(type_node, aliases)
                if isinstance(name_node, ast.Name) and name_node.id == var:
                    return [(item, ty) for item in seq if isinstance(item, str)]
    return []


def _collect_ctype_aliases(stmts: Sequence[ast.stmt], aliases: Dict[str, str]) -> None:
    for s in stmts:
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            tgt = s.targets[0]
            if isinstance(tgt, ast.Name):
                norm = _norm_py_ctype_full(s.value, aliases)
                if norm != "unknown" and norm != tgt.id:
                    aliases[tgt.id] = norm
            elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(s.value, (ast.Tuple, ast.List)):
                if len(tgt.elts) == len(s.value.elts):
                    for tn, vn in zip(tgt.elts, s.value.elts):
                        if isinstance(tn, ast.Name):
                            norm = _norm_py_ctype_full(vn, aliases)
                            if norm != "unknown" and norm != tn.id:
                                aliases[tn.id] = norm


def parse_python_typed_bindings(
    path: Path,
) -> Tuple[Dict[str, TypedFuncSig], Dict[str, List[Tuple[str, str]]]]:
    """Parse imperative ``lib.<sym>.argtypes/restype``, loop registrations, ``*_SIGNATURES`` dicts, and typed ``_fields_``."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    top_aliases: Dict[str, str] = {}
    _collect_ctype_aliases(tree.body, top_aliases)

    structs: Dict[str, List[Tuple[str, str]]] = {}
    argtypes_map: Dict[str, Tuple[str, ...]] = {}
    restype_map: Dict[str, str] = {}
    sig_dicts: Dict[str, Dict[str, TypedFuncSig]] = {}
    dict_bindings: Dict[str, TypedFuncSig] = {}

    def _record_attr_assign(tgt: ast.AST, val: ast.AST, aliases: Dict[str, str]) -> None:
        if isinstance(tgt, ast.Attribute) and tgt.attr in ("argtypes", "restype") and isinstance(tgt.value, ast.Attribute):
            sym = tgt.value.attr
            if tgt.attr == "argtypes" and isinstance(val, (ast.List, ast.Tuple)):
                argtypes_map[sym] = tuple(_norm_py_ctype_full(e, aliases) for e in val.elts)
            elif tgt.attr == "restype":
                restype_map[sym] = _norm_py_ctype_full(val, aliases)

    def _walk_block(stmts: Sequence[ast.stmt], aliases: Dict[str, str]) -> None:
        local_aliases = dict(aliases)
        _collect_ctype_aliases(stmts, local_aliases)
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                if isinstance(tgt, ast.Attribute):
                    _record_attr_assign(tgt, stmt.value, local_aliases)
                elif isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(stmt.value, (ast.Tuple, ast.List)):
                    if len(tgt.elts) == len(stmt.value.elts):
                        for t_elt, v_elt in zip(tgt.elts, stmt.value.elts):
                            _record_attr_assign(t_elt, v_elt, local_aliases)
            elif isinstance(stmt, ast.For):
                if (
                    isinstance(stmt.target, (ast.Tuple, ast.List))
                    and len(stmt.target.elts) == 2
                    and isinstance(stmt.iter, (ast.Tuple, ast.List))
                ):
                    loop_ret: Optional[str] = None
                    for b in stmt.body:
                        if isinstance(b, ast.Assign) and len(b.targets) == 1:
                            bt = b.targets[0]
                            if isinstance(bt, ast.Attribute) and bt.attr == "restype":
                                loop_ret = _norm_py_ctype_full(b.value, local_aliases)
                    for elt in stmt.iter.elts:
                        if (
                            isinstance(elt, (ast.Tuple, ast.List))
                            and len(elt.elts) == 2
                            and isinstance(elt.elts[0], ast.Constant)
                            and isinstance(elt.elts[0].value, str)
                            and isinstance(elt.elts[1], (ast.List, ast.Tuple))
                        ):
                            sname = elt.elts[0].value
                            argtypes_map[sname] = tuple(_norm_py_ctype_full(e, local_aliases) for e in elt.elts[1].elts)
                            if loop_ret is not None:
                                restype_map[sname] = loop_ret
                _walk_block(stmt.body, local_aliases)
                _walk_block(stmt.orelse, local_aliases)
            elif isinstance(stmt, ast.If):
                _walk_block(stmt.body, local_aliases)
                _walk_block(stmt.orelse, local_aliases)
            elif isinstance(stmt, ast.While):
                _walk_block(stmt.body, local_aliases)
                _walk_block(stmt.orelse, local_aliases)
            elif isinstance(stmt, ast.With):
                _walk_block(stmt.body, local_aliases)
            elif isinstance(stmt, ast.Try):
                _walk_block(stmt.body, local_aliases)
                for h in stmt.handlers:
                    _walk_block(h.body, local_aliases)
                _walk_block(stmt.orelse, local_aliases)
                _walk_block(stmt.finalbody, local_aliases)

    # Top-level *_SIGNATURES dicts, ctypes.Structure subclasses, and module/function statements
    for node in tree.body:
        target_name: Optional[str] = None
        value: Optional[ast.AST] = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target_name, value = node.target.id, node.value

        if target_name and (target_name == "SIGNATURES" or target_name.endswith("_SIGNATURES")) and isinstance(value, ast.Dict):
            parsed_d: Dict[str, TypedFuncSig] = {}
            for k, v in zip(value.keys, value.values):
                if k is None and isinstance(v, ast.Name) and v.id in sig_dicts:
                    parsed_d.update(sig_dicts[v.id])
                elif (
                    isinstance(k, ast.Constant)
                    and isinstance(k.value, str)
                    and isinstance(v, (ast.Tuple, ast.List))
                    and len(v.elts) == 2
                    and isinstance(v.elts[0], (ast.List, ast.Tuple))
                ):
                    args = tuple(_norm_py_ctype_full(e, top_aliases) for e in v.elts[0].elts)
                    ret = _norm_py_ctype_full(v.elts[1], top_aliases)
                    parsed_d[k.value] = TypedFuncSig(name=k.value, args=args, ret=ret, source=f"{path.name}:{target_name}")
            sig_dicts[target_name] = parsed_d
            dict_bindings.update(parsed_d)

        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if (
                    isinstance(item, ast.Assign)
                    and len(item.targets) == 1
                    and isinstance(item.targets[0], ast.Name)
                    and item.targets[0].id == "_fields_"
                ):
                    fields = _eval_struct_fields_ast(item.value, top_aliases)
                    if fields:
                        structs[node.name] = fields
                elif isinstance(item, ast.FunctionDef):
                    _walk_block(item.body, top_aliases)
        elif isinstance(node, ast.FunctionDef):
            _walk_block(node.body, top_aliases)

    _walk_block(tree.body, top_aliases)

    bindings: Dict[str, TypedFuncSig] = dict(dict_bindings)
    for sym in sorted(set(argtypes_map) | set(restype_map)):
        # In Python ctypes, default restype when omitted is c_int ("int").
        bindings[sym] = TypedFuncSig(
            name=sym,
            args=argtypes_map.get(sym),
            ret=restype_map.get(sym, "int"),
            source=path.name,
        )
    return bindings, structs


def _abi_type_compatible(c_ty: str, py_ty: str) -> bool:
    if c_ty == py_ty:
        return True
    if {c_ty, py_ty} == {"int", "i32"}:
        return True
    if {c_ty, py_ty} == {"uint", "u32"}:
        return True
    m1 = re.match(r"^(.+)\[(\d+)\]$", c_ty)
    m2 = re.match(r"^(.+)\[(\d+)\]$", py_ty)
    if m1 and m2 and m1.group(2) == m2.group(2):
        return _abi_type_compatible(m1.group(1), m2.group(1))
    return False


def _compare_struct_typed_fields(
    label: str,
    c_name: str,
    py_name: str,
    c_fields: Optional[List[Tuple[str, str]]],
    p_fields: Optional[List[Tuple[str, str]]],
    hdr_desc: str,
    py_desc: str,
) -> List[str]:
    issues: List[str] = []
    if c_fields is None:
        issues.append(f"{label}: struct {c_name} not found in {hdr_desc}")
        return issues
    if p_fields is None:
        issues.append(f"{label}: class {py_name} not found in {py_desc}")
        return issues
    if len(c_fields) != len(p_fields):
        issues.append(
            f"{label}: struct {c_name} vs {py_name} field count mismatch: header={len(c_fields)} python={len(p_fields)}"
        )
        return issues
    for idx, ((cn, ct), (pn, pt)) in enumerate(zip(c_fields, p_fields)):
        if cn != pn:
            issues.append(
                f"{label}: struct {c_name} vs {py_name} field[{idx}] name mismatch: header={cn!r} python={pn!r}"
            )
        elif not _abi_type_compatible(ct, pt):
            issues.append(
                f"{label}: struct {c_name} vs {py_name} field {cn!r} type mismatch: header={ct} python={pt}"
            )
    return issues


def _check_three_way_typed_abi(
    label: str,
    hdr_paths: Sequence[Path],
    py_path: Path,
    cpp_paths: Sequence[Path],
    api_macro: str,
    struct_pairs: Sequence[Tuple[str, str]],
    repo_root: Path,
) -> Tuple[Dict[str, Any], List[str]]:
    issues: List[str] = []
    missing = False
    for p in hdr_paths:
        if not p.is_file():
            issues.append(f"{label}: missing {p.relative_to(repo_root).as_posix()}")
            missing = True
    if not py_path.is_file():
        issues.append(f"{label}: missing {py_path.relative_to(repo_root).as_posix()}")
        missing = True
    for p in cpp_paths:
        if not p.is_file():
            issues.append(f"{label}: missing {p.relative_to(repo_root).as_posix()}")
            missing = True
    if missing:
        return {
            "header_exports": 0,
            "python_bindings": 0,
            "cpp_definitions": 0,
            "structs_checked": 0,
        }, issues

    hdr_sigs: Dict[str, TypedFuncSig] = {}
    hdr_structs: Dict[str, List[Tuple[str, str]]] = {}
    for hp in hdr_paths:
        hdr_sigs.update(parse_c_typed_functions(hp, api_macro, definitions=False))
        hdr_structs.update(parse_c_struct_typed_fields(hp))

    cpp_sigs: Dict[str, TypedFuncSig] = {}
    for cp in cpp_paths:
        cpp_sigs.update(parse_c_typed_functions(cp, api_macro, definitions=True))

    py_sigs, py_structs = parse_python_typed_bindings(py_path)

    hdr_desc = " + ".join(p.relative_to(repo_root).as_posix() for p in hdr_paths)
    py_desc = py_path.relative_to(repo_root).as_posix()
    cpp_desc = " + ".join(p.relative_to(repo_root).as_posix() for p in cpp_paths)

    # 1. Header <-> Python bidirectional symbol, restype, argc, and per-arg ctypes parity
    for sym in sorted(set(hdr_sigs) - set(py_sigs)):
        issues.append(f"{label}: {sym} declared in {hdr_desc} but missing in {py_desc}")
    for sym in sorted(set(py_sigs) - set(hdr_sigs)):
        issues.append(f"{label}: {sym} bound in {py_desc} but missing in {hdr_desc}")
    for sym in sorted(set(hdr_sigs) & set(py_sigs)):
        h, p = hdr_sigs[sym], py_sigs[sym]
        if not _abi_type_compatible(h.ret, p.ret):
            issues.append(f"{label}: restype mismatch for {sym}: header={h.ret} python={p.ret}")
        h_args = h.args or ()
        if p.args is None:
            if len(h_args) != 0:
                issues.append(f"{label}: missing argtypes for {sym} in {py_desc} (header expects {len(h_args)} args)")
        else:
            if len(h_args) != len(p.args):
                issues.append(f"{label}: argc mismatch for {sym}: header={len(h_args)} python={len(p.args)}")
            else:
                for i, (ha, pa) in enumerate(zip(h_args, p.args)):
                    if not _abi_type_compatible(ha, pa):
                        issues.append(f"{label}: arg[{i}] type mismatch for {sym}: header={ha} python={pa}")

    # 2. Header <-> C++ bidirectional 1:1 parity
    for sym in sorted(set(hdr_sigs) - set(cpp_sigs)):
        issues.append(f"{label}: {sym} declared in {hdr_desc} but not defined in {cpp_desc}")
    for sym in sorted(set(cpp_sigs) - set(hdr_sigs)):
        issues.append(f"{label}: {sym} defined in {cpp_desc} but not declared in {hdr_desc}")
    for sym in sorted(set(hdr_sigs) & set(cpp_sigs)):
        h, c = hdr_sigs[sym], cpp_sigs[sym]
        if not _abi_type_compatible(h.ret, c.ret):
            issues.append(f"{label}: C++ restype mismatch for {sym}: header={h.ret} cpp={c.ret}")
        h_args, c_args = h.args or (), c.args or ()
        if len(h_args) != len(c_args):
            issues.append(f"{label}: C++ argc mismatch for {sym}: header={len(h_args)} cpp={len(c_args)}")
        else:
            for i, (ha, ca) in enumerate(zip(h_args, c_args)):
                if not _abi_type_compatible(ha, ca):
                    issues.append(f"{label}: C++ arg[{i}] type mismatch for {sym}: header={ha} cpp={ca}")

    # 3. Struct field name, count, and type parity
    for c_struct, py_struct in struct_pairs:
        issues.extend(
            _compare_struct_typed_fields(
                label,
                c_struct,
                py_struct,
                hdr_structs.get(c_struct),
                py_structs.get(py_struct),
                hdr_desc,
                py_desc,
            )
        )

    return {
        "header_exports": len(hdr_sigs),
        "python_bindings": len(py_sigs),
        "cpp_definitions": len(cpp_sigs),
        "structs_checked": len(struct_pairs),
    }, issues


def check_ink2_abi_parity(repo_root: Path) -> Dict[str, Any]:
    """Verify 3-way ABI parity for Inkling-2 (main + vision headers, drafter header, Python ctypes, C++ defs)."""
    t0 = time.monotonic()
    issues: List[str] = []

    main_summary, main_issues = _check_three_way_typed_abi(
        "ink2_main ABI",
        [
            repo_root / "src" / "inkling2" / "ink2_api.h",
            repo_root / "src" / "inkling2" / "ink2_vision_api.h",
        ],
        repo_root / "python" / "yasakani" / "_ink2_native.py",
        [repo_root / "src" / "inkling2" / "ink2_engine.cpp"],
        "INK2_API",
        INK2_MAIN_STRUCTS,
        repo_root,
    )
    issues.extend(main_issues)

    drafter_summary, drafter_issues = _check_three_way_typed_abi(
        "ink2_drafter ABI",
        [repo_root / "src" / "inkling2" / "ink2_drafter_api.h"],
        repo_root / "python" / "yasakani" / "_ink2_drafter_native.py",
        [repo_root / "src" / "inkling2" / "ink2_drafter.inc"],
        "INK2_API",
        INK2_DRAFTER_STRUCTS,
        repo_root,
    )
    issues.extend(drafter_issues)

    return {
        "ok": len(issues) == 0,
        "main": main_summary,
        "drafter": drafter_summary,
        "issues": issues,
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# (b3) Unified v2 ABI parity hook (include/yskn_v2_abi.h)
# ---------------------------------------------------------------------------
def _extract_c_int_macro(path: Path, macro_name: str) -> Optional[int]:
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^[ \t]*#\s*define\s+" + re.escape(macro_name) + r"\s+(0x[0-9A-Fa-f]+|\d+)\b", text, re.M)
    if not m:
        return None
    return int(m.group(1), 0)


def _extract_py_int_constant(path: Path, var_names: Sequence[str]) -> Optional[int]:
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    wanted = set(var_names)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in wanted:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int) and not isinstance(node.value.value, bool):
                        return int(node.value.value)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in wanted:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int) and not isinstance(node.value.value, bool):
                    return int(node.value.value)
    return None


def _match_v2_py_struct(c_name: str, py_structs: Dict[str, List[Tuple[str, str]]]) -> Optional[str]:
    if c_name in py_structs:
        return c_name
    pascal = "".join(part.capitalize() for part in c_name.split("_") if part)
    if pascal in py_structs:
        return pascal
    stripped = c_name[5:] if c_name.startswith("yskn_") else c_name
    pascal_short = "".join(part.capitalize() for part in stripped.split("_") if part)
    if pascal_short in py_structs:
        return pascal_short
    norm_c = re.sub(r"[^a-z0-9]", "", c_name.lower())
    norm_short = re.sub(r"[^a-z0-9]", "", stripped.lower())
    for py_name in py_structs:
        norm_p = re.sub(r"[^a-z0-9]", "", py_name.lower())
        if norm_p in (norm_c, norm_short):
            return py_name
    return None


def check_v2_abi_parity(repo_root: Path, *, require: bool = False) -> Dict[str, Any]:
    """Optional unified v2 ABI hook: auto-runs when ``include/yskn_v2_abi.h`` exists, skips cleanly otherwise."""
    t0 = time.monotonic()
    v2_hdr = repo_root / "include" / "yskn_v2_abi.h"
    if not v2_hdr.is_file():
        if not require:
            return {
                "ok": True,
                "skipped": True,
                "reason": "include/yskn_v2_abi.h not present",
                "issues": [],
                "seconds": round(time.monotonic() - t0, 3),
            }
        return {
            "ok": False,
            "skipped": False,
            "issues": ["v2 ABI: missing include/yskn_v2_abi.h (--require-v2-abi enabled)"],
            "seconds": round(time.monotonic() - t0, 3),
        }

    v2_py = repo_root / "python" / "yasakani" / "_v2_native.py"
    v2_cpp_dir = repo_root / "src" / "v2"
    v2_cpps = sorted(v2_cpp_dir.glob("*_capi.cpp")) if v2_cpp_dir.is_dir() else []

    issues: List[str] = []
    if not v2_cpps:
        issues.append("v2 ABI: no src/v2/*_capi.cpp implementation files found for include/yskn_v2_abi.h")

    hdr_structs = parse_c_struct_typed_fields(v2_hdr)
    py_structs = parse_python_typed_bindings(v2_py)[1] if v2_py.is_file() else {}
    struct_pairs: List[Tuple[str, str]] = []
    for c_sname in sorted(hdr_structs):
        py_sname = _match_v2_py_struct(c_sname, py_structs)
        if py_sname is not None:
            struct_pairs.append((c_sname, py_sname))
        elif v2_py.is_file():
            issues.append(f"v2 ABI: struct {c_sname} in include/yskn_v2_abi.h has no matching ctypes.Structure in python/yasakani/_v2_native.py")

    summary: Dict[str, Any]
    if v2_cpps:
        summary, abi_issues = _check_three_way_typed_abi(
            "v2 ABI",
            [v2_hdr],
            v2_py,
            v2_cpps,
            "YSKN_V2_API",
            struct_pairs,
            repo_root,
        )
        issues.extend(abi_issues)
    else:
        summary = {"header_exports": 0, "python_bindings": 0, "cpp_definitions": 0, "structs_checked": 0}

    hdr_ver = _extract_c_int_macro(v2_hdr, "YSKN_V2_ABI_VERSION")
    py_ver = _extract_py_int_constant(v2_py, ("YSKN_V2_ABI_VERSION", "ABI_VERSION")) if v2_py.is_file() else None
    if hdr_ver is not None and v2_py.is_file():
        if py_ver is None:
            issues.append("v2 ABI: YSKN_V2_ABI_VERSION constant missing in python/yasakani/_v2_native.py")
        elif py_ver != hdr_ver:
            issues.append(f"v2 ABI: YSKN_V2_ABI_VERSION mismatch: header={hdr_ver} python={py_ver}")

    return {
        "ok": len(issues) == 0,
        "skipped": False,
        "abi_version_header": hdr_ver,
        "abi_version_python": py_ver,
        **summary,
        "issues": issues,
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# (b4) Cleanroom public-repo term leak guard
# ---------------------------------------------------------------------------
def _build_cleanroom_rules() -> List[Tuple[str, re.Pattern]]:
    """Build cleanroom leak detection regexes from tuple fragments so this module never embeds restricted literals."""
    specs: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
        ("internal_repo", "sub", ("ka", "sane")),
        ("internal_workspace", "sub", ("ks", "n6")),
        ("internal_codename_1", "sub", ("ten", "bin")),
        ("internal_codename_2", "sub", ("shi", "ori")),
        ("internal_codename_3", "sub", ("ju", "roku")),
        ("trailer_coauthor", "sub", ("co-", "authored-", "by")),
        ("internal_bench_1", "word", ("bf", "cl")),
        ("internal_bench_2", "word", ("gau", "ge")),
        ("internal_fix_tag", "sub", ("fix", "105")),
        ("internal_lane_tag", "sub", ("lane_", "fix")),
        ("internal_superlative", "sub", ("strong", "est")),
        ("internal_kv_tag_1", "sub", ("yskn-", "kv1")),
        ("internal_kv_tag_2", "sub", ("loop_", "kv")),
        ("internal_pr_ref", "pr_url", ("pull/", "6")),
        ("internal_issue_ref", "issue_hash", ("#", "6")),
    )
    rules: List[Tuple[str, re.Pattern]] = []
    for rule_id, kind, parts in specs:
        tok = re.escape("".join(parts))
        if kind == "sub":
            rx = re.compile(tok, re.IGNORECASE)
        elif kind == "word":
            rx = re.compile(r"\b" + tok + r"\b", re.IGNORECASE)
        elif kind == "pr_url":
            rx = re.compile(tok + r"(?!\d)", re.IGNORECASE)
        elif kind == "issue_hash":
            rx = re.compile(r"(?<![A-Za-z0-9_])" + tok + r"(?![0-9A-Za-z_-])")
        else:
            raise ValueError(f"unsupported cleanroom rule kind: {kind}")
        rules.append((rule_id, rx))
    return rules


def _is_cleanroom_scope(rel_posix: str) -> bool:
    if rel_posix in CLEANROOM_ROOT_FILES:
        return True
    if "/" not in rel_posix and any(rel_posix.startswith(p) for p in CLEANROOM_ROOT_PREFIXES):
        return True
    return any(rel_posix.startswith(prefix) for prefix in CLEANROOM_DIR_PREFIXES)


def _iter_cleanroom_files(repo_root: Path) -> Tuple[List[Tuple[str, Path]], str]:
    """List public files in cleanroom scope via ``git ls-files`` when in a git checkout, else filesystem walk."""
    if (repo_root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "ls-files", "-z"],
                cwd=str(repo_root),
                capture_output=True,
                timeout=15,
            )
            if proc.returncode == 0:
                files: List[Tuple[str, Path]] = []
                for raw in proc.stdout.split(b"\x00"):
                    if not raw:
                        continue
                    rel = raw.decode("utf-8", errors="replace").replace("\\", "/")
                    if not _is_cleanroom_scope(rel):
                        continue
                    p = repo_root / rel
                    if p.is_file():
                        files.append((rel, p))
                return sorted(files, key=lambda item: item[0]), "git"
        except (OSError, subprocess.SubprocessError):
            pass

    files_walk: List[Tuple[str, Path]] = []
    seen: Set[str] = set()
    for entry in sorted(repo_root.iterdir()) if repo_root.is_dir() else []:
        if entry.is_file():
            rel = entry.name
            if _is_cleanroom_scope(rel) and rel not in seen:
                seen.add(rel)
                files_walk.append((rel, entry))
    for prefix in CLEANROOM_DIR_PREFIXES:
        sub = repo_root / prefix.rstrip("/")
        if not sub.is_dir():
            continue
        for p in sorted(sub.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(sub).parts
            if any(part in ("__pycache__", ".git", "node_modules") for part in rel_parts):
                continue
            rel = p.relative_to(repo_root).as_posix()
            if rel not in seen:
                seen.add(rel)
                files_walk.append((rel, p))
    return sorted(files_walk, key=lambda item: item[0]), "walk"


def check_cleanroom_terms(
    repo_root: Path,
    *,
    exclude: Sequence[str] = (),
) -> Dict[str, Any]:
    """Scan public tracked files for restricted internal terms with zero false positives."""
    t0 = time.monotonic()
    rules = _build_cleanroom_rules()
    start_doc_rx = re.compile(r"\b" + "".join(("d", "sh")) + r"\b", re.IGNORECASE)
    excluded = CLEANROOM_EXCLUDED_FILES | frozenset(e.replace("\\", "/") for e in exclude)

    candidates, source = _iter_cleanroom_files(repo_root)
    findings: List[Dict[str, Any]] = []
    checked = 0

    for rel, path in candidates:
        if rel in excluded:
            continue
        if path.suffix.lower() in _BINARY_EXTS:
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in data[:4096]:
            continue
        checked += 1
        text = data.decode("utf-8", errors="ignore")
        for rule_id, rx in rules:
            m = rx.search(text)
            if m is not None:
                line_no = text.count("\n", 0, m.start()) + 1
                findings.append({"file": rel, "line": line_no, "rule": rule_id})
        if rel in CLEANROOM_START_DOC_FILES:
            m = start_doc_rx.search(text)
            if m is not None:
                line_no = text.count("\n", 0, m.start()) + 1
                findings.append({"file": rel, "line": line_no, "rule": "start_doc_internal_acronym"})

    return {
        "ok": len(findings) == 0,
        "files_checked": checked,
        "source": source,
        "findings": findings,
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

    harness_py = repo_root / "harness" / "harness_files" / "harness.py"
    qs_harness_ver: Optional[str] = None
    h_ver: Optional[str] = None
    if qs_py.is_file() and harness_py.is_file():
        qs_harness_ver = _extract_string_constant(qs_py, "HARNESS_VERSION")
        h_ver = _extract_string_constant(harness_py, "HARNESS_VERSION")
        if qs_harness_ver and h_ver and qs_harness_ver != h_ver:
            issues.append(
                f"harness version mismatch: quickstart.HARNESS_VERSION={qs_harness_ver!r} != harness.HARNESS_VERSION={h_ver!r}"
            )

    return {
        "ok": len(issues) == 0,
        "package_version": pkg_ver,
        "quickstart_version": qs_ver,
        "harness_version": h_ver,
        "issues": issues,
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# (c1) Packaging manifest check (python/pyproject.toml covers all subpackages & JSON data)
# ---------------------------------------------------------------------------
def check_packaging_manifest(repo_root: Path) -> Dict[str, Any]:
    """Verify ``python/pyproject.toml`` includes all ``yasakani`` subpackages and JSON data files."""
    t0 = time.monotonic()
    py_root = repo_root / "python"
    toml_path = py_root / "pyproject.toml"
    pkg_dir = py_root / "yasakani"
    issues: List[str] = []
    declared_pkgs: List[str] = []
    declared_data: List[str] = []

    if not toml_path.is_file():
        issues.append("missing python/pyproject.toml")
    elif not pkg_dir.is_dir():
        issues.append("missing python/yasakani directory")
    else:
        raw = toml_path.read_text(encoding="utf-8", errors="replace")
        try:
            import tomllib  # Python 3.11+
            parsed = tomllib.loads(raw)
            st = (parsed.get("tool") or {}).get("setuptools") or {}
            declared_pkgs = [str(x) for x in (st.get("packages") or [])]
            pdata = st.get("package-data") or {}
            declared_data = [str(x) for x in (pdata.get("yasakani") or [])]
        except Exception:
            m_pkg = re.search(r"^\s*packages\s*=\s*\[([^\]]*)\]", raw, re.M)
            if m_pkg:
                declared_pkgs = re.findall(r'"([^"]+)"|\'([^\']+)\'', m_pkg.group(1))
                declared_pkgs = [a or b for a, b in declared_pkgs]
            m_dat = re.search(r"^\s*yasakani\s*=\s*\[([^\]]*)\]", raw, re.M)
            if m_dat:
                declared_data = re.findall(r'"([^"]+)"|\'([^\']+)\'', m_dat.group(1))
                declared_data = [a or b for a, b in declared_data]

        expected_pkgs = ["yasakani"]
        for init_py in sorted(pkg_dir.rglob("__init__.py")):
            rel_parts = init_py.parent.relative_to(py_root).parts
            if "__pycache__" in rel_parts:
                continue
            mod_name = ".".join(rel_parts)
            if mod_name not in expected_pkgs:
                expected_pkgs.append(mod_name)
        for ep in expected_pkgs:
            if ep not in declared_pkgs:
                issues.append(f"python/pyproject.toml missing package {ep!r} in [tool.setuptools].packages")

        expected_json = sorted(p.name for p in pkg_dir.glob("*.json") if p.is_file())
        for jf in expected_json:
            if jf not in declared_data and "*.json" not in declared_data:
                issues.append(f"python/pyproject.toml missing data file {jf!r} in [tool.setuptools.package-data].yasakani")

    return {
        "ok": len(issues) == 0,
        "packages": declared_pkgs,
        "package_data": declared_data,
        "issues": issues,
        "seconds": round(time.monotonic() - t0, 3),
    }


# ---------------------------------------------------------------------------
# (c2) Quickstart bundler drift & contract check (tools/build_quickstart.py --check)
# ---------------------------------------------------------------------------
def check_quickstart_bundle(repo_root: Path) -> Dict[str, Any]:
    """Verify ``quickstart/quickstart.py`` and ``quickstart/chat.html`` match ``quickstart_src/`` with zero drift."""
    t0 = time.monotonic()
    builder = repo_root / "tools" / "build_quickstart.py"
    if not builder.is_file():
        return {
            "ok": False,
            "qs_version": None,
            "outputs": {},
            "checks": {},
            "warnings": [],
            "errors": ["missing tools/build_quickstart.py"],
            "seconds": round(time.monotonic() - t0, 3),
        }

    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(builder),
        "--check",
        "--json",
        "--repo-root",
        str(repo_root),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=_cpu_env(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as ex:
        return {
            "ok": False,
            "qs_version": None,
            "outputs": {},
            "checks": {},
            "warnings": [],
            "errors": [f"failed to execute tools/build_quickstart.py: {ex}"],
            "seconds": round(time.monotonic() - t0, 3),
        }

    elapsed = round(time.monotonic() - t0, 3)
    raw_out = (proc.stdout or "").strip()
    try:
        data = json.loads(raw_out) if raw_out else {}
    except json.JSONDecodeError as ex:
        err_tail = ((proc.stderr or "") + "\n" + raw_out).strip()[-1000:]
        return {
            "ok": False,
            "qs_version": None,
            "outputs": {},
            "checks": {},
            "warnings": [],
            "errors": [f"invalid JSON from tools/build_quickstart.py (rc={proc.returncode}): {ex}; {err_tail}"],
            "returncode": proc.returncode,
            "seconds": elapsed,
        }

    if not isinstance(data, dict):
        return {
            "ok": False,
            "qs_version": None,
            "outputs": {},
            "checks": {},
            "warnings": [],
            "errors": [f"unexpected non-object JSON payload from tools/build_quickstart.py (rc={proc.returncode})"],
            "returncode": proc.returncode,
            "seconds": elapsed,
        }

    errors = list(data.get("errors") or [])
    warnings = list(data.get("warnings") or [])
    ok = bool(data.get("ok")) and proc.returncode == 0 and len(errors) == 0
    if not ok and not errors:
        err_tail = ((proc.stderr or "") + "\n" + raw_out).strip()[-1000:]
        errors.append(err_tail or f"tools/build_quickstart.py --check exited {proc.returncode}")

    return {
        "ok": ok,
        "qs_version": data.get("qs_version"),
        "outputs": data.get("outputs") or {},
        "checks": data.get("checks") or {},
        "warnings": warnings,
        "errors": errors,
        "returncode": proc.returncode,
        "seconds": elapsed,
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
    require_v2_abi: bool = False,
) -> Dict[str, Any]:
    """Execute the requested CI mode (``full``, ``fast``, or ``abi-only``) and return structured results."""
    for k, v in _CPU_ONLY_ENV.items():
        os.environ[k] = v

    t0 = time.monotonic()
    checks: Dict[str, Any] = {}

    if mode == "abi-only":
        checks["abi_parity"] = check_abi_parity(repo_root)
        checks["ink2_abi_parity"] = check_ink2_abi_parity(repo_root)
        checks["v2_abi_parity"] = check_v2_abi_parity(repo_root, require=require_v2_abi)
    elif mode in ("fast", "full"):
        checks["syntax"] = check_syntax(repo_root)
        checks["abi_parity"] = check_abi_parity(repo_root)
        checks["ink2_abi_parity"] = check_ink2_abi_parity(repo_root)
        checks["v2_abi_parity"] = check_v2_abi_parity(repo_root, require=require_v2_abi)
        checks["cleanroom"] = check_cleanroom_terms(repo_root)
        checks["version"] = check_version_consistency(repo_root)
        checks["packaging"] = check_packaging_manifest(repo_root)
        checks["quickstart_bundle"] = check_quickstart_bundle(repo_root)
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

    if "ink2_abi_parity" in checks:
        c = checks["ink2_abi_parity"]
        st = "PASS" if c["ok"] else "FAIL"
        m = c.get("main", {})
        d = c.get("drafter", {})
        detail = (
            f"main={m.get('header_exports', 0)}/{m.get('python_bindings', 0)}/{m.get('cpp_definitions', 0)} "
            f"drafter={d.get('header_exports', 0)}/{d.get('python_bindings', 0)}/{d.get('cpp_definitions', 0)} "
            f"issues={len(c['issues'])}"
        )
        print(f"  [ink2-abi] {st}  ({detail}, {c['seconds']}s)")
        for issue in c["issues"]:
            print(f"    - {issue}")

    if "v2_abi_parity" in checks:
        c = checks["v2_abi_parity"]
        if c.get("skipped"):
            print(f"  [v2-abi]   SKIP  ({c.get('reason', 'not present')}, {c['seconds']}s)")
        else:
            st = "PASS" if c["ok"] else "FAIL"
            detail = (
                f"v2={c.get('header_exports', 0)}/{c.get('python_bindings', 0)}/{c.get('cpp_definitions', 0)} "
                f"issues={len(c['issues'])}"
            )
            print(f"  [v2-abi]   {st}  ({detail}, {c['seconds']}s)")
            for issue in c["issues"]:
                print(f"    - {issue}")

    if "cleanroom" in checks:
        c = checks["cleanroom"]
        st = "PASS" if c["ok"] else "FAIL"
        print(
            f"  [cleanrm]  {st}  ({c['files_checked']} files [{c.get('source', 'walk')}], "
            f"{len(c['findings'])} findings, {c['seconds']}s)"
        )
        for item in c["findings"]:
            print(f"    - {item['file']}:{item['line']} ({item['rule']})")

    if "version" in checks:
        c = checks["version"]
        st = "PASS" if c["ok"] else "FAIL"
        print(
            f"  [version]  {st}  (pkg={c['package_version']} quickstart={c['quickstart_version']}, {c['seconds']}s)"
        )
        for issue in c["issues"]:
            print(f"    - {issue}")

    if "packaging" in checks:
        c = checks["packaging"]
        st = "PASS" if c["ok"] else "FAIL"
        print(
            f"  [pkg]      {st}  (packages={len(c.get('packages') or [])} data={len(c.get('package_data') or [])} issues={len(c['issues'])}, {c['seconds']}s)"
        )
        for issue in c["issues"]:
            print(f"    - {issue}")

    if "quickstart_bundle" in checks:
        c = checks["quickstart_bundle"]
        st = "PASS" if c["ok"] else "FAIL"
        ch = c.get("checks") or {}
        parity = ch.get("on_disk_parity") or {}
        parity_ok = sum(1 for v in parity.values() if v)
        parity_total = len(parity)
        node_str = "yes" if ch.get("node_checked") else "no"
        detail = (
            f"ver={c.get('qs_version') or '?'} "
            f"parity={parity_ok}/{parity_total} "
            f"node={node_str} "
            f"errors={len(c.get('errors') or [])}"
        )
        print(f"  [qs-bundle] {st}  ({detail}, {c['seconds']}s)")
        for warn in c.get("warnings") or []:
            print(f"    - WARN: {warn}")
        for err in c.get("errors") or []:
            print(f"    - {err}")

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
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="syntax + ABI parity + cleanroom + version + quickstart bundle + full unittest suite (default)",
    )
    mode_group.add_argument(
        "--fast",
        action="store_true",
        help="syntax + ABI parity + cleanroom + version + quickstart bundle + quick CPU unittest subset",
    )
    mode_group.add_argument("--abi-only", action="store_true", help="C99 ABI <-> Python ctypes parity check only")
    parser.add_argument("--require-v2-abi", action="store_true", help="fail if include/yskn_v2_abi.h is absent")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON report to stdout")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose unittest output")
    parser.add_argument("--repo-root", type=Path, default=None, help="override repository root path")
    args = parser.parse_args(argv)

    mode = "abi-only" if args.abi_only else ("fast" if args.fast else "full")
    root = args.repo_root.resolve() if args.repo_root is not None else default_repo_root()
    report = run_ci(root, mode=mode, json_mode=args.json, verbose=args.verbose, require_v2_abi=args.require_v2_abi)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
