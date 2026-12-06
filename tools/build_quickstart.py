# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Deterministic bundler and contract verifier for YASAKANI Quickstart.

Compiles modular author-time sources under ``quickstart_src/`` together with
``python/yasakani/models_catalog.json``, ``python/yasakani/inkling2.py``
(``FAST_AUTO_CAPS``), ``python/yasakani/harness_runtime.py``, and
``python/yasakani/qwen4_pack.py`` into the standalone distribution artifacts:

  - ``quickstart/quickstart.py``
  - ``quickstart/chat.html``

Usage:
  python -B -X utf8 tools/build_quickstart.py --write
  python -B -X utf8 tools/build_quickstart.py --check
  python -B -X utf8 tools/build_quickstart.py --check --json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

# Assembled from split fragments so this verifier script itself never trips cleanroom scans.
_CLEANROOM_BANNED_TERMS: Tuple[str, ...] = (
    "ka" + "sane",
    "ks" + "n6",
    "ten" + "bin",
    "shi" + "ori",
    "ju" + "roku",
    "co-authored-" + "by",
    "#" + "6",
    "pull/" + "6",
    "bf" + "cl",
    "gau" + "ge",
    "fix" + "105",
    "lane_" + "fix",
    "strong" + "est",
    "yskn-" + "kv1",
    "loop_" + "kv",
)

_FORBIDDEN_HTML_PATTERNS: Tuple[Tuple[str, bytes], ...] = (
    ("external <link>", rb"<link\b"),
    ("external <script src>", rb"<script\b[^>]*\bsrc\s*="),
    ("CSS @import", rb"@import\b"),
    ("innerHTML", rb"innerHTML"),
    ("outerHTML", rb"outerHTML"),
    ("insertAdjacentHTML", rb"insertAdjacentHTML"),
    ("document.write", rb"document\.write"),
    ("eval()", rb"\beval\s*\("),
    ("new Function", rb"new\s+Function"),
    ("<img tag", rb"<img\b"),
)

_OUTSIDE_URL_RE = re.compile(rb"^(?:[a-z][a-z0-9+.\-]*:)?//", re.I)
_ATTR_URL_RE = re.compile(rb"\b(?:src|href)\s*=\s*[\"']?\s*([^\s\"'>;]*)", re.I)
_CSS_URL_RE = re.compile(rb"url\(\s*[\"']?\s*([^)\"'\s]*)", re.I)
_INLINE_HANDLER_RE = re.compile(r"<[^>]+\son[a-z]+\s*=")
_LEFTOVER_MARKER_RE = re.compile(r"@(?:GENERATED|EMBEDDED|STYLE|SCRIPT)[A-Z0-9_]*@")


def _read_lf(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"UTF-8 BOM is forbidden in source file: {path}")
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_models_catalog_module(repo_root: Path):
    """Load ``python/yasakani/models_catalog.py`` without mutating ``sys.path`` or ``sys.modules['yasakani']``."""
    import importlib.util
    mc_path = (repo_root / "python" / "yasakani" / "models_catalog.py").resolve()
    spec = importlib.util.spec_from_file_location("_yskn_build_qs_models_catalog", str(mc_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_ink2_fast_auto_caps(repo_root: Path, fallback: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, int], ...]:
    """Read ``FAST_AUTO_CAPS`` directly from ``python/yasakani/inkling2.py`` AST (zero runtime side effects)."""
    ink2_path = repo_root / "python" / "yasakani" / "inkling2.py"
    if not ink2_path.is_file():
        return fallback
    tree = ast.parse(_read_lf(ink2_path), filename=str(ink2_path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "FAST_AUTO_CAPS":
                    val = ast.literal_eval(node.value)
                    return tuple((int(a), int(b)) for a, b in val)
    return fallback


def _py_repr_str_literal_block(var_name: str, source_text: str) -> str:
    """Format a multi-line Python string constant deterministically using adjacent string literals."""
    lines = source_text.splitlines(keepends=True)
    out = [f"{var_name} = ("]
    for ln in lines:
        out.append("    " + repr(ln))
    out.append(")")
    return "\n".join(out)


def _py_val(obj: Any) -> str:
    """Deterministic Python literal formatting for catalog projection values."""
    if isinstance(obj, str):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, dict):
        items = [f"{_py_val(k)}: {_py_val(v)}" for k, v in obj.items()]
        return "{" + ", ".join(items) + "}"
    if isinstance(obj, tuple):
        if len(obj) == 1:
            return f"({_py_val(obj[0])},)"
        return "(" + ", ".join(_py_val(x) for x in obj) + ")"
    if isinstance(obj, list):
        return "[" + ", ".join(_py_val(x) for x in obj) + "]"
    return repr(obj)


def _render_ink2_image_literal(ink2_image: Optional[Dict[str, Any]]) -> str:
    """Render ``INK2_IMAGE = {...}}`` matching test_quickstart_ink2_vision.py regex ``\\nINK2_IMAGE = (?:None|\\{.*?\\}\\})\\n``."""
    if ink2_image is None:
        return "INK2_IMAGE = None"
    rev = repr(str(ink2_image["revision"]))
    files = ink2_image["files"]
    file_entries = []
    for fname, pair in files.items():
        file_entries.append(f"{repr(fname)}: ({int(pair[0])}, {repr(str(pair[1]))})")
    body = ",\n                        ".join(file_entries)
    return (
        f'INK2_IMAGE = {{"revision": {rev},\n'
        f'              "files": {{{body}}}}}'
    )


def _render_quickstart_catalog(qp: Dict[str, Any], raw_cat: Dict[str, Any], ink2_caps: Tuple[Tuple[int, int], ...]) -> str:
    """Render the deterministic Python catalog block injected at ``# @GENERATED_CATALOG@``."""
    max_body_bytes = int(qp["MAX_BODY"])
    max_body_expr = "64 << 20" if max_body_bytes == (64 << 20) else str(max_body_bytes)
    q4_loop_bytes = int(qp["QWEN4_LOOP_BYTES"])
    q4_loop_size_mb = round(q4_loop_bytes / float(1 << 20), 1)
    linux_16gb_extra = int(raw_cat["families"]["qwen4"].get("linux_16gb_extra_margin_mib", 24))

    lines: List[str] = [
        f"MAX_BODY = {max_body_expr}",
        f"QWEN38_LOOP_MODELS = {_py_val(qp['QWEN38_LOOP_MODELS'])}",
        f"LOOP_REPO = {_py_val(qp['LOOP_REPO'])}",
        f"LOOP_VERSION = {_py_val(qp['LOOP_VERSION'])}",
        f"LOOP_FILE = {_py_val(qp['LOOP_FILE'])}",
        f"LOOP_META = {_py_val(qp['LOOP_META'])}",
        f"LOOP_SHA256 = {_py_val(qp['LOOP_SHA256'])}",
        f"LOOP_URL = {_py_val(qp['LOOP_URL'])}",
        f"LOOP_META_URL = {_py_val(qp['LOOP_META_URL'])}",
        f"QWEN4_LOOP_REPO_ID = {_py_val(qp['QWEN4_LOOP_REPO_ID'])}",
        f"QWEN4_LOOP_VERSION = {_py_val(qp['QWEN4_LOOP_VERSION'])}",
        f"QWEN4_LOOP_FILENAME = {_py_val(qp['QWEN4_LOOP_FILENAME'])}",
        f"QWEN4_LOOP_META_FILENAME = {_py_val(qp['QWEN4_LOOP_META_FILENAME'])}",
        f"QWEN4_LOOP_BYTES = {q4_loop_bytes}",
        f"QWEN4_LOOP_SIZE_MB = {q4_loop_size_mb!r}",
        f"QWEN4_LOOP_SHA256 = {_py_val(qp['QWEN4_LOOP_SHA256'])}",
        f"QWEN4_LOOP_LICENSE = {_py_val(qp['QWEN4_LOOP_LICENSE'])}",
        f"QWEN4_LOOP_DEFAULT_OMEGA = {float(qp['QWEN4_LOOP_DEFAULT_OMEGA'])!r}",
        f"QWEN4_LOOP_URL = {_py_val(qp['QWEN4_LOOP_URL'])}",
        f"QWEN4_LOOP_META_URL = {_py_val(qp['QWEN4_LOOP_META_URL'])}",
        "",
        "INK2_FOLDER_SIZES = {",
    ]
    for fn, sz in qp["INK2_FOLDER_SIZES"].items():
        lines.append(f"    {fn!r}: {int(sz)},")
    lines.append("}")
    lines.append(_render_ink2_image_literal(qp["INK2_IMAGE"]))
    lines.append(f"INK2_IMAGE_FILE = {_py_val(qp['INK2_IMAGE_FILE'])}")
    lines.extend([
        "",
        "",
        "def ink2_download_bytes(image=None):",
        '    """Bytes of a new download of the Inkling-2 Mini folder: INK2_FOLDER_SIZES, with the files of ``image`` (INK2_IMAGE) added or',
        '    in place of the old ones."""',
        "    sizes = dict(INK2_FOLDER_SIZES)",
        '    for name, (size, _sha) in ((image or {}).get("files") or {}).items():',
        "        sizes[name] = size",
        "    return sum(sizes.values())",
        "",
        "",
        f"QWEN4_ARCH = {_py_val(qp['QWEN4_ARCH'])}",
        f"QWEN4_HF_REPO = {_py_val(qp['QWEN4_HF_REPO'])}",
        f"QWEN4_ADDON_FILES = {_py_val(qp['QWEN4_ADDON_FILES'])}",
        'QWEN4_CONTAINER_MAGICS = (b"YQK4", b"YQ4\\x00")',
        'QWEN4_DFLASH2_MAGIC = b"YQD2"',
        'QWEN4_VISION_MAGIC = b"YQV4"',
        "QWEN4_LEGACY_V1_HF_FILES = {",
    ])
    for fn, pair in qp["QWEN4_LEGACY_V1_HF_FILES"].items():
        lines.append(f"    {fn!r}: ({int(pair[0])}, {str(pair[1])!r}),")
    lines.append("}")
    lines.append("QWEN4_HF_FILES = {")
    for fn, pair in qp["QWEN4_HF_FILES"].items():
        if fn in qp["QWEN4_LEGACY_V1_HF_FILES"]:
            continue
        lines.append(f"    {fn!r}: ({int(pair[0])}, {str(pair[1])!r}),")
    lines.append("}")
    lines.append("QWEN4_HF_FILES.update(QWEN4_LEGACY_V1_HF_FILES)")
    lines.extend([
        f"QWEN4_SHARED_BASE_FILES = {_py_val(qp['QWEN4_SHARED_BASE_FILES'])}",
        f"QWEN4_LARGE_SHARED_FILES = {_py_val(qp['QWEN4_LARGE_SHARED_FILES'])}",
        "QWEN4_SHARED_ALL_FILES = QWEN4_SHARED_BASE_FILES + QWEN4_LARGE_SHARED_FILES",
        f"QWEN4_MODEL_ORDER = {_py_val(qp['QWEN4_MODEL_ORDER'])}",
        "QWEN4_LOOP_MODELS = QWEN4_MODEL_ORDER",
        "LOOP_MODELS = QWEN38_LOOP_MODELS + QWEN4_LOOP_MODELS",
        f"QWEN4_MODEL_TO_PROFILE = {_py_val(qp['QWEN4_MODEL_TO_PROFILE'])}",
        "QWEN4_PROFILE_TO_MODEL = {v: k for k, v in QWEN4_MODEL_TO_PROFILE.items()}",
        "",
        "MODELS = {",
    ])

    ink2_base_rev = str(raw_cat["inkling2_assets"]["base_revision"])
    for k, m in qp["MODELS"].items():
        if k == "inkling2":
            lines.append(
                '    "inkling2": {"repo": %r,\n'
                '                 "revision": (INK2_IMAGE or {}).get("revision") or %r,\n'
                '                 "need_gb": %d, "get_gb": "%%.1f" %% (ink2_download_bytes(INK2_IMAGE) / 1e9), "model_id": %r},'
                % (m["repo"], ink2_base_rev, int(m["need_gb"]), m["model_id"])
            )
        else:
            lines.append(f"    {_py_val(k)}: {_py_val(m)},")
    lines.append("}")
    lines.append(f"MODEL_ORDER = {_py_val(qp['MODEL_ORDER'])}")
    lines.append("MODEL_KEYS = {str(i + 1): name for i, name in enumerate(MODEL_ORDER)}")
    lines.append("MODEL_FILE_GB = {")
    for k, v in qp["MODEL_FILE_GB"].items():
        if k == "inkling2":
            lines.append('    "inkling2": MODELS["inkling2"]["get_gb"],')
        else:
            lines.append(f"    {k!r}: {v!r},")
    lines.append("}")

    lines.extend([
        f"COMPACT_MIN_TOTAL_MIB = {int(qp['COMPACT_MIN_TOTAL_MIB'])}",
        f"MIN_TOTAL_MIB = {int(qp['MIN_TOTAL_MIB'])}",
        f"QUALITY_MIN_TOTAL_MIB = {int(qp['QUALITY_MIN_TOTAL_MIB'])}",
        f"FULL_CONTEXT_MIN_TOTAL_MIB = {int(qp['FULL_CONTEXT_MIN_TOTAL_MIB'])}",
        f"KV_BYTES_PER_TOKEN = {int(qp['KV_BYTES_PER_TOKEN'])}",
        f"KV5_BYTES_PER_TOKEN = {int(qp['KV5_BYTES_PER_TOKEN'])}",
        f"CONTEXT_STEP = {int(qp['CONTEXT_STEP'])}",
        f"MIN_CONTEXT = {int(qp['MIN_CONTEXT'])}",
        f"HEAD_OFF_BELOW = {int(qp['HEAD_OFF_BELOW'])}",
        f"MARGIN_MIB = {int(qp['MARGIN_MIB'])}",
        f"FULL_CONTEXT = {int(qp['FULL_CONTEXT'])}",
        f"TIGHT_OVERHEAD_MIB = {int(qp['TIGHT_OVERHEAD_MIB'])}",
        f"MODEL_BYTES = {_py_val(qp['MODEL_BYTES'])}",
        f"OVERHEAD_MIB = {_py_val(qp['OVERHEAD_MIB'])}",
        f"INK2_FILES_BYTES = {_py_val(qp['INK2_FILES_BYTES'])}",
        f"INK2_BYTES_PER_POSITION = {int(qp['INK2_BYTES_PER_POSITION'])}",
        f"INK2_ROLLBACK_MIB = {float(qp['INK2_ROLLBACK_MIB'])!r}",
        f"INK2_OVERHEAD_MIB = {int(qp['INK2_OVERHEAD_MIB'])}",
        f"INK2_FAST_BYTES_PER_POSITION = {int(qp['INK2_FAST_BYTES_PER_POSITION'])}",
        f"INK2_FAST_OVERHEAD_MIB = {int(qp['INK2_FAST_OVERHEAD_MIB'])}",
        f"INK2_DEFAULT_CONTEXT = {int(qp['INK2_DEFAULT_CONTEXT'])}",
        f"INK2_CONTEXT_STEP = {int(qp['INK2_CONTEXT_STEP'])}",
        f"INK2_MIN_CONTEXT = {int(qp['INK2_MIN_CONTEXT'])}",
        f"INK2_VISION_WEIGHTS_BYTES = {int(qp['INK2_VISION_WEIGHTS_BYTES'])}",
        f"INK2_VISION_SCRATCH_BYTES = {int(qp['INK2_VISION_SCRATCH_BYTES'])}",
        f"INK2_VISION_SCRATCH_BYTES_PER_TOKEN = {int(qp['INK2_VISION_SCRATCH_BYTES_PER_TOKEN'])}",
        f"INK2_VISION_FEATURE_BYTES_PER_ROW = {int(qp['INK2_VISION_FEATURE_BYTES_PER_ROW'])}",
        f"INK2_VISION_IMAGE_TOKENS = {int(qp['INK2_VISION_IMAGE_TOKENS'])}",
        f"INK2_VISION_REQUEST_FACTOR = {int(qp['INK2_VISION_REQUEST_FACTOR'])}",
        f"INK2_FAST_AUTO_CAPS = {_py_val(ink2_caps)}",
        f"GEMMA4_FILES_BYTES = {_py_val(qp['GEMMA4_FILES_BYTES'])}",
        f"GEMMA4_KV_BYTES_PER_TOKEN = {int(qp['GEMMA4_KV_BYTES_PER_TOKEN'])}",
        f"GEMMA4_OVERHEAD_MIB = {int(qp['GEMMA4_OVERHEAD_MIB'])}",
        f"GEMMA4_DEFAULT_CONTEXT = {int(qp['GEMMA4_DEFAULT_CONTEXT'])}",
        "QWEN4_PROFILES = {",
    ])
    for pk, pv in qp["QWEN4_PROFILES"].items():
        lines.append(f"    {pk!r}: {_py_val(pv)},")
    lines.append("}")
    lines.extend([
        f"QWEN4_PROFILE_ORDER = {_py_val(qp['QWEN4_PROFILE_ORDER'])}",
        f"QWEN4_ROTG4_BYTES_PER_TOKEN = {int(qp['QWEN4_ROTG4_BYTES_PER_TOKEN'])}",
        f"QWEN4_BF16_BYTES_PER_TOKEN = {int(qp['QWEN4_BF16_BYTES_PER_TOKEN'])}",
        f"QWEN4_FIXED_STATE_MIB = {float(qp['QWEN4_FIXED_STATE_MIB'])!r}",
        f"QWEN4_ROTG4_SIDECAR_MIB = {float(qp['QWEN4_ROTG4_SIDECAR_MIB'])!r}",
        f"QWEN4_OVERHEAD_MIB = {int(qp['QWEN4_OVERHEAD_MIB'])}",
        f"QWEN4_TIGHT_16GB_OVERHEAD_MIB = {int(qp['QWEN4_TIGHT_16GB_OVERHEAD_MIB'])}",
        f"QWEN4_TIGHT_16GB_MARGIN_MIB = {int(qp['QWEN4_TIGHT_16GB_MARGIN_MIB'])}",
        f"QWEN4_LINUX_16GB_EXTRA_MARGIN_MIB = {linux_16gb_extra}",
        f"QWEN4_TIGHT_12GB_OVERHEAD_MIB = {int(qp['QWEN4_TIGHT_12GB_OVERHEAD_MIB'])}",
        f"QWEN4_TIGHT_12GB_MARGIN_MIB = {int(qp['QWEN4_TIGHT_12GB_MARGIN_MIB'])}",
        f"QWEN4_AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB = {int(qp['QWEN4_AUTO_DRAFT_TIGHT_MAX_TOTAL_MIB'])}",
        f"QWEN4_AUTO_DRAFT_16GB_CUSHION_MIB = {int(qp['QWEN4_AUTO_DRAFT_16GB_CUSHION_MIB'])}",
        f"QWEN4_MIN_CONTEXT = {int(qp['QWEN4_MIN_CONTEXT'])}",
        f"QWEN4_CONTEXT_STEP = {int(qp['QWEN4_CONTEXT_STEP'])}",
        f"QWEN4_PLE_FP8_GIB = {float(qp['QWEN4_PLE_FP8_GIB'])!r}",
        f"QWEN4_PLE_Q4_GIB = {float(qp['QWEN4_PLE_Q4_GIB'])!r}",
        f"QWEN4_PLE_MMAP_GIB = {float(qp['QWEN4_PLE_MMAP_GIB'])!r}",
        f"QWEN4_PLE_FP8_MIN_AVAIL_GIB = {float(qp['QWEN4_PLE_FP8_MIN_AVAIL_GIB'])!r}",
        f"QWEN4_PLE_Q4_MIN_AVAIL_GIB = {float(qp['QWEN4_PLE_Q4_MIN_AVAIL_GIB'])!r}",
        f"QWEN4_DFLASH2_GIB = {float(qp['QWEN4_DFLASH2_GIB'])!r}",
        f"QWEN4_VISION_Q8_DISK_GIB = {float(qp['QWEN4_VISION_Q8_DISK_GIB'])!r}",
        f"QWEN4_VISION_Q8_GIB = {float(qp['QWEN4_VISION_Q8_GIB'])!r}",
        f"QWEN4_CONTEXT_TIERS = {_py_val(qp['QWEN4_CONTEXT_TIERS'])}",
        f"MIN_DRIVER = {int(qp['MIN_DRIVER'])}",
        f"MIN_CUDA_DRIVER_API = {int(qp['MIN_CUDA_DRIVER_API'])}",
    ])
    return "\n".join(lines)


def _render_t_models(t_models: Dict[str, Dict[str, str]]) -> str:
    lines: List[str] = []
    for k, pair in t_models.items():
        ja = json.dumps(pair["ja"], ensure_ascii=False)
        en = json.dumps(pair["en"], ensure_ascii=False)
        lines.append(f'    "{k}": {{"ja": {ja}, "en": {en}}},')
    return "\n".join(lines)


def _js_single_quote(text: str) -> str:
    return "'" + text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n") + "'"


def _render_chat_text_models(mapping: Dict[str, str]) -> str:
    lines: List[str] = []
    for k, v in mapping.items():
        lines.append(f"    {k}: {_js_single_quote(v)},")
    return "\n".join(lines)


def _render_chat_catalog(cp: Dict[str, Any]) -> str:
    q4_lines = ["const QWEN4_I18N = {"]
    for k, (nk, dk) in cp["QWEN4_I18N"].items():
        q4_lines.append(f"  {_js_single_quote(k)}: [{_js_single_quote(nk)}, {_js_single_quote(dk)}],")
    q4_lines.append("};")

    known_lines = ["const KNOWN = {"]
    for k, v in cp["KNOWN"].items():
        key_repr = k if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k) else _js_single_quote(k)
        known_lines.append(f"  {key_repr}: {int(v)},")
    known_lines.append("};")
    return "\n".join(q4_lines + known_lines)


def _render_chat_limits(cp: Dict[str, Any]) -> str:
    body_max = int(cp["BODY_MAX"])
    body_expr = "64 * 1024 * 1024" if body_max == (64 * 1024 * 1024) else str(body_max)
    return f"const IMG_MAX = 11 * 1024 * 1024, IMG_COUNT = 4, BODY_MAX = {body_expr};"


def _compute_sources_sha256(repo_root: Path, rel_paths: Sequence[str], extra_blobs: Sequence[Tuple[str, bytes]] = ()) -> str:
    h = hashlib.sha256()
    for rel in sorted(set(rel_paths)):
        norm_rel = rel.replace("\\", "/")
        content = _read_lf(repo_root / norm_rel).encode("utf-8")
        h.update(norm_rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(content)
        h.update(b"\x00")
    for label, blob in sorted(extra_blobs):
        h.update(label.encode("utf-8"))
        h.update(b"\x00")
        h.update(blob)
        h.update(b"\x00")
    return h.hexdigest()


def build_all(repo_root: Path = DEFAULT_REPO_ROOT) -> Dict[str, Any]:
    """Deterministically build ``quickstart/quickstart.py`` and ``quickstart/chat.html`` in memory."""
    repo_root = Path(repo_root).resolve()
    manifest_rel = "quickstart_src/manifest.json"
    manifest = json.loads(_read_lf(repo_root / manifest_rel))
    mc = _load_models_catalog_module(repo_root)
    raw_cat = mc.load_catalog()
    qp = mc.build_quickstart_projection()
    cp = mc.build_chat_html_projection()
    ink2_caps = _read_ink2_fast_auto_caps(repo_root, qp["INK2_FAST_AUTO_CAPS"])

    # ---- 1. Build quickstart/quickstart.py ----
    py_cfg = manifest["targets"]["quickstart_py"]
    py_parts: List[str] = list(py_cfg["parts"])
    emb_map: Dict[str, str] = dict(py_cfg["embedded_modules"])
    py_source_rels = [manifest_rel, "python/yasakani/models_catalog.json"] + py_parts + list(emb_map.values())
    py_sources_sha = _compute_sources_sha256(
        repo_root,
        py_source_rels,
        extra_blobs=[("inkling2.FAST_AUTO_CAPS", repr(ink2_caps).encode("utf-8"))],
    )

    emb_blocks: Dict[str, str] = {}
    for marker, rel in emb_map.items():
        var_name = (
            "_EMBEDDED_QWEN4_PACK_SOURCE"
            if "QWEN4_PACK" in marker
            else "_EMBEDDED_HARNESS_RUNTIME_SOURCE"
        )
        emb_blocks[marker] = _py_repr_str_literal_block(var_name, _read_lf(repo_root / rel))

    cat_block = _render_quickstart_catalog(qp, raw_cat, ink2_caps)
    t_models_block = _render_t_models(qp["T_MODELS"])

    assembled_py_chunks: List[str] = []
    for idx, rel in enumerate(py_parts):
        part_text = _read_lf(repo_root / rel)
        if idx == 0 and part_text.startswith("# -*- coding: utf-8 -*-\n"):
            part_text = part_text[len("# -*- coding: utf-8 -*-\n"):]
        if "# @GENERATED_CATALOG@" in part_text:
            part_text = part_text.replace("# @GENERATED_CATALOG@", cat_block, 1)
        if "    # @GENERATED_T_MODELS@" in part_text:
            part_text = part_text.replace("    # @GENERATED_T_MODELS@", t_models_block, 1)
        for marker, block in emb_blocks.items():
            comment_marker = f"# {marker}"
            if comment_marker in part_text:
                part_text = part_text.replace(comment_marker, block, 1)
        assembled_py_chunks.append(part_text.rstrip("\n") + "\n")

    py_header = (
        "# -*- coding: utf-8 -*-\n"
        f"# DO NOT EDIT DIRECTLY — generated by tools/build_quickstart.py (sources sha256: {py_sources_sha})\n"
    )
    quickstart_py_text = py_header + "\n".join(assembled_py_chunks)
    if not quickstart_py_text.endswith("\n"):
        quickstart_py_text += "\n"

    # ---- 2. Build quickstart/chat.html ----
    web_cfg = manifest["targets"]["chat_html"]
    tpl_rel: str = web_cfg["template"]
    css_rels: List[str] = list(web_cfg["css"])
    js_rels: List[str] = list(web_cfg["js"])
    html_source_rels = [manifest_rel, "python/yasakani/models_catalog.json", tpl_rel] + css_rels + js_rels
    html_sources_sha = _compute_sources_sha256(repo_root, html_source_rels)

    css_text = "\n".join(_read_lf(repo_root / rel).rstrip("\n") for rel in css_rels)
    js_parts: List[str] = []
    chat_text_ja = _render_chat_text_models(cp["TEXT_MODELS"]["ja"])
    chat_text_en = _render_chat_text_models(cp["TEXT_MODELS"]["en"])
    chat_cat_js = _render_chat_catalog(cp)
    chat_lim_js = _render_chat_limits(cp)
    for rel in js_rels:
        js_chunk = _read_lf(repo_root / rel)
        if "    /* @GENERATED_CHAT_TEXT_JA@ */" in js_chunk:
            js_chunk = js_chunk.replace("    /* @GENERATED_CHAT_TEXT_JA@ */", chat_text_ja, 1)
        if "    /* @GENERATED_CHAT_TEXT_EN@ */" in js_chunk:
            js_chunk = js_chunk.replace("    /* @GENERATED_CHAT_TEXT_EN@ */", chat_text_en, 1)
        if "/* @GENERATED_CHAT_CATALOG@ */" in js_chunk:
            js_chunk = js_chunk.replace("/* @GENERATED_CHAT_CATALOG@ */", chat_cat_js, 1)
        if "/* @GENERATED_CHAT_LIMITS@ */" in js_chunk:
            js_chunk = js_chunk.replace("/* @GENERATED_CHAT_LIMITS@ */", chat_lim_js, 1)
        js_parts.append(js_chunk.rstrip("\n"))
    js_text = "\n".join(js_parts)

    tpl_text = _read_lf(repo_root / tpl_rel)
    if tpl_text.startswith("<!doctype html>\n"):
        tpl_body = tpl_text[len("<!doctype html>\n"):]
    else:
        tpl_body = tpl_text
    if "@STYLE@" not in tpl_body or "@SCRIPT@" not in tpl_body:
        raise ValueError("template.html must contain @STYLE@ and @SCRIPT@ placeholders")
    chat_html_text = (
        "<!doctype html>\n"
        f"<!-- DO NOT EDIT DIRECTLY — generated by tools/build_quickstart.py (sources sha256: {html_sources_sha}) -->\n"
        + tpl_body.replace("@STYLE@", css_text, 1).replace("@SCRIPT@", js_text, 1)
    )
    if not chat_html_text.endswith("\n"):
        chat_html_text += "\n"

    return {
        "manifest": manifest,
        "catalog_qp": qp,
        "catalog_cp": cp,
        "quickstart_py": {
            "rel_path": py_cfg["output"],
            "text": quickstart_py_text,
            "bytes": quickstart_py_text.encode("utf-8"),
            "sha256": _sha256_bytes(quickstart_py_text.encode("utf-8")),
            "sources_sha256": py_sources_sha,
        },
        "chat_html": {
            "rel_path": web_cfg["output"],
            "text": chat_html_text,
            "bytes": chat_html_text.encode("utf-8"),
            "sha256": _sha256_bytes(chat_html_text.encode("utf-8")),
            "sources_sha256": html_sources_sha,
        },
    }


def verify_all(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    built: Optional[Dict[str, Any]] = None,
    check_on_disk_parity: bool = True,
) -> Dict[str, Any]:
    """Verify all 7 quickstart bundler invariants. Returns structured report dict."""
    repo_root = Path(repo_root).resolve()
    if built is None:
        built = build_all(repo_root)
    built_second = build_all(repo_root)

    manifest = built["manifest"]
    qp = built["catalog_qp"]
    qs_py_info = built["quickstart_py"]
    html_info = built["chat_html"]
    qs_py_text: str = qs_py_info["text"]
    qs_py_bytes: bytes = qs_py_info["bytes"]
    html_text: str = html_info["text"]
    html_bytes: bytes = html_info["bytes"]

    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. START_FILES 6-file contract & quickstart/ directory cleanliness
    expected_start = tuple(manifest["start_files"])
    expected_dir_files = sorted(manifest["quickstart_dir_files"])
    if expected_start != ("LICENSE", "README.txt", "START.cmd", "chat.html", "lookahead_check.py", "quickstart.py"):
        errors.append(f"START_FILES manifest mismatch: {expected_start!r}")
    qs_dir = repo_root / "quickstart"
    if not qs_dir.is_dir():
        errors.append("quickstart/ directory missing")
        actual_dir_files: List[str] = []
        extra_dirs: List[str] = []
    else:
        actual_dir_files = sorted(p.name for p in qs_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        extra_dirs = sorted(p.name for p in qs_dir.iterdir() if p.is_dir() and p.name != "__pycache__")
        if actual_dir_files != expected_dir_files:
            errors.append(f"quickstart/ files mismatch: actual={actual_dir_files} expected={expected_dir_files}")
        if extra_dirs:
            errors.append(f"unexpected subdirectories inside quickstart/: {extra_dirs}")
        if (qs_dir / "START.sh").exists():
            errors.append("START.sh must live at repo root, not inside quickstart/")

    # Parse quickstart.py AST & verify START_FILES / QS_VERSION / PAGE_CSP / syntax
    qs_version: Optional[str] = None
    qs_start_files: Optional[Tuple[str, ...]] = None
    qs_page_csp: Optional[str] = None
    try:
        tree = ast.parse(qs_py_text, filename="quickstart/quickstart.py")
        compile(tree, "quickstart/quickstart.py", "exec")
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        if tgt.id == "QS_VERSION":
                            qs_version = ast.literal_eval(node.value)
                        elif tgt.id == "START_FILES":
                            qs_start_files = tuple(ast.literal_eval(node.value))
                        elif tgt.id == "PAGE_CSP":
                            qs_page_csp = ast.literal_eval(node.value)
    except SyntaxError as ex:
        errors.append(f"quickstart.py syntax error: {ex}")

    if qs_start_files != expected_start:
        errors.append(f"quickstart.py START_FILES={qs_start_files!r} != {expected_start!r}")
    if qs_page_csp != manifest["page_csp"]:
        errors.append("quickstart.py PAGE_CSP does not match manifest page_csp")
    checks["start_files_contract"] = (
        qs_start_files == expected_start and actual_dir_files == expected_dir_files and not extra_dirs
    )

    # 2. Size limits (each <= 4 MiB, warn > 3.2 MiB, total ZIP <= 16 MiB)
    max_file = int(manifest["limits"]["max_start_file_bytes"])
    warn_file = int(manifest["limits"]["warn_start_file_bytes"])
    max_zip = int(manifest["limits"]["max_start_zip_bytes"])
    file_sizes: Dict[str, int] = {}
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in expected_start:
            if name == "quickstart.py":
                blob = qs_py_bytes
            elif name == "chat.html":
                blob = html_bytes
            elif name == "LICENSE":
                p = repo_root / "LICENSE"
                blob = p.read_bytes() if p.is_file() else b""
            else:
                p = qs_dir / name
                blob = p.read_bytes() if p.is_file() else b""
            sz = len(blob)
            file_sizes[name] = sz
            if sz == 0:
                errors.append(f"START_FILES member missing or empty: {name}")
            if sz > max_file:
                errors.append(f"START_FILES member exceeds 4 MiB limit ({sz} > {max_file}): {name}")
            elif sz > warn_file:
                warnings.append(f"START_FILES member exceeds 80% warning threshold ({sz} > {warn_file}): {name}")
            zf.writestr(name, blob)
    zip_bytes = len(zip_buf.getvalue())
    uncompressed_total = sum(file_sizes.values())
    if zip_bytes > max_zip or uncompressed_total > max_zip:
        errors.append(
            f"START_FILES ZIP/total exceeds 16 MiB limit (zip={zip_bytes}, uncompressed={uncompressed_total}, limit={max_zip})"
        )
    checks["sizes"] = {
        "files": file_sizes,
        "uncompressed_total_bytes": uncompressed_total,
        "zip_estimate_bytes": zip_bytes,
        "max_file_bytes": max_file,
        "max_zip_bytes": max_zip,
    }

    # 3. Deterministic LF / UTF-8 / no leftover placeholders / 2-pass SHA parity
    for label, text, raw in (("quickstart.py", qs_py_text, qs_py_bytes), ("chat.html", html_text, html_bytes)):
        if b"\r" in raw:
            errors.append(f"{label} contains CR (\\r) line endings; LF required")
        if raw.startswith(b"\xef\xbb\xbf"):
            errors.append(f"{label} contains UTF-8 BOM")
        leftover = _LEFTOVER_MARKER_RE.findall(text)
        if leftover:
            errors.append(f"{label} contains unexpanded placeholder markers: {sorted(set(leftover))}")
    if qs_py_info["sha256"] != built_second["quickstart_py"]["sha256"]:
        errors.append("quickstart.py build is non-deterministic across consecutive passes")
    if html_info["sha256"] != built_second["chat_html"]["sha256"]:
        errors.append("chat.html build is non-deterministic across consecutive passes")
    checks["deterministic"] = (
        qs_py_info["sha256"] == built_second["quickstart_py"]["sha256"]
        and html_info["sha256"] == built_second["chat_html"]["sha256"]
    )

    # 4. Zero-CDN, CSP, single <script>, balanced tags, static $('id'), node --check, TEXT.ja == TEXT.en
    for label, pat in _FORBIDDEN_HTML_PATTERNS:
        if re.search(pat, html_bytes, re.I if b"<" in pat or b"@" in pat else 0):
            errors.append(f"chat.html matched forbidden pattern: {label}")
    for m in _ATTR_URL_RE.finditer(html_bytes):
        if _OUTSIDE_URL_RE.match(m.group(1)):
            errors.append(f"chat.html contains external URL attribute: {m.group(0)!r}")
    for m in _CSS_URL_RE.finditer(html_bytes):
        if _OUTSIDE_URL_RE.match(m.group(1)):
            errors.append(f"chat.html contains external CSS url(): {m.group(0)!r}")
    if _INLINE_HANDLER_RE.search(html_text):
        errors.append("chat.html contains inline on*= event handler")

    scripts = re.findall(r"<script>(.*?)</script>", html_text, re.S)
    if len(scripts) != 1:
        errors.append(f"chat.html must have exactly 1 <script> block, found {len(scripts)}")
    for tag in ("section", "aside", "header", "nav", "style", "script"):
        opens = len(re.findall(r"<%s\b" % tag, html_text))
        closes = len(re.findall(r"</%s>" % tag, html_text))
        if opens != closes:
            errors.append(f"chat.html unbalanced <{tag}>: {opens} opens vs {closes} closes")

    node_checked = False
    if len(scripts) == 1:
        script = scripts[0]
        html_markup = html_text.split("<script>", 1)[0]
        static_ids = set(re.findall(r'id="([^"]+)"', html_markup))
        id_refs = set(re.findall(r"\$\(['\"]([A-Za-z0-9_-]+)['\"]\)", script))
        missing_ids = sorted(id_refs - static_ids)
        if missing_ids:
            errors.append(f"chat.html script references missing DOM ids: {missing_ids}")

        calc_m = re.search(r"function safeCalc\(expr\) \{.*?\n\}", script, re.S)
        layer_m = re.search(r"function loopLayers\(T\) \{[^\n]+\}", script)
        text_m = re.search(r"const CSV = [^\n]+\nconst TEXT = \{.*?\n\};", script, re.S)
        if not calc_m:
            errors.append("chat.html missing regex-extractable `function safeCalc(expr)`")
        if not layer_m:
            errors.append("chat.html missing regex-extractable `function loopLayers(T)`")
        if not text_m:
            errors.append("chat.html missing regex-extractable `const CSV ... const TEXT = {...};`")

        node = shutil.which("node")
        if node and calc_m and layer_m and text_m:
            with tempfile.TemporaryDirectory(prefix="yskn_bq_js_") as td:
                js_path = Path(td) / "page.js"
                js_path.write_text(script, encoding="utf-8", newline="\n")
                r = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True, timeout=30)
                if r.returncode != 0:
                    errors.append(f"node --check failed: {r.stderr.strip()}")
                else:
                    node_checked = True
                harness = "\n".join([
                    text_m.group(0),
                    "const ja = Object.keys(TEXT.ja).sort();",
                    "const en = Object.keys(TEXT.en).sort();",
                    "console.log(JSON.stringify({",
                    "  onlyJa: ja.filter(k => !en.includes(k)),",
                    "  onlyEn: en.filter(k => !ja.includes(k)),",
                    "  count: ja.length",
                    "}));",
                ])
                h_path = Path(td) / "check_keys.js"
                h_path.write_text(harness, encoding="utf-8", newline="\n")
                r2 = subprocess.run([node, str(h_path)], capture_output=True, text=True, timeout=30)
                if r2.returncode != 0:
                    errors.append(f"TEXT.ja/en node verification failed: {r2.stderr.strip()}")
                else:
                    info = json.loads(r2.stdout)
                    if info["onlyJa"] or info["onlyEn"]:
                        errors.append(f"TEXT.ja vs TEXT.en key mismatch: onlyJa={info['onlyJa']} onlyEn={info['onlyEn']}")
                    checks["text_i18n_keys"] = info["count"]
    checks["node_checked"] = node_checked

    # 5. Update & rollback markers + Inkling-2 switch markers
    if not qs_version:
        errors.append("QS_VERSION not found in quickstart.py")
    else:
        ver_marker = ('QS_VERSION = "%s"' % qs_version).encode("ascii")
        if ver_marker not in qs_py_bytes:
            errors.append(f"quickstart.py missing literal version marker {ver_marker!r}")
    for m_key in qp["MODEL_ORDER"]:
        mk_bytes = ('"m_%s"' % m_key).encode("utf-8")
        if mk_bytes not in qs_py_bytes:
            errors.append(f"quickstart.py missing literal rollback marker {mk_bytes!r}")
    ink2_img_hits = re.findall(r"\nINK2_IMAGE = (?:None|\{.*?\}\})\n", qs_py_text, re.S)
    eng_img_hits = re.findall(r"\nENGINE_IMAGE = (?:True|False)\n", qs_py_text)
    if len(ink2_img_hits) != 1:
        errors.append(f"quickstart.py must contain exactly 1 INK2_IMAGE literal assignment, found {len(ink2_img_hits)}")
    if len(eng_img_hits) != 1:
        errors.append(f"quickstart.py must contain exactly 1 ENGINE_IMAGE literal assignment, found {len(eng_img_hits)}")
    if '\nENGINE_EXTRAS = "vision"\n' not in qs_py_text:
        errors.append('quickstart.py missing literal ENGINE_EXTRAS = "vision"')

    # 6. Cleanroom term check across generated outputs and quickstart_src/**
    cleanroom_hits: List[str] = []
    scan_items: List[Tuple[str, str]] = [
        ("quickstart/quickstart.py", qs_py_text),
        ("quickstart/chat.html", html_text),
    ]
    qs_src_dir = repo_root / "quickstart_src"
    if qs_src_dir.is_dir():
        for p in sorted(qs_src_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(repo_root).as_posix()
                scan_items.append((rel, _read_lf(p)))
    for rel, text in scan_items:
        low = text.lower()
        for term in _CLEANROOM_BANNED_TERMS:
            if term in low:
                cleanroom_hits.append(f"{rel}: contains forbidden term")
    if cleanroom_hits:
        errors.extend(cleanroom_hits)
    checks["cleanroom_ok"] = not cleanroom_hits

    # 7. On-disk parity check (--check)
    # Note: `release.py build --stamp` intentionally stamps ONLY the single
    # `ENGINE_SHA256 = "<64 hex>"` line in quickstart/quickstart.py after
    # assembling the engine ZIP; allow that exact 1-line 64-hex stamp while
    # still flagging any other single-byte drift.
    _stamp_re = re.compile(rb'^ENGINE_SHA256 = "[0-9a-f]{64}"(?=\r?$)', re.M)
    parity: Dict[str, bool] = {}
    if check_on_disk_parity:
        for key, info in (("quickstart.py", qs_py_info), ("chat.html", html_info)):
            disk_path = repo_root / info["rel_path"]
            if not disk_path.is_file():
                parity[key] = False
                errors.append(f"generated file missing on disk: {info['rel_path']}")
                continue
            disk_bytes = disk_path.read_bytes()
            same = disk_bytes == info["bytes"]
            if not same and key == "quickstart.py":
                if len(_stamp_re.findall(disk_bytes)) == 1 and len(_stamp_re.findall(info["bytes"])) == 1:
                    norm_disk = _stamp_re.sub(b'ENGINE_SHA256 = "<STAMP>"', disk_bytes, count=1)
                    norm_exp = _stamp_re.sub(b'ENGINE_SHA256 = "<STAMP>"', info["bytes"], count=1)
                    same = norm_disk == norm_exp
            parity[key] = same
            if not same:
                errors.append(
                    f"drift detected in {info['rel_path']} (disk sha256={_sha256_bytes(disk_bytes)[:12]} "
                    f"!= expected={info['sha256'][:12]}); run `python -B -X utf8 tools/build_quickstart.py --write`"
                )
    checks["on_disk_parity"] = parity

    return {
        "ok": len(errors) == 0,
        "qs_version": qs_version,
        "outputs": {
            "quickstart.py": {
                "path": qs_py_info["rel_path"],
                "size_bytes": len(qs_py_bytes),
                "sha256": qs_py_info["sha256"],
                "sources_sha256": qs_py_info["sources_sha256"],
            },
            "chat.html": {
                "path": html_info["rel_path"],
                "size_bytes": len(html_bytes),
                "sha256": html_info["sha256"],
                "sources_sha256": html_info["sources_sha256"],
            },
        },
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
    }


def write_all(repo_root: Path = DEFAULT_REPO_ROOT) -> Dict[str, Any]:
    """Build, atomically write ``quickstart/quickstart.py`` and ``quickstart/chat.html``, then verify all invariants."""
    repo_root = Path(repo_root).resolve()
    built = build_all(repo_root)
    for key in ("quickstart_py", "chat_html"):
        info = built[key]
        out_path = repo_root / info["rel_path"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.name + ".build.tmp")
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(info["bytes"])
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return verify_all(repo_root, built=built, check_on_disk_parity=True)


def check_all(repo_root: Path = DEFAULT_REPO_ROOT) -> Dict[str, Any]:
    """Verify on-disk quickstart artifacts match ``quickstart_src/`` and pass all invariants."""
    return verify_all(Path(repo_root).resolve(), check_on_disk_parity=True)


def _format_human_report(report: Dict[str, Any], mode: str) -> str:
    lines = [f"[build_quickstart --{mode}] {'OK' if report['ok'] else 'FAILED'} (version={report.get('qs_version')})"]
    for name, info in report["outputs"].items():
        lines.append(
            f"  {info['path']}: {info['size_bytes']:,} bytes  sha256={info['sha256'][:16]}  "
            f"sources={info['sources_sha256'][:16]}"
        )
    sz = report["checks"]["sizes"]
    lines.append(
        f"  START_FILES ZIP estimate: {sz['zip_estimate_bytes']:,} / {sz['max_zip_bytes']:,} bytes "
        f"(uncompressed {sz['uncompressed_total_bytes']:,} bytes, node_checked={report['checks']['node_checked']})"
    )
    for w in report["warnings"]:
        lines.append(f"  WARN: {w}")
    for e in report["errors"]:
        lines.append(f"  ERROR: {e}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic YASAKANI quickstart bundler and contract checker.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true", help="Regenerate quickstart/quickstart.py and quickstart/chat.html.")
    group.add_argument("--check", action="store_true", help="Verify zero drift and all packaging/security invariants.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit deterministic JSON report.")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT, help="Repository root directory.")
    args = parser.parse_args(argv)

    mode = "write" if args.write else "check"
    report = write_all(args.repo_root) if args.write else check_all(args.repo_root)

    if args.as_json:
        print(json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2))
    else:
        print(_format_human_report(report, mode))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
