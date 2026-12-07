# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Streaming OpenCC output conversion using system ``libopencc`` via ``ctypes``.

Zero mandatory Python package dependencies (uses system ``libopencc`` when
present, with an optional fallback to the ``opencc`` Python module).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import os
import sys
import threading
from pathlib import Path
from typing import Optional

from ._native import YasakaniError

OPENCC_PRESETS = frozenset(
    {
        "hk2s",
        "hk2sp",
        "hk2t",
        "jp2t",
        "s2hk",
        "s2hkp",
        "s2jp",
        "s2t",
        "s2tw",
        "s2twp",
        "t2hk",
        "t2jp",
        "t2s",
        "t2tw",
        "tw2s",
        "tw2sp",
        "tw2t",
    }
)

_NEUTRAL_VALUES = frozenset({"", "none", "off", "0", "false"})

_DATA_DIRS = (
    "/opt/homebrew/share/opencc",
    "/opt/homebrew/opt/opencc/share/opencc",
    "/usr/local/share/opencc",
    "/usr/local/opt/opencc/share/opencc",
    "/usr/share/opencc",
)

# Bounded flush threshold for long punctuation-free Han runs (max key len <= 15).
_MAX_BUFFERED_CHARS = 64
_MIN_TAIL_CHARS = 32


class OpenCCError(YasakaniError):
    """Raised when an OpenCC library or configuration cannot be loaded."""


def parse_opencc_config(value: Optional[str]) -> Optional[str]:
    """Normalize an OpenCC preset name, ``.json`` path, or ``none``/``off``."""
    if value is None:
        return None
    raw = str(value).strip()
    lower = raw.lower()
    if lower in _NEUTRAL_VALUES:
        return None
    if any(not ch.isprintable() or ch in "\r\n\t\v\f" for ch in raw):
        raise YasakaniError(
            "--opencc (or YASAKANI_OPENCC) must be 'none', an OpenCC config name (such as s2tw), or a .json path"
        )
    if "/" in raw or "\\" in raw or raw.startswith("~") or lower.endswith(".json"):
        return str(Path(raw).expanduser()) if raw.startswith("~") else raw
    if raw in OPENCC_PRESETS:
        return raw
    raise YasakaniError(
        "unknown OpenCC config %r (expected one of %s, none, or a .json path)"
        % (raw, ", ".join(sorted(OPENCC_PRESETS)))
    )


def resolve_opencc_config(args) -> Optional[str]:
    """Return active OpenCC config from ``args.opencc`` or ``$YASAKANI_OPENCC``."""
    given = getattr(args, "opencc", None)
    if given is not None:
        return parse_opencc_config(given)
    env_val = os.environ.get("YASAKANI_OPENCC")
    if env_val is None:
        return None
    return parse_opencc_config(env_val)


def _candidate_libraries():
    candidates = []
    env_lib = (os.environ.get("OPENCC_LIB") or "").strip()
    if env_lib:
        candidates.append(env_lib)
    found = ctypes.util.find_library("opencc")
    if found:
        candidates.append(found)
    if sys.platform == "darwin":
        candidates.extend(
            (
                "/opt/homebrew/lib/libopencc.dylib",
                "/opt/homebrew/opt/opencc/lib/libopencc.dylib",
                "/usr/local/lib/libopencc.dylib",
                "/usr/local/opt/opencc/lib/libopencc.dylib",
                "libopencc.dylib",
            )
        )
    elif os.name == "nt":
        candidates.extend(("opencc.dll", "libopencc.dll"))
    else:
        candidates.extend(
            (
                "libopencc.so",
                "libopencc.so.1.1",
                "libopencc.so.1",
                "/usr/lib/libopencc.so",
                "/usr/lib/libopencc.so.1.1",
                "/usr/lib/x86_64-linux-gnu/libopencc.so",
                "/usr/lib/x86_64-linux-gnu/libopencc.so.1.1",
                "/usr/lib/aarch64-linux-gnu/libopencc.so",
                "/usr/lib/aarch64-linux-gnu/libopencc.so.1.1",
                "/usr/lib64/libopencc.so",
                "/usr/lib64/libopencc.so.1.1",
            )
        )
    seen = set()
    for cand in candidates:
        if cand and cand not in seen:
            seen.add(cand)
            yield cand


def _load_libopencc():
    for cand in _candidate_libraries():
        if os.path.isabs(cand) and not Path(cand).exists():
            continue
        try:
            lib = ctypes.CDLL(cand)
            open_fn = lib.opencc_open
            close_fn = lib.opencc_close
            convert_fn = lib.opencc_convert_utf8
            free_fn = lib.opencc_convert_utf8_free
        except (OSError, AttributeError):
            continue
        open_fn.argtypes = [ctypes.c_char_p]
        open_fn.restype = ctypes.c_void_p
        close_fn.argtypes = [ctypes.c_void_p]
        close_fn.restype = ctypes.c_int
        convert_fn.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        convert_fn.restype = ctypes.c_void_p
        free_fn.argtypes = [ctypes.c_void_p]
        free_fn.restype = None
        if hasattr(lib, "opencc_error"):
            lib.opencc_error.argtypes = []
            lib.opencc_error.restype = ctypes.c_char_p
        return lib
    return None


def _opencc_error_message(lib) -> str:
    if hasattr(lib, "opencc_error"):
        raw = lib.opencc_error()
        if raw:
            return raw.decode("utf-8", errors="replace")
    return "unknown OpenCC error"


def _resolve_config_spec(spec: str) -> str:
    value = spec.strip()
    if "/" in value or "\\" in value or value.startswith("~"):
        path = Path(value).expanduser()
        if not path.is_file():
            raise OpenCCError("OpenCC config file not found: %s" % spec)
        return str(path)
    if value.endswith(".json") and Path(value).is_file():
        return str(Path(value))
    filename = value if value.endswith(".json") else f"{value}.json"
    search_dirs = []
    env_dir = (os.environ.get("OPENCC_DATA_DIR") or "").strip()
    if env_dir:
        search_dirs.append(env_dir)
    search_dirs.extend(_DATA_DIRS)
    for directory in search_dirs:
        cand = Path(directory) / filename
        if cand.is_file():
            return str(cand)
    return filename


def should_convert_answer(params) -> bool:
    """Return False for schema-constrained JSON responses so keys/enums stay intact."""
    rf = getattr(params, "response_format", None)
    return not (isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema"))


class OpenCCConverter:
    """Thread-safe wrapper around ``libopencc`` (or Python ``opencc`` fallback)."""

    def __init__(self, config: str) -> None:
        self.config = config
        self.is_builtin_preset = config in OPENCC_PRESETS
        self._lock = threading.Lock()
        self._lib = None
        self._handle = None
        self._py_converter = None

        resolved = _resolve_config_spec(config)
        lib = _load_libopencc()
        if lib is not None:
            handle = lib.opencc_open(os.fsencode(resolved))
            invalid = ctypes.c_void_p(-1).value
            if not handle or handle == invalid:
                raise OpenCCError("cannot open OpenCC config %r: %s" % (config, _opencc_error_message(lib)))
            self._lib = lib
            self._handle = handle
            return

        try:
            opencc_mod = importlib.import_module("opencc")
        except ImportError:
            hint = (
                "brew install opencc"
                if sys.platform == "darwin"
                else "install libopencc / opencc data files or pip install opencc-python-reimplemented"
            )
            raise OpenCCError("OpenCC requested (%r) but libopencc was not found (%s)" % (config, hint)) from None

        py_targets = (
            [resolved]
            if (os.path.isabs(resolved) or Path(resolved).is_file())
            else [resolved.removesuffix(".json"), resolved]
        )
        last_error: Optional[Exception] = None
        for target in py_targets:
            try:
                self._py_converter = opencc_mod.OpenCC(target)
                last_error = None
                break
            except Exception as error:
                last_error = error
        if last_error is not None:
            raise OpenCCError("cannot open OpenCC config %r: %s" % (config, last_error)) from last_error

    def convert(self, text: str) -> str:
        if not text:
            return text
        with self._lock:
            if self._py_converter is not None:
                return self._py_converter.convert(text)
            if self._handle is None or self._lib is None:
                raise OpenCCError("OpenCC converter is closed")
            encoded = text.encode("utf-8")
            ptr = self._lib.opencc_convert_utf8(self._handle, encoded, len(encoded))
            if not ptr:
                raise RuntimeError("opencc_convert_utf8 failed: %s" % _opencc_error_message(self._lib))
            try:
                return ctypes.string_at(ptr).decode("utf-8")
            finally:
                self._lib.opencc_convert_utf8_free(ptr)

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._handle is not None:
                self._lib.opencc_close(self._handle)
                self._handle = None
            self._py_converter = None

    def __enter__(self) -> "OpenCCConverter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_converter(config: str) -> OpenCCConverter:
    """Open an :class:`OpenCCConverter` for a preset name or ``.json`` path."""
    return OpenCCConverter(config)


def libopencc_available() -> bool:
    """Return True when a native ``libopencc`` shared library can be loaded."""
    return _load_libopencc() is not None


def _is_key_char(ch: str) -> bool:
    """Return True if ``ch`` can appear inside any OpenCC dictionary key."""
    code = ord(ch)
    if (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
        or code == 0x3007
    ):
        return True
    return ch == "·" or ch == "-" or ("A" <= ch <= "Z")


class OpenCCStreamFilter:
    """Incremental chunk-boundary-safe OpenCC converter for one text stream."""

    def __init__(self, converter) -> None:
        self.converter = converter
        self._builtin_preset = bool(getattr(converter, "is_builtin_preset", True))
        self._buf = ""

    def _is_safe_boundary_char(self, ch: str) -> bool:
        if self._builtin_preset:
            return not _is_key_char(ch)
        return ch.isspace() or ch in "。！？；\r\n"

    def feed(self, text: str) -> str:
        if not text:
            return ""
        buf = self._buf + text
        out_parts = []

        boundary = 0
        for index in range(len(buf) - 1, -1, -1):
            if self._is_safe_boundary_char(buf[index]):
                boundary = index + 1
                break
        if boundary:
            piece = buf[:boundary]
            out_parts.append(
                piece if (self._builtin_preset and piece.isascii()) else self.converter.convert(piece)
            )
            buf = buf[boundary:]

        while len(buf) >= _MAX_BUFFERED_CHARS:
            if self._builtin_preset and buf.isascii():
                out_parts.append(buf[:-1])
                buf = buf[-1:]
                break
            full = self.converter.convert(buf)
            split_at = self._find_safe_cut(buf, full)
            if split_at is None:
                break
            out_parts.append(self.converter.convert(buf[:split_at]))
            buf = buf[split_at:]

        self._buf = buf
        return "".join(out_parts)

    def _find_safe_cut(self, buf: str, full: str) -> Optional[int]:
        max_cut = len(buf) - _MIN_TAIL_CHARS
        min_cut = max(1, max_cut - 24)
        for cut in range(max_cut, min_cut - 1, -1):
            if self.converter.convert(buf[:cut]) + self.converter.convert(buf[cut:]) == full:
                return cut
        return None

    def flush(self) -> str:
        if not self._buf:
            return ""
        buf = self._buf
        self._buf = ""
        if self._builtin_preset and buf.isascii():
            return buf
        return self.converter.convert(buf)


def attach_close_cleanup(eng, conv: Optional[OpenCCConverter]) -> None:
    """Ensure ``conv.close()`` runs when ``eng.close()`` finishes."""
    if conv is None or eng is None:
        return
    orig_close = getattr(eng, "close", None)
    if not callable(orig_close):
        return

    def _wrapped_close(*args, **kwargs):
        try:
            return orig_close(*args, **kwargs)
        finally:
            try:
                conv.close()
            except Exception:
                pass

    eng.close = _wrapped_close
