# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Optional Looped Qwen3.8-27B & Looped Qwen4-35B-A3B adapter resolution, SHA-256 verification and environment wiring.

* **Qwen3.8-27B** (``v3.1/ckpt_200.safetensors``, 251 MB, MIT license, by
  ``jasontitus/loopedqwen`` / ``sliderforthewin/Looped-Qwen3.8-27B``):
  offline-only resolution via :func:`resolve_loop_adapter`.
* **Qwen4-35B-A3B** (``ckpt_best.safetensors`` + ``ckpt_best.json``, ~48.9 MiB,
  MIT license, by ``sliderforthewin/Looped-Qwen4-35B-A3B``):
  offline resolution, SHA-256 verification, and caller-supplied ``fetcher``
  verification hook via :func:`resolve_qwen4_loop_adapter` (zero network code
  in the inference package; 1-click downloads live strictly in Quickstart).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ._native import YasakaniError
from .models_catalog import build_loop_adapter_projection

_LOOP_PROJ: Dict[str, Any] = build_loop_adapter_projection()

DEFAULT_LOOP_REPO: str = _LOOP_PROJ["DEFAULT_LOOP_REPO"]
DEFAULT_LOOP_VERSION: str = _LOOP_PROJ["DEFAULT_LOOP_VERSION"]
DEFAULT_LOOP_FILENAME: str = _LOOP_PROJ["DEFAULT_LOOP_FILENAME"]
DEFAULT_LOOP_META_FILENAME: str = _LOOP_PROJ["DEFAULT_LOOP_META_FILENAME"]
DEFAULT_LOOP_SHA256: str = _LOOP_PROJ["DEFAULT_LOOP_SHA256"]
DEFAULT_LOOP_URL: str = _LOOP_PROJ["DEFAULT_LOOP_URL"]
DEFAULT_LOOP_META_URL: str = _LOOP_PROJ["DEFAULT_LOOP_META_URL"]
_DEFAULT_LOOP_OMEGA_GE3: float = _LOOP_PROJ["DEFAULT_LOOP_OMEGA_GE3"]
_DEFAULT_LOOP_OMEGA_LT3: float = _LOOP_PROJ["DEFAULT_LOOP_OMEGA_LT3"]

# Looped Qwen4-35B-A3B (Open-Channel Pure-Recurrence Adapter v2.2, MIT license)
QWEN4_LOOP_REPO_ID: str = _LOOP_PROJ["QWEN4_LOOP_REPO_ID"]
QWEN4_LOOP_REPO: str = _LOOP_PROJ["QWEN4_LOOP_REPO"]
QWEN4_LOOP_VERSION: str = _LOOP_PROJ["QWEN4_LOOP_VERSION"]
QWEN4_LOOP_FILENAME: str = _LOOP_PROJ["QWEN4_LOOP_FILENAME"]
QWEN4_LOOP_META_FILENAME: str = _LOOP_PROJ["QWEN4_LOOP_META_FILENAME"]
QWEN4_LOOP_SIZE_BYTES: int = _LOOP_PROJ["QWEN4_LOOP_SIZE_BYTES"]
QWEN4_LOOP_SHA256: str = _LOOP_PROJ["QWEN4_LOOP_SHA256"]
QWEN4_LOOP_LICENSE: str = _LOOP_PROJ["QWEN4_LOOP_LICENSE"]
QWEN4_LOOP_DEFAULT_OMEGA: float = _LOOP_PROJ["QWEN4_LOOP_DEFAULT_OMEGA"]
QWEN4_LOOP_URL: str = _LOOP_PROJ["QWEN4_LOOP_URL"]
QWEN4_LOOP_META_URL: str = _LOOP_PROJ["QWEN4_LOOP_META_URL"]

# Legacy verified v1.0 release (104,613,120 B, pre-strip) accepted for existing local caches
QWEN4_LOOP_LEGACY_V1_VERSION: str = "qwen4_v1.0"
QWEN4_LOOP_LEGACY_V1_SIZE_BYTES: int = 104613120
QWEN4_LOOP_LEGACY_V1_SHA256: str = "ba5ee7d8219bcbca4ae50aa15405a8ff9cdf52abfd52511e089ec7565721e20f"
QWEN4_LOOP_LEGACY_VERSIONS: tuple[str, ...] = (QWEN4_LOOP_LEGACY_V1_VERSION,)

LOOP_ADAPTER_SPECS: Dict[str, Dict[str, Any]] = _LOOP_PROJ["LOOP_ADAPTER_SPECS"]

LOOP_PASSES_MIN: int = _LOOP_PROJ["LOOP_PASSES_MIN"]
LOOP_PASSES_MAX: int = _LOOP_PROJ["LOOP_PASSES_MAX"]
LOOP_OMEGA_MIN: float = _LOOP_PROJ["LOOP_OMEGA_MIN"]
LOOP_OMEGA_MAX: float = _LOOP_PROJ["LOOP_OMEGA_MAX"]

_QWEN4_DIR_CANDIDATES = _LOOP_PROJ["QWEN4_DIR_CANDIDATES"]


def _norm_loop_arch(arch: str) -> str:
    s = str(arch or "qwen35").strip().lower()
    if s in ("qwen4", "qwen4_moe", "qwen4_moe_text") or s.startswith("qwen4"):
        return "qwen4"
    return "qwen35"


def default_loop_omega(passes: int, *, arch: str = "qwen35") -> float:
    """Recommended default LoopCD-Hidden weight for ``passes``.

    For Qwen4-35B-A3B (``arch="qwen4"``), the official highest 8-suite Macro
    (81.08%) uses ``omega = 0.0``.  For Qwen3.8-27B (default ``arch="qwen35"``),
    returns ``0.15`` for ``passes >= 3`` and ``0.0`` otherwise.
    """
    if _norm_loop_arch(arch) == "qwen4":
        return QWEN4_LOOP_DEFAULT_OMEGA
    return _DEFAULT_LOOP_OMEGA_GE3 if int(passes) >= 3 else _DEFAULT_LOOP_OMEGA_LT3


def parse_loop_passes(raw, *, env: bool = True) -> int:
    """Parse ``--loop`` / ``$YASAKANI_LOOP`` into an integer in ``1..8`` (1 = off)."""
    val = raw
    if val is None and env:
        s = (os.environ.get("YASAKANI_LOOP") or "").strip()
        if s:
            val = s
    if val is None:
        return 1
    try:
        n = int(val)
    except (TypeError, ValueError) as ex:
        raise YasakaniError("--loop must be an integer between %d and %d (got %r)" % (LOOP_PASSES_MIN, LOOP_PASSES_MAX, val)) from ex
    if n < LOOP_PASSES_MIN or n > LOOP_PASSES_MAX:
        raise YasakaniError("--loop must be between %d and %d (got %d)" % (LOOP_PASSES_MIN, LOOP_PASSES_MAX, n))
    return n


def parse_loop_omega(raw, passes: int, *, env: bool = True, arch: str = "qwen35") -> float:
    """Parse ``--loop-omega`` / ``$YASAKANI_LOOP_OMEGA`` into a validated float."""
    val = raw
    if val is None and env:
        s = (os.environ.get("YASAKANI_LOOP_OMEGA") or "").strip()
        if s:
            val = s
    if val is None:
        return default_loop_omega(passes, arch=arch)
    try:
        om = float(val)
    except (TypeError, ValueError) as ex:
        raise YasakaniError("--loop-omega must be a number in [%g, %g] (got %r)" % (LOOP_OMEGA_MIN, LOOP_OMEGA_MAX, val)) from ex
    if not math.isfinite(om) or om < LOOP_OMEGA_MIN or om > LOOP_OMEGA_MAX:
        raise YasakaniError("--loop-omega must be finite and in [%g, %g] (got %r)" % (LOOP_OMEGA_MIN, LOOP_OMEGA_MAX, val))
    return om


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _cache_root() -> Path:
    base = (os.environ.get("YASAKANI_CACHE_DIR") or "").strip()
    if base:
        return Path(base).expanduser() / "loop_adapters"
    return Path.home() / ".cache" / "yasakani" / "loop_adapters"


def default_cache_dir() -> Path:
    return _cache_root() / DEFAULT_LOOP_VERSION


def qwen4_default_cache_dir(cache_dir: Optional[Path] = None) -> Path:
    """Return the local cache directory for the Qwen4-35B-A3B loop adapter."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    return _cache_root() / QWEN4_LOOP_VERSION


def qwen4_loop_cache_path(
    model_dir: Optional[str | os.PathLike[str]] = None,
    *,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Return the canonical cache path for Qwen4's ``ckpt_best.safetensors``.

    When ``model_dir`` is provided, returns
    ``<model_dir>/loop_adapter/ckpt_best.safetensors``; otherwise returns
    ``~/.cache/yasakani/loop_adapters/qwen4_v2.2/ckpt_best.safetensors``
    (respecting ``$YASAKANI_CACHE_DIR`` or explicit ``cache_dir``).
    """
    if model_dir is not None:
        return Path(model_dir).expanduser() / "loop_adapter" / QWEN4_LOOP_FILENAME
    return qwen4_default_cache_dir(cache_dir) / QWEN4_LOOP_FILENAME


def _qwen4_legacy_cache_paths(cache_dir: Optional[Path] = None) -> list[Path]:
    if cache_dir is not None:
        cdir = Path(cache_dir).expanduser()
        if cdir.name == QWEN4_LOOP_VERSION:
            return [cdir.parent / ver / QWEN4_LOOP_FILENAME for ver in QWEN4_LOOP_LEGACY_VERSIONS]
        return []
    root = _cache_root()
    return [root / ver / QWEN4_LOOP_FILENAME for ver in QWEN4_LOOP_LEGACY_VERSIONS]


def _match_qwen4_cached_file(p: Path, *, allow_legacy: bool, verify_sha256: bool) -> bool:
    if not p.is_file():
        return False
    try:
        sz = p.stat().st_size
    except OSError:
        return False
    expected_specs: list[tuple[int, str]] = [(QWEN4_LOOP_SIZE_BYTES, QWEN4_LOOP_SHA256.lower())]
    if allow_legacy:
        expected_specs.append((QWEN4_LOOP_LEGACY_V1_SIZE_BYTES, QWEN4_LOOP_LEGACY_V1_SHA256.lower()))
    matching = [sha for exp_sz, sha in expected_specs if exp_sz <= 0 or sz == exp_sz]
    if not matching:
        return False
    if verify_sha256:
        try:
            got = sha256_file(p).lower()
        except OSError:
            return False
        return got in matching
    return True


def is_qwen4_loop_cached(
    model_dir: Optional[str | os.PathLike[str]] = None,
    *,
    cache_dir: Optional[Path] = None,
    verify_sha256: bool = False,
) -> bool:
    """True when the Qwen4 loop adapter exists at its cache path with the expected byte size."""
    p = qwen4_loop_cache_path(model_dir, cache_dir=cache_dir)
    if _match_qwen4_cached_file(p, allow_legacy=(model_dir is not None), verify_sha256=verify_sha256):
        return True
    if model_dir is None:
        for legacy_p in _qwen4_legacy_cache_paths(cache_dir=cache_dir):
            if _match_qwen4_cached_file(legacy_p, allow_legacy=True, verify_sha256=verify_sha256):
                return True
    return False


def _resolve_qwen4_explicit_path(raw: str | os.PathLike[str]) -> Path:
    p = Path(raw).expanduser()
    if p.is_dir():
        for name in _QWEN4_DIR_CANDIDATES:
            cand = p / name
            if cand.is_file():
                return cand.resolve()
        sub = p / "loop_adapter" / QWEN4_LOOP_FILENAME
        if sub.is_file():
            return sub.resolve()
        st_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".safetensors")
        if len(st_files) == 1:
            return st_files[0].resolve()
        if len(st_files) > 1:
            names = ", ".join(f.name for f in st_files[:5])
            raise YasakaniError(
                "multiple .safetensors files found in Qwen4 loop adapter folder %s (%s); "
                "pass the exact .safetensors file with --loop-adapter PATH" % (p, names)
            )
        raise YasakaniError(
            "no Qwen4 loop adapter .safetensors found in folder %s (expected %s or loop_adapter_mlx.safetensors)"
            % (p, QWEN4_LOOP_FILENAME)
        )
    if not p.is_file():
        raise YasakaniError("Qwen4 loop adapter file not found: %s" % p)
    if p.suffix.lower() != ".safetensors":
        raise YasakaniError("Qwen4 loop adapter must be a .safetensors file: %s" % p)
    return p.resolve()


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def resolve_qwen4_loop_adapter(
    explicit: Optional[str | os.PathLike[str]] = None,
    model_dir: Optional[str | os.PathLike[str]] = None,
    download: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    *,
    verify_sha256: bool = True,
    cache_dir: Optional[Path] = None,
    fetcher: Optional[Callable[[str, Path, Optional[Callable[[int, int], None]]], None]] = None,
) -> Path:
    """Locate (and optionally download + SHA-256 verify) the Looped-Qwen4-35B-A3B adapter.

    Resolution order:
      1. Explicit ``explicit`` path/folder (or ``$YASAKANI_Q4_LOOP_ADAPTER`` / ``$YASAKANI_LOOP_ADAPTER``).
         Supports canonical ``ckpt_best.safetensors``, ``ckpt_best_alesha_v3.safetensors``,
         and pre-folded ``mlx`` / ``sushi`` ``loop_adapter_mlx.safetensors`` files or folders.
      2. ``<model_dir>/loop_adapter/ckpt_best.safetensors`` and ``<model_dir>/ckpt_best.safetensors``
         (accepts verified v2.2 or legacy verified v1.0).
      3. Local cache ``~/.cache/yasakani/loop_adapters/qwen4_v2.2/ckpt_best.safetensors``
         (falling back to legacy verified ``qwen4_v1.0`` cache when ``download=False``).
      4. When ``download=True``, downloads ``ckpt_best.safetensors`` + ``ckpt_best.json`` from
         ``sliderforthewin/Looped-Qwen4-35B-A3B`` (MIT license), verifies v2.2 SHA-256 strictly,
         and cleans up partial/corrupt files on any failure.
    """
    explicit_raw = explicit
    if explicit_raw is None:
        env_val = (
            (os.environ.get("YASAKANI_Q4_LOOP_ADAPTER") or "").strip()
            or (os.environ.get("YASAKANI_LOOP_ADAPTER") or "").strip()
        )
        if env_val:
            explicit_raw = env_val
    if explicit_raw is not None and str(explicit_raw).strip():
        return _resolve_qwen4_explicit_path(explicit_raw)

    candidates: list[tuple[Path, bool]] = []
    seen_paths: set[Path] = set()

    def _add_cand(path: Path, allow_legacy: bool) -> None:
        if path not in seen_paths:
            seen_paths.add(path)
            candidates.append((path, allow_legacy))

    if model_dir is not None:
        md = Path(model_dir).expanduser()
        _add_cand(md / "loop_adapter" / QWEN4_LOOP_FILENAME, True)
        _add_cand(md / QWEN4_LOOP_FILENAME, True)
    global_cached = qwen4_loop_cache_path(None, cache_dir=cache_dir)
    _add_cand(global_cached, False)
    if not download:
        for legacy_cached in _qwen4_legacy_cache_paths(cache_dir=cache_dir):
            _add_cand(legacy_cached, True)

    for cand, allow_legacy in candidates:
        if cand.is_file():
            if verify_sha256:
                got = sha256_file(cand)
                allowed = {QWEN4_LOOP_SHA256.lower()}
                if allow_legacy:
                    allowed.add(QWEN4_LOOP_LEGACY_V1_SHA256.lower())
                if got.lower() not in allowed:
                    raise YasakaniError(
                        "cached Qwen4 loop adapter %s failed SHA-256 verification (got %s, expected %s); "
                        "delete the corrupt file and re-download %s (and %s)"
                        % (cand, got, QWEN4_LOOP_SHA256, QWEN4_LOOP_URL, QWEN4_LOOP_META_URL)
                    )
            return cand.resolve()

    dest = qwen4_loop_cache_path(model_dir, cache_dir=cache_dir)
    if not download:
        raise YasakaniError(
            "Looped Qwen4-35B-A3B adapter (%s, %s license, ~48.9 MiB, SHA-256 %s) not found locally.  "
            "Download %s (and sibling %s) into %s, pass --loop-adapter PATH, or use Quickstart for 1-click download."
            % (
                QWEN4_LOOP_REPO_ID,
                QWEN4_LOOP_LICENSE,
                QWEN4_LOOP_SHA256[:16],
                QWEN4_LOOP_URL,
                QWEN4_LOOP_META_FILENAME,
                dest.parent,
            )
        )

    if fetcher is None:
        raise YasakaniError(
            "yasakani inference package is strictly offline (no built-in downloader).  "
            "Pass fetcher=... (e.g. from Quickstart), or download %s and %s (MIT license, ~48.9 MiB, SHA-256 %s) "
            "into %s."
            % (QWEN4_LOOP_URL, QWEN4_LOOP_META_FILENAME, QWEN4_LOOP_SHA256[:16], dest.parent)
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_dest = dest.with_name(QWEN4_LOOP_META_FILENAME)
    tmp_weights = dest.with_name(dest.name + ".part")
    tmp_meta = meta_dest.with_name(meta_dest.name + ".part")
    dl = fetcher

    try:
        dl(QWEN4_LOOP_URL, tmp_weights, progress_cb)
        if not tmp_weights.is_file():
            raise YasakaniError("Qwen4 loop adapter download did not produce file: %s" % tmp_weights)
        if verify_sha256:
            got = sha256_file(tmp_weights)
            if got.lower() != QWEN4_LOOP_SHA256.lower():
                raise YasakaniError(
                    "downloaded Qwen4 loop adapter failed SHA-256 verification (got %s, expected %s); "
                    "corrupt download removed.  Source: %s"
                    % (got, QWEN4_LOOP_SHA256, QWEN4_LOOP_URL)
                )
        dl(QWEN4_LOOP_META_URL, tmp_meta, None)
        if not tmp_meta.is_file():
            raise YasakaniError("Qwen4 loop adapter metadata download did not produce file: %s" % tmp_meta)
        try:
            meta_obj = json.loads(tmp_meta.read_text(encoding="utf-8"))
            if not isinstance(meta_obj, dict):
                raise ValueError("metadata JSON root is not an object")
        except (OSError, UnicodeDecodeError, ValueError) as ex:
            raise YasakaniError("downloaded %s is not valid JSON: %s" % (QWEN4_LOOP_META_FILENAME, ex)) from ex

        os.replace(tmp_meta, meta_dest)
        os.replace(tmp_weights, dest)
        return dest.resolve()
    except BaseException:
        _safe_unlink(tmp_weights)
        _safe_unlink(tmp_meta)
        raise


def resolve_loop_adapter(
    adapter_arg: Optional[str],
    model_dir: Optional[Path] = None,
    *,
    verify_default_sha256: bool = True,
    cache_dir: Optional[Path] = None,
) -> Path:
    """Locate a local Looped Qwen3.8-27B adapter checkpoint (offline only; never downloads)."""
    explicit = adapter_arg or (os.environ.get("YASAKANI_LOOP_ADAPTER") or "").strip() or None
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise YasakaniError("loop adapter file not found: %s" % p)
        if p.suffix.lower() != ".safetensors":
            raise YasakaniError("loop adapter must be a .safetensors file: %s" % p)
        return p.resolve()

    candidates = []
    if model_dir is not None:
        md = Path(model_dir)
        candidates.append(md / "loop_adapter" / DEFAULT_LOOP_FILENAME)
        candidates.append(md / DEFAULT_LOOP_FILENAME)
    cdir = cache_dir if cache_dir is not None else default_cache_dir()
    cached = cdir / DEFAULT_LOOP_FILENAME
    candidates.append(cached)

    for cand in candidates:
        if cand.is_file():
            if verify_default_sha256 and cand == cached:
                got = sha256_file(cand)
                if got.lower() != DEFAULT_LOOP_SHA256:
                    raise YasakaniError(
                        "cached loop adapter %s failed SHA-256 check (got %s, expected %s); "
                        "re-download %s and %s"
                        % (cand, got, DEFAULT_LOOP_SHA256, DEFAULT_LOOP_URL, DEFAULT_LOOP_META_URL)
                    )
            return cand.resolve()

    raise YasakaniError(
        "Looped Qwen3.8-27B adapter not found locally.  Download %s (and sibling %s, MIT license, ~251 MB, "
        "SHA-256 %s) into %s or pass --loop-adapter PATH."
        % (DEFAULT_LOOP_URL, DEFAULT_LOOP_META_FILENAME, DEFAULT_LOOP_SHA256[:16], cdir)
    )


def loop_env_overrides(
    passes: int,
    omega: Optional[float],
    adapter_path: Optional[Path],
    *,
    think_only: bool = True,
    arch: str = "qwen35",
) -> Dict[str, str]:
    """Build ``YSKN_LOOP_*`` overrides for :meth:`RuntimeProfile.default` and Qwen4."""
    n = parse_loop_passes(passes, env=False)
    if n <= 1:
        return {}
    if adapter_path is None:
        raise YasakaniError("--loop %d requires an adapter checkpoint path" % n)
    om = parse_loop_omega(omega, n, env=False, arch=arch)
    return {
        "YSKN_LOOP_ADAPTER": str(Path(adapter_path).resolve()),
        "YSKN_LOOP_PASSES": str(n),
        "YSKN_LOOP_OMEGA": "%.4f" % om,
        "YSKN_LOOP_THINK_ONLY": "1" if think_only else "0",
    }
