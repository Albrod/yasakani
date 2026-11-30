# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Optional Looped Qwen3.8-27B adapter resolution, SHA-256 verification and environment wiring.

The adapter checkpoint (``v3.1/ckpt_200.safetensors``, 251 MB, MIT license, by
``jasontitus/loopedqwen`` / ``sliderforthewin/Looped-Qwen3.8-27B``) is not
redistributed with YASAKANI and the core package never performs network
downloads.  Place the downloaded checkpoint in the model folder
(``<model-dir>/loop_adapter/ckpt_200.safetensors``), in the local cache
(``~/.cache/yasakani/loop_adapters/v3.1/ckpt_200.safetensors``), or pass
``--loop-adapter PATH`` (or ``$YASAKANI_LOOP_ADAPTER``).
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Dict, Optional

from ._native import YasakaniError

DEFAULT_LOOP_REPO = "sliderforthewin/Looped-Qwen3.8-27B"
DEFAULT_LOOP_VERSION = "v3.1"
DEFAULT_LOOP_FILENAME = "ckpt_200.safetensors"
DEFAULT_LOOP_META_FILENAME = "ckpt_200.json"
DEFAULT_LOOP_SHA256 = "f2f8e31f596384ce7ce04aba43aac76d0215a3db48dd9e9393b0cf42fd1ec1f6"
DEFAULT_LOOP_URL = (
    "https://huggingface.co/%s/resolve/main/%s/%s"
    % (DEFAULT_LOOP_REPO, DEFAULT_LOOP_VERSION, DEFAULT_LOOP_FILENAME)
)
DEFAULT_LOOP_META_URL = (
    "https://huggingface.co/%s/resolve/main/%s/%s"
    % (DEFAULT_LOOP_REPO, DEFAULT_LOOP_VERSION, DEFAULT_LOOP_META_FILENAME)
)

LOOP_PASSES_MIN = 1
LOOP_PASSES_MAX = 8
LOOP_OMEGA_MIN = -1.0
LOOP_OMEGA_MAX = 1.0


def default_loop_omega(passes: int) -> float:
    """Recommended default LoopCD-Hidden weight for ``passes``."""
    return 0.15 if int(passes) >= 3 else 0.0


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


def parse_loop_omega(raw, passes: int, *, env: bool = True) -> float:
    """Parse ``--loop-omega`` / ``$YASAKANI_LOOP_OMEGA`` into a validated float."""
    val = raw
    if val is None and env:
        s = (os.environ.get("YASAKANI_LOOP_OMEGA") or "").strip()
        if s:
            val = s
    if val is None:
        return default_loop_omega(passes)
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


def default_cache_dir() -> Path:
    base = (os.environ.get("YASAKANI_CACHE_DIR") or "").strip()
    if base:
        return Path(base).expanduser() / "loop_adapters" / DEFAULT_LOOP_VERSION
    return Path.home() / ".cache" / "yasakani" / "loop_adapters" / DEFAULT_LOOP_VERSION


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
) -> Dict[str, str]:
    """Build ``YSKN_LOOP_*`` overrides for :meth:`RuntimeProfile.default`."""
    n = parse_loop_passes(passes, env=False)
    if n <= 1:
        return {}
    if adapter_path is None:
        raise YasakaniError("--loop %d requires an adapter checkpoint path" % n)
    om = parse_loop_omega(omega, n, env=False)
    return {
        "YSKN_LOOP_ADAPTER": str(Path(adapter_path).resolve()),
        "YSKN_LOOP_PASSES": str(n),
        "YSKN_LOOP_OMEGA": "%.4f" % om,
        "YSKN_LOOP_THINK_ONLY": "1" if think_only else "0",
    }
