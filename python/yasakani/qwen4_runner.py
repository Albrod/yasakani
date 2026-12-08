# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""YASAKANI server/CLI Runner for Qwen4-35B-A3B.

Plugs directly into ``yasakani/server.py`` (``ApiState.runner``) and CLI chat/bench
paths without requiring any structural changes to ``server.py``:

* Non-streaming and SSE streaming (``emit("reasoning" | "content" | "tool_call", ...)``)
* Strict 2-tuple ``PreparedQwen4(prompt_ids, in_reasoning)`` return from
  ``prepare()`` / ``prepare_checked()`` — completely avoids v0.6.1's 3-tuple
  unpack bug while still recording ``prepared[0]`` in ``PrefixCacheIndex``
* Native Qwen4 ``encoding_qwen4.py`` anti-injection chat formatting
* Token-ID-level ``<think>...</think>`` reasoning separation + ``thinking_budget``
* OpenAI ``tools`` + ``tool_choice`` (``auto``, ``none``, ``required``, named
  function) with Qwen4 native XML tool-call constrained fallback
* OpenAI ``response_format`` (``json_object``, ``json_schema``) constrained decoding
* Engine live prefix-cache continuation (GDN + PLE + QSA state reuse)
* Exact ``stop`` string holdback and ``completion_tokens`` stop pruning
* Speculative ``step_draft`` integration (DFlash2 / Native MTP) with telemetry
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import contextlib
import ctypes
import hashlib
import io
import json
import locale
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import unquote, urlsplit
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .core.draft_policy import (
    AUTO_DRAFT_MIN_BASELINE_MS,
    AUTO_DRAFT_MIN_MEASURED_PASSES,
    AUTO_DRAFT_SLOWDOWN_RATIO,
    AUTO_DRAFT_UNWARMED_PROBE_MS,
    DRAFT_POLICIES as QWEN4_DRAFT_POLICIES,
    AdaptiveCostDraftPolicy,
)
from .core.orchestrator import TurnOrchestrator
from .core.sampler import SamplingConfig, UnifiedSampler
from .core.types import (
    ChatParams,
    ContextLengthError,
    RequestError,
    StopFilter,
    Usage,
    context_length_error,
)

try:
    from .qwen4_native import (
        DRAFT_MODE_NAMES,
        VISION_OUT_DIM,
        VISION_PATCH_SIZE,
        VISION_SPATIAL_MERGE,
        VISION_STRIDE_PX,
        Qwen4Engine,
        Qwen4Error,
    )
    from .qwen4_tokenizer import (
        EOS_IDS,
        IMAGE_PAD_ID,
        QWEN4_EFFORT_ALIASES,
        THINK_CLOSE_ID,
        THINK_OPEN_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        VIDEO_PAD_ID,
        VISION_END_ID,
        VISION_START_ID,
        Qwen4ChatEncoder,
        Qwen4ChatFormatter,
        Qwen4OutputStream,
        Qwen4Tokenizer,
        _schema_type,
        parse_qwen4_tool_call,
    )
except ImportError:
    from qwen4_native import (  # type: ignore[no-redef]
        DRAFT_MODE_NAMES,
        VISION_OUT_DIM,
        VISION_PATCH_SIZE,
        VISION_SPATIAL_MERGE,
        VISION_STRIDE_PX,
        Qwen4Engine,
        Qwen4Error,
    )
    from qwen4_tokenizer import (  # type: ignore[no-redef]
        EOS_IDS,
        IMAGE_PAD_ID,
        QWEN4_EFFORT_ALIASES,
        THINK_CLOSE_ID,
        THINK_OPEN_ID,
        TOOL_CALL_CLOSE_ID,
        TOOL_CALL_OPEN_ID,
        VIDEO_PAD_ID,
        VISION_END_ID,
        VISION_START_ID,
        Qwen4ChatEncoder,
        Qwen4ChatFormatter,
        Qwen4OutputStream,
        Qwen4Tokenizer,
        _schema_type,
        parse_qwen4_tool_call,
    )

# Default greedy decoding (temperature=0.0) delivers full DFlash2 speculative speed out of the box;
# callers can pass temperature > 0 whenever stochastic sampling is desired (using exact lossless DFlash2
# speculative rejection sampling whenever the native library reports ``spec_sample=1``).
QWEN4_DEFAULT_TEMPERATURE = 0.0
QWEN4_DEFAULT_TOP_P = 0.95
QWEN4_DEFAULT_TOP_K = 20
QWEN4_SAMPLING_DEFAULTS: Dict[str, float] = {
    "temperature": QWEN4_DEFAULT_TEMPERATURE,
    "top_p": QWEN4_DEFAULT_TOP_P,
    "top_k": QWEN4_DEFAULT_TOP_K,
}
CONTEXT_MARGIN = 64


def configure_server_config(
    cfg: Any,
    *,
    loop_passes: Optional[int] = None,
    loop_omega: Optional[float] = None,
    loop_think_only: Optional[bool] = None,
) -> Any:
    """Apply Qwen4 defaults (and optional LOOPthinking metadata) onto a ``yasakani.server.ServerConfig``."""
    cfg.effort_aliases = dict(QWEN4_EFFORT_ALIASES)
    cfg.keep_tool_ids = True
    cfg.sampling_defaults = dict(QWEN4_SAMPLING_DEFAULTS)
    cfg.vision_parts = True
    cfg.vision_problem = (
        "pass --vision-file <path-to-q4_vision.yskn> or place a YQV4 vision sidecar in the model folder"
    )
    if loop_passes is not None:
        cfg.loop_passes = int(loop_passes)
    if loop_omega is not None:
        cfg.loop_omega = float(loop_omega)
    if loop_think_only is not None:
        cfg.loop_think_only = bool(loop_think_only)
    return cfg


# ---- Looped-Qwen4 Environment Wiring & Engine Open Helpers ----------------------------------------------------------
_QWEN4_LOOP_ENV_KEYS: Tuple[str, ...] = (
    "YSKN_Q4_LOOP_ADAPTER",
    "YSKN_LOOP_ADAPTER",
    "YSKN_LOOP_PASSES",
    "YSKN_LOOP_OMEGA",
    "YSKN_LOOP_THINK_ONLY",
)
_LOOP_ENV_LOCK = threading.RLock()


def _sync_crt_env_win32(env_map: Mapping[str, Optional[str]]) -> None:
    """Keep Windows UCRT narrow environment in sync for non-ASCII adapter paths."""
    if sys.platform != "win32":
        return
    has_non_ascii = any(v is not None and not str(v).isascii() for v in env_map.values())
    if has_non_ascii:
        try:
            locale.setlocale(locale.LC_CTYPE, ".UTF-8")
        except locale.Error:
            pass
    try:
        ucrt = ctypes.CDLL("ucrtbase")
        putenv_s = ucrt._putenv_s
        putenv_s.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        putenv_s.restype = ctypes.c_int
    except OSError:
        return
    for k, v in env_map.items():
        try:
            putenv_s(k.encode("ascii"), ("" if v is None else str(v)).encode("utf-8"))
        except Exception:
            pass


def prepare_qwen4_loop_env(
    *,
    loop_passes: Optional[int] = None,
    loop_adapter: Optional[str | os.PathLike[str]] = None,
    loop_omega: Optional[float] = None,
    loop_think_only: bool = True,
    model_dir: Optional[str | os.PathLike[str]] = None,
    download: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cache_dir: Optional[Path] = None,
    allow_env: bool = False,
) -> Tuple[int, float, Optional[Path], Dict[str, str]]:
    """Resolve Qwen4 LOOPthinking parameters -> ``(passes, omega, adapter_path, env_overrides)``.

    When ``loop_passes > 1``, ``loop_omega`` defaults to ``0.0`` (Qwen4 optimal) and
    ``env_overrides`` carries ``YSKN_LOOP_ADAPTER``, ``YSKN_LOOP_PASSES``,
    ``YSKN_LOOP_OMEGA``, and ``YSKN_LOOP_THINK_ONLY``.
    """
    try:
        from . import loop_adapter as _la
    except ImportError:
        import loop_adapter as _la  # type: ignore[no-redef]

    n = _la.parse_loop_passes(loop_passes, env=allow_env)
    om = _la.parse_loop_omega(loop_omega, n, env=allow_env, arch="qwen4")
    if n <= 1:
        return 1, 0.0, None, {}
    resolved = _la.resolve_qwen4_loop_adapter(
        explicit=loop_adapter,
        model_dir=model_dir,
        download=download,
        progress_cb=progress_cb,
        cache_dir=cache_dir,
    )
    env_map = _la.loop_env_overrides(n, om, resolved, think_only=loop_think_only, arch="qwen4")
    return n, om, resolved, env_map


@contextlib.contextmanager
def qwen4_loop_env_scope(
    env_overrides: Optional[Mapping[str, str]] = None,
    *,
    clear_when_off: bool = False,
):
    """Temporarily apply ``YSKN_LOOP_*`` overrides around ``yskn_q4_create()`` and restore afterwards.

    Also stashes/clears the higher-priority ``YSKN_Q4_LOOP_ADAPTER`` override whenever
    ``YSKN_LOOP_ADAPTER`` is explicitly set (without an explicit ``YSKN_Q4_LOOP_ADAPTER`` override)
    or when ``clear_when_off=True``, preventing stale parent env vars from hijacking adapter loading.
    """
    overrides = dict(env_overrides or {})
    if not overrides and not clear_when_off:
        yield
        return
    with _LOOP_ENV_LOCK:
        clear_q4_alias = ("YSKN_LOOP_ADAPTER" in overrides) and ("YSKN_Q4_LOOP_ADAPTER" not in overrides)
        keys = set(overrides.keys()) | (set(_QWEN4_LOOP_ENV_KEYS) if clear_when_off else set())
        if clear_q4_alias:
            keys.add("YSKN_Q4_LOOP_ADAPTER")
        prev: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in keys}
        to_apply: Dict[str, Optional[str]] = {}
        try:
            for k in keys:
                if k in overrides:
                    os.environ[k] = str(overrides[k])
                    to_apply[k] = str(overrides[k])
                elif clear_when_off or (clear_q4_alias and k == "YSKN_Q4_LOOP_ADAPTER"):
                    os.environ.pop(k, None)
                    to_apply[k] = None
            if to_apply:
                _sync_crt_env_win32(to_apply)
            yield
        finally:
            restore_crt: Dict[str, Optional[str]] = {}
            for k, old_v in prev.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v
                restore_crt[k] = old_v
            if restore_crt:
                _sync_crt_env_win32(restore_crt)


def open_qwen4_engine(
    yq4_path: str | os.PathLike[str],
    ple_path: str | os.PathLike[str],
    *,
    plan: Optional[Any] = None,
    max_ctx: Optional[int] = None,
    device: int = 0,
    kv_mode: Optional[int | str] = None,
    ple_mode: Optional[int | str] = None,
    draft_path: Optional[str | os.PathLike[str]] = None,
    draft_mode: Optional[int | str] = None,
    drafter: str = "off",
    vision: bool | str = False,
    vision_auto_unload: bool = True,
    use_graph: bool = True,
    flags: int = 0,
    dll: Optional[str | os.PathLike[str]] = None,
    lib: Optional[Any] = None,
    vram_total_mib: Optional[int] = None,
    vram_free_mib: Optional[int] = None,
    ram_total_mib: Optional[int] = None,
    ram_avail_mib: Optional[int] = None,
    profile: Optional[str] = None,
    gpu: Optional[Any] = None,
    loop_passes: Optional[int] = None,
    loop_adapter: Optional[str | os.PathLike[str]] = None,
    loop_omega: Optional[float] = None,
    loop_think_only: bool = True,
    model_dir: Optional[str | os.PathLike[str]] = None,
    download_loop_adapter: bool = False,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cache_dir: Optional[Path] = None,
) -> Tuple[Qwen4Engine, Any]:
    """Plan VRAM (incorporating ``loop_passes``), wire ``YSKN_LOOP_*`` env, and construct ``Qwen4Engine``.

    Returns ``(engine, plan)``.
    """
    try:
        from . import qwen4_gpu_plan as _qplan
        from . import qwen4_native as _qnat
    except ImportError:
        import qwen4_gpu_plan as _qplan  # type: ignore[no-redef]
        import qwen4_native as _qnat  # type: ignore[no-redef]

    eff_model_dir = Path(model_dir) if model_dir is not None else Path(yq4_path).parent
    n_passes, om, resolved_adapter, loop_env = prepare_qwen4_loop_env(
        loop_passes=loop_passes,
        loop_adapter=loop_adapter,
        loop_omega=loop_omega,
        loop_think_only=loop_think_only,
        model_dir=eff_model_dir,
        download=download_loop_adapter,
        progress_cb=progress_cb,
        cache_dir=cache_dir,
        allow_env=False,
    )

    active_plan = plan
    if active_plan is None:
        w_path = Path(yq4_path)
        w_bytes = w_path.stat().st_size if w_path.is_file() else None
        eff_drafter = drafter
        if eff_drafter == "off" and draft_path is not None:
            eff_drafter = "dflash2_q8"
        active_plan = _qplan.plan_qwen4(
            vram_total_mib=vram_total_mib,
            vram_free_mib=vram_free_mib,
            ram_total_mib=ram_total_mib,
            ram_avail_mib=ram_avail_mib,
            profile=profile,
            weights_bytes=w_bytes,
            max_ctx=max_ctx,
            kv_mode=_qnat.KV_ROTG4 if kv_mode is None else kv_mode,
            ple_mode="auto" if ple_mode is None else ple_mode,
            drafter=eff_drafter,
            vision=vision,
            vision_auto_unload=vision_auto_unload,
            device=device,
            gpu=gpu,
            loop_passes=n_passes,
        )

    eff_max_ctx = int(max_ctx) if max_ctx is not None else int(active_plan.max_ctx)
    eff_kv = active_plan.kv_mode if kv_mode is None else kv_mode
    eff_ple = active_plan.ple_mode if ple_mode is None else ple_mode
    eff_draft_mode = active_plan.draft_mode_code if draft_mode is None else draft_mode
    eff_draft_path = draft_path if eff_draft_mode != _qnat.DRAFT_NONE else None

    with qwen4_loop_env_scope(loop_env, clear_when_off=(n_passes <= 1)):
        eng = _qnat.Qwen4Engine(
            yq4_path,
            ple_path,
            max_ctx=eff_max_ctx,
            device=device,
            kv_mode=eff_kv,
            ple_mode=eff_ple,
            draft_path=eff_draft_path,
            draft_mode=eff_draft_mode,
            use_graph=use_graph,
            flags=flags,
            dll=dll,
            lib=lib,
        )
    eng.plan = active_plan
    eng.loop_env = dict(loop_env)
    eng.loop_passes = n_passes
    eng.loop_omega = om
    eng.loop_adapter_path = resolved_adapter
    return eng, active_plan


# ---- Qwen4 Native Multimodal / Vision Preprocessing & 3D MRoPE Helpers ----------------------------------------------
QWEN4_IMAGE_PART_TYPES = ("image_url", "input_image", "image")
QWEN4_VIDEO_PART_TYPES = ("video", "video_url", "input_video")
QWEN4_VISION_DEFAULT_MAX_TOKENS = 1024
QWEN4_VISION_MAX_TOKENS = 4096
QWEN4_VISION_MAX_IMAGES = 16
QWEN4_VISION_MAX_BYTES = 24 * 1024 * 1024
QWEN4_VISION_MAX_PIXELS = 40_000_000
QWEN4_VISION_MAX_ASPECT = 200
QWEN4_VISION_CACHE_MAX_BYTES = 128 * 1024 * 1024
_STILL_FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP", "TIFF")
_RAW_B64_IMAGE_PREFIXES = (
    "iVBORw0KGgo",  # PNG
    "/9j/",         # JPEG
    "R0lGOD",       # GIF
    "UklGR",        # WEBP
    "Qk",           # BMP
    "SUkq",         # TIFF (LE)
    "TU0A",         # TIFF (BE)
)


def qwen4_smart_resize(
    height: int,
    width: int,
    *,
    factor: int = VISION_STRIDE_PX,
    min_tokens: int = 1,
    max_tokens: int = QWEN4_VISION_DEFAULT_MAX_TOKENS,
) -> Tuple[int, int]:
    """Resize ``(height, width)`` to multiples of ``factor`` (32 px) preserving aspect ratio within ``max_tokens``."""
    h, w, fac = int(height), int(width), int(factor)
    if h <= 0 or w <= 0 or fac <= 0:
        raise ValueError(f"image dimensions and factor must be positive, got ({h}, {w}), factor={fac}")
    if max(h, w) > QWEN4_VISION_MAX_ASPECT * min(h, w):
        raise ValueError(f"image aspect ratio exceeds {QWEN4_VISION_MAX_ASPECT}:1")

    min_tok = max(1, int(min_tokens))
    max_tok = max(min_tok, int(max_tokens))
    min_pixels = min_tok * fac * fac
    max_pixels = max_tok * fac * fac

    h_bar = max(fac, round(h / fac) * fac)
    w_bar = max(fac, round(w / fac) * fac)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(fac, math.floor(h / beta / fac) * fac)
        w_bar = max(fac, math.floor(w / beta / fac) * fac)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = max(fac, math.ceil(h * beta / fac) * fac)
        w_bar = max(fac, math.ceil(w * beta / fac) * fac)

    while (h_bar // fac) * (w_bar // fac) > max_tok:
        if h_bar >= w_bar and h_bar > fac:
            h_bar -= fac
        elif w_bar > fac:
            w_bar -= fac
        else:
            break
    return int(h_bar), int(w_bar)


def qwen4_image_grid_thw(height_px: int, width_px: int, n_frames: int = 1) -> Tuple[int, int, int]:
    """Compute Qwen4 Vision ``(grid_t, grid_h, grid_w)`` for RGB frames with H, W multiples of 32."""
    nf, h, w = int(n_frames), int(height_px), int(width_px)
    if nf <= 0 or h <= 0 or w <= 0 or (h % VISION_STRIDE_PX) != 0 or (w % VISION_STRIDE_PX) != 0:
        raise ValueError(
            f"Qwen4 Vision requires positive n_frames and H, W multiples of {VISION_STRIDE_PX}, got ({nf}, {h}, {w})"
        )
    return ((nf + 1) // 2, h // VISION_PATCH_SIZE, w // VISION_PATCH_SIZE)


def qwen4_vision_token_count(grid_thw: Tuple[int, int, int]) -> int:
    """Merged vision token count ``(t * h * w) // 4`` matching ``q4_vision.hpp``."""
    gt, gh, gw = (int(x) for x in grid_thw)
    if gt <= 0 or gh <= 0 or gw <= 0 or (gh % VISION_SPATIAL_MERGE) != 0 or (gw % VISION_SPATIAL_MERGE) != 0:
        raise ValueError(f"invalid grid_thw={grid_thw}")
    return (gt * gh * gw) // (VISION_SPATIAL_MERGE * VISION_SPATIAL_MERGE)


def compute_qwen4_mrope_positions(
    input_ids: Sequence[int],
    image_grids_thw: Sequence[Tuple[int, int, int]] = (),
    video_grids_thw: Sequence[Tuple[int, int, int]] = (),
    *,
    spatial_merge_size: int = VISION_SPATIAL_MERGE,
    image_token_id: int = IMAGE_PAD_ID,
    video_token_id: int = VIDEO_PAD_ID,
) -> Tuple[np.ndarray, int]:
    """Exact Python mirror of ``q4_vision.hpp::compute_mrope_position_ids`` -> ``(pos_3_T, mrope_delta)``."""
    ids = [int(x) for x in input_ids]
    t_len = len(ids)
    split_videos: List[Tuple[int, int, int]] = []
    for gt, gh, gw in video_grids_thw:
        for _ in range(int(gt)):
            split_videos.append((1, int(gh), int(gw)))
    imgs = [tuple(int(v) for v in g) for g in image_grids_thw]

    pos_t: List[int] = []
    pos_h: List[int] = []
    pos_w: List[int] = []
    img_cursor = 0
    vid_cursor = 0
    cur_pos = 0
    max_pos = -1

    def _tok_type(tid: int) -> int:
        if tid == image_token_id:
            return 1
        if tid == video_token_id:
            return 2
        return 0

    i = 0
    while i < t_len:
        mod = _tok_type(ids[i])
        j = i + 1
        while j < t_len and _tok_type(ids[j]) == mod:
            j += 1
        run_len = j - i
        if mod == 0:
            for k in range(run_len):
                p = cur_pos + k
                pos_t.append(p)
                pos_h.append(p)
                pos_w.append(p)
                if p > max_pos:
                    max_pos = p
            cur_pos += run_len
        else:
            if mod == 1:
                if img_cursor >= len(imgs):
                    raise ValueError("more image token runs than image_grids_thw")
                gt, gh, gw = imgs[img_cursor]
                img_cursor += 1
            else:
                if vid_cursor >= len(split_videos):
                    raise ValueError("more video token runs than video_grids_thw")
                gt, gh, gw = split_videos[vid_cursor]
                vid_cursor += 1
            lh = gh // spatial_merge_size
            lw = gw // spatial_merge_size
            if gt * lh * lw != run_len:
                raise ValueError(f"vision token run length {run_len} != grid_thw ({gt},{gh},{gw}) merged count {gt * lh * lw}")
            for ti in range(gt):
                for hi in range(lh):
                    for wi in range(lw):
                        pt, ph, pw = cur_pos + ti, cur_pos + hi, cur_pos + wi
                        pos_t.append(pt)
                        pos_h.append(ph)
                        pos_w.append(pw)
                        m = max(pt, ph, pw)
                        if m > max_pos:
                            max_pos = m
            cur_pos += max(gh, gw) // spatial_merge_size
        i = j

    delta = (max_pos + 1 - t_len) if t_len > 0 else 0
    pos = np.asarray([pos_t, pos_h, pos_w], dtype=np.int32)
    return pos, int(delta)


def _decode_pil_from_bytes(raw: bytes) -> Any:
    if len(raw) > QWEN4_VISION_MAX_BYTES:
        raise ValueError("image exceeds 24 MiB")
    try:
        from PIL import Image, ImageOps
    except ImportError as ex:
        raise ImportError(
            "Qwen4 image input needs Pillow: pip install Pillow (into the Python that runs yasakani)"
        ) from ex
    Image.init()
    formats = tuple(f for f in _STILL_FORMATS if f in Image.OPEN)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(raw), formats=formats)
        with image:
            if image.width * image.height > QWEN4_VISION_MAX_PIXELS:
                raise ValueError("image exceeds 40 million pixels")
            if max(image.size) > QWEN4_VISION_MAX_ASPECT * min(image.size):
                raise ValueError(f"image aspect ratio exceeds {QWEN4_VISION_MAX_ASPECT}:1")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("only still images are supported")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB")
    except ValueError:
        raise
    except Image.DecompressionBombError:
        raise ValueError("image exceeds 40 million pixels") from None
    except Image.UnidentifiedImageError:
        raise ValueError(f"unsupported image format (supported: {', '.join(_STILL_FORMATS)})") from None
    except Exception as ex:
        raise ValueError(f"the image cannot be decoded ({str(ex)[:120] or type(ex).__name__})") from None


def _looks_like_raw_base64_image(text: str) -> bool:
    s = text.strip()
    if len(s) < 16 or s.startswith(("data:", "http://", "https://", "file://")):
        return False
    return any(s.startswith(pfx) for pfx in _RAW_B64_IMAGE_PREFIXES)


def decode_qwen4_image_source(
    source: Any,
    *,
    allow_local_files: bool | str | os.PathLike[str] = False,
    max_image_tokens: int = QWEN4_VISION_DEFAULT_MAX_TOKENS,
) -> "Qwen4PreparedImage":
    """Decode a data URI, raw base64 image, allowed local path, PIL Image, or RGB ndarray into ``Qwen4PreparedImage``."""
    if isinstance(source, Qwen4PreparedImage):
        return source

    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.uint8)
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"RGB image array must have shape [H, W, 3], got {arr.shape}")
        h_in, w_in = int(arr.shape[0]), int(arr.shape[1])
        h_bar, w_bar = qwen4_smart_resize(h_in, w_in, max_tokens=max_image_tokens)
        if (h_bar, w_bar) != (h_in, w_in):
            from PIL import Image

            resamp = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
            pil_img = Image.fromarray(arr, mode="RGB").resize((w_bar, h_bar), resample=resamp)
            arr = np.asarray(pil_img, dtype=np.uint8)
        rgb4 = np.ascontiguousarray(arr[None, ...], dtype=np.uint8)
        grid = qwen4_image_grid_thw(h_bar, w_bar, 1)
        n_tok = qwen4_vision_token_count(grid)
        digest = hashlib.sha256(rgb4.tobytes() + f"|{grid}".encode("ascii")).hexdigest()
        return Qwen4PreparedImage(rgb_u8=rgb4, grid_thw=grid, n_tokens=n_tok, digest=digest)

    pil_img: Any = None
    if hasattr(source, "convert") and hasattr(source, "size") and hasattr(source, "resize"):
        pil_img = source.convert("RGB")
    elif isinstance(source, (bytes, bytearray)):
        pil_img = _decode_pil_from_bytes(bytes(source))
    elif isinstance(source, str):
        s = source.strip()
        if not s:
            raise ValueError("empty image source")
        if _looks_like_raw_base64_image(s):
            if len(s) > 4 * ((QWEN4_VISION_MAX_BYTES + 2) // 3):
                raise ValueError("image exceeds 24 MiB")
            try:
                raw = base64.b64decode(s, validate=True)
            except Exception as ex:
                raise ValueError(f"invalid base64 image data: {ex}") from None
            pil_img = _decode_pil_from_bytes(raw)
        else:
            # Prefer YASAKANI's shared hardened image reader when available (handles data URIs + safe local paths).
            vmod = sys.modules.get("yasakani.vision")
            if vmod is None:
                try:
                    from . import vision as vmod  # type: ignore[no-redef]
                except Exception:
                    vmod = None
            if vmod is not None and hasattr(vmod, "read_image"):
                pil_img = vmod.read_image(s, allow_local_files=allow_local_files)
            elif s.startswith("data:"):
                header, sep, data = s.partition(",")
                if not sep or not header.startswith("data:image/") or not header.endswith(";base64"):
                    raise ValueError("images must use a base64 data:image URI")
                if len(data) > 4 * ((QWEN4_VISION_MAX_BYTES + 2) // 3):
                    raise ValueError("image exceeds 24 MiB")
                raw = base64.b64decode(data, validate=True)
                pil_img = _decode_pil_from_bytes(raw)
            else:
                url = urlsplit(s)
                drive = len(url.scheme) == 1 and s[1:2] == ":"
                if url.scheme and url.scheme != "file" and not drive:
                    raise ValueError("remote image URLs are not supported; send a data:image/...;base64 URI")
                if not allow_local_files:
                    raise ValueError("only data:image URIs are enabled; local files require --vision-allow-local-files")
                path_str = unquote(url.path) if url.scheme == "file" else s
                if url.scheme == "file" and len(path_str) > 2 and path_str[0] == "/" and path_str[2] == ":":
                    path_str = path_str[1:]
                if path_str.replace("\\", "/").startswith("//"):
                    raise ValueError("network shares and device paths are not supported")
                path = Path(path_str).resolve()
                root = None if allow_local_files is True else Path(allow_local_files).resolve()
                if root is not None and not path.is_relative_to(root):
                    raise ValueError("local image files must be inside the folder given with --vision-allow-local-files")
                raw = path.read_bytes()
                pil_img = _decode_pil_from_bytes(raw)
    else:
        raise ValueError(f"unsupported image source type: {type(source).__name__}")

    w_in, h_in = pil_img.size
    h_bar, w_bar = qwen4_smart_resize(h_in, w_in, max_tokens=max_image_tokens)
    if (w_in, h_in) != (w_bar, h_bar):
        from PIL import Image

        resamp = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
        pil_img = pil_img.resize((w_bar, h_bar), resample=resamp)
    rgb3 = np.asarray(pil_img, dtype=np.uint8)
    rgb4 = np.ascontiguousarray(rgb3[None, ...], dtype=np.uint8)
    grid = qwen4_image_grid_thw(h_bar, w_bar, 1)
    n_tok = qwen4_vision_token_count(grid)
    digest = hashlib.sha256(rgb4.tobytes() + f"|{grid}".encode("ascii")).hexdigest()
    return Qwen4PreparedImage(rgb_u8=rgb4, grid_thw=grid, n_tokens=n_tok, digest=digest)


@dataclass
class Qwen4PreparedImage:
    """Preprocessed still image ready for ``yskn_q4_encode_rgb_u8`` and 3D MRoPE."""

    rgb_u8: np.ndarray  # [1, H, W, 3] contiguous uint8, H & W multiples of 32
    grid_thw: Tuple[int, int, int]  # (1, H // 16, W // 16)
    n_tokens: int  # (H // 32) * (W // 32)
    digest: str  # SHA-256 hex digest


class Qwen4VisionConfig:
    """Lazy on-demand Vision Tower configuration attached to ``Qwen4Runner.vision``.

    Creating this object does NOT import Pillow and does NOT call ``engine.load_vision()``;
    text-only sessions consume 0 bytes of Vision VRAM.
    """

    def __init__(
        self,
        vision_path: str | os.PathLike[str],
        *,
        allow_local_files: bool | str | os.PathLike[str] = False,
        max_image_tokens: int = QWEN4_VISION_DEFAULT_MAX_TOKENS,
        max_request_image_tokens: Optional[int] = None,
        auto_unload: bool = False,
        cache_bytes: int = QWEN4_VISION_CACHE_MAX_BYTES,
    ):
        self.vision_path = str(Path(os.path.abspath(os.fspath(vision_path))))
        if allow_local_files not in (False, None, True):
            allow_local_files = str(Path(os.path.abspath(os.fspath(allow_local_files))))
        self.allow_local_files: bool | str = allow_local_files or False
        self.max_image_tokens = max(1, min(int(max_image_tokens), QWEN4_VISION_MAX_TOKENS))
        default_req_cap = min(8 * self.max_image_tokens, QWEN4_VISION_MAX_IMAGES * QWEN4_VISION_MAX_TOKENS)
        self.max_request_image_tokens = (
            default_req_cap if max_request_image_tokens is None else max(self.max_image_tokens, int(max_request_image_tokens))
        )
        self.auto_unload = bool(auto_unload)
        self._cache_limit = max(0, int(cache_bytes))
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._cache_bytes = 0
        self._cache_lock = threading.Lock()

    def prepare_images(self, sources: Sequence[Any]) -> List[Qwen4PreparedImage]:
        if len(sources) > QWEN4_VISION_MAX_IMAGES:
            raise RequestError(f"at most {QWEN4_VISION_MAX_IMAGES} images are supported per request")
        out: List[Qwen4PreparedImage] = []
        total_toks = 0
        for src in sources:
            try:
                img = decode_qwen4_image_source(
                    src,
                    allow_local_files=self.allow_local_files,
                    max_image_tokens=self.max_image_tokens,
                )
            except (ValueError, ImportError, OSError) as ex:
                raise RequestError(f"image input: {ex}") from ex
            total_toks += img.n_tokens
            if total_toks > self.max_request_image_tokens:
                raise RequestError(
                    f"image input: total image tokens ({total_toks}) exceed per-request limit ({self.max_request_image_tokens})"
                )
            out.append(img)
        return out

    def encode_with_cache(self, engine: Qwen4Engine, img: Qwen4PreparedImage) -> np.ndarray:
        key = f"{self.vision_path}|{img.digest}"
        if self._cache_limit > 0:
            with self._cache_lock:
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
                    return hit
        if not engine.vision_loaded:
            engine.load_vision(self.vision_path)
        embeds = engine.encode_rgb_u8(img.rgb_u8)
        if embeds.shape != (img.n_tokens, VISION_OUT_DIM):
            raise Qwen4Error(
                f"Vision encoder returned shape {embeds.shape}, expected ({img.n_tokens}, {VISION_OUT_DIM})"
            )
        if self._cache_limit > 0 and embeds.nbytes <= self._cache_limit:
            with self._cache_lock:
                prev = self._cache.get(key)
                if prev is not None:
                    self._cache_bytes -= prev.nbytes
                self._cache[key] = embeds
                self._cache.move_to_end(key)
                self._cache_bytes += embeds.nbytes
                while self._cache_bytes > self._cache_limit and self._cache:
                    _, old = self._cache.popitem(last=False)
                    self._cache_bytes -= old.nbytes
        return embeds

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()
            self._cache_bytes = 0

    def close(self) -> None:
        self.clear_cache()


def _extract_image_part_source(part: dict) -> Any:
    ptype = part.get("type")
    if ptype == "image_url":
        val = part.get("image_url")
        if isinstance(val, dict):
            val = val.get("url")
    elif ptype == "input_image":
        val = part.get("image_url", part.get("image"))
        if isinstance(val, dict):
            val = val.get("url")
    else:
        val = part.get("image", part.get("image_url"))
        if isinstance(val, dict):
            val = val.get("url")
    if val is None or (isinstance(val, str) and not val.strip()):
        raise RequestError("an image part needs a non-empty url, base64 payload, or image")
    return val


def extract_qwen4_images(messages: Sequence[dict]) -> Tuple[List[dict], List[Any]]:
    """Extract image parts from OpenAI/Qwen4 messages -> ``(normalized_messages, image_sources)``.

    Text-only messages pass straight through without touching image sources.
    """
    sources: List[Any] = []
    out: List[dict] = []
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        has_media = any(
            isinstance(p, dict) and p.get("type") in (QWEN4_IMAGE_PART_TYPES + QWEN4_VIDEO_PART_TYPES)
            for p in content
        )
        if not has_media:
            out.append(msg)
            continue
        role = msg.get("role")
        parts: List[Any] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in QWEN4_VIDEO_PART_TYPES:
                raise RequestError(f"messages[{i}]: video is not supported (only still images)")
            if isinstance(p, dict) and p.get("type") in QWEN4_IMAGE_PART_TYPES:
                if role not in ("user", "tool"):
                    raise RequestError(f"messages[{i}]: images are supported only in user and tool messages")
                img_idx = len(sources)
                sources.append(_extract_image_part_source(p))
                parts.append({"type": "image", "_q4_img_idx": img_idx})
            else:
                parts.append(p)
        out.append(dict(msg, content=parts))
    return (out if sources else list(messages)), sources


# ---- Strict 2-tuple Prepared Prompt (eliminates 3-tuple unpack regressions) -----------------------------------------
class PreparedQwen4(tuple):
    """Strict 2-tuple ``(prompt_ids, in_reasoning)`` carrying request metadata as attributes.

    Guarantees BOTH:
      * ``prompt, in_reasoning = prepared`` (length is ALWAYS 2!)
      * ``prepared[0]`` -> contiguous ``np.ndarray[int32]`` for ``server.py``'s ``PrefixCacheIndex``
    """

    def __new__(
        cls,
        prompt_ids: np.ndarray,
        in_reasoning: bool,
        *,
        reasoning_effort: Optional[str] = None,
        tools: Optional[List[dict]] = None,
        tool_choice: Optional[str] = None,
        response_format: Optional[dict] = None,
        segments: Optional[list] = None,
        images: Sequence[Qwen4PreparedImage] = (),
    ) -> "PreparedQwen4":
        arr = np.ascontiguousarray(np.asarray(prompt_ids, dtype=np.int32).ravel())
        self = super().__new__(cls, (arr, bool(in_reasoning)))
        self.reasoning_effort = reasoning_effort
        self.tools = tools
        self.tool_choice = tool_choice
        self.response_format = response_format
        self.segments = segments
        self.images: Tuple[Qwen4PreparedImage, ...] = tuple(images)
        return self


# ---- Sampling Helper ------------------------------------------------------------------------------------------------
def _engine_suppressed_ids(eng: Any) -> Sequence[int] | np.ndarray:
    arr = getattr(eng, "_suppress_arr", None)
    if isinstance(arr, np.ndarray) and arr.size > 0:
        return arr
    attr = getattr(eng, "suppressed_ids", ())
    raw = attr() if callable(attr) else attr
    if not raw:
        return ()
    if isinstance(raw, (tuple, list, np.ndarray)):
        return raw
    return tuple(int(x) for x in raw)


def _engine_suppress_set(eng: Any) -> FrozenSet[int] | Set[int]:
    sset = getattr(eng, "_suppress_set", None)
    if isinstance(sset, (frozenset, set)):
        return sset
    ids = _engine_suppressed_ids(eng)
    return frozenset(ids) if len(ids) > 0 else frozenset()


def sample_logits(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    allowed_ids: Optional[Sequence[int] | np.ndarray] = None,
    suppressed_ids: Optional[Sequence[int] | np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Deterministic greedy or temperature / top-k / min-p / top-p sampling (backed by :class:`UnifiedSampler`)."""
    cfg = SamplingConfig(
        temperature=float(temperature),
        top_p=float(top_p) if top_p is not None else 1.0,
        top_k=max(0, int(top_k or 0)),
        min_p=float(min_p or 0.0),
        top_k_cap=None,
    )
    sampler = UnifiedSampler(cfg, draw_mode="exact_f64")
    sampler.rng = rng if rng is not None else np.random.default_rng()
    return sampler.sample(logits, allowed_ids=allowed_ids, suppressed_ids=suppressed_ids)


# ---- Qwen4 Native XML Tool-Call Constrained FSM ---------------------------------------------------------------------
def _get_yasakani_grammar() -> Any:
    mod = sys.modules.get("yasakani.grammar")
    if mod is not None:
        return mod
    try:
        import yasakani.grammar as gmod  # type: ignore[import-not-found]

        return gmod
    except Exception:
        return None


def _get_loopguard() -> Any:
    mod = sys.modules.get("yasakani.loopguard")
    if mod is not None:
        return mod
    try:
        from . import loopguard as lgmod
        return lgmod
    except Exception:
        try:
            import yasakani.loopguard as lgmod  # type: ignore[import-not-found]
            return lgmod
        except Exception:
            return None


def _is_cancelled(engine: Any, cancel_cb: Optional[Callable[[], bool]]) -> bool:
    if getattr(engine, "_cancelled", False):
        return True
    if cancel_cb is not None:
        try:
            if cancel_cb():
                engine.cancel()
                return True
        except Exception:
            pass
    return False


_XML_WS_AROUND_TAG_RE = re.compile(r"[ \t]*(</?(?:function|parameter)(?:=[^>\r\n]*)?>)[ \t]*")
_XML_EMPTY_PARAM_RE = re.compile(r"(<parameter=[^>\r\n]*>)\n(</parameter>)")


def _parse_qwen4_tool_call_relaxed(inner_block: str, tools: Sequence[dict] | None = None) -> Optional[Dict[str, Any]]:
    """Parse Qwen4 XML tool call, tolerating spaces/tabs around tags and 0-newline empty parameters."""
    call = parse_qwen4_tool_call(inner_block, tools)
    if call is not None:
        return call
    norm = inner_block.replace("\r\n", "\n")
    norm = _XML_WS_AROUND_TAG_RE.sub(r"\1", norm).strip(" \t")
    if not norm.startswith("\n"):
        norm = "\n" + norm
    if not norm.endswith("\n"):
        norm = norm + "\n"
    norm = re.sub(r"\n[ \t]*\n(?=</?(?:function|parameter))", "\n", norm)
    norm = _XML_EMPTY_PARAM_RE.sub(r"\1\n\n\2", norm)
    return parse_qwen4_tool_call(norm, tools)


class _StandaloneTokenMaskCache:
    """Minimal fallback ``TokenMaskCache`` when ``yasakani.grammar`` is not on ``sys.path``."""

    def __init__(self, tok: Qwen4Tokenizer, special_ids: Iterable[int]):
        self.vocab_size = tok.vocab_size
        special = frozenset(int(i) for i in special_ids)
        self.texts = tok.decode_batch([[i] for i in range(self.vocab_size)], skip_special_tokens=False)
        self.by_first_char: Dict[str, List[Tuple[int, str]]] = {}
        safe_str: List[int] = []
        str_special: List[Tuple[int, str]] = []
        for tid, s in enumerate(self.texts):
            if tid in special or not s or "\ufffd" in s:
                continue
            self.by_first_char.setdefault(s[0], []).append((tid, s))
            if '"' not in s and "\\" not in s:
                if all(ord(c) >= 0x20 for c in s):
                    safe_str.append(tid)
            else:
                q = s.find('"')
                b = s.find("\\")
                idx = b if q < 0 else (q if b < 0 else min(q, b))
                if all(ord(c) >= 0x20 for c in s[:idx]):
                    str_special.append((tid, s))
        self.safe_str_char_ids = np.asarray(safe_str, dtype=np.int32)
        self.str_special = str_special

    def token_text(self, token_id: int) -> str:
        tid = int(token_id)
        return self.texts[tid] if 0 <= tid < len(self.texts) else ""

    def allowed_token_ids(
        self,
        gram: Any,
        state: Any,
        *,
        eos_ids: Sequence[int] = (),
        ignore_eos: bool = False,
        extra_ids: Sequence[int] = (),
    ) -> np.ndarray:
        specific, any_safe_str, _ = gram.state_first_chars(state)
        parts: List[np.ndarray] = []
        picked: List[int] = []
        seen: Set[int] = set()
        if any_safe_str:
            if self.safe_str_char_ids.size:
                parts.append(self.safe_str_char_ids)
            for tid, text in self.str_special:
                if gram.advance(state, text) is not None:
                    picked.append(tid)
                    seen.add(tid)
        for ch in specific:
            if any_safe_str and ch in ('"', "\\"):
                continue
            for tid, text in self.by_first_char.get(ch, ()):
                if tid in seen:
                    continue
                if gram.advance(state, text) is not None:
                    picked.append(tid)
                    seen.add(tid)
        if not ignore_eos and eos_ids and gram.is_accepting(state):
            for eid in eos_ids:
                ie = int(eid)
                if 0 <= ie < self.vocab_size and ie not in seen:
                    picked.append(ie)
                    seen.add(ie)
        for xid in extra_ids:
            ix = int(xid)
            if 0 <= ix < self.vocab_size and ix not in seen:
                picked.append(ix)
                seen.add(ix)
        if picked:
            parts.append(np.asarray(picked, dtype=np.int32))
        if not parts:
            return np.zeros(0, dtype=np.int32)
        if len(parts) == 1:
            return parts[0]
        return np.unique(np.concatenate(parts))


class Qwen4XmlToolGrammar:
    """Character-level FSM enforcing Qwen4's native XML tool call interior.

    Generates strictly valid payloads between ``<tool_call>`` (248058) and
    ``</tool_call>`` (248059)::

        \\n<function=NAME>\\n
        <parameter=KEY>\\n
        VALUE\\n
        </parameter>\\n
        </function>\\n

    Respects JSON-Schema ``required`` properties and delegates non-string typed
    parameters (``integer``, ``number``, ``boolean``, ``array``, ``object``,
    ``null``) to ``yasakani.grammar.SchemaGrammar`` when available.
    """

    def __init__(self, tools: Sequence[dict], *, gmod: Any = None):
        if not tools:
            raise ValueError("Qwen4XmlToolGrammar requires at least one tool")
        self._gmod = gmod
        self._funcs: List[Tuple[str, Tuple[Tuple[str, Optional[str], Any], ...], FrozenSet[str]]] = []
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
                continue
            name = fn["name"]
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
            props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
            req = frozenset(k for k in (params.get("required") or []) if isinstance(k, str))
            prop_specs: List[Tuple[str, Optional[str], Any]] = []
            for k, pschema in props.items():
                kind = _schema_type(pschema)
                sub_gram = None
                if gmod is not None and kind in ("integer", "number", "boolean", "array", "object", "null"):
                    try:
                        sub_gram = gmod.SchemaGrammar(pschema, trailing_ws=0)
                    except Exception:
                        sub_gram = None
                prop_specs.append((str(k), kind, sub_gram))
            # Ensure any required key missing from properties is still representable
            known_keys = {k for k, _, _ in prop_specs}
            for rk in sorted(req - known_keys):
                prop_specs.append((rk, "string", None))
            self._funcs.append((name, tuple(prop_specs), req))
        if not self._funcs:
            raise ValueError("Qwen4XmlToolGrammar found no valid function definitions")
        self._initial: FrozenSet[tuple] = frozenset(self._enter_ws(("OPEN_FUNC",)))

    def initial_state(self) -> FrozenSet[tuple]:
        return self._initial

    def _enter_lit(self, text: str, nxt: tuple) -> List[tuple]:
        if not text:
            return self._enter_cont(nxt)
        return [(("LIT", text, 0), nxt)]

    def _enter_ws(self, nxt: tuple) -> List[tuple]:
        """Allow zero or more spaces/tabs/newlines (never ``\\r``) before ``nxt``."""
        return [(("WS",), nxt)] + self._enter_cont(nxt)

    def _enter_cont(self, cont: tuple) -> List[tuple]:
        tag = cont[0]
        if tag == "DONE":
            return [(("DONE",), ())]
        if tag == "OPEN_FUNC":
            return self._enter_lit("<function=", ("PICK_NAME",))
        if tag == "PICK_NAME":
            out: List[tuple] = []
            for idx, (name, _, _) in enumerate(self._funcs):
                out.extend(self._enter_lit(name + ">", ("AFTER_FUNC_OPEN", idx)))
            return out
        if tag == "AFTER_FUNC_OPEN":
            _, idx = cont
            return self._enter_ws(("PARAMS", idx, frozenset()))
        if tag == "PARAMS":
            _, idx, seen = cont
            _, prop_specs, req = self._funcs[idx]
            out = []
            if req.issubset(seen):
                out.extend(self._enter_lit("</function>", ("AFTER_FUNC_CLOSE",)))
            for p_idx, (key, _, _) in enumerate(prop_specs):
                if key not in seen:
                    out.extend(self._enter_lit(f"<parameter={key}>", ("AFTER_PARAM_OPEN", idx, p_idx, seen | {key})))
            return out
        if tag == "AFTER_FUNC_CLOSE":
            return self._enter_ws(("DONE",))
        if tag == "AFTER_PARAM_OPEN":
            _, idx, p_idx, nxt_seen = cont
            return [(("HTAB_NL",), ("VAL_START", idx, p_idx, nxt_seen))]
        if tag == "CLOSE_PARAM":
            _, after_param = cont
            return self._enter_lit("</parameter>", ("AFTER_PARAM_CLOSE", after_param))
        if tag == "AFTER_PARAM_CLOSE":
            _, after_param = cont
            return self._enter_ws(after_param)
        if tag == "VAL_START":
            _, idx, p_idx, nxt_seen = cont
            _, kind, sub_gram = self._funcs[idx][1][p_idx]
            after = ("PARAMS", idx, nxt_seen)
            if sub_gram is not None:
                return [(("SUB", idx, p_idx, sub_gram.initial_state()), after)]
            # String value: allows empty string (direct `</parameter>` or `\n</parameter>`),
            # spaces/tabs (`\t`), and printable characters (never `\r` or other control chars).
            return [(("RAW_VAL", 0), after)] + self._enter_lit("</parameter>", ("AFTER_PARAM_CLOSE", after))
        return []

    def _step_thread(self, th: tuple, ch: str) -> List[tuple]:
        frame, cont = th
        ft = frame[0]
        if ft == "DONE":
            return []
        if ft == "WS":
            if ch in (" ", "\t", "\n"):
                return [(("WS",), cont)] + self._enter_cont(cont)
            return []
        if ft == "HTAB_NL":
            if ch in (" ", "\t"):
                return [(("HTAB_NL",), cont)]
            if ch == "\n":
                return self._enter_cont(cont)
            return []
        if ft == "LIT":
            _, text, pos = frame
            if ch != text[pos]:
                return []
            if pos + 1 == len(text):
                return self._enter_cont(cont)
            return [(("LIT", text, pos + 1), cont)]
        if ft == "RAW_VAL":
            n_chars = frame[1]
            out: List[tuple] = []
            if ord(ch) >= 0x20 or ch == "\t":
                out.append((("RAW_VAL", min(n_chars + 1, 2)), cont))
            elif ch == "\n":
                out.extend(self._enter_ws(("CLOSE_PARAM", cont)))
            return out
        if ft == "SUB":
            _, idx, p_idx, sub_st = frame
            sub_gram = self._funcs[idx][1][p_idx][2]
            out = []
            nxt_sub = sub_gram.advance_char(sub_st, ch)
            if nxt_sub is not None:
                out.append((("SUB", idx, p_idx, nxt_sub), cont))
            if ch == "\n" and sub_gram.is_accepting(sub_st):
                out.extend(self._enter_ws(("CLOSE_PARAM", cont)))
            return out
        return []

    def advance_char(self, state: FrozenSet[tuple], ch: str) -> Optional[FrozenSet[tuple]]:
        if not state:
            return None
        nxt: Set[tuple] = set()
        for th in state:
            for res in self._step_thread(th, ch):
                nxt.add(res)
        return frozenset(nxt) if nxt else None

    def advance(self, state: FrozenSet[tuple], text: str) -> Optional[FrozenSet[tuple]]:
        cur: Optional[FrozenSet[tuple]] = state
        for ch in text:
            if cur is None:
                return None
            cur = self.advance_char(cur, ch)
        return cur

    def is_accepting(self, state: Optional[FrozenSet[tuple]]) -> bool:
        return bool(state) and any(th[0][0] == "DONE" for th in state)

    def state_first_chars(self, state: FrozenSet[tuple]) -> Tuple[FrozenSet[str], bool, bool]:
        chars: Set[str] = set()
        any_safe_str = False
        # Always report any_cap=True when any_safe_str is True so TokenMaskCache uses
        # generic advance() filtering instead of SchemaGrammar's STR_BODY tuple fast-path.
        any_cap = False
        for frame, _ in state:
            ft = frame[0]
            if ft == "LIT":
                chars.add(frame[1][frame[2]])
            elif ft == "WS":
                chars.update((" ", "\t", "\n"))
            elif ft == "HTAB_NL":
                chars.update((" ", "\t", "\n"))
            elif ft == "RAW_VAL":
                any_safe_str = True
                any_cap = True
                chars.update(('"', "\\", "\t", "\n"))
            elif ft == "SUB":
                _, idx, p_idx, sub_st = frame
                sub_gram = self._funcs[idx][1][p_idx][2]
                sc, s_str, _ = sub_gram.state_first_chars(sub_st)
                chars.update(sc)
                if s_str:
                    any_safe_str = True
                    any_cap = True
                if sub_gram.is_accepting(sub_st):
                    chars.add("\n")
        return frozenset(chars), any_safe_str, any_cap


class _SuppressedArray(np.ndarray):
    """1-D int32 ndarray with unambiguous truthiness (``size > 0``) for orchestrator ``arr or fallback`` expressions."""

    def __bool__(self) -> bool:
        return bool(self.size > 0)


def _make_qwen4_adapter_and_dialect(engine: Any, formatter: Any, vision: Any):
    """Build Qwen4EngineAdapter + Qwen4Dialect lazily to avoid circular import with ``families.qwen4``."""
    from .families.qwen4 import Qwen4Dialect, Qwen4EngineAdapter, _Qwen4OutputStreamAdapter

    class _Qwen4RunnerStream(_Qwen4OutputStreamAdapter):
        @property
        def reasoning_count(self) -> int:
            return int(self.reasoning_tokens)

    class _Qwen4RunnerDialect(Qwen4Dialect):
        def __init__(self, fmt_or_tok: Any) -> None:
            if isinstance(fmt_or_tok, Qwen4ChatFormatter) or (
                hasattr(fmt_or_tok, "tok") and hasattr(fmt_or_tok, "encoder")
            ):
                self.fmt: Any = fmt_or_tok
            else:
                self.fmt = Qwen4ChatFormatter(fmt_or_tok)
            self.tok = self.fmt.tok
            raw_eos = getattr(self.fmt, "eos_ids", EOS_IDS)
            self.eos_ids = tuple(int(x) for x in raw_eos) if isinstance(raw_eos, (tuple, list)) else EOS_IDS
            self.think_start_id = int(getattr(self.fmt, "think_start", THINK_OPEN_ID))
            self.think_end_id = int(getattr(self.fmt, "think_end", THINK_CLOSE_ID))
            self.tool_call_open_id = int(getattr(self.fmt, "tool_call_open", TOOL_CALL_OPEN_ID))
            self.tool_call_close_id = int(getattr(self.fmt, "tool_call_close", TOOL_CALL_CLOSE_ID))
            raw_digs = getattr(self.fmt, "digit_ids", None)
            self.digit_ids = (
                np.asarray(raw_digs, dtype=np.int32)
                if raw_digs is not None
                else np.zeros(0, dtype=np.int32)
            )
            self._mask_cache = None
            self._mask_cache_lock = threading.Lock()

        def create_output_stream(
            self,
            prepared: Any,
            params: ChatParams,
            *,
            eos_ids: Tuple[int, ...],
            force_answer_mode: bool = False,
            strip_g4_header: Optional[bool] = None,
        ) -> _Qwen4RunnerStream:
            from .opencc_filter import should_convert_answer

            in_r = False if force_answer_mode else bool(prepared.in_reasoning)
            return _Qwen4RunnerStream(
                self.tok,
                in_r,
                tools=params.tools,
                hidden_ids=eos_ids,
                convert_answer=should_convert_answer(params),
            )

    class _Qwen4RunnerAdapter(Qwen4EngineAdapter):
        def __init__(self, eng: Any, *, vision: Any = None, default_eos_ids: Tuple[int, ...] = EOS_IDS) -> None:
            super().__init__(eng, vision=vision)
            self._default_eos_ids: Tuple[int, ...] = tuple(int(x) for x in default_eos_ids) if default_eos_ids else EOS_IDS
            self._active_visual: Any = None
            self._last_prefill_res: Any = None

        @property
        def eos_ids(self) -> Tuple[int, ...]:
            raw = getattr(self._engine, "eos_ids", None)
            return tuple(int(x) for x in raw) if raw else self._default_eos_ids

        def wrap_peer(self, peer_engine: Any) -> "_Qwen4RunnerAdapter":
            peer = _Qwen4RunnerAdapter(peer_engine, vision=self._vision, default_eos_ids=self._default_eos_ids)
            peer._active_visual = self._active_visual
            return peer

        @property
        def suppressed_array(self) -> Optional[np.ndarray]:
            arr = super().suppressed_array
            return None if arr is None else arr.view(_SuppressedArray)

        def prefill_logits(self, prompt_ids: np.ndarray, *, reset: bool = True, visual: Any = None) -> np.ndarray:
            eff_vis = visual if visual is not None else self._active_visual
            res = self.prefill(prompt_ids, visual=eff_vis, want_logits=True)
            self._last_prefill_res = res
            assert res.first_logits is not None
            return res.first_logits

        def step_logits(self, token_id: int) -> np.ndarray:
            self._engine.step(int(token_id))
            return self._engine.get_logits(copy=True)

    dialect = _Qwen4RunnerDialect(formatter)
    return _Qwen4RunnerAdapter(engine, vision=vision, default_eos_ids=dialect.eos_ids), dialect


def _coerce_chat_params(p: Any, *, max_tokens_override: Optional[int] = None) -> ChatParams:
    if isinstance(p, ChatParams) and max_tokens_override is None:
        return p
    return ChatParams(
        messages=list(p.messages),
        max_tokens=int(max_tokens_override if max_tokens_override is not None else getattr(p, "max_tokens", 32768)),
        temperature=float(getattr(p, "temperature", QWEN4_DEFAULT_TEMPERATURE)),
        top_p=float(getattr(p, "top_p", QWEN4_DEFAULT_TOP_P)),
        top_k=int(getattr(p, "top_k", QWEN4_DEFAULT_TOP_K) or 0),
        min_p=float(getattr(p, "min_p", 0.0) or 0.0),
        seed=getattr(p, "seed", None),
        stop=list(getattr(p, "stop", None) or ()),
        ignore_eos=bool(getattr(p, "ignore_eos", False)),
        loop_guard=bool(getattr(p, "loop_guard", True)),
        thinking_budget=int(getattr(p, "thinking_budget", 0) or 0),
        template_kwargs=dict(getattr(p, "template_kwargs", None) or {}),
        tools=getattr(p, "tools", None),
        tool_choice=getattr(p, "tool_choice", None),
        response_format=getattr(p, "response_format", None),
        parallel_tool_calls=bool(getattr(p, "parallel_tool_calls", True)),
    )


# ---- Qwen4Runner (drop-in replacement for server.py / cli.py) -------------------------------------------------------
class Qwen4Runner:
    """OpenAI-compatible chat runner for Qwen4-35B-A3B (thin shim over :class:`TurnOrchestrator`)."""

    supports_cancel_cb = True
    sampling_defaults: Dict[str, float] = dict(QWEN4_SAMPLING_DEFAULTS)

    def __init__(
        self,
        engine: Qwen4Engine,
        formatter: Qwen4ChatFormatter | Qwen4Tokenizer,
        *,
        seed0: int = 1,
        vision: Any = None,
        vision_path: Optional[str | os.PathLike[str]] = None,
        vision_allow_local_files: bool | str | os.PathLike[str] = False,
        vision_max_image_tokens: Optional[int] = None,
        vision_max_request_image_tokens: Optional[int] = None,
        vision_auto_unload: bool = False,
        model_id: str = "qwen4-35b-a3b",
        loop_passes: Optional[int] = None,
        loop_adapter: Optional[str | os.PathLike[str]] = None,
        loop_omega: Optional[float] = None,
        loop_think_only: bool = True,
        draft_policy: str = "auto",
        say: Optional[Callable[[str], None]] = None,
    ):
        dp = str(draft_policy or "auto").strip().lower()
        if dp not in QWEN4_DRAFT_POLICIES:
            raise ValueError(f"unsupported draft_policy={draft_policy!r}; expected one of {QWEN4_DRAFT_POLICIES}")

        self.engine = engine
        eff_vision_path = (
            vision_path
            if vision_path is not None
            else (
                getattr(engine, "vision_path", None)
                or getattr(engine, "vision_file", None)
                or getattr(engine, "_vision_path", None)
            )
        )
        if vision is None and eff_vision_path is not None:
            self._vision: Any = Qwen4VisionConfig(
                eff_vision_path,
                allow_local_files=vision_allow_local_files,
                max_image_tokens=(
                    QWEN4_VISION_DEFAULT_MAX_TOKENS
                    if vision_max_image_tokens is None
                    else int(vision_max_image_tokens)
                ),
                max_request_image_tokens=vision_max_request_image_tokens,
                auto_unload=vision_auto_unload,
            )
        else:
            self._vision = vision

        self._adapter, self._dialect = _make_qwen4_adapter_and_dialect(engine, formatter, self._vision)
        self._dialect.set_live_fed_ids_provider(lambda: getattr(self.engine, "_fed_ids", ()))
        self.fmt = self._dialect.fmt
        self.tok = self._dialect.tok
        self.model_id = model_id
        self.eos_ids = self._dialect.eos_ids

        # Module-level time lookup so unittest mock.patch on qwen4_runner.time.perf_counter works dynamically.
        clock_fn = lambda: time.perf_counter()
        self._draft_policy = AdaptiveCostDraftPolicy(
            mode=dp,  # type: ignore[arg-type]
            draft_mode_name=DRAFT_MODE_NAMES.get(getattr(engine, "draft_mode", 0), "DFlash2"),
            draft_block_size=int(getattr(engine, "draft_block_size", 0) or 0),
            supports_spec_sampling=bool(getattr(engine, "supports_spec_sampling", False)),
            say=say,
            clock=clock_fn,
        )
        self._orch = TurnOrchestrator(
            self._adapter,
            self._dialect,
            draft_policy=self._draft_policy,
            vision=self._vision,
            seed0=seed0,
            clock=clock_fn,
            context_margin=CONTEXT_MARGIN,
            min_output_room=0,
            min_tool_output_room=0,
            full_vocab_sampling=True,
            sampler_draw_mode="exact_f64",
            supports_response_format=True,
        )

        self.loop_think_only = bool(loop_think_only)
        self.loop_adapter: Optional[Path] = (
            Path(loop_adapter).expanduser().resolve()
            if loop_adapter is not None
            else getattr(engine, "loop_adapter_path", None)
        )
        if loop_passes is not None:
            try:
                from . import loop_adapter as _la
            except ImportError:
                import loop_adapter as _la  # type: ignore[no-redef]
            self.loop_passes = _la.parse_loop_passes(loop_passes, env=False)
            self.loop_omega = _la.parse_loop_omega(loop_omega, self.loop_passes, env=False, arch="qwen4")
            if self.loop_passes > 1 and self.loop_adapter is not None:
                self.loop_env: Dict[str, str] = _la.loop_env_overrides(
                    self.loop_passes, self.loop_omega, self.loop_adapter,
                    think_only=self.loop_think_only, arch="qwen4",
                )
            else:
                self.loop_env = dict(getattr(engine, "loop_env", None) or {})
        else:
            lp_info = getattr(engine, "loop_info", None)
            if callable(lp_info):
                try:
                    self.loop_passes, self.loop_omega = lp_info()
                except Exception:
                    self.loop_passes = int(getattr(engine, "loop_passes", 1) or 1)
                    self.loop_omega = float(getattr(engine, "loop_omega", 0.0) or 0.0)
            else:
                self.loop_passes = int(getattr(engine, "loop_passes", 1) or 1)
                self.loop_omega = float(getattr(engine, "loop_omega", 0.0) or 0.0)
            self.loop_env = dict(getattr(engine, "loop_env", None) or {})

    @property
    def vision(self) -> Any:
        return self._vision

    @property
    def committed_turn_cache(self) -> Any:
        return getattr(self.tok, "committed_turn_cache", None)

    @vision.setter
    def vision(self, value: Any) -> None:
        self._vision = value
        self._orch.vision = value
        self._adapter._vision = value

    @property
    def draft_policy(self) -> str:
        return self._draft_policy.mode

    @draft_policy.setter
    def draft_policy(self, value: str) -> None:
        dp = str(value or "auto").strip().lower()
        if dp not in QWEN4_DRAFT_POLICIES:
            raise ValueError(f"unsupported draft_policy={value!r}; expected one of {QWEN4_DRAFT_POLICIES}")
        self._draft_policy.mode = dp  # type: ignore[assignment]

    @property
    def _baseline_step_ms(self) -> Optional[float]:
        return self._draft_policy.baseline_step_ms

    @_baseline_step_ms.setter
    def _baseline_step_ms(self, value: Optional[float]) -> None:
        self._draft_policy.baseline_step_ms = value

    @property
    def _auto_spec_disabled(self) -> bool:
        """Always ``False``: runtime latency-based auto-disable was removed (retained for compatibility)."""
        return self._draft_policy.auto_spec_disabled

    @_auto_spec_disabled.setter
    def _auto_spec_disabled(self, value: bool) -> None:
        self._draft_policy.auto_spec_disabled = value

    @property
    def _say(self) -> Optional[Callable[[str], None]]:
        return self._draft_policy.say

    @_say.setter
    def _say(self, value: Optional[Callable[[str], None]]) -> None:
        self._draft_policy.say = value

    @property
    def _spec_graph_warmed(self) -> bool:
        return self._draft_policy.spec_graph_warmed

    @_spec_graph_warmed.setter
    def _spec_graph_warmed(self, value: bool) -> None:
        self._draft_policy._spec_graph_warmed = bool(value)

    def next_seed(self) -> int:
        return self._orch.next_seed()

    @staticmethod
    def configure_server_config(
        cfg: Any,
        *,
        loop_passes: Optional[int] = None,
        loop_omega: Optional[float] = None,
        loop_think_only: Optional[bool] = None,
    ) -> Any:
        """Apply Qwen4 defaults (and optional LOOPthinking metadata) onto a ``yasakani.server.ServerConfig``."""
        return configure_server_config(
            cfg,
            loop_passes=loop_passes,
            loop_omega=loop_omega,
            loop_think_only=loop_think_only,
        )

    def _get_mask_cache(self) -> Any:
        return self._dialect.get_mask_cache(eos_ids=self.eos_ids, suppressed_ids=self._adapter.suppressed_set)

    def warmup(self, say: Optional[Callable[[str], None]] = None) -> None:
        if say is not None and self._draft_policy.say is None:
            self._draft_policy.say = say
        self._orch.warmup(say=None)
        if say is not None:
            say(f"Qwen4-35B-A3B warm-up ok (KV={self.engine.kv_bytes_per_tok} B/tok, PLE={self.engine.ple_mode_name})")

    def prepare(self, p: Any) -> PreparedQwen4:
        """Render & tokenize messages using official Qwen4 anti-injection segment encoding.

        Returns a strict 2-tuple ``PreparedQwen4(prompt_ids, in_reasoning)``.
        Text-only requests never import Pillow or touch the Vision Tower.
        """
        turn = self._dialect.prepare_turn(p, vision=self._vision, max_ctx=self.engine.max_ctx)
        assert isinstance(turn.legacy_tuple, PreparedQwen4)
        return turn.legacy_tuple

    def prepare_checked(self, p: Any) -> PreparedQwen4:
        """``prepare()`` plus context-limit check raising ``ContextLengthError`` on overflow."""
        prepared = self.prepare(p)
        prompt_ids, _ = prepared  # Strict 2-tuple unpack verified here too!
        if len(prompt_ids) >= self.engine.max_ctx - CONTEXT_MARGIN:
            raise context_length_error(len(prompt_ids), self.engine.max_ctx)
        return prepared

    def unload_vision(self) -> None:
        """Explicitly release on-demand Vision Tower GPU VRAM."""
        if self.engine is not None and self.engine.vision_loaded:
            self.engine.unload_vision()
        if self._vision is not None and hasattr(self._vision, "clear_cache"):
            self._vision.clear_cache()

    def close(self) -> None:
        self._orch.close()

    def _pick_next_token(
        self,
        eng: Qwen4Engine,
        greedy_tok: int,
        *,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        rng: np.random.Generator,
    ) -> int:
        sup_set = _engine_suppress_set(eng)
        cfg = SamplingConfig(
            temperature=float(temperature),
            top_p=float(top_p) if top_p is not None else 1.0,
            top_k=max(0, int(top_k or 0)),
            min_p=float(min_p or 0.0),
            top_k_cap=None,
        )
        sampler = UnifiedSampler(cfg, draw_mode="exact_f64")
        sampler.rng = rng if rng is not None else np.random.default_rng()
        eng_arr = getattr(eng, "_suppress_arr", None)
        sup_arr = eng_arr if (isinstance(eng_arr, np.ndarray) and eng_arr.size > 0) else None
        return sampler.pick_from_greedy_or_logits(
            int(greedy_tok),
            lambda: eng.get_logits(copy=False),
            suppressed_set=frozenset(sup_set) if sup_set else frozenset(),
            suppressed_arr=sup_arr,
        )

    def run(
        self,
        p: Any,
        emit: Callable[[str, Any], None],
        prepared: Optional[PreparedQwen4] = None,
        eng: Optional[Qwen4Engine] = None,
        cancel_cb: Optional[Callable[[], bool]] = None,
    ) -> Usage:
        """Run one chat completion request end-to-end and return ``Usage``."""
        prep = prepared if prepared is not None else self.prepare_checked(p)
        prompt = prep[0]
        mm_images = tuple(getattr(prep, "images", ()) or ())
        rf = getattr(p, "response_format", None)
        want_rf = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
        target_eng = self.engine if eng is None else eng
        max_tok_override: Optional[int] = None
        if want_rf:
            ctx_room = int(target_eng.max_ctx) - 1 - int(len(prompt))
            if ctx_room <= 0:
                return Usage(prompt_tokens=int(len(prompt)), completion_tokens=0, finish="length")
            max_tok_override = min(max(1, int(getattr(p, "max_tokens", 32768))), ctx_room)
        run_params = _coerce_chat_params(p, max_tokens_override=max_tok_override)

        active_adapter = self._adapter if eng is None else self._adapter.wrap_peer(eng)
        active_adapter._active_visual = mm_images if mm_images else None
        active_adapter._last_prefill_res = None
        try:
            usage = self._orch.run(
                run_params,
                emit,
                prepared=prep,
                eng=active_adapter,
                cancel_cb=cancel_cb,
            )
            last_pre = active_adapter._last_prefill_res
            if last_pre is not None:
                if usage.cached_tokens == 0 and last_pre.cached_tokens > 0:
                    usage.cached_tokens = min(int(last_pre.cached_tokens), max(0, int(usage.prompt_tokens)))
                    usage.snap_mode = int(last_pre.snap_mode)
                if usage.vision is None and last_pre.vision_stats:
                    usage.vision = dict(last_pre.vision_stats)
            usage.cached_tokens = min(max(0, int(usage.cached_tokens)), max(0, int(usage.prompt_tokens)))
            return usage
        finally:
            active_adapter._active_visual = None
            active_adapter._last_prefill_res = None
