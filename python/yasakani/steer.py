# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Parsing, validation, and CPU reference math for stackable directional steering specs (`--steer`)."""
from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ._native import YasakaniError


@dataclass(frozen=True)
class SteerSpec:
    """Parsed `--steer FILE[:scale=S,attn=A,ffn=F,norm=0|1]` specification."""

    raw: str
    path: str
    scale: float = 1.0
    has_attn: bool = False
    attn: float = 1.0
    has_ffn: bool = False
    ffn: float = 1.0
    has_norm: bool = False
    preserve_norm: bool = False
    has_alpha: bool = False
    alpha: float = 1.0
    has_tau_shift: bool = False
    tau_shift: float = 0.0


def _parse_finite_float(raw: str, opt_name: str) -> float:
    if not raw:
        raise YasakaniError("Invalid --steer option %r: empty value" % opt_name)
    try:
        v = float(raw)
    except ValueError as ex:
        raise YasakaniError("Invalid --steer option %r: expected finite float, got %r" % (opt_name, raw)) from ex
    if not math.isfinite(v):
        raise YasakaniError("Invalid --steer option %r: expected finite float, got %r" % (opt_name, raw))
    return v


def _parse_bool_flag(raw: str, opt_name: str) -> bool:
    low = raw.lower()
    if low in ("1", "true"):
        return True
    if low in ("0", "false"):
        return False
    raise YasakaniError("Invalid --steer option %r: expected 0 or 1, got %r" % (opt_name, raw))


def parse_steer_spec(raw: str) -> SteerSpec:
    """Parse ``FILE[:scale=S,attn=A,ffn=F,norm=0|1,alpha=A,tau_shift=T]`` preserving Windows ``C:\\...`` drive letters."""
    if not raw:
        raise YasakaniError("Invalid --steer specification: empty string")
    colon = raw.rfind(":")
    win_drive = (
        colon == 1
        and raw[0].isalpha()
        and (len(raw) == 2 or raw[2] in ("/", "\\"))
    )
    if colon == -1 or win_drive:
        return SteerSpec(raw=raw, path=raw)

    path = raw[:colon]
    opts = raw[colon + 1 :]
    if not path:
        raise YasakaniError("Invalid --steer specification (missing file path): %s" % raw)
    if not opts:
        raise YasakaniError("Invalid --steer specification (trailing : without options): %s" % raw)

    scale = 1.0
    has_attn = False
    attn = 1.0
    has_ffn = False
    ffn = 1.0
    has_norm = False
    preserve_norm = False
    has_alpha = False
    alpha = 1.0
    has_tau_shift = False
    tau_shift = 0.0

    for item in opts.split(","):
        if not item:
            raise YasakaniError("Invalid --steer option (empty clause) in: %s" % raw)
        if "=" not in item:
            raise YasakaniError("Invalid --steer option %r (expected key=value)" % item)
        k, v = item.split("=", 1)
        if not k or not v:
            raise YasakaniError("Invalid --steer option %r (expected key=value)" % item)
        kl = k.lower()
        if kl == "scale":
            scale = _parse_finite_float(v, "scale")
        elif kl == "attn":
            has_attn = True
            attn = _parse_finite_float(v, "attn")
        elif kl == "ffn":
            has_ffn = True
            ffn = _parse_finite_float(v, "ffn")
        elif kl == "norm":
            has_norm = True
            preserve_norm = _parse_bool_flag(v, "norm")
        elif kl == "alpha":
            has_alpha = True
            alpha = _parse_finite_float(v, "alpha")
        elif kl == "tau_shift":
            has_tau_shift = True
            tau_shift = _parse_finite_float(v, "tau_shift")
        else:
            raise YasakaniError(
                "Invalid --steer option key %r (expected scale, attn, ffn, norm, alpha, or tau_shift)" % k
            )

    return SteerSpec(
        raw=raw,
        path=path,
        scale=scale,
        has_attn=has_attn,
        attn=attn,
        has_ffn=has_ffn,
        ffn=ffn,
        has_norm=has_norm,
        preserve_norm=preserve_norm,
        has_alpha=has_alpha,
        alpha=alpha,
        has_tau_shift=has_tau_shift,
        tau_shift=tau_shift,
    )


def sanitize_steer_spec(raw: str) -> str:
    """Strip directory prefixes from a ``--steer`` spec while keeping basename and inline ``:opts``."""
    try:
        spec = parse_steer_spec(raw)
        path = spec.path
        suffix = raw[len(path) :] if raw.startswith(path + ":") else ""
    except YasakaniError:
        path, suffix = raw, ""
    norm = path.replace("\\", "/").rstrip("/")
    base = norm.rsplit("/", 1)[-1] if norm else path
    return base + suffix


def steer_specs_from_args(args: Any) -> Tuple[str, ...]:
    """Resolve repeatable ``--steer`` CLI options or ``$YASAKANI_STEER`` (separated by ``;`` or newline)."""
    given = getattr(args, "steer", None)
    if given:
        out: List[str] = []
        for s in given:
            txt = str(s).strip()
            if not txt:
                raise YasakaniError("--steer specification must not be empty")
            out.append(txt)
        return tuple(out)
    env_val = (os.environ.get("YASAKANI_STEER") or "").strip()
    if not env_val:
        return ()
    # Never split on `:` because `:scale=...` uses colons for inline options.
    parts: List[str] = []
    for line in env_val.splitlines():
        for chunk in line.split(";"):
            c = chunk.strip()
            if c:
                parts.append(c)
    return tuple(parts)


def _looks_like_safetensors(raw_bytes: bytes) -> bool:
    if len(raw_bytes) < 10:
        return False
    hdr_len = struct.unpack_from("<Q", raw_bytes, 0)[0]
    if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > len(raw_bytes):
        return False
    hdr_slice = raw_bytes[8 : 8 + hdr_len]
    for b in hdr_slice:
        if b in (32, 9, 10, 13):
            continue
        return b == ord("{")
    return False


def _decode_safetensor(hdr: Dict[str, Any], blob: bytes, name: str):
    import numpy as np

    if name not in hdr or not isinstance(hdr[name], dict):
        raise YasakaniError("Missing steer_v1 tensor: %s" % name)
    entry = hdr[name]
    dtype = entry.get("dtype")
    shape = entry.get("shape")
    offsets = entry.get("data_offsets")
    if not isinstance(dtype, str) or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
        raise YasakaniError("Invalid steer_v1 tensor header for: %s" % name)
    try:
        shape_ints = [int(d) for d in shape]
        off0, off1 = int(offsets[0]), int(offsets[1])
    except (TypeError, ValueError) as ex:
        raise YasakaniError("Invalid steer_v1 tensor metadata for: %s" % name) from ex
    if any(d < 0 for d in shape_ints) or off0 < 0 or off1 < off0 or off1 > len(blob):
        raise YasakaniError("Truncated or invalid steer_v1 tensor bounds for: %s" % name)

    numel = 1
    for d in shape_ints:
        numel *= d
    raw_view = memoryview(blob)[off0:off1]
    if dtype == "F32":
        if len(raw_view) != numel * 4:
            raise YasakaniError("Invalid steer_v1 F32 byte size for: %s" % name)
        arr = np.frombuffer(raw_view, dtype="<f4").reshape(shape_ints).astype(np.float32, copy=True)
    elif dtype == "F16":
        if len(raw_view) != numel * 2:
            raise YasakaniError("Invalid steer_v1 F16 byte size for: %s" % name)
        arr = np.frombuffer(raw_view, dtype="<f2").reshape(shape_ints).astype(np.float32)
    elif dtype == "BF16":
        if len(raw_view) != numel * 2:
            raise YasakaniError("Invalid steer_v1 BF16 byte size for: %s" % name)
        u16 = np.frombuffer(raw_view, dtype="<u2").reshape(shape_ints)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        arr = u32.view(np.float32).copy()
    else:
        raise YasakaniError("Unsupported steer_v1 tensor dtype %r for: %s" % (dtype, name))

    if not np.all(np.isfinite(arr)):
        raise YasakaniError("Non-finite float values in steer_v1 tensor: %s" % name)
    return arr


def _parse_meta_int(meta: Dict[str, Any], key: str) -> int:
    if key not in meta:
        raise YasakaniError("Missing steer_v1 metadata key: %s" % key)
    val = meta[key]
    if isinstance(val, bool):
        raise YasakaniError("Invalid steer_v1 metadata %s=%r" % (key, val))
    try:
        out = int(val)
    except (TypeError, ValueError) as ex:
        raise YasakaniError("Invalid steer_v1 integer metadata %s=%r" % (key, val)) from ex
    if out <= 0:
        raise YasakaniError("Invalid non-positive steer_v1 metadata %s=%r" % (key, val))
    return out


def _parse_meta_bool(meta: Dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in meta:
        return default
    val = meta[key]
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        return _parse_bool_flag(val, key)
    raise YasakaniError("Invalid steer_v1 boolean metadata %s=%r" % (key, val))


def _load_steer_v1_subblock(
    hdr: Dict[str, Any],
    blob: bytes,
    prefix: str,
    num_layers: int,
    hidden_size: int,
    block_mult: float,
):
    import numpy as np

    k_in = f"{prefix}_in"
    k_out = f"{prefix}_out"
    k_sc = f"{prefix}_scale"
    has_in = k_in in hdr
    has_out = k_out in hdr
    has_sc = k_sc in hdr
    if not has_in:
        if has_out or has_sc:
            raise YasakaniError("Invalid steer_v1: %s_out/_scale present without %s" % (prefix, k_in))
        return None

    arr_in = _decode_safetensor(hdr, blob, k_in)
    if arr_in.ndim == 2 and arr_in.shape == (num_layers, hidden_size):
        arr_in = arr_in[:, np.newaxis, :]
    elif arr_in.ndim != 3 or arr_in.shape[0] != num_layers or arr_in.shape[2] != hidden_size:
        raise YasakaniError(
            "Invalid steer_v1 shape for %s: %r (expected [%d, K, %d])"
            % (k_in, tuple(arr_in.shape), num_layers, hidden_size)
        )
    k_rank = int(arr_in.shape[1])

    if has_out:
        arr_out = _decode_safetensor(hdr, blob, k_out)
        if arr_out.ndim == 2 and arr_out.shape == (num_layers, hidden_size):
            arr_out = arr_out[:, np.newaxis, :]
        if arr_out.shape != arr_in.shape:
            raise YasakaniError("Invalid steer_v1 shape mismatch between %s and %s" % (k_in, k_out))
    else:
        arr_out = arr_in

    if has_sc:
        sc_raw = _decode_safetensor(hdr, blob, k_sc)
        if sc_raw.shape == (num_layers,):
            scales = np.repeat(sc_raw[:, np.newaxis], k_rank, axis=1) * np.float32(block_mult)
        elif sc_raw.shape == (num_layers, k_rank):
            scales = sc_raw * np.float32(block_mult)
        else:
            raise YasakaniError(
                "Invalid steer_v1 shape for %s: %r (expected [%d] or [%d, %d])"
                % (k_sc, tuple(sc_raw.shape), num_layers, num_layers, k_rank)
            )
    else:
        scales = np.full((num_layers, k_rank), np.float32(block_mult), dtype=np.float32)

    return dict(
        vec_in=np.ascontiguousarray(arr_in, dtype=np.float32),
        vec_out=np.ascontiguousarray(arr_out, dtype=np.float32),
        scales=np.ascontiguousarray(scales, dtype=np.float32),
    )


def _load_steer_v2_cast_subblock(
    hdr: Dict[str, Any],
    blob: bytes,
    prefix: str,
    num_layers: int,
    hidden_size: int,
    alpha_mult: float,
    tau_shift: float,
) -> Optional[Dict[str, Any]]:
    import numpy as np

    k_g = f"{prefix}_gate"
    k_a = f"{prefix}_add"
    k_t = f"{prefix}_tau"
    k_c = f"{prefix}_cap"
    k_al = f"{prefix}_alpha"
    has_g, has_a, has_t = k_g in hdr, k_a in hdr, k_t in hdr
    if not has_g and not has_a and not has_t:
        if k_c in hdr or k_al in hdr:
            raise YasakaniError(f"Invalid steer_v2: {prefix}_cap/_alpha present without {k_g}")
        return None
    if not (has_g and has_a and has_t):
        raise YasakaniError(f"Invalid steer_v2: {prefix}_gate, _add, and _tau must all be present")

    def norm_mat(arr: np.ndarray, name: str) -> np.ndarray:
        if arr.ndim == 2 and arr.shape == (num_layers, hidden_size):
            return arr[:, np.newaxis, :]
        if arr.ndim == 3 and arr.shape[0] == num_layers and arr.shape[2] == hidden_size and arr.shape[1] > 0:
            return arr
        raise YasakaniError(f"Invalid steer_v2 shape for {name}: {tuple(arr.shape)}")

    def load_lm(name: str, m_rank: int, default_val: float, mult: float, shift: float) -> np.ndarray:
        if name not in hdr:
            arr = np.full((num_layers, m_rank), np.float32(default_val * mult + shift), dtype=np.float32)
        else:
            raw = _decode_safetensor(hdr, blob, name)
            if raw.shape == (num_layers,):
                arr = (np.repeat(raw[:, np.newaxis], m_rank, axis=1) * np.float32(mult) + np.float32(shift)).astype(
                    np.float32
                )
            elif raw.shape == (num_layers, m_rank):
                arr = (raw * np.float32(mult) + np.float32(shift)).astype(np.float32)
            else:
                raise YasakaniError(f"Invalid steer_v2 scalar shape for {name}: {tuple(raw.shape)}")
        if not np.all(np.isfinite(arr)):
            raise YasakaniError(f"Non-finite float in steer_v2 scalar {name}")
        return arr

    gate = norm_mat(_decode_safetensor(hdr, blob, k_g), k_g).copy()
    add = norm_mat(_decode_safetensor(hdr, blob, k_a), k_a).copy()
    if add.shape != gate.shape:
        raise YasakaniError(f"Invalid steer_v2 shape mismatch between {k_g} and {k_a}")
    m_rank = int(gate.shape[1])
    gnorm = np.linalg.norm(gate.astype(np.float64), axis=-1, keepdims=True)
    gate = np.where(
        gnorm > 1e-8,
        gate.astype(np.float64) / np.maximum(gnorm, 1e-8),
        gate.astype(np.float64),
    ).astype(np.float32)
    tau = load_lm(k_t, m_rank, 0.0, 1.0, tau_shift)
    cap = load_lm(k_c, m_rank, 1.0, 1.0, 0.0)
    alpha = load_lm(k_al, m_rank, 1.0, alpha_mult, 0.0)
    if np.any(cap < 0.0):
        raise YasakaniError(f"Invalid negative steer_v2 cap in {k_c}")
    return dict(
        gate=np.ascontiguousarray(gate, dtype=np.float32),
        add=np.ascontiguousarray(add, dtype=np.float32),
        tau=np.ascontiguousarray(tau, dtype=np.float32),
        cap=np.ascontiguousarray(cap, dtype=np.float32),
        alpha=np.ascontiguousarray(alpha, dtype=np.float32),
    )


def load_steer_data(
    raw_spec: str,
    *,
    hidden_size: Optional[int] = None,
    num_layers: Optional[int] = None,
) -> Dict[str, Any]:
    """Load and validate a ``steer_v1`` / ``steer_v2`` ``.safetensors`` or raw ``.f32`` ``[L, D]`` steering spec."""
    import numpy as np

    spec = parse_steer_spec(raw_spec)
    p = Path(spec.path)
    if not p.is_file():
        raise YasakaniError("Steering file not found: %s" % p)
    try:
        raw_bytes = p.read_bytes()
    except OSError as ex:
        raise YasakaniError("Cannot read steering file %s: %s" % (p, ex)) from ex

    lower_name = p.name.lower()
    is_st = lower_name.endswith(".safetensors") or (
        not lower_name.endswith(".f32") and _looks_like_safetensors(raw_bytes)
    )
    if is_st:
        if len(raw_bytes) < 8:
            raise YasakaniError("Truncated steer_v1 safetensors file: %s" % p)
        hdr_len = struct.unpack_from("<Q", raw_bytes, 0)[0]
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024 or 8 + hdr_len > len(raw_bytes):
            raise YasakaniError("Invalid steer_v1 safetensors header length in: %s" % p)
        try:
            hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as ex:
            raise YasakaniError("Malformed safetensors header in %s: %s" % (p, ex)) from ex
        if not isinstance(hdr, dict) or not isinstance(hdr.get("__metadata__"), dict):
            raise YasakaniError("Missing __metadata__ object in steer_v1 safetensors: %s" % p)
        meta = hdr["__metadata__"]
        fmt_val = meta.get("format")
        if fmt_val not in ("steer_v1", "steer_v2"):
            raise YasakaniError(
                "Unsupported steer format %r (expected steer_v1 or steer_v2) in: %s" % (fmt_val, p)
            )
        site = meta.get("site", "subblock")
        if site != "subblock":
            raise YasakaniError("Unsupported steer site %r (expected subblock) in: %s" % (site, p))
        file_d = _parse_meta_int(meta, "hidden_size")
        file_l = _parse_meta_int(meta, "num_layers")
        if hidden_size is not None and file_d != int(hidden_size):
            raise YasakaniError("steer hidden_size=%d does not match model hidden_size=%d (%s)" % (file_d, hidden_size, p))
        if num_layers is not None and file_l != int(num_layers):
            raise YasakaniError("steer num_layers=%d does not match model num_layers=%d (%s)" % (file_l, num_layers, p))

        eff_norm = spec.preserve_norm if spec.has_norm else _parse_meta_bool(meta, "preserve_norm", False)
        attn_mult = float(spec.scale) * (float(spec.attn) if spec.has_attn else 1.0)
        ffn_mult = float(spec.scale) * (float(spec.ffn) if spec.has_ffn else 1.0)
        alpha_extra = float(spec.alpha) if spec.has_alpha else 1.0
        tau_shift = float(spec.tau_shift) if spec.has_tau_shift else 0.0
        blob = raw_bytes[8 + hdr_len :]
        attn = _load_steer_v1_subblock(hdr, blob, "attn", file_l, file_d, attn_mult)
        ffn = _load_steer_v1_subblock(hdr, blob, "ffn", file_l, file_d, ffn_mult)
        attn_cast = (
            _load_steer_v2_cast_subblock(hdr, blob, "attn", file_l, file_d, attn_mult * alpha_extra, tau_shift)
            if fmt_val == "steer_v2"
            else None
        )
        ffn_cast = (
            _load_steer_v2_cast_subblock(hdr, blob, "ffn", file_l, file_d, ffn_mult * alpha_extra, tau_shift)
            if fmt_val == "steer_v2"
            else None
        )
        if attn is None and ffn is None and attn_cast is None and ffn_cast is None:
            raise YasakaniError("Invalid steer file (no erasure or CAST tensors present): %s" % p)
        if attn is not None:
            attn["preserve_norm"] = eff_norm
        if ffn is not None:
            ffn["preserve_norm"] = eff_norm
        if attn_cast is not None:
            if attn is None:
                attn = {"preserve_norm": eff_norm}
            attn["cast"] = attn_cast
        if ffn_cast is not None:
            if ffn is None:
                ffn = {"preserve_norm": eff_norm}
            ffn["cast"] = ffn_cast
        return dict(
            format=fmt_val,
            spec=spec,
            num_layers=file_l,
            hidden_size=file_d,
            preserve_norm=eff_norm,
            attn=attn,
            ffn=ffn,
        )

    # Raw `.f32` (`[L, D]`): backward-compat with `ds4-steer` (`ffn=1.0, attn=0.0, norm=0` defaults).
    if len(raw_bytes) == 0 or (len(raw_bytes) % 4) != 0:
        raise YasakaniError("Invalid raw .f32 steering byte size (%d bytes) in: %s" % (len(raw_bytes), p))
    vecs = np.frombuffer(raw_bytes, dtype="<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(vecs)):
        raise YasakaniError("Non-finite float values in raw .f32 steering file: %s" % p)
    n_floats = int(vecs.size)
    if num_layers is not None and hidden_size is not None:
        want = int(num_layers) * int(hidden_size)
        if n_floats != want:
            raise YasakaniError(
                "Invalid raw .f32 size for %s (expected [%d, %d] = %d floats, got %d)"
                % (p, num_layers, hidden_size, want, n_floats)
            )
        file_l, file_d = int(num_layers), int(hidden_size)
    elif hidden_size is not None:
        if n_floats % int(hidden_size) != 0:
            raise YasakaniError("Raw .f32 float count %d not divisible by hidden_size=%d (%s)" % (n_floats, hidden_size, p))
        file_d = int(hidden_size)
        file_l = n_floats // file_d
    elif num_layers is not None:
        if n_floats % int(num_layers) != 0:
            raise YasakaniError("Raw .f32 float count %d not divisible by num_layers=%d (%s)" % (n_floats, num_layers, p))
        file_l = int(num_layers)
        file_d = n_floats // file_l
    else:
        file_l = 1
        file_d = n_floats

    mat = vecs.reshape(file_l, 1, file_d)
    eff_norm = spec.preserve_norm if spec.has_norm else False
    attn_mult = float(spec.scale) * (float(spec.attn) if spec.has_attn else 0.0)
    ffn_mult = float(spec.scale) * (float(spec.ffn) if spec.has_ffn else 1.0)
    return dict(
        format="raw_f32",
        spec=spec,
        num_layers=file_l,
        hidden_size=file_d,
        preserve_norm=eff_norm,
        attn=dict(
            vec_in=mat,
            vec_out=mat,
            scales=np.full((file_l, 1), np.float32(attn_mult), dtype=np.float32),
            preserve_norm=eff_norm,
        ),
        ffn=dict(
            vec_in=mat,
            vec_out=mat,
            scales=np.full((file_l, 1), np.float32(ffn_mult), dtype=np.float32),
            preserve_norm=eff_norm,
        ),
    )


def validate_steer_specs(
    specs: Sequence[str],
    *,
    hidden_size: Optional[int] = None,
    num_layers: Optional[int] = None,
) -> List[SteerSpec]:
    """Validate syntax, file presence, headers, and geometry across all stacked ``--steer`` specs."""
    parsed: List[SteerSpec] = []
    cur_l = num_layers
    cur_d = hidden_size
    for raw in specs:
        loaded = load_steer_data(raw, hidden_size=cur_d, num_layers=cur_l)
        if loaded["format"] in ("steer_v1", "steer_v2"):
            cur_l = loaded["num_layers"]
            cur_d = loaded["hidden_size"]
        parsed.append(loaded["spec"])
    # Second pass guarantees raw .f32 files match dimensions discovered from later steer_v1 specs too.
    if cur_l is not None and cur_d is not None and len(parsed) > 1:
        for raw in specs:
            load_steer_data(raw, hidden_size=cur_d, num_layers=cur_l)
    return parsed


def apply_steer_numpy(
    y: Any,
    loaded_specs: Sequence[Dict[str, Any]],
    layer: int,
    site: str,
):
    """Exact CPU FP32 reference matching ``k_q4_steer_subblock_smem`` across stacked steering specs."""
    import numpy as np

    if site not in ("attn", "ffn"):
        raise ValueError(f"site must be attn or ffn, got {site!r}")
    cur = np.array(y, dtype=np.float32, copy=True)
    for entry in loaded_specs:
        sub = entry.get(site)
        if sub is None:
            continue
        preserve = bool(sub.get("preserve_norm", entry.get("preserve_norm", False)))
        cast = sub.get("cast")
        has_erasure = "vec_in" in sub

        y_in = cur.copy()
        y_out = cur.copy()
        norm_before = (
            np.sqrt(np.sum(y_in * y_in, axis=-1, keepdims=True))
            if (preserve or cast is not None)
            else None
        )
        edited = np.zeros(y_in.shape[:-1] + (1,), dtype=bool)
        if has_erasure:
            scales = sub["scales"][layer]
            q_mat = sub["vec_in"][layer]
            p_mat = sub["vec_out"][layer]
            for k in range(int(q_mat.shape[0])):
                sc = np.float32(scales[k])
                if float(sc) == 0.0:
                    continue
                qk = q_mat[k]
                pk = p_mat[k]
                ck = np.sum(y_in * qk, axis=-1, keepdims=True, dtype=np.float32)
                wk = sc * ck
                tok_edit = wk != np.float32(0.0)
                if np.any(tok_edit):
                    edited |= tok_edit
                    y_out = y_out - wk * pk
        if cast is not None:
            g_mat = cast["gate"][layer]
            v_mat = cast["add"][layer]
            taus = cast["tau"][layer]
            caps = cast["cap"][layer]
            alphas = cast["alpha"][layer]
            for m in range(int(g_mat.shape[0])):
                al = np.float32(alphas[m])
                cap_v = np.float32(caps[m])
                if float(al) == 0.0 or float(cap_v) <= 0.0:
                    continue
                gm = g_mat[m]
                vm = v_mat[m]
                gsum = np.sum(y_in * gm, axis=-1, keepdims=True, dtype=np.float32)
                cos_val = np.where(
                    norm_before > np.float32(1e-8),
                    gsum / np.maximum(norm_before, np.float32(1e-8)),
                    np.float32(0.0),
                )
                excess = cos_val - np.float32(taus[m])
                trig = excess > np.float32(0.0)
                if np.any(trig):
                    clamped = np.minimum(np.maximum(excess, np.float32(0.0)), cap_v)
                    coeff = al * clamped
                    tok_edit = trig & (coeff != np.float32(0.0))
                    if np.any(tok_edit):
                        edited |= tok_edit
                        y_out = y_out + np.where(tok_edit, coeff * vm, np.float32(0.0))
        if preserve and np.any(edited):
            norm_after = np.sqrt(np.sum(y_out * y_out, axis=-1, keepdims=True))
            mask = edited & (norm_after > np.float32(1e-8))
            safe_after = np.where(mask, norm_after, np.float32(1.0))
            y_out = np.where(mask, y_out * (norm_before / safe_after), y_out)
        cur = y_out.astype(np.float32, copy=False)
    return cur
