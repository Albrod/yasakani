#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""lnord_common.py — Unified YASAKANI LNORD, FWHT, LDLQ, packing, and block quantizer core.

Single canonical implementation shared across YASAKANI converters:
  - Mulberry32 sign streams and 512-point Sylvester Walsh-Hadamard rotations
  - Second-order LDLQ Cholesky inverse factor, 2x2 feedback tables, and block/matrix encoders
  - Bit-exact `row`, `warp`, and 16-byte `lno` uint4 stream packing/unpacking (K in {4, 6, 8, 10})
  - Universal trellis value-table loader and quadratic proxy error evaluator
  - Deterministic unified block quantizers: MXFP8, NVFP4, and Q8_32 (NumPy and PyTorch)

Pure NumPy/stdlib functions work without PyTorch installed; PyTorch is imported lazily only
when a tensor function is called.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Sequence

import numpy as np

if TYPE_CHECKING:
    import torch

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

# ---- Canonical LNORD / FWHT / LDLQ constants ----
SIGN_SEED: int = 7
FWHT_BLOCK: int = 512
STATE_BITS: int = 12
SEQ_WEIGHTS: int = 256
T: int = SEQ_WEIGHTS
STEPS: int = 128
TAPS: int = 8
DAMP_IN: float = 0.03
DAMP_OUT: float = 1.0
SCALE512: np.float32 = np.float32(0.04419417382415922)  # 1 / sqrt(512)
BODY_BITS: tuple[int, ...] = (4, 6, 8, 10)

# ---- Canonical FP8 / FP4 constants ----
E4M3_MAX: float = 448.0
NVFP4_DEN: float = 2688.0
E2M1_BOUNDS: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
E2M1_VALS: np.ndarray = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_e4m3_table() -> np.ndarray:
    t = np.zeros(256, dtype=np.float64)
    for b in range(256):
        e, m = (b >> 3) & 0xF, b & 7
        if e == 0:
            v = (m / 8.0) * (2.0**-6)
        elif e == 15 and m == 7:
            v = float("nan")
        else:
            v = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        t[b] = -v if (b & 0x80) else v
    return t.astype(np.float32)


E4M3: np.ndarray = _build_e4m3_table()
DEFAULT_THREADS: int = max(1, min(32, os.cpu_count() or 1))

_TORCH_MOD: Any = None


def _require_torch(caller: str) -> Any:
    """Import and cache PyTorch on first use, raising a clear error if unavailable."""
    global _TORCH_MOD
    if _TORCH_MOD is None:
        try:
            import torch as _torch
        except ImportError as exc:
            raise RuntimeError(f"PyTorch is required for {caller}()") from exc
        _TORCH_MOD = _torch
    return _TORCH_MOD


def _is_torch_tensor(obj: Any) -> bool:
    if isinstance(obj, np.ndarray):
        return False
    mod = _TORCH_MOD
    if mod is None:
        import sys
        mod = sys.modules.get("torch")
    return mod is not None and isinstance(obj, mod.Tensor)


# ============================================================================
# 1. Signs & 512-Point Sylvester Walsh-Hadamard Rotation
# ============================================================================
def sign_stream(n: int, offset: int = 0, seed: int = SIGN_SEED) -> np.ndarray:
    """Exact ``mulberry32_7919_13`` sign vector (+1.0 / -1.0 float32) matching FORMAT.md."""
    if n < 0:
        raise ValueError(f"sign_stream length must be >= 0, got {n}")
    if offset < 0:
        raise ValueError(f"sign_stream offset must be >= 0, got {offset}")
    if n == 0:
        return np.empty(0, dtype=np.float32)
    s0 = ((int(seed) & 0xFFFFFFFF) * 7919 + 13) & 0xFFFFFFFF
    if s0 == 0:
        s0 = 0x9E3779B9
    k = np.arange(offset + 1, offset + n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        t = (np.uint32(s0) + k.astype(np.uint32) * np.uint32(0x6D2B79F5)).astype(np.uint32)
        t = ((t ^ (t >> np.uint32(15))) * (t | np.uint32(1))).astype(np.uint32)
        t = (t ^ (t + (t ^ (t >> np.uint32(7))) * (t | np.uint32(61)))).astype(np.uint32)
        t = t ^ (t >> np.uint32(14))
    return np.where(t < np.uint32(0x80000000), -1.0, 1.0).astype(np.float32)


def sign_vectors(n_in: int, m_out: int, seed: int = SIGN_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(s_in [n_in], s_out [m_out])`` from one contiguous ``mulberry32_7919_13`` stream."""
    both = sign_stream(n_in + m_out, offset=0, seed=seed)
    return both[:n_in].copy(), both[n_in:].copy()


def fwht512_rows(x: "torch.Tensor", s: "torch.Tensor", inverse: bool = False) -> "torch.Tensor":
    """Blockwise 512-point Sylvester FWHT along the last dim of float32 tensor ``x``.

    Forward: ``H_n (x * s)``.  Inverse: ``(H_n x) * s``.
    """
    torch = _require_torch("fwht512_rows")
    assert x.dtype == torch.float32 and x.shape[-1] % FWHT_BLOCK == 0, (x.dtype, x.shape)
    shp = x.shape
    s_dev = s.to(device=x.device, dtype=torch.float32)
    v = x if inverse else x * s_dev
    v = v.reshape(-1, shp[-1] // FWHT_BLOCK, FWHT_BLOCK).clone()
    h = 1
    while h < FWHT_BLOCK:
        v = v.view(-1, shp[-1] // FWHT_BLOCK, FWHT_BLOCK // (2 * h), 2, h)
        a, b = v[..., 0, :], v[..., 1, :]
        v = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    v = v.reshape(shp) * float(SCALE512)
    return v * s_dev if inverse else v


def rotate_weight(
    w: "torch.Tensor",
    si: "torch.Tensor",
    so: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Transform ``W`` into rotated coordinates ``H_n D_out W D_in H_n`` (or ``W D_in H_n`` if ``so is None``)."""
    a = fwht512_rows(w.float().contiguous(), si, inverse=False)
    if so is None:
        return a.contiguous()
    return fwht512_rows(a.t().contiguous(), so, inverse=False).t().contiguous()


def inverse_rotate(
    q: "torch.Tensor",
    si: "torch.Tensor",
    so: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Transform rotated matrix ``M`` (``[R, C]`` or ``[B, R, C]``) back to model coordinates."""
    if so is not None:
        a = fwht512_rows(q.transpose(-2, -1).contiguous(), so, inverse=True).transpose(-2, -1).contiguous()
    else:
        a = q.float().contiguous()
    return fwht512_rows(a, si, inverse=True).contiguous()


def rotate_stat(h: "torch.Tensor", s: "torch.Tensor") -> "torch.Tensor":
    """Rotate symmetric covariance matrix ``H`` into stored coordinates: ``H_n D H D H_n``."""
    h = fwht512_rows(h.float().contiguous(), s, inverse=False)
    h = fwht512_rows(h.t().contiguous(), s, inverse=False).t().contiguous()
    return (h + h.t()) * 0.5


# ============================================================================
# 2. Value Tables & Trellis / LDLQ Primitives
# ============================================================================
def sym_dtype(K: int) -> type[np.unsignedinteger]:
    """In-memory symbol dtype: ``uint8`` for ``K <= 8``, ``uint16`` for ``K > 8``."""
    return np.uint8 if K <= 8 else np.uint16


def load_value_tables(
    path: Path | str = DATA_DIR,
    ks: Sequence[int] = BODY_BITS,
) -> dict[int, np.ndarray]:
    """Load universal trellis value tables for ``ks`` as raw little-endian ``uint16 [8192]``."""
    data_dir = Path(path)
    out: dict[int, np.ndarray] = {}
    for K in ks:
        k_int = int(K)
        p = data_dir / f"value_table_k{k_int}.bin"
        if not p.is_file():
            raise FileNotFoundError(f"Missing trellis value table: {p}")
        raw = np.fromfile(p, dtype="<u2")
        if raw.size != (2 << STATE_BITS):
            raise ValueError(f"{p}: expected {2 << STATE_BITS} uint16 entries, got {raw.size}")
        out[k_int] = raw
    return out


def feedback_tables(Cb: np.ndarray, taps: int = TAPS) -> np.ndarray:
    """2x2 error-feedback matrices ``[128, taps, 2, 2]`` flattened fp32 from upper triangular factor ``Cb``."""
    Cb = np.asarray(Cb, np.float32)
    lam = np.zeros((STEPS, taps, 2, 2), np.float32)
    d = np.diag(Cb)
    for i in range(1, taps + 1):
        j = np.arange(i, STEPS)
        a = j - i
        for rr in range(2):
            row = 2 * a + rr
            for cc in range(2):
                lam[j, i - 1, rr, cc] = Cb[row, 2 * j + cc] / d[row]
    return lam.reshape(-1)


def upper_factor_of_inverse(
    H64: "torch.Tensor",
    damp: float = DAMP_IN,
    *,
    auto_escalate: bool = False,
) -> "torch.Tensor":
    """Compute upper-triangular ``C`` with ``(H + damp * mean(diag(H)) * I)^-1 = C^T C`` in fp64, returned fp32.

    When ``auto_escalate=False`` (default), executes the exact Cholesky path of ``yskn_convert.py``.
    When ``auto_escalate=True``, symmetrizes ``H64`` and enables the 10-step 2x damping escalation
    plus diagonal fallback matching ``lnord_codec.py``.
    """
    torch = _require_torch("upper_factor_of_inverse")
    if not auto_escalate:
        H = H64.clone()
        H.diagonal().add_(damp * float(H.diagonal().mean()))
        Lc = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(Lc)
        Hinv = 0.5 * (Hinv + Hinv.T)
        return torch.linalg.cholesky(Hinv, upper=True).float()

    H_orig = 0.5 * (H64 + H64.T)
    diag_mean = float(H_orig.diagonal().mean())
    if not math.isfinite(diag_mean) or diag_mean <= 1e-30:
        return torch.eye(H64.shape[0], dtype=torch.float32, device=H64.device)
    cur_damp = max(float(damp), 1e-4)
    for _ in range(10):
        H = H_orig.clone()
        H.diagonal().add_(cur_damp * diag_mean)
        try:
            Lc = torch.linalg.cholesky(H)
            Hinv = torch.cholesky_inverse(Lc)
            Hinv = 0.5 * (Hinv + Hinv.T)
            return torch.linalg.cholesky(Hinv, upper=True).float()
        except RuntimeError:
            cur_damp *= 2.0
    d = H_orig.diagonal().clamp(min=diag_mean * 0.05)
    return torch.diag(torch.rsqrt(d)).float()


def input_side(
    HI64: "torch.Tensor",
    taps: int = TAPS,
    damp: float = DAMP_IN,
    *,
    auto_escalate: bool = False,
) -> tuple["torch.Tensor", list["torch.Tensor | None"]]:
    """Build upper factor ``Cm`` and per-256-col feedback tables ``fbs``."""
    torch = _require_torch("input_side")
    Cm = upper_factor_of_inverse(HI64, damp=damp, auto_escalate=auto_escalate)
    Ch = Cm.cpu().numpy()
    n = Cm.shape[0]
    fbs = [
        torch.from_numpy(feedback_tables(Ch[b0 : b0 + SEQ_WEIGHTS, b0 : b0 + SEQ_WEIGHTS], taps)).to(Cm.device)
        if taps > 0
        else None
        for b0 in range(0, n, SEQ_WEIGHTS)
    ]
    return Cm, fbs


def row_scale16(W: "torch.Tensor") -> "torch.Tensor":
    """FP16 RMS row scale computed in fp64 and converted to fp16 via PyTorch."""
    torch = _require_torch("row_scale16")
    return torch.sqrt((W.double() ** 2).mean(dim=1)).to(torch.float16)


def row_scale16_direct(W: "torch.Tensor") -> "torch.Tensor":
    """FP16 RMS row scale rounded directly from fp64 to fp16 in one step via NumPy."""
    torch = _require_torch("row_scale16_direct")
    v = torch.sqrt((W.double() ** 2).mean(dim=1)).cpu().numpy()
    return torch.from_numpy(v.astype(np.float16)).to(W.device)


def decode_block(
    sym: "torch.Tensor",
    table: "torch.Tensor",
    s: "torch.Tensor",
    K: int,
) -> "torch.Tensor":
    """Decode one 256-col sequence block: ``sym [R, 128]`` int64 -> float32 ``[R, 256]``."""
    torch = _require_torch("decode_block")
    if K == 4:
        prev1 = torch.zeros_like(sym)
        prev1[:, 1:] = sym[:, :-1]
        prev2 = torch.zeros_like(sym)
        prev2[:, 2:] = sym[:, :-2]
        state = prev2 | (prev1 << 4) | (sym << 8)
    else:
        assert 2 * K >= STATE_BITS, K
        prev = torch.zeros_like(sym)
        prev[:, 1:] = sym[:, :-1]
        state = (prev >> (2 * K - STATE_BITS)) | (sym << (STATE_BITS - K))
    return table[state].reshape(sym.shape[0], SEQ_WEIGHTS) * s[:, None]


def encode_rows(
    W: "torch.Tensor",
    Cm: "torch.Tensor | None",
    fbs: list["torch.Tensor | None"] | None,
    search: Callable[..., "torch.Tensor"],
    table: "torch.Tensor",
    K: int,
    taps: int,
    s16: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """LDLQ column-block rounding of rotated matrix ``W [R, n]`` -> ``(sym_i16 [R, n/2], Q [R, n])``."""
    torch = _require_torch("encode_rows")
    R, n = W.shape
    W_cur = W.clone()
    s = s16.float()
    inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
    sym = torch.empty((R, n // 2), dtype=torch.int16, device=W.device)
    Q = torch.empty_like(W)
    for bi, b0 in enumerate(range(0, n, SEQ_WEIGHTS)):
        z = (W_cur[:, b0 : b0 + SEQ_WEIGHTS] * inv[:, None]).contiguous()
        fb = fbs[bi] if (fbs is not None and taps > 0) else None
        sb = search(z, fb, table, K, taps if fb is not None else 0)
        sym[:, b0 // 2 : b0 // 2 + STEPS] = sb
        Qb = decode_block(sb.long(), table, s, K)
        Q[:, b0 : b0 + SEQ_WEIGHTS] = Qb
        if Cm is not None and b0 + SEQ_WEIGHTS < n:
            E = torch.linalg.solve_triangular(
                Cm[b0 : b0 + SEQ_WEIGHTS, b0 : b0 + SEQ_WEIGHTS],
                W_cur[:, b0 : b0 + SEQ_WEIGHTS] - Qb,
                upper=True,
                left=False,
            )
            W_cur[:, b0 + SEQ_WEIGHTS :] -= E @ Cm[b0 : b0 + SEQ_WEIGHTS, b0 + SEQ_WEIGHTS :]
    return sym, Q


def encode_matrix(
    Wrot: "torch.Tensor",
    HI64: "torch.Tensor | None",
    search: Callable[..., "torch.Tensor"],
    table: "torch.Tensor",
    K: int,
    taps: int = TAPS,
    damp: float = DAMP_IN,
    HO64: "torch.Tensor | None" = None,
    damp_out: float = DAMP_OUT,
    R: int = 256,
    stats: dict[str, Any] | None = None,
    *,
    auto_escalate: bool = False,
    scale_fn: Callable[["torch.Tensor"], "torch.Tensor"] = row_scale16,
    row_block: int | None = None,
    sym_as_uint8: bool = False,
    scales_as_u16: bool = False,
) -> tuple[np.ndarray, Any, "torch.Tensor"]:
    """Encode rotated matrix ``Wrot [m, n]`` with one-sided or two-sided LDLQ.

    Default flags (``auto_escalate=False, sym_as_uint8=False, scales_as_u16=False``) match
    ``yskn_convert.encode_matrix`` bit-for-bit, returning ``(sym_u16_np, s16_tensor, Q_rot)``.
    Passing ``auto_escalate=True, sym_as_uint8=True, scales_as_u16=True`` matches
    ``lnord_codec.encode_matrix_lnord`` bit-for-bit, returning ``(sym_u8_np, sc_u16_np, Q_rot)``.
    """
    torch = _require_torch("encode_matrix")
    m, n = Wrot.shape
    rb = R if row_block is None else row_block
    s16 = scale_fn(Wrot)

    def _finish(sym_t: "torch.Tensor", q_t: "torch.Tensor") -> tuple[np.ndarray, Any, "torch.Tensor"]:
        sym_np = sym_t.cpu().numpy().astype(np.uint8) if sym_as_uint8 else sym_t.cpu().numpy().view(np.uint16)
        sc_out: Any = s16.cpu().numpy().view(np.uint16) if scales_as_u16 else s16
        return sym_np, sc_out, q_t

    if HI64 is None:
        sym, Q = encode_rows(Wrot, None, None, search, table, K, 0, s16)
        return _finish(sym, Q)

    Cm, fbs = input_side(HI64, taps=taps, damp=damp, auto_escalate=auto_escalate)
    if HO64 is None:
        sym, Q = encode_rows(Wrot, Cm, fbs, search, table, K, taps, s16)
        return _finish(sym, Q)

    H = (0.5 * (HO64 + HO64.T)).clone() if auto_escalate else HO64.clone()
    H.diagonal().add_(damp_out * float(H.diagonal().mean()))
    U = torch.linalg.cholesky(H, upper=True).float()
    del H
    dU = U.diagonal().clone()
    F = torch.zeros_like(Wrot)
    sym = torch.empty((m, n // 2), dtype=torch.int16, device=Wrot.device)
    Q = torch.empty_like(Wrot)
    fmax = 0.0
    for r1 in range(m, 0, -rb):
        r0 = max(0, r1 - rb)
        if stats is not None:
            fmax = max(fmax, float(F[r0:r1].abs().max()))
        a, c = encode_rows(Wrot[r0:r1] + F[r0:r1], Cm, fbs, search, table, K, taps, s16[r0:r1])
        sym[r0:r1] = a
        Q[r0:r1] = c
        if r0 > 0:
            F[:r0] += (U[:r0, r0:r1] / dU[:r0, None]) @ (Wrot[r0:r1] - c)
    if stats is not None:
        stats["fmax_rel"] = fmax / max(1e-30, float(torch.sqrt((Wrot.double() ** 2).mean())))
    return _finish(sym, Q)


def quad_error(
    D: "torch.Tensor",
    HI: "torch.Tensor",
    HO: "torch.Tensor | None" = None,
) -> float:
    """Quadratic proxy error ``tr(HO D HI D^T)`` (products in fp32, final sum in fp64)."""
    torch = _require_torch("quad_error")
    Df = D.float()
    X = Df @ HI.float()
    if HO is None:
        return float((X * Df).sum(dtype=torch.float64).item())
    return float(((HO.float() @ Df) * X).sum(dtype=torch.float64).item())


# ============================================================================
# 3. Bit-Exact `row`, `warp`, and `lno` Stream Packing / Unpacking (Pure NumPy)
# ============================================================================
def pack_row_words(sym: np.ndarray, K: int, *, chunk: int = 16384) -> np.ndarray:
    """Pack symbols ``[..., rows, cols // 2]`` -> row-major ``<u4`` ``[..., rows, cols // 256, 4 * K]``.

    Supports ``K in (4, 6, 8, 10)``. Flattening the output (``.reshape(-1)``) is bit-identical to
    ``yskn_convert.pack_row``, while the shaped output is bit-identical to ``lnord_codec.pack_row_words``.
    """
    assert K in BODY_BITS, K
    *lead, rows, half_cols = sym.shape
    cols = half_cols * 2
    assert cols % SEQ_WEIGHTS == 0, sym.shape
    ks = cols // SEQ_WEIGHTS
    wps = 4 * K
    out = np.empty((*lead, rows, ks, wps), dtype="<u4")
    shifts = np.arange(K, dtype=np.uint32)
    step = chunk if chunk > 0 else max(rows, 1)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        n = r1 - r0
        s = np.asarray(sym[..., r0:r1, :], dtype=np.uint32).reshape(*lead, n, ks, STEPS)
        bits = ((s[..., None] >> shifts) & np.uint32(1)).astype(np.uint8).reshape(*lead, n, ks, STEPS * K)
        out[..., r0:r1, :, :] = np.packbits(bits, axis=-1, bitorder="little").view("<u4").reshape(*lead, n, ks, wps)
    return out


def unpack_row_words(row_words: np.ndarray, K: int) -> np.ndarray:
    """Exact inverse of ``pack_row_words`` for ``K in (4, 6, 8, 10)``."""
    assert K in BODY_BITS, K
    *lead, rows, ks, wps = row_words.shape
    assert wps == 4 * K, row_words.shape
    u = np.ascontiguousarray(row_words, dtype="<u4")
    bits = np.unpackbits(u.view(np.uint8).reshape(*lead, rows, ks, wps * 4), axis=-1, bitorder="little")
    by = np.packbits(bits.reshape(-1, K), axis=-1, bitorder="little")
    if K <= 8:
        return by[:, 0].reshape(*lead, rows, ks * STEPS).astype(np.uint8)
    lo = by[:, 0].astype(np.uint16)
    hi = by[:, 1].astype(np.uint16) << np.uint16(8)
    return (lo | hi).reshape(*lead, rows, ks * STEPS)


def pack_warp(sym: np.ndarray, K: int, *, chunk: int = 16384) -> np.ndarray:
    """Pack symbols ``[rows, cols // 2]`` -> flat ``<u4`` warp-layout stream (``K in (4, 6, 8, 10)``)."""
    assert K in BODY_BITS, K
    assert sym.ndim == 2, sym.shape
    rows, half_cols = sym.shape
    cols = half_cols * 2
    assert cols % SEQ_WEIGHTS == 0, sym.shape
    seqs, wps = cols // SEQ_WEIGHTS, 4 * K
    assert (rows * seqs) % 32 == 0, (rows, cols)
    out = np.empty(rows * seqs * wps, dtype="<u4")
    shifts = np.arange(K, dtype=np.uint32)
    w_idx = np.arange(wps)
    step = chunk if chunk > 0 else max(rows, 1)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        n = r1 - r0
        msym = np.asarray(sym[r0:r1], dtype=np.uint32).reshape(n, seqs, STEPS)
        bits = ((msym[..., None] >> shifts) & np.uint32(1)).astype(np.uint8).reshape(n, seqs, STEPS * K)
        words = np.packbits(bits, axis=-1, bitorder="little").view("<u4").reshape(n, seqs, wps)
        q = np.arange(seqs)[:, None] * rows + np.arange(r0, r1)[None, :]
        tile, lane = q // 32, q % 32
        out[(((tile[..., None] * (wps // 4) + w_idx // 4) * 32 + lane[..., None]) * 4 + w_idx % 4)] = words.transpose(1, 0, 2)
    return out


def pack_lno_from_row(row_words: np.ndarray, K: int) -> np.ndarray:
    """Pack row-major ``[E, N, Kc/256, 4*K]`` (or 3D ``[N, Kc/256, 4*K]``) into ``lno`` uint4 layout."""
    assert K in (4, 6, 8), K
    squeeze = row_words.ndim == 3
    rw = row_words[None] if squeeze else row_words
    E, N, KS, wps = rw.shape
    assert N % 16 == 0 and KS % 2 == 0 and wps == 4 * K, rw.shape
    ntiles = N // 16
    G = KS // 2
    NU = K // 2
    x = rw.reshape(E, ntiles, 2, 8, G, 2, 4, K)
    x = x.transpose(0, 1, 4, 5, 3, 6, 2, 7)
    x = x.reshape(E, ntiles, G, 2, 32, NU, 4)
    out = np.ascontiguousarray(x.transpose(0, 1, 2, 3, 5, 4, 6), dtype="<u4")
    return out[0] if squeeze else out


def pack_lno_from_sym(sym: np.ndarray, K: int) -> np.ndarray:
    """Direct ``[..., N, Kc // 2]`` symbols -> YASAKANI ``lno`` uint4 layout (``<u4``)."""
    return pack_lno_from_row(pack_row_words(sym, K), K)


def unpack_lno_to_row(lno_u32: np.ndarray, E: int, N: int, Kc: int, K: int) -> np.ndarray:
    """Exact inverse of ``pack_lno_from_row``: flat or shaped ``<u4`` -> ``[E, N, Kc/256, 4*K]``."""
    assert K in (4, 6, 8) and N % 16 == 0 and Kc % FWHT_BLOCK == 0
    ntiles = N // 16
    G = Kc // FWHT_BLOCK
    NU = K // 2
    x = np.asarray(lno_u32, dtype="<u4").reshape(E, ntiles, G, 2, NU, 32, 4)
    x = x.transpose(0, 1, 2, 3, 5, 4, 6).reshape(E, ntiles, G, 2, 8, 4, 2, K)
    x = x.transpose(0, 1, 6, 4, 2, 3, 5, 7)
    return np.ascontiguousarray(x.reshape(E, N, 2 * G, 4 * K), dtype="<u4")


def unpack_lno_to_sym(lno_u32: np.ndarray, E: int, N: int, Kc: int, K: int) -> np.ndarray:
    """Unpack ``lno`` buffer back to ``[E, N, Kc // 2]`` uint8 symbols."""
    return unpack_row_words(unpack_lno_to_row(lno_u32, E, N, Kc, K), K)


# ============================================================================
# 4. Shared Tensor / Metric Helpers & Unified Block Quantizers
# ============================================================================
def block_sum_halving(x: Any) -> Any:
    """Deterministic pairwise halving-tree reduction over the last axis (power-of-two width)."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"block_sum_halving requires a power-of-two last dim, got {n}")
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def pad_k_to_32(w: Any) -> Any:
    """Zero-pad the last dimension of a NumPy array or PyTorch tensor to a multiple of 32."""
    k = w.shape[-1]
    rem = k % 32
    if rem == 0:
        return w
    pad = 32 - rem
    if isinstance(w, np.ndarray):
        out = np.zeros((*w.shape[:-1], k + pad), dtype=w.dtype)
        out[..., :k] = w
        return out
    torch = _require_torch("pad_k_to_32")
    out = torch.zeros((*w.shape[:-1], k + pad), dtype=w.dtype, device=w.device)
    out[..., :k] = w
    return out


def rel_mse(ref: Any, approx: Any) -> float:
    """Relative MSE = ``||ref - approx||_2^2 / max(||ref||_2^2, 1e-30)`` computed in float64."""
    if isinstance(ref, np.ndarray) and isinstance(approx, np.ndarray):
        if ref.dtype == np.float64 or approx.dtype == np.float64:
            r = np.asarray(ref, dtype=np.float64)
            a = np.asarray(approx, dtype=np.float64)
            diff = a - r
        else:
            r32 = np.asarray(ref, dtype=np.float32)
            a32 = np.asarray(approx, dtype=np.float32)
            diff = (a32 - r32).astype(np.float64)
            r = r32.astype(np.float64)
        num = float(np.sum(diff * diff))
        den = max(float(np.sum(r * r)), 1e-30)
        return num / den
    torch = _require_torch("rel_mse")
    r_t = ref if isinstance(ref, torch.Tensor) else torch.as_tensor(ref)
    a_t = approx if isinstance(approx, torch.Tensor) else torch.as_tensor(approx, device=r_t.device)
    if r_t.dtype == torch.float64 or a_t.dtype == torch.float64:
        r64 = r_t.double()
        diff64 = a_t.double() - r64
    else:
        r32 = r_t.float()
        a32 = a_t.float()
        diff64 = (a32 - r32).double()
        r64 = r32.double()
    num = diff64.pow(2).sum()
    den = r64.pow(2).sum().clamp(min=1e-30)
    return float((num / den).item())


def e4m3_encode(x: np.ndarray) -> np.ndarray:
    """float32 -> FP8 E4M3FN bytes: saturated to +-448, round-to-nearest-even, sign bit preserved."""
    x = np.clip(np.asarray(x, np.float32), np.float32(-E4M3_MAX), np.float32(E4M3_MAX))
    a = np.abs(x)
    e = (a.view(np.uint32) >> 23).astype(np.int32) - 127
    np.maximum(e, -6, out=e)
    m = np.rint(a * np.ldexp(np.float32(1.0), 3 - e)).astype(np.int32)
    normal = m >= 8
    E = np.where(normal, e + 7, 0)
    M = np.where(normal, m - 8, m)
    over = m >= 16
    E = np.where(over, E + 1, E)
    M = np.where(over, 0, M)
    return ((np.signbit(x).astype(np.int32) << 7) | (E << 3) | M).astype(np.uint8)


def e2m1_encode(x: np.ndarray) -> np.ndarray:
    """float32 -> 4-bit E2M1 code: nearest value, ties to even code, saturation at 6, bit 3 = sign."""
    mag = np.abs(x)
    idx = np.zeros(mag.shape, np.uint8)
    for b in E2M1_BOUNDS:
        idx += mag > np.float32(b)
    idx += (mag == np.float32(0.75)) | (mag == np.float32(1.75)) | (mag == np.float32(3.5))
    return idx + (x < 0).astype(np.uint8) * np.uint8(8)


def _run_spans(fn: Callable[[tuple[int, int]], None], spans: list[tuple[int, int]], threads: int) -> None:
    if threads <= 1 or len(spans) <= 1:
        for sp in spans:
            fn(sp)
        return
    with ThreadPoolExecutor(threads) as ex:
        for _ in ex.map(fn, spans):
            pass


def _row_spans(rows: int, cols: int, search: int) -> list[tuple[int, int]]:
    step = max(1, (1 << 18) // (cols * max(1, search + 2) // 8 + 1))
    return [(a, min(rows, a + step)) for a in range(0, rows, step)]


def quant_mxfp8(
    w: Any,
    *,
    search_exp: bool = False,
    use_halving_tree: bool = True,
    pad_k: bool = False,
    return_dequant: bool = False,
    device: str | None = None,
    threads: int = 1,
) -> tuple[Any, Any] | tuple[Any, Any, Any]:
    """OCP MXFP8 block quantizer: ``(fp8_u8[M, K_pad], e8m0_scales[M, K_pad//32][, dequant_f32])``.

    - ``search_exp=False``: exact fast path matching ``lnord_codec.quant_mxfp8`` and
      ``q4_vision_convert.quantize_mxfp8`` (exponents clamped to ``[-126, 127]``, biased ``[1, 254]``).
    - ``search_exp=True, use_halving_tree=True``: exact MSE search over ``off in (-1, 0)``
      matching ``inkling2_quant.mxfp8_quant`` and ``inkling2_quant.torch_quantisers``.
    """
    if pad_k:
        w = pad_k_to_32(w)
    if isinstance(w, np.ndarray):
        wf = np.ascontiguousarray(w, dtype=np.float32)
        rows, cols = wf.shape
        assert cols % 32 == 0, wf.shape
        if not search_exp:
            blk = wf.reshape(rows, cols // 32, 32)
            amax = np.maximum(np.abs(blk).max(axis=-1), np.float32(2.0**-126))
            exp_f = np.ceil(np.log2(amax / np.float32(E4M3_MAX)))
            exp_i = np.clip(exp_f.astype(np.int32), -126, 127)
            scale = np.ldexp(np.float32(1.0), exp_i)
            q_u8 = e4m3_encode(blk / scale[..., None]).reshape(rows, cols)
            sc_u8 = (exp_i + 127).astype(np.uint8)
        else:
            q_u8 = np.empty((rows, cols), dtype=np.uint8)
            sc_u8 = np.empty((rows, cols // 32), dtype=np.uint8)

            def _one_mx(span: tuple[int, int]) -> None:
                a, b_end = span
                r_n = b_end - a
                blocks = wf[a:b_end].reshape(r_n, cols // 32, 32)
                descale = np.abs(blocks).max(axis=-1) / np.float32(E4M3_MAX)
                with np.errstate(divide="ignore"):
                    e = np.where(descale > 0, np.ceil(np.log2(descale)), np.float32(-127.0))
                e = np.clip(e, -127, 127).astype(np.int32)
                best_err = best_e = best_b = None
                for off in (-1, 0):
                    ee = np.clip(e + off, -127, 127)
                    b_enc = e4m3_encode(blocks * np.ldexp(np.float32(1.0), -ee)[..., None])
                    val = E4M3[b_enc] * np.ldexp(np.float32(1.0), ee)[..., None]
                    d = val - blocks
                    sq = d * d
                    err = block_sum_halving(sq) if use_halving_tree else sq.sum(axis=-1)
                    if best_err is None:
                        best_err, best_e, best_b = err, ee, b_enc
                    else:
                        better = err < best_err
                        best_err = np.where(better, err, best_err)
                        best_e = np.where(better, ee, best_e)
                        best_b = np.where(better[..., None], b_enc, best_b)
                q_u8[a:b_end] = best_b.reshape(r_n, cols)
                sc_u8[a:b_end] = (best_e + 127).astype(np.uint8)

            _run_spans(_one_mx, _row_spans(rows, cols, 2), threads)

        if not return_dequant:
            return q_u8, sc_u8
        scale_dq = np.ldexp(np.float32(1.0), sc_u8.astype(np.int32) - 127)
        deq = (E4M3[q_u8].reshape(rows, cols // 32, 32) * scale_dq[..., None]).reshape(rows, cols).astype(np.float32)
        return q_u8, sc_u8, deq

    torch = _require_torch("quant_mxfp8")
    F8 = torch.float8_e4m3fn
    dev = torch.device(device) if device is not None else w.device
    wf = w.detach().to(device=dev, dtype=torch.float32)
    rows, cols = wf.shape
    assert cols % 32 == 0, wf.shape

    if not search_exp:
        blk = wf.reshape(rows, cols // 32, 32)
        amax = blk.abs().amax(dim=-1).clamp_min(2.0**-126)
        exp_f = torch.ceil(torch.log2(amax / E4M3_MAX))
        exp_i = torch.clamp(exp_f.to(torch.int32), -126, 127)
        scale = torch.pow(2.0, exp_i.float())
        q_fp8 = (blk / scale.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(F8)
        q_u8 = q_fp8.reshape(rows, cols).view(torch.uint8)
        sc_u8 = (exp_i + 127).to(torch.uint8)
        if not return_dequant:
            return q_u8, sc_u8
        deq = (q_fp8.float() * scale.unsqueeze(-1)).reshape(rows, cols)
        return q_u8, sc_u8, deq

    vs, ss = [], []
    step = max(1, (1 << 23) // cols)
    for r0 in range(0, rows, step):
        blocks = wf[r0 : r0 + step].reshape(-1, cols // 32, 32)
        descale = blocks.abs().amax(-1) / E4M3_MAX
        e = torch.where(descale > 0, torch.ceil(torch.log2(descale)), torch.full_like(descale, -127.0)).clamp(-127, 127)
        be = bee = bb = None
        for off in (-1, 0):
            ee = (e + off).clamp(-127, 127)
            b_enc = (blocks * torch.exp2(-ee)[..., None]).clamp(-E4M3_MAX, E4M3_MAX).to(F8).view(torch.uint8)
            val = b_enc.view(F8).float() * torch.exp2(ee)[..., None]
            sq = (val - blocks).square()
            err = block_sum_halving(sq) if use_halving_tree else sq.sum(dim=-1)
            if be is None:
                be, bee, bb = err, ee, b_enc
            else:
                better = err < be
                be = torch.where(better, err, be)
                bee = torch.where(better, ee, bee)
                bb = torch.where(better[..., None], b_enc, bb)
        vs.append(bb.reshape(-1, cols))
        ss.append((bee + 127).to(torch.uint8))
    q_u8 = torch.cat(vs, dim=0)
    sc_u8 = torch.cat(ss, dim=0)
    if not return_dequant:
        return q_u8, sc_u8
    scale_dq = torch.exp2((sc_u8.to(torch.int32) - 127).float())
    deq = (q_u8.view(F8).float().reshape(rows, cols // 32, 32) * scale_dq[..., None]).reshape(rows, cols)
    return q_u8, sc_u8, deq


def quant_nvfp4_fast(
    w: Any,
    *,
    search: int = 6,
    use_halving_tree: bool = True,
    pad_k: bool = False,
    return_dequant: bool = False,
    return_amax: bool = False,
    zero_fallback: str = "inkling2",
    device: str | None = None,
    threads: int = 1,
) -> tuple[Any, Any, np.float32] | tuple[Any, Any, np.float32, Any]:
    """NVFP4 block quantizer: ``(packed_u8[M, K_pad//2], fp8_e4m3_scales[M, K_pad//16], outer[, dequant_f32])``.

    ``outer`` is the float32 outer scale ``f = amax / 2688.0`` by default (matching ``lnord_codec``),
    or ``amax`` when ``return_amax=True`` (matching ``inkling2_quant``).

    - ``use_halving_tree=True, zero_fallback="inkling2"``: bit-exact parity with ``inkling2_quant``.
    - ``use_halving_tree=False, zero_fallback="lnord"``: bit-exact parity with ``lnord_codec.quant_nvfp4_fast``.
    """
    if zero_fallback not in ("inkling2", "lnord"):
        raise ValueError(f"zero_fallback must be 'inkling2' or 'lnord', got {zero_fallback!r}")
    if pad_k:
        w = pad_k_to_32(w)

    if isinstance(w, np.ndarray):
        wf = np.ascontiguousarray(w, dtype=np.float32)
        rows, cols = wf.shape
        assert cols % 16 == 0, wf.shape
        if zero_fallback == "inkling2":
            amax = np.float32(np.abs(wf).max()) if wf.size else np.float32(0.0)
            if not amax > 0:
                amax = np.float32(1.0)
        else:
            raw_max = float(np.abs(wf).max()) if wf.size else 0.0
            amax = np.float32(max(raw_max, 1e-12))
        f = np.float32(amax / np.float32(NVFP4_DEN))
        packed = np.empty((rows, cols // 2), dtype=np.uint8)
        scales = np.empty((rows, cols // 16), dtype=np.uint8)
        offs = range(-search, 2) if search > 0 else range(0, 1)

        def _one_nv(span: tuple[int, int]) -> None:
            a, b_end = span
            r_n = b_end - a
            blocks = wf[a:b_end].reshape(r_n, cols // 16, 16)
            bmax = np.abs(blocks).max(axis=-1)
            per = bmax / (np.float32(6.0) * f)
            if zero_fallback == "inkling2":
                per = np.where(np.isfinite(per) & (per > 0), per, np.float32(1.0)).astype(np.float32)
            base = e4m3_encode(np.clip(per, np.float32(2.0**-9), np.float32(E4M3_MAX))).astype(np.int32)
            best_err = best_code = best_q = None
            for off in offs:
                code = np.clip(base + off, 1, 126).astype(np.uint8)
                s = E4M3[code]
                denom = s * f
                if zero_fallback == "lnord":
                    denom = np.maximum(denom, np.float32(1e-30))
                inv = np.float32(1.0) / denom
                q = e2m1_encode(blocks * inv[..., None])
                val = (E2M1_VALS[q] * s[..., None]) * f
                d = val - blocks
                sq = d * d
                err = block_sum_halving(sq) if use_halving_tree else sq.sum(axis=-1)
                if best_err is None:
                    best_err, best_code, best_q = err, code, q
                else:
                    better = err < best_err
                    best_err = np.where(better, err, best_err)
                    best_code = np.where(better, code, best_code)
                    best_q = np.where(better[..., None], q, best_q)
            q2 = best_q.reshape(r_n, cols)
            packed[a:b_end] = ((q2[:, 1::2] << 4) | q2[:, 0::2]).astype(np.uint8)
            scales[a:b_end] = best_code.astype(np.uint8)

        _run_spans(_one_nv, _row_spans(rows, cols, search), threads)
        outer = amax if return_amax else f
        if not return_dequant:
            return packed, scales, outer
        lo = packed & np.uint8(0x0F)
        hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
        q_all = np.stack([lo, hi], axis=-1).reshape(rows, cols // 16, 16)
        sc_f = E4M3[scales] * f
        deq = (E2M1_VALS[q_all] * sc_f[..., None]).reshape(rows, cols).astype(np.float32)
        return packed, scales, outer, deq

    torch = _require_torch("quant_nvfp4_fast")
    F8 = torch.float8_e4m3fn
    dev = torch.device(device) if device is not None else w.device
    wf = w.detach().to(device=dev, dtype=torch.float32)
    rows, cols = wf.shape
    assert cols % 16 == 0, wf.shape

    if zero_fallback == "inkling2":
        amax_t = wf.abs().amax() if wf.numel() else torch.tensor(0.0, dtype=torch.float32, device=dev)
        amax_t = torch.where(amax_t > 0, amax_t, torch.ones_like(amax_t))
        f_t = (amax_t / torch.tensor(NVFP4_DEN, dtype=torch.float32, device=dev)).float()
    else:
        amax_t = wf.abs().amax().clamp_min(1e-12) if wf.numel() else torch.tensor(1e-12, dtype=torch.float32, device=dev)
        f_t = (amax_t / NVFP4_DEN).float()

    bounds = torch.tensor(E2M1_BOUNDS, device=dev, dtype=torch.float32)
    grid = torch.from_numpy(E2M1_VALS.copy()).to(dev)
    offs = range(-search, 2) if search > 0 else range(0, 1)

    ws_out, ss_out = [], []
    step = max(1, (1 << 20) // (cols * max(1, search + 2)))
    for r0 in range(0, rows, step):
        blk = wf[r0 : r0 + step].reshape(-1, cols // 16, 16)
        per = blk.abs().amax(dim=-1) / (6.0 * f_t)
        if zero_fallback == "inkling2":
            per = torch.where(torch.isfinite(per) & (per > 0), per, torch.ones_like(per))
        base = per.clamp(2.0**-9, E4M3_MAX).to(F8).view(torch.uint8).long()
        be = bc = bq = None
        for off in offs:
            code = (base + off).clamp(1, 126)
            s = code.to(torch.uint8).view(F8).float()
            denom = s * f_t
            if zero_fallback == "lnord":
                denom = denom.clamp_min(1e-30)
            inv = 1.0 / denom
            x = blk * inv.unsqueeze(-1)
            mag = x.abs().contiguous()
            idx = torch.searchsorted(bounds, mag, right=False)
            idx = idx + ((mag == 0.75) | (mag == 1.75) | (mag == 3.5)).long()
            q = (idx + 8 * (x < 0).long()).to(torch.uint8)
            val = (grid[q.long()] * s.unsqueeze(-1)) * f_t
            sq = (val - blk).square()
            err = block_sum_halving(sq) if use_halving_tree else sq.sum(dim=-1)
            if be is None:
                be, bc, bq = err, code, q
            else:
                better = err < be
                be = torch.where(better, err, be)
                bc = torch.where(better, code, bc)
                bq = torch.where(better.unsqueeze(-1), q, bq)
        qf = bq.reshape(-1, cols)
        ws_out.append(((qf[:, 1::2] << 4) | qf[:, 0::2]).to(torch.uint8))
        ss_out.append(bc.to(torch.uint8))

    packed = torch.cat(ws_out, dim=0)
    scales = torch.cat(ss_out, dim=0)
    outer = np.float32(amax_t.item()) if return_amax else np.float32(f_t.item())
    if not return_dequant:
        return packed, scales, outer
    lo = (packed & 0x0F).long()
    hi = ((packed >> 4) & 0x0F).long()
    q_all = torch.stack([lo, hi], dim=-1).reshape(rows, cols // 16, 16)
    sc_f = scales.view(F8).float() * f_t
    deq = (grid[q_all] * sc_f.unsqueeze(-1)).reshape(rows, cols)
    return packed, scales, outer, deq


def quant_q8_32(
    w: Any,
    *,
    pad_k: bool = False,
    return_dequant: bool = False,
    use_reciprocal: bool = False,
    chunk_rows: int = 16384,
) -> tuple[Any, Any] | tuple[Any, Any, Any]:
    """Symmetric per-32 INT8 quantizer: ``(q8_i8[M, K_pad], scales_f16[M, K_pad//32][, dequant_f32])``.

    - ``use_reciprocal=False`` (default): exact division path matching ``lnord_codec.quant_q8_32``.
    - ``use_reciprocal=True``: exact reciprocal path matching ``q4_vision_convert.quantize_q8_32``.
    """
    if pad_k:
        w = pad_k_to_32(w)

    if isinstance(w, np.ndarray):
        wf = np.ascontiguousarray(w, dtype=np.float32)
        rows, cols = wf.shape
        assert cols % 32 == 0, wf.shape
        q_out = np.empty((rows, cols), dtype=np.int8)
        s_out = np.empty((rows, cols // 32), dtype=np.float16)
        deq_out = np.empty((rows, cols), dtype=np.float32) if return_dequant else None
        step = chunk_rows if chunk_rows > 0 else max(rows, 1)
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            blk = wf[r0:r1].reshape(-1, cols // 32, 32)
            amax = np.abs(blk).max(axis=-1)
            if use_reciprocal:
                sc_h = (amax / np.float32(127.0)).astype(np.float16)
                sc_rt = sc_h.astype(np.float32)
                inv = np.where(sc_rt > 0, np.float32(1.0) / np.where(sc_rt > 0, sc_rt, np.float32(1.0)), np.float32(0.0))
                q = np.clip(np.rint(blk * inv[..., None]), -127.0, 127.0).astype(np.int8)
            else:
                sc_h = np.maximum(amax / np.float32(127.0), np.float32(1e-12)).astype(np.float16)
                sc_eff = np.maximum(sc_h.astype(np.float32), np.float32(1e-12))
                q = np.clip(np.rint(blk / sc_eff[..., None]), -127.0, 127.0).astype(np.int8)
                sc_rt = sc_h.astype(np.float32)
            q_out[r0:r1] = q.reshape(-1, cols)
            s_out[r0:r1] = sc_h
            if deq_out is not None:
                deq_out[r0:r1] = (q.astype(np.float32) * sc_rt[..., None]).reshape(-1, cols)
        if deq_out is not None:
            return q_out, s_out, deq_out
        return q_out, s_out

    torch = _require_torch("quant_q8_32")
    wf = w.detach().float()
    rows, cols = wf.shape
    assert cols % 32 == 0, wf.shape
    q_parts, s_parts, deq_parts = [], [], []
    step = chunk_rows if chunk_rows > 0 else max(rows, 1)
    for r0 in range(0, rows, step):
        blk = wf[r0 : r0 + step].reshape(-1, cols // 32, 32)
        if use_reciprocal:
            sc_h = (blk.abs().amax(dim=-1) / 127.0).to(torch.float16)
            sc_rt = sc_h.float()
            inv = torch.where(sc_rt > 0, 1.0 / sc_rt, torch.zeros_like(sc_rt))
            q = torch.clamp(torch.round(blk * inv.unsqueeze(-1)), -127, 127).to(torch.int8)
        else:
            sc_h = (blk.abs().amax(dim=-1) / 127.0).clamp_min(1e-12).to(torch.float16)
            sc_eff = sc_h.float().clamp_min(1e-12)
            q = torch.round(blk / sc_eff.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
            sc_rt = sc_h.float()
        q_parts.append(q.reshape(-1, cols))
        s_parts.append(sc_h)
        if return_dequant:
            deq_parts.append((q.float() * sc_rt.unsqueeze(-1)).reshape(-1, cols))

    q_all = torch.cat(q_parts, dim=0)
    s_all = torch.cat(s_parts, dim=0)
    if return_dequant:
        return q_all, s_all, torch.cat(deq_parts, dim=0)
    return q_all, s_all


__all__ = [
    "BODY_BITS",
    "DAMP_IN",
    "DAMP_OUT",
    "DATA_DIR",
    "DEFAULT_THREADS",
    "E2M1_BOUNDS",
    "E2M1_VALS",
    "E4M3",
    "E4M3_MAX",
    "FWHT_BLOCK",
    "NVFP4_DEN",
    "SCALE512",
    "SEQ_WEIGHTS",
    "SIGN_SEED",
    "STATE_BITS",
    "STEPS",
    "T",
    "TAPS",
    "block_sum_halving",
    "decode_block",
    "e2m1_encode",
    "e4m3_encode",
    "encode_matrix",
    "encode_rows",
    "feedback_tables",
    "fwht512_rows",
    "input_side",
    "inverse_rotate",
    "load_value_tables",
    "pack_lno_from_row",
    "pack_lno_from_sym",
    "pack_row_words",
    "pack_warp",
    "pad_k_to_32",
    "quad_error",
    "quant_mxfp8",
    "quant_nvfp4_fast",
    "quant_q8_32",
    "rel_mse",
    "rotate_stat",
    "rotate_weight",
    "row_scale16",
    "row_scale16_direct",
    "sign_stream",
    "sign_vectors",
    "sym_dtype",
    "unpack_lno_to_row",
    "unpack_lno_to_sym",
    "unpack_row_words",
    "upper_factor_of_inverse",
]
