#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""lnord_codec.py — Core YASAKANI LNORD K=4/6/8 + YQK4 + PLE8/PLE4 Codec & Format Utilities.

Implements:
  - Exact H512 Sylvester Hadamard rotation & `mulberry32_7919_13` signs (FORMAT.md §4.4-4.6)
  - Bit-exact LNORD `row` and 16-byte `uint4` cell `lno` packing/unpacking matching
    `q4_moe_lnord.cu::k_q4_lnord_pack_row` and `lnord.cu::lnord_build_kernel`
  - Engine-accurate INT8 LUT (`lut8` + `gamma`) & group-512 A8 activation quantization simulation
  - NVFP4 / MXFP8 / Q8_32 codecs for Hyper-Connections (`hc_lowrank = 256`)
  - `Yqk4Writer` & `Yqk4Reader` (100% binary compatible with `q4_format.hpp` v1)
  - `PLE8` (FP8-E4M3, 19.07 GiB) & `PLE4` (Q4_0 per-128-dim row, 9.83 GiB) writers & readers
  - Profile definitions (P2 `16.44 GiB` / P3 `12.63 GiB` / P4 `8.71 GiB`) & exact byte budget calculator
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

# ---- YASAKANI Trellis / Rotation Constants ----
SIGN_SEED = 7
STATE_BITS = 12
SEQ_WEIGHTS = 256
STEPS = 128
TAPS = 8
SCALE512 = np.float32(0.04419417382415922)  # 1 / sqrt(512)

# ---- Q4Dtype codes (strictly compatible with q4_format.hpp + Phase 2B LNORD extensions) ----
DT_F32 = 0
DT_BF16 = 1
DT_Q8_32 = 2
DT_NVFP4 = 3
DT_U8 = 4
DT_I64 = 5
DT_MXFP8 = 6
DT_LNORD_K4 = 7
DT_LNORD_K6 = 8
DT_LNORD_K8 = 9
DT_LNORD_ROW = 10
DT_F16 = 11

K_TO_DT = {4: DT_LNORD_K4, 6: DT_LNORD_K6, 8: DT_LNORD_K8}
DT_TO_K = {DT_LNORD_K4: 4, DT_LNORD_K6: 6, DT_LNORD_K8: 8}

# ---- NVFP4 / E4M3 Constants ----
E4M3_MAX = 448.0
NVFP4_DEN = 2688.0
E2M1_VALS = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


@dataclass(frozen=True)
class ProfileSpec:
    name: str
    desc: str
    moe_k: int
    dense_k: int
    embed_k: int
    head_k: int
    hc_dtype: str = "nvfp4"
    target_vram_gb: int = 16
    dense_dtype: str = "lnord"
    embed_dtype: str = "lnord"
    head_dtype: str = "lnord"


PROFILES: dict[str, ProfileSpec] = {
    "p1_max32": ProfileSpec(
        name="p1_max32",
        desc="P1: YSKN Max-32 (32 GB GPU 1M ctx + DFlash2 + Vision, MoE K=8 + Dense/HC/Emb/Head Q8_32, ~17.88 GiB)",
        moe_k=8, dense_k=0, embed_k=0, head_k=0, hc_dtype="q8_32", target_vram_gb=32,
        dense_dtype="q8_32", embed_dtype="q8_32", head_dtype="q8_32",
    ),
    "p2_lnord4": ProfileSpec(
        name="p2_lnord4",
        desc="P2: YSKN LNORD-4 (24 GB GPU 1M ctx, ~16.44 GiB)",
        moe_k=8, dense_k=8, embed_k=8, head_k=8, hc_dtype="nvfp4", target_vram_gb=24,
    ),
    "p3_lnord3": ProfileSpec(
        name="p3_lnord3",
        desc="P3: YSKN LNORD-3 (16 GB GPU Sweet-Spot, ~12.63 GiB)",
        moe_k=6, dense_k=8, embed_k=6, head_k=8, hc_dtype="nvfp4", target_vram_gb=16,
    ),
    "p4_lnord2": ProfileSpec(
        name="p4_lnord2",
        desc="P4: YSKN LNORD-2 (12 GB GPU Ultra-Compact, ~8.71 GiB)",
        moe_k=4, dense_k=6, embed_k=6, head_k=8, hc_dtype="nvfp4", target_vram_gb=12,
    ),
}


# ============================================================================
# 1. Signs & H512 Walsh-Hadamard Rotation
# ============================================================================
def sign_stream(n: int, offset: int = 0, seed: int = SIGN_SEED) -> np.ndarray:
    """Exact `mulberry32_7919_13` sign vector (+1.0 / -1.0 float32) matching FORMAT.md §4.5."""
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
    """Return `(s_in [n_in], s_out [m_out])` from one contiguous `mulberry32_7919_13` stream."""
    both = sign_stream(n_in + m_out, offset=0, seed=seed)
    return both[:n_in].copy(), both[n_in:].copy()


def fwht512_rows(x: torch.Tensor, s: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    """Blockwise 512-pt Sylvester FWHT along last dim of float32 tensor `x`.

    Forward: H_n (x * s).  Inverse: (H_n x) * s.
    """
    assert x.dtype == torch.float32 and x.shape[-1] % 512 == 0, (x.dtype, x.shape)
    shp = x.shape
    s_dev = s.to(device=x.device, dtype=torch.float32)
    v = x if inverse else x * s_dev
    v = v.reshape(-1, shp[-1] // 512, 512).clone()
    h = 1
    while h < 512:
        v = v.view(-1, shp[-1] // 512, 512 // (2 * h), 2, h)
        a, b = v[..., 0, :], v[..., 1, :]
        v = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    v = v.reshape(shp) * float(SCALE512)
    return v * s_dev if inverse else v


def rotate_weight(w: torch.Tensor, si: torch.Tensor, so: torch.Tensor | None = None) -> torch.Tensor:
    """Transform `W` into stored rotated coordinates `M = H_n D_out W D_in H_n` (or `W D_in H_n` if `so is None`)."""
    a = fwht512_rows(w.float().contiguous(), si, inverse=False)
    if so is None:
        return a.contiguous()
    return fwht512_rows(a.t().contiguous(), so, inverse=False).t().contiguous()


def inverse_rotate(q: torch.Tensor, si: torch.Tensor, so: torch.Tensor | None = None) -> torch.Tensor:
    """Transform rotated matrix `M` ([R, C] or [B, R, C]) back to model coordinates `W = D_out H_n M H_n D_in`."""
    a = fwht512_rows(q.transpose(-2, -1).contiguous(), so, inverse=True).transpose(-2, -1).contiguous() if so is not None else q.float().contiguous()
    return fwht512_rows(a, si, inverse=True).contiguous()


def rotate_stat(h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Rotate symmetric covariance matrix `H` into stored coordinates: `H_n D H D H_n`."""
    h = fwht512_rows(h.float().contiguous(), s, inverse=False)
    h = fwht512_rows(h.t().contiguous(), s, inverse=False).t().contiguous()
    return (h + h.t()) * 0.5


# ============================================================================
# 2. Value Tables & Engine INT8 LUT
# ============================================================================
def load_value_tables(data_dir: Path = DATA_DIR) -> dict[int, np.ndarray]:
    """Load universal value tables for K in (4, 6, 8) as raw uint16 [8192] (IEEE fp16 pairs)."""
    out: dict[int, np.ndarray] = {}
    for K in (4, 6, 8):
        p = data_dir / f"value_table_k{K}.bin"
        if not p.is_file():
            raise FileNotFoundError(f"Missing trellis value table: {p}")
        raw = np.fromfile(p, dtype="<u2")
        if raw.size != (2 << STATE_BITS):
            raise ValueError(f"{p}: expected {2 << STATE_BITS} uint16 entries, got {raw.size}")
        out[K] = raw
    return out


def build_lut8_and_gamma(raw_u16: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """Quantize FP16 value table `[4096, 2]` to INT8 `[-127, 127]` + scalar `gamma` (FORMAT.md §5).

    Returns:
      lut8_u16: uint16 [4096] packed (low byte = elem 0 int8, high byte = elem 1 int8) for SMEM `s_lut`
      gamma:    float32 scalar = max(|LUT|) / 127.0
    """
    lut_f32 = raw_u16.view("<f2").astype(np.float32).reshape(1 << STATE_BITS, 2)
    gamma = np.float32(np.abs(lut_f32).max() / np.float32(127.0))
    q = np.clip(np.rint(lut_f32 / gamma), -127, 127).astype(np.int8)
    u8 = q.view(np.uint8)
    lut8_u16 = (u8[:, 0].astype(np.uint16) | (u8[:, 1].astype(np.uint16) << np.uint16(8)))
    return lut8_u16, gamma


def lut_to_torch_f32(raw_u16: np.ndarray, device: str = "cuda", engine_table: bool = False) -> torch.Tensor:
    """Convert raw uint16 LUT into float32 `[4096, 2]` tensor (exact FP16 or engine INT8-quantized)."""
    lut = raw_u16.view("<f2").astype(np.float32).reshape(1 << STATE_BITS, 2)
    if engine_table:
        gamma = np.abs(lut).max() / np.float32(127.0)
        lut = (np.clip(np.rint(lut / gamma), -127, 127) * gamma).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(lut)).to(device=device, dtype=torch.float32)


# ============================================================================
# 3. Trellis Rounding Primitives (LDLQ / Feedback + Block Decode)
# ============================================================================
def feedback_tables(Cb: np.ndarray, taps: int = TAPS) -> np.ndarray:
    """2x2 error-feedback matrices `[128, taps, 2, 2]` flattened fp32 from upper triangular factor `Cb`."""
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


def upper_factor_of_inverse(H64: torch.Tensor, damp: float = 0.03) -> torch.Tensor:
    """Compute upper-triangular `C` with `(H + damp * mean(diag(H)) * I)^-1 = C^T C` in fp64 (auto-escalating damping on SPD failure)."""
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
    # Final fallback: diagonal inverse Cholesky
    d = H_orig.diagonal().clamp(min=diag_mean * 0.05)
    return torch.diag(torch.rsqrt(d)).float()


def input_side(HI64: torch.Tensor, taps: int = TAPS, damp: float = 0.03) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
    """Build upper factor `Cm` and per-256-col feedback tables `fbs`."""
    Cm = upper_factor_of_inverse(HI64, damp=damp)
    Ch = Cm.cpu().numpy()
    n = Cm.shape[0]
    fbs = [
        torch.from_numpy(feedback_tables(Ch[b0 : b0 + SEQ_WEIGHTS, b0 : b0 + SEQ_WEIGHTS], taps)).to(Cm.device)
        if taps > 0 else None
        for b0 in range(0, n, SEQ_WEIGHTS)
    ]
    return Cm, fbs


def row_scale16(W: torch.Tensor) -> torch.Tensor:
    """FP16 RMS row scale matching `yskn_convert.py`."""
    return torch.sqrt((W.double() ** 2).mean(dim=1)).to(torch.float16)


def decode_block(sym: torch.Tensor, table: torch.Tensor, s: torch.Tensor, K: int) -> torch.Tensor:
    """Decode one 256-col sequence block: `sym [R, 128]` int64 -> float32 `[R, 256]`."""
    if K == 4:
        prev1 = torch.zeros_like(sym)
        prev1[:, 1:] = sym[:, :-1]
        prev2 = torch.zeros_like(sym)
        prev2[:, 2:] = sym[:, :-2]
        state = prev2 | (prev1 << 4) | (sym << 8)
    else:
        assert 2 * K >= STATE_BITS
        prev = torch.zeros_like(sym)
        prev[:, 1:] = sym[:, :-1]
        state = (prev >> (2 * K - STATE_BITS)) | (sym << (STATE_BITS - K))
    return table[state].reshape(sym.shape[0], SEQ_WEIGHTS) * s[:, None]


def encode_rows(
    W: torch.Tensor,
    Cm: torch.Tensor | None,
    fbs: list[torch.Tensor | None] | None,
    search,
    table: torch.Tensor,
    K: int,
    taps: int,
    s16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LDLQ column-block rounding of rotated matrix `W [R, n]`."""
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


def encode_matrix_lnord(
    Wrot: torch.Tensor,
    HI64: torch.Tensor | None,
    search,
    table: torch.Tensor,
    K: int,
    taps: int = TAPS,
    damp: float = 0.03,
    HO64: torch.Tensor | None = None,
    damp_out: float = 1.0,
    row_block: int = 256,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Encode rotated matrix `Wrot [m, n]` -> `(sym_u8 [m, n/2], scale_f16_u16 [m], Q_rot [m, n])`."""
    m, n = Wrot.shape
    s16 = row_scale16(Wrot)
    if HI64 is None:
        sym, Q = encode_rows(Wrot, None, None, search, table, K, 0, s16)
        return sym.cpu().numpy().astype(np.uint8), s16.cpu().numpy().view(np.uint16), Q

    Cm, fbs = input_side(HI64, taps=taps, damp=damp)
    if HO64 is None:
        sym, Q = encode_rows(Wrot, Cm, fbs, search, table, K, taps, s16)
        return sym.cpu().numpy().astype(np.uint8), s16.cpu().numpy().view(np.uint16), Q

    # Two-sided LDLQ (when output Hessian HO64 is provided)
    H = 0.5 * (HO64 + HO64.T).clone()
    H.diagonal().add_(damp_out * float(H.diagonal().mean()))
    U = torch.linalg.cholesky(H, upper=True).float()
    dU = U.diagonal().clone()
    F = torch.zeros_like(Wrot)
    sym = torch.empty((m, n // 2), dtype=torch.int16, device=Wrot.device)
    Q = torch.empty_like(Wrot)
    for r1 in range(m, 0, -row_block):
        r0 = max(0, r1 - row_block)
        a, c = encode_rows(Wrot[r0:r1] + F[r0:r1], Cm, fbs, search, table, K, taps, s16[r0:r1])
        sym[r0:r1] = a
        Q[r0:r1] = c
        if r0 > 0:
            F[:r0] += (U[:r0, r0:r1] / dU[:r0, None]) @ (Wrot[r0:r1] - c)
    return sym.cpu().numpy().astype(np.uint8), s16.cpu().numpy().view(np.uint16), Q


# ============================================================================
# 4. Bit-Exact `row` & 16-Byte `lno` (`uint4`) Packing / Unpacking / Warp Sim
# ============================================================================
def pack_row_words(sym: np.ndarray, K: int) -> np.ndarray:
    """Pack symbols `[..., rows, cols // 2]` uint8 -> row-major uint32 `[..., rows, cols // 256, 4 * K]`."""
    assert K in (4, 6, 8)
    *lead, rows, half_cols = sym.shape
    cols = half_cols * 2
    assert cols % SEQ_WEIGHTS == 0
    ks = cols // SEQ_WEIGHTS
    wps = 4 * K
    s = np.asarray(sym, dtype=np.uint32).reshape(*lead, rows, ks, STEPS)
    bits = ((s[..., None] >> np.arange(K, dtype=np.uint32)) & 1).astype(np.uint8).reshape(*lead, rows, ks, STEPS * K)
    words = np.packbits(bits, axis=-1, bitorder="little").view("<u4").reshape(*lead, rows, ks, wps)
    return np.ascontiguousarray(words, dtype="<u4")


def unpack_row_words(row_words: np.ndarray, K: int) -> np.ndarray:
    """Exact inverse of `pack_row_words`: `[..., rows, ks, 4 * K]` uint32 -> `[..., rows, ks * 128]` uint8."""
    assert K in (4, 6, 8)
    *lead, rows, ks, wps = row_words.shape
    assert wps == 4 * K
    u = np.ascontiguousarray(row_words, dtype="<u4")
    bits = np.unpackbits(u.view(np.uint8).reshape(*lead, rows, ks, wps * 4), axis=-1, bitorder="little")
    sym = np.packbits(bits.reshape(-1, K), axis=-1, bitorder="little")[:, 0]
    return sym.reshape(*lead, rows, ks * STEPS).astype(np.uint8)


def pack_lno_from_row(row_words: np.ndarray, K: int) -> np.ndarray:
    """Pack row-major `[E, N, Kc/256, 4*K]` (or `[N, Kc/256, 4*K]`) uint32 into YASAKANI `lno` uint4 layout.

    Bit-for-bit identical to `q4_moe_lnord.cu::k_q4_lnord_pack_row` & `lnord.cu::lnord_build_kernel`!
    Returns contiguous `<u4` array of shape `[E, N/16, Kc/512, 2, K/2, 32, 4]` (or without `E` for 3D input).
    Total bytes = `E * N * Kc * K / 16`.
    """
    assert K in (4, 6, 8)
    squeeze = row_words.ndim == 3
    rw = row_words[None] if squeeze else row_words
    E, N, KS, wps = rw.shape
    assert N % 16 == 0 and KS % 2 == 0 and wps == 4 * K, rw.shape
    ntiles = N // 16
    G = KS // 2
    NU = K // 2
    # [E, ntiles, rr=2, gi=8, g=G, blk=2, tig=4, k=K]
    x = rw.reshape(E, ntiles, 2, 8, G, 2, 4, K)
    # -> [E, ntiles, g=G, blk=2, gi=8, tig=4, rr=2, k=K]
    x = x.transpose(0, 1, 4, 5, 3, 6, 2, 7)
    # Merge (gi, tig) -> lane=32; merge (rr, k) -> (NU, 4)
    x = x.reshape(E, ntiles, G, 2, 32, NU, 4)
    # Swap (lane=32, NU) -> [E, ntiles, G, 2, NU, lane=32, 4]
    out = np.ascontiguousarray(x.transpose(0, 1, 2, 3, 5, 4, 6), dtype="<u4")
    return out[0] if squeeze else out


def pack_lno_from_sym(sym: np.ndarray, K: int) -> np.ndarray:
    """Direct `[..., N, Kc/2]` uint8 symbols -> YASAKANI `lno` uint4 layout (`<u4`)."""
    return pack_lno_from_row(pack_row_words(sym, K), K)


def unpack_lno_to_row(lno_u32: np.ndarray, E: int, N: int, Kc: int, K: int) -> np.ndarray:
    """Exact inverse of `pack_lno_from_row`: flat or shaped `<u4` -> `[E, N, Kc/256, 4*K]` uint32."""
    assert K in (4, 6, 8) and N % 16 == 0 and Kc % 512 == 0
    ntiles = N // 16
    G = Kc // 512
    NU = K // 2
    x = np.asarray(lno_u32, dtype="<u4").reshape(E, ntiles, G, 2, NU, 32, 4)
    x = x.transpose(0, 1, 2, 3, 5, 4, 6).reshape(E, ntiles, G, 2, 8, 4, 2, K)
    x = x.transpose(0, 1, 6, 4, 2, 3, 5, 7)
    return np.ascontiguousarray(x.reshape(E, N, 2 * G, 4 * K), dtype="<u4")


def unpack_lno_to_sym(lno_u32: np.ndarray, E: int, N: int, Kc: int, K: int) -> np.ndarray:
    """Unpack `lno` buffer back to `[E, N, Kc/2]` uint8 symbols."""
    return unpack_row_words(unpack_lno_to_row(lno_u32, E, N, Kc, K), K)


def unpack_lno_to_sym_torch(lno_u32: torch.Tensor, E: int, N: int, Kc: int, K: int) -> torch.Tensor:
    """Bit-exact zero-loop GPU/CPU torch unpack of `lno` `<i4` tensor -> `[E, N, Kc//256, 128]` uint8 symbols."""
    assert K in (4, 6, 8) and N % 16 == 0 and Kc % 512 == 0
    ntiles = N // 16
    G = Kc // 512
    NU = K // 2
    x = lno_u32.reshape(E, ntiles, G, 2, NU, 32, 4)
    x = x.permute(0, 1, 2, 3, 5, 4, 6).reshape(E, ntiles, G, 2, 8, 4, 2, K)
    rw = x.permute(0, 1, 6, 4, 2, 3, 5, 7).contiguous().reshape(E, N, 2 * G, 4 * K)
    b = rw.view(torch.uint8)
    if K == 8:
        return b
    if K == 4:
        lo = b & 0x0F
        hi = (b >> 4) & 0x0F
        return torch.stack([lo, hi], dim=-1).reshape(E, N, 2 * G, STEPS)
    # K == 6: 4 symbols per 3 bytes (24 bits)
    b3 = b.reshape(E, N, 2 * G, 32, 3).to(torch.int16)
    b0, b1, b2 = b3[..., 0], b3[..., 1], b3[..., 2]
    s0 = b0 & 0x3F
    s1 = (b0 >> 6) | ((b1 & 0x0F) << 2)
    s2 = (b1 >> 4) | ((b2 & 0x03) << 4)
    s3 = b2 >> 2
    return torch.stack([s0, s1, s2, s3], dim=-1).reshape(E, N, 2 * G, STEPS).to(torch.uint8)


def decode_blocks_vec(sym: torch.Tensor, lut: torch.Tensor, sc: torch.Tensor, K: int) -> torch.Tensor:
    """Bit-exact zero-loop trellis decoder for `sym [..., ks, 128]`, `lut [4096, 2]`, `sc [..., 1]` -> `[..., ks*256]`."""
    s = sym.to(torch.int64)
    z = torch.zeros_like(s[..., :1])
    if K == 4:
        p1 = torch.cat([z, s[..., :-1]], dim=-1)
        p2 = torch.cat([z, z, s[..., :-2]], dim=-1)
        st = p2 | (p1 << 4) | (s << 8)
    else:
        prev = torch.cat([z, s[..., :-1]], dim=-1)
        st = (prev >> (2 * K - STATE_BITS)) | (s << (STATE_BITS - K))
    vals = lut[st]
    return vals.reshape(*sym.shape[:-2], sym.shape[-2] * SEQ_WEIGHTS) * sc


def decode_lno_exact(
    lno_bytes: bytes | np.ndarray,
    scale_f16: np.ndarray,
    raw_lut_u16: np.ndarray,
    N: int,
    Kc: int,
    K: int,
    has_rot_out: bool = True,
    seed: int = SIGN_SEED,
    engine_table: bool = False,
    device: str = "cpu",
) -> torch.Tensor:
    """Decode one LNORD `lno` matrix `[N, Kc]` back to float32 model coordinates (fast zero-loop GPU/CPU)."""
    u32_np = np.frombuffer(lno_bytes, dtype="<i4") if isinstance(lno_bytes, (bytes, bytearray, memoryview)) else np.asarray(lno_bytes).view("<i4")
    sc_np = np.asarray(scale_f16, dtype="<u2").view("<f2").astype(np.float32)
    lut = lut_to_torch_f32(raw_lut_u16, device=device, engine_table=engine_table)
    si_np, so_np = sign_vectors(Kc, N if has_rot_out else 0, seed=seed)
    si = torch.from_numpy(si_np).to(device)
    if not has_rot_out and N > 16384:
        # Chunked along 16-row ntiles for large vocab matrices (lm_head) to cap peak VRAM < 2.2 GiB
        ntiles = N // 16
        tile_i4 = (16 * Kc * K) // 64
        u32_tiles = u32_np.reshape(ntiles, tile_i4)
        out = torch.empty((N, Kc), dtype=torch.float32, device=device)
        t_step = 1024  # 16,384 rows per chunk
        for t0 in range(0, ntiles, t_step):
            t1 = min(ntiles, t0 + t_step)
            r0, r1 = t0 * 16, t1 * 16
            chunk_u32 = torch.from_numpy(np.array(u32_tiles[t0:t1], copy=True)).to(device)
            sym = unpack_lno_to_sym_torch(chunk_u32, 1, r1 - r0, Kc, K)[0]
            sc = torch.from_numpy(sc_np[r0:r1]).to(device)[:, None]
            M = decode_blocks_vec(sym, lut, sc, K)
            out[r0:r1] = fwht512_rows(M, si, inverse=True)
            del chunk_u32, sym, sc, M
        return out
    u32_t = torch.from_numpy(np.array(u32_np, copy=True)).to(device)
    sym = unpack_lno_to_sym_torch(u32_t, 1, N, Kc, K)[0]
    sc = torch.from_numpy(sc_np).to(device)[:, None]
    M = decode_blocks_vec(sym, lut, sc, K)
    so = torch.from_numpy(so_np).to(device) if has_rot_out else None
    return inverse_rotate(M, si, so)


def decode_row_exact(
    row_bytes: bytes | np.ndarray,
    scale_f16: np.ndarray,
    raw_lut_u16: np.ndarray,
    N: int,
    Kc: int,
    K: int,
    has_rot_out: bool = False,
    seed: int = SIGN_SEED,
    engine_table: bool = False,
    device: str = "cpu",
) -> torch.Tensor:
    """Decode one LNORD `row` matrix `[N, Kc]` (e.g., embed_tokens) back to float32 model coordinates."""
    u32 = np.frombuffer(row_bytes, dtype="<u4") if isinstance(row_bytes, (bytes, bytearray, memoryview)) else row_bytes
    rw = u32.reshape(N, Kc // SEQ_WEIGHTS, 4 * K)
    sym = unpack_row_words(rw, K)
    return decode_sym_matrix(sym, scale_f16, raw_lut_u16, N, Kc, K, has_rot_out, seed, engine_table, device)


def decode_sym_matrix(
    sym: np.ndarray,
    scale_f16: np.ndarray,
    raw_lut_u16: np.ndarray,
    N: int,
    Kc: int,
    K: int,
    has_rot_out: bool = True,
    seed: int = SIGN_SEED,
    engine_table: bool = False,
    device: str = "cpu",
) -> torch.Tensor:
    """Decode symbols `[N, Kc//2]` + fp16 scales `[N]` -> float32 `[N, Kc]` in model coordinates."""
    lut = lut_to_torch_f32(raw_lut_u16, device=device, engine_table=engine_table)
    sc_np = np.asarray(scale_f16, dtype="<u2").view("<f2").astype(np.float32)
    ks = Kc // SEQ_WEIGHTS
    si_np, so_np = sign_vectors(Kc, N if has_rot_out else 0, seed=seed)
    si = torch.from_numpy(si_np).to(device)
    if not has_rot_out and N > 16384:
        # Chunked decode for large vocab matrices (embed / lm_head) to keep peak VRAM < 2.2 GiB
        out = torch.empty((N, Kc), dtype=torch.float32, device=device)
        for r0 in range(0, N, 16384):
            r1 = min(N, r0 + 16384)
            sym_t = torch.from_numpy(np.asarray(sym[r0:r1], dtype=np.int64)).to(device)
            sc = torch.from_numpy(sc_np[r0:r1]).to(device)
            M = torch.empty((r1 - r0, Kc), dtype=torch.float32, device=device)
            for bi in range(ks):
                sb = sym_t[:, bi * STEPS : (bi + 1) * STEPS]
                M[:, bi * SEQ_WEIGHTS : (bi + 1) * SEQ_WEIGHTS] = decode_block(sb, lut, sc, K)
            out[r0:r1] = fwht512_rows(M, si, inverse=True)
            del sym_t, sc, M
        return out
    sc = torch.from_numpy(sc_np).to(device)
    sym_t = torch.from_numpy(np.asarray(sym, dtype=np.int64)).to(device)
    M = torch.empty((N, Kc), dtype=torch.float32, device=device)
    for bi in range(ks):
        sb = sym_t[:, bi * STEPS : (bi + 1) * STEPS]
        M[:, bi * SEQ_WEIGHTS : (bi + 1) * SEQ_WEIGHTS] = decode_block(sb, lut, sc, K)
    so = torch.from_numpy(so_np).to(device) if has_rot_out else None
    return inverse_rotate(M, si, so)


def simulate_q4_moe_lnord_warp_decode(
    lno_u32: np.ndarray,
    lut8_u16: np.ndarray,
    tau_f32: np.ndarray,
    N: int,
    Kc: int,
    K: int,
) -> np.ndarray:
    """Exact bit-level simulation of `q4_moe_lnord.cu` (lines 353-399) warp decoder for verification!

    Replays `lno_field<K>`, `carry_e`, `__shfl_sync(src)`, and `pair_a` verbatim in Python/NumPy
    to prove 100% bit-exact layout compatibility between `pack_lno_from_sym` and the CUDA Tensor Core kernel.
    Returns rotated matrix `M_sim [N, Kc]` float32 (`int8_lut * tau`).
    """
    NU = K // 2
    T_C = 12 - K
    TS = 3 * K - 12
    PM = (1 << (2 * K)) - 1
    TM = (1 << T_C) - 1
    FB = 4 * K
    ntiles = N // 16
    G = Kc // 512

    lno = np.asarray(lno_u32, dtype="<u4").reshape(ntiles, G, 2, NU, 32, 4)
    # Decode lut8_u16 -> pair of int8
    lut8_i8 = np.zeros((4096, 2), dtype=np.int8)
    lut8_i8[:, 0] = (lut8_u16 & 0xFF).astype(np.uint8).view(np.int8)
    lut8_i8[:, 1] = ((lut8_u16 >> 8) & 0xFF).astype(np.uint8).view(np.int8)

    M_i8 = np.zeros((N, Kc), dtype=np.int8)

    def lno_field(w_arr: np.ndarray, idx: int) -> np.ndarray:
        bit = FB * idx
        wi = bit >> 5
        sh = bit & 31
        v = w_arr[:, wi] >> np.uint32(sh)
        if sh + FB > 32:
            v = v | (w_arr[:, wi + 1] << np.uint32(32 - sh))
        if FB < 32:
            v = v & np.uint32((1 << FB) - 1)
        return v

    lanes = np.arange(32)
    gi = lanes >> 2     # [32] in 0..7
    tig = lanes & 3     # [32] in 0..3
    src = (lanes & ~3) | ((tig + 3) & 3)

    for tile in range(ntiles):
        for g in range(G):
            for blk in range(2):
                # w[lane, 0..2K-1]
                w = lno[tile, g, blk].transpose(1, 0, 2).reshape(32, 2 * K)
                carry_e = (w[:, K - 1] >> np.uint32(32 - T_C)) | ((w[:, 2 * K - 1] >> np.uint32(32 - T_C)) << np.uint32(T_C))
                nbv = carry_e[src]
                q0 = np.where(tig > 0, nbv & np.uint32(TM), np.uint32(0))
                q1 = np.where(tig > 0, nbv >> np.uint32(T_C), np.uint32(0))

                c_base = g * 512 + blk * 256 + 64 * tig
                r0 = tile * 16 + gi
                r1 = r0 + 8
                for m in range(8):
                    f0 = lno_field(w[:, :K], m)
                    f1 = lno_field(w[:, K:], m)
                    p10 = f0 & np.uint32(PM)
                    p20 = f0 >> np.uint32(2 * K)
                    p11 = f1 & np.uint32(PM)
                    p21 = f1 >> np.uint32(2 * K)

                    # 4 steps (8 weights) per m iteration for each of row0 and row1
                    W0a = q0 | (p10 << np.uint32(T_C))
                    W0b = (p10 >> np.uint32(TS)) | (p20 << np.uint32(T_C))
                    W1a = q1 | (p11 << np.uint32(T_C))
                    W1b = (p11 >> np.uint32(TS)) | (p21 << np.uint32(T_C))
                    q0 = p20 >> np.uint32(TS)
                    q1 = p21 >> np.uint32(TS)

                    col = c_base + 8 * m
                    for off, st in [(0, W0a & 0xFFF), (2, (W0a >> K) & 0xFFF), (4, W0b & 0xFFF), (6, (W0b >> K) & 0xFFF)]:
                        M_i8[r0, col + off] = lut8_i8[st, 0]
                        M_i8[r0, col + off + 1] = lut8_i8[st, 1]
                    for off, st in [(0, W1a & 0xFFF), (2, (W1a >> K) & 0xFFF), (4, W1b & 0xFFF), (6, (W1b >> K) & 0xFFF)]:
                        M_i8[r1, col + off] = lut8_i8[st, 0]
                        M_i8[r1, col + off + 1] = lut8_i8[st, 1]

    return M_i8.astype(np.float32) * tau_f32[:, None]


def simulate_a8_group512_linear(
    x: torch.Tensor,
    W_rot_int8: torch.Tensor,
    tau: torch.Tensor,
    si: torch.Tensor,
    so: torch.Tensor | None = None,
) -> torch.Tensor:
    """Simulate exact `q4_moe_lnord.cu` / `lnord.cu` INT8 activation + INT8-LUT matmul (`lno_wa8_tail`)."""
    orig_shape = x.shape
    xf = x.reshape(-1, orig_shape[-1]).float()
    xr = fwht512_rows(xf, si, inverse=False)
    # Round to fp16 before per-512 amax (exact match to `lno_wa8_tail`!)
    xr_h = xr.to(torch.float16).float()
    G = orig_shape[-1] // 512
    xg = xr_h.reshape(-1, G, 512)
    alpha = xg.abs().amax(dim=-1, keepdim=True) / 127.0  # [B, G, 1]
    inv = torch.where(alpha > 0, 1.0 / alpha, torch.zeros_like(alpha))
    qx = torch.clamp(torch.round(xg * inv), -127.0, 127.0)
    # Dequantized rotated input (exact equivalent of INT32 mma + alpha scaling)
    xq_f = (qx * alpha).reshape(-1, orig_shape[-1])
    y_rot = (xq_f @ W_rot_int8.float().t()) * tau[None, :]
    if so is not None:
        y = fwht512_rows(y_rot, so, inverse=True)
    else:
        y = y_rot
    return y.reshape(*orig_shape[:-1], W_rot_int8.shape[0]).to(x.dtype)


# ============================================================================
# 5. HC / Auxiliary Codecs: NVFP4, MXFP8, Q8_32
# ============================================================================
def quant_q8_32(w: torch.Tensor, chunk_rows: int = 16384) -> tuple[bytes, bytes]:
    R, C = w.shape
    assert C % 32 == 0, w.shape
    q_parts, s_parts = [], []
    for r0 in range(0, R, chunk_rows):
        blk = w[r0 : r0 + chunk_rows].detach().float().cpu().reshape(-1, C // 32, 32)
        sc_h = (blk.abs().amax(dim=-1) / 127.0).clamp_min(1e-12).to(torch.float16)
        sc_eff = sc_h.float().clamp_min(1e-12)
        q = torch.round(blk / sc_eff.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).reshape(-1, C)
        q_parts.append(q.contiguous().numpy().tobytes())
        s_parts.append(sc_h.contiguous().numpy().tobytes())
    return b"".join(q_parts), b"".join(s_parts)


def dequant_q8_32(q_bytes: bytes, s_bytes: bytes, R: int, C: int, device: str = "cpu") -> torch.Tensor:
    q = torch.from_numpy(np.frombuffer(q_bytes, dtype=np.int8).copy()).to(device).float().reshape(R, C // 32, 32)
    s = torch.from_numpy(np.frombuffer(s_bytes, dtype="<f2").copy()).to(device).float().reshape(R, C // 32, 1)
    return (q * s).reshape(R, C)


def quant_mxfp8(w: torch.Tensor, device: str = "cpu") -> tuple[bytes, bytes]:
    """MXFP8 (OCP): e4m3 [R, C] + u8 E8M0 exponent [R, C/32] (`val = e4m3 * 2^(e - 127)`)."""
    wf = w.detach().to(device=device, dtype=torch.float32)
    R, C = wf.shape
    assert C % 32 == 0, wf.shape
    blk = wf.reshape(R, C // 32, 32)
    amax = blk.abs().amax(dim=-1).clamp_min(2.0**-126)
    # E8M0 exponent: smallest power of 2 such that amax / 2^exp <= 448.0
    exp_f = torch.ceil(torch.log2(amax / E4M3_MAX))
    exp_i = torch.clamp(exp_f.to(torch.int32), -126, 127)
    scale = torch.pow(2.0, exp_i.float())
    q = (blk / scale.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    e_u8 = (exp_i + 127).to(torch.uint8)
    return q.reshape(R, C).view(torch.uint8).cpu().contiguous().numpy().tobytes(), e_u8.cpu().contiguous().numpy().tobytes()


def dequant_mxfp8(w_bytes: bytes, e_bytes: bytes, R: int, C: int, device: str = "cpu") -> torch.Tensor:
    w_u8 = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.uint8).copy()).to(device)
    w_f = w_u8.view(torch.float8_e4m3fn).float().reshape(R, C // 32, 32)
    e_i = torch.from_numpy(np.frombuffer(e_bytes, dtype=np.uint8).copy()).to(device).to(torch.int32) - 127
    scale = torch.pow(2.0, e_i.float()).reshape(R, C // 32, 1)
    return (w_f * scale).reshape(R, C)


def quant_nvfp4_fast(w: torch.Tensor, device: str = "cpu", search: int = 6) -> tuple[bytes, bytes, bytes]:
    """ModelOpt NVFP4: u8 [R, C/2] + e4m3 [R, C/16] + f32 [1] outer scale with MSE block-scale search."""
    wf = w.detach().to(device=device, dtype=torch.float32)
    R, C = wf.shape
    assert C % 16 == 0, wf.shape
    amax = wf.abs().amax().clamp_min(1e-12)
    f = (amax / NVFP4_DEN).float()
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=device, dtype=torch.float32)
    grid = torch.tensor(E2M1_VALS, device=device, dtype=torch.float32)

    ws_out, ss_out = [], []
    step = max(1, (1 << 20) // (C * max(1, search + 2)))
    for r0 in range(0, R, step):
        blk = wf[r0 : r0 + step].reshape(-1, C // 16, 16)
        per = (blk.abs().amax(dim=-1) / (6.0 * f)).clamp(2.0**-9, E4M3_MAX)
        base = per.to(torch.float8_e4m3fn).view(torch.uint8).long()
        be = bc = bq = None
        for off in (range(-search, 2) if search > 0 else range(0, 1)):
            code = (base + off).clamp(1, 126)
            s = code.to(torch.uint8).view(torch.float8_e4m3fn).float()
            inv = 1.0 / (s * f).clamp_min(1e-30)
            x = blk * inv.unsqueeze(-1)
            mag = x.abs()
            idx = torch.searchsorted(bounds, mag, right=False)
            idx = idx + ((mag == 0.75) | (mag == 1.75) | (mag == 3.5)).long()
            q = (idx + 8 * (x < 0).long()).to(torch.uint8)
            val = (grid[q.long()] * s.unsqueeze(-1)) * f
            err = (val - blk).square().sum(dim=-1)
            if be is None:
                be, bc, bq = err, code, q
            else:
                better = err < be
                be = torch.where(better, err, be)
                bc = torch.where(better, code, bc)
                bq = torch.where(better.unsqueeze(-1), q, bq)
        qf = bq.reshape(-1, C)
        ws_out.append(((qf[:, 1::2] << 4) | qf[:, 0::2]).to(torch.uint8).cpu())
        ss_out.append(bc.to(torch.uint8).cpu())

    packed = torch.cat(ws_out, dim=0).contiguous().numpy().tobytes()
    sc_bytes = torch.cat(ss_out, dim=0).contiguous().numpy().tobytes()
    f_bytes = struct.pack("<f", float(f.item()))
    return packed, sc_bytes, f_bytes


def dequant_nvfp4(w_bytes: bytes, s_bytes: bytes, o_bytes: bytes, R: int, C: int, device: str = "cpu") -> torch.Tensor:
    w_u8 = torch.from_numpy(np.frombuffer(w_bytes, dtype=np.uint8).copy()).to(device).reshape(R, C // 2)
    s_u8 = torch.from_numpy(np.frombuffer(s_bytes, dtype=np.uint8).copy()).to(device).reshape(R, C // 16)
    outer = struct.unpack("<f", o_bytes[:4])[0]
    lut = torch.tensor(E2M1_VALS, device=device, dtype=torch.float32)
    lo = (w_u8 & 0x0F).long()
    hi = ((w_u8 >> 4) & 0x0F).long()
    q = torch.stack([lo, hi], dim=-1).reshape(R, C // 16, 16)
    sc = s_u8.view(torch.float8_e4m3fn).float() * outer
    return (lut[q] * sc.unsqueeze(-1)).reshape(R, C)


# ============================================================================
# 6. YQK4 Container Writer & Reader (`q4_format.hpp` v1 100% compatible)
# ============================================================================
class Yqk4Writer:
    """Zero-copy 64-byte aligned YQK4 v1 container writer (4 MiB reserved header -> no double-disk temp copy)."""

    HEADER_RESERVE = 4 * 1024 * 1024  # 4 MiB (64B aligned; holds >10,000 tensor entries easily)

    def __init__(self, path: Path | str, meta: dict[str, Any]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.partial = self.path.with_name(self.path.name + ".partial")
        self.meta = meta
        self.entries: list[dict[str, Any]] = []
        self.fp = self.partial.open("w+b")
        self.fp.write(b"\x00" * self.HEADER_RESERVE)
        self.off = self.HEADER_RESERVE
        self.data_sha = hashlib.sha256()

    def _pad64(self) -> None:
        rem = self.off & 63
        if rem:
            pad = b"\x00" * (64 - rem)
            self.fp.write(pad)
            self.data_sha.update(pad)
            self.off += len(pad)

    def add_raw(self, name: str, dtype: int, shape: list[int], data: bytes | memoryview) -> None:
        self._pad64()
        start = self.off
        self.fp.write(data)
        self.data_sha.update(data)
        nbytes = len(data)
        self.off += nbytes
        self.entries.append({
            "name": name,
            "dtype": int(dtype),
            "shape": [int(d) for d in shape],
            "offset": int(start),
            "bytes": int(nbytes),
        })

    def add_f32(self, name: str, t: torch.Tensor | np.ndarray) -> None:
        arr = t.detach().float().contiguous().cpu().numpy() if isinstance(t, torch.Tensor) else np.ascontiguousarray(t, dtype="<f4")
        self.add_raw(name, DT_F32, list(arr.shape), arr.tobytes())

    def add_bf16(self, name: str, t: torch.Tensor) -> None:
        arr = t.detach().to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()
        self.add_raw(name, DT_BF16, list(arr.shape), arr.tobytes())

    def add_f16_u16(self, name: str, shape: list[int], u16_arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(u16_arr, dtype="<u2")
        self.add_raw(name, DT_F16, shape, arr.tobytes())

    def add_hc_linear(self, name: str, w: torch.Tensor, mode: str, device: str = "cpu") -> None:
        R, C = w.shape
        if mode == "nvfp4":
            pb, sb, fb = quant_nvfp4_fast(w, device=device)
            self.add_raw(name + ".w", DT_NVFP4, [R, C], pb)
            self.add_raw(name + ".s", DT_U8, [R, C // 16], sb)
            self.add_raw(name + ".o", DT_F32, [1], fb)
        elif mode == "mxfp8":
            wb, eb = quant_mxfp8(w, device=device)
            self.add_raw(name + ".m", DT_MXFP8, [R, C], wb)
            self.add_raw(name + ".e", DT_U8, [R, C // 32], eb)
        elif mode == "q8_32":
            qb, sb = quant_q8_32(w)
            self.add_raw(name + ".q", DT_Q8_32, [R, C], qb)
            self.add_raw(name + ".s", DT_U8, [R, C // 32, 2], sb)
        elif mode == "bf16":
            self.add_bf16(name, w)
        else:
            raise ValueError(f"Unsupported hc_dtype: {mode}")

    def add_global_luts(self, tables: dict[int, np.ndarray]) -> None:
        for K in (4, 6, 8):
            raw = tables[K]
            lut8_u16, gamma = build_lut8_and_gamma(raw)
            self.add_f16_u16(f"lnord.lut_k{K}", [1 << STATE_BITS, 2], raw)
            self.add_raw(f"lnord.lut8_k{K}", DT_U8, [1 << STATE_BITS, 2], np.ascontiguousarray(lut8_u16, dtype="<u2").tobytes())
            self.add_raw(f"lnord.gamma_k{K}", DT_F32, [1], struct.pack("<f", float(gamma)))

    def add_lnord_dense(self, name: str, sym: np.ndarray, sc_u16: np.ndarray, R: int, C: int, K: int, row_layout: bool = False) -> None:
        if row_layout:
            words = pack_row_words(sym, K)
            self.add_raw(name + ".row", DT_LNORD_ROW, [R, C], words.tobytes())
            self.add_f16_u16(name + ".sc", [R], sc_u16)
            self.add_raw(name + ".meta_k", DT_U8, [1], bytes([K]))
        else:
            lno = pack_lno_from_sym(sym, K)
            assert lno.nbytes == (R * C * K) // 16
            self.add_raw(name + ".lno", K_TO_DT[K], [R, C], lno.tobytes())
            self.add_f16_u16(name + ".sc", [R], sc_u16)

    def add_lnord_experts(
        self,
        name: str,
        lno_chunks: list[bytes],
        sc_u16: np.ndarray,
        E: int,
        R: int,
        C: int,
        K: int,
        eid_k: np.ndarray | None = None,
    ) -> None:
        """Write `[E, R, C]` MoE experts in `lno` layout + fp16 scales + Expert Indirection Table (`eid_off`, `eid_k`)."""
        assert len(lno_chunks) == E
        eid_off = np.empty(E + 1, dtype="<i8")
        cur = 0
        for e, ch in enumerate(lno_chunks):
            eid_off[e] = cur
            cur += len(ch)
        eid_off[E] = cur
        if eid_k is None:
            eid_k = np.full(E, K, dtype=np.uint8)
        else:
            eid_k = np.asarray(eid_k, dtype=np.uint8)

        # Stream-write concatenated lno directly to file without doubling RAM!
        self._pad64()
        start = self.off
        for ch in lno_chunks:
            self.fp.write(ch)
            self.data_sha.update(ch)
        self.off += cur
        self.entries.append({
            "name": name + ".lno",
            "dtype": int(K_TO_DT[K]),
            "shape": [E, R, C],
            "offset": int(start),
            "bytes": int(cur),
        })
        self.add_f16_u16(name + ".sc", [E, R], sc_u16)
        self.add_raw(name + ".eid_off", DT_I64, [E + 1], eid_off.tobytes())
        self.add_raw(name + ".eid_k", DT_U8, [E], eid_k.tobytes())

    def finalize(self) -> dict[str, Any]:
        self._pad64()
        data_off = self.HEADER_RESERVE
        data_size = self.off - data_off

        manifest = {
            "format": "YQK4",
            "version": 1,
            "model": self.meta,
            "tensors": self.entries,
        }
        jbytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        if 32 + len(jbytes) > data_off:
            self.fp.close()
            raise RuntimeError(f"YQK4 manifest ({len(jbytes)} B) exceeded HEADER_RESERVE ({data_off} B)")
        pad_hdr = data_off - (32 + len(jbytes))
        hdr = struct.pack("<4sIQQQ", b"YQK4", 1, len(jbytes), data_off, data_size) + jbytes + (b"\x00" * pad_hdr)

        self.fp.seek(0)
        self.fp.write(hdr)
        self.fp.flush()
        self.fp.close()

        self.partial.replace(self.path)
        sz = self.path.stat().st_size
        return {
            "file": self.path.name,
            "bytes": sz,
            "gib": round(sz / (1024**3), 4),
            "tensors": len(self.entries),
            "data_sha256": self.data_sha.hexdigest(),
        }


class Yqk4Reader:
    """Zero-copy memmap reader mirroring `q4_format.hpp::Yqk4Container`."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        if self.size < 32 or bytes(self.mm[:4]) != b"YQK4":
            raise ValueError(f"Invalid YQK4 magic: {path}")
        self.ver, self.jlen, self.data_off, self.data_sz = struct.unpack_from("<IQQQ", self.mm, 4)
        if self.ver != 1 or 32 + self.jlen > self.size:
            raise ValueError(f"Unsupported or truncated YQK4 header (ver={self.ver})")
        root = json.loads(bytes(self.mm[32 : 32 + self.jlen]).decode("utf-8"))
        self.meta: dict[str, Any] = root["model"]
        self.entries: dict[str, dict[str, Any]] = {t["name"]: t for t in root["tensors"]}

    def has(self, name: str) -> bool:
        return name in self.entries

    def raw(self, name: str) -> memoryview:
        e = self.entries[name]
        return memoryview(self.mm[e["offset"] : e["offset"] + e["bytes"]])

    def array(self, name: str, dtype) -> np.ndarray:
        e = self.entries[name]
        return np.frombuffer(self.raw(name), dtype=dtype)

    def get_f32(self, name: str, device: str = "cpu") -> torch.Tensor:
        e = self.entries[name]
        arr = self.array(name, "<f4").reshape(e["shape"]).copy()
        return torch.from_numpy(arr).to(device)

    def get_bf16(self, name: str, device: str = "cpu") -> torch.Tensor:
        e = self.entries[name]
        arr = self.array(name, "<u2").reshape(e["shape"]).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).to(device)

    def get_lut_u16(self, K: int) -> np.ndarray:
        return self.array(f"lnord.lut_k{K}", "<u2").copy()

    def decode_linear(self, name: str, has_rot_out: bool, engine_table: bool = False, device: str = "cpu") -> torch.Tensor:
        """Decode any linear tensor (LNORD, NVFP4, MXFP8, Q8_32, BF16) to float32 `[R, C]`."""
        if self.has(name + ".lno"):
            e = self.entries[name + ".lno"]
            R, C = e["shape"]
            K = DT_TO_K[e["dtype"]]
            sc = self.array(name + ".sc", "<u2")
            seed = int(self.meta.get("lnord", {}).get("sign_seed", SIGN_SEED))
            return decode_lno_exact(self.raw(name + ".lno"), sc, self.get_lut_u16(K), R, C, K, has_rot_out, seed, engine_table, device)
        if self.has(name + ".row"):
            e = self.entries[name + ".row"]
            R, C = e["shape"]
            K = int(self.array(name + ".meta_k", np.uint8)[0])
            sc = self.array(name + ".sc", "<u2")
            seed = int(self.meta.get("lnord", {}).get("sign_seed", SIGN_SEED))
            return decode_row_exact(self.raw(name + ".row"), sc, self.get_lut_u16(K), R, C, K, has_rot_out, seed, engine_table, device)
        if self.has(name + ".w"):
            e = self.entries[name + ".w"]
            R, C = e["shape"]
            return dequant_nvfp4(bytes(self.raw(name + ".w")), bytes(self.raw(name + ".s")), bytes(self.raw(name + ".o")), R, C, device)
        if self.has(name + ".m"):
            e = self.entries[name + ".m"]
            R, C = e["shape"]
            return dequant_mxfp8(bytes(self.raw(name + ".m")), bytes(self.raw(name + ".e")), R, C, device)
        if self.has(name + ".q"):
            e = self.entries[name + ".q"]
            R, C = e["shape"]
            return dequant_q8_32(bytes(self.raw(name + ".q")), bytes(self.raw(name + ".s")), R, C, device)
        if self.has(name):
            return self.get_bf16(name, device=device).float()
        raise KeyError(f"Missing linear weight in YQK4: {name}")

    def decode_expert(
        self,
        name: str,
        expert_id: int,
        has_rot_out: bool = True,
        engine_table: bool = False,
        device: str = "cpu",
    ) -> torch.Tensor:
        """Decode a single expert `expert_id` from `name.{lno,sc,eid_off,eid_k}` -> float32 `[R, C]`."""
        e_lno = self.entries[name + ".lno"]
        E, R, C = e_lno["shape"]
        eid_off = self.array(name + ".eid_off", "<i8")
        eid_k = self.array(name + ".eid_k", np.uint8)
        K = int(eid_k[expert_id])
        b0, b1 = int(eid_off[expert_id]), int(eid_off[expert_id + 1])
        buf = self.raw(name + ".lno")[b0:b1]
        sc = self.array(name + ".sc", "<u2").reshape(E, R)[expert_id]
        seed = int(self.meta.get("lnord", {}).get("sign_seed", SIGN_SEED))
        return decode_lno_exact(buf, sc, self.get_lut_u16(K), R, C, K, has_rot_out, seed, engine_table, device)

    def decode_all_experts(
        self,
        name: str,
        has_rot_out: bool = True,
        engine_table: bool = False,
        device: str = "cuda",
        chunk_experts: int = 32,
    ) -> torch.Tensor:
        """Batch-decode ALL `[E, R, C]` MoE experts (LNORD OR NVFP4) directly on GPU -> float32 `[E, R, C]`."""
        if self.has(name + ".lno"):
            e_lno = self.entries[name + ".lno"]
            E, R, C = e_lno["shape"]
            eid_off = self.array(name + ".eid_off", "<i8")
            eid_k = self.array(name + ".eid_k", np.uint8)
            K0 = int(eid_k[0])
            uniform_k = bool(np.all(eid_k == K0))
            seed = int(self.meta.get("lnord", {}).get("sign_seed", SIGN_SEED))
            si_np, so_np = sign_vectors(C, R if has_rot_out else 0, seed=seed)
            si = torch.from_numpy(si_np).to(device)
            so = torch.from_numpy(so_np).to(device) if has_rot_out else None
            sc_all = self.array(name + ".sc", "<u2").reshape(E, R).view("<f2").astype(np.float32)
            out = torch.empty((E, R, C), dtype=torch.float32, device=device)
            if uniform_k:
                lut = lut_to_torch_f32(self.get_lut_u16(K0), device=device, engine_table=engine_table)
                raw_i4 = np.frombuffer(self.raw(name + ".lno"), dtype="<i4").reshape(E, -1)
                for e0 in range(0, E, chunk_experts):
                    e1 = min(E, e0 + chunk_experts)
                    u_t = torch.from_numpy(np.array(raw_i4[e0:e1], copy=True)).to(device)
                    sym = unpack_lno_to_sym_torch(u_t, e1 - e0, R, C, K0)
                    sc = torch.from_numpy(np.array(sc_all[e0:e1], copy=True)).to(device)[..., None]
                    M = decode_blocks_vec(sym, lut, sc, K0)
                    out[e0:e1] = inverse_rotate(M, si, so)
                    del u_t, sym, sc, M
            else:
                for e in range(E):
                    out[e] = self.decode_expert(name, e, has_rot_out, engine_table, device)
            return out

        # NVFP4 MoE format (`work/models/qwen4_p1_q8.yq4` & `qwen4_p1_fp4_all.yq4`)
        e_w = self.entries[name]
        E, R, C = e_w["shape"]
        w_all = self.array(name, np.uint8).reshape(E, R, C // 2)
        s_all = self.array(name + "_sc", np.uint8).reshape(E, R, C // 16)
        o_entry = self.entries[name + "_outer"]
        o_all = self.array(name + "_outer", "<f4").reshape(o_entry["shape"])
        lut = torch.tensor(E2M1_VALS, dtype=torch.float32, device=device)
        out = torch.empty((E, R, C), dtype=torch.float32, device=device)
        for e0 in range(0, E, chunk_experts):
            e1 = min(E, e0 + chunk_experts)
            B = e1 - e0
            wt = torch.from_numpy(np.array(w_all[e0:e1], copy=True)).to(device)
            st = torch.from_numpy(np.array(s_all[e0:e1], copy=True)).to(device).view(torch.float8_e4m3fn).float()
            ot = torch.from_numpy(np.array(o_all[e0:e1], copy=True)).to(device)
            if ot.ndim == 2 and ot.shape[1] == 2:
                # Interleaved gate (0::2) / up (1::2) outer scales
                o_row = torch.empty((B, R, 1), dtype=torch.float32, device=device)
                o_row[:, 0::2, 0] = ot[:, 0:1]
                o_row[:, 1::2, 0] = ot[:, 1:2]
            else:
                o_row = ot.reshape(B, 1, 1)
            lo = (wt & 0x0F).long()
            hi = ((wt >> 4) & 0x0F).long()
            q = torch.stack([lo, hi], dim=-1).reshape(B, R, C // 16, 16)
            out[e0:e1] = (lut[q] * (st * o_row).unsqueeze(-1)).reshape(B, R, C)
            del wt, st, ot, o_row, lo, hi, q
        return out

    def close(self) -> None:
        if hasattr(self, "mm") and self.mm is not None:
            del self.mm
            self.mm = None


# ============================================================================
# 7. PLE8 (FP8-E4M3, 19.07 GiB) & PLE4 (Q4_0, 9.83 GiB) Writers / Readers
# ============================================================================
def pack_ple_header(
    magic: bytes,
    total_rows: int,
    dim: int,
    eos_token_id: int,
    weight_scale: float,
    multipliers: list[int],
    vocab_sizes: list[int],
    offsets: list[int],
) -> bytes:
    assert magic in (b"PLE8", b"PLE4") and len(multipliers) == 3 and len(vocab_sizes) == 16 and len(offsets) == 16
    hdr = struct.pack("<4sIQIifI", magic, 1, total_rows, dim, eos_token_id, float(weight_scale), 0)
    hdr += struct.pack("<3q16q16q", *multipliers, *vocab_sizes, *offsets)
    assert len(hdr) == 312
    return hdr + b"\x00" * (512 - len(hdr))


def parse_ple_header(buf: bytes | memoryview) -> dict[str, Any]:
    assert len(buf) >= 512
    magic, ver, total_rows, dim, eos, wscale, _ = struct.unpack_from("<4sIQIifI", buf, 0)
    if magic not in (b"PLE8", b"PLE4") or ver != 1:
        raise ValueError(f"Unsupported PLE header: magic={magic!r}, ver={ver}")
    mult = list(struct.unpack_from("<3q", buf, 32))
    vsizes = list(struct.unpack_from("<16q", buf, 56))
    offs = list(struct.unpack_from("<16q", buf, 184))
    return {
        "magic": magic.decode("ascii"),
        "version": ver,
        "total_rows": total_rows,
        "dim": dim,
        "eos_token_id": eos,
        "weight_scale": wscale,
        "multipliers": mult,
        "vocab_sizes": vsizes,
        "offsets": offs,
    }


def quantize_ple4_chunk(rows_f32: torch.Tensor) -> bytes:
    """Quantize `[M, 128]` float32 PLE rows into 66-byte interleaved `Ple4Row` records (2B fp16 scale + 64B nibbles)."""
    M, D = rows_f32.shape
    assert D == 128
    amax = rows_f32.abs().amax(dim=-1)  # [M]
    sc_h = (amax / 7.0).clamp_min(1e-7).to(torch.float16)
    sc_eff = sc_h.float().clamp_min(1e-7)
    q = torch.round(rows_f32 / sc_eff[:, None]).clamp(-7, 7).to(torch.int16) + 8  # [1..15]
    q_u8 = q.to(torch.uint8)
    packed = ((q_u8[:, 1::2] << 4) | q_u8[:, 0::2]).cpu().numpy()  # [M, 64] uint8
    sc_bytes = sc_h.cpu().numpy().view(np.uint8).reshape(M, 2)     # [M, 2] uint8
    interleaved = np.empty((M, 66), dtype=np.uint8)
    interleaved[:, :2] = sc_bytes
    interleaved[:, 2:] = packed
    return interleaved.tobytes()


class PleSidecarReader:
    """Memmap reader for both `.ple8` (FP8-E4M3) and `.ple4` (Q4_0) host sidecars."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        self.hdr = parse_ple_header(self.mm[:512])
        self.is_ple4 = self.hdr["magic"] == "PLE4"
        self.total_rows = int(self.hdr["total_rows"])
        self.dim = int(self.hdr["dim"])
        self.eos = int(self.hdr["eos_token_id"])
        self.weight_scale = float(self.hdr["weight_scale"])
        self.multipliers = self.hdr["multipliers"]
        self.vocab_sizes = self.hdr["vocab_sizes"]
        self.offsets = self.hdr["offsets"]
        row_bytes = 66 if self.is_ple4 else self.dim
        expected = 512 + self.total_rows * row_bytes
        if self.mm.size < expected:
            raise ValueError(f"Truncated {self.hdr['magic']} file: {self.mm.size} < {expected}")
        self.body = self.mm[512 : 512 + self.total_rows * row_bytes].reshape(self.total_rows, row_bytes)

    def hash_ids(self, token_ids: list[int], prev_ctx: list[int] | None = None) -> tuple[np.ndarray, list[int]]:
        ctx = [self.eos, self.eos] if prev_ctx is None else list(prev_ctx)
        hist = ctx + list(token_ids)
        T = len(token_ids)
        out = np.empty((T, 16), dtype=np.int64)
        M0, M1, M2 = self.multipliers
        eos = self.eos
        for t in range(T):
            p = 2 + t
            c0, c1, c2 = hist[p], hist[p - 1], hist[p - 2]
            if c1 == eos:
                c1 = c2 = eos
            elif c2 == eos:
                c2 = eos
            m2 = (c0 * M0) ^ (c1 * M1)
            m3 = m2 ^ (c2 * M2)
            for h in range(8):
                out[t, h] = (m2 % self.vocab_sizes[h]) + self.offsets[h]
            for h in range(8, 16):
                out[t, h] = (m3 % self.vocab_sizes[h]) + self.offsets[h]
        return out, hist[-2:]

    def lookup(self, row_ids: np.ndarray, device: str = "cpu") -> torch.Tensor:
        """Gather `[T, 16]` row indices -> `[1, T, 2048]` float32 tensor."""
        T = row_ids.shape[0]
        flat = row_ids.reshape(-1)
        raw = np.ascontiguousarray(self.body[flat])  # [T*16, 66 or 128]
        if self.is_ple4:
            sc = raw[:, :2].copy().view("<f2").astype(np.float32)  # [N, 1]
            pk = raw[:, 2:]  # [N, 64]
            lo = (pk & 0x0F).astype(np.int16) - 8
            hi = ((pk >> 4) & 0x0F).astype(np.int16) - 8
            vals = np.empty((flat.size, 128), dtype=np.float32)
            vals[:, 0::2] = lo * sc
            vals[:, 1::2] = hi * sc
            t = torch.from_numpy(vals)
        else:
            t_u8 = torch.from_numpy(raw.copy())
            t = t_u8.view(torch.float8_e4m3fn).float() * self.weight_scale
        return t.reshape(1, T, 16 * self.dim).to(device=device, dtype=torch.float32)

    def close(self) -> None:
        if hasattr(self, "mm") and self.mm is not None:
            del self.body
            del self.mm
            self.mm = None


# ============================================================================
# 8. Exact Byte Budget Calculator (matches LNORD_FORMAT_SPEC.md §5)
# ============================================================================
def compute_profile_bytes(profile: ProfileSpec, hc_dtype: str | None = None) -> dict[str, Any]:
    """Compute exact payload bytes (disk & GPU VRAM with FP32 tau) for full 40-layer Qwen4-35B-A3B."""
    hc = profile.hc_dtype if (hc_dtype in (None, "auto") or profile.dense_dtype == "q8_32") else hc_dtype

    def lnord_b(n_layers: int, n_exp: int, R: int, C: int, K: int, scale_b: int) -> int:
        return n_layers * n_exp * ((R * C * K) // 16 + R * scale_b)

    def q8_32_b(n_layers: int, R: int, C: int) -> int:
        return n_layers * (R * C + R * (C // 32) * 2)

    eid_meta = 40 * 2 * (257 * 8 + 256)
    moe_disk = lnord_b(40, 256, 1024, 2048, profile.moe_k, 2) + lnord_b(40, 256, 2048, 512, profile.moe_k, 2) + eid_meta
    moe_vram = lnord_b(40, 256, 1024, 2048, profile.moe_k, 4) + lnord_b(40, 256, 2048, 512, profile.moe_k, 4) + eid_meta

    dense_specs = [
        (30, 12288, 2048), (30, 2048, 4096),
        (10, 9216, 2048), (10, 640, 2048), (10, 2048, 4096),
        (40, 1024, 2048), (40, 2048, 512),
        (1, 8192, 2048), (1, 2048, 2048),
    ]
    if profile.dense_dtype == "q8_32":
        dense_disk = sum(q8_32_b(nl, r, c) for nl, r, c in dense_specs)
        dense_vram = dense_disk
    else:
        dense_disk = sum(lnord_b(nl, 1, r, c, profile.dense_k, 2) for nl, r, c in dense_specs)
        dense_vram = sum(lnord_b(nl, 1, r, c, profile.dense_k, 4) for nl, r, c in dense_specs)

    hc_params = 81 * (256 * 8192 + 8192 * 256)
    if hc == "nvfp4":
        hc_b = hc_params // 2 + hc_params // 16 + 81 * 2 * 4
    elif hc == "mxfp8":
        hc_b = hc_params + hc_params // 32
    elif hc == "q8_32":
        hc_b = hc_params + (hc_params // 32) * 2
    else:
        hc_b = hc_params * 2

    prot_b = (
        40 * 256 * 2048 * 2      # router BF16
        + 30 * 64 * 2048 * 2     # gdn.ab BF16
        + 80 * 4 * 8192 * 2      # hc.inj BF16
        + 40 * 2048 * 4          # sh.gate FP32
        + 31 * 8192 * 4 * 4      # conv1d FP32
        + (8192 + 80 * 8192 + 3 * 8192 + 30 * (32 + 32 + 128) + 10 * (256 + 256 + 128 + 128)) * 4
    )
    if profile.embed_dtype == "q8_32":
        emb_disk = emb_vram = q8_32_b(1, 248320, 2048)
    else:
        emb_disk = lnord_b(1, 1, 248320, 2048, profile.embed_k, 2) + 1
        emb_vram = lnord_b(1, 1, 248320, 2048, profile.embed_k, 4) + 1
    if profile.head_dtype == "q8_32":
        head_disk = head_vram = q8_32_b(1, 248320, 2048)
    else:
        head_disk = lnord_b(1, 1, 248320, 2048, profile.head_k, 2)
        head_vram = lnord_b(1, 1, 248320, 2048, profile.head_k, 4)
    luts_b = 3 * (16384 + 8192 + 4)

    tot_disk = moe_disk + dense_disk + hc_b + prot_b + emb_disk + head_disk + luts_b
    tot_vram = moe_vram + dense_vram + hc_b + prot_b + emb_vram + head_vram + luts_b
    return {
        "profile": profile.name,
        "hc_dtype": hc,
        "disk_bytes": tot_disk,
        "disk_gib": round(tot_disk / (1024**3), 4),
        "vram_bytes": tot_vram,
        "vram_gib": round(tot_vram / (1024**3), 4),
        "moe_disk_gib": round(moe_disk / (1024**3), 4),
        "dense_disk_gib": round(dense_disk / (1024**3), 4),
        "hc_gib": round(hc_b / (1024**3), 4),
        "protected_mib": round(prot_b / (1024**2), 2),
        "ple8_gib": round((512 + 160003584 * 128) / (1024**3), 4),
        "ple4_gib": round((512 + 160003584 * 66) / (1024**3), 4),
    }
