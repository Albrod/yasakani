# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""inkling2_quant.py - the quantisers of the Inkling-2 conversion (numpy; an optional PyTorch version for a GPU).

Both write the encodings that the experts of the published checkpoint already use (docs/FORMAT.md, section 10):

* NVFP4: value = (e2m1[code] * e4m3[block scale]) * factor, factor = amax / 2688 (float32), one factor per matrix, blocks of 16
  along the columns.  The block scale is chosen among the E4M3 codes base - search .. base + 1, base being the plain rule
  (largest magnitude of the block / 6 / factor, rounded to E4M3), by the smallest squared error of the decoded block; the codes
  are the nearest E2M1 values (ties to the even code), with saturation at 6.
* MXFP8: value = e4m3[byte] * 2 ** (exponent - 127), blocks of 32 along the columns.  The exponent is chosen between
  ceil(log2(largest magnitude / 448)) - 1 and that value, by the smallest squared error.

Every step is the same float32 operation, in the same order, in both versions, so that they give the same bytes.  This includes
the sum of the 16 (32) squared errors of a block, which decides between candidates whose errors are close: it is summed as a
halving tree (x[:8] + x[8:], then x[:4] + x[4:], ...), the order in which PyTorch sums the last axis of such blocks on a CUDA
device, so that the bytes are also those of a plain PyTorch implementation on a GPU.  ``nvfp4_quant`` / ``mxfp8_quant`` take a
float32 matrix [rows, cols] and return the parts as numpy arrays.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__:
    from . import lnord_common as _lc
else:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import lnord_common as _lc

E4M3_MAX = _lc.E4M3_MAX
NVFP4_DEN = _lc.NVFP4_DEN
E2M1_BOUNDS = _lc.E2M1_BOUNDS
E2M1_VALUES = _lc.E2M1_VALS
E4M3 = _lc.E4M3
THREADS = _lc.DEFAULT_THREADS

e4m3_encode = _lc.e4m3_encode
e2m1_encode = _lc.e2m1_encode
block_sum = _lc.block_sum_halving


def nvfp4_quant(w: np.ndarray, search: int = 6, threads: int = THREADS) -> Dict[str, np.ndarray]:
    """w float32 [rows, cols] -> {weight [rows, cols/2] uint8, scale [rows, cols/16] E4M3 bytes, amax [1], denominator [1]}."""
    wf = np.ascontiguousarray(w, np.float32)
    weight, scale, amax = _lc.quant_nvfp4_fast(
        wf, search=search, use_halving_tree=True, return_amax=True, zero_fallback="inkling2", threads=threads,
    )
    return {
        "weight": weight,
        "scale": scale,
        "amax": np.array([amax], np.float32),
        "denominator": np.array([NVFP4_DEN], np.float32),
    }


def mxfp8_quant(w: np.ndarray, search: int = 1, threads: int = THREADS) -> Dict[str, np.ndarray]:
    """w float32 [rows, cols] -> {weight [rows, cols] E4M3 bytes, scale [rows, cols/32] exponent bytes}."""
    wf = np.ascontiguousarray(w, np.float32)
    if search > 0:
        weight, scale = _lc.quant_mxfp8(wf, search_exp=True, use_halving_tree=True, threads=threads)
        return {"weight": weight, "scale": scale}
    rows, cols = wf.shape
    assert cols % 32 == 0, wf.shape
    blocks = wf.reshape(rows, cols // 32, 32)
    descale = np.abs(blocks).max(axis=-1) / np.float32(E4M3_MAX)
    with np.errstate(divide="ignore"):
        e = np.where(descale > 0, np.ceil(np.log2(descale)), np.float32(-127.0))
    e = np.clip(e, -127, 127).astype(np.int32)
    weight = e4m3_encode(blocks * np.ldexp(np.float32(1.0), -e)[..., None]).reshape(rows, cols)
    return {"weight": weight, "scale": (e + 127).astype(np.uint8)}


# ---- the same on a PyTorch device (optional) ------------------------------------------------------------------------------------
def torch_quantisers(device: str):
    """(nvfp4_quant, mxfp8_quant) running on a PyTorch device, with the results moved back to numpy.  Same steps as above."""
    import torch

    dev = torch.device(device)

    def nv(w, search=6, threads=None):
        wt = torch.from_numpy(np.ascontiguousarray(w, np.float32)).to(dev)
        weight, scale, amax = _lc.quant_nvfp4_fast(
            wt, search=search, use_halving_tree=True, return_amax=True, zero_fallback="inkling2", device=device,
        )
        return {
            "weight": weight.cpu().numpy(),
            "scale": scale.cpu().numpy(),
            "amax": np.array([amax], np.float32),
            "denominator": np.array([NVFP4_DEN], np.float32),
        }

    def mx(w, search=1, threads=None):
        wt = torch.from_numpy(np.ascontiguousarray(w, np.float32)).to(dev)
        if search > 0:
            weight, scale = _lc.quant_mxfp8(wt, search_exp=True, use_halving_tree=True, device=device)
            return {"weight": weight.cpu().numpy(), "scale": scale.cpu().numpy()}
        rows, cols = wt.shape
        blocks = wt.reshape(rows, cols // 32, 32)
        descale = blocks.abs().amax(-1) / E4M3_MAX
        e = torch.where(descale > 0, torch.ceil(torch.log2(descale)), torch.full_like(descale, -127.0)).clamp(-127, 127)
        b = (blocks * torch.exp2(-e)[..., None]).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
        return {"weight": b.reshape(rows, cols).cpu().numpy(), "scale": (e + 127).to(torch.uint8).cpu().numpy()}

    return nv, mx
