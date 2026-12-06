#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""qwen4_lnord_convert.py — Qwen4-35B-A3B Hessian-Calibrated LNORD (K=8/6/4) Converter.

Dual-target pipeline for Google Colab Ultra (H100 / A100 80GB) & Local RTX 5090 (32GB):
  1. Builds diverse 4-domain calibration windows (EN / JA / Code / Math, 20-64 windows).
  2. Streams `Qwen/Qwen4-35B-A3B` BF16 layer-by-layer (local 33-shard OR HTTP Range streaming):
       - Exact forward through PLE (Layer 1) + Gated Residual (HC) + Chunk-64 GDN + QSA + 256E MoE.
       - Collects input Hessians `H = X^T X` for every Dense linear matrix and EVERY routed expert
         (routing-weight-squared covariance + empirical Bayesian shrinkage & adaptive damping for
         low-frequency experts).
       - Invokes YASAKANI `yskn_trellis` (`trellis_search.cu`) for K=8 / K=6 / K=4 in one sweep.
       - Resumable per-layer atomic checkpoints (`work/codes/`).
  3. Streams 128 BF16/FP8 PLE N-gram shards into host sidecars:
       - `qwen4.ple8` (FP8-E4M3, 19.07 GiB)
       - `qwen4.ple4` (Q4_0 per-128-dim row, 9.83 GiB — for 16-32 GB RAM PCs)
  4. Assembles `q4_format.hpp`-compatible `.yq4` profiles:
       - `p2_lnord4`: 16.44 GiB (24 GB GPU 1M ctx)
       - `p3_lnord3`: 12.63 GiB (16 GB GPU Sweet-Spot)
       - `p4_lnord2`:  8.71 GiB (12 GB GPU Ultra-Compact)

Usage:
  # Full conversion from local BF16 checkpoint (produces P2, P3, P4 + .ple8 + .ple4):
  python -X utf8 qwen4_lnord_convert.py \\
      --checkpoint /content/qwen4_bf16 --work /content/work --out-dir /content/out \\
      --profiles p2_lnord4,p3_lnord3,p4_lnord2 --ple-mode both --cal-windows 32 --cal-len 1024

  # Low-disk HTTP streaming conversion directly from Hugging Face Hub:
  python -X utf8 qwen4_lnord_convert.py \\
      --stream-repo Qwen/Qwen4-35B-A3B --work ./work --out-dir ./out \\
      --profiles p3_lnord3 --ple-mode q4 --cal-windows 24 --cal-len 1024
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import threading
import time
import types
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if __package__:
    from . import lnord_codec as _lcodec
    from . import trellis_search as TS
else:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import lnord_codec as _lcodec
    import trellis_search as TS

DT_F16, DT_I64, DT_U8, E4M3_MAX = _lcodec.DT_F16, _lcodec.DT_I64, _lcodec.DT_U8, _lcodec.E4M3_MAX
PROFILES, SEQ_WEIGHTS, SIGN_SEED, STEPS, TAPS = _lcodec.PROFILES, _lcodec.SEQ_WEIGHTS, _lcodec.SIGN_SEED, _lcodec.STEPS, _lcodec.TAPS
PleSidecarReader, ProfileSpec, Yqk4Reader, Yqk4Writer = _lcodec.PleSidecarReader, _lcodec.ProfileSpec, _lcodec.Yqk4Reader, _lcodec.Yqk4Writer
compute_profile_bytes, decode_block, encode_matrix_lnord = _lcodec.compute_profile_bytes, _lcodec.decode_block, _lcodec.encode_matrix_lnord
encode_rows, fwht512_rows, input_side = _lcodec.encode_rows, _lcodec.fwht512_rows, _lcodec.input_side
load_value_tables, lut_to_torch_f32, pack_lno_from_sym = _lcodec.load_value_tables, _lcodec.lut_to_torch_f32, _lcodec.pack_lno_from_sym
pack_ple_header, pack_row_words, quad_error = _lcodec.pack_ple_header, _lcodec.pack_row_words, _lcodec.quad_error
quantize_ple4_chunk, rotate_stat, rotate_weight = _lcodec.quantize_ple4_chunk, _lcodec.rotate_stat, _lcodec.rotate_weight
row_scale16, sign_vectors = _lcodec.row_scale16, _lcodec.sign_vectors

PREFIX = "model.language_model."


# ============================================================================
# 1. Exact Qwen4-35B-A3B Math Primitives (Chunk-64 GDN, QSA, HC, PLE)
# ============================================================================
def rms_norm_1plus(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, group_size: int | None = None) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    return (out * (1.0 + weight.float())).to(orig_dtype)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, act: str = "sigmoid") -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = weight * xf.to(orig_dtype)
    g = torch.sigmoid(gate.float()) if act == "sigmoid" else F.silu(gate.float())
    return (out * g).to(orig_dtype)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def compute_rope_cos_sin(pos_ids: torch.Tensor, rotary_dim: int = 64, rope_theta: float = 1e7, device="cuda") -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    freqs = pos_ids.to(device=device, dtype=torch.float32).unsqueeze(-1) * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    c = cos.unsqueeze(unsqueeze_dim).to(x.dtype)
    s = sin.unsqueeze(unsqueeze_dim).to(x.dtype)
    rd = c.shape[-1]
    xr, xn = x[..., :rd], x[..., rd:]
    xr = (xr * c) + (rotate_half(xr) * s)
    return torch.cat([xr, xn], dim=-1)


def gdn_chunk_forward(
    q: torch.Tensor,      # [B, T, Hv, D] fp32 (already l2normed & scaled by D^-0.5)
    k: torch.Tensor,      # [B, T, Hv, D] fp32 (already l2normed)
    v: torch.Tensor,      # [B, T, Hv, D] fp32
    beta: torch.Tensor,   # [B, T, Hv] fp32
    g: torch.Tensor,      # [B, T, Hv] fp32 (<= 0 log decay)
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact Chunk-64 WY Gated DeltaNet forward (100% mathematically equivalent to recurrent delta rule).

    Runs 30-50x faster than Python token-by-token loop while matching recurrent FP32 to < 1e-4!
    """
    B, T, Hv, D = q.shape
    pad = (chunk_size - (T % chunk_size)) % chunk_size
    if pad > 0:
        q = F.pad(q, (0, 0, 0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, 0, 0, pad))
        beta = F.pad(beta, (0, 0, 0, pad))
        g = F.pad(g, (0, 0, 0, pad))
    T_pad = q.shape[1]
    NC = T_pad // chunk_size
    C = chunk_size
    dev = q.device

    # Rearrange to [B, Hv, NC, C, D]
    qc = q.transpose(1, 2).reshape(B, Hv, NC, C, D)
    kc = k.transpose(1, 2).reshape(B, Hv, NC, C, D)
    vc = v.transpose(1, 2).reshape(B, Hv, NC, C, D)
    bc = beta.transpose(1, 2).reshape(B, Hv, NC, C)
    gc = g.transpose(1, 2).reshape(B, Hv, NC, C)

    g_cum = gc.cumsum(dim=-1)  # [B, Hv, NC, C]
    # Causal lower-triangular decay matrix D[i, j] = exp(g_cum[i] - g_cum[j]) for i >= j
    tril_mask = torch.tril(torch.ones((C, C), dtype=torch.bool, device=dev))
    strict_tril = torch.tril(torch.ones((C, C), dtype=torch.bool, device=dev), diagonal=-1)
    diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, Hv, NC, C, C]
    decay_mat = torch.where(tril_mask, diff.clamp(max=0.0).exp(), torch.zeros_like(diff))
    decay_strict = torch.where(strict_tril, decay_mat, torch.zeros_like(decay_mat))

    # WY system: (I + A) [w | u] = [beta * exp(g_cum) * k | beta * v]
    kk = torch.matmul(kc, kc.transpose(-1, -2))  # [B, Hv, NC, C, C]
    A = decay_strict * kk * bc.unsqueeze(-1)
    eye = torch.eye(C, dtype=torch.float32, device=dev)
    L_sys = eye + A  # unit lower triangular

    rhs_k = kc * (bc * g_cum.exp()).unsqueeze(-1)  # [B, Hv, NC, C, D]
    rhs_v = vc * bc.unsqueeze(-1)                  # [B, Hv, NC, C, D]
    rhs = torch.cat([rhs_k, rhs_v], dim=-1)        # [B, Hv, NC, C, 2D]
    sol = torch.linalg.solve_triangular(L_sys, rhs, upper=False, unitriangular=True)
    w_all, u_all = sol[..., :D], sol[..., D:]      # each [B, Hv, NC, C, D]

    # Intra-chunk QK causal attention matrix
    qk_attn = torch.matmul(qc, kc.transpose(-1, -2)) * decay_mat  # [B, Hv, NC, C, C]
    exp_g = g_cum.exp()  # [B, Hv, NC, C]
    g_end = g_cum[..., -1]  # [B, Hv, NC]
    k_decay = (g_end.unsqueeze(-1) - g_cum).clamp(max=0.0).exp()  # [B, Hv, NC, C]

    # Sequential scan over chunks (only NC = 16 for T=1024, NC = 32 for T=2048!)
    S = torch.zeros((B, Hv, D, D), dtype=torch.float32, device=dev)
    outs = []
    for ci in range(NC):
        wi = w_all[:, :, ci]      # [B, Hv, C, D]
        ui = u_all[:, :, ci]      # [B, Hv, C, D]
        v_new = ui - torch.matmul(wi, S)  # [B, Hv, C, D]
        o_inter = torch.matmul(qc[:, :, ci], S) * exp_g[:, :, ci].unsqueeze(-1)
        o_intra = torch.matmul(qk_attn[:, :, ci], v_new)
        outs.append(o_inter + o_intra)
        # Update state S -> end of chunk
        k_scaled = kc[:, :, ci] * k_decay[:, :, ci].unsqueeze(-1)
        S = S * g_end[:, :, ci].exp().unsqueeze(-1).unsqueeze(-1) + torch.matmul(k_scaled.transpose(-1, -2), v_new)

    out = torch.cat(outs, dim=2)  # [B, Hv, T_pad, D]
    return out[:, :, :T, :].transpose(1, 2).contiguous()  # [B, T, Hv, D]


# ============================================================================
# 2. Source Checkpoint Readers (Local 33-Shard BF16 OR HTTP Range Streaming)
# ============================================================================
def _http_range(url: str, start: int, end: int, token: str | None = None, n_threads: int = 16, chunk_max: int = 16 << 20) -> bytes:
    total = end - start + 1
    chunk = min(chunk_max, max(1 << 20, (total + n_threads - 1) // n_threads))
    spans = []
    pos = start
    while pos <= end:
        s1 = min(end, pos + chunk - 1)
        spans.append((pos, s1))
        pos = s1 + 1

    workers = min(n_threads, len(spans))
    try:
        import requests
        from requests.adapters import HTTPAdapter
    except ImportError:
        requests = None

    if requests is not None and total >= (1 << 20):
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=workers, pool_maxsize=workers)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        hf_hdrs = {"User-Agent": "yasakani-qwen4-lnord/1.0"}
        if token:
            hf_hdrs["Authorization"] = f"Bearer {token}"

        def resolve_direct() -> tuple[str, dict[str, str]]:
            try:
                r = sess.head(url, headers=hf_hdrs, allow_redirects=True, timeout=30)
                if r.status_code < 400 and r.url:
                    cdn_hdrs = {"User-Agent": "yasakani-qwen4-lnord/1.0"}
                    if token and urllib.parse.urlparse(r.url).netloc == urllib.parse.urlparse(url).netloc:
                        cdn_hdrs["Authorization"] = f"Bearer {token}"
                    return r.url, cdn_hdrs
            except Exception:
                pass
            return url, dict(hf_hdrs)

        state_lock = threading.Lock()
        target = list(resolve_direct())  # [direct_url, base_hdrs]

        def fetch_req(sp):
            b0, b1 = sp
            want = b1 - b0 + 1
            for attempt in range(10):
                try:
                    with state_lock:
                        cur_url, cur_hdrs = target[0], target[1]
                    hdrs = dict(cur_hdrs)
                    hdrs["Range"] = f"bytes={b0}-{b1}"
                    r = sess.get(cur_url, headers=hdrs, timeout=120)
                    if r.status_code in (401, 403, 404, 410) and cur_url != url:
                        # Signed CDN URL may have expired; re-resolve from HF Hub
                        new_u, new_h = resolve_direct()
                        with state_lock:
                            target[0], target[1] = new_u, new_h
                        raise IOError(f"CDN URL refresh (HTTP {r.status_code})")
                    r.raise_for_status()
                    data = r.content
                    if len(data) != want:
                        raise IOError(f"Short read {len(data)} != {want}")
                    return data
                except Exception:
                    if attempt == 9:
                        raise
                    time.sleep(min(20.0, 1.5 * (attempt + 1)))

        out = bytearray(total)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for (b0, b1), part in zip(spans, ex.map(fetch_req, spans)):
                    out[b0 - start : b1 - start + 1] = part
        finally:
            sess.close()
        return bytes(out)

    def fetch(sp):
        b0, b1 = sp
        hdrs = {"Range": f"bytes={b0}-{b1}", "User-Agent": "yasakani-qwen4-lnord/1.0"}
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        for attempt in range(10):
            try:
                req = urllib.request.Request(url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                if len(data) != (b1 - b0 + 1):
                    raise IOError(f"Short read {len(data)} != {b1 - b0 + 1}")
                return data
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(min(20.0, 1.5 * (attempt + 1)))

    out = bytearray(total)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for (b0, b1), part in zip(spans, ex.map(fetch, spans)):
            out[b0 - start : b1 - start + 1] = part
    return bytes(out)


class LocalSafetensorsCheckpoint:
    """Zero-copy safetensors reader for local 33-shard BF16 (or synthetic) checkpoints."""

    DT_MAP = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8}

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._headers: dict[str, tuple[int, dict]] = {}
        self.full_config = json.loads((self.folder / "config.json").read_text(encoding="utf-8"))
        self.config = self.full_config.get("text_config", self.full_config)
        idx_path = self.folder / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            # Single-file safetensors support (great for synthetic tests!)
            st_files = sorted(self.folder.glob("*.safetensors"))
            if not st_files:
                raise FileNotFoundError(f"No safetensors files in {self.folder}")
            self.weight_map = {}
            for p in st_files:
                _, hdr = self._header(p.name)
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = p.name

    def _header(self, fn: str) -> tuple[int, dict]:
        if fn not in self._headers:
            with open(self.folder / fn, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                self._headers[fn] = (8 + n, json.loads(f.read(n)))
        return self._headers[fn]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str) -> torch.Tensor:
        fn = self.weight_map[name]
        base, hdr = self._header(fn)
        e = hdr[name]
        b0, b1 = e["data_offsets"]
        with open(self.folder / fn, "rb") as f:
            f.seek(base + b0)
            buf = bytearray(f.read(b1 - b0))
        return torch.frombuffer(buf, dtype=self.DT_MAP[e["dtype"]]).reshape(e["shape"]).clone()

    def get_slice_rows(self, name: str, row_indices: np.ndarray) -> torch.Tensor:
        """Read specific rows from a 2D tensor without loading the whole shard."""
        fn = self.weight_map[name]
        base, hdr = self._header(fn)
        e = hdr[name]
        dt = self.DT_MAP[e["dtype"]]
        elem_sz = torch.empty((), dtype=dt).element_size()
        cols = int(e["shape"][1])
        row_bytes = cols * elem_sz
        b0 = base + e["data_offsets"][0]
        out = torch.empty((len(row_indices), cols), dtype=dt)
        with open(self.folder / fn, "rb") as f:
            for i, r in enumerate(row_indices):
                f.seek(b0 + int(r) * row_bytes)
                buf = bytearray(f.read(row_bytes))
                out[i] = torch.frombuffer(buf, dtype=dt)
        return out

    def source_name(self) -> str:
        return self.folder.name


class StreamingHFCheckpoint:
    """Layer-by-layer HTTP Range streamer for `Qwen/Qwen4-35B-A3B` with optional local non-MoE offload & 1-layer prefetch."""

    DT_MAP = LocalSafetensorsCheckpoint.DT_MAP

    def __init__(
        self,
        repo_id: str,
        cache_dir: Path,
        token: str | None = None,
        local_non_moe_dir: Path | None = None,
        n_threads: int = 16,
    ):
        self.repo_id = repo_id
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.n_threads = int(n_threads)
        self.local_non_moe = LocalSafetensorsCheckpoint(Path(local_non_moe_dir)) if local_non_moe_dir else None
        self._hdr_lock = threading.Lock()
        self._prefetch_ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._prefetch_futs: dict[int, concurrent.futures.Future] = {}

        def fetch_json(fname: str) -> dict:
            p = self.cache_dir / fname
            if not p.is_file():
                url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fname}"
                hdrs = {"User-Agent": "yasakani-qwen4-lnord/1.0"}
                if self.token:
                    hdrs["Authorization"] = f"Bearer {self.token}"
                req = urllib.request.Request(url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=60) as r:
                    p.write_bytes(r.read())
            return json.loads(p.read_text(encoding="utf-8"))

        self.full_config = fetch_json("config.json")
        self.config = self.full_config.get("text_config", self.full_config)
        self.weight_map: dict[str, str] = fetch_json("model.safetensors.index.json")["weight_map"]
        self._headers: dict[str, tuple[int, dict]] = {}

    def _header(self, fn: str) -> tuple[int, dict]:
        with self._hdr_lock:
            if fn in self._headers:
                return self._headers[fn]
        hp = self.cache_dir / (fn + ".header.json")
        if hp.is_file():
            d = json.loads(hp.read_text(encoding="utf-8"))
            res = (d["base"], d["hdr"])
        else:
            url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
            b8 = _http_range(url, 0, 7, self.token, n_threads=1)
            hlen = int.from_bytes(b8, "little")
            hb = _http_range(url, 8, 8 + hlen - 1, self.token, n_threads=2)
            hdr = json.loads(hb.decode("utf-8"))
            res = (8 + hlen, hdr)
            tmp = hp.with_suffix(".tmp")
            tmp.write_text(json.dumps({"base": 8 + hlen, "hdr": hdr}), encoding="utf-8")
            tmp.replace(hp)
        with self._hdr_lock:
            self._headers[fn] = res
        return res

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def _get_http(self, name: str) -> torch.Tensor:
        fn = self.weight_map[name]
        base, hdr = self._header(fn)
        e = hdr[name]
        b0, b1 = e["data_offsets"]
        url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
        raw = _http_range(url, base + b0, base + b1 - 1, self.token, n_threads=self.n_threads)
        return torch.frombuffer(bytearray(raw), dtype=self.DT_MAP[e["dtype"]]).reshape(e["shape"]).clone()

    def get(self, name: str) -> torch.Tensor:
        # Serve all 894 identical BF16 non-MoE tensors from local NVMe SSD when provided!
        if self.local_non_moe is not None and "mlp.experts." not in name and "ngram_embedding.shard_" not in name:
            if self.local_non_moe.has(name):
                return self.local_non_moe.get(name)
        return self._get_http(name)

    def prefetch_layer_moe(self, L: int) -> None:
        if L in self._prefetch_futs:
            return
        lp = f"{PREFIX}layers.{L}.mlp.experts."

        def _job():
            t0 = time.time()
            w13 = self._get_http(lp + "gate_up_proj")
            w2 = self._get_http(lp + "down_proj")
            return w13, w2, time.time() - t0

        self._prefetch_futs[L] = self._prefetch_ex.submit(_job)

    def pop_layer_moe(self, L: int) -> tuple[torch.Tensor, torch.Tensor]:
        fut = self._prefetch_futs.pop(L, None)
        if fut is not None:
            w13, w2, _ = fut.result()
            return w13, w2
        lp = f"{PREFIX}layers.{L}.mlp.experts."
        return self._get_http(lp + "gate_up_proj"), self._get_http(lp + "down_proj")

    def get_slice_rows(self, name: str, row_indices: np.ndarray) -> torch.Tensor:
        t = self.get(name)
        return t[torch.from_numpy(np.asarray(row_indices, dtype=np.int64))].clone()

    def source_name(self) -> str:
        return self.repo_id

    def close(self) -> None:
        self._prefetch_ex.shutdown(wait=False, cancel_futures=True)


# ============================================================================
# 3. Diverse 4-Domain Calibration Dataset (EN / JA / Code / Math)
# ============================================================================
BUILTIN_CORPUS: dict[str, list[str]] = {
    "en": [
        "The architecture of modern sparse Mixture-of-Experts language models separates total parameter capacity from per-token computational cost. By routing each token to a small subset of specialized feed-forward subnetworks, a 35-billion parameter model achieves the latency envelope of a 3-billion dense model while retaining encyclopedic world knowledge across science, history, literature, and engineering. ",
        "In numerical linear algebra, the Walsh-Hadamard transform spreads outlier activation energy uniformly across coordinates without requiring multiplications. When paired with diagonal pseudo-random Rademacher sign flips, the resulting randomized Hadamard rotation preconditions weight matrices so that low-bit vector quantization and trellis-coded quantization approach the rate-distortion bound of an isotropic Gaussian source. ",
        "Distributed systems engineers carefully balance consistency, availability, and partition tolerance. Consensus protocols such as Raft and Paxos replicate deterministic state machines across failure domains by maintaining monotonic term numbers, quorum intersections, and append-only commit logs that survive crash-recovery cycles. ",
        "Thermodynamics links microscopic statistical mechanics to macroscopic observables such as entropy, free energy, and heat capacity. Near a second-order phase transition, correlation lengths diverge according to universal critical exponents determined solely by spatial dimensionality and order-parameter symmetry. ",
    ],
    "ja": [
        "大規模言語モデルの省メモリ量子化では、単に重みの二乗誤差を最小化するだけでなく、キャリブレーション文脈に対する入力活性共分散行列 H = X^T X を用いた二次誤差最小化が不可欠である。特に256エキスパート級のスパースMoEモデルでは、ルーティング確率の二乗で重み付けしたエキスパート別共分散を収集し、活性頻度の低いエキスパートには層全体の共分散へのベイズ縮小と適応的対角ダンピングを適用することで、2ビットから3ビット領域でも安定した精度を維持できる。",
        "コンピュータアーキテクチャにおいて、デコード推論の速度は演算器のスループットではなくGPUメモリの帯域幅によって律速される。H512アダマール回転と12ビット状態トレリス符号を組み合わせたLNORD形式は、16バイトのuint4セルをワープ内で協調ロードし、8KiBの共有メモリLUTから直接INT8テンソルコア命令へ供給することで、高い圧縮率と実効メモリ帯域の極大化を両立する。",
        "日本語の自然言語処理では、漢字・ひらがな・カタカナ・英数字が混在するため、サブワード分割の境界や敬語表現、長距離の係り受け関係を正確に捉える必要がある。長文脈アテンション機構と線形再帰層を組み合わせたハイブリッド構造は、計算量を抑えつつ文脈全体の一貫性を保つ上で有効である。",
        "量子力学のシュレーディンガー方程式は、波動関数の時間発展をハミルトニアン演算子によって記述する。調和振動子や水素原子の厳密解は、エネルギー準位の離散化と不確定性原理という微視的世界の本質的性質を明らかにする。",
    ],
    "code": [
        "```python\nimport math\nfrom typing import List, Tuple\n\ndef dijkstra(graph: List[List[Tuple[int, float]]], src: int) -> List[float]:\n    import heapq\n    dist = [math.inf] * len(graph)\n    dist[src] = 0.0\n    pq = [(0.0, src)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist[u]:\n            continue\n        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist[v]:\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```\n",
        "```cpp\n#include <cuda_runtime.h>\n#include <cstdint>\n\n__device__ __forceinline__ float warp_reduce_sum(float val) {\n    #pragma unroll\n    for (int offset = 16; offset > 0; offset >>= 1) {\n        val += __shfl_xor_sync(0xffffffffu, val, offset);\n    }\n    return val;\n}\n\n__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,\n                                float* __restrict__ y, int dim, float eps) {\n    int row = blockIdx.x;\n    float ss = 0.0f;\n    for (int i = threadIdx.x; i < dim; i += blockDim.x) {\n        float v = x[row * dim + i];\n        ss += v * v;\n    }\n    ss = warp_reduce_sum(ss);\n    float inv = rsqrtf(ss / float(dim) + eps);\n    for (int i = threadIdx.x; i < dim; i += blockDim.x) {\n        y[row * dim + i] = x[row * dim + i] * inv * (1.0f + w[i]);\n    }\n}\n```\n",
        "```rust\npub struct RingBuffer<T, const N: usize> {\n    data: [Option<T>; N],\n    head: usize,\n    len: usize,\n}\n\nimpl<T: Copy, const N: usize> RingBuffer<T, N> {\n    pub fn push(&mut self, value: T) {\n        let idx = (self.head + self.len) % N;\n        self.data[idx] = Some(value);\n        if self.len == N { self.head = (self.head + 1) % N; } else { self.len += 1; }\n    }\n}\n```\n",
    ],
    "math": [
        "<think>Let us prove that for any symmetric positive definite matrix H in R^{n x n} and quantization error D = W - Q, the expected squared output distortion E[||D x||_2^2] equals tr(D H D^T). Let x have covariance E[x x^T] = H. Then E[x^T D^T D x] = E[tr(D^T D x x^T)] = tr(D^T D H) = tr(D H D^T). Factoring H^{-1} = C^T C with C upper triangular yields the optimal greedy LDLQ error-feedback update for sequential quantization.</think> Therefore, minimizing tr(D H D^T) directly minimizes layer output distortion.\n",
        "<think>Problem: Find the sum S = sum_{k=1}^{n} k * 2^k. Consider f(x) = sum_{k=1}^{n} x^k = x(x^n - 1)/(x - 1). Differentiating with respect to x gives f'(x) = sum_{k=1}^{n} k x^{k-1} = ((n+1)x^n - 1)/(x - 1) - (x^{n+1} - x)/(x - 1)^2. Evaluating x * f'(x) at x = 2 gives S = (n - 1) * 2^{n+1} + 2. Check n=1: 0*4+2=2. Check n=2: 1*8+2=10 = 2 + 8. Check n=3: 2*16+2=34 = 2 + 8 + 24.</think> The closed form is (n - 1) * 2^(n + 1) + 2.\n",
        "<think>To compute the integral I = integral_0^infinity exp(-x^2) dx, square it in polar coordinates: I^2 = integral_0^{pi/2} dtheta integral_0^infinity r exp(-r^2) dr = (pi/2) * (1/2) = pi/4. Since the integrand is strictly positive, I = sqrt(pi) / 2.</think> Hence the Gaussian integral evaluates to sqrt(pi)/2.\n",
    ],
}


def load_tokenizer_any(model_dir: Path | None, repo_id: str | None = None):
    """Load official Qwen4Tokenizer if present in `model_dir`, else HF AutoTokenizer."""
    if model_dir is not None and (model_dir / "tokenization_qwen4.py").is_file() and (model_dir / "encoding_qwen4.py").is_file():
        pkg_name = "_qwen4_lnord_tok"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(model_dir)]
            sys.modules[pkg_name] = pkg
            for sub in ("encoding_qwen4", "tokenization_qwen4"):
                spec = importlib.util.spec_from_file_location(f"{pkg_name}.{sub}", model_dir / f"{sub}.py")
                mod = importlib.util.module_from_spec(spec)
                sys.modules[f"{pkg_name}.{sub}"] = mod
                spec.loader.exec_module(mod)
        return sys.modules[f"{pkg_name}.tokenization_qwen4"].Qwen4Tokenizer.from_pretrained(str(model_dir))
    from transformers import AutoTokenizer
    src = str(model_dir) if model_dir is not None else repo_id
    return AutoTokenizer.from_pretrained(src, trust_remote_code=True)


def build_calibration_windows(
    n_windows: int,
    seq_len: int,
    tokenizer=None,
    vocab_size: int = 248320,
    seed: int = 20261204,
    use_hf_datasets: bool = True,
    split: str = "cal",
    say=print,
) -> np.ndarray:
    """Build deterministic `[n_windows, seq_len]` int32 diverse calibration/eval token windows (EN/JA/Code/Math)."""
    rng = np.random.default_rng(seed if split == "cal" else seed + 7777)
    if tokenizer is None:
        # Synthetic / tokenizer-less fallback (e.g., offline unit test)
        say(f"[cal/{split}] tokenizer=None -> generating synthetic Zipf-like token windows [{n_windows}, {seq_len}]")
        ranks = rng.zipf(1.25, size=(n_windows, seq_len))
        return ((ranks - 1) % max(16, vocab_size)).astype(np.int32)

    buckets: dict[str, list[str]] = {k: list(v) for k, v in BUILTIN_CORPUS.items()}
    if use_hf_datasets:
        def _fetch_ds_server(dataset: str, config: str, ds_split: str, offset: int, count: int) -> list[dict]:
            rows: list[dict] = []
            pos = offset
            tok_hf = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            while len(rows) < count:
                step = min(100, count - len(rows))
                qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": ds_split, "offset": pos, "length": step})
                url = f"https://datasets-server.huggingface.co/rows?{qs}"
                hdrs = {"User-Agent": "yasakani-qwen4-lnord/1.0"}
                if tok_hf:
                    hdrs["Authorization"] = f"Bearer {tok_hf}"
                req = urllib.request.Request(url, headers=hdrs)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                batch = [r["row"] for r in payload.get("rows", [])]
                if not batch:
                    break
                rows.extend(batch)
                pos += len(batch)
            return rows

        loaded_domains: list[str] = []
        # 1. English WikiText-2 (train for cal, test for eval -> strict zero overlap!)
        try:
            ds_split = "train" if split == "cal" else "test"
            rows = _fetch_ds_server("Salesforce/wikitext", "wikitext-2-raw-v1", ds_split, 0, 500)
            en_texts = [r["text"].strip() for r in rows if len(r.get("text", "").strip()) > 120]
            if len(en_texts) >= 20:
                buckets["en"] = en_texts
                loaded_domains.append(f"en={len(en_texts)}")
        except Exception:
            pass
        # 2. Japanese Wikipedia (disjoint offsets for cal vs eval)
        try:
            ja_off = 0 if split == "cal" else 400
            rows = _fetch_ds_server("wikimedia/wikipedia", "20231101.ja", "train", ja_off, 120)
            ja_texts = [r["text"][:4000] for r in rows if len(r.get("text", "")) > 200]
            if len(ja_texts) >= 20:
                buckets["ja"] = ja_texts
                loaded_domains.append(f"ja={len(ja_texts)}")
        except Exception:
            pass
        # 3. Multi-language Code (Magicoder OSS Instruct, disjoint offsets for cal vs eval)
        try:
            cd_off = 0 if split == "cal" else 400
            rows = _fetch_ds_server("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", cd_off, 160)
            cd_texts = [
                f"# Language: {r.get('lang', 'code')}\n{r.get('problem', '')}\n\n{r.get('solution', '')}\n"
                for r in rows
                if len(r.get("solution", "")) > 200
            ]
            if len(cd_texts) >= 20:
                buckets["code"] = cd_texts
                loaded_domains.append(f"code={len(cd_texts)}")
        except Exception:
            pass
        # 4. Math reasoning (GSM8K train for cal, test for eval -> strict zero overlap!)
        try:
            m_split = "train" if split == "cal" else "test"
            rows = _fetch_ds_server("openai/gsm8k", "main", m_split, 0, 250)
            m_texts = [f"Question: {r['question']}\n<think>{r['answer']}</think>\n" for r in rows if r.get("question")]
            if len(m_texts) >= 20:
                buckets["math"] = m_texts
                loaded_domains.append(f"math={len(m_texts)}")
        except Exception:
            pass

        if len(loaded_domains) == 4:
            say(f"[cal/{split}] loaded HF multi-domain corpora via datasets-server ({', '.join(loaded_domains)})")
        else:
            say(f"[cal/{split}] partial HF datasets-server ({loaded_domains}); built-in fallback for remaining domains")

    domain_order = ["en", "ja", "code", "math"]
    windows = np.empty((n_windows, seq_len), dtype=np.int32)
    token_streams: dict[str, list[int]] = {}
    for dom in domain_order:
        texts = buckets[dom]
        order = rng.permutation(len(texts))
        ids_all: list[int] = []
        need = ((n_windows // 4) + 2) * seq_len
        while len(ids_all) < need:
            for idx in order:
                enc = tokenizer.encode(texts[int(idx)], add_special_tokens=False)
                ids_all.extend(enc)
                if len(ids_all) >= need:
                    break
        token_streams[dom] = ids_all

    cursors = {d: 0 for d in domain_order}
    for w in range(n_windows):
        dom = domain_order[w % 4]
        c0 = cursors[dom]
        windows[w] = np.asarray(token_streams[dom][c0 : c0 + seq_len], dtype=np.int32)
        cursors[dom] = c0 + seq_len
    return windows


# ============================================================================
# 4. PLE Conversion & Lookup Helpers (Supports BF16 & FP8 Checkpoints)
# ============================================================================
def ple_hash_batch(
    token_ids_2d: np.ndarray,  # [W, T]
    multipliers: list[int],
    vocab_sizes: list[int],
    offsets: list[int],
    eos: int,
) -> np.ndarray:
    """Exact Qwen4 PLE 16-head N-gram hash for `[W, T]` windows -> `[W, T, 16]` int64 row IDs."""
    W, T = token_ids_2d.shape
    M0, M1, M2 = multipliers
    out = np.empty((W, T, 16), dtype=np.int64)
    for w in range(W):
        hist = [eos, eos] + token_ids_2d[w].tolist()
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
                out[w, t, h] = (m2 % vocab_sizes[h]) + offsets[h]
            for h in range(8, 16):
                out[w, t, h] = (m3 % vocab_sizes[h]) + offsets[h]
    return out


def gather_ple_embeddings_for_windows(ckpt, ple_layer: int, cal_ids: np.ndarray, eos: int, local_ple8: Path | None = None, say=print) -> torch.Tensor:
    """Gather `[W, T, ple_dim]` BF16 PLE embeddings for calibration windows without holding 38 GiB in RAM!"""
    if local_ple8 is not None and Path(local_ple8).is_file():
        t0 = time.time()
        pr = PleSidecarReader(local_ple8)
        W, T = cal_ids.shape
        out = torch.empty((W, T, 16 * pr.dim), dtype=torch.bfloat16)
        for w in range(W):
            rids, _ = pr.hash_ids(cal_ids[w].tolist())
            out[w] = pr.lookup(rids, device="cpu")[0].to(torch.bfloat16)
        pr.close()
        say(f"  [PLE] gathered {W * T * 16:,} lookups from local {Path(local_ple8).name} in {time.time() - t0:.2f}s (0 HTTP!)")
        return out

    p = f"{PREFIX}layers.{ple_layer}.ple.ple_embedding."
    mult = ckpt.get(p + "layer_multipliers").to(torch.int64).tolist()
    vsizes = ckpt.get(p + "ngram_heads_vocab_sizes").to(torch.int64).tolist()
    offs = ckpt.get(p + "ngram_heads_offsets").to(torch.int64).tolist()
    has_fp8_scale = ckpt.has(p + "ngram_embedding.weight_scale")
    wscale = float(ckpt.get(p + "ngram_embedding.weight_scale").float().item()) if has_fp8_scale else 1.0

    s0_name = f"{p}ngram_embedding.shard_0.weight"
    s0 = ckpt.get(s0_name)
    rows_per_shard, head_dim = s0.shape
    del s0

    row_ids = ple_hash_batch(cal_ids, mult, vsizes, offs, eos)  # [W, T, 16]
    W, T, n_heads = row_ids.shape
    flat = row_ids.reshape(-1)
    shard_ids = flat // rows_per_shard
    local_rows = flat % rows_per_shard
    gathered = torch.empty((flat.size, head_dim), dtype=torch.bfloat16)

    uniq_shards = np.unique(shard_ids)
    say(f"  [PLE] gathering {flat.size:,} lookups across {len(uniq_shards)} shards (scale={wscale:.6g})...")
    for sid in uniq_shards:
        mask = shard_ids == sid
        lrows = local_rows[mask]
        sh_name = f"{p}ngram_embedding.shard_{int(sid)}.weight"
        # Use slice reader for local BF16 shards to keep RAM minimal
        sub = ckpt.get_slice_rows(sh_name, lrows)
        if has_fp8_scale:
            gathered[mask] = (sub.float() * wscale).to(torch.bfloat16)
        else:
            gathered[mask] = sub.to(torch.bfloat16)
    return gathered.reshape(W, T, n_heads * head_dim)


def export_ple_sidecars(ckpt, ple_layer: int, out_dir: Path, mode: str, eos: int, local_ple8: Path | None = None, say=print) -> dict[str, Any]:
    """Stream PLE N-gram shards (or local `.ple8`) into `.ple8` (19.07 GiB) and/or `.ple4` (Q4_0 9.83 GiB)."""
    if mode == "skip":
        return {}
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ple8 = out_dir / "qwen4.ple8"
    out_ple4 = out_dir / "qwen4.ple4"

    # Fast local `.ple8` -> `.ple4` streaming path (0 HTTP, ~35s sequential NVMe!)
    if mode == "q4" and local_ple8 is not None and Path(local_ple8).is_file():
        pr = PleSidecarReader(local_ple8)
        expected_sz = 512 + pr.total_rows * 66
        if out_ple4.is_file() and out_ple4.stat().st_size == expected_sz:
            say(f"  [PLE] existing {out_ple4.name} verified ({expected_sz / (1024**3):.4f} GiB); skipping rebuild")
            pr.close()
            return {"ple4": {"file": out_ple4.name, "bytes": expected_sz, "reused": True}}
        say(f"  [PLE] streaming local {Path(local_ple8).name} ({pr.total_rows:,} rows) -> {out_ple4.name} (0 HTTP)...")
        tmp4 = out_ple4.with_suffix(".ple4.tmp")
        with tmp4.open("wb") as f4:
            f4.write(pack_ple_header(b"PLE4", pr.total_rows, pr.dim, pr.eos, 1.0, pr.multipliers, pr.vocab_sizes, pr.offsets))
            step = 131072
            for r0 in range(0, pr.total_rows, step):
                r1 = min(pr.total_rows, r0 + step)
                chunk_u8 = torch.from_numpy(np.array(pr.body[r0:r1], copy=True))
                chunk_f32 = chunk_u8.view(torch.float8_e4m3fn).float() * pr.weight_scale
                f4.write(quantize_ple4_chunk(chunk_f32))
                if (r1 == pr.total_rows) or ((r0 // step) % 256 == 255):
                    say(f"  [PLE] Q4_0 quantized {r1:,}/{pr.total_rows:,} rows ({time.time() - t0:.1f}s)")
        pr.close()
        tmp4.replace(out_ple4)
        say(f"  [PLE] wrote {out_ple4} ({out_ple4.stat().st_size / (1024**3):.4f} GiB) in {time.time() - t0:.1f}s")
        return {"ple4": {"file": out_ple4.name, "bytes": out_ple4.stat().st_size, "source": str(local_ple8)}}

    p = f"{PREFIX}layers.{ple_layer}.ple.ple_embedding."
    mult = ckpt.get(p + "layer_multipliers").to(torch.int64).tolist()
    vsizes = ckpt.get(p + "ngram_heads_vocab_sizes").to(torch.int64).tolist()
    offs = ckpt.get(p + "ngram_heads_offsets").to(torch.int64).tolist()
    n_shards = int(ckpt.config.get("split_ngram_parts", 128))
    has_fp8_scale = ckpt.has(p + "ngram_embedding.weight_scale")

    s0 = ckpt.get(f"{p}ngram_embedding.shard_0.weight")
    rows_per_shard, dim = s0.shape
    total_rows = n_shards * rows_per_shard
    del s0

    do_ple8 = mode in ("fp8", "both")
    do_ple4 = mode in ("q4", "both")
    out_ple8 = out_dir / "qwen4.ple8"
    out_ple4 = out_dir / "qwen4.ple4"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Determine FP8 global weight_scale
    if has_fp8_scale:
        wscale = float(ckpt.get(p + "ngram_embedding.weight_scale").float().item())
    elif do_ple8:
        say(f"  [PLE] Pass 1/2: scanning global amax across {n_shards} BF16 shards...")
        gmax = 0.0
        for i in range(n_shards):
            sh = ckpt.get(f"{p}ngram_embedding.shard_{i}.weight")
            m = float(sh.abs().amax().item())
            if m > gmax:
                gmax = m
            del sh
        wscale = max(gmax / E4M3_MAX, 1e-8)
        say(f"  [PLE] global amax={gmax:.6f} -> FP8 weight_scale={wscale:.8g}")
    else:
        wscale = 1.0

    f8 = out_ple8.with_suffix(".ple8.tmp").open("wb") if do_ple8 else None
    f4 = out_ple4.with_suffix(".ple4.tmp").open("wb") if do_ple4 else None
    try:
        if f8:
            f8.write(pack_ple_header(b"PLE8", total_rows, dim, eos, wscale, mult, vsizes, offs))
        if f4:
            f4.write(pack_ple_header(b"PLE4", total_rows, dim, eos, 1.0, mult, vsizes, offs))

        for i in range(n_shards):
            sh = ckpt.get(f"{p}ngram_embedding.shard_{i}.weight")
            if f8:
                if has_fp8_scale:
                    f8.write(sh.view(torch.uint8).contiguous().numpy().tobytes())
                else:
                    q8 = (sh.float() / wscale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
                    f8.write(q8.view(torch.uint8).contiguous().numpy().tobytes())
            if f4:
                sh_f32 = (sh.float() * wscale) if has_fp8_scale else sh.float()
                # Process in 65536-row chunks to cap RAM
                for r0 in range(0, rows_per_shard, 65536):
                    f4.write(quantize_ple4_chunk(sh_f32[r0 : r0 + 65536]))
            del sh
            if (i + 1) % max(1, n_shards // 4) == 0 or (i + 1) == n_shards:
                say(f"  [PLE] streamed {i + 1}/{n_shards} shards ({time.time() - t0:.1f}s)")
    finally:
        if f8:
            f8.close()
        if f4:
            f4.close()

    res = {}
    if do_ple8:
        out_ple8.with_suffix(".ple8.tmp").replace(out_ple8)
        res["ple8"] = {"file": out_ple8.name, "bytes": out_ple8.stat().st_size, "weight_scale": wscale}
        say(f"  [PLE] wrote {out_ple8} ({out_ple8.stat().st_size / (1024**3):.4f} GiB)")
    if do_ple4:
        out_ple4.with_suffix(".ple4.tmp").replace(out_ple4)
        res["ple4"] = {"file": out_ple4.name, "bytes": out_ple4.stat().st_size}
        say(f"  [PLE] wrote {out_ple4} ({out_ple4.stat().st_size / (1024**3):.4f} GiB)")
    return res


# ============================================================================
# 5. Layer-by-Layer Forward & MoE+Dense Hessian Collector
# ============================================================================
def _load_layer_bf16(ckpt, L: int, tc: dict[str, Any], has_ple: bool) -> dict[str, torch.Tensor]:
    """Load all BF16/FP32 weights for layer `L` onto CPU."""
    lp = f"{PREFIX}layers.{L}."
    ltype = tc["layer_types"][L]
    st: dict[str, torch.Tensor] = {}

    for tag in ("attn", "mlp"):
        hp = f"{lp}{tag}_hyper_connection."
        for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight"):
            st[f"{tag}_hc.{k}"] = ckpt.get(hp + k)

    if has_ple:
        for k in ("ple.key_proj.weight", "ple.value_proj.weight", "ple.norm_key.weight", "ple.norm_query.weight", "ple.norm_conv.weight", "ple.conv1d.weight"):
            st[k] = ckpt.get(lp + k)

    if ltype == "linear_attention":
        for k in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
                  "out_proj.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"):
            st["gdn." + k] = ckpt.get(lp + "linear_attn." + k)
    else:
        for k in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight"):
            st["qsa." + k] = ckpt.get(lp + "self_attn." + k)
        for k in ("index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"):
            st["qsa.idx." + k] = ckpt.get(lp + "self_attn.indexer." + k)

    st["moe.router"] = ckpt.get(lp + "mlp.gate.weight")
    st["sh.gate_proj"] = ckpt.get(lp + "mlp.shared_expert.gate_proj.weight")
    st["sh.up_proj"] = ckpt.get(lp + "mlp.shared_expert.up_proj.weight")
    st["sh.down_proj"] = ckpt.get(lp + "mlp.shared_expert.down_proj.weight")
    st["sh.gate"] = ckpt.get(lp + "mlp.shared_expert_gate.weight")
    if hasattr(ckpt, "pop_layer_moe"):
        st["moe.w13"], st["moe.w2"] = ckpt.pop_layer_moe(L)
    else:
        st["moe.w13"] = ckpt.get(lp + "mlp.experts.gate_up_proj")   # [E, 2*I, H] BF16
        st["moe.w2"] = ckpt.get(lp + "mlp.experts.down_proj")       # [E, H, I] BF16
    return st


@torch.no_grad()
def forward_layer_and_collect_hessians(
    L: int,
    state: dict[str, torch.Tensor],
    bank: torch.Tensor,            # [W, T, hc*H] BF16 on CPU (UPDATED IN-PLACE!)
    tc: dict[str, Any],
    ple_emb_bank: torch.Tensor | None,  # [W, T, H] BF16 on CPU when has_ple
    device: str = "cuda",
    moe_weight_power: float = 2.0,
    hessian_cpu_offload: bool = False,
    batch_win: int = 4,
    collect_hessians: bool = True,
) -> dict[str, Any]:
    """Run exact BF16 forward of Layer `L` across all calibration windows, updating `bank` in-place
    and returning Dense + 256-Expert MoE input Hessians (with router-weight weighting & hit counts).
    """
    W, T, _ = bank.shape
    H = int(tc["hidden_size"])
    hc = int(tc["hc_count"])
    eps = float(tc["rms_norm_eps"])
    E = int(tc["num_experts"])
    top_k = int(tc["num_experts_per_tok"])
    I = int(tc["moe_intermediate_size"])
    ltype = tc["layer_types"][L]
    has_ple = ple_emb_bank is not None

    def to_dev(k: str) -> torch.Tensor:
        return state[k].to(device=device, dtype=torch.bfloat16)

    # Upload layer weights (~1.58 GiB total for full Qwen4-35B-A3B!)
    dev_w: dict[str, torch.Tensor] = {k: to_dev(k) for k in state}

    # Allocate Hessian accumulators
    H_dense: dict[str, torch.Tensor] = {}
    H_moe_w13: torch.Tensor | None = None
    H_moe_w2: torch.Tensor | None = None
    cnt_moe = np.zeros(E, dtype=np.int64)
    wsum_moe = np.zeros(E, dtype=np.float64)

    if collect_hessians:
        h_dev = "cpu" if hessian_cpu_offload else device
        H_dense["moe.global"] = torch.zeros((H, H), dtype=torch.float64, device=device)
        H_dense["sh.down"] = torch.zeros((I, I), dtype=torch.float64, device=device)
        if has_ple:
            ple_dim = int(tc.get("ple_embed_dim", H))
            H_dense["ple.proj"] = torch.zeros((ple_dim, ple_dim), dtype=torch.float64, device=device)
        if ltype == "linear_attention":
            v_dim = int(tc["linear_num_value_heads"]) * int(tc["linear_value_head_dim"])
            H_dense["gdn.qkvz"] = torch.zeros((H, H), dtype=torch.float64, device=device)
            H_dense["gdn.out"] = torch.zeros((v_dim, v_dim), dtype=torch.float64, device=device)
        else:
            q_dim = int(tc["num_attention_heads"]) * int(tc["head_dim"])
            H_dense["qsa.qkv"] = torch.zeros((H, H), dtype=torch.float64, device=device)
            H_dense["qsa.o"] = torch.zeros((q_dim, q_dim), dtype=torch.float64, device=device)
        # FP32 accumulators for 256 experts: W13 = 4.0 GiB, W2 = 0.25 GiB
        H_moe_w13 = torch.zeros((E, H, H), dtype=torch.float32, device=h_dev)
        H_moe_w2 = torch.zeros((E, I, I), dtype=torch.float32, device=device)

    pos = torch.arange(T, device=device)[None]
    rotary_dim = int(tc["head_dim"] * tc["partial_rotary_factor"])
    rope_theta = float(tc.get("rope_parameters", {}).get("rope_theta", 1e7))
    cos, sin = compute_rope_cos_sin(pos, rotary_dim=rotary_dim, rope_theta=rope_theta, device=device)

    def hc_pre(xH: torch.Tensor, tag: str) -> tuple[torch.Tensor, torch.Tensor]:
        Hn = rms_norm_1plus(xH, dev_w[f"{tag}_hc.hc_norm.weight"], eps, group_size=H)
        lo = F.silu(F.linear(Hn, dev_w[f"{tag}_hc.input_mix_weight_down.weight"]) / float(hc))
        gate = torch.sigmoid(F.linear(lo, dev_w[f"{tag}_hc.input_mix_weight_up.weight"])).unflatten(-1, (hc, H))
        mixed = (gate * Hn.unflatten(-1, (hc, H))).mean(dim=-2)
        inj = 2.0 * torch.sigmoid(F.linear(Hn, dev_w[f"{tag}_hc.block_inject_weight.weight"]) / float(hc))
        return mixed, inj

    def hc_post(xH: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        return xH + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

    ntok_total = W * T

    for w0 in range(0, W, batch_win):
        w1 = min(W, w0 + batch_win)
        B = w1 - w0
        xH = bank[w0:w1].to(device=device, dtype=torch.bfloat16)

        # ---- PLE (Layer 1) ----
        if has_ple:
            e_ple = ple_emb_bank[w0:w1].to(device=device, dtype=torch.bfloat16)
            if collect_hessians:
                ple_dim = e_ple.shape[-1]
                ef = e_ple.reshape(-1, ple_dim).double()
                H_dense["ple.proj"].addmm_(ef.t(), ef)
            K_p = rms_norm_1plus(F.linear(e_ple, dev_w["ple.key_proj.weight"]), dev_w["ple.norm_key.weight"], eps, group_size=H).unflatten(-1, (hc, H))
            V_p = F.linear(e_ple, dev_w["ple.value_proj.weight"])
            Q_p = rms_norm_1plus(xH, dev_w["ple.norm_query.weight"], eps, group_size=H).unflatten(-1, (hc, H))
            s = (K_p.float() * Q_p.float()).sum(dim=-1, keepdim=True) / math.sqrt(H)
            g_p = torch.sigmoid(s.abs().clamp_min(1e-6).sqrt() * s.sign()).to(xH.dtype)
            gv = (g_p * V_p.unsqueeze(-2)).flatten(-2)
            gv_norm = rms_norm_1plus(gv, dev_w["ple.norm_conv.weight"], eps, group_size=H)
            dil = int(tc.get("ngram_size", 3))
            ck = int(tc.get("ple_conv_kernel_size", 4))
            pad_len = (ck - 1) * dil
            x_ch = F.pad(gv_norm.transpose(1, 2), (pad_len, 0))
            c_out = F.silu(F.conv1d(x_ch, dev_w["ple.conv1d.weight"], padding=0, groups=hc * H, dilation=dil)).transpose(1, 2)
            xH = xH + gv + c_out

        # ---- Attention / GDN ----
        x_in, inj = hc_pre(xH, "attn")
        if ltype == "linear_attention":
            if collect_hessians:
                xf64 = x_in.reshape(-1, H).double()
                H_dense["gdn.qkvz"].addmm_(xf64.t(), xf64)
            kh = int(tc["linear_num_key_heads"])
            vh = int(tc["linear_num_value_heads"])
            kd = int(tc["linear_key_head_dim"])
            vd = int(tc["linear_value_head_dim"])
            conv_dim = 2 * kh * kd + vh * vd
            qkv = F.linear(x_in, dev_w["gdn.in_proj_qkv.weight"]).transpose(1, 2)
            z = F.linear(x_in, dev_w["gdn.in_proj_z.weight"]).reshape(B, T, vh, vd)
            a = F.linear(x_in, dev_w["gdn.in_proj_a.weight"])
            b = F.linear(x_in, dev_w["gdn.in_proj_b.weight"])
            ck = int(tc["linear_conv_kernel_dim"])
            mixed = F.silu(F.conv1d(F.pad(qkv, (ck - 1, 0)), dev_w["gdn.conv1d.weight"], padding=0, groups=conv_dim)).transpose(1, 2)
            qg, kg, vg = torch.split(mixed, [kh * kd, kh * kd, vh * vd], dim=-1)
            rep = vh // kh
            qg = l2norm(qg.reshape(B, T, kh, kd).repeat_interleave(rep, dim=2).float(), eps) * (kd ** -0.5)
            kg = l2norm(kg.reshape(B, T, kh, kd).repeat_interleave(rep, dim=2).float(), eps)
            vg = vg.reshape(B, T, vh, vd).float()
            beta = torch.sigmoid(b.float())
            g_dec = -dev_w["gdn.A_log"].float().exp() * F.softplus(a.float() + dev_w["gdn.dt_bias"].float())
            core = gdn_chunk_forward(qg, kg, vg, beta, g_dec, chunk_size=min(64, T)).to(x_in.dtype)
            core = rms_norm_gated(core.reshape(-1, vd), z.reshape(-1, vd), dev_w["gdn.norm.weight"], eps, act="sigmoid").reshape(B, T, vh * vd)
            if collect_hessians:
                cf64 = core.reshape(-1, vh * vd).double()
                H_dense["gdn.out"].addmm_(cf64.t(), cf64)
            y_attn = F.linear(core, dev_w["gdn.out_proj.weight"])
        else:
            if collect_hessians:
                xf64 = x_in.reshape(-1, H).double()
                H_dense["qsa.qkv"].addmm_(xf64.t(), xf64)
            nh = int(tc["num_attention_heads"])
            nkv = int(tc["num_key_value_heads"])
            hd = int(tc["head_dim"])
            qg = F.linear(x_in, dev_w["qsa.q_proj.weight"]).reshape(B, T, nh, 2 * hd)
            qq, gate = torch.chunk(qg, 2, dim=-1)
            gate = gate.reshape(B, T, nh * hd)
            qq = apply_partial_rope(rms_norm_1plus(qq, dev_w["qsa.q_norm.weight"], eps).transpose(1, 2), cos, sin, unsqueeze_dim=1)
            kk = apply_partial_rope(rms_norm_1plus(F.linear(x_in, dev_w["qsa.k_proj.weight"]).reshape(B, T, nkv, hd), dev_w["qsa.k_norm.weight"], eps).transpose(1, 2), cos, sin, unsqueeze_dim=1)
            vv = F.linear(x_in, dev_w["qsa.v_proj.weight"]).reshape(B, T, nkv, hd).transpose(1, 2)
            # For T <= 2051 QSA is 100% mathematically identical to dense causal SDPA!
            kk_rep = kk.repeat_interleave(nh // nkv, dim=1)
            vv_rep = vv.repeat_interleave(nh // nkv, dim=1)
            if T <= 2051:
                a_out = F.scaled_dot_product_attention(qq, kk_rep, vv_rep, is_causal=True)
                a_out = a_out.transpose(1, 2).reshape(B, T, nh * hd)
            else:
                # Exact QSA Indexer sparse top-512 blocks + tail when T > 2051
                inh = int(tc["indexer_n_heads"])
                ihd = int(tc["indexer_head_dim"])
                iqk = F.linear(x_in, dev_w["qsa.idx.index_qk_proj.weight"])
                iq, ik = torch.split(iqk, [inh * ihd, ihd], dim=-1)
                iq = apply_partial_rope(rms_norm_1plus(iq.reshape(B, T, inh, ihd), dev_w["qsa.idx.q_layernorm.weight"], eps), cos, sin, unsqueeze_dim=2)
                n_grp = T // 4
                gk = ik[:, : n_grp * 4].reshape(B, n_grp, 4, ihd).float().mean(dim=2).to(x_in.dtype)
                kp = rms_norm_1plus(gk, dev_w["qsa.idx.k_layernorm.weight"], eps)
                kp = apply_partial_rope(kp.unsqueeze(2), cos[:, : n_grp * 4 : 4], sin[:, : n_grp * 4 : 4], unsqueeze_dim=2).squeeze(2)
                idx_sc = F.relu(torch.matmul(iq.float(), kp.float().transpose(-1, -2).unsqueeze(1))).sum(dim=-2) / math.sqrt(ihd)
                q_cnt = torch.arange(1, T + 1, device=device)
                comp_g = (q_cnt // 4).unsqueeze(-1)
                cand_g = torch.arange(n_grp, device=device)[None, :]
                idx_sc = idx_sc.masked_fill((cand_g >= comp_g)[None], float("-inf"))
                k_blk = min(int(tc["indexer_budget"]) // 4, n_grp)
                top_v, top_g = torch.topk(idx_sc, k_blk, dim=-1)
                top_g = top_g.masked_fill(top_v == float("-inf"), -1)
                offs4 = torch.arange(4, device=device)
                sel = (top_g.unsqueeze(-1) * 4 + offs4).flatten(-2).clamp_min(-1)
                tail = (comp_g * 4 + offs4[:-1][None, :]).masked_fill((comp_g * 4 + offs4[:-1][None, :]) >= q_cnt[:, None], -1)[None].expand(B, -1, -1)
                sel = torch.cat([sel, tail], dim=-1)
                a_out = torch.empty((B, T, nh * hd), dtype=x_in.dtype, device=device)
                scale = hd ** -0.5
                for bi in range(B):
                    for ti in range(T):
                        iv = sel[bi, ti][sel[bi, ti] >= 0]
                        sc = torch.matmul(qq[bi, :, ti : ti + 1].float(), kk_rep[bi, :, iv].float().transpose(-1, -2)) * scale
                        pr = F.softmax(sc, dim=-1).to(x_in.dtype)
                        a_out[bi, ti] = torch.matmul(pr, vv_rep[bi, :, iv]).reshape(-1)
            a_out = a_out * torch.sigmoid(gate.float()).to(x_in.dtype)
            if collect_hessians:
                of64 = a_out.reshape(-1, nh * hd).double()
                H_dense["qsa.o"].addmm_(of64.t(), of64)
            y_attn = F.linear(a_out, dev_w["qsa.o_proj.weight"])
        xH = hc_post(xH, y_attn, inj)

        # ---- MoE Block (Shared + 256 Routed Experts) ----
        x_mlp, inj = hc_pre(xH, "mlp")
        xf = x_mlp.reshape(-1, H)
        if collect_hessians:
            xf64 = xf.double()
            H_dense["moe.global"].addmm_(xf64.t(), xf64)

        sh_act = F.silu(F.linear(xf, dev_w["sh.gate_proj"])) * F.linear(xf, dev_w["sh.up_proj"])
        if collect_hessians:
            saf64 = sh_act.double()
            H_dense["sh.down"].addmm_(saf64.t(), saf64)
        y_sh = torch.sigmoid(F.linear(xf, dev_w["sh.gate"])) * F.linear(sh_act, dev_w["sh.down_proj"])

        # Router
        r_probs = F.softmax(F.linear(xf, dev_w["moe.router"]).float(), dim=-1)
        top_w, top_e = torch.topk(r_probs, top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)  # fp32 normalized

        routed = torch.zeros_like(xf)
        uniq_e = torch.unique(top_e).tolist()
        for e in uniq_e:
            tok_idx, k_pos = torch.where(top_e == e)
            xe = xf[tok_idx]                                # [n_e, H] bf16
            we = top_w[tok_idx, k_pos]                      # [n_e] fp32
            gu = F.linear(xe, dev_w["moe.w13"][e])          # [n_e, 2*I]
            g_e, u_e = gu.chunk(2, dim=-1)
            act_e = F.silu(g_e) * u_e                       # [n_e, I]
            ye = F.linear(act_e, dev_w["moe.w2"][e])        # [n_e, H]
            routed.index_add_(0, tok_idx, (ye * we.unsqueeze(-1).to(ye.dtype)).to(routed.dtype))

            if collect_hessians:
                alpha_e = we.pow(moe_weight_power) if moe_weight_power != 0.0 else torch.ones_like(we)
                cnt_moe[e] += int(tok_idx.numel())
                wsum_moe[e] += float(alpha_e.sum().item())
                xe_f = xe.float()
                h13_inc = (xe_f * alpha_e[:, None]).t() @ xe_f  # [H, H] fp32
                if hessian_cpu_offload:
                    H_moe_w13[e].add_(h13_inc.cpu())
                else:
                    H_moe_w13[e].add_(h13_inc)
                ae_f = act_e.float()
                H_moe_w2[e].add_((ae_f * alpha_e[:, None]).t() @ ae_f)

        y_mlp = (routed + y_sh).reshape(B, T, H)
        xH = hc_post(xH, y_mlp, inj)
        bank[w0:w1].copy_(xH.cpu())

    del dev_w
    torch.cuda.empty_cache()

    if not collect_hessians:
        return {}

    for k in H_dense:
        H_dense[k] /= float(ntok_total)
    return {
        "dense": H_dense,
        "moe_w13": H_moe_w13,
        "moe_w2": H_moe_w2,
        "cnt_moe": cnt_moe,
        "wsum_moe": wsum_moe,
        "ntok": ntok_total,
    }


def regularize_expert_hessian_w13(
    S_e: torch.Tensor,         # [H, H] fp32
    H_global: torch.Tensor,    # [H, H] fp64
    n_e: int,
    wsum_e: float,
    prior_tokens: float = 64.0,
    damp_base: float = 0.03,
    damp_cold: float = 0.12,
) -> tuple[torch.Tensor, float]:
    """Empirical Bayesian shrinkage toward global MoE covariance + frequency-adaptive damping."""
    if n_e <= 0 or wsum_e <= 1e-12:
        return H_global.clone(), damp_base + damp_cold
    H_raw = S_e.double() / float(wsum_e)
    lam = float(n_e) / (float(n_e) + prior_tokens)
    H_reg = lam * H_raw + (1.0 - lam) * H_global
    damp = damp_base + damp_cold * (prior_tokens / (float(n_e) + prior_tokens))
    return H_reg, damp


def regularize_expert_hessian_w2(
    S_e: torch.Tensor,         # [I, I] fp32
    n_e: int,
    wsum_e: float,
    prior_tokens: float = 64.0,
    damp_base: float = 0.03,
    damp_cold: float = 0.17,
) -> tuple[torch.Tensor | None, float]:
    """Shrink cold expert W2 covariance toward its diagonal + adaptive damping (identity when zero hits)."""
    if n_e <= 0 or wsum_e <= 1e-12:
        return None, damp_base + damp_cold  # None -> plain Euclidean trellis rounding
    H_raw = S_e.double() / float(wsum_e)
    lam = float(n_e) / (float(n_e) + prior_tokens)
    d = H_raw.diagonal().clamp(min=0.0)
    d_mean = float(d.mean().item())
    if not math.isfinite(d_mean) or d_mean <= 1e-24:
        return None, damp_base + damp_cold
    H_diag = torch.diag(d + 1e-4 * d_mean)
    H_reg = lam * H_raw + (1.0 - lam) * H_diag
    damp = damp_base + damp_cold * (prior_tokens / (float(n_e) + prior_tokens))
    return H_reg, damp


# ============================================================================
# 6. Per-Layer LNORD Trellis Encoding (Dense Core + 256E MoE)
# ============================================================================
def encode_layer_lnord(
    L: int,
    state: dict[str, torch.Tensor],
    hess: dict[str, Any],
    tc: dict[str, Any],
    dense_ks: list[int],
    moe_ks: list[int],
    search,
    table32: dict[int, torch.Tensor],
    codes_dir: Path,
    device: str = "cuda",
    prior_tokens: float = 64.0,
    damp_base: float = 0.03,
    say=print,
) -> dict[str, Any]:
    """Encode all Dense matrices and all 256 MoE experts of Layer `L` for all requested `K` widths."""
    t0 = time.perf_counter()
    ltype = tc["layer_types"][L]
    E = int(tc["num_experts"])
    H = int(tc["hidden_size"])
    I = int(tc["moe_intermediate_size"])
    has_ple = "ple.key_proj.weight" in state
    stats_out: dict[str, Any] = {"layer": L, "type": ltype, "dense": {}, "moe": {}}

    # ---- 6.1 Dense Core Matrices ----
    dense_jobs: list[tuple[str, torch.Tensor, torch.Tensor, bool]] = []
    if has_ple:
        dense_jobs.append(("ple.key_proj", state["ple.key_proj.weight"], hess["dense"]["ple.proj"], True))
        dense_jobs.append(("ple.val_proj", state["ple.value_proj.weight"], hess["dense"]["ple.proj"], True))
    if ltype == "linear_attention":
        qkvz = torch.cat([state["gdn.in_proj_qkv.weight"], state["gdn.in_proj_z.weight"]], dim=0)
        dense_jobs.append(("gdn.qkvz", qkvz, hess["dense"]["gdn.qkvz"], True))
        dense_jobs.append(("gdn.out", state["gdn.out_proj.weight"], hess["dense"]["gdn.out"], True))
    else:
        qkv = torch.cat([state["qsa.q_proj.weight"], state["qsa.k_proj.weight"], state["qsa.v_proj.weight"]], dim=0)
        dense_jobs.append(("qsa.qkv", qkv, hess["dense"]["qsa.qkv"], True))
        dense_jobs.append(("qsa.idx_qk", state["qsa.idx.index_qk_proj.weight"], hess["dense"]["qsa.qkv"], False))
        dense_jobs.append(("qsa.o", state["qsa.o_proj.weight"], hess["dense"]["qsa.o"], True))
    sh_gu = torch.cat([state["sh.gate_proj"], state["sh.up_proj"]], dim=0)  # Contiguous [0..I-1]=gate, [I..2I-1]=up!
    dense_jobs.append(("sh.gu", sh_gu, hess["dense"]["moe.global"], True))
    dense_jobs.append(("sh.down", state["sh.down_proj"], hess["dense"]["sh.down"], True))

    for K in dense_ks:
        out_f = codes_dir / f"layer_{L:02d}_dense_k{K}.npz"
        if out_f.is_file():
            continue
        pack_dict: dict[str, np.ndarray] = {}
        k_rec: dict[str, float] = {}
        for name, Wb, H_in, has_rot_out in dense_jobs:
            m, n = Wb.shape
            si_np, so_np = sign_vectors(n, m if has_rot_out else 0, seed=SIGN_SEED)
            si = torch.from_numpy(si_np).to(device)
            so = torch.from_numpy(so_np).to(device) if has_rot_out else None
            Wr = rotate_weight(Wb.to(device=device, dtype=torch.float32), si, so)
            hi = rotate_stat(H_in.to(device=device, dtype=torch.float32), si).double()
            sym, sc, Q = encode_matrix_lnord(Wr, hi, search, table32[K], K=K, taps=TAPS, damp=damp_base)
            err = quad_error(Wr - Q, hi) / max(quad_error(Wr, hi), 1e-30)
            k_rec[name] = round(err, 6)
            lno = pack_lno_from_sym(sym, K)
            key = name.replace(".", "__")
            pack_dict[f"{key}__lno"] = lno
            pack_dict[f"{key}__sc"] = sc
            pack_dict[f"{key}__shape"] = np.array([m, n], dtype=np.int64)
            del Wr, hi, Q, sym, lno
        tmp = out_f.with_name(out_f.name + ".tmp.npz")
        np.savez(tmp, **pack_dict)
        tmp.replace(out_f)
        stats_out["dense"][f"K{K}"] = k_rec

    # ---- 6.2 MoE Routed Experts (256E: W13 [1024, 2048] & W2 [2048, 512]) ----
    cnt_moe = hess["cnt_moe"]
    wsum_moe = hess["wsum_moe"]
    H_global = hess["dense"]["moe.global"].to(device=device, dtype=torch.float64)
    cold_count = int((cnt_moe < prior_tokens).sum())
    zero_count = int((cnt_moe == 0).sum())
    stats_out["moe_hits"] = {
        "min": int(cnt_moe.min()), "median": float(np.median(cnt_moe)),
        "max": int(cnt_moe.max()), "cold_lt_prior": cold_count, "zero_hits": zero_count,
    }

    si13_np, so13_np = sign_vectors(H, 2 * I, seed=SIGN_SEED)
    si2_np, so2_np = sign_vectors(I, H, seed=SIGN_SEED)
    si13, so13 = torch.from_numpy(si13_np).to(device), torch.from_numpy(so13_np).to(device)
    si2, so2 = torch.from_numpy(si2_np).to(device), torch.from_numpy(so2_np).to(device)

    need_moe_ks = [K for K in moe_ks if not (codes_dir / f"layer_{L:02d}_moe_k{K}.npz").is_file()]
    if need_moe_ks:
        w13_lno_by_k = {K: np.empty((E, (2 * I * H * K) // 64), dtype="<u4") for K in need_moe_ks}
        w13_sc_by_k = {K: np.empty((E, 2 * I), dtype="<u2") for K in need_moe_ks}
        w2_lno_by_k = {K: np.empty((E, (H * I * K) // 64), dtype="<u4") for K in need_moe_ks}
        w2_sc_by_k = {K: np.empty((E, H), dtype="<u2") for K in need_moe_ks}
        err13_acc = {K: [] for K in need_moe_ks}
        err2_acc = {K: [] for K in need_moe_ks}

        w13_cpu = state["moe.w13"]  # [E, 2*I, H] BF16
        w2_cpu = state["moe.w2"]    # [E, H, I] BF16

        for e in range(E):
            # W13 expert e
            H13_e, damp13 = regularize_expert_hessian_w13(
                hess["moe_w13"][e].to(device), H_global, int(cnt_moe[e]), float(wsum_moe[e]),
                prior_tokens=prior_tokens, damp_base=damp_base,
            )
            hi13 = rotate_stat(H13_e.float(), si13).double()
            Wr13 = rotate_weight(w13_cpu[e].to(device=device, dtype=torch.float32), si13, so13)
            Cm13, fbs13 = input_side(hi13, taps=TAPS, damp=damp13)
            s16_13 = row_scale16(Wr13)
            den13 = max(quad_error(Wr13, hi13), 1e-30)

            for K in need_moe_ks:
                sym, Q = encode_rows(Wr13, Cm13, fbs13, search, table32[K], K, TAPS, s16_13)
                err13_acc[K].append(quad_error(Wr13 - Q, hi13) / den13)
                w13_lno_by_k[K][e] = pack_lno_from_sym(sym.cpu().numpy().astype(np.uint8), K).reshape(-1)
                w13_sc_by_k[K][e] = s16_13.cpu().numpy().view(np.uint16)
                del sym, Q
            del H13_e, hi13, Wr13, Cm13, fbs13

            # W2 expert e
            H2_e, damp2 = regularize_expert_hessian_w2(
                hess["moe_w2"][e].to(device), int(cnt_moe[e]), float(wsum_moe[e]),
                prior_tokens=prior_tokens, damp_base=damp_base,
            )
            Wr2 = rotate_weight(w2_cpu[e].to(device=device, dtype=torch.float32), si2, so2)
            s16_2 = row_scale16(Wr2)
            if H2_e is not None:
                hi2 = rotate_stat(H2_e.float(), si2).double()
                Cm2, fbs2 = input_side(hi2, taps=TAPS, damp=damp2)
                den2 = max(quad_error(Wr2, hi2), 1e-30)
            else:
                hi2 = Cm2 = fbs2 = None
                den2 = max(float((Wr2.double() ** 2).sum().item()), 1e-30)

            for K in need_moe_ks:
                sym, Q = encode_rows(Wr2, Cm2, fbs2, search, table32[K], K, TAPS if hi2 is not None else 0, s16_2)
                num2 = quad_error(Wr2 - Q, hi2) if hi2 is not None else float(((Wr2 - Q).double() ** 2).sum().item())
                err2_acc[K].append(num2 / den2)
                w2_lno_by_k[K][e] = pack_lno_from_sym(sym.cpu().numpy().astype(np.uint8), K).reshape(-1)
                w2_sc_by_k[K][e] = s16_2.cpu().numpy().view(np.uint16)
                del sym, Q
            del H2_e, hi2, Wr2, Cm2, fbs2

        for K in need_moe_ks:
            out_f = codes_dir / f"layer_{L:02d}_moe_k{K}.npz"
            tmp = out_f.with_name(out_f.name + ".tmp.npz")
            np.savez(
                tmp,
                w13_lno=w13_lno_by_k[K],
                w13_sc=w13_sc_by_k[K],
                w2_lno=w2_lno_by_k[K],
                w2_sc=w2_sc_by_k[K],
            )
            tmp.replace(out_f)
            stats_out["moe"][f"K{K}"] = {
                "w13_p_in_mean": round(float(np.mean(err13_acc[K])), 6),
                "w2_p_in_mean": round(float(np.mean(err2_acc[K])), 6),
            }

    stats_out["sec"] = round(time.perf_counter() - t0, 2)
    summary_parts = [f"{K}:w13={v['w13_p_in_mean']:.4f}/w2={v['w2_p_in_mean']:.4f}" for K, v in stats_out["moe"].items()]
    say(f"  [L{L:02d} {ltype[:3]}] encoded in {stats_out['sec']:.1f}s | hits min/med/max={cnt_moe.min()}/{int(np.median(cnt_moe))}/{cnt_moe.max()} (cold={cold_count}) | {', '.join(summary_parts)}")
    return stats_out


def encode_embed_and_head(
    ckpt,
    H_head: torch.Tensor,
    embed_ks: list[int],
    head_ks: list[int],
    search,
    table32: dict[int, torch.Tensor],
    codes_dir: Path,
    device: str = "cuda",
    chunk: int = 8192,
    damp_base: float = 0.03,
    say=print,
) -> dict[str, Any]:
    """Encode `embed_tokens` (row layout, plain MSE) and `lm_head` (lno layout, input-Hessian LDLQ)."""
    rec: dict[str, Any] = {}

    # 1. Embedding table (input rotation only, no output rotation, row layout)
    if embed_ks:
        W_emb = ckpt.get(PREFIX + "embed_tokens.weight")
        V, n = W_emb.shape
        si = torch.from_numpy(sign_vectors(n, 0, seed=SIGN_SEED)[0]).to(device)
        for K in embed_ks:
            out_f = codes_dir / f"embed_k{K}.npz"
            if out_f.is_file():
                say(f"  [embed K={K}] already encoded")
                continue
            t0 = time.perf_counter()
            sym_all = np.empty((V, n // 2), dtype=np.uint8)
            sc_all = np.empty(V, dtype="<u2")
            num = den = 0.0
            with torch.inference_mode():
                for r0 in range(0, V, chunk):
                    r1 = min(V, r0 + chunk)
                    wr = fwht512_rows(W_emb[r0:r1].to(device=device, dtype=torch.float32), si)
                    s16 = row_scale16(wr)
                    sb, q = encode_rows(wr, None, None, search, table32[K], K, 0, s16)
                    sym_all[r0:r1] = sb.cpu().numpy().astype(np.uint8)
                    sc_all[r0:r1] = s16.cpu().numpy().view(np.uint16)
                    num += float(((q - wr).double() ** 2).sum().item())
                    den += float((wr.double() ** 2).sum().item())
            row_words = pack_row_words(sym_all, K)
            tmp = out_f.with_name(out_f.name + ".tmp.npz")
            np.savez(tmp, row=row_words, sc=sc_all, shape=np.array([V, n], dtype=np.int64), K=np.array([K], dtype=np.int64))
            tmp.replace(out_f)
            rec[f"embed_k{K}"] = {"rel_mse": round(num / max(den, 1e-30), 6), "sec": round(time.perf_counter() - t0, 1)}
            say(f"  [embed K={K}] rel_mse={num/max(den,1e-30):.5f} ({time.perf_counter()-t0:.1f}s)")
        del W_emb

    # 2. LM Head (input rotation + H_head LDLQ, lno layout)
    if head_ks:
        W_head = ckpt.get("lm_head.weight")
        V, n = W_head.shape
        si = torch.from_numpy(sign_vectors(n, 0, seed=SIGN_SEED)[0]).to(device)
        Hd = rotate_stat(H_head.to(device=device, dtype=torch.float32), si).double()
        Cm, fbs = input_side(Hd, taps=TAPS, damp=damp_base)
        for K in head_ks:
            out_f = codes_dir / f"lm_head_k{K}.npz"
            if out_f.is_file():
                say(f"  [lm_head K={K}] already encoded")
                continue
            t0 = time.perf_counter()
            sym_all = np.empty((V, n // 2), dtype=np.uint8)
            sc_all = np.empty(V, dtype="<u2")
            num = den = 0.0
            with torch.inference_mode():
                for r0 in range(0, V, chunk):
                    r1 = min(V, r0 + chunk)
                    wr = fwht512_rows(W_head[r0:r1].to(device=device, dtype=torch.float32), si)
                    s16 = row_scale16(wr)
                    sb, q = encode_rows(wr, Cm, fbs, search, table32[K], K, TAPS, s16)
                    sym_all[r0:r1] = sb.cpu().numpy().astype(np.uint8)
                    sc_all[r0:r1] = s16.cpu().numpy().view(np.uint16)
                    d = (q - wr).double()
                    wd = wr.double()
                    num += float(((d @ Hd) * d).sum().item())
                    den += float(((wd @ Hd) * wd).sum().item())
            lno = pack_lno_from_sym(sym_all, K)
            tmp = out_f.with_name(out_f.name + ".tmp.npz")
            np.savez(tmp, lno=lno, sc=sc_all, shape=np.array([V, n], dtype=np.int64), K=np.array([K], dtype=np.int64))
            tmp.replace(out_f)
            rec[f"lm_head_k{K}"] = {"p_in": round(num / max(den, 1e-30), 6), "sec": round(time.perf_counter() - t0, 1)}
            say(f"  [lm_head K={K}] p_in={num/max(den,1e-30):.5f} ({time.perf_counter()-t0:.1f}s)")
        del W_head
    return rec


# ============================================================================
# 7. Profile Assembly (.yq4 Writer, 100% q4_format.hpp v1 Compatible)
# ============================================================================
def assemble_profile(
    profile: ProfileSpec,
    ckpt,
    codes_dir: Path,
    out_dir: Path,
    tables: dict[int, np.ndarray],
    hc_dtype: str | None = None,
    quant_device: str = "cuda",
    say=print,
) -> dict[str, Any]:
    """Assemble one `.yq4` profile (P1/P2/P3/P4) from encoded layer codes + protected BF16/FP32 tensors."""
    t0 = time.perf_counter()
    tc = ckpt.config
    dense_is_q8 = (profile.dense_dtype == "q8_32")
    embed_is_q8 = (profile.embed_dtype == "q8_32")
    head_is_q8 = (profile.head_dtype == "q8_32")
    hc_mode = profile.hc_dtype if (hc_dtype in (None, "auto") or dense_is_q8) else hc_dtype
    out_path = out_dir / f"qwen4_{profile.name}.yq4"
    ple_layer = int(tc["ple_layer_ids"][0]) - 1 if tc.get("ple_layer_ids") else -1

    meta = {
        "arch": "qwen4_35b_a3b",
        "hidden_size": int(tc["hidden_size"]),
        "num_layers": int(tc["num_hidden_layers"]),
        "vocab_size": int(tc["vocab_size"]),
        "hc_count": int(tc["hc_count"]),
        "hc_lowrank": int(tc["hc_lowrank"]),
        "num_q_heads": int(tc["num_attention_heads"]),
        "num_kv_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]),
        "rotary_dim": int(tc["head_dim"] * tc["partial_rotary_factor"]),
        "rope_theta": float(tc.get("rope_parameters", {}).get("rope_theta", 1e7)),
        "indexer_n_heads": int(tc["indexer_n_heads"]),
        "indexer_kv_heads": int(tc["indexer_kv_heads"]),
        "indexer_head_dim": int(tc["indexer_head_dim"]),
        "indexer_compress_ratio": int(tc["indexer_compress_ratio"]),
        "indexer_budget": int(tc["indexer_budget"]),
        "linear_k_heads": int(tc["linear_num_key_heads"]),
        "linear_v_heads": int(tc["linear_num_value_heads"]),
        "linear_head_dim": int(tc["linear_key_head_dim"]),
        "linear_conv_k": int(tc["linear_conv_kernel_dim"]),
        "num_experts": int(tc["num_experts"]),
        "top_k": int(tc["num_experts_per_tok"]),
        "moe_intermediate": int(tc["moe_intermediate_size"]),
        "shared_intermediate": int(tc["shared_expert_intermediate_size"]),
        "ple_layer": ple_layer,
        "ple_conv_k": int(tc.get("ple_conv_kernel_size", 4)),
        "ple_conv_dilation": int(tc.get("ngram_size", 3)),
        "rms_norm_eps": float(tc["rms_norm_eps"]),
        "layer_types": [0 if lt == "linear_attention" else 1 for lt in tc["layer_types"]],
        "dense_dtype": "q8_32" if dense_is_q8 else f"lnord_k{profile.dense_k}",
        "hc_dtype": hc_mode,
        "head_dtype": "q8_32" if head_is_q8 else f"lnord_k{profile.head_k}",
        "embed_dtype": "q8_32" if embed_is_q8 else f"lnord_k{profile.embed_k}_row",
        "moe_dtype": f"lnord_k{profile.moe_k}",
        "lnord": {
            "spec_version": 1,
            "profile": profile.name,
            "state_bits": 12,
            "weights_per_step": 2,
            "seq_weights": SEQ_WEIGHTS,
            "rot_kind": "H512",
            "sign_rule": "mulberry32_7919_13",
            "sign_seed": SIGN_SEED,
            "moe_bits": profile.moe_k,
            "dense_bits": 0 if dense_is_q8 else profile.dense_k,
            "embed_bits": 0 if embed_is_q8 else profile.embed_k,
            "head_bits": 0 if head_is_q8 else profile.head_k,
            "dense_dtype": "q8_32" if dense_is_q8 else f"lnord_k{profile.dense_k}",
            "hc_dtype": hc_mode,
            "moe_w13_layout": "contiguous_gate_up",
            "sh_gu_layout": "contiguous_gate_up",
        },
        "source": ckpt.source_name(),
    }

    w = Yqk4Writer(out_path, meta)
    w.add_global_luts(tables)

    # Embed & LM Head
    if embed_is_q8:
        w.add_hc_linear("embed", ckpt.get(PREFIX + "embed_tokens.weight"), "q8_32", quant_device)
    else:
        with np.load(codes_dir / f"embed_k{profile.embed_k}.npz") as ze:
            V, H = (int(x) for x in ze["shape"])
            w.add_raw("embed.row", 10, [V, H], np.ascontiguousarray(ze["row"], dtype="<u4").tobytes())
            w.add_f16_u16("embed.sc", [V], ze["sc"])
            w.add_raw("embed.meta_k", DT_U8, [1], bytes([profile.embed_k]))
    if head_is_q8:
        w.add_hc_linear("lm_head", ckpt.get("lm_head.weight"), "q8_32", quant_device)
    else:
        with np.load(codes_dir / f"lm_head_k{profile.head_k}.npz") as zh:
            V, H = (int(x) for x in zh["shape"])
            w.add_raw("lm_head.lno", {4: 7, 6: 8, 8: 9}[profile.head_k], [V, H], np.ascontiguousarray(zh["lno"], dtype="<u4").tobytes())
            w.add_f16_u16("lm_head.sc", [V], zh["sc"])

    # Final HC Mixer
    w.add_f32("final_hc.norm", 1.0 + ckpt.get(PREFIX + "hyper_connection_mixer.hc_norm.weight").float())
    w.add_hc_linear("final_hc.down", ckpt.get(PREFIX + "hyper_connection_mixer.input_mix_weight_down.weight"), hc_mode, quant_device)
    w.add_hc_linear("final_hc.up", ckpt.get(PREFIX + "hyper_connection_mixer.input_mix_weight_up.weight"), hc_mode, quant_device)

    E = int(tc["num_experts"])
    H = int(tc["hidden_size"])
    I = int(tc["moe_intermediate_size"])
    dt_d = 0 if dense_is_q8 else {4: 7, 6: 8, 8: 9}[profile.dense_k]
    dt_m = {4: 7, 6: 8, 8: 9}[profile.moe_k]

    for L in range(int(tc["num_hidden_layers"])):
        lp = f"{PREFIX}layers.{L}."
        op = f"L{L}."
        ltype = tc["layer_types"][L]

        # HC (attn + mlp)
        for tag in ("attn", "mlp"):
            hp = f"{lp}{tag}_hyper_connection."
            w.add_f32(f"{op}{tag}_hc.norm", 1.0 + ckpt.get(hp + "hc_norm.weight").float())
            w.add_hc_linear(f"{op}{tag}_hc.down", ckpt.get(hp + "input_mix_weight_down.weight"), hc_mode, quant_device)
            w.add_bf16(f"{op}{tag}_hc.inj", ckpt.get(hp + "block_inject_weight.weight"))
            w.add_hc_linear(f"{op}{tag}_hc.up", ckpt.get(hp + "input_mix_weight_up.weight"), hc_mode, quant_device)

        # Dense weights for Layer L (Q8_32 directly from BF16 for p1_max32, OR LNORD from layer codes)
        zd = None if dense_is_q8 else np.load(codes_dir / f"layer_{L:02d}_dense_k{profile.dense_k}.npz")
        try:
            def emit_dense(sub: str, bf16_t: torch.Tensor | None = None) -> None:
                if dense_is_q8:
                    assert bf16_t is not None
                    w.add_hc_linear(op + sub, bf16_t, "q8_32", quant_device)
                else:
                    key = sub.replace(".", "__")
                    shp = [int(x) for x in zd[key + "__shape"]]
                    w.add_raw(op + sub + ".lno", dt_d, shp, np.ascontiguousarray(zd[key + "__lno"], dtype="<u4").tobytes())
                    w.add_f16_u16(op + sub + ".sc", [shp[0]], zd[key + "__sc"])

            if L == ple_layer:
                emit_dense("ple.key_proj", ckpt.get(lp + "ple.key_proj.weight") if dense_is_q8 else None)
                emit_dense("ple.val_proj", ckpt.get(lp + "ple.value_proj.weight") if dense_is_q8 else None)
                w.add_f32(op + "ple.norm_key", 1.0 + ckpt.get(lp + "ple.norm_key.weight").float())
                w.add_f32(op + "ple.norm_query", 1.0 + ckpt.get(lp + "ple.norm_query.weight").float())
                w.add_f32(op + "ple.norm_conv", 1.0 + ckpt.get(lp + "ple.norm_conv.weight").float())
                w.add_f32(op + "ple.conv1d", ckpt.get(lp + "ple.conv1d.weight").squeeze(1).float())

            if ltype == "linear_attention":
                qkvz_t = torch.cat([ckpt.get(lp + "linear_attn.in_proj_qkv.weight"), ckpt.get(lp + "linear_attn.in_proj_z.weight")], dim=0) if dense_is_q8 else None
                emit_dense("gdn.qkvz", qkvz_t)
                ab = torch.cat([ckpt.get(lp + "linear_attn.in_proj_a.weight"), ckpt.get(lp + "linear_attn.in_proj_b.weight")], dim=0)
                w.add_bf16(op + "gdn.ab", ab)
                emit_dense("gdn.out", ckpt.get(lp + "linear_attn.out_proj.weight") if dense_is_q8 else None)
                w.add_f32(op + "gdn.conv1d", ckpt.get(lp + "linear_attn.conv1d.weight").squeeze(1).float())
                w.add_f32(op + "gdn.A_log", ckpt.get(lp + "linear_attn.A_log").float())
                w.add_f32(op + "gdn.dt_bias", ckpt.get(lp + "linear_attn.dt_bias").float())
                # CRITICAL: GDN RMSNormGated uses RAW weight (NO +1.0!)
                w.add_f32(op + "gdn.norm", ckpt.get(lp + "linear_attn.norm.weight").float())
            else:
                qkv_t = torch.cat([ckpt.get(lp + "self_attn.q_proj.weight"), ckpt.get(lp + "self_attn.k_proj.weight"), ckpt.get(lp + "self_attn.v_proj.weight")], dim=0) if dense_is_q8 else None
                emit_dense("qsa.qkv", qkv_t)
                emit_dense("qsa.idx_qk", ckpt.get(lp + "self_attn.indexer.index_qk_proj.weight") if dense_is_q8 else None)
                emit_dense("qsa.o", ckpt.get(lp + "self_attn.o_proj.weight") if dense_is_q8 else None)
                w.add_f32(op + "qsa.q_norm", 1.0 + ckpt.get(lp + "self_attn.q_norm.weight").float())
                w.add_f32(op + "qsa.k_norm", 1.0 + ckpt.get(lp + "self_attn.k_norm.weight").float())
                w.add_f32(op + "qsa.iq_norm", 1.0 + ckpt.get(lp + "self_attn.indexer.q_layernorm.weight").float())
                w.add_f32(op + "qsa.ik_norm", 1.0 + ckpt.get(lp + "self_attn.indexer.k_layernorm.weight").float())

            # Protected Router + Shared Expert
            w.add_bf16(op + "moe.router", ckpt.get(lp + "mlp.gate.weight"))
            sh_gu_t = torch.cat([ckpt.get(lp + "mlp.shared_expert.gate_proj.weight"), ckpt.get(lp + "mlp.shared_expert.up_proj.weight")], dim=0) if dense_is_q8 else None
            emit_dense("sh.gu", sh_gu_t)
            emit_dense("sh.down", ckpt.get(lp + "mlp.shared_expert.down_proj.weight") if dense_is_q8 else None)
            w.add_f32(op + "sh.gate", ckpt.get(lp + "mlp.shared_expert_gate.weight").reshape(-1).float())
        finally:
            if zd is not None:
                zd.close()

        # MoE 256E LNORD codes + Expert Indirection Table
        with np.load(codes_dir / f"layer_{L:02d}_moe_k{profile.moe_k}.npz") as zm:
            w13_lno = np.ascontiguousarray(zm["w13_lno"], dtype="<u4")
            w13_sc = np.ascontiguousarray(zm["w13_sc"], dtype="<u2")
            w2_lno = np.ascontiguousarray(zm["w2_lno"], dtype="<u4")
            w2_sc = np.ascontiguousarray(zm["w2_sc"], dtype="<u2")

            e13_bytes = (2 * I * H * profile.moe_k) // 16
            e2_bytes = (H * I * profile.moe_k) // 16
            eid_off_13 = np.arange(E + 1, dtype="<i8") * e13_bytes
            eid_off_2 = np.arange(E + 1, dtype="<i8") * e2_bytes
            eid_k = np.full(E, profile.moe_k, dtype=np.uint8)

            w.add_raw(op + "moe.w13.lno", dt_m, [E, 2 * I, H], w13_lno.tobytes())
            w.add_f16_u16(op + "moe.w13.sc", [E, 2 * I], w13_sc)
            w.add_raw(op + "moe.w13.eid_off", DT_I64, [E + 1], eid_off_13.tobytes())
            w.add_raw(op + "moe.w13.eid_k", DT_U8, [E], eid_k.tobytes())

            w.add_raw(op + "moe.w2.lno", dt_m, [E, H, I], w2_lno.tobytes())
            w.add_f16_u16(op + "moe.w2.sc", [E, H], w2_sc)
            w.add_raw(op + "moe.w2.eid_off", DT_I64, [E + 1], eid_off_2.tobytes())
            w.add_raw(op + "moe.w2.eid_k", DT_U8, [E], eid_k.tobytes())

    receipt = w.finalize()
    receipt["profile"] = profile.name
    receipt["hc_dtype"] = hc_mode
    receipt["seconds"] = round(time.perf_counter() - t0, 1)
    say(f"[assemble] {profile.name} -> {out_path} ({receipt['gib']:.4f} GiB, {receipt['tensors']} tensors, {receipt['seconds']}s)")
    return receipt


# ============================================================================
# 8. End-to-End Orchestrator
# ============================================================================
def run_pipeline(args) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    work = Path(args.work)
    codes_dir = work / "codes"
    out_dir = Path(args.out_dir)
    codes_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = work / "convert.log"

    def say(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    # Select profiles & skip work for already-valid .yq4 outputs on resume (critical with --prune-codes!)
    if args.profiles == "all":
        prof_list = [PROFILES["p1_max32"], PROFILES["p2_lnord4"], PROFILES["p3_lnord3"], PROFILES["p4_lnord2"]]
    else:
        prof_list = [PROFILES[p.strip()] for p in args.profiles.split(",") if p.strip()]

    def _is_valid_yq4(p: Path) -> bool:
        if not p.is_file():
            return False
        try:
            rd = Yqk4Reader(p)
            ok = (rd.data_off + rd.data_sz == rd.size) and (len(rd.entries) > 0)
            rd.close()
            return ok
        except Exception:
            return False

    if args.skip_assemble or getattr(args, "overwrite", False):
        pending_profs = list(prof_list)
    else:
        pending_profs = [p for p in prof_list if not _is_valid_yq4(out_dir / f"qwen4_{p.name}.yq4")]

    moe_ks = sorted({p.moe_k for p in pending_profs})
    dense_ks = sorted({p.dense_k for p in pending_profs if p.dense_dtype == "lnord" and p.dense_k > 0})
    embed_ks = sorted({p.embed_k for p in pending_profs if p.embed_dtype == "lnord" and p.embed_k > 0})
    head_ks = sorted({p.head_k for p in pending_profs if p.head_dtype == "lnord" and p.head_k > 0})

    say(f"=== YASAKANI Qwen4-35B-A3B LNORD Pipeline ===")
    say(f"Profiles: {[p.name for p in prof_list]} (pending={[p.name for p in pending_profs]}) | MoE K={moe_ks}, Dense K={dense_ks}, Embed K={embed_ks}, Head K={head_ks}, HC={args.hc_dtype}")
    for p in prof_list:
        est = compute_profile_bytes(p, args.hc_dtype)
        say(f"  Expected {p.name}: disk={est['disk_gib']:.3f} GiB, vram={est['vram_gib']:.3f} GiB (MoE {est['moe_disk_gib']:.2f}G + Dense {est['dense_disk_gib']:.2f}G + HC {est['hc_gib']:.2f}G + Prot {est['protected_mib']:.1f}MiB)")

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cuda":
        import inspect as _inspect

        _ts_kw: dict[str, Any] = {"allow_reference": True, "say": say}
        if "auto_build" in _inspect.signature(TS.load).parameters:
            _ts_kw["auto_build"] = True
        search = TS.load(args.native, **_ts_kw)
    else:
        search = TS.reference_search
    tables = load_value_tables()
    table32 = {K: lut_to_torch_f32(tables[K], device=device) for K in (4, 6, 8)}

    # Open checkpoint (local OR HTTP streaming with optional local non-MoE SSD offload)
    local_non_moe = Path(args.local_non_moe_dir) if getattr(args, "local_non_moe_dir", None) else None
    local_ple8 = Path(args.local_ple8) if getattr(args, "local_ple8", None) else None
    if args.checkpoint:
        ckpt = LocalSafetensorsCheckpoint(Path(args.checkpoint))
        tok_dir = Path(args.checkpoint)
    elif args.stream_repo:
        ckpt = StreamingHFCheckpoint(
            args.stream_repo, work / "hf_meta_cache",
            local_non_moe_dir=local_non_moe,
            n_threads=int(getattr(args, "http_threads", 16)),
        )
        tok_dir = local_non_moe
        if local_non_moe:
            say(f"[source] hybrid mode: non-MoE BF16 from {local_non_moe} + MoE BF16 HTTP stream from {args.stream_repo}")
    else:
        raise SystemExit("Pass either --checkpoint DIR or --stream-repo REPO_ID")

    tc = ckpt.config
    NL = int(tc["num_hidden_layers"])
    H = int(tc["hidden_size"])
    hc = int(tc["hc_count"])
    eos = int(tc.get("eos_token_id", 248044))
    ple_layer = int(tc["ple_layer_ids"][0]) - 1 if tc.get("ple_layer_ids") else -1

    # Stage 1: Calibration windows
    cal_path = Path(args.cal_ids) if args.cal_ids else (work / "calibration_ids.npy")
    if cal_path.is_file():
        cal_ids = np.load(cal_path).astype(np.int32)
        say(f"[cal] loaded existing {cal_path} shape={cal_ids.shape}")
    else:
        tok = None
        if not args.synthetic_cal:
            try:
                tok = load_tokenizer_any(tok_dir, args.stream_repo)
            except Exception as exc:
                say(f"[cal] tokenizer load warning ({exc}); falling back to synthetic tokens")
        cal_ids = build_calibration_windows(
            args.cal_windows, args.cal_len, tokenizer=tok, vocab_size=int(tc["vocab_size"]),
            use_hf_datasets=not args.offline, split="cal", say=say,
        )
        np.save(cal_path, cal_ids)
        say(f"[cal] saved {cal_path} shape={cal_ids.shape}, sha256={hashlib.sha256(cal_ids.tobytes()).hexdigest()[:16]}")
    cal_sha = hashlib.sha256(cal_ids.tobytes()).hexdigest()

    # Stage 2: PLE Sidecars (.ple8 / .ple4)
    ple_receipt = {}
    if ple_layer >= 0 and args.ple_mode != "skip":
        ple_receipt = export_ple_sidecars(ckpt, ple_layer, out_dir, args.ple_mode, eos=eos, local_ple8=local_ple8, say=say)

    # Stage 3: Layer-by-Layer Forward Hessian Collection + Trellis Search (with bank resume + 1-layer prefetch)
    def layer_done(L: int) -> bool:
        return all((codes_dir / f"layer_{L:02d}_dense_k{K}.npz").is_file() for K in dense_ks) and \
               all((codes_dir / f"layer_{L:02d}_moe_k{K}.npz").is_file() for K in moe_ks)

    head_stat_path = work / "final_head_hessian.pt"
    bank_resume_path = work / "bank_resume.pt"
    need_body = bool(moe_ks or dense_ks or head_ks)
    all_layers_done = (not need_body) or (all(layer_done(L) for L in range(NL)) and (not head_ks or head_stat_path.is_file()))
    layer_records = []
    soft_limit = float(getattr(args, "soft_limit_min", 0.0) or 0.0)

    if not all_layers_done:
        start_L = 0
        bank = None
        if bank_resume_path.is_file():
            try:
                br = torch.load(bank_resume_path, map_location="cpu", weights_only=True)
                if br.get("cal_sha") == cal_sha and int(br.get("next_layer", 0)) <= NL:
                    cand_L = int(br["next_layer"])
                    if all(layer_done(k) for k in range(cand_L)):
                        start_L = cand_L
                        bank = br["bank"]
                        say(f"[resume] loaded bank_resume.pt -> skipping straight to Layer {start_L}/{NL}!")
            except Exception as exc:
                say(f"[resume] ignoring unreadable bank_resume.pt ({exc})")

        if bank is None:
            emb_w = ckpt.get(PREFIX + "embed_tokens.weight")
            ids_t = torch.from_numpy(cal_ids.astype(np.int64))
            bank = F.embedding(ids_t, emb_w).repeat(1, 1, hc).contiguous()
            del emb_w

        # Pre-gather PLE embeddings for Layer 1 only if we haven't passed ple_layer yet!
        ple_emb_bank = None
        if ple_layer >= 0 and start_L <= ple_layer:
            ple_emb_bank = gather_ple_embeddings_for_windows(ckpt, ple_layer, cal_ids, eos=eos, local_ple8=local_ple8, say=say)

        if hasattr(ckpt, "prefetch_layer_moe") and start_L < NL:
            ckpt.prefetch_layer_moe(start_L)

        stopped_early = False
        for L in range(start_L, NL):
            elapsed_min = (time.perf_counter() - t_start) / 60.0
            if (work / "STOP").is_file() or (soft_limit > 0.0 and elapsed_min >= soft_limit):
                say(f"=== soft time/STOP limit reached before Layer {L} ({elapsed_min:.1f} min); re-run to resume! ===")
                stopped_early = True
                break
            done = layer_done(L)
            state = _load_layer_bf16(ckpt, L, tc, has_ple=(L == ple_layer))
            # Kick off background prefetch for L+1 while GPU runs forward + 256E trellis encoding for L!
            if hasattr(ckpt, "prefetch_layer_moe") and (L + 1) < NL:
                next_ok = (not (work / "STOP").is_file()) and (soft_limit <= 0.0 or ((time.perf_counter() - t_start) / 60.0 + 1.5 < soft_limit))
                if next_ok:
                    ckpt.prefetch_layer_moe(L + 1)
            hess = forward_layer_and_collect_hessians(
                L, state, bank, tc,
                ple_emb_bank=ple_emb_bank if L == ple_layer else None,
                device=device,
                moe_weight_power=args.moe_weight_power,
                hessian_cpu_offload=args.hessian_cpu_offload,
                batch_win=args.batch_windows,
                collect_hessians=not done,
            )
            if L == ple_layer:
                del ple_emb_bank
                ple_emb_bank = None
            if not done:
                rec = encode_layer_lnord(
                    L, state, hess, tc, dense_ks, moe_ks, search, table32, codes_dir,
                    device=device, prior_tokens=args.moe_prior_tokens, damp_base=args.damp_in, say=say,
                )
                layer_records.append(rec)
            else:
                say(f"  [L{L:02d}] already encoded (forwarded bank only)")
            # Atomically persist bank after Layer L so interruption never loses work!
            tmp_br = bank_resume_path.with_suffix(".pt.tmp")
            torch.save({"next_layer": L + 1, "cal_sha": cal_sha, "bank": bank}, tmp_br)
            tmp_br.replace(bank_resume_path)
            del state, hess
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        if stopped_early:
            if hasattr(ckpt, "close"):
                ckpt.close()
            return {"status": "paused_resumable", "elapsed_sec": round(time.perf_counter() - t_start, 1), "layers": layer_records}

        # Final HC Mixer -> H_in for lm_head
        fnorm = ckpt.get(PREFIX + "hyper_connection_mixer.hc_norm.weight").to(device=device, dtype=torch.bfloat16)
        fdown = ckpt.get(PREFIX + "hyper_connection_mixer.input_mix_weight_down.weight").to(device=device, dtype=torch.bfloat16)
        fup = ckpt.get(PREFIX + "hyper_connection_mixer.input_mix_weight_up.weight").to(device=device, dtype=torch.bfloat16)
        H_head = torch.zeros((H, H), dtype=torch.float64, device=device)
        with torch.no_grad():
            for w0 in range(0, bank.shape[0], args.batch_windows):
                xH = bank[w0 : w0 + args.batch_windows].to(device=device, dtype=torch.bfloat16)
                Hn = rms_norm_1plus(xH, fnorm, float(tc["rms_norm_eps"]), group_size=H)
                lo = F.silu(F.linear(Hn, fdown) / float(hc))
                gate = torch.sigmoid(F.linear(lo, fup)).unflatten(-1, (hc, H))
                xf = (gate * Hn.unflatten(-1, (hc, H))).mean(dim=-2).reshape(-1, H).double()
                H_head.addmm_(xf.t(), xf)
        H_head /= float(bank.shape[0] * bank.shape[1])
        torch.save(H_head.cpu(), head_stat_path)
        bank_resume_path.unlink(missing_ok=True)
        del bank, fnorm, fdown, fup
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    else:
        say("[body] all layers and final_head_hessian already present (or not needed); skipping to embed/head/assemble")
        H_head = torch.load(head_stat_path, map_location="cpu", weights_only=True) if head_ks else None

    # Stage 4: Embed & LM Head
    eh_rec = encode_embed_and_head(
        ckpt, H_head, embed_ks, head_ks, search, table32, codes_dir,
        device=device, damp_base=args.damp_in, say=say,
    ) if (embed_ks or head_ks) else {}

    # Stage 5: Assemble `.yq4` files (skips already-complete valid `.yq4` files on resume!)
    assembled = []
    if not args.skip_assemble:
        for idx_p, prof in enumerate(prof_list):
            target_yq4 = out_dir / f"qwen4_{prof.name}.yq4"
            if (not getattr(args, "overwrite", False)) and _is_valid_yq4(target_yq4):
                rd = Yqk4Reader(target_yq4)
                sz = target_yq4.stat().st_size
                n_t = len(rd.entries)
                rd.close()
                say(f"[assemble] {prof.name} already exists & valid ({sz/(1024**3):.4f} GiB, {n_t} tensors); skipping")
                assembled.append({"file": target_yq4.name, "bytes": sz, "gib": round(sz / (1024**3), 4), "tensors": n_t, "profile": prof.name, "reused": True})
            else:
                assembled.append(assemble_profile(prof, ckpt, codes_dir, out_dir, tables, hc_dtype=args.hc_dtype, quant_device=device, say=say))
            if getattr(args, "prune_codes", False):
                rem = prof_list[idx_p + 1 :]
                rem_moe = {p.moe_k for p in rem}
                rem_dense = {p.dense_k for p in rem if p.dense_dtype == "lnord"}
                rem_emb = {p.embed_k for p in rem if p.embed_dtype == "lnord"}
                rem_head = {p.head_k for p in rem if p.head_dtype == "lnord"}
                if prof.moe_k not in rem_moe:
                    for fp in codes_dir.glob(f"layer_*_moe_k{prof.moe_k}.npz"):
                        fp.unlink(missing_ok=True)
                if prof.dense_dtype == "lnord" and prof.dense_k not in rem_dense:
                    for fp in codes_dir.glob(f"layer_*_dense_k{prof.dense_k}.npz"):
                        fp.unlink(missing_ok=True)
                if prof.embed_dtype == "lnord" and prof.embed_k not in rem_emb:
                    (codes_dir / f"embed_k{prof.embed_k}.npz").unlink(missing_ok=True)
                if prof.head_dtype == "lnord" and prof.head_k not in rem_head:
                    (codes_dir / f"lm_head_k{prof.head_k}.npz").unlink(missing_ok=True)

    if hasattr(ckpt, "close"):
        ckpt.close()

    summary = {
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "calibration_shape": list(cal_ids.shape),
        "profiles": assembled,
        "ple": ple_receipt,
        "embed_head": eh_rec,
        "layers": layer_records,
    }
    (out_dir / "conversion_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    say(f"=== COMPLETE in {summary['total_seconds']}s -> {out_dir / 'conversion_receipt.json'} ===")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Hessian-Calibrated LNORD Converter (P1/P2/P3/P4 + PLE8/PLE4)")
    ap.add_argument("--checkpoint", type=str, default=None, help="Local BF16 checkpoint dir (33 shards)")
    ap.add_argument("--stream-repo", type=str, default=None, help="HF repo ID for HTTP layer streaming (e.g. Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--local-non-moe-dir", type=str, default=None, help="Local dir with identical BF16 non-MoE tensors (e.g. weights/nvfp4) to avoid HTTP fetch")
    ap.add_argument("--local-ple8", type=str, default=None, help="Local qwen4.ple8 path for zero-HTTP PLE lookup & local .ple4 generation")
    ap.add_argument("--http-threads", type=int, default=16, help="Parallel HTTP Range threads for MoE streaming (default 16)")
    ap.add_argument("--work", type=str, required=True, help="Resumable working directory for layer codes & calibration")
    ap.add_argument("--out-dir", type=str, required=True, help="Output directory for .yq4, .ple8, .ple4")
    ap.add_argument("--profiles", type=str, default="p3_lnord3", help="Comma-separated profiles (p1_max32,p2_lnord4,p3_lnord3,p4_lnord2) or 'all'")
    ap.add_argument("--hc-dtype", choices=["nvfp4", "mxfp8", "q8_32", "bf16"], default="nvfp4", help="Hyper-Connection projection dtype (p1_max32 always uses q8_32)")
    ap.add_argument("--ple-mode", choices=["fp8", "q4", "both", "skip"], default="both", help="PLE N-gram sidecar output mode")
    ap.add_argument("--cal-windows", type=int, default=32, help="Number of diverse calibration windows (20-64)")
    ap.add_argument("--cal-len", type=int, default=1024, help="Tokens per calibration window (1024 or 2048)")
    ap.add_argument("--cal-ids", type=str, default=None, help="Optional prebuilt calibration_ids.npy")
    ap.add_argument("--batch-windows", type=int, default=4, help="Calibration windows processed concurrently per GPU batch")
    ap.add_argument("--moe-weight-power", type=float, default=2.0, help="Routing probability power for expert Hessian weighting (default 2.0)")
    ap.add_argument("--moe-prior-tokens", type=float, default=64.0, help="Bayesian shrinkage prior token count for cold experts")
    ap.add_argument("--damp-in", type=float, default=0.03, help="Base diagonal damping ratio")
    ap.add_argument("--hessian-cpu-offload", action="store_true", help="Keep 4 GiB W13 expert Hessian accumulator in CPU RAM (for <=16 GB GPUs)")
    ap.add_argument("--soft-limit-min", type=float, default=0.0, help="Cleanly exit with resumable bank checkpoint after N minutes (0=no limit)")
    ap.add_argument("--native", type=str, default=None, help="Explicit path to yskn_trellis.dll / libyskn_trellis.so")
    ap.add_argument("--offline", action="store_true", help="Do not contact HF Hub for datasets")
    ap.add_argument("--synthetic-cal", action="store_true", help="Generate synthetic Zipf tokens without tokenizer")
    ap.add_argument("--skip-assemble", action="store_true", help="Only collect Hessians & encode layer codes")
    ap.add_argument("--prune-codes", action="store_true", help="Delete per-K code caches once no remaining profile needs them (saves ~34 GiB peak disk)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing .yq4 files during assemble")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution (testing only)")
    args = ap.parse_args()
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
