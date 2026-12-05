#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
YASAKANI Qwen4-35B-A3B Vision Tower Converter (`q4_vision_convert.py`)

Extracts all 333 `model.visual.*` BF16 tensors from the safetensors checkpoint and writes
a standalone, 64-byte aligned, mmap-friendly sidecar container (`YQV4` / `qwen4_vision.yskn`):

  --mode bf16  : Exact lossless BF16 (~0.832 GiB)
  --mode q8    : Q8_32 (int8 per 32-elem block + fp16 scale) for all ViT/Merger GEMM weights (~0.446 GiB)
  --mode mxfp8 : OCP MXFP8 (E4M3 per 32-elem block + E8M0 scale) for all ViT/Merger GEMM weights (~0.433 GiB)

Notes:
  - `patch_embed.proj.weight` [1152, 3, 2, 16, 16] is flattened to [1152, 1536] (identical layout for Conv3d k=s=[2,16,16]).
  - `blocks.{l}.mlp.linear_fc2.weight` has shape [1152, 4304] where 4304 % 32 == 16; for Q8_32 / MXFP8
    (block size 32), its K dimension is zero-padded by 16 columns to [1152, 4320] (135 * 32) so every block is full
    with zero mathematical error.
  - `patch_embed.proj`, `pos_embed`, all LayerNorm weights/biases, and all linear biases stay BF16 (~9 MiB total).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open


DEFAULT_WEIGHTS_DIR = Path(os.environ["YASAKANI_QWEN4_WEIGHTS_DIR"]) if os.environ.get("YASAKANI_QWEN4_WEIGHTS_DIR") else None
DEFAULT_OUT_DIR = Path(".")

DT_F32 = 0
DT_BF16 = 1
DT_Q8_32 = 2
DT_MXFP8 = 6


def load_visual_tensors(weights_dir: Path) -> Dict[str, torch.Tensor]:
    idx_path = weights_dir / "model.safetensors.index.json"
    with open(idx_path, "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    by_shard: Dict[str, List[str]] = {}
    for k, shard in wm.items():
        if k.startswith("model.visual."):
            by_shard.setdefault(shard, []).append(k)

    sd: Dict[str, torch.Tensor] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(weights_dir / shard), framework="pt", device="cpu") as sf:
            for k in sorted(keys):
                sd[k[len("model.visual.") :]] = sf.get_tensor(k)

    assert len(sd) == 333, f"Expected 333 visual tensors, got {len(sd)}"
    return sd


def to_bf16_u16(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()


def pad_k_to_32(w: torch.Tensor) -> torch.Tensor:
    assert w.ndim == 2
    N, K = w.shape
    rem = K % 32
    if rem == 0:
        return w
    pad = 32 - rem
    out = torch.zeros((N, K + pad), dtype=w.dtype)
    out[:, :K] = w
    return out


def quantize_q8_32(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, float, Tuple[int, int]]:
    """Quantize [N, K] (padded to K % 32 == 0) to int8 + fp16 per-32 scale."""
    wp = pad_k_to_32(w)
    N, Kp = wp.shape
    wf = wp.float()
    blk = wf.view(N, Kp // 32, 32)
    amax = blk.abs().amax(dim=-1, keepdim=True)
    scale_f16 = (amax / 127.0).to(torch.float16)
    scale_rt = scale_f16.float()
    inv = torch.where(scale_rt > 0, 1.0 / scale_rt, torch.zeros_like(scale_rt))
    q = torch.clamp(torch.round(blk * inv), -127, 127).to(torch.int8)
    deq = q.float() * scale_rt
    orig = w.float()
    deq_trim = deq.view(N, Kp)[:, : w.shape[1]]
    rel_mse = float(((deq_trim - orig).double().pow(2).sum() / orig.double().pow(2).sum().clamp(min=1e-30)).item())
    return q.view(N, Kp).cpu().numpy(), scale_f16.view(N, Kp // 32).cpu().numpy(), rel_mse, (N, Kp)


def quantize_mxfp8(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, float, Tuple[int, int]]:
    """Quantize [N, K] (padded to K % 32 == 0) to OCP MXFP8 (E4M3 + E8M0 per-32 scale).
    value = e4m3[q] * 2^(e_biased - 127)
    """
    wp = pad_k_to_32(w)
    N, Kp = wp.shape
    wf = wp.float()
    blk = wf.view(N, Kp // 32, 32)
    amax = blk.abs().amax(dim=-1, keepdim=True)  # [N, Kp/32, 1]

    # Choose smallest power-of-two scale >= amax / 448.0 so max |x/scale| <= 448 (max normal E4M3).
    # Clamp exponent to [1, 254] so scale = uint32(e_biased << 23) is always a normal float32 power-of-2!
    safe_ratio = torch.clamp(amax / 448.0, min=2.0 ** -126)
    exp_unbiased = torch.ceil(torch.log2(safe_ratio)).to(torch.int32)
    e_biased = torch.clamp(exp_unbiased + 127, 1, 254).to(torch.uint8)
    # Zero blocks -> still valid tiny scale 2^-126, q becomes 0
    scale = torch.ldexp(torch.ones_like(amax), (e_biased.to(torch.int32) - 127))
    scaled = torch.clamp(blk / scale, -448.0, 448.0)
    q_fp8 = scaled.to(torch.float8_e4m3fn)
    deq = q_fp8.float() * scale

    orig = w.float()
    deq_trim = deq.view(N, Kp)[:, : w.shape[1]]
    rel_mse = float(((deq_trim - orig).double().pow(2).sum() / orig.double().pow(2).sum().clamp(min=1e-30)).item())

    q_u8 = q_fp8.view(torch.uint8).view(N, Kp).cpu().numpy()
    sc_u8 = e_biased.view(N, Kp // 32).cpu().numpy()
    return q_u8, sc_u8, rel_mse, (N, Kp)


class Yqv4Writer:
    """Writes a 64-byte aligned YQV4 container:
      [0..3]   magic "YQV4"
      [4..7]   uint32 version = 1
      [8..15]  uint64 json_len
      [16..23] uint64 data_offset
      [24..31] uint64 data_bytes
      [32..32+json_len-1] UTF-8 JSON header
      [data_offset..] 64-byte aligned payloads
    """

    def __init__(self):
        self.entries: List[dict] = []
        self.chunks: List[bytes] = []
        self.cursor = 0

    def _align64(self):
        rem = self.cursor & 63
        if rem:
            pad = 64 - rem
            self.chunks.append(b"\x00" * pad)
            self.cursor += pad

    def add_bf16(self, name: str, t: torch.Tensor):
        raw = np.ascontiguousarray(to_bf16_u16(t)).tobytes()
        self._align64()
        off = self.cursor
        self.chunks.append(raw)
        self.cursor += len(raw)
        self.entries.append(
            {
                "name": name,
                "dtype": DT_BF16,
                "shape": list(t.shape),
                "logical_shape": list(t.shape),
                "offset": off,
                "bytes": len(raw),
            }
        )

    def add_linear(self, name: str, w: torch.Tensor, mode: str) -> float:
        if mode == "bf16":
            self.add_bf16(name, w)
            return 0.0
        if mode == "q8":
            q_np, sc_np, rel_mse, stored_shape = quantize_q8_32(w)
            dt = DT_Q8_32
        elif mode == "mxfp8":
            q_np, sc_np, rel_mse, stored_shape = quantize_mxfp8(w)
            dt = DT_MXFP8
        else:
            raise ValueError(f"Unknown mode: {mode}")

        q_raw = np.ascontiguousarray(q_np).tobytes()
        sc_raw = np.ascontiguousarray(sc_np).tobytes()

        self._align64()
        q_off = self.cursor
        self.chunks.append(q_raw)
        self.cursor += len(q_raw)

        self._align64()
        sc_off = self.cursor
        self.chunks.append(sc_raw)
        self.cursor += len(sc_raw)

        self.entries.append(
            {
                "name": name,
                "dtype": dt,
                "shape": list(stored_shape),
                "logical_shape": list(w.shape),
                "offset": q_off,
                "bytes": len(q_raw),
                "scale_offset": sc_off,
                "scale_bytes": len(sc_raw),
                "rel_mse": round(rel_mse, 8),
            }
        )
        return rel_mse

    def write(self, out_path: Path, model_meta: dict) -> int:
        data_offset = 64
        for _ in range(5):
            abs_entries = []
            for e in self.entries:
                ae = dict(e)
                ae["offset"] = e["offset"] + data_offset
                if "scale_offset" in ae:
                    ae["scale_offset"] = e["scale_offset"] + data_offset
                abs_entries.append(ae)
            root = {"model": model_meta, "tensors": abs_entries}
            jbytes = json.dumps(root, separators=(",", ":")).encode("utf-8")
            needed = (32 + len(jbytes) + 63) & ~63
            if needed == data_offset:
                break
            data_offset = needed

        abs_entries = []
        for e in self.entries:
            ae = dict(e)
            ae["offset"] = e["offset"] + data_offset
            if "scale_offset" in ae:
                ae["scale_offset"] = e["scale_offset"] + data_offset
            abs_entries.append(ae)
        root = {"model": model_meta, "tensors": abs_entries}
        jbytes = json.dumps(root, separators=(",", ":")).encode("utf-8")
        assert 32 + len(jbytes) <= data_offset
        hdr_pad = data_offset - (32 + len(jbytes))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            f.write(b"YQV4")
            f.write(struct.pack("<IQQQ", 1, len(jbytes), data_offset, self.cursor))
            f.write(jbytes)
            if hdr_pad:
                f.write(b"\x00" * hdr_pad)
            for ch in self.chunks:
                f.write(ch)
        tmp_path.replace(out_path)
        return data_offset + self.cursor


def convert(weights_dir: Path, out_path: Path, mode: str) -> None:
    t0 = time.perf_counter()
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    vcfg = cfg["vision_config"]
    sd = load_visual_tensors(weights_dir)

    depth = int(vcfg["depth"])
    H = int(vcfg["hidden_size"])
    I = int(vcfg["intermediate_size"])
    NH = int(vcfg["num_heads"])
    HD = H // NH
    P = int(vcfg["patch_size"])
    TP = int(vcfg["temporal_patch_size"])
    C = int(vcfg["in_channels"])
    M = int(vcfg["spatial_merge_size"])
    NPOS = int(vcfg["num_position_embeddings"])
    OUT_H = int(vcfg["out_hidden_size"])
    rope_theta = float((vcfg.get("rope_parameters") or {}).get("rope_theta", 10000.0))

    assert (depth, H, I, NH, HD, P, TP, C, M, NPOS, OUT_H) == (
        27, 1152, 4304, 16, 72, 16, 2, 3, 2, 2304, 2048
    ), f"Unexpected Qwen4 vision config: {vcfg}"

    wr = Yqv4Writer()
    max_mse = 0.0
    mse_list: List[float] = []

    # Global embeddings (always BF16 for exact patch/pos fidelity, ~8.8 MiB)
    pw = sd["patch_embed.proj.weight"]
    assert tuple(pw.shape) == (1152, 3, 2, 16, 16)
    wr.add_bf16("patch_embed.proj.weight", pw.reshape(1152, 1536).contiguous())
    wr.add_bf16("patch_embed.proj.bias", sd["patch_embed.proj.bias"])
    wr.add_bf16("pos_embed.weight", sd["pos_embed.weight"])

    # 27 ViT blocks
    for l in range(depth):
        pf = f"blocks.{l}"
        wr.add_bf16(f"{pf}.norm1.weight", sd[f"{pf}.norm1.weight"])
        wr.add_bf16(f"{pf}.norm1.bias", sd[f"{pf}.norm1.bias"])
        wr.add_bf16(f"{pf}.norm2.weight", sd[f"{pf}.norm2.weight"])
        wr.add_bf16(f"{pf}.norm2.bias", sd[f"{pf}.norm2.bias"])

        for sub in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            mse = wr.add_linear(f"{pf}.{sub}.weight", sd[f"{pf}.{sub}.weight"], mode)
            if mse > 0:
                mse_list.append(mse)
                max_mse = max(max_mse, mse)
            wr.add_bf16(f"{pf}.{sub}.bias", sd[f"{pf}.{sub}.bias"])

    # 2x2 Merger
    wr.add_bf16("merger.norm.weight", sd["merger.norm.weight"])
    wr.add_bf16("merger.norm.bias", sd["merger.norm.bias"])
    for sub in ("merger.linear_fc1", "merger.linear_fc2"):
        mse = wr.add_linear(f"{sub}.weight", sd[f"{sub}.weight"], mode)
        if mse > 0:
            mse_list.append(mse)
            max_mse = max(max_mse, mse)
        wr.add_bf16(f"{sub}.bias", sd[f"{sub}.bias"])

    assert len(wr.entries) == 333, f"Expected 333 entries, got {len(wr.entries)}"

    model_meta = {
        "kind": "qwen4_moe_vision",
        "mode": mode,
        "depth": depth,
        "hidden_size": H,
        "intermediate_size": I,
        "intermediate_padded": 4320 if mode != "bf16" else I,
        "num_heads": NH,
        "head_dim": HD,
        "in_channels": C,
        "patch_size": P,
        "temporal_patch_size": TP,
        "spatial_merge_size": M,
        "num_position_embeddings": NPOS,
        "num_grid_per_side": int(round(NPOS ** 0.5)),
        "out_hidden_size": OUT_H,
        "rope_theta": rope_theta,
        "eps": 1e-6,
        "vision_start_token_id": int(cfg.get("vision_start_token_id", 248053)),
        "vision_end_token_id": int(cfg.get("vision_end_token_id", 248054)),
        "image_token_id": int(cfg.get("image_token_id", 248056)),
        "video_token_id": int(cfg.get("video_token_id", 248057)),
        "tensor_count": len(wr.entries),
    }

    total_bytes = wr.write(out_path, model_meta)
    dt = time.perf_counter() - t0
    avg_mse = (sum(mse_list) / len(mse_list)) if mse_list else 0.0
    print(
        f"[q4_vision_convert] mode={mode:5s} -> {out_path.name} "
        f"({total_bytes / (1024**3):.4f} GiB / {total_bytes / (1024**2):.1f} MiB, "
        f"333 tensors, avg_rel_mse={avg_mse:.3e}, max_rel_mse={max_mse:.3e}) in {dt:.2f}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Qwen4-35B-A3B Vision Tower to YQV4 .yskn sidecar")
    ap.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR, required=DEFAULT_WEIGHTS_DIR is None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--mode", choices=["bf16", "q8", "mxfp8", "all"], default="all")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "all":
        convert(args.weights_dir, out_dir / "qwen4_vision.yskn", "bf16")
        convert(args.weights_dir, out_dir / "qwen4_vision_q8.yskn", "q8")
        convert(args.weights_dir, out_dir / "qwen4_vision_mxfp8.yskn", "mxfp8")
    else:
        out_path = args.out or (out_dir / (f"qwen4_vision_{args.mode}.yskn" if args.mode != "bf16" else "qwen4_vision.yskn"))
        convert(args.weights_dir, out_path, args.mode)


if __name__ == "__main__":
    main()
