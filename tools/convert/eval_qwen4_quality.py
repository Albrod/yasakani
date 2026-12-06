#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""eval_qwen4_quality.py — 20-Window KL Divergence, Top-1 Agreement & Perplexity Evaluator.

Evaluates converted YASAKANI LNORD `.yq4` (+ `.ple8` / `.ple4`) models against the BF16 reference
checkpoint across 20 held-out diverse windows (EN / JA / Code / Math):
  - Exact full-vocabulary KL divergence: KL(P_ref || P_quant) (mean, median, p95, max)
  - Top-1 & Top-5 next-token agreement (%)
  - Perplexity (PPL_ref, PPL_quant, delta_PPL, relative delta_PPL %)
  - Per-domain breakdown (English / Japanese / Code / Math)
  - Supports BOTH exact FP16-LUT dequantization AND engine-accurate INT8-LUT + A8-group512 simulation (`--engine-sim`)
  - Streams 1 layer at a time -> Peak VRAM < 6 GiB (runs on Colab 80GB AND local 12-32 GB GPUs!)

Usage:
  # 1) Dump exact BF16 reference logits once (20 windows x 512 tokens):
  python -X utf8 eval_qwen4_quality.py --mode ref \\
      --checkpoint /content/qwen4_bf16 --eval-ids /content/work/eval_ids.npy \\
      --ref-dir /content/work/ref_logits --eval-windows 20 --eval-len 512

  # 2) Evaluate any LNORD .yq4 profile against cached BF16 reference logits:
  python -X utf8 eval_qwen4_quality.py --mode eval \\
      --yq4 /content/out/qwen4_p3_lnord3.yq4 --ple /content/out/qwen4.ple8 \\
      --eval-ids /content/work/eval_ids.npy --ref-dir /content/work/ref_logits \\
      --engine-sim --out-json /content/out/eval_p3_lnord3.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if __package__:
    from . import lnord_codec as _lcodec
    from . import qwen4_lnord_convert as _q4conv
else:
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import lnord_codec as _lcodec
    import qwen4_lnord_convert as _q4conv

DT_TO_K, SIGN_SEED = _lcodec.DT_TO_K, _lcodec.SIGN_SEED
PleSidecarReader, Yqk4Reader = _lcodec.PleSidecarReader, _lcodec.Yqk4Reader
build_lut8_and_gamma, decode_block, fwht512_rows = _lcodec.build_lut8_and_gamma, _lcodec.decode_block, _lcodec.fwht512_rows
sign_vectors, unpack_lno_to_sym, unpack_row_words = _lcodec.sign_vectors, _lcodec.unpack_lno_to_sym, _lcodec.unpack_row_words

PREFIX, LocalSafetensorsCheckpoint = _q4conv.PREFIX, _q4conv.LocalSafetensorsCheckpoint
apply_partial_rope, build_calibration_windows = _q4conv.apply_partial_rope, _q4conv.build_calibration_windows
compute_rope_cos_sin, forward_layer_and_collect_hessians = _q4conv.compute_rope_cos_sin, _q4conv.forward_layer_and_collect_hessians
gather_ple_embeddings_for_windows, gdn_chunk_forward = _q4conv.gather_ple_embeddings_for_windows, _q4conv.gdn_chunk_forward
l2norm, load_tokenizer_any = _q4conv.l2norm, _q4conv.load_tokenizer_any
rms_norm_1plus, rms_norm_gated, _load_layer_bf16 = _q4conv.rms_norm_1plus, _q4conv.rms_norm_gated, _q4conv._load_layer_bf16


# ============================================================================
# 1. Exact Logit Metrics (KL(P_ref || P_quant), Top-1, Top-5, PPL)
# ============================================================================
def compute_window_metrics(
    ref_logits: torch.Tensor,     # [T, V] float32
    quant_logits: torch.Tensor,   # [T, V] float32
    token_ids: np.ndarray,        # [T] int32
) -> dict[str, Any]:
    """Compute exact full-vocabulary KL(P_ref || P_quant), Top-1/Top-5 agreement, and next-token NLL."""
    T = ref_logits.shape[0]
    ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
    q_lp = F.log_softmax(quant_logits.float(), dim=-1)
    ref_p = ref_lp.exp()

    # KL(P_ref || P_quant) = sum_v P_ref(v) * (log P_ref(v) - log P_quant(v))
    kl_pos = (ref_p * (ref_lp - q_lp)).sum(dim=-1).clamp_min(0.0)  # [T]

    ref_top1 = ref_logits.argmax(dim=-1)
    q_top1 = quant_logits.argmax(dim=-1)
    top1_hits = (ref_top1 == q_top1).float()

    q_top5 = torch.topk(quant_logits, k=min(5, quant_logits.shape[-1]), dim=-1).indices
    top5_hits = (q_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).float()

    # Causal next-token NLL (positions 0..T-2 predicting tokens 1..T-1)
    targets = torch.from_numpy(token_ids[1:].astype(np.int64)).to(ref_logits.device)
    ref_nll = -ref_lp[:-1].gather(1, targets.unsqueeze(1)).squeeze(1)
    q_nll = -q_lp[:-1].gather(1, targets.unsqueeze(1)).squeeze(1)

    return {
        "kl_vals": kl_pos.cpu().numpy(),
        "top1_mean": float(top1_hits.mean().item()),
        "top5_mean": float(top5_hits.mean().item()),
        "ref_nll_sum": float(ref_nll.sum().item()),
        "quant_nll_sum": float(q_nll.sum().item()),
        "n_nll": int(T - 1),
    }


def summarize_metrics(win_results: list[dict[str, Any]], domains: list[str] | None = None) -> dict[str, Any]:
    all_kl = np.concatenate([r["kl_vals"] for r in win_results])
    top1 = float(np.mean([r["top1_mean"] for r in win_results]))
    top5 = float(np.mean([r["top5_mean"] for r in win_results]))
    ref_nll = sum(r["ref_nll_sum"] for r in win_results) / max(1, sum(r["n_nll"] for r in win_results))
    q_nll = sum(r["quant_nll_sum"] for r in win_results) / max(1, sum(r["n_nll"] for r in win_results))
    ref_ppl = float(math.exp(min(ref_nll, 80.0)))
    q_ppl = float(math.exp(min(q_nll, 80.0)))

    out: dict[str, Any] = {
        "windows": len(win_results),
        "positions": int(all_kl.size),
        "kl_mean": round(float(all_kl.mean()), 6),
        "kl_median": round(float(np.median(all_kl)), 6),
        "kl_p95": round(float(np.percentile(all_kl, 95)), 6),
        "kl_max": round(float(all_kl.max()), 6),
        "top1_agreement_pct": round(100.0 * top1, 3),
        "top5_agreement_pct": round(100.0 * top5, 3),
        "ppl_ref": round(ref_ppl, 4),
        "ppl_quant": round(q_ppl, 4),
        "ppl_delta": round(q_ppl - ref_ppl, 4),
        "ppl_rel_delta_pct": round(100.0 * (q_ppl - ref_ppl) / max(ref_ppl, 1e-12), 4),
    }

    if domains is not None:
        by_dom: dict[str, list[dict[str, Any]]] = {}
        for d, r in zip(domains, win_results):
            by_dom.setdefault(d, []).append(r)
        out["by_domain"] = {}
        for d, rs in by_dom.items():
            dk = np.concatenate([r["kl_vals"] for r in rs])
            rn = sum(r["ref_nll_sum"] for r in rs) / max(1, sum(r["n_nll"] for r in rs))
            qn = sum(r["quant_nll_sum"] for r in rs) / max(1, sum(r["n_nll"] for r in rs))
            out["by_domain"][d] = {
                "windows": len(rs),
                "kl_mean": round(float(dk.mean()), 6),
                "top1_pct": round(100.0 * float(np.mean([r["top1_mean"] for r in rs])), 3),
                "ppl_ref": round(math.exp(min(rn, 80.0)), 4),
                "ppl_quant": round(math.exp(min(qn, 80.0)), 4),
            }
    return out


# ============================================================================
# 2. BF16 Reference Forward -> Streamed FP16 Logit Cache
# ============================================================================
@torch.no_grad()
def run_bf16_reference(
    ckpt: LocalSafetensorsCheckpoint,
    eval_ids: np.ndarray,   # [W, T]
    ref_dir: Path,
    device: str = "cuda",
    batch_win: int = 4,
    say=print,
) -> dict[str, Any]:
    """Run exact BF16 forward layer-by-layer on `eval_ids` and cache FP16 logits to `ref_dir`."""
    t0 = time.perf_counter()
    ref_dir.mkdir(parents=True, exist_ok=True)
    tc = ckpt.config
    W, T = eval_ids.shape
    NL = int(tc["num_hidden_layers"])
    H = int(tc["hidden_size"])
    V = int(tc["vocab_size"])
    hc = int(tc["hc_count"])
    eos = int(tc.get("eos_token_id", 248044))
    ple_layer = int(tc["ple_layer_ids"][0]) - 1 if tc.get("ple_layer_ids") else -1

    emb_w = ckpt.get(PREFIX + "embed_tokens.weight")
    bank = F.embedding(torch.from_numpy(eval_ids.astype(np.int64)), emb_w).repeat(1, 1, hc).contiguous()
    del emb_w

    ple_emb_bank = gather_ple_embeddings_for_windows(ckpt, ple_layer, eval_ids, eos=eos, say=say) if ple_layer >= 0 else None
    for L in range(NL):
        state = _load_layer_bf16(ckpt, L, tc, has_ple=(L == ple_layer))
        forward_layer_and_collect_hessians(
            L, state, bank, tc,
            ple_emb_bank=ple_emb_bank if L == ple_layer else None,
            device=device, batch_win=batch_win, collect_hessians=False,
        )
        if L == ple_layer:
            del ple_emb_bank
            ple_emb_bank = None
        del state
        if (L + 1) % max(1, NL // 4) == 0 or (L + 1) == NL:
            say(f"  [ref BF16] layer {L + 1}/{NL} ({time.perf_counter() - t0:.1f}s)")

    # Final HC + LM Head -> stream fp16 logits to memmap file
    fnorm = ckpt.get(PREFIX + "hyper_connection_mixer.hc_norm.weight").to(device=device, dtype=torch.bfloat16)
    fdown = ckpt.get(PREFIX + "hyper_connection_mixer.input_mix_weight_down.weight").to(device=device, dtype=torch.bfloat16)
    fup = ckpt.get(PREFIX + "hyper_connection_mixer.input_mix_weight_up.weight").to(device=device, dtype=torch.bfloat16)
    lm_head = ckpt.get("lm_head.weight").to(device=device, dtype=torch.bfloat16)

    logits_path = ref_dir / "ref_logits.fp16.bin"
    mm = np.memmap(logits_path, dtype=np.float16, mode="w+", shape=(W, T, V))
    nll_sum = 0.0
    n_nll = 0
    for w in range(W):
        xH = bank[w : w + 1].to(device=device, dtype=torch.bfloat16)
        Hn = rms_norm_1plus(xH, fnorm, float(tc["rms_norm_eps"]), group_size=H)
        lo = F.silu(F.linear(Hn, fdown) / float(hc))
        gate = torch.sigmoid(F.linear(lo, fup)).unflatten(-1, (hc, H))
        xf = (gate * Hn.unflatten(-1, (hc, H))).mean(dim=-2)  # [1, T, H]
        lg = F.linear(xf, lm_head)[0].float()                 # [T, V]
        mm[w] = lg.to(torch.float16).cpu().numpy()
        lp = F.log_softmax(lg[:-1], dim=-1)
        tg = torch.from_numpy(eval_ids[w, 1:].astype(np.int64)).to(device)
        nll_sum += float((-lp.gather(1, tg.unsqueeze(1))).sum().item())
        n_nll += T - 1
    mm.flush()
    del mm, bank, fnorm, fdown, fup, lm_head
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    ref_ppl = math.exp(min(nll_sum / max(1, n_nll), 80.0))
    meta = {
        "W": W, "T": T, "V": V, "ref_ppl": round(ref_ppl, 4),
        "seconds": round(time.perf_counter() - t0, 1),
        "source": ckpt.source_name(),
    }
    (ref_dir / "ref_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    say(f"[ref BF16] saved {logits_path} ({logits_path.stat().st_size / (1024**3):.3f} GiB), PPL={ref_ppl:.4f} ({meta['seconds']}s)")
    return meta


# ============================================================================
# 3. Quantized LNORD `.yq4` + `.ple8`/`.ple4` Forward & Evaluation
# ============================================================================
def _a8_quantize_rotated(xr: torch.Tensor) -> torch.Tensor:
    """Apply `q4_moe_lnord.cu::lno_wa8_tail` group-512 INT8 activation quantization in rotated space."""
    orig = xr.shape
    C = orig[-1]
    G = C // 512
    # Exact match: round to fp16, compute amax per 512, quantize to [-127, 127], dequantize back to fp32
    xh = xr.float().to(torch.float16).float().reshape(-1, G, 512)
    alpha = xh.abs().amax(dim=-1, keepdim=True) / 127.0
    inv = torch.where(alpha > 0, 1.0 / alpha, torch.zeros_like(alpha))
    q = torch.clamp(torch.round(xh * inv), -127.0, 127.0)
    return (q * alpha).reshape(orig)


def _a8_quantize_input(x: torch.Tensor, si: torch.Tensor) -> torch.Tensor:
    """Apply `q4_moe_lnord.cu::lno_wa8_tail` group-512 INT8 input quantization in rotated H512 space."""
    xr = fwht512_rows(x.float(), si, inverse=False)
    xr_q = _a8_quantize_rotated(xr)
    return fwht512_rows(xr_q, si, inverse=True)


def _linear_lnord_sim(
    x: torch.Tensor,
    W_dec: torch.Tensor,
    engine_sim: bool,
    seed: int = SIGN_SEED,
    si_cache: dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Linear layer `x @ W_dec^T`, optionally simulating A8 group-512 rotated input quantization."""
    if not engine_sim or W_dec.shape[1] % 512 != 0:
        return F.linear(x.float(), W_dec.float()).to(x.dtype)
    C = W_dec.shape[1]
    if si_cache is not None and C in si_cache:
        si = si_cache[C]
    else:
        si = torch.from_numpy(sign_vectors(C, 0, seed=seed)[0]).to(x.device)
        if si_cache is not None:
            si_cache[C] = si
    x_q = _a8_quantize_input(x, si)
    return F.linear(x_q, W_dec.float()).to(x.dtype)


def _rms_norm_folded(x: torch.Tensor, w_folded: torch.Tensor, eps: float = 1e-6, group_size: int | None = None) -> torch.Tensor:
    """RMSNorm where `(1.0 + w)` has already been pre-folded in `.yq4`."""
    orig = x.dtype
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    return (out * w_folded.float()).to(orig)


@torch.no_grad()
def evaluate_yq4(
    yq4_path: Path,
    ple_path: Path | None,
    eval_ids: np.ndarray,
    ref_dir: Path | None,
    engine_sim: bool = True,
    device: str = "cuda",
    batch_win: int = 4,
    dump_logits_dir: Path | None = None,
    extra_ref_dirs: dict[str, Path] | None = None,
    say=print,
) -> dict[str, Any]:
    """Run layer-by-layer quantized forward on `yq4_path` (LNORD or NVFP4) and compute KL / Top-1 / Top-5 / PPL."""
    t0 = time.perf_counter()
    c = Yqk4Reader(yq4_path)
    meta = c.meta
    W, T = eval_ids.shape
    NL = int(meta["num_layers"])
    H = int(meta["hidden_size"])
    V = int(meta["vocab_size"])
    hc = int(meta["hc_count"])
    eps = float(meta["rms_norm_eps"])
    ple_layer = int(meta["ple_layer"])
    ltypes = meta["layer_types"]
    seed = int(meta.get("lnord", {}).get("sign_seed", SIGN_SEED))

    is_lnord_moe = c.has("L0.moe.w13.lno")
    sh_interleaved = meta.get("lnord", {}).get("sh_gu_layout") != "contiguous_gate_up"
    moe_interleaved = (not is_lnord_moe) or (meta.get("lnord", {}).get("moe_w13_layout") != "contiguous_gate_up")

    # Decode embed_tokens ONLY for unique token IDs in eval_ids (instant & tiny RAM!)
    uniq_ids, inv_idx = np.unique(eval_ids.reshape(-1), return_inverse=True)
    if c.has("embed.row"):
        K_emb = int(c.array("embed.meta_k", np.uint8)[0])
        sc_all = c.array("embed.sc", "<u2")
        lut_emb = torch.from_numpy(c.get_lut_u16(K_emb).view("<f2").astype(np.float32).reshape(-1, 2)).to(device)
        ks = H // 256
        wps = 4 * K_emb
        rw_all = c.array("embed.row", "<u4").reshape(V, ks, wps)
        rw_sub = np.ascontiguousarray(rw_all[uniq_ids])
        sym_sub = torch.from_numpy(unpack_row_words(rw_sub, K_emb).astype(np.int64)).to(device)
        sc_sub = torch.from_numpy(sc_all[uniq_ids].view("<f2").astype(np.float32)).to(device)
        M_sub = torch.empty((len(uniq_ids), H), dtype=torch.float32, device=device)
        for bi in range(ks):
            M_sub[:, bi * 256 : (bi + 1) * 256] = decode_block(sym_sub[:, bi * 128 : (bi + 1) * 128], lut_emb, sc_sub, K_emb)
        si_emb = torch.from_numpy(sign_vectors(H, 0, seed=seed)[0]).to(device)
        emb_sub = fwht512_rows(M_sub, si_emb, inverse=True).cpu()
    elif c.has("embed.q"):
        q_all = c.array("embed.q", np.int8).reshape(V, H // 32, 32)
        s_all = c.array("embed.s", "<f2").reshape(V, H // 32, 1)
        emb_sub = torch.from_numpy((q_all[uniq_ids].astype(np.float32) * s_all[uniq_ids].astype(np.float32)).reshape(len(uniq_ids), H))
    else:
        emb_all = c.decode_linear("embed", has_rot_out=False, engine_table=False, device="cpu")
        emb_sub = emb_all[torch.from_numpy(uniq_ids.astype(np.int64))]
    bank = emb_sub[torch.from_numpy(inv_idx)].reshape(W, T, H).repeat(1, 1, hc).to(torch.bfloat16).contiguous()
    del emb_sub

    moe_sim = engine_sim and is_lnord_moe
    dense_sim = engine_sim and c.has("L0.sh.gu.lno")
    head_sim = engine_sim and c.has("lm_head.lno")
    si_cache: dict[int, torch.Tensor] = {}
    if moe_sim:
        si_cache[H] = torch.from_numpy(sign_vectors(H, 0, seed=seed)[0]).to(device)
        I_dim = int(meta["moe_intermediate"])
        if I_dim % 512 == 0:
            si_cache[I_dim] = torch.from_numpy(sign_vectors(I_dim, 0, seed=seed)[0]).to(device)

    ple_reader = PleSidecarReader(ple_path) if (ple_layer >= 0 and ple_path is not None) else None
    pos = torch.arange(T, device=device)[None]
    cos, sin = compute_rope_cos_sin(pos, rotary_dim=int(meta["rotary_dim"]), rope_theta=float(meta["rope_theta"]), device=device)

    for L in range(NL):
        op = f"L{L}."
        is_qsa = int(ltypes[L]) == 1

        # Decode layer dense & HC weights onto GPU
        attn_hc_n = c.get_f32(op + "attn_hc.norm", device)
        attn_hc_d = c.decode_linear(op + "attn_hc.down", False, dense_sim, device)
        attn_hc_u = c.decode_linear(op + "attn_hc.up", False, dense_sim, device)
        attn_hc_i = c.get_bf16(op + "attn_hc.inj", device).float()

        mlp_hc_n = c.get_f32(op + "mlp_hc.norm", device)
        mlp_hc_d = c.decode_linear(op + "mlp_hc.down", False, dense_sim, device)
        mlp_hc_u = c.decode_linear(op + "mlp_hc.up", False, dense_sim, device)
        mlp_hc_i = c.get_bf16(op + "mlp_hc.inj", device).float()

        if L == ple_layer:
            ple_k = c.decode_linear(op + "ple.key_proj", True, dense_sim, device)
            ple_v = c.decode_linear(op + "ple.val_proj", True, dense_sim, device)
            ple_nk = c.get_f32(op + "ple.norm_key", device)
            ple_nq = c.get_f32(op + "ple.norm_query", device)
            ple_nc = c.get_f32(op + "ple.norm_conv", device)
            ple_cv = c.get_f32(op + "ple.conv1d", device).unsqueeze(1)

        if not is_qsa:
            gdn_qkvz = c.decode_linear(op + "gdn.qkvz", True, dense_sim, device)
            gdn_ab = c.get_bf16(op + "gdn.ab", device).float()
            gdn_out = c.decode_linear(op + "gdn.out", True, dense_sim, device)
            gdn_cv = c.get_f32(op + "gdn.conv1d", device).unsqueeze(1)
            gdn_A = c.get_f32(op + "gdn.A_log", device)
            gdn_dt = c.get_f32(op + "gdn.dt_bias", device)
            gdn_nm = c.get_f32(op + "gdn.norm", device)
        else:
            nh, nkv, hd = int(meta["num_q_heads"]), int(meta["num_kv_heads"]), int(meta["head_dim"])
            if c.has(op + "qsa.qkv.lno") or c.has(op + "qsa.qkv.q") or c.has(op + "qsa.qkv.w") or c.has(op + "qsa.qkv.m") or c.has(op + "qsa.qkv"):
                qsa_qkv = c.decode_linear(op + "qsa.qkv", True, dense_sim, device)
            else:
                qsa_qkv = c.decode_linear(op + "qsa.qkv_idx", False, dense_sim, device)[: nh * 2 * hd + 2 * nkv * hd]
            qsa_o = c.decode_linear(op + "qsa.o", True, dense_sim, device)
            qsa_qn = c.get_f32(op + "qsa.q_norm", device)
            qsa_kn = c.get_f32(op + "qsa.k_norm", device)

        router_w = c.get_bf16(op + "moe.router", device).float()
        sh_gu = c.decode_linear(op + "sh.gu", True, dense_sim, device)
        sh_dn = c.decode_linear(op + "sh.down", True, dense_sim, device)
        sh_gt = c.get_f32(op + "sh.gate", device).unsqueeze(0)

        # Fast GPU batch-decode of all 256 experts (~100 ms/layer, ~3.0 GiB FP32 VRAM!)
        w13_all = c.decode_all_experts(op + "moe.w13", has_rot_out=True, engine_table=moe_sim, device=device)
        w2_all = c.decode_all_experts(op + "moe.w2", has_rot_out=True, engine_table=moe_sim, device=device)

        for w0 in range(0, W, batch_win):
            w1 = min(W, w0 + batch_win)
            B = w1 - w0
            xH = bank[w0:w1].to(device=device, dtype=torch.float32)

            if L == ple_layer and ple_reader is not None:
                e_list = []
                for wi in range(w0, w1):
                    rids, _ = ple_reader.hash_ids(eval_ids[wi].tolist())
                    e_list.append(ple_reader.lookup(rids, device=device))
                e_ple = torch.cat(e_list, dim=0)  # [B, T, H]
                K_p = _rms_norm_folded(_linear_lnord_sim(e_ple, ple_k, dense_sim, seed, si_cache), ple_nk, eps, H).unflatten(-1, (hc, H))
                V_p = _linear_lnord_sim(e_ple, ple_v, dense_sim, seed, si_cache)
                Q_p = _rms_norm_folded(xH, ple_nq, eps, H).unflatten(-1, (hc, H))
                s = (K_p * Q_p).sum(dim=-1, keepdim=True) / math.sqrt(H)
                g_p = torch.sigmoid(s.abs().clamp_min(1e-6).sqrt() * s.sign())
                gv = (g_p * V_p.unsqueeze(-2)).flatten(-2)
                gvn = _rms_norm_folded(gv, ple_nc, eps, H)
                dil = int(meta.get("ple_conv_dilation", 3))
                ck = int(meta.get("ple_conv_k", 4))
                c_out = F.silu(F.conv1d(F.pad(gvn.transpose(1, 2), ((ck - 1) * dil, 0)), ple_cv, groups=hc * H, dilation=dil)).transpose(1, 2)
                xH = xH + gv + c_out

            # Attn HC pre
            Hn = _rms_norm_folded(xH, attn_hc_n, eps, H)
            lo = F.silu(F.linear(Hn, attn_hc_d) / float(hc))
            gate_hc = torch.sigmoid(F.linear(lo, attn_hc_u)).unflatten(-1, (hc, H))
            x_in = (gate_hc * Hn.unflatten(-1, (hc, H))).mean(dim=-2)
            inj = 2.0 * torch.sigmoid(F.linear(Hn, attn_hc_i) / float(hc))

            if not is_qsa:
                kh, vh = int(meta["linear_k_heads"]), int(meta["linear_v_heads"])
                kd = int(meta["linear_head_dim"])
                conv_dim = 2 * kh * kd + vh * kd
                qkvz = _linear_lnord_sim(x_in, gdn_qkvz, dense_sim, seed, si_cache)
                qkv, z = torch.split(qkvz, [conv_dim, vh * kd], dim=-1)
                ab = F.linear(x_in, gdn_ab)
                a, b = torch.split(ab, [vh, vh], dim=-1)
                ck = int(meta["linear_conv_k"])
                mixed = F.silu(F.conv1d(F.pad(qkv.transpose(1, 2), (ck - 1, 0)), gdn_cv, groups=conv_dim)).transpose(1, 2)
                qg, kg, vg = torch.split(mixed, [kh * kd, kh * kd, vh * kd], dim=-1)
                rep = vh // kh
                qg = l2norm(qg.reshape(B, T, kh, kd).repeat_interleave(rep, dim=2), eps) * (kd ** -0.5)
                kg = l2norm(kg.reshape(B, T, kh, kd).repeat_interleave(rep, dim=2), eps)
                vg = vg.reshape(B, T, vh, kd)
                beta = torch.sigmoid(b)
                g_dec = -gdn_A.exp() * F.softplus(a + gdn_dt)
                core = gdn_chunk_forward(qg, kg, vg, beta, g_dec, chunk_size=min(64, T))
                core = rms_norm_gated(core.reshape(-1, kd), z.reshape(-1, kd), gdn_nm, eps, act="sigmoid").reshape(B, T, vh * kd)
                y_attn = _linear_lnord_sim(core, gdn_out, dense_sim, seed, si_cache)
            else:
                nh, nkv, hd = int(meta["num_q_heads"]), int(meta["num_kv_heads"]), int(meta["head_dim"])
                qkv = _linear_lnord_sim(x_in, qsa_qkv, dense_sim, seed, si_cache)
                qg, kk, vv = torch.split(qkv, [nh * 2 * hd, nkv * hd, nkv * hd], dim=-1)
                qq, g_att = torch.chunk(qg.reshape(B, T, nh, 2 * hd), 2, dim=-1)
                g_att = g_att.reshape(B, T, nh * hd)
                qq = apply_partial_rope(_rms_norm_folded(qq, qsa_qn, eps).transpose(1, 2), cos, sin, 1)
                kk = apply_partial_rope(_rms_norm_folded(kk.reshape(B, T, nkv, hd), qsa_kn, eps).transpose(1, 2), cos, sin, 1)
                vv = vv.reshape(B, T, nkv, hd).transpose(1, 2)
                a_out = F.scaled_dot_product_attention(qq, kk.repeat_interleave(nh // nkv, dim=1), vv.repeat_interleave(nh // nkv, dim=1), is_causal=True)
                a_out = a_out.transpose(1, 2).reshape(B, T, nh * hd) * torch.sigmoid(g_att)
                y_attn = _linear_lnord_sim(a_out, qsa_o, dense_sim, seed, si_cache)

            xH = xH + (y_attn.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)

            # MLP HC pre + MoE
            Hn = _rms_norm_folded(xH, mlp_hc_n, eps, H)
            lo = F.silu(F.linear(Hn, mlp_hc_d) / float(hc))
            gate_hc = torch.sigmoid(F.linear(lo, mlp_hc_u)).unflatten(-1, (hc, H))
            x_mlp = (gate_hc * Hn.unflatten(-1, (hc, H))).mean(dim=-2)
            inj = 2.0 * torch.sigmoid(F.linear(Hn, mlp_hc_i) / float(hc))

            xf = x_mlp.reshape(-1, H)
            s_gu = _linear_lnord_sim(xf, sh_gu, dense_sim, seed, si_cache)
            if sh_interleaved:
                sg, su = s_gu[..., 0::2], s_gu[..., 1::2]
            else:
                sg, su = s_gu.chunk(2, dim=-1)
            y_sh = torch.sigmoid(F.linear(xf, sh_gt)) * _linear_lnord_sim(F.silu(sg) * su, sh_dn, dense_sim, seed, si_cache)

            r_probs = F.softmax(F.linear(xf, router_w), dim=-1)
            top_w, top_e = torch.topk(r_probs, int(meta["top_k"]), dim=-1)
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
            routed = torch.zeros_like(xf)

            # Pre-quantize xf ONCE for all experts when moe_sim is active (exact same result, 256x fewer FWHTs!)
            xf_moe = _a8_quantize_input(xf, si_cache[H]) if moe_sim else xf
            for e in torch.unique(top_e).tolist():
                tok_idx, k_pos = torch.where(top_e == e)
                gu = F.linear(xf_moe[tok_idx], w13_all[e])
                if moe_interleaved:
                    ge, ue = gu[..., 0::2], gu[..., 1::2]
                else:
                    ge, ue = gu.chunk(2, dim=-1)
                act = F.silu(ge) * ue
                ye = _linear_lnord_sim(act, w2_all[e], moe_sim, seed, si_cache)
                routed.index_add_(0, tok_idx, ye * top_w[tok_idx, k_pos].unsqueeze(-1))

            y_mlp = (routed + y_sh).reshape(B, T, H)
            xH = xH + (y_mlp.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
            bank[w0:w1].copy_(xH.to(torch.bfloat16).cpu())

        del w13_all, w2_all
        if device == "cuda":
            torch.cuda.empty_cache()
        if (L + 1) % max(1, NL // 4) == 0 or (L + 1) == NL:
            say(f"  [eval {yq4_path.name}] layer {L + 1}/{NL} ({time.perf_counter() - t0:.1f}s)")

    # Final HC + LM Head
    fnorm = c.get_f32("final_hc.norm", device)
    fdown = c.decode_linear("final_hc.down", False, dense_sim, device)
    fup = c.decode_linear("final_hc.up", False, dense_sim, device)
    lm_head = c.decode_linear("lm_head", False, head_sim, device)

    ref_mm = np.memmap(ref_dir / "ref_logits.fp16.bin", dtype=np.float16, mode="r", shape=(W, T, V)) if ref_dir is not None else None
    extra_mms: dict[str, np.memmap] = {}
    if extra_ref_dirs:
        for rname, rdir in extra_ref_dirs.items():
            rp = Path(rdir) / "ref_logits.fp16.bin"
            if rp.is_file():
                extra_mms[rname] = np.memmap(rp, dtype=np.float16, mode="r", shape=(W, T, V))

    dump_mm = None
    if dump_logits_dir is not None:
        dump_logits_dir = Path(dump_logits_dir)
        dump_logits_dir.mkdir(parents=True, exist_ok=True)
        dump_mm = np.memmap(dump_logits_dir / "ref_logits.fp16.bin", dtype=np.float16, mode="w+", shape=(W, T, V))

    domains = [["en", "ja", "code", "math"][w % 4] for w in range(W)]
    win_res = []
    extra_win_res: dict[str, list[dict[str, Any]]] = {k: [] for k in extra_mms}
    q_nll_sum = 0.0
    n_nll = 0
    dom_nll: dict[str, list[float]] = {}
    for w in range(W):
        xH = bank[w : w + 1].to(device=device, dtype=torch.float32)
        Hn = _rms_norm_folded(xH, fnorm, eps, H)
        lo = F.silu(F.linear(Hn, fdown) / float(hc))
        gate = torch.sigmoid(F.linear(lo, fup)).unflatten(-1, (hc, H))
        xf = (gate * Hn.unflatten(-1, (hc, H))).mean(dim=-2)  # [1, T, H]
        q_lg = _linear_lnord_sim(xf, lm_head, head_sim, seed, si_cache)[0].float()  # [T, V]
        if dump_mm is not None:
            dump_mm[w] = q_lg.to(torch.float16).cpu().numpy()
        lp = F.log_softmax(q_lg[:-1], dim=-1)
        tg = torch.from_numpy(eval_ids[w, 1:].astype(np.int64)).to(device)
        w_nll = float((-lp.gather(1, tg.unsqueeze(1))).sum().item())
        q_nll_sum += w_nll
        n_nll += T - 1
        d = domains[w]
        dom_nll.setdefault(d, [0.0, 0.0])
        dom_nll[d][0] += w_nll
        dom_nll[d][1] += T - 1

        if ref_mm is not None:
            r_lg = torch.from_numpy(np.array(ref_mm[w], dtype=np.float32)).to(device)
            win_res.append(compute_window_metrics(r_lg, q_lg, eval_ids[w]))
        for rname, emm in extra_mms.items():
            er_lg = torch.from_numpy(np.array(emm[w], dtype=np.float32)).to(device)
            extra_win_res[rname].append(compute_window_metrics(er_lg, q_lg, eval_ids[w]))

    if dump_mm is not None:
        dump_mm.flush()
        del dump_mm
        (dump_logits_dir / "ref_meta.json").write_text(json.dumps({
            "W": W, "T": T, "V": V, "source": yq4_path.name,
            "ple": ple_path.name if ple_path else None,
            "ref_ppl": round(math.exp(min(q_nll_sum / max(1, n_nll), 80.0)), 4),
        }, indent=2) + "\n", encoding="utf-8")

    if ple_reader is not None:
        ple_reader.close()
    del ref_mm, extra_mms, lm_head, fnorm, fdown, fup, bank
    c.close()
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    if win_res:
        report = summarize_metrics(win_res, domains=domains)
    else:
        report = {
            "windows": W,
            "positions": W * T,
            "ppl_quant": round(math.exp(min(q_nll_sum / max(1, n_nll), 80.0)), 4),
            "by_domain": {
                d: {"windows": int(cnt // max(1, T - 1)), "ppl_quant": round(math.exp(min(s / max(1, cnt), 80.0)), 4)}
                for d, (s, cnt) in dom_nll.items()
            },
        }
    if extra_win_res:
        report["vs_extra_refs"] = {
            rname: summarize_metrics(wlist, domains=domains)
            for rname, wlist in extra_win_res.items()
        }
    report["yq4"] = yq4_path.name
    report["ple"] = ple_path.name if ple_path else None
    report["engine_sim"] = bool(engine_sim)
    report["moe_sim"] = bool(moe_sim)
    report["dense_sim"] = bool(dense_sim)
    report["head_sim"] = bool(head_sim)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    say(f"[eval] {yq4_path.name} + {report['ple']} (engine_sim={engine_sim}): " + json.dumps({k: v for k, v in report.items() if k not in ("by_domain", "vs_extra_refs")}))
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B 20-Window KL / Top-1 / PPL Quality Evaluator")
    ap.add_argument("--mode", choices=["ref", "eval", "both"], required=True)
    ap.add_argument("--checkpoint", type=str, default=None, help="BF16 reference checkpoint dir")
    ap.add_argument("--yq4", type=str, default=None, help="Converted LNORD .yq4 path")
    ap.add_argument("--ple", type=str, default=None, help="PLE sidecar path (.ple8 or .ple4)")
    ap.add_argument("--eval-ids", type=str, required=True, help="Path to eval_ids.npy (created if missing)")
    ap.add_argument("--ref-dir", type=str, required=True, help="Directory for cached BF16 ref logits")
    ap.add_argument("--eval-windows", type=int, default=20, help="Number of evaluation windows (default 20)")
    ap.add_argument("--eval-len", type=int, default=512, help="Tokens per evaluation window (default 512)")
    ap.add_argument("--batch-windows", type=int, default=4)
    ap.add_argument("--engine-sim", action="store_true", help="Simulate INT8-LUT + A8 group-512 runtime quantization")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--synthetic-eval", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    eval_ids_path = Path(args.eval_ids)
    ref_dir = Path(args.ref_dir)

    if eval_ids_path.is_file():
        eval_ids = np.load(eval_ids_path).astype(np.int32)
    else:
        eval_ids_path.parent.mkdir(parents=True, exist_ok=True)
        tok = None
        if not args.synthetic_eval and args.checkpoint:
            try:
                tok = load_tokenizer_any(Path(args.checkpoint))
            except Exception:
                pass
        vocab = 248320
        if args.checkpoint:
            cfg = json.loads((Path(args.checkpoint) / "config.json").read_text(encoding="utf-8"))
            vocab = int(cfg.get("text_config", cfg)["vocab_size"])
        eval_ids = build_calibration_windows(
            args.eval_windows, args.eval_len, tokenizer=tok, vocab_size=vocab,
            use_hf_datasets=not args.offline, split="eval",
        )
        np.save(eval_ids_path, eval_ids)

    if args.mode in ("ref", "both"):
        assert args.checkpoint, "--checkpoint required for --mode ref/both"
        ckpt = LocalSafetensorsCheckpoint(Path(args.checkpoint))
        run_bf16_reference(ckpt, eval_ids, ref_dir, device=device, batch_win=args.batch_windows)

    if args.mode in ("eval", "both"):
        assert args.yq4, "--yq4 required for --mode eval/both"
        rep = evaluate_yq4(
            Path(args.yq4), Path(args.ple) if args.ple else None, eval_ids,
            ref_dir if (ref_dir / "ref_logits.fp16.bin").is_file() else None,
            engine_sim=args.engine_sim, device=device, batch_win=args.batch_windows,
        )
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote quality report: {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
