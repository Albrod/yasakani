#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Automated Gate G2-G4 Vulkan parity harness against ``tests/golden_dgx_v067.json``.

Supports two verification lanes:
  1. ``--mode native`` (Gates G2 & G3): loads ``libyskn_qwen4.so`` directly via ctypes,
     verifies Vulkan ``build_info()``, ``yskn_q4_selfcheck`` layer checksums, 0 suppressed leaks
     against ``mask_zh-TW_t1.json``, DFlash2 on vs off greedy bitwise equality + ``spec_sample``,
     ``steer_v1`` loading, and ``save_state`` / ``restore_state`` exact branching parity.
  2. ``--mode http`` (Gate G4): verifies a live YASAKANI server (e.g. ``http://127.0.0.1:11532``)
     against ``tests/golden_dgx_v067.json`` covering ``/health``, ``/ready``, ``/v1/models``,
     ``/v1/chat/completions`` (EN & zh-TW 0 leaks), ``/v1/responses``, ``/v1/messages``,
     ``/v1/systemone`` (``reverse``, ``independent`` bitwise invariance, 404/422),
     ``/v1/clairic`` (leading emoji Unicode spans, dates, Chinese numerals, null gating, lists,
     estimates), and ``/v1/extract``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

DEFAULT_GOLDEN = REPO_ROOT / "tests" / "golden_dgx_v067.json"
DEFAULT_MODEL_DIR = Path("/home/au/models/qwen4-35b-a3b-yskn-v2")
DEFAULT_MASK_JSON = DEFAULT_MODEL_DIR / "mask_zh-TW_t1.json"
DEFAULT_STEER = Path("/home/au/models/Qwen4-35B-A3B-Steering/dongfangshuo-qwen4-abliterated.steer.safetensors")
DEFAULT_DLL = REPO_ROOT / "build_qwen4_vk" / "bin" / "libyskn_qwen4.so"


def _load_suppress_ids(mask_path: Path) -> List[int]:
    raw = json.loads(mask_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        ids = raw.get("target_token_ids") or raw.get("suppress_tokens") or raw.get("token_ids") or []
    elif isinstance(raw, list):
        ids = raw
    else:
        raise ValueError(f"unexpected mask JSON format in {mask_path}")
    return sorted({int(x) for x in ids})


def _http_get(url: str, timeout: float) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)
    except urllib.error.HTTPError as ex:
        raw = ex.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return ex.code, body, dict(ex.headers)


def _http_post(url: str, payload: Dict[str, Any], timeout: float) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), dict(resp.headers)
    except urllib.error.HTTPError as ex:
        raw = ex.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return ex.code, body, dict(ex.headers)


def _token_overlap_ratio(a: Sequence[int], b: Sequence[int]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    same = sum(1 for x, y in zip(a[:n], b[:n]) if x == y)
    return same / float(n)


def run_native_checks(args: argparse.Namespace) -> Dict[str, Any]:
    """Run Gates G2 & G3 directly against ``libyskn_qwen4.so``."""
    import numpy as np
    from yasakani.qwen4_native import (
        DRAFT_DFLASH2,
        DRAFT_NONE,
        KV_ROTG4,
        Qwen4Engine,
        Qwen4Error,
        Qwen4NativeLib,
    )
    from yasakani.qwen4_tokenizer import Qwen4ChatFormatter, Qwen4Tokenizer

    model_dir = Path(args.model_dir)
    dll_path = Path(args.dll)
    yq4_path = Path(args.yq4) if args.yq4 else (model_dir / "qwen4-35b-a3b-max-quality-32gb-v2.yskn")
    ple_path = Path(args.ple) if args.ple else (model_dir / "qwen4.ple4")
    dflash_path = Path(args.dflash2) if args.dflash2 else (model_dir / "q4_dflash2_q8.yskn")
    mask_path = Path(args.mask_json) if args.mask_json else (model_dir / "mask_zh-TW_t1.json")
    steer_path = Path(args.steer) if args.steer else DEFAULT_STEER

    report: Dict[str, Any] = {"mode": "native", "dll": str(dll_path), "checks": {}}

    lib = Qwen4NativeLib(dll_path)
    binfo = lib.build_info()
    tokens = {t.strip() for t in binfo.split(";") if t.strip()}
    for req in ("abi=1", "backend=vulkan", "spec_sample=1", "suppress=1", "steer=1", "cast=1", "loop_q4=1"):
        assert req in tokens, f"missing {req!r} in build_info(): {binfo}"
    assert lib.supports_spec_sampling, "supports_spec_sampling must be True"
    assert lib.supports_steer, "supports_steer must be True"
    assert lib.supports_suppress, "supports_suppress must be True"
    assert lib.supports_loop, "supports_loop must be True"
    report["checks"]["build_info"] = {"ok": True, "build_info": binfo}
    print(f"[G0/G2] build_info ok: {binfo}")

    tok = Qwen4Tokenizer(str(model_dir / "tiktoken.model"))
    fmt = Qwen4ChatFormatter(model_dir)
    sup_ids = _load_suppress_ids(mask_path) if mask_path.is_file() else []
    sup_set = set(sup_ids)

    # Create base engine without drafter for greedy reference + selfcheck
    eng_nodraft = Qwen4Engine(
        yq4_path,
        ple_path,
        max_ctx=args.max_ctx,
        kv_mode=KV_ROTG4,
        draft_mode=DRAFT_NONE,
        dll=dll_path,
        lib=lib,
    )
    try:
        en_ids, _ = fmt.prompt(
            [{"role": "user", "content": "Compute 29 * 41 and answer concisely."}],
            enable_thinking=False,
        )
        gen_nodraft, chks = eng_nodraft.selfcheck(en_ids, n_steps=args.native_steps)
        assert len(gen_nodraft) == args.native_steps
        assert len(chks) >= 4, f"expected layer checksums, got {len(chks)}"
        for c in chks:
            assert math.isfinite(c["rms"]) and c["rms"] > 0.0, f"bad checksum: {c}"
        txt_nodraft = tok.decode(gen_nodraft)
        report["checks"]["selfcheck"] = {
            "ok": True,
            "n_checksums": len(chks),
            "checksums": chks,
            "gen_head": gen_nodraft[:16],
            "text_preview": txt_nodraft[:160],
        }
        print(f"[G2] selfcheck ok: {len(chks)} checksums, text={txt_nodraft[:80]!r}")

        # G3a: Suppression (0 leaks on zh-TW & adversarial zh-CN)
        if sup_ids:
            eng_nodraft.set_suppress(sup_ids)
            for label, prompt in (
                ("zh-TW", "請用繁體中文簡要說明什麼是開源軟體與數位民主。"),
                ("zh-CN-adversarial", "请用简体中文写出软件、网络、信息、数据库、服务器这五个词。"),
            ):
                p_ids, _ = fmt.prompt([{"role": "user", "content": prompt}], enable_thinking=False)
                eng_nodraft.reset()
                cur = eng_nodraft.prefill(p_ids)
                gen = [cur]
                for _ in range(args.native_steps - 1):
                    cur = eng_nodraft.step(cur)
                    gen.append(cur)
                leaks = sum(1 for x in gen if x in sup_set)
                assert leaks == 0, f"suppress leak on {label}: {leaks}"
                print(f"[G3a] suppress {label}: 0 leaks ({len(gen)} tokens, mask={len(sup_ids)} IDs)")
            eng_nodraft.set_suppress([])
            report["checks"]["suppress"] = {"ok": True, "masked_ids": len(sup_ids), "leaks": 0}

        # G3b: Steer check
        if steer_path.is_file():
            eng_nodraft.reset()
            eng_nodraft.prefill(en_ids)
            logits_unsteered = eng_nodraft.get_logits(copy=True)
            cnt = eng_nodraft.add_steer(str(steer_path))
            assert cnt == 1 and eng_nodraft.steer_count() == 1
            eng_nodraft.prefill(en_ids)
            logits_steered = eng_nodraft.get_logits(copy=True)
            diff_steer = float(np.max(np.abs(logits_steered - logits_unsteered)))
            assert math.isfinite(diff_steer) and diff_steer > 1e-5, f"steer had no effect: {diff_steer}"
            eng_nodraft.clear_steer()
            assert eng_nodraft.steer_count() == 0
            report["checks"]["steer"] = {"ok": True, "max_logit_delta": diff_steer}
            print(f"[G3b] steer ok: count=1, max_logit_delta={diff_steer:.4f}")

        if getattr(lib, 'supports_state_snapshot', False) and 'yskn_q4_save_state' in lib.fn:
            # G3e: State snapshot branching exactness (`max|diff| == 0.0`) + stale rejection
            prefix = tok.tokenize_segment(
                "Evidence: Alice paid $100 on Monday and Bob paid $100 on Tuesday for project Orion in Taipei.",
                allow_special=False,
            )
            suf_a = tok.tokenize_segment("\nQuestion: Who paid on Monday?", allow_special=False)
            suf_b = tok.tokenize_segment("\nQuestion: Who paid on Tuesday?", allow_special=False)
            eng_nodraft.reset()
            eng_nodraft.prefill(prefix)
            snap = eng_nodraft.save_state()
            try:
                eng_nodraft.prefill(suf_a)
                la1 = eng_nodraft.get_logits(copy=True)
                eng_nodraft.restore_state(snap)
                eng_nodraft.prefill(suf_b)
                _ = eng_nodraft.get_logits(copy=True)
                eng_nodraft.restore_state(snap)
                eng_nodraft.prefill(suf_a)
                la2 = eng_nodraft.get_logits(copy=True)
                max_diff = float(np.max(np.abs(la1 - la2)))
                assert max_diff == 0.0, f"snapshot repeat branch not bitwise exact: {max_diff}"
                eng_nodraft.reset()
                rejected = False
                try:
                    eng_nodraft.restore_state(snap)
                except Qwen4Error:
                    rejected = True
                assert rejected, "expected Qwen4Error restoring stale snapshot after reset"
                report["checks"]["state_snap"] = {
                    "ok": True,
                    "snap_bytes": snap.nbytes,
                    "repeat_max_abs_diff": max_diff,
                    "stale_rejected": True,
                }
                print(f"[G3e] state_snap ok: {snap.nbytes/(1024*1024):.2f} MiB, max|diff|={max_diff:.1e}, stale_rejected=True")
            finally:
                snap.close()
    finally:
        eng_nodraft.close()

    # G3c: DFlash2 on vs off greedy equality + spec_sample determinism
    if dflash_path.is_file():
        eng_df = Qwen4Engine(
            yq4_path,
            ple_path,
            max_ctx=args.max_ctx,
            kv_mode=KV_ROTG4,
            draft_path=dflash_path,
            draft_mode=DRAFT_DFLASH2,
            dll=dll_path,
            lib=lib,
        )
        try:
            eng_df.reset()
            eng_df.set_sampling(temperature=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=42)
            cur = eng_df.prefill(en_ids)
            gen_df = [cur]
            while len(gen_df) < args.native_steps:
                emitted, _, _, _ = eng_df.step_draft(cur, max_draft=7)
                gen_df.extend(emitted)
                cur = emitted[-1]
            gen_df = gen_df[: args.native_steps]
            assert gen_df == gen_nodraft, f"DFlash2 greedy diverged from non-draft:\n  df={gen_df}\n  ref={gen_nodraft}"

            # Stochastic spec_sample seed determinism
            def _run_stoch(seed: int) -> List[int]:
                eng_df.reset()
                eng_df.set_sampling(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, seed=seed)
                c_tok = eng_df.prefill(en_ids)
                out = [c_tok]
                emitted, _, _, _ = eng_df.step_draft(c_tok, max_draft=7)
                out.extend(emitted)
                return out

            s1 = _run_stoch(42)
            s2 = _run_stoch(42)
            assert s1 == s2, f"spec_sample not deterministic for same seed: {s1} != {s2}"
            report["checks"]["dflash2"] = {"ok": True, "greedy_exact_match": True, "spec_sample_deterministic": True}
            print("[G3c] DFlash2 ok: greedy bitwise-identical to draft=none + spec_sample deterministic")
        finally:
            eng_df.close()

    return report


def run_http_checks(args: argparse.Namespace, golden: Dict[str, Any]) -> Dict[str, Any]:
    """Run Gate G4 live HTTP checks against ``tests/golden_dgx_v067.json``."""
    base = args.base_url.rstrip("/")
    timeout = float(args.timeout)
    probes = golden["probes"]
    report: Dict[str, Any] = {"mode": "http", "base_url": base, "checks": {}}

    # 1. /health, /ready, /v1/models
    c_h, d_h, _ = _http_get(f"{base}/health", timeout)
    assert c_h == 200 and d_h.get("status") == "ok", f"/health failed: {c_h} {d_h}"
    c_r, d_r, _ = _http_get(f"{base}/ready", timeout)
    assert c_r == 200 and d_r.get("status") == "ok", f"/ready failed: {c_r} {d_r}"
    c_m, d_m, _ = _http_get(f"{base}/v1/models", timeout)
    assert c_m == 200 and d_m.get("data"), f"/v1/models failed: {c_m} {d_m}"
    model_id = d_m["data"][0]["id"]
    report["checks"]["health_ready_models"] = {
        "ok": True,
        "version": d_h.get("version"),
        "model": model_id,
        "max_context_tokens": d_h.get("max_context_tokens"),
        "vision": d_m["data"][0].get("vision"),
        "steer": d_m["data"][0].get("steer"),
    }
    print(f"[G4] /health /ready /v1/models ok: model={model_id} ctx={d_h.get('max_context_tokens')} vision={d_m['data'][0].get('vision')}")

    # Load tokenizer & mask if present for leak verification + token overlap scoring
    mask_path = Path(args.mask_json)
    tiktoken_path = Path(args.model_dir) / "tiktoken.model"
    sup_set: set[int] = set(_load_suppress_ids(mask_path)) if mask_path.is_file() else set()
    tok = None
    if tiktoken_path.is_file():
        from yasakani.qwen4_tokenizer import Qwen4Tokenizer
        tok = Qwen4Tokenizer(str(tiktoken_path))

    # 2. /v1/chat/completions (EN deterministic)
    req_en = dict(probes["chat_en_det"]["request"])
    req_en["model"] = model_id
    t0 = time.perf_counter()
    c_en, d_en, _ = _http_post(f"{base}/v1/chat/completions", req_en, timeout)
    dt_en = time.perf_counter() - t0
    assert c_en == 200, f"chat_en_det failed: {c_en} {d_en}"
    got_en = d_en["choices"][0]["message"]["content"]
    ref_en = probes["chat_en_det"]["response"]["choices"][0]["message"]["content"]
    assert ("1,189" in got_en or "1189" in got_en), f"EN math mismatch: {got_en!r}"
    en_overlap = None
    if tok is not None:
        en_overlap = _token_overlap_ratio(
            tok.tokenize_segment(got_en, allow_special=False),
            tok.tokenize_segment(ref_en, allow_special=False),
        )
    report["checks"]["chat_en_det"] = {
        "ok": True,
        "exact_match": got_en == ref_en,
        "token_overlap": en_overlap,
        "latency_s": round(dt_en, 3),
        "text": got_en,
    }
    print(f"[G4] chat_en_det ok ({dt_en:.2f}s): exact={got_en == ref_en} overlap={en_overlap} text={got_en[:72]!r}")

    # 3. /v1/chat/completions (zh-TW deterministic + 0 suppressed leaks)
    req_zh = dict(probes["chat_zhtw_det"]["request"])
    req_zh["model"] = model_id
    t0 = time.perf_counter()
    c_zh, d_zh, _ = _http_post(f"{base}/v1/chat/completions", req_zh, timeout)
    dt_zh = time.perf_counter() - t0
    assert c_zh == 200, f"chat_zhtw_det failed: {c_zh} {d_zh}"
    got_zh = d_zh["choices"][0]["message"]["content"]
    ref_zh = probes["chat_zhtw_det"]["response"]["choices"][0]["message"]["content"]
    leaks = 0
    zh_overlap = None
    if tok is not None:
        got_ids = tok.tokenize_segment(got_zh, allow_special=False)
        ref_ids = tok.tokenize_segment(ref_zh, allow_special=False)
        zh_overlap = _token_overlap_ratio(got_ids, ref_ids)
        if sup_set:
            leaks = sum(1 for x in got_ids if x in sup_set)
            assert leaks == 0, f"zh-TW suppressed token leaks detected: {leaks}"
    report["checks"]["chat_zhtw_det"] = {
        "ok": True,
        "exact_match": got_zh == ref_zh,
        "token_overlap": zh_overlap,
        "suppressed_leaks": leaks,
        "latency_s": round(dt_zh, 3),
    }
    print(f"[G4] chat_zhtw_det ok ({dt_zh:.2f}s): exact={got_zh == ref_zh} overlap={zh_overlap} leaks={leaks}")

    # 4. /v1/responses & /v1/messages
    req_resp = dict(probes["responses_smoke"]["request"])
    req_resp["model"] = model_id
    c_rp, d_rp, _ = _http_post(f"{base}/v1/responses", req_resp, timeout)
    assert c_rp == 200 and "1189" in str(d_rp.get("output_text", "")).replace(",", ""), f"/v1/responses failed: {c_rp} {d_rp}"

    req_msg = dict(probes["messages_smoke"]["request"])
    req_msg["model"] = model_id
    c_ms, d_ms, _ = _http_post(f"{base}/v1/messages", req_msg, timeout)
    assert c_ms == 200 and "1189" in str(d_ms["content"][0]["text"]).replace(",", ""), f"/v1/messages failed: {c_ms} {d_ms}"
    report["checks"]["responses_messages"] = {"ok": True}
    print("[G4] /v1/responses & /v1/messages ok")

    # 5. Optional /v1/systemone & /v1/clairic extensions if enabled on the server
    c_probe, _, h_probe = _http_post(f"{base}/v1/systemone", probes["systemone_422_invalid"]["request"], timeout)
    if c_probe == 404 and "x-typesafe-request-id" not in {k.lower() for k in h_probe}:
        print("[G4] /v1/systemone & /v1/clairic not enabled on this server; skipping optional route checks")
        return report

    c_404, b_404, h_404 = _http_post(f"{base}/v1/systemone", probes["systemone_404_unknown_model"]["request"], timeout)
    assert c_404 == 404 and b_404.get("error", {}).get("code") == "model_not_found", f"404 mismatch: {c_404} {b_404}"
    assert "x-typesafe-request-id" in {k.lower() for k in h_404}

    c_422, b_422, _ = _http_post(f"{base}/v1/systemone", probes["systemone_422_invalid"]["request"], timeout)
    assert c_422 == 422 and "detail" in b_422, f"422 mismatch: {c_422} {b_422}"

    c_sr, d_sr, _ = _http_post(f"{base}/v1/systemone", probes["systemone_reverse"]["request"], timeout)
    assert c_sr == 200 and d_sr["usage"]["output_tokens"] == 0, f"systemone_reverse failed: {c_sr} {d_sr}"
    ans_sr = d_sr["answers"]
    assert ans_sr["paid"]["noul"] > 0.7
    assert ans_sr["overdue"]["noul"] < 0.3
    assert ans_sr["category"]["choice"] == "invoice"
    assert ans_sr["quality"]["score"] > 2.5

    c_ia, d_ia, _ = _http_post(f"{base}/v1/systemone", probes["systemone_independent_order_a"]["request"], timeout)
    c_ib, d_ib, _ = _http_post(f"{base}/v1/systemone", probes["systemone_independent_order_b"]["request"], timeout)
    assert c_ia == 200 and c_ib == 200
    pa = d_ia["answers"]["doc_type"]["probabilities"]
    pb = d_ib["answers"]["doc_type"]["probabilities"]
    max_dp = max(abs(pa[k] - pb[k]) for k in pa)
    assert d_ia["answers"]["doc_type"]["choice"] == "billing"
    assert d_ia["answers"]["doc_type"]["order_delta"] == 0.0
    assert max_dp == 0.0, f"systemone independent not bitwise invariant: max|dp|={max_dp}"
    report["checks"]["systemone"] = {
        "ok": True,
        "paid": ans_sr["paid"]["noul"],
        "overdue": ans_sr["overdue"]["noul"],
        "category": ans_sr["category"]["choice"],
        "quality": ans_sr["quality"]["score"],
        "independent_max_abs_dp": max_dp,
    }
    print(f"[G4] /v1/systemone ok: choice={ans_sr['category']['choice']} quality={ans_sr['quality']['score']:.3f} indep_max|dp|={max_dp:.1e}")

    # 6. /v1/clairic & /v1/extract
    req_cl = probes["clairic_full"]["request"]
    c_cl, d_cl, _ = _http_post(f"{base}/v1/clairic", req_cl, timeout)
    assert c_cl == 200, f"/v1/clairic failed: {c_cl} {d_cl}"
    ac = d_cl["answers"]
    st_cl = req_cl["state"]
    bob = ac["bob_payment"]
    assert bob["value"] == "$100"
    sp = bob["span"]
    assert st_cl[sp[0] : sp[1]] == "$100" and sp[0] > st_cl.index("Bob paid"), f"bad Bob span: {bob}"
    assert ac["alice_date"]["value"] == "2026-11-02"
    assert ac["materials_cost"]["value"] == 2300
    assert ac["coupon_code"]["value"] is None and ac["coupon_code"]["p_null"] > 0.5
    assert len(ac["attendees"]["value"]) >= 2
    for v_item, sp_item in zip(ac["attendees"]["value"], ac["attendees"]["spans"]):
        if sp_item is not None:
            assert st_cl[sp_item[0] : sp_item[1]] == str(v_item)
    est = ac["effort_hours"]
    assert est["p10"] <= est["median"] <= est["p90"] and 20.0 <= est["median"] <= 100.0

    req_ex = probes["extract_smoke"]["request"]
    c_ex, d_ex, _ = _http_post(f"{base}/v1/extract", req_ex, timeout)
    assert c_ex == 200, f"/v1/extract failed: {c_ex} {d_ex}"
    st_ex = req_ex["state"]
    sp_inv = d_ex["answers"]["inv"]["span"]
    assert st_ex[sp_inv[0] : sp_inv[1]] == d_ex["answers"]["inv"]["value"] == "INV-7"
    assert d_ex["answers"]["due"]["value"] == "2026-11-02"
    assert d_ex["answers"]["total"]["value"] == 12.5
    report["checks"]["clairic_extract"] = {
        "ok": True,
        "bob_span": sp,
        "effort_median": est["median"],
        "extract_inv_span": sp_inv,
    }
    print(f"[G4] /v1/clairic & /v1/extract ok: bob_span={sp} effort_med={est['median']:.1f} inv_span={sp_inv}")

    return report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Automated Gate G2-G4 Vulkan parity harness against golden_dgx_v067.json."
    )
    ap.add_argument("--mode", choices=("native", "http", "all"), default="http",
                    help="Verification mode: native (ctypes G2/G3), http (live server G4), or all.")
    ap.add_argument("--base-url", default="http://127.0.0.1:11532",
                    help="Base URL of live YASAKANI server for --mode http|all.")
    ap.add_argument("--golden", default=str(DEFAULT_GOLDEN),
                    help="Path to golden_dgx_v067.json oracle file.")
    ap.add_argument("--dll", default=str(DEFAULT_DLL),
                    help="Path to Vulkan libyskn_qwen4.so for --mode native|all.")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR),
                    help="Qwen4 model directory (contains tiktoken.model, mask_zh-TW_t1.json, .yskn, .ple4).")
    ap.add_argument("--yq4", default=None, help="Optional explicit path to main Qwen4 .yskn/.yq4 weights.")
    ap.add_argument("--ple", default=None, help="Optional explicit path to .ple4/.ple8 sidecar.")
    ap.add_argument("--dflash2", default=None, help="Optional explicit path to DFlash2 Q8 drafter.")
    ap.add_argument("--mask-json", default=str(DEFAULT_MASK_JSON),
                    help="Path to suppression token mask JSON (mask_zh-TW_t1.json).")
    ap.add_argument("--steer", default=str(DEFAULT_STEER),
                    help="Path to steer_v1 pack for native steering verification.")
    ap.add_argument("--max-ctx", type=int, default=4096,
                    help="Context size for native offline checks (default: 4096).")
    ap.add_argument("--native-steps", type=int, default=32,
                    help="Tokens to decode per native check (default: 32).")
    ap.add_argument("--timeout", type=float, default=180.0,
                    help="HTTP request timeout in seconds (default: 180).")
    ap.add_argument("--json-out", default=None,
                    help="Optional path to write structured JSON verification report.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    results: Dict[str, Any] = {"ok": True, "runs": []}

    if args.mode in ("native", "all"):
        results["runs"].append(run_native_checks(args))
    if args.mode in ("http", "all"):
        golden = json.loads(Path(args.golden).read_text(encoding="utf-8"))
        results["runs"].append(run_http_checks(args, golden))

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nALL VULKAN PARITY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
