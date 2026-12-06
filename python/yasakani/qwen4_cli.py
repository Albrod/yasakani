# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""The commands info, verify, selfcheck, chat, serve and bench for a Qwen4-35B-A3B model folder (``qwen4_moe``).

``yasakani/cli.py`` sends commands here when :func:`yasakani.runtime.is_qwen4_folder` recognizes the model folder, and
re-exports the historical ``_qwen4_*`` / ``QWEN4_*`` / ``_parse_sha256sums`` / ``_resolve_q4_file`` helpers so existing
callers and unit tests stay 100% backward compatible.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import re
import sys
import threading
from pathlib import Path
from typing import List, Optional

from ._native import YasakaniError

SELFCHECK_FORMAT = "yasakani-qwen4-selfcheck-v1"
SELFCHECK_CASES = (
    ("short-answer", [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}], {"enable_thinking": False}, 32),
    ("thinking", [{"role": "user", "content": "Compute 17 * 23 step by step."}], {"reasoning_effort": "low"}, 32),
    ("plain-text", [{"role": "user", "content": "List the first five prime numbers."}], {"enable_thinking": False}, 32),
)
CHAT_HELP = """commands:  /exit  quit      /reset  forget the conversation      /think on|off  thinking on or off (default on)
           /effort off|low|medium|high|xhigh  how long the model thinks      /image PATH  attach an image for the next message
           /help  this text      Ctrl+C while it writes: stop"""

QWEN4_SELFCHECK_FORMAT = SELFCHECK_FORMAT
QWEN4_SELFCHECK_CASES = SELFCHECK_CASES
QWEN4_CHAT_HELP = CHAT_HELP


# ---- cli bridge & hook resolution ------------------------------------------------------------------------------------------------
def _cli():
    """Return ``yasakani.cli`` lazily so hooks patched on ``yasakani.cli`` are respected without circular imports."""
    mod = sys.modules.get("yasakani.cli")
    if mod is None:
        from . import cli as mod
    return mod


def _hook(cli_name: str, local_name: str):
    """Resolve an internal Qwen4 helper so patches on either ``yasakani.qwen4_cli`` or ``yasakani.cli`` apply."""
    cur_local = globals()[local_name]
    orig = _ORIG_HOOKS[local_name]
    if cur_local is not orig:
        return cur_local
    mod = sys.modules.get("yasakani.cli")
    if mod is not None:
        cand = getattr(mod, cli_name, None)
        if cand is not None and cand is not orig:
            return cand
    return cur_local


# ---- option & file resolution ----------------------------------------------------------------------------------------------------
def ple_mode(args) -> str:
    raw = getattr(args, "ple_mode", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_Q4_PLE_MODE") or "").strip() or "auto"
    val = str(raw).strip().lower()
    if val not in ("auto", "fp8_pinned", "q4_pinned", "mmap"):
        raise YasakaniError("--ple-mode (or YASAKANI_Q4_PLE_MODE) must be one of auto, fp8_pinned, q4_pinned, mmap (got %r)" % raw)
    return val


def kv_mode(args) -> str:
    raw = getattr(args, "kv_mode", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_Q4_KV_MODE") or "").strip() or "rotg4"
    val = str(raw).strip().lower()
    if val not in ("rotg4", "bf16"):
        raise YasakaniError("--kv-mode (or YASAKANI_Q4_KV_MODE) must be one of rotg4, bf16 (got %r)" % raw)
    return val


def draft_policy(args) -> str:
    cli_draft = _cli()._draft_mode_of(args)
    if cli_draft is not None:
        return cli_draft
    raw = (os.environ.get("YASAKANI_DRAFT") or "").strip().lower()
    if not raw:
        return "auto"
    if raw not in ("auto", "on", "off"):
        raise YasakaniError("--draft (or YASAKANI_DRAFT) must be auto, on, or off (got %r)" % raw)
    return raw


def folder_meta(root: Path) -> dict:
    mf = root / "yasakani.json"
    if not mf.is_file():
        return {}
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, UnicodeDecodeError, ValueError) as ex:
        raise YasakaniError("cannot read %s: %s" % (mf, ex)) from ex


def resolve_q4_file(root: Path, raw: object) -> Optional[Path]:
    """Resolve a Qwen4 sidecar path from ``yasakani.json`` (including relative paths like ``../../qwen4_shared/...``)."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    p = Path(s)
    cand = p if p.is_absolute() else (root / p)
    try:
        cand = cand.resolve()
    except OSError:
        pass
    return cand if cand.is_file() else None


def resolve_files(root: Path, meta: dict, args) -> dict:
    from .qwen4_gpu_plan import is_v2_qwen4_weights_name
    from .qwen4_native import (
        QWEN4_CONTAINER_MAGICS,
        is_qwen4_dflash2_file,
        is_qwen4_vision_file,
        is_qwen4_weights_file,
        read_file_magic,
    )

    c = _cli()
    _resolve_file = _hook("_resolve_q4_file", "resolve_q4_file")
    _draft_pol = _hook("_qwen4_draft_policy", "draft_policy")

    def _w_sort_key(p: Path):
        return (
            0 if is_v2_qwen4_weights_name(p.name) else 1,
            0 if p.suffix.lower() == ".yskn" else 1,
            p.name.lower(),
        )

    files = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    containers = sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".yskn", ".yq4")),
        key=_w_sort_key,
    ) if root.is_dir() else []

    explicit_weights = getattr(args, "weights", None)
    weights = _resolve_file(root, explicit_weights) if explicit_weights else None
    if weights is None:
        weights = _resolve_file(root, files.get("weights"))
        if weights is not None and not is_v2_qwen4_weights_name(weights.name):
            # When a v2 container (*-v2.yskn) coexists alongside a legacy v1 file in the same folder,
            # automatically prefer v2 without breaking legacy v1-only folders.
            v2_sib = weights.with_name(f"{weights.stem}-v2{weights.suffix}")
            if v2_sib.is_file() and read_file_magic(v2_sib, 4) in QWEN4_CONTAINER_MAGICS:
                weights = v2_sib
    weight_cands: List[Path] = []
    if weights is None:
        # Pass 1: binary magic header match (`YQK4` / `YQ4\0`) across both `.yskn` and `.yq4` (v2 preferred over v1).
        weight_cands = [p for p in containers if read_file_magic(p, 4) in QWEN4_CONTAINER_MAGICS]
        if weight_cands:
            weights = weight_cands[0]
    if weights is None:
        # Pass 2: backward-compatible `.yq4` filename scan (for dummy/mock `.yq4` files without binary headers).
        weight_cands = [
            p for p in containers
            if p.suffix.lower() == ".yq4" and is_qwen4_weights_file(p, allow_yq4_ext=True)
        ]
        if weight_cands:
            weights = weight_cands[0]
    if len(weight_cands) > 1:
        c._say("note: multiple Qwen4 weight files found in %s (%s); using %s "
               "(set \"files\": {\"weights\": \"...\"} in yasakani.json or keep one weight file to choose another)"
               % (root, ", ".join(p.name for p in weight_cands), weights.name))

    ple_by_suffix: dict = {}
    for key, suf in (("ple8", ".ple8"), ("ple4", ".ple4")):
        cand = _resolve_file(root, files.get(key))
        if cand is not None:
            ple_by_suffix[suf] = cand
    cand_ple = _resolve_file(root, files.get("ple"))
    if cand_ple is not None:
        ple_by_suffix.setdefault(cand_ple.suffix.lower() or ".ple8", cand_ple)
    for suf in (".ple8", ".ple4"):
        if suf not in ple_by_suffix:
            found = sorted(root.glob("*" + suf))
            if found:
                ple_by_suffix[suf] = found[0]

    cli_draft = c._draft_mode_of(args)
    cli_dflash2 = getattr(args, "dflash2", None)
    if cli_draft == "off" and cli_dflash2:
        raise YasakaniError("cannot combine --draft off / --no-draft with --dflash2")
    pol = _draft_pol(args)
    draft_path: Optional[Path] = None
    if pol != "off":
        explicit_draft = cli_dflash2 or (os.environ.get("YASAKANI_Q4_DFLASH2") or "").strip() or None
        if explicit_draft:
            draft_path = Path(explicit_draft)
            if not draft_path.is_file():
                raise YasakaniError("DFlash2 drafter file not found: %s" % draft_path)
        else:
            cand_draft = _resolve_file(root, files.get("draft"))
            if cand_draft is not None:
                draft_path = cand_draft
            if draft_path is None:
                for p in containers:
                    if is_qwen4_dflash2_file(p):
                        draft_path = p
                        break
        if pol == "on" and draft_path is None:
            raise YasakaniError("Qwen4 --draft on requires a DFlash2 drafter file (--dflash2 or in the model folder)")

    cli_vision = getattr(args, "vision", None)
    cli_vision_file = getattr(args, "vision_file", None)
    if cli_vision == "off" and cli_vision_file:
        raise YasakaniError("cannot combine --vision off with --vision-file")
    vision_path: Optional[Path] = None
    if cli_vision != "off":
        explicit_vision = cli_vision_file or (os.environ.get("YASAKANI_Q4_VISION_FILE") or "").strip() or None
        if explicit_vision:
            vision_path = Path(explicit_vision)
            if not vision_path.is_file():
                raise YasakaniError("Qwen4 vision sidecar not found: %s" % vision_path)
        else:
            cand_vision = _resolve_file(root, files.get("vision"))
            if cand_vision is not None:
                vision_path = cand_vision
            if vision_path is None:
                for p in containers:
                    if is_qwen4_vision_file(p):
                        vision_path = p
                        break

    tok_path = _resolve_file(root, files.get("tokenizer"))

    return {
        "root": root,
        "meta": meta,
        "model_id": str(meta.get("model_id") or root.name or "qwen4-35b-a3b"),
        "profile": meta.get("profile"),
        "max_ctx": int(meta.get("max_ctx") or 1048576),
        "sha256": dict(meta.get("sha256") or {}),
        "weights": weights,
        "ple_by_suffix": ple_by_suffix,
        "draft": draft_path,
        "vision": vision_path,
        "tokenizer": tok_path,
    }


def drafter_key(draft_path: Optional[Path]) -> str:
    if draft_path is None or not draft_path.is_file():
        return "off"
    low = draft_path.name.lower()
    if "q8" in low:
        return "dflash2_q8"
    if "mxfp8" in low:
        return "dflash2_mxfp8"
    if "k8" in low:
        return "dflash2_k8"
    sz_mib = draft_path.stat().st_size / (1024.0 * 1024.0)
    if sz_mib <= 280.0:
        return "dflash2_k8"
    if sz_mib <= 520.0:
        return "dflash2_q8"
    return "dflash2"


def vision_key(vision_path: Optional[Path]) -> str:
    if vision_path is None or not vision_path.is_file():
        return "off"
    low = vision_path.name.lower()
    if "mxfp8" in low:
        return "mxfp8"
    if "q8" in low:
        return "q8"
    sz_mib = vision_path.stat().st_size / (1024.0 * 1024.0)
    if sz_mib >= 650.0:
        return "bf16"
    return "q8"


def loop_options(args, *, allow_env: bool = True):
    """Resolve Qwen4 ``--loop`` / ``--loop-omega`` / ``--loop-adapter`` (default omega = 0.0 for Qwen4)."""
    la = _cli().loop_adapter
    passes = la.parse_loop_passes(getattr(args, "loop", None), env=allow_env)
    omega = la.parse_loop_omega(getattr(args, "loop_omega", None), passes, env=allow_env, arch="qwen4")
    think_only = not bool(getattr(args, "loop_all_tokens", False))
    adapter_arg = getattr(args, "loop_adapter", None)
    return passes, omega, think_only, adapter_arg


# ---- planning & stack open -------------------------------------------------------------------------------------------------------
def plan(info: dict, args, det=None):
    from . import qwen4_gpu_plan as qplan

    c = _cli()
    cur_ple_mode = _hook("_qwen4_ple_mode", "ple_mode")(args)
    cur_kv_mode = _hook("_qwen4_kv_mode", "kv_mode")(args)
    loop_passes, _, _, _ = _hook("_qwen4_loop_options", "loop_options")(args, allow_env=(getattr(args, "cmd", None) != "info"))
    if det is None:
        req_dev = getattr(args, "device", 0) or 0
        tp_pair = c.gpus.tp_multi_gpu()
        det_dev = tp_pair[0] if (tp_pair is not None and req_dev == 0) else req_dev
        det = c.gpus.detect(det_dev)
    g = det.worst()
    vram_total = g.total_mib if g is not None else None
    vram_free = g.free_mib if g is not None else None
    weights: Optional[Path] = info["weights"]
    weights_bytes = weights.stat().st_size if (weights is not None and weights.is_file()) else None
    avail_ple = [p.name for p in info["ple_by_suffix"].values()] or None
    req_ctx = getattr(args, "max_ctx", None)
    df_key = _hook("_qwen4_drafter_key", "drafter_key")(info["draft"])
    cur_draft_policy = _hook("_qwen4_draft_policy", "draft_policy")(args)
    df_name = info["draft"].name if info.get("draft") is not None else df_key
    cur_plan = qplan.plan_qwen4_auto_draft(
        cli_draft=cur_draft_policy,
        draft_name=df_name,
        vram_total_mib=vram_total,
        vram_free_mib=vram_free,
        profile=info["profile"],
        weights_bytes=weights_bytes,
        max_ctx=req_ctx,
        kv_mode=cur_kv_mode,
        ple_mode=cur_ple_mode,
        drafter=df_key,
        vision=_hook("_qwen4_vision_key", "vision_key")(info["vision"]),
        vision_auto_unload=True,
        available_ple_files=avail_ple,
        gpu=g,
        loop_passes=loop_passes,
    )
    if req_ctx is None and info["max_ctx"] > 0 and cur_plan.max_ctx > info["max_ctx"]:
        old_c_mib = qplan.cache_vram_mib(cur_plan.max_ctx, kv_mode=cur_plan.kv_mode, loop_passes=cur_plan.loop_passes)
        new_c_mib = qplan.cache_vram_mib(info["max_ctx"], kv_mode=cur_plan.kv_mode, loop_passes=cur_plan.loop_passes)
        cur_plan.max_ctx = info["max_ctx"]
        cur_plan.cache_gib = round(new_c_mib / 1024.0, 3)
        cur_plan.estimated_vram_gib = round(max(0.0, cur_plan.estimated_vram_gib - (old_c_mib - new_c_mib) / 1024.0), 2)
        if cur_plan.loop_passes > 1:
            cur_plan.loop_extra_vram_mib = int(
                round(qplan.loop_extra_vram_mib(cur_plan.max_ctx, kv_mode=cur_plan.kv_mode, loop_passes=cur_plan.loop_passes))
            )
    return cur_plan, cur_ple_mode, cur_kv_mode, det


def open_stack(args, *, warm: bool = True):
    from .qwen4_native import DRAFT_NONE, Qwen4Engine, Qwen4NativeLib
    from .qwen4_runner import Qwen4Runner, qwen4_loop_env_scope
    from .qwen4_tokenizer import Qwen4ChatFormatter

    c = _cli()
    cmd = getattr(args, "cmd", None)
    use_suppress = cmd not in ("selfcheck", "bench")
    if not use_suppress:
        if getattr(args, "suppress_tokens", None):
            raise YasakaniError("%s does not support --suppress-tokens" % (cmd or "this command"))
        if (os.environ.get("YASAKANI_SUPPRESS_TOKENS") or "").strip():
            c._say("note: ignoring YASAKANI_SUPPRESS_TOKENS for %s (unmasked output is required)" % (cmd or "this command"))
        suppress_paths: List[Path] = []
    else:
        suppress_paths = c._suppress_paths(args)
    loop_passes, loop_omega, loop_think_only, loop_adapter_arg = _hook("_qwen4_loop_options", "loop_options")(args, allow_env=True)
    if loop_passes <= 1 and loop_adapter_arg is not None:
        raise YasakaniError("--loop-adapter requires --loop T (e.g. --loop 3)")
    if loop_passes > 1 and cmd == "selfcheck":
        raise YasakaniError("selfcheck does not support --loop: the reference files were made with T=1")

    root = Path(args.qwen4_model_dir)
    meta = _hook("_qwen4_folder_meta", "folder_meta")(root)
    info = _hook("_qwen4_resolve_files", "resolve_files")(root, meta, args)
    if info["weights"] is None:
        raise YasakaniError(
            "Qwen4 model folder %s has no Qwen4 weights file (.yskn with YQK4/YQ4 magic or .yq4; "
            "convert with tools/convert/qwen4_lnord_convert.py)" % root
        )
    if not info["ple_by_suffix"]:
        raise YasakaniError("Qwen4 model folder %s is missing a PLE sidecar (.ple8 or .ple4)" % root)

    cur_plan, cur_ple_mode, _, det = _hook("_qwen4_plan", "plan")(info, args)
    cur_draft_policy = _hook("_qwen4_draft_policy", "draft_policy")(args)
    ple_path = info["ple_by_suffix"].get(cur_plan.ple.file_suffix)
    if ple_path is None:
        if cur_ple_mode in ("fp8_pinned", "q4_pinned"):
            raise YasakaniError("Qwen4 --ple-mode %s requires a %s file in %s" % (cur_ple_mode, cur_plan.ple.file_suffix, root))
        ple_path = next(iter(info["ple_by_suffix"].values()))

    loop_adapter_path: Optional[Path] = None
    loop_env: dict = {}
    if loop_passes > 1:
        loop_adapter_path = c.loop_adapter.resolve_qwen4_loop_adapter(
            loop_adapter_arg, model_dir=root, download=False
        )
        loop_env = c.loop_adapter.loop_env_overrides(
            loop_passes, loop_omega, loop_adapter_path, think_only=loop_think_only, arch="qwen4"
        )
    args.loop_info = dict(
        passes=loop_passes,
        omega=loop_omega,
        think_only=loop_think_only,
        adapter=str(loop_adapter_path) if loop_adapter_path else "",
    )

    if cmd == "selfcheck":
        if getattr(args, "steer", None):
            raise YasakaniError("selfcheck does not support --steer: the reference files were made without steering")
        if (os.environ.get("YASAKANI_STEER") or "").strip():
            c._say("note: ignoring YASAKANI_STEER for selfcheck (unsteered output is required)")
        steer_specs = ()
    else:
        steer_specs = c.steer_specs_from_args(args)
        if steer_specs:
            c.validate_steer_specs(steer_specs)
            if not Qwen4NativeLib(getattr(args, "dll", None)).supports_steer:
                raise YasakaniError("this Qwen4 engine library does not support directional steering (yskn_q4_add_steer)")
    args.steer_specs = steer_specs

    tok_root = root
    if not (root / "tiktoken.model").is_file() and info.get("tokenizer") is not None:
        tok_root = info["tokenizer"].parent
    fmt = Qwen4ChatFormatter(tok_root)
    if suppress_paths:
        q4_tok = getattr(fmt, "tok", None)
        tok_vs = getattr(q4_tok, "vocab_size", None)
        q4_vocab = tok_vs if isinstance(tok_vs, int) and not isinstance(tok_vs, bool) and tok_vs > 0 else 248320
        suppress_ids = c.load_qwen4_suppress_tokens(
            suppress_paths,
            vocab_size=q4_vocab,
            tok=q4_tok,
            tok_root=tok_root,
            tokenizer_path=info.get("tokenizer"),
            allow_special=bool(getattr(args, "allow_suppress_special", False)),
        )
    else:
        suppress_ids = ()
    args.suppress_hash = c.suppress_fingerprint(suppress_ids)
    note = c.gpus.untested_note(det)
    if note:
        c._say(note)
    device = c._visible_gpu(det, getattr(args, "device", 0) or 0)
    c._say(cur_plan.summary())
    for line in cur_plan.notes:
        c._say(line)
    active_draft = info["draft"] if cur_plan.draft_mode_code != DRAFT_NONE else None
    if active_draft is not None:
        c._say("drafter: DFlash2 (%s, %s)" % (active_draft.name, c._human(active_draft.stat().st_size)))
    if info["vision"] is not None:
        c._say("vision:  YQV4 sidecar %s (%s)" % (info["vision"].name, c._human(info["vision"].stat().st_size)))
    if loop_passes > 1 and loop_adapter_path is not None:
        c._say("LOOPthinking mode (Qwen4): T=%d, omega=%.2f (%s), adapter %s" % (
            loop_passes, loop_omega, "<think> only" if loop_think_only else "all tokens", loop_adapter_path.name))

    c._say("loading Qwen4-35B-A3B (%s weights, %s PLE) ..." % (
        c._human(info["weights"].stat().st_size), c._human(ple_path.stat().st_size)))
    t0 = c.time.time()
    q4_dll = getattr(args, "dll", None)
    if not q4_dll and det.gpus and all(getattr(x, "is_rocm", False) for x in det.gpus):
        from .qwen4_native import find_qwen4_library
        try:
            q4_dll = str(find_qwen4_library(None, prefer_hip=True))
        except YasakaniError:
            q4_dll = None
    if suppress_ids and not Qwen4NativeLib(q4_dll).supports_suppress:
        raise YasakaniError("this Qwen4 engine library does not support --suppress-tokens (yskn_q4_set_suppress)")
    with qwen4_loop_env_scope(loop_env, clear_when_off=(loop_passes <= 1)):
        eng = Qwen4Engine(
            info["weights"],
            ple_path,
            max_ctx=cur_plan.max_ctx,
            device=device,
            kv_mode=cur_plan.kv_mode,
            ple_mode=cur_plan.ple_mode,
            draft_path=active_draft,
            draft_mode=cur_plan.draft_mode_code,
            use_graph=True,
            dll=q4_dll,
        )
    if loop_passes > 1 and not getattr(eng, "supports_loop", False):
        try:
            eng.close()
        except Exception:
            pass
        raise YasakaniError(
            "this Qwen4 engine library does not support --loop (update yskn_qwen4.dll / libyskn_qwen4.so)"
        )
    vision_path = info["vision"]
    if vision_path is not None and not getattr(eng, "supports_vision", False):
        c._say("warning: this Qwen4 engine library does not support vision; disabling vision sidecar %s" % vision_path.name)
        vision_path = None
    eng.vision_file = vision_path
    eng.plan = cur_plan
    eng.loop_env = dict(loop_env)
    eng.loop_passes = loop_passes
    eng.loop_omega = loop_omega
    eng.loop_adapter_path = loop_adapter_path
    allow_local = getattr(args, "vision_allow_local_files", None) or (True if getattr(args, "cmd", None) == "chat" else False)
    try:
        if steer_specs:
            n_st = eng.set_steer(steer_specs)
            names = ", ".join(Path(c.parse_steer_spec(sp_s).path).name for sp_s in steer_specs)
            c._say("steer:   %d active layer stack(s) from %s" % (n_st, names))
        if suppress_ids:
            n_sup = eng.set_suppress(suppress_ids)
            c._say("suppressing %d output token(s) for this process from %s" % (
                n_sup, ", ".join(sp.name for sp in suppress_paths)))
        runner = Qwen4Runner(
            eng,
            fmt,
            seed0=getattr(args, "seed0", 1),
            vision_path=vision_path,
            vision_allow_local_files=allow_local,
            vision_max_image_tokens=getattr(args, "vision_max_image_tokens", None),
            vision_max_request_image_tokens=getattr(args, "vision_max_request_image_tokens", None),
            vision_auto_unload=True,
            model_id=info["model_id"],
            loop_passes=loop_passes,
            loop_adapter=loop_adapter_path,
            loop_omega=loop_omega,
            loop_think_only=loop_think_only,
            draft_policy=cur_draft_policy,
        )
        if warm:
            runner.warmup(say=c._say)
    except BaseException:
        eng.close()
        raise
    c._say("model ready in %.1f s (context %d tokens, KV=%s %d B/tok, PLE=%s%s)" % (
        c.time.time() - t0, eng.max_ctx, cur_plan.kv_mode_name, eng.kv_bytes_per_tok, eng.ple_mode_name,
        ", loop=T%d" % loop_passes if loop_passes > 1 else ""))
    note = c._gpu_memory_warning(det.gpu.index if det.gpu else (det.gpus[0].index if len(det.gpus) == 1 else None))
    if note:
        c._say(note)
    return info, eng, fmt, runner, cur_plan


# ---- info / verify ---------------------------------------------------------------------------------------------------------------
def cmd_info(args) -> int:
    from .qwen4_native import Qwen4NativeLib, find_qwen4_library
    from .qwen4_tokenizer import Qwen4ChatFormatter

    c = _cli()
    ok = True
    print("yasakani", c.__version__, "(%s)" % c.BUILD_NOTE if c.BUILD_NOTE else "")
    print("python  ", platform.python_version(), platform.system(), platform.machine())
    for mod in ("numpy", "tokenizers", "jinja2", "tiktoken"):
        try:
            m = importlib.import_module(mod)
            print("%-8s %s" % (mod, getattr(m, "__version__", "?")))
        except ImportError:
            print("%-8s MISSING  (pip install %s)" % (mod, mod))
            ok = False
    found = c.gpus.query() or []
    prefer_hip = bool(found and all(g.is_rocm for g in found))
    try:
        dll = find_qwen4_library(getattr(args, "dll", None), prefer_hip=prefer_hip or None)
        h = hashlib.sha256(dll.read_bytes()).hexdigest()
        binfo = ""
        try:
            binfo = Qwen4NativeLib(dll).build_info()
        except Exception:
            binfo = ""
        print("engine   %s  %s  sha256 %s%s" % (
            dll.name, c._human(dll.stat().st_size), h[:16], "  (%s)" % binfo if binfo else ""))
    except YasakaniError as ex:
        print("engine   NOT FOUND:", ex)
        ok = False
    for ln in c._gpu_lines():
        print("gpu      " + ln)
    for g in found:
        print("         GPU %d: %s - %s" % (g.index, g.arch_label, c.gpus.describe(g)))
    try:
        root = Path(args.qwen4_model_dir)
        meta = _hook("_qwen4_folder_meta", "folder_meta")(root)
        info = _hook("_qwen4_resolve_files", "resolve_files")(root, meta, args)
        print("model    %s  (id %s, architecture qwen4_moe, context up to %d tokens)" % (
            root.name, info["model_id"], info["max_ctx"]))
        if info["weights"] is not None:
            print("  %-10s %-30s %s" % ("weights", info["weights"].name, c._human(info["weights"].stat().st_size)))
        else:
            print("  %-10s MISSING (.yq4 weights file)" % "weights")
            ok = False
        if info["ple_by_suffix"]:
            for suf, p in sorted(info["ple_by_suffix"].items()):
                print("  %-10s %-30s %s" % ("ple" + suf.lstrip("."), p.name, c._human(p.stat().st_size)))
        else:
            print("  %-10s MISSING (.ple8 or .ple4 sidecar)" % "ple")
            ok = False
        if info["draft"] is not None:
            print("  %-10s %-30s %s" % ("dflash2", info["draft"].name, c._human(info["draft"].stat().st_size)))
        if info["vision"] is not None:
            print("  %-10s %-30s %s" % ("vision", info["vision"].name, c._human(info["vision"].stat().st_size)))
        print("  checksums  %s" % ("%d files listed in yasakani.json" % len(info["sha256"]) if info["sha256"] else "none listed"))
        tok_root = root
        if not (root / "tiktoken.model").is_file() and info.get("tokenizer") is not None:
            tok_root = info["tokenizer"].parent
        fmt = Qwen4ChatFormatter(tok_root)
        ids, _ = fmt.prompt([{"role": "user", "content": "hello"}])
        print("  tokenizer  ok (tiktoken vocab %d, sample prompt %d ids)" % (fmt.vocab_size, len(ids)))
        try:
            cur_plan, _, _, _ = _hook("_qwen4_plan", "plan")(info, args)
            print("  plan       %s" % cur_plan.summary())
        except Exception as ex:
            print("  plan       PROBLEM:", ex)
            ok = False
    except (YasakaniError, ImportError, OSError, ValueError) as ex:
        print("model    PROBLEM:", ex)
        ok = False
    return 0 if ok else 1


def parse_sha256sums(path: Path) -> dict:
    """Parse standard ``SHA256SUMS.txt`` (``<64-hex>  <filename>`` or ``<64-hex> *<filename>``)."""
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+?)\s*$", line)
        if m:
            name = m.group(2).strip()
            if name.startswith("./"):
                name = name[2:]
            out[name] = m.group(1).lower()
    return out


def cmd_verify(args) -> int:
    c = _cli()
    _resolve_file = _hook("_resolve_q4_file", "resolve_q4_file")
    _parse_sums = _hook("_parse_sha256sums", "parse_sha256sums")

    root = Path(args.qwen4_model_dir)
    meta = _hook("_qwen4_folder_meta", "folder_meta")(root)
    files_map = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    by_basename: dict = {}
    for raw_rel in files_map.values():
        resolved = _resolve_file(root, raw_rel)
        if resolved is not None:
            by_basename.setdefault(resolved.name, resolved)

    def _locate(name: str) -> Path:
        p = _resolve_file(root, name)
        if p is not None:
            return p
        if name in by_basename:
            return by_basename[name]
        return root / name

    sums = dict(meta.get("sha256") or {})
    if not sums:
        sums_path = root / "SHA256SUMS.txt"
        if sums_path.is_file():
            all_sums = _parse_sums(sums_path)
            if not all_sums:
                print("SHA256SUMS.txt in %s contains no valid SHA-256 entries." % root)
                return 2
            sums = {n: h for n, h in all_sums.items() if _locate(n).is_file()}
            if not sums:
                print("none of the %d file(s) listed in SHA256SUMS.txt exist in %s." % (len(all_sums), root))
                return 1
            skipped = len(all_sums) - len(sums)
            if skipped:
                print("using SHA256SUMS.txt (%d local file(s); %d optional entry/entries not present)" % (len(sums), skipped))
        else:
            print("no checksums are listed for this folder (yasakani.json without \"sha256\" and no SHA256SUMS.txt found).")
            return 2
    total = sum(_locate(n).stat().st_size for n in sums if _locate(n).is_file())
    print("checking %d files (reads about %s) ..." % (len(sums), c._human(total)))
    bad = []
    for name, want in sorted(sums.items()):
        p = _locate(name)
        if not p.is_file():
            print("  %-34s MISSING" % name, flush=True)
            bad.append(name)
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        match = h.hexdigest().lower() == str(want).lower()
        print("  %-34s %s" % (name, "OK" if match else "DIFFERENT"), flush=True)
        if not match:
            bad.append(name)
    print("all files match." if not bad else "%d file(s) differ or missing: %s" % (len(bad), ", ".join(bad)))
    return 0 if not bad else 1


# ---- serve -----------------------------------------------------------------------------------------------------------------------
def cmd_serve(args) -> int:
    from . import qwen4_runner as qrun
    from .server import ApiState, ServerConfig, bind

    c = _cli()
    local = args.host in ("127.0.0.1", "localhost", "::1")
    if not local and not args.api_key:
        raise YasakaniError("refusing to listen on %s without --api-key: anyone who can reach this computer could use the GPU" % args.host)
    prefix_cache_mb = int(getattr(args, "prefix_cache_mb", 512))
    if prefix_cache_mb < 0:
        raise YasakaniError("--prefix-cache-mb must be 0 or more")
    if c._parallel_count(getattr(args, "parallel", None), env=True) >= 2:
        c._say("note: --parallel is not supported for Qwen4-35B-A3B yet: serving one request at a time")

    default_seed = c._serve_default_seed(args)
    cfg = ServerConfig(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        model_id="qwen4-35b-a3b",
        default_max_tokens=args.default_max_tokens,
        max_tokens_cap=args.max_tokens_cap,
        prefix_cache_mb=prefix_cache_mb,
        qwen4=True,
        default_seed=default_seed,
    )
    qrun.configure_server_config(cfg)
    state = ApiState(cfg)
    state.version = c.__version__
    try:
        httpd = bind(state)
    except OSError as ex:
        raise YasakaniError("cannot listen on %s:%d (%s).  Is another server already using this port?  Use --port to pick another."
                            % (args.host, args.port, ex.strerror or type(ex).__name__))
    cfg.port = httpd.server_address[1]
    c._stop_on_signals()
    threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.2), name="yasakani-http", daemon=True).start()
    base = "http://%s:%d" % ("[%s]" % args.host if ":" in args.host else args.host, cfg.port)
    c._say("listening on %s  (answers /health while the model loads)" % base)
    eng = None
    try:
        info, eng, fmt, runner, cur_plan = _hook("_qwen4_open_stack", "open_stack")(args, warm=not args.no_warmup)
        cfg.model_id = info["model_id"]
        cfg.steer_specs = tuple(getattr(args, "steer_specs", ()) or ())
        li = getattr(args, "loop_info", None) or {}
        qrun.configure_server_config(
            cfg,
            loop_passes=int(li.get("passes", 1)),
            loop_omega=float(li.get("omega", 0.0)),
            loop_think_only=bool(li.get("think_only", True)),
        )
        state.runner = runner
        c._say("ready: OpenAI-compatible API at %s/v1   (model id %r%s%s, KV=%s, PLE=%s%s)" % (
            base, cfg.model_id,
            ", API key required" if cfg.api_key else "",
            ", fixed seed %d" % cfg.default_seed if cfg.default_seed is not None else "",
            cur_plan.kv_mode_name, eng.ple_mode_name,
            ", loop T=%d" % cfg.loop_passes if cfg.loop_passes > 1 else "",
        ))
        c._say("stop with Ctrl+C")
        while True:
            c.time.sleep(0.5)
    except KeyboardInterrupt:
        c._say("stopping ...")
        return 0
    finally:
        runner_ = state.runner
        state.runner = None
        httpd.shutdown()
        if eng is not None:
            eng.cancel()
            with state.gen_lock:
                if runner_ is not None:
                    runner_.close()
                eng.close()
        httpd.server_close()


# ---- chat ------------------------------------------------------------------------------------------------------------------------
def cmd_chat(args) -> int:
    from .chat import ChatParams, RequestError
    from .qwen4_runner import QWEN4_DEFAULT_TEMPERATURE, QWEN4_DEFAULT_TOP_K, QWEN4_DEFAULT_TOP_P

    c = _cli()
    pending_images: List[str] = []
    for img_path in (getattr(args, "image", None) or []):
        p = Path(str(img_path).strip().strip('"'))
        if not p.is_file():
            raise YasakaniError("image file not found: %s" % p)
        pending_images.append(str(p.resolve()))
    temp = QWEN4_DEFAULT_TEMPERATURE if args.temperature is None else args.temperature
    top_p = QWEN4_DEFAULT_TOP_P if args.top_p is None else args.top_p
    top_k = QWEN4_DEFAULT_TOP_K if args.top_k is None else args.top_k
    info, eng, fmt, runner, _ = _hook("_qwen4_open_stack", "open_stack")(args, warm=True)
    if pending_images and getattr(runner, "vision", None) is None:
        eng.close()
        raise YasakaniError("--image needs a Qwen4 vision sidecar (.yskn) and vision-enabled engine library")
    color = c._use_color()
    dim = (lambda s: "\x1b[2m%s\x1b[0m" % s) if color else (lambda s: s)
    kw: dict = {}
    if args.no_think:
        kw["enable_thinking"] = False
    if args.effort:
        kw["reasoning_effort"] = args.effort
    base: List[dict] = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(base)
    one_shot = getattr(args, "ask", None)
    if not one_shot:
        print("YASAKANI chat (%s) - type /help for commands, /exit to quit." % info["model_id"])
    try:
        while True:
            if one_shot is not None:
                line = one_shot
            else:
                try:
                    line = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return 0
                if not line:
                    continue
                if line.startswith("/"):
                    cmd, _, raw_rest = line[1:].partition(" ")
                    rest = raw_rest.strip().lower()
                    if cmd in ("exit", "quit", "q"):
                        return 0
                    if cmd == "reset":
                        messages = list(base)
                        pending_images.clear()
                        eng.reset()
                        print("(conversation cleared)")
                    elif cmd == "think" and rest in ("on", "off"):
                        kw["enable_thinking"] = rest == "on"
                        if rest == "off":
                            kw.pop("reasoning_effort", None)
                        elif kw.get("reasoning_effort") in ("off", "none"):
                            kw.pop("reasoning_effort", None)
                        print("(thinking %s)" % rest)
                    elif cmd == "effort" and rest in ("off", "none", "minimal", "low", "medium", "high", "xhigh", "max"):
                        kw.pop("enable_thinking", None)
                        kw["reasoning_effort"] = rest
                        print("(reasoning effort %s)" % rest)
                    elif cmd == "image" and raw_rest.strip():
                        if getattr(runner, "vision", None) is None:
                            print("cannot do that: image input is not enabled (no Qwen4 vision sidecar)")
                        else:
                            ip = Path(raw_rest.strip().strip('"'))
                            if not ip.is_file():
                                print("cannot do that: image file not found: %s" % ip)
                            else:
                                pending_images.append(str(ip.resolve()))
                                print("(%d image%s for the next message)" % (len(pending_images), "" if len(pending_images) == 1 else "s"))
                    else:
                        print(CHAT_HELP)
                    continue
            sent_images = list(pending_images)
            if pending_images:
                content = [{"type": "image_url", "image_url": {"url": p}} for p in pending_images] + [{"type": "text", "text": line}]
                pending_images.clear()
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "user", "content": line})
            params = ChatParams(
                messages=[dict(m) for m in messages],
                max_tokens=args.max_tokens,
                temperature=temp,
                top_p=top_p,
                top_k=top_k,
                seed=args.seed,
                loop_guard=not args.no_loop_guard,
                template_kwargs=dict(kw),
            )
            parts: dict = {"reasoning": [], "content": []}
            last = [None]

            def emit(kind: str, text: str) -> None:
                if kind not in parts:
                    return
                parts[kind].append(text)
                if kind == "reasoning" and args.hide_thinking:
                    return
                if last[0] != kind:
                    if kind == "reasoning":
                        print(dim("[thinking]"), flush=True)
                    elif last[0] == "reasoning":
                        print(dim("\n[/thinking]\n"), flush=True)
                    last[0] = kind
                print(dim(text) if kind == "reasoning" else text, end="", flush=True)

            try:
                u = runner.run(params, emit)
            except KeyboardInterrupt:
                print("\n[stopped]")
                messages.pop()
                pending_images = sent_images + pending_images
                eng.reset()
                if one_shot is not None:
                    return 130
                continue
            except RequestError as ex:
                print("cannot do that: %s" % ex)
                messages.pop()
                if one_shot is not None:
                    return 1
                continue
            except YasakaniError as ex:
                print("\nengine error: %s" % ex)
                messages.pop()
                eng.reset()
                if one_shot is not None:
                    return 1
                continue
            tps = (u.completion_tokens / (u.gen_ms / 1000.0)) if u.gen_ms > 0 else 0.0
            print(dim("\n\n[%d tokens, %.1f tokens/s, prompt %d (%d cached), %s]" % (
                u.completion_tokens, tps, u.prompt_tokens, u.cached_tokens,
                "complete" if u.finish == "stop" else "hit the length limit")))
            if one_shot is not None:
                return 0
            msg: dict = {"role": "assistant", "content": "".join(parts["content"]).strip()}
            if parts["reasoning"]:
                msg["reasoning_content"] = "".join(parts["reasoning"]).strip()
            messages.append(msg)
    finally:
        eng.close()


# ---- bench -----------------------------------------------------------------------------------------------------------------------
def cmd_bench(args) -> int:
    from .chat import ChatParams

    c = _cli()
    c._validate_bench_args(args)
    if getattr(args, "edit", False):
        raise YasakaniError("--edit is not supported for Qwen4-35B-A3B yet")
    if c._parallel_count(getattr(args, "concurrency", None)) >= 2:
        raise YasakaniError("--concurrency is not supported for Qwen4-35B-A3B yet")
    n_tokens = 512 if args.n is None else args.n
    prompts = c._load_prompts(args.prompts_file)
    info, eng, fmt, runner, cur_plan = _hook("_qwen4_open_stack", "open_stack")(args, warm=True)
    rows = []
    try:
        c._say("GPU: " + "; ".join(c._gpu_lines()))
        kw = {} if args.think else {"enable_thinking": False}
        for name, text in prompts:
            for run in range(args.runs):
                eng.reset()
                p = ChatParams(
                    messages=[{"role": "user", "content": text}],
                    max_tokens=n_tokens,
                    temperature=0.0,
                    ignore_eos=True,
                    loop_guard=False,
                    template_kwargs=dict(kw),
                )
                u = runner.run(p, lambda kind, t: None)
                tps = u.completion_tokens / (u.gen_ms / 1000.0) if u.gen_ms > 0 else 0.0
                row = dict(
                    test=name,
                    run=run + 1,
                    prompt_tokens=u.prompt_tokens,
                    tokens=u.completion_tokens,
                    seconds=round(u.gen_ms / 1000.0, 3),
                    prompt_seconds=round(u.prompt_ms / 1000.0, 3),
                    tokens_per_s=round(tps, 1),
                    tokens_per_pass=round(u.completion_tokens / max(1, u.passes), 2),
                )
                if u.draft_n > 0:
                    row.update(draft_n=u.draft_n, draft_n_accepted=u.draft_n_accepted)
                if isinstance(u.spec, dict) and u.spec.get("auto_fallback"):
                    row["draft_auto_fallback"] = True
                rows.append(row)
                if not args.json:
                    print("%-12s run %d  prompt %5d (%.2f s)  generated %5d  %7.1f tokens/s  %.2f tokens/pass" % (
                        name, row["run"], row["prompt_tokens"], row["prompt_seconds"], row["tokens"],
                        row["tokens_per_s"], row["tokens_per_pass"]), flush=True)
    finally:
        eng.close()
    mean = sum(r["tokens_per_s"] for r in rows) / len(rows)
    if args.json:
        payload = dict(
            version=c.__version__,
            model=info["model_id"],
            architecture="qwen4_moe",
            profile=cur_plan.profile.code,
            kv_mode=cur_plan.kv_mode_name,
            ple_mode=cur_plan.ple_mode_name,
            draft=cur_plan.drafter,
            gpu=c._gpu_lines(),
            tokens_per_test=n_tokens,
            runs=rows,
            mean_tokens_per_s=round(mean, 1),
        )
        if cur_plan.loop_passes > 1:
            payload["loop_passes"] = cur_plan.loop_passes
        print(json.dumps(payload, indent=1))
    else:
        print("mean over %d run(s): %.1f tokens/s   (Qwen4-35B-A3B %s, greedy, thinking %s, %d tokens each)" % (
            len(rows), mean, cur_plan.profile.code, "on" if args.think else "off", n_tokens))
    return 0


# ---- selfcheck -------------------------------------------------------------------------------------------------------------------
def cmd_selfcheck(args) -> int:
    c = _cli()
    info, eng, fmt, _, cur_plan = _hook("_qwen4_open_stack", "open_stack")(args, warm=False)
    got = []
    try:
        for name, messages, kw, n_steps in SELFCHECK_CASES:
            p_ids, _ = fmt.prompt(messages, **kw)
            gen_ids, chks = eng.selfcheck(p_ids, n_steps=n_steps)
            got.append({
                "name": name,
                "prompt_tokens": int(len(p_ids)),
                "prompt_sha256": c._ids_sha(p_ids),
                "tokens": int(len(gen_ids)),
                "sha256": c._ids_sha(gen_ids),
                "head": [int(x) for x in gen_ids[:16]],
                "checksums": chks,
            })
    finally:
        eng.close()

    if args.write:
        rec = {
            "format": SELFCHECK_FORMAT,
            "yasakani": c.__version__,
            "model": info["model_id"],
            "architecture": "qwen4_moe",
            "kv_mode": cur_plan.kv_mode_name,
            "cases": got,
        }
        Path(args.write).write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print("wrote %d Qwen4 self-check reference record(s) to %s" % (len(got), args.write))
        return 0

    ref_path = Path(args.reference) if args.reference else info["root"] / "selfcheck.json"
    if not ref_path.is_file():
        print("no reference file (%s).  Pass --reference FILE or generate one with --write FILE." % ref_path)
        return 2
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    if ref.get("format") != SELFCHECK_FORMAT:
        print("the reference file has an unknown format (%r)" % ref.get("format"))
        return 2
    want = {item["name"]: item for item in ref.get("cases", [])}
    bad = 0
    for g in got:
        w = want.get(g["name"])
        if w is None:
            print("  %-14s FAIL  not in the reference file" % g["name"])
            bad += 1
        elif w["prompt_sha256"] != g["prompt_sha256"]:
            print("  %-14s FAIL  the prompt ids differ" % g["name"])
            bad += 1
        elif w["sha256"] != g["sha256"] or w["tokens"] != g["tokens"]:
            n = next((i for i, (a, b) in enumerate(zip(w.get("head", []), g["head"])) if a != b), None)
            print("  %-14s FAIL  the output differs%s" % (
                g["name"], "" if n is None else " (first different token: #%d)" % (n + 1)))
            bad += 1
        else:
            print("  %-14s PASS  (%d tokens, %d layer checksums)" % (g["name"], g["tokens"], len(g["checksums"])))
    if bad:
        print("self-check FAILED for %d case(s)." % bad)
        return 1
    print("self-check passed: Qwen4-35B-A3B reproduces the reference output.")
    return 0


# ---- dispatch --------------------------------------------------------------------------------------------------------------------
COMMANDS = {
    "info": cmd_info,
    "verify": cmd_verify,
    "selfcheck": cmd_selfcheck,
    "chat": cmd_chat,
    "serve": cmd_serve,
    "bench": cmd_bench,
}


def dispatch(name: str, args):
    """The Qwen4-35B-A3B command for ``name`` when the model folder of ``args`` is a Qwen4 folder, else None."""
    c = _cli()
    cmds = _hook("_QWEN4_COMMANDS", "COMMANDS")
    if name not in cmds:
        return None
    d = c._effective_model_dir(args)
    if not d or not c.is_qwen4_folder(d):
        return None
    args.qwen4_model_dir = Path(d)
    return cmds[name]


_ORIG_HOOKS = {
    "ple_mode": ple_mode,
    "kv_mode": kv_mode,
    "draft_policy": draft_policy,
    "folder_meta": folder_meta,
    "resolve_q4_file": resolve_q4_file,
    "resolve_files": resolve_files,
    "drafter_key": drafter_key,
    "vision_key": vision_key,
    "loop_options": loop_options,
    "plan": plan,
    "open_stack": open_stack,
    "parse_sha256sums": parse_sha256sums,
    "COMMANDS": COMMANDS,
}
