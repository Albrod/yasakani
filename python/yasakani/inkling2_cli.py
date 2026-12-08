# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""The commands info, verify, selfcheck, chat, serve and bench for an Inkling-2 model folder (yasakani/inkling2.py).  yasakani/cli.py
sends a command here when the folder's yasakani.json says ``"architecture": "inkling2"``; the Qwen3.8 path is not changed."""
from __future__ import annotations

import hashlib
import importlib
import os
import time
from pathlib import Path

from . import __version__
from . import cli_common
from . import inkling2 as ink
from . import runtime as _runtime
from ._native import YasakaniError


def _say(*a) -> None:
    from .cli import _say as say
    say(*a)


def _gb(n: float) -> str:
    return "%.2f GB" % (n / 1e9)


def refuse_unsupported(args, images: bool = False) -> None:
    """A YasakaniError for an option an Inkling-2 folder does not take.  ``images``: the command takes images (chat)."""
    cli_common.validate_family_options("inkling2", getattr(args, "cmd", None), args, say=_say, allow_image=images)


def context_of(args, pack: ink.Ink2Pack) -> int:
    """--max-ctx when it is given (256 to the model's limit), else (0.3.2) the folder's default when it fits the free GPU memory, or
    the longest context that fits (auto_context).  The choice is made once per command (serve asks before and after the load)."""
    n = getattr(args, "max_ctx", None)
    if n is not None:
        if n < 256 or n > pack.max_ctx:
            raise YasakaniError("--max-ctx must be between 256 and %d (the model's limit)" % pack.max_ctx)
        return int(n)
    if getattr(args, "ink2_auto_ctx", None) is None:
        args.ink2_auto_ctx = auto_context(args, pack)
    return args.ink2_auto_ctx


def auto_context(args, pack: ink.Ink2Pack, det=None, say=None) -> int:
    """The context of the folder without --max-ctx, from nvidia-smi's free memory of the GPU the engine uses (yasakani/gpu.py
    ink2_context): the folder's default when it fits, else the longest multiple of 4,096 that fits, never more than the default.
    One line says what was chosen.  Raises YasakaniError when not even 8,192 positions fit; without an answer of nvidia-smi the
    folder's default is used."""
    from . import gpu as gpus
    say = say or _say
    default = int(pack.default_ctx)
    if det is None:
        det = gpus.detect(getattr(args, "device", 0) or 0)
    tp_pair = gpus.tp_multi_gpu()
    tp = 2 if tp_pair is not None else 1
    g = gpus.tp_worst(det, tp_pair) if tp_pair is not None else det.worst()
    if g is None or g.free_mib is None or g.total_mib is None:
        say("context: %d tokens (the folder's default; the free GPU memory could not be read); --max-ctx sets it yourself" % default)
        return default
    draft, _ = draft_options(args)
    drafter = draft != "off" and pack.drafter is not None
    args.ink2_compute_cap = g.compute_cap
    fast = ink.fast_expected(ink.fast_mode_of(getattr(args, "fast", None)), g.compute_cap)
    files = pack.weights.stat().st_size // tp + (pack.drafter.stat().st_size if drafter else 0)
    per = gpus.ink2_bytes_per_position(ink.bytes_per_position(ink.read_config(pack.root), rotg4=fast), drafter, fast=fast, tp=tp)
    rollback = ink.rollback_positions()
    vmib = vision_mib(args, pack)
    n = gpus.ink2_context(g.free_mib, files, per, default, rollback, fast=fast, vision_mib=vmib)
    if n <= 0:
        raise YasakaniError(
            "the model does not fit in the free GPU memory (%d of %d MiB free; with a context of %d tokens it needs about %d MiB).  "
            "Close other programs that use the GPU%s, or give a smaller --max-ctx to try anyway"
            % (g.free_mib, g.total_mib, gpus.INK2_MIN_CONTEXT,
               gpus.ink2_need_mib(gpus.INK2_MIN_CONTEXT, files, per, rollback, fast=fast, vision_mib=vmib),
               ", start with --draft off (the drafter needs memory too)" if drafter else "")
            + ("; --vision off gives back the %d MiB of the image tower" % round(vmib) if vmib else ""))
    if n == default:
        say("context: %d tokens (the folder's default; %d of %d MiB of GPU memory free); --max-ctx sets it yourself"
            % (n, g.free_mib, g.total_mib))
    else:
        say("context: %d tokens, chosen from the free GPU memory (%d of %d MiB free; the folder's default %d does not fit); "
            "--max-ctx sets it yourself" % (n, g.free_mib, g.total_mib, default))
    return n


def _select_gpu(args) -> int:
    """--device N on a PC with several GPUs: the engine sees only that GPU (as for Qwen models), including device 0.
    Returns the remapped device number (0 when isolated, else the requested device)."""
    dev = int(getattr(args, "device", 0) or 0)
    from . import gpu as gpus
    from .cli import _visible_gpu
    return _visible_gpu(gpus.detect(dev), dev)


def vision_options(args):
    """(mode, per-image cap, per-request limit) of the image options.  Commands without images (selfcheck, bench) run with "off";
    chat and serve take --vision (else $YASAKANI_INK2_VISION, else auto), --vision-max-image-tokens and
    --vision-max-request-image-tokens.  A wrong value fails here, before the long load."""
    if not getattr(args, "ink2_images", False):
        return "off", None, None
    mode = ink.vision_mode_of(getattr(args, "vision", None))
    cap, req = ink.vision_limits(getattr(args, "vision_max_image_tokens", None), getattr(args, "vision_max_request_image_tokens", None))
    return mode, cap, req


def vision_mib(args, pack: ink.Ink2Pack) -> float:
    """GPU memory (MiB) the image tower will take with these options (0: it will not be loaded), for planning the context."""
    mode, cap, req = vision_options(args)
    if mode == "off":
        return 0.0
    return ink.vision_plan_mib(pack, mode, cap, req, dll=getattr(args, "dll", None))


def draft_options(args):
    """(mode, depth) of --draft / --no-draft / --draft-depth, else $YASAKANI_DRAFT / $YASAKANI_DRAFT_DEPTH; a wrong value fails here."""
    raw_draft = getattr(args, "draft", None)
    if getattr(args, "no_draft", False):
        if raw_draft is not None and str(raw_draft).strip().lower() not in ("", "off"):
            raise YasakaniError("cannot combine --no-draft with --draft %s" % raw_draft)
        raw_draft = "off"
    return ink.draft_mode_of(raw_draft), ink.draft_depth_of(getattr(args, "draft_depth", None))


def open_stack(args, warm: bool = True, images: bool = False, image_option: bool = False):
    """Folder -> (pack, engine, formatter, runner).  ``images``: the command reads images (chat, serve); the image tower is then
    loaded by the --vision rule and one line says whether image input is on (and why not); else (selfcheck, bench) it is not
    loaded.  ``image_option``: the command takes --image (chat)."""
    refuse_unsupported(args, image_option)
    args.ink2_images = images
    from .opencc_filter import attach_close_cleanup, open_converter, resolve_opencc_config
    opencc_cfg = resolve_opencc_config(args) if getattr(args, "cmd", None) in ("serve", "chat") else None
    opencc_conv = open_converter(opencc_cfg) if opencc_cfg else None
    try:
        vmode, vcap, vreq = vision_options(args)                                    # wrong image options fail before the long load
        pack = ink.Ink2Pack.load(args.model_dir_path)
    except BaseException:
        if opencc_conv is not None:
            opencc_conv.close()
        raise
    if image_option and getattr(args, "image", None) and (vmode == "off" or not pack.has_vision):   # known before the long load
        from . import inkling2_vision as V
        raise YasakaniError("--image needs image input, which is off: %s" % (ink.VISION_OFF if vmode == "off" else V.NO_TOWER))
    ctx = context_of(args, pack)
    draft, depth = draft_options(args)
    fast = ink.fast_mode_of(getattr(args, "fast", None))
    cap = getattr(args, "ink2_compute_cap", None)                               # known when the context was planned
    if cap is None and fast == "auto":                                          # --max-ctx was given: ask nvidia-smi for this line,
        try:                                                                    # before --device N pins the engine's GPU (after
            from . import gpu as gpus                                           # that, index N no longer names it)
            g = gpus.detect(getattr(args, "device", 0) or 0).worst()
            cap = g.compute_cap if g is not None else None
        except Exception:
            cap = None
    _select_gpu(args)
    if cap is None:
        cap = ink.CAP_UNKNOWN                                                   # asked (or not needed): the engine does not ask again
    rotg4 = ink.fast_expected(fast, cap)                                        # the same rule as the engine's (ink.fast_choice)
    kv = ink.bytes_per_position(ink.read_config(pack.root), rotg4=rotg4) * ctx
    _say("loading %s (%s of weights, context %d tokens, key/value cache %s) ..." % (pack.model_id, _gb(pack.weights.stat().st_size), ctx, _gb(kv)))
    t0 = time.time()
    try:
        fmt, eng, runner = ink.open_runner(pack, ctx, dll=getattr(args, "dll", None), seed0=getattr(args, "seed0", 1), warm=warm,
                                           draft=draft, draft_depth=depth, copy=getattr(args, "copy", None),
                                           copy_min=getattr(args, "copy_min", None), fast=fast, compute_cap=cap,
                                           vision=vmode, vision_max_image_tokens=vcap, vision_max_request_tokens=vreq)
    except YasakaniError as ex:
        if opencc_conv is not None:
            opencc_conv.close()
        raise YasakaniError("%s  (a smaller --max-ctx needs less GPU memory)" % ex) if "memory" in str(ex).lower() else ex
    except BaseException:
        if opencc_conv is not None:
            opencc_conv.close()
        raise
    if opencc_conv is not None:
        fmt.opencc = opencc_conv
        attach_close_cleanup(eng, opencc_conv)
        _say("output OpenCC: %s" % opencc_cfg)
    dm = eng.device_memory()
    mem = "engine allocations %s" % _gb(eng.memory_used())
    if dm:
        mem += "; device %s used of %s" % (_gb(dm[1] - dm[0]), _gb(dm[1]))
    _say("model ready in %.1f s (engine load %.1f s, %s backend; %s)" % (time.time() - t0, eng.load_seconds, eng.backend, mem))
    if pack.weights_format == "yskn":
        _say("weights: %s" % eng.weights_note)
    _say(eng.fast_note)
    _say(eng.draft_note)
    _say(eng.copy_note)
    if images:
        _say(eng.vision_note)
        allow = getattr(args, "vision_allow_local_files", None)
        if allow:
            runner.vision_allow_local_files = str(Path(allow).resolve())
    return pack, eng, fmt, runner


# ---- info / verify ---------------------------------------------------------------------------------------------------------------
def cmd_info(args) -> int:
    hooks = cli_common.hooks_from_cli_module()

    def _engine_section(_found) -> bool:
        try:
            dll = ink.find_dll(getattr(args, "dll", None))
            binding = ink.find_binding(dll)
            mod = ink.load_binding(binding)
            lib = ink.open_library(mod, dll)
            lib_info = "%s, interface version %d" % (lib.ink2_build_info().decode("utf-8", "replace"), lib.abi)
            print("engine   %s  %s  sha256 %s  (%s; uses the %s backend)" % (dll.name, hooks.human(dll.stat().st_size),
                  hashlib.sha256(dll.read_bytes()).hexdigest()[:16], lib_info, ink.backend_of(lib_info)))
            print("binding  %s  (drafter calls: %s)" % (binding.name, "yes" if all(callable(getattr(mod.Ink2Native, n, None))
                                                                                 for n in ink.DRAFT_CALLS) else "no, drafting not available"))
            caps = int(getattr(lib, "caps", 0) or 0)
            names = [n for bit, n in ((1, "packed dense matrices"), (2, "drafter"), (4, "converted drafter files"),
                                      (8, "3-bit drafter matrices"), (16, "8-bit key/value cache"),
                                      (32, "image input")) if caps & bit]
            print("         engine capabilities: %s" % (", ".join(names) if names else "none"))
            return True
        except (YasakaniError, OSError, AttributeError) as ex:
            print("engine   NOT FOUND:", ex)
            return False

    def _model_section(_found) -> bool:
        try:
            pack = ink.Ink2Pack.load(args.model_dir_path)
            src = pack.meta.get("source") or {}
            print("model    %s  (id %s, architecture inkling2, context up to %d tokens, %d by default)"
                  % (pack.root.name, pack.model_id, pack.max_ctx, pack.default_ctx))
            print("  source     %s @ %s, licence %s" % (src.get("repository"), str(src.get("revision"))[:12], src.get("license")))
            wmeta = pack.meta.get("weights") or {}
            print("  weights    %-36s %s  (%s%s)" % (pack.weights.name, hooks.human(pack.weights.stat().st_size), pack.weights_format,
                                                    ", version %s, scheme %s" % (wmeta.get("version", 2), wmeta.get("scheme"))
                                                    if pack.weights_format == "yskn" else ""))
            d = pack.drafter_entry
            if not d:
                print("  drafter    none (generation without drafting)")
            else:
                print("  drafter    %-36s %s  (%s%s)%s" % (d["file"], hooks.human((pack.root / d["file"]).stat().st_size) if pack.drafter else "-",
                                                       d.get("format", "hf-safetensors"),
                                                       ", version %s, scheme %s" % (d.get("version", 2), d.get("scheme"))
                                                       if pack.drafter_format == "yskn" else "",
                                                       "  PROBLEM: " + pack.drafter_problem if pack.drafter_problem else ""))
            print("  images     %s" % vision_line(pack))
            print("  sampling   temperature %g, top_p %g, top_k %d (generation_config.json); stop ids %s"
                  % (pack.sampling["temperature"], pack.sampling["top_p"], pack.sampling["top_k"], pack.stop_ids))
            print("  checksums  %d files listed in yasakani.json" % len(pack.sha256))
            fmt = ink.Ink2Formatter(pack.root)
            ids, _ = fmt.prompt([{"role": "user", "content": "hello"}])
            print("  tokenizer  ok (chat template renders a %d-id prompt)" % len(ids))
            sc_path = pack.root / "selfcheck.json"
            if sc_path.is_file():
                from . import selfcheck as sc
                try:
                    sc_count = len(sc.load_reference(sc_path).cases)
                    print("  selfcheck  %d case(s)" % sc_count)
                except (OSError, ValueError):
                    print("  selfcheck  %d case(s)" % len(ink.selfcheck_cases(pack)))
            else:
                print("  selfcheck  no selfcheck.json")
            return True
        except (YasakaniError, ImportError, OSError, ValueError) as ex:
            print("model    PROBLEM:", ex)
            return False

    return cli_common.run_info(
        modules=("numpy", "tokenizers", "jinja2"),
        engine_fn=_engine_section,
        model_fn=_model_section,
        hooks=hooks,
        import_module=importlib.import_module,
        show_build_note=False,
        show_gpu_details=False,
    )


def vision_line(pack: ink.Ink2Pack) -> str:
    """What `yasakani info` says about the folder's image tower."""
    from .cli import _human
    if pack.vision_entry:
        f = pack.vision_file
        if f is None or not f.is_file():
            return "the image tower %s is listed in yasakani.json but missing (text only until it is there)" % pack.vision_entry["file"]
        return "image tower %s  %s  (still images; chat and serve read them unless --vision off)" % (f.name, _human(f.stat().st_size))
    if pack.has_vision:
        return "image tower inside %s  (still images; chat and serve read them unless --vision off)" % pack.weights.name
    return "none (text only: this folder has no image tower)"


def cmd_verify(args) -> int:
    from .cli import _human
    pack = ink.Ink2Pack.load(args.model_dir_path)
    if not pack.sha256:
        print("no checksums are listed for this folder (yasakani.json without \"sha256\").")
        return 2
    print("checking %d files (reads about %s) ..." % (len(pack.sha256), _human(sum(pack.sizes.values()))))
    res = pack.verify(progress=lambda n, ok: print("  %-36s %s" % (n, "OK" if ok else "DIFFERENT"), flush=True))
    drop_fn = getattr(_runtime, "drop_page_cache", lambda _p: None)
    for n in pack.sha256:
        drop_fn(pack.root / n)
    bad = [n for n, ok in res.items() if not ok]
    print("all files match." if not bad else "%d file(s) differ: %s  (convert the folder again)" % (len(bad), ", ".join(bad)))
    if pack.weights_format == "yskn" and pack.weights.is_file():
        try:
            tbad = pack.check_tensors()
        except ValueError as ex:                          # ink2_yskn.FormatError: the header itself is damaged
            print("tensors: %s cannot be read: %s" % (pack.weights.name, ex))
            return 1
        if tbad:
            print("tensors: the CRC-32 of %d tensor(s) of %s differs: %s" % (len(tbad), pack.weights.name, ", ".join(tbad[:8])
                                                                            + (" ..." if len(tbad) > 8 else "")))
            return 1
        print("tensors: the CRC-32 of every tensor of %s matches." % pack.weights.name)
    if pack.drafter_format == "yskn" and pack.drafter is not None:
        try:
            dbad = pack.check_drafter()
        except ValueError as ex:                          # ink2_yskn.FormatError
            print("drafter: %s cannot be read: %s" % (pack.drafter.name, ex))
            return 1
        if dbad:
            print("drafter: the CRC-32 of %d tensor(s) of %s differs: %s" % (len(dbad), pack.drafter.name, ", ".join(dbad[:8])
                                                                            + (" ..." if len(dbad) > 8 else "")))
            return 1
        print("drafter: the CRC-32 of every tensor of %s matches." % pack.drafter.name)
    return 0 if not bad else 1


# ---- selfcheck --------------------------------------------------------------------------------------------------------------------
INK2_SELFCHECK_CASES = (
    {
        "name": "english",
        "messages": [{"role": "user", "content": "How many days are there in a week? Answer in one sentence."}],
        "template_kwargs": {"reasoning_effort": "none"},
    },
    {
        "name": "japanese",
        "messages": [{"role": "user", "content": "日本で一番高い山は何ですか。理由も一文で教えてください。"}],
        "template_kwargs": {"reasoning_effort": "none"},
    },
    {
        "name": "code",
        "messages": [{"role": "user", "content": "Write a Python function is_even(n) that returns True when n is even."}],
        "template_kwargs": {"reasoning_effort": "none"},
    },
)
INK2_SELFCHECK_TOKENS = 48


def selfcheck_fast(args) -> str:
    """The --fast value of the self-check: the one given on its command line, else "off".  The reference tokens are those of the
    standard path.  The fast path can pick another token at a near tie, and its order of sums depends on the GPU, so a self-check
    without --fast compares the standard path on every GPU, whatever $YASAKANI_INK2_FAST says."""
    v = getattr(args, "fast", None)
    return v if v not in (None, "") else "off"


def _ink2_greedy_case(eng, fmt, messages, template_kwargs, n_tokens: int):
    import numpy as np
    p_ids = [int(x) for x in fmt.encode(fmt.render(messages, **(template_kwargs or {})))]
    eng.reset()
    t0 = time.perf_counter()
    logits, _ = eng.read_prompt(p_ids)
    got_ids = []

    def on_token(tok: int):
        got_ids.append(int(tok))
        return ink.END if len(got_ids) >= n_tokens else None

    passes = ink.generate(eng, int(np.argmax(logits)), on_token)
    dt = time.perf_counter() - t0
    eng.reset()
    return p_ids, got_ids, passes, dt


def cmd_selfcheck(args) -> int:
    from . import gpu as gpus
    from . import selfcheck as sc

    refuse_unsupported(args)
    pack = ink.Ink2Pack.load(args.model_dir_path)
    write_path = getattr(args, "write", None)

    ref_obj = None
    if not write_path:
        ref_path = Path(args.reference) if getattr(args, "reference", None) else pack.root / "selfcheck.json"
        if not ref_path.is_file():
            print("no reference file (%s).  Pass --reference FILE or generate one with --write FILE." % ref_path)
            return sc.RC_INVALID
        try:
            ref_obj = sc.load_reference(ref_path)
        except (OSError, ValueError) as ex:
            print("cannot read the reference file %s: %s" % (ref_path, ex))
            return sc.RC_INVALID
        if ref_obj.architecture != ink.ARCHITECTURE:
            print("%s is not an Inkling-2 reference file" % ref_path)
            return sc.RC_INVALID
        if not ref_obj.cases:
            print("the reference file has no cases")
            return sc.RC_INVALID

    if getattr(args, "fast", None) in (None, ""):
        args.fast = selfcheck_fast(args)
        _say("self-check: comparing the standard path (the reference is of this path; --fast on compares the fast path instead)")

    det = None
    try:
        det = gpus.detect(getattr(args, "device", 0) or 0)
    except Exception:
        det = None

    pack, eng, fmt, _runner = open_stack(args, warm=False)
    try:
        if write_path:
            source_cases = []
            if getattr(args, "reference", None):
                try:
                    src_ref = sc.load_reference(args.reference)
                    for cref in src_ref.cases:
                        if cref.messages is not None:
                            source_cases.append((cref.name, cref.messages, cref.template_kwargs, cref.token_count or INK2_SELFCHECK_TOKENS))
                except (OSError, ValueError):
                    source_cases = []
            if not source_cases:
                source_cases = [
                    (c["name"], c["messages"], c["template_kwargs"], INK2_SELFCHECK_TOKENS)
                    for c in INK2_SELFCHECK_CASES
                ]
            got = []
            for name, messages, tkw, n_toks in source_cases:
                p_ids, got_ids, _passes, _dt = _ink2_greedy_case(eng, fmt, messages, tkw, max(1, int(n_toks)))
                got.append({
                    "name": name,
                    "messages": messages,
                    "template_kwargs": dict(tkw or {}),
                    "_prompt": p_ids,
                    "_ids": got_ids,
                })
            gpu_name = det.gpu.name if (det is not None and getattr(det, "gpu", None) is not None) else None
            rec = sc.ink2_reference_record(eng, got, model_id=pack.model_id, version=__version__, gpu=gpu_name)
            Path(write_path).write_text(sc.dumps(rec) + "\n", encoding="utf-8")
            print("wrote %d Inkling-2 self-check reference record(s) to %s" % (len(got), write_path))
            return sc.RC_EXACT_PASS

        assert ref_obj is not None
        want_map = ref_obj.case_map()
        has_forced = all(sc.forced_data_of(c) is not None for c in ref_obj.cases)
        other = det is not None and bool(getattr(det, "untested", False))

        got = []
        bad = differs = 0
        for cref in ref_obj.cases:
            msgs = cref.messages or []
            tkw = cref.template_kwargs or {}
            p_ids = [int(x) for x in fmt.encode(fmt.render(msgs, **tkw))]
            if cref.prompt_ids is not None:
                prompt_ok = (p_ids == list(cref.prompt_ids))
            elif cref.prompt_sha256:
                prompt_ok = (sc.ids_sha(p_ids) == cref.prompt_sha256)
            else:
                prompt_ok = True
            if not prompt_ok:
                print("  %-10s FAIL  the prompt ids differ (tokenizer or chat template are not the reference ones)" % cref.name)
                bad += 1
                continue
            want_ids = list(cref.ids or [])
            n_toks = max(1, len(want_ids) or cref.token_count or INK2_SELFCHECK_TOKENS)
            _, got_ids, passes, dt = _ink2_greedy_case(eng, fmt, msgs, tkw, n_toks)
            got.append({
                "name": cref.name,
                "tokens": len(got_ids),
                "sha256": sc.ids_sha(got_ids),
                "head": got_ids[:16],
                "_prompt": p_ids,
                "_ids": got_ids,
            })
            per_pass = ", %.2f tokens per pass" % (len(got_ids) / passes) if getattr(eng, "drafting", False) and passes else ""
            if want_ids and got_ids == want_ids:
                print("  %-10s PASS  (%d prompt ids, %d tokens equal to the reference, %.2f s%s)" % (
                    cref.name, len(p_ids), len(want_ids), dt, per_pass))
            else:
                n = next((i for i, (a, b) in enumerate(zip(got_ids, want_ids)) if a != b), min(len(got_ids), len(want_ids)))
                print("  %-10s %s  the output differs from token #%d on: %r" % (
                    cref.name, "DIFF" if has_forced else "FAIL", n + 1, fmt.decode(got_ids)))
                differs += 1

        if bad or (differs and not has_forced):
            print("self-check FAILED.")
            return sc.RC_FAIL

        rc = sc.RC_EXACT_PASS
        if (differs or other) and has_forced:
            cr = sc.ink2_close_check(eng, got, ref_obj)
            for line in sc.close_lines(cr):
                print(line)
            tol = sc.thresholds_to_tolerance(ref_obj.thresholds)
            fails = cr.failures(tol)
            if fails:
                print("self-check FAILED: %s." % "; ".join(fails))
                return sc.RC_FAIL
            rc = sc.RC_CLOSE_PASS if differs else sc.RC_EXACT_PASS

        cons_spec = ref_obj.consistency if isinstance(ref_obj.consistency, dict) else None
        probe_prompt = (cons_spec.get("prompt_ids") if cons_spec else None) or (got[0]["_prompt"] if got else [])
        probe_tokens = (cons_spec.get("probe_tokens") if cons_spec else None) or (got[0]["_ids"][:sc.M8_ROWS] if got else [])
        bc = sc.ink2_m1_vs_m8_consistency(eng, probe_prompt, probe_tokens)
        for line in sc.batch_consistency_lines(bc):
            print(line)
        bc_fails = bc.failures(ref_obj.thresholds)
        if bc_fails:
            print("self-check FAILED: %s." % "; ".join(bc_fails))
            return sc.RC_FAIL

        if rc == sc.RC_CLOSE_PASS:
            print("self-check passed within the tolerances (exit code 3): Inkling-2 predictions match the reference.")
        else:
            print("self-check passed: the output equals the reference.")
        return rc
    finally:
        eng.close()


# ---- chat -------------------------------------------------------------------------------------------------------------------------
CHAT_HELP = """commands:  /exit  quit      /reset  forget the conversation      /think on|off  thinking on or off (default on)
           /effort none|minimal|low|medium|high|xhigh|max  how long the model thinks (default: the template's 0.9)
           /image PATH  an image for the next message (when image input is on)
           /help  this text      Ctrl+C while it writes: stop the answer"""


def read_image_file(path) -> tuple:
    """--image PATH or /image PATH -> (file bytes, name).  A missing, unreadable or too large file is a YasakaniError naming it.
    Only the file the user names is read."""
    from . import inkling2_vision as V
    f = Path(str(path).strip().strip('"'))
    if not f.is_file():
        raise YasakaniError("image file not found: %s" % f)
    try:
        with f.open("rb") as fh:
            data = fh.read(V.MAX_IMAGE_BYTES + 1)
    except OSError as ex:
        raise YasakaniError("cannot read the image file %s (%s)" % (f, ex.strerror or type(ex).__name__))
    if len(data) > V.MAX_IMAGE_BYTES:
        raise YasakaniError("the image file %s is larger than %d MiB" % (f, V.MAX_IMAGE_BYTES >> 20))
    if not data:
        raise YasakaniError("the image file %s is empty" % f)
    return data, f.name


def prepare_image(runner, data: bytes, name: str):
    """File bytes -> the content part of one image for the next user message ({"type": "image", "image": PreparedImage}).  The
    image is decoded and checked here (and shrunk when it has more image tokens than the per-image cap; one line says so).
    A YasakaniError when image input is off or the file is not a usable still image."""
    from . import inkling2_vision as V
    st = getattr(runner, "vision", None)
    if st is None:
        raise YasakaniError("--image needs image input, which is off: %s"
                            % (getattr(runner.engine, "vision_problem", "") or V.NO_TOWER))
    try:
        im = V.prepare_image(data, st.max_image_tokens)
    except V.VisionError as ex:
        raise YasakaniError("image %s: %s" % (name, ex)) from None
    except ImportError as ex:                       # Pillow is missing
        raise YasakaniError("image %s: %s" % (name, ex)) from None
    if im.shrunk:
        _say("%s: %s" % (name, im.describe(st.max_image_tokens)))
    else:
        _say("%s: image %dx%d, %d image tokens" % (name, im.width, im.height, im.tokens))
    return {"type": "image", "image": im}


def user_message(text: str, images: list) -> dict:
    """The user message of the chat: the images first (in the order given), then the text; without images a plain string."""
    if not images:
        return {"role": "user", "content": text}
    return {"role": "user", "content": list(images) + [{"type": "text", "text": text}]}


def _chat_params(args, pack, messages, kw):
    from .chat import ChatParams
    s = pack.sampling
    return ChatParams(messages=[dict(m) for m in messages], max_tokens=args.max_tokens,
                      temperature=s["temperature"] if args.temperature is None else args.temperature,
                      top_p=s["top_p"] if args.top_p is None else args.top_p,
                      top_k=s["top_k"] if args.top_k is None else args.top_k, seed=args.seed, template_kwargs=dict(kw))


def cmd_chat(args) -> int:
    if getattr(args, "effort", None) and args.effort not in ink.EFFORTS:
        raise YasakaniError("--effort for Inkling-2 must be one of %s" % ", ".join(ink.EFFORTS))
    pending = [read_image_file(x) for x in (getattr(args, "image", None) or [])]     # a bad file fails before the long load
    pack, eng, fmt, runner = open_stack(args, warm=True, images=True, image_option=True)
    try:
        pending = [prepare_image(runner, data, name) for data, name in pending]
    except YasakaniError:
        eng.close()
        raise
    kw = {}
    if args.no_think:
        kw["enable_thinking"] = False
    if args.effort:
        kw["reasoning_effort"] = args.effort
    s = pack.sampling
    sampling = {
        "temperature": s["temperature"] if args.temperature is None else args.temperature,
        "top_p": s["top_p"] if args.top_p is None else args.top_p,
        "top_k": s["top_k"] if args.top_k is None else args.top_k,
    }

    def _attach(raw_path: str):
        data, name = read_image_file(raw_path)
        return prepare_image(runner, data, name)

    def _format_stats(u, _parts, _args) -> str:
        tps = (u.completion_tokens / (u.gen_ms / 1000.0)) if u.gen_ms > 0 else 0.0
        vis = getattr(u, "vision", None) or {}
        return "\n\n[%d tokens, %.1f tokens/s%s, prompt %d tokens%s in %.2f s%s, %s]" % (
            u.completion_tokens, tps, ", %.2f tokens per pass" % u.spec["tokens_per_pass"] if u.spec else "",
            u.prompt_tokens, " (%d image tokens)" % vis["image_tokens"] if vis.get("image_tokens") else "", u.prompt_ms / 1000.0,
            " (%d kept from the last turn)" % u.cached_tokens if u.cached_tokens else "",
            "complete" if u.finish == "stop" else "hit the length limit")

    def _on_trunc(_u, _parts) -> str:
        return ("\n(the limit of %d tokens was reached while the model was still thinking, so no answer was written.  "
                "/effort low shortens the thinking, /think off skips it, --max-tokens raises the limit)" % args.max_tokens)

    return cli_common.run_chat(
        args,
        family="inkling2",
        eng=eng,
        runner=runner,
        sampling=sampling,
        chat_help=CHAT_HELP,
        banner="YASAKANI chat (%s) - type /help for commands, /exit to quit." % pack.model_id,
        initial_kw=kw,
        initial_images=pending,
        supports_images=True,
        no_image_reason=getattr(eng, "vision_problem", "") or "image input is off",
        attach_image=_attach,
        build_user_message=user_message,
        format_stats=_format_stats,
        on_thinking_truncated=_on_trunc,
        one_shot=getattr(args, "ask", None),
        strip_assistant=False,
        drop_images_on_request_error=True,
    )


# ---- serve ------------------------------------------------------------------------------------------------------------------------
def cmd_serve(args) -> int:
    from .cli import _conv_cache_unused_note, _resolve_serve_conv_cache_mib, _serve_default_seed, _setup_conv_cache
    from .conv_cache import contract_missing
    from .server import ServerConfig
    refuse_unsupported(args)
    default_seed = _serve_default_seed(args)
    _, prefix_cache_mb = cli_common.validate_serve_args(args)
    conv_mib, conv_explicit = _resolve_serve_conv_cache_mib(args)
    args.ink2_images = True
    vision_options(args)                         # wrong image options fail before the server starts
    pack = ink.Ink2Pack.load(args.model_dir_path)
    context_of(args, pack)
    cfg = ServerConfig(host=args.host, port=args.port, api_key=args.api_key, model_id=pack.model_id,
                       default_max_tokens=args.default_max_tokens, max_tokens_cap=args.max_tokens_cap,
                       hf_inkling2=True, prefix_cache_mb=prefix_cache_mb, default_seed=default_seed)
    cfg.sampling_defaults = dict(pack.sampling)
    cfg.effort_aliases = dict(ink.EFFORT_ALIASES)
    cfg.keep_tool_ids = True                     # the chat template finds the function of a tool result through its tool_call_id
    cfg.vision_parts = True                      # image parts go to the runner, which checks them (and refuses them without the tower)

    def _setup(_state, cur_cfg, base: str):
        _pack, eng, _fmt, runner = open_stack(args, warm=not args.no_warmup, images=True)
        cur_cfg.vision_problem = getattr(eng, "vision_problem", "") or ""
        if conv_mib > 0:
            if not contract_missing(eng) and bool(getattr(eng, "supports_state", False)):
                note = _setup_conv_cache(eng, conv_mib)
                if note:
                    _say(note)
            elif conv_explicit:
                note = _setup_conv_cache(eng, conv_mib) if not contract_missing(eng) else _conv_cache_unused_note(conv_mib)
                if note:
                    _say(note)
        ready = [
            "ready: OpenAI-compatible API at %s/v1   (model id %r%s; one request at a time, text, tool calls%s)"
            % (base, cur_cfg.model_id, ", API key required" if cur_cfg.api_key else "",
               " and images" if runner.vision is not None else "")
        ]
        return eng, runner, None, ready

    return cli_common.run_serve(args, cfg, _setup, thread_name="http")


# ---- bench ------------------------------------------------------------------------------------------------------------------------
def bench_settings(eng) -> dict:
    """The fast and copy settings the engine runs with (bench --json; 0.3.4): the mode asked, whether the fast path and its NVFP4
    part run, the copy mode and its shortest match."""
    copying = bool(getattr(eng, "copying", False))
    return dict(fast=dict(mode=getattr(eng, "fast_mode", None), on=bool(getattr(eng, "fast", False)),
                          nvfp4_prompt=bool(getattr(eng, "fast_nvfp4", False)), compute_cap=_cc_text(getattr(eng, "compute_cap", None))),
                copy=dict(mode=getattr(eng, "copy_mode", "off"), on=copying,
                          min_match=getattr(eng, "copy_min", None) if copying else None))


def _cc_text(cc):
    return "%d.%d" % tuple(cc) if cc and tuple(cc) != ink.CAP_UNKNOWN else None


def _bench_edit(args) -> int:
    from . import editbench
    from . import gpu as gpus
    hooks = cli_common.hooks_from_cli_module()
    if getattr(args, "prompts_file", None) or getattr(args, "n", None) is not None:
        raise YasakaniError("--prompts-file and --n do not apply to --edit: each edit task has its own prompt and output limit")
    tasks = editbench.load_tasks()
    pack, eng, _fmt, runner = open_stack(args, warm=True)
    gpu_info = None
    try:
        det = gpus.detect(getattr(args, "device", 0) or 0)
        gpu_info = det.gpu if det is not None else None
    except Exception:
        gpu_info = None
    return editbench.run_cli(
        args,
        version=__version__,
        pack=pack,
        eng=eng,
        runner=runner,
        tasks=tasks,
        gpu=gpu_info,
        gpu_lines=hooks.gpu_lines(),
        architecture="inkling2",
    )


def cmd_bench(args) -> int:
    from .cli import _load_prompts, _validate_bench_args
    refuse_unsupported(args)
    _validate_bench_args(args)
    if getattr(args, "edit", False):
        return _bench_edit(args)
    n_tokens = 256 if args.n is None else args.n
    prompts = _load_prompts(args.prompts_file)
    pack, eng, _fmt, runner = open_stack(args, warm=True)
    hooks = cli_common.hooks_from_cli_module()

    def _row_builder(name: str, run_no: int, u) -> dict:
        tps = u.completion_tokens / (u.gen_ms / 1000.0) if u.gen_ms > 0 else 0.0
        row = dict(test=name, run=run_no, prompt_tokens=u.prompt_tokens, tokens=u.completion_tokens,
                   seconds=round(u.gen_ms / 1000.0, 3), prompt_seconds=round(u.prompt_ms / 1000.0, 3), tokens_per_s=round(tps, 1))
        if u.spec:
            row.update(tokens_per_pass=round(u.spec["tokens_per_pass"], 2), draft_n=u.draft_n, draft_n_accepted=u.draft_n_accepted)
        return row

    def _row_printer(r: dict) -> str:
        return "%-12s run %d  prompt %5d (%.2f s)  generated %5d  %7.1f tokens/s%s" % (
            r["test"], r["run"], r["prompt_tokens"], r["prompt_seconds"], r["tokens"], r["tokens_per_s"],
            "  %.2f tokens per pass" % r["tokens_per_pass"] if "tokens_per_pass" in r else "")

    return cli_common.run_bench(
        args,
        eng=eng,
        runner=runner,
        prompts=prompts,
        n_tokens=n_tokens,
        row_builder=_row_builder,
        row_printer=_row_printer,
        json_payload_fn=lambda rows, mean: dict(
            version=__version__, model=pack.model_id, gpu=hooks.gpu_lines(), tokens_per_test=n_tokens,
            runs=rows, mean_tokens_per_s=round(mean, 1), drafter=eng.draft_note, **bench_settings(eng),
        ),
        summary_fn=lambda rows, mean: "mean over %d run(s): %.1f tokens/s   (greedy, thinking %s, %d tokens each; %s)" % (
            len(rows), mean, "on" if args.think else "off", n_tokens, eng.draft_note),
        hooks=hooks,
    )


def cmd_report(args) -> int:
    from . import report
    return report.run_report(args)


COMMANDS = dict(info=cmd_info, verify=cmd_verify, selfcheck=cmd_selfcheck, chat=cmd_chat, serve=cmd_serve, bench=cmd_bench,
                report=cmd_report)


def dispatch(name: str, args):
    """The Inkling-2 command for ``name`` when the model folder of ``args`` is an Inkling-2 folder, else None."""
    from .cli import _effective_model_dir
    d = _effective_model_dir(args)
    if name not in COMMANDS or not d or not ink.is_inkling2(d):
        return None
    args.model_dir_path = Path(d)
    return COMMANDS[name]
