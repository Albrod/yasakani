# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""``yasakani report``: capability-driven hardware, edit benchmark, wide-copy (where supported), and self-check v2 report across all 4 model families (Qwen3.8, Gemma 4, Qwen4, Inkling-2), formatted as Markdown or JSON.

1. Machine and versions: GPU, compute capability, memory, SMs, driver and its mode, power limit, clocks, whether a display is
   attached, OS, package, engine library (SHA-256 prefix and build info), the code the GPU runs, the model and architecture.
2. Wide copy check (``yasakani/widecheck.py``): run on families whose catalog spec has ``supports_wide=True`` (Qwen3.8), and
   cleanly recorded as ``"skipped"`` on families where wide copy passes are not applicable (Gemma 4, Qwen4, Inkling-2).
3. The three edit tasks of ``yasakani bench --edit``: ABBA wide-column comparison on wide-capable models, or standard
   edit-bench runs on non-wide families.
4. Self-check v2: fixed prompt verification against the reference, teacher-forced NLL close-check on non-reference GPUs,
   and self-consistency (wide 64-vs-16 on Qwen3.8, M=1-vs-M=8 on Qwen4 and Inkling-2).

Never in the report: the GPU's UUID, paths, the user or computer name, the environment.  The engine library is named by its file
name, the first 16 hex digits of its SHA-256 and its build info.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import __version__, BUILD_NOTE
from . import models_catalog
from . import widecheck
from ._native import YasakaniError

COLUMNS = ("off", "checked", "all")


def _say(msg: str) -> None:
    import sys
    print(msg, file=sys.stderr, flush=True)


def _abba(rounds: int) -> List[str]:
    return ["off", "checked", "all", "all", "checked", "off"] * max(1, int(rounds))


def _mismatch(res) -> bool:
    return res is not None and getattr(res, "status", "") == "mismatch"


def _switch(runner, mask: int, times) -> None:
    """Set the widths, build their graphs and run one short generation (its graphs too: on RTX 30 / 40 opening or closing every width
    changes how passes of 17..64 rows are computed, and the graphs are made again), then reset (no prompt snapshot is kept)."""
    eng = runner.engine
    eng.set_wide(mask, times)
    eng.prepare_wide()
    eng.reset()
    eng.generate(runner.fmt.encode("warm-up"), 33)
    eng.reset()


def capabilities_for(arch: str) -> Tuple[models_catalog.FamilySpec, Dict[str, Any]]:
    """Resolve the :class:`models_catalog.FamilySpec` and JSON-serializable capabilities dict for ``arch``."""
    spec = models_catalog.get_family(arch)
    caps = dict(
        architecture=spec.arch_id,
        dll_kind=spec.dll_kind,
        supports_wide=bool(spec.supports_wide),
        supports_editbench=bool(spec.supports_editbench),
        supports_vision=bool(spec.supports_vision),
        supports_loop=bool(spec.supports_loop),
    )
    return spec, caps


def bench_columns(eng, runner, tasks, res, st, rounds: int = 1, progress=None) -> Dict[str, object]:
    """The edit tasks with the widths of each column.  Returns {"masks", "rows", "same_as"}."""
    from . import editbench
    allm = 0 if _mismatch(res) else widecheck.mask_of(st.checkable_widths)    # after a mismatch no width is opened again
    masks = {"off": 0, "checked": res.mask if res is not None else allm, "all": allm}
    same_as = {}
    if masks["checked"] == masks["off"]:
        same_as["checked"] = "off"
    if masks["all"] == masks["checked"]:
        same_as["all"] = "checked"
    elif masks["all"] == masks["off"]:
        same_as["all"] = "off"
    times = (res.times_us or None) if res is not None else None
    rows = []
    for k, col in enumerate(_abba(rounds)):
        if col in same_as:
            continue
        _switch(runner, masks[col], times)
        for task in tasks:
            need = editbench.needed_context(runner, task, False)
            if need > eng.max_ctx:
                rows.append(dict(column=col, block=k, task=task.name, title=task.title, skipped=need))
                continue
            r = editbench.run_task(runner, task, False, k + 1)
            r.update(column=col, block=k)
            rows.append(r)
            if progress:
                progress("  %-8s %-17s %7.1f tok/s  %5d tokens  %3d wide passes  %s" % (
                    col, task.title, r["tokens_per_s"], r["tokens"], r["wide_passes"], "= expected" if r["same"] else "differs"))
    eng.set_wide(masks["checked"], times)
    eng.prepare_wide()
    return dict(masks=masks, rows=rows, same_as=same_as)


def bench_standard(eng, runner, tasks, rounds: int = 1, progress=None) -> Dict[str, object]:
    """Run ``bench --edit`` tasks for model families without wide-copy ABBA columns (Gemma 4, Qwen4, Inkling-2)."""
    from . import editbench
    rows = []
    n_rounds = max(1, int(rounds))
    max_ctx = getattr(eng, "max_ctx", None)
    for k in range(n_rounds):
        for task in tasks:
            need = editbench.needed_context(runner, task, False)
            if max_ctx is not None and need > max_ctx:
                rows.append(dict(column="standard", block=k, task=task.name, title=task.title, skipped=need))
                continue
            r = editbench.run_task(runner, task, False, k + 1)
            r.update(column="standard", block=k)
            rows.append(r)
            if progress:
                progress("  %-8s %-17s %7.1f tok/s  %5d tokens  %.2f tok/pass  %s" % (
                    "edit", task.title, r["tokens_per_s"], r["tokens"], r["tokens_per_pass"],
                    "= expected" if r["same"] else "differs"))
    return dict(mode="standard", rounds=n_rounds, rows=rows)


def selfcheck_part(eng, fmt, pack, st, *, family_spec: Optional[models_catalog.FamilySpec] = None) -> Dict[str, object]:
    """The reference cases (same output or not, and on another GPU than the RTX 5090 the predictions within the tolerances) and the
    self-consistency check with every width open (none after a mismatch of the check: the self-consistency check then fails)."""
    from . import selfcheck as sc
    out: Dict[str, object] = {}
    got = sc.run(eng, fmt)
    ref_path = Path(pack.root) / "selfcheck.json"
    cases = []
    if ref_path.is_file():
        ref_raw = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_obj = sc.normalize_reference(ref_raw) if ref_raw.get("format") in sc.SUPPORTED_FORMATS else None
        want = {c["name"]: c for c in ref_raw.get("cases", [])}
        differs = 0
        for g in got:
            w = want.get(g["name"])
            if w is None:
                cases.append(dict(name=g["name"], result="not in the reference"))
            elif w.get("sha256") == g["sha256"] and w.get("tokens") == g["tokens"]:
                cases.append(dict(name=g["name"], result="same", tokens=g["tokens"]))
            else:
                n = next((i for i, (a, b) in enumerate(zip(w.get("head", []), g["head"])) if a != b), None)
                cases.append(dict(name=g["name"], result="differs", first_diff=None if n is None else n + 1))
                differs += 1
        out["reference"] = cases
        if differs and getattr(eng, "supports_forced", False) and len(sc.full_data(ref_raw)) >= len(got):
            cr = sc.close_check(eng, got, ref_raw)
            tol = sc.thresholds_to_tolerance(ref_obj.thresholds) if ref_obj is not None else None
            out["close"] = dict(lines=[ln.strip() for ln in sc.close_lines(cr)], failures=cr.failures(tol))
    else:
        out["reference"] = [dict(name="-", result="no selfcheck.json next to the model files")]
    supports_wide = True if family_spec is None else bool(family_spec.supports_wide)
    if supports_wide and getattr(eng, "supports_forced", False) and st is not None and st.allowed:
        keep = st.mask
        eng.set_wide(0 if _mismatch(eng.wide_result) else widecheck.mask_of(st.checkable_widths))
        try:
            c = sc.consistency(eng, fmt)
        finally:
            eng.set_wide(keep)
        out["consistency"] = dict(lines=[ln.strip() for ln in sc.consistency_lines(c)], failures=c.failures(),
                                  wide_checked=c.wide_checked, positions=c.wide_positions, argmax_diff=c.wide_argmax_diff,
                                  nll_diff=c.wide_nll_diff, wide_passes=c.wide_passes, max_rows=c.max_rows)
    elif not supports_wide:
        arch_label = family_spec.arch_id if family_spec is not None else "this architecture"
        out["consistency"] = dict(status="skipped", reason="wide copy consistency not applicable for %s" % arch_label,
                                  wide_checked=False, failures=[])
    return out


def selfcheck_part_qwen4(eng, fmt, info: Mapping[str, Any]) -> Dict[str, object]:
    """Self-check v2 section for Qwen4-35B-A3B (exact check, ``verify_nll`` close-check, M=1 vs M=8 consistency)."""
    from . import qwen4_cli
    from . import selfcheck as sc
    out: Dict[str, object] = {}
    got: List[dict] = []
    for name, messages, kw, n_steps in qwen4_cli.SELFCHECK_CASES:
        p_ids, _ = fmt.prompt(messages, **kw)
        gen_ids, chks = eng.selfcheck(p_ids, n_steps=n_steps)
        ids_list = [int(x) for x in gen_ids]
        got.append(dict(
            name=name,
            prompt_tokens=len(p_ids),
            prompt_sha256=sc.ids_sha(p_ids),
            tokens=len(ids_list),
            sha256=sc.ids_sha(ids_list),
            head=ids_list[:16],
            checksums=chks,
            _prompt=[int(x) for x in p_ids],
            _ids=ids_list,
        ))
    ref_path = Path(info["root"]) / "selfcheck.json"
    ref_obj = None
    if ref_path.is_file():
        try:
            ref_obj = sc.load_reference(ref_path)
        except (OSError, ValueError) as ex:
            out["reference"] = [dict(name="-", result="unreadable selfcheck.json (%s)" % ex)]
        else:
            want = ref_obj.case_map()
            cases = []
            differs = 0
            for g in got:
                w = want.get(g["name"])
                if w is None:
                    cases.append(dict(name=g["name"], result="not in the reference"))
                elif w.prompt_sha256 and w.prompt_sha256 != g["prompt_sha256"]:
                    cases.append(dict(name=g["name"], result="prompt differs"))
                elif w.sha256 == g["sha256"] and w.token_count == g["tokens"]:
                    cases.append(dict(name=g["name"], result="same", tokens=g["tokens"]))
                else:
                    n = next((i for i, (a, b) in enumerate(zip(w.head, g["head"])) if a != b), None)
                    cases.append(dict(name=g["name"], result="differs", first_diff=None if n is None else n + 1))
                    differs += 1
            out["reference"] = cases
            has_forced = all(sc.forced_data_of(want[g["name"]]) is not None for g in got if g["name"] in want)
            if differs and has_forced and callable(getattr(eng, "verify_nll", None)):
                cr = sc.qwen4_close_check(eng, got, ref_obj)
                tol = sc.thresholds_to_tolerance(ref_obj.thresholds)
                out["close"] = dict(lines=[ln.strip() for ln in sc.close_lines(cr)], failures=cr.failures(tol))
    else:
        out["reference"] = [dict(name="-", result="no selfcheck.json next to the model files")]

    cons_spec = ref_obj.consistency if ref_obj is not None and isinstance(ref_obj.consistency, dict) else None
    probe_prompt = (cons_spec.get("prompt_ids") if cons_spec else None) or (got[0]["_prompt"] if got else [])
    probe_tokens = (cons_spec.get("probe_tokens") if cons_spec else None) or (got[0]["_ids"][:sc.M8_ROWS] if got else [])
    bc = sc.qwen4_m1_vs_m8_consistency(eng, probe_prompt, probe_tokens)
    tol_map = ref_obj.thresholds if ref_obj is not None else {}      # no file: the family limit of the result
    out["consistency"] = dict(
        kind="m1_vs_m8",
        status="skipped" if bc.skipped else ("passed" if not bc.failures(tol_map) else "failed"),
        reason=bc.skip_reason if bc.skipped else "",
        lines=[ln.strip() for ln in sc.batch_consistency_lines(bc)],
        failures=bc.failures(tol_map),
        wide_checked=False,
        probe_tokens=bc.probe_tokens,
        top1_matches=bc.top1_matches,
        max_abs_logit_diff=bc.max_abs_logit_diff if bc.max_abs_logit_diff != float("inf") else None,
    )
    return out


def selfcheck_part_inkling2(eng, fmt, pack) -> Dict[str, object]:
    """Self-check v2 section for Inkling-2 (exact check, ``step_many`` NLL close-check, M=1 vs M=8 consistency)."""
    import numpy as np
    from . import inkling2 as ink
    from . import inkling2_cli
    from . import selfcheck as sc

    out: Dict[str, object] = {}
    ref_path = Path(pack.root) / "selfcheck.json"
    ref_obj = None
    if ref_path.is_file():
        try:
            ref_obj = sc.load_reference(ref_path)
        except (OSError, ValueError) as ex:
            out["reference"] = [dict(name="-", result="unreadable selfcheck.json (%s)" % ex)]

    got: List[dict] = []
    if ref_obj is not None and ref_obj.cases:
        cases_out = []
        differs = 0
        for cref in ref_obj.cases:
            msgs = cref.messages or []
            p_ids = fmt.encode(fmt.render(msgs, **(cref.template_kwargs or {})))
            want_ids = list(cref.ids or [])
            if cref.prompt_ids is not None and p_ids != cref.prompt_ids:
                cases_out.append(dict(name=cref.name, result="prompt differs"))
                continue
            eng.reset()
            logits, _ = eng.read_prompt(p_ids)
            gen_ids: List[int] = []
            target_len = max(1, len(want_ids) or cref.token_count or inkling2_cli.INK2_SELFCHECK_TOKENS)

            def on_token(tok: int, _buf=gen_ids, _n=target_len):
                _buf.append(int(tok))
                return ink.END if len(_buf) >= _n else None

            ink.generate(eng, int(np.argmax(logits)), on_token)
            eng.reset()
            got.append(dict(
                name=cref.name,
                tokens=len(gen_ids),
                sha256=sc.ids_sha(gen_ids),
                head=gen_ids[:16],
                _prompt=list(p_ids),
                _ids=list(gen_ids),
            ))
            if want_ids and gen_ids == want_ids:
                cases_out.append(dict(name=cref.name, result="same", tokens=len(gen_ids)))
            else:
                n = next((i for i, (a, b) in enumerate(zip(gen_ids, want_ids)) if a != b), None)
                cases_out.append(dict(name=cref.name, result="differs", first_diff=None if n is None else n + 1))
                differs += 1
        out["reference"] = cases_out
        want_map = ref_obj.case_map()
        has_forced = bool(got) and all(sc.forced_data_of(want_map[g["name"]]) is not None for g in got if g["name"] in want_map)
        if differs and has_forced:
            cr = sc.ink2_close_check(eng, got, ref_obj)
            tol = sc.thresholds_to_tolerance(ref_obj.thresholds)
            out["close"] = dict(lines=[ln.strip() for ln in sc.close_lines(cr)], failures=cr.failures(tol))
    elif "reference" not in out:
        out["reference"] = [dict(name="-", result="no selfcheck.json next to the model files")]

    cons_spec = ref_obj.consistency if ref_obj is not None and isinstance(ref_obj.consistency, dict) else None
    probe_prompt = (cons_spec.get("prompt_ids") if cons_spec else None) or (got[0]["_prompt"] if got else [])
    probe_tokens = (cons_spec.get("probe_tokens") if cons_spec else None) or (got[0]["_ids"][:sc.M8_ROWS] if got else [])
    if not probe_prompt:
        c0 = inkling2_cli.INK2_SELFCHECK_CASES[0]
        probe_prompt = fmt.encode(fmt.render(c0["messages"], **(c0.get("template_kwargs") or {})))
        eng.reset()
        logits, _ = eng.read_prompt(probe_prompt)
        probe_tokens = []
        ink.generate(eng, int(np.argmax(logits)), lambda tok: (probe_tokens.append(int(tok)), ink.END if len(probe_tokens) >= sc.M8_ROWS else None)[1])
        eng.reset()
    bc = sc.ink2_m1_vs_m8_consistency(eng, probe_prompt, probe_tokens)
    tol_map = ref_obj.thresholds if ref_obj is not None else {}      # no file: the family limit of the result
    out["consistency"] = dict(
        kind="m1_vs_m8",
        status="skipped" if bc.skipped else ("passed" if not bc.failures(tol_map) else "failed"),
        reason=bc.skip_reason if bc.skipped else "",
        lines=[ln.strip() for ln in sc.batch_consistency_lines(bc)],
        failures=bc.failures(tol_map),
        wide_checked=False,
        probe_tokens=bc.probe_tokens,
        top1_matches=bc.top1_matches,
        max_abs_logit_diff=bc.max_abs_logit_diff if bc.max_abs_logit_diff != float("inf") else None,
    )
    return out


def _library_part(eng) -> Dict[str, str]:
    lib = getattr(eng, "lib", None)
    cand = getattr(lib, "path", None) or getattr(eng, "dll", None)
    file_name = "(unknown)"
    sha_prefix = ""
    if cand:
        p = Path(str(cand))
        file_name = p.name
        if p.is_file():
            sha_prefix = widecheck.file_sha256(p)[:16]
    build_info = ""
    if lib is not None and callable(getattr(lib, "build_info", None)):
        try:
            build_info = lib.build_info() or ""
        except Exception:
            build_info = ""
    elif getattr(eng, "native", None) is not None:
        nat_lib = getattr(eng.native, "lib", None)
        if nat_lib is not None and callable(getattr(nat_lib, "ink2_build_info", None)):
            try:
                raw = nat_lib.ink2_build_info()
                build_info = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
            except Exception:
                build_info = ""
    if not build_info:
        build_info = getattr(eng, "backend", "") or "(none: before 0.1.7)"
    return dict(file=file_name, sha256=sha_prefix, build_info=build_info)


def _gpu_part(st, det) -> Dict[str, Any]:
    smi: Dict[str, Any] = {}
    g = None
    if st is not None:
        smi = widecheck.smi_fields(st.uuid, widecheck.KEY_FIELDS + widecheck.LIVE_FIELDS) or {}
    elif det is not None:
        g = getattr(det, "gpu", None)
        if g is None and callable(getattr(det, "worst", None)):
            g = det.worst()
        if g is not None and getattr(g, "uuid", None):
            smi = widecheck.smi_fields(g.uuid, widecheck.KEY_FIELDS + widecheck.LIVE_FIELDS) or {}
    cc = st.cc_text if st else (g.cc_text if (g is not None and getattr(g, "compute_cap", None)) else None)
    total_mib = st.total_mib if st else (getattr(g, "total_mib", None) if g is not None else None)
    free_mib = st.free_mib if st else (getattr(g, "free_mib", None) if g is not None else None)
    return dict(
        name=smi.get("name") or (getattr(g, "name", None) if g is not None else None),
        cc=cc,
        total_mib=total_mib,
        sms=st.sms if st else None,
        code=st.code_text if st else None,
        driver=smi.get("driver_version") or (getattr(g, "driver", None) if g is not None else None),
        driver_model=smi.get("driver_model.current"),
        power_limit_w=smi.get("power.limit"),
        max_sm_mhz=smi.get("clocks.max.sm"),
        max_mem_mhz=smi.get("clocks.max.memory"),
        display_attached=smi.get("display_attached"),
        display_active=smi.get("display_active"),
        pstate=smi.get("pstate"),
        temperature_c=smi.get("temperature.gpu"),
        sm_mhz=smi.get("clocks.sm"),
        slowdown_reasons=smi.get("clocks_event_reasons.active"),
        free_mib_now=free_mib,
    )


def _model_part(eng, pack, extra_model: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    if isinstance(pack, dict):
        mid = str(pack.get("model_id") or "unknown")
        w = pack.get("weights")
    else:
        mid = str(getattr(pack, "model_id", "unknown"))
        w = getattr(pack, "weights", None)
    w_name = Path(w).name if w else mid
    out: Dict[str, Any] = dict(id=mid, weights=w_name, context=int(getattr(eng, "max_ctx", 0) or 0))
    if extra_model:
        out.update(extra_model)
    return out


def machine(
    eng,
    st,
    res,
    pack,
    *,
    family_spec: Optional[models_catalog.FamilySpec] = None,
    det=None,
    extra_model: Optional[Mapping[str, Any]] = None,
) -> Dict[str, object]:
    return dict(
        package="yasakani %s%s" % (__version__, " (%s)" % BUILD_NOTE if BUILD_NOTE else ""),
        os="%s %s" % (platform.system(), platform.version() if platform.system() == "Windows" else platform.release()),
        python=platform.python_version(),
        library=_library_part(eng),
        gpu=_gpu_part(st, det),
        model=_model_part(eng, pack, extra_model=extra_model),
        wide=_wide_part(eng, res, family_spec=family_spec),
    )


def _wide_part(eng, res, *, family_spec: Optional[models_catalog.FamilySpec] = None) -> Dict[str, object]:
    if family_spec is not None and not family_spec.supports_wide:
        return dict(
            setting="skipped",
            status="skipped",
            mask=0,
            widths="-",
            reason="not applicable for %s" % family_spec.arch_id,
            cache="-",
            check_seconds=0.0,
            free_after_mib=None,
        )
    if res is None:
        return dict(setting=getattr(eng, "wide_mode", "off"), status="-", mask=0, widths="-", reason="", cache="-",
                    check_seconds=0.0, free_after_mib=None)
    cache = "kept result used" if res.cache_hit else "measured now" + ((", " + res.cache_note) if res.cache_note else "")
    return dict(setting=getattr(eng, "wide_mode", "on"), status=res.status, mask=res.mask, widths=widecheck.widths_text(res.mask),
                reason=res.reason, cache=cache, check_seconds=round(res.check_seconds, 1), free_after_mib=res.free_after_mib)


def _detect_report_target(mdir: Path) -> Tuple[str, str]:
    """Return ``(runtime_kind, catalog_family)`` for ``mdir``."""
    from . import inkling2 as ink
    from .runtime import is_gemma4_folder, is_hf_inkling2_folder, is_qwen4_folder

    if is_qwen4_folder(mdir):
        return "qwen4", "qwen4"
    if ink.is_inkling2(mdir):
        return "inkling2", "inkling2"
    if is_hf_inkling2_folder(mdir):
        return "inkling2_hf", "inkling2"
    if is_gemma4_folder(mdir):
        return "gemma4", "gemma4"
    cat = models_catalog.detect_family_from_dir(mdir)
    return cat, cat


def run_report(args) -> int:
    from . import cli_common
    from . import editbench
    from . import gpu as gpus
    from . import inkling2_cli
    from . import qwen4_cli
    from .cli import _model_dir, _open_stack

    if getattr(args, "rounds", 1) < 1:
        raise YasakaniError("--rounds must be 1 or more")
    mdir = _model_dir(args)
    runtime_kind, catalog_family = _detect_report_target(mdir)
    family_spec, caps = capabilities_for(catalog_family)
    tasks = [] if args.no_bench else editbench.load_tasks()
    t0 = time.time()

    if family_spec.supports_wide:
        _say("yasakani report: the model loads, the wide copy passes are checked on this GPU, then%s the self-check (about 1.5 minutes "
             "on the RTX 5090; longer on other cards) ..." % ("" if args.no_bench else " the edit tasks run with the wide passes off and on,"))
    else:
        _say("yasakani report (%s): loading the model%s%s (wide copy check skipped: not applicable) ..." % (
            family_spec.arch_id,
            "" if args.no_bench else ", running edit tasks",
            "" if args.no_selfcheck else ", running self-check v2",
        ))

    rep: Dict[str, object] = {"capabilities": caps}
    st = res = det = None
    extra_model: Dict[str, Any] = {"architecture": family_spec.arch_id}

    if runtime_kind == "qwen4":
        args.qwen4_model_dir = mdir
        q4_open = cli_common.resolve_cli_override("_qwen4_open_stack", qwen4_cli.open_stack)
        pack, eng, fmt, runner, cur_plan = q4_open(args, warm=True)
        det = gpus.detect(getattr(args, "device", 0) or 0)
        extra_model.update(
            kv_mode=getattr(cur_plan, "kv_mode_name", ""),
            ple_mode=getattr(cur_plan, "ple_mode_name", ""),
            drafter=getattr(cur_plan, "drafter", "off"),
        )
    elif runtime_kind == "inkling2":
        args.model_dir_path = mdir
        pack, eng, fmt, runner = inkling2_cli.open_stack(args, warm=True)
        det = gpus.detect(getattr(args, "device", 0) or 0)
        extra_model.update(
            fast=bool(getattr(eng, "fast", False)),
            drafter=getattr(eng, "draft_mode", "off"),
        )
    else:
        if not family_spec.supports_wide:
            args.wide = "off"
            args.wide_recheck = False
        pack, eng, fmt, runner = _open_stack(args, warm=True)
        det = getattr(args, "gpu_detected", None)
        if family_spec.supports_wide:
            st = eng.wide_state() if callable(getattr(eng, "wide_state", None)) else None
            res = getattr(eng, "wide_result", None)

    try:
        rep["machine"] = machine(eng, st, res, pack, family_spec=family_spec, det=det, extra_model=extra_model)
        plan = getattr(args, "context_plan", None)
        if runtime_kind in ("qwen35", "gemma4", "inkling2_hf"):
            rep["machine"]["prefill"] = dict(reading=plan.prefill, line=plan.prefill_line) if plan is not None else None
            rep["machine"]["edit_copy"] = plan.edit_copy if plan is not None else None
        if family_spec.supports_wide:
            rep["check"] = res.summary() if res is not None else None
            if st is None:
                rep["note"] = "this engine library is older than 0.1.7: it cannot switch the wide copy passes, so there is nothing to compare"
            elif not st.allowed:
                rep["note"] = "wide copy passes are not allowed by this engine (YSKN_COPY_WIDE_OFF, a built-in draft head, or --wide off)"
        else:
            rep["check"] = dict(status="skipped", reason="not applicable for %s" % family_spec.arch_id)

        if tasks and family_spec.supports_editbench:
            if family_spec.supports_wide and st is not None and st.allowed:
                rep["bench"] = bench_columns(eng, runner, tasks, res, st, args.rounds, progress=_say)
            else:
                rep["bench"] = bench_standard(eng, runner, tasks, rounds=args.rounds, progress=_say)
        elif tasks and not family_spec.supports_editbench:
            rep["bench"] = dict(status="skipped", reason="editbench not supported for %s" % family_spec.arch_id)

        if not args.no_selfcheck:
            _say("self-check ...")
            if runtime_kind == "qwen4":
                rep["selfcheck"] = selfcheck_part_qwen4(eng, fmt, pack)
            elif runtime_kind == "inkling2":
                rep["selfcheck"] = selfcheck_part_inkling2(eng, fmt, pack)
            else:
                rep["selfcheck"] = selfcheck_part(eng, fmt, pack, st, family_spec=family_spec)
        rep["seconds"] = round(time.time() - t0)
    finally:
        eng.close()

    text = json.dumps(rep, indent=1, default=str) if args.json else render(rep)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        _say("wrote %s" % Path(args.out).name)
    return 0


# ---- Markdown -----------------------------------------------------------------------------------------------------------------
def _margin_text(widths) -> str:
    """The margin the check used on this card, from its limits (widecheck.limit = margin x rows / 16): 0.9 on RTX 50 (NATIVE_MARGIN),
    0.8 on RTX 30 / 40 (MARGIN)."""
    ms = sorted({round(float(x["limit"]) * 16.0 / x["rows"], 3) for x in widths if x.get("rows") and x.get("limit") is not None})
    return " / ".join("%g" % m for m in ms) or "?"


def _v(x, unit: str = "") -> str:
    return "?" if x in (None, "") else "%s%s" % (x, unit)


def _mean(xs: List[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def render(rep: Dict[str, object]) -> str:
    m = rep["machine"]
    g, lib, mo, w = m["gpu"], m["library"], m["model"], m["wide"]
    arch_suffix = " · arch %s" % mo["architecture"] if mo.get("architecture") else ""
    if w.get("status") == "skipped":
        wide_row = "| Wide passes | skipped%s |" % ((" (" + w["reason"] + ")") if w.get("reason") else "")
    else:
        wide_row = "| Wide passes | setting %s · result %s: %s%s · %s · free GPU memory after their graphs %s MiB |" % (
            w["setting"], w["status"], w["widths"], (" (" + w["reason"] + ")") if w.get("reason") else "", w["cache"],
            _v(w.get("free_after_mib")),
        )
    L = ["### YASAKANI report (%s)" % m["package"], "", "| | |", "|---|---|",
         "| GPU | %s, compute capability %s, %s MiB, %s SMs |" % (_v(g["name"]), _v(g["cc"]), _v(g["total_mib"]), _v(g["sms"])),
         "| Driver | %s (%s) · %s · Python %s |" % (_v(g["driver"]), _v(g["driver_model"]), m["os"], m["python"]),
         "| GPU state | power limit %s W, max clocks %s / %s MHz, display attached %s (active %s), %s, %s °C, SM clock %s MHz, "
         "slowdown reasons %s |" % (_v(g["power_limit_w"]), _v(g["max_sm_mhz"]), _v(g["max_mem_mhz"]), _v(g["display_attached"]),
                                    _v(g["display_active"]), _v(g["pstate"]), _v(g["temperature_c"]), _v(g["sm_mhz"]),
                                    _v(g["slowdown_reasons"])),
         "| Engine | %s %s · %s · code %s |" % (lib["file"], lib["sha256"], lib["build_info"], _v(g["code"])),
         "| Model | %s (%s)%s · context %s tokens |" % (mo["id"], mo["weights"], arch_suffix, mo["context"]),
         wide_row,
         ""]
    if m.get("prefill"):
        L.insert(-1, "| Prompt reading | %s |" % m["prefill"]["line"])
    if m.get("edit_copy"):
        L.insert(-1, "| Edit copy | %s |" % m["edit_copy"])
    if rep.get("note"):
        L += ["**Note**: " + rep["note"], ""]
    c = rep.get("check")
    if isinstance(c, dict):
        if c.get("status") == "skipped":
            L += ["**Wide copy check**: skipped%s" % ((" (%s)" % c["reason"]) if c.get("reason") else ""), ""]
        else:
            gate = c.get("gate")
            if gate:
                ok = not gate["argmax_diff"] and not gate["nll_diff"] and not gate["error"] and gate["positions"]
                L += ["**Correctness** (passes of 17, 31, 32, 33, 47, 48, 63 and 64 rows against passes of 16 over the same positions): "
                      + ("same most likely ids and NLL bit for bit at %d positions" % gate["positions"] if ok else
                         "DIFFERENT: most likely id at %d, NLL at %d of %d positions %s%s" % (
                             gate["argmax_diff"], gate["nll_diff"], gate["positions"],
                             json.dumps(gate.get("per_rows") or {}), (" " + gate["error"]) if gate["error"] else "")), ""]
            t = c.get("timing")
            if c.get("widths"):
                L += ["**Copy cycles** at 4,096 tokens of context (pass + commit + drafter; median of batches, %d rounds%s; "
                      "limit = %s × rows / 16; greedy, and one round sampled)" % (len((t or {}).get("rounds") or []),
                                                                                  ", measured twice: rounds disagreed" if t and t.get("redone") else "",
                                                                                  _margin_text(c["widths"])),
                      "", "| rows | ms | ratio to 16 (rounds) | sampled | limit | used |", "|---:|---:|---|---:|---:|---|"]
                t16 = None
                if t and t.get("rounds"):
                    v = [x[0] for r in t["rounds"] for x in r.values()]
                    t16 = sorted(v)[len(v) // 2] if v else None
                L.append("| 16 | %s | 1.00 | – | – | – |" % ("%.2f" % t16 if t16 else "?"))
                for x in c["widths"]:
                    L.append("| %d | %s | %s | %s | %.2f | %s |" % (
                        x["rows"], "%.2f" % x["ms"] if x["ms"] else "?", " / ".join("%.2f" % r for r in x["ratios"]) or "?",
                        "%.2f" % x["sampled"] if x["sampled"] else "–", x["limit"],
                        ("yes" if x["used"] else "no") + (" (unsure)" if x["unsure"] else "")))
                L.append("")
    b = rep.get("bench")
    if isinstance(b, dict):
        if b.get("status") == "skipped":
            L += ["**Edit speed**: skipped%s" % ((" (%s)" % b["reason"]) if b.get("reason") else ""), ""]
        elif b.get("mode") == "standard" or "masks" not in b:
            L += _bench_standard_lines(b)
        else:
            L += _bench_lines(b)
    s = rep.get("selfcheck")
    if s:
        L += _selfcheck_lines(s)
    L += ["", "_%d s in all._" % rep.get("seconds", 0)]
    return "\n".join(L)


def _bench_standard_lines(b: Dict[str, object]) -> List[str]:
    rows = [r for r in b.get("rows", []) if "skipped" not in r]
    L = [
        "**Edit speed** (`bench --edit` tasks; greedy, thinking off; tok/s, the mean of the runs)",
        "",
        "| task | tok/s | tokens/pass | cached | same output |",
        "|---|---:|---:|---:|---|",
    ]
    titles = []
    for r in rows:
        if r["title"] not in titles:
            titles.append(r["title"])
    for title in titles:
        rs = [r for r in rows if r["title"] == title]
        tps = _mean([float(r["tokens_per_s"]) for r in rs])
        tpp = _mean([float(r.get("tokens_per_pass", 0.0)) for r in rs])
        cached = sum(int(r.get("cached_tokens", 0)) for r in rs)
        shas = {r.get("ids_sha256") for r in rs}
        exp = all(r["same"] for r in rs)
        L.append("| %s | %s | %s | %d | %s |" % (
            title,
            "%.1f" % tps if tps is not None else "?",
            "%.2f" % tpp if tpp is not None else "?",
            cached,
            ("yes" if len(shas) == 1 else "NO (%d different)" % len(shas)) + ("" if exp else ", not the expected answer"),
        ))
    for r in b.get("rows", []):
        if "skipped" in r:
            L.append("| %s | skipped: needs a context of %d tokens | | | |" % (r["title"], r["skipped"]))
    L.append("")
    return L


def _bench_lines(b: Dict[str, object]) -> List[str]:
    rows = [r for r in b["rows"] if "skipped" not in r]
    masks, same_as = b["masks"], b["same_as"]
    cols = [c for c in COLUMNS if c not in same_as]
    head = ["off"] + ["%s (%s)" % (c, widecheck.widths_text(masks[c])) for c in cols if c != "off"]
    L = ["**Edit speed** (`bench --edit` tasks; greedy, thinking off; tok/s, the mean of the runs; order off, checked, all, all, "
         "checked, off%s; wide passes and back-offs: the sums of the runs of each column)" % (
             "".join("; %s = %s" % (k, v) for k, v in same_as.items())), "",
         "| task | " + " | ".join(head) + " | wide passes (%s) | back-offs (%s) | same output |" % ("/".join(cols), "/".join(cols)),
         "|---|" + "---:|" * len(head) + "---:|---:|---|"]
    titles = []
    for r in rows:
        if r["title"] not in titles:
            titles.append(r["title"])
    for title in titles:
        rs = [r for r in rows if r["title"] == title]
        vals = []
        for c in cols:
            v = _mean([r["tokens_per_s"] for r in rs if r["column"] == c])
            vals.append("%.1f" % v if v is not None else "?")
        wp = "/".join(str(sum(r["wide_passes"] for r in rs if r["column"] == c)) for c in cols)
        bo = "/".join(str(sum(r.get("wide_backoffs", 0) for r in rs if r["column"] == c)) for c in cols)
        shas = {r.get("ids_sha256") for r in rs}
        exp = all(r["same"] for r in rs)
        L.append("| %s | %s | %s | %s | %s |" % (title, " | ".join(vals), wp, bo,
                                                 ("yes" if len(shas) == 1 else "NO (%d different)" % len(shas)) +
                                                 ("" if exp else ", not the expected answer")))
    for r in b["rows"]:
        if "skipped" in r:
            L.append("| %s | skipped in %s: needs a context of %d tokens | | | |" % (r["title"], r["column"], r["skipped"]))
    L.append("")
    return L


def _selfcheck_lines(s: Dict[str, object]) -> List[str]:
    ref = ", ".join("%s %s%s" % (c["name"], c["result"], (" (from token #%d)" % c["first_diff"]) if c.get("first_diff") else "")
                    for c in s.get("reference", []))
    L = ["**Self-check**: reference: %s" % ref]
    cl = s.get("close")
    if cl:
        L.append("  - predictions on the reference output: %s" % ("within the tolerances" if not cl["failures"] else
                                                                  "FAILED: " + "; ".join(cl["failures"])))
    co = s.get("consistency")
    if co:
        if co.get("status") == "skipped":
            L.append("  - self-consistency: skipped%s" % ((" (%s)" % co["reason"]) if co.get("reason") else ""))
        elif co.get("kind") == "m1_vs_m8":
            if co.get("failures"):
                L.append("  - self-consistency (M=1 vs M=8) FAILED: " + "; ".join(co["failures"]))
            else:
                diff_s = "%.5f" % co["max_abs_logit_diff"] if co.get("max_abs_logit_diff") is not None else "?"
                L.append("  - self-consistency (M=1 vs M=8): top-1 match %d/%d, max |logit diff| %s" % (
                    int(co.get("top1_matches", 0)), int(co.get("probe_tokens", 0)), diff_s))
        elif co.get("wide_checked"):
            same = not co["argmax_diff"] and not co["nll_diff"]
            L.append("  - self-consistency with every width open: %d wide passes (widest %d rows) in the generation; passes of 64 vs 16: %s"
                     % (co["wide_passes"], co["max_rows"], "same predictions bit for bit at %d positions" % co["positions"] if same else
                        "most likely id differs at %d, NLL at %d of %d positions" % (co["argmax_diff"], co["nll_diff"], co["positions"])))
        if co.get("failures") and co.get("kind") != "m1_vs_m8":
            L.append("  - self-consistency FAILED: " + "; ".join(co["failures"]))
        elif not co.get("wide_checked") and co.get("status") != "skipped" and co.get("kind") != "m1_vs_m8":
            L.append("  - self-consistency: " + " / ".join(co.get("lines", [])[1:]))
    return L
