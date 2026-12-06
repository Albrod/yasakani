# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""The self-check: three short fixed greedy prompts, compared with a reference file (``selfcheck.json`` in the model folder).

On the RTX 5090, the card the published references were made on, the output must be the same as the reference id for id.

On other GPUs the engine runs other code (it is built for compute capability 8.6, 8.9 and 12.x), and tiny differences in the
computation can make greedy decoding take another id where two ids are almost equally likely; from there on the output is a
different text.  So the output alone proves little there, either way.  Since 0.1.4 the self-check on those GPUs also lets the engine
read the reference output (teacher forcing: prompt + reference output are given, nothing is generated) and compares, position by
position, what it predicts with what the RTX 5090 predicted at the same positions:

* the most likely next id must be the same at 98 % of the positions or more, and it must not change at any position where the
  RTX 5090 preferred its id by 2 nats (a factor of e^2, about 7.4) or more;
* at the positions of the reference output, the negative log-likelihood (NLL) of the reference id may differ by 0.015 on average
  and by 0.25 at most, and the engine must give a number (not NaN) at every position.

A card that passes computes the same predictions as the RTX 5090 up to small differences: exit code 0 when its output is the same
as the reference, 3 when it differs.  A card that does not pass fails (exit code 1), also when its output happens to be the same.

For scale, measured on the RTX 5090 with the quality model (mean and largest NLL difference at the output positions, share of the
same most likely id): the 8-bit key-value cache (YSKN_TB_CAP=0) instead of KV5 gives 0.0056 / 0.081 / 99.6 % and passes; the
fastest model's weights read against the quality model's reference give 0.028 / 0.53 / 97.2 % and fail.

The predictions of the RTX 5090 are written into new reference files by ``yasakani selfcheck --write``.  For the two published
reference files (made before this check existed), the package carries them (``_selfcheck_ref.py``).

Since 0.1.4 every GPU, the RTX 5090 included, also checks itself, without a reference (``consistency``): it generates the answer of a
prompt that copies most of its input (greedy; on GPUs of compute capability 12.x such answers are checked in passes of up to 64
positions; since 0.1.7 on RTX 30 / 40 too where the check of yasakani/widecheck.py opened them), then reads prompt + answer again in passes of 16 positions, and every generated id must be the most likely id at its
position.  Where passes wider than 16 positions can be used, it also reads the text in passes of 64, and every prediction (most likely
id and NLL, bit for bit) must be the same as with passes of 16.  The engine computes these passes with the same sums in the same
order, so on a card that computes correctly both comparisons are exact; no tolerance is involved.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

FORMAT_V1 = 1
FORMAT_V2 = 2
QWEN4_FORMAT_V1 = "yasakani-qwen4-selfcheck-v1"
FORMAT = FORMAT_V2             # unified v2 format (readers remain 100% backward compatible with v1 and Qwen4 v1)
SUPPORTED_FORMATS = (FORMAT_V1, FORMAT_V2, QWEN4_FORMAT_V1)

# Unified exit codes across all 4 model families (qwen35, gemma4, qwen4, inkling2)
RC_EXACT_PASS = 0
RC_FAIL = 1
RC_INVALID = 2
RC_CLOSE_PASS = 3

ROWS = 16                      # positions per teacher-forced pass (Qwen3.8 / Gemma 4)
WIDE_ROWS = 64                 # the widest pass of the engine (the self-consistency check)
M8_ROWS = 8                    # verify_m8 / step_many batch width (Qwen4 / Inkling-2)
TOLERANCE = dict(
    top1=0.98,                 # share of all positions where the most likely id is the reference's, at least
    sure_margin=2.0,           # nats: where the reference preferred its id by this much, it must not change
    output_mean_nll=0.015,     # mean |NLL difference| at the positions of the reference output, at most
    output_max_nll=0.25,       # largest |NLL difference| there, at most
)
M1_M8_MAX_ABS_LOGIT_DIFF = 0.05
# Qwen4 batched M=8 uses BF16/INT8 Tensor Cores (tc_m8=1) while M=1 uses FP32/dp4a GEMV across
# 40 layers and 248,320 vocab; measured healthy RTX 5090 spread is ~1.6-2.1 with 100% top-1 match.
QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF = 3.0
# Architectures whose M=1 vs M=8 check uses QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF (qwen4_m1_vs_m8_consistency and
# ink2_m1_vs_m8_consistency set it as the default of their result).  New reference files carry that limit.  Two kinds of
# older files do not, and normalize_reference leaves the limit to the result for them: files with no
# m1_m8_max_abs_logit_diff at all (format 1 / Qwen4 v1, written before the check existed), and files written by 0.7.0,
# whose writer copied the generic M1_M8_MAX_ABS_LOGIT_DIFF.  Any other explicit value is honoured.
WIDE_M1_M8_ARCHS = ("qwen4_moe", "inkling2")
_GENERIC_M1_M8_WRITERS = ("0.7.0",)
M1_M8_TOP1_MATCH_MIN = 1.0
DEFAULT_THRESHOLDS: Dict[str, float] = dict(
    top1_min=TOLERANCE["top1"],
    sure_margin=TOLERANCE["sure_margin"],
    output_mean_nll_max=TOLERANCE["output_mean_nll"],
    output_max_nll_max=TOLERANCE["output_max_nll"],
    m1_m8_max_abs_logit_diff=M1_M8_MAX_ABS_LOGIT_DIFF,
    m1_m8_top1_match_min=M1_M8_TOP1_MATCH_MIN,
)
NLL_DIGITS, MARGIN_DIGITS = 5, 3


def cases() -> List[dict]:
    return [
        dict(name="short-answer", kind="chat", messages=[{"role": "user", "content": "Say hello in one short sentence."}],
             template_kwargs={"enable_thinking": False}, max_new=48),
        dict(name="thinking", kind="chat", messages=[{"role": "user", "content": "What is 17 times 23? Think it through step by step."}],
             template_kwargs={}, max_new=160),
        dict(name="plain-text", kind="raw", text="The capital of France is", max_new=32),
    ]


def ids_sha(ids) -> str:
    import numpy as np
    return hashlib.sha256(np.asarray(ids, "<i4").tobytes()).hexdigest()


def prompt_ids(fmt, c) -> List[int]:
    p = fmt.encode(c["text"]) if c["kind"] == "raw" else fmt.prompt(c["messages"], **c["template_kwargs"])[0]
    return [int(x) for x in p]


def run(eng, fmt) -> List[dict]:
    """Greedy runs of the fixed cases -> one record per case (prompt hash, output hash, first ids).  The prompt and output ids are
    kept under "_prompt" and "_ids" (not written)."""
    from .engine import Sampling
    eng.set_sampling(Sampling(temperature=0.0))
    out = []
    for c in cases():
        prompt = prompt_ids(fmt, c)
        eng.reset()
        r = eng.generate(prompt, c["max_new"])
        out.append(dict(name=c["name"], prompt_tokens=int(len(prompt)), prompt_sha256=ids_sha(prompt), tokens=len(r.ids),
                        sha256=ids_sha(r.ids), head=[int(x) for x in r.ids[:12]], _prompt=prompt, _ids=[int(x) for x in r.ids]))
    eng.reset()
    return out


# ---- reference files ------------------------------------------------------------------------------------------------------------
def forced_record(eng, prompt: Sequence[int], ids: Sequence[int]) -> dict:
    """What this installation predicts while it reads prompt + ids (written into reference files)."""
    f = eng.teacher_forced(list(prompt) + list(ids), rows=ROWS, margins=True)
    return dict(rows=ROWS, argmax=[int(x) for x in f.argmax], nll=[round(float(x), NLL_DIGITS) for x in f.nll],
                margin=[round(float(x), MARGIN_DIGITS) for x in f.margin])


def dumps(obj) -> str:
    """JSON with one key per line and every list of numbers on one line."""
    text = json.dumps(obj, indent=1)
    return re.sub(r"\[\s*([-+0-9.eE,\s]*?)\s*\]", lambda m: "[" + ",".join(x.strip() for x in m.group(1).split(",") if x.strip()) + "]", text)


def reference_record(
    eng,
    got: List[dict],
    model_id: str,
    version: str,
    gpu: Optional[str] = None,
    *,
    architecture: str = "qwen35",
) -> dict:
    """The unified v2 reference file of this installation.  ``gpu`` (the name nvidia-smi gives, when known) is kept as information only."""
    cs = []
    for g in got:
        c = {k: v for k, v in g.items() if not k.startswith("_")}
        c["ids"] = list(g["_ids"])
        c["forced"] = forced_record(eng, g["_prompt"], g["_ids"])
        cs.append(c)
    rec: Dict[str, Any] = dict(
        format=FORMAT,
        architecture=str(architecture),
        model_id=model_id,
        yasakani=version,
        engine_version=version,
    )
    if gpu:
        rec["gpu"] = gpu
        rec["reference_gpu"] = gpu
    rec["thresholds"] = dict(DEFAULT_THRESHOLDS)
    rec["cases"] = cs
    return rec


def reference_key(ref: dict) -> str:
    """Names the published reference files by what they check (not by their bytes)."""
    lines = sorted("%s\t%s\t%s\t%s" % (c.get("name"), c.get("prompt_sha256"), c.get("tokens"), c.get("sha256")) for c in ref.get("cases", []))
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:32]


def full_data(ref: dict) -> Dict[str, dict]:
    """name -> {"ids", "forced"} for every case of ``ref`` whose full output and RTX 5090 predictions are known: from the file itself
    (written by 0.1.4 or newer) or, for the published files, from the package.  Data that do not match the case's hashes are left out."""
    from ._selfcheck_ref import KNOWN
    builtin = (KNOWN.get(reference_key(ref)) or {}).get("cases", {})
    out = {}
    for c in ref.get("cases", []):
        for src in (c, builtin.get(c.get("name")) or {}):
            ids, forced = src.get("ids"), src.get("forced")
            if not isinstance(ids, list) or not isinstance(forced, dict):
                continue
            try:
                n = int(c.get("prompt_tokens", -1)) + len(ids) - 1
                ok = (len(ids) == c.get("tokens") and ids_sha(ids) == c.get("sha256") and forced.get("rows") == ROWS
                      and all(isinstance(forced.get(k), list) and len(forced[k]) == n for k in ("argmax", "nll", "margin")))
            except (TypeError, ValueError, OverflowError):
                ok = False
            if ok:
                out[c["name"]] = dict(ids=[int(x) for x in ids], forced=forced)
                break
    return out


# ---- the close check (GPUs other than the RTX 5090) --------------------------------------------------------------------------------
@dataclass
class CaseCompare:
    name: str
    positions: int
    same_top1: int
    output_positions: int
    output_mean_nll: float
    output_max_nll: float
    sure_changed: int
    nonfinite: int = 0                     # positions where the engine gave NaN or infinity as the NLL
    first_diff: Optional[int] = None       # first generated id that differs from the reference (0-based), None when the same


@dataclass
class CloseResult:
    cases: List[CaseCompare] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)

    @property
    def positions(self) -> int:
        return sum(c.positions for c in self.cases)

    @property
    def top1(self) -> float:
        return sum(c.same_top1 for c in self.cases) / max(1, self.positions)

    @property
    def output_positions(self) -> int:
        return sum(c.output_positions for c in self.cases)

    @property
    def output_mean_nll(self) -> float:
        return sum(c.output_mean_nll * c.output_positions for c in self.cases) / max(1, self.output_positions)

    @property
    def output_max_nll(self) -> float:
        return max((c.output_max_nll for c in self.cases), default=0.0)

    @property
    def sure_changed(self) -> int:
        return sum(c.sure_changed for c in self.cases)

    @property
    def nonfinite(self) -> int:
        return sum(c.nonfinite for c in self.cases)

    def failures(self, tol: Optional[Dict[str, float]] = None) -> List[str]:
        """Empty when every tolerance holds; else one short text per tolerance that does not."""
        t = dict(TOLERANCE, **(tol or {}))
        bad = list(self.problems)
        if not self.cases:
            return bad or ["nothing was compared"]
        if self.nonfinite:
            bad.append("the engine gave no number (NaN or infinity) as the NLL at %d position(s)" % self.nonfinite)
        if self.top1 < t["top1"]:
            bad.append("the most likely id is the same at only %.1f %% of the positions (at least %.0f %% needed)" % (100 * self.top1, 100 * t["top1"]))
        if self.sure_changed:
            bad.append("the most likely id changed at %d position(s) where the RTX 5090 preferred its id by %.0f nats or more"
                       % (self.sure_changed, t["sure_margin"]))
        if self.output_mean_nll > t["output_mean_nll"]:
            bad.append("the NLL of the reference output differs by %.4f on average (at most %.3f allowed)" % (self.output_mean_nll, t["output_mean_nll"]))
        if self.output_max_nll > t["output_max_nll"]:
            bad.append("the NLL of the reference output differs by %.3f at one position (at most %.2f allowed)" % (self.output_max_nll, t["output_max_nll"]))
        return bad


def compare_case(
    name: str,
    n_prompt: int,
    ref_forced: dict,
    argmax,
    nll,
    sure_margin: float = TOLERANCE["sure_margin"],
    first_diff: Optional[int] = None,
    *,
    extra_nonfinite: int = 0,
) -> CaseCompare:
    """This GPU's teacher-forced predictions (``argmax``, ``nll`` over prompt + reference output) against the reference's."""
    import numpy as np
    a0 = np.asarray(ref_forced["argmax"], np.int64)
    n0 = np.asarray(ref_forced["nll"], np.float64)
    m0 = np.asarray(ref_forced["margin"], np.float64)
    a1 = np.asarray(argmax, np.int64)
    n1 = np.asarray(nll, np.float64)
    if not (len(a0) == len(n0) == len(m0) == len(a1) == len(n1)):
        raise ValueError("%s: the predictions do not cover the same positions" % name)
    bad = ~np.isfinite(n1)
    d = np.abs(n1 - n0)
    d[bad] = np.inf                                          # a NaN from the GPU is the largest difference there is
    ev_start = max(0, int(ref_forced.get("eval_start", 0)))
    out_offset = max(0, n_prompt - 1 - ev_start)
    out = d[out_offset:]
    diff = a1 != a0
    nf = max(int(bad.sum()), max(0, int(extra_nonfinite)))
    return CaseCompare(name=name, positions=len(a0), same_top1=int((~diff).sum()), output_positions=len(out),
                       output_mean_nll=float(out.mean()) if len(out) else 0.0, output_max_nll=float(out.max()) if len(out) else 0.0,
                       sure_changed=int((diff & (m0 >= sure_margin)).sum()), nonfinite=nf, first_diff=first_diff)


def close_check(eng, got: List[dict], ref: dict) -> CloseResult:
    """Teacher forcing of every case's reference output on this GPU, compared with the RTX 5090's predictions."""
    res = CloseResult()
    data = full_data(ref)
    if not eng.supports_forced:
        res.problems.append("the engine library cannot read a given text (no yskn_verify_nll export)")
        return res
    for g in got:
        dat = data.get(g["name"])
        if dat is None:
            res.problems.append("%s: the reference file has no full output to compare with (write it again with yasakani 0.1.4 or newer)" % g["name"])
            continue
        ids = dat["ids"]
        mine = g.get("_ids") or []
        fd = None if mine == ids else next((i for i, (x, y) in enumerate(zip(mine, ids)) if x != y), min(len(mine), len(ids)))
        f = eng.teacher_forced(list(g["_prompt"]) + ids, rows=ROWS)
        res.cases.append(compare_case(g["name"], len(g["_prompt"]), dat["forced"], f.argmax, f.nll, first_diff=fd))
    return res


def close_lines(res: CloseResult) -> List[str]:
    t = TOLERANCE
    out = []
    for c in res.cases:
        out.append("  %-14s %3d positions: same most likely id at %d; reference output: NLL differs by %.4f on average, %.4f at most%s"
                   % (c.name, c.positions, c.same_top1, c.output_mean_nll, c.output_max_nll,
                      "" if c.first_diff is None else "  (generated output differs from id #%d)" % (c.first_diff + 1)))
    if res.cases:
        out.append("  all %d positions: same most likely id at %.1f %% (at least %.0f %%), changed where the RTX 5090 was sure (by %.0f nats "
                   "or more): %d (none allowed)" % (res.positions, 100 * res.top1, 100 * t["top1"], t["sure_margin"], res.sure_changed))
        out.append("  the %d positions of the reference output: NLL differs by %.4f on average (at most %.3f) and %.4f at most (at most %.2f)"
                   % (res.output_positions, res.output_mean_nll, t["output_mean_nll"], res.output_max_nll, t["output_max_nll"]))
    return out


# ---- the self-consistency check (every GPU, since 0.1.4) --------------------------------------------------------------------------
def copy_case() -> dict:
    """A prompt whose answer copies most of the input (60 short JSON lines, two values changed), thinking off."""
    recs = ['{"id":"R-%03d","qty":%d,"status":"%s"}' % (i, 1 + i % 7, ("open", "done", "hold")[i % 3]) for i in range(1, 61)]
    return dict(name="copy-edit", kind="chat", template_kwargs={"enable_thinking": False}, max_new=1400,
                messages=[{"role": "user", "content": "Return these 60 JSONL lines exactly, but set status to \"done\" in R-017 and "
                           "R-044. Output only the lines.\n\n" + "\n".join(recs)}])


@dataclass
class Consistency:
    name: str = "copy-edit"
    prompt_tokens: int = 0
    tokens: int = 0
    passes: int = 0
    wide_passes: int = 0                   # generation passes of more than 16 positions (engine statistics)
    max_rows: int = 0                      # the widest generation pass
    compared: int = 0                      # generated ids compared with the teacher-forced predictions
    mismatches: int = 0                    # generated ids that are not the most likely id when the text is read in passes of 16
    first_mismatch: Optional[int] = None   # 0-based index of the first such id
    wide_checked: bool = False             # the text was also read in passes of 64 and compared with the passes of 16
    wide_positions: int = 0
    wide_argmax_diff: int = 0
    wide_nll_diff: int = 0                 # positions whose NLL is not the same 32-bit float
    problems: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def failures(self) -> List[str]:
        bad = list(self.problems)
        if self.mismatches:
            bad.append("%d of the %d generated ids are not the most likely id when this GPU reads the same text again (first: id #%d)"
                       % (self.mismatches, self.tokens, self.first_mismatch + 1))
        if self.wide_checked and (self.wide_argmax_diff or self.wide_nll_diff):
            bad.append("passes of %d positions do not give the same predictions as passes of %d (most likely id differs at %d, NLL "
                       "at %d of %d positions)" % (WIDE_ROWS, ROWS, self.wide_argmax_diff, self.wide_nll_diff, self.wide_positions))
        return bad


def consistency(eng, fmt) -> Consistency:
    """Generate the answer of ``copy_case()`` (greedy) and check it against this GPU's own teacher-forced predictions (see the top of
    this module).  Needs the teacher-forcing exports (``eng.supports_forced``).  The state is reset before and after."""
    import numpy as np
    from .engine import Sampling, YasakaniError
    c = copy_case()
    res = Consistency(name=c["name"])
    prompt = prompt_ids(fmt, c)
    res.prompt_tokens = len(prompt)
    eng.set_sampling(Sampling(temperature=0.0))
    eng.reset()
    try:
        r = eng.generate(prompt, c["max_new"])
    finally:
        eng.reset()
    ids = [int(x) for x in r.ids]
    res.tokens, res.passes = len(ids), int(r.passes)
    res.wide_passes, res.max_rows = int(r.stats.get("wide_passes", 0)), int(r.stats.get("max_rows", 0))
    if not ids:
        res.problems.append("the copy prompt gave no output")
        return res
    seq = list(prompt) + ids
    try:
        f16 = eng.teacher_forced(seq, rows=ROWS)
    except ValueError as ex:                                 # prompt + answer do not fit the context: nothing to compare
        res.notes.append("not compared: %s" % ex)
        return res
    n0 = len(prompt)
    pred = [int(x) for x in f16.argmax[n0 - 1:n0 - 1 + len(ids)]]       # the prediction for ids[j] is made after reading ids[:j]
    mism = [j for j, (a, b) in enumerate(zip(pred, ids)) if a != b]
    res.compared = len(pred)
    res.mismatches = len(mism) + (len(ids) - len(pred))
    res.first_mismatch = mism[0] if mism else (len(pred) if res.mismatches else None)
    wr = getattr(eng, "wide_result", None)
    if wr is not None and getattr(wr, "status", "") == "mismatch":   # 0.1.7: the check at start found wide passes computing differently
        res.problems.append("the check of the wide copy passes at start found that passes of more than %d positions do not give the same "
                            "predictions as passes of %d on this GPU (%s); they are not used, but please report it on GitHub Issues"
                            % (ROWS, ROWS, "kept result of an earlier check" if getattr(wr, "cache_hit", False) else "checked now"))
        return res
    st = eng.wide_state() if callable(getattr(eng, "wide_state", None)) else None
    if st is not None and not (st.allowed and st.mask):         # 0.1.7: no wide copy pass is open on this GPU (--wide, widecheck)
        res.notes.append("this GPU does not use passes of more than %d positions (no wide copy pass is open)" % ROWS)
        return res
    try:
        f64 = eng.teacher_forced(seq, rows=WIDE_ROWS)
    except YasakaniError as ex:
        if res.max_rows > ROWS:                              # wide passes were used, so they must be readable
            res.problems.append("passes of %d positions were used in the generation, but reading the text in passes of %d failed: %s"
                                % (res.max_rows, WIDE_ROWS, ex))
        else:
            res.notes.append("this GPU does not use passes of more than %d positions" % ROWS)
        return res
    res.wide_checked = True
    res.wide_positions = len(f16.argmax)
    res.wide_argmax_diff = int((np.asarray(f64.argmax) != np.asarray(f16.argmax)).sum())
    res.wide_nll_diff = int((np.asarray(f64.nll, np.float32).view(np.uint32) != np.asarray(f16.nll, np.float32).view(np.uint32)).sum())
    return res


def consistency_lines(res: Consistency) -> List[str]:
    out = ["  %-14s prompt %d ids, answer %d ids in %d passes (%d of them wider than %d positions, the widest %d)"
           % (res.name, res.prompt_tokens, res.tokens, res.passes, res.wide_passes, ROWS, res.max_rows)]
    if res.compared:
        out.append("  read again in passes of %d: %s" % (ROWS, "every generated id is the most likely id (%d ids)" % res.compared
                                                         if not res.mismatches else
                                                         "%d generated id(s) are not the most likely id" % res.mismatches))
    if res.wide_checked:
        same = not (res.wide_argmax_diff or res.wide_nll_diff)
        out.append("  read again in passes of %d: %s" % (WIDE_ROWS, "the same predictions as in passes of %d, bit for bit (%d positions)"
                                                         % (ROWS, res.wide_positions) if same else
                                                         "most likely id differs at %d, NLL at %d of %d positions"
                                                         % (res.wide_argmax_diff, res.wide_nll_diff, res.wide_positions)))
    for n in res.notes:
        out.append("  note: " + n)
    return out


# ---- unified selfcheck v2 schema, backward-compatible reader & Qwen4 / Inkling-2 verification ------------------------------------
@dataclass
class SelfcheckCaseRef:
    """Normalized reference entry for one self-check prompt (v1, Qwen4 v1, Inkling-2 v1, or unified v2)."""

    name: str
    prompt_tokens: int
    prompt_sha256: str
    token_count: int
    sha256: str
    head: List[int] = field(default_factory=list)
    ids: Optional[List[int]] = None
    prompt_ids: Optional[List[int]] = None
    messages: Optional[List[dict]] = None
    template_kwargs: Dict[str, Any] = field(default_factory=dict)
    forced: Optional[dict] = None
    checksums: List[dict] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


@dataclass
class SelfcheckReference:
    """Unified in-memory representation of a self-check reference JSON (format 1, Qwen4 v1, or format 2)."""

    format: Any
    architecture: str
    model_id: str
    version: str
    gpu: Optional[str] = None
    thresholds: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    cases: List[SelfcheckCaseRef] = field(default_factory=list)
    consistency: Optional[dict] = None
    raw: dict = field(default_factory=dict)

    def case_map(self) -> Dict[str, SelfcheckCaseRef]:
        return {c.name: c for c in self.cases}


def thresholds_for(arch: str) -> Dict[str, float]:
    """The thresholds a new reference file of ``arch`` carries: DEFAULT_THRESHOLDS with the M=1 vs M=8 limit of the family."""
    t = dict(DEFAULT_THRESHOLDS)
    if arch in WIDE_M1_M8_ARCHS:
        t["m1_m8_max_abs_logit_diff"] = QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF
    return t


def thresholds_to_tolerance(thresholds: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """Map v2 ``thresholds`` keys into :meth:`CloseResult.failures` tolerance keys."""
    out = dict(TOLERANCE)
    if not isinstance(thresholds, Mapping):
        return out
    for src, dst in (
        ("top1_min", "top1"),
        ("top1", "top1"),
        ("sure_margin", "sure_margin"),
        ("output_mean_nll_max", "output_mean_nll"),
        ("output_mean_nll", "output_mean_nll"),
        ("output_max_nll_max", "output_max_nll"),
        ("output_max_nll", "output_max_nll"),
    ):
        val = thresholds.get(src)
        if val is not None:
            out[dst] = float(val)
    return out


def _normalize_forced_dict(obj: Any) -> Optional[dict]:
    if not isinstance(obj, Mapping):
        return None
    argmax = obj.get("argmax")
    nll = obj.get("nll")
    margin = obj.get("margin") if "margin" in obj else obj.get("ref_top1_margins")
    if not (isinstance(argmax, list) and isinstance(nll, list) and isinstance(margin, list)):
        return None
    if not (len(argmax) == len(nll) == len(margin)) or len(argmax) == 0:
        return None
    try:
        rec: Dict[str, Any] = dict(
            rows=int(obj.get("rows", M8_ROWS)),
            eval_start=max(0, int(obj.get("eval_start", 0))),
            argmax=[int(x) for x in argmax],
            nll=[float(x) for x in nll],
            margin=[float(x) for x in margin],
        )
    except (TypeError, ValueError, OverflowError):
        return None
    return rec


def forced_data_of(case_ref: SelfcheckCaseRef, *, expected_rows: Optional[int] = None) -> Optional[dict]:
    """Return ``{"ids", "forced"}`` for ``case_ref`` when its full reference ids and teacher-forced predictions are valid."""
    ids = case_ref.ids
    forced = case_ref.forced
    if not isinstance(ids, list) or not isinstance(forced, dict) or not ids:
        return None
    if len(ids) != case_ref.token_count:
        return None
    if case_ref.sha256 and ids_sha(ids) != case_ref.sha256:
        return None
    if expected_rows is not None and forced.get("rows") != expected_rows:
        return None
    ev_start = max(0, int(forced.get("eval_start", 0)))
    expected_n = int(case_ref.prompt_tokens) + len(ids) - 1 - ev_start
    if expected_n <= 0:
        return None
    if not all(isinstance(forced.get(k), list) and len(forced[k]) == expected_n for k in ("argmax", "nll", "margin")):
        return None
    return dict(ids=[int(x) for x in ids], forced=forced)


def normalize_reference(raw: Mapping[str, Any]) -> SelfcheckReference:
    """Normalize any supported self-check reference dict (format 1, Qwen4 v1, Inkling-2 v1, or format 2)."""
    if not isinstance(raw, Mapping):
        raise ValueError("reference data must be a JSON object")
    fmt = raw.get("format")
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError("the reference file has an unknown format (%r)" % (fmt,))
    arch = str(raw.get("architecture") or "").strip()
    if not arch:
        arch = "qwen4_moe" if fmt == QWEN4_FORMAT_V1 else "qwen35"
    model_id = str(raw.get("model_id") or raw.get("model") or raw.get("model_key") or "")
    version = str(raw.get("engine_version") or raw.get("yasakani") or "")
    gpu = raw.get("reference_gpu") or raw.get("gpu") or None
    thresholds = dict(DEFAULT_THRESHOLDS)
    if isinstance(raw.get("thresholds"), Mapping):
        for k, v in raw["thresholds"].items():
            try:
                thresholds[str(k)] = float(v)
            except (TypeError, ValueError):
                pass
    if arch in WIDE_M1_M8_ARCHS:
        given = raw.get("thresholds") if isinstance(raw.get("thresholds"), Mapping) else {}
        copied = (version in _GENERIC_M1_M8_WRITERS
                  and thresholds.get("m1_m8_max_abs_logit_diff") == M1_M8_MAX_ABS_LOGIT_DIFF)
        if "m1_m8_max_abs_logit_diff" not in given or copied:
            thresholds.pop("m1_m8_max_abs_logit_diff", None)     # the family limit of the result applies
    builtin_data: Dict[str, dict] = {}
    if fmt in (FORMAT_V1, FORMAT_V2) and arch in ("qwen35", "gemma4"):
        builtin_data = full_data(dict(raw))

    norm_cases: List[SelfcheckCaseRef] = []
    for item in raw.get("cases") or []:
        if not isinstance(item, Mapping):
            continue
        name = str(item.get("name") or "")
        if isinstance(item.get("ids"), list):
            ids: Optional[List[int]] = [int(x) for x in item["ids"]]
        elif isinstance(item.get("tokens"), list):
            ids = [int(x) for x in item["tokens"]]
        else:
            ids = None

        if ids is None and name in builtin_data:
            ids = list(builtin_data[name]["ids"])

        if ids is not None:
            token_count = len(ids)
        else:
            raw_toks = item.get("tokens", 0)
            token_count = int(raw_toks) if isinstance(raw_toks, int) else 0

        sha = str(item.get("sha256") or item.get("token_sha256") or (ids_sha(ids) if ids is not None else ""))
        if isinstance(item.get("head"), list):
            head = [int(x) for x in item["head"]]
        elif ids is not None:
            head = [int(x) for x in ids[:16]]
        else:
            head = []

        prompt_ids_raw = item.get("prompt_ids")
        p_ids: Optional[List[int]] = [int(x) for x in prompt_ids_raw] if isinstance(prompt_ids_raw, list) else None
        if item.get("prompt_tokens") is not None:
            prompt_tokens = int(item["prompt_tokens"])
        elif p_ids is not None:
            prompt_tokens = len(p_ids)
        else:
            prompt_tokens = 0
        prompt_sha = str(item.get("prompt_sha256") or (ids_sha(p_ids) if p_ids is not None else ""))

        forced = _normalize_forced_dict(item.get("forced")) or _normalize_forced_dict(item.get("teacher_forcing"))
        if forced is None and name in builtin_data:
            forced = _normalize_forced_dict(builtin_data[name].get("forced"))

        msgs = item.get("messages")
        tkw = item.get("template_kwargs")
        chks = item.get("checksums")
        norm_cases.append(
            SelfcheckCaseRef(
                name=name,
                prompt_tokens=prompt_tokens,
                prompt_sha256=prompt_sha,
                token_count=token_count,
                sha256=sha,
                head=head,
                ids=ids,
                prompt_ids=p_ids,
                messages=[dict(m) for m in msgs] if isinstance(msgs, list) else None,
                template_kwargs=dict(tkw) if isinstance(tkw, Mapping) else {},
                forced=forced,
                checksums=list(chks) if isinstance(chks, list) else [],
                raw=dict(item),
            )
        )

    cons = dict(raw["consistency"]) if isinstance(raw.get("consistency"), Mapping) else None
    return SelfcheckReference(
        format=fmt,
        architecture=arch,
        model_id=model_id,
        version=version,
        gpu=str(gpu) if gpu else None,
        thresholds=thresholds,
        cases=norm_cases,
        consistency=cons,
        raw=dict(raw),
    )


def load_reference(path: str | Path) -> SelfcheckReference:
    """Read and normalize a self-check reference JSON file (v1, Qwen4 v1, Inkling-2 v1, or v2)."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return normalize_reference(raw)


def logits_nll_stats(logits_rows, target_ids):
    """Compute ``(argmax[N], nll[N], margin[N], nonfinite_count)`` from FP32 logits ``[N, V]`` and target IDs ``[N]``."""
    import numpy as np
    rows = np.asarray(logits_rows, dtype=np.float32)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    targets = np.asarray(target_ids, dtype=np.int64).ravel()
    n = int(rows.shape[0])
    if targets.size != n:
        raise ValueError("logits rows (%d) and target_ids (%d) length mismatch" % (n, int(targets.size)))
    argmax_arr = np.empty(n, dtype=np.int32)
    nll_arr = np.empty(n, dtype=np.float32)
    margin_arr = np.empty(n, dtype=np.float32)
    total_nf = 0
    vocab = int(rows.shape[1]) if rows.ndim == 2 else 0
    for i in range(n):
        row = rows[i]
        fin = np.isfinite(row)
        row_nf = int(row.size - int(np.count_nonzero(fin)))
        if row_nf > 0:
            total_nf = min(0x7FFFFFFF, total_nf + row_nf)
            nll_arr[i] = np.nan
            margin_arr[i] = np.nan
            if np.any(fin):
                masked = np.where(fin, row, -np.inf)
                argmax_arr[i] = int(np.argmax(masked))
            else:
                argmax_arr[i] = 0
            continue
        z = row.astype(np.float64, copy=False)
        top1_id = int(np.argmax(z))
        top1_val = float(z[top1_id])
        lse = top1_val + float(np.log(np.sum(np.exp(z - top1_val))))
        tgt = int(targets[i])
        if tgt < 0 or tgt >= vocab:
            raise ValueError("target token ID %d out of range [0, %d)" % (tgt, vocab))
        nll_val = lse - float(z[tgt])
        if -1e-6 < nll_val < 0.0:
            nll_val = 0.0
        argmax_arr[i] = top1_id
        nll_arr[i] = np.float32(nll_val)
        if vocab >= 2:
            top2 = np.partition(z, -2)[-2:]
            margin_arr[i] = np.float32(float(top2.max() - top2.min()))
        else:
            margin_arr[i] = np.float32(0.0)
    return argmax_arr, nll_arr, margin_arr, total_nf


def _teacher_forcing_summary(forced: Mapping[str, Any], n_prompt: int) -> dict:
    """Build v2 ``teacher_forcing`` summary alongside full per-position arrays."""
    ev_start = max(0, int(forced.get("eval_start", 0)))
    nlls = list(forced.get("nll") or [])
    out_nlls = [float(x) for x in nlls[max(0, n_prompt - 1 - ev_start):] if math.isfinite(float(x))]
    mean_nll = round(sum(out_nlls) / len(out_nlls), NLL_DIGITS) if out_nlls else 0.0
    max_nll = round(max(out_nlls), NLL_DIGITS) if out_nlls else 0.0
    return dict(
        rows=int(forced.get("rows", M8_ROWS)),
        eval_start=ev_start,
        ref_mean_nll=mean_nll,
        ref_max_nll=max_nll,
        argmax=list(forced.get("argmax") or []),
        nll=list(forced.get("nll") or []),
        margin=list(forced.get("margin") or []),
    )


@dataclass
class BatchConsistency:
    """M=1 vs M=8 speculative verification consistency result (Qwen4 and Inkling-2)."""

    kind: str = "m1_vs_m8"
    prompt_tokens: int = 0
    probe_tokens: int = 0
    top1_matches: int = 0
    max_abs_logit_diff: float = 0.0
    default_max_abs_logit_diff: float = M1_M8_MAX_ABS_LOGIT_DIFF
    nonfinite: int = 0
    skipped: bool = False
    skip_reason: str = ""
    problems: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def top1_match_rate(self) -> float:
        return self.top1_matches / max(1, self.probe_tokens)

    def failures(self, tol: Optional[Mapping[str, float]] = None) -> List[str]:
        if self.skipped:
            return list(self.problems)
        bad = list(self.problems)
        if self.probe_tokens <= 0:
            return bad or ["no probe tokens were compared"]
        max_diff_lim = float((tol or {}).get("m1_m8_max_abs_logit_diff", self.default_max_abs_logit_diff))
        top1_min = float((tol or {}).get("m1_m8_top1_match_min", M1_M8_TOP1_MATCH_MIN))
        if self.nonfinite:
            bad.append("M=1 vs M=8 consistency produced %d non-finite logit value(s)" % self.nonfinite)
        if self.top1_match_rate < top1_min:
            bad.append(
                "M=1 vs M=8 top-1 argmax matched at only %d of %d positions (%.1f %% < %.1f %%)"
                % (self.top1_matches, self.probe_tokens, 100.0 * self.top1_match_rate, 100.0 * top1_min)
            )
        if not math.isfinite(self.max_abs_logit_diff) or self.max_abs_logit_diff > max_diff_lim:
            bad.append("M=1 vs M=8 max |logit diff| = %.4f exceeds %.4f" % (self.max_abs_logit_diff, max_diff_lim))
        return bad


def batch_consistency_lines(res: BatchConsistency) -> List[str]:
    if res.skipped:
        return ["  self-consistency (%s): %s" % (res.kind, res.skip_reason or "SKIP")]
    out = [
        "  self-consistency (%s): prompt %d ids, %d probe token(s); top-1 match %d/%d (%.1f %%), max |logit diff| %.5f"
        % (
            res.kind,
            res.prompt_tokens,
            res.probe_tokens,
            res.top1_matches,
            res.probe_tokens,
            100.0 * res.top1_match_rate,
            res.max_abs_logit_diff,
        )
    ]
    for n in res.notes:
        out.append("  note: " + n)
    return out


def _compare_m1_m8_logits(
    prompt_tokens: int,
    logits_m1,
    argmax_m1: Sequence[int],
    logits_m8,
    argmax_m8: Sequence[int],
) -> BatchConsistency:
    import numpy as np
    a = np.asarray(logits_m1, dtype=np.float32)
    b = np.asarray(logits_m8, dtype=np.float32)
    if a.shape != b.shape:
        return BatchConsistency(
            prompt_tokens=prompt_tokens,
            probe_tokens=len(argmax_m1),
            problems=["M=1 logits shape %r differs from M=8 logits shape %r" % (a.shape, b.shape)],
        )
    fin_a = np.isfinite(a)
    fin_b = np.isfinite(b)
    nf = int((a.size - int(np.count_nonzero(fin_a))) + (b.size - int(np.count_nonzero(fin_b))))
    n_probe = int(a.shape[0])
    top1_matches = sum(int(x) == int(y) for x, y in zip(argmax_m1, argmax_m8))
    if nf > 0:
        max_diff = float("inf")
    elif a.size > 0:
        max_diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    else:
        max_diff = 0.0
    return BatchConsistency(
        prompt_tokens=int(prompt_tokens),
        probe_tokens=n_probe,
        top1_matches=int(top1_matches),
        max_abs_logit_diff=max_diff,
        nonfinite=nf,
    )


# ---- Qwen4 selfcheck v2 helpers (native verify_nll / verify_batch_logits + legacy 31-export fallback) ----------------------------
def qwen4_forced_record(eng, prompt: Sequence[int], ids: Sequence[int], *, eval_start: int = 0) -> dict:
    """Compute teacher-forced predictions for Qwen4 via ``eng.verify_nll`` (native or legacy DLL fallback)."""
    seq = [int(x) for x in prompt] + [int(x) for x in ids]
    res = eng.verify_nll(seq, eval_start=int(eval_start), return_margins=True, reset=True)
    try:
        eng.reset()
    except Exception:
        pass
    return dict(
        rows=M8_ROWS,
        eval_start=int(eval_start),
        argmax=[int(x) for x in res["argmax"]],
        nll=[round(float(x), NLL_DIGITS) for x in res["nll"]],
        margin=[round(float(x), MARGIN_DIGITS) for x in res["margin"]],
        used_fallback=bool(res.get("used_fallback", False)),
    )


def qwen4_reference_record(
    eng,
    got: List[dict],
    *,
    model_id: str,
    version: str,
    kv_mode: str = "rotg4",
    gpu: Optional[str] = None,
) -> dict:
    """Build a unified ``format: 2`` reference JSON record for Qwen4-35B-A3B."""
    cs = []
    first_prompt: Optional[List[int]] = None
    first_ids: Optional[List[int]] = None
    has_verify = callable(getattr(eng, "verify_nll", None))
    for g in got:
        p_ids = list(g.get("_prompt") or [])
        o_ids = list(g.get("_ids") or [])
        if first_prompt is None and p_ids and o_ids:
            first_prompt, first_ids = p_ids, o_ids
        c = {k: v for k, v in g.items() if not k.startswith("_")}
        if p_ids:
            c["prompt_ids"] = p_ids
        if o_ids:
            c["ids"] = o_ids
            c["token_sha256"] = c.get("sha256") or ids_sha(o_ids)
        if has_verify and len(p_ids) + len(o_ids) >= 2:
            f = qwen4_forced_record(eng, p_ids, o_ids, eval_start=0)
            forced_clean = {k: v for k, v in f.items() if k != "used_fallback"}
            c["forced"] = forced_clean
            c["teacher_forcing"] = _teacher_forcing_summary(forced_clean, len(p_ids))
        cs.append(c)
    rec: Dict[str, Any] = dict(
        format=FORMAT_V2,
        architecture="qwen4_moe",
        model_id=model_id,
        model=model_id,
        yasakani=version,
        engine_version=version,
        kv_mode=kv_mode,
    )
    if gpu:
        rec["gpu"] = gpu
        rec["reference_gpu"] = gpu
    rec["thresholds"] = thresholds_for("qwen4_moe")
    rec["cases"] = cs
    if first_prompt and first_ids:
        rec["consistency"] = dict(
            kind="m1_vs_m8",
            prompt_ids=first_prompt,
            probe_tokens=first_ids[:M8_ROWS],
        )
    return rec


def qwen4_close_check(eng, got: List[dict], ref: SelfcheckReference | Mapping[str, Any]) -> CloseResult:
    """Teacher-forced NLL close-check for Qwen4 using ``eng.verify_nll`` (native or legacy fallback)."""
    ref_obj = ref if isinstance(ref, SelfcheckReference) else normalize_reference(ref)
    res = CloseResult()
    if not callable(getattr(eng, "verify_nll", None)):
        res.problems.append("the Qwen4 engine object cannot run teacher-forced verification (no verify_nll method)")
        return res
    want_map = ref_obj.case_map()
    sure_margin = float(ref_obj.thresholds.get("sure_margin", TOLERANCE["sure_margin"]))
    for g in got:
        cref = want_map.get(g["name"])
        dat = forced_data_of(cref) if cref is not None else None
        if dat is None:
            res.problems.append(
                "%s: the reference file has no teacher-forced predictions to compare with (re-create it with yasakani selfcheck --write)"
                % g["name"]
            )
            continue
        ids = dat["ids"]
        forced = dat["forced"]
        ev_start = max(0, int(forced.get("eval_start", 0)))
        mine = list(g.get("_ids") or [])
        fd = None if mine == ids else next((i for i, (x, y) in enumerate(zip(mine, ids)) if x != y), min(len(mine), len(ids)))
        p_ids = list(g.get("_prompt") or [])
        tf = eng.verify_nll(p_ids + ids, eval_start=ev_start, return_margins=True, reset=True)
        try:
            eng.reset()
        except Exception:
            pass
        res.cases.append(
            compare_case(
                g["name"],
                len(p_ids),
                forced,
                tf["argmax"],
                tf["nll"],
                sure_margin=sure_margin,
                first_diff=fd,
                extra_nonfinite=int(tf.get("nonfinite", 0) or 0),
            )
        )
    return res


def qwen4_m1_vs_m8_consistency(eng, prompt_ids: Sequence[int], probe_tokens: Sequence[int]) -> BatchConsistency:
    """Compare Qwen4 sequential M=1 ``step_logits`` against batched M=8 ``verify_batch_logits``.

    On legacy 31-export DLLs without ``yskn_q4_verify_batch_logits``, cleanly returns a skipped
    :class:`BatchConsistency` (``SKIP (legacy DLL)``) without failing.
    """
    import numpy as np
    p_ids = [int(x) for x in prompt_ids]
    probe = [int(x) for x in list(probe_tokens)[:M8_ROWS]]
    if not p_ids or not probe:
        return BatchConsistency(skipped=True, skip_reason="SKIP (no probe tokens available)")
    if not getattr(eng, "supports_verify_batch_logits", False) or not callable(getattr(eng, "verify_batch_logits", None)):
        return BatchConsistency(
            prompt_tokens=len(p_ids),
            probe_tokens=len(probe),
            skipped=True,
            skip_reason="SKIP (legacy DLL: no yskn_q4_verify_batch_logits export)",
            notes=["SKIP (legacy DLL)"],
        )
    try:
        # Run A: M=1 sequential step_logits
        eng.reset()
        eng.prefill(p_ids)
        logits_m1 = []
        argmax_m1 = []
        for tok in probe:
            row = np.asarray(eng.step_logits(int(tok), use_graph=False), dtype=np.float32).copy()
            logits_m1.append(row)
            fin = np.isfinite(row)
            argmax_m1.append(int(np.argmax(np.where(fin, row, -np.inf))) if np.any(fin) else 0)

        # Run B: M=8 verify_batch_logits
        eng.reset()
        eng.prefill(p_ids)
        batch = eng.verify_batch_logits(probe, return_logits=True, return_top1_val=True, allow_fallback=False)
        logits_m8 = np.asarray(batch["logits"], dtype=np.float32)
        argmax_m8 = [int(x) for x in batch["argmax"]]
    finally:
        try:
            eng.reset()
        except Exception:
            pass
    res = _compare_m1_m8_logits(len(p_ids), np.stack(logits_m1, axis=0), argmax_m1, logits_m8, argmax_m8)
    res.default_max_abs_logit_diff = QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF
    return res


# ---- Inkling-2 selfcheck v2 helpers (zero C ABI change: existing feed_many / step_many / step) -----------------------------------
def _ink2_backend_ops(eng):
    """Resolve Inkling-2 low-level ``(feed_prefix_fn, step_fn, step_many_fn, max_step_rows)`` for real or mock engines."""
    nat = getattr(eng, "native", None)
    nat_abi = int(getattr(nat, "abi", 2) or 0) if nat is not None else 2

    if nat is not None and callable(getattr(nat, "step_many", None)) and nat_abi >= 2:
        step_many_fn = lambda ids: nat.step_many(ids, logits=True)
        max_rows = int(getattr(nat, "max_step_rows", M8_ROWS) or M8_ROWS)
    elif callable(getattr(eng, "step_many", None)):
        step_many_fn = lambda ids: eng.step_many(ids, logits=True)
        max_rows = int(getattr(eng, "max_step_rows", M8_ROWS) or M8_ROWS)
    else:
        step_many_fn = None
        max_rows = 1

    if nat is not None and callable(getattr(nat, "step", None)):
        step_fn = lambda tok: nat.step(int(tok))
    else:
        step_fn = lambda tok: eng.step(int(tok))

    def feed_prefix_fn(prefix_ids: Sequence[int]) -> None:
        if not prefix_ids:
            return
        if nat is not None and callable(getattr(nat, "feed_many", None)) and nat_abi >= 2:
            nat.feed_many(prefix_ids)
        elif callable(getattr(eng, "feed_many", None)):
            eng.feed_many(prefix_ids)
        elif callable(getattr(eng, "read_prompt", None)):
            eng.read_prompt(list(prefix_ids))
        else:
            for tok in prefix_ids:
                step_fn(int(tok))

    return feed_prefix_fn, step_fn, step_many_fn, max(1, max_rows)


def ink2_teacher_forced(
    eng,
    prompt: Sequence[int],
    ids: Sequence[int],
    *,
    eval_start: Optional[int] = None,
    chunk_size: int = M8_ROWS,
) -> dict:
    """Teacher-forced NLL evaluation for Inkling-2 using ``feed_many`` + ``step_many`` (no C ABI change)."""
    import numpy as np
    p_ids = [int(x) for x in prompt]
    o_ids = [int(x) for x in ids]
    seq = p_ids + o_ids
    if len(seq) < 2:
        raise ValueError("ink2_teacher_forced requires at least 2 tokens")
    ev_start = max(0, len(p_ids) - 1) if eval_start is None else max(0, int(eval_start))
    if ev_start >= len(seq) - 1:
        raise ValueError("eval_start=%d out of range for sequence length %d" % (ev_start, len(seq)))

    feed_prefix, step_fn, step_many_fn, max_step_rows = _ink2_backend_ops(eng)
    eff_chunk = min(max(1, int(chunk_size)), max_step_rows) if step_many_fn is not None else 1

    all_argmax: List[int] = []
    all_nll: List[float] = []
    all_margin: List[float] = []
    total_nf = 0
    try:
        eng.reset()
        if ev_start > 0:
            feed_prefix(seq[:ev_start])
        inputs = seq[ev_start:-1]
        targets = seq[ev_start + 1:]
        pos = 0
        while pos < len(inputs):
            take = min(eff_chunk, len(inputs) - pos)
            sub_in = inputs[pos : pos + take]
            sub_tgt = targets[pos : pos + take]
            if step_many_fn is not None and take >= 1:
                logits_chunk, _, _ = step_many_fn(sub_in)
            else:
                logits_chunk = np.stack([np.asarray(step_fn(int(t)), dtype=np.float32) for t in sub_in], axis=0)
            am, nl, mg, nf = logits_nll_stats(logits_chunk, sub_tgt)
            all_argmax.extend(int(x) for x in am.tolist())
            all_nll.extend(float(x) for x in nl.tolist())
            all_margin.extend(float(x) for x in mg.tolist())
            total_nf = min(0x7FFFFFFF, total_nf + int(nf))
            pos += take
    finally:
        try:
            eng.reset()
        except Exception:
            pass

    return dict(
        rows=eff_chunk,
        eval_start=ev_start,
        argmax=all_argmax,
        nll=all_nll,
        margin=all_margin,
        nonfinite=total_nf,
    )


def ink2_forced_record(
    eng,
    prompt: Sequence[int],
    ids: Sequence[int],
    *,
    eval_start: Optional[int] = None,
    chunk_size: int = M8_ROWS,
) -> dict:
    """Rounded teacher-forced predictions dict suitable for writing into Inkling-2 v2 ``selfcheck.json``."""
    tf = ink2_teacher_forced(eng, prompt, ids, eval_start=eval_start, chunk_size=chunk_size)
    return dict(
        rows=int(tf["rows"]),
        eval_start=int(tf["eval_start"]),
        argmax=[int(x) for x in tf["argmax"]],
        nll=[round(float(x), NLL_DIGITS) for x in tf["nll"]],
        margin=[round(float(x), MARGIN_DIGITS) for x in tf["margin"]],
    )


def ink2_reference_record(
    eng,
    got: List[dict],
    *,
    model_id: str,
    version: str,
    gpu: Optional[str] = None,
    chunk_size: int = M8_ROWS,
) -> dict:
    """Build a unified ``format: 2`` reference JSON record for Inkling-2 (unlocked ``--write``)."""
    cs = []
    first_prompt: Optional[List[int]] = None
    first_ids: Optional[List[int]] = None
    for g in got:
        p_ids = [int(x) for x in (g.get("_prompt") or [])]
        o_ids = [int(x) for x in (g.get("_ids") or [])]
        if first_prompt is None and p_ids and o_ids:
            first_prompt, first_ids = p_ids, o_ids
        sha = ids_sha(o_ids)
        forced = ink2_forced_record(eng, p_ids, o_ids, eval_start=max(0, len(p_ids) - 1), chunk_size=chunk_size)
        c: Dict[str, Any] = dict(
            name=g["name"],
            messages=g.get("messages") or [],
            template_kwargs=g.get("template_kwargs") or {},
            prompt_ids=p_ids,
            prompt_tokens=len(p_ids),
            prompt_sha256=ids_sha(p_ids),
            tokens=o_ids,
            ids=o_ids,
            sha256=sha,
            token_sha256=sha,
            head=o_ids[:16],
            forced=forced,
            teacher_forcing=_teacher_forcing_summary(forced, len(p_ids)),
        )
        cs.append(c)
    rec: Dict[str, Any] = dict(
        format=FORMAT_V2,
        architecture="inkling2",
        model_id=model_id,
        yasakani=version,
        engine_version=version,
    )
    if gpu:
        rec["gpu"] = gpu
        rec["reference_gpu"] = gpu
    rec["thresholds"] = thresholds_for("inkling2")
    rec["cases"] = cs
    if first_prompt and first_ids:
        rec["consistency"] = dict(
            kind="m1_vs_m8",
            prompt_ids=first_prompt,
            probe_tokens=first_ids[:M8_ROWS],
        )
    return rec


def ink2_close_check(eng, got: List[dict], ref: SelfcheckReference | Mapping[str, Any]) -> CloseResult:
    """Teacher-forced NLL close-check for Inkling-2 via ``feed_many`` + ``step_many``."""
    ref_obj = ref if isinstance(ref, SelfcheckReference) else normalize_reference(ref)
    res = CloseResult()
    want_map = ref_obj.case_map()
    sure_margin = float(ref_obj.thresholds.get("sure_margin", TOLERANCE["sure_margin"]))
    for g in got:
        cref = want_map.get(g["name"])
        dat = forced_data_of(cref) if cref is not None else None
        if dat is None:
            res.problems.append(
                "%s: the reference file has no teacher-forced predictions to compare with (re-create it with yasakani selfcheck --write)"
                % g["name"]
            )
            continue
        ids = dat["ids"]
        forced = dat["forced"]
        ev_start = max(0, int(forced.get("eval_start", 0)))
        mine = list(g.get("_ids") or [])
        fd = None if mine == ids else next((i for i, (x, y) in enumerate(zip(mine, ids)) if x != y), min(len(mine), len(ids)))
        p_ids = list(g.get("_prompt") or [])
        tf = ink2_teacher_forced(eng, p_ids, ids, eval_start=ev_start, chunk_size=int(forced.get("rows", M8_ROWS)))
        res.cases.append(
            compare_case(
                g["name"],
                len(p_ids),
                forced,
                tf["argmax"],
                tf["nll"],
                sure_margin=sure_margin,
                first_diff=fd,
                extra_nonfinite=int(tf.get("nonfinite", 0) or 0),
            )
        )
    return res


def ink2_m1_vs_m8_consistency(eng, prompt_ids: Sequence[int], probe_tokens: Sequence[int]) -> BatchConsistency:
    """Compare Inkling-2 sequential M=1 ``step`` against batched M=8 ``step_many`` (zero C ABI change)."""
    import numpy as np
    p_ids = [int(x) for x in prompt_ids]
    feed_prefix, step_fn, step_many_fn, max_step_rows = _ink2_backend_ops(eng)
    probe = [int(x) for x in list(probe_tokens)[: min(M8_ROWS, max_step_rows)]]
    if not p_ids or not probe:
        return BatchConsistency(skipped=True, skip_reason="SKIP (no probe tokens available)")
    if step_many_fn is None or max_step_rows < 2:
        return BatchConsistency(
            prompt_tokens=len(p_ids),
            probe_tokens=len(probe),
            skipped=True,
            skip_reason="SKIP (engine does not support step_many)",
            notes=["SKIP (no step_many)"],
        )
    try:
        # Run A: M=1 sequential step
        eng.reset()
        feed_prefix(p_ids)
        logits_m1 = []
        argmax_m1 = []
        for tok in probe:
            row = np.asarray(step_fn(int(tok)), dtype=np.float32).copy()
            logits_m1.append(row)
            fin = np.isfinite(row)
            argmax_m1.append(int(np.argmax(np.where(fin, row, -np.inf))) if np.any(fin) else 0)

        # Run B: M=8 batched step_many
        eng.reset()
        feed_prefix(p_ids)
        logits_m8, argmax_m8_arr, _ = step_many_fn(probe)
        logits_m8 = np.asarray(logits_m8, dtype=np.float32)
        argmax_m8 = [int(x) for x in argmax_m8_arr]
    finally:
        try:
            eng.reset()
        except Exception:
            pass
    res = _compare_m1_m8_logits(len(p_ids), np.stack(logits_m1, axis=0), argmax_m1, logits_m8, argmax_m8)
    res.default_max_abs_logit_diff = QWEN4_M1_M8_MAX_ABS_LOGIT_DIFF
    return res
