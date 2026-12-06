# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""``yasakani bench --edit`` (0.1.6): the three edit tasks of the speed tables of the repository's README, run on this PC.

The tasks are package data (``edit_tasks.json``): the code edit and the JSONL edit of the README table (``bench/20261103/prompts/
cases.json``) and the edit of 160 JSONL records of "What 0.1.4 changed" (``bench/20261115/prompts/cases_plus.json``), each with its
output limit and its expected answer.  As in the measurement of the tables: greedy, thinking off, the limit of the task, until the
model ends its answer.  ``--think`` (thinking on) samples as the server does by default: temperature 1.0, top-p 0.95, top-k 20,
min-p 0, one seed per run counted up from ``--seed0`` (default 1), with the server's default output limit of 32,768 tokens for every
task.  So its tok/s varies from run to run, and the thinking part, which mostly does not copy the input, is not sped up much; the
thinking columns of the README tables were measured otherwise and are not what ``--think`` reproduces.

* Speed = (tokens - 1) / seconds, the seconds from the first to the last generated token (the engine's own time: the time to read the
  prompt is not included).  The tables were measured through the server's stream, so these numbers are close to them, not the same.
* Tokens per pass = tokens / passes of the main model, as in ``yasakani bench``.
* The answer is compared with the expected one as the measurement client did: white space around it and a Markdown code fence are
  ignored; otherwise it must be the same text.
* Wide copy passes (0.1.4: a pass that copies the input checks up to 64 tokens) were used on compute capability 12.x (RTX 50
  series) only up to 0.1.6; since 0.1.7 on RTX 30 / 40 too where the check of yasakani/widecheck.py finds them correct and faster.
  The header gives the widths the engine has open on this GPU (``--wide``); the ``wide`` column counts them.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ._native import YasakaniError

TASKS_FILE = Path(__file__).with_name("edit_tasks.json")
FORMAT = "yasakani-edit-tasks-1"
THINK_MAX_TOKENS = 32768                                       # --think: the output limit of every task (the server's default)
THINK_TEMPERATURE, THINK_TOP_P, THINK_TOP_K = 1.0, 0.95, 20    # --think: the package's default sampling (chat.DEFAULT_*), min-p 0


@dataclass(frozen=True)
class EditTask:
    name: str
    title: str
    max_tokens: int
    messages: List[dict]
    expected: str


def load_tasks(path=None) -> List[EditTask]:
    """The tasks of ``edit_tasks.json``; every expected answer is checked against its SHA-256."""
    p = Path(path) if path else TASKS_FILE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        raise YasakaniError("cannot read the edit tasks (%s): %s" % (p.name, ex))
    if data.get("format") != FORMAT:
        raise YasakaniError("%s: unknown format %r" % (p.name, data.get("format")))
    out = []
    for t in data.get("tasks") or []:
        exp = t["expected"]
        if hashlib.sha256(exp.encode("utf-8")).hexdigest() != t["expected_sha256"]:
            raise YasakaniError("%s: the expected answer of %s does not match its checksum" % (p.name, t["name"]))
        out.append(EditTask(name=t["name"], title=t["title"], max_tokens=int(t["max_tokens"]), messages=t["messages"], expected=exp))
    if not out:
        raise YasakaniError("%s holds no tasks" % p.name)
    return out


def answer_of(text: str) -> str:
    """The answer as the measurement client read it: white space around it and one Markdown code fence dropped."""
    got = text.strip()
    if got.startswith("```"):
        got = got.split("\n", 1)[1] if "\n" in got else got
        got = got.rsplit("```", 1)[0] if got.rstrip().endswith("```") else got
    return got.strip()


def compare(expected: str, text: str) -> Tuple[bool, int]:
    """(same as the expected answer, number of differing lines: removed + added)."""
    exp, got = expected.strip(), answer_of(text)
    if got == exp:
        return True, 0
    diff = [ln for ln in difflib.unified_diff(exp.split("\n"), got.split("\n"), lineterm="", n=0)
            if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    return False, len(diff)


def max_tokens_of(task: EditTask, think: bool) -> int:
    """The output limit of a run: the task's own (that of the tables) with thinking off, 32,768 for every task with ``--think``."""
    return THINK_MAX_TOKENS if think else task.max_tokens


def sampling_of(think: bool, seed: int = 0):
    """Greedy with thinking off; with ``--think`` temperature 1.0, top-p 0.95, top-k 20, min-p 0 and ``seed``."""
    from .engine import Sampling
    if not think:
        return Sampling(temperature=0.0)
    return Sampling(THINK_TEMPERATURE, THINK_TOP_P, THINK_TOP_K, 0.0, int(seed))


def _engine_dll_info(engine) -> Dict[str, str]:
    """Extract ``{"file", "sha256"}`` safely across Engine, Qwen4Engine, Ink2Engine, and mock engines."""
    cand = getattr(getattr(engine, "lib", None), "path", None) or getattr(engine, "dll", None)
    if not cand:
        return dict(file="(unknown)", sha256="")
    p = Path(str(cand))
    if p.is_file():
        return dict(file=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return dict(file=p.name, sha256="")


def _pack_identity(pack) -> Tuple[str, str]:
    """Extract ``(model_id, weights_name)`` from a ModelPack, Ink2Pack, Qwen4 info dict, or stub."""
    if isinstance(pack, dict):
        model_id = str(pack.get("model_id") or "unknown")
        w = pack.get("weights")
    else:
        model_id = str(getattr(pack, "model_id", "unknown"))
        w = getattr(pack, "weights", None)
    weights_name = Path(w).name if w else model_id
    return model_id, weights_name


def wide_status(engine, gpu) -> Tuple[str, str]:
    """("on" | "off" | "unknown", one line): does the engine use wide copy passes on this GPU?  ``gpu`` is the GpuInfo of nvidia-smi
    (None when it is not known which GPU the engine uses)."""
    spec = getattr(engine, "spec", None)
    lib = getattr(engine, "lib", None)
    fn = getattr(lib, "fn", None) if lib is not None else None
    if not isinstance(spec, dict) or not isinstance(fn, dict):
        return "off", "wide copy passes: not applicable for this model architecture"
    rows = int(spec.get("copy_rows", 16))
    if "yskn_prepare_wide" not in fn or rows <= 16:
        return "off", "wide copy passes: off (this engine library or setting copies with passes of up to 16 tokens)"
    st = engine.wide_state() if callable(getattr(engine, "wide_state", None)) else None
    if st is not None:                                           # 0.1.7: what the engine has open (yasakani/widecheck.py)
        from .widecheck import widths_text
        mask = st.mask if st.allowed else 0
        if not mask:
            return "off", ("wide copy passes: off (code %s, compute capability %s); this GPU copies with passes of up to 16 tokens"
                           % (st.code_text, st.cc_text))
        return "on", ("wide copy passes: on, %s (code %s, compute capability %s); measured on the RTX 5090 only, checked on this GPU "
                      "by yasakani/widecheck.py unless --wide force" % (widths_text(mask), st.code_text, st.cc_text))
    cc = getattr(gpu, "compute_cap", None)
    if cc is None:
        return "unknown", ("wide copy passes: not known (nvidia-smi gave no compute capability); they are used on compute capability "
                           "12.x (RTX 50 series) only.  The column \"wide\" counts the passes that were wide")
    if cc[0] >= 12:
        return "on", ("wide copy passes: on (compute capability %d.%d).  They are used on compute capability 12.x (RTX 50 series) only, "
                      "and were measured on the RTX 5090 only" % cc)
    return "off", ("wide copy passes: off (compute capability %d.%d).  They are used on compute capability 12.x (RTX 50 series) "
                   "only; this GPU copies with passes of up to 16 tokens" % cc)


def header(
    version: str,
    pack,
    engine,
    gpu,
    gpu_lines: Sequence[str],
    think: bool,
    runs: int,
    seed0: int = 1,
    *,
    architecture: Optional[str] = None,
) -> Dict[str, object]:
    """What a pasted result needs to say about itself: package, engine library, GPU, model, wide copy passes, settings (with
    ``--think``: the sampling, the first seed ``seed0`` and the output limit)."""
    status, line = wide_status(engine, gpu)
    g = None
    if gpu is not None:
        g = dict(index=gpu.index, name=gpu.name, compute_capability=gpu.cc_text if gpu.compute_cap else None, driver=gpu.driver)
    model_id, weights_name = _pack_identity(pack)
    out: Dict[str, object] = dict(
        test="edit",
        version=version,
        engine=_engine_dll_info(engine),
        gpu=g,
        gpu_lines=list(gpu_lines),
        model=model_id,
        weights=weights_name,
        context=int(getattr(engine, "max_ctx", 0) or 0),
        wide_copy_passes=status,
        wide_copy_passes_note=line,
        thinking=bool(think),
        runs_per_task=int(runs),
        greedy=not think,
        sampling=None if not think else dict(temperature=THINK_TEMPERATURE, top_p=THINK_TOP_P, top_k=THINK_TOP_K, min_p=0.0,
                                             first_seed=int(seed0)),
        output_limit=THINK_MAX_TOKENS if think else None,          # None: greedy, and each task's own limit (rows: max_tokens)
    )
    if architecture:
        out["architecture"] = str(architecture)
    return out


def header_lines(h: Dict[str, object]) -> List[str]:
    g = h["gpu"]
    if g:
        gl = "GPU %d: %s, compute capability %s, driver %s" % (g["index"], g["name"], g["compute_capability"] or "?", g["driver"] or "?")
    else:
        gl = "; ".join(h["gpu_lines"]) or "not known"
    if h["thinking"]:
        sm = h["sampling"]
        how = ("thinking on: temperature %s, top-p %s, top-k %d, seeds from %d (one per run), output limit %d tokens"
               % (sm["temperature"], sm["top_p"], sm["top_k"], sm["first_seed"], h["output_limit"]))
    else:
        how = "greedy, thinking off"
    n = h["runs_per_task"]
    sha_prefix = (h["engine"].get("sha256") or "")[:16] or "-"
    return ["yasakani bench --edit: the 3 edit tasks of the speed tables (%s, %d run%s each)" % (how, n, "" if n == 1 else "s"),
            "package  yasakani %s" % h["version"],
            "engine   %s  sha256 %s" % (h["engine"]["file"], sha_prefix),
            "gpu      " + gl,
            "model    %s  (context %d tokens)" % (h["weights"], h["context"]),
            h["wide_copy_passes_note"],
            "%-17s %3s %7s %7s %8s %8s %11s %5s  %s" % ("task", "run", "prompt", "tokens", "seconds", "tok/s", "tokens/pass", "wide",
                                                        "answer")]


def row_line(r: Dict[str, object]) -> str:
    ans = "= expected" if r["same"] else "differs (%d lines)" % r["diff_lines"]
    if r["finish"] != "stop":
        ans += ", hit the limit of %d tokens" % r["max_tokens"]
    return "%-17s %3d %7d %7d %8.3f %8.1f %11.2f %5d  %s" % (r["title"], r["run"], r["prompt_tokens"], r["tokens"], r["seconds"],
                                                           r["tokens_per_s"], r["tokens_per_pass"], r["wide_passes"], ans)


def _uses_direct_yskn_engine(runner) -> bool:
    """True for Qwen3.8 / Gemma 4 ``ChatRunner`` backed by ``Engine`` (exposes raw ``r.ids`` and wide-copy stats)."""
    eng = getattr(runner, "engine", None)
    fmt = getattr(runner, "fmt", None)
    if eng is None or fmt is None:
        return False
    return (
        callable(getattr(eng, "generate", None))
        and callable(getattr(eng, "set_sampling", None))
        and callable(getattr(runner, "prepare_checked", None))
        and hasattr(fmt, "think_end")
    )


def _next_seed_of(runner, default: int) -> int:
    fn = getattr(runner, "next_seed", None)
    return int(fn()) if callable(fn) else int(default)


def _run_task_via_runner(runner, task: EditTask, think: bool, run: int) -> Dict[str, object]:
    """Universal edit task runner using ``runner.run(ChatParams, emit) -> Usage`` across all 4 model families."""
    import numpy as np
    from .chat import ChatParams

    eng = getattr(runner, "engine", None)
    limit = max_tokens_of(task, think)
    seed = _next_seed_of(runner, run) if think else 0
    s = sampling_of(think, seed)
    params = ChatParams(
        messages=[dict(m) for m in task.messages],
        max_tokens=limit,
        temperature=0.0 if not think else s.temperature,
        top_p=1.0 if not think else s.top_p,
        top_k=1 if not think else s.top_k,
        min_p=0.0,
        seed=s.seed if think else None,
        loop_guard=False,
        template_kwargs={"enable_thinking": bool(think)},
    )
    if eng is not None and callable(getattr(eng, "reset", None)):
        eng.reset()
    content_chunks: List[str] = []
    reasoning_chunks: List[str] = []

    def emit(kind: str, data) -> None:
        if kind == "content" and isinstance(data, str):
            content_chunks.append(data)
        elif kind == "reasoning" and isinstance(data, str):
            reasoning_chunks.append(data)

    usage = runner.run(params, emit)
    content = "".join(content_chunks)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    n = int(getattr(usage, "completion_tokens", 0) or 0)
    reasoning = int(getattr(usage, "reasoning_tokens", 0) or 0)
    secs = float(getattr(usage, "gen_ms", 0.0) or 0.0) / 1000.0
    passes = int(getattr(usage, "passes", 0) or 0)
    finish = str(getattr(usage, "finish", "stop") or "stop")
    cached_tokens = int(getattr(usage, "cached_tokens", 0) or 0)
    spec = getattr(usage, "spec", None)
    draft_n = int(getattr(usage, "draft_n", 0) or 0)
    draft_n_accepted = int(getattr(usage, "draft_n_accepted", 0) or 0)
    wide_passes = int(getattr(usage, "wide_passes", 0) or 0)

    raw_ids = getattr(usage, "ids", None)
    if raw_ids is not None:
        ids_sha = hashlib.sha256(np.asarray(raw_ids, "<i4").tobytes()).hexdigest()
    else:
        ids_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()

    if n > 1 and secs > 0:
        tps = round((n - 1) / secs, 1)
    elif n == 1 and secs > 0:
        tps = round(n / secs, 1)
    else:
        tps = 0.0

    if isinstance(spec, dict) and spec.get("tokens_per_pass"):
        tpp = round(float(spec["tokens_per_pass"]), 2)
    else:
        tpp = round(n / max(1, passes if passes > 0 else n), 2) if n > 0 else 0.0

    same, diff_lines = compare(task.expected, content)
    row: Dict[str, object] = dict(
        task=task.name,
        title=task.title,
        run=run,
        prompt_tokens=prompt_tokens,
        tokens=n,
        reasoning_tokens=reasoning,
        seconds=round(secs, 3),
        tokens_per_s=tps,
        tokens_per_pass=tpp,
        passes=passes if passes > 0 else n,
        wide_passes=wide_passes,
        finish=finish,
        max_tokens=limit,
        seed=s.seed if think else None,
        same=same,
        diff_lines=diff_lines,
        ids_sha256=ids_sha,
        wide_backoffs=0,
        t_copy=[0.0, 0.0, 0.0, 0.0],
        cached_tokens=cached_tokens,
    )
    if isinstance(spec, dict):
        row["spec"] = dict(spec)
    if draft_n > 0:
        row["draft_n"] = draft_n
        row["draft_n_accepted"] = draft_n_accepted
    return row


def run_task(runner, task: EditTask, think: bool, run: int) -> Dict[str, object]:
    """One generation of one task from a fresh engine state (the prompt is read in full): greedy with the task's limit, or with
    ``--think`` sampled with the next seed of the runner (``--seed0``, then one more per run) and the limit 32,768.

    Uses the direct ``Engine`` path for Qwen3.8 / Gemma 4 ``ChatRunner`` (preserving raw token ID hashes and wide-copy timing
    counters), and the unified ``runner.run(ChatParams, emit) -> Usage`` interface for Qwen4, Inkling-2, and generic runners."""
    if not _uses_direct_yskn_engine(runner):
        return _run_task_via_runner(runner, task, think, run)
    import numpy as np
    from .chat import ChatParams
    from .textio import OutputStream
    eng, fmt = runner.engine, runner.fmt
    limit, s = max_tokens_of(task, think), sampling_of(think, _next_seed_of(runner, run) if think else 0)
    params = ChatParams(messages=[dict(m) for m in task.messages], max_tokens=limit, temperature=s.temperature, top_p=s.top_p,
                        top_k=s.top_k, min_p=s.min_p, seed=s.seed, loop_guard=False, template_kwargs={"enable_thinking": bool(think)})
    prompt, in_reasoning = runner.prepare_checked(params)
    eng.reset()
    eng.set_sampling(s)
    r = eng.generate(prompt, limit)
    eos_ids = getattr(getattr(eng, "pack", None), "eos_ids", None)
    stream = OutputStream(fmt, in_reasoning, hidden_ids=eos_ids) if eos_ids is not None else OutputStream(fmt, in_reasoning)
    content = "".join(t for kind, t in stream.feed(np.asarray(r.ids, np.int32), final=True) if kind == "content")
    n = len(r.ids)
    reasoning = stream.think_end_at if stream.think_end_at is not None else (n if stream.in_reasoning else 0)
    secs = r.gen_ms / 1000.0
    same, diff_lines = compare(task.expected, content)
    return dict(task=task.name, title=task.title, run=run, prompt_tokens=len(prompt), tokens=n, reasoning_tokens=int(reasoning),
                seconds=round(secs, 3), tokens_per_s=round((n - 1) / secs, 1) if (n > 1 and secs > 0) else 0.0,
                tokens_per_pass=round(n / max(1, r.passes), 2), passes=int(r.passes),
                wide_passes=int(r.stats.get("wide_passes", 0)), finish=r.finish, max_tokens=limit, seed=s.seed if think else None,
                same=same, diff_lines=diff_lines, ids_sha256=hashlib.sha256(np.asarray(r.ids, "<i4").tobytes()).hexdigest(),
                # 0.1.7 (0 with older engine libraries): back-offs of the copy loop and its final times of copy cycles (16..64 rows, ms)
                wide_backoffs=int(r.stats.get("wide_backoffs", 0)),
                t_copy=[round(float(r.stats.get("t_copy_%d" % k, 0.0)), 2) for k in (16, 32, 48, 64)])


def needed_context(runner, task: EditTask, think: bool) -> int:
    """Tokens of context the task needs: its prompt, its output limit (32,768 with ``--think``) and the engine's margin."""
    from .chat import ChatParams
    from .engine import CONTEXT_MARGIN
    prep_fn = getattr(runner, "prepare", None)
    if callable(prep_fn):
        prepared = prep_fn(ChatParams(messages=[dict(m) for m in task.messages], template_kwargs={"enable_thinking": bool(think)}))
        prompt = prepared[0] if isinstance(prepared, tuple) else prepared
        prompt_len = len(prompt)
    else:
        prompt_len = sum(len(str(m.get("content", ""))) for m in task.messages) // 4 + 16
    return int(prompt_len) + max_tokens_of(task, think) + CONTEXT_MARGIN


def run(runner, tasks: Sequence[EditTask], *, think: bool = False, runs: int = 1,
        on_row: Optional[Callable[[Dict[str, object]], None]] = None,
        on_skip: Optional[Callable[[EditTask, int], None]] = None) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Every task ``runs`` times.  A task whose prompt and output limit do not fit the engine's context is skipped.
    Returns (rows, skipped)."""
    rows, skipped = [], []
    max_ctx = getattr(getattr(runner, "engine", None), "max_ctx", None)
    for task in tasks:
        need = needed_context(runner, task, think)
        if max_ctx is not None and need > max_ctx:
            skipped.append(dict(task=task.name, title=task.title, needs_context=need))
            if on_skip:
                on_skip(task, need)
            continue
        for k in range(max(1, int(runs))):
            row = run_task(runner, task, think, k + 1)
            rows.append(row)
            if on_row:
                on_row(row)
    return rows, skipped


def run_cli(
    args,
    *,
    version: str,
    pack,
    eng,
    runner,
    tasks: Sequence[EditTask],
    gpu=None,
    gpu_lines: Sequence[str] = (),
    architecture: Optional[str] = None,
) -> int:
    """Shared CLI execution and output formatter for ``yasakani bench --edit`` across all 4 model families."""
    try:
        head = header(
            version,
            pack,
            eng,
            gpu,
            gpu_lines,
            args.think,
            args.runs,
            seed0=getattr(args, "seed0", 1),
            architecture=architecture,
        )
        if not args.json:
            for line in header_lines(head):
                print(line, flush=True)

        def skip(task, need):
            if not args.json:
                print("%-17s skipped: needs a context of %d tokens, the engine has %d (--max-ctx)" % (task.title, need, eng.max_ctx), flush=True)

        rows, skipped = run(
            runner,
            tasks,
            think=args.think,
            runs=args.runs,
            on_skip=skip,
            on_row=None if args.json else (lambda r: print(row_line(r), flush=True)),
        )
    finally:
        eng.close()
    mean = means(rows)
    if args.json:
        print(json.dumps(dict(head, runs=rows, skipped=skipped, mean_tokens_per_s=mean), indent=1))
    else:
        if args.runs > 1 and rows:
            print("mean tok/s: " + ", ".join("%s %.1f" % (t.title, mean[t.name]) for t in tasks if t.name in mean))
        print(footer(args.think))
    return 1 if skipped else 0


def means(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """Mean tok/s of each task (in the order of the rows)."""
    out: Dict[str, List[float]] = {}
    for r in rows:
        out.setdefault(r["task"], []).append(r["tokens_per_s"])
    return {k: round(sum(v) / len(v), 1) for k, v in out.items()}


FOOTER = ("tok/s = (tokens - 1) / seconds, the seconds from the first to the last generated token (reading the prompt not included).  "
          "The README tables were measured through the server's stream, 2 runs per task.")
FOOTER_THINK = ("tok/s = (tokens - 1) / seconds, the seconds from the first to the last generated token (reading the prompt not "
                "included), the thinking included.  With --think the model samples (temperature 1.0, output limit 32768 tokens), so "
                "tok/s varies from run to run, and the thinking part is not sped up much.  The thinking columns of the README tables "
                "were measured otherwise; this does not reproduce them.")


def footer(think: bool) -> str:
    """The last line: what the numbers are, and how the tables were measured (thinking off) or why they are not reproduced."""
    return FOOTER_THINK if think else FOOTER
