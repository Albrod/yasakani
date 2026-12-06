# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Command line:  ``python -m yasakani  info | serve | chat | bench | selfcheck | verify | report``  (``yasakani`` when installed with
pip)."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import re
import shutil                                    # noqa: F401  (gpu.smi_path looks nvidia-smi up through it; tests patch cli.shutil.which)
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__, BUILD_NOTE
from . import gpu as gpus
from . import loop_adapter
from . import widecheck
from ._native import NativeLib, YasakaniError, find_library, library_loaded, pci_bus_order
from .runtime import ModelPack, RuntimeProfile, hf_inkling2_error, is_qwen4_folder, lib_has_hf_inkling2, lib_has_loop, load_qwen4_suppress_tokens, suppress_fingerprint
from .steer import parse_steer_spec, steer_specs_from_args, validate_steer_specs
from .selfcheck import FORMAT as SELFCHECK_FORMAT
from .selfcheck import cases as _selfcheck_cases, ids_sha as _ids_sha, run as _selfcheck_run    # noqa: F401  (names of 0.1.3: bench scripts use them)

DEFAULT_PORT = 8765
DEFAULT_MAX_QUEUE = 64                           # serve --parallel N: requests that may wait for a stream
CHECK_FILE = "parallel_check.json"               # results of the start-up check of --parallel (once per library, GPU and driver)


# ---- small helpers ----------------------------------------------------------------------------------------------------------------
def _say(*a) -> None:
    print(*a, file=sys.stderr, flush=True)


def _human(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return "%.1f GiB" % n


def _use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR") and (os.name != "nt" or bool(os.environ.get("WT_SESSION") or os.environ.get("TERM")))


def _fix_console() -> None:
    """Never fail on a character the console cannot show (older Windows consoles)."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def _effective_model_dir(args) -> Optional[str]:
    pos = getattr(args, "model_dir_pos", None)
    opt = getattr(args, "model_dir", None)
    if pos and opt:
        if Path(pos).resolve() != Path(opt).resolve():
            raise YasakaniError("model folder given twice with different paths: %s and --model-dir %s" % (pos, opt))
        return opt
    return opt or pos or os.environ.get("YASAKANI_MODEL_DIR")


def _model_dir(args) -> Path:
    d = _effective_model_dir(args)
    if not d:
        raise YasakaniError("give the model folder with --model-dir (or positional MODEL_DIR, or set YASAKANI_MODEL_DIR)")
    return Path(d)


def _fmt_gpu_line(g) -> str:
    mem_t = "%d MiB" % g.total_mib if g.total_mib is not None else "? MiB"
    mem_u = "%d MiB" % g.used_mib if g.used_mib is not None else "? MiB"
    drv = g.driver or "?"
    return "%s, %s, %s, %s" % (g.name, mem_t, mem_u, drv)


def _gpu_lines() -> List[str]:
    exe = gpus.smi_path()                       # nvidia-smi, or the one YASAKANI_NVIDIA_SMI names
    if exe:
        try:
            r = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=15)
            lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
            if lines:
                return lines
        except (OSError, subprocess.SubprocessError) as ex:
            found = gpus.query() or []
            if found:
                return [_fmt_gpu_line(g) for g in found]
            return ["nvidia-smi failed: " + type(ex).__name__]
    found = gpus.query() or []
    if found:
        return [_fmt_gpu_line(g) for g in found]
    if not exe:
        return ["nvidia-smi not found (is the NVIDIA or AMD ROCm driver installed?)"]
    return ["nvidia-smi reported no GPU"]


def _gpu_memory_warning(device: Optional[int] = 0, os_name: Optional[str] = None) -> Optional[str]:
    """After loading: is the GPU's memory (almost) full?  When the model does not fit, Windows keeps part of it in ordinary memory
    and generation becomes several times slower, without any error; on Linux, allocations or CUDA/HIP graph setup may fail.  None when all
    is well or when it cannot be told.  ``device`` is nvidia-smi's row of the GPU (None: not known which)."""
    if device is None:
        return None
    total = used = 0.0
    is_rocm = False
    exe = gpus.smi_path()                       # nvidia-smi, or the one YASAKANI_NVIDIA_SMI names
    if exe:
        try:
            r = subprocess.run([exe, "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=15)
            rows = [[float(x) for x in ln.split(",")] for ln in r.stdout.splitlines() if ln.strip()]
            total, used = rows[0] if len(rows) == 1 else rows[device]
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
    else:
        found = gpus.query() or []
        if not found:
            return None
        g = found[0] if len(found) == 1 else next((x for x in found if x.index == device), None)
        if g is None or g.total_mib is None or g.used_mib is None:
            return None
        total, used = float(g.total_mib), float(g.used_mib)
        is_rocm = bool(getattr(g, "is_rocm", False))
    if total > 0 and used >= 0.95 * total:
        graph_kind = "HIP graph" if is_rocm else "CUDA graph"
        detail = ("When the model does not fit, Windows keeps part of it in ordinary memory and generation becomes several times "
                  "slower, without an error." if (os.name if os_name is None else os_name) == "nt"
                  else "When the model does not fit, allocations or %s setup may fail, or paging may slow generation down." % graph_kind)
        return ("warning: the GPU memory is almost full (%d of %d MiB in use).  %s  Close other programs that use "
                "the GPU, or lower --max-ctx." % (used, total, detail))
    return None


def _visible_gpu(det, device: int, environ=None, cuda_started: Optional[bool] = None) -> int:
    """0.1.6 (issue #20) + 0.6.4 (issue #44): on a PC with several GPUs, make the GPU of ``--device`` the only one the engine sees
    (``CUDA_VISIBLE_DEVICES`` = its UUID, :func:`yasakani.gpu.visible_only`) and say so in one line.  Returns the device number to open
    the engine with: 0 then, else ``device`` unchanged (one GPU, ``CUDA_VISIBLE_DEVICES`` set by the user, GPU not known).  When
    ``YSKN_DEVICES`` / ``YSKN_TP=2`` requests 2-GPU TP across distinct GPUs, keeps both GPUs visible and returns rank 0 from
    ``YSKN_DEVICES`` instead of isolating a single GPU or assuming device 0.  When nvidia-smi gave no UUID for that GPU, nothing is
    changed and the line says that the engine also sees the other GPUs.  CUDA reads the variable once, when it starts, so nothing is
    changed once an engine library has been loaded in this process."""
    env = os.environ if environ is None else environ
    tp_pair = gpus.tp_multi_gpu(env)
    if tp_pair is not None:
        return tp_pair[0]
    g = gpus.visible_only(det, env)
    if g is None:
        k = det.gpu
        if (k is not None and not getattr(k, "is_rocm", False) and len(det.gpus) > 1 and det.numbered
                and "CUDA_VISIBLE_DEVICES" not in env and not gpus.has_uuid(k)):
            _say("gpu: GPU %d of nvidia-smi (%s); nvidia-smi gave no UUID for it, so the engine also sees the other GPUs" % (k.index, k.name))
        return device
    if (library_loaded() if cuda_started is None else cuda_started):
        return device
    env["CUDA_VISIBLE_DEVICES"] = g.uuid
    _say("gpu: GPU %d of nvidia-smi (%s); the engine sees only this GPU (CUDA_VISIBLE_DEVICES is set to its UUID)" % (g.index, g.name))
    return 0


def _draft_mode_of(args) -> Optional[str]:
    """Resolve ``--draft auto|on|off`` and ``--no-draft`` cleanly across bench/chat/serve/selfcheck."""
    cli_draft = getattr(args, "draft", None)
    no_draft = bool(getattr(args, "no_draft", False))
    if no_draft:
        if cli_draft in ("auto", "on"):
            raise YasakaniError("cannot combine --no-draft with --draft %s" % cli_draft)
        return "off"
    return cli_draft


def _add_model_dir_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("model_dir_pos", nargs="?", metavar="MODEL_DIR",
                    help="folder with the model files (optional positional alternative to --model-dir)")
    sp.add_argument("--model-dir", help="folder with the model files (default: $YASAKANI_MODEL_DIR)")


def _add_engine_args(sp: argparse.ArgumentParser) -> None:
    _add_model_dir_args(sp)
    sp.add_argument("--dll", help="path of yskn.dll (default: $YASAKANI_DLL, or the bin folder next to the package)")
    sp.add_argument("--max-ctx", type=int, default=None,
                    help="context length in tokens: input + thinking + answer (default: the model's 262144; on a GPU with less than "
                         "30,000 MiB, the longest that fits the free GPU memory)")
    sp.add_argument("--device", type=int, default=0, help="the GPU to use, numbered as in `yasakani info` and nvidia-smi (default 0)")
    sp.add_argument("--seed0", type=int, default=1, help="seed of the first request; every request without its own seed uses the next one")
    sp.add_argument("--prefill", choices=gpus.PREFILL_MODES, default=None,
                    help="prompt reading: auto (default; the new, faster reading on a card with 30,000 MiB or more, and on one with "
                         "22,000 MiB or more when --max-ctx leaves 1,800 MiB free beside the context; else as in 0.1.7), "
                         "new (the new reading on any card; under 30,000 MiB with the prompt sizes of 0.1.7) or old (prompt reading and "
                         "passes of 64 tokens as in 0.1.7).  Default: $YASAKANI_PREFILL or auto")
    sp.add_argument("--edit-copy", choices=gpus.EDIT_COPY_MODES, default=None,
                    help="edit copy: on or off.  Default: $YASAKANI_EDIT_COPY or %s" % gpus.EDIT_COPY_DEFAULT)
    _add_wide_args(sp)
    g = sp.add_argument_group("Inkling-2 Mini (model folders of Inkling-2 Mini; other models do not use these)")
    g.add_argument("--fast", choices=("auto", "on", "off"), default=None,
                   help="the fast path of the engine: an 8-bit key/value cache, faster prompt reading and faster kernels; the output "
                        "can differ from off after some tokens.  auto (default): on for RTX 30, 40 and 50 cards (compute "
                        "capability 8.6, 8.9, 12.0; the RTX 50 series also reads prompts on its NVFP4 tensor cores), off for other "
                        "GPUs; on: on any GPU (without the NVFP4 part where there is none); off: the engine as in 0.3.2.  "
                        "Default: $YASAKANI_INK2_FAST or auto (selfcheck: off unless --fast is given, because its reference is of "
                        "the standard path)")
    g.add_argument("--draft", choices=("auto", "on", "off"), default=None,
                   help="the model's drafter proposes a few tokens that the model checks in one pass; the output does not change.  "
                        "auto (default): used only while it makes generation faster; on: always; off: not loaded.  "
                        "Default: $YASAKANI_DRAFT or auto")
    g.add_argument("--no-draft", action="store_true", default=False,
                   help="disable the speculative drafter (equivalent to --draft off)")
    g.add_argument("--dflash-dir", default=None, metavar="DIR",
                   help="folder with an external DFlash2 draft model (config.json + model.safetensors) for HF Inkling-2 Mini "
                        "(default: $YASAKANI_DFLASH_DIR or $YSKN_INK2_DFLASH_DIR)")
    g.add_argument("--draft-depth", type=int, default=None, metavar="N",
                   help="tokens the drafter proposes per pass, 1 to 7 (default: $YASAKANI_DRAFT_DEPTH or the engine's)")
    g.add_argument("--copy", choices=("auto", "off"), default=None,
                   help="copy decoding for edits: ids that repeat the context are proposed and checked in one pass; the output does "
                        "not change.  auto: used when a long match exists and it pays; off.  Default: $YASAKANI_INK2_COPY or off")
    g.add_argument("--copy-min", type=int, default=None, metavar="N",
                   help="shortest match (ids) that copy decoding uses, 4 to 64 (default: $YASAKANI_INK2_COPY_MIN or 8)")
    _add_qwen4_args(sp)


def _add_qwen4_args(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("Qwen4-35B-A3B (model folders with architecture qwen4_moe; other models do not use these)")
    g.add_argument("--ple-mode", choices=("auto", "fp8_pinned", "q4_pinned", "mmap"), default=None,
                   help="Layer-1 20.5B PLE N-gram table Host RAM tier: auto (default: fp8_pinned on >=32 GB RAM, "
                        "q4_pinned on 16-32 GB, else mmap), fp8_pinned (19.07 GiB), q4_pinned (9.83 GiB), or mmap.  "
                        "Default: $YASAKANI_Q4_PLE_MODE or auto")
    g.add_argument("--kv-mode", choices=("rotg4", "bf16"), default=None,
                   help="QSA full-attention KV cache representation: rotg4 (default, 5,760 B/tok with FP8 Indexer) "
                        "or bf16 (21,120 B/tok).  Default: $YASAKANI_Q4_KV_MODE or rotg4")
    g.add_argument("--dflash2", default=None, metavar="PATH",
                   help="path to a Qwen4 DFlash2 speculative drafter weights file (.yq4 / .yskn; default: "
                        "$YASAKANI_Q4_DFLASH2 or files.draft in yasakani.json)")
    g.add_argument("--vision-file", default=None, metavar="PATH",
                   help="path to a Qwen4 Vision Tower YQV4 sidecar (.yskn; default: $YASAKANI_Q4_VISION_FILE "
                        "or files.vision in yasakani.json)")


def _add_suppress_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--suppress-tokens", action="append", type=Path, default=None, metavar="PATH",
                    help="JSON file of output tokens to suppress for the whole process, not per request (repeatable; or "
                         "$YASAKANI_SUPPRESS_TOKENS).  Accepts an ID array, 'target_token_ids'/'suppress_tokens'/'token_ids', "
                         "or exact vocab 'tokens'")
    sp.add_argument("--allow-suppress-special", action="store_true",
                    help="allow --suppress-tokens to include special, control (<think>, <tool_call>, <tool_response>) or EOS tokens")


def _suppress_paths(args) -> List[Path]:
    given = getattr(args, "suppress_tokens", None)
    if given:
        return [Path(p) for p in given]
    env_val = (os.environ.get("YASAKANI_SUPPRESS_TOKENS") or "").strip()
    if not env_val:
        return []
    return [Path(part) for part in env_val.split(os.pathsep) if part.strip()]


def _add_yarn2_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--yarn2", action="store_true",
                    help="experimental: 2x YaRN rotary scaling, planning context up to %d tokens (or --max-ctx up to %d).  "
                         "Outputs differ from the native rotary table at every length; quality beyond 262144 tokens and with the "
                         "5-bit KV cache has not been measured" % (gpus.YARN2_MAX_CTX, gpus.YARN2_MAX_CTX))


def _add_loop_args(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("LOOPthinking mode (optional Qwen3.8-27B / Qwen4-35B-A3B add-on)")
    g.add_argument("--loop", type=int, default=None, metavar="T",
                   help="repeat the middle 16 core layers T times (1..8) with the optional Looped adapter "
                        "(1 = off, 2 = balanced, 3 = accurate; default: $YASAKANI_LOOP or 1)")
    g.add_argument("--loop-omega", type=float, default=None, metavar="W",
                   help="LoopCD-Hidden extrapolation weight in [-1, 1] applied inside <think>...</think> "
                        "(default: 0.0 for Qwen4, 0.15 for Qwen3.8 T>=3 / 0.0 for T=2, or $YASAKANI_LOOP_OMEGA)")
    g.add_argument("--loop-adapter", default=None, metavar="PATH",
                   help="local path (or folder) to the loop adapter .safetensors "
                        "(offline only: place in <model_dir>/loop_adapter/ or ~/.cache/yasakani/loop_adapters/, "
                        "pass --loop-adapter PATH, or use Quickstart for 1-click download)")
    g.add_argument("--loop-all-tokens", action="store_true",
                   help="apply LoopCD-Hidden on all tokens instead of gating to <think>...</think> only")


def _add_steer_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--steer", action="append", default=None, metavar="SPEC",
                    help="directional steering file and optional overrides FILE[:scale=S,attn=A,ffn=F,norm=0|1] "
                         "(repeatable, stacked in order; or $YASAKANI_STEER separated by ';').  Supports steer_v1 "
                         ".safetensors and raw .f32 [num_layers, hidden_size] on Qwen4-35B-A3B")


def _add_wide_args(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("wide copy passes")
    g.add_argument("--wide", choices=widecheck.MODES, default=None,
                   help="copy passes of up to 64 tokens: auto (default; RTX 30 / 40: only the widths a check on this GPU finds correct "
                        "and faster; RTX 50 on, a width this GPU finds slower left out), on (the same as auto since 0.1.7), off, "
                        "force (every width without the check).  Default: $YASAKANI_WIDE or auto")
    g.add_argument("--wide-recheck", action="store_true", help="check the wide copy passes again even when a kept result fits")


def _add_vision_args(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("image input (optional)")
    g.add_argument("--vision", choices=("auto", "on", "off"), default=None,
                   help="Inkling-2 Mini: image input with the image tower of the model folder.  auto (default): on when the folder "
                        "has the tower and the engine library reads images, else text only; on: stop with the reason when it "
                        "cannot be on; off: the tower is not loaded (its GPU memory stays free).  Default: $YASAKANI_INK2_VISION "
                        "or auto.  Qwen3.8 folders use --mmproj, --llama-dir and --vision-model instead")
    g.add_argument("--mmproj", default=os.environ.get("YASAKANI_MMPROJ"),
                   help="projector of Qwen3.8-27B (mmproj-Qwen3.8-27B-BF16.gguf); with --llama-dir and --vision-model it turns on image input")
    g.add_argument("--llama-dir", default=os.environ.get("YASAKANI_LLAMA_DIR"),
                   help="folder with the unpacked llama-b10488-bin-win-cpu-x64.zip (llama.cpp b10488, CPU build for Windows); "
                        "on Linux, with the shared libraries of llama.cpp b10488 built from source (see BUILDING.md)")
    g.add_argument("--vision-model", default=os.environ.get("YASAKANI_VISION_MODEL"),
                   help="a Qwen3.8-27B GGUF (tested: Qwen3.8-27B-Q4_K_M.gguf of bartowski/Qwen3.8-27B-GGUF); only its settings and "
                        "vocabulary are read, never its weights")
    g.add_argument("--vision-cache", default=None, help="folder to keep image features in (default: none)")
    # the defaults are those of yasakani/vision.py (DEFAULT_IMAGE_TOKENS, IMAGE_TOKENS_RANGE, REQUEST_IMAGE_TOKENS_FACTOR); the
    # numbers are written out here so that the help needs no import of numpy (tests/test_vision.py compares them)
    g.add_argument("--vision-threads", type=int, default=None,
                   help="CPU threads for encoding an image (default: one per physical CPU core)")
    g.add_argument("--vision-max-image-tokens", type=int, default=1024, metavar="N",
                   help="downsize every image to at most N image tokens, 64 to 4096 (default 1024; the encode time grows with the "
                        "square of N: about 15 s for 1024 on a 16-core CPU for Qwen3.8; Inkling-2 Mini encodes on the GPU, and "
                        "an image within N tokens is not resized)")
    g.add_argument("--vision-max-request-image-tokens", type=int, default=None, metavar="N",
                   help="at most N image tokens in one request, the images of earlier turns included (default: 8 x the per-image limit)")
    g.add_argument("--vision-allow-local-files", metavar="DIR", default=None,
                   help="also accept local file paths in image_url, for files inside DIR only (default: only data:image URIs)")


def _add_ink2_vision_args(sp: argparse.ArgumentParser) -> None:
    """The image options of yasakani chat: Inkling-2 Mini only (a Qwen3.8 chat refuses them; serve has the full set)."""
    g = sp.add_argument_group("image input (Inkling-2 Mini model folders)")
    g.add_argument("--vision", choices=("auto", "on", "off"), default=None,
                   help="image input with the image tower of the model folder.  auto (default): on when the folder has the tower "
                        "and the engine library reads images, else text only; on: stop with the reason when it cannot be on; off: "
                        "the tower is not loaded (its GPU memory stays free).  Default: $YASAKANI_INK2_VISION or auto")
    g.add_argument("--vision-max-image-tokens", type=int, default=None, metavar="N",
                   help="shrink an image with more than N image tokens to N, 64 to 4096 (default 1024; an image within N tokens "
                        "is not resized)")
    g.add_argument("--vision-max-request-image-tokens", type=int, default=None, metavar="N",
                   help="at most N image tokens in the conversation, the images of earlier turns included (default: 8 x the "
                        "per-image limit)")


def _vision(args):
    """VisionProcessor when all three of --mmproj, --llama-dir and --vision-model are given, else None (text only, as before).
    The options are checked here, before the model loads."""
    given = [getattr(args, k, None) for k in ("mmproj", "llama_dir", "vision_model")]
    if not any(given):
        return None
    if not all(given):
        raise YasakaniError("image input needs all three of --mmproj, --llama-dir and --vision-model")
    from .vision import DEFAULT_IMAGE_TOKENS, VisionProcessor, error_text
    try:                                         # the paths become absolute here, before anything changes the working folder
        vision = VisionProcessor(mmproj=args.mmproj, llama_dir=args.llama_dir, model=args.vision_model, cache=args.vision_cache,
                                 threads=args.vision_threads, allow_local_files=args.vision_allow_local_files or False,
                                 max_image_tokens=getattr(args, "vision_max_image_tokens", DEFAULT_IMAGE_TOKENS),
                                 max_request_image_tokens=getattr(args, "vision_max_request_image_tokens", None))
        vision.check()
    except (ValueError, OSError, RuntimeError, ImportError) as ex:
        raise YasakaniError("image input: %s" % error_text(ex)) from ex
    return vision


def _validate_ink2_vision_args(args) -> None:
    if any(getattr(args, k, None) for k in ("mmproj", "llama_dir", "vision_model")):
        raise YasakaniError("Inkling-2 uses its built-in native vision encoder and does not take --mmproj, --llama-dir or --vision-model")
    from . import inkling2 as ink
    from .vision import LOCAL_FILES_HINT
    args.ink2_vision_mode = ink.vision_mode_of(getattr(args, "vision", None))
    args.ink2_vision_limits = ink.vision_limits(getattr(args, "vision_max_image_tokens", None),
                                                getattr(args, "vision_max_request_image_tokens", None))
    if getattr(args, "image", None) and args.ink2_vision_mode == "off":
        raise YasakaniError("--image needs image input, which is off (--vision off or $YASAKANI_INK2_VISION=off)")
    allow = getattr(args, "vision_allow_local_files", None)
    if allow and not Path(os.path.abspath(os.fspath(allow))).is_dir():
        raise YasakaniError("image input: %s: no such folder: %s" % (LOCAL_FILES_HINT, allow))
    for img_path in (getattr(args, "image", None) or []):
        p = Path(img_path)
        if not p.is_file():
            raise YasakaniError("image input: cannot read image file: %s" % img_path)


def _ink2_tower_problem(pack) -> str:
    """Why the image tower of a published Inkling-2 folder cannot be used ("" when it can): the vision_config of config.json and
    the dtype, shape and bytes of every model.visual.* tensor are checked against Inkling-2 Mini (header only, nothing loaded)."""
    import json
    from . import inkling2_vision as V
    try:
        V.check_vision_config(json.loads((pack.root / "config.json").read_text(encoding="utf-8")))
        seen = set()
        for f in sorted(pack.root.glob("*.safetensors")):         # the files the engine reads model.visual.* from
            header, _, _ = V.read_safetensors_header(f)
            for name, e in header.items():
                if name.startswith(V.PREFIX) and isinstance(e, dict):
                    shape, off = e.get("shape"), e.get("data_offsets")   # the header is not trusted: check the types first
                    if not isinstance(shape, list) or not all(V._int_value(s) and s >= 0 for s in shape):
                        return "%s: the shape of %s is not a list of sizes: %r" % (f.name, name, shape)
                    if not isinstance(off, list) or len(off) != 2 or not all(V._int_value(x) for x in off):
                        return "%s: the data_offsets of %s are not two integers: %r" % (f.name, name, off)
                    V.check_tensor(name, str(e.get("dtype")), shape, off[1] - off[0])
                    seen.add(name)
        missing = [n for n in V.VISION_TENSORS if n not in seen]
        if missing:
            return "%d image-tower tensors are missing, first: %s" % (len(missing), missing[0])
    except (OSError, ValueError) as ex:
        return str(ex)
    return ""


def _inkling2_vision(args, pack, eng):
    from .inkling2 import VISION_OFF
    mode = getattr(args, "ink2_vision_mode", "auto")
    args.ink2_vision_problem = VISION_OFF        # why images are refused (serve's message), until the encoder is ready
    if mode == "off":
        return None
    if not pack.has_vision:
        problem = "config.json of this folder has no vision_config"
    elif not eng.supports_ink2_vision:
        problem = "this engine library has no image encoder (yskn_ink2_encode_rgb)"
    else:
        problem = _ink2_tower_problem(pack)
    if problem:
        if mode == "on" or getattr(args, "image", None):
            raise YasakaniError("image input cannot be on: %s" % problem)
        _say("note: image input is off: %s" % problem)
        args.ink2_vision_problem = problem
        return None
    from .vision import Ink2NativeVision, error_text
    cap, req = getattr(args, "ink2_vision_limits", (None, None))
    allow_local = getattr(args, "vision_allow_local_files", None) or False
    if getattr(args, "image", None):
        allow_local = True
    try:
        vision = Ink2NativeVision(
            eng,
            cache=getattr(args, "vision_cache", None),
            allow_local_files=allow_local,
            max_image_tokens=cap if cap is not None else 1024,
            max_request_image_tokens=req,
        )
        vision.check()
    except (ValueError, OSError, RuntimeError, ImportError) as ex:
        raise YasakaniError("image input: %s" % error_text(ex)) from ex
    args.ink2_vision_problem = ""
    return vision


def _open_stack(args, *, warm: bool = True, parallel: int = 1, allow_suppress: bool = True, allow_yarn2: bool = True):
    """Model folder -> (pack, engine, formatter, runner).  The tokenizer is loaded first so a broken folder fails before the long load.
    ``parallel`` N >= 2 (serve --parallel N): the context is chosen for N requests at once (``gpu.plan_parallel``); afterwards
    ``args.parallel_planned`` is the N the engine was opened for (1 when the engine library has no multi-stream entries or the free GPU
    memory is not known) and ``args.context_plan`` the plan."""
    from .chat import ChatRunner
    from .engine import Engine
    from .textio import ChatFormatter
    prefill = gpus.prefill_mode_of(getattr(args, "prefill", None))       # a wrong YASAKANI_PREFILL or YASAKANI_EDIT_COPY fails first
    edit_copy = gpus.edit_copy_of(getattr(args, "edit_copy", None))
    cmd = getattr(args, "cmd", None)
    use_suppress = allow_suppress and cmd not in ("selfcheck", "bench")
    if not use_suppress:
        if getattr(args, "suppress_tokens", None):
            raise YasakaniError("%s does not support --suppress-tokens" % (cmd or "this command"))
        if (os.environ.get("YASAKANI_SUPPRESS_TOKENS") or "").strip():
            _say("note: ignoring YASAKANI_SUPPRESS_TOKENS for %s (unmasked output is required)" % (cmd or "this command"))
        suppress_paths: List[Path] = []
    else:
        suppress_paths = _suppress_paths(args)
    has_cli_steer = bool(getattr(args, "steer", None))
    has_env_steer = bool((os.environ.get("YASAKANI_STEER") or "").strip())
    if cmd == "selfcheck":
        if has_cli_steer:
            raise YasakaniError("selfcheck does not support --steer: the reference files were made without steering")
        if has_env_steer and not getattr(args, "steer_env_noted", False):
            args.steer_env_noted = True
            _say("note: ignoring YASAKANI_STEER for selfcheck (unsteered output is required)")
    yarn2 = bool(getattr(args, "yarn2", False))
    if yarn2 and (not allow_yarn2 or cmd == "selfcheck"):
        raise YasakaniError("selfcheck does not support --yarn2: the reference files were made with the native rotary table")
    if yarn2 and args.max_ctx is not None and args.max_ctx > gpus.YARN2_MAX_CTX:
        raise YasakaniError("--yarn2 supports at most %d context tokens (got %d)" % (gpus.YARN2_MAX_CTX, args.max_ctx))
    loop_passes = loop_adapter.parse_loop_passes(getattr(args, "loop", None), env=True)
    loop_omega = loop_adapter.parse_loop_omega(getattr(args, "loop_omega", None), loop_passes, env=True)
    loop_think_only = not bool(getattr(args, "loop_all_tokens", False))
    if loop_passes <= 1 and getattr(args, "loop_adapter", None) is not None:
        raise YasakaniError("--loop-adapter requires --loop T (e.g. --loop 3)")
    if loop_passes > 1 and cmd == "selfcheck":
        raise YasakaniError("selfcheck does not support --loop: the reference files were made with T=1")
    pack = ModelPack.load(_model_dir(args), hf_inkling2=True)    # a folder of the #28 engine: the library is checked below
    if getattr(args, "vision", None) and not pack.is_hf_inkling2:
        raise YasakaniError("--vision is for Inkling-2 Mini model folders; Qwen3.8 image input uses --mmproj, --llama-dir and "
                            "--vision-model")
    if pack.is_hf_inkling2:                      # Qwen3.8 options this engine does not have: refused, not silently ignored
        if yarn2:
            raise YasakaniError("--yarn2 is for Qwen3.8 model folders only (not for Inkling-2)")
        if loop_passes > 1:
            raise YasakaniError("--loop is for Qwen3.8-27B and Qwen4-35B-A3B model folders only (not for Inkling-2)")
    if getattr(pack, "is_gemma4", False):
        if yarn2:
            raise YasakaniError("--yarn2 is for Qwen3.8 model folders only (not for Gemma 4)")
        if loop_passes > 1:
            raise YasakaniError("--loop is for Qwen3.8-27B and Qwen4-35B-A3B model folders only (not for Gemma 4)")
        if any(getattr(args, k, None) for k in ("mmproj", "llama_dir", "vision_model", "vision_threads", "vision_cache")):
            raise YasakaniError("Qwen3.8 vision options (--mmproj, --llama-dir, --vision-model, --vision-threads, --vision-cache) "
                                "are not supported for Gemma 4")
    if cmd != "selfcheck":
        if has_cli_steer:
            arch = "Inkling-2" if pack.is_hf_inkling2 else ("Gemma 4" if getattr(pack, "is_gemma4", False) else "Qwen3.8")
            raise YasakaniError("--steer is for Qwen4-35B-A3B model folders only (not for %s)" % arch)
        if has_env_steer and not getattr(args, "steer_env_noted", False):
            args.steer_env_noted = True
            _say("note: ignoring YASAKANI_STEER (directional steering is for Qwen4-35B-A3B model folders only)")
    fmt = ChatFormatter(pack.root)
    if pack.is_hf_inkling2:
        _validate_ink2_vision_args(args)
        vision = None
    else:
        vision = _vision(args)                   # wrong image input options fail here, before the long load
    suppress_ids = pack.load_suppress_tokens(
        suppress_paths,
        allow_special=bool(getattr(args, "allow_suppress_special", False)),
    ) if suppress_paths else ()
    args.suppress_hash = suppress_fingerprint(suppress_ids)
    tp_pair = gpus.tp_multi_gpu()
    det_device = tp_pair[0] if (tp_pair is not None and args.device == 0) else args.device
    det = gpus.detect(det_device)                # nvidia-smi only; CUDA is not started here
    args.gpu_detected = det
    note = gpus.untested_note(det)
    if note:
        _say(note)
    # several GPUs: the engine sees only the chosen one, as its device 0.  Before any engine library is loaded (--parallel /
    # --suppress-tokens load it below to check optional entries): CUDA reads CUDA_VISIBLE_DEVICES only once.
    device = _visible_gpu(det, args.device)
    n, lib, plan = int(parallel or 1), None, None
    if pack.is_hf_inkling2:                      # only a library built with YSKN_WITH_INK2 has the engine of #28
        lib = NativeLib(args.dll)
        if not lib_has_hf_inkling2(lib):
            raise hf_inkling2_error(pack.root)
        _say("note: Inkling-2 folder without yasakani.json: the engine contributed in #28 (built with YSKN_WITH_INK2) runs it")
    reserve = gpus.prefill_reserve_mib(prefill, det)     # --prefill new on a card under 30,000 MiB: room for its extra memory
    if (pack.is_hf_inkling2 or getattr(pack, "is_gemma4", False)) and n >= 2:
        _say("note: --parallel %d is not supported for %s yet: serving one request at a time"
             % (n, "Gemma 4" if getattr(pack, "is_gemma4", False) else "Inkling-2"))
        n = 1
    if loop_passes > 1 and n >= 2:
        _say("note: --parallel %d is not supported with --loop %d: serving one request at a time" % (n, loop_passes))
        n = 1
    if loop_passes > 1:
        if lib is None:
            lib = NativeLib(args.dll)
        if not lib_has_loop(lib):
            raise YasakaniError("this engine library does not support --loop (update yskn.dll / libyskn.so)")
    loop_adapter_path = None
    if loop_passes > 1:
        loop_adapter_path = loop_adapter.resolve_loop_adapter(
            getattr(args, "loop_adapter", None), pack.root
        )
    if n >= 2:                                   # several requests at once, if the engine library has the entries
        lib = NativeLib(args.dll)
        if not lib.supports_parallel:
            _say("note: this engine library has no multi-stream entries (yskn_ms_*), so --parallel %d is off: serving one request at "
                 "a time" % n)
            n = 1
    if suppress_ids:                             # fail on an older engine library before the long model load
        if lib is None:
            lib = NativeLib(args.dll)
        if not lib.supports_suppress:
            raise YasakaniError("this engine library does not support output token suppression (yskn_set_suppress)")
    ctx_limit = gpus.YARN2_MAX_CTX if yarn2 else None
    if n >= 2:
        plan = (gpus.plan_parallel(pack, det, n, reserve, max_ctx_limit=ctx_limit) if args.max_ctx is None
                else gpus.plan_given_parallel(pack, det, args.max_ctx, n, reserve))
        if plan.parallel < 2:                    # the free memory is not known
            for line in plan.notes:
                _say(line)
            n, plan = 1, None
    if plan is None and args.max_ctx is None:    # 0.1.3: a context that fits the free GPU memory (unchanged on the RTX 5090)
        plan = (gpus.plan_context(pack, det, reserve, max_ctx_limit=ctx_limit, loop_passes=loop_passes)
                if loop_passes > 1 else gpus.plan_context(pack, det, reserve, max_ctx_limit=ctx_limit))
    elif plan is None:                           # a given context is used as it is; the draft model's output head only where it fits
        plan = (gpus.plan_given_context(pack, det, args.max_ctx, reserve, loop_passes=loop_passes)
                if loop_passes > 1 else gpus.plan_given_context(pack, det, args.max_ctx, reserve))
    gpus.use_prefill(plan, prefill, det)
    gpus.use_edit_copy(plan, edit_copy)
    args.parallel_planned, args.context_plan = n, plan
    for line in plan.notes:
        _say(line)
    if yarn2:
        _say("note: --yarn2 (experimental): 2x YaRN rotary scaling is on; outputs differ from the native rotary table at every length, "
             "and quality beyond %d tokens has not been measured" % pack.max_ctx)
        if args.max_ctx is not None and args.max_ctx <= pack.max_ctx:
            _say("note: --yarn2 with --max-ctx %d does not exceed the model's native %d-token context (outputs still differ from the "
                 "native rotary table)" % (args.max_ctx, pack.max_ctx))
    _say(plan.prefill_line)
    if plan.edit_copy == "on":
        _say("edit copy: on")
    max_ctx = plan.max_ctx
    extra_env = dict(plan.env) if plan.env else {}
    dflash_arg = getattr(args, "dflash_dir", None)
    dflash_env = (os.environ.get("YASAKANI_DFLASH_DIR") or os.environ.get("YSKN_INK2_DFLASH_DIR") or "").strip()
    dflash_dir = dflash_arg if dflash_arg is not None else (dflash_env or None)
    cli_draft = _draft_mode_of(args)
    if cli_draft == "off" and dflash_arg is not None:
        raise YasakaniError("cannot combine --draft off / --no-draft with --dflash-dir")
    draft_arg = cli_draft or ((os.environ.get("YASAKANI_DRAFT") or "").strip().lower() or None)
    if dflash_arg is not None and not pack.is_hf_inkling2:
        raise YasakaniError("--dflash-dir is for HF Inkling-2 Mini model folders only")
    if pack.is_hf_inkling2:
        if draft_arg == "off":
            extra_env["YSKN_INK2_MTP"] = "0"
            extra_env["YSKN_INK2_DFLASH"] = "0"
        elif dflash_dir:
            dp = Path(dflash_dir).expanduser().resolve()
            if not dp.is_dir() or not (dp / "config.json").is_file() or not (dp / "model.safetensors").is_file():
                raise YasakaniError("--dflash-dir must be a folder containing config.json and model.safetensors: %s" % dflash_dir)
            extra_env["YSKN_INK2_DFLASH_DIR"] = str(dp)
            extra_env["YSKN_INK2_DFLASH"] = "1"
            from .inkling2 import draft_depth_of
            depth = draft_depth_of(getattr(args, "draft_depth", None))
            if depth is not None:
                extra_env["YSKN_INK2_DFLASH_K"] = str(depth)
    if yarn2:
        if max_ctx is not None and max_ctx > gpus.YARN2_MAX_CTX:
            raise YasakaniError("--yarn2 supports at most %d context tokens (got %d)" % (gpus.YARN2_MAX_CTX, max_ctx))
        extra_env["YSKN_Q35_YARN2"] = "1"
    args.loop_info = dict(passes=loop_passes, omega=loop_omega, think_only=loop_think_only,
                          adapter=str(loop_adapter_path) if loop_adapter_path else "")
    if loop_passes > 1:
        extra_env.update(loop_adapter.loop_env_overrides(
            loop_passes, loop_omega, loop_adapter_path, think_only=loop_think_only
        ))
        _say("LOOPthinking mode: T=%d, omega=%.2f (%s), adapter %s"
             % (loop_passes, loop_omega, "<think> only" if loop_think_only else "all tokens", loop_adapter_path.name))
    profile = RuntimeProfile.default(pack, extra_env) if (extra_env or pack.is_hf_inkling2) else None
    replaced = [k for k in extra_env if k in os.environ]     # set in the shell, but the plan's value is used: named with the removed ones
    wide = "off" if pack.is_hf_inkling2 else widecheck.mode_of(getattr(args, "wide", None))         # 0.1.7: a wrong YASAKANI_WIDE fails here, before the long load
    _say("loading the model (%s of weights) ..." % _human(pack.weights.stat().st_size))
    t0 = time.time()
    eng = Engine(pack, max_ctx=max_ctx, device=device, dll=args.dll, profile=profile, wide=wide, **({"lib": lib} if lib is not None else {}))
    try:
        if suppress_ids:
            eng.set_suppress(suppress_ids)
            _say("suppressing %d output token(s) for this process from %s" % (len(suppress_ids), ", ".join(p.name for p in suppress_paths)))
        ignored = sorted(set(eng.removed_env) | set(replaced))
        if ignored:
            _say("note: ignored %d YSKN_* setting(s) from the environment: %s" % (len(ignored), ", ".join(ignored)))
        kept = sorted(k for k in os.environ if k.startswith("YSKN_TEST_"))
        if kept:
            _say("note: kept %s from the environment (read only by an engine library built with the test exports)" % ", ".join(kept))
        eng.wide_recheck = bool(getattr(args, "wide_recheck", False))
        if pack.is_hf_inkling2 and vision is None:
            vision = _inkling2_vision(args, pack, eng)
        runner = ChatRunner(eng, fmt, seed0=args.seed0, vision=vision)
        if warm:
            runner.warmup(say=_say)
        elif not pack.is_hf_inkling2:                              # --no-warmup: a kept result of the wide check, nothing measured
            res = widecheck.setup(eng, None, check=False)
            eng.wide_result = res
            if res is not None and res.line:
                _say(res.line)
    except BaseException:
        eng.close()
        raise
    _say("model ready in %.0f s (context %d tokens)" % (time.time() - t0, eng.max_ctx))
    note = _gpu_memory_warning(det.gpu.index if det.gpu else (0 if len(det.gpus) < 2 else None))    # nvidia-smi's row, when it is known
    if note:
        _say(note)
    return pack, eng, fmt, runner


# ---- several requests at once (serve --parallel N; experimental) ------------------------------------------------------------------
def _parallel_count(value, env: bool = False) -> int:
    """--parallel N (serve: else $YASAKANI_PARALLEL), else 1."""
    if value is None and env:
        v = (os.environ.get("YASAKANI_PARALLEL") or "").strip()
        if v:
            try:
                value = int(v)
            except ValueError:
                raise YasakaniError("YASAKANI_PARALLEL must be a whole number, not %r" % v)
    n = 1 if value is None else int(value)
    if not 1 <= n <= gpus.PARALLEL_MAX:
        raise YasakaniError("--parallel must be between 1 and %d" % gpus.PARALLEL_MAX)
    return n


def _seconds_option(value, env: str, option: str, *, off: bool = False) -> Optional[float]:
    """An option given as "auto" (None), "off" (0; only where ``off``) or seconds; when it is not given, the environment variable
    ``env``; else "auto"."""
    from .sched import KEEP_TURN_LIMIT_S
    raw = value if value is not None else ((os.environ.get(env) or "").strip() or "auto")
    v = str(raw).strip().lower()
    if v == "auto":
        return None
    if off and v == "off":
        return 0.0
    try:
        x = float(v)
    except ValueError:
        x = float("nan")
    if not 0.0 <= x <= KEEP_TURN_LIMIT_S:                     # also NaN
        raise YasakaniError("%s (or %s) must be auto%s or seconds from 0 to %g, not %r"
                            % (option, env, ", off" if off else "", KEEP_TURN_LIMIT_S, raw))
    return x


def _serve_default_seed(args) -> Optional[int]:
    """Fixed default seed for ``serve`` (--seed or $YASAKANI_SEED), else None (--seed0 auto-increment)."""
    raw = getattr(args, "seed", None)
    if raw is not None:
        return int(raw)
    env_val = (os.environ.get("YASAKANI_SEED") or "").strip()
    if not env_val:
        return None
    try:
        return int(env_val)
    except ValueError as ex:
        raise YasakaniError("YASAKANI_SEED must be an integer, not %r" % env_val) from ex


def _turn_settings(args) -> dict:
    """--keep-turn and --max-wait (or $YASAKANI_KEEP_TURN, $YASAKANI_MAX_WAIT): the arguments of the scheduler for the next turn after
    tool calls."""
    return dict(keep_turn=_seconds_option(getattr(args, "keep_turn", None), "YASAKANI_KEEP_TURN", "--keep-turn", off=True),
                max_wait=_seconds_option(getattr(args, "max_wait", None), "YASAKANI_MAX_WAIT", "--max-wait"))


def _conv_cache_mib(args) -> int:
    """--conv-cache-mib (or $YASAKANI_CONV_CACHE_MIB): the pinned host memory of the conversation cache of the scheduler (0: off)."""
    raw = getattr(args, "conv_cache_mib", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_CONV_CACHE_MIB") or "").strip() or "0"
    try:
        mib = int(raw)
    except (TypeError, ValueError):
        mib = -1
    if mib < 0:
        raise YasakaniError("--conv-cache-mib (or YASAKANI_CONV_CACHE_MIB) must be 0 (off) or MiB of host memory, not %r" % raw)
    return mib


def _turn_line(sched) -> str:
    """What the server says at start about the stream kept for the next turn after tool calls."""
    from .sched import KEEP_TURN_MAX_S, KEEP_TURN_MIN_S, WAIT_FLOOR_S
    if sched.keep_turn == 0.0:
        return "after tool calls nothing is kept for the next turn"
    if sched.keep_turn is None:
        keep = "about as long as reading the conversation again takes (%g to %g s)" % (KEEP_TURN_MIN_S, KEEP_TURN_MAX_S)
    else:
        keep = "%g s" % sched.keep_turn
    if sched.max_wait is None:
        wait = "as long as reading that conversation again takes, and %g s" % WAIT_FLOOR_S
    else:
        wait = "%g s" % sched.max_wait
    return ("after tool calls a request's place is kept for its next turn %s; a new request waits for next turns at most %s"
            % (keep, wait)) + (_cache_line(sched) if getattr(sched, "save_bytes", 0) else "")


def _cache_line(sched) -> str:
    return ("; up to %d MiB of host memory keep the conversations that lose their place (%d tokens or more), for their next turns"
            % (sched.save_bytes >> 20, sched.save_min_tokens))


def _cache_dir() -> Path:
    """Where the package keeps results between runs: $YASAKANI_CACHE_DIR, else the user's cache folder."""
    d = os.environ.get("YASAKANI_CACHE_DIR")
    if d:
        return Path(d)
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "yasakani"
    return Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "yasakani"


def _check_key(args, pack, eng, sched) -> Optional[str]:
    """What the start-up check of --parallel depends on: the engine library (its SHA-256), the GPU and its driver, the model, the
    package and the slots.  None when the GPU is not known (the check then runs at every start)."""
    det = getattr(args, "gpu_detected", None)
    g = det.gpu if det is not None else None
    if g is None:
        return None
    try:
        lib = hashlib.sha256(Path(eng.lib.path).read_bytes()).hexdigest()
    except (OSError, AttributeError):
        return None
    parts: dict[str, object] = dict(library=lib, gpu=g.name, uuid=g.uuid, compute_capability=g.cc_text, driver=g.driver, model=pack.model_id,
                 weights=pack.weights.stat().st_size, version=__version__, slots=sched.n_slots, rows=sched.rows, drafter=sched.drafter)
    if getattr(args, "suppress_hash", None):
        parts["suppress"] = args.suppress_hash
    if getattr(args, "yarn2", False):
        parts["yarn2"] = True
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def _check_cache(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _check_remember(path: Path, key: str, record: dict) -> None:
    """Keep one result in the cache file (a file that cannot be written only costs the check at the next start)."""
    try:
        d = _check_cache(path)
        d[key] = record
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(path))
    except OSError:
        pass


def _parallel_check(args, pack, eng, fmt, sched, *, use_cache: bool = True) -> Optional[bool]:
    """The start-up check of --parallel: N short requests at once in the stream slots must give the ids each gives alone (the
    single path).  The result is kept per engine library, GPU and driver.  True passed, False differs, None could not be run."""
    from . import sched as S
    path = _cache_dir() / CHECK_FILE
    key = _check_key(args, pack, eng, sched)
    if use_cache and key is not None:
        rec = _check_cache(path).get(key)
        if isinstance(rec, dict) and "ok" in rec:
            if rec["ok"]:
                _say("parallel check: passed before with this engine library, GPU and driver")
                return True
            _say("parallel check: failed before with this engine library, GPU and driver (%s).  Delete %s to check again."
                 % (rec.get("detail"), path))
            return False
    _say("checking that %d requests at once give the same output as one at a time (once per engine library, GPU and driver) ..."
         % sched.n_slots)
    try:
        res = S.consistency_check(sched, S.check_prompts(fmt, sched.n_slots))
    except YasakaniError as ex:
        _say("parallel check could not run: %s" % ex)
        return None
    if res.compared == 0:
        _say("parallel check could not compare: %s" % res.line())
        return None
    if key is not None:
        _check_remember(path, key, dict(ok=res.ok, detail=res.line(), version=__version__,
                                        checked=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())))
    _say("parallel check %s: %s" % ("passed" if res.ok else "FAILED", res.line()))
    return res.ok


def _start_parallel(args, pack, eng, fmt, *, check: bool = True):
    """After the model is open (and warmed up): the scheduler for ``args.parallel_planned`` requests at once, or None (one request
    at a time; the reason is printed).  ``check`` (--parallel-check): "auto" the start-up check once per engine library, GPU and
    driver, "always" at every start, "off" none; True is "auto", False none."""
    from .sched import Scheduler
    n = int(getattr(args, "parallel_planned", 1) or 1)
    if n < 2:
        return None
    try:
        info = eng.ms_info()
    except YasakaniError as ex:
        _say("note: --parallel %d is off (%s); serving one request at a time" % (n, ex))
        return None
    m, note = gpus.check_parallel(pack, getattr(args, "context_plan", None), info, n)
    if note:
        _say(note)
    if m < 2:
        args.parallel_planned = 1
        return None
    turn = _turn_settings(args)
    turn["save_mib"] = _conv_cache_mib(args)
    try:
        sched = Scheduler(eng, m, rows=getattr(args, "parallel_rows", 16), max_queue=getattr(args, "max_queue", DEFAULT_MAX_QUEUE),
                          reuse=not getattr(args, "no_slot_reuse", False), **turn)
    except (YasakaniError, ValueError) as ex:
        _say("note: --parallel %d is off: the stream slots could not be made (%s); serving one request at a time" % (m, ex))
        args.parallel_planned = 1
        return None
    args.parallel_planned = m
    mode = getattr(args, "parallel_check", "auto") if check is True else ("off" if check is False else check)
    if mode != "off":
        ok = _parallel_check(args, pack, eng, fmt, sched, use_cache=mode != "always")
        if not ok:
            why = ("%d requests at once gave other output than one at a time on this GPU (please report it on GitHub Issues with the "
                   "output of yasakani info)" % m) if ok is False else "the start-up check did not run"
            _say("note: --parallel %d is off: %s; serving one request at a time" % (m, why))
            sched.close()
            eng.reset()                          # nothing of the check stays on the engine
            args.parallel_planned = 1
            return None
    return sched


# ---- info -------------------------------------------------------------------------------------------------------------------------
def cmd_info(args) -> int:
    ok = True
    print("yasakani", __version__, "(%s)" % BUILD_NOTE if BUILD_NOTE else "")
    print("python  ", platform.python_version(), platform.system(), platform.machine())
    for mod in ("numpy", "tokenizers", "jinja2"):
        try:
            m = importlib.import_module(mod)
            print("%-8s %s" % (mod, getattr(m, "__version__", "?")))
        except ImportError:
            print("%-8s MISSING  (pip install %s)" % (mod, mod))
            ok = False
    try:
        dll = find_library(args.dll)
        h = hashlib.sha256(dll.read_bytes()).hexdigest()
        print("engine   %s  %s  sha256 %s" % (dll.name, _human(dll.stat().st_size), h[:16]))
    except YasakaniError as ex:
        print("engine   NOT FOUND:", ex)
        ok = False
    for ln in _gpu_lines():
        print("gpu      " + ln)
    found = gpus.query() or []
    for g in found:
        print("         GPU %d: %s - %s" % (g.index, g.arch_label, gpus.describe(g)))
    if len(found) > 1:
        print("         " + gpus.numbering(gpus=found))
    for line in _wide_info_lines(found):
        print(line)
    for line in _prefill_info_lines(found):
        print(line)
    d = _effective_model_dir(args)
    if d:
        try:
            pack = ModelPack.load(d, hf_inkling2=True)
            print("model    %s  (id %s, context up to %d tokens)" % (pack.root.name, pack.model_id, pack.max_ctx))
            for label, p in (("weights", pack.weights), ("draft", pack.draft), ("draft head", pack.draft_head), ("kv profile", pack.kv_profile)):
                if p is not None and p.is_file():
                    print("  %-10s %-26s %s" % (label, p.name, _human(p.stat().st_size)))
            print("  checksums  %s" % ("%d files listed in yasakani.json" % len(pack.sha256) if pack.sha256 else "none listed (yasakani.json missing)"))
            from .textio import ChatFormatter
            ChatFormatter(pack.root)
            print("  tokenizer  ok (chat template found)")
        except (YasakaniError, ImportError, OSError, ValueError) as ex:
            print("model    PROBLEM:", ex)
            ok = False
    else:
        print("model    (give --model-dir to check the model folder)")
    return 0 if ok else 1


def _wide_info_lines(found) -> List[str]:
    """0.1.7: the setting of the wide copy passes and, per GPU, the latest kept result of the check (no paths)."""
    try:
        mode = widecheck.mode_of(None)
    except YasakaniError as ex:
        return ["wide     " + str(ex)]
    out = ["wide     copy passes of up to 64 tokens: setting %s (YASAKANI_WIDE / --wide)" % mode]
    entries = widecheck.Cache().load()
    for g in found:
        if not g.uuid:
            continue
        h = hashlib.sha256(g.uuid.lower().encode()).hexdigest()[:16]
        e = next((e for e in entries if (e.get("fields") or {}).get("uuid_sha") == h), None)
        if e is None:
            continue
        r = e["result"]
        when = time.strftime("%Y-%m-%d", time.localtime(float(e.get("time", 0))))
        out.append("         GPU %d: checked %s (driver %s, package %s): %s%s" % (
            g.index, when, (e.get("fields") or {}).get("driver"), (e.get("fields") or {}).get("package"),
            widecheck.widths_text(int(r.get("mask", 0))), " (%s)" % r.get("status") if r.get("status") != "measured" else ""))
    return out


def _prefill_info_lines(found) -> List[str]:
    """The setting of the prompt reading and, per GPU, what it chooses there (the line printed at start); the setting of the edit copy."""
    try:
        mode = gpus.prefill_mode_of(None)
        out = ["prefill  prompt reading: setting %s (YASAKANI_PREFILL / --prefill)" % mode]
        out += ["         GPU %d: %s" % (g.index, gpus.prefill_choice(mode, g)[2]) for g in found]
    except YasakaniError as ex:
        out = ["prefill  " + str(ex)]
    try:
        out.append("edit     edit copy: setting %s (YASAKANI_EDIT_COPY / --edit-copy)" % gpus.edit_copy_of(None))
    except YasakaniError as ex:
        out.append("edit     " + str(ex))
    return out


# ---- verify -----------------------------------------------------------------------------------------------------------------------
def cmd_verify(args) -> int:
    pack = ModelPack.load(_model_dir(args), hf_inkling2=True)
    if not pack.sha256:
        print("no checksums are listed for this folder (yasakani.json missing or without \"sha256\").")
        return 2
    print("checking %d files (reads about %s, one to two minutes) ..." % (len(pack.sha256), _human(sum((pack.root / n).stat().st_size for n in pack.sha256 if (pack.root / n).is_file()))))

    def _show(n, ok):
        status = "OK" if ok else ("MISSING" if not (pack.root / n).is_file() else "DIFFERENT")
        print("  %-30s %s" % (n, status), flush=True)

    res = pack.verify(progress=_show)
    bad = [n for n, ok in res.items() if not ok]
    print("all files match." if not bad else "%d file(s) differ or missing: %s  (download them again)" % (len(bad), ", ".join(bad)))
    return 0 if not bad else 1


# ---- serve ------------------------------------------------------------------------------------------------------------------------
def _stop_on_signals() -> None:
    """Ctrl+C, Ctrl+Break and a termination request all end the server the same orderly way."""
    def raise_interrupt(signum, frame):
        raise KeyboardInterrupt
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, raise_interrupt)
            except (ValueError, OSError):
                pass


def cmd_serve(args) -> int:
    from .server import ApiState, ServerConfig, bind
    local = args.host in ("127.0.0.1", "localhost", "::1")
    if not local and not args.api_key:
        raise YasakaniError("refusing to listen on %s without --api-key: anyone who can reach this computer could use the GPU" % args.host)
    n = _parallel_count(getattr(args, "parallel", None), env=True)
    if getattr(args, "max_queue", DEFAULT_MAX_QUEUE) < 1:
        raise YasakaniError("--max-queue must be 1 or more")
    prefix_cache_mb = int(getattr(args, "prefix_cache_mb", 512))
    if prefix_cache_mb < 0:
        raise YasakaniError("--prefix-cache-mb must be 0 or more")
    default_seed = _serve_default_seed(args)
    _turn_settings(args)                         # a wrong value stops here, before the model loads
    cfg = ServerConfig(host=args.host, port=args.port, api_key=args.api_key, default_max_tokens=args.default_max_tokens,
                       max_tokens_cap=args.max_tokens_cap, prefix_cache_mb=prefix_cache_mb, default_seed=default_seed)
    state = ApiState(cfg)
    state.version = __version__
    try:
        httpd = bind(state)
    except OSError as ex:
        raise YasakaniError("cannot listen on %s:%d (%s).  Is another server already using this port?  Use --port to pick another."
                            % (args.host, args.port, ex.strerror or type(ex).__name__))
    cfg.port = httpd.server_address[1]
    _stop_on_signals()
    threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.2), name="yasakani-http", daemon=True).start()
    base = "http://%s:%d" % ("[%s]" % args.host if ":" in args.host else args.host, cfg.port)
    _say("listening on %s  (answers /health while the model loads)" % base)
    eng = sched = None
    try:
        if n >= 2:
            pack, eng, fmt, runner = _open_stack(args, warm=not args.no_warmup, parallel=n)
            sched = _start_parallel(args, pack, eng, fmt)
            state.sched = sched
        else:
            pack, eng, fmt, runner = _open_stack(args, warm=not args.no_warmup)
        cfg.model_id = pack.model_id
        li = getattr(args, "loop_info", None) or {}
        cfg.loop_passes = int(li.get("passes", 1))
        cfg.loop_omega = float(li.get("omega", 0.0))
        cfg.loop_think_only = bool(li.get("think_only", True))
        if pack.is_hf_inkling2:                  # as the 0.3.0 Inkling-2 path: the model's sampling, the tool ids its template reads
            cfg.hf_inkling2 = True
            cfg.keep_tool_ids = True
            cfg.sampling_defaults = dict(pack.sampling_defaults)
            cfg.vision_parts = True              # the image parts and messages of a converted folder (image_url, input_image, image)
            cfg.vision_problem = getattr(args, "ink2_vision_problem", "") or ""
        elif getattr(pack, "is_gemma4", False):
            cfg.keep_tool_ids = True             # Gemma 4 chat_template.jinja maps tool responses via tool_call_id -> function name
        state.runner = runner
        _say("ready: OpenAI-compatible API at %s/v1   (model id %r%s%s%s%s)" % (
            base, cfg.model_id,
            ", API key required" if cfg.api_key else "",
            ", fixed seed %d" % cfg.default_seed if cfg.default_seed is not None else "",
            ", image input on" if runner.vision is not None else "",
            ", loop T=%d" % cfg.loop_passes if cfg.loop_passes > 1 else "",
        ))
        if sched is not None:
            _say("serving up to %d requests at once (experimental), each with a context of %d tokens; up to %d more wait"
                 % (sched.n_slots, eng.max_ctx, sched.max_queue))
            _say(_turn_line(sched))
        if runner.vision is not None:
            _say(runner.vision.summary())
        _say("stop with Ctrl+C")
        while True:
            time.sleep(0.5)
            if sched is not None and sched.error is not None:     # every request got its error; the server does not wait on
                time.sleep(1.0)
                _say("error: the engine failed (%s); the server stops" % sched.error)
                return 1
    except KeyboardInterrupt:
        _say("stopping ...")
        return 0
    finally:
        runner_ = state.runner
        state.runner = None
        httpd.shutdown()
        if sched is not None:
            sched.close()
        if eng is not None:
            eng.cancel()
            with state.gen_lock:
                if runner_ is not None:
                    runner_.close()
                eng.close()
        httpd.server_close()


# ---- chat -------------------------------------------------------------------------------------------------------------------------
CHAT_HELP = """commands:  /exit  quit      /reset  forget the conversation      /think on|off  thinking on or off (default on)
           /effort low|medium|xhigh  how long the model thinks      /help  this text      Ctrl+C while it writes: stop the answer"""


def _published_inkling2(args) -> bool:
    """The model folder is a published Inkling-2 Mini folder (the Linux engine), read from its config.json only."""
    from .runtime import is_hf_inkling2_folder
    d = _effective_model_dir(args)
    return bool(d) and is_hf_inkling2_folder(d)


def _refuse_chat_images(args) -> None:
    """chat --image and the image options are for Inkling-2 Mini folders; a Qwen3.8 chat reads text only."""
    given = [o for o, k in (("--image", "image"), ("--vision", "vision"), ("--vision-max-image-tokens", "vision_max_image_tokens"),
                            ("--vision-max-request-image-tokens", "vision_max_request_image_tokens"),
                            ("--vision-cache", "vision_cache"))
             if getattr(args, k, None) is not None]
    if given:
        raise YasakaniError("%s: image input in yasakani chat is for Inkling-2 Mini model folders; for Qwen3.8 use yasakani serve "
                            "with --mmproj, --llama-dir and --vision-model" % ", ".join(given))


def cmd_chat(args) -> int:
    from .chat import ChatParams, RequestError
    if args.ask is not None:
        raise YasakaniError("--ask is available for Inkling-2 model folders only; pipe the question into the chat instead")
    unset = [k for k in ("temperature", "top_p", "top_k") if getattr(args, k, None) is None]
    for k, v in (("temperature", 1.0), ("top_p", 0.95), ("top_k", 20)):     # the defaults of Qwen3.8 (generation_config.json)
        if getattr(args, k, None) is None:
            setattr(args, k, v)
    if not _published_inkling2(args):           # a Qwen3.8 chat reads text only: its image options are refused before the long load
        _refuse_chat_images(args)
        if args.effort and args.effort not in ("low", "medium", "high", "xhigh"):
            raise YasakaniError("--effort for this model must be one of low, medium, high, xhigh (use --no-think to turn thinking off)")
    elif args.effort and args.effort not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        raise YasakaniError("--effort for Inkling-2 must be one of none, minimal, low, medium, high, xhigh, max")
    pack, eng, fmt, runner = _open_stack(args, warm=True)
    if pack.is_hf_inkling2:                      # an Inkling-2 folder of #28: the model's own defaults (top_k off)
        for k in unset:
            setattr(args, k, pack.sampling_defaults.get(k, getattr(args, k)))
    color = _use_color()
    dim = (lambda s: "\x1b[2m%s\x1b[0m" % s) if color else (lambda s: s)
    kw = {}
    if args.no_think:
        kw["enable_thinking"] = False
    if args.effort:
        kw["reasoning_effort"] = ("xhigh" if (not pack.is_hf_inkling2 and args.effort == "high") else args.effort)
    base: List[dict] = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(base)
    pending_images = [str(Path(p).resolve()) for p in (getattr(args, "image", None) or [])]
    if pending_images and runner.vision is None:
        eng.close()
        raise YasakaniError("image input is not enabled for this model")
    print("YASAKANI chat - type /help for commands, /exit to quit.")
    try:
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                print()
                return 0
            except KeyboardInterrupt:
                print()
                return 0
            if not line:
                continue
            if line.startswith("/"):
                cmd, _, rest = line[1:].partition(" ")
                rest = rest.strip().lower()
                if cmd in ("exit", "quit", "q"):
                    return 0
                if cmd == "reset":
                    messages = list(base)
                    print("(conversation cleared)")
                elif cmd == "think" and rest in ("on", "off"):
                    kw["enable_thinking"] = rest == "on"
                    print("(thinking %s)" % rest)
                elif cmd == "effort" and rest in ("low", "medium", "xhigh"):
                    kw["reasoning_effort"] = rest
                    print("(reasoning effort %s)" % rest)
                else:
                    print(CHAT_HELP)
                continue
            if pending_images:
                content = [{"type": "image_url", "image_url": {"url": p}} for p in pending_images] + [{"type": "text", "text": line}]
                pending_images = []
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "user", "content": line})
            params = ChatParams(messages=[dict(m) for m in messages], max_tokens=args.max_tokens, temperature=args.temperature,
                                top_p=args.top_p, top_k=args.top_k, seed=args.seed, loop_guard=not args.no_loop_guard,
                                template_kwargs=dict(kw))
            parts = {"reasoning": [], "content": []}
            last = [None]

            def emit(kind: str, text: str) -> None:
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
                continue
            except RequestError as ex:
                print("cannot do that: %s" % ex)
                messages.pop()
                continue
            except YasakaniError as ex:
                print("\nengine error: %s" % ex)
                messages.pop()
                try:
                    eng.reset()
                except YasakaniError:
                    return 1
                continue
            if parts["reasoning"] and not parts["content"] and u.finish != "stop":
                print(dim("\n(the limit of %d tokens was reached while the model was still thinking, so no answer was written.  "
                          "/effort medium or /effort low shortens the thinking, /think off skips it, --max-tokens raises the limit)"
                          % args.max_tokens))
            tps = (u.completion_tokens / (u.gen_ms / 1000.0)) if u.gen_ms > 0 else 0.0
            extra = ""
            if u.loop_guard:
                extra = ", loop guard cut the thinking"
            print(dim("\n\n[%d tokens, %.0f tokens/s, %s%s]" % (u.completion_tokens, tps, "complete" if u.finish == "stop" else "hit the length limit", extra)))
            msg = {"role": "assistant", "content": "".join(parts["content"]).strip()}
            if parts["reasoning"]:
                msg["reasoning_content"] = "".join(parts["reasoning"]).strip()
            messages.append(msg)
    finally:
        eng.close()


# ---- bench ------------------------------------------------------------------------------------------------------------------------
BUILTIN_PROMPTS = [
    ("explain", "Explain how a hash table works, including collisions and resizing, with a short example."),
    ("code", "Write a Python function that merges overlapping intervals and add a few tests for it."),
    ("story", "Write a short story about a lighthouse keeper who finds a message in a bottle."),
    ("proof", "Prove that the square root of 2 is irrational."),
]


def _load_prompts(path: Optional[str]):
    if not path:
        return list(BUILTIN_PROMPTS)
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [ln for ln in text.splitlines() if ln.strip()]
    out = []
    for i, item in enumerate(data):
        if isinstance(item, str):
            out.append(("test%d" % (i + 1), item))
        elif isinstance(item, dict) and isinstance(item.get("prompt"), str):
            out.append((str(item.get("name") or "test%d" % (i + 1)), item["prompt"]))
        else:
            raise YasakaniError("%s: entry %d is neither a string nor {\"name\":..., \"prompt\":...}" % (path, i + 1))
    if not out:
        raise YasakaniError("%s contains no prompts" % path)
    return out


def _bench_params(args, text):
    from .chat import ChatParams
    kw = {} if args.think else {"enable_thinking": False}
    return ChatParams(messages=[{"role": "user", "content": text}], max_tokens=args.n, temperature=0.0, ignore_eos=True,
                      loop_guard=False, template_kwargs=dict(kw))


def _bench_concurrent(args, n: int) -> int:
    """bench --concurrency N: the prompts x --runs as requests, N at a time on the scheduler of serve --parallel N."""
    from .sched import ScheduledEngine
    prompts = _load_prompts(args.prompts_file)
    pack, eng, fmt, runner = _open_stack(args, warm=True, parallel=n, allow_suppress=False)
    sched = None
    jobs = [(name, text, run) for name, text in prompts for run in range(args.runs)]
    rows: List[Optional[dict]] = [None] * len(jobs)
    errors: List[BaseException] = []
    lock = threading.Lock()
    todo = list(range(len(jobs)))
    try:
        sched = _start_parallel(args, pack, eng, fmt)
        if sched is None:
            raise YasakaniError("--concurrency %d cannot run here (see the note above)" % n)
        _say("GPU: " + "; ".join(_gpu_lines()))

        def worker():
            while True:
                with lock:
                    if not todo or errors:
                        return
                    i = todo.pop(0)
                name, text, run = jobs[i]
                t0 = time.perf_counter()
                try:
                    with ScheduledEngine(sched) as se:
                        u = runner.run(_bench_params(args, text), lambda kind, t: None, eng=se)
                except BaseException as ex:          # noqa: BLE001  (reported on the main thread)
                    with lock:
                        errors.append(ex)
                    return
                sec = time.perf_counter() - t0
                rows[i] = dict(test=name, run=run + 1, prompt_tokens=u.prompt_tokens, tokens=u.completion_tokens, seconds=round(sec, 3),
                               tokens_per_s=round(u.completion_tokens / sec, 1) if sec > 0 else 0.0,
                               waited_s=round((u.queue_ms or 0.0) / 1000.0, 3), streams_per_pass=round(u.parallel_avg or 1.0, 2))
                if not args.json:
                    r = rows[i]
                    print("%-12s run %d  prompt %5d  generated %5d  %7.1f tokens/s  (%.1f s, waited %.1f s, %.1f streams per pass)" %
                          (name, r["run"], r["prompt_tokens"], r["tokens"], r["tokens_per_s"], r["seconds"], r["waited_s"],
                           r["streams_per_pass"]), flush=True)
        t0 = time.perf_counter()
        threads = [threading.Thread(target=worker, name="yasakani-bench-%d" % k, daemon=True) for k in range(min(n, len(jobs)))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - t0
        if errors:
            raise errors[0]
    finally:
        if sched is not None:
            sched.close()
        eng.close()
    total = sum(r["tokens"] for r in rows)
    each = sum(r["tokens_per_s"] for r in rows) / len(rows)
    if args.json:
        print(json.dumps(dict(version=__version__, model=pack.model_id, gpu=_gpu_lines(), concurrency=sched.n_slots, tokens_per_test=args.n,
                              runs=rows, seconds=round(wall, 3), total_tokens=total, total_tokens_per_s=round(total / wall, 1),
                              mean_tokens_per_s=round(each, 1)), indent=1))
    else:
        print("%d requests, %d at a time: %d tokens in %.1f s = %.1f tokens/s in total, %.1f tokens/s per request on average   "
              "(greedy, thinking %s, %d tokens each; the times are measured here, from sending a request to its last token)"
              % (len(rows), sched.n_slots, total, wall, total / wall, each, "on" if args.think else "off", args.n))
    return 0


def _validate_bench_args(args) -> None:
    runs = getattr(args, "runs", 1)
    if runs is None or runs < 1:
        raise YasakaniError("--runs must be 1 or more (got %r)" % (runs,))
    if not getattr(args, "edit", False):
        n = getattr(args, "n", None)
        if n is not None and n < 1:
            raise YasakaniError("--n must be 1 or more (got %r)" % (n,))


def cmd_bench(args) -> int:
    from .chat import ChatParams
    _validate_bench_args(args)
    if getattr(args, "edit", False):
        if _parallel_count(getattr(args, "concurrency", None)) >= 2:
            raise YasakaniError("--edit runs one request at a time; leave out --concurrency")
        return _bench_edit(args)
    n_tokens = 512 if args.n is None else args.n
    n = _parallel_count(getattr(args, "concurrency", None))
    if n >= 2:
        args.n = n_tokens
        return _bench_concurrent(args, n)
    prompts = _load_prompts(args.prompts_file)
    pack, eng, fmt, runner = _open_stack(args, warm=True, allow_suppress=False)
    rows = []
    try:
        _say("GPU: " + "; ".join(_gpu_lines()))
        kw = {} if args.think else {"enable_thinking": False}
        for name, text in prompts:
            for run in range(args.runs):
                eng.reset()
                p = ChatParams(messages=[{"role": "user", "content": text}], max_tokens=n_tokens, temperature=0.0, ignore_eos=True,
                               loop_guard=False, template_kwargs=dict(kw))
                u = runner.run(p, lambda kind, t: None)
                tps = u.completion_tokens / (u.gen_ms / 1000.0) if u.gen_ms > 0 else 0.0
                rows.append(dict(test=name, run=run + 1, prompt_tokens=u.prompt_tokens, tokens=u.completion_tokens, seconds=round(u.gen_ms / 1000.0, 3),
                                 tokens_per_s=round(tps, 1), tokens_per_pass=round(u.completion_tokens / max(1, u.passes), 2)))
                if not args.json:
                    r = rows[-1]
                    print("%-12s run %d  prompt %5d  generated %5d  %7.1f tokens/s  %.2f tokens/pass" %
                          (name, r["run"], r["prompt_tokens"], r["tokens"], r["tokens_per_s"], r["tokens_per_pass"]), flush=True)
    finally:
        eng.close()
    mean = sum(r["tokens_per_s"] for r in rows) / len(rows)
    if args.json:
        print(json.dumps(dict(version=__version__, model=pack.model_id, gpu=_gpu_lines(), tokens_per_test=n_tokens, runs=rows,
                              mean_tokens_per_s=round(mean, 1)), indent=1))
    else:
        print("mean over %d run(s): %.1f tokens/s   (greedy, thinking %s, %d tokens each)" % (len(rows), mean, "on" if args.think else "off", n_tokens))
    return 0


def _bench_edit(args) -> int:
    """0.1.6: ``bench --edit`` runs the three edit tasks of the speed tables (yasakani/editbench.py).  Exit code 1 when a task did not
    fit the context and was skipped."""
    from . import editbench
    if args.prompts_file or args.n is not None:
        raise YasakaniError("--prompts-file and --n do not apply to --edit: each edit task has its own prompt and output limit")
    tasks = editbench.load_tasks()                     # before the long load
    pack, eng, fmt, runner = _open_stack(args, warm=True, allow_suppress=False)
    try:
        det = getattr(args, "gpu_detected", None)
        head = editbench.header(__version__, pack, eng, det.gpu if det is not None else None, _gpu_lines(), args.think, args.runs,
                                seed0=args.seed0)
        if not args.json:
            for line in editbench.header_lines(head):
                print(line, flush=True)

        def skip(task, need):
            if not args.json:
                print("%-17s skipped: needs a context of %d tokens, the engine has %d (--max-ctx)" % (task.title, need, eng.max_ctx), flush=True)

        rows, skipped = editbench.run(runner, tasks, think=args.think, runs=args.runs, on_skip=skip,
                                      on_row=None if args.json else (lambda r: print(editbench.row_line(r), flush=True)))
    finally:
        eng.close()
    mean = editbench.means(rows)
    if args.json:
        print(json.dumps(dict(head, runs=rows, skipped=skipped, mean_tokens_per_s=mean), indent=1))
    else:
        if args.runs > 1 and rows:
            print("mean tok/s: " + ", ".join("%s %.1f" % (t.title, mean[t.name]) for t in tasks if t.name in mean))
        print(editbench.footer(args.think))
    return 1 if skipped else 0


# ---- selfcheck --------------------------------------------------------------------------------------------------------------------
SELFCHECK_OTHER_GPU = ("the output differs from the reference for %d case(s).  The reference was made on an RTX 5090, and this GPU is not one: "
                       "on other GPUs tiny differences in the computation can make the output take another word part-way through.  So this "
                       "GPU now reads the reference output (nothing is generated), and its predictions are compared with the RTX 5090's at "
                       "the same positions:")
SELFCHECK_OTHER_SAME = ("this GPU is not an RTX 5090, on which the reference was made.  So its predictions are also compared with the RTX "
                        "5090's: it reads the reference output (nothing is generated) and they are compared at the same positions:")
SELFCHECK_PASSED = "self-check passed: this installation reproduces the reference output."
SELFCHECK_CLOSE_PASS = ("self-check passed within the tolerances: this GPU makes the same predictions as the RTX 5090, up to small "
                        "differences in the computation.  Exit code 3: only the generated output differs.")
SELFCHECK_CLOSE_FAIL = ("This is more than small differences in the computation explain.  Check the model files with yasakani verify.  When "
                        "they are fine, the engine probably does not compute correctly on this GPU: please report it on GitHub Issues with "
                        "the output of yasakani info and of this self-check.")
SELFCHECK_CONSISTENCY = ("self-consistency (every GPU, no reference): the answer of a prompt that copies its input is generated and then read "
                         "again by this GPU; generated and predicted ids must be the same, and passes of 64 positions must give the same "
                         "predictions as passes of 16, bit for bit:")
SELFCHECK_CONSISTENCY_FAIL = ("The engine computes these passes with the same sums in the same order, so they must agree exactly on any card.  "
                              "Check the model files with yasakani verify.  When they are fine, the engine probably does not compute "
                              "correctly on this GPU: please report it on GitHub Issues with the output of yasakani info and of this "
                              "self-check.")
SELFCHECK_WRITE_OTHER = ("note: this GPU is not known to be an RTX 5090.  The file will hold this GPU's output and predictions, and the "
                         "self-check on other GPUs will compare theirs with them as if they were the RTX 5090's.")


def _selfcheck_consistency(eng, fmt, rc: int) -> int:
    """0.1.4: the self-consistency check of every GPU (yasakani/selfcheck.py), after the comparison with the reference passed with
    exit code ``rc`` (0 or 3)."""
    from . import selfcheck as sc
    if not eng.supports_forced:
        print("note: the engine library cannot read a given text (no yskn_verify_nll export), so the self-consistency check is skipped.")
        return rc
    print(SELFCHECK_CONSISTENCY)
    res = sc.consistency(eng, fmt)
    for line in sc.consistency_lines(res):
        print(line)
    fails = res.failures()
    if fails:
        print("self-check FAILED: %s." % "; ".join(fails))
        print(SELFCHECK_CONSISTENCY_FAIL)
        return 1
    print("self-consistency passed.")
    return rc


SELFCHECK_PARALLEL = ("several requests at once (--parallel %d): short requests in the stream slots must give the ids each gives alone, "
                      "exactly:")


def _selfcheck_parallel(args, pack, eng, fmt, rc: int) -> int:
    """selfcheck --parallel N, after the checks of one request passed with exit code ``rc``: the start-up check of serve --parallel N,
    run now (its result is kept for serve).  Exit code 1 when the output differs, 2 when it cannot run here."""
    print(SELFCHECK_PARALLEL % getattr(args, "parallel", 0))
    sched = _start_parallel(args, pack, eng, fmt, check=False)
    if sched is None:
        print("  NOT RUN: the engine cannot serve several requests at once here (see the note above).")
        return 2
    try:
        ok = _parallel_check(args, pack, eng, fmt, sched, use_cache=False)
    finally:
        sched.close()
    if ok is None:
        print("  NOT RUN: the check could not run (see the note above).")
        return 2
    if not ok:
        print("self-check FAILED: %d requests at once gave other output than one at a time.  Please report it on GitHub Issues with the "
              "output of yasakani info and of this self-check." % sched.n_slots)
        return 1
    print("  PASS  (%d requests at once)" % sched.n_slots)
    return rc


def cmd_selfcheck(args) -> int:
    n = _parallel_count(getattr(args, "parallel", None))
    if n >= 2:
        pack, eng, fmt, runner = _open_stack(args, warm=True, parallel=n, allow_suppress=False, allow_yarn2=False)
    else:
        pack, eng, fmt, runner = _open_stack(args, warm=True, allow_suppress=False, allow_yarn2=False)
    try:
        rc = _selfcheck_one(args, pack, eng, fmt)
        if n >= 2 and not args.write and rc in (0, 3):
            rc = _selfcheck_parallel(args, pack, eng, fmt, rc)
        return rc
    finally:
        eng.close()


def _selfcheck_one(args, pack, eng, fmt) -> int:
    """The checks of one request (as up to 0.1.6)."""
    from . import selfcheck as sc
    got = sc.run(eng, fmt)
    if args.write:
        det = getattr(args, "gpu_detected", None)
        if det is None or not det.tested:
            print(SELFCHECK_WRITE_OTHER)
        rec = sc.reference_record(eng, got, pack.model_id, __version__, gpu=det.gpu.name if det is not None and det.gpu else None)
        Path(args.write).write_text(sc.dumps(rec) + "\n", encoding="utf-8")
        print("wrote %d reference record(s) to %s" % (len(got), args.write))
        return 0
    ref_path = Path(args.reference) if args.reference else pack.root / "selfcheck.json"
    if not ref_path.is_file():
        print("no reference file (%s).  Download selfcheck.json next to the model files, or pass --reference FILE." % ref_path)
        return 2
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    if ref.get("format") != SELFCHECK_FORMAT:
        print("the reference file has an unknown format (%r)" % ref.get("format"))
        return 2
    det = getattr(args, "gpu_detected", None)
    other = det is not None and det.untested           # a GPU that is known and is not the RTX 5090
    ref_nums = re.findall(r"\d+", str(ref.get("yasakani") or ""))
    pre050 = bool(ref_nums) and tuple(int(x) for x in ref_nums[:3]) < (0, 5, 0)
    tol_ok = other or (pre050 and len(sc.full_data(ref)) >= len(got) and eng.supports_forced)
    want = {c["name"]: c for c in ref.get("cases", [])}
    bad = differs = 0
    for g in got:
        w = want.get(g["name"])
        if w is None:
            print("  %-14s not in the reference file" % g["name"])
            bad += 1
        elif w["prompt_sha256"] != g["prompt_sha256"]:
            print("  %-14s FAIL  the prompt ids differ (tokenizer or chat template files are not the reference ones)" % g["name"])
            bad += 1
        elif w["sha256"] != g["sha256"] or w["tokens"] != g["tokens"]:
            n = next((i for i, (a, b) in enumerate(zip(w["head"], g["head"])) if a != b), None)
            print("  %-14s %s  the output differs%s" % (g["name"], "DIFF" if tol_ok else "FAIL",
                                                        "" if n is None else " (first different token: #%d)" % (n + 1)))
            differs += 1
        else:
            print("  %-14s PASS  (%d tokens)" % (g["name"], g["tokens"]))
    if bad or (differs and not tol_ok):
        print("self-check FAILED for %d case(s)." % (bad + differs))
        return 1
    if (not other and not (differs and pre050)) or (not differs and (len(sc.full_data(ref)) < len(got) or not eng.supports_forced)):
        print(SELFCHECK_PASSED)                         # the RTX 5090 (or an unknown GPU): the same output; as before 0.1.4
        return _selfcheck_consistency(eng, fmt, 0)
    # 0.1.4: on a GPU other than the RTX 5090 (or pre-0.5.0 reference under 0.5.0 RotG4 KV) teacher forcing decides
    if other:
        print(SELFCHECK_OTHER_GPU % differs if differs else SELFCHECK_OTHER_SAME)
    else:
        print("note: %d case(s) differed from this pre-0.5.0 reference; checking teacher-forced predictions under the 0.5.0 RotG4 KV cache." % differs)
    res = sc.close_check(eng, got, ref)
    for line in sc.close_lines(res):
        print(line)
    fails = res.failures()
    if not fails:
        print(SELFCHECK_CLOSE_PASS if differs else SELFCHECK_PASSED)
        return _selfcheck_consistency(eng, fmt, 3 if differs else 0)
    print("self-check FAILED: %s." % "; ".join(fails))
    print(SELFCHECK_CLOSE_FAIL)
    return 1


# ---- Qwen4-35B-A3B dispatch -------------------------------------------------------------------------------------------------------
QWEN4_SELFCHECK_FORMAT = "yasakani-qwen4-selfcheck-v1"
QWEN4_SELFCHECK_CASES = (
    ("short-answer", [{"role": "user", "content": "What is 2 + 2? Answer in one short sentence."}], {"enable_thinking": False}, 32),
    ("thinking", [{"role": "user", "content": "Compute 17 * 23 step by step."}], {"reasoning_effort": "low"}, 32),
    ("plain-text", [{"role": "user", "content": "List the first five prime numbers."}], {"enable_thinking": False}, 32),
)
QWEN4_CHAT_HELP = """commands:  /exit  quit      /reset  forget the conversation      /think on|off  thinking on or off (default on)
           /effort off|low|medium|high|xhigh  how long the model thinks      /image PATH  attach an image for the next message
           /help  this text      Ctrl+C while it writes: stop"""


def _qwen4_ple_mode(args) -> str:
    raw = getattr(args, "ple_mode", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_Q4_PLE_MODE") or "").strip() or "auto"
    val = str(raw).strip().lower()
    if val not in ("auto", "fp8_pinned", "q4_pinned", "mmap"):
        raise YasakaniError("--ple-mode (or YASAKANI_Q4_PLE_MODE) must be one of auto, fp8_pinned, q4_pinned, mmap (got %r)" % raw)
    return val


def _qwen4_kv_mode(args) -> str:
    raw = getattr(args, "kv_mode", None)
    if raw is None:
        raw = (os.environ.get("YASAKANI_Q4_KV_MODE") or "").strip() or "rotg4"
    val = str(raw).strip().lower()
    if val not in ("rotg4", "bf16"):
        raise YasakaniError("--kv-mode (or YASAKANI_Q4_KV_MODE) must be one of rotg4, bf16 (got %r)" % raw)
    return val


def _qwen4_folder_meta(root: Path) -> dict:
    mf = root / "yasakani.json"
    if not mf.is_file():
        return {}
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, UnicodeDecodeError, ValueError) as ex:
        raise YasakaniError("cannot read %s: %s" % (mf, ex)) from ex


def _resolve_q4_file(root: Path, raw: object) -> Optional[Path]:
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


def _qwen4_resolve_files(root: Path, meta: dict, args) -> dict:
    from .qwen4_gpu_plan import is_v2_qwen4_weights_name
    from .qwen4_native import (
        QWEN4_CONTAINER_MAGICS,
        is_qwen4_dflash2_file,
        is_qwen4_vision_file,
        read_file_magic,
    )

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
    weights = _resolve_q4_file(root, explicit_weights) if explicit_weights else None
    if weights is None:
        weights = _resolve_q4_file(root, files.get("weights"))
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
            if p.suffix.lower() == ".yq4"
            and all(tok not in p.name.lower() for tok in ("dflash", "draft", "mtp", "vision"))
        ]
        if weight_cands:
            weights = weight_cands[0]
    if len(weight_cands) > 1:
        _say("note: multiple Qwen4 weight files found in %s (%s); using %s "
             "(set \"files\": {\"weights\": \"...\"} in yasakani.json or keep one weight file to choose another)"
             % (root, ", ".join(p.name for p in weight_cands), weights.name))

    ple_by_suffix: dict = {}
    for key, suf in (("ple8", ".ple8"), ("ple4", ".ple4")):
        cand = _resolve_q4_file(root, files.get(key))
        if cand is not None:
            ple_by_suffix[suf] = cand
    cand_ple = _resolve_q4_file(root, files.get("ple"))
    if cand_ple is not None:
        ple_by_suffix.setdefault(cand_ple.suffix.lower() or ".ple8", cand_ple)
    for suf in (".ple8", ".ple4"):
        if suf not in ple_by_suffix:
            found = sorted(root.glob("*" + suf))
            if found:
                ple_by_suffix[suf] = found[0]

    cli_draft = _draft_mode_of(args)
    cli_dflash2 = getattr(args, "dflash2", None)
    if cli_draft == "off" and cli_dflash2:
        raise YasakaniError("cannot combine --draft off / --no-draft with --dflash2")
    draft_path: Optional[Path] = None
    if cli_draft != "off":
        explicit_draft = cli_dflash2 or (os.environ.get("YASAKANI_Q4_DFLASH2") or "").strip() or None
        if explicit_draft:
            draft_path = Path(explicit_draft)
            if not draft_path.is_file():
                raise YasakaniError("DFlash2 drafter file not found: %s" % draft_path)
        else:
            cand_draft = _resolve_q4_file(root, files.get("draft"))
            if cand_draft is not None:
                draft_path = cand_draft
            if draft_path is None:
                for p in containers:
                    if is_qwen4_dflash2_file(p):
                        draft_path = p
                        break
        if cli_draft == "on" and draft_path is None:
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
            cand_vision = _resolve_q4_file(root, files.get("vision"))
            if cand_vision is not None:
                vision_path = cand_vision
            if vision_path is None:
                for p in containers:
                    if is_qwen4_vision_file(p):
                        vision_path = p
                        break

    tok_path = _resolve_q4_file(root, files.get("tokenizer"))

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


def _qwen4_drafter_key(draft_path: Optional[Path]) -> str:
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


def _qwen4_vision_key(vision_path: Optional[Path]) -> str:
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


def _qwen4_loop_options(args, *, allow_env: bool = True):
    """Resolve Qwen4 ``--loop`` / ``--loop-omega`` / ``--loop-adapter`` (default omega = 0.0 for Qwen4)."""
    passes = loop_adapter.parse_loop_passes(getattr(args, "loop", None), env=allow_env)
    omega = loop_adapter.parse_loop_omega(getattr(args, "loop_omega", None), passes, env=allow_env, arch="qwen4")
    think_only = not bool(getattr(args, "loop_all_tokens", False))
    adapter_arg = getattr(args, "loop_adapter", None)
    return passes, omega, think_only, adapter_arg


def _qwen4_plan(info: dict, args, det=None):
    from . import qwen4_gpu_plan as qplan
    ple_mode = _qwen4_ple_mode(args)
    kv_mode = _qwen4_kv_mode(args)
    loop_passes, _, _, _ = _qwen4_loop_options(args, allow_env=(getattr(args, "cmd", None) != "info"))
    if det is None:
        req_dev = getattr(args, "device", 0) or 0
        tp_pair = gpus.tp_multi_gpu()
        det_dev = tp_pair[0] if (tp_pair is not None and req_dev == 0) else req_dev
        det = gpus.detect(det_dev)
    g = det.worst()
    vram_total = g.total_mib if g is not None else None
    vram_free = g.free_mib if g is not None else None
    weights: Optional[Path] = info["weights"]
    weights_bytes = weights.stat().st_size if (weights is not None and weights.is_file()) else None
    avail_ple = [p.name for p in info["ple_by_suffix"].values()] or None
    req_ctx = getattr(args, "max_ctx", None)
    df_key = _qwen4_drafter_key(info["draft"])
    cli_draft = _draft_mode_of(args)
    try:
        plan = qplan.plan_qwen4(
            vram_total_mib=vram_total,
            vram_free_mib=vram_free,
            profile=info["profile"],
            weights_bytes=weights_bytes,
            max_ctx=req_ctx,
            kv_mode=kv_mode,
            ple_mode=ple_mode,
            drafter=df_key,
            vision=_qwen4_vision_key(info["vision"]),
            vision_auto_unload=True,
            available_ple_files=avail_ple,
            gpu=g,
            loop_passes=loop_passes,
        )
    except qplan.Qwen4PlanError:
        # On tight 12/16 GB GPUs with v2 weights, auto-disable DFlash2 (+0.43 GiB) before failing when --draft is auto/omitted.
        if cli_draft not in (None, "auto") or df_key == "off":
            raise
        plan = qplan.plan_qwen4(
            vram_total_mib=vram_total,
            vram_free_mib=vram_free,
            profile=info["profile"],
            weights_bytes=weights_bytes,
            max_ctx=req_ctx,
            kv_mode=kv_mode,
            ple_mode=ple_mode,
            drafter="off",
            vision=_qwen4_vision_key(info["vision"]),
            vision_auto_unload=True,
            available_ple_files=avail_ple,
            gpu=g,
            loop_passes=loop_passes,
        )
        free_s = f"{vram_free / 1024.0:.2f} GiB" if vram_free is not None else "available"
        df_name = info["draft"].name if info.get("draft") is not None else df_key
        plan.notes.append(
            f"note: disabled auto DFlash2 drafter ({df_name}) to fit in {free_s} free VRAM (pass --draft on to force)."
        )
    if req_ctx is None and info["max_ctx"] > 0 and plan.max_ctx > info["max_ctx"]:
        old_c_mib = qplan.cache_vram_mib(plan.max_ctx, kv_mode=plan.kv_mode, loop_passes=plan.loop_passes)
        new_c_mib = qplan.cache_vram_mib(info["max_ctx"], kv_mode=plan.kv_mode, loop_passes=plan.loop_passes)
        plan.max_ctx = info["max_ctx"]
        plan.cache_gib = round(new_c_mib / 1024.0, 3)
        plan.estimated_vram_gib = round(max(0.0, plan.estimated_vram_gib - (old_c_mib - new_c_mib) / 1024.0), 2)
        if plan.loop_passes > 1:
            plan.loop_extra_vram_mib = int(
                round(qplan.loop_extra_vram_mib(plan.max_ctx, kv_mode=plan.kv_mode, loop_passes=plan.loop_passes))
            )
    return plan, ple_mode, kv_mode, det


def _qwen4_open_stack(args, *, warm: bool = True):
    from .qwen4_native import DRAFT_NONE, Qwen4Engine, Qwen4NativeLib
    from .qwen4_runner import Qwen4Runner, qwen4_loop_env_scope
    from .qwen4_tokenizer import Qwen4ChatFormatter

    cmd = getattr(args, "cmd", None)
    use_suppress = cmd not in ("selfcheck", "bench")
    if not use_suppress:
        if getattr(args, "suppress_tokens", None):
            raise YasakaniError("%s does not support --suppress-tokens" % (cmd or "this command"))
        if (os.environ.get("YASAKANI_SUPPRESS_TOKENS") or "").strip():
            _say("note: ignoring YASAKANI_SUPPRESS_TOKENS for %s (unmasked output is required)" % (cmd or "this command"))
        suppress_paths: List[Path] = []
    else:
        suppress_paths = _suppress_paths(args)
    loop_passes, loop_omega, loop_think_only, loop_adapter_arg = _qwen4_loop_options(args, allow_env=True)
    if loop_passes <= 1 and loop_adapter_arg is not None:
        raise YasakaniError("--loop-adapter requires --loop T (e.g. --loop 3)")
    if loop_passes > 1 and cmd == "selfcheck":
        raise YasakaniError("selfcheck does not support --loop: the reference files were made with T=1")

    root = Path(args.qwen4_model_dir)
    meta = _qwen4_folder_meta(root)
    info = _qwen4_resolve_files(root, meta, args)
    if info["weights"] is None:
        raise YasakaniError(
            "Qwen4 model folder %s has no Qwen4 weights file (.yskn with YQK4/YQ4 magic or .yq4; "
            "convert with tools/convert/qwen4_lnord_convert.py)" % root
        )
    if not info["ple_by_suffix"]:
        raise YasakaniError("Qwen4 model folder %s is missing a PLE sidecar (.ple8 or .ple4)" % root)

    plan, ple_mode, _, det = _qwen4_plan(info, args)
    ple_path = info["ple_by_suffix"].get(plan.ple.file_suffix)
    if ple_path is None:
        if ple_mode in ("fp8_pinned", "q4_pinned"):
            raise YasakaniError("Qwen4 --ple-mode %s requires a %s file in %s" % (ple_mode, plan.ple.file_suffix, root))
        ple_path = next(iter(info["ple_by_suffix"].values()))

    loop_adapter_path: Optional[Path] = None
    loop_env: dict = {}
    if loop_passes > 1:
        loop_adapter_path = loop_adapter.resolve_qwen4_loop_adapter(
            loop_adapter_arg, model_dir=root, download=False
        )
        loop_env = loop_adapter.loop_env_overrides(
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
            _say("note: ignoring YASAKANI_STEER for selfcheck (unsteered output is required)")
        steer_specs = ()
    else:
        steer_specs = steer_specs_from_args(args)
        if steer_specs:
            validate_steer_specs(steer_specs)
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
        suppress_ids = load_qwen4_suppress_tokens(
            suppress_paths,
            vocab_size=q4_vocab,
            tok=q4_tok,
            tok_root=tok_root,
            tokenizer_path=info.get("tokenizer"),
            allow_special=bool(getattr(args, "allow_suppress_special", False)),
        )
    else:
        suppress_ids = ()
    args.suppress_hash = suppress_fingerprint(suppress_ids)
    note = gpus.untested_note(det)
    if note:
        _say(note)
    device = _visible_gpu(det, getattr(args, "device", 0) or 0)
    _say(plan.summary())
    for line in plan.notes:
        _say(line)
    active_draft = info["draft"] if plan.draft_mode_code != DRAFT_NONE else None
    if active_draft is not None:
        _say("drafter: DFlash2 (%s, %s)" % (active_draft.name, _human(active_draft.stat().st_size)))
    if info["vision"] is not None:
        _say("vision:  YQV4 sidecar %s (%s)" % (info["vision"].name, _human(info["vision"].stat().st_size)))
    if loop_passes > 1 and loop_adapter_path is not None:
        _say("LOOPthinking mode (Qwen4): T=%d, omega=%.2f (%s), adapter %s" % (
            loop_passes, loop_omega, "<think> only" if loop_think_only else "all tokens", loop_adapter_path.name))

    _say("loading Qwen4-35B-A3B (%s weights, %s PLE) ..." % (
        _human(info["weights"].stat().st_size), _human(ple_path.stat().st_size)))
    t0 = time.time()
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
            max_ctx=plan.max_ctx,
            device=device,
            kv_mode=plan.kv_mode,
            ple_mode=plan.ple_mode,
            draft_path=active_draft,
            draft_mode=plan.draft_mode_code,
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
        _say("warning: this Qwen4 engine library does not support vision; disabling vision sidecar %s" % vision_path.name)
        vision_path = None
    eng.vision_file = vision_path
    eng.plan = plan
    eng.loop_env = dict(loop_env)
    eng.loop_passes = loop_passes
    eng.loop_omega = loop_omega
    eng.loop_adapter_path = loop_adapter_path
    allow_local = getattr(args, "vision_allow_local_files", None) or (True if getattr(args, "cmd", None) == "chat" else False)
    try:
        if steer_specs:
            n_st = eng.set_steer(steer_specs)
            names = ", ".join(Path(parse_steer_spec(sp_s).path).name for sp_s in steer_specs)
            _say("steer:   %d active layer stack(s) from %s" % (n_st, names))
        if suppress_ids:
            n_sup = eng.set_suppress(suppress_ids)
            _say("suppressing %d output token(s) for this process from %s" % (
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
        )
        if warm:
            runner.warmup(say=_say)
    except BaseException:
        eng.close()
        raise
    _say("model ready in %.1f s (context %d tokens, KV=%s %d B/tok, PLE=%s%s)" % (
        time.time() - t0, eng.max_ctx, plan.kv_mode_name, eng.kv_bytes_per_tok, eng.ple_mode_name,
        ", loop=T%d" % loop_passes if loop_passes > 1 else ""))
    return info, eng, fmt, runner, plan


def _qwen4_cmd_info(args) -> int:
    from .qwen4_native import Qwen4NativeLib, find_qwen4_library
    from .qwen4_tokenizer import Qwen4ChatFormatter

    ok = True
    print("yasakani", __version__, "(%s)" % BUILD_NOTE if BUILD_NOTE else "")
    print("python  ", platform.python_version(), platform.system(), platform.machine())
    for mod in ("numpy", "tokenizers", "jinja2", "tiktoken"):
        try:
            m = importlib.import_module(mod)
            print("%-8s %s" % (mod, getattr(m, "__version__", "?")))
        except ImportError:
            print("%-8s MISSING  (pip install %s)" % (mod, mod))
            ok = False
    found = gpus.query() or []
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
            dll.name, _human(dll.stat().st_size), h[:16], "  (%s)" % binfo if binfo else ""))
    except YasakaniError as ex:
        print("engine   NOT FOUND:", ex)
        ok = False
    for ln in _gpu_lines():
        print("gpu      " + ln)
    for g in found:
        print("         GPU %d: %s - %s" % (g.index, g.arch_label, gpus.describe(g)))
    try:
        root = Path(args.qwen4_model_dir)
        meta = _qwen4_folder_meta(root)
        info = _qwen4_resolve_files(root, meta, args)
        print("model    %s  (id %s, architecture qwen4_moe, context up to %d tokens)" % (
            root.name, info["model_id"], info["max_ctx"]))
        if info["weights"] is not None:
            print("  %-10s %-30s %s" % ("weights", info["weights"].name, _human(info["weights"].stat().st_size)))
        else:
            print("  %-10s MISSING (.yq4 weights file)" % "weights")
            ok = False
        if info["ple_by_suffix"]:
            for suf, p in sorted(info["ple_by_suffix"].items()):
                print("  %-10s %-30s %s" % ("ple" + suf.lstrip("."), p.name, _human(p.stat().st_size)))
        else:
            print("  %-10s MISSING (.ple8 or .ple4 sidecar)" % "ple")
            ok = False
        if info["draft"] is not None:
            print("  %-10s %-30s %s" % ("dflash2", info["draft"].name, _human(info["draft"].stat().st_size)))
        if info["vision"] is not None:
            print("  %-10s %-30s %s" % ("vision", info["vision"].name, _human(info["vision"].stat().st_size)))
        print("  checksums  %s" % ("%d files listed in yasakani.json" % len(info["sha256"]) if info["sha256"] else "none listed"))
        tok_root = root
        if not (root / "tiktoken.model").is_file() and info.get("tokenizer") is not None:
            tok_root = info["tokenizer"].parent
        fmt = Qwen4ChatFormatter(tok_root)
        ids, _ = fmt.prompt([{"role": "user", "content": "hello"}])
        print("  tokenizer  ok (tiktoken vocab %d, sample prompt %d ids)" % (fmt.vocab_size, len(ids)))
        try:
            plan, _, _, _ = _qwen4_plan(info, args)
            print("  plan       %s" % plan.summary())
        except Exception as ex:
            print("  plan       PROBLEM:", ex)
            ok = False
    except (YasakaniError, ImportError, OSError, ValueError) as ex:
        print("model    PROBLEM:", ex)
        ok = False
    return 0 if ok else 1


def _parse_sha256sums(path: Path) -> dict:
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


def _qwen4_cmd_verify(args) -> int:
    root = Path(args.qwen4_model_dir)
    meta = _qwen4_folder_meta(root)
    files_map = meta.get("files") if isinstance(meta.get("files"), dict) else {}
    by_basename: dict = {}
    for raw_rel in files_map.values():
        resolved = _resolve_q4_file(root, raw_rel)
        if resolved is not None:
            by_basename.setdefault(resolved.name, resolved)

    def _locate(name: str) -> Path:
        p = _resolve_q4_file(root, name)
        if p is not None:
            return p
        if name in by_basename:
            return by_basename[name]
        return root / name

    sums = dict(meta.get("sha256") or {})
    if not sums:
        sums_path = root / "SHA256SUMS.txt"
        if sums_path.is_file():
            all_sums = _parse_sha256sums(sums_path)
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
    print("checking %d files (reads about %s) ..." % (len(sums), _human(total)))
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


def _qwen4_cmd_serve(args) -> int:
    from . import qwen4_runner as qrun
    from .server import ApiState, ServerConfig, bind

    local = args.host in ("127.0.0.1", "localhost", "::1")
    if not local and not args.api_key:
        raise YasakaniError("refusing to listen on %s without --api-key: anyone who can reach this computer could use the GPU" % args.host)
    prefix_cache_mb = int(getattr(args, "prefix_cache_mb", 512))
    if prefix_cache_mb < 0:
        raise YasakaniError("--prefix-cache-mb must be 0 or more")
    if _parallel_count(getattr(args, "parallel", None), env=True) >= 2:
        _say("note: --parallel is not supported for Qwen4-35B-A3B yet: serving one request at a time")

    default_seed = _serve_default_seed(args)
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
    state.version = __version__
    try:
        httpd = bind(state)
    except OSError as ex:
        raise YasakaniError("cannot listen on %s:%d (%s).  Is another server already using this port?  Use --port to pick another."
                            % (args.host, args.port, ex.strerror or type(ex).__name__))
    cfg.port = httpd.server_address[1]
    _stop_on_signals()
    threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.2), name="yasakani-http", daemon=True).start()
    base = "http://%s:%d" % ("[%s]" % args.host if ":" in args.host else args.host, cfg.port)
    _say("listening on %s  (answers /health while the model loads)" % base)
    eng = None
    try:
        info, eng, fmt, runner, plan = _qwen4_open_stack(args, warm=not args.no_warmup)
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
        _say("ready: OpenAI-compatible API at %s/v1   (model id %r%s%s, KV=%s, PLE=%s%s)" % (
            base, cfg.model_id,
            ", API key required" if cfg.api_key else "",
            ", fixed seed %d" % cfg.default_seed if cfg.default_seed is not None else "",
            plan.kv_mode_name, eng.ple_mode_name,
            ", loop T=%d" % cfg.loop_passes if cfg.loop_passes > 1 else "",
        ))
        _say("stop with Ctrl+C")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        _say("stopping ...")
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


def _qwen4_cmd_chat(args) -> int:
    from .chat import ChatParams, RequestError
    from .qwen4_runner import QWEN4_DEFAULT_TEMPERATURE, QWEN4_DEFAULT_TOP_K, QWEN4_DEFAULT_TOP_P

    pending_images: List[str] = []
    for img_path in (getattr(args, "image", None) or []):
        p = Path(str(img_path).strip().strip('"'))
        if not p.is_file():
            raise YasakaniError("image file not found: %s" % p)
        pending_images.append(str(p.resolve()))
    temp = QWEN4_DEFAULT_TEMPERATURE if args.temperature is None else args.temperature
    top_p = QWEN4_DEFAULT_TOP_P if args.top_p is None else args.top_p
    top_k = QWEN4_DEFAULT_TOP_K if args.top_k is None else args.top_k
    info, eng, fmt, runner, plan = _qwen4_open_stack(args, warm=True)
    if pending_images and getattr(runner, "vision", None) is None:
        eng.close()
        raise YasakaniError("--image needs a Qwen4 vision sidecar (.yskn) and vision-enabled engine library")
    color = _use_color()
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
                        print(QWEN4_CHAT_HELP)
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


def _qwen4_cmd_bench(args) -> int:
    from .chat import ChatParams

    _validate_bench_args(args)
    if getattr(args, "edit", False):
        raise YasakaniError("--edit is not supported for Qwen4-35B-A3B yet")
    if _parallel_count(getattr(args, "concurrency", None)) >= 2:
        raise YasakaniError("--concurrency is not supported for Qwen4-35B-A3B yet")
    n_tokens = 512 if args.n is None else args.n
    prompts = _load_prompts(args.prompts_file)
    info, eng, fmt, runner, plan = _qwen4_open_stack(args, warm=True)
    rows = []
    try:
        _say("GPU: " + "; ".join(_gpu_lines()))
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
            version=__version__,
            model=info["model_id"],
            architecture="qwen4_moe",
            profile=plan.profile.code,
            kv_mode=plan.kv_mode_name,
            ple_mode=plan.ple_mode_name,
            draft=plan.drafter,
            gpu=_gpu_lines(),
            tokens_per_test=n_tokens,
            runs=rows,
            mean_tokens_per_s=round(mean, 1),
        )
        if plan.loop_passes > 1:
            payload["loop_passes"] = plan.loop_passes
        print(json.dumps(payload, indent=1))
    else:
        print("mean over %d run(s): %.1f tokens/s   (Qwen4-35B-A3B %s, greedy, thinking %s, %d tokens each)" % (
            len(rows), mean, plan.profile.code, "on" if args.think else "off", n_tokens))
    return 0


def _qwen4_cmd_selfcheck(args) -> int:
    info, eng, fmt, _, plan = _qwen4_open_stack(args, warm=False)
    got = []
    try:
        for name, messages, kw, n_steps in QWEN4_SELFCHECK_CASES:
            p_ids, _ = fmt.prompt(messages, **kw)
            gen_ids, chks = eng.selfcheck(p_ids, n_steps=n_steps)
            got.append({
                "name": name,
                "prompt_tokens": int(len(p_ids)),
                "prompt_sha256": _ids_sha(p_ids),
                "tokens": int(len(gen_ids)),
                "sha256": _ids_sha(gen_ids),
                "head": [int(x) for x in gen_ids[:16]],
                "checksums": chks,
            })
    finally:
        eng.close()

    if args.write:
        rec = {
            "format": QWEN4_SELFCHECK_FORMAT,
            "yasakani": __version__,
            "model": info["model_id"],
            "architecture": "qwen4_moe",
            "kv_mode": plan.kv_mode_name,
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
    if ref.get("format") != QWEN4_SELFCHECK_FORMAT:
        print("the reference file has an unknown format (%r)" % ref.get("format"))
        return 2
    want = {c["name"]: c for c in ref.get("cases", [])}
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


_QWEN4_COMMANDS = {
    "info": _qwen4_cmd_info,
    "verify": _qwen4_cmd_verify,
    "selfcheck": _qwen4_cmd_selfcheck,
    "chat": _qwen4_cmd_chat,
    "serve": _qwen4_cmd_serve,
    "bench": _qwen4_cmd_bench,
}


def _qwen4_command(args):
    """The Qwen4-35B-A3B command when the model folder is a Qwen4 folder (``is_qwen4_folder``), else None."""
    names = {cmd_info: "info", cmd_verify: "verify", cmd_selfcheck: "selfcheck", cmd_chat: "chat", cmd_serve: "serve", cmd_bench: "bench"}
    name = names.get(getattr(args, "func", None))
    if name is None:
        return None
    d = _effective_model_dir(args)
    if not d or not is_qwen4_folder(d):
        return None
    args.qwen4_model_dir = Path(d)
    return _QWEN4_COMMANDS[name]


# ---- entry point ------------------------------------------------------------------------------------------------------------------
def _inkling2_command(args):
    """The command of yasakani/inkling2_cli.py when the model folder is an Inkling-2 folder ("architecture": "inkling2" in its
    yasakani.json), else None (the Qwen3.8 commands above, unchanged)."""
    names = {cmd_info: "info", cmd_verify: "verify", cmd_selfcheck: "selfcheck", cmd_chat: "chat", cmd_serve: "serve", cmd_bench: "bench"}
    name = names.get(getattr(args, "func", None))
    if name is None:
        return None
    from .inkling2_cli import dispatch
    return dispatch(name, args)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="yasakani", description="Run Qwen3.8-27B locally on one NVIDIA RTX GPU with the YASAKANI engine "
                                                           "(tested on the RTX 5090 under Windows).")
    ap.add_argument("--version", action="version", version="yasakani " + __version__ + (" (%s)" % BUILD_NOTE if BUILD_NOTE else ""))
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="{info,serve,chat,bench,selfcheck,verify,update,report}")

    sp = sub.add_parser("info", help="check this computer, the engine library and (with --model-dir) a model folder")
    _add_model_dir_args(sp)
    sp.add_argument("--dll")
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("verify", help="check the model files against the checksums listed in yasakani.json")
    _add_model_dir_args(sp)
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("serve", help="start the OpenAI-compatible server")
    _add_engine_args(sp)
    _add_suppress_args(sp)
    _add_yarn2_args(sp)
    _add_loop_args(sp)
    _add_steer_args(sp)
    sp.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this computer only)")
    sp.add_argument("--port", type=int, default=DEFAULT_PORT)
    sp.add_argument("--api-key", default=os.environ.get("YASAKANI_API_KEY"), help="require this key (or set YASAKANI_API_KEY); needed for any non-local --host")
    sp.add_argument("--default-max-tokens", type=int, default=32768, help="answer limit when a request does not give one")
    sp.add_argument("--max-tokens-cap", type=int, default=None, help="upper limit for any request")
    sp.add_argument("--seed", type=int, default=None,
                    help="fixed default seed when a request omits 'seed' (overrides --seed0 auto-increment; default: $YASAKANI_SEED)")
    sp.add_argument("--no-warmup", action="store_true", help="skip the short warm-up run at start")
    sp.add_argument("--prefix-cache-mb", type=int, default=512, metavar="MB",
                    help="host-RAM limit (MiB) for the LRU conversation prefix metadata index (default 512; 0 disables)")
    sp.add_argument("--parallel", type=int, default=None, metavar="N",
                    help="experimental: generate up to N requests at once (default 1, or $YASAKANI_PARALLEL).  Every request has a "
                         "context of its own, all of the same length, chosen from the free GPU memory unless --max-ctx gives it; at "
                         "the first start with an engine library, GPU and driver, a short check compares N requests at once with one "
                         "at a time")
    sp.add_argument("--max-queue", type=int, default=DEFAULT_MAX_QUEUE, metavar="Q",
                    help="with --parallel: requests that may wait for a free stream (default %d); more are answered 503 with "
                         "Retry-After" % DEFAULT_MAX_QUEUE)
    sp.add_argument("--keep-turn", default=None, metavar="auto|off|SECONDS",
                    help="with --parallel: after an answer with tool calls, how long the request's place (its stream) is kept for "
                         "the next turn with the tool results, which then continues it instead of reading the conversation again. "
                         "auto (the default, or $YASAKANI_KEEP_TURN): about as long as reading the conversation again takes, "
                         "from 1 to 30 seconds; off: not kept")
    sp.add_argument("--max-wait", default=None, metavar="auto|SECONDS",
                    help="with --parallel: the longest a new request waits for next turns (places kept that way, and next turns "
                         "that came after it and are read first); then it takes the next kept place, and that conversation's next turn "
                         "reads it again.  auto (the default, or $YASAKANI_MAX_WAIT): as long as reading the kept conversation again "
                         "takes, and 0.25 seconds.  Only the time in which next turns alone stood in its way counts")
    sp.add_argument("--conv-cache-mib", type=int, default=None, metavar="MIB",
                    help="with --parallel (experimental): host memory (pinned) that keeps the conversations which lose their place "
                         "to other requests, so that their next turn continues them instead of reading them again (a conversation "
                         "of 32K tokens takes about 0.8 GiB).  0 (the default, or $YASAKANI_CONV_CACHE_MIB): off")
    _add_parallel_hidden(sp)
    _add_vision_args(sp)
    sp.set_defaults(func=cmd_serve)

    sp = sub.add_parser("chat", help="talk to the model in the terminal")
    _add_engine_args(sp)
    _add_suppress_args(sp)
    _add_yarn2_args(sp)
    _add_loop_args(sp)
    _add_steer_args(sp)
    sp.add_argument("--system", help="system prompt")
    sp.add_argument("--max-tokens", type=int, default=32768)
    sp.add_argument("--temperature", type=float, default=None, help="default: the model's (1.0 for Qwen3.8 and Inkling-2, 0.0 for Qwen4)")
    sp.add_argument("--top-p", type=float, default=None, help="default: the model's (0.95 for Qwen3.8, 1.0 for Inkling-2)")
    sp.add_argument("--top-k", type=int, default=None, help="default: the model's (20 for Qwen3.8, off for Inkling-2)")
    sp.add_argument("--ask", default=None, metavar="QUESTION",
                    help="Inkling-2 models: ask this one question, print the answer and end")
    sp.add_argument("--seed", type=int, default=None, help="fixed seed (same seed and prompt give the same answer)")
    sp.add_argument("--no-think", action="store_true", help="answer without a thinking phase")
    sp.add_argument("--effort", choices=("off", "none", "minimal", "low", "medium", "high", "xhigh", "max"),
                    help="how long the model thinks (Qwen3.8: low/medium/high/xhigh; Inkling-2: none..max; Qwen4: off..max)")
    sp.add_argument("--hide-thinking", action="store_true", help="do not print the thinking")
    sp.add_argument("--no-loop-guard", action="store_true")
    sp.add_argument("--image", action="append", default=None, metavar="PATH",
                    help="an image file for the first message (repeatable: the images go first, in the order given, then the "
                         "text); /image PATH in the chat adds one to the next message.  Converted Inkling-2 Mini folders only")
    _add_ink2_vision_args(sp)
    sp.add_argument("--vision-cache", default=None, help="folder to keep image features in (default: none)")
    sp.set_defaults(func=cmd_chat)

    sp = sub.add_parser("selfcheck", help="run a few fixed greedy prompts and compare the output with the reference file "
                                          "(exit code 0 same, 1 different, 2 no reference, 3 on a GPU other than the RTX 5090: the output "
                                          "differs, but the GPU's predictions on the reference output are within the tolerances; on "
                                          "such a GPU these predictions are checked also when the output is the same).  Every GPU then "
                                          "also checks that its own predictions agree with what it generated (exit code 1 if not)")
    _add_engine_args(sp)
    sp.add_argument("--reference", help="reference file (default: selfcheck.json in the model folder)")
    sp.add_argument("--write", metavar="FILE", help="write a new reference file instead of checking (for people who publish a model folder)")
    sp.add_argument("--parallel", type=int, default=None, metavar="N",
                    help="experimental: then also check that N requests at once (serve --parallel N) give the same output as one at "
                         "a time (exit code 1 if not, 2 if this engine cannot serve several requests at once)")
    _add_parallel_hidden(sp)
    sp.set_defaults(func=cmd_selfcheck)

    sp = sub.add_parser("bench", help="measure generation speed (greedy; fixed length, or with --edit the edit tasks of the speed tables; "
                                      "--edit --think samples)")
    _add_engine_args(sp)
    _add_yarn2_args(sp)
    _add_loop_args(sp)
    _add_steer_args(sp)
    sp.add_argument("--edit", action="store_true",
                    help="run the 3 edit tasks of the speed tables in the README (code edit, JSONL edit, long JSONL edit) until the model "
                         "ends its answer; prints tokens, seconds, tok/s, tokens per pass, wide copy passes and whether each answer is "
                         "the expected one")
    sp.add_argument("--prompts-file", help="JSON list of prompts (strings or {\"name\", \"prompt\"}) or a text file with one prompt per line")
    sp.add_argument("--n", type=int, default=None, help="tokens to generate per test (default 512; not with --edit)")
    sp.add_argument("--runs", type=int, default=1, help="repeats per test")
    sp.add_argument("--think", action="store_true",
                    help="let the model think first (default: answer directly).  With --edit: temperature 1.0 (seeds from --seed0) and "
                         "an output limit of 32768 tokens for every task, so tok/s varies from run to run")
    sp.add_argument("--json", action="store_true", help="print the result as JSON")
    sp.add_argument("--concurrency", type=int, default=None, metavar="N",
                    help="experimental: send the requests (the prompts x --runs) N at a time, as to serve --parallel N, and report "
                         "the tokens per second of all of them together")
    _add_parallel_hidden(sp)
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser("update", help="look for a newer release on GitHub (the only command that contacts the network).  In a folder "
                                       "set up by the quickstart its launcher does the update; otherwise the steps are printed")
    sp.add_argument("--check", action="store_true", help="only print the installed and the latest version")
    sp.add_argument("--yes", action="store_true", help="in a quickstart folder: update without asking")
    sp.set_defaults(func=cmd_update)
    sp = sub.add_parser("report", help="check the wide copy passes on this GPU and print a report to paste on GitHub "
                                       "(GPU, driver, versions, the check, the edit tasks with wide passes off / checked / all, the "
                                       "self-check); about 1.5 minutes on the RTX 5090, longer on other cards")
    _add_model_dir_args(sp)
    sp.add_argument("--dll", help="path of yskn.dll (default: $YASAKANI_DLL, or the bin folder next to the package)")
    sp.add_argument("--max-ctx", type=int, default=None, help="context length in tokens (default: as for serve)")
    sp.add_argument("--device", type=int, default=0, help="the GPU to use, numbered as in `yasakani info` and nvidia-smi (default 0)")
    sp.add_argument("--rounds", type=int, default=1, help="times each column of the edit table is run, in the order off, checked, all, "
                                                         "all, checked, off (default 1: two runs per column)")
    sp.add_argument("--no-bench", action="store_true", help="leave out the edit tasks (the check and the self-check only)")
    sp.add_argument("--no-selfcheck", action="store_true", help="leave out the self-check")
    sp.add_argument("--json", action="store_true", help="print the result as JSON instead of Markdown")
    sp.add_argument("--out", metavar="FILE", help="also write the report to FILE")
    sp.set_defaults(func=cmd_report, seed0=1, wide="on", wide_recheck=True)
    return ap


def cmd_update(args) -> int:
    from .update import cmd_update as run
    return run(args)


def cmd_report(args) -> int:
    from .report import run_report
    return run_report(args)


def _add_parallel_hidden(sp: argparse.ArgumentParser) -> None:
    """Options for tests of several requests at once (not in the help)."""
    sp.add_argument("--parallel-rows", type=int, default=16, help=argparse.SUPPRESS)        # rows of one pass at most (1..16)
    sp.add_argument("--no-slot-reuse", action="store_true", help=argparse.SUPPRESS)         # finished conversations do not keep their KV
    sp.add_argument("--parallel-check", choices=("auto", "always", "off"), default="auto", help=argparse.SUPPRESS)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _fix_console()
    pci_bus_order()                              # 0.1.5: --device N is nvidia-smi's GPU N; set before anything can start CUDA
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "model_dir_pos", None) is not None or getattr(args, "model_dir", None) is not None:
            d = _effective_model_dir(args)
            if d:
                args.model_dir = d
        func = _inkling2_command(args) or _qwen4_command(args) or args.func
        return int(func(args) or 0)
    except YasakaniError as ex:
        _say("error: %s" % ex)
        return 1
    except KeyboardInterrupt:
        return 130
