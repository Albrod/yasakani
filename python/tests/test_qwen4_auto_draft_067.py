# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for Qwen4 16 GB startup auto-DFlash2 VRAM protection and always-on runtime policy.

Runs 100% offline on CPU (zero GPU initialization, zero external files):
  1. RTX 5070 Ti 16 GB Windows (total=16303, free=14850) + v1 Quality 16 GB (12.64 GiB) + DFlash2 Q8:
     `_qwen4_plan` / `plan_qwen4_auto_draft` reserves the 512 MiB CUDA context cushion and selects
     <= 65,536 tokens instead of 131,072 so VRAM never spills into WDDM shared memory.
  2. Tighter 16 GB VRAM budgets automatically fall back to `drafter="off"` under `--draft auto`
     with a clear note before engine creation, while explicit `--draft on` preserves DFlash2 (or
     raises `Qwen4PlanError` when physically impossible). Also verifies post-load `_gpu_memory_warning`
     in `_qwen4_open_stack` and Quickstart `serve` / `loop` wiring.
  3. Simulated slow-drafter engine (`step` = 12.0 ms, `step_draft` = 120.0 ms advancing 3 tokens/pass):
     runtime latency-based auto-disable is removed, so `Qwen4Runner` with `draft_policy="auto"` NEVER
     disables DFlash2 mid-session (`_auto_spec_disabled` stays `False`, `usage.spec` never sets
     `auto_fallback`, zero `auto-disabled` notes), keeps `step_draft` across multi-turn sessions,
     and produces the exact bit-identical token sequence with zero dropped or duplicated tokens.
  4. Simulated fast engine (`step` = 3.0 ms, `step_draft` = 4.6 ms advancing 4 tokens/pass, RTX 5090 class):
     even with a slow first-pass CUDA graph capture, `Qwen4Runner.run()` keeps `step_draft` throughout.
  5. Explicit `--draft on` (`draft_policy="on"`) keeps `step_draft`, `--draft off` (`draft_policy="off"`)
     never invokes `step_draft`, unwarmed (`--no-warmup`) sessions never probe T=1 or auto-disable,
     multi-run `bench` never emits `draft_auto_fallback`, and `temperature > 0` respects the exact
     `supports_spec_sampling` correctness guard without ever disabling DFlash2 on timing spikes.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from yasakani import cli as ycli
from yasakani import qwen4_gpu_plan as qplan
from yasakani import qwen4_native as qnat
from yasakani import qwen4_runner as qrun
from yasakani import qwen4_tokenizer as qtok

REPO_ROOT = Path(__file__).resolve().parents[2]
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"

QS = None
if QS_PATH.is_file():
    _spec = importlib.util.spec_from_file_location("yasakani_quickstart_067_autodraft", QS_PATH)
    assert _spec is not None and _spec.loader is not None
    QS = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(QS)

V1_QUALITY_16GB_BYTES = 13_567_261_056   # 12.64 GiB (12,938.75 MiB)
V2_QUALITY_16GB_BYTES = 15_668_112_128   # 14.59 GiB (14,942.28 MiB)


# ---- Deterministic CPU-only fake Qwen4 tokenizer, formatter, and virtual-clock engine -------------------------------
class _SeqQwen4Tokenizer:
    """Minimal deterministic tokenizer mapping token ID 100+i -> f't{i} '."""

    vocab_size = 512

    def __init__(self) -> None:
        self.special_tokens = {
            qtok.IM_START: qtok.IM_START_ID,
            qtok.IM_END: qtok.IM_END_ID,
            qtok.THINK_O: qtok.THINK_OPEN_ID,
            qtok.THINK_C: qtok.THINK_CLOSE_ID,
            qtok.TOOL_CALL_O: qtok.TOOL_CALL_OPEN_ID,
            qtok.TOOL_CALL_C: qtok.TOOL_CALL_CLOSE_ID,
        }
        self.all_special_ids_set = frozenset(self.special_tokens.values())

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special and text in self.special_tokens:
            return [self.special_tokens[text]]
        return [10 + (b % 40) for b in text.encode("utf-8")] or [10]

    def decode_single_token_bytes(self, tid: int) -> bytes:
        ix = int(tid)
        if ix in self.all_special_ids_set:
            return b""
        return f"t{ix - 100} ".encode("ascii")

    def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
        parts = []
        for x in ids:
            ix = int(x)
            if skip_special_tokens and ix in self.all_special_ids_set:
                continue
            parts.append(self.decode_single_token_bytes(ix).decode("ascii"))
        return "".join(parts)


class _SeqQwen4Formatter(qtok.Qwen4ChatFormatter):
    def __init__(self) -> None:
        self.tok = _SeqQwen4Tokenizer()
        self.im_start = qtok.IM_START_ID
        self.im_end = qtok.IM_END_ID
        self.think_start = qtok.THINK_OPEN_ID
        self.think_end = qtok.THINK_CLOSE_ID
        self.tool_call_open = qtok.TOOL_CALL_OPEN_ID
        self.tool_call_close = qtok.TOOL_CALL_CLOSE_ID
        self.eos_ids = qtok.EOS_IDS
        self.digit_ids = np.arange(0, 10, dtype=np.int32)
        self.encoder = self

    def prompt(self, messages, *, enable_thinking: bool = False, **_kw):
        return np.asarray([11, 12, 13], dtype=np.int32), bool(enable_thinking)

    def normalize_effort(self, reasoning_effort):
        if reasoning_effort is None:
            return None
        return qtok.QWEN4_EFFORT_ALIASES[str(reasoning_effort).strip().lower()]

    def encode(self, messages, *, tools=None, add_generation_prompt=True,
               enable_thinking=None, reasoning_effort=None, preserve_thinking=True):
        eff = qtok.Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, reasoning_effort)
        segs = [types.SimpleNamespace(text="prompt", allow_special=False, tag="user")]
        if eff != "off":
            segs.append(types.SimpleNamespace(text=qtok.THINK_O, allow_special=True, tag="think_open"))
        return segs

    def to_tokens(self, segs):
        out: list[int] = []
        for s in segs:
            out.extend(self.tok.tokenize_segment(s.text, allow_special=s.allow_special))
        return out


class _VirtualClock:
    """Deterministic monotonic clock in seconds advanced by simulated GPU calls."""

    def __init__(self, t0: float = 1000.0) -> None:
        self.now = float(t0)

    def __call__(self) -> float:
        return self.now

    def advance_ms(self, ms: float) -> None:
        self.now += float(ms) / 1000.0


class _TimedDeterministicQwen4Engine:
    """CPU-only mock Qwen4Engine whose token at generation offset `k` is deterministically `script[k]`.

    Guarantees that `step()` and `step_draft()` follow the exact `qwen4_capi.h` state invariant:
    when `fed_ids` holds `prompt + gen[:k]`, the next predicted token is `script[k]`.
    """

    def __init__(
        self,
        script: list[int],
        clock: _VirtualClock,
        *,
        step_ms: float = 12.0,
        first_step_capture_ms: float = 75.0,
        draft_ms: float = 120.0,
        first_draft_capture_ms: float = 95.0,
        tokens_per_draft_pass: int = 3,
        supports_draft: bool = True,
        supports_spec_sampling: bool = False,
        draft_block_size: int = 8,
    ) -> None:
        self.script = [int(x) for x in script]
        self.clock = clock
        self.step_ms = float(step_ms)
        self.first_step_capture_ms = float(first_step_capture_ms)
        self.draft_ms = float(draft_ms)
        self.first_draft_capture_ms = float(first_draft_capture_ms)
        self.tokens_per_draft_pass = max(1, int(tokens_per_draft_pass))
        self.supports_draft = bool(supports_draft)
        self.draft_block_size = int(draft_block_size)
        self.draft_mode = qnat.DRAFT_DFLASH2 if supports_draft else qnat.DRAFT_NONE
        self.max_ctx = 8192
        self.kv_bytes_per_tok = qnat.ROTG4_TOTAL_BYTES_PER_TOK
        self.ple_mode_name = "fp8_pinned"
        self.supports_vision = False
        self.vision_loaded = False
        self.supports_spec_sampling = bool(supports_spec_sampling)

        self._prompt_len = 0
        self._fed_ids: list[int] = []
        self._fed_mm_sig = None
        self._last_pred: int | None = None
        self._cancelled = False
        self._step_graph_captured = False
        self._draft_graph_captured = False

        self.step_calls = 0
        self.draft_calls = 0
        self.reset_calls = 0
        self.truncate_calls: list[int] = []

    @property
    def fed_ids(self) -> tuple[int, ...]:
        return tuple(self._fed_ids)

    def clear_cancel(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def reset(self) -> None:
        self._fed_ids.clear()
        self._prompt_len = 0
        self._last_pred = None
        self._cancelled = False
        self.reset_calls += 1

    def set_sampling(self, **_kw) -> None:
        pass

    def _token_at_gen_index(self, gen_idx: int) -> int:
        if 0 <= gen_idx < len(self.script):
            return self.script[gen_idx]
        return qtok.IM_END_ID

    def read_prompt(self, prompt_ids):
        ids = [int(x) for x in np.asarray(prompt_ids, dtype=np.int32).ravel().tolist()]
        self._fed_ids = list(ids)
        self._prompt_len = len(ids)
        self.clock.advance_ms(5.0)
        first_tok = self._token_at_gen_index(0)
        self._last_pred = first_tok
        return first_tok, 0

    def step(self, tok_id: int, *, use_graph=None) -> int:
        # Verify exact frontier continuity: tok_id must equal expected token at current offset!
        gen_offset = len(self._fed_ids) - self._prompt_len
        expected_frontier = self._token_at_gen_index(gen_offset)
        if int(tok_id) != expected_frontier:
            raise AssertionError(
                f"frontier mismatch in step() at gen_offset={gen_offset}: got {tok_id}, expected {expected_frontier}"
            )
        if not self._step_graph_captured:
            self._step_graph_captured = True
            self.clock.advance_ms(self.first_step_capture_ms)
        else:
            self.clock.advance_ms(self.step_ms)
        self.step_calls += 1
        self._fed_ids.append(int(tok_id))
        nxt_idx = len(self._fed_ids) - self._prompt_len
        nxt = self._token_at_gen_index(nxt_idx)
        self._last_pred = nxt
        return nxt

    def step_draft(self, frontier_tok: int, *, max_draft: int = 8, stop_ids=()):
        gen_offset = len(self._fed_ids) - self._prompt_len
        expected_frontier = self._token_at_gen_index(gen_offset)
        if int(frontier_tok) != expected_frontier:
            raise AssertionError(
                f"frontier mismatch in step_draft() at gen_offset={gen_offset}: "
                f"got {frontier_tok}, expected {expected_frontier}"
            )
        if not self._draft_graph_captured:
            self._draft_graph_captured = True
            self.clock.advance_ms(self.first_draft_capture_ms)
        else:
            self.clock.advance_ms(self.draft_ms)
        self.draft_calls += 1

        n_emit = min(self.tokens_per_draft_pass, max(1, int(max_draft) + 1))
        stop_set = {int(s) for s in stop_ids}
        emitted: list[int] = []
        stopped = False
        for k in range(n_emit):
            tok = self._token_at_gen_index(gen_offset + 1 + k)
            emitted.append(tok)
            if tok in stop_set:
                stopped = True
                break

        self._fed_ids.append(int(frontier_tok))
        if len(emitted) > 1:
            self._fed_ids.extend(emitted[:-1])
        self._last_pred = emitted[-1]
        n_d = max(1, int(max_draft))
        n_a = max(0, len(emitted) - 1)
        return emitted, n_d, n_a, stopped

    def get_logits(self, *, copy: bool = False) -> np.ndarray:
        lg = np.full(512, -20.0, dtype=np.float32)
        tok = self._last_pred if self._last_pred is not None else self._token_at_gen_index(0)
        lg[int(tok)] = 30.0
        return lg.copy() if copy else lg

    def truncate(self, pos: int) -> bool:
        target = max(0, int(pos))
        self.truncate_calls.append(target)
        self._fed_ids = self._fed_ids[:target]
        self._last_pred = None
        return True


# =====================================================================================================================
# Stage A Tests: 16 GB / 12 GB Startup Auto-Draft VRAM Cushion & Post-Load GPU Memory Warning
# =====================================================================================================================
class Qwen4AutoDraftVramProtectionTests(unittest.TestCase):
    def _make_model_folder(self, root: Path, weights_name: str, profile: str = "P3") -> tuple[Path, Path, dict]:
        w = root / weights_name
        pl = root / "qwen4.ple8"
        df = root / "q4_dflash2_q8.yskn"
        w.write_bytes(b"YQK4" + b"\x00" * 16)
        pl.write_bytes(b"PLE8" + b"\x00" * 16)
        df.write_bytes(b"YQD2" + b"\x00" * 16)
        meta = {
            "architecture": "qwen4_moe",
            "profile": profile,
            "files": {"weights": w.name, "ple8": pl.name, "draft": df.name},
        }
        return w, df, meta

    def test_5070ti_16gb_windows_v1_quality_caps_auto_draft_ctx_at_64k_to_prevent_wddm_spill(self):
        """Issue #48 exact reproduction: RTX 5070 Ti 16 GB (total=16303, free=14850, Windows) + v1 Quality 16 GB."""
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w, _, meta = self._make_model_folder(root, "qwen4-35b-a3b-quality-16gb.yskn", profile="P3")
            fake_det = mock.MagicMock()
            fake_det.worst.return_value = types.SimpleNamespace(total_mib=16303, free_mib=14850)
            fake_ram = qplan.HostRamInfo(total_mib=65536, available_mib=48000)

            orig_stat = Path.stat

            def _fake_stat(self_p, *a, **kw):
                st = orig_stat(self_p, *a, **kw)
                if self_p == w:
                    return types.SimpleNamespace(st_size=V1_QUALITY_16GB_BYTES, st_mode=st.st_mode)
                return st

            # 1. Default (--draft auto) reserves +512 MiB cushion -> picks <= 65,536 (never 131,072!) while keeping DFlash2
            args_auto = parser.parse_args(["serve", "--ple-mode", "fp8_pinned"])
            info_auto = ycli._qwen4_resolve_files(root, meta, args_auto)
            with (
                mock.patch.object(Path, "stat", _fake_stat),
                mock.patch.object(qplan, "detect_host_ram", return_value=fake_ram),
            ):
                plan_auto, _, _, _ = ycli._qwen4_plan(info_auto, args_auto, det=fake_det)

            self.assertEqual(plan_auto.draft_mode_code, qnat.DRAFT_DFLASH2)
            self.assertLessEqual(plan_auto.max_ctx, 65_536)
            self.assertGreaterEqual(plan_auto.max_ctx, 32_768)
            self.assertAlmostEqual(plan_auto.vram_free_gib, round(14850 / 1024.0, 2), places=2)
            # Estimated allocated VRAM leaves >= 550 MiB headroom below free_mib for CUDA context + fatbin
            self.assertLessEqual(plan_auto.estimated_vram_gib * 1024.0, 14850 - 550)

            # 2. Explicit --draft on bypasses the auto cushion and preserves raw 131,072 sizing
            args_on = parser.parse_args(["serve", "--draft", "on", "--ple-mode", "fp8_pinned"])
            info_on = ycli._qwen4_resolve_files(root, meta, args_on)
            with (
                mock.patch.object(Path, "stat", _fake_stat),
                mock.patch.object(qplan, "detect_host_ram", return_value=fake_ram),
            ):
                plan_on, _, _, _ = ycli._qwen4_plan(info_on, args_on, det=fake_det)

            self.assertEqual(plan_on.draft_mode_code, qnat.DRAFT_DFLASH2)
            self.assertEqual(plan_on.max_ctx, 131_072)

    def test_tighter_16gb_vram_falls_back_to_drafter_off_under_auto_and_keeps_on_when_forced(self):
        parser = ycli.build_parser()
        fake_ram = qplan.HostRamInfo(total_mib=65536, available_mib=48000)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w, _, meta = self._make_model_folder(root, "qwen4-35b-a3b-quality-16gb.yskn", profile="P3")
            orig_stat = Path.stat

            def _fake_stat_v1(self_p, *a, **kw):
                st = orig_stat(self_p, *a, **kw)
                if self_p == w:
                    return types.SimpleNamespace(st_size=V1_QUALITY_16GB_BYTES, st_mode=st.st_mode)
                return st

            # Case A: 14,200 MiB free on 16 GB GPU with v1 16 GB (12.64 GiB):
            # Raw DFlash2 fits without cushion (~13,971 MiB needed for 8K), so --draft on succeeds and keeps DFlash2,
            # whereas --draft auto sees 14,200 - 512 = 13,688 MiB < 13,971 MiB and safely disables DFlash2!
            det_tight = mock.MagicMock()
            det_tight.worst.return_value = types.SimpleNamespace(total_mib=16303, free_mib=14200)

            args_auto = parser.parse_args(["serve", "--ple-mode", "fp8_pinned"])
            info_auto = ycli._qwen4_resolve_files(root, meta, args_auto)
            with (
                mock.patch.object(Path, "stat", _fake_stat_v1),
                mock.patch.object(qplan, "detect_host_ram", return_value=fake_ram),
            ):
                plan_auto, _, _, _ = ycli._qwen4_plan(info_auto, args_auto, det=det_tight)

            self.assertEqual(plan_auto.draft_mode_code, qnat.DRAFT_NONE)
            self.assertEqual(plan_auto.drafter, "off")
            self.assertGreaterEqual(plan_auto.max_ctx, 32_768)
            self.assertTrue(
                any("disabled auto DFlash2 drafter" in n and "avoid shared-memory slowdown" in n for n in plan_auto.notes),
                plan_auto.notes,
            )

            args_on = parser.parse_args(["serve", "--draft", "on", "--ple-mode", "fp8_pinned"])
            info_on = ycli._qwen4_resolve_files(root, meta, args_on)
            with (
                mock.patch.object(Path, "stat", _fake_stat_v1),
                mock.patch.object(qplan, "detect_host_ram", return_value=fake_ram),
            ):
                plan_on, _, _, _ = ycli._qwen4_plan(info_on, args_on, det=det_tight)

            self.assertEqual(plan_on.draft_mode_code, qnat.DRAFT_DFLASH2)
            self.assertGreaterEqual(plan_on.max_ctx, 8_192)

            # Case B: Explicit --max-ctx 131072 on 5070 Ti (free=14850) with --draft auto also drops DFlash2 to save 440 MiB
            det_5070ti = mock.MagicMock()
            det_5070ti.worst.return_value = types.SimpleNamespace(total_mib=16303, free_mib=14850)
            args_req128k = parser.parse_args(["serve", "--max-ctx", "131072", "--ple-mode", "fp8_pinned"])
            info_req128k = ycli._qwen4_resolve_files(root, meta, args_req128k)
            with (
                mock.patch.object(Path, "stat", _fake_stat_v1),
                mock.patch.object(qplan, "detect_host_ram", return_value=fake_ram),
            ):
                plan_req128k, _, _, _ = ycli._qwen4_plan(info_req128k, args_req128k, det=det_5070ti)

            self.assertEqual(plan_req128k.max_ctx, 131_072)
            self.assertEqual(plan_req128k.draft_mode_code, qnat.DRAFT_NONE)
            self.assertTrue(any("disabled auto DFlash2 drafter" in n for n in plan_req128k.notes))

    def test_qwen4_open_stack_emits_gpu_memory_warning_and_passes_draft_policy(self):
        parser = ycli.build_parser()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w, _, meta = self._make_model_folder(root, "qwen4-35b-a3b-quality-16gb.yskn", profile="P3")
            (root / "yasakani.json").write_text(json.dumps(meta), encoding="utf-8")
            (root / "tiktoken.model").write_bytes(b"stub")

            fake_det = mock.MagicMock()
            fake_det.worst.return_value = types.SimpleNamespace(total_mib=16303, free_mib=14850)
            fake_det.gpu = types.SimpleNamespace(index=0, name="NVIDIA GeForce RTX 5070 Ti", is_rocm=False)
            fake_det.gpus = [fake_det.gpu]

            fake_eng = mock.MagicMock()
            fake_eng.max_ctx = 65536
            fake_eng.kv_bytes_per_tok = 5760
            fake_eng.ple_mode_name = "fp8_pinned"
            fake_eng.supports_vision = False

            captured_runner_kw = {}

            class _SpyRunner:
                def __init__(self, eng, fmt, **kw):
                    captured_runner_kw.update(kw)
                    self.warmup_called = False

                def warmup(self, say=None):
                    self.warmup_called = True

            args = parser.parse_args(["serve", "--model-dir", str(root), "--draft", "on", "--ple-mode", "fp8_pinned"])
            args.qwen4_model_dir = root
            err_buf = io.StringIO()
            warn_line = (
                "warning: the GPU memory is almost full (16100 of 16303 MiB in use).  "
                "When the model does not fit, Windows keeps part of it in ordinary memory"
            )
            with (
                mock.patch("yasakani.cli.gpus.detect", return_value=fake_det),
                mock.patch("yasakani.cli.gpus.untested_note", return_value=None),
                mock.patch("yasakani.cli._visible_gpu", return_value=0),
                mock.patch("yasakani.qwen4_tokenizer.Qwen4ChatFormatter", return_value=mock.MagicMock()),
                mock.patch("yasakani.qwen4_native.Qwen4Engine", return_value=fake_eng),
                mock.patch("yasakani.qwen4_runner.Qwen4Runner", _SpyRunner),
                mock.patch("yasakani.cli._gpu_memory_warning", return_value=warn_line) as mock_warn,
                contextlib.redirect_stderr(err_buf),
            ):
                _, _, _, runner, _ = ycli._qwen4_open_stack(args, warm=True)

            self.assertEqual(captured_runner_kw.get("draft_policy"), "on")
            self.assertTrue(runner.warmup_called)
            mock_warn.assert_called_once_with(0)
            self.assertIn("warning: the GPU memory is almost full", err_buf.getvalue())

    @unittest.skipIf(QS is None, "quickstart/quickstart.py not found")
    def test_quickstart_qwen4_serve_uses_default_auto_draft_and_cushions_16gb_loop_context(self):
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "models" / "qwen4-35b-a3b-balanced-16gb"
            mdir.mkdir(parents=True)
            (mdir / "qwen4-35b-a3b-quality-16gb.yskn").write_bytes(b"YQK4" + b"\x00" * 16)
            (mdir / "qwen4.ple8").write_bytes(b"PLE8" + b"\x00" * 16)
            (mdir / "q4_dflash2_q8.yskn").write_bytes(b"YQD2" + b"\x00" * 16)
            (mdir / "tiktoken.model").write_bytes(b"tok\n")
            (mdir / "yasakani.json").write_text(
                json.dumps({
                    "architecture": "qwen4_moe",
                    "model_id": "qwen4-35b-a3b-balanced-16gb",
                    "profile": "p3_lnord3",
                    "files": {
                        "weights": "qwen4-35b-a3b-quality-16gb.yskn",
                        "ple8": "qwen4.ple8",
                        "draft": "q4_dflash2_q8.yskn",
                        "tokenizer": "tiktoken.model",
                    },
                }),
                encoding="utf-8",
            )
            cmd, _, _, _, is_q4, _ = QS.build_serve_command_and_env(
                "python", {"PATH": ""}, str(mdir), "/fake/yskn.dll",
                "qwen4-35b-a3b-balanced-16gb", 8765, home=td,
            )
            self.assertTrue(is_q4)
            # Must NOT pass --draft on (leaves CLI in default --draft auto mode)
            self.assertNotIn("--draft", cmd)

            # Loop context planner on 16 GB GPU (15,800 MiB free) with v2 P3 + T=2 + auto DFlash2 (`dflash2=None`)
            # applies the 512 MiB cushion, drops auto DFlash2 cleanly, and fits >= 16K context.
            gpu_16gb = {"total": 16303, "used": 503}  # 15,800 MiB free
            ctx_plan = QS.plan_qwen4_safe_context(
                "qwen4-35b-a3b-balanced-16gb", gpu=gpu_16gb, mdir=str(mdir), loop_passes=2, dflash2=None,
            )
            self.assertEqual(ctx_plan["drafter"], "off")
            self.assertGreaterEqual(ctx_plan["max_ctx"], 16_384)


# =====================================================================================================================
# Stage B Tests: Qwen4Runner Always-On Auto Draft Policy (No Runtime Latency Auto-Off) & Mode Controls
# =====================================================================================================================
class Qwen4RunnerAutoDraftCostModelTests(unittest.TestCase):
    def _build_script(self, length: int = 64) -> list[int]:
        return [100 + i for i in range(length)]

    def test_slow_drafter_auto_never_disables_mid_generation_with_exact_token_parity(self):
        """Even with slow passes (120 ms for 3 tok vs 12 ms single-step), draft_policy='auto' never auto-disables."""
        script = self._build_script(80)
        fmt = _SeqQwen4Formatter()

        # Reference run with --no-draft (pure single-token step() from start to finish)
        clk_ref = _VirtualClock()
        eng_ref = _TimedDeterministicQwen4Engine(script, clk_ref, supports_draft=False, step_ms=12.0)
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk_ref):
            runner_ref = qrun.Qwen4Runner(eng_ref, fmt, draft_policy="off")
            runner_ref.warmup()
            ref_chunks: list[str] = []
            p_ref = qrun.ChatParams(
                messages=[{"role": "user", "content": "explain"}],
                max_tokens=45,
                temperature=0.0,
                ignore_eos=True,
                loop_guard=False,
                template_kwargs={"enable_thinking": False},
            )
            u_ref = runner_ref.run(p_ref, lambda k, v: ref_chunks.append(v) if k == "content" else None)

        ref_text = "".join(ref_chunks)
        self.assertEqual(u_ref.completion_tokens, 45)
        self.assertEqual(eng_ref.draft_calls, 0)

        # Slow-DFlash2 run with default draft_policy="auto"
        clk_slow = _VirtualClock()
        eng_slow = _TimedDeterministicQwen4Engine(
            script,
            clk_slow,
            step_ms=12.0,
            first_step_capture_ms=85.0,
            draft_ms=120.0,
            first_draft_capture_ms=180.0,
            tokens_per_draft_pass=3,
            supports_draft=True,
        )
        notes: list[str] = []
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk_slow):
            runner = qrun.Qwen4Runner(eng_slow, fmt, draft_policy="auto")
            runner.warmup(say=notes.append)
            self.assertAlmostEqual(runner._baseline_step_ms or 0.0, 12.0, places=3)
            step_calls_after_warmup = eng_slow.step_calls

            got_chunks: list[str] = []
            p1 = qrun.ChatParams(
                messages=[{"role": "user", "content": "explain"}],
                max_tokens=45,
                temperature=0.0,
                ignore_eos=True,
                loop_guard=False,
                template_kwargs={"enable_thinking": False},
            )
            u1 = runner.run(p1, lambda k, v: got_chunks.append(v) if k == "content" else None)

            # All 44 post-prefill tokens run via step_draft (14 * 3 + 2 = 44 -> 15 draft passes, 0 step() fallbacks)!
            self.assertEqual(eng_slow.draft_calls, 15)
            self.assertEqual(eng_slow.step_calls, step_calls_after_warmup)
            self.assertFalse(runner._auto_spec_disabled)
            self.assertIsNotNone(u1.spec)
            assert u1.spec is not None
            self.assertNotIn("auto_fallback", u1.spec)
            self.assertEqual(u1.spec.get("draft_mode"), qnat.DRAFT_MODE_NAMES[qnat.DRAFT_DFLASH2])
            self.assertEqual(u1.spec.get("draft_passes"), 15)

            # Exact token-by-token output & engine KV/GDN state parity (0 dropped, 0 duplicated tokens!)
            self.assertEqual(u1.completion_tokens, 45)
            self.assertEqual("".join(got_chunks), ref_text)
            self.assertEqual(eng_slow.fed_ids, eng_ref.fed_ids)
            self.assertFalse(any("auto-disabled" in n for n in notes))

            # Subsequent request in the same session keeps step_draft active throughout
            eng_slow.reset()
            got_chunks2: list[str] = []
            u2 = runner.run(p1, lambda k, v: got_chunks2.append(v) if k == "content" else None)
            self.assertEqual(eng_slow.draft_calls, 30)
            self.assertEqual(eng_slow.step_calls, step_calls_after_warmup)
            self.assertFalse(runner._auto_spec_disabled)
            self.assertEqual(u2.completion_tokens, 45)
            self.assertEqual("".join(got_chunks2), ref_text)
            self.assertEqual(eng_slow.fed_ids, eng_ref.fed_ids)
            self.assertIsNotNone(u2.spec)
            assert u2.spec is not None
            self.assertNotIn("auto_fallback", u2.spec)
            self.assertEqual(u2.spec.get("draft_passes"), 15)
            self.assertFalse(any("auto-disabled" in n for n in notes))

    def test_fast_drafter_5090_profile_never_falls_back_even_with_slow_graph_capture_first_pass(self):
        """RTX 5090 profile: step=3.0 ms, step_draft=4.6 ms advancing 4 tokens (1.15 ms/tok << 3.0 * 1.15)."""
        script = self._build_script(80)
        fmt = _SeqQwen4Formatter()
        clk = _VirtualClock()
        eng_fast = _TimedDeterministicQwen4Engine(
            script,
            clk,
            step_ms=3.0,
            first_step_capture_ms=60.0,
            draft_ms=4.6,
            first_draft_capture_ms=140.0,  # Heavy 1st-pass CUDA graph capture must NOT cause false fallback!
            tokens_per_draft_pass=4,
            supports_draft=True,
        )
        notes: list[str] = []
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk):
            runner = qrun.Qwen4Runner(eng_fast, fmt, draft_policy="auto")
            runner.warmup(say=notes.append)
            self.assertAlmostEqual(runner._baseline_step_ms or 0.0, 3.0, places=3)
            step_calls_after_warmup = eng_fast.step_calls

            chunks: list[str] = []
            p = qrun.ChatParams(
                messages=[{"role": "user", "content": "fast"}],
                max_tokens=45,
                temperature=0.0,
                ignore_eos=True,
                loop_guard=False,
                template_kwargs={"enable_thinking": False},
            )
            u = runner.run(p, lambda k, v: chunks.append(v) if k == "content" else None)

        self.assertFalse(runner._auto_spec_disabled)
        self.assertEqual(eng_fast.step_calls, step_calls_after_warmup)  # 0 single-step fallbacks during run()!
        self.assertEqual(eng_fast.draft_calls, 11)  # 1 prefill tok + 11 * 4 draft toks = 45 tokens
        self.assertEqual(u.completion_tokens, 45)
        self.assertIsNotNone(u.spec)
        assert u.spec is not None
        self.assertNotIn("auto_fallback", u.spec)
        self.assertFalse(any("auto-disabled" in n for n in notes))

    def test_explicit_draft_on_keeps_step_draft_even_when_slow_and_draft_off_never_uses_it(self):
        script = self._build_script(60)
        fmt = _SeqQwen4Formatter()

        # 1. draft_policy="on" keeps step_draft all the way to the end despite 40 ms/tok > 12 ms/tok
        clk_on = _VirtualClock()
        eng_on = _TimedDeterministicQwen4Engine(
            script,
            clk_on,
            step_ms=12.0,
            draft_ms=120.0,
            tokens_per_draft_pass=3,
            supports_draft=True,
        )
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk_on):
            runner_on = qrun.Qwen4Runner(eng_on, fmt, draft_policy="on")
            runner_on.warmup()
            step_after_warm = eng_on.step_calls
            p = qrun.ChatParams(
                messages=[{"role": "user", "content": "force"}],
                max_tokens=31,
                temperature=0.0,
                ignore_eos=True,
                loop_guard=False,
                template_kwargs={"enable_thinking": False},
            )
            u_on = runner_on.run(p, lambda k, v: None)

        self.assertFalse(runner_on._auto_spec_disabled)
        self.assertEqual(eng_on.step_calls, step_after_warm)
        self.assertEqual(eng_on.draft_calls, 10)  # 1 + 10 * 3 = 31 tokens, all via step_draft!
        self.assertEqual(u_on.completion_tokens, 31)
        self.assertIsNotNone(u_on.spec)
        assert u_on.spec is not None
        self.assertNotIn("auto_fallback", u_on.spec)

        # 2. draft_policy="off" never calls step_draft even if engine.supports_draft is True
        clk_off = _VirtualClock()
        eng_off = _TimedDeterministicQwen4Engine(
            script, clk_off, step_ms=12.0, draft_ms=120.0, tokens_per_draft_pass=3, supports_draft=True,
        )
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk_off):
            runner_off = qrun.Qwen4Runner(eng_off, fmt, draft_policy="off")
            u_off = runner_off.run(p, lambda k, v: None)

        self.assertEqual(eng_off.draft_calls, 0)
        self.assertEqual(u_off.completion_tokens, 31)
        self.assertIsNone(u_off.spec)

    def test_cli_qwen4_bench_keeps_dflash2_active_across_runs_without_auto_fallback(self):
        parser = ycli.build_parser()
        script = self._build_script(120)
        fmt = _SeqQwen4Formatter()
        clk = _VirtualClock()
        eng = _TimedDeterministicQwen4Engine(
            script, clk, step_ms=12.0, draft_ms=120.0, tokens_per_draft_pass=3, supports_draft=True,
        )
        plan = qplan.plan_qwen4(
            vram_total_mib=24576, vram_free_mib=23000, ram_total_mib=65536, ram_avail_mib=48000, drafter="dflash2_q8",
        )
        info = {"model_id": "qwen4-35b-a3b-bench"}

        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "prompts.json"
            pf.write_text(json.dumps(["bench prompt"]), encoding="utf-8")
            args = parser.parse_args(["bench", "--prompts-file", str(pf), "--n", "34", "--runs", "2", "--json"])
            out_buf = io.StringIO()
            err_buf = io.StringIO()

            def _fake_open_stack(_args, *, warm: bool = True):
                r = qrun.Qwen4Runner(eng, fmt, draft_policy=ycli._qwen4_draft_policy(_args))
                if warm:
                    r.warmup(say=ycli._say)
                return info, eng, fmt, r, plan

            with (
                mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk),
                mock.patch("yasakani.cli._qwen4_open_stack", side_effect=_fake_open_stack),
                mock.patch("yasakani.cli._gpu_lines", return_value=["Mock GPU"]),
                mock.patch.object(eng, "close", create=True),
                contextlib.redirect_stdout(out_buf),
                contextlib.redirect_stderr(err_buf),
            ):
                rc = ycli._qwen4_cmd_bench(args)

        self.assertEqual(rc, 0)
        payload = json.loads(out_buf.getvalue())
        self.assertEqual(len(payload["runs"]), 2)
        self.assertNotIn("draft_auto_fallback", payload["runs"][0])
        self.assertNotIn("draft_auto_fallback", payload["runs"][1])
        # Both runs keep DFlash2 active!
        self.assertGreater(payload["runs"][0].get("draft_n", 0), 0)
        self.assertGreater(payload["runs"][1].get("draft_n", 0), 0)
        self.assertNotIn("auto-disabled", err_buf.getvalue())

    def test_no_warmup_slow_drafter_never_probes_or_disables_dflash2(self):
        """Even when --no-warmup skips warmup() and passes are slow, auto mode never probes T=1 or disables DFlash2."""
        script = self._build_script(80)
        fmt = _SeqQwen4Formatter()

        clk_ref = _VirtualClock()
        eng_ref = _TimedDeterministicQwen4Engine(script, clk_ref, supports_draft=False, step_ms=12.0)
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk_ref):
            runner_ref = qrun.Qwen4Runner(eng_ref, fmt, draft_policy="off")
            ref_out: list[str] = []
            p = qrun.ChatParams(
                messages=[{"role": "user", "content": "no warmup"}],
                max_tokens=48,
                temperature=0.0,
                ignore_eos=True,
                loop_guard=False,
                template_kwargs={"enable_thinking": False},
            )
            runner_ref.run(p, lambda k, v: ref_out.append(v) if k == "content" else None)

        clk = _VirtualClock()
        eng = _TimedDeterministicQwen4Engine(
            script, clk, step_ms=12.0, draft_ms=120.0, tokens_per_draft_pass=3, supports_draft=True,
        )
        notes: list[str] = []
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk):
            runner = qrun.Qwen4Runner(eng, fmt, draft_policy="auto", say=notes.append)
            self.assertIsNone(runner._baseline_step_ms)
            got_out: list[str] = []
            u = runner.run(p, lambda k, v: got_out.append(v) if k == "content" else None)

        self.assertFalse(runner._auto_spec_disabled)
        self.assertIsNone(runner._baseline_step_ms)
        self.assertEqual(eng.step_calls, 0)     # zero T=1 probe or fallback steps!
        self.assertEqual(eng.draft_calls, 16)   # 1 prefill + 15*3 + 2 = 48 tokens all via step_draft
        self.assertIsNotNone(u.spec)
        assert u.spec is not None
        self.assertNotIn("auto_fallback", u.spec)
        self.assertEqual(u.spec.get("draft_passes"), 16)
        self.assertEqual(u.completion_tokens, 48)
        self.assertEqual("".join(got_out), "".join(ref_out))
        self.assertEqual(eng.fed_ids, eng_ref.fed_ids)
        self.assertEqual(notes, [])

    def test_auto_mode_keeps_dflash2_with_graph_recapture_and_temperature_spec_sampling(self):
        """Mid-session graph re-capture spikes and temperature > 0 (when supported) never disable DFlash2."""
        script = self._build_script(80)
        fmt = _SeqQwen4Formatter()
        clk = _VirtualClock()
        eng = _TimedDeterministicQwen4Engine(
            script,
            clk,
            step_ms=10.0,
            draft_ms=250.0,
            first_draft_capture_ms=400.0,
            tokens_per_draft_pass=3,
            supports_draft=True,
            supports_spec_sampling=True,
        )
        notes: list[str] = []
        with mock.patch("yasakani.qwen4_runner.time.perf_counter", side_effect=clk):
            runner = qrun.Qwen4Runner(eng, fmt, draft_policy="auto", say=notes.append)
            runner.warmup(say=notes.append)
            step_after_warm = eng.step_calls

            p_stoch = qrun.ChatParams(
                messages=[{"role": "user", "content": "stochastic"}],
                max_tokens=31,
                temperature=0.7,
                top_p=0.95,
                top_k=20,
                seed=42,
                ignore_eos=True,
                loop_guard=False,
                template_kwargs={"enable_thinking": False},
            )
            u1 = runner.run(p_stoch, lambda k, v: None)
            self.assertFalse(runner._auto_spec_disabled)
            self.assertEqual(eng.step_calls, step_after_warm)
            self.assertEqual(eng.draft_calls, 10)
            self.assertIsNotNone(u1.spec)
            assert u1.spec is not None
            self.assertNotIn("auto_fallback", u1.spec)

            # Simulate a mid-session CUDA graph re-capture spike on turn 2
            eng.reset()
            eng._draft_graph_captured = False
            runner._spec_graph_warmed = False
            u2 = runner.run(p_stoch, lambda k, v: None)
            self.assertFalse(runner._auto_spec_disabled)
            self.assertEqual(eng.step_calls, step_after_warm)
            self.assertEqual(eng.draft_calls, 20)
            self.assertIsNotNone(u2.spec)
            assert u2.spec is not None
            self.assertNotIn("auto_fallback", u2.spec)
            self.assertFalse(any("auto-disabled" in n for n in notes))


if __name__ == "__main__":
    unittest.main()
