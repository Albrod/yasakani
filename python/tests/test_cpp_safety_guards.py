# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only source-invariant tests for Phase-1 C++ safety guards (C-2, C-3, C-5):

1. C-2 (src/engine35.cpp): ScopedVspBind non-copyable RAII guard in Engine35::prefill_vsp
   and ScopedNllBind in Engine35::nll_layer unconditionally restore swapped member pointers
   and transient flags on both normal return and exception unwinding.
2. C-5 (src/engine_gemma4.cpp): EngineGemma4::commit validates last_M_ and context bounds
   and resets last_M_ = 0; reset/prefill/prefill_rows/decode/nll/time_verify clear stale
   last_M_; verify/verify_device clear last_M_ before execution; bdraft_step bounds-checks
   both n_ctx and draft against G4Bdraft::sgraph[17][3].
3. C-3 (src/c_api.cpp): every single-stream Engine35 C API entry point that mutates or reads
   GPU/stream state calls ms_gate(e), no yskn_ms_* or NO_CUDA entry calls ms_gate(e), and
   null yskn_engine* handles are rejected safely before dereferencing.

Runs strictly on CPU (no GPU initialization, no compiler). Skips cleanly in engine-only zips
that omit src/.
"""
from __future__ import annotations

from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"

# Functions that must NOT call ms_gate(e):
# - Lifecycle / no-engine / pure host/metadata queries / multi-stream API itself.
MS_GATE_EXEMPT = {
    "yskn_open",
    "yskn_open_tp",
    "yskn_close",
    "yskn_position",
    "yskn_last_error",
    "yskn_build_info",
    "yskn_cancel",
    "yskn_kv_format",
    "yskn_edit_stats",
    "yskn_xsum_nonfinite",
    "yskn_specx_load_static",
    "yskn_host_pinned",
    "yskn_host_pinned_free",
    "yskn_ink2_encode_rgb",
    "yskn_ink2_accept",
    "yskn_ink2_accept_sparse",
    "yskn_debug_buffer",
    "yskn_draft_debug",
    "yskn_debug_kv_hash",
    "yskn_wide_state",
    "yskn_snap_info",
    "yskn_live_drop",
    "yskn_shared_info",
    "yskn_layer_info",
}

NO_CUDA_HANDLE_FNS = {
    "yskn_position",
    "yskn_cancel",
    "yskn_kv_format",
    "yskn_edit_stats",
}


def _extract_brace_body(text: str, open_brace_idx: int) -> str:
    """Return substring inside matching `{ ... }` starting at `open_brace_idx`."""
    depth = 1
    i = open_brace_idx + 1
    in_str = None
    in_line_comment = False
    in_block_comment = False
    n = len(text)
    while i < n and depth > 0:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 1
        elif in_str is not None:
            if ch == "\\":
                i += 1
            elif ch == in_str:
                in_str = None
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                i += 1
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                i += 1
            elif ch in ('"', "'"):
                in_str = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        i += 1
    return text[open_brace_idx + 1 : i - 1]


def _extract_method(text: str, signature_regex: str) -> str:
    m = re.search(signature_regex, text, re.S)
    if not m:
        raise AssertionError(f"method not found: {signature_regex}")
    brace = text.index("{", m.end() - 1)
    return _extract_brace_body(text, brace)


def _c_api_functions(text: str):
    """Yield (name, params, body) for every `extern "C"` definition in c_api.cpp."""
    for m in re.finditer(r'extern "C"[^\n{]*?\b(yskn_\w+)\s*\(([^)]*)\)\s*\{', text):
        body = _extract_brace_body(text, m.end() - 1)
        yield m.group(1), m.group(2), body


def _find_missing_ms_gate(c_api_text: str) -> tuple[int, list[str], list[str]]:
    """Return (checked_count, missing_ms_gate, unexpected_ms_gate)."""
    checked = 0
    missing: list[str] = []
    unexpected: list[str] = []
    for name, params, body in _c_api_functions(c_api_text):
        has_engine = "yskn_engine*" in params.replace(" *", "*")
        is_ms_api = name.startswith("yskn_ms_")
        if not has_engine or is_ms_api or name in MS_GATE_EXEMPT:
            if is_ms_api and "ms_gate(" in body:
                unexpected.append(name)
            continue
        checked += 1
        if "ms_gate(e)" not in body:
            missing.append(name)
    return checked, missing, unexpected


class TestEngine35VspRaiiGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = SRC_DIR / "engine35.cpp"
        if not p.is_file():
            raise unittest.SkipTest("src/engine35.cpp not found")
        cls.text = p.read_text(encoding="utf-8")

    def test_prefill_vsp_uses_noncopyable_scoped_vsp_bind(self):
        body = _extract_method(self.text, r"int Engine35::prefill_vsp\s*\([^)]*\)\s*\{")
        self.assertIn("struct ScopedVspBind", body)
        self.assertNotIn("struct Restore", body)
        self.assertIn("ScopedVspBind(const ScopedVspBind&) = delete;", body)
        self.assertIn("ScopedVspBind& operator=(const ScopedVspBind&) = delete;", body)
        self.assertIn("ScopedVspBind(ScopedVspBind&&) = delete;", body)
        self.assertIn("ScopedVspBind& operator=(ScopedVspBind&&) = delete;", body)
        self.assertIn("~ScopedVspBind() noexcept", body)

        guard_body = _extract_method(body, r"struct ScopedVspBind\s*\{")
        for field in (
            "eng->h_ = s.h;",
            "eng->xn_ = s.xn;",
            "eng->S_ = s.S;",
            "eng->qx_ = s.qx;",
            "eng->alpha_ = s.alpha;",
            "eng->scr_qx_ = s.scr_qx;",
            "eng->scr_al_ = s.scr_al;",
            "eng->tq_qx_ = nullptr;",
            "eng->tq_al_ = nullptr;",
            "eng->dctx_q_ = s.dctx_q;",
            "eng->dctx_a_ = s.dctx_a;",
            "eng->xsmc_ = false;",
            "eng->wk_now_ = false;",
            "eng->lo_now_ = false;",
            "eng->in2_ = false;",
            "eng->pf2_live_ = false;",
            "eng->host_pos_ = -1;",
            "eng->fa2_sc_layer_ = -1;",
            "eng->fa2_sc_rot_end_ = 0;",
            "eng->g6_.cached.clear();",
        ):
            self.assertIn(field, guard_body, f"ScopedVspBind missing restore: {field}")
        self.assertIn("if (has_peer && e->peer_) restore(e->peer_.get(), peer);", guard_body)
        self.assertIn("g_pdl_rows = pdl_rows;", guard_body)

    def test_nll_layer_uses_noncopyable_raii_guard(self):
        body = _extract_method(self.text, r"void Engine35::nll_layer\s*\([^)]*\)\s*\{")
        self.assertIn("struct ScopedNllBind", body)
        self.assertIn("ScopedNllBind(const ScopedNllBind&) = delete;", body)
        self.assertIn("~ScopedNllBind() noexcept", body)
        self.assertIn("e->qx_ = qx;", body)
        self.assertIn("e->alpha_ = al;", body)
        self.assertIn("e->S_ = S;", body)
        self.assertIn("e->xsmc_ = false;", body)
        self.assertIn("e->peer_->qx_ = pqx;", body)


class TestEngineGemma4BoundsAndLastMGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = SRC_DIR / "engine_gemma4.cpp"
        if not p.is_file():
            raise unittest.SkipTest("src/engine_gemma4.cpp not found")
        cls.text = p.read_text(encoding="utf-8")

    def test_commit_validates_last_m_and_ctx_and_resets_last_m(self):
        body = _extract_method(self.text, r"void EngineGemma4::commit\s*\([^)]*\)\s*\{")
        self.assertIn("last_M_ <= 0 || n_accept < 0 || n_accept >= last_M_", body)
        self.assertIn("pos_ + n_accept + 1 > max_ctx_", body)
        self.assertIn("++sh_epoch_;", body)
        self.assertIn("last_M_ = 0;", body)

    def test_state_transitions_clear_stale_last_m(self):
        for sig in (
            r"void EngineGemma4::reset\s*\([^)]*\)\s*\{",
            r"int EngineGemma4::prefill\s*\([^)]*\)\s*\{",
            r"int EngineGemma4::prefill_rows\s*\([^)]*\)\s*\{",
            r"void EngineGemma4::decode\s*\([^)]*\)\s*\{",
            r"void EngineGemma4::nll\s*\([^)]*\)\s*\{",
            r"float EngineGemma4::time_verify\s*\([^)]*\)\s*\{",
        ):
            body = _extract_method(self.text, sig)
            self.assertIn("last_M_ = 0;", body, sig)
            self.assertNotIn("last_M_ = m;", body, sig)
            self.assertNotIn("last_M_ = 1;", body, sig)

        for sig in (
            r"void EngineGemma4::verify\s*\([^)]*\)\s*\{",
            r"void EngineGemma4::verify_device\s*\([^)]*\)\s*\{",
        ):
            body = _extract_method(self.text, sig)
            i_zero = body.find("last_M_ = 0;")
            i_pass = body.find("run_pass(")
            i_set = body.find("last_M_ = M;")
            self.assertGreaterEqual(i_zero, 0, sig)
            self.assertLess(i_zero, i_pass, sig)
            self.assertLess(i_pass, i_set, sig)

    def test_sgraph_and_helper_bounds_guards(self):
        step_body = _extract_method(self.text, r"void EngineGemma4::bdraft_step\s*\([^)]*\)\s*\{")
        self.assertIn("static_assert(kSgraphCtxCap == 17 && kSgraphDraftCap == 3", step_body)
        self.assertIn("n_ctx < 0 || n_ctx >= kSgraphCtxCap", step_body)
        self.assertIn("draft < 0 || draft >= kSgraphDraftCap", step_body)
        self.assertIn("bdr_.sgraph[n_ctx][draft]", step_body)

        get_tok = _extract_method(self.text, r"int32_t EngineGemma4::get_verify_token\s*\([^)]*\)\s*\{")
        self.assertIn("row < 0 || row >= kVerifyMax", get_tok)

        promote = _extract_method(self.text, r"void EngineGemma4::lfrow_promote\s*\([^)]*\)\s*\{")
        self.assertIn("src < 0 || src >= Mmax_ || dst < 0 || dst >= Mmax_", promote)
        self.assertIn("pos_ + src >= max_ctx_ || pos_ + dst >= max_ctx_", promote)

        ctx_body = _extract_method(self.text, r"void EngineGemma4::bdraft_ctx\s*\([^)]*\)\s*\{")
        self.assertIn("row0 + n > Pmax_", ctx_body)
        self.assertIn("pos0 + n > max_ctx_", ctx_body)

        out_body = _extract_method(self.text, r"int EngineGemma4::bdraft_out\s*\([^)]*\)\s*\{")
        self.assertIn("if (!bdr_.on)", out_body)
        cands_body = _extract_method(self.text, r"int EngineGemma4::bdraft_cands\s*\([^)]*\)\s*\{")
        self.assertIn("if (!bdr_.on)", cands_body)


class TestCApiMsGateAndNullHandleGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = SRC_DIR / "c_api.cpp"
        if not p.is_file():
            raise unittest.SkipTest("src/c_api.cpp not found")
        cls.text = p.read_text(encoding="utf-8")
        cls.bodies = {name: body for name, _, body in _c_api_functions(cls.text)}

    def test_all_single_stream_entries_call_ms_gate(self):
        checked, missing, unexpected = _find_missing_ms_gate(self.text)
        self.assertGreaterEqual(checked, 45)
        self.assertEqual(missing, [], f"single-stream C API entries missing ms_gate(e): {missing}")
        self.assertEqual(unexpected, [], f"ms_* C API entries must not call ms_gate(e): {unexpected}")

        for critical in (
            "yskn_logits",
            "yskn_commit",
            "yskn_hidden_rows",
            "yskn_logits_rows",
            "yskn_set_opt",
            "yskn_capture_rows",
            "yskn_state_hash",
            "yskn_layer_hash",
            "yskn_hist_dump",
            "yskn_bdraft_ring",
        ):
            self.assertIn("ms_gate(e)", self.bodies[critical], critical)

    def test_null_engine_handle_is_guarded(self):
        on_gpu_body = _extract_method(self.text, r"static void on_gpu\s*\([^)]*\)\s*\{")
        self.assertIn('if (!e) throw std::runtime_error("yskn: null engine handle");', on_gpu_body)

        ms_gate_body = _extract_method(self.text, r"static void ms_gate\s*\([^)]*\)\s*\{")
        self.assertIn("if (e && e->q)", ms_gate_body)

        for fn in NO_CUDA_HANDLE_FNS:
            self.assertIn("!e", self.bodies[fn], fn)
        self.assertIn("if (!e) return 0u;", self.bodies["yskn_xsum_nonfinite"])

    def test_checker_catches_missing_ms_gate(self):
        broken = self.text.replace(
            'extern "C" int yskn_commit(yskn_engine* e, int n_accept) { YSKN_TRY(YSKN_NO_INK2("commit") ms_gate(e);',
            'extern "C" int yskn_commit(yskn_engine* e, int n_accept) { YSKN_TRY(YSKN_NO_INK2("commit")',
            1,
        )
        _, missing, _ = _find_missing_ms_gate(broken)
        self.assertEqual(missing, ["yskn_commit"])


if __name__ == "__main__":
    unittest.main()
