# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for ``tools/ci/run_ci.py`` and repository CI/contributor docs."""
from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_CI_PATH = REPO_ROOT / "tools" / "ci" / "run_ci.py"


def _load_run_ci():
    spec = importlib.util.spec_from_file_location("yskn_run_ci_mod", str(RUN_CI_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["ROCR_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


class TestCiTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ci = _load_run_ci()

    def test_cli_abi_only_passes(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(RUN_CI_PATH), "--abi-only"],
            cwd=str(REPO_ROOT),
            env=_cpu_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
        self.assertIn("RESULT: PASS", proc.stdout)
        self.assertIn("[abi]", proc.stdout)

    def test_cli_abi_only_json_schema(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(RUN_CI_PATH), "--abi-only", "--json"],
            cwd=str(REPO_ROOT),
            env=_cpu_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + "\n" + proc.stderr)
        data = json.loads(proc.stdout)
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "abi-only")
        self.assertTrue(data["cpu_only"])
        abi = data["checks"]["abi_parity"]
        self.assertTrue(abi["ok"], msg=abi.get("issues"))
        self.assertEqual(abi["issues"], [])
        self.assertGreaterEqual(abi["qwen4"]["header_exports"], 31)
        self.assertEqual(abi["qwen4"]["header_exports"], abi["qwen4"]["python_bindings"])
        self.assertEqual(abi["qwen4"]["header_exports"], abi["qwen4"]["cpp_definitions"])
        self.assertGreaterEqual(abi["yskn"]["python_bindings"], 40)

    def test_version_consistency_real_and_mismatch(self) -> None:
        res = self.ci.check_version_consistency(REPO_ROOT)
        self.assertTrue(res["ok"], msg=res["issues"])
        self.assertIsNotNone(res["package_version"])
        self.assertEqual(res["package_version"], res["quickstart_version"])

        with tempfile.TemporaryDirectory(prefix="yskn_ver_test_") as td:
            root = Path(td)
            (root / "python" / "yasakani").mkdir(parents=True)
            (root / "quickstart").mkdir(parents=True)
            (root / "python" / "yasakani" / "__init__.py").write_text('__version__ = "1.2.3"\n', encoding="utf-8")
            (root / "quickstart" / "quickstart.py").write_text('QS_VERSION = "1.2.4"\n', encoding="utf-8")
            bad = self.ci.check_version_consistency(root)
            self.assertFalse(bad["ok"])
            self.assertTrue(any("mismatch" in msg for msg in bad["issues"]))

    def test_syntax_check_real_and_error_without_pycache(self) -> None:
        res = self.ci.check_syntax(REPO_ROOT)
        self.assertTrue(res["ok"], msg=res["errors"])
        self.assertGreater(res["files_checked"], 50)
        self.assertEqual(res["skipped_optional_dirs"], [])

        with tempfile.TemporaryDirectory(prefix="yskn_syn_test_") as td:
            root = Path(td)
            (root / "pkg").mkdir()
            (root / "pkg" / "good.py").write_text("x = 1 + 2\n", encoding="utf-8")
            ok_res = self.ci.check_syntax(root, dirs=("pkg",))
            self.assertTrue(ok_res["ok"])
            self.assertEqual(ok_res["files_checked"], 1)
            self.assertFalse((root / "pkg" / "__pycache__").exists())

            (root / "pkg" / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
            bad_res = self.ci.check_syntax(root, dirs=("pkg",))
            self.assertFalse(bad_res["ok"])
            self.assertEqual(len(bad_res["errors"]), 1)
            self.assertEqual(bad_res["errors"][0]["file"], "pkg/broken.py")

    def test_abi_parity_detects_missing_extra_argc_and_struct_drift(self) -> None:
        def _make_fake_repo(root: Path, *, q4_hdr: str, q4_py: str, yskn_hdr: str, yskn_py: str, yskn_cpp: str) -> None:
            (root / "include").mkdir(parents=True, exist_ok=True)
            (root / "python" / "yasakani").mkdir(parents=True, exist_ok=True)
            (root / "src").mkdir(parents=True, exist_ok=True)
            (root / "include" / "yskn_qwen4_abi.h").write_text(q4_hdr, encoding="utf-8")
            (root / "python" / "yasakani" / "qwen4_native.py").write_text(q4_py, encoding="utf-8")
            (root / "include" / "yskn_abi.h").write_text(yskn_hdr, encoding="utf-8")
            (root / "python" / "yasakani" / "_native.py").write_text(yskn_py, encoding="utf-8")
            (root / "src" / "c_api.cpp").write_text(yskn_cpp, encoding="utf-8")

        base_q4_hdr = textwrap.dedent("""\
            typedef struct yskn_q4_create_params { uint32_t struct_size; int32_t flags; } yskn_q4_create_params;
            typedef struct yskn_q4_layer_checksum { int32_t layer; float rms; } yskn_q4_layer_checksum;
            typedef struct yskn_q4_draft_out { int32_t n_tokens; } yskn_q4_draft_out;
            typedef struct yskn_q4_info { uint32_t struct_size; } yskn_q4_info;
            YSKN_Q4_API int32_t yskn_q4_reset(yskn_q4_engine* e);
            YSKN_Q4_API int32_t yskn_q4_step(yskn_q4_engine* e, int32_t tok_id);
        """)
        base_q4_py = textwrap.dedent("""\
            import ctypes as C
            P = C.c_void_p
            I32 = C.c_int32
            class Qwen4CreateParams(C.Structure):
                _fields_ = [("struct_size", C.c_uint32), ("flags", C.c_int32)]
            class Qwen4LayerChecksum(C.Structure):
                _fields_ = [("layer", C.c_int32), ("rms", C.c_float)]
            class Qwen4DraftOut(C.Structure):
                _fields_ = [("n_tokens", C.c_int32)]
            class Qwen4Info(C.Structure):
                _fields_ = [("struct_size", C.c_uint32)]
            REQUIRED_SIGNATURES = {
                "yskn_q4_reset": ([P], I32),
                "yskn_q4_step": ([P, I32], I32),
            }
        """)
        base_yskn_hdr = "YSKN_API int yskn_reset(yskn_engine* e);\n"
        base_yskn_cpp = 'extern "C" YSKN_API int yskn_reset(yskn_engine* e) { return 0; }\n'
        base_yskn_py = textwrap.dedent("""\
            import ctypes as C
            P = C.c_void_p
            I = C.c_int
            SIGNATURES = {"yskn_reset": ([P], I)}
        """)

        with tempfile.TemporaryDirectory(prefix="yskn_abi_test_") as td:
            root = Path(td)
            # Clean match passes
            _make_fake_repo(root, q4_hdr=base_q4_hdr, q4_py=base_q4_py,
                            yskn_hdr=base_yskn_hdr, yskn_py=base_yskn_py, yskn_cpp=base_yskn_cpp)
            res = self.ci.check_abi_parity(root)
            self.assertTrue(res["ok"], msg=res["issues"])

            # Wrong argc + extra symbol + struct field drift + missing yskn export are all caught
            bad_q4_py = base_q4_py.replace(
                '"yskn_q4_step": ([P, I32], I32),',
                '"yskn_q4_step": ([P], I32), "yskn_q4_ghost": ([P], I32),',
            ).replace('("flags", C.c_int32)', '("wrong_field", C.c_int32)')
            bad_yskn_py = base_yskn_py.replace(
                'SIGNATURES = {"yskn_reset": ([P], I)}',
                'SIGNATURES = {"yskn_reset": ([P], I), "yskn_missing": ([P], I)}',
            )
            _make_fake_repo(root, q4_hdr=base_q4_hdr, q4_py=bad_q4_py,
                            yskn_hdr=base_yskn_hdr, yskn_py=bad_yskn_py, yskn_cpp=base_yskn_cpp)
            bad = self.ci.check_abi_parity(root)
            self.assertFalse(bad["ok"])
            joined = "\n".join(bad["issues"])
            self.assertIn("argc mismatch for yskn_q4_step", joined)
            self.assertIn("yskn_q4_ghost", joined)
            self.assertIn("struct mismatch yskn_q4_create_params", joined)
            self.assertIn("yskn_missing", joined)

    def test_unittest_runner_counts_and_exit_status(self) -> None:
        with tempfile.TemporaryDirectory(prefix="yskn_ut_test_") as td:
            root = Path(td)
            (root / "python").mkdir()
            tdir = root / "python" / "tests"
            tdir.mkdir()
            (tdir / "test_pass.py").write_text(
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_ok(self): self.assertEqual(2 + 2, 4)\n"
                "    @unittest.skip('demo')\n"
                "    def test_sk(self): pass\n",
                encoding="utf-8",
            )
            ok = self.ci.run_unit_tests(root, json_mode=True, tests_dir=tdir)
            self.assertTrue(ok["ok"])
            self.assertEqual(ok["passed"], 1)
            self.assertEqual(ok["skipped"], 1)
            self.assertEqual(ok["failed"], 0)
            self.assertEqual(ok["errors"], 0)

            (tdir / "test_fail.py").write_text(
                "import unittest\n"
                "class T2(unittest.TestCase):\n"
                "    def test_bad(self): self.assertEqual(1, 2)\n",
                encoding="utf-8",
            )
            bad = self.ci.run_unit_tests(root, json_mode=True, tests_dir=tdir)
            self.assertFalse(bad["ok"])
            self.assertEqual(bad["passed"], 1)
            self.assertEqual(bad["skipped"], 1)
            self.assertEqual(bad["failed"], 1)

    def test_ci_workflow_blueprint_and_oauth_guard(self) -> None:
        wf = REPO_ROOT / "docs" / "ci" / "github_actions_ci.yml"
        self.assertTrue(wf.is_file(), msg="docs/ci/github_actions_ci.yml must exist")
        text = wf.read_text(encoding="utf-8")
        self.assertIn("gh auth refresh -s workflow", text)
        self.assertIn("git mv docs/ci/github_actions_ci.yml .github/workflows/ci.yml", text)
        self.assertIn("ubuntu-latest", text)
        self.assertIn("windows-latest", text)
        self.assertIn("tools/ci/run_ci.py --full", text)
        self.assertIn('CUDA_VISIBLE_DEVICES: ""', text)

        # Ensure no workflow file was committed directly under .github/workflows/
        gh_wf_dir = REPO_ROOT / ".github" / "workflows"
        if gh_wf_dir.is_dir():
            ymls = list(gh_wf_dir.glob("*.yml")) + list(gh_wf_dir.glob("*.yaml"))
            self.assertEqual(ymls, [], msg=f"unexpected workflow files in .github/workflows: {ymls}")

    def test_contributor_docs_and_pr_template_exist(self) -> None:
        pr_tpl = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
        arch_doc = REPO_ROOT / "docs" / "ARCHITECTURE.md"
        contrib = REPO_ROOT / "CONTRIBUTING.md"

        self.assertTrue(pr_tpl.is_file())
        self.assertTrue(arch_doc.is_file())
        self.assertTrue(contrib.is_file())

        self.assertIn("tools/ci/run_ci.py", pr_tpl.read_text(encoding="utf-8"))
        self.assertIn("tools/ci/run_ci.py", arch_doc.read_text(encoding="utf-8"))
        self.assertIn("docs/ARCHITECTURE.md", contrib.read_text(encoding="utf-8"))
        self.assertIn("tools/ci/run_ci.py", contrib.read_text(encoding="utf-8"))

    def test_syntax_dirs_includes_convert_harness_tools_without_duplicates(self) -> None:
        self.assertIn("tools/convert", self.ci.SYNTAX_DIRS)
        self.assertIn("harness/harness_files", self.ci.SYNTAX_DIRS)
        self.assertIn("tools", self.ci.SYNTAX_DIRS)
        self.assertIn("quickstart_src/py", self.ci.OPTIONAL_SYNTAX_DIRS)

        with tempfile.TemporaryDirectory(prefix="yskn_syn_exp_") as td:
            root = Path(td)
            (root / "tools").mkdir()
            (root / "tools" / "ci").mkdir()
            (root / "tools" / "convert").mkdir()
            (root / "harness" / "harness_files").mkdir(parents=True)
            (root / "tools" / "top.py").write_text("X = 1\n", encoding="utf-8")
            (root / "tools" / "ci" / "ci_tool.py").write_text("Y = 2\n", encoding="utf-8")
            (root / "tools" / "convert" / "conv.py").write_text("Z = 3\n", encoding="utf-8")
            (root / "harness" / "harness_files" / "harness.py").write_text("H = 4\n", encoding="utf-8")

            # Optional dir quickstart_src/py is absent and must be skipped cleanly; tools/ci & tools/convert scanned once.
            dirs = ("tools", "tools/ci", "tools/convert", "harness/harness_files", "quickstart_src/py")
            res = self.ci.check_syntax(root, dirs=dirs)
            self.assertTrue(res["ok"], msg=res["errors"])
            self.assertEqual(res["files_checked"], 4)
            self.assertEqual(res["skipped_optional_dirs"], ["quickstart_src/py"])

            # Breaking a file inside tools/convert is immediately caught.
            (root / "tools" / "convert" / "conv.py").write_text("def broken(:\n", encoding="utf-8")
            bad = self.ci.check_syntax(root, dirs=dirs)
            self.assertFalse(bad["ok"])
            self.assertEqual(len(bad["errors"]), 1)
            self.assertEqual(bad["errors"][0]["file"], "tools/convert/conv.py")

    def test_ink2_abi_parity_real_and_drift_detection(self) -> None:
        real = self.ci.check_ink2_abi_parity(REPO_ROOT)
        self.assertTrue(real["ok"], msg=real["issues"])
        self.assertEqual(real["issues"], [])
        self.assertEqual(real["main"]["header_exports"], real["main"]["python_bindings"])
        self.assertEqual(real["main"]["header_exports"], real["main"]["cpp_definitions"])
        self.assertGreaterEqual(real["main"]["header_exports"], 49)
        self.assertEqual(real["main"]["structs_checked"], 2)
        self.assertEqual(real["drafter"]["header_exports"], real["drafter"]["python_bindings"])
        self.assertEqual(real["drafter"]["header_exports"], real["drafter"]["cpp_definitions"])
        self.assertGreaterEqual(real["drafter"]["header_exports"], 16)
        self.assertEqual(real["drafter"]["structs_checked"], 1)

        def _write_fake_ink2(
            root: Path,
            *,
            api_h: str,
            vis_h: str,
            eng_cpp: str,
            nat_py: str,
            dr_h: str,
            dr_inc: str,
            dr_py: str,
        ) -> None:
            (root / "src" / "inkling2").mkdir(parents=True, exist_ok=True)
            (root / "python" / "yasakani").mkdir(parents=True, exist_ok=True)
            (root / "src" / "inkling2" / "ink2_api.h").write_text(api_h, encoding="utf-8")
            (root / "src" / "inkling2" / "ink2_vision_api.h").write_text(vis_h, encoding="utf-8")
            (root / "src" / "inkling2" / "ink2_engine.cpp").write_text(eng_cpp, encoding="utf-8")
            (root / "python" / "yasakani" / "_ink2_native.py").write_text(nat_py, encoding="utf-8")
            (root / "src" / "inkling2" / "ink2_drafter_api.h").write_text(dr_h, encoding="utf-8")
            (root / "src" / "inkling2" / "ink2_drafter.inc").write_text(dr_inc, encoding="utf-8")
            (root / "python" / "yasakani" / "_ink2_drafter_native.py").write_text(dr_py, encoding="utf-8")

        base_api_h = textwrap.dedent("""\
            typedef struct Ink2Config {
                int vocab, hidden;
                float eps;
                int sliding[64];
            } Ink2Config;
            INK2_API const char* ink2_build_info(void);
            INK2_API int ink2_set_tensor(void* h, const char* name, const void* data, long long nbytes);
        """)
        base_vis_h = textwrap.dedent("""\
            typedef struct Ink2VisionConfig {
                int hidden, layers;
                float eps;
            } Ink2VisionConfig;
            INK2_API int ink2_vision_create(void* h, const Ink2VisionConfig* c);
            INK2_API int ink2_vision_unload(void* h);
        """)
        base_eng_cpp = textwrap.dedent("""\
            INK2_API const char* ink2_build_info(void) { return "ok"; }
            INK2_API int ink2_set_tensor(void* h, const char* name, const void* data, long long nbytes) { return 0; }
            INK2_API int ink2_vision_create(void* h, const Ink2VisionConfig* c) { return 0; }
            INK2_API int ink2_vision_unload(void* h) { return 0; }
        """)
        base_nat_py = textwrap.dedent("""\
            import ctypes
            class Ink2Config(ctypes.Structure):
                _fields_ = (
                    [(n, ctypes.c_int) for n in ("vocab", "hidden")]
                    + [("eps", ctypes.c_float), ("sliding", ctypes.c_int * 64)]
                )
            class Ink2VisionConfig(ctypes.Structure):
                _fields_ = [(n, ctypes.c_int) for n in ("hidden", "layers")] + [("eps", ctypes.c_float)]
            def open_dll(lib):
                vp, ci, cll = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
                lib.ink2_build_info.restype = ctypes.c_char_p
                lib.ink2_set_tensor.argtypes = [vp, ctypes.c_char_p, vp, cll]
                for name, args in (
                    ("ink2_vision_create", [vp, ctypes.POINTER(Ink2VisionConfig)]),
                    ("ink2_vision_unload", [vp]),
                ):
                    f = getattr(lib, name)
                    f.argtypes = args
                    f.restype = ci
        """)
        base_dr_h = textwrap.dedent("""\
            typedef struct Ink2DraftConfig {
                int hidden;
                int local[8];
                float eps;
            } Ink2DraftConfig;
            INK2_API int ink2_draft_abi(void);
            INK2_API long long ink2_draft_memory(void* h);
        """)
        base_dr_inc = textwrap.dedent("""\
            INK2_API int ink2_draft_abi(void) { return 2; }
            INK2_API long long ink2_draft_memory(void* h) { return 0; }
        """)
        base_dr_py = textwrap.dedent("""\
            import ctypes
            class Ink2DraftConfig(ctypes.Structure):
                _fields_ = [(n, ctypes.c_int) for n in ("hidden",)] + [("local", ctypes.c_int * 8), ("eps", ctypes.c_float)]
            def _bind(lib):
                vp, cll = ctypes.c_void_p, ctypes.c_longlong
                lib.ink2_draft_abi.argtypes = []
                lib.ink2_draft_memory.argtypes = [vp]
                lib.ink2_draft_memory.restype = cll
        """)

        with tempfile.TemporaryDirectory(prefix="yskn_ink2_abi_") as td:
            root = Path(td)
            _write_fake_ink2(
                root,
                api_h=base_api_h, vis_h=base_vis_h, eng_cpp=base_eng_cpp, nat_py=base_nat_py,
                dr_h=base_dr_h, dr_inc=base_dr_inc, dr_py=base_dr_py,
            )
            ok = self.ci.check_ink2_abi_parity(root)
            self.assertTrue(ok["ok"], msg=ok["issues"])

            # Mutate: loop-registered arg mismatch + list-comp struct drift + C++ missing def + drafter restype mismatch
            bad_nat_py = (
                base_nat_py
                .replace('("ink2_vision_unload", [vp])', '("ink2_vision_unload", [vp, ci])')
                .replace('("vocab", "hidden")', '("vocab", "wrong_field")')
                .replace("lib.ink2_set_tensor.argtypes = [vp, ctypes.c_char_p, vp, cll]",
                         "lib.ink2_set_tensor.argtypes = [vp, ctypes.c_char_p, vp, ci]")
            )
            bad_eng_cpp = base_eng_cpp.replace(
                "INK2_API int ink2_vision_unload(void* h) { return 0; }\n",
                "",
            )
            bad_dr_py = base_dr_py.replace("lib.ink2_draft_memory.restype = cll", "lib.ink2_draft_memory.restype = ctypes.c_int")
            _write_fake_ink2(
                root,
                api_h=base_api_h, vis_h=base_vis_h, eng_cpp=bad_eng_cpp, nat_py=bad_nat_py,
                dr_h=base_dr_h, dr_inc=base_dr_inc, dr_py=bad_dr_py,
            )
            bad = self.ci.check_ink2_abi_parity(root)
            self.assertFalse(bad["ok"])
            joined = "\n".join(bad["issues"])
            self.assertIn("argc mismatch for ink2_vision_unload", joined)
            self.assertIn("struct Ink2Config vs Ink2Config", joined)
            self.assertIn("arg[3] type mismatch for ink2_set_tensor", joined)
            self.assertIn("ink2_vision_unload declared", joined)
            self.assertIn("restype mismatch for ink2_draft_memory", joined)

    def test_cleanroom_terms_real_and_leak_detection(self) -> None:
        real = self.ci.check_cleanroom_terms(REPO_ROOT)
        self.assertTrue(real["ok"], msg=real["findings"])
        self.assertEqual(real["findings"], [])
        self.assertGreater(real["files_checked"], 100)

        with tempfile.TemporaryDirectory(prefix="yskn_cleanroom_") as td:
            root = Path(td)
            (root / "docs").mkdir()
            (root / "python" / "yasakani").mkdir(parents=True)
            # Legitimate references like #60 / pull/60 / #67 must NOT trigger false positives.
            (root / "README.md").write_text("See PR [#60](https://example.invalid/pull/60) and token #67.\n", encoding="utf-8")
            (root / "docs" / "clean.md").write_text("Normal public documentation.\n", encoding="utf-8")
            # Binary file with NUL byte must be skipped cleanly.
            (root / "docs" / "blob.dat").write_bytes(b"\x00\x01" + ("ka" + "sane").encode("ascii"))
            ok = self.ci.check_cleanroom_terms(root)
            self.assertTrue(ok["ok"], msg=ok["findings"])

            # Inject real leaks (assembled dynamically so this test stays clean).
            leak_tok = "ka" + "sane"
            coauth_tok = "Co-Authored-" + "By: bot"
            (root / "python" / "yasakani" / "leaky.py").write_text(f"# {leak_tok}\n# {coauth_tok}\n", encoding="utf-8")
            bad = self.ci.check_cleanroom_terms(root)
            self.assertFalse(bad["ok"])
            files_hit = {f["file"] for f in bad["findings"]}
            rules_hit = {f["rule"] for f in bad["findings"]}
            self.assertIn("python/yasakani/leaky.py", files_hit)
            self.assertIn("internal_repo", rules_hit)
            self.assertIn("trailer_coauthor", rules_hit)

            # Explicit exclude suppresses designated guard files cleanly.
            excl = self.ci.check_cleanroom_terms(root, exclude=("python/yasakani/leaky.py",))
            self.assertTrue(excl["ok"], msg=excl["findings"])

    def test_v2_abi_parity_optional_skip_and_active_validation(self) -> None:
        # Absent header in an empty repo -> clean SKIP; require=True -> FAIL
        with tempfile.TemporaryDirectory(prefix="yskn_v2_empty_") as empty_td:
            empty_root = Path(empty_td)
            skip_res = self.ci.check_v2_abi_parity(empty_root)
            self.assertTrue(skip_res["ok"])
            self.assertTrue(skip_res["skipped"])
            req_res = self.ci.check_v2_abi_parity(empty_root, require=True)
            self.assertFalse(req_res["ok"])
            self.assertFalse(req_res["skipped"])

        # Live repository ships include/yskn_v2_abi.h -> active PASS (0 issues)
        live_res = self.ci.check_v2_abi_parity(REPO_ROOT)
        self.assertTrue(live_res["ok"], msg=live_res["issues"])
        self.assertFalse(live_res["skipped"])
        self.assertEqual(live_res["issues"], [])
        self.assertEqual(live_res["abi_version_header"], 20000)
        self.assertEqual(live_res["abi_version_python"], 20000)
        self.assertGreaterEqual(live_res["header_exports"], 40)
        self.assertEqual(live_res["header_exports"], live_res["python_bindings"])
        self.assertEqual(live_res["header_exports"], live_res["cpp_definitions"])
        live_req = self.ci.check_v2_abi_parity(REPO_ROOT, require=True)
        self.assertTrue(live_req["ok"], msg=live_req["issues"])
        self.assertFalse(live_req["skipped"])
        self.assertEqual(live_req["issues"], [])

        with tempfile.TemporaryDirectory(prefix="yskn_v2_abi_") as td:
            root = Path(td)
            (root / "include").mkdir()
            (root / "python" / "yasakani").mkdir(parents=True)
            (root / "src" / "v2").mkdir(parents=True)

            (root / "include" / "yskn_v2_abi.h").write_text(
                textwrap.dedent("""\
                    #define YSKN_V2_ABI_VERSION 1
                    typedef struct yskn_v2_params {
                        uint32_t struct_size;
                        uint32_t abi_version;
                    } yskn_v2_params;
                    YSKN_V2_API int32_t yskn_v2_reset(void* handle);
                """),
                encoding="utf-8",
            )
            (root / "src" / "v2" / "v2_capi.cpp").write_text(
                'YSKN_V2_API int32_t yskn_v2_reset(void* handle) { return 0; }\n',
                encoding="utf-8",
            )
            py_ok = textwrap.dedent("""\
                import ctypes as C
                YSKN_V2_ABI_VERSION = 1
                class YsknV2Params(C.Structure):
                    _fields_ = [("struct_size", C.c_uint32), ("abi_version", C.c_uint32)]
                SIGNATURES = {"yskn_v2_reset": ([C.c_void_p], C.c_int32)}
            """)
            (root / "python" / "yasakani" / "_v2_native.py").write_text(py_ok, encoding="utf-8")

            ok = self.ci.check_v2_abi_parity(root)
            self.assertTrue(ok["ok"], msg=ok["issues"])
            self.assertFalse(ok["skipped"])
            self.assertEqual(ok["header_exports"], 1)
            self.assertEqual(ok["abi_version_header"], 1)

            # ABI version drift + struct field drift are caught immediately.
            (root / "python" / "yasakani" / "_v2_native.py").write_text(
                py_ok.replace("YSKN_V2_ABI_VERSION = 1", "YSKN_V2_ABI_VERSION = 2")
                .replace('"abi_version"', '"wrong_ver"'),
                encoding="utf-8",
            )
            bad = self.ci.check_v2_abi_parity(root)
            self.assertFalse(bad["ok"])
            joined = "\n".join(bad["issues"])
            self.assertIn("YSKN_V2_ABI_VERSION mismatch", joined)
            self.assertIn("struct yskn_v2_params vs YsknV2Params", joined)

    def test_engine_ms_unsupported_code_13_and_runtime_drop_page_cache(self) -> None:
        from unittest import mock
        from yasakani import engine as E
        from yasakani import runtime as R

        self.assertEqual(
            E.MS_UNSUPPORTED[13],
            "this model architecture does not support multi-stream passes yet",
        )
        info = E.MsInfo(
            unsupported=13, kv_format=16, kv5_bits=0, kv_bytes_per_position=0, slot_bytes=0,
            max_ctx=0, max_rows=0, max_slots=0, drafter=False, draft_head=False,
            slots_made=0, slots_bound=0, snapshot_bytes=0, snapshot_slots=0,
        )
        self.assertEqual(info.reason, "this model architecture does not support multi-stream passes yet")

        with tempfile.TemporaryDirectory(prefix="yskn_dpc_") as td:
            p = Path(td) / "weights.bin"
            p.write_bytes(b"abc123")
            # Safe no-op on missing file and default platform
            R.drop_page_cache(Path(td) / "missing.bin")
            R.drop_page_cache(p)

            # Simulated Arm64 Linux invokes posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)
            calls: list[tuple[int, int, int, int]] = []

            def fake_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
                calls.append((fd, offset, length, advice))

            with (
                mock.patch.object(R.sys, "platform", "linux"),
                mock.patch.object(R.platform, "machine", return_value="aarch64"),
                mock.patch.object(R.os, "posix_fadvise", fake_fadvise, create=True),
            ):
                R.drop_page_cache(p)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][1:3], (0, 0))

            # ModelPack.verify calls drop_page_cache on every verified file
            import hashlib
            sha = hashlib.sha256(b"abc123").hexdigest()
            pack = R.ModelPack(root=Path(td), weights=p, sha256={"weights.bin": sha})
            seen_paths: list[Path] = []
            with mock.patch.object(R, "drop_page_cache", side_effect=lambda fp: seen_paths.append(Path(fp))):
                res = pack.verify()
            self.assertEqual(res, {"weights.bin": True})
            self.assertEqual(seen_paths, [p])

    def test_quickstart_bundle_real_and_drift_detection(self) -> None:
        # 1. Live repo passes cleanly with 2/2 on-disk parity and zero errors.
        live = self.ci.check_quickstart_bundle(REPO_ROOT)
        self.assertTrue(live["ok"], msg=live["errors"])
        self.assertEqual(live["errors"], [])
        self.assertTrue(live["checks"]["start_files_contract"])
        self.assertTrue(live["checks"]["cleanroom_ok"])
        self.assertTrue(live["checks"]["deterministic"])
        self.assertEqual(live["checks"]["on_disk_parity"], {"chat.html": True, "quickstart.py": True})

        # Verify human report formatting includes [qs-bundle] PASS
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.ci._print_human_report(
                {
                    "ok": True,
                    "mode": "fast",
                    "python": "3.12",
                    "platform": sys.platform,
                    "seconds": 0.1,
                    "checks": {"quickstart_bundle": live},
                }
            )
        rendered = buf.getvalue()
        self.assertIn("[qs-bundle] PASS", rendered)
        self.assertIn("parity=2/2", rendered)

        # 2. Missing tools/build_quickstart.py fails cleanly.
        with tempfile.TemporaryDirectory(prefix="yskn_qsb_missing_") as empty_td:
            miss = self.ci.check_quickstart_bundle(Path(empty_td))
            self.assertFalse(miss["ok"])
            self.assertTrue(any("missing tools/build_quickstart.py" in e for e in miss["errors"]))

        # 3. Isolated temp mirror passes when synced, and fails when chat.html or quickstart.py drifts.
        with tempfile.TemporaryDirectory(prefix="yskn_qsb_drift_") as td:
            root = Path(td)
            shutil.copy2(REPO_ROOT / "LICENSE", root / "LICENSE")
            (root / "tools").mkdir()
            shutil.copy2(REPO_ROOT / "tools" / "build_quickstart.py", root / "tools" / "build_quickstart.py")
            shutil.copytree(REPO_ROOT / "quickstart", root / "quickstart", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(
                REPO_ROOT / "quickstart_src",
                root / "quickstart_src",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            py_pkg = root / "python" / "yasakani"
            py_pkg.mkdir(parents=True)
            (py_pkg / "__init__.py").write_text("", encoding="utf-8")
            for fname in ("models_catalog.json", "models_catalog.py", "harness_runtime.py", "qwen4_pack.py", "inkling2.py"):
                shutil.copy2(REPO_ROOT / "python" / "yasakani" / fname, py_pkg / fname)

            ok = self.ci.check_quickstart_bundle(root)
            self.assertTrue(ok["ok"], msg=ok["errors"])
            self.assertEqual(ok["checks"]["on_disk_parity"], {"chat.html": True, "quickstart.py": True})

            # Introduce drift in quickstart/chat.html -> must fail immediately.
            chat_html = root / "quickstart" / "chat.html"
            orig_html = chat_html.read_bytes()
            chat_html.write_bytes(orig_html + b"<!-- manual drift -->\n")
            bad_html = self.ci.check_quickstart_bundle(root)
            self.assertFalse(bad_html["ok"])
            self.assertFalse(bad_html["checks"]["on_disk_parity"]["chat.html"])
            self.assertTrue(any("drift detected" in e and "chat.html" in e for e in bad_html["errors"]))

            # Restore chat.html and introduce drift in quickstart/quickstart.py -> must fail immediately.
            chat_html.write_bytes(orig_html)
            qs_py = root / "quickstart" / "quickstart.py"
            qs_py.write_bytes(qs_py.read_bytes() + b"\n# manual drift\n")
            bad_py = self.ci.check_quickstart_bundle(root)
            self.assertFalse(bad_py["ok"])
            self.assertFalse(bad_py["checks"]["on_disk_parity"]["quickstart.py"])
            self.assertTrue(any("drift detected" in e and "quickstart.py" in e for e in bad_py["errors"]))


if __name__ == "__main__":
    unittest.main()
