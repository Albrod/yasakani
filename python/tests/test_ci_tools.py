# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for ``tools/ci/run_ci.py`` and repository CI/contributor docs."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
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


if __name__ == "__main__":
    unittest.main()
