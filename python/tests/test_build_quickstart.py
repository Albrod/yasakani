# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit tests for ``tools/build_quickstart.py`` and generated quickstart standalone integrity."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILDER_PATH = REPO_ROOT / "tools" / "build_quickstart.py"
QS_PATH = REPO_ROOT / "quickstart" / "quickstart.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("yasakani_build_qs_test", str(BUILDER_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy_minimal_repo(dst: Path) -> None:
    """Copy only the files required by ``tools/build_quickstart.py`` into an isolated temp directory."""
    shutil.copy2(REPO_ROOT / "LICENSE", dst / "LICENSE")
    shutil.copytree(REPO_ROOT / "quickstart", dst / "quickstart", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO_ROOT / "quickstart_src", dst / "quickstart_src", ignore=shutil.ignore_patterns("__pycache__"))
    py_pkg = dst / "python" / "yasakani"
    py_pkg.mkdir(parents=True)
    (py_pkg / "__init__.py").write_text("", encoding="utf-8")
    for fname in ("models_catalog.json", "models_catalog.py", "harness_runtime.py", "qwen4_pack.py", "inkling2.py"):
        shutil.copy2(REPO_ROOT / "python" / "yasakani" / fname, py_pkg / fname)


class BuildQuickstartCliTests(unittest.TestCase):
    def test_cli_check_exit_0_and_json_report(self):
        r = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(BUILDER_PATH), "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(r.returncode, 0, r.stdout + "\n" + r.stderr)
        self.assertIn("[build_quickstart --check] OK", r.stdout)

        r_json = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(BUILDER_PATH), "--check", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(r_json.returncode, 0, r_json.stderr)
        data = json.loads(r_json.stdout)
        self.assertTrue(data["ok"])
        self.assertTrue(data["checks"]["start_files_contract"])
        self.assertTrue(data["checks"]["deterministic"])
        self.assertTrue(data["checks"]["cleanroom_ok"])
        self.assertTrue(data["checks"]["on_disk_parity"]["quickstart.py"])
        self.assertTrue(data["checks"]["on_disk_parity"]["chat.html"])
        self.assertLessEqual(data["outputs"]["quickstart.py"]["size_bytes"], 4 << 20)
        self.assertLessEqual(data["outputs"]["chat.html"]["size_bytes"], 4 << 20)
        self.assertLessEqual(data["checks"]["sizes"]["zip_estimate_bytes"], 16 << 20)

    def test_deterministic_two_writes_and_invariant_failure_detection(self):
        builder = _load_builder()
        with tempfile.TemporaryDirectory(prefix="yskn_bq_iso_") as td:
            tmp_repo = Path(td)
            _copy_minimal_repo(tmp_repo)

            rep1 = builder.write_all(tmp_repo)
            self.assertTrue(rep1["ok"], rep1["errors"])
            sha_py_1 = (tmp_repo / "quickstart" / "quickstart.py").read_bytes()
            sha_html_1 = (tmp_repo / "quickstart" / "chat.html").read_bytes()

            rep2 = builder.write_all(tmp_repo)
            self.assertTrue(rep2["ok"], rep2["errors"])
            self.assertEqual(rep1["outputs"]["quickstart.py"]["sha256"], rep2["outputs"]["quickstart.py"]["sha256"])
            self.assertEqual(rep1["outputs"]["chat.html"]["sha256"], rep2["outputs"]["chat.html"]["sha256"])
            self.assertEqual((tmp_repo / "quickstart" / "quickstart.py").read_bytes(), sha_py_1)
            self.assertEqual((tmp_repo / "quickstart" / "chat.html").read_bytes(), sha_html_1)

            # 1. Drift detection: mutating quickstart.py breaks --check
            (tmp_repo / "quickstart" / "quickstart.py").write_bytes(sha_py_1 + b"\n# drift\n")
            rep_drift = builder.check_all(tmp_repo)
            self.assertFalse(rep_drift["ok"])
            self.assertTrue(any("drift detected" in e for e in rep_drift["errors"]))
            (tmp_repo / "quickstart" / "quickstart.py").write_bytes(sha_py_1)

            # 1b. Single-line ENGINE_SHA256 64-hex stamp (release.py build --stamp) stays compatible
            import re as _re
            stamped = _re.sub(
                rb'^ENGINE_SHA256 = "[0-9a-f]{64}"(?=\r?$)',
                b'ENGINE_SHA256 = "' + b"a" * 64 + b'"',
                sha_py_1,
                count=1,
                flags=_re.M,
            )
            self.assertNotEqual(stamped, sha_py_1)
            (tmp_repo / "quickstart" / "quickstart.py").write_bytes(stamped)
            rep_stamp = builder.check_all(tmp_repo)
            self.assertTrue(rep_stamp["ok"], rep_stamp["errors"])
            (tmp_repo / "quickstart" / "quickstart.py").write_bytes(sha_py_1)

            # 2. Extra file in quickstart/ breaks START_FILES 6-file contract
            extra = tmp_repo / "quickstart" / "stray.txt"
            extra.write_text("oops", encoding="utf-8")
            rep_extra = builder.check_all(tmp_repo)
            self.assertFalse(rep_extra["ok"])
            self.assertFalse(rep_extra["checks"]["start_files_contract"])
            extra.unlink()

            # 3. Forbidden HTML pattern (CDN <link>) fails check
            tpl_p = tmp_repo / "quickstart_src" / "web" / "template.html"
            orig_tpl = tpl_p.read_text(encoding="utf-8")
            tpl_p.write_text(
                orig_tpl.replace("</head>", '<link rel="stylesheet" href="https://cdn.example/x.css"></head>'),
                encoding="utf-8",
            )
            rep_cdn = builder.verify_all(tmp_repo, check_on_disk_parity=False)
            self.assertFalse(rep_cdn["ok"])
            self.assertTrue(any("external <link>" in e for e in rep_cdn["errors"]))
            tpl_p.write_text(orig_tpl, encoding="utf-8")


class StandalonePreVenvQuickstartTests(unittest.TestCase):
    def test_generated_quickstart_runs_standalone_without_yasakani_package(self):
        # Block all `yasakani` imports to simulate fresh pre-venv standalone execution.
        blocked = {k: None for k in list(sys.modules) if k == "yasakani" or k.startswith("yasakani.")}
        blocked["yasakani"] = None
        blocked["yasakani.harness_runtime"] = None
        blocked["yasakani.qwen4_pack"] = None
        with mock.patch.dict(sys.modules, blocked):
            spec = importlib.util.spec_from_file_location("yasakani_qs_standalone_test", str(QS_PATH))
            assert spec is not None and spec.loader is not None
            qs = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(qs)

            # Embedded fallback modules loaded seamlessly with zero drift
            self.assertEqual(qs._hr.__name__, "_yasakani_embedded_harness_runtime")
            self.assertEqual(qs._qp.__name__, "_yasakani_embedded_qwen4_pack")
            self.assertEqual(qs.MAX_BODY, 64 << 20)
            self.assertTrue(hasattr(qs, "InstallerPipeline"))
            self.assertTrue(hasattr(qs, "ConsoleInstallSink"))
            self.assertTrue(hasattr(qs, "WebInstallSink"))

            # Linux 16 GB 24 MiB extra margin applied on POSIX, 0 on Windows
            self.assertEqual(qs.QWEN4_LINUX_16GB_EXTRA_MARGIN_MIB, 24)
            # Pick a free_mib right on the 64K boundary for p3_lnord3 (16 GB) so +24 MiB shifts tier down
            # fixed_win = 14.59*1024 + 61.55 + 11.8 + 410 + 64 = 15487.51 MiB; 65536*5760/1048576 = 360.0 MiB -> 15847.51
            ctx_win = qs.estimate_qwen4_context(15855, "p3_lnord3", total_mib=16384, os_name="nt")
            ctx_lin = qs.estimate_qwen4_context(15855, "p3_lnord3", total_mib=16384, os_name="posix")
            self.assertEqual(ctx_win, 65536)
            self.assertEqual(ctx_lin, 32768)

            # ROCm Linux sysfs fallback works without rocm-smi or amd-smi
            with tempfile.TemporaryDirectory(prefix="yskn_drm_sysfs_") as td:
                dev = Path(td) / "card0" / "device"
                dev.mkdir(parents=True)
                (dev / "vendor").write_text("0x1002\n", encoding="utf-8")
                (dev / "device").write_text("0x7550\n", encoding="utf-8")
                (dev / "mem_info_vram_total").write_text(str(32768 * (1 << 20)) + "\n", encoding="utf-8")
                (dev / "mem_info_vram_used").write_text(str(512 * (1 << 20)) + "\n", encoding="utf-8")
                (dev / "uevent").write_text("DRIVER=amdgpu\nPCI_ID=1002:7550\n", encoding="utf-8")
                env = {
                    "YASAKANI_NVIDIA_SMI": "none",
                    "YASAKANI_ROCM_SMI": "none",
                    "YASAKANI_AMD_SMI": "none",
                    "YASAKANI_ROCM_SYSFS": td,
                }
                gpus = qs.query_gpus(environ=env)
                self.assertEqual(len(gpus), 1)
                self.assertEqual(gpus[0]["name"], "AMD Radeon AI PRO R9700")
                self.assertEqual(gpus[0]["rocm_arch"], "gfx1201")
                self.assertEqual(gpus[0]["total"], 32768)
                self.assertEqual(gpus[0]["used"], 512)
                self.assertEqual(gpus[0]["driver"], "ROCm")


if __name__ == "__main__":
    unittest.main()
