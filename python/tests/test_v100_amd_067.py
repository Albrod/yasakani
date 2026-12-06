# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for v0.6.7 AMD ROCm HIP / V100 P0 fixes:
1. gpu.py offline Linux DRM sysfs fallback (/sys/class/drm/card*/device/).
2. inkling2.py AMD ROCm RDNA 3/4 --fast auto handling (without NVFP4 assumptions).
3. CMakeLists.txt ROCm 7 auto-detection, q4_core FMA, B5 arch/PDL macros, and -DYSKN_HIP_INK2=ON.
4. HIP compat headers (cuda_runtime.h __syncwarp fence, mma.h gfx12 layout, lnord_volta.cuh) & engine_gemma4.cpp occupancy guard.

Runs strictly on CPU (no GPU initialization, no network access).
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from tests import support  # noqa: F401
from yasakani import gpu as G
from yasakani import inkling2 as ink
from yasakani._native import YasakaniError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_card(root: Path, card_name: str, files: dict[str, str]) -> Path:
    dev = root / card_name / "device"
    dev.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (dev / k).write_text(v, encoding="utf-8")
    return dev


class TestGpuRocmSysfsFallback(unittest.TestCase):
    def test_sysfs_parses_amd_cards_and_skips_non_amd_and_connectors(self):
        with tempfile.TemporaryDirectory(prefix="yskn_drm_") as td:
            drm = Path(td)
            # Non-card entries must be ignored
            (drm / "card0-DP-1").mkdir()
            (drm / "renderD128").mkdir()
            (drm / "version").write_text("drm 1.1.0\n", encoding="utf-8")

            # card0: NVIDIA (0x10de) -> skipped
            _write_card(drm, "card0", {
                "vendor": "0x10de\n",
                "device": "0x2b85\n",
                "uevent": "DRIVER=nvidia\nPCI_ID=10DE:2B85\n",
            })
            # card1: AMD Radeon AI PRO R9700 32 GB (gfx1201) with product_name
            _write_card(drm, "card1", {
                "vendor": "0x1002\n",
                "device": "0x7551\n",
                "product_name": "AMD Radeon AI PRO R9700\n",
                "mem_info_vram_total": str(32 * (1 << 30)) + "\n",
                "mem_info_vram_used": str(512 * (1 << 20)) + "\n",
                "unique_id": "0xabcdef1234567890\n",
                "uevent": "DRIVER=amdgpu\nPCI_ID=1002:7551\nPCI_SLOT_NAME=0000:03:00.0\n",
            })
            # card2: Intel iGPU (0x8086) -> skipped
            _write_card(drm, "card2", {
                "vendor": "0x8086\n",
                "device": "0xa780\n",
                "uevent": "DRIVER=i915\nPCI_ID=8086:A780\n",
            })
            # card3: AMD Navi 31 (0x744c) WITHOUT product_name -> PCI ID fallback (gfx1100)
            _write_card(drm, "card3", {
                "vendor": "0x1002\n",
                "device": "0x744c\n",
                "mem_info_vram_total": str(24 * (1 << 30)) + "\n",
                "mem_info_vram_used": str(256 * (1 << 20)) + "\n",
                "uevent": "DRIVER=amdgpu\nPCI_ID=1002:744C\n",
            })
            # card4: Legacy non-amdgpu AMD display without mem_info_vram_total -> skipped
            _write_card(drm, "card4", {
                "vendor": "0x1002\n",
                "device": "0x1304\n",
                "uevent": "DRIVER=radeon\nPCI_ID=1002:1304\n",
            })

            gpus = G.query_rocm_sysfs(drm_root=str(drm))
            self.assertIsNotNone(gpus)
            self.assertEqual(len(gpus), 2)

            r9700, rx7900 = gpus
            self.assertEqual(r9700.index, 1)
            self.assertEqual(r9700.name, "AMD Radeon AI PRO R9700")
            self.assertEqual(r9700.total_mib, 32768)
            self.assertEqual(r9700.used_mib, 512)
            self.assertEqual(r9700.free_mib, 32768 - 512)
            self.assertEqual(r9700.rocm_arch, "gfx1201")
            self.assertTrue(r9700.is_rocm)
            self.assertEqual(r9700.backend, "rocm")
            self.assertEqual(r9700.uuid, "0xabcdef1234567890")

            self.assertEqual(rx7900.index, 3)
            self.assertEqual(rx7900.name, "AMD Radeon RX 7900 Series")
            self.assertEqual(rx7900.total_mib, 24576)
            self.assertEqual(rx7900.used_mib, 256)
            self.assertEqual(rx7900.rocm_arch, "gfx1100")
            self.assertTrue(rx7900.is_rocm)

    def test_sysfs_navi48_0x7550_distinguishes_16gb_and_32gb(self):
        with tempfile.TemporaryDirectory(prefix="yskn_drm_n48_") as td:
            drm = Path(td)
            _write_card(drm, "card0", {
                "vendor": "0x1002\n",
                "uevent": "DRIVER=amdgpu\nPCI_ID=1002:7550\n",
                "mem_info_vram_total": str(16 * (1 << 30)) + "\n",
                "mem_info_vram_used": str(128 * (1 << 20)) + "\n",
            })
            _write_card(drm, "card1", {
                "vendor": "0x1002\n",
                "device": "0x7550\n",
                "uevent": "DRIVER=amdgpu\n",
                "mem_info_vram_total": str(32 * (1 << 30)) + "\n",
                "mem_info_vram_used": str(256 * (1 << 20)) + "\n",
            })
            gpus = G.query_rocm_sysfs(drm_root=str(drm))
            self.assertEqual(len(gpus), 2)
            self.assertEqual((gpus[0].name, gpus[0].rocm_arch, gpus[0].total_mib), ("AMD Radeon RX 9070", "gfx1201", 16384))
            self.assertEqual((gpus[1].name, gpus[1].rocm_arch, gpus[1].total_mib), ("AMD Radeon AI PRO R9700", "gfx1201", 32768))

    def test_query_fallback_order_and_disable_flags(self):
        with tempfile.TemporaryDirectory(prefix="yskn_drm_fb_") as td:
            drm = Path(td)
            _write_card(drm, "card0", {
                "vendor": "0x1002\n",
                "device": "0x7551\n",
                "product_name": "AMD Radeon AI PRO R9700\n",
                "mem_info_vram_total": str(32 * (1 << 30)) + "\n",
                "mem_info_vram_used": str(384 * (1 << 20)) + "\n",
                "uevent": "DRIVER=amdgpu\nPCI_ID=1002:7551\n",
            })
            env = {
                "YASAKANI_NVIDIA_SMI": "none",
                "YASAKANI_ROCM_SMI": "none",
                "YASAKANI_AMD_SMI": "none",
                "YASAKANI_ROCM_SYSFS": str(drm),
            }
            gpus = G.query(env)
            self.assertIsNotNone(gpus)
            self.assertEqual(len(gpus), 1)
            self.assertEqual((gpus[0].name, gpus[0].rocm_arch, gpus[0].total_mib), ("AMD Radeon AI PRO R9700", "gfx1201", 32768))

            # Explicit disable returns None
            self.assertIsNone(G.query({
                "YASAKANI_NVIDIA_SMI": "none",
                "YASAKANI_ROCM_SMI": "none",
                "YASAKANI_AMD_SMI": "none",
                "YASAKANI_ROCM_SYSFS": "none",
            }))
            # YASAKANI_NVIDIA_SMI=none alone keeps test isolation
            self.assertIsNone(G.query({"YASAKANI_NVIDIA_SMI": "none"}))

    def test_gpu_module_has_no_network_imports(self):
        src = (REPO_ROOT / "python" / "yasakani" / "gpu.py").read_text(encoding="utf-8")
        for forbidden in ("urllib", "http.client", "socket", "urlopen", "create_connection"):
            self.assertNotIn(forbidden, src, forbidden)


class TestInkling2AmdFastAuto(unittest.TestCase):
    def test_fast_auto_caps_and_rocm_arches(self):
        # Preserve exact NVIDIA FAST_AUTO_CAPS contract
        self.assertEqual(ink.FAST_AUTO_CAPS, ((7, 0), (8, 6), (8, 9), (12, 0), (12, 1)))

        for arch in ("gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "GFX1201"):
            self.assertTrue(ink.is_fast_rocm_arch(arch), arch)
            self.assertTrue(ink.fast_expected("auto", None, rocm_arch=arch), arch)
            self.assertTrue(ink.fast_expected("auto", arch), arch)
            self.assertTrue(ink.fast_expected("on", None, rocm_arch=arch), arch)
            self.assertFalse(ink.fast_expected("off", None, rocm_arch=arch), arch)

        for arch in ("gfx942", "gfx90a", "gfx1030", "", None):
            self.assertFalse(ink.is_fast_rocm_arch(arch), arch)
            self.assertFalse(ink.fast_expected("auto", None, rocm_arch=arch), arch)

    def test_fast_choice_for_amd_never_enables_nvfp4(self):
        for arch in ("gfx1100", "gfx1201"):
            fast, nvfp4, note = ink.fast_choice("auto", None, True, True, "cuda", rocm_arch=arch)
            self.assertTrue(fast, arch)
            self.assertFalse(nvfp4, arch)
            self.assertIn(arch, note)
            self.assertIn("--fast off", note)
            self.assertLessEqual(len(note), 140)

            fast_off, nvfp4_off, _ = ink.fast_choice("off", None, True, True, "cuda", rocm_arch=arch)
            self.assertFalse(fast_off)
            self.assertFalse(nvfp4_off)

            fast_host, nvfp4_host, note_host = ink.fast_choice("auto", None, False, True, "host", rocm_arch=arch)
            self.assertFalse(fast_host)
            self.assertFalse(nvfp4_host)
            self.assertIn("host backend", note_host)

        # CDNA (Wave64) is safely left OFF in auto mode
        fast_cdna, nvfp4_cdna, note_cdna = ink.fast_choice("auto", None, False, True, "cuda", rocm_arch="gfx942")
        self.assertFalse(fast_cdna)
        self.assertFalse(nvfp4_cdna)
        self.assertIn("gfx942", note_cdna)
        self.assertLessEqual(len(note_cdna), 140)

        with self.assertRaises(YasakaniError):
            ink.fast_choice("on", None, False, False, "cuda", rocm_arch="gfx1201")

    def test_ink2_engine_auto_detects_amd_rdna4_without_nvfp4(self):
        class _FakeNative:
            def __init__(self):
                self.options = {}
                self.vocab = 16
                self.kw = {}

            def load(self, root, backend=None, max_positions=0, dll=None, weights=None, log=None, rollback=0,
                     max_rows=0, chunk=0, kv_rotg4=0, kv_hot=0):
                self.kw = dict(max_rows=max_rows, chunk=chunk, kv_rotg4=kv_rotg4, kv_hot=kv_hot)
                return self

            def set_option(self, name, value):
                self.options[name] = value

            def close(self):
                pass

        lib = SimpleNamespace(caps=16, ink2_fast_path=object(), ink2_build_info=lambda: b"ink2 engine, backends: host cuda")
        mod = SimpleNamespace(Ink2Native=_FakeNative, nvfp4_prompt=lambda _lib: 0)
        pk = SimpleNamespace(root=Path("unused"), weights_format="hf-safetensors", weights=SimpleNamespace(name="model.safetensors"))
        r9700 = G.GpuInfo(index=0, name="AMD Radeon AI PRO R9700", compute_cap=None, total_mib=32768, used_mib=256,
                          driver="ROCm", rocm_arch="gfx1201")
        det_obj = G.Detected(gpus=[r9700], candidates=[r9700], device=0, numbered=True)
        calls = []

        def fake_detect(device=0, environ=None, *a, **kw):
            calls.append(device)
            return det_obj

        with mock.patch.object(ink, "read_config", lambda root: {"text_config": {"num_hidden_layers": 24}}), \
             mock.patch.object(ink, "find_dll", lambda d: Path("libyskn_inkling2.so")), \
             mock.patch.object(ink, "find_binding", lambda d: Path("binding.py")), \
             mock.patch.object(ink, "load_binding", lambda p: mod), \
             mock.patch.object(ink, "open_library", lambda m, d: lib), \
             mock.patch.object(G, "detect", fake_detect), \
             mock.patch.dict(os.environ, {"YASAKANI_INK2_BACKEND": "", "YASAKANI_INK2_ROLLBACK": ""}):
            eng = ink.Ink2Engine(pk, 4096, fast="auto")

        self.assertEqual(calls, [0])
        self.assertTrue(eng.fast)
        self.assertFalse(eng.fast_nvfp4)
        self.assertEqual(eng.rocm_arch, "gfx1201")
        self.assertEqual(eng.native.kw["kv_rotg4"], 1)
        self.assertNotIn("nvfp4_prefill", eng.native.options)
        self.assertIn("ROCm gfx1201", eng.fast_note)


class TestCmakeAndHipSourceGuards(unittest.TestCase):
    def test_cmakelists_rocm_autodetect_q4_fma_b5_and_hip_ink2(self):
        cm = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        # 1. ROCm 7 auto-detection
        self.assertIn("ENV{ROCM_PATH}", cm)
        self.assertIn("rocm-sdk", cm)
        self.assertIn("path --root", cm)
        # 2. yskn keeps -ffp-contract=off, while q4_core HIP omits it
        m_yskn = re.search(r"set_source_files_properties\(\$\{YSKN_GPU_SRCS\}.*?\)", cm, re.S)
        m_q4 = re.search(r"set_source_files_properties\(\$\{YSKN_Q4_GPU_SRCS\}.*?\)", cm, re.S)
        self.assertIsNotNone(m_yskn)
        self.assertIsNotNone(m_q4)
        self.assertIn("-ffp-contract=off", m_yskn.group(0))
        self.assertNotIn("-ffp-contract=off", m_q4.group(0))
        # 3. B5 compile definitions
        self.assertIn('YSKN_Q4_COMPILED_ARCHS="${_yskn_q4_compiled_archs}"', cm)
        self.assertIn("YSKN_Q4_HAS_PDL=${_yskn_q4_has_pdl}", cm)
        self.assertIn("CMAKE_MATCH_1 GREATER_EQUAL 90", cm)
        # 4. Unified cuBLAS-free yskn_inkling2 target (CUDA/HIP/Host) and retired YSKN_WITH_INK2 guard
        self.assertIn("option(YSKN_BUILD_INK2", cm)
        self.assertIn("option(YSKN_HIP_INK2", cm)
        self.assertIn("option(YSKN_INK2_HOST_ONLY", cm)
        self.assertIn("add_library(yskn_inkling2 SHARED", cm)
        self.assertIn("YSKN_WITH_INK2 has been retired", cm)
        self.assertNotIn("CUDA::cublas", cm)
        # 5. YSKN_Q4_EMBED_PTX option (ON by default, gates compute_89 PTX)
        self.assertIn('option(YSKN_Q4_EMBED_PTX "Embed compute_89 forward-compatibility PTX in yskn_qwen4" ON)', cm)
        self.assertIn('if(YSKN_Q4_EMBED_PTX AND ("89" IN_LIST YSKN_Q4_CUDA_ARCHITECTURES', cm)

    def test_wsl2_ptxjit_preload_helper_and_silent_fallback(self):
        import ctypes as C
        from yasakani import _native as ynat
        from yasakani import qwen4_native as qnat

        self.assertIs(qnat.preload_wsl_ptxjit, ynat.preload_wsl_ptxjit)

        with tempfile.TemporaryDirectory(prefix="yskn_wsl_drv_") as td:
            drv = Path(td)
            old_inf = drv / "nv_dispi.inf_amd64_111111"
            new_inf = drv / "nv_dispi.inf_amd64_222222"
            old_inf.mkdir()
            new_inf.mkdir()
            old_so = old_inf / "libnvidia-ptxjitcompiler.so.1"
            new_so = new_inf / "libnvidia-ptxjitcompiler.so.1"
            old_so.write_bytes(b"ELF_OLD")
            new_so.write_bytes(b"ELF_NEW")
            os.utime(old_so, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
            os.utime(new_so, ns=(1_800_000_000_000_000_000, 1_800_000_000_000_000_000))

            seen = []

            def fake_loader(path_str, mode=0):
                seen.append((path_str, mode))
                return object()

            # Non-Linux platforms are no-op
            self.assertIsNone(ynat.preload_wsl_ptxjit(drivers_dir=drv, plat="win32", environ={}, loader=fake_loader))
            self.assertEqual(seen, [])

            # Missing /usr/lib/wsl/drivers is no-op
            self.assertIsNone(ynat.preload_wsl_ptxjit(drivers_dir=drv / "missing", plat="linux", environ={}, loader=fake_loader))
            self.assertEqual(seen, [])

            # Explicit env opt-out is no-op
            self.assertIsNone(
                ynat.preload_wsl_ptxjit(
                    drivers_dir=drv,
                    plat="linux",
                    environ={"YASAKANI_WSL_PRELOAD_PTXJIT": "0"},
                    loader=fake_loader,
                )
            )
            self.assertEqual(seen, [])

            # Normal WSL2 Linux picks newest nv_dispi.inf_* with RTLD_GLOBAL
            picked = ynat.preload_wsl_ptxjit(drivers_dir=drv, plat="linux", environ={}, loader=fake_loader)
            self.assertEqual(picked, str(new_so))
            self.assertEqual(seen, [(str(new_so), getattr(C, "RTLD_GLOBAL", 0))])

            # First candidate failing falls back to next; total failure stays silent (returns None)
            calls_fb = []

            def flaky_loader(path_str, mode=0):
                calls_fb.append(path_str)
                if path_str == str(new_so):
                    raise OSError("corrupt first candidate")
                return object()

            picked_fb = ynat.preload_wsl_ptxjit(drivers_dir=drv, plat="linux", environ={}, loader=flaky_loader)
            self.assertEqual(picked_fb, str(old_so))
            self.assertEqual(calls_fb, [str(new_so), str(old_so)])

            def always_fail(path_str, mode=0):
                raise OSError("dlopen failed")

            self.assertIsNone(ynat.preload_wsl_ptxjit(drivers_dir=drv, plat="linux", environ={}, loader=always_fail))

    def test_hip_syncwarp_mma_lnord_and_gemma4_occupancy_guards(self):
        rt = (REPO_ROOT / "src" / "hip" / "compat" / "cuda_runtime.h").read_text(encoding="utf-8")
        m_sw = re.search(r"void __syncwarp\(.*?\n\}", rt, re.S)
        self.assertIsNotNone(m_sw)
        self.assertIn('__builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup")', m_sw.group(0))
        self.assertIn("__builtin_amdgcn_wave_barrier()", m_sw.group(0))

        mma = (REPO_ROOT / "src" / "hip" / "compat" / "mma.h").read_text(encoding="utf-8")
        self.assertIn("defined(__gfx1200__) || defined(__gfx1201__)", mma)
        self.assertIn("8 * (lane >> 4)", mma)
        self.assertIn("reinterpret_cast<const yskn_half8_t*>(p)", mma)
        self.assertIn("reinterpret_cast<const yskn_bf16x8_t*>(p)", mma)
        self.assertIn("__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12", mma)
        self.assertIn("__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12", mma)
        self.assertNotIn("kb + 8", mma)

        lnord = (REPO_ROOT / "src" / "lnord_volta.cuh").read_text(encoding="utf-8")
        self.assertIn('__builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "workgroup")', lnord)
        self.assertIn("__syncwarp();", lnord)

        g4 = (REPO_ROOT / "src" / "engine_gemma4.cpp").read_text(encoding="utf-8")
        self.assertIn("cudaOccupancyMaxActiveBlocksPerMultiprocessor", g4)
        self.assertIn("g4_embed_ln1_a8_11_kernel", g4)
        self.assertIn("g4_post_attn_pre_mlp_a8_11_kernel", g4)
        self.assertIn("g4_post_mlp_next_ln_a8_11_kernel", g4)
        self.assertNotIn("(m_.sm_count * 5) / 11", g4)


if __name__ == "__main__":
    unittest.main()
