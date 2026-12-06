# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""CPU-only unit tests for Universal ResourcePlanner (resource_plan.py) and unified GPU/RAM planning."""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from tests.test_gpu import COMPACT, FASTEST, LIGHT, MAXQ, QUALITY, FakePack, det_of, smi_line
from yasakani import gpu as G
from yasakani import qwen4_gpu_plan as Q4
from yasakani import resource_plan as RP

REPO_ROOT = Path(__file__).resolve().parents[2]
V1_QUALITY_16GB_BYTES = 13_567_261_056   # 12.64 GiB (Issue #48)


class TestDeviceInfoAndSpark(unittest.TestCase):
    def test_device_info_properties_and_fast_auto_caps_include_spark(self):
        self.assertEqual(RP.FAST_AUTO_CAPS, ((7, 0), (8, 6), (8, 9), (12, 0), (12, 1)))
        self.assertEqual(G.FAST_AUTO_CAPS, ((7, 0), (8, 6), (8, 9), (12, 0), (12, 1)))

        v100 = RP.DeviceInfo(index=0, name="Tesla V100-SXM2-32GB", total_mib=32768, free_mib=32000, vendor="nvidia", cc=(7, 0))
        self.assertTrue(v100.is_volta)
        self.assertFalse(v100.is_spark)
        self.assertFalse(v100.is_amd)
        self.assertTrue(v100.supports_fast_auto)

        spark = RP.DeviceInfo(
            index=0,
            name="NVIDIA GB10",
            total_mib=131072,
            free_mib=110000,
            vendor="nvidia",
            cc=(12, 1),
            unified_memory=True,
        )
        self.assertTrue(spark.is_spark)
        self.assertFalse(spark.is_volta)
        self.assertFalse(spark.is_amd)
        self.assertTrue(spark.unified_memory)
        self.assertTrue(spark.supports_fast_auto)

        # Conversion from gpu.GpuInfo sets unified_memory=True automatically on Spark sm_121
        g_spark = G.GpuInfo(index=0, name="NVIDIA GB10", compute_cap=(12, 1), total_mib=131072, used_mib=4096)
        self.assertTrue(g_spark.is_spark)
        di_spark = RP.device_info_from_gpu_info(g_spark, machine="aarch64")
        assert di_spark is not None
        self.assertTrue(di_spark.is_spark)
        self.assertTrue(di_spark.unified_memory)
        self.assertTrue(di_spark.supports_fast_auto)

        # AMD RDNA 3/4 vs CDNA
        r9700 = RP.DeviceInfo(index=0, name="AMD Radeon AI PRO R9700", total_mib=32768, free_mib=32256, vendor="amd", gfx_arch="gfx1201")
        self.assertTrue(r9700.is_amd)
        self.assertTrue(r9700.supports_fast_auto)
        mi300 = RP.DeviceInfo(index=0, name="AMD Instinct MI300X", total_mib=196608, free_mib=190000, vendor="amd", gfx_arch="gfx942")
        self.assertTrue(mi300.is_amd)
        self.assertFalse(mi300.supports_fast_auto)

        # Unsupported NVIDIA caps (Turing 7.5, A100 8.0, H100 9.0)
        for cc in ((7, 5), (8, 0), (9, 0)):
            d = RP.DeviceInfo(index=0, name="GPU", total_mib=24576, free_mib=24000, vendor="nvidia", cc=cc)
            self.assertFalse(d.supports_fast_auto, cc)

    def test_spark_inkling2_fast_auto_enabled_in_resource_planner(self):
        spark = RP.DeviceInfo(
            index=0,
            name="NVIDIA GB10",
            total_mib=131072,
            free_mib=110000,
            vendor="nvidia",
            cc=(12, 1),
            unified_memory=True,
        )
        topo = RP.DeviceTopology(devices=(spark,), selected_ranks=(0,), host_ram=None, os_name="posix", machine="aarch64", source="nvidia-smi")
        planner = RP.ResourcePlanner()
        plan = planner.plan(
            RP.PlanRequest(family="inkling2", fast_mode="auto"),
            topo,
            weights_bytes=15_052_423_172,
            draft_bytes=209_688_040,
            model_max_ctx=32_768,
        )
        self.assertTrue(plan.fast_enabled)
        self.assertEqual(plan.max_ctx, 32_768)
        self.assertEqual(plan.kv_mode, "rotg4")


class TestVramBudgetFitFiveFamilyParity(unittest.TestCase):
    def test_qwen35_single_stream_parity_sweep(self):
        for sizes, tight in ((FASTEST, False), (QUALITY, False), (MAXQ, False), (LIGHT, True), (COMPACT, True)):
            over = G.overhead_mib(sizes[0], tight=tight)
            for lp in (1, 2, 3):
                kv_b = G.kv_bytes_per_token(tight, loop_passes=lp)
                for free in range(9000, 32001, 251):
                    # Direct formula reference
                    def _ref(files: int) -> int:
                        room = free - files / G.MIB - over - G.MARGIN_MIB
                        raw = max(0, int(room * G.MIB // kv_b))
                        return 262144 if raw >= 262144 else (raw // G.CONTEXT_STEP) * G.CONTEXT_STEP

                    ref_w = _ref(sizes[0] + sizes[1] + sizes[2])
                    if ref_w >= min(G.HEAD_OFF_BELOW, 262144):
                        ref_ans = (ref_w, False)
                    else:
                        ref_wo = _ref(sizes[0] + sizes[1])
                        ref_ans = (ref_wo, True) if ref_wo > ref_w else (ref_w, False)
                    self.assertEqual(G.choose(free, *sizes, 262144, tight=tight, loop_passes=lp), ref_ans, (sizes[0], tight, lp, free))

    def test_qwen35_parallel_parity_sweep(self):
        for sizes in (FASTEST, QUALITY):
            over = G.overhead_mib(sizes[0])
            for n in (2, 3, 4):
                for free in range(14000, 32001, 311):
                    def _ref_par(files: int) -> int:
                        room = free - files / G.MIB - over - G.MARGIN_MIB - n * G.SLOT_MIB
                        raw = max(0, int(room * G.MIB // ((n + 1) * G.KV5_BYTES_PER_TOKEN)))
                        return 262144 if raw >= 262144 else (raw // G.CONTEXT_STEP) * G.CONTEXT_STEP

                    ref_w = _ref_par(sum(sizes))
                    if ref_w >= min(G.HEAD_OFF_BELOW, 262144):
                        ref_ans = (ref_w, False)
                    else:
                        ref_wo = _ref_par(sizes[0] + sizes[1])
                        ref_ans = (ref_wo, True) if ref_wo > ref_w else (ref_w, False)
                    self.assertEqual(G.choose_parallel(free, *sizes, 262144, n), ref_ans, (sizes[0], n, free))

    def test_gemma4_parity_and_given_context_warning(self):
        files_b = 12_640_305_152 + 1_653_302_784
        for free in range(15000, 32001, 127):
            room = free - files_b / G.MIB - G.GEMMA4_OVERHEAD_MIB - G.MARGIN_MIB
            raw = max(0, int(room * G.MIB // G.GEMMA4_KV_BYTES_PER_TOKEN))
            ref = 65536 if raw >= 65536 else (raw // G.CONTEXT_STEP) * G.CONTEXT_STEP
            self.assertEqual(G.gemma4_context(free, files_b, 65536), ref, free)

        # plan_given_context now emits a budget warning on Gemma 4 when context does not fit
        pack = FakePack((12_640_305_152, 1_653_302_784, 0), max_ctx=65536)
        pack.is_gemma4 = True
        det_tight = det_of(smi_line(0, "NVIDIA GeForce RTX 4080", "8.9", 16376, 500))
        plan_warn = G.plan_given_context(pack, det_tight, 65536, os_name="nt")
        self.assertEqual(plan_warn.max_ctx, 65536)
        self.assertIsNone(plan_warn.room_mib)
        self.assertTrue(any("warning:" in n for n in plan_warn.notes), plan_warn.notes)

        det_ok = det_of(smi_line(0, "NVIDIA GeForce RTX 4090", "8.9", 24564, 500))
        plan_ok = G.plan_given_context(pack, det_ok, 65536, os_name="nt")
        self.assertEqual(plan_ok.notes, [])

    def test_inkling2_converted_and_hf_parity(self):
        files_b = 15_052_423_172 + 209_688_040
        for fast in (False, True):
            per = G.ink2_bytes_per_position((65536 // 4) * 9 // 16 if fast else 65536, True, fast=fast)
            oh = G.ink2_overhead_mib(fast)
            rb = G.ink2_rollback_mib(512)
            for free in range(12000, 32001, 193):
                room = free - files_b / G.MIB - oh - rb - G.MARGIN_MIB
                raw = max(0, int(room * G.MIB // per))
                if raw >= 32768:
                    ref = 32768
                else:
                    s = (raw // G.INK2_CONTEXT_STEP) * G.INK2_CONTEXT_STEP
                    ref = s if s >= G.INK2_MIN_CONTEXT else 0
                self.assertEqual(G.ink2_context(free, files_b, per, 32768, 512, fast=fast), ref, (fast, free))

        # HF Inkling-2 real VRAM budgeting via ResourcePlanner (not hardcoded 32K)
        planner = RP.ResourcePlanner()
        topo_24 = RP.single_device_topology(20_000, 24_564, os_name="nt", cc=(8, 9))
        p_hf = planner.plan(
            RP.PlanRequest(family="inkling2_hf"),
            topo_24,
            weights_bytes=15_052_423_172,
            model_max_ctx=65_536,
            cache_bytes_per_position=65_536,
        )
        self.assertGreater(p_hf.max_ctx, 32_768)
        self.assertFalse(p_hf.fast_enabled)

    def test_qwen4_vram_budget_fit_parity_all_modes(self):
        for kv_mode in ("rotg4", "bf16"):
            for lp in (1, 2, 3):
                for snap in (True, False):
                    for total_mib, free_mib in ((12288, 11800), (16303, 15800), (24576, 23500), (32607, 31000)):
                        w_mib = Q4.PROFILES["P3"].weights_mib
                        got = Q4.max_context_for_vram(
                            free_mib,
                            w_mib,
                            kv_mode=kv_mode,
                            drafter="dflash2_q8",
                            total_vram_mib=total_mib,
                            os_name="nt",
                            snap_to_tiers=snap,
                            loop_passes=lp,
                        )
                        topo = RP.single_device_topology(free_mib, total_mib, os_name="nt")
                        prof = RP.qwen4_memory_profile(
                            w_mib,
                            kv_mode=kv_mode,
                            drafter="dflash2_q8",
                            total_vram_mib=total_mib,
                            os_name="nt",
                            snap_to_tiers=snap,
                            loop_passes=lp,
                        )
                        ctx, allocs = RP.vram_budget_fit(topo, prof, loop_count=lp)
                        self.assertEqual(got, ctx, (kv_mode, lp, snap, total_mib))
                        if ctx > 0:
                            self.assertGreaterEqual(allocs[0].headroom_mib, -1e-6)


class TestTpNAsymmetricRanks(unittest.TestCase):
    def test_tp_devices_and_multi_gpu_generalize_to_tp4(self):
        self.assertEqual(G.tp_devices({"YSKN_DEVICES": "0,1,2,3"}), (0, 1, 2, 3))
        self.assertEqual(G.tp_devices({"YSKN_TP": "4"}), (0, 1, 2, 3))
        self.assertEqual(G.tp_multi_gpu({"YSKN_DEVICES": "0,1,2,3"}), (0, 1, 2, 3))
        self.assertEqual(G.tp_multi_gpu({"YSKN_TP": "4"}), (0, 1, 2, 3))
        self.assertIsNone(G.tp_multi_gpu({"YSKN_DEVICES": "0,1,0,3"}))

    def test_tp2_asymmetric_ranks_keep_shead_when_rank1_is_bottleneck(self):
        r0 = RP.DeviceInfo(index=0, name="RTX 5060 Ti", total_mib=16311, free_mib=15534, cc=(12, 0))
        r1 = RP.DeviceInfo(index=1, name="RTX 4060", total_mib=8188, free_mib=8188, cc=(8, 9))
        topo = RP.DeviceTopology(devices=(r0, r1), selected_ranks=(0, 1), os_name="nt", machine="x86_64", source="nvidia-smi")
        planner = RP.ResourcePlanner()
        plan = planner.plan(
            RP.PlanRequest(family="qwen35"),
            topo,
            weights_bytes=FASTEST[0],
            draft_bytes=FASTEST[1],
            draft_head_bytes=FASTEST[2],
            model_max_ctx=262_144,
        )
        self.assertEqual(plan.tp, 2)
        self.assertEqual(len(plan.ranks), 2)
        self.assertEqual(plan.max_ctx, 65536)
        self.assertFalse(plan.draft_head_off)
        self.assertIsNone(plan.tp_head_shard_env)
        # Rank 0 carries drafter + head; Rank 1 carries weights//2 only
        self.assertGreater(plan.ranks[0].weights_mib, plan.ranks[1].weights_mib)

    def test_tp4_asymmetric_ranks_bottleneck_and_head_off(self):
        # 4 GPUs: rank 0 (12 GB tight with drafter+shead), ranks 1,3 (16 GB), rank 2 (8 GB tight bottleneck)
        devs = (
            RP.DeviceInfo(index=0, name="GPU0", total_mib=12288, free_mib=11500, cc=(8, 6)),
            RP.DeviceInfo(index=1, name="GPU1", total_mib=16384, free_mib=15800, cc=(8, 9)),
            RP.DeviceInfo(index=2, name="GPU2", total_mib=8192, free_mib=7800, cc=(8, 9)),
            RP.DeviceInfo(index=3, name="GPU3", total_mib=16384, free_mib=15800, cc=(8, 9)),
        )
        topo = RP.DeviceTopology(devices=devs, selected_ranks=(0, 1, 2, 3), os_name="nt", machine="x86_64", source="nvidia-smi")
        planner = RP.ResourcePlanner()
        plan = planner.plan(
            RP.PlanRequest(family="qwen35"),
            topo,
            weights_bytes=MAXQ[0],
            draft_bytes=MAXQ[1],
            draft_head_bytes=MAXQ[2],
            model_max_ctx=262_144,
        )
        self.assertEqual(plan.tp, 4)
        self.assertEqual(len(plan.ranks), 4)
        self.assertGreaterEqual(plan.max_ctx, 131_072)
        # Every rank has non-negative headroom
        for alloc in plan.ranks:
            self.assertGreaterEqual(alloc.headroom_mib, 0.0, alloc)
        # Rank 0 has more weights than ranks 1..3 (drafter + optional head)
        self.assertGreater(plan.ranks[0].weights_mib, plan.ranks[2].weights_mib)

        # Now make rank 0 very tight so dropping shead helps rank 0 -> sets tp_head_shard_env="0"
        devs_r0_tight = (
            RP.DeviceInfo(index=0, name="GPU0", total_mib=12288, free_mib=9300, cc=(8, 6)),
            RP.DeviceInfo(index=1, name="GPU1", total_mib=16384, free_mib=15800, cc=(8, 9)),
            RP.DeviceInfo(index=2, name="GPU2", total_mib=16384, free_mib=15800, cc=(8, 9)),
            RP.DeviceInfo(index=3, name="GPU3", total_mib=16384, free_mib=15800, cc=(8, 9)),
        )
        topo_r0 = RP.DeviceTopology(devices=devs_r0_tight, selected_ranks=(0, 1, 2, 3), os_name="nt", machine="x86_64", source="nvidia-smi")
        plan_r0 = planner.plan(
            RP.PlanRequest(family="qwen35"),
            topo_r0,
            weights_bytes=MAXQ[0],
            draft_bytes=MAXQ[1],
            draft_head_bytes=MAXQ[2],
            model_max_ctx=262_144,
        )
        self.assertTrue(plan_r0.draft_head_off)
        self.assertEqual(plan_r0.tp_head_shard_env, "0")

        # Verify gpu.plan_context with YSKN_DEVICES="0,1,2,3" matches TP=4
        rows = [
            smi_line(0, "NVIDIA GeForce RTX 3060", "8.6", 12288, 12288 - 9300, "GPU-0000"),
            smi_line(1, "NVIDIA GeForce RTX 4080", "8.9", 16384, 584, "GPU-0001"),
            smi_line(2, "NVIDIA GeForce RTX 4080", "8.9", 16384, 584, "GPU-0002"),
            smi_line(3, "NVIDIA GeForce RTX 4080", "8.9", 16384, 584, "GPU-0003"),
        ]
        env4 = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "YSKN_DEVICES": "0,1,2,3"}
        det4 = det_of(*rows, environ=env4)
        gp4 = G.plan_context(FakePack(MAXQ), det4, os_name="nt", environ=env4)
        self.assertEqual(gp4.max_ctx or 262144, plan_r0.max_ctx)
        self.assertEqual(gp4.env.get("YSKN_BDR_SHEAD"), "0")
        self.assertEqual(gp4.env.get("YSKN_TP_HEAD_SHARD"), "0")


class TestQwen4AutoDraftAndRamConsistency(unittest.TestCase):
    def test_16gb_wddm_auto_draft_cushion_and_fallback(self):
        planner = RP.ResourcePlanner()
        ram64 = RP.HostRamInfo(total_mib=65536, available_mib=48000)

        # 1. RTX 5070 Ti 16 GB Windows (total=16303, free=14850) + v1 16 GB weights
        topo_5070ti = RP.single_device_topology(14850, 16303, os_name="nt", cc=(12, 0), host_ram=ram64)
        p_auto = planner.plan(
            RP.PlanRequest(family="qwen4", draft_policy="auto", ple_mode="fp8_pinned"),
            topo_5070ti,
            weights_bytes=V1_QUALITY_16GB_BYTES,
            drafter="dflash2_q8",
        )
        self.assertTrue(p_auto.draft_enabled)
        self.assertEqual(p_auto.draft_mode, "dflash2_q8")
        self.assertLessEqual(p_auto.max_ctx, 65_536)
        self.assertGreaterEqual(p_auto.max_ctx, 32_768)

        # Explicit --draft on bypasses the 512 MiB cushion -> 131,072
        p_on = planner.plan(
            RP.PlanRequest(family="qwen4", draft_policy="on", ple_mode="fp8_pinned"),
            topo_5070ti,
            weights_bytes=V1_QUALITY_16GB_BYTES,
            drafter="dflash2_q8",
        )
        self.assertTrue(p_on.draft_enabled)
        self.assertEqual(p_on.max_ctx, 131_072)

        # Non-tier requested_ctx=70000 fits with cushion (raw_tok ~74,924) -> keeps DFlash2!
        p_70k = planner.plan(
            RP.PlanRequest(family="qwen4", requested_ctx=70_000, draft_policy="auto", ple_mode="fp8_pinned"),
            topo_5070ti,
            weights_bytes=V1_QUALITY_16GB_BYTES,
            drafter="dflash2_q8",
        )
        self.assertTrue(p_70k.draft_enabled)
        self.assertEqual(p_70k.max_ctx, 70_000)

        # Explicit requested_ctx=131072 with --draft auto exceeds cushioned budget -> falls back to drafter="off"
        p_128k = planner.plan(
            RP.PlanRequest(family="qwen4", requested_ctx=131_072, draft_policy="auto", ple_mode="fp8_pinned"),
            topo_5070ti,
            weights_bytes=V1_QUALITY_16GB_BYTES,
            drafter="dflash2_q8",
        )
        self.assertFalse(p_128k.draft_enabled)
        self.assertEqual(p_128k.draft_mode, "off")
        self.assertEqual(p_128k.max_ctx, 131_072)
        self.assertTrue(any("disabled auto DFlash2 drafter" in n for n in p_128k.notes))

        # 2. Tighter 16 GB (free=14200): --draft auto falls back to drafter="off" cleanly
        topo_tight = RP.single_device_topology(14200, 16303, os_name="nt", cc=(12, 0), host_ram=ram64)
        p_fb = planner.plan(
            RP.PlanRequest(family="qwen4", draft_policy="auto", ple_mode="fp8_pinned"),
            topo_tight,
            weights_bytes=V1_QUALITY_16GB_BYTES,
            drafter="dflash2_q8",
        )
        self.assertFalse(p_fb.draft_enabled)
        self.assertEqual(p_fb.draft_mode, "off")
        self.assertGreaterEqual(p_fb.max_ctx, 32_768)
        self.assertTrue(any("avoid shared-memory slowdown" in n for n in p_fb.notes))

    def test_unified_078_host_ram_ratio_consistency(self):
        self.assertEqual(RP.DEFAULT_RAM_AVAIL_RATIO, 0.78)
        self.assertEqual(Q4.DEFAULT_RAM_AVAIL_RATIO, 0.78)

        # Boundary test: 30 GiB total RAM with avail=None:
        # Old 0.72 ratio gave 21.6 GiB (< 22.0 -> q4_pinned); unified 0.78 gives 23.4 GiB (>= 22.0 -> fp8_pinned)!
        tot_30g = 30 * 1024
        tier = RP.solve_ple_tier(total_ram_mib=tot_30g, avail_ram_mib=None)
        self.assertEqual(tier.mode_name, "fp8_pinned")
        ple_q4 = Q4.plan_ple_mode(tot_30g, None)
        self.assertEqual(ple_q4.mode_name, "fp8_pinned")
        self.assertEqual(ple_q4.mode_code, tier.mode_code)

        # plan_qwen4 with ram_avail_mib=None uses 0.78 consistently
        plan = Q4.plan_qwen4(
            vram_total_mib=32607,
            vram_free_mib=31000,
            ram_total_mib=tot_30g,
            ram_avail_mib=None,
        )
        self.assertEqual(plan.ple_mode_name, "fp8_pinned")
        self.assertAlmostEqual(plan.ram_free_gib or 0.0, round(round(tot_30g * 0.78) / 1024.0, 2), places=2)

        # detect_host_ram_os sysconf fallback uses unified 0.78 ratio (and marks estimated=True)
        def _fake_sysconf(name: str) -> int:
            if name == "SC_PHYS_PAGES":
                return 32 * 1024 * 256  # 32 GiB at 4 KiB pages
            if name == "SC_PAGE_SIZE":
                return 4096
            raise ValueError(name)

        with (
            mock.patch.object(RP.sys, "platform", "darwin"),
            mock.patch.object(RP.os.path, "isfile", return_value=False),
            mock.patch.object(RP.os, "sysconf", side_effect=_fake_sysconf, create=True),
        ):
            ram = Q4.detect_host_ram()
            self.assertIsNotNone(ram)
            assert ram is not None
            self.assertEqual(ram.total_mib, 32768)
            self.assertEqual(ram.available_mib, int(32768 * 0.78))
            self.assertTrue(ram.estimated)

    def test_ple_3_tier_and_mmap_ple4_preference(self):
        # 1. fp8_pinned (>= 22 GiB avail, >= 30 GiB total)
        t_fp8 = RP.solve_ple_tier(RP.HostRamInfo(total_mib=65536, available_mib=40000))
        self.assertEqual((t_fp8.mode_code, t_fp8.mode_name, t_fp8.file_suffix, t_fp8.pinned), (1, "fp8_pinned", ".ple8", True))

        # 2. q4_pinned (12..22 GiB avail)
        t_q4 = RP.solve_ple_tier(RP.HostRamInfo(total_mib=32768, available_mib=18432))
        self.assertEqual((t_q4.mode_code, t_q4.mode_name, t_q4.file_suffix, t_q4.pinned), (2, "q4_pinned", ".ple4", True))

        # 3. mmap (< 12 GiB avail) prefers .ple4 when both .ple8 and .ple4 are present (C-2 contract)
        t_mmap_both = RP.solve_ple_tier(
            RP.HostRamInfo(total_mib=16384, available_mib=8192),
            available_ple_files=("qwen4.ple8", "qwen4.ple4"),
        )
        self.assertEqual((t_mmap_both.mode_code, t_mmap_both.mode_name, t_mmap_both.file_suffix, t_mmap_both.pinned), (3, "mmap", ".ple4", False))

        # mmap falls back to .ple8 only when .ple4 is absent
        t_mmap_only8 = RP.solve_ple_tier(
            RP.HostRamInfo(total_mib=16384, available_mib=8192),
            available_ple_files=("qwen4.ple8",),
        )
        self.assertEqual(t_mmap_only8.file_suffix, ".ple8")

        # Explicit tight override keeps requested mode and adds warning
        t_force = RP.solve_ple_tier(RP.HostRamInfo(total_mib=16384, available_mib=10240), requested_mode="fp8_pinned")
        self.assertEqual(t_force.mode_name, "fp8_pinned")
        self.assertTrue(any(n.startswith("warning:") for n in t_force.notes))

    def test_detect_topology_respects_gpu_and_ram_monkeypatch_hooks(self):
        g0 = G.GpuInfo(index=0, name="NVIDIA GB10", compute_cap=(12, 1), total_mib=131072, used_mib=2048)
        fake_det = G.Detected(gpus=[g0], candidates=[g0], device=0, numbered=True)
        fake_ram = RP.HostRamInfo(total_mib=131072, available_mib=110000)

        planner = RP.ResourcePlanner()
        with (
            mock.patch.object(G, "detect", return_value=fake_det) as m_det,
            mock.patch.object(Q4, "detect_host_ram", return_value=fake_ram) as m_ram,
        ):
            topo = planner.detect_topology(device=0, environ={}, machine="aarch64")

        m_det.assert_called_once()
        m_ram.assert_called_once()
        self.assertEqual(topo.tp, 1)
        self.assertIsNotNone(topo.worst)
        assert topo.worst is not None
        self.assertTrue(topo.worst.is_spark)
        self.assertTrue(topo.worst.unified_memory)
        self.assertEqual(topo.host_ram, fake_ram)

    def test_no_network_imports_in_resource_plan(self):
        src = (REPO_ROOT / "python" / "yasakani" / "resource_plan.py").read_text(encoding="utf-8")
        for forbidden in ("urllib", "http.client", "socket", "urlopen", "create_connection"):
            self.assertNotIn(forbidden, src, forbidden)


if __name__ == "__main__":
    unittest.main()
