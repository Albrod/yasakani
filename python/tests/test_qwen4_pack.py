# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unit tests for pure-stdlib ``yasakani.qwen4_pack``."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import unittest

from yasakani import models_catalog as MC
from yasakani import qwen4_pack as QP


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Qwen4PackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="yskn_q4pack_"))
        self.addCleanup(shutil.rmtree, str(self.tmp), True)
        self.qp_cat = MC.build_quickstart_projection()

        # Build synthetic miniature HF file specs with real byte sizes & SHA-256 digests
        self.blobs = {
            "qwen4-35b-a3b-quality-16gb-v2.yskn": b"YQK4" + b"V2_16GB_WEIGHTS" * 4,
            "qwen4-35b-a3b-quality-16gb.yskn": b"YQK4" + b"V1_16GB_WEIGHTS" * 4,
            "qwen4-35b-a3b-speed-light-12gb-v2.yskn": b"YQK4" + b"V2_12GB_WEIGHTS" * 4,
            "qwen4.ple4": b"PLE4" + b"0123456789abcdef" * 4,
            "qwen4.ple8": b"PLE8" + b"0123456789abcdef" * 8,
            "q4_dflash2_q8.yskn": b"YQD2" + b"DFLASH2_DATA" * 4,
            "qwen4_vision_q8.yskn": b"YQV4" + b"VISION_DATA" * 4,
            "tiktoken.model": b"tok-model-bytes",
            "tokenizer_config.json": b'{"tokenizer_class":"Qwen4Tokenizer"}',
            "config.json": b'{"model_type":"qwen4_moe_text"}',
            "generation_config.json": b"{}",
            "preprocessor_config.json": b"{}",
            "processor_config.json": b"{}",
            "encoding_qwen4.py": b"# encoding\n",
            "processing_qwen4.py": b"# processing\n",
            "qwen4_detector.py": b"# detector\n",
            "tokenization_qwen4.py": b"# tokenization\n",
            "LICENSE": b"Apache-2.0\n",
        }
        self.hf_specs = {fn: (len(data), _sha(data)) for fn, data in self.blobs.items()}

    def test_plan_qwen4_download_fresh_shared_and_reverse_seed(self):
        ram_16gb = {"total_mib": 16384, "available_mib": 10000}
        plan = QP.plan_qwen4_download(
            self.tmp,
            "qwen4-35b-a3b-balanced-16gb",
            ram=ram_16gb,
            hf_files=self.hf_specs,
        )
        self.assertIsInstance(plan, QP.Qwen4DownloadPlan)
        self.assertEqual(plan.model_key, "qwen4-35b-a3b-balanced-16gb")
        self.assertEqual(plan.profile_slug, "p3_lnord3")
        self.assertEqual(plan.ple_file, "qwen4.ple4")
        self.assertIn("qwen4-35b-a3b-quality-16gb-v2.yskn", plan.missing_files)
        self.assertIn("qwen4.ple4", plan.missing_files)
        self.assertGreater(plan.download_bytes, 0)
        self.assertEqual(plan.to_dict()["net_download_bytes"], plan.download_bytes)

        # Populate an older sibling folder with sidecars -> plan detects reverse-seed candidates
        old_dir = self.tmp / "models" / "legacy_q4"
        old_dir.mkdir(parents=True)
        for fn in ("qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn", "tiktoken.model"):
            (old_dir / fn).write_bytes(self.blobs[fn])

        plan2 = QP.plan_qwen4_download(
            self.tmp,
            "qwen4-35b-a3b-balanced-16gb",
            ram=ram_16gb,
            hf_files=self.hf_specs,
        )
        seed_names = {fn for fn, _ in plan2.reverse_seed_files}
        self.assertEqual(seed_names, {"qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn", "tiktoken.model"})
        for fn in seed_names:
            self.assertNotIn(fn, plan2.missing_files)

        # Reverse-seed into qwen4_shared/ and re-plan -> now linkable_files!
        seeded = QP.reverse_seed_qwen4_shared(self.tmp, verify_sha=True, hf_files=self.hf_specs)
        self.assertEqual(set(seeded), seed_names)
        plan3 = QP.plan_qwen4_download(
            self.tmp,
            "qwen4-35b-a3b-balanced-16gb",
            ram=ram_16gb,
            hf_files=self.hf_specs,
        )
        link_names = {fn for fn, _ in plan3.linkable_files}
        self.assertEqual(link_names, seed_names)
        self.assertEqual(plan3.reverse_seed_files, ())

    def test_reverse_seed_rejects_corrupt_sha_and_handles_cancel_and_exdev(self):
        old_dir = self.tmp / "models" / "broken_q4"
        old_dir.mkdir(parents=True)
        # Same length as qwen4.ple4, corrupted byte -> SHA mismatch must reject!
        bad_ple4 = bytearray(self.blobs["qwen4.ple4"])
        bad_ple4[-1] ^= 0xFF
        (old_dir / "qwen4.ple4").write_bytes(bytes(bad_ple4))
        (old_dir / "tiktoken.model").write_bytes(self.blobs["tiktoken.model"])

        def fail_link(_src, _dst):
            raise OSError("EXDEV simulated")

        seeded = QP.reverse_seed_qwen4_shared(
            self.tmp,
            source_dir=old_dir,
            verify_sha=True,
            link_fn=fail_link,
            hf_files=self.hf_specs,
        )
        self.assertEqual(seeded, ["tiktoken.model"])
        shared = Path(QP.qwen4_shared_dir(self.tmp))
        self.assertFalse((shared / "qwen4.ple4").exists())
        self.assertTrue((shared / "tiktoken.model").is_file())

        ev = threading.Event()
        ev.set()
        with self.assertRaises(QP.Qwen4PackCancelled):
            QP.reverse_seed_qwen4_shared(self.tmp, cancel_event=ev, hf_files=self.hf_specs)

    def test_link_qwen4_sidecars_hardlink_and_exfat_fallback(self):
        shared = Path(QP.qwen4_shared_dir(self.tmp))
        shared.mkdir(parents=True)
        files = ["tiktoken.model", "config.json", "qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn"]
        for fn in files:
            (shared / fn).write_bytes(self.blobs[fn])

        # 1. Normal hardlink mode
        dst_hl = self.tmp / "models" / "qwen4-35b-a3b-balanced-16gb"
        rels_hl = QP.link_qwen4_sidecars(self.tmp, dst_hl, files)
        for fn in files:
            self.assertEqual(rels_hl[fn], fn)
            self.assertTrue((dst_hl / fn).is_file())

        # 2. Simulated exFAT / cross-device fallback (os.link raises OSError)
        dst_exfat = self.tmp / "models" / "qwen4-35b-a3b-compact-12gb"

        def fail_link(_s, _d):
            raise OSError("Operation not supported on exFAT")

        rels_exfat = QP.link_qwen4_sidecars(self.tmp, dst_exfat, files, link_fn=fail_link)
        # Small files copied locally
        self.assertEqual(rels_exfat["tiktoken.model"], "tiktoken.model")
        self.assertTrue((dst_exfat / "tiktoken.model").is_file())
        self.assertEqual(rels_exfat["config.json"], "config.json")
        self.assertTrue((dst_exfat / "config.json").is_file())
        # Large multi-GB sidecars referenced via ../../qwen4_shared/<file> with zero duplication
        for large in ("qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn"):
            self.assertEqual(rels_exfat[large], "../../qwen4_shared/" + large)
            self.assertFalse((dst_exfat / large).exists())

        # Direct shared_dir as first arg also works
        dst_direct = self.tmp / "models" / "qwen4_direct"
        rels_direct = QP.link_qwen4_sidecars(shared, dst_direct, ["tiktoken.model", "qwen4.ple4"], link_fn=fail_link)
        self.assertEqual(rels_direct["tiktoken.model"], "tiktoken.model")
        self.assertEqual(rels_direct["qwen4.ple4"], "../../qwen4_shared/qwen4.ple4")

    def test_write_manifest_atomic_and_v1_v2_inspection_and_discovery(self):
        shared = Path(QP.qwen4_shared_dir(self.tmp))
        shared.mkdir(parents=True)
        for fn in ("qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn", "tiktoken.model", "config.json"):
            (shared / fn).write_bytes(self.blobs[fn])
        (shared / "selfcheck_p3_lnord3.json").write_text('{"format": 1}\n', encoding="utf-8")

        mdir = self.tmp / "models" / "qwen4-35b-a3b-balanced-16gb"
        mdir.mkdir(parents=True)
        # Put BOTH legacy v1 and new v2 weights in the same folder
        (mdir / "qwen4-35b-a3b-quality-16gb.yskn").write_bytes(self.blobs["qwen4-35b-a3b-quality-16gb.yskn"])
        (mdir / "qwen4-35b-a3b-quality-16gb-v2.yskn").write_bytes(self.blobs["qwen4-35b-a3b-quality-16gb-v2.yskn"])

        rels = QP.link_qwen4_sidecars(
            self.tmp,
            mdir,
            ["qwen4.ple4", "q4_dflash2_q8.yskn", "qwen4_vision_q8.yskn", "tiktoken.model", "config.json"],
            link_fn=lambda _s, _d: (_ for _ in ()).throw(OSError("exFAT")),
        )
        manifest = QP.write_qwen4_manifest(
            mdir,
            "p3_lnord3",  # profile slug resolves cleanly to qwen4-35b-a3b-balanced-16gb
            rel_paths=rels,
            ple_file="qwen4.ple4",
            storage_dir=self.tmp,
            hf_files=self.hf_specs,
        )
        self.assertTrue((mdir / "yasakani.json").is_file())
        self.assertFalse((mdir / "yasakani.json.tmp").exists())
        self.assertTrue((mdir / "selfcheck.json").is_file())
        self.assertEqual(manifest["architecture"], "qwen4_moe")
        self.assertEqual(manifest["weights"], "qwen4-35b-a3b-quality-16gb-v2.yskn")
        self.assertEqual(manifest["files"]["ple4"], "../../qwen4_shared/qwen4.ple4")
        self.assertEqual(manifest["files"]["draft"], "../../qwen4_shared/q4_dflash2_q8.yskn")
        self.assertEqual(manifest["files"]["vision"], "../../qwen4_shared/qwen4_vision_q8.yskn")

        # Inspection & installed_weights prefer v2 over coexisting v1
        info = QP.inspect_qwen4_folder(mdir)
        self.assertIsNotNone(info)
        self.assertEqual(info["profile"], "p3_lnord3")
        self.assertEqual(info["weights"], "qwen4-35b-a3b-quality-16gb-v2.yskn")
        self.assertEqual(info["weights_generation"], "v2")
        self.assertEqual(info["ple4"], "qwen4.ple4")
        self.assertEqual(info["draft"], "q4_dflash2_q8.yskn")
        self.assertEqual(info["vision"], "qwen4_vision_q8.yskn")
        self.assertTrue(info["has_tokenizer"])

        wp, gen = QP.qwen4_installed_weights(mdir, "qwen4-35b-a3b-balanced-16gb")
        self.assertEqual(gen, "v2")
        self.assertTrue(wp and wp.endswith("-v2.yskn"))
        self.assertTrue(QP.qwen4_folder_bootable(mdir, "qwen4-35b-a3b-balanced-16gb"))

        # Add a non-Qwen4 folder -> discover_qwen4_folders skips it
        other = self.tmp / "models" / "quality"
        other.mkdir(parents=True)
        (other / "yasakani.json").write_text(json.dumps({"architecture": "qwen35"}), encoding="utf-8")

        found = QP.discover_qwen4_folders(self.tmp)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["name"], "qwen4-35b-a3b-balanced-16gb")


if __name__ == "__main__":
    unittest.main()
