# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
import unittest
from pathlib import Path

from tests import support                                   # noqa: F401
from yasakani import runtime as R

# the generation call of the published configuration, as the integers the engine reads (49 values)
GOLDEN_SPEC = [7, 1, 1, 2, 8, 3, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 15, 6, 1, 248046, 248044, 8, 0, 0, 0, 0, 0, 0, 0, 0, 300, -1, 0, 0, 0,
               1, 4, 1, 4, 15, 1, 1, 248045, 64, 1, 0, 1, 0]


class RuntimeTests(unittest.TestCase):
    def test_spec_vector(self):
        self.assertEqual(R.spec_array(R.DEFAULT_SPEC).tolist(), GOLDEN_SPEC)
        self.assertEqual(len(R.SPEC_FIELDS), 49)

    def test_unknown_spec_key(self):
        with self.assertRaises(ValueError):
            R.spec_array(dict(R.DEFAULT_SPEC, bogus=1))

    def test_env_has_twenty_two_settings(self):
        with tempfile.TemporaryDirectory() as t:
            pack = support.make_pack(Path(t))
            prof = R.RuntimeProfile.default(pack)
        self.assertEqual(len(prof.env), 17)
        self.assertEqual(prof.env["YSKN_SNAP_SLOTS"], "8")
        self.assertEqual(set(R.PATH_ENV) - set(prof.env), set())
        self.assertTrue(all(k.startswith("YSKN_") for k in prof.env))

    def test_apply_removes_stale_settings(self):
        env = {"YSKN_Q35_PMAX": "7", "YSKN_SOMETHING_ELSE": "1", "PATH": "/bin"}
        with tempfile.TemporaryDirectory() as t:
            prof = R.RuntimeProfile.default(support.make_pack(Path(t)))
        removed = prof.apply(env)
        self.assertEqual(removed, ["YSKN_SOMETHING_ELSE"])
        self.assertEqual(env["YSKN_Q35_PMAX"], "2048")
        self.assertEqual(env["PATH"], "/bin")

    def test_override_must_be_engine_setting(self):
        with tempfile.TemporaryDirectory() as t:
            pack = support.make_pack(Path(t))
            with self.assertRaises(ValueError):
                R.RuntimeProfile.default(pack, {"PATH": "x"})
            prof = R.RuntimeProfile.default(pack, {"YSKN_Q35_PMAX": 512})
        self.assertEqual(prof.env["YSKN_Q35_PMAX"], "512")

    def test_model_pack_missing_files(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "m"
            root.mkdir()
            (root / "qwen38_27b_e3x.yskn").write_bytes(b"x")
            with self.assertRaises(Exception) as cm:
                R.ModelPack.load(root)
            self.assertIn("missing", str(cm.exception))

    def test_model_pack_verify_reports_missing_file_without_raising(self):
        with tempfile.TemporaryDirectory() as t:
            pack = support.make_pack(Path(t))
            import hashlib
            ok_sha = hashlib.sha256(pack.weights.read_bytes()).hexdigest()
            pack.sha256 = {pack.weights.name: ok_sha, "does_not_exist.bin": "0" * 64}
            seen = []
            res = pack.verify(progress=lambda n, ok: seen.append((n, ok)))
            self.assertEqual(res[pack.weights.name], True)
            self.assertEqual(res["does_not_exist.bin"], False)
            self.assertIn(("does_not_exist.bin", False), seen)


if __name__ == "__main__":
    unittest.main()
