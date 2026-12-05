# SPDX-License-Identifier: Apache-2.0
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from yasakani.engine import Engine, Sampling
from yasakani.runtime import ModelPack


class Inkling2SoftcapTests(unittest.TestCase):
    def test_saturated_verify_matches_full_head(self):
        target = os.environ.get("YASAKANI_TEST_INK2_HF_DIR")
        draft = os.environ.get("YSKN_INK2_DFLASH_DIR")
        dll = os.environ.get("YASAKANI_LIB")
        if not (target and draft and dll):
            self.skipTest("requires an Inkling-2 target, external DFlash2 checkpoint and native library")
        with tempfile.TemporaryDirectory() as td:
            model = Path(td)
            for src in Path(target).iterdir():
                if src.is_file() and src.name != "config.json":
                    (model / src.name).symlink_to(src.resolve())
            config = json.loads((Path(target) / "config.json").read_text())
            # Make many distinct BF16 dot products round to the same capped float.
            config["text_config"]["final_logit_softcapping"] = 0.001
            (model / "config.json").write_text(json.dumps(config))
            pack = ModelPack.load(model, hf_inkling2=True)
            outputs = []
            for certify in ("0", "1"):
                with patch.dict(os.environ, {"YSKN_INK2_CERT_ARGMAX": certify,
                                             "YSKN_INK2_HEAD": "bf16", "YSKN_INK2_DFLASH": "1"}):
                    eng = Engine(pack, max_ctx=256, dll=dll)
                    try:
                        eng.set_sampling(Sampling(temperature=0, seed=1))
                        result = eng.generate([42, 1234, 56], 12, stop_ids=None)
                        self.assertGreater(result.draft_n, 0)
                        self.assertEqual(len(result.ids), 12)
                        outputs.append(list(result.ids))
                    finally:
                        eng.close()
            self.assertEqual(outputs[0], outputs[1])
