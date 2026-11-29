# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from yasakani.runtime import (
    GEMMA4_ARCH,
    GEMMA4_EOS_IDS,
    GEMMA4_HIDDEN,
    GEMMA4_TURN_START,
    GEMMA4_VOCAB_SIZE,
    ModelPack,
    RuntimeProfile,
    is_gemma4_folder,
)
from yasakani.textio import ChatFormatter, OutputStream

_REAL_PACK_ENV = os.environ.get("YASAKANI_GEMMA4_PACK", "").strip()
REAL_PACK = Path(_REAL_PACK_ENV) if _REAL_PACK_ENV else None


class Gemma4Tests(unittest.TestCase):
    def test_gemma4_pack_and_profile(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            for fn in ("gemma4_31b_k6.yskn", "gemma4_bdraft2_k8.yskn", "gemma4_bdraft2_k8.shead",
                       "tokenizer.json", "tokenizer_config.json"):
                (tmp_path / fn).write_bytes(b"stub")
            (tmp_path / "yasakani.json").write_text(
                json.dumps({"architecture": "gemma4", "model_id": "gemma-4-31b-it-3bit", "max_ctx": 65536}),
                encoding="utf-8",
            )
            self.assertTrue(is_gemma4_folder(tmp_path))
            pack = ModelPack.load(tmp_path)
            self.assertEqual(pack.arch, GEMMA4_ARCH)
            self.assertTrue(pack.is_gemma4)
            self.assertEqual(pack.vocab_size, GEMMA4_VOCAB_SIZE)
            self.assertEqual(pack.padded_vocab_size, GEMMA4_VOCAB_SIZE)
            self.assertEqual(pack.hidden_size, GEMMA4_HIDDEN)
            self.assertEqual(pack.eos_ids, GEMMA4_EOS_IDS)
            self.assertEqual(pack.snap_tok, GEMMA4_TURN_START)
            self.assertIsNone(pack.kv_profile)

            prof = RuntimeProfile.default(pack)
            self.assertNotIn("YSKN_BDR_SHEAD", prof.env)
            self.assertNotIn("YSKN_TB_PROFILE", prof.env)

    def test_gemma4_pack_without_optional_shead(self):
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            for fn in ("gemma4_31b_k6.yskn", "gemma4_bdraft2_k8.yskn", "tokenizer.json", "tokenizer_config.json"):
                (tmp_path / fn).write_bytes(b"stub")
            (tmp_path / "yasakani.json").write_text(
                json.dumps({"architecture": "gemma4", "model_id": "gemma-4-31b-it-3bit", "max_ctx": 65536}),
                encoding="utf-8",
            )
            pack = ModelPack.load(tmp_path)
            self.assertTrue(pack.is_gemma4)
            self.assertIsNone(pack.draft_head)

    @unittest.skipUnless(bool(REAL_PACK and (REAL_PACK / "tokenizer.json").is_file()), "YASAKANI_GEMMA4_PACK not set")
    def test_gemma4_formatter_and_stream(self):
        fmt = ChatFormatter(REAL_PACK)
        self.assertTrue(fmt.is_gemma4)
        self.assertEqual(fmt.arch, GEMMA4_ARCH)
        self.assertEqual(fmt.im_start, 105)
        self.assertEqual(fmt.im_end, 106)
        self.assertEqual(fmt.think_start, 100)
        self.assertEqual(fmt.think_end, 101)

        ids_off, in_r_off = fmt.prompt([{"role": "user", "content": "Hello"}])
        self.assertFalse(in_r_off)
        self.assertEqual(int(ids_off[0]), 2)  # <bos>
        self.assertTrue(fmt.decode(ids_off).endswith("<|turn>model\n<|channel>thought\n<channel|>"))

        ids_on, in_r_on = fmt.prompt([{"role": "user", "content": "Hello"}], enable_thinking=True)
        self.assertFalse(in_r_on)
        self.assertIn("<|think|>", fmt.decode(ids_on))

        gen_ids = fmt.encode("<|channel>thought\nStep 1.<channel|>Final answer.<turn|>")
        st = OutputStream(fmt, in_r_on, hidden_ids=GEMMA4_EOS_IDS)
        evs = st.feed(np.asarray(gen_ids, dtype=np.int32), final=True)
        reason = "".join(t for k, t in evs if k == "reasoning")
        answer = "".join(t for k, t in evs if k == "content")
        self.assertEqual(reason, "Step 1.")
        self.assertEqual(answer, "Final answer.")


if __name__ == "__main__":
    unittest.main()
