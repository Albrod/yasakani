"""0.3.1: the options of the Qwen3.8 engine that came with #26 (--suppress-tokens) and #27 (--yarn2) are refused for Inkling-2 model
folders instead of being ignored without a word."""
import argparse
import contextlib
import io
import os
import unittest
from unittest import mock

from yasakani import cli, inkling2_cli
from yasakani._native import YasakaniError


class QwenOnlyOptionsTests(unittest.TestCase):
    def test_suppress_tokens_refused(self):
        for cmd in ("serve", "chat"):
            args = cli.build_parser().parse_args([cmd, "--suppress-tokens", "mask.json"])
            with self.assertRaisesRegex(YasakaniError, "--suppress-tokens"):
                inkling2_cli.refuse_unsupported(args)

    def test_yarn2_refused(self):
        for cmd in ("serve", "chat", "bench"):
            args = cli.build_parser().parse_args([cmd, "--yarn2"])
            with self.assertRaisesRegex(YasakaniError, "--yarn2"):
                inkling2_cli.refuse_unsupported(args)

    def test_plain_options_pass(self):
        for cmd in ("serve", "chat", "bench", "selfcheck"):
            inkling2_cli.refuse_unsupported(cli.build_parser().parse_args([cmd]))

    def test_suppress_env_noted_once(self):
        args = argparse.Namespace()
        err = io.StringIO()
        with mock.patch.dict(os.environ, {"YASAKANI_SUPPRESS_TOKENS": "mask.json"}), contextlib.redirect_stderr(err):
            inkling2_cli.refuse_unsupported(args)
            inkling2_cli.refuse_unsupported(args)
        self.assertEqual(err.getvalue().count("ignoring YASAKANI_SUPPRESS_TOKENS"), 1)

    def test_loop_max_ctx_zero_prefix_cache_and_bench_validated(self):
        from types import SimpleNamespace
        from yasakani import gpu as G
        from yasakani import _ink2_drafter_native as D
        from yasakani import server

        # --loop 2 refused
        args = cli.build_parser().parse_args(["serve", "--loop", "2"])
        with self.assertRaisesRegex(YasakaniError, "--loop"):
            inkling2_cli.refuse_unsupported(args)

        # --max-ctx 0 refused (not treated as falsy!)
        pack = SimpleNamespace(max_ctx=1048576, default_ctx=32768)
        with self.assertRaisesRegex(YasakaniError, "--max-ctx"):
            inkling2_cli.context_of(argparse.Namespace(max_ctx=0), pack)

        # --prefix-cache-mb < 0 refused in cmd_serve
        args_pc = cli.build_parser().parse_args(["serve", "--prefix-cache-mb", "-1"])
        with self.assertRaisesRegex(YasakaniError, "--prefix-cache-mb"):
            inkling2_cli.cmd_serve(args_pc)

        # bench --runs 0 / --n 0 refused before loading model
        for argv, pat in ((["bench", "--runs", "0"], "--runs"), (["bench", "--n", "0"], "--n")):
            with self.assertRaisesRegex(YasakaniError, pat):
                inkling2_cli.cmd_bench(cli.build_parser().parse_args(argv))

        # _select_gpu isolates device 0 too on multi-GPU machines and returns remapped device 0
        g0 = G.GpuInfo(index=0, name="RTX 5090", uuid="GPU-0000", compute_cap=(12, 0), total_mib=32607, used_mib=500)
        g1 = G.GpuInfo(index=1, name="RTX 4090", uuid="GPU-1111", compute_cap=(8, 9), total_mib=24564, used_mib=500)
        det = G.Detected(gpus=[g0, g1], candidates=[g0], device=0, numbered=True)
        env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
        with mock.patch.object(G, "detect", return_value=det), \
                mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(cli, "library_loaded", return_value=False), \
                mock.patch.object(cli, "_say", lambda *a: None):
            dev = inkling2_cli._select_gpu(argparse.Namespace(device=0))
            self.assertEqual(dev, 0)
            self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "GPU-0000")

        # Converted Inkling-2 ServerConfig sets hf_inkling2=True -> response_format rejected with RequestError (HTTP 400)
        cfg = server.ServerConfig(hf_inkling2=True)
        with self.assertRaises(server.RequestError):
            server.parse_chat_request({"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_object"}}, cfg)

        # _ink2_drafter_native.spec_step clamps depth by self.rollback
        seen_depth = []

        class FakeDrafter:
            _d_mode = "on"
            _d_depth = 6
            _cut = None
            max_step_rows = 8
            rollback = 2
            h = 1
            vocab = 16
            device_greedy = False
            _sstats = None
            def draft_loaded(self): return True
            def position(self): return 10
            def lib_max_positions(self): return 4096
            def spec_stats(self, reset=False):
                return D.spec_stats(self, reset=reset)
            def _check(self, rc, name): pass
            class lib:
                @staticmethod
                def ink2_spec_pass(h, anchor, depth, drafts, top, greedy):
                    seen_depth.append(depth)
                    top[0] = 3
                    return 0
                @staticmethod
                def ink2_draft_stats(h, arr):
                    pass

        fd = FakeDrafter()
        fd._gov = SimpleNamespace(update=lambda *a: None, update_plain=lambda *a: None,
                                  update_spec=lambda *a: None, t_draft={d: 0.0 for d in range(8)})
        fd._cgov = SimpleNamespace(update=lambda *a: None, update_plain=lambda *a: None, update_spec=lambda *a: None)
        fd.seen_ids = [0] * 10
        fd.num_seen = 10
        D.spec_step(fd, 5)
        self.assertEqual(seen_depth, [2])


if __name__ == "__main__":
    unittest.main()
