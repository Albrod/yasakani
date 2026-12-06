#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""gemma4_convert.py - Streaming 3-bit (K=6) YASAKANI converter for google/gemma-4-31B-it
and K=8 converter for the Gemma 4 31B block-draft speculator model.

Zero-pads logical hidden_size 5376 -> physical 5632 (11 * 512) so YASAKANI's H512 Hadamard rotation,
two-sided second-order trellis search (yskn_trellis.dll), and LNORD s8 Tensor Core kernels
apply without loss or structural approximation.
"""
import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import queue
import shutil
import struct
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

CONV_DIR = Path(__file__).resolve().parent
if __package__:
    from . import lnord_common as _lc
    from . import trellis_search as TS
    from . import yskn_convert as _yc
else:
    if str(CONV_DIR) not in sys.path:
        sys.path.insert(0, str(CONV_DIR))
    import lnord_common as _lc
    import trellis_search as TS
    import yskn_convert as _yc

ALIGN, DAMP_IN, DAMP_OUT, HEADER_RESERVE = _yc.ALIGN, _yc.DAMP_IN, _yc.DAMP_OUT, _yc.HEADER_RESERVE
LABEL_SEED, SCALE512, SIGN_SEED, STATE_BITS = _yc.LABEL_SEED, _yc.SCALE512, _yc.SIGN_SEED, _yc.STATE_BITS
STEPS, T, TAPS, WINDOW = _yc.STEPS, _yc.T, _yc.TAPS, _yc.WINDOW
Container, Log, Writer = _yc.Container, _yc.Log, _yc.Writer
codes_have, decode_block, encode_body_matrix = _yc.codes_have, _yc.decode_block, _yc.encode_body_matrix
encode_matrix, encode_rows, environment = _yc.encode_matrix, _yc.encode_rows, _yc.environment
fwht512_rows, input_side, inverse_rotate = _yc.fwht512_rows, _yc.input_side, _yc.inverse_rotate
load_tables, need_torch, pack_row, pack_warp = _yc.load_tables, _yc.need_torch, _yc.pack_row, _yc.pack_warp
quad, rotate_stat, rotate_weight, rotation = _yc.quad, _yc.rotate_stat, _yc.rotate_weight, _yc.rotation
row_scale16, row_scale16_direct, save_atomic = _yc.row_scale16, _yc.row_scale16_direct, _yc.save_atomic
sha256_file, sign_vectors, sym_dtype = _yc.sha256_file, _yc.sign_vectors, _yc.sym_dtype

need_torch()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cudnn.allow_tf32 = False

H_ORIG = 5376
H_PAD = 5632        # 11 * 512
FFN = 21504         # 42 * 512
VOCAB = 262144      # 512 * 512
NLAYERS = 60
SEGMENT = 6         # 60 / 6 = 10 segments
SOFTCAP = 30.0
PREFIX = "model.language_model."

SLIDING_GROUPS = [
    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ["self_attn.o_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]
GLOBAL_GROUPS = [
    ["self_attn.q_proj", "self_attn.k_proj"],
    ["self_attn.o_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]
SLIDING_ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
GLOBAL_ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

SMALL_TENSORS = [
    ("input_layernorm.weight", "input_layernorm", True),
    ("post_attention_layernorm.weight", "post_attention_layernorm", True),
    ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm", True),
    ("post_feedforward_layernorm.weight", "post_feedforward_layernorm", True),
    ("self_attn.q_norm.weight", "self_attn.q_norm", False),
    ("self_attn.k_norm.weight", "self_attn.k_norm", False),
    ("layer_scalar", "layer_scalar", False),
]


def pad_dim(d: int) -> int:
    return H_PAD if d == H_ORIG else d


def pad_vec_bf16(v: torch.Tensor, do_pad: bool) -> torch.Tensor:
    v = v.to(torch.bfloat16).contiguous()
    if do_pad and v.numel() == H_ORIG:
        out = torch.zeros(H_PAD, dtype=torch.bfloat16)
        out[:H_ORIG] = v
        return out
    return v


def pad_weight_f32(Wb: torch.Tensor, device="cuda") -> torch.Tensor:
    m0, n0 = Wb.shape
    m, n = pad_dim(m0), pad_dim(n0)
    if m == m0 and n == n0:
        return Wb.to(device=device, dtype=torch.float32).contiguous()
    Wp = torch.zeros((m, n), device=device, dtype=torch.float32)
    Wp[:m0, :n0] = Wb.to(device=device, dtype=torch.float32)
    return Wp


def pad_stat_f32(H: torch.Tensor, device="cuda") -> torch.Tensor:
    d0 = H.shape[0]
    d = pad_dim(d0)
    if d == d0:
        return H.to(device=device, dtype=torch.float32).contiguous()
    Hp = torch.zeros((d, d), device=device, dtype=torch.float32)
    Hp[:d0, :d0] = H.to(device=device, dtype=torch.float32)
    return Hp


def download_range_parallel(url: str, start: int, end: int, n_threads: int = 8) -> bytes:
    total = end - start + 1
    chunk = max(1 << 20, (total + n_threads - 1) // n_threads)
    spans = []
    pos = start
    while pos <= end:
        s1 = min(end, pos + chunk - 1)
        spans.append((pos, s1))
        pos = s1 + 1

    def fetch_one(sp):
        b0, b1 = sp
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "yasakani-convert/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if len(data) != (b1 - b0 + 1):
                    raise IOError(f"short read {len(data)} != {b1 - b0 + 1}")
                return data
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(1.0 * (attempt + 1))

    out = bytearray(total)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        for (b0, b1), part in zip(spans, ex.map(fetch_one, spans)):
            out[b0 - start : b1 - start + 1] = part
    return bytes(out)


class StreamingGemma4Checkpoint:
    """Streams google/gemma-4-31B-it layer-by-layer over HTTP Range with bounded disk cache."""

    def __init__(self, meta_dir: Path, cache_dir: Path, repo_id: str = "google/gemma-4-31B-it"):
        self.meta_dir = Path(meta_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.repo_id = repo_id
        self.index = json.loads((self.meta_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        full_cfg = json.loads((self.meta_dir / "config.json").read_text(encoding="utf-8"))
        self.config = full_cfg["text_config"]
        self.headers = {}
        self._locks = {i: threading.Lock() for i in range(NLAYERS)}
        for fn in sorted(set(self.index.values())):
            hp = self.cache_dir / (fn + ".header.json")
            if hp.exists():
                info = json.loads(hp.read_text(encoding="utf-8"))
                self.headers[fn] = (info["base"], info["hdr"])
            else:
                url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
                b8 = download_range_parallel(url, 0, 7, n_threads=1)
                hlen = int.from_bytes(b8, "little")
                hb = download_range_parallel(url, 8, 8 + hlen - 1, n_threads=2)
                hdr = json.loads(hb.decode("utf-8"))
                self.headers[fn] = (8 + hlen, hdr)
                hp.write_text(json.dumps({"base": 8 + hlen, "hdr": hdr}), encoding="utf-8")

    def source_name(self) -> str:
        return self.repo_id

    def _fetch_tensor(self, name: str) -> torch.Tensor:
        dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        fn = self.index[name]
        base, hdr = self.headers[fn]
        e = hdr[name]
        b0, b1 = e["data_offsets"]
        url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
        raw = download_range_parallel(url, base + b0, base + b1 - 1, n_threads=8)
        return torch.frombuffer(bytearray(raw), dtype=dt_map[e["dtype"]]).reshape(e["shape"]).clone()

    def ensure_globals(self) -> dict:
        p = self.cache_dir / "embed_and_norm.pt"
        if not p.exists():
            d = {
                "embed_tokens.weight": self._fetch_tensor(PREFIX + "embed_tokens.weight"),
                "norm.weight": self._fetch_tensor(PREFIX + "norm.weight"),
            }
            tmp = p.with_suffix(".tmp")
            torch.save(d, tmp)
            tmp.replace(p)
        return torch.load(p, map_location="cpu", weights_only=True)

    def get_embed_tokens(self) -> torch.Tensor:
        return self.ensure_globals()["embed_tokens.weight"]

    def get_final_norm(self) -> torch.Tensor:
        return self.ensure_globals()["norm.weight"]

    def layer_path(self, i: int) -> Path:
        return self.cache_dir / f"layer_{i:02d}.pt"

    def fetch_layer_to_disk(self, i: int) -> Path:
        lp = self.layer_path(i)
        if lp.exists():
            return lp
        with self._locks[i]:
            if lp.exists():
                return lp
            dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
            prefix = f"{PREFIX}layers.{i}."
            keys = [k for k in self.index if k.startswith(prefix)]
            by_shard = {}
            for k in keys:
                by_shard.setdefault(self.index[k], []).append(k)
            state = {}
            for fn, ks in by_shard.items():
                base, hdr = self.headers[fn]
                b_min = min(hdr[k]["data_offsets"][0] for k in ks)
                b_max = max(hdr[k]["data_offsets"][1] for k in ks)
                url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
                if (b_max - b_min) <= 1_300_000_000:
                    blob = download_range_parallel(url, base + b_min, base + b_max - 1, n_threads=8)
                    mv = memoryview(blob)
                    for k in ks:
                        e = hdr[k]
                        o0, o1 = e["data_offsets"][0] - b_min, e["data_offsets"][1] - b_min
                        state[k[len(prefix):]] = torch.frombuffer(bytearray(mv[o0:o1]), dtype=dt_map[e["dtype"]]).reshape(e["shape"]).clone()
                    del blob
                else:
                    for k in ks:
                        state[k[len(prefix):]] = self._fetch_tensor(k)
            tmp = lp.with_name(f"layer_{i:02d}.tmp.{os.getpid()}.{threading.get_ident()}.pt")
            torch.save(state, tmp)
            tmp.replace(lp)
            return lp

    def layer_state(self, i: int, keep_on_disk: bool = True) -> dict:
        lp = self.fetch_layer_to_disk(i)
        st = torch.load(lp, map_location="cpu", weights_only=True)
        if not keep_on_disk:
            self.drop_layer(i)
        return st

    def drop_layer(self, i: int):
        lp = self.layer_path(i)
        try:
            if lp.exists():
                lp.unlink()
        except OSError:
            pass


class AsyncLayerPrefetcher:
    """Background multi-worker deduplicating prefetcher so HTTP Range downloads overlap with GPU compute."""

    def __init__(self, ckpt: StreamingGemma4Checkpoint, n_workers: int = 3):
        self.ckpt = ckpt
        self.q = queue.Queue()
        self.queued = set()
        self.lock = threading.Lock()
        self.ths = [threading.Thread(target=self._loop, daemon=True) for _ in range(n_workers)]
        for th in self.ths:
            th.start()

    def _loop(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                return
            try:
                if shutil.disk_usage(str(self.ckpt.cache_dir.anchor or "D:\\")).free >= (10 << 30):
                    self.ckpt.fetch_layer_to_disk(int(item))
            except Exception as e:
                print(f"[prefetch warn] layer {item}: {e}", flush=True)
            finally:
                with self.lock:
                    self.queued.discard(int(item))
                self.q.task_done()

    def request(self, layer_ids):
        with self.lock:
            for i in layer_ids:
                i = int(i)
                if 0 <= i < NLAYERS and i not in self.queued and not self.ckpt.layer_path(i).exists():
                    self.queued.add(i)
                    self.q.put(i)

    def close(self):
        for _ in self.ths:
            self.q.put(None)
        for th in self.ths:
            th.join(timeout=2)


class Gemma4Layers:
    """Exact HuggingFace Gemma4TextDecoderLayer wrapper on GPU."""

    def __init__(self, ckpt: StreamingGemma4Checkpoint):
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
        self.config = Gemma4TextConfig(**ckpt.config)
        self.config._attn_implementation = "sdpa"
        self.rotary = Gemma4TextRotaryEmbedding(self.config).cuda()
        self._mask_cache = {}
        self._rot_cache = {}

    def layer(self, state: dict, i: int):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer
        with torch.device("meta"):
            layer = Gemma4TextDecoderLayer(self.config, i)
        # Ensure layer_scalar buffer is assigned too
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.cuda().eval()

    def _masks_and_rot(self, batch: int, length: int, lt: str, dtype: torch.dtype, device):
        key = (batch, length, lt, dtype)
        if key not in self._mask_cache:
            from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
            dummy = torch.zeros((batch, length, H_ORIG), dtype=dtype, device=device)
            pos = torch.arange(length, device=device)[None].expand(batch, -1)
            if lt == "sliding_attention":
                m = create_sliding_window_causal_mask(
                    config=self.config, inputs_embeds=dummy, attention_mask=None, past_key_values=None, position_ids=pos
                )
            else:
                m = create_causal_mask(
                    config=self.config, inputs_embeds=dummy, attention_mask=None, past_key_values=None, position_ids=pos
                )
            rot = self.rotary(dummy, pos, layer_type=lt)
            self._mask_cache[key] = (pos, m, rot)
        return self._mask_cache[key]

    def forward(self, layer, hidden: torch.Tensor) -> torch.Tensor:
        batch, length = hidden.shape[:2]
        lt = self.config.layer_types[layer.layer_idx]
        pos, mask, rot = self._masks_and_rot(batch, length, lt, hidden.dtype, hidden.device)
        r = layer(
            hidden,
            per_layer_input=None,
            position_embeddings=rot,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=None,
            use_cache=False,
        )
        return r[0] if isinstance(r, tuple) else r

    def groups(self, i: int):
        return SLIDING_GROUPS if self.config.layer_types[i] == "sliding_attention" else GLOBAL_GROUPS

    def final_norm_and_head(self, ckpt: StreamingGemma4Checkpoint):
        from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
        norm = Gemma4RMSNorm(H_ORIG, eps=self.config.rms_norm_eps)
        norm.load_state_dict({"weight": ckpt.get_final_norm()}, assign=True)
        norm = norm.cuda().eval()
        norm.requires_grad_(False)
        Wh = ckpt.get_embed_tokens().cuda().float()  # tied word embeddings!
        return norm, Wh


def head_gradients_gemma4(ckpt: StreamingGemma4Checkpoint, st: Gemma4Layers, final: torch.Tensor):
    """Exact cross-entropy gradients at final hidden state including Gemma 4's 30.0 tanh logit softcapping."""
    norm, Wh = st.final_norm_and_head(ckpt)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(LABEL_SEED)
    G = []
    stat = torch.zeros((H_ORIG, H_ORIG), device="cuda", dtype=torch.float32)
    for w in range(final.shape[0]):
        hh = final[w : w + 1].clone().cuda().requires_grad_(True)
        with torch.enable_grad():
            hn = norm(hh)
        with torch.no_grad():
            flat = hn.detach().reshape(-1, H_ORIG).float()
            dh = torch.empty_like(flat)
            for c0 in range(0, flat.shape[0], 256):
                raw_logits = flat[c0 : c0 + 256] @ Wh.t()
                th = torch.tanh(raw_logits * (1.0 / SOFTCAP))
                logits = th * SOFTCAP
                p = torch.softmax(logits, -1)
                t = torch.multinomial(p, 1, generator=gen)[:, 0]
                p[torch.arange(len(t), device=p.device), t] -= 1.0
                # d(30 * tanh(z / 30))/dz = 1 - tanh(z / 30)^2
                p.mul_(1.0 - th * th)
                dh[c0 : c0 + 256] = p @ Wh
                del raw_logits, th, logits, p
            stat.addmm_(flat.t(), flat)
        hn.backward(dh.reshape(hn.shape).to(hn.dtype))
        G.append(hh.grad.to(torch.bfloat16).cpu())
        del hh, hn
    stat /= final.shape[0] * final.shape[1]
    stat = stat.cpu()
    del norm, Wh
    gc.collect()
    torch.cuda.empty_cache()
    return G, stat


def layer_stats_gemma4(st: Gemma4Layers, i: int, layer, Hin: list, G: list):
    groups = st.groups(i)
    mods = {n: layer.get_submodule(n) for g in groups for n in g}
    grp = {n: g[0] for g in groups for n in g}
    HI0 = {g[0]: torch.zeros((mods[g[0]].in_features,) * 2, device="cuda") for g in groups}
    ntok = 0

    def pre(name):
        def f(m, args):
            x = args[0].reshape(-1, m.in_features).float()
            HI0[name].addmm_(x.t(), x)
        return f

    hs = [mods[g[0]].register_forward_pre_hook(pre(g[0])) for g in groups]
    with torch.no_grad():
        for w in range(0, len(Hin), 2):
            st.forward(layer, torch.cat(Hin[w : w + 2]).cuda())
            ntok += 2 * WINDOW
    for x in hs:
        x.remove()
    for k in HI0:
        HI0[k] /= ntok

    HO1 = {n: torch.zeros((mods[n].out_features,) * 2, device="cuda") for n in mods}
    HI1 = {n: torch.zeros((mods[n].in_features,) * 2, device="cuda") for n in mods}
    xs, wx = {}, {}

    def fh(name):
        def f(m, args, outp):
            x = args[0].detach().reshape(-1, m.in_features).float()
            xs[name] = x
            w = ((x @ HI0[grp[name]]) * x).sum(1)
            wx[name] = torch.clamp(w / w.median().clamp(min=1e-30), max=8.0)
        return f

    def bh(name):
        def f(m, gin, gout):
            g = gout[0].detach().reshape(-1, m.out_features).float()
            x = xs.pop(name)
            HO1[name].addmm_(g.t(), g * wx.pop(name)[:, None])
            HI1[name].addmm_(x.t(), x * (g * g).sum(1)[:, None])
        return f

    hs = [mods[n].register_forward_hook(fh(n)) for n in mods] + [mods[n].register_full_backward_hook(bh(n)) for n in mods]
    for w in range(len(Hin)):
        x = Hin[w].cuda().requires_grad_(True)
        gw = G[w].cuda()
        G[w] = None
        with torch.enable_grad():
            y = st.forward(layer, x)
        y.backward(gw.to(y.dtype))
        G[w] = x.grad.to(torch.bfloat16).cpu()
        del x, y, gw
    for x in hs:
        x.remove()
    n_all = len(Hin) * WINDOW
    for n in mods:
        HO1[n] /= n_all
        HI1[n] /= n_all
    HI0_cpu = {k: v.cpu() for k, v in HI0.items()}
    HI1_cpu = {k: v.cpu() for k, v in HI1.items()}
    HO1_cpu = {k: v.cpu() for k, v in HO1.items()}
    del HI0, HI1, HO1
    torch.cuda.empty_cache()
    return dict(HI0=HI0_cpu, HI1=HI1_cpu, HO1=HO1_cpu, grp=grp), G


def body_names_gemma4(cfg: dict) -> list:
    out = []
    for i in range(cfg["num_hidden_layers"]):
        order = SLIDING_ORDER if cfg["layer_types"][i] == "sliding_attention" else GLOBAL_ORDER
        out += [f"layers.{i}.{n}" for n in order]
    return out


def encode_layer_gemma4(L: int, H: dict, state: dict, st: Gemma4Layers, K: int, search, table32: dict, res: dict, CODES: Path) -> str:
    rec = res.setdefault("body", {})
    save = {}
    t0 = time.perf_counter()
    line = []
    for g in st.groups(L):
        for name in g:
            full = f"layers.{L}.{name}"
            Wb = state[name + ".weight"]
            Wp = pad_weight_f32(Wb, device="cuda")
            m, n = Wp.shape
            si, so = (torch.from_numpy(s).cuda() for s in sign_vectors(n, m))
            Wr = rotate_weight(Wp, si, so)
            del Wp
            hi0 = rotate_stat(pad_stat_f32(H["HI0"][H["grp"][name]], device="cuda"), si).double()
            hi1 = rotate_stat(pad_stat_f32(H["HI1"][name], device="cuda"), si).double()
            ho1 = rotate_stat(pad_stat_f32(H["HO1"][name], device="cuda"), so).double()
            key = name.replace(".", "__")
            save[key + "__shape"] = np.array([m, n], np.int64)
            sym, sc, r = encode_body_matrix(Wr, hi0, hi1, ho1, search, table32[K], K, m)
            rec.setdefault(full, {})[str(K)] = r
            save[f"{key}__sym{K}"] = sym
            save[f"{key}__sc{K}"] = sc
            line.append(f"{name.split('.')[-1]} K{K} {r['p_in']:.5f}/{r['p_two']:.5f}{' FALLBACK' if 'fallback' in r else ''}")
            del Wr, hi0, hi1, ho1, sym, sc
            torch.cuda.empty_cache()
    # Also save small vectors inside layer_{L:02d}.npz so assemble never has to re-fetch HTTP shards!
    for ck_name, vec_name, do_pad in SMALL_TENSORS:
        v = pad_vec_bf16(state[ck_name], do_pad)
        save["vec__" + vec_name.replace(".", "__")] = v.view(torch.int16).numpy()
    f = CODES / f"layer_{L:02d}.npz"
    tmp = f.with_name(f.name + ".tmp.npz")
    np.savez(tmp, **save)
    tmp.replace(f)
    return f"encode {time.perf_counter() - t0:.0f}s, error in/two-sided: {', '.join(line)}"


def convert_embedding_gemma4(work: Path, ckpt: StreamingGemma4Checkpoint, log: Log, search, tables: dict, K: int = 6, chunk: int = 8192):
    out = work / "codes" / f"embed_tokens_k{K}.npz"
    if out.exists():
        log.say(f"[embedding K={K}] already encoded")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    res = log.load()
    t0 = time.perf_counter()
    W = ckpt.get_embed_tokens()  # [262144, 5376] bf16
    V, n0 = W.shape
    n = pad_dim(n0)
    si = torch.from_numpy(sign_vectors(n, 0)[0]).cuda()
    table = torch.from_numpy(tables[K].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda()
    sym = np.empty((V, n // 2), sym_dtype(K))
    sc = np.empty(V, np.uint16)
    num = den = 0.0
    with torch.inference_mode():
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            wp = torch.zeros((r1 - r0, n), device="cuda", dtype=torch.float32)
            wp[:, :n0] = W[r0:r1].cuda().float()
            wr = fwht512_rows(wp, si)
            s16 = row_scale16_direct(wr)
            s = s16.float()
            inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
            q = torch.empty_like(wr)
            for b0 in range(0, n, T):
                z = (wr[:, b0 : b0 + T] * inv[:, None]).contiguous()
                sb = search(z, None, table, K, 0)
                sym[r0:r1, b0 // 2 : b0 // 2 + STEPS] = sb.cpu().numpy().astype(sym_dtype(K))
                q[:, b0 : b0 + T] = decode_block(sb.long(), table, s, K)
            sc[r0:r1] = s16.cpu().numpy().view(np.uint16)
            # Measure error in unpadded [0:5376] space too!
            q_unrot = fwht512_rows(q, si, inverse=True)[:, :n0]
            d = q_unrot - wp[:, :n0]
            num += float((d.double() ** 2).sum())
            den += float((wp[:, :n0].double() ** 2).sum())
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, sym=sym, sc=sc, shape=np.array([V, n], np.int64), K=np.array([K], np.int64))
    tmp.replace(out)
    res[f"embedding_k{K}"] = dict(K=K, rel_mse=num / den, seconds=time.perf_counter() - t0)
    log.save(res)
    log.say(f"[embedding] K {K}, relative squared error {num / den:.5f} ({time.perf_counter() - t0:.0f}s)")


def convert_head_gemma4(work: Path, ckpt: StreamingGemma4Checkpoint, log: Log, search, tables: dict, K: int = 6, chunk: int = 8192):
    out = work / "codes" / f"lm_head_k{K}.npz"
    if out.exists():
        log.say(f"[head K={K}] already encoded")
        return
    stat_path = work / "ckpt" / "final_stat.pt"
    if not stat_path.exists():
        raise SystemExit(f"{stat_path} missing: run body forward/gradients first")
    res = log.load()
    t0 = time.perf_counter()
    Hm_orig = torch.load(stat_path, weights_only=True)
    Hm = pad_stat_f32(Hm_orig, device="cuda")
    n = Hm.shape[0]
    W = ckpt.get_embed_tokens()  # tied head [262144, 5376]
    V, n0 = W.shape
    si = torch.from_numpy(sign_vectors(n, 0)[0]).cuda()
    Hd = rotate_stat(Hm, si).double()
    table = torch.from_numpy(tables[K].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda()
    Cm, fbs = input_side(Hd, TAPS, DAMP_IN)
    sym = np.empty((V, n // 2), sym_dtype(K))
    sc = np.empty(V, np.uint16)
    num = den = mse_n = mse_d = 0.0
    with torch.inference_mode():
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            wp = torch.zeros((r1 - r0, n), device="cuda", dtype=torch.float32)
            wp[:, :n0] = W[r0:r1].cuda().float()
            wr = fwht512_rows(wp, si)
            s16 = row_scale16_direct(wr)
            sb, q = encode_rows(wr, Cm, fbs, search, table, K, TAPS, s16)
            sym[r0:r1] = sb.cpu().numpy().astype(sym_dtype(K))
            sc[r0:r1] = s16.cpu().numpy().view(np.uint16)
            d = (q - wr).double()
            wd = wr.double()
            num += float(((d @ Hd) * d).sum())
            den += float(((wd @ Hd) * wd).sum())
            mse_n += float((d * d).sum())
            mse_d += float((wd * wd).sum())
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, sym=sym, sc=sc, shape=np.array([V, n], np.int64), K=np.array([K], np.int64), proxy=np.array([num / den]))
    tmp.replace(out)
    res[f"head_k{K}"] = dict(K=K, p_in=num / den, rel_mse=mse_n / mse_d, seconds=time.perf_counter() - t0)
    log.save(res)
    log.say(f"[head] K {K}, error {num / den:.5f}, rel_mse {mse_n / mse_d:.5f} ({time.perf_counter() - t0:.0f}s)")


def convert_body_gemma4(a, ckpt: StreamingGemma4Checkpoint, log: Log, search, tables: dict):
    work = Path(a.work)
    CK, CODES = work / "ckpt", work / "codes"
    CK.mkdir(parents=True, exist_ok=True)
    CODES.mkdir(parents=True, exist_ok=True)
    res = log.load()
    t0 = time.perf_counter()
    torch.manual_seed(0)
    st = Gemma4Layers(ckpt)
    K = int(a.bits)
    names = body_names_gemma4(ckpt.config)
    table32 = {k: torch.from_numpy(tables[k].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda() for k in tables}

    def layer_keys(L: int):
        order = SLIDING_ORDER if ckpt.config["layer_types"][L] == "sliding_attention" else GLOBAL_ORDER
        return [f"{n.replace('.', '__')}__sym{K}" for n in order] + ["vec__layer_scalar"]

    def done(L: int) -> bool:
        return codes_have(CODES / f"layer_{L:02d}.npz", layer_keys(L))

    if all(done(L) for L in range(NLAYERS)):
        log.say(f"[body] all {NLAYERS} layers already encoded")
        return

    ids = torch.from_numpy(np.load(a.calibration).astype(np.int64))
    NCAL = ids.shape[0]
    assert ids.shape[1] == WINDOW and NCAL % 2 == 0
    ids_sha = hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest()
    res["calibration"] = dict(file=Path(a.calibration).name, windows=NCAL, ids_sha256_int32=ids_sha)
    res["environment"] = environment()
    res["search"] = getattr(search, "name", "?")
    res["settings"] = dict(K=K, h_orig=H_ORIG, h_pad=H_PAD, taps=TAPS, damp_in=DAMP_IN, damp_out=DAMP_OUT,
                           label_seed=LABEL_SEED, sign_seed=SIGN_SEED, segment=SEGMENT)
    log.save(res)
    log.say(f"=== gemma4 convert: {NCAL} windows, K={K}, search={res['search']}; layers done {sum(done(L) for L in range(NLAYERS))}/{NLAYERS} ===")

    prefetcher = AsyncLayerPrefetcher(ckpt)
    try:
        def ck(i: int) -> Path:
            return CK / f"h_{i:02d}.pt"

        gpath = CK / "g_resume.pt"
        B = None
        if gpath.exists():
            g = torch.load(gpath, weights_only=True)
            if g.get("ids_sha256_int32") != ids_sha:
                raise SystemExit(f"checkpoints in {CK} were made with different calibration windows")
            B, G = int(g["bottom"]), g["G"]
            del g
            assert all(ck(i).exists() for i in range(0, B, SEGMENT))
            log.say(f"[body] resume from layer {B}")

        if B is None:
            start_i = 0
            existing_h = sorted(int(p.stem.split("_")[1]) for p in CK.glob("h_*.pt"))
            if existing_h and all(ck(k).exists() for k in range(0, max(existing_h) + 1, SEGMENT)):
                start_i = max(existing_h)
                bank = torch.load(ck(start_i), weights_only=True)
                log.say(f"[body] Pass A resuming from saved h_{start_i:02d}.pt")
            else:
                emb = ckpt.get_embed_tokens()
                embed_scale = torch.tensor(H_ORIG ** 0.5, dtype=torch.bfloat16)  # exact 73.5 in bf16
                bank = (torch.nn.functional.embedding(ids, emb) * embed_scale).contiguous()
                del emb
            prefetcher.request([start_i, start_i + 1, start_i + 2, start_i + 3])
            with torch.no_grad():
                for i in range(start_i, NLAYERS):
                    prefetcher.request([i + 2, i + 3, i + 4])
                    if i % SEGMENT == 0 and not ck(i).exists():
                        save_atomic(bank, ck(i))
                    # Keep top layers (>= 36) on disk if D: has room so backward pass doesn't re-fetch them!
                    keep = (i >= 36) and (shutil.disk_usage(str(work.anchor or "D:\\")).free >= (12 << 30))
                    layer = st.layer(ckpt.layer_state(i, keep_on_disk=keep), i)
                    for w in range(0, NCAL, 2):
                        bank[w : w + 2].copy_(st.forward(layer, bank[w : w + 2].cuda()).cpu())
                    del layer
                    torch.cuda.empty_cache()
                    if (i + 1) % 12 == 0:
                        log.say(f"[body] forward layer {i + 1}/{NLAYERS} ({time.perf_counter() - t0:.0f}s)")
            assert bool(torch.isfinite(bank).all())
            log.say(f"[body] forward through all {NLAYERS} layers done ({time.perf_counter() - t0:.0f}s)")
            G, stat = head_gradients_gemma4(ckpt, st, bank)
            del bank
            gc.collect()
            save_atomic(stat, CK / "final_stat.pt")
            B = NLAYERS
            save_atomic(dict(bottom=B, G=G, ids_sha256_int32=ids_sha), gpath)
            log.say(f"[body] top gradients & final_stat saved ({time.perf_counter() - t0:.0f}s)")

        # Encode heads right away once final_stat exists!
        for hk in (6, 8):
            convert_head_gemma4(work, ckpt, log, search, tables, K=hk)

        segments = 0
        while B > 0:
            elapsed_min = (time.perf_counter() - t0) / 60.0
            if (work / "STOP").exists() or (a.max_segments and segments >= a.max_segments) or (a.soft_limit_min > 0 and elapsed_min >= a.soft_limit_min):
                log.say(f"=== stopping cleanly before layer {B - 1} at {elapsed_min:.1f} min (re-run to continue) ===")
                return
            s0 = B - SEGMENT
            # Request current segment (if not cached) and prefetch NEXT segment below!
            prefetcher.request(list(range(s0, B)) + list(range(max(0, s0 - SEGMENT), s0)))
            t1 = time.perf_counter()
            tmp_seg = CK / "seg_tmp"
            tmp_seg.mkdir(parents=True, exist_ok=True)
            cur = torch.load(ck(s0), weights_only=True)
            with torch.no_grad():
                for i in range(s0, B - 1):
                    layer = st.layer(ckpt.layer_state(i, keep_on_disk=True), i)
                    for w in range(0, NCAL, 2):
                        cur[w : w + 2].copy_(st.forward(layer, cur[w : w + 2].cuda()).cpu())
                    del layer
                    torch.cuda.empty_cache()
                    if i + 1 < B - 1:
                        save_atomic(cur, tmp_seg / f"seg_{i + 1:02d}.pt")
            log.say(f"[layers {s0}-{B - 1}] segment inputs ready ({time.perf_counter() - t1:.0f}s)")

            for L in range(B - 1, s0 - 1, -1):
                t2 = time.perf_counter()
                if L == B - 1:
                    h_t, cur = cur, None
                elif L == s0:
                    h_t = torch.load(ck(s0), weights_only=True)
                else:
                    sp = tmp_seg / f"seg_{L:02d}.pt"
                    h_t = torch.load(sp, weights_only=True)
                    try:
                        sp.unlink()
                    except OSError:
                        pass
                hin_list = [h_t[w : w + 1] for w in range(NCAL)]
                state = ckpt.layer_state(L, keep_on_disk=False)  # drops raw ~0.96 GB layer file immediately!
                layer = st.layer({k: v.clone() for k, v in state.items()}, L)
                layer.requires_grad_(False)
                H, G = layer_stats_gemma4(st, L, layer, hin_list, G)
                del layer, hin_list, h_t
                gc.collect()
                torch.cuda.empty_cache()
                ts = time.perf_counter() - t2
                if done(L):
                    msg = "already encoded"
                else:
                    msg = encode_layer_gemma4(L, H, state, st, K, search, table32, res, CODES)
                log.save(res)
                log.say(f"[layer {L:02d}] stats {ts:.0f}s; {msg}")
                del H, state
                gc.collect()
                torch.cuda.empty_cache()

            B = s0
            save_atomic(dict(bottom=B, G=G, ids_sha256_int32=ids_sha), gpath)
            try:
                ck(s0).unlink()
            except OSError:
                pass
            segments += 1
            log.say(f"[layers {s0}-{s0 + SEGMENT - 1}] done ({time.perf_counter() - t1:.0f}s; run {time.perf_counter() - t0:.0f}s)")

        res["body_seconds"] = res.get("body_seconds", 0) + time.perf_counter() - t0
        log.save(res)
        log.say(f"[body] ALL {NLAYERS} layers encoded! ({time.perf_counter() - t0:.0f}s)")
    finally:
        prefetcher.close()


def assemble_gemma4(work: Path, ckpt: StreamingGemma4Checkpoint, out_path: Path, body_K: int = 6, emb_K: int = 6, head_K: int = 6):
    CODES = work / "codes"
    cfg = ckpt.config
    names = body_names_gemma4(cfg)
    tables = load_tables()
    rec = json.loads((work / "convert.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    w = Writer(partial)
    tensors, vectors = [], []

    z, zL = None, None
    for name in names:
        L = int(name.split(".")[1])
        key = name.split(".", 2)[2].replace(".", "__")
        K = body_K
        if zL != L:
            if z is not None:
                z.close()
            z, zL = np.load(CODES / f"layer_{L:02d}.npz"), L
        rows, cols = (int(x) for x in z[key + "__shape"])
        words = pack_warp(z[f"{key}__sym{K}"], rows, cols, K).astype("<u4")
        stream_off = w.section(words)
        lut_off = w.section(tables[K].astype("<u2"))
        scale_off = w.section(z[f"{key}__sc{K}"].astype("<u2"))
        tensors.append(dict(
            name=name, role="body", rows=rows, cols=cols, physical_rows=rows, l=STATE_BITS, d=2, t=T, bits=K,
            start="zero", layout="warp", rot_in=rotation(cols // 512, 0), rot_out=rotation(rows // 512, cols),
            lut_off=lut_off, scale_off=scale_off, stream_off=stream_off, stream_bytes=int(words.nbytes),
            rar=None, bias_off=0, proxy=float(rec["body"][name][str(K)]["p_in"]), encoder="yskn",
        ))
        del words
    if z is not None:
        z.close()

    # lm_head
    zh = np.load(CODES / f"lm_head_k{head_K}.npz")
    words = pack_warp(zh["sym"], VOCAB, H_PAD, head_K).astype("<u4")
    stream_off = w.section(words)
    lut_off = w.section(tables[head_K].astype("<u2"))
    scale_off = w.section(zh["sc"].astype("<u2"))
    tensors.append(dict(
        name="lm_head", role="head", rows=VOCAB, cols=H_PAD, physical_rows=VOCAB, l=STATE_BITS, d=2, t=T, bits=head_K,
        start="zero", layout="warp", rot_in=rotation(H_PAD // 512, 0), rot_out=None,
        lut_off=lut_off, scale_off=scale_off, stream_off=stream_off, stream_bytes=int(words.nbytes),
        rar=None, bias_off=0, proxy=float(zh["proxy"][0]), encoder="yskn",
    ))
    del words

    # embed_tokens
    ze = np.load(CODES / f"embed_tokens_k{emb_K}.npz")
    words = pack_row(ze["sym"], VOCAB, H_PAD, emb_K).astype("<u4")
    tensors.append(dict(
        name="embed_tokens", role="embedding", rows=VOCAB, cols=H_PAD, physical_rows=VOCAB, l=STATE_BITS, d=2, t=T, bits=emb_K,
        start="zero", layout="row", rot_in=rotation(H_PAD // 512, 0), rot_out=None,
        stream_off=w.section(words), stream_bytes=int(words.nbytes),
        lut_off=w.section(tables[emb_K].astype("<u2")), scale_off=w.section(ze["sc"].astype("<u2")),
        rar=None, bias_off=0, encoder="yskn",
    ))
    del words

    # Small vectors saved inside layer_{L:02d}.npz
    for i in range(NLAYERS):
        with np.load(CODES / f"layer_{i:02d}.npz") as zl:
            for _, vec_name, _ in SMALL_TENSORS:
                arr = zl["vec__" + vec_name.replace(".", "__")]
                vectors.append(dict(name=f"layers.{i}.{vec_name}", off=w.section(arr), n=int(arr.size), dtype="bf16"))

    fnorm = pad_vec_bf16(ckpt.get_final_norm(), True).view(torch.int16).numpy()
    vectors.append(dict(name="norm", off=w.section(fnorm), n=int(fnorm.size), dtype="bf16"))

    model_hdr = dict(
        arch="gemma4",
        layers=NLAYERS,
        hidden=H_PAD,
        logical_hidden=H_ORIG,
        ffn=FFN,
        heads=cfg["num_attention_heads"],
        kv_heads=cfg["num_key_value_heads"],
        global_kv_heads=cfg["num_global_key_value_heads"],
        head_dim=cfg["head_dim"],
        global_head_dim=cfg["global_head_dim"],
        sliding_window=cfg["sliding_window"],
        vocab=VOCAB,
        eps=cfg["rms_norm_eps"],
        rope_theta=float(cfg["rope_parameters"]["sliding_attention"]["rope_theta"]),
        global_rope_theta=float(cfg["rope_parameters"]["full_attention"]["rope_theta"]),
        global_partial_rotary_factor=float(cfg["rope_parameters"]["full_attention"]["partial_rotary_factor"]),
        final_logit_softcapping=float(cfg["final_logit_softcapping"]),
        tie_embeddings=True,
        layer_types=cfg["layer_types"],
        source=ckpt.source_name(),
    )
    data_sha = w.finish(dict(model=model_hdr, tensors=tensors, vectors=vectors))
    partial.replace(out_path)
    receipt = dict(
        file=out_path.name,
        bytes=out_path.stat().st_size,
        gib=round(out_path.stat().st_size / (1024 ** 3), 3),
        sha256=sha256_file(out_path),
        data_sha256=data_sha,
        body_bits=body_K,
        head_bits=head_K,
        embedding_bits=emb_K,
        seconds=round(time.perf_counter() - t0, 1),
    )
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def convert_bdraft2(drafter_dir: Path, ckpt: StreamingGemma4Checkpoint, out_yskn: Path, out_shead: Path, search, tables: dict, K: int = 8):
    """Convert the Gemma 4 31B block drafter checkpoint -> gemma4_bdraft2_k8.yskn + optional .shead."""
    st_file = drafter_dir / "model.safetensors"
    if not st_file.exists():
        raise SystemExit(f"missing {st_file}")
    t0 = time.perf_counter()
    print(f"[bdraft2] loading {st_file}...", flush=True)
    with open(st_file, "rb") as f:
        hlen = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen

    dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}

    def get_t(name: str) -> torch.Tensor:
        e = hdr[name]
        b0, b1 = e["data_offsets"]
        with open(st_file, "rb") as f:
            f.seek(base + b0)
            buf = bytearray(f.read(b1 - b0))
        return torch.frombuffer(buf, dtype=dt_map[e["dtype"]]).reshape(e["shape"]).clone()

    table32 = torch.from_numpy(tables[K].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda()
    out_yskn.parent.mkdir(parents=True, exist_ok=True)
    out_shead.parent.mkdir(parents=True, exist_ok=True)
    partial = out_yskn.with_name(out_yskn.name + ".partial")
    w = Writer(partial)
    tensors, vectors = [], []

    def add_bdr_matrix(yskn_name: str, W_padded: torch.Tensor):
        """bdraft2 uses input-side H512 rotation ONLY (rot_out=None), matching q35_bdraft.cu!"""
        m, n = W_padded.shape
        assert m % 64 == 0 and n % 512 == 0, f"{yskn_name}: bad shape {(m, n)}"
        si = torch.from_numpy(sign_vectors(n, 0)[0]).cuda()
        wr = fwht512_rows(W_padded.cuda().float(), si)
        s16 = row_scale16(wr)
        s = s16.float()
        inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
        sym = np.empty((m, n // 2), sym_dtype(K))
        q = torch.empty_like(wr)
        with torch.inference_mode():
            for b0 in range(0, n, T):
                z = (wr[:, b0 : b0 + T] * inv[:, None]).contiguous()
                sb = search(z, None, table32, K, 0)
                sym[:, b0 // 2 : b0 // 2 + STEPS] = sb.cpu().numpy().astype(sym_dtype(K))
                q[:, b0 : b0 + T] = decode_block(sb.long(), table32, s, K)
        rel = _lc.rel_mse(wr, q)
        words = pack_warp(sym, m, n, K).astype("<u4")
        tensors.append(dict(
            name=yskn_name, role="body", rows=m, cols=n, physical_rows=m, l=STATE_BITS, d=2, t=T, bits=K,
            start="zero", layout="warp", rot_in=rotation(n // 512, 0), rot_out=None,
            stream_off=w.section(words), stream_bytes=int(words.nbytes),
            lut_off=w.section(tables[K].astype("<u2")),
            scale_off=w.section(s16.cpu().numpy().astype(np.float16).view(np.uint16).astype("<u2")),
            rar=None, bias_off=0, proxy=rel, encoder="yskn",
        ))
        del wr, q, words
        return rel

    # 1. fc: [5376, 5 * 5376] -> [5632, 5 * 5632]
    fc_raw = get_t("fc.weight")  # [5376, 26880]
    fc_pad = torch.zeros((H_PAD, 5 * H_PAD), dtype=torch.float32)
    for k in range(5):
        fc_pad[:H_ORIG, k * H_PAD : k * H_PAD + H_ORIG] = fc_raw[:, k * H_ORIG : (k + 1) * H_ORIG].float()
    rel_fc = add_bdr_matrix("bdraft2.fc", fc_pad)
    print(f"[dflash2] fc encoded (rel_mse={rel_fc:.6f})", flush=True)
    del fc_raw, fc_pad

    # 2. 5 draft layers
    mat_map = [
        ("q", "self_attn.q_proj.weight"),
        ("k", "self_attn.k_proj.weight"),
        ("v", "self_attn.v_proj.weight"),
        ("o", "self_attn.o_proj.weight"),
        ("gate", "mlp.gate_proj.weight"),
        ("up", "mlp.up_proj.weight"),
        ("down", "mlp.down_proj.weight"),
        ("akp", "attention_conv.kernel_projection.weight"),  # [1344, 5376] -> [1344, 5632] (1344 = 21 * 64!)
        ("mkp", "mlp_conv.kernel_projection.weight"),
    ]
    for i in range(5):
        rels = []
        for short, suf in mat_map:
            wt = get_t(f"layers.{i}.{suf}")
            m0, n0 = wt.shape
            m = H_PAD if m0 == H_ORIG else m0
            n = H_PAD if n0 == H_ORIG else n0
            wp = torch.zeros((m, n), dtype=torch.float32)
            wp[:m0, :n0] = wt.float()
            rels.append(add_bdr_matrix(f"bdraft2.layers.{i}.{short}", wp))
            del wt, wp
        print(f"[dflash2] layer {i} encoded (max rel_mse={max(rels):.6f})", flush=True)

    # 3. Vectors
    def add_vec(name: str, v_bf16: torch.Tensor):
        arr = v_bf16.to(torch.bfloat16).contiguous().view(torch.int16).numpy()
        vectors.append(dict(name=name, off=w.section(arr), n=int(arr.size), dtype="bf16"))

    add_vec("bdraft2.hidden_norm", pad_vec_bf16(get_t("hidden_norm.weight"), True))
    add_vec("bdraft2.norm", pad_vec_bf16(get_t("norm.weight"), True))
    for i in range(5):
        pf = f"bdraft2.layers.{i}."
        add_vec(pf + "ln1", pad_vec_bf16(get_t(f"layers.{i}.input_layernorm.weight"), True))
        add_vec(pf + "ln2", pad_vec_bf16(get_t(f"layers.{i}.post_attention_layernorm.weight"), True))
        add_vec(pf + "q_norm", get_t(f"layers.{i}.self_attn.q_norm.weight"))
        add_vec(pf + "k_norm", get_t(f"layers.{i}.self_attn.k_norm.weight"))
        for bname, ckname in (("abase", "attention_conv.base_kernel"), ("mbase", "mlp_conv.base_kernel")):
            bk = get_t(f"layers.{i}.{ckname}")  # [2, 2, 5376]
            bkp = torch.zeros((2, 2, H_PAD), dtype=torch.bfloat16)
            bkp[:, :, :H_ORIG] = bk
            add_vec(pf + bname, bkp.reshape(-1))

    # Candidate selector: hp [256, 5376] -> [256, 5632], pred [262144, 256], succ [262144, 256]
    hp = get_t("candidate_selector.hidden_projection.weight")
    hpp = torch.zeros((256, H_PAD), dtype=torch.bfloat16)
    hpp[:, :H_ORIG] = hp
    add_vec("bdraft2.sel.hp", hpp.reshape(-1))
    add_vec("bdraft2.sel.pred", get_t("candidate_selector.predecessor_codebook").reshape(-1))
    add_vec("bdraft2.sel.succ", get_t("candidate_selector.successor_codebook").reshape(-1))

    dcfg = json.loads((drafter_dir / "config.json").read_text(encoding="utf-8"))
    tl = dcfg["transformer_layer_config"]
    model_hdr = dict(
        arch="gemma4_bdraft2",
        layers=5,
        hidden=H_PAD,
        logical_hidden=H_ORIG,
        ffn=FFN,
        heads=tl["num_attention_heads"],
        kv_heads=tl["num_key_value_heads"],
        head_dim=tl["head_dim"],
        vocab=VOCAB,
        eps=tl["rms_norm_eps"],
        rope_theta=float(tl["rope_parameters"]["rope_theta"]),
        sliding_window=tl["sliding_window"],
        block_size=dcfg["block_size"],
        mask_token_id=dcfg["mask_token_id"],
        conv_group_size=dcfg["conv_group_size"],
        conv_kernel_size=dcfg["conv_kernel_size"],
        selector_rank=dcfg["selector_rank"],
        selector_top_k=dcfg["selector_top_k"],
        target_layer_ids=[i - 1 for i in dcfg["aux_hidden_state_layer_ids"]],  # [0, 16, 28, 46, 58]
        tie_embeddings=False,
        source="RedHatAI/gemma-4-31B-it-speculator.dflash2",
    )
    w.finish(dict(model=model_hdr, tensors=tensors, vectors=vectors))
    partial.replace(out_yskn)
    print(f"[dflash2] wrote {out_yskn.name} ({out_yskn.stat().st_size / 1e9:.3f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 4. Build SHEAD001 fast SVD-512 + INT8 rescore head from Gemma 4 tied embed_tokens [262144, 5376 -> 5632]
    if not out_shead.exists():
        ts = time.perf_counter()
        print(f"[shead] computing rank-512 SVD + INT8 rescore tables for {out_shead.name}...", flush=True)
        W_emb = ckpt.get_embed_tokens()  # [262144, 5376] bf16
        Wp = torch.zeros((VOCAB, H_PAD), dtype=torch.float32, device="cuda")
        Wp[:, :H_ORIG] = W_emb.cuda().float()
        torch.manual_seed(2026)
        U, S, Vh = torch.svd_lowrank(Wp, q=536, niter=4)
        R = 512
        bt = Vh[:, :R].t().contiguous().cpu().numpy().astype("<f4")  # [512, 5632]
        A_fp = (U[:, :R] * S[:R]).float()                            # [262144, 512]
        a_sc = (A_fp.abs().amax(dim=1).clamp(min=1e-12) / 127.0).float()
        a_q = torch.clamp(torch.round(A_fp / a_sc[:, None]), -127, 127).to(torch.int8).cpu().numpy()
        a_sc_np = a_sc.cpu().numpy().astype("<f4")
        del U, S, Vh, A_fp, a_sc

        w_sc = (Wp.abs().amax(dim=1).clamp(min=1e-12) / 127.0).float()
        w_q = torch.clamp(torch.round(Wp / w_sc[:, None]), -127, 127).to(torch.int8).cpu().numpy()
        w_sc_np = w_sc.cpu().numpy().astype("<f4")
        del Wp, w_sc
        torch.cuda.empty_cache()

        tmp_sh = out_shead.with_suffix(".tmp")
        with open(tmp_sh, "wb") as f:
            f.write(b"SHEAD001")
            f.write(struct.pack("<iiii", VOCAB, H_PAD, R, 0))
            f.write(bt.tobytes())
            f.write(a_q.tobytes())
            f.write(a_sc_np.tobytes())
            f.write(w_q.tobytes())
            f.write(w_sc_np.tobytes())
        tmp_sh.replace(out_shead)
        print(f"[shead] wrote {out_shead.name} ({out_shead.stat().st_size / 1e9:.3f} GB) in {time.perf_counter() - ts:.1f}s", flush=True)


def selftest_gemma4(ckpt: StreamingGemma4Checkpoint, search, tables: dict, cal_path: Path):
    """Gate check before full conversion: verify NativeSearch + 5376->5632 padded two-sided 3-bit quantization on real Gemma 4 layers."""
    print("=== selftest_gemma4 ===", flush=True)
    table32 = {k: torch.from_numpy(tables[k].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda() for k in (6, 8)}
    gen = torch.Generator(device="cpu").manual_seed(20261129)
    for K in (6, 8):
        z = torch.randn((32, T), generator=gen).cuda().contiguous()
        x = search(z, None, table32[K], K, 0)
        y = TS.reference_search(z, None, table32[K], K, 0)
        assert bool((x == y).all()), f"NativeSearch mismatch at K={K}"
    print("[ok] NativeSearch matches reference_search bit-for-bit on K=6, K=8", flush=True)

    # Test real Gemma 4 layer 59 (global k_eq_v) and layer 58 (sliding) with 5376 -> 5632 padding!
    st = Gemma4Layers(ckpt)
    cal = torch.from_numpy(np.load(cal_path)[:4].astype(np.int64))
    emb = ckpt.get_embed_tokens()
    embed_scale = torch.tensor(H_ORIG ** 0.5, dtype=torch.bfloat16)
    h_in = (torch.nn.functional.embedding(cal, emb) * embed_scale).contiguous()
    del emb

    for li in (58, 59):
        state = ckpt.layer_state(li, keep_on_disk=True)
        layer = st.layer({k: v.clone() for k, v in state.items()}, li)
        layer.requires_grad_(False)
        with torch.no_grad():
            y_ref = st.forward(layer, h_in[:2].cuda()).cpu()
        G_dummy = [torch.randn_like(h_in[w : w + 1]) * 0.01 for w in range(4)]
        H, _ = layer_stats_gemma4(st, li, layer, [h_in[w : w + 1] for w in range(4)], G_dummy)
        layer.cpu()
        torch.cuda.empty_cache()

        # Quantize q_proj ([8192 or 16384, 5376->5632]), o_proj, and down_proj at K=6 and replace weights in layer!
        for name in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
            Wb = state[name + ".weight"]
            m0, n0 = Wb.shape
            Wp = pad_weight_f32(Wb, device="cuda")
            m, n = Wp.shape
            si, so = (torch.from_numpy(s).cuda() for s in sign_vectors(n, m))
            Wr = rotate_weight(Wp, si, so)
            del Wp
            hi0 = rotate_stat(pad_stat_f32(H["HI0"][H["grp"][name]], device="cuda"), si).double()
            hi1 = rotate_stat(pad_stat_f32(H["HI1"][name], device="cuda"), si).double()
            ho1 = rotate_stat(pad_stat_f32(H["HO1"][name], device="cuda"), so).double()
            sym, s16_bits, r = encode_body_matrix(Wr, hi0, hi1, ho1, search, table32[6], 6, m)
            del Wr, hi0, hi1, ho1
            # Reconstruct dequantized unpadded weight Q_orig [m0, n0]
            s_t = torch.from_numpy(s16_bits.view(np.float16).astype(np.float32)).cuda()
            sym_t = torch.from_numpy(sym.astype(np.int64)).cuda()
            Qr = torch.empty((m, n), device="cuda", dtype=torch.float32)
            for b0 in range(0, n, T):
                Qr[:, b0 : b0 + T] = decode_block(sym_t[:, b0 // 2 : b0 // 2 + STEPS], table32[6], s_t, 6)
            Q_unrot = inverse_rotate(Qr, si, so)[:m0, :n0].to(torch.bfloat16).cpu()
            layer.get_submodule(name).weight.data.copy_(Q_unrot)
            del Qr, Q_unrot, s_t, sym_t, si, so
            torch.cuda.empty_cache()
            print(f"  layer {li} {name}: K=6 p_in={r['p_in']:.5f} p_two={r['p_two']:.5f}", flush=True)
            assert r["p_in"] < 0.04, f"unexpectedly large p_in={r['p_in']}"

        layer.cuda()
        with torch.no_grad():
            y_q = st.forward(layer, h_in[:2].cuda()).cpu()
        cos = torch.nn.functional.cosine_similarity(y_ref.float().reshape(-1, H_ORIG), y_q.float().reshape(-1, H_ORIG), dim=-1).mean().item()
        print(f"[ok] layer {li} ({ckpt.config['layer_types'][li]}) 3-bit K=6 output cosine similarity = {cos:.6f}", flush=True)
        assert cos > 0.995
        del layer, state, H
        torch.cuda.empty_cache()
    print("=== selftest_gemma4 PASSED ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "bdraft2", "convert", "assemble", "all_step"])
    ap.add_argument("--root", default="gemma4_31b")
    ap.add_argument("--work", default="gemma4_31b/work_k6")
    ap.add_argument("--calibration", default="gemma4_31b/calibration_gemma4_64w.npy")
    ap.add_argument("--native", default="tools/convert/native/build/bin/yskn_trellis.dll")
    ap.add_argument("--bits", default="6")
    ap.add_argument("--head-bits", type=int, default=6)
    ap.add_argument("--embedding-bits", type=int, default=6)
    ap.add_argument("--max-segments", type=int, default=0)
    ap.add_argument("--soft-limit-min", type=float, default=24.0)
    ap.add_argument("--out", default="gemma4_31b/pack/gemma4_31b_k6.yskn")
    ap.add_argument("--drafter-dir", default="")
    ap.add_argument("--delete-drafter-raw", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    log = Log(work)
    ckpt = StreamingGemma4Checkpoint(root / "meta", root / "layer_cache")
    search = TS.load(a.native, allow_reference=False, say=log.say)
    tables = load_tables()
    drafter_dir = Path(a.drafter_dir) if a.drafter_dir else (root / "bdraft2_ckpt")

    if a.cmd == "selftest":
        selftest_gemma4(ckpt, search, tables, Path(a.calibration))
    elif a.cmd == "bdraft2":
        convert_bdraft2(
            drafter_dir,
            ckpt,
            root / "pack" / "gemma4_bdraft2_k8.yskn",
            root / "pack" / "gemma4_bdraft2_k8.shead",
            search,
            tables,
            K=8,
        )
        if a.delete_drafter_raw:
            raw = drafter_dir / "model.safetensors"
            if raw.exists():
                raw.unlink()
                print("[bdraft2] unlinked raw model.safetensors", flush=True)
    elif a.cmd == "convert":
        convert_embedding_gemma4(work, ckpt, log, search, tables, K=a.embedding_bits)
        convert_body_gemma4(a, ckpt, log, search, tables)
    elif a.cmd == "assemble":
        assemble_gemma4(work, ckpt, Path(a.out), body_K=int(a.bits), emb_K=a.embedding_bits, head_K=a.head_bits)
    elif a.cmd == "all_step":
        out_bdr = root / "pack" / "gemma4_bdraft2_k8.yskn"
        if not out_bdr.exists():
            selftest_gemma4(ckpt, search, tables, Path(a.calibration))
            convert_bdraft2(
                drafter_dir,
                ckpt,
                out_bdr,
                root / "pack" / "gemma4_bdraft2_k8.shead",
                search,
                tables,
                K=8,
            )
            if a.delete_drafter_raw:
                raw = drafter_dir / "model.safetensors"
                if raw.exists():
                    raw.unlink()
                    print("[bdraft2] unlinked raw model.safetensors", flush=True)
        convert_embedding_gemma4(work, ckpt, log, search, tables, K=a.embedding_bits)
        convert_body_gemma4(a, ckpt, log, search, tables)


if __name__ == "__main__":
    main()
