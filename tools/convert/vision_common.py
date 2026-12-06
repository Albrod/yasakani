#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""vision_common.py — Pure NumPy/stdlib shared I/O, hashing, alignment, BF16, and safetensors utilities.

Shared across YASAKANI Vision tower converters (``inkling2_vision_convert.py``, ``q4_vision_convert.py``).
Importing this module never requires PyTorch or the third-party ``safetensors`` package.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from .lnord_common import pad_k_to_32, rel_mse
except ImportError:
    from lnord_common import pad_k_to_32, rel_mse

DEFAULT_CHUNK_BYTES: int = 8 << 20
_MAX_SAFETENSORS_HEADER_BYTES: int = 256 << 20

_ST_DTYPE_INFO: Dict[str, Tuple[str, int]] = {
    "F64": ("<f8", 8),
    "F32": ("<f4", 4),
    "F16": ("<f2", 2),
    "BF16": ("<u2", 2),
    "I64": ("<i8", 8),
    "U64": ("<u8", 8),
    "I32": ("<i4", 4),
    "U32": ("<u4", 4),
    "I16": ("<i2", 2),
    "U16": ("<u2", 2),
    "I8": ("i1", 1),
    "U8": ("u1", 1),
    "BOOL": ("?", 1),
    "F8_E4M3": ("u1", 1),
    "F8_E5M2": ("u1", 1),
}

_SINGLE_SHARD_CANDIDATES: Tuple[str, ...] = (
    "model.safetensors",
    "model-00001-of-00001.safetensors",
)


def atomic_write_text(path: Union[Path, str], text: str, *, encoding: str = "utf-8") -> None:
    """Atomically write LF-normalized text via a sibling ``.tmp`` file and ``os.replace()``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with open(tmp, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def atomic_write_bytes(
    path: Union[Path, str],
    writer_fn: Union[Callable[[BinaryIO], None], bytes, bytearray, memoryview],
) -> None:
    """Atomically write binary content via a sibling ``.tmp`` file, ``fsync()``, and ``os.replace()``.

    ``writer_fn`` may be either a callable receiving an open writable binary file object or raw bytes.
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            if callable(writer_fn):
                writer_fn(f)
            else:
                f.write(writer_fn)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def sha256_file(path: Union[Path, str], *, chunk_bytes: int = DEFAULT_CHUNK_BYTES) -> str:
    """Stream-compute the lowercase SHA-256 hex digest of a file."""
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_range(
    path: Union[Path, str],
    offset: int,
    length: int,
    *,
    chunk_bytes: int = DEFAULT_CHUNK_BYTES,
) -> str:
    """Stream-compute the lowercase SHA-256 hex digest of ``[offset, offset + length)``."""
    if offset < 0 or length < 0:
        raise ValueError(f"offset and length must be >= 0, got offset={offset}, length={length}")
    if chunk_bytes <= 0:
        raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        left = length
        while left > 0:
            buf = f.read(min(chunk_bytes, left))
            if not buf:
                raise EOFError(f"{path}: truncated inside byte range [{offset}, {offset + length})")
            h.update(buf)
            left -= len(buf)
    return h.hexdigest()


def align_up(n: int, align: int = 64) -> int:
    """Round non-negative integer ``n`` up to the next multiple of positive ``align``."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if align <= 0:
        raise ValueError(f"align must be > 0, got {align}")
    rem = n % align
    return n if rem == 0 else n + (align - rem)


def write_aligned_padding(f: BinaryIO, align: int = 64) -> int:
    """Write zero bytes to advance ``f`` to the next ``align``-byte boundary; return bytes written."""
    pos = f.tell()
    pad = align_up(pos, align) - pos
    if pad:
        f.write(b"\x00" * pad)
    return pad


def to_bf16_u16(arr: Any) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to round-to-nearest-even ``uint16`` BF16 bit patterns."""
    if not isinstance(arr, np.ndarray):
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and isinstance(arr, torch_mod.Tensor):
            return arr.detach().to(torch_mod.bfloat16).contiguous().view(torch_mod.uint16).cpu().numpy()
        arr = np.asarray(arr)
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    with np.errstate(over="ignore"):
        rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        rounded = np.where(is_nan, np.uint16(0x7FC0), rounded).astype(np.uint16)
    return rounded


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype="<u2").astype(np.uint32) << np.uint32(16)).view(np.float32)


def _matches_prefixes(name: str, prefixes: Optional[Sequence[str]]) -> bool:
    if not prefixes:
        return True
    return any(name.startswith(p) for p in prefixes)


class SafetensorsShardIndex:
    """Lazy pure-stdlib/NumPy reader for sharded or single-file safetensors checkpoints.

    Supports either a directory with ``model.safetensors.index.json``, a directory with a single
    ``model.safetensors`` / ``model-00001-of-00001.safetensors``, or a direct ``.safetensors`` file path.
    Filters keys to ``prefixes`` (default: ``("model.visual.", "visual.")``) and reads only headers and
    requested tensor byte ranges on demand.
    """

    def __init__(
        self,
        model_dir: Union[Path, str],
        *,
        prefixes: Optional[Sequence[str]] = ("model.visual.", "visual."),
    ) -> None:
        self.root = Path(model_dir)
        self.prefixes: Tuple[str, ...] = tuple(prefixes) if prefixes else ()
        self._headers: Dict[str, Tuple[int, Dict[str, Any], int]] = {}
        self._files: Dict[str, BinaryIO] = {}
        self._weight_map: Dict[str, str] = {}

        if self.root.is_file():
            self._base_dir = self.root.parent
            shard_name = self.root.name
            _, hdr, _ = self._load_header(shard_name)
            for k in hdr:
                if k == "__metadata__":
                    continue
                if _matches_prefixes(k, self.prefixes):
                    self._weight_map[k] = shard_name
        elif self.root.is_dir():
            self._base_dir = self.root
            idx_path = self.root / "model.safetensors.index.json"
            if idx_path.is_file():
                raw_idx = json.loads(idx_path.read_text(encoding="utf-8"))
                wm = raw_idx.get("weight_map")
                if not isinstance(wm, dict):
                    raise ValueError(f"{idx_path}: missing 'weight_map' object")
                for k, shard_name in wm.items():
                    if _matches_prefixes(k, self.prefixes):
                        self._validate_shard_name(shard_name)
                        self._weight_map[k] = shard_name
            else:
                shard_name = self._find_single_shard(self.root)
                _, hdr, _ = self._load_header(shard_name)
                for k in hdr:
                    if k == "__metadata__":
                        continue
                    if _matches_prefixes(k, self.prefixes):
                        self._weight_map[k] = shard_name
        else:
            raise FileNotFoundError(f"Safetensors path not found: {self.root}")

    @staticmethod
    def _find_single_shard(folder: Path) -> str:
        for cand in _SINGLE_SHARD_CANDIDATES:
            if (folder / cand).is_file():
                return cand
        st_files = sorted(p.name for p in folder.glob("*.safetensors") if p.is_file())
        if len(st_files) == 1:
            return st_files[0]
        raise FileNotFoundError(f"No model.safetensors.index.json or single .safetensors file in {folder}")

    def _validate_shard_name(self, shard_name: str) -> Path:
        if not isinstance(shard_name, str) or not shard_name:
            raise ValueError(f"Invalid shard filename: {shard_name!r}")
        p = (self._base_dir / shard_name).resolve()
        base = self._base_dir.resolve()
        try:
            p.relative_to(base)
        except ValueError as exc:
            raise ValueError(f"Shard path escapes checkpoint directory: {shard_name!r}") from exc
        return p

    def _open_shard(self, shard_name: str) -> BinaryIO:
        fp = self._files.get(shard_name)
        if fp is None or fp.closed:
            shard_path = self._validate_shard_name(shard_name)
            fp = open(shard_path, "rb")
            self._files[shard_name] = fp
        return fp

    def _load_header(self, shard_name: str) -> Tuple[int, Dict[str, Any], int]:
        cached = self._headers.get(shard_name)
        if cached is not None:
            return cached
        fp = self._open_shard(shard_name)
        fp.seek(0, os.SEEK_END)
        file_size = fp.tell()
        if file_size < 8:
            raise ValueError(f"{shard_name}: file too small to be safetensors ({file_size} bytes)")
        fp.seek(0)
        hlen = int.from_bytes(fp.read(8), "little")
        if hlen <= 0 or hlen > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hlen > file_size:
            raise ValueError(f"{shard_name}: invalid safetensors header length {hlen} (file size {file_size})")
        hdr = json.loads(fp.read(hlen).decode("utf-8"))
        if not isinstance(hdr, dict):
            raise ValueError(f"{shard_name}: safetensors header is not a JSON object")
        info = (8 + hlen, hdr, file_size)
        self._headers[shard_name] = info
        return info

    def keys(self) -> List[str]:
        """Return sorted matching tensor names."""
        return sorted(self._weight_map.keys())

    def __len__(self) -> int:
        return len(self._weight_map)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._weight_map

    def tensor_meta(self, name: str) -> Dict[str, Any]:
        """Return shard metadata and exact byte offsets for tensor ``name``."""
        if name not in self._weight_map:
            raise KeyError(name)
        shard_name = self._weight_map[name]
        base, hdr, file_size = self._load_header(shard_name)
        entry = hdr.get(name)
        if not isinstance(entry, dict):
            raise KeyError(f"{name} missing from header of {shard_name}")
        b0, b1 = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        if b0 < 0 or b1 < b0 or base + b1 > file_size:
            raise ValueError(f"{shard_name}:{name}: invalid data_offsets [{b0}, {b1}] for file size {file_size}")
        return {
            "shard": shard_name,
            "dtype": str(entry["dtype"]),
            "shape": [int(d) for d in entry["shape"]],
            "data_offsets": [b0, b1],
            "file_offset": base + b0,
            "nbytes": b1 - b0,
        }

    def load_raw(self, name: str) -> bytes:
        """Read the exact raw payload bytes of tensor ``name`` from disk."""
        meta = self.tensor_meta(name)
        fp = self._open_shard(meta["shard"])
        fp.seek(meta["file_offset"])
        data = fp.read(meta["nbytes"])
        if len(data) != meta["nbytes"]:
            raise EOFError(f"{meta['shard']}:{name}: expected {meta['nbytes']} bytes, got {len(data)}")
        return data

    def load_tensor(self, name: str, *, dtype: Optional[Union[str, np.dtype]] = None) -> np.ndarray:
        """Load tensor ``name`` as a contiguous NumPy array.

        ``BF16`` tensors decode losslessly to ``float32`` by default; pass ``dtype="bf16_u16"`` or
        ``dtype="raw"`` to obtain raw ``uint16`` BF16 bits without conversion.
        """
        meta = self.tensor_meta(name)
        st_dtype = meta["dtype"]
        shape = meta["shape"]
        if st_dtype not in _ST_DTYPE_INFO:
            raise ValueError(f"{name}: unsupported safetensors dtype {st_dtype!r}")
        np_dt_str, itemsize = _ST_DTYPE_INFO[st_dtype]
        expected_bytes = math.prod(shape) * itemsize if shape else itemsize
        if meta["nbytes"] != expected_bytes:
            raise ValueError(f"{name}: byte count {meta['nbytes']} != shape {shape} * {itemsize}")

        raw = self.load_raw(name)
        arr = np.frombuffer(raw, dtype=np_dt_str).reshape(shape).copy()

        req = dtype.lower() if isinstance(dtype, str) else dtype
        if st_dtype == "BF16":
            if req in ("bf16_u16", "raw", "uint16", "u2", "<u2"):
                return arr
            arr = _bf16_u16_to_f32(arr)
            if req is None:
                return arr
        if req is None or req == "raw":
            return arr
        if req == "bf16_u16":
            return to_bf16_u16(arr)
        alias_map = {
            "f32": np.float32,
            "fp32": np.float32,
            "float32": np.float32,
            "f16": np.float16,
            "fp16": np.float16,
            "float16": np.float16,
            "f64": np.float64,
            "fp64": np.float64,
            "float64": np.float64,
        }
        target_dt = alias_map.get(req, req) if isinstance(req, str) else req
        return np.ascontiguousarray(arr.astype(target_dt))

    def close(self) -> None:
        """Close all open shard file handles."""
        for fp in self._files.values():
            try:
                if not fp.closed:
                    fp.close()
            except OSError:
                pass
        self._files.clear()

    def __enter__(self) -> "SafetensorsShardIndex":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "DEFAULT_CHUNK_BYTES",
    "SafetensorsShardIndex",
    "align_up",
    "atomic_write_bytes",
    "atomic_write_text",
    "pad_k_to_32",
    "rel_mse",
    "sha256_file",
    "sha256_range",
    "to_bf16_u16",
    "write_aligned_padding",
]
