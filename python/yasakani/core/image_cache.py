# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Unified byte-budget LRU and atomic disk cache for encoded visual feature arrays."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import threading
from typing import Callable, Dict, Optional

import numpy as np

DEFAULT_MAX_CACHE_BYTES: int = 512 * 1024 * 1024
_UNSAFE_FILENAME_CHARS = frozenset('/\\:*?"<>|\0')


@dataclass(frozen=True)
class CachedVisualEntry:
    """One cached visual feature bundle (BF16 feature rows plus optional grid and MRoPE positions)."""

    features: np.ndarray                         # uint16 [N, D] (BF16 bits, write=False recommended)
    grid: Optional[np.ndarray] = None            # int32 [2] or [3]
    positions: Optional[np.ndarray] = None       # int32 [3, N] (MRoPE positions)
    nbytes: int = 0

    def __post_init__(self) -> None:
        if self.nbytes <= 0:
            total = int(self.features.nbytes)
            if self.grid is not None:
                total += int(self.grid.nbytes)
            if self.positions is not None:
                total += int(self.positions.nbytes)
            object.__setattr__(self, "nbytes", total)


def _disk_stem(key: str) -> str:
    """Return a safe filename stem for ``key`` (preserves SHA-256 hex keys verbatim)."""
    if key and key not in (".", "..") and ".." not in key and not any(ch in _UNSAFE_FILENAME_CHARS for ch in key):
        return key
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class UnifiedImageCache:
    """Thread-safe byte-bounded LRU memory cache with optional atomic ``.npz`` disk persistence.

    Consolidates the duplicated memory/disk cache logic previously spread across
    ``VisionProcessor``, ``Ink2NativeVision``, ``FeatureCache``, and
    ``Qwen4VisionConfig``.
    """

    def __init__(
        self,
        max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        *,
        disk_dir: Optional[Path | str] = None,
        validator: Optional[Callable[[CachedVisualEntry], None]] = None,
        copy_on_put: bool = False,
        savez_fn: Optional[Callable[..., None]] = None,
    ) -> None:
        self.max_bytes: int = max(0, int(max_bytes))
        self.disk_dir: Optional[Path] = Path(disk_dir) if disk_dir is not None else None
        self._validator = validator
        self._copy_on_put: bool = bool(copy_on_put)
        self._savez_fn = savez_fn

        self._lock = threading.RLock()
        self._items: "OrderedDict[str, CachedVisualEntry]" = OrderedDict()
        self._bytes: int = 0
        self._identity: Optional[bytes] = None

        self._hits: int = 0
        self._disk_hits: int = 0
        self._misses: int = 0
        self._puts: int = 0
        self._evictions: int = 0
        self._disk_writes: int = 0
        self._disk_write_errors: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def bytes(self) -> int:
        with self._lock:
            return self._bytes

    @property
    def fingerprint(self) -> Optional[bytes]:
        with self._lock:
            return self._identity

    def set_fingerprint(self, identity: bytes) -> bool:
        """Update the encoder fingerprint; clears in-memory entries and returns ``True`` when it changed."""
        with self._lock:
            if self._identity == identity:
                return False
            self._items.clear()
            self._bytes = 0
            self._identity = identity
            return True

    def _remember_locked(self, key: str, entry: CachedVisualEntry) -> bool:
        old = self._items.pop(key, None)
        if old is not None:
            self._bytes -= old.nbytes
        if entry.nbytes > self.max_bytes:
            return False
        while self._items and self._bytes + entry.nbytes > self.max_bytes:
            _, gone = self._items.popitem(last=False)
            self._bytes -= gone.nbytes
            self._evictions += 1
        self._items[key] = entry
        self._bytes += entry.nbytes
        return True

    def _disk_path(self, key: str) -> Optional[Path]:
        if self.disk_dir is None:
            return None
        return self.disk_dir / (_disk_stem(key) + ".npz")

    def _read_disk(self, key: str) -> Optional[CachedVisualEntry]:
        path = self._disk_path(key)
        if path is None or not path.is_file():
            return None
        try:
            with path.open("rb") as stream, np.load(stream, allow_pickle=False) as stored:
                features = stored["features"].copy()
                grid = stored["grid"].copy() if "grid" in stored.files else None
                positions = stored["positions"].copy() if "positions" in stored.files else None
            if self._copy_on_put:
                features.setflags(write=False)
                if grid is not None:
                    grid.setflags(write=False)
                if positions is not None:
                    positions.setflags(write=False)
            entry = CachedVisualEntry(features=features, grid=grid, positions=positions)
            if self._validator is not None:
                self._validator(entry)
            return entry
        except Exception:
            # Damaged, truncated, or invalid disk cache entry counts as a miss.
            return None

    def _write_disk(self, key: str, entry: CachedVisualEntry) -> None:
        path = self._disk_path(key)
        if path is None:
            return
        payload: Dict[str, np.ndarray] = {"features": entry.features}
        if entry.grid is not None:
            payload["grid"] = entry.grid
        if entry.positions is not None:
            payload["positions"] = entry.positions

        tmp: Optional[str] = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            stem = _disk_stem(key)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=stem[:16] + ".", suffix=".tmp")
            with os.fdopen(fd, "wb") as stream:
                saver = self._savez_fn if self._savez_fn is not None else np.savez
                saver(stream, **payload)
            os.replace(tmp, path)
            tmp = None
            self._disk_writes += 1
        except Exception as ex:
            self._disk_write_errors += 1
            print("note: the image cache was not written (%s)" % ex, file=sys.stderr, flush=True)
        finally:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def get(self, key: str, *, expected_tokens: Optional[int] = None) -> Optional[CachedVisualEntry]:
        """Look up ``key`` in memory, then on disk; returns ``None`` on miss or token-count mismatch."""
        with self._lock:
            entry = self._items.get(key)
            if entry is not None:
                if expected_tokens is not None and entry.features.shape[0] != expected_tokens:
                    self._misses += 1
                    return None
                self._items.move_to_end(key)
                self._hits += 1
                return entry

            entry = self._read_disk(key)
            if entry is None:
                self._misses += 1
                return None
            if expected_tokens is not None and entry.features.shape[0] != expected_tokens:
                self._misses += 1
                return None
            self._remember_locked(key, entry)
            self._hits += 1
            self._disk_hits += 1
            return entry

    def put(self, key: str, entry: CachedVisualEntry, *, write_disk: bool = True) -> bool:
        """Validate and insert ``entry`` into the memory LRU (and optionally write atomically to disk).

        Returns ``True`` if the entry fit into the in-memory budget, ``False`` if it exceeded ``max_bytes``.
        Disk write failures are logged to stderr and never raise.
        """
        if self._validator is not None:
            self._validator(entry)

        if self._copy_on_put:
            feat = np.array(entry.features, copy=True)
            feat.setflags(write=False)
            grid = np.array(entry.grid, copy=True) if entry.grid is not None else None
            if grid is not None:
                grid.setflags(write=False)
            positions = np.array(entry.positions, copy=True) if entry.positions is not None else None
            if positions is not None:
                positions.setflags(write=False)
            entry = CachedVisualEntry(features=feat, grid=grid, positions=positions)

        with self._lock:
            stored = self._remember_locked(key, entry)
            if stored:
                self._puts += 1
            if write_disk and self.disk_dir is not None:
                self._write_disk(key, entry)
            return stored

    def clear(self) -> None:
        """Clear all in-memory cached entries (disk files are left untouched)."""
        with self._lock:
            self._items.clear()
            self._bytes = 0

    def stats(self) -> Dict[str, int]:
        """Return a snapshot of cache occupancy and hit/eviction/disk counters."""
        with self._lock:
            return {
                "entries": len(self._items),
                "bytes": self._bytes,
                "max_bytes": self.max_bytes,
                "hits": self._hits,
                "disk_hits": self._disk_hits,
                "misses": self._misses,
                "puts": self._puts,
                "evictions": self._evictions,
                "disk_writes": self._disk_writes,
                "disk_write_errors": self._disk_write_errors,
            }


__all__ = [
    "DEFAULT_MAX_CACHE_BYTES",
    "CachedVisualEntry",
    "UnifiedImageCache",
]
