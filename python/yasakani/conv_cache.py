"""The conversation cache of an engine that holds one conversation at a time (``serve --conv-cache-mib``).

The engine holds one conversation state.  When a request for another conversation arrives, the state of the one in the engine
is copied to host memory before it is overwritten; when that conversation comes back, the engine puts it back bit for bit and
only the new part of its prompt is read.  Opt-in: off (the engine reads the prompt again) unless a limit is set.

It is an option of the server, not of one engine.  An engine gets it by keeping the contract below (``ENGINE_CONTRACT``); the
Qwen4-35B-A3B engine (:class:`yasakani.qwen4_native.Qwen4Engine`) is the first one.  The engines with --parallel slots
(Qwen3.8) have their own cache in the scheduler, behind the same option (``Scheduler(save_mib=...)``).

The contract (what this module and ``serve`` use of an engine, nothing else):

- ``supports_state`` (bool, true): the engine can save and restore its conversation state;
- ``state_bytes() -> int``: bytes ``save_state`` needs for the conversation held now (they follow its length, not the context);
- ``host_buffer(nbytes)``: host memory (pinned when the engine can) with ``.cap`` (bytes) and ``.free()``.  The cache owns it
  and frees it; the engine keeps no reference to it after ``save_state``/``restore_state`` return;
- ``save_state(buf) -> int``: copy the conversation held now into ``buf`` (the engine keeps it) and return the bytes written,
  ``0 < n <= buf.cap``; the bytes are complete when it returns.  It saves everything a continuation needs to give what the
  conversation would give had it never left (drafter and look-ahead state included when they are on).  Raises when it
  cannot be saved (nothing is kept);
- ``restore_state(buf, n, tokens, last_pred)``: put back a conversation saved by ``save_state`` (``n`` bytes of ``buf``;
  ``tokens``: its exact token ids; ``last_pred``: the next token predicted at that point, or None), as if it had never left.
  A blob the engine refuses (another load of the model, other settings, damaged) raises and MUST leave the conversation held
  now as it was; a failure after the engine started writing raises and leaves the engine empty.  It never takes a damaged
  blob, nor one saved by another load (saved conversations are not portable across loads or settings);
- ``attach_conv_cache(cache) -> bool``: use ``cache`` when a prompt is not a continuation of the conversation held now,
  through :meth:`ConvCache.switch` (the cache's policy, not the engine's); False when it cannot.

The server calls these only between requests, under its generation lock, with no request running on the engine.

Policy (the one of the --parallel conversation cache of the Qwen3.8 engine):
- only conversations of at least ``min_tokens`` tokens are saved;
- the limit counts the capacity of every buffer the cache holds (saved and free), allocated in steps of ``grain`` bytes;
- a new save drops the saved versions it covers (whose tokens are a prefix of its own), then the oldest saved ones until it fits;
  the conversation about to be restored is never dropped, and when it is in the way the new save is skipped;
- a blob the engine refuses, or whose restore fails, is dropped.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_MIN_TOKENS = 1024
DEFAULT_GRAIN = 16 << 20


@dataclass
class SavedConversation:
    tokens: Tuple[int, ...]
    buf: Any                 # the engine's host_buffer()
    n: int                   # bytes of the blob in ``buf``
    last_pred: Optional[int]


ENGINE_CONTRACT: Tuple[str, ...] = ("supports_state", "state_bytes", "host_buffer", "save_state", "restore_state",
                                    "attach_conv_cache")


def contract_missing(eng: Any) -> List[str]:
    """The names of ``ENGINE_CONTRACT`` that ``eng`` lacks (callables that are absent or None; ``supports_state`` absent)."""
    out = []
    for name in ENGINE_CONTRACT:
        v = getattr(eng, name, None)
        if v is None or (name != "supports_state" and not callable(v)):
            out.append(name)
    return out


class ConvCache:
    def __init__(self, limit_bytes: int, *, min_tokens: int = DEFAULT_MIN_TOKENS, grain: int = DEFAULT_GRAIN):
        if limit_bytes < 0 or min_tokens < 1 or grain < 1:
            raise ValueError("bad conversation cache settings")
        self.limit = int(limit_bytes)
        self.min_tokens = int(min_tokens)
        self.grain = int(grain)
        self._saved: List[SavedConversation] = []           # oldest first
        self._pool: List[Any] = []                          # free buffers, kept for the next save
        self.stats: Dict[str, float] = dict(saves=0, restores=0, exact_hits=0, tokens_avoided=0, dropped=0, skipped_full=0,
                                            save_errors=0, restore_errors=0, save_s=0.0, restore_s=0.0)

    # ---- bookkeeping ---------------------------------------------------------------------------------------------------
    def used_bytes(self) -> int:
        return sum(s.buf.cap for s in self._saved) + sum(b.cap for b in self._pool)

    def saved_tokens(self) -> List[Tuple[int, ...]]:
        return [s.tokens for s in self._saved]

    def status(self) -> Dict[str, Any]:
        st: Dict[str, Any] = {k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in self.stats.items()}
        st.update(limit_mib=self.limit >> 20, pinned_mib=round(self.used_bytes() / 2**20, 1), saved=len(self._saved),
                  saved_tokens=sum(len(s.tokens) for s in self._saved))
        return st

    def close(self) -> None:
        for s in self._saved:
            s.buf.free()
        for b in self._pool:
            b.free()
        self._saved, self._pool = [], []

    def invalidate(self) -> None:
        """Drop all saved conversation entries (returning buffers to the free pool) when active engine state changes."""
        for s in list(self._saved):
            self._drop(s, to_pool=True)

    def _drop(self, s: SavedConversation, *, to_pool: bool = True) -> None:
        self._saved.remove(s)
        self.stats["dropped"] += 1
        if to_pool:
            self._pool.append(s.buf)
        else:
            s.buf.free()

    # ---- lookup --------------------------------------------------------------------------------------------------------
    def find(self, ids: Sequence[int]) -> Optional[SavedConversation]:
        """The saved conversation whose tokens are the longest prefix of ``ids`` (or None)."""
        best: Optional[SavedConversation] = None
        n_ids = len(ids)
        for s in self._saved:
            k = len(s.tokens)
            if k <= n_ids and (best is None or k > len(best.tokens)) and tuple(ids[:k]) == s.tokens:
                best = s
        return best

    # ---- save ----------------------------------------------------------------------------------------------------------
    def _buffer(
        self,
        eng: Any,
        need: int,
        protect: Optional[SavedConversation],
        *,
        prefer_victims: Sequence[SavedConversation] = (),
    ) -> Optional[Any]:
        """A buffer of at least ``need`` bytes within the limit, or None (the save is skipped)."""
        for b in self._pool:
            if b.cap >= need:
                self._pool.remove(b)
                return b
        cap = -(-need // self.grain) * self.grain
        if cap > self.limit:
            return None
        protected_bytes = sum(s.buf.cap for s in self._saved if s is protect)
        can_reuse_existing = any(s is not protect and s.buf.cap >= need for s in self._saved)
        if not can_reuse_existing and protected_bytes + cap > self.limit:
            return None
        prefer_set = {id(s) for s in prefer_victims if s is not protect}
        while self.used_bytes() + cap > self.limit:
            # Reuse a covered prefix buffer first if it already satisfies `need`.
            pref_reuse = next(
                (s for s in self._saved if id(s) in prefer_set and s is not protect and s.buf.cap >= need),
                None,
            )
            if pref_reuse is not None:
                self._saved.remove(pref_reuse)
                self.stats["dropped"] += 1
                return pref_reuse.buf
            if self._pool:                                  # free buffers too small for this save go first
                self._pool.pop(0).free()
                continue
            victim = next((s for s in self._saved if id(s) in prefer_set and s is not protect), None)
            if victim is None:
                victim = next((s for s in self._saved if s is not protect), None)
            if victim is None:
                return None
            if victim.buf.cap >= need:                      # its buffer serves this save
                self._saved.remove(victim)
                self.stats["dropped"] += 1
                return victim.buf
            self._drop(victim, to_pool=False)
        return eng.host_buffer(cap)

    def save(self, eng: Any, tokens: Sequence[int], last_pred: Optional[int],
             protect: Optional[SavedConversation] = None) -> bool:
        """Save the conversation in ``eng`` (its tokens: ``tokens``).  False when it is not saved."""
        tokens = tuple(int(t) for t in tokens)
        if len(tokens) < self.min_tokens or self.limit <= 0:
            return False
        covered = [
            s for s in self._saved
            if s is not protect and len(s.tokens) <= len(tokens) and tokens[:len(s.tokens)] == s.tokens
        ]
        t0 = time.perf_counter()
        buf = None
        try:
            need = eng.state_bytes()
            buf = self._buffer(eng, need, protect, prefer_victims=covered)
            if buf is None:
                self.stats["skipped_full"] += 1
                return False
            n = int(eng.save_state(buf))
            if not 0 < n <= buf.cap:
                raise ValueError("save_state wrote %d bytes into a buffer of %d" % (n, buf.cap))
        except Exception:                                   # noqa: BLE001  the turn is read again later
            self.stats["save_errors"] += 1
            if buf is not None:
                self._pool.append(buf)
            return False
        for s in covered:
            if s in self._saved:
                self._drop(s)
        self._saved.append(SavedConversation(tokens, buf, int(n), last_pred))
        self.stats["saves"] += 1
        self.stats["save_s"] += time.perf_counter() - t0
        return True

    # ---- restore -------------------------------------------------------------------------------------------------------
    def restore(self, eng: Any, s: SavedConversation) -> bool:
        """Put ``s`` into ``eng``.  On failure the blob is dropped and False is returned (``eng`` then holds either its
        previous conversation, when the blob was refused, or nothing)."""
        t0 = time.perf_counter()
        try:
            eng.restore_state(s.buf, s.n, s.tokens, s.last_pred)
        except Exception:                                   # noqa: BLE001
            self.stats["restore_errors"] += 1
            if s in self._saved:
                self._drop(s, to_pool=False)
            return False
        if s in self._saved:
            self._saved.remove(s)
            self._saved.append(s)
        self.stats["restores"] += 1
        self.stats["tokens_avoided"] += len(s.tokens)
        self.stats["restore_s"] += time.perf_counter() - t0
        return True

    # ---- switch conversations ------------------------------------------------------------------------------------------
    def switch(self, eng: Any, held: Optional[Sequence[int]], held_last_pred: Optional[int],
               ids: Sequence[int]) -> Optional[SavedConversation]:
        """A prompt ``ids`` that does not continue the conversation in ``eng`` (its tokens: ``held``; None or empty when
        there is none or it is not to be saved): save that one, then restore the saved conversation whose tokens are the
        longest prefix of ``ids``.  Returns it (now in ``eng``; read ``ids[len(tokens):]`` next), or None when no saved one
        serves (the caller reads ``ids`` from scratch)."""
        cand = self.find(ids)
        if held:
            self.save(eng, held, held_last_pred, protect=cand)
        if cand is None or not self.restore(eng, cand):
            return None
        return cand
