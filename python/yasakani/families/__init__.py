# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Declarative model family registry bindings for all built-in YASAKANI architectures.

Importing this package registers all 4 model families (5 detection routes in
priority order: ``inkling2``, ``qwen4``, ``gemma4``, ``qwen38``, ``inkling2_hf``)
onto :data:`yasakani.core.registry.REGISTRY` via :func:`register_builtin_families`.
"""
from __future__ import annotations

from typing import Optional, Tuple

from ..core.registry import REGISTRY, ModelRegistry, ModelSpec
from .gemma4 import GEMMA4_SPEC, Gemma4Dialect, _Gemma4LoopWatch
from .inkling2 import (
    INKLING2_HF_SPEC,
    INKLING2_SPEC,
    Ink2GovernorDraftPolicy,
    Ink2WinEngineAdapter,
    Inkling2BlockStream,
    Inkling2Dialect,
)
from .qwen38 import QWEN38_SPEC, LibYsknEngineAdapter, Qwen38Dialect
from .qwen4 import QWEN4_SPEC, Qwen4Dialect, Qwen4EngineAdapter

BUILTIN_SPECS: Tuple[ModelSpec, ...] = (
    INKLING2_SPEC,
    QWEN4_SPEC,
    GEMMA4_SPEC,
    QWEN38_SPEC,
    INKLING2_HF_SPEC,
)


def register_builtin_families(
    registry: Optional[ModelRegistry] = None,
    *,
    replace: bool = False,
) -> Tuple[ModelSpec, ...]:
    """Idempotently register all built-in YASAKANI model families onto ``registry``.

    When ``registry`` is ``None``, registers onto the global
    :data:`yasakani.core.registry.REGISTRY`.  Calling this function multiple times
    with ``replace=False`` is safe and leaves existing specs untouched.
    """
    target = REGISTRY if registry is None else registry
    registered = []
    for spec in BUILTIN_SPECS:
        if spec.name in target and not replace:
            registered.append(target.get(spec.name))
        else:
            registered.append(target.register(spec, replace=replace))
    return tuple(registered)


# Auto-register all built-in families on package import (idempotent).
register_builtin_families()


__all__ = [
    "BUILTIN_SPECS",
    "register_builtin_families",
    # Qwen3.8
    "QWEN38_SPEC",
    "Qwen38Dialect",
    "LibYsknEngineAdapter",
    # Gemma 4
    "GEMMA4_SPEC",
    "Gemma4Dialect",
    "_Gemma4LoopWatch",
    # Qwen4
    "QWEN4_SPEC",
    "Qwen4Dialect",
    "Qwen4EngineAdapter",
    # Inkling-2 (Win pack + Linux HF)
    "INKLING2_SPEC",
    "INKLING2_HF_SPEC",
    "Inkling2Dialect",
    "Inkling2BlockStream",
    "Ink2WinEngineAdapter",
    "Ink2GovernorDraftPolicy",
]
