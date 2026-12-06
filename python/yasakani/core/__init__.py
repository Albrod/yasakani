# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Model-agnostic Universal Inference Core foundations for YASAKANI."""
from __future__ import annotations

from .adapter import (
    BatchGenResult,
    DraftBurst,
    EngineAdapter,
    EngineCaps,
    PrefillResult,
)
from .dialect import (
    ModelDialect,
    OutputStreamProto,
    PreparedTurn,
    TokenConstraint,
)
from .draft_policy import (
    AUTO_DRAFT_MIN_BASELINE_MS,
    AUTO_DRAFT_MIN_MEASURED_PASSES,
    AUTO_DRAFT_SLOWDOWN_RATIO,
    AUTO_DRAFT_UNWARMED_PROBE_MS,
    AUTO_DRAFT_UNWARMED_PROBE_STEPS,
    DRAFT_POLICIES,
    AdaptiveCostDraftPolicy,
    DraftDecision,
    DraftPolicy,
    NativeBatchDraftPolicy,
    NullDraftPolicy,
)
from .image_cache import (
    DEFAULT_MAX_CACHE_BYTES,
    CachedVisualEntry,
    UnifiedImageCache,
)
from .registry import (
    REGISTRY,
    MemoryProfileHooks,
    ModelCaps,
    ModelDetection,
    ModelRegistry,
    ModelSpec,
)
from .sampler import (
    AllowSet,
    SamplingConfig,
    UnifiedSampler,
)
from .types import (
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    ChatParams,
    ContextLengthError,
    RequestError,
    StopFilter,
    Usage,
    context_length_error,
)

__all__ = [
    # types
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_P",
    "DEFAULT_TOP_K",
    "RequestError",
    "ContextLengthError",
    "context_length_error",
    "ChatParams",
    "Usage",
    "StopFilter",
    # registry
    "ModelCaps",
    "MemoryProfileHooks",
    "ModelDetection",
    "ModelSpec",
    "ModelRegistry",
    "REGISTRY",
    # dialect
    "TokenConstraint",
    "PreparedTurn",
    "OutputStreamProto",
    "ModelDialect",
    # adapter
    "EngineCaps",
    "PrefillResult",
    "DraftBurst",
    "BatchGenResult",
    "EngineAdapter",
    # sampler
    "SamplingConfig",
    "AllowSet",
    "UnifiedSampler",
    # image_cache
    "DEFAULT_MAX_CACHE_BYTES",
    "CachedVisualEntry",
    "UnifiedImageCache",
    # draft_policy
    "DRAFT_POLICIES",
    "AUTO_DRAFT_MIN_BASELINE_MS",
    "AUTO_DRAFT_MIN_MEASURED_PASSES",
    "AUTO_DRAFT_SLOWDOWN_RATIO",
    "AUTO_DRAFT_UNWARMED_PROBE_MS",
    "AUTO_DRAFT_UNWARMED_PROBE_STEPS",
    "DraftDecision",
    "DraftPolicy",
    "NullDraftPolicy",
    "NativeBatchDraftPolicy",
    "AdaptiveCostDraftPolicy",
]
