# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""Model family capability declarations, specification records, and priority-ordered detection registry."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, Optional, Tuple

if TYPE_CHECKING:
    from .adapter import EngineAdapter
    from .dialect import ModelDialect
    from .draft_policy import DraftPolicy


@dataclass(frozen=True)
class ModelCaps:
    """Static per-family capability flags (single source of truth for CLI, server config, and HTTP 400 checks)."""

    supports_thinking: bool = True
    supports_thinking_budget: bool = True
    supports_tools: bool = True
    supports_tool_choice_required: bool = True
    supports_response_format: bool = True
    supports_vision: bool = False
    supports_parallel: bool = False
    supports_suppress: bool = True
    supports_steer: bool = False
    supports_loop_adapter: bool = False
    supports_yarn2: bool = False
    supports_wide_check: bool = False
    supports_copy_edit: bool = False
    keep_tool_ids: bool = False
    vision_parts_in_tool_role: bool = False
    full_vocab_sampling: bool = False
    default_loop_omega: float = 0.0


@dataclass(frozen=True)
class MemoryProfileHooks:
    """VRAM and context planning hooks for a model family."""

    plan_context: Callable[..., Any]               # (pack_or_info, args, det) -> ContextPlan
    kv_bytes_per_token: Callable[..., int]         # (config_or_pack, **opts) -> int
    vision_vram_mib: Optional[Callable[..., float]] = None
    loop_extra_vram_mib: Optional[Callable[..., float]] = None


@dataclass(frozen=True)
class ModelDetection:
    """Result of resolving a model folder through :class:`ModelRegistry`."""

    spec: "ModelSpec"
    root: Path
    meta: Dict[str, Any]                           # parsed yasakani.json (or {} when absent/unreadable)
    hf_config: Dict[str, Any]                      # parsed config.json (loaded only when needed, else {})
    matched_by: str                                # "manifest_arch" | "binary_magic" | "hf_model_type" | "detect_hook" | "legacy_fallback"


@dataclass(frozen=True)
class ModelSpec:
    """Complete declarative registration for one model family."""

    name: str
    priority: int
    arch_aliases: Tuple[str, ...] = ()
    hf_model_types: Tuple[str, ...] = ()
    container_magics: Tuple[bytes, ...] = ()
    require_no_manifest_for_hf: bool = False
    requires_opt_in_flag: Optional[str] = None
    caps: ModelCaps = field(default_factory=ModelCaps)
    sampling_defaults: Dict[str, float] = field(default_factory=dict)
    effort_aliases: Dict[str, str] = field(default_factory=dict)
    eos_ids_default: Tuple[int, ...] = ()
    vocab_size_default: int = 0
    hidden_size_default: int = 0
    context_margin: int = 64
    min_output_room: int = 1024
    min_tool_output_room: int = 2048
    # Factory hooks (may be populated with lazy-import callables by family modules)
    detect_hook: Optional[Callable[[Path, Dict[str, Any]], bool]] = None
    load_pack: Optional[Callable[..., Any]] = None
    build_dialect: Optional[Callable[..., "ModelDialect"]] = None
    build_adapter: Optional[Callable[..., "EngineAdapter"]] = None
    build_draft_policy: Optional[Callable[..., "DraftPolicy"]] = None
    memory_hooks: Optional[MemoryProfileHooks] = None
    configure_server: Optional[Callable[[Any, Any], Any]] = None
    cli_commands: Optional[Dict[str, Callable[..., int]]] = None
    # Extension defaults placed after spec-defined fields for positional/keyword compatibility
    container_suffixes: Tuple[str, ...] = (".yskn", ".yq4")
    is_legacy_fallback: bool = False


def _read_magic4(path: Path) -> bytes:
    try:
        with path.open("rb") as fh:
            return fh.read(4)
    except OSError:
        return b""


def _read_manifest(root: Path, meta: Optional[Dict[str, Any]]) -> Tuple[bool, Dict[str, Any]]:
    manifest_path = root / "yasakani.json"
    file_exists = manifest_path.exists()
    if meta is not None:
        meta_dict = dict(meta) if isinstance(meta, dict) else {}
        return (file_exists or bool(meta_dict)), meta_dict
    if manifest_path.is_file():
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                return True, parsed
        except (OSError, UnicodeDecodeError, ValueError):
            pass
    return file_exists, {}


def _read_hf_config(root: Path) -> Dict[str, Any]:
    cf = root / "config.json"
    if not cf.is_file():
        return {}
    try:
        parsed = json.loads(cf.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, UnicodeDecodeError, ValueError):
        return {}


class ModelRegistry:
    """Model family registration and priority-ordered folder detection registry.

    Detection proceeds strictly in the following precedence order:
      1. Explicit ``architecture`` / ``arch`` in ``yasakani.json`` (``manifest_arch``).
         If an explicit architecture is declared and matches no registered spec,
         detection halts immediately without leaking into magic or HF heuristics.
      2. First 4 bytes of container weights files (``binary_magic``).
      3. Hugging Face ``config.json`` ``model_type`` / ``text_config.model_type``
         (``hf_model_type``), enforcing ``require_no_manifest_for_hf`` and
         ``requires_opt_in_flag`` rules.
      4. Optional custom ``detect_hook`` callbacks (``detect_hook``).
      5. Legacy fallback in :meth:`detect_or_default` (``legacy_fallback``).
    """

    def __init__(self) -> None:
        self._specs: Dict[str, ModelSpec] = {}
        self._default_name: Optional[str] = None

    def register(self, spec: ModelSpec, *, replace: bool = False, default: bool = False) -> ModelSpec:
        if not spec.name or not isinstance(spec.name, str):
            raise ValueError("ModelSpec.name must be a non-empty string")
        if spec.name in self._specs and not replace:
            raise ValueError(f"model family {spec.name!r} is already registered (pass replace=True to overwrite)")
        self._specs[spec.name] = spec
        if default or spec.is_legacy_fallback:
            self._default_name = spec.name
        return spec

    def unregister(self, name: str) -> Optional[ModelSpec]:
        removed = self._specs.pop(name, None)
        if self._default_name == name:
            self._default_name = None
        return removed

    def set_default(self, name: str) -> None:
        if name not in self._specs:
            raise KeyError(f"cannot set default to unregistered model family {name!r}")
        self._default_name = name

    def get(self, name: str) -> ModelSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(f"unknown model family {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def all_specs(self) -> Tuple[ModelSpec, ...]:
        """Return all registered specs sorted by ascending ``(priority, name)``."""
        return tuple(sorted(self._specs.values(), key=lambda s: (s.priority, s.name)))

    @staticmethod
    def _opt_in_allowed(spec: ModelSpec, flags: Mapping[str, bool]) -> bool:
        if spec.requires_opt_in_flag is None:
            return True
        return bool(flags.get(spec.requires_opt_in_flag, False))

    def detect(
        self,
        root: Path | str,
        *,
        allow_hf_inkling2: bool = True,
        meta: Optional[Dict[str, Any]] = None,
        opt_in_flags: Optional[Mapping[str, bool]] = None,
    ) -> Optional[ModelDetection]:
        """Detect which registered :class:`ModelSpec` matches ``root``, or return ``None``."""
        root_path = Path(root)
        flags: Dict[str, bool] = {"allow_hf_inkling2": bool(allow_hf_inkling2)}
        if opt_in_flags:
            for k, v in opt_in_flags.items():
                flags[str(k)] = bool(v)

        specs = self.all_specs()
        if not specs:
            return None

        has_manifest, meta_dict = _read_manifest(root_path, meta)

        # Stage 1: explicit yasakani.json architecture / arch (highest precedence, unambiguous).
        explicit_arch = str(meta_dict.get("architecture") or meta_dict.get("arch") or "").strip().lower()
        if explicit_arch:
            for spec in specs:
                if not spec.arch_aliases or not self._opt_in_allowed(spec, flags):
                    continue
                if any(explicit_arch == alias.lower() for alias in spec.arch_aliases):
                    return ModelDetection(
                        spec=spec,
                        root=root_path,
                        meta=meta_dict,
                        hf_config={},
                        matched_by="manifest_arch",
                    )
            # Explicit architecture was declared but matched no registered spec:
            # do not fall through to binary magic or HF config.json heuristics.
            return None

        # Stage 2: 4-byte container binary magic inspection.
        magic_specs = [s for s in specs if s.container_magics and self._opt_in_allowed(s, flags)]
        if magic_specs:
            all_suffixes = frozenset(sfx.lower() for s in magic_specs for sfx in s.container_suffixes)
            scanned: list[Tuple[str, bytes]] = []
            if root_path.is_file():
                sfx = root_path.suffix.lower()
                if sfx in all_suffixes:
                    scanned.append((sfx, _read_magic4(root_path)))
            elif root_path.is_dir():
                try:
                    for entry in sorted(root_path.iterdir()):
                        if entry.is_file():
                            sfx = entry.suffix.lower()
                            if sfx in all_suffixes:
                                scanned.append((sfx, _read_magic4(entry)))
                except OSError:
                    pass
            if scanned:
                for spec in magic_specs:
                    spec_suffixes = frozenset(sfx.lower() for sfx in spec.container_suffixes)
                    spec_magics = frozenset(spec.container_magics)
                    if any(sfx in spec_suffixes and m4 in spec_magics for sfx, m4 in scanned):
                        return ModelDetection(
                            spec=spec,
                            root=root_path,
                            meta=meta_dict,
                            hf_config={},
                            matched_by="binary_magic",
                        )

        # Stage 3: HF config.json model_type / text_config.model_type.
        hf_config: Dict[str, Any] = {}
        hf_specs = [
            s
            for s in specs
            if s.hf_model_types
            and self._opt_in_allowed(s, flags)
            and not (s.require_no_manifest_for_hf and has_manifest)
        ]
        if hf_specs:
            hf_config = _read_hf_config(root_path)
            if hf_config:
                mt = str(hf_config.get("model_type") or "").strip().lower()
                tcfg = hf_config.get("text_config")
                tmt = str(tcfg.get("model_type") or "").strip().lower() if isinstance(tcfg, dict) else ""
                if mt or tmt:
                    for spec in hf_specs:
                        wanted = {t.lower() for t in spec.hf_model_types}
                        if (mt and mt in wanted) or (tmt and tmt in wanted):
                            return ModelDetection(
                                spec=spec,
                                root=root_path,
                                meta=meta_dict,
                                hf_config=hf_config,
                                matched_by="hf_model_type",
                            )

        # Stage 4: optional custom detect_hook predicates.
        for spec in specs:
            if spec.detect_hook is None or not self._opt_in_allowed(spec, flags):
                continue
            if spec.require_no_manifest_for_hf and has_manifest:
                continue
            if spec.detect_hook(root_path, meta_dict):
                return ModelDetection(
                    spec=spec,
                    root=root_path,
                    meta=meta_dict,
                    hf_config=hf_config,
                    matched_by="detect_hook",
                )

        return None

    def _resolve_fallback_spec(self, default_name: Optional[str]) -> ModelSpec:
        if default_name is not None:
            return self.get(default_name)
        if self._default_name is not None and self._default_name in self._specs:
            return self._specs[self._default_name]
        specs = self.all_specs()
        if not specs:
            raise LookupError("no model families are registered in ModelRegistry")
        explicit_fallbacks = [s for s in specs if s.is_legacy_fallback]
        if explicit_fallbacks:
            return explicit_fallbacks[0]
        # Prefer the lowest-precedence (highest priority integer) unconditional spec.
        unconditional = [s for s in specs if s.requires_opt_in_flag is None and not s.require_no_manifest_for_hf]
        if unconditional:
            return unconditional[-1]
        return specs[-1]

    def detect_or_default(
        self,
        root: Path | str,
        *,
        allow_hf_inkling2: bool = False,
        meta: Optional[Dict[str, Any]] = None,
        default_name: Optional[str] = None,
        opt_in_flags: Optional[Mapping[str, bool]] = None,
    ) -> ModelDetection:
        """Detect a matching :class:`ModelSpec` or fall back to the legacy default family."""
        hit = self.detect(
            root,
            allow_hf_inkling2=allow_hf_inkling2,
            meta=meta,
            opt_in_flags=opt_in_flags,
        )
        if hit is not None:
            return hit
        root_path = Path(root)
        fallback = self._resolve_fallback_spec(default_name)
        _, meta_dict = _read_manifest(root_path, meta)
        return ModelDetection(
            spec=fallback,
            root=root_path,
            meta=meta_dict,
            hf_config={},
            matched_by="legacy_fallback",
        )


REGISTRY = ModelRegistry()


__all__ = [
    "ModelCaps",
    "MemoryProfileHooks",
    "ModelDetection",
    "ModelSpec",
    "ModelRegistry",
    "REGISTRY",
]
