"""Mixin for providers backed by capability registries.

This mixin centralises the boilerplate for providers that expose their model
capabilities via JSON configuration files. Subclasses only need to set
``REGISTRY_CLASS`` to an appropriate :class:`CapabilityModelRegistry` and the
mix-in will take care of:

* Populating ``MODEL_CAPABILITIES`` exactly once per process (with optional
  reload support for tests).
* Lazily exposing the registry contents through the standard provider hooks
  (:meth:`get_all_model_capabilities` and :meth:`get_model_registry`).
* Providing defensive logging when a registry cannot be constructed so the
  provider can degrade gracefully instead of raising during import.

Using this helper keeps individual provider implementations focused on their
SDK-specific behaviour while ensuring capability loading is consistent across
OpenAI, Gemini, and other native backends.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from .registries.base import CapabilityModelRegistry, RegistrySnapshot
from .registries.dynamic import CatalogBackedRegistry
from .shared import ModelCapabilities


class RegistryBackedProviderMixin:
    """Shared helper for providers that load capabilities from JSON registries."""

    REGISTRY_CLASS: ClassVar[type[CapabilityModelRegistry] | None] = None
    _registry: ClassVar[CapabilityModelRegistry | None] = None
    MODEL_CAPABILITIES: ClassVar[dict[str, ModelCapabilities]] = {}
    #: Registry snapshot ``MODEL_CAPABILITIES`` was copied from.
    _exposed_snapshot: ClassVar[RegistrySnapshot | None] = None
    #: Snapshot this instance's caches were filled from; see ``_drop_stale_caches``.
    _cached_snapshot: Any = None

    @classmethod
    def _registry_logger(cls) -> logging.Logger:
        """Return the logger used for registry lifecycle messages."""
        return logging.getLogger(cls.__module__)

    @classmethod
    def _ensure_registry(cls, *, force_reload: bool = False) -> None:
        """Populate ``MODEL_CAPABILITIES`` from the configured registry.

        A catalog refresh reloads the registry in place (ADR-0001), so a
        registry whose snapshot has changed is copied again.

        Args:
            force_reload: When ``True`` the registry is re-created even if it
                was previously loaded. This is primarily used by tests.
        """

        if cls.REGISTRY_CLASS is None:  # pragma: no cover - defensive programming
            raise RuntimeError(f"{cls.__name__} must define REGISTRY_CLASS.")

        if cls._registry is not None and not force_reload:
            cls._expose(cls._registry)
            return

        try:
            # load_or_raise() behaves exactly like REGISTRY_CLASS() except
            # that a broken (not merely absent) conf/*_models.json raises
            # ModelRegistryConfigError instead of degrading to an empty
            # registry or a generic ValueError -- see issue #130 and
            # providers/registries/base.py.
            registry = cls.REGISTRY_CLASS.load_or_raise()
        except Exception as exc:  # pragma: no cover - registry failures shouldn't break the provider
            # ModelRegistryConfigError is imported lazily and only on this
            # (rare) failure path: several providers built on this mixin call
            # _ensure_registry() eagerly at module-import time (see the
            # bottom of e.g. providers/gemini.py), which runs before
            # providers.registry has finished building
            # REGISTERED_PROVIDER_CLASSES (which imports every provider
            # module, including this one) -- an unconditional module-level or
            # top-of-function import here would be circular on every import
            # of the providers package, not just this error path.
            from providers.registry import ModelRegistryConfigError

            if isinstance(exc, ModelRegistryConfigError):
                # Configured but broken, not absent -- must fail startup
                # rather than be swallowed into an empty MODEL_CAPABILITIES
                # below.
                raise
            cls._registry_logger().warning("Unable to load %s registry: %s", cls.__name__, exc)
            cls._registry = None
            cls.MODEL_CAPABILITIES = {}
            return

        cls._registry = registry
        cls._exposed_snapshot = None
        cls._expose(registry)

    @classmethod
    def _expose(cls, registry: CapabilityModelRegistry) -> None:
        snapshot = registry.snapshot
        if snapshot is not cls._exposed_snapshot:
            cls.MODEL_CAPABILITIES = dict(snapshot.model_map)
            cls._exposed_snapshot = snapshot

    @classmethod
    def reload_registry(cls) -> None:
        """Force a registry reload (used in tests)."""

        cls._ensure_registry(force_reload=True)

    def get_all_model_capabilities(self) -> dict[str, ModelCapabilities]:
        """Return the registry-backed ``MODEL_CAPABILITIES`` map."""

        self._ensure_registry()
        return super().get_all_model_capabilities()

    def get_model_registry(self) -> dict[str, ModelCapabilities] | None:
        """Return a copy of the underlying registry map when available."""

        if self._registry is None:
            return None
        return dict(self._registry.model_map)

    # ------------------------------------------------------------------
    # Following a catalog refresh
    # ------------------------------------------------------------------
    def alias_source(self) -> Any:
        return self._registry.snapshot if self._registry is not None else None

    def _drop_stale_caches(self) -> None:
        """Forget what this instance derived from a registry a refresh has replaced."""
        snapshot = self.alias_source()
        if snapshot is self._cached_snapshot:
            return
        self._invalidate_capability_cache()
        if hasattr(self, "_allowed_alias_cache"):
            self._allowed_alias_cache = {}
        self._cached_snapshot = snapshot

    def get_capabilities_by_rank(self) -> list[tuple[str, ModelCapabilities]]:
        self._drop_stale_caches()
        return super().get_capabilities_by_rank()

    def _resolve_model_name(self, model_name: str) -> str:
        self._drop_stale_caches()
        return super()._resolve_model_name(model_name)

    def _lookup_capabilities(self, canonical_name: str, requested_name: str | None = None) -> ModelCapabilities | None:
        """Refuse a model the provider's catalog says is gone (ADR-0001 decision 7)."""
        capabilities = super()._lookup_capabilities(canonical_name, requested_name)
        # Read after the capabilities: a refresh landing in between then refuses
        # the model instead of returning an entry it has just withdrawn.
        registry = self._registry
        reason = registry.unavailable_reason(canonical_name) if isinstance(registry, CatalogBackedRegistry) else None
        if reason:
            raise ValueError(f"Model '{requested_name or canonical_name}' is unavailable: {reason}.")
        return capabilities
