"""Registries whose entries follow the provider's own catalog (ADR-0001).

``CatalogSource`` is one provider's catalog: how to fetch it, check it and lay
the bundled entries over it, plus the newest copy this process holds.
``CatalogBackedRegistry`` is a registry that applies a source to its bundled
file. Each provider's rules live next to its registry (``openrouter.py``,
``gemini.py``, ``openai.py``, ``opencode_go.py``).
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

from utils.env import get_env

from ..shared import ModelCapabilities
from . import catalog
from .base import CapabilityModelRegistry

logger = logging.getLogger(__name__)

#: Key under which ``_load_config_data`` hands the ``CatalogView`` to ``_snapshot_context``.
_CATALOG_VIEW_KEY = "_catalog_view"


@dataclass(frozen=True)
class CatalogState:
    """The newest catalog a process holds. ``origin`` is "live" or "cache"."""

    payload: Any
    fetched_at: float
    origin: str
    #: What earlier catalogs said that this one no longer does (``CatalogSource.remember``).
    memory: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MergeResult:
    """Bundled entries with one catalog applied."""

    models: list[Any]
    #: Entries that were enabled until this catalog; logged.
    disabled: list[str] = field(default_factory=list)
    #: Entry name -> why a call by that name is refused.
    unavailable: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CatalogView:
    """What the catalog said about one set of maps; swapped together with them."""

    source: tuple[str, float | None]
    #: Lowercased model name -> reason.
    unavailable: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


class CatalogSource(ABC):
    """One provider's model catalog.

    The cache file is read once, on first use, then replaced by a successful
    refresh, so constructing a registry never re-reads it.
    """

    #: As shown to users: "<label> catalog".
    label: ClassVar[str]
    #: Bundled file name, reused for the cache file.
    filename: ClassVar[str]
    #: Env var that pins a registry file, which turns the catalog off.
    config_env: ClassVar[str]

    def __init__(self) -> None:
        self._state: CatalogState | None = None
        self._loaded = False
        self._lock = threading.Lock()
        #: Registries that take catalog facts; a refresh reloads each one in place.
        self._registries: weakref.WeakSet[CatalogBackedRegistry] = weakref.WeakSet()

    # -- what a provider defines ----------------------------------------
    @abstractmethod
    def fetch(self) -> Any:
        """Return the raw catalog payload. Raises on any failure."""

    @abstractmethod
    def validate(self, payload: Any) -> list[dict[str, Any]]:
        """Return the well-formed records, or raise ``ValueError`` for a broken payload."""

    @abstractmethod
    def merge(self, curated: list[Any], records: list[dict[str, Any]], memory: Mapping[str, Any]) -> MergeResult:
        """Lay the bundled entries over the catalog. Must not mutate ``curated``."""

    def remember(self, memory: Mapping[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
        """Facts to keep once the catalog stops stating them, updated with ``records``."""
        return {}

    # -- shared machinery -----------------------------------------------
    def enabled(self) -> bool:
        return catalog.dynamic_registry_enabled() and not get_env(self.config_env)

    def register(self, registry: CatalogBackedRegistry) -> None:
        self._registries.add(registry)

    def current(self) -> CatalogState | None:
        with self._lock:
            if not self._loaded:
                self._loaded = True
                document = catalog.read_cache_document(self.filename)
                if document is not None:
                    memory = document.get("memory")
                    self._state = CatalogState(
                        payload=document.get("payload"),
                        fetched_at=float(document["fetched_at"]),
                        origin="cache",
                        memory=memory if isinstance(memory, dict) else {},
                    )
            return self._state

    def reset(self) -> None:
        """Forget the in-process catalog so the next registry re-reads the cache (tests)."""
        with self._lock:
            self._state = None
            self._loaded = False

    def refresh(self) -> bool:
        """Fetch the catalog, cache it and reload every registry that uses it.

        Returns ``True`` when fresh data was applied. A failed fetch or an
        invalid payload keeps the previous data and logs a warning; an
        unwritable cache still applies the fetched data to this process.
        """
        previous = self.current()
        try:
            payload = self.fetch()
            records = self.validate(payload)
        except Exception as exc:
            logger.warning("%s catalog refresh failed; keeping the previous registry: %s", self.label, exc)
            return False

        memory = self.remember(previous.memory if previous else {}, records)
        fetched_at = time.time()
        try:
            path = catalog.write_cache(self.filename, payload, fetched_at, memory)
            logger.debug("Cached %s catalog at %s", self.label, path)
        except OSError as exc:
            logger.warning("Could not write %s catalog cache: %s", self.label, exc)

        with self._lock:
            self._state = CatalogState(payload, fetched_at, "live", memory)
            self._loaded = True

        for registry in list(self._registries):
            try:
                registry.reload()
            except Exception as exc:  # a broken bundled file is reported at startup, not here
                logger.warning("Reloading the %s registry after a refresh failed: %s", self.label, exc)
        logger.info("%s catalog refreshed: %d models", self.label, len(records))
        return True

    def start_refresh(self) -> threading.Thread | None:
        """Run ``refresh`` on a daemon thread, or return ``None`` when it is off."""
        if not self.enabled():
            return None
        name = f"{self.label.lower().replace(' ', '-')}-catalog-refresh"
        thread = threading.Thread(target=self.refresh, name=name, daemon=True)
        thread.start()
        return thread


class KeyedCatalogSource(CatalogSource):
    """A catalog that is read with the user's own provider key."""

    key_env: ClassVar[str]

    def api_key(self) -> str:
        key = get_env(self.key_env)
        if not key:
            raise ValueError(f"{self.key_env} is not set")
        return key


class CatalogBackedRegistry(CapabilityModelRegistry):
    """Capability registry whose bundled entries are laid over a provider catalog.

    The catalog is ignored when ``PAL_DYNAMIC_REGISTRY=0`` is set or the file is
    pinned (an explicit ``config_path`` or the source's env var).
    """

    SOURCE: ClassVar[CatalogSource]

    def __init__(self, *, config_path: str | None = None, **kwargs: Any) -> None:
        source = self.SOURCE
        pinned = bool(config_path or get_env(source.config_env))
        self._dynamic = not pinned and source.enabled()
        self._static_view = CatalogView(source=("pinned" if pinned else "bundled", None))
        super().__init__(
            env_var_name=source.config_env,
            default_filename=source.filename,
            config_path=config_path,
            **kwargs,
        )
        if self._dynamic:
            source.register(self)

    @property
    def _catalog_view(self) -> CatalogView:
        return self.snapshot.context or self._static_view

    @property
    def registry_source(self) -> tuple[str, float | None]:
        """``(origin, fetched_at)`` of the catalog behind the current maps.

        Origin is "live", "cache", "bundled" or "pinned".
        """
        return self._catalog_view.source

    @property
    def withdrawn(self) -> frozenset[str]:
        """Lowercased names of entries the provider no longer serves.

        ADR-0001 decision 7: a call by such a name fails as unavailable
        instead of reaching the provider and surfacing its error.
        """
        return frozenset(self._catalog_view.unavailable)

    def is_withdrawn(self, model_name: str) -> bool:
        return self.unavailable_reason(model_name) is not None

    def unavailable_reason(self, model_name: str) -> str | None:
        """Why a call by ``model_name`` is refused, or ``None`` when it is not."""
        return self._catalog_view.unavailable.get(model_name.lower())

    def lookup(self, model_name: str) -> tuple[ModelCapabilities | None, str | None]:
        """``(capabilities, unavailable reason)`` for ``model_name``, both read from one snapshot."""
        snapshot = self.snapshot
        view = snapshot.context or self._static_view
        return self._resolve_in(snapshot, model_name), view.unavailable.get(model_name.lower())

    def _snapshot_context(self, data: dict) -> CatalogView:
        return data.get(_CATALOG_VIEW_KEY, self._static_view)

    def _load_config_data(self) -> dict:
        data = super()._load_config_data()
        if not self._dynamic:
            return data
        source = self.SOURCE
        state = source.current()
        if state is None:
            return data
        try:
            merged = source.merge(list(data.get("models", [])), source.validate(state.payload), state.memory)
        except ValueError as exc:
            logger.warning("Ignoring %s catalog (%s); using the bundled registry: %s", source.label, state.origin, exc)
            return data
        if merged.disabled:
            logger.info(
                "%s catalog no longer offers %d bundled model(s); disabled: %s",
                source.label,
                len(merged.disabled),
                ", ".join(merged.disabled),
            )
        view = CatalogView(
            source=(state.origin, state.fetched_at),
            unavailable=MappingProxyType({name.lower(): reason for name, reason in merged.unavailable.items()}),
        )
        return {**data, "models": merged.models, _CATALOG_VIEW_KEY: view}

    def describe_source(self) -> str:
        """One line for ``listmodels``: where the current entries came from."""
        origin, fetched_at = self.registry_source
        if origin == "pinned":
            return "pinned file (catalog refresh off)"
        if origin == "bundled":
            if not catalog.dynamic_registry_enabled():
                return f"bundled file ({catalog.DYNAMIC_REGISTRY_ENV}=0)"
            if not self._dynamic:
                return "bundled file (catalog refresh off)"
            return "bundled file (no catalog fetched yet)"
        assert fetched_at is not None
        stamp = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(fetched_at))
        return f"{origin} {self.SOURCE.label} catalog, fetched {stamp} ({catalog.describe_age(fetched_at)} ago)"
