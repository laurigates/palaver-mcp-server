"""OpenRouter model registry for managing model configurations and aliases."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from ..shared import ModelCapabilities, ProviderType
from . import catalog
from .base import CAPABILITY_FIELD_NAMES
from .dynamic import CatalogBackedRegistry, CatalogSource, MergeResult


class OpenRouterCatalog(CatalogSource):
    """``GET /api/v1/models``: keyless, and the serving list itself."""

    label = "OpenRouter"
    filename = "openrouter_models.json"
    config_env = "OPENROUTER_MODELS_CONFIG_PATH"

    def fetch(self) -> Any:
        return catalog.fetch_json(catalog.OPENROUTER_CATALOG_URL)

    def validate(self, payload: Any) -> list[dict[str, Any]]:
        return catalog.validate_openrouter_catalog(payload)

    def merge(self, curated: list[Any], records: list[dict[str, Any]], memory: Mapping[str, Any]) -> MergeResult:
        models, summary = catalog.merge_openrouter_catalog(curated, records)
        reason = "the OpenRouter catalog no longer lists it"
        return MergeResult(models, disabled=summary["withdrawn"], unavailable=dict.fromkeys(summary["absent"], reason))


OPENROUTER_CATALOG = OpenRouterCatalog()


class OpenRouterModelRegistry(CatalogBackedRegistry):
    """Capability registry backed by ``conf/openrouter_models.json``.

    The catalog supplies limits and capability flags, the bundled file
    everything curated (ADR-0001).
    """

    SOURCE: ClassVar[CatalogSource] = OPENROUTER_CATALOG

    def __init__(self, config_path: str | None = None) -> None:
        super().__init__(
            provider=ProviderType.OPENROUTER,
            friendly_prefix="OpenRouter ({model})",
            config_path=config_path,
        )

    def _finalise_entry(self, entry: dict) -> tuple[ModelCapabilities, dict]:
        provider_override = entry.get("provider")
        if isinstance(provider_override, str):
            entry_provider = ProviderType(provider_override.lower())
        elif isinstance(provider_override, ProviderType):
            entry_provider = provider_override
        else:
            entry_provider = ProviderType.OPENROUTER

        if entry_provider == ProviderType.CUSTOM:
            entry.setdefault("friendly_name", f"Custom ({entry['model_name']})")
        else:
            entry.setdefault("friendly_name", f"OpenRouter ({entry['model_name']})")

        filtered = {k: v for k, v in entry.items() if k in CAPABILITY_FIELD_NAMES}
        filtered.setdefault("provider", entry_provider)
        capability = ModelCapabilities(**filtered)
        return capability, {}
