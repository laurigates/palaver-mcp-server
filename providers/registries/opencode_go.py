"""Registry loader for OpenCode Go model capabilities, and the gateway's model list."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from ..shared import ProviderType
from . import catalog
from .dynamic import CatalogBackedRegistry, CatalogSource, KeyedCatalogSource, MergeResult


class OpenCodeGoCatalog(KeyedCatalogSource):
    """``GET /v1/models`` of the OpenCode Go gateway, for its id list (ADR-0001 phase 4).

    A delisted id has kept routing for a while, so an absent model is disabled
    but not refused by name. New ids are left to the audit, which has the
    limits and API type a new entry needs.
    """

    label = "OpenCode Go"
    filename = "opencode_go_models.json"
    config_env = "OPENCODE_GO_MODELS_CONFIG_PATH"
    key_env = "OPENCODE_API_KEY"
    url = "https://opencode.ai/zen/go/v1/models"

    def fetch(self) -> Any:
        return catalog.fetch_json(self.url, headers={"Authorization": f"Bearer {self.api_key()}"})

    def validate(self, payload: Any) -> list[dict[str, Any]]:
        return catalog.validate_model_list(payload, self.label)

    def merge(self, curated: list[Any], records: list[dict[str, Any]], memory: Mapping[str, Any]) -> MergeResult:
        listed = {record["id"].lower() for record in records}
        result = MergeResult(models=[])
        for raw in curated:
            name = raw.get("model_name") if isinstance(raw, dict) else None
            if isinstance(name, str) and name.lower() not in listed and raw.get("enabled_by_default") is not False:
                result.disabled.append(name)
                raw = {**raw, "enabled_by_default": False}
            result.models.append(raw)
        return result


OPENCODE_GO_CATALOG = OpenCodeGoCatalog()


class OpenCodeGoModelRegistry(CatalogBackedRegistry):
    """Capability registry backed by ``conf/opencode_go_models.json``."""

    SOURCE: ClassVar[CatalogSource] = OPENCODE_GO_CATALOG

    def __init__(self, config_path: str | None = None) -> None:
        super().__init__(
            provider=ProviderType.OPENCODE_GO,
            friendly_prefix="OpenCode Go ({model})",
            config_path=config_path,
        )
