"""Registry loader for OpenAI model capabilities, and OpenAI's shutdown dates."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import Any, ClassVar

from ..shared import ProviderType
from . import catalog
from .dynamic import CatalogBackedRegistry, CatalogSource, KeyedCatalogSource, MergeResult

_SHUTDOWN_DATES = "shutdown_dates"


def _today() -> date:
    return datetime.now(timezone.utc).date()


def _shutdown_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


class OpenAICatalog(KeyedCatalogSource):
    """``GET /v1/models`` of the OpenAI API, for ``shutdown_date`` only (ADR-0001 phase 3).

    The list states no limits or capabilities, and it depends on what the key's
    organisation may use. So the limits stay curated, an id it lacks means
    nothing, and it adds no models.
    """

    label = "OpenAI"
    filename = "openai_models.json"
    config_env = "OPENAI_MODELS_CONFIG_PATH"
    key_env = "OPENAI_API_KEY"
    url = "https://api.openai.com/v1/models"

    def fetch(self) -> Any:
        return catalog.fetch_json(self.url, headers={"Authorization": f"Bearer {self.api_key()}"})

    def validate(self, payload: Any) -> list[dict[str, Any]]:
        return catalog.validate_model_list(payload, self.label)

    def remember(self, memory: Mapping[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
        """Announced dates. A model leaves the list once it is shut down, and its date with it."""
        known = memory.get(_SHUTDOWN_DATES)
        dates = dict(known) if isinstance(known, dict) else {}
        for record in records:
            name = record["id"].lower()
            dates.pop(name, None)
            if _shutdown_date(record.get("shutdown_date")) is not None:
                dates[name] = record["shutdown_date"]
        return {_SHUTDOWN_DATES: dates}

    def merge(self, curated: list[Any], records: list[dict[str, Any]], memory: Mapping[str, Any]) -> MergeResult:
        dates = memory.get(_SHUTDOWN_DATES) or {}
        today = _today()
        result = MergeResult(models=[])
        for raw in curated:
            name = raw.get("model_name") if isinstance(raw, dict) else None
            shutdown = _shutdown_date(dates.get(name.lower())) if isinstance(name, str) else None
            if isinstance(name, str) and shutdown is not None and shutdown < today:
                if raw.get("enabled_by_default") is not False:
                    result.disabled.append(name)
                result.unavailable[name] = f"OpenAI shut it down on {shutdown.isoformat()}"
                raw = {**raw, "enabled_by_default": False}
            result.models.append(raw)
        return result


OPENAI_CATALOG = OpenAICatalog()


class OpenAIModelRegistry(CatalogBackedRegistry):
    """Capability registry backed by ``conf/openai_models.json``."""

    SOURCE: ClassVar[CatalogSource] = OPENAI_CATALOG

    def __init__(self, config_path: str | None = None) -> None:
        super().__init__(
            provider=ProviderType.OPENAI,
            friendly_prefix="OpenAI ({model})",
            config_path=config_path,
        )
