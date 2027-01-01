"""Registry loader for Gemini model capabilities, and Google's own model list."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from utils.env import get_env

from ..shared import ProviderType
from . import catalog
from .dynamic import CatalogBackedRegistry, CatalogSource, KeyedCatalogSource, MergeResult

_SEEN = "seen"


def _model_id(record: dict[str, Any]) -> str:
    return record["name"].removeprefix("models/")


def _fact_fields(record: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any]:
    """Limits and thinking support of one ``models.list`` record, for ``entry``.

    ``outputTokenLimit`` only fills a blank. It is not the ceiling for every
    model: on 2026-12-29 it was 32,768 for gemini-4-argon, for which Google
    documents 65,536 on a plain call, and taking it would halve the longest
    answer. The list states no image or tool support. It leaves ``thinking`` out where
    the model does not think, which reads the same as "not stated", so only a
    true value is taken.
    """
    out: dict[str, Any] = {}
    context = catalog.bounded_limit(record.get("inputTokenLimit"))
    if context is not None:
        out["context_window"] = context
    window = context or catalog.bounded_limit(entry.get("context_window")) or catalog.MAX_TOKEN_LIMIT
    output = catalog.bounded_limit(record.get("outputTokenLimit"), window)
    if output is not None and entry.get("max_output_tokens") is None:
        out["max_output_tokens"] = output
    if record.get("thinking") is True:
        out["supports_extended_thinking"] = True
    return out


class GeminiCatalog(KeyedCatalogSource):
    """``models.list`` of the Gemini API (ADR-0001 phase 2)."""

    label = "Gemini"
    filename = "gemini_models.json"
    config_env = "GEMINI_MODELS_CONFIG_PATH"
    key_env = "GEMINI_API_KEY"
    # 1000 is the largest page the API returns, so one request covers the list.
    url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"

    def enabled(self) -> bool:
        # A custom endpoint has its own models, and its key is not Google's to see.
        return super().enabled() and not get_env("GEMINI_BASE_URL")

    def fetch(self) -> Any:
        return catalog.fetch_json(self.url, headers={"x-goog-api-key": self.api_key()})

    def validate(self, payload: Any) -> list[dict[str, Any]]:
        if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
            raise ValueError("Gemini model list has no 'models' list")
        if payload.get("nextPageToken"):
            raise ValueError("Gemini model list is incomplete: it continues on another page")
        records = [
            record
            for record in payload["models"]
            if isinstance(record, dict) and isinstance(record.get("name"), str) and _model_id(record).strip()
        ]
        if not records:
            raise ValueError("Gemini model list has no valid models")
        return records

    def remember(self, memory: Mapping[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
        """Every id the list has returned: only one of those can be withdrawn."""
        seen = memory.get(_SEEN)
        known = {name for name in seen if isinstance(name, str)} if isinstance(seen, list) else set()
        return {_SEEN: sorted(known | {_model_id(record).lower() for record in records})}

    def merge(self, curated: list[Any], records: list[dict[str, Any]], memory: Mapping[str, Any]) -> MergeResult:
        index = {_model_id(record).lower(): record for record in records}
        seen = set(memory.get(_SEEN) or [])
        result = MergeResult(models=[])
        for raw in curated:
            if not isinstance(raw, dict) or not isinstance(raw.get("model_name"), str):
                result.models.append(raw)
                continue
            entry = dict(raw)
            name = entry["model_name"]
            record = index.get(name.lower())
            if record is not None:
                entry.update(_fact_fields(record, entry))
            elif name.lower() in seen:
                if entry.get("enabled_by_default") is not False:
                    result.disabled.append(name)
                entry["enabled_by_default"] = False
                result.unavailable[name] = "the Gemini API no longer lists it"
            result.models.append(entry)

        claimed = catalog.claimed_names(curated)
        for record in records:
            model_id = _model_id(record)
            methods = record.get("supportedGenerationMethods")
            if model_id.lower() in claimed or not isinstance(methods, list) or "generateContent" not in methods:
                continue
            if not catalog.is_new_model_candidate({"id": model_id}):
                continue
            claimed.add(model_id.lower())
            entry = {"model_name": model_id, "enabled_by_default": False, **_fact_fields(record, {})}
            if isinstance(record.get("displayName"), str) and record["displayName"]:
                entry["description"] = record["displayName"]
            result.models.append(entry)
        return result


GEMINI_CATALOG = GeminiCatalog()


class GeminiModelRegistry(CatalogBackedRegistry):
    """Capability registry backed by ``conf/gemini_models.json``."""

    SOURCE: ClassVar[CatalogSource] = GEMINI_CATALOG

    def __init__(self, config_path: str | None = None) -> None:
        super().__init__(
            provider=ProviderType.GOOGLE,
            friendly_prefix="Gemini ({model})",
            config_path=config_path,
        )
