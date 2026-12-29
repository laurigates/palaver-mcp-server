"""``reload()`` never shows a reader a half-swapped registry (#250, ADR-0001).

A catalog refresh reloads the live registry on a background thread while
requests resolve against it. These tests need no threads: ``sys.settrace``
runs the other side at every line the code under test executes, which covers
every point where a thread switch between lines could land.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from providers.registries import base as base_module
from providers.registries import dynamic as dynamic_module
from providers.registries import openrouter as openrouter_module
from providers.registries.base import CAPABILITY_FIELD_NAMES, CapabilityModelRegistry
from providers.registries.dynamic import CatalogState
from providers.registries.openrouter import OPENROUTER_CATALOG, OpenRouterModelRegistry
from providers.shared import ModelCapabilities, ProviderType

REGISTRY_SOURCES = {base_module.__file__, dynamic_module.__file__, openrouter_module.__file__}

# The reload moves the shared alias to another model, drops one entry and adds one.
OLD = [
    {"model_name": "vendor/old", "aliases": ["shared"], "context_window": 1_000, "note": "old"},
    {"model_name": "vendor/both", "aliases": ["both"], "context_window": 1_000, "note": "old"},
]
NEW = [
    {"model_name": "vendor/both", "aliases": ["both"], "context_window": 2_000, "note": "new"},
    {"model_name": "vendor/new", "aliases": ["shared"], "context_window": 2_000, "note": "new"},
]


class _NotedRegistry(CapabilityModelRegistry):
    """A registry with one extra key, so ``get_entry`` has something to show."""

    def __init__(self, path: Path) -> None:
        super().__init__(
            env_var_name="UNUSED_MODELS_CONFIG_PATH",
            default_filename="unused.json",
            provider=ProviderType.OPENROUTER,
            friendly_prefix="{model}",
            config_path=str(path),
        )

    def _extra_keys(self) -> set[str]:
        return {"note"}

    def _finalise_entry(self, entry: dict) -> tuple[ModelCapabilities, dict]:
        filtered = {k: v for k, v in entry.items() if k in CAPABILITY_FIELD_NAMES}
        filtered.setdefault("provider", self._provider_default())
        return ModelCapabilities(**filtered), {"note": entry["note"]}


def _at_each_line(operation: Callable[[], Any], observer: Callable[[], None]) -> Any:
    """Run ``operation``, calling ``observer`` before every registry line it executes."""
    previous = sys.gettrace()

    def trace(frame, event, arg):
        if frame.f_code.co_filename not in REGISTRY_SOURCES:
            return None
        if event == "line":
            sys.settrace(None)
            try:
                observer()
            finally:
                sys.settrace(trace)
        return trace

    sys.settrace(trace)
    try:
        return operation()
    finally:
        sys.settrace(previous)


def _view(registry: _NotedRegistry) -> str:
    names = ("shared", "both", "vendor/old", "vendor/both", "vendor/new")
    resolved = {name: getattr(registry.resolve(name), "context_window", None) for name in names}
    entries = [(name, caps.context_window, extras) for name, caps, extras in registry.iter_entries()]
    notes = {name: registry.get_entry(name) for name in names}
    listed = (registry.list_models(), registry.list_aliases())
    return json.dumps([resolved, entries, notes, listed], sort_keys=True)


@pytest.fixture
def noted(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": OLD}))
    registry = _NotedRegistry(path)
    path.write_text(json.dumps({"models": NEW}))
    return registry


def test_reader_sees_the_old_or_the_new_registry_at_every_line_of_reload(noted):
    old = _view(noted)
    seen: list[str] = []

    _at_each_line(noted.reload, lambda: seen.append(_view(noted)))

    new = _view(noted)
    assert old != new
    assert old in seen, "the observer must have run while the old maps were live"
    assert set(seen) <= {old, new}, "a reader saw a mix of old and new maps"


@pytest.mark.parametrize("lookup", ["resolve", "get_capabilities", "get_model_config"])
def test_lookup_survives_a_reload_at_any_line(tmp_path, lookup):
    """The alias moves to a model the old maps lack, and its old target disappears."""
    path = tmp_path / "models.json"
    line = 0
    while True:
        path.write_text(json.dumps({"models": OLD}))
        registry = _NotedRegistry(path)
        path.write_text(json.dumps({"models": NEW}))
        remaining = [line]

        def reload_once(registry=registry, remaining=remaining):
            if remaining[0] == 0:
                registry.reload()
            remaining[0] -= 1

        found = _at_each_line(lambda registry=registry: getattr(registry, lookup)("shared"), reload_once)
        if remaining[0] >= 0:
            break  # the lookup finished before this line: every line has been tried
        assert found is not None, f"reload before line {line} of {lookup}() lost the alias"
        assert found.model_name in {"vendor/old", "vendor/new"}
        line += 1
    assert line > 0


def test_iteration_survives_a_reload(noted):
    entries = noted.iter_entries()
    first = next(entries)
    noted.reload()
    assert [(name, extras) for name, _, extras in [first, *entries]] == [
        ("vendor/old", {"note": "old"}),
        ("vendor/both", {"note": "old"}),
    ]


def test_failed_reload_leaves_the_previous_registry_untouched(tmp_path, noted):
    old = _view(noted)
    broken = [dict(NEW[0]), {**NEW[1], "aliases": ["both"]}]
    (tmp_path / "models.json").write_text(json.dumps({"models": broken}))
    with pytest.raises(ValueError, match="Duplicate alias"):
        noted.reload()
    assert _view(noted) == old


def test_withdrawn_names_and_source_swap_with_the_maps(monkeypatch):
    """A withdrawn model must not become callable while a refresh is reloading."""
    monkeypatch.setenv("PAL_DYNAMIC_REGISTRY", "1")
    monkeypatch.delenv("OPENROUTER_MODELS_CONFIG_PATH", raising=False)
    bundled = {"models": [{"model_name": "vendor/gone"}, {"model_name": "vendor/kept", "context_window": 1_000}]}
    monkeypatch.setattr(CapabilityModelRegistry, "_load_config_data", lambda self: json.loads(json.dumps(bundled)))

    def set_catalog(context: int, fetched_at: float) -> None:
        payload = {"data": [{"id": "vendor/kept", "context_length": context}]}
        state = CatalogState(payload, fetched_at, "live")
        monkeypatch.setattr(OPENROUTER_CATALOG, "current", lambda: state)

    def view() -> tuple:
        kept = registry.resolve("vendor/kept")
        assert kept is not None
        return registry.is_withdrawn("vendor/gone"), registry.registry_source, kept.context_window

    set_catalog(2_000, 1.0)
    registry = OpenRouterModelRegistry()
    old = view()
    assert old == (True, ("live", 1.0), 2_000)

    set_catalog(3_000, 2.0)
    seen: list[tuple] = []
    _at_each_line(registry.reload, lambda: seen.append(view()))

    assert view() == (True, ("live", 2.0), 3_000)
    assert old in seen
    assert set(seen) <= {old, view()}


def test_provider_lookup_survives_a_refresh_that_withdraws_the_model(monkeypatch):
    """A lookup answers from the old catalog or refuses; it never returns the withdrawn entry."""
    from providers.openrouter import OpenRouterProvider

    monkeypatch.setenv("PAL_DYNAMIC_REGISTRY", "1")
    monkeypatch.delenv("OPENROUTER_MODELS_CONFIG_PATH", raising=False)
    bundled = {"models": [{"model_name": "vendor/going"}, {"model_name": "vendor/kept"}]}
    monkeypatch.setattr(CapabilityModelRegistry, "_load_config_data", lambda self: json.loads(json.dumps(bundled)))

    def set_catalog(*names: str) -> None:
        payload = {"data": [{"id": name, "context_length": 1_000} for name in names]}
        state = CatalogState(payload, 1.0, "live")
        monkeypatch.setattr(OPENROUTER_CATALOG, "current", lambda: state)

    line = 0
    while True:
        set_catalog("vendor/going", "vendor/kept")
        registry = OpenRouterModelRegistry()
        monkeypatch.setattr(OpenRouterProvider, "_registry", registry)
        provider = OpenRouterProvider("test-key")
        set_catalog("vendor/kept")
        remaining = [line]

        def reload_once(registry=registry, remaining=remaining):
            if remaining[0] == 0:
                registry.reload()
            remaining[0] -= 1

        try:
            found = _at_each_line(lambda p=provider: p._lookup_capabilities("vendor/going"), reload_once)
        except ValueError as exc:
            assert "unavailable" in str(exc)
        else:
            assert found is not None and found.enabled_by_default, f"withdrawn entry returned (line {line})"
        if remaining[0] >= 0:
            break
        line += 1
    assert line > 0
