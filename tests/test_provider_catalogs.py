"""Gemini, OpenAI and OpenCode Go registries follow the provider's catalog (#240, ADR-0001 phases 2-4).

Pinned behaviour, per source:
  * Gemini -- the context window and thinking come from ``models.list``, its
    output limit only fills a blank; a model is withdrawn only if the list has returned it before; new models arrive disabled;
  * OpenAI -- only ``shutdown_date`` is read, and it is remembered after the
    model has left the list;
  * OpenCode Go -- an id the gateway no longer lists is disabled, not refused.

And for all three: a live provider follows a refresh, the key goes in a header
of a request that does not follow redirects, and a failed fetch changes nothing.
"""

from __future__ import annotations

import http.server
import json
import threading
from datetime import date

import pytest

from providers.gemini import GeminiModelProvider
from providers.openai import OpenAIModelProvider
from providers.opencode_go import OpenCodeGoProvider
from providers.registries import catalog
from providers.registries import openai as openai_registry_module
from providers.registries.base import CapabilityModelRegistry
from providers.registries.gemini import GEMINI_CATALOG
from providers.registries.openai import OPENAI_CATALOG
from providers.registries.opencode_go import OPENCODE_GO_CATALOG

PROVIDERS = {
    GEMINI_CATALOG: GeminiModelProvider,
    OPENAI_CATALOG: OpenAIModelProvider,
    OPENCODE_GO_CATALOG: OpenCodeGoProvider,
}


def _gemini(*names: str, context=1_000_000, output=64_000, **extra) -> dict:
    return {
        "models": [
            {
                "name": f"models/{name}",
                "displayName": name.title(),
                "inputTokenLimit": context,
                "outputTokenLimit": output,
                "supportedGenerationMethods": ["generateContent"],
                **extra,
            }
            for name in names
        ]
    }


def _openai(**dates: str | None) -> dict:
    return {"data": [{"id": name, "shutdown_date": value} for name, value in dates.items()]}


def _ids(*names: str) -> dict:
    return {"data": [{"id": name} for name in names]}


def _entry(name: str, **fields) -> dict:
    return {"model_name": name, "aliases": [f"{name}-alias"], "context_window": 100_000, **fields}


@pytest.fixture
def setup(monkeypatch):
    """Build a provider over ``bundled`` entries, with its catalog switched on."""
    monkeypatch.setenv("PAL_DYNAMIC_REGISTRY", "1")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    for source, provider_cls in PROVIDERS.items():
        monkeypatch.delenv(source.config_env, raising=False)
        monkeypatch.setenv(source.key_env, "test-key")
        monkeypatch.setattr(provider_cls, "_registry", provider_cls._registry)
        monkeypatch.setattr(provider_cls, "_exposed_snapshot", provider_cls._exposed_snapshot)
        monkeypatch.setattr(provider_cls, "MODEL_CAPABILITIES", provider_cls.MODEL_CAPABILITIES)
        source.reset()

    def build(source, bundled: list[dict]):
        monkeypatch.setattr(
            CapabilityModelRegistry, "_load_config_data", lambda self: json.loads(json.dumps({"models": bundled}))
        )
        provider_cls = PROVIDERS[source]
        provider_cls.reload_registry()
        return provider_cls("test-key")

    yield build
    for source in PROVIDERS:
        source.reset()


def _refresh(monkeypatch, source, payload) -> bool:
    monkeypatch.setattr(source, "fetch", lambda: payload)
    return source.refresh()


class TestGemini:
    def test_window_and_thinking_come_from_the_list(self, setup, monkeypatch):
        """gemini-4-argon: the list says 32,768 output tokens, Google's docs 65,536."""
        provider = setup(
            GEMINI_CATALOG,
            [_entry("gemini-a", max_output_tokens=65_536, intelligence_score=15), _entry("gemini-blank")],
        )

        assert _refresh(monkeypatch, GEMINI_CATALOG, _gemini("gemini-a", "gemini-blank", output=32_768, thinking=True))

        caps = provider.get_capabilities("gemini-a-alias")
        assert (caps.context_window, caps.max_output_tokens) == (1_000_000, 65_536)
        assert provider.get_capabilities("gemini-blank").max_output_tokens == 32_768
        assert caps.supports_extended_thinking is True
        assert caps.intelligence_score == 15

    def test_unstated_thinking_keeps_the_bundled_value(self, setup, monkeypatch):
        provider = setup(GEMINI_CATALOG, [_entry("gemini-a", supports_extended_thinking=True)])
        _refresh(monkeypatch, GEMINI_CATALOG, _gemini("gemini-a"))
        assert provider.get_capabilities("gemini-a").supports_extended_thinking is True

    def test_only_a_model_the_list_returned_before_is_withdrawn(self, setup, monkeypatch):
        provider = setup(GEMINI_CATALOG, [_entry("gemini-a"), _entry("gemini-b"), _entry("never-listed")])
        _refresh(monkeypatch, GEMINI_CATALOG, _gemini("gemini-a", "gemini-b"))
        assert provider.validate_model_name("never-listed") is True

        _refresh(monkeypatch, GEMINI_CATALOG, _gemini("gemini-a"))
        with pytest.raises(ValueError, match="'gemini-b' is unavailable: the Gemini API no longer lists it"):
            provider.get_capabilities("gemini-b")
        assert "gemini-b" not in provider.list_models()
        assert provider.validate_model_name("never-listed") is True

        # The next process starts from the cache and refuses it too.
        GEMINI_CATALOG.reset()
        GeminiModelProvider.reload_registry()
        assert GeminiModelProvider._registry.registry_source[0] == "cache"
        assert provider.validate_model_name("gemini-b") is False

        _refresh(monkeypatch, GEMINI_CATALOG, _gemini("gemini-a", "gemini-b"))
        assert provider.validate_model_name("gemini-b") is True

    def test_new_text_models_arrive_disabled(self, setup, monkeypatch):
        provider = setup(GEMINI_CATALOG, [_entry("gemini-a", aliases=["taken"])])
        payload = _gemini("gemini-a", "gemini-new", "taken", "gemini-new-tts")
        payload["models"] += _gemini("embedder", supportedGenerationMethods=["embedContent"])["models"]
        _refresh(monkeypatch, GEMINI_CATALOG, payload)

        assert provider.list_models(include_aliases=False) == ["gemini-a"]
        assert provider.get_capabilities("gemini-new").max_output_tokens == 64_000
        assert set(provider.get_all_model_capabilities()) == {"gemini-a", "gemini-new"}

    def test_a_partial_list_is_refused(self, setup, monkeypatch, caplog):
        setup(GEMINI_CATALOG, [_entry("gemini-a")])
        assert _refresh(monkeypatch, GEMINI_CATALOG, {**_gemini("gemini-b"), "nextPageToken": "x"}) is False
        assert "incomplete" in caplog.text

    def test_a_custom_endpoint_turns_the_refresh_off(self, setup, monkeypatch):
        monkeypatch.setenv("GEMINI_BASE_URL", "https://gateway.example")
        setup(GEMINI_CATALOG, [_entry("gemini-a")])
        assert GEMINI_CATALOG.start_refresh() is None
        assert GeminiModelProvider._registry.describe_source() == "bundled file (catalog refresh off)"


class TestOpenAI:
    @pytest.fixture(autouse=True)
    def _today(self, monkeypatch):
        self.today = date(2027, 1, 14)
        monkeypatch.setattr(openai_registry_module, "_today", lambda: self.today)

    def test_a_model_is_refused_from_the_day_after_its_shutdown_date(self, setup, monkeypatch):
        provider = setup(OPENAI_CATALOG, [_entry("gpt-old"), _entry("gpt-new")])
        _refresh(monkeypatch, OPENAI_CATALOG, _openai(**{"gpt-old": "2027-01-14", "gpt-new": None}))
        assert provider.validate_model_name("gpt-old") is True

        self.today = date(2027, 1, 15)
        OpenAIModelProvider._registry.reload()
        with pytest.raises(ValueError, match="'gpt-old' is unavailable: OpenAI shut it down on 2027-01-14"):
            provider.get_capabilities("gpt-old")
        assert provider.validate_model_name("gpt-old-alias") is False
        assert provider.validate_model_name("gpt-new") is True

    def test_the_date_survives_the_model_leaving_the_list(self, setup, monkeypatch):
        provider = setup(OPENAI_CATALOG, [_entry("gpt-old"), _entry("gpt-new")])
        _refresh(monkeypatch, OPENAI_CATALOG, _openai(**{"gpt-old": "2027-01-14", "gpt-new": None}))
        self.today = date(2027, 1, 20)
        OPENAI_CATALOG.reset()
        _refresh(monkeypatch, OPENAI_CATALOG, _openai(**{"gpt-new": None}))
        assert provider.validate_model_name("gpt-old") is False

    def test_a_withdrawn_date_is_forgotten(self, setup, monkeypatch):
        provider = setup(OPENAI_CATALOG, [_entry("gpt-old")])
        _refresh(monkeypatch, OPENAI_CATALOG, _openai(**{"gpt-old": "2027-01-01"}))
        assert provider.validate_model_name("gpt-old") is False
        _refresh(monkeypatch, OPENAI_CATALOG, _openai(**{"gpt-old": None}))
        assert provider.validate_model_name("gpt-old") is True

    def test_absence_and_unknown_ids_change_nothing(self, setup, monkeypatch):
        provider = setup(OPENAI_CATALOG, [_entry("gpt-unlisted")])
        _refresh(monkeypatch, OPENAI_CATALOG, _openai(**{"gpt-other": None, "gpt-bad": "soon"}))
        assert provider.list_models(include_aliases=False) == ["gpt-unlisted"]
        assert provider.validate_model_name("gpt-other") is False


class TestOpenCodeGo:
    def test_a_delisted_id_is_disabled_but_still_answers_to_its_name(self, setup, monkeypatch, caplog):
        caplog.set_level("INFO")
        provider = setup(OPENCODE_GO_CATALOG, [_entry("glm-a"), _entry("glm-b")])
        _refresh(monkeypatch, OPENCODE_GO_CATALOG, _ids("glm-a", "glm-new"))

        assert provider.list_models(include_aliases=False) == ["glm-a"]
        assert provider.validate_model_name("glm-b") is True
        assert provider._resolve_model_name("glm-b-alias") == "glm-b-alias"
        assert "disabled: glm-b" in caplog.text
        assert "glm-new" not in provider.get_all_model_capabilities()


@pytest.mark.parametrize("source", PROVIDERS, ids=lambda s: s.label)
class TestEverySource:
    def test_ranked_models_follow_a_refresh(self, setup, monkeypatch, source):
        provider = setup(source, [_entry("model-a"), _entry("model-b")])
        listed = {
            GEMINI_CATALOG: [_gemini("model-a", "model-b"), _gemini("model-a")],
            OPENAI_CATALOG: [_openai(**{"model-b": "2020-01-01"})],
            OPENCODE_GO_CATALOG: [_ids("model-a")],
        }[source]
        assert [name for name, _ in provider.get_capabilities_by_rank()] == ["model-a", "model-b"]
        for payload in listed:
            assert _refresh(monkeypatch, source, payload)
        assert [name for name, _ in provider.get_capabilities_by_rank()] == ["model-a"]

    @pytest.mark.parametrize("payload", [None, {}, {"data": [], "models": []}, {"error": "denied"}, []])
    def test_a_broken_payload_keeps_the_previous_registry(self, setup, monkeypatch, source, payload):
        provider = setup(source, [_entry("model-a")])
        assert _refresh(monkeypatch, source, payload) is False
        assert provider.list_models(include_aliases=False) == ["model-a"]
        assert catalog.read_cache(source.filename) is None

    def test_the_key_goes_in_a_header_only(self, setup, monkeypatch, source):
        seen = {}
        monkeypatch.setattr(catalog, "fetch_json", lambda url, headers: seen.update(url=url, headers=headers))
        source.fetch()
        assert "test-key" not in seen["url"]
        assert "test-key" in " ".join(seen["headers"].values())

    def test_a_pinned_file_turns_the_refresh_off(self, setup, monkeypatch, source, tmp_path):
        monkeypatch.setenv(source.config_env, str(tmp_path / "x.json"))
        assert source.start_refresh() is None

    def test_the_provider_names_its_source(self, source):
        assert PROVIDERS[source].CATALOG_SOURCE is source


def test_server_start_refreshes_each_configured_provider(monkeypatch):
    import server
    from providers.registry import REGISTERED_PROVIDER_CLASSES

    for provider_cls in REGISTERED_PROVIDER_CLASSES:
        monkeypatch.setattr(provider_cls, "is_configured", classmethod(lambda cls: cls is not GeminiModelProvider))
        if provider_cls.CATALOG_SOURCE is not None:
            monkeypatch.setattr(provider_cls.CATALOG_SOURCE, "start_refresh", lambda: threading.current_thread())
    assert sorted(server.start_catalog_refreshes()) == ["openai", "opencode_go", "openrouter"]


def test_a_keyed_request_does_not_follow_a_redirect():
    """urllib would repeat the Authorization header at the redirect target."""
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", "/elsewhere")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_port}/start"
        with pytest.raises(OSError, match="302"):
            catalog.fetch_json(url, headers={"Authorization": "Bearer k"})
        assert hits == ["/start"]
        assert catalog.fetch_json(url) == {}
        httpd.shutdown()
