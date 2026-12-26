"""A name two providers serve, allow-listed on the lower-priority one."""

import asyncio

import pytest

import utils.model_restrictions as model_restrictions
from providers.registry import ModelProviderRegistry
from providers.shared import ProviderType
from tools.chat import ChatTool
from tools.listmodels import ListModelsTool


@pytest.fixture
def go_allows_a_shared_name(monkeypatch):
    # gpt-6-luna is in both the OpenAI and the OpenCode Go catalog; OpenAI has priority.
    monkeypatch.setenv("OPENCODE_API_KEY", "real-opencode")
    monkeypatch.setenv("OPENCODE_GO_ALLOWED_MODELS", "gpt-6-luna")
    model_restrictions._restriction_service = None
    ModelProviderRegistry.register_provider(
        ProviderType.OPENCODE_GO, ModelProviderRegistry.provider_class_for(ProviderType.OPENCODE_GO)
    )
    yield
    model_restrictions._restriction_service = None


def test_listed_owner_is_the_provider_that_serves_the_name(go_allows_a_shared_name):
    served_by = ModelProviderRegistry.get_provider_for_model("gpt-6-luna").get_provider_type()

    assert served_by is ProviderType.OPENAI
    assert ModelProviderRegistry.get_available_models(respect_restrictions=True)["gpt-6-luna"] is served_by


def test_listmodels_still_shows_the_name_under_the_provider_that_allows_it(go_allows_a_shared_name):
    output = asyncio.run(ListModelsTool().execute({}))[0].text
    go_section = output.split(
        f"## {ModelProviderRegistry.provider_class_for(ProviderType.OPENCODE_GO).display_label()}"
    )[1]

    assert "gpt-6-luna" in go_section.split("\n## ")[0]


def test_tool_schema_still_ranks_the_name(go_allows_a_shared_name):
    summaries, _, restricted = ChatTool()._get_ranked_model_summaries(limit=50)

    assert restricted
    assert any(s.startswith("gpt-6-luna") for s in summaries)
