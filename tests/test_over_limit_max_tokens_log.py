"""A provider 400 caused by an over-limit output ceiling leaves one countable log line (#250).

The PRD's phase 1 success measure is that OpenRouter returns no such 400, which
needs a line that ``grep -c`` can count: one per failed call, none for other 400s.
"""

import logging
import time

import httpx
import pytest
from openai import BadRequestError, RateLimitError

from providers.openai import OpenAIModelProvider
from providers.openai_compatible import over_limit_reason
from providers.openrouter import OpenRouterProvider

MARKER = "Over-limit output request:"
MODEL = "google/gemini-3.8-flash"

OUTPUT_LIMIT_MESSAGES = [
    "max_tokens is too large: 200000. This model supports at most 16384 completion tokens, whereas you provided 200000.",
    "max_tokens: 200000 > 128000, which is the maximum allowed number of output tokens for this model",
    "`max_tokens` must be less than or equal to `8192`",
    "Invalid max_tokens value, the valid range of max_tokens is [1, 8192]",
    # Gemini: https://discuss.ai.google.dev/t/101543
    "Unable to submit request because it has a maxOutputTokens value of 100000 but the supported range is from "
    "1 (inclusive) to 65537 (exclusive). Update the value and try again.",
    # Bedrock: https://github.com/vercel/ai/issues/2772
    "The maximum tokens you requested exceeds the model limit of 8192. "
    "Try again with a maximum tokens value that is lower than 8192.",
    "Invalid 'max_output_tokens': integer above maximum value. Expected a value <= 128000, but got 200000 instead.",
    "max_tokens: the maximum value is 8192",
]
CONTEXT_MESSAGES = [
    "This endpoint's maximum context length is 200000 tokens. However, you requested about 210000 tokens "
    "(10000 of text input, 200000 in the output). Please reduce the length of either one.",
    "This model's maximum context length is 128000 tokens. However, you requested 130000 tokens "
    "(120000 in the messages, 10000 in the completion).",
    "input length and `max_tokens` exceed context limit: 198000 + 8192 > 200000",
]
OTHER_MESSAGES = [
    "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
    "`max_tokens` must be greater than `thinking.budget_tokens`",
    "prompt is too long: 210000 tokens > 200000 maximum",
    # The input alone is over the window, so no output ceiling would have fitted.
    "This endpoint's maximum context length is 200000 tokens. However, you requested about 260000 tokens "
    "(250000 of text input, 10000 in the output).",
    "This model's maximum context length is 128000 tokens. However, you requested 160000 tokens "
    "(120000 in the messages, 30000 in the functions, 10000 in the completion).",
    # The limit named belongs to another clause or another parameter.
    "thinking.budget_tokens: 40000 must be less than max_tokens. The maximum budget is 32000",
    "max_tokens must be at least 16; temperature exceeds 1",
    "Invalid content in messages[1]: 'set max_tokens to the maximum allowed'",
    # https://platform.claude.com/docs/en/build-with-claude/extended-thinking/troubleshooting
    "`thinking.budget_tokens` should not exceed maximum possible tokens in the context window.",
    "Invalid image URL",
]


def _error(message: str, cls=BadRequestError, status: int = 400, raw: bool = False):
    detail = {"message": message, "code": status}
    if raw:  # how OpenRouter relays an upstream provider's error
        detail = {"message": "Provider returned error", "code": status, "metadata": {"raw": message}}
    body = {"error": detail}
    response = httpx.Response(status, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))
    return cls(f"Error code: {status} - {body}", response=response, body=detail)


async def _call(provider, model, exc, monkeypatch, caplog, max_output_tokens: int | None = 200_000) -> list[str]:
    async def fail(request):
        raise exc

    monkeypatch.setattr(provider, "_call_api", fail)
    monkeypatch.setattr(type(provider), "RETRY_DELAYS", [0.0])
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="API error"):
        await provider.generate_content("the prompt", model, max_output_tokens=max_output_tokens)
    return [record.getMessage() for record in caplog.records if MARKER in record.getMessage()]


@pytest.mark.parametrize("raw", [False, True], ids=["direct", "relayed"])
@pytest.mark.parametrize(
    "message, reason",
    [(m, "output_limit") for m in OUTPUT_LIMIT_MESSAGES] + [(m, "context_length") for m in CONTEXT_MESSAGES],
)
async def test_over_limit_400_logs_one_line(monkeypatch, caplog, message, reason, raw):
    provider = OpenRouterProvider("test-key")
    lines = await _call(provider, MODEL, _error(message, raw=raw), monkeypatch, caplog)
    assert lines == [f"{MARKER} provider=openrouter model={MODEL} reason={reason} max_tokens=200000"]


@pytest.mark.parametrize("message", OTHER_MESSAGES)
async def test_other_400s_are_not_counted(monkeypatch, caplog, message):
    assert await _call(OpenRouterProvider("test-key"), MODEL, _error(message), monkeypatch, caplog) == []


async def test_other_statuses_are_not_counted(monkeypatch, caplog):
    exc = _error(OUTPUT_LIMIT_MESSAGES[0], RateLimitError, 429)
    assert await _call(OpenRouterProvider("test-key"), MODEL, exc, monkeypatch, caplog) == []


async def test_a_request_without_a_ceiling_is_not_counted(monkeypatch, caplog):
    exc = _error(OUTPUT_LIMIT_MESSAGES[0])
    assert await _call(OpenRouterProvider("test-key"), MODEL, exc, monkeypatch, caplog, None) == []


async def test_openai_ceiling_parameter_is_read_too(monkeypatch, caplog):
    message = OUTPUT_LIMIT_MESSAGES[0].replace("max_tokens", "max_completion_tokens")
    lines = await _call(OpenAIModelProvider("test-key"), "gpt-5.2", _error(message), monkeypatch, caplog)
    assert lines == [f"{MARKER} provider=openai model=gpt-5.2 reason=output_limit max_tokens=200000"]


@pytest.mark.parametrize("text", ["context length is 1 " * 20_000 + "max_tokens", "max_tokens " * 200_000])
def test_a_long_error_text_is_matched_quickly(text):
    """The matcher runs on provider-controlled text on the event loop."""
    exc = _error(text)
    started = time.perf_counter()
    over_limit_reason(exc)
    assert time.perf_counter() - started < 1
