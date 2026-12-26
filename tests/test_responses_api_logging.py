"""The Responses API log line names the request but carries no prompt or image data (issue #310)."""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from providers.openai import OpenAIModelProvider


@pytest.mark.asyncio
async def test_responses_request_log_has_no_prompt_or_image(caplog):
    provider = OpenAIModelProvider("test-key")
    params = {
        "model": "gpt-6-luna",
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "SENTINEL-PROMPT"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SENTINELIMAGE"}},
                ],
            },
            {"role": "assistant", "content": [{"type": "output_text", "text": "SENTINEL-REPLY"}]},
        ],
    }
    client = MagicMock()
    client.responses.create = AsyncMock()

    with patch.object(OpenAIModelProvider, "client", client), caplog.at_level(logging.DEBUG):
        await provider._call_api({"endpoint": "responses", "params": params})

    assert "gpt-6-luna" in caplog.text
    assert "[15 chars]" in caplog.text
    assert "SENTINEL" not in caplog.text
    # The request itself is sent unredacted.
    assert client.responses.create.await_args.kwargs == params
    assert params["input"][0]["content"][0]["text"] == "SENTINEL-PROMPT"
