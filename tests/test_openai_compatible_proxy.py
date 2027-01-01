"""Provider requests go through the environment's proxy, except to local servers.

The client used to hide every proxy variable, so on a machine whose only way
out is a proxy each OpenAI-compatible call failed while Gemini's worked.
"""

import http.server
import threading

import httpx
import pytest

from providers.custom import CustomProvider
from providers.openai import OpenAIModelProvider

PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


@pytest.fixture
def proxy(monkeypatch):
    """A proxy that records the hosts it is asked for and refuses them all."""
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_CONNECT(self):
            seen.append(self.path)
            self.send_error(403)

        def do_GET(self):
            seen.append(self.path)
            self.send_error(403)

        def log_message(self, *args):
            pass

    for name in PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{httpd.server_port}"
        monkeypatch.setenv("HTTPS_PROXY", url)
        monkeypatch.setenv("HTTP_PROXY", url)
        yield seen
        httpd.shutdown()


async def test_a_public_endpoint_is_reached_through_the_proxy(proxy):
    client = OpenAIModelProvider("key").client._client
    with pytest.raises(httpx.ProxyError):
        await client.get("https://api.openai.com/v1/models")
    assert proxy == ["api.openai.com:443"]


async def test_no_proxy_is_honoured(proxy, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,example.invalid")
    client = OpenAIModelProvider("key").client._client
    with pytest.raises(httpx.ConnectError):
        await client.get("https://example.invalid/v1/models")
    assert proxy == []


@pytest.mark.parametrize(
    "host", ["localhost", "127.0.0.1", "192.168.1.20", "ollama", "nas.local", "host.docker.internal"]
)
def test_a_local_server_skips_the_proxy(proxy, host):
    provider = CustomProvider(api_key="", base_url=f"http://{host}:11434/v1")
    assert not any(provider.client._client._mounts.values())


def test_a_remote_custom_endpoint_uses_the_proxy(proxy):
    provider = CustomProvider(api_key="k", base_url="https://llm.example.com/v1")
    assert any(provider.client._client._mounts.values())


def test_an_injected_transport_is_not_replaced_by_the_proxy(proxy):
    provider = OpenAIModelProvider("key")
    provider._test_transport = httpx.MockTransport(lambda request: httpx.Response(200))
    assert not any(provider.client._client._mounts.values())


def test_a_socks_proxy_is_supported(proxy, monkeypatch):
    monkeypatch.delenv("HTTPS_PROXY")
    monkeypatch.setenv("ALL_PROXY", "socks5://127.0.0.1:1080")
    assert any(OpenAIModelProvider("key").client._client._mounts.values())
