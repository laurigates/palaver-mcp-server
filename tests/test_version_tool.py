"""The version tool checks this project's releases and lists every provider.

#273: the update check fetched upstream's ``config.py`` and regex-parsed a
literal ``__version__`` that this fork's ``config.py`` no longer contains, so
it never reported a real update. It now reads this project's PyPI metadata.

#268: the provider list was a hand-written four-entry list that missed
OpenCode Go. It is now derived from the registry's priority order.
"""

import asyncio
import io
import json
from urllib.error import URLError

import pytest

import tools.version as version_module
from providers.registry import PROVIDER_CLASS_BY_TYPE, ModelProviderRegistry
from providers.shared import ProviderType
from tools.version import PYPI_JSON_URL, VersionTool, fetch_latest_version


class _FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _pypi_payload(version: str, uploaded: str) -> bytes:
    return json.dumps(
        {
            "info": {"name": "palaver-mcp-server", "version": version},
            "releases": {version: [{"upload_time_iso_8601": uploaded}]},
        }
    ).encode()


def test_update_check_queries_this_projects_pypi_metadata(monkeypatch):
    requested = []

    def fake_urlopen(url, timeout):
        requested.append(url)
        return _FakeResponse(_pypi_payload("13.2.0", "2026-12-10T08:00:00.000000Z"))

    monkeypatch.setattr(version_module, "urlopen", fake_urlopen)

    assert fetch_latest_version() == ("13.2.0", "2026-12-10")
    assert requested == ["https://pypi.org/pypi/palaver-mcp-server/json"]
    assert PYPI_JSON_URL == requested[0]


def test_update_check_never_points_at_upstream():
    source = open(version_module.__file__, encoding="utf-8").read()
    assert "BeehiveInnovations" not in source


def test_update_check_without_upload_time_reports_unknown(monkeypatch):
    payload = json.dumps({"info": {"version": "13.2.0"}, "releases": {}}).encode()
    monkeypatch.setattr(version_module, "urlopen", lambda url, timeout: _FakeResponse(payload))

    assert fetch_latest_version() == ("13.2.0", "Unknown")


@pytest.mark.parametrize(
    "body",
    [b"not json", json.dumps({"info": {}}).encode(), json.dumps([]).encode()],
)
def test_update_check_returns_none_on_unparseable_metadata(monkeypatch, body):
    monkeypatch.setattr(version_module, "urlopen", lambda url, timeout: _FakeResponse(body))

    assert fetch_latest_version() is None


def test_update_check_returns_none_when_offline(monkeypatch):
    def offline(url, timeout):
        raise URLError("no network")

    monkeypatch.setattr(version_module, "urlopen", offline)

    assert fetch_latest_version() is None


def _run_version_tool(monkeypatch, latest):
    monkeypatch.setattr(version_module, "fetch_latest_version", lambda: latest)
    result = asyncio.run(VersionTool().execute({}))
    return json.loads(result[0].text)["content"]


def test_update_available_tells_uvx_users_how_to_upgrade(monkeypatch):
    monkeypatch.setattr(version_module, "__version__", "13.0.0")
    text = _run_version_tool(monkeypatch, ("13.2.0", "2026-12-10"))

    assert "UPDATE AVAILABLE" in text
    assert "**Latest Version (PyPI)**: 13.2.0" in text
    assert "uvx palaver-mcp-server@latest" in text


def test_version_tool_lists_every_registered_provider(monkeypatch):
    text = _run_version_tool(monkeypatch, None)
    providers_section = text.split("**Providers**:")[1].split("\n\n")[0]

    assert len(ModelProviderRegistry.PROVIDER_PRIORITY_ORDER) == len(ProviderType)
    for provider_type in ModelProviderRegistry.PROVIDER_PRIORITY_ORDER:
        name = PROVIDER_CLASS_BY_TYPE[provider_type].display_label()
        assert f"- **{name}**:" in providers_section
    assert "- **OpenCode Go**:" in providers_section
