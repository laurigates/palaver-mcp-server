"""Links meant for this project point at this project, not upstream (#274).

Upstream (BeehiveInnovations/pal-mcp-server) has been dormant since
2025-12-15. Security reports, the OpenRouter referer, issue-template links
and setup docs sent users there. Lineage links stay: the README rename note,
NOTICE, the changelog and tests citing the upstream issue they reproduce.
"""

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = "BeehiveInnovations/pal-mcp-server"
OURS = "https://github.com/laurigates/palaver-mcp-server"

# Files where an upstream link records lineage, not where to go.
LINEAGE_FILES = {
    "README.md",
    "NOTICE",
    "CHANGELOG.md",
    "tests/test_model_metadata_continuation.py",
    "tests/test_upstream_links.py",
}


def _tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [line for line in out.splitlines() if line and line != "uv.lock"]


def test_no_upstream_links_outside_lineage_files():
    offenders = []
    for rel in _tracked_files():
        if rel in LINEAGE_FILES:
            continue
        path = REPO_ROOT / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        if UPSTREAM in text:
            offenders.append(rel)
    assert offenders == []


def test_security_reports_go_to_this_repository():
    text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"{OURS}/security/advisories/new" in text


def test_openrouter_default_referer_is_this_project():
    from providers.openrouter import DEFAULT_REFERER

    assert DEFAULT_REFERER == OURS
