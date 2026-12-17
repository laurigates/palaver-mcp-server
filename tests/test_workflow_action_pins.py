"""Third-party actions in .github/workflows are pinned to commit SHAs (#276).

A tag or branch ref is mutable: whoever controls the action's repository can
move it. release-please.yml's publish jobs mint PyPI upload credentials, and
`pypa/gh-action-pypi-publish@release/v1` was a branch. Every third-party
`uses:` names a full 40-hex SHA with a `# vX.Y.Z` comment, which Renovate's
helpers:pinGitHubActionDigests preset keeps current. laurigates/.github's own
reusable workflows stay at @main, as that repository's convention is.

The files are read as text: PyYAML is not a dependency of this project.
"""

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))

USES = re.compile(r"^\s*(?:-\s+)?uses:\s*(\S+)(.*)$", re.MULTILINE)
PINNED = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")
VERSION_COMMENT = re.compile(r"#\s*v\d+(\.\d+)*\b")
FIRST_PARTY = "laurigates/.github/"


def _third_party_uses():
    for workflow in WORKFLOWS:
        for match in USES.finditer(workflow.read_text(encoding="utf-8")):
            ref, rest = match.group(1), match.group(2)
            if ref.startswith(("./", FIRST_PARTY, "docker://")):
                continue
            yield workflow.name, ref, rest


def test_workflows_exist():
    assert WORKFLOWS


def test_third_party_actions_are_pinned_to_a_commit_sha():
    unpinned = [f"{name}: {ref}" for name, ref, _ in _third_party_uses() if not PINNED.match(ref)]
    assert unpinned == []


def test_each_pin_names_its_version():
    missing = [f"{name}: {ref}" for name, ref, rest in _third_party_uses() if not VERSION_COMMENT.search(rest)]
    assert missing == []


def test_renovate_keeps_the_digests_current():
    config = json.loads((REPO_ROOT / "renovate.json").read_text(encoding="utf-8"))
    assert "helpers:pinGitHubActionDigests" in config["extends"]
