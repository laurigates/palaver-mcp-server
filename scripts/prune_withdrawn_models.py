#!/usr/bin/env python3
"""Remove OpenRouter models whose withdrawal is proven, and nothing else.

The weekly model-registry audit reports drift; this script acts on the one
slice of it that needs no judgment, so the workflow can merge the result
unattended once CI passes. A model is removed from conf/openrouter_models.json
only when all of these hold:

  * the audit reports it ``deprecated`` with ``confirmed`` confidence (only the
    OpenRouter catalog yields that; models.dev findings are ``review``);
  * the withdrawal is proven, not predicted:
      - "absent from the openrouter catalog" AND OpenRouter's per-model
        endpoints API answers 404 or lists zero endpoints, or
      - the catalog's ``expiration_date`` is today or earlier;
  * neither its model_name nor any alias appears in another tracked file
    (tests, provider code, docs, other configs). A referenced model is left
    for a human, because removing it breaks or silently changes something.

Everything else -- review-confidence findings, future expirations, stale
metadata, candidate additions -- stays in the audit report for a human or the
model-registry-audit skill.

Usage:
  python scripts/prune_withdrawn_models.py --audit audit.json [--today YYYY-MM-DD] [--report out.md]

Exit codes: 0 models removed, 3 nothing to remove, 2 could not run.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = "conf/openrouter_models.json"
ENDPOINTS_URL = "https://openrouter.ai/api/v1/models/{model}/endpoints"
USER_AGENT = "palaver-mcp-server-model-prune/1 (+https://github.com/laurigates/palaver-mcp-server)"

# Files whose mention of a model does not count as a reference: the config being
# pruned, the audit's own report, release history, and the cache-price table (a
# price for a withdrawn model is harmless, and old transcripts still need it).
REFERENCE_EXCLUDES = (CONFIG, "docs/model-audit/", "CHANGELOG.md", "scripts/cache_multipliers.json")

EXIT_REMOVED, EXIT_NOTHING, EXIT_ERROR = 0, 3, 2


@dataclass(frozen=True)
class Decision:
    model: str
    remove: bool
    reason: str


def withdrawal_evidence(finding: dict, today: dt.date, endpoint_count: Callable[[str], int | None]) -> str | None:
    """Return the proof that a confirmed-deprecated model is gone, or None."""
    detail = finding.get("detail", "")
    model = finding["model_name"]
    expires = finding.get("expires")
    if expires:
        try:
            when = dt.date.fromisoformat(str(expires)[:10])
        except ValueError:
            return None
        return f"expiration_date {when} has passed" if when <= today else None
    if detail.startswith("absent from the openrouter catalog"):
        count = endpoint_count(model)
        if count == 0:
            return "absent from the catalog and the endpoints API lists no endpoints"
    return None


def references(names: Iterable[str], tracked: dict[str, str]) -> dict[str, list[str]]:
    """Map each name to the tracked files (outside REFERENCE_EXCLUDES) mentioning it."""
    hits: dict[str, list[str]] = {}
    for name in names:
        files = [
            path for path, text in tracked.items() if not path.startswith(REFERENCE_EXCLUDES) and _mentions(text, name)
        ]
        if files:
            hits[name] = sorted(files)
    return hits


def _mentions(text: str, name: str) -> bool:
    """Whole-token match: `gpt5` must not match `gpt5nano`, nor `x/m` match `x/m-2`."""
    lowered, needle = text.lower(), name.lower()
    start = 0
    while (i := lowered.find(needle, start)) != -1:
        before = lowered[i - 1] if i else " "
        after = lowered[i + len(needle)] if i + len(needle) < len(lowered) else " "
        if not _token_char(before) and not _token_char(after):
            return True
        start = i + 1
    return False


def _token_char(c: str) -> bool:
    return c.isalnum() or c in "_-./:"


def decide(
    findings: list[dict],
    today: dt.date,
    endpoint_count: Callable[[str], int | None],
    tracked: dict[str, str],
) -> list[Decision]:
    decisions = []
    for f in findings:
        if (
            f.get("kind") != "deprecated"
            or f.get("config_file") != Path(CONFIG).name
            or f.get("confidence") != "confirmed"
        ):
            continue
        model = f["model_name"]
        evidence = withdrawal_evidence(f, today, endpoint_count)
        if evidence is None:
            decisions.append(Decision(model, False, f"kept: withdrawal not yet proven ({f.get('detail', '')})"))
            continue
        hits = references([model, *f.get("aliases", [])], tracked)
        if hits:
            where = "; ".join(f"{n} in {', '.join(p)}" for n, p in hits.items())
            decisions.append(Decision(model, False, f"kept for a human: {evidence}, but referenced ({where})"))
            continue
        decisions.append(Decision(model, True, evidence))
    return decisions


def prune(config: dict, remove: set[str]) -> dict:
    out = dict(config)
    out["models"] = [m for m in config["models"] if m.get("model_name") not in remove]
    return out


def render_report(decisions: list[Decision]) -> str:
    removed = [d for d in decisions if d.remove]
    kept = [d for d in decisions if not d.remove]
    lines = [f"Removed {len(removed)} withdrawn OpenRouter model(s) from `{CONFIG}`.", ""]
    lines += [f"- `{d.model}`: {d.reason}" for d in removed]
    if kept:
        lines += ["", "Confirmed-deprecated but left in place:", ""]
        lines += [f"- `{d.model}`: {d.reason}" for d in kept]
    return "\n".join(lines) + "\n"


def openrouter_endpoint_count(model: str) -> int | None:
    """Endpoints serving `model`; 0 when OpenRouter answers 404; None when unknown."""
    url = ENDPOINTS_URL.format(model=urllib.parse.quote(model, safe="/:"))
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.load(resp)
    except urllib.error.HTTPError as e:
        return 0 if e.code == 404 else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None
    endpoints = (body.get("data") or {}).get("endpoints")
    return len(endpoints) if isinstance(endpoints, list) else None


def tracked_texts(root: Path) -> dict[str, str]:
    paths = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.split("\0")
    texts = {}
    for p in filter(None, paths):
        try:
            texts[p] = (root / p).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
    return texts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", type=Path, required=True, help="audit_model_registry.py --json output")
    ap.add_argument("--today", type=dt.date.fromisoformat, default=dt.datetime.now(dt.timezone.utc).date())
    ap.add_argument("--report", type=Path, help="write the markdown summary here")
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)

    try:
        findings = json.loads(args.audit.read_text())["findings"]
        config_path = args.root / CONFIG
        config = json.loads(config_path.read_text())
        tracked = tracked_texts(args.root)
    except (OSError, KeyError, json.JSONDecodeError, subprocess.CalledProcessError) as e:
        print(f"prune: cannot run: {e}", file=sys.stderr)
        return EXIT_ERROR

    decisions = decide(findings, args.today, openrouter_endpoint_count, tracked)
    remove = {d.model for d in decisions if d.remove}
    report = render_report(decisions)
    print(report, end="")
    print(f"REMOVED={len(remove)}")
    if args.report:
        args.report.write_text(report)
    if not remove:
        return EXIT_NOTHING
    config_path.write_text(json.dumps(prune(config, remove), indent=2, ensure_ascii=False) + "\n")
    return EXIT_REMOVED


if __name__ == "__main__":
    sys.exit(main())
