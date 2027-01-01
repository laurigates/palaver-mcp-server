#!/usr/bin/env python3
"""Audit conf/*_models.json against live provider catalogs.

Mechanical drift detection only. Every finding is derived from a catalog the
script fetched itself; nothing here guesses at a model identifier. Judgment
calls -- whether a new model is worth exposing, what intelligence_score it
deserves, which alias it should inherit -- are left to the caller (see
.claude/skills/model-registry-audit/SKILL.md).

Two public, keyless catalogs back the audit:

  openrouter  https://openrouter.ai/api/v1/models  -- authoritative for the
              OpenRouter config, and the only source carrying an explicit
              ``expiration_date`` deprecation signal.
  models.dev  https://models.dev/api.json          -- community-maintained
              cross-provider catalog covering google, openai and the
              opencode zen gateway.

Because models.dev is community-maintained, absence from it is reported as
``review`` rather than ``confirmed``: it omits live models often enough that
treating a miss as proof of removal would delete working entries.

A gateway with its own model list replaces models.dev for its config when its
key is set (``GATEWAYS``). OpenCode Go's ``/v1/models`` is the authority for
opencode_go_models.json: on 2026-11-16 models.dev listed ``mimo-v2.5`` and
``mimo-v2.5-pro`` as live while the gateway answered 410 for both (#235).
Without the key -- the scheduled CI run -- the audit falls back to models.dev.

The configs are only half of what users run: the server lays the provider's own
catalog over them at startup (ADR-0001). A finding that this already corrects,
or that touches an entry nothing routes to, carries ``handled`` with the reason
and does not count as actionable. The report lists it separately.

Exit codes: 0 no drift, 1 drift found (with --fail-on-drift), 2 audit could not run.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CONF_DIR = REPO_ROOT / "conf"

OPENROUTER_URL = "https://openrouter.ai/api/v1/models"
MODELSDEV_URL = "https://models.dev/api.json"

# Keyed gateway catalogs: catalog name -> (models URL, API key env var). Fetched
# only when the key is set; the key goes in the request, never in the cache.
GATEWAYS: dict[str, tuple[str, str]] = {
    "opencode_go": ("https://opencode.ai/zen/go/v1/models", "OPENCODE_API_KEY"),
}

USER_AGENT = "palaver-mcp-server-model-audit/1 (+https://github.com/laurigates/palaver-mcp-server)"

# Mirrors providers/shared/model_capabilities.py :: ModelCapabilities. Fields
# outside this set are dropped by providers/registries/base.py's
# CAPABILITY_FIELD_NAMES filter, so a typo there is silent at runtime -- which is
# exactly why the audit checks for it.
CAPABILITY_FIELDS = {
    "provider",
    "model_name",
    "friendly_name",
    "intelligence_score",
    "description",
    "aliases",
    "context_window",
    "max_output_tokens",
    "max_thinking_tokens",
    "supported_thinking_levels",
    "supports_extended_thinking",
    "supports_system_prompts",
    "supports_streaming",
    "supports_function_calling",
    "supports_images",
    "supports_json_mode",
    "supports_temperature",
    "use_openai_response_api",
    "default_reasoning_effort",
    "allow_code_generation",
    "enabled_by_default",
    "max_image_size_mb",
    "temperature_constraint",
}


@dataclass(frozen=True)
class Target:
    """One config file and the catalog slice that can verify it."""

    filename: str
    source: str  # "openrouter" | "modelsdev" | "unverifiable"
    provider_id: str = ""  # models.dev provider key
    label: str = ""
    reason: str = ""  # why unverifiable, when applicable
    module: str = ""  # providers/<module>, checked for stale hardcoded ids
    gateway: str = ""  # GATEWAYS key that supersedes ``source`` when its catalog was fetched


TARGETS: tuple[Target, ...] = (
    Target("openrouter_models.json", "openrouter", label="OpenRouter", module="openrouter.py"),
    Target("gemini_models.json", "modelsdev", "google", "Gemini", module="gemini.py"),
    Target("openai_models.json", "modelsdev", "openai", "OpenAI", module="openai.py"),
    # "opencode-go", not "opencode": models.dev carries both, and they are
    # different gateways. The bare "opencode" slice (93 models) lacks the whole
    # mimo/qwen3.7 family this config serves, so pointing at it reported six
    # live models as withdrawn.
    Target(
        "opencode_go_models.json",
        "modelsdev",
        "opencode-go",
        "OpenCode Zen (go)",
        module="opencode_go.py",
        gateway="opencode_go",
    ),
    Target(
        "custom_models.json",
        "unverifiable",
        label="Custom",
        reason="user-supplied local endpoints (Ollama, vLLM)",
    ),
)

# Non-chat model families PAL never routes to. Matched as substrings against the
# catalog id, and used only to filter *candidate additions* -- never to justify
# removing something already configured. providers/registries/catalog.py keeps
# a copy for the runtime registry; tests/test_registry_catalog.py pins the two.
NON_CHAT_MARKERS = (
    "embedding",
    "embed-",
    "-tts",
    "tts-",
    "whisper",
    "-stt",
    "transcribe",
    "moderation",
    "rerank",
    "-image",
    "image-",
    "imagen",
    "veo-",
    "-video",
    "guard",
    "-live",
    "realtime",
    "computer-use",
    "-search-preview",
)


# A model id as it appears in source: lowercase, at least one separator, and
# (checked separately) at least one digit. Deliberately narrow -- it runs over
# every string literal in a provider module, so a loose pattern would flag URLs
# and header names.
MODEL_ID_SHAPE = re.compile(r"^[a-z][a-z0-9]*(?:[./-][a-z0-9.]+)+$")

# Literals that pass MODEL_ID_SHAPE but are plainly not model ids. Encodings and
# protocol versions are the whole population: "utf-8" is lowercase, separated,
# and carries a digit, so the shape filter alone reports it. Extend this rather
# than loosening the pattern -- a shape wide enough to exclude "utf-8" also
# excludes "gpt-5".
NON_MODEL_LITERALS = frozenset(
    {
        "utf-8",
        "utf-16",
        "utf-32",
        "latin-1",
        "iso-8859-1",
        "sha-1",
        "sha-256",
        "sha-512",
        "http/1.1",
        "http/2",
        "base-64",
    }
)

# Findings that represent something broken now. Candidate additions are excluded
# on purpose: a nonzero MISSING is the normal state of a curated registry, so
# gating CI on it would make the gate meaningless.
ACTIONABLE_KINDS = ("deprecated", "stale", "override", "alias_collision", "orphan_ref", "schema")

# Limits the server takes from the provider's catalog at startup, per config, so
# the configured value is only the offline fallback. Mirrors the ``merge`` of each
# source in providers/registries/. Gemini's output limit stays curated: its list
# understates it. OpenAI and OpenCode Go state no limits at run time.
RUNTIME_LIMITS: dict[str, tuple[str, ...]] = {
    "openrouter_models.json": ("context_window", "max_output_tokens"),
    "gemini_models.json": ("context_window",),
}

UNROUTED = "disabled and without aliases, so nothing routes to it"
RUNTIME = "the server reads this limit from the provider's catalog at startup"

# GitHub refuses an issue body of 65,536 characters or more.
ISSUE_BODY_LIMIT = 60_000


@dataclass
class Finding:
    kind: str  # deprecated | missing | stale | override | alias_collision | schema | orphan_ref
    config_file: str
    model_name: str
    detail: str
    confidence: str = "confirmed"  # confirmed | review
    handled: str = ""  # why nobody has to act on it; empty when someone does
    extra: dict[str, Any] = field(default_factory=dict)


def fetch_json(url: str, headers: dict[str, str] | None = None, timeout: int = 45) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json", **(headers or {})}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https literals
        return json.loads(resp.read().decode("utf-8"))


def load_catalogs(cache_dir: Path | None, offline: bool) -> dict[str, Any]:
    """Return both catalogs, reading from and writing through a cache dir."""
    catalogs: dict[str, Any] = {}
    for name, url in (("openrouter", OPENROUTER_URL), ("modelsdev", MODELSDEV_URL)):
        cached = (cache_dir / f"{name}.json") if cache_dir else None
        if offline:
            if not cached or not cached.exists():
                raise SystemExit(f"--offline needs a cached catalog at {cached}")
            catalogs[name] = json.loads(cached.read_text())
            continue
        try:
            catalogs[name] = fetch_json(url)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if cached and cached.exists():
                print(f"WARN fetch failed for {name} ({exc}); falling back to cache", file=sys.stderr)
                catalogs[name] = json.loads(cached.read_text())
                continue
            raise SystemExit(f"could not fetch {name} catalog and no cache available: {exc}") from exc
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(catalogs[name]))
    catalogs.update(load_gateway_catalogs(cache_dir, offline))
    return catalogs


def load_gateway_catalogs(cache_dir: Path | None, offline: bool) -> dict[str, Any]:
    """Fetch each keyed gateway catalog whose key is set; skip the rest.

    A gateway that cannot be reached is a warning, not an error: its config is
    then audited against models.dev, as in the keyless run. ``--offline`` reads
    a cached list when one exists.
    """
    out: dict[str, Any] = {}
    for name, (url, key_env) in GATEWAYS.items():
        cached = (cache_dir / f"{name}.json") if cache_dir else None
        if offline:
            if cached and cached.exists():
                out[name] = json.loads(cached.read_text())
            continue
        key = os.environ.get(key_env)
        if not key:
            continue
        try:
            out[name] = fetch_json(url, headers={"Authorization": f"Bearer {key}"})
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"WARN fetch failed for {name} ({exc}); auditing against models.dev instead", file=sys.stderr)
            continue
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(out[name]))
    return out


def openrouter_index(catalog: Any) -> dict[str, dict[str, Any]]:
    """Normalise the OpenRouter payload into id -> facts.

    Both ``id`` and ``canonical_slug`` are indexed, and ``:batch`` / ``:free``
    variants are folded onto their base id: a re-slugged model is a rename, not
    a removal, and keying on ``id`` alone would report it as gone.

    The runtime registry has a copy (providers/registries/catalog.py), pinned to
    this one by tests/test_registry_catalog.py.
    """
    out: dict[str, dict[str, Any]] = {}
    for m in catalog.get("data", []):
        top = m.get("top_provider") or {}
        arch = m.get("architecture") or {}
        facts = {
            "id": m.get("id"),
            "name": m.get("name"),
            "context_window": m.get("context_length") or top.get("context_length"),
            "max_output_tokens": top.get("max_completion_tokens"),
            "expiration_date": m.get("expiration_date"),
            "created": m.get("created"),
            "input_modalities": arch.get("input_modalities") or [],
            "output_modalities": arch.get("output_modalities") or [],
            "supported_parameters": m.get("supported_parameters") or [],
            "description": m.get("description") or "",
        }
        for key in filter(None, {m.get("id"), m.get("canonical_slug")}):
            out.setdefault(key, facts)
            out.setdefault(key.split(":", 1)[0], facts)
    return out


def modelsdev_index(catalog: Any, provider_id: str) -> dict[str, dict[str, Any]]:
    provider = catalog.get(provider_id) or {}
    out: dict[str, dict[str, Any]] = {}
    for mid, m in (provider.get("models") or {}).items():
        limit = m.get("limit") or {}
        modalities = m.get("modalities") or {}
        facts = {
            "id": mid,
            "name": m.get("name"),
            "context_window": limit.get("context"),
            "max_output_tokens": limit.get("output"),
            "expiration_date": None,
            # "deprecated" marks a withdrawn model, but the flag can run ahead
            # of the provider, so it is a review signal rather than proof.
            "status": m.get("status"),
            "created": m.get("release_date"),
            "last_updated": m.get("last_updated"),
            "input_modalities": modalities.get("input") or [],
            "output_modalities": modalities.get("output") or [],
            "reasoning": m.get("reasoning"),
            "tool_call": m.get("tool_call"),
            "temperature": m.get("temperature"),
            "attachment": m.get("attachment"),
            "cost": m.get("cost") or {},
            "description": m.get("description") or "",
        }
        out[mid] = facts
        # models.dev normalises dots to dashes in some ids (claude-opus-4-5);
        # index a dotted variant too so an exact-match lookup does not miss.
        out.setdefault(mid.replace("-", "."), facts)
    return out


def gateway_index(catalog: Any) -> dict[str, dict[str, Any]]:
    """Normalise an OpenAI-style ``/v1/models`` list into id -> facts.

    The facts use the models.dev keys, so scripts/generate_model_entries.py maps
    them with its models.dev branch. MIME input types (``image/png``) are folded
    to their major type, which is what that mapping checks for.
    """
    out: dict[str, dict[str, Any]] = {}
    for m in catalog.get("data", []):
        mid = m.get("id")
        if not mid:
            continue
        limit = m.get("limit") or {}
        modalities = m.get("modalities") or {}
        caps = m.get("capabilities") or {}
        inputs: list[str] = []
        for modality in modalities.get("input") or []:
            major = modality.split("/", 1)[0]
            if major not in inputs:
                inputs.append(major)
        temperature = caps.get("temperature")
        out[mid] = {
            "id": mid,
            "name": m.get("name"),
            "context_window": limit.get("context"),
            "max_output_tokens": limit.get("output"),
            "expiration_date": None,
            "status": None,
            "created": m.get("release_date") or m.get("created"),
            "input_modalities": inputs,
            "output_modalities": modalities.get("output") or [],
            "reasoning": (caps.get("reasoning") or {}).get("supported"),
            "tool_call": (caps.get("tools") or {}).get("supported"),
            "temperature": temperature if isinstance(temperature, bool) else None,
            "attachment": None,
            "description": m.get("description") or "",
        }
    return out


def is_chat_model(facts: dict[str, Any]) -> bool:
    mid = (facts.get("id") or "").lower()
    if any(marker in mid for marker in NON_CHAT_MARKERS):
        return False
    outs = [o.lower() for o in facts.get("output_modalities") or []]
    return "text" in outs if outs else True


def is_candidate_id(model_id: str) -> bool:
    """Reject ids that are variants or routing aliases of a real model.

    OpenRouter exposes ``:batch`` / ``:free`` / ``:thinking`` suffixes and
    ``~vendor/x-latest`` wildcard routers alongside the base models. Proposing
    those as additions would bury the genuinely new releases.
    """
    return not model_id.startswith("~") and ":" not in model_id


def is_flagged_deprecated(facts: dict[str, Any]) -> bool:
    """The catalog itself marks the model as on its way out."""
    return bool(facts.get("expiration_date")) or facts.get("status") == "deprecated"


def claimed_names(models: list[dict[str, Any]]) -> set[str]:
    """Lowercased model names and aliases a config already answers to.

    An alias counts: ``gpt-5.6`` as an alias of ``gpt-5.6-sol`` is a decision
    about what that name means, and an entry named ``gpt-5.6`` would override
    it, because resolvers try exact names before aliases.
    """
    names = {m["model_name"].lower() for m in models if m.get("model_name")}
    names |= {a.lower() for m in models for a in (m.get("aliases") or [])}
    return names


def candidate_facts(live: dict[str, dict[str, Any]], claimed: set[str]) -> list[dict[str, Any]]:
    """Live chat models a config does not answer to yet, newest first.

    ``claimed`` comes from ``claimed_names``. A configured entry counts whether
    or not it is ``enabled_by_default``, so a model triaged into the registry
    switched off stops being a candidate. Models already carrying an
    ``expiration_date`` or models.dev ``status: deprecated`` are skipped:
    adding one would only trade a MISSING finding for a DEPRECATED one.
    """
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []
    for facts in live.values():
        mid = facts.get("id")
        if not mid or mid in seen or mid.lower() in claimed:
            continue
        seen.add(mid)
        if is_chat_model(facts) and is_candidate_id(mid) and not is_flagged_deprecated(facts):
            candidates.append(facts)
    candidates.sort(key=lambda f: str(f.get("created") or ""), reverse=True)
    return candidates


def live_index(target: Target, catalogs: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    """The catalog slice that verifies ``target``, and how far to trust an absence from it."""
    if target.gateway and target.gateway in catalogs:
        return gateway_index(catalogs[target.gateway]), "confirmed"  # the gateway's own live list
    if target.source == "openrouter":
        return openrouter_index(catalogs["openrouter"]), "confirmed"  # the provider's own live endpoint
    return modelsdev_index(catalogs["modelsdev"], target.provider_id), "review"  # community-maintained


def read_config(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return [], f"missing config file {path.name}"
    except json.JSONDecodeError as exc:
        return [], f"{path.name} is not valid JSON: {exc}"
    models = data.get("models")
    if not isinstance(models, list):
        return [], f"{path.name} has no 'models' array"
    return models, None


def check_aliases(filename: str, models: list[dict[str, Any]]) -> list[Finding]:
    """An alias pointing at two models in one file resolves unpredictably."""
    owner: dict[str, str] = {}
    out: list[Finding] = []
    for m in models:
        name = m.get("model_name", "?")
        for alias in m.get("aliases", []) or []:
            key = alias.lower()
            if key in owner and owner[key] != name:
                out.append(
                    Finding(
                        "alias_collision",
                        filename,
                        name,
                        f"alias '{alias}' already maps to {owner[key]} in this file",
                    )
                )
            else:
                owner[key] = name
    return out


def check_schema(filename: str, models: list[dict[str, Any]]) -> list[Finding]:
    """Unknown keys are dropped silently by the registry -- surface them."""
    out: list[Finding] = []
    for m in models:
        name = m.get("model_name", "?")
        if not m.get("model_name"):
            out.append(Finding("schema", filename, "?", "entry has no model_name"))
        unknown = sorted(set(m) - CAPABILITY_FIELDS)
        if unknown:
            out.append(
                Finding(
                    "schema",
                    filename,
                    name,
                    f"unknown field(s) {', '.join(unknown)} -- dropped by CAPABILITY_FIELD_NAMES",
                )
            )
    return out


def check_provider_references(filename: str, module: str, models: list[dict[str, Any]]) -> list[Finding]:
    """Flag model ids hardcoded in a provider module that the config no longer has.

    Providers pin canonical ids outside the registry -- ``PRIMARY_MODEL`` /
    ``FALLBACK_MODEL`` and the per-category preference lists. Those are plain
    strings, so when a model leaves the config they keep pointing at it and
    category routing silently resolves to nothing. Nothing else in the suite
    notices: the tests exercise the resolver, not the constants.

    Observed 2026-08-28: ``providers/xai.py`` (since removed) named ``grok-4-1-fast-reasoning``
    and ``grok-4`` as PRIMARY/FALLBACK after xAI retired both, and
    ``providers/openai.py`` listed the shut-down ``gpt-5-codex`` in three
    preference lists.

    String literals are read from the AST and filtered to model-id shape
    (lowercase, a separator, at least one digit), which across all six provider
    modules yields no false positives.
    """
    path = REPO_ROOT / "providers" / module
    try:
        tree = ast.parse(path.read_text())
    except (FileNotFoundError, SyntaxError):
        return []

    known = {m["model_name"] for m in models if m.get("model_name")}
    known |= {a.lower() for m in models for a in (m.get("aliases") or [])}

    literals = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    out: list[Finding] = []
    for literal in sorted(literals):
        if literal in NON_MODEL_LITERALS:
            continue
        if not MODEL_ID_SHAPE.match(literal) or not any(c.isdigit() for c in literal):
            continue
        if literal in known or literal.lower() in known:
            continue
        out.append(
            Finding(
                "orphan_ref",
                filename,
                literal,
                f"providers/{module} hardcodes it, but it is not in this config",
            )
        )
    return out


def release_day(created: Any) -> str:
    """A catalog's release stamp as a date; OpenRouter gives epoch seconds, models.dev a date."""
    if isinstance(created, int) and created > 0:
        return datetime.fromtimestamp(created, tz=timezone.utc).date().isoformat()
    return str(created or "unknown")


def is_unrouted(model: dict[str, Any]) -> bool:
    """A configured entry auto mode skips and no alias reaches."""
    return model.get("enabled_by_default") is False and not model.get("aliases")


def check_temperature(filename: str, model: dict[str, Any], facts: dict[str, Any]) -> Finding | None:
    """A hand-written temperature setting that contradicts the provider's parameter list.

    The hand-written value wins at run time, so nothing else corrects it.
    """
    params = facts.get("supported_parameters") or []
    stated = model.get("supports_temperature")
    if not params or not isinstance(stated, bool) or stated == ("temperature" in params):
        return None
    return Finding(
        "override",
        filename,
        model["model_name"],
        f"supports_temperature: configured {str(stated).lower()}, and it wins over the catalog's {str(not stated).lower()}",
        "confirmed",
        UNROUTED if is_unrouted(model) else "",
        {"field": "supports_temperature", "configured": stated, "catalog": not stated},
    )


def audit_target(target: Target, catalogs: dict[str, Any], top_n: int) -> tuple[list[Finding], dict[str, Any]]:
    path = CONF_DIR / target.filename
    models, err = read_config(path)
    meta: dict[str, Any] = {
        "config_file": target.filename,
        "label": target.label,
        "source": target.source,
        "configured": len(models),
        "error": err,
        "reason": target.reason,
    }
    findings: list[Finding] = []
    if err:
        return findings, meta

    findings.extend(check_aliases(target.filename, models))
    findings.extend(check_schema(target.filename, models))
    if target.module:
        findings.extend(check_provider_references(target.filename, target.module, models))

    if target.source == "unverifiable":
        meta["catalog"] = 0
        return findings, meta

    live, confidence = live_index(target, catalogs)
    source = target.gateway if target.gateway in catalogs else target.source
    meta["source"] = source

    meta["catalog"] = len({f["id"] for f in live.values() if f.get("id")})
    if not live:
        meta["error"] = f"catalog slice for {target.provider_id or target.source} came back empty"
        return findings, meta

    for m in models:
        name = m.get("model_name")
        if not name:
            continue
        facts = live.get(name) or live.get(name.split(":", 1)[0])
        unrouted = UNROUTED if is_unrouted(m) else ""
        if facts is None:
            findings.append(
                Finding(
                    "deprecated",
                    target.filename,
                    name,
                    f"absent from the {source} catalog",
                    confidence,
                    unrouted,
                    {"aliases": m.get("aliases", [])},
                )
            )
            continue
        if facts.get("expiration_date"):
            findings.append(
                Finding(
                    "deprecated",
                    target.filename,
                    name,
                    f"catalog sets expiration_date={facts['expiration_date']}",
                    "confirmed",
                    unrouted,
                    {"aliases": m.get("aliases", []), "expires": facts["expiration_date"]},
                )
            )
        elif facts.get("status") == "deprecated":
            findings.append(
                Finding(
                    "deprecated",
                    target.filename,
                    name,
                    "catalog sets status=deprecated",
                    "review",
                    unrouted,
                    {"aliases": m.get("aliases", [])},
                )
            )
        if target.source == "openrouter" and (override := check_temperature(target.filename, m, facts)):
            findings.append(override)
        for cfg_field in ("context_window", "max_output_tokens"):
            have, want = m.get(cfg_field), facts.get(cfg_field)
            if not (isinstance(want, int) and isinstance(have, int) and want > 0 and have != want):
                continue
            # OpenRouter's max_completion_tokens describes whichever upstream
            # provider ranks first this week, so it moves in both directions
            # (#234). Only a configured value above it can fail a request.
            if cfg_field == "max_output_tokens" and target.source == "openrouter" and have < want:
                continue
            findings.append(
                Finding(
                    "stale",
                    target.filename,
                    name,
                    f"{cfg_field}: configured {have:,} vs catalog {want:,}",
                    confidence,
                    RUNTIME if cfg_field in RUNTIME_LIMITS.get(target.filename, ()) else unrouted,
                    {"field": cfg_field, "configured": have, "catalog": want},
                )
            )

    # Candidate additions: live chat models this config does not have at all.
    # scripts/generate_model_entries.py turns them into disabled entries.
    candidates = candidate_facts(live, claimed_names(models))
    for facts in candidates[:top_n]:
        findings.append(
            Finding(
                "missing",
                target.filename,
                facts["id"],
                f"live in catalog since {release_day(facts.get('created'))}, not configured",
                "review",
                extra={
                    "context_window": facts.get("context_window"),
                    "max_output_tokens": facts.get("max_output_tokens"),
                    "released": facts.get("created"),
                },
            )
        )
    meta["candidates_total"] = len(candidates)
    meta["candidates_shown"] = min(top_n, len(candidates))
    return findings, meta


Results = list[tuple[Target, list[Finding], dict[str, Any]]]

HEADINGS = (
    ("deprecated", "DEPRECATED"),
    ("stale", "STALE METADATA"),
    ("override", "OVERRIDES THAT DISAGREE WITH THE CATALOG"),
    ("alias_collision", "ALIAS COLLISIONS"),
    ("orphan_ref", "STALE PROVIDER REFERENCES"),
    ("schema", "SCHEMA"),
    ("missing", "CANDIDATE ADDITIONS"),
)


def open_findings(results: Results, kind: str) -> list[Finding]:
    return [f for _, fs, _ in results for f in fs if f.kind == kind and not f.handled]


def handled_findings(results: Results) -> list[Finding]:
    return [f for _, fs, _ in results for f in fs if f.handled]


def actionable_count(results: Results) -> int:
    return sum(len(open_findings(results, kind)) for kind in ACTIONABLE_KINDS)


def emit_text(results: Results) -> None:
    print("=== COVERAGE ===")
    for target, _, meta in results:
        note = f" ({meta['reason']})" if meta.get("reason") else ""
        err = f" ERROR={meta['error']}" if meta.get("error") else ""
        print(
            f"{meta['label'] or target.filename}: configured={meta['configured']} "
            f"catalog={meta.get('catalog', 'n/a')} source={meta['source']}{note}{err}"
        )

    for kind, heading in HEADINGS:
        rows = open_findings(results, kind)
        print(f"\n=== {heading} ({len(rows)}) ===")
        for f in rows:
            mark = "" if f.confidence == "confirmed" else " [review]"
            print(f"{f.config_file}: {f.model_name} -- {f.detail}{mark}")

    handled = handled_findings(results)
    print(f"\n=== NO ACTION NEEDED ({len(handled)}) ===")
    for f in handled:
        print(f"{f.config_file}: {f.model_name} -- {f.detail} ({f.handled})")

    print("\n=== SUMMARY ===")
    for kind, _ in HEADINGS:
        print(f"{kind.upper()}={len(open_findings(results, kind))}")
    print(f"HANDLED={len(handled)}")
    actionable = actionable_count(results)
    print(f"ACTIONABLE={actionable}")
    print(f"STATUS={'DRIFT' if actionable else 'CLEAN'}")


def issue_body(results: Results, limit: int = ISSUE_BODY_LIMIT) -> str:
    """The findings as Markdown for the standing issue, cut to fit ``limit``."""
    lines = [
        "Weekly audit of `conf/*_models.json` against the provider catalogs. The workflow rewrites this "
        "text on every run and closes the issue when nothing is left to decide.",
        "",
        "To act on it, run the `model-registry-audit` skill, or `just models-audit` for the full report. "
        "A **review** mark means the finding rests on models.dev, which is community-maintained: check "
        "the provider's own documentation before removing anything.",
    ]
    for kind, heading in HEADINGS:
        rows = open_findings(results, kind)
        if not rows:
            continue
        lines += ["", f"## {heading.capitalize()} ({len(rows)})", ""]
        for f in rows:
            mark = "" if f.confidence == "confirmed" or kind == "missing" else " (**review**)"
            lines.append(f"- `{f.model_name}` in `{f.config_file}`: {f.detail}{mark}")
    handled = len(handled_findings(results))
    footer = ["", f"{handled} more finding(s) need no action; the workflow run's summary lists them."]

    note = "- and more; the workflow run's summary has the full list."
    room = limit - len("\n".join([note, *footer])) - 1
    kept: list[str] = []
    for line in lines:
        room -= len(line) + 1
        if room < 0:
            kept.append(note)
            break
        kept.append(line)
    return "\n".join([*kept, *footer]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of the text report")
    ap.add_argument("--cache-dir", type=Path, help="read/write fetched catalogs here")
    ap.add_argument("--offline", action="store_true", help="use only cached catalogs (requires --cache-dir)")
    ap.add_argument("--top-n", type=int, default=10, help="candidate additions to list per provider (default 10)")
    ap.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="exit 1 when deprecated/stale/collision/schema findings exist (candidates alone never fail)",
    )
    ap.add_argument("--issue-body", type=Path, help="also write the findings as Markdown for the standing issue here")
    ap.add_argument("--only", help="audit a single config file, e.g. openrouter_models.json")
    args = ap.parse_args()

    if args.offline and not args.cache_dir:
        print("--offline requires --cache-dir", file=sys.stderr)
        return 2

    targets = [t for t in TARGETS if not args.only or t.filename == args.only]
    if not targets:
        print(f"no such config: {args.only}", file=sys.stderr)
        return 2

    needs_network = any(t.source != "unverifiable" for t in targets)
    catalogs = load_catalogs(args.cache_dir, args.offline) if needs_network else {}

    results = [(t, *audit_target(t, catalogs, args.top_n)) for t in targets]

    if args.issue_body:
        args.issue_body.write_text(issue_body(results))
    if args.json:
        print(
            json.dumps(
                {
                    "coverage": [meta for _, _, meta in results],
                    "findings": [
                        {
                            "kind": f.kind,
                            "config_file": f.config_file,
                            "model_name": f.model_name,
                            "detail": f.detail,
                            "confidence": f.confidence,
                            "handled": f.handled,
                            **f.extra,
                        }
                        for _, fs, _ in results
                        for f in fs
                    ],
                },
                indent=2,
            )
        )
    else:
        emit_text(results)

    if any(meta.get("error") for _, _, meta in results):
        return 2
    return 1 if (args.fail_on_drift and actionable_count(results)) else 0


if __name__ == "__main__":
    sys.exit(main())
