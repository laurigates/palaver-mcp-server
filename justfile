# PAL MCP Server task runner.
#
# The quality gate itself lives in code_quality_checks.sh (also called by CI);
# these recipes wrap it rather than re-implementing the steps, so local and CI
# run the same commands.

# List recipes
default:
    @just --list

# Full quality gate: lockfile check, sync, lint, format, type check, unit tests
[group: "dev"]
check:
    ./code_quality_checks.sh

# Check lint and formatting; changes nothing
[group: "dev"]
lint:
    uv run ruff check .
    uv run ruff format --check .

# Fix lint findings and format
[group: "dev"]
format:
    uv run ruff check --fix .
    uv run ruff format .

# Audit uv.lock for known vulnerabilities (same command as test.yml's lint job)
[group: "dev"]
audit:
    uv export --frozen --no-dev --no-hashes --no-emit-project -o "${TMPDIR:-/tmp}/pal-requirements-audit.txt"
    uvx pip-audit==2.10.1 -r "${TMPDIR:-/tmp}/pal-requirements-audit.txt" --no-deps --disable-pip

# Type check (ty is pre-1.0; advisory)
[group: "dev"]
typecheck:
    uv run ty check .

# Unit tests (no API keys needed)
[group: "dev"]
test:
    uv run pytest tests/ -m "not integration"

# Unit tests with a coverage report; fails below the threshold in pyproject.toml
[group: "dev"]
coverage:
    uv run pytest tests/ -m "not integration" --cov --cov-report=term-missing

# Integration tests (needs Ollama + CUSTOM_API_URL)
[group: "dev"]
test-integration:
    ./run_integration_tests.sh

# Remove caches and build output
[group: "dev"]
clean:
    rm -rf dist build .pytest_cache .ruff_cache .coverage htmlcov
    find . -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +

# --- model registry upkeep -------------------------------------------------
#
# Mechanical drift detection against two public, keyless catalogs:
# OpenRouter /api/v1/models (authoritative, carries expiration_date) and
# models.dev/api.json (community-maintained, covers google/openai/opencode).
#
# The audit reports; it never edits conf/*.json. models-generate writes the
# catalog-derived fields of each candidate as a disabled entry; enabling one,
# with its intelligence_score and aliases, is judgment — see
# .claude/skills/model-registry-audit/SKILL.md.

# Audit conf/*_models.json for deprecated, stale, and missing models
[group: "models"]
models-audit *ARGS:
    uv run python scripts/audit_model_registry.py --cache-dir .cache/model-catalogs {{ARGS}}

# Audit one provider, e.g. `just models-audit-one openrouter_models.json`
[group: "models"]
models-audit-one FILE *ARGS:
    uv run python scripts/audit_model_registry.py --cache-dir .cache/model-catalogs --only {{FILE}} {{ARGS}}

# Machine-readable audit (what the scheduled workflow consumes)
[group: "models"]
models-audit-json:
    @uv run python scripts/audit_model_registry.py --cache-dir .cache/model-catalogs --json

# Re-audit from the cached catalogs without hitting the network
[group: "models"]
models-audit-offline *ARGS:
    uv run python scripts/audit_model_registry.py --cache-dir .cache/model-catalogs --offline {{ARGS}}

# Append disabled, catalog-derived entries for every MISSING candidate; review the diff
[group: "models"]
models-generate *ARGS:
    uv run python scripts/generate_model_entries.py --cache-dir .cache/model-catalogs {{ARGS}}

# CI gate: exit 1 when deprecated/stale/collision/schema drift exists
[group: "models"]
models-audit-strict:
    uv run python scripts/audit_model_registry.py --cache-dir .cache/model-catalogs --fail-on-drift

# --- tool surface ------------------------------------------------------------
#
# Character cost of the MCP tool surface per channel: eager (names +
# descriptions, what a deferring client loads at handshake) and full (adds
# every inputSchema). tests/test_tool_surface.py pins the tool-name set and a
# per-tool description cap; `scripts/tool_surface.py check` diffs the
# structural surface (names, params, types, enums, defaults) against a snapshot.

# Measure the tool surface; pass `--json` for machine-readable output
[group: "tool-surface"]
tool-surface *ARGS:
    uv run python scripts/tool_surface.py measure {{ARGS}}

# Measure with the shipped DISABLED_TOOLS default applied
[group: "tool-surface"]
tool-surface-preset:
    uv run python scripts/tool_surface.py measure --preset

# --- Claude Desktop extension (MCPB) -----------------------------------------
#
# manifest.json uses the MCPB `uv` server type: the bundle ships source +
# pyproject.toml + uv.lock and the host installs dependencies with uv, so one
# bundle covers every platform. release-please.yml attaches it to each release.

# Build dist/palaver-mcp-server-<version>.mcpb
[group: "bundle"]
mcpb-build:
    uv run python scripts/build_mcpb.py

# Build the distributable (the Claude Desktop bundle)
[group: "bundle"]
build: mcpb-build

# Launch the built bundle from an empty HOME and require a non-empty tools/list
[group: "bundle"]
mcpb-smoke *ARGS:
    uv run python scripts/smoke_mcpb.py {{ARGS}}

# --- prompt caching (docs/prompt-caching.md) ---------------------------------
#
# Stage 0 measurement (issue #193). cache-report reads the transcripts under
# <state dir>/threads and reports, per provider and model, how much input the
# provider served from its prompt cache.

# Summarise prompt-cache hits per provider and model; pass `--json` for machine-readable output
[group: "cache"]
cache-report *ARGS:
    uv run python scripts/cache_report.py {{ARGS}}

# M3 live experiment (needs provider keys): --arm label=path per arm, --models, --runs; --report FILE re-summarises
[group: "cache"]
cache-experiment *ARGS:
    uv run python scripts/cache_experiment.py {{ARGS}}

# Offline prompt-prefix harness: scenarios S1-S7 against the in-process stub and gates G0-G7; pass `--json` for machine-readable output
[group: "cache"]
cache-prefix *ARGS:
    uv run python scripts/cache_prefix.py {{ARGS}}
