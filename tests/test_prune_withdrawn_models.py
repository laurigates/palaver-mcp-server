"""Tests for scripts/prune_withdrawn_models.py.

The script's output is merged without a human when CI passes, so what it may
remove is the contract pinned here: only confirmed OpenRouter withdrawals with
proof (endpoints gone, or an expiration date that has passed), and never a
model that another tracked file still names.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "prune_withdrawn_models.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("prune_withdrawn_models", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["prune_withdrawn_models"] = module
    spec.loader.exec_module(module)
    return module


prune = _load_module()
TODAY = dt.date(2026, 12, 19)


def finding(model, detail="absent from the openrouter catalog", confidence="confirmed", **extra):
    return {
        "kind": "deprecated",
        "config_file": "openrouter_models.json",
        "model_name": model,
        "detail": detail,
        "confidence": confidence,
        "aliases": extra.pop("aliases", []),
        **extra,
    }


def endpoints(counts):
    return lambda model: counts.get(model)


def decided(decisions):
    return {d.model: d.remove for d in decisions}


class TestWithdrawalEvidence:
    def test_absent_with_zero_endpoints_is_removed(self):
        ds = prune.decide([finding("v/gone")], TODAY, endpoints({"v/gone": 0}), {})
        assert decided(ds) == {"v/gone": True}

    @pytest.mark.parametrize("count", [None, 1, 3])
    def test_absent_but_endpoints_unknown_or_live_is_kept(self, count):
        ds = prune.decide([finding("v/m")], TODAY, endpoints({"v/m": count}), {})
        assert decided(ds) == {"v/m": False}

    def test_expiration_today_or_past_is_removed(self):
        fs = [
            finding("v/past", "catalog sets expiration_date=2026-12-18", expires="2026-12-18"),
            finding("v/today", "catalog sets expiration_date=2026-12-19", expires="2026-12-19"),
        ]
        assert decided(prune.decide(fs, TODAY, endpoints({}), {})) == {"v/past": True, "v/today": True}

    def test_future_expiration_is_kept(self):
        f = finding("v/later", "catalog sets expiration_date=2027-01-08", expires="2027-01-08")
        assert decided(prune.decide([f], TODAY, endpoints({}), {})) == {"v/later": False}

    def test_malformed_expiration_is_kept(self):
        f = finding("v/odd", "catalog sets expiration_date=soon", expires="soon")
        assert decided(prune.decide([f], TODAY, endpoints({}), {})) == {"v/odd": False}

    def test_expiration_does_not_consult_endpoints(self):
        calls = []
        f = finding("v/past", "catalog sets expiration_date=2026-12-01", expires="2026-12-01")
        prune.decide([f], TODAY, lambda m: calls.append(m) or 5, {})
        assert calls == []


class TestScope:
    def test_review_confidence_is_never_considered(self):
        f = finding("gpt-5", "absent from the modelsdev catalog", confidence="review")
        f["config_file"] = "openai_models.json"
        assert prune.decide([f], TODAY, endpoints({"gpt-5": 0}), {}) == []

    def test_other_config_files_are_ignored(self):
        f = finding("gemini-x")
        f["config_file"] = "gemini_models.json"
        assert prune.decide([f], TODAY, endpoints({"gemini-x": 0}), {}) == []

    @pytest.mark.parametrize("kind", ["stale", "missing", "alias_collision", "schema", "orphan_ref"])
    def test_non_deprecated_kinds_are_ignored(self, kind):
        f = finding("v/gone")
        f["kind"] = kind
        assert prune.decide([f], TODAY, endpoints({"v/gone": 0}), {}) == []


class TestReferences:
    def test_model_named_in_a_test_is_kept(self):
        tracked = {"tests/test_x.py": 'MODEL = "v/gone"\n'}
        ds = prune.decide([finding("v/gone")], TODAY, endpoints({"v/gone": 0}), tracked)
        assert decided(ds) == {"v/gone": False}
        assert "tests/test_x.py" in ds[0].reason

    def test_alias_named_in_provider_code_is_kept(self):
        tracked = {"providers/x.py": "DEFAULT = 'gonealias'\n"}
        f = finding("v/gone", aliases=["gonealias"])
        assert decided(prune.decide([f], TODAY, endpoints({"v/gone": 0}), tracked)) == {"v/gone": False}

    def test_excluded_files_do_not_count(self):
        tracked = {
            "conf/openrouter_models.json": '"v/gone"',
            "docs/model-audit/latest-audit.txt": "v/gone",
            "CHANGELOG.md": "removed v/gone",
        }
        assert decided(prune.decide([finding("v/gone")], TODAY, endpoints({"v/gone": 0}), tracked)) == {"v/gone": True}

    @pytest.mark.parametrize(
        ("text", "name", "hit"),
        [
            ('"fakemdl9"', "fakemdl9", True),
            ('"fakemdl9nano"', "fakemdl9", False),
            ('"fakemdl9-nano"', "fakemdl9", False),
            ("vendorq/fake-9-nano", "vendorq/fake-9", False),
            ("use vendorq/fake-9 here", "vendorq/fake-9", True),
            ("VENDORQ/FAKE-9", "vendorq/fake-9", True),
            ("vendorq/fake-4.5v", "vendorq/fake-4.5", False),
        ],
    )
    def test_whole_token_matching(self, text, name, hit):
        assert prune._mentions(text, name) is hit


class TestPruneAndReport:
    def test_prune_keeps_readme_and_other_models(self):
        config = {"_README": {"a": 1}, "models": [{"model_name": "v/gone"}, {"model_name": "v/live"}]}
        out = prune.prune(config, {"v/gone"})
        assert out == {"_README": {"a": 1}, "models": [{"model_name": "v/live"}]}
        assert config["models"][0]["model_name"] == "v/gone"  # input untouched

    def test_report_lists_removed_and_kept(self):
        ds = [prune.Decision("v/gone", True, "proof"), prune.Decision("v/kept", False, "kept: why")]
        report = prune.render_report(ds)
        assert "Removed 1 withdrawn" in report
        assert "- `v/gone`: proof" in report
        assert "- `v/kept`: kept: why" in report


def test_main_end_to_end(tmp_path, monkeypatch):
    """Run against a scratch git repo: removes the proven model, rewrites the
    config in the repo's own format, keeps the referenced and future ones."""
    root = tmp_path
    (root / "conf").mkdir()
    config = {
        "_README": {"description": "x"},
        "models": [
            {"model_name": "v/gone", "aliases": []},
            {"model_name": "v/used", "aliases": ["usedalias"]},
            {"model_name": "v/later", "aliases": []},
        ],
    }
    (root / "conf" / "openrouter_models.json").write_text(json.dumps(config, indent=2) + "\n")
    (root / "tests").mkdir()
    (root / "tests" / "test_a.py").write_text("ALIAS = 'usedalias'\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    audit = {
        "findings": [
            finding("v/gone"),
            finding("v/used", aliases=["usedalias"]),
            finding("v/later", "catalog sets expiration_date=2027-02-01", expires="2027-02-01"),
        ]
    }
    (tmp_path / "audit.json").write_text(json.dumps(audit))
    monkeypatch.setattr(prune, "openrouter_endpoint_count", endpoints({"v/gone": 0, "v/used": 0}))

    rc = prune.main(
        [
            "--audit",
            str(tmp_path / "audit.json"),
            "--today",
            "2026-12-19",
            "--root",
            str(root),
            "--report",
            str(tmp_path / "r.md"),
        ]
    )

    assert rc == prune.EXIT_REMOVED
    text = (root / "conf" / "openrouter_models.json").read_text()
    assert [m["model_name"] for m in json.loads(text)["models"]] == ["v/used", "v/later"]
    assert text.endswith("}\n") and text.startswith('{\n  "_README"')
    assert "v/gone" in (tmp_path / "r.md").read_text()


def test_main_nothing_to_remove(tmp_path):
    (tmp_path / "audit.json").write_text(json.dumps({"findings": []}))
    assert prune.main(["--audit", str(tmp_path / "audit.json")]) == prune.EXIT_NOTHING


def test_repo_config_round_trips_in_the_format_prune_writes():
    """prune rewrites the whole file with json.dumps(indent=2); if the repo's
    formatting ever differs, every prune PR would carry a reformat."""
    text = (REPO_ROOT / "conf" / "openrouter_models.json").read_text()
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text


def test_the_cache_price_table_does_not_block_a_prune():
    """It names most models; counting it as a reference would end auto-pruning (#249)."""
    tracked = {"scripts/cache_multipliers.json": '"v/gone"', "docs/a.md": "nothing"}
    assert prune.references(["v/gone"], tracked) == {}
    assert (REPO_ROOT / "scripts" / "cache_multipliers.json").is_file()


def test_this_file_names_no_configured_model():
    """The reference scan reads every tracked file, this one included, so a
    real model id or alias used as a fixture here would stop that model from
    ever being pruned. Fixtures use invented ids (`v/...`, `vendorq/...`)."""
    own = Path(__file__).read_text()
    config = json.loads((REPO_ROOT / "conf" / "openrouter_models.json").read_text())
    names = [n for m in config["models"] for n in (m["model_name"], *m.get("aliases", []))]
    assert [n for n in names if prune._mentions(own, n)] == []
