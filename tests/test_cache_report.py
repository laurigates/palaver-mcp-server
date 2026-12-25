"""Tests for scripts/cache_report.py (`just cache-report`, issue #193).

The report reads transcripts as utils/transcripts.py writes them, so the
fixture threads below are built from the same turn shapes: simple tools store
``model_metadata.usage``, workflow expert calls and consensus consults store
``model_metadata.call_usage``. One end-to-end test writes a real transcript
through ``record_turn`` so a change to the stored shape breaks here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from providers.shared import ProviderType

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "cache_report.py"


def _load_module():
    """Import the script by path -- scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("cache_report", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["cache_report"] = module
    spec.loader.exec_module(module)
    return module


cache_report = _load_module()


def _simple(model: str, usage: dict, tool: str = "chat", provider: str = "google") -> list[dict]:
    """A user turn plus a simple-tool assistant turn."""
    return [
        {"type": "turn", "role": "user", "content": "q", "tool_name": tool},
        {
            "type": "turn",
            "role": "assistant",
            "content": "a",
            "tool_name": tool,
            "model_name": model,
            "model_provider": provider,
            "model_metadata": {"usage": usage, "metadata": {}},
        },
    ]


def _row(report: dict, model: str) -> dict:
    (row,) = [r for r in report["models"] if r["model"] == model]
    return row


def test_steady_calls_start_at_call_three_with_the_same_tool_and_model():
    turns = (
        _simple("flash", {"input_tokens": 1000, "cached_input_tokens": 0})
        + _simple("flash", {"input_tokens": 1000, "cached_input_tokens": 0})
        + _simple("flash", {"input_tokens": 2000, "cached_input_tokens": 1500})
        + _simple("flash", {"input_tokens": 2000, "cached_input_tokens": 1700})
    )

    calls = cache_report.thread_calls("t1", turns)

    assert [c.bucket for c in calls] == ["early", "early", "steady", "steady"]
    row = _row(cache_report.build_report({"t1": turns}), "flash")
    assert row["steady_calls"] == 2
    assert row["hit_ratio"] == pytest.approx(3200 / 4000)


def test_model_switch_and_cross_tool_calls_get_their_own_bucket():
    turns = (
        _simple("flash", {"input_tokens": 100})
        + _simple("flash", {"input_tokens": 100})
        + _simple("o3", {"input_tokens": 100, "cached_input_tokens": 50}, provider="openai")
        + _simple("o3", {"input_tokens": 100}, tool="debug", provider="openai")
        + _simple("o3", {"input_tokens": 100}, tool="debug", provider="openai")
    )

    buckets = [c.bucket for c in cache_report.thread_calls("t1", turns)]

    assert buckets == ["early", "early", "switch", "switch", "steady"]
    row = _row(cache_report.build_report({"t1": turns}), "o3")
    assert row["switch_calls"] == 2
    assert row["switch_hit_ratio"] == pytest.approx(0.5)


def test_workflow_and_consensus_turns_are_read_from_call_usage():
    turns = [
        {"type": "turn", "role": "user", "content": "step", "tool_name": "consensus"},
        {
            "type": "turn",
            "role": "assistant",
            "content": "consulted",
            "tool_name": "consensus",
            "model_name": None,
            "model_provider": None,
            "model_metadata": {
                "work_history": [],
                "call_usage": {"model_name": "o3", "provider": "openai", "usage": {"input_tokens": 7}},
            },
        },
        # A workflow step that called no model stores state but no usage.
        {
            "type": "turn",
            "role": "assistant",
            "content": "paused",
            "tool_name": "consensus",
            "model_metadata": {"work_history": []},
        },
    ]

    calls = cache_report.thread_calls("t1", turns)

    assert [(c.provider, c.model, c.usage) for c in calls] == [("openai", "o3", {"input_tokens": 7})]


def test_coverage_counts_absence_and_ratios_use_only_reporting_calls():
    turns = (
        _simple("m", {"input_tokens": 1000})
        + _simple("m", {"input_tokens": 1000})
        + _simple("m", {"input_tokens": 1000, "cached_input_tokens": 600, "cache_write_input_tokens": 100})
        + _simple("m", {"input_tokens": 5000})  # no cache field: excluded from the ratio
    )

    row = _row(cache_report.build_report({"t1": turns}, read_multiplier=0.1, write_multiplier=1.25), "m")

    assert row["cached_field_coverage"] == pytest.approx(0.25)
    assert row["write_field_coverage"] == pytest.approx(0.25)
    assert row["hit_ratio"] == pytest.approx(0.6)
    assert row["write_share"] == pytest.approx(0.1)
    # (1000 - 600 - 100) + 600 * 0.1 + 100 * 1.25 = 485 of 1000 uncached
    assert row["effective_cost"] == pytest.approx(0.485)


# -- price multipliers (#249) --------------------------------------------------------


def _steady_thread(model: str, provider: str) -> list[dict]:
    """Three calls; the steady one has 1000 input, 600 cached and 100 written tokens."""
    usage = {"input_tokens": 1000, "cached_input_tokens": 600, "cache_write_input_tokens": 100}
    return _simple(model, usage, provider=provider) * 3


@pytest.mark.parametrize(
    ("provider", "model", "read", "write"),
    [
        ("openai", "gpt-6.2-sol", 0.05, 1.25),
        ("openai", "gpt-4.1", 0.25, 1.0),
        ("google", "gemini-3.8-flash", 0.1, 1.0),
        ("openrouter", "anthropic/claude-opus-5.5", 0.05, 1.25),
        ("opencode_go", "glm-5.3", 0.1857, 1.0),
    ],
)
def test_effective_cost_uses_the_models_own_multipliers(provider, model, read, write):
    row = _row(cache_report.build_report({"t1": _steady_thread(model, provider)}), model)

    assert (row["read_multiplier"], row["write_multiplier"]) == (read, write)
    assert (row["read_source"], row["write_source"]) == ("table", "table")
    assert row["effective_cost"] == pytest.approx((300 + 600 * read + 100 * write) / 1000)


def test_the_same_model_is_priced_per_provider():
    """kimi-k3 is in the OpenCode Go table but has no sourced OpenRouter price."""
    assert cache_report.multipliers_for("opencode_go", "kimi-k3")[2:] == ("table", "table")
    assert cache_report.multipliers_for("openrouter", "moonshotai/kimi-k3")[2:] == ("default", "default")


def test_a_recorded_alias_is_priced_as_its_model():
    """A turn stores the model name the caller asked for, which can be an alias in any case."""
    assert cache_report.multipliers_for("opencode_go", "GLM") == cache_report.multipliers_for("opencode_go", "glm-5.3")


def test_an_unsourced_model_keeps_the_labelled_generic_default(tmp_path, capsys):
    report = cache_report.build_report({"t1": _steady_thread("no-such-model", "openai")})
    row = _row(report, "no-such-model")

    assert (row["read_multiplier"], row["write_multiplier"]) == (0.1, 1.25)
    assert (row["read_source"], row["write_source"]) == ("default", "default")
    text = cache_report.render_text(report, tmp_path)
    (line,) = [line for line in text.splitlines() if "no-such-model" in line]
    assert "x0.1* / x1.25*" in line
    assert "* generic default" in text


def test_flags_override_the_table_one_axis_at_a_time():
    threads = {"t1": _steady_thread("gpt-6.2-sol", "openai")}

    row = _row(cache_report.build_report(threads, read_multiplier=0.5), "gpt-6.2-sol")
    assert (row["read_multiplier"], row["read_source"]) == (0.5, "flag")
    assert (row["write_multiplier"], row["write_source"]) == (1.25, "table")

    # Zero is a value, not "unset".
    row = _row(cache_report.build_report(threads, write_multiplier=0.0), "gpt-6.2-sol")
    assert (row["write_multiplier"], row["write_source"]) == (0.0, "flag")


def test_cli_flags_reach_the_report(tmp_path, capsys):
    lines = [json.dumps(turn) for turn in _steady_thread("gpt-6.2-sol", "openai")]
    (tmp_path / "t1.jsonl").write_text("\n".join(lines), encoding="utf-8")

    assert cache_report.main(["--dir", str(tmp_path), "--json", "--read-multiplier", "0.3"]) == 0

    row = _row(json.loads(capsys.readouterr().out), "gpt-6.2-sol")
    assert (row["read_multiplier"], row["read_source"]) == (0.3, "flag")
    assert (row["write_multiplier"], row["write_source"]) == (1.25, "table")


def test_multiplier_table_is_sourced_and_unambiguous():
    providers = json.loads(cache_report.MULTIPLIERS_FILE.read_text(encoding="utf-8"))["providers"]
    assert set(providers) <= {p.value for p in ProviderType}
    for name, block in providers.items():
        assert block["checked"] and all(url.startswith("https://") for url in block["sources"]), name
        models = [model for group in block["multipliers"] for model in group["models"]]
        assert len(models) == len(set(models)), f"{name} lists a model twice"
        for group in block["multipliers"]:
            assert 0 < group["read"] < 1 <= group["write"] <= 2, f"{name}: {group}"


def test_histogram_counts_calls_per_thread():
    threads = {
        "a": _simple("m", {"input_tokens": 1}),
        "b": _simple("m", {"input_tokens": 1}) * 2,
        "c": _simple("m", {"input_tokens": 1}) * 7,
        "empty": [{"type": "turn", "role": "user", "content": "q"}],
    }

    report = cache_report.build_report(threads)

    assert report["threads"] == 3
    assert report["calls_per_thread_histogram"] == {"1": 1, "2": 1, "3": 0, "4-5": 0, "6-10": 1, "11+": 0}


def test_reads_transcripts_written_by_the_server(tmp_path, monkeypatch, capsys):
    """Round trip through utils.transcripts so the report tracks the stored shape."""
    from utils.conversation_memory import ConversationTurn
    from utils.transcripts import record_turn

    monkeypatch.setenv("PAL_STATE_DIR", str(tmp_path))
    thread_id = "11111111-1111-4111-8111-111111111111"
    for index in range(3):
        record_turn(thread_id, ConversationTurn(role="user", content="q", timestamp="t", tool_name="chat"))
        record_turn(
            thread_id,
            ConversationTurn(
                role="assistant",
                content="a",
                timestamp="t",
                tool_name="chat",
                model_name="flash",
                model_provider="google",
                model_metadata={"usage": {"input_tokens": 1000, "cached_input_tokens": 400 * index}},
            ),
        )

    assert cache_report.main(["--dir", str(tmp_path / "threads"), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)

    row = _row(report, "flash")
    assert row["calls"] == 3
    assert row["steady_calls"] == 1
    assert row["hit_ratio"] == pytest.approx(0.8)


def test_text_output_without_transcripts(tmp_path, capsys):
    assert cache_report.main(["--dir", str(tmp_path / "missing")]) == 0
    assert "No calls with recorded usage found." in capsys.readouterr().out
