#!/usr/bin/env python3
"""Summarise provider prompt-cache usage from PAL's conversation transcripts.

Reads ``<state dir>/threads/*.jsonl`` (see ``utils/transcripts.py``) and prints,
per (provider, model), the M2 metrics from ``docs/prompt-caching.md``:

* **coverage** -- share of calls whose usage carried ``cached_input_tokens``
  (and ``cache_write_input_tokens``). A parser records a cache key only when
  the provider reported it, so a low coverage means "unmeasured", not "missed".
* **hit ratio** -- ``sum(cached) / sum(input)`` over *steady* calls.
* **write share** -- ``sum(written) / sum(input)`` over steady calls.
* **effective cost** -- ``sum((input - cached - written) + cached*r_read +
  written*r_write) / sum(input)`` over steady calls, i.e. the input bill
  relative to the same tokens uncached. The multipliers come from
  ``scripts/cache_multipliers.json``, a table per provider and model with its
  sources. A model the table lacks gets a generic default, marked ``*``, and
  its cost is an estimate. ``--read-multiplier`` / ``--write-multiplier``
  override the table for every model.

A *call* is one assistant turn that recorded usage: ``model_metadata.usage``
on a simple-tool turn, ``model_metadata.call_usage`` on a workflow expert call
or consensus consult. Calls are numbered per thread. A call is

* ``steady`` when it is call 3 or later and used the same tool and model as
  the previous call -- the only calls the ratios are computed over;
* ``switch`` when it changed tool or model from the previous call (model
  switch or cross-tool continuation), reported in its own bucket;
* ``early`` otherwise (calls 1 and 2).

Ratios over calls missing the field use only the calls that reported it.

Usage::

    just cache-report              # text tables
    just cache-report --json       # machine-readable
    just cache-report --dir PATH   # a different transcripts directory
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

CACHED = "cached_input_tokens"
WRITTEN = "cache_write_input_tokens"

REPO_ROOT = Path(__file__).resolve().parent.parent
MULTIPLIERS_FILE = REPO_ROOT / "scripts" / "cache_multipliers.json"

#: Generic multipliers, relative to the uncached input price, for a model that
#: MULTIPLIERS_FILE does not list. Real ones vary by provider and model.
DEFAULT_READ_MULTIPLIER = 0.1
DEFAULT_WRITE_MULTIPLIER = 1.25

HISTOGRAM_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1", 1, 1),
    ("2", 2, 2),
    ("3", 3, 3),
    ("4-5", 4, 5),
    ("6-10", 6, 10),
    ("11+", 11, None),
)


@dataclass(frozen=True)
class Call:
    """One model call that recorded usage."""

    thread_id: str
    index: int
    tool_name: str | None
    provider: str
    model: str
    usage: dict[str, int]
    bucket: str


@dataclass
class Totals:
    """Token sums over a set of calls."""

    calls: int = 0
    input_tokens: int = 0
    cached_calls: int = 0
    cached_input: int = 0
    cached_tokens: int = 0
    written_calls: int = 0
    written_input: int = 0
    written_tokens: int = 0
    #: Written tokens on the calls that reported the cached field (0 where a
    #: call reported no write field), so effective cost sums one set of calls.
    written_in_cached: int = 0

    def add(self, usage: dict[str, int]) -> None:
        self.calls += 1
        input_tokens = _int(usage.get("input_tokens")) or 0
        self.input_tokens += input_tokens
        cached = _int(usage.get(CACHED))
        if cached is not None:
            self.cached_calls += 1
            self.cached_input += input_tokens
            self.cached_tokens += cached
            self.written_in_cached += _int(usage.get(WRITTEN)) or 0
        written = _int(usage.get(WRITTEN))
        if written is not None:
            self.written_calls += 1
            self.written_input += input_tokens
            self.written_tokens += written

    def hit_ratio(self) -> float | None:
        return _ratio(self.cached_tokens, self.cached_input)

    def write_share(self) -> float | None:
        return _ratio(self.written_tokens, self.written_input)

    def effective_cost(self, read_multiplier: float, write_multiplier: float) -> float | None:
        """Input bill relative to uncached, over the calls that reported the cached field."""
        if not self.cached_input:
            return None
        written = self.written_in_cached
        uncached = self.cached_input - self.cached_tokens - written
        billed = uncached + self.cached_tokens * read_multiplier + written * write_multiplier
        return billed / self.cached_input


@dataclass
class ModelReport:
    """Everything reported for one (provider, model)."""

    provider: str
    model: str
    all_calls: Totals = field(default_factory=Totals)
    buckets: dict[str, Totals] = field(default_factory=lambda: defaultdict(Totals))


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@lru_cache(maxsize=1)
def _multiplier_table() -> dict[tuple[str, str], tuple[float, float]]:
    """``{(provider, lower-case model): (read, write)}`` from MULTIPLIERS_FILE."""
    providers = json.loads(MULTIPLIERS_FILE.read_text(encoding="utf-8"))["providers"]
    return {
        (provider, model.lower()): (group["read"], group["write"])
        for provider, block in providers.items()
        for group in block["multipliers"]
        for model in group["models"]
    }


@cache
def _aliases(provider: str) -> dict[str, str]:
    """``{lower-case alias: lower-case model}`` from the provider's bundled config."""
    path = REPO_ROOT / "conf" / f"{'gemini' if provider == 'google' else provider}_models.json"
    if not path.is_file():
        return {}
    models = json.loads(path.read_text(encoding="utf-8"))["models"]
    return {alias.lower(): m["model_name"].lower() for m in models for alias in m.get("aliases") or []}


def multipliers_for(
    provider: str,
    model: str,
    read_multiplier: float | None = None,
    write_multiplier: float | None = None,
) -> tuple[float, float, str, str]:
    """Return (read, write, read source, write source); a source is ``flag``, ``table`` or ``default``.

    A turn records the model name the caller asked for, so aliases are resolved here.
    """
    name = model.lower()
    table = _multiplier_table()
    listed = table.get((provider, name)) or table.get((provider, _aliases(provider).get(name, name)))
    read, write = listed or (DEFAULT_READ_MULTIPLIER, DEFAULT_WRITE_MULTIPLIER)
    read_source = write_source = "table" if listed else "default"
    if read_multiplier is not None:
        read, read_source = read_multiplier, "flag"
    if write_multiplier is not None:
        write, write_source = write_multiplier, "flag"
    return read, write, read_source, write_source


def _call_fields(turn: dict[str, Any]) -> tuple[str | None, str | None, dict[str, int]] | None:
    """Return (model, provider, usage) for an assistant turn that recorded usage."""
    metadata = turn.get("model_metadata")
    if not isinstance(metadata, dict):
        return None
    call_usage = metadata.get("call_usage")
    if isinstance(call_usage, dict) and isinstance(call_usage.get("usage"), dict):
        return call_usage.get("model_name"), call_usage.get("provider"), call_usage["usage"]
    usage = metadata.get("usage")
    if isinstance(usage, dict):
        return turn.get("model_name"), turn.get("model_provider"), usage
    return None


def thread_calls(thread_id: str, turns: Iterable[dict[str, Any]]) -> list[Call]:
    """Number and classify the calls of one thread, in turn order."""
    calls: list[Call] = []
    previous: tuple[str | None, str] | None = None
    for turn in turns:
        if turn.get("role") != "assistant":
            continue
        fields = _call_fields(turn)
        if fields is None:
            continue
        model, provider, usage = fields
        model = model or "unknown"
        tool_name = turn.get("tool_name")
        index = len(calls) + 1
        current = (tool_name, model)
        if previous is not None and current != previous:
            bucket = "switch"
        elif index >= 3:
            bucket = "steady"
        else:
            bucket = "early"
        calls.append(Call(thread_id, index, tool_name, provider or "unknown", model, usage, bucket))
        previous = current
    return calls


def read_thread_turns(path: Path) -> list[dict[str, Any]]:
    """Return the turn records of one transcript; malformed lines are skipped."""
    turns: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and record.get("type") == "turn":
                turns.append(record)
    return turns


def histogram(calls_per_thread: Iterable[int]) -> dict[str, int]:
    """Bucket the number of calls per thread."""
    counts = dict.fromkeys((label for label, _, _ in HISTOGRAM_BUCKETS), 0)
    for count in calls_per_thread:
        for label, low, high in HISTOGRAM_BUCKETS:
            if count >= low and (high is None or count <= high):
                counts[label] += 1
                break
    return counts


def build_report(
    threads: dict[str, list[dict[str, Any]]],
    read_multiplier: float | None = None,
    write_multiplier: float | None = None,
) -> dict[str, Any]:
    """Compute the report for ``{thread_id: turn records}``; a given multiplier overrides the table."""
    models: dict[tuple[str, str], ModelReport] = {}
    calls_per_thread: list[int] = []
    bucket_counts: Counter[str] = Counter()
    for thread_id, turns in threads.items():
        calls = thread_calls(thread_id, turns)
        if not calls:
            continue
        calls_per_thread.append(len(calls))
        for call in calls:
            key = (call.provider, call.model)
            report = models.setdefault(key, ModelReport(call.provider, call.model))
            report.all_calls.add(call.usage)
            report.buckets[call.bucket].add(call.usage)
            bucket_counts[call.bucket] += 1

    rows = []
    for (provider, model), report in sorted(models.items()):
        steady = report.buckets.get("steady", Totals())
        switch = report.buckets.get("switch", Totals())
        read, write, read_source, write_source = multipliers_for(provider, model, read_multiplier, write_multiplier)
        rows.append(
            {
                "provider": provider,
                "model": model,
                "calls": report.all_calls.calls,
                "cached_field_coverage": _ratio(report.all_calls.cached_calls, report.all_calls.calls),
                "write_field_coverage": _ratio(report.all_calls.written_calls, report.all_calls.calls),
                "steady_calls": steady.calls,
                "hit_ratio": steady.hit_ratio(),
                "write_share": steady.write_share(),
                "effective_cost": steady.effective_cost(read, write),
                "read_multiplier": read,
                "write_multiplier": write,
                "read_source": read_source,
                "write_source": write_source,
                "input_tokens": steady.input_tokens,
                "cached_tokens": steady.cached_tokens,
                "written_tokens": steady.written_tokens,
                "switch_calls": switch.calls,
                "switch_hit_ratio": switch.hit_ratio(),
            }
        )
    return {
        "threads": len(calls_per_thread),
        "calls_by_bucket": {name: bucket_counts.get(name, 0) for name in ("early", "steady", "switch")},
        "calls_per_thread_histogram": histogram(calls_per_thread),
        "models": rows,
    }


def load_threads(directory: Path) -> dict[str, list[dict[str, Any]]]:
    """Read every transcript in ``directory``; unreadable files are skipped."""
    threads: dict[str, list[dict[str, Any]]] = {}
    if not directory.is_dir():
        return threads
    for path in sorted(directory.glob("*.jsonl")):
        try:
            threads[path.stem] = read_thread_turns(path)
        except OSError as exc:
            print(f"skipping {path}: {exc}", file=sys.stderr)
    return threads


def _fmt_ratio(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def _fmt_multiplier(value: float, source: str) -> str:
    return f"x{value:g}{'*' if source == 'default' else ''}"


def render_text(report: dict[str, Any], directory: Path) -> str:
    """Render the report as plain-text tables."""
    lines = [f"Prompt-cache report for {directory}", ""]
    if not report["models"]:
        lines.append("No calls with recorded usage found.")
        return "\n".join(lines)

    buckets = report["calls_by_bucket"]
    lines.append(
        f"{report['threads']} threads; calls: {buckets['early']} early, "
        f"{buckets['steady']} steady, {buckets['switch']} model-switch/cross-tool"
    )
    lines.append("Effective cost uses the read / write price multipliers in the prices column")
    if any("default" in (row["read_source"], row["write_source"]) for row in report["models"]):
        lines.append(
            f"* generic default: {MULTIPLIERS_FILE.name} has no price for the model, so its cost is an estimate"
        )
    lines.append("")
    header = (
        "provider",
        "model",
        "calls",
        "cov",
        "wcov",
        "steady",
        "hit",
        "write",
        "eff.cost",
        "prices",
        "switch",
        "sw.hit",
    )
    table = [header]
    for row in report["models"]:
        table.append(
            (
                row["provider"],
                row["model"],
                str(row["calls"]),
                _fmt_ratio(row["cached_field_coverage"]),
                _fmt_ratio(row["write_field_coverage"]),
                str(row["steady_calls"]),
                _fmt_ratio(row["hit_ratio"]),
                _fmt_ratio(row["write_share"]),
                _fmt_ratio(row["effective_cost"]),
                f"{_fmt_multiplier(row['read_multiplier'], row['read_source'])} / "
                f"{_fmt_multiplier(row['write_multiplier'], row['write_source'])}",
                str(row["switch_calls"]),
                _fmt_ratio(row["switch_hit_ratio"]),
            )
        )
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    for r in table:
        lines.append("  ".join(cell.ljust(width) for cell, width in zip(r, widths, strict=True)).rstrip())
    lines.append("")
    lines.append("Calls per thread:")
    for label, count in report["calls_per_thread_histogram"].items():
        lines.append(f"  {label:>5}  {count}")
    return "\n".join(lines)


def _default_directory() -> Path:
    sys.path.insert(0, os.getcwd())
    from utils.transcripts import get_transcripts_dir  # noqa: PLC0415  (repo root on sys.path first)

    return get_transcripts_dir()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, help="transcripts directory (default: <state dir>/threads)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text tables")
    parser.add_argument("--read-multiplier", type=float, help="use this read multiplier for every model")
    parser.add_argument("--write-multiplier", type=float, help="use this write multiplier for every model")
    args = parser.parse_args(argv)

    directory = args.dir or _default_directory()
    report = build_report(load_threads(directory), args.read_multiplier, args.write_multiplier)
    if args.json:
        print(json.dumps({"directory": str(directory), **report}, indent=2))
    else:
        print(render_text(report, directory))
    return 0


if __name__ == "__main__":
    sys.exit(main())
