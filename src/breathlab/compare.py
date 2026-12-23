"""Compare two runs (docs/CONCEPT.md §5.4): what differs in their settings and in their
results, e.g. curve vs features or before vs after a change. Aggregates only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from breathlab.report.summary import read_results
from breathlab.runs import RunDir


def flatten(data: Any, prefix: str = "") -> dict[str, Any]:
    """Nested settings as ``key.path: value``; list items with an ``id`` or ``name`` are
    keyed by it (so inserting a step does not shift every later one)."""
    if isinstance(data, dict):
        out: dict[str, Any] = {}
        for key, value in data.items():
            out |= flatten(value, f"{prefix}.{key}" if prefix else str(key))
        return out
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        out = {}
        for index, item in enumerate(data):
            key = "id" if "id" in item else "name" if "name" in item else None
            rest = {k: v for k, v in item.items() if k != key}
            out |= flatten(rest, f"{prefix}[{item[key] if key else index}]")
        return out
    return {prefix: data}


def config_diff(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Every setting that differs: key, value in run A, value in run B (None: absent)."""
    flat_a, flat_b = flatten(a), flatten(b)
    return [
        {"key": key, "a": flat_a.get(key), "b": flat_b.get(key)}
        for key in sorted(flat_a.keys() | flat_b.keys())
        if flat_a.get(key) != flat_b.get(key)
    ]


def key_numbers(entry: dict[str, Any]) -> dict[str, Any]:
    """The key numbers of one comparison of a run (an entry of ``results.json``)."""
    auc = entry.get("auc") or {}
    perm = entry.get("permutation") or {}
    return {
        "persons": entry.get("persons"),
        "auc": auc.get("value"),
        "ci": [auc.get("ci_low"), auc.get("ci_high")] if auc else None,
        "p": perm.get("p"),
        "evidence": (entry.get("evidence") or {}).get("status"),
        "model": entry.get("model"),
    }


def compare_runs(run_a: Path, run_b: Path) -> dict[str, Any]:
    """Settings diff and the key numbers of every comparison in either run."""
    configs = [RunDir(run).read_config() for run in (run_a, run_b)]
    results = [
        {e["contrast"]: key_numbers(e) for e in read_results(run) or []} for run in (run_a, run_b)
    ]
    contrasts = list(dict.fromkeys([*results[0], *results[1]]))
    return {
        "runs": [run_a.name, run_b.name],
        "settings": [d for d in config_diff(*configs) if d["key"] != "name"],
        "results": [
            {"contrast": c, "a": results[0].get(c), "b": results[1].get(c)} for c in contrasts
        ],
    }
