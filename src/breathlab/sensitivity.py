"""Pre-specified sensitivity analyses (dev log M27).

A variant is a list of step overrides (``sensitivity:`` in the config) merged into the
primary pipeline. Each variant runs as its own run; the summary puts the key numbers of
the primary run and of every variant side by side. The primary analysis stays the
result: the summary never picks a variant.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.config.loader import deep_merge
from breathlab.references import cited

EVIDENCE = ("steegen2016", "simonsohn2020")  # multiverse / specification curve
TOP_K = 10  # features compared between runs (overlap of the most important ones)
NOTE = (
    "The primary analysis is the result. The variants were specified before the analysis "
    "and show how much the result depends on choices without a single right value; the "
    "best-looking variant is not a better analysis, and the variants are not independent "
    "tests (no test or correction across them)."
)


def variant_names(resolved: dict[str, Any]) -> list[str]:
    return [str(v["name"]) for v in resolved.get("sensitivity") or []]


def for_variant(resolved: dict[str, Any], name: str) -> dict[str, Any]:
    """Copy of ``resolved`` with the variant's step overrides merged into the pipeline,
    or with the variant's whole pipeline (dev log R11); the run name ends in
    ``_sens_<name>``, ``sensitivity_variant`` names the variant. A whole pipeline gets
    the comparison the base's model steps use, so a run per comparison keeps it."""
    from breathlab.jobs.variants import analysed_contrasts, set_contrast

    variants = {str(v["name"]): v for v in resolved.get("sensitivity") or []}
    if name not in variants:
        raise ValueError(f"unknown sensitivity variant '{name}'")
    variant = variants[name]
    data = copy.deepcopy(resolved)
    if variant.get("pipeline") is not None:
        contrasts = set(analysed_contrasts(resolved))
        data["pipeline"] = copy.deepcopy(variant["pipeline"])
        if len(contrasts) == 1:
            set_contrast(data, contrasts.pop())
    else:
        pipeline = dict(data.get("pipeline") or {})
        pipeline["steps"] = deep_merge(
            pipeline.get("steps") or [], copy.deepcopy(variant.get("steps") or [])
        )
        data["pipeline"] = pipeline
    data.pop("sensitivity", None)  # a variant run holds no further variants
    data["sensitivity_variant"] = name
    data["name"] = f"{data.get('name') or 'run'}_sens_{name}"
    return data


def variant_configs(resolved: dict[str, Any]) -> list[dict[str, Any]]:
    """One resolved config per variant (the CLI and the results page submit these)."""
    return [for_variant(resolved, name) for name in variant_names(resolved)]


def run_config(run: Path) -> dict[str, Any] | None:
    """The resolved config a run folder holds (``config.yaml``), None when absent."""
    from breathlab.runs import RunDir

    return RunDir(run).read_config() or None


def run_state(run: Path) -> str | None:
    """The state the run's manifest records (done, failed, ...)."""
    from breathlab.runs import RunDir

    return str(RunDir(run).read_manifest().get("state") or "") or None


def matching_variant(primary_config: dict[str, Any], other: dict[str, Any]) -> str | None:
    """The variant of ``primary_config`` that ``other`` is, or None (dev log U14 A): a
    config is a variant run when it equals ``for_variant(<primary config>, <variant>)``
    up to the run name, so neither a naming convention nor an extra field links them."""
    from breathlab.plan import plan_hash

    name = other.get("sensitivity_variant")
    if name not in variant_names(primary_config):
        return None
    return str(name) if plan_hash(for_variant(primary_config, name)) == plan_hash(other) else None


def variant_runs(primary: Path, candidates: list[Path]) -> dict[str, Path | None]:
    """For every variant of the primary run's config, its newest run among
    ``candidates``. Run folders are named by their start time, so the newest is the last
    in sorted order."""
    config = run_config(primary)
    if not config:
        return {}
    found: dict[str, Path | None] = dict.fromkeys(variant_names(config))
    for run in sorted(candidates):
        other = run_config(run) if run != primary else None
        name = matching_variant(config, other) if other else None
        if name is not None:
            found[name] = run
    return found


def check_variants(loaded: Any) -> list[Any]:
    """Problems of every variant (each must compile like the primary analysis)."""
    from breathlab.config import config_from_resolved
    from breathlab.config.errors import ConfigError, Problem
    from breathlab.runner import check_all

    problems: list[Any] = []
    if loaded.config.sensitivity_variant is not None:
        return problems
    for name in variant_names(loaded.resolved):
        where = f"sensitivity ({name})"
        try:
            variant = config_from_resolved(for_variant(loaded.resolved, name), loaded.base_dir)
            _pipeline, found = check_all(variant)
        except ConfigError as exc:
            found = list(exc.problems)
        problems += [
            Problem(f"{where}: {p.path}", p.message, p.severity)
            for p in found
            if p.severity == "error"
        ]
    return problems


def _top_features(run: Path, k: int = TOP_K) -> list[str] | None:
    files = sorted(run.glob("shareable/**/importances.csv"))
    if not files:
        return None
    table = pd.read_csv(files[0])
    return table["feature"].astype(str).head(k).tolist() if "feature" in table else None


def _n_features(run: Path) -> int | None:
    counts = []
    for path in run.glob("shareable/**/features_summary.json"):
        counts.append(json.loads(path.read_text(encoding="utf-8")).get("features"))
    counts = [c for c in counts if c is not None]
    return int(counts[-1]) if counts else None


def _jaccard(a: list[str] | None, b: list[str] | None) -> float | None:
    if not a or not b:
        return None
    return len(set(a) & set(b)) / len(set(a) | set(b))


def summarise(primary: Path, variants: list[Path]) -> dict[str, Any]:
    """Key numbers of the primary run and of every variant run (aggregates only)."""
    from breathlab.compare import compare_runs, key_numbers
    from breathlab.report.summary import read_results
    from breathlab.runs import RunDir

    def label(run: Path) -> str:
        return str(RunDir(run).read_config().get("sensitivity_variant") or "primary")

    base_top = _top_features(primary)
    reasons = {
        str(v.get("name")): str(v.get("description") or "")
        for v in (run_config(primary) or {}).get("sensitivity") or []
        if isinstance(v, dict)
    }
    rows = []
    for run in [primary, *variants]:
        top = _top_features(run)
        changed = (
            [] if run == primary else [d["key"] for d in compare_runs(primary, run)["settings"]]
        )
        changed = [c for c in changed if not c.startswith(("sensitivity_variant", "name"))]
        for entry in read_results(run) or []:
            numbers = key_numbers(entry)
            ci_low, ci_high = numbers["ci"] or (None, None)
            rows.append(
                {
                    "variant": label(run),
                    "description": reasons.get(label(run), ""),
                    "run": run.name,
                    "contrast": entry.get("contrast"),
                    "auc": numbers["auc"],
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "p": numbers["p"],
                    "features": _n_features(run),
                    "top_overlap": 1.0 if run == primary else _jaccard(base_top, top),
                    "changed": changed,
                }
            )
    spread: dict[str, Any] = {}
    for contrast in dict.fromkeys(r["contrast"] for r in rows):
        values = [r["auc"] for r in rows if r["contrast"] == contrast and r["auc"] is not None]
        if values:
            spread[str(contrast)] = {"min": min(values), "max": max(values), "runs": len(values)}
    return {"rows": rows, "auc_range": spread, "note": NOTE, "citations": list(cited(EVIDENCE))}


def _fmt(value: Any, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def auc_text(row: dict[str, Any], none: str = "no interval", to: str = "to") -> str:
    """AUC and interval of a summary row; ``none``: words for an AUC without interval."""
    if row.get("auc") is None:
        return "-"
    low, high = row.get("ci_low"), row.get("ci_high")
    ci = none if low is None and high is None else f"{_fmt(low)} {to} {_fmt(high)}"
    return f"{_fmt(row['auc'])} ({ci})"


def as_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Sensitivity analyses",
        "",
        summary["note"],
        "",
        "| Variant | Comparison | AUC (95 % CI) | Permutation p | Features | Top-10 overlap "
        "| Changed |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in summary["rows"]:
        changed = ", ".join(r["changed"][:6]) + (" ..." if len(r["changed"]) > 6 else "")
        lines.append(
            f"| {r['variant']} | {r['contrast']} | {auc_text(r)} | {_fmt(r['p'])} | "
            f"{r['features'] if r['features'] is not None else '-'} | "
            f"{_fmt(r['top_overlap'], 2)} | {changed or '-'} |"
        )
    lines.append("")
    for contrast, s in summary["auc_range"].items():
        lines.append(
            f"AUC of {contrast} over {s['runs']} runs: {_fmt(s['min'])} to {_fmt(s['max'])}."
        )
    lines += ["", "References:", *[f"- {c}" for c in summary["citations"]], ""]
    return "\n".join(lines)


def write_summary(primary: Path, summary: dict[str, Any]) -> tuple[Path, Path]:
    """``sensitivity.json`` and ``sensitivity.md`` in the primary run's shareable folder."""
    folder = primary / "shareable"
    folder.mkdir(parents=True, exist_ok=True)
    json_path, md_path = folder / "sensitivity.json", folder / "sensitivity.md"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    md_path.write_text(as_markdown(summary), encoding="utf-8")
    return json_path, md_path
