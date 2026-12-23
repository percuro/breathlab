"""One run per comparison: copies of a resolved config that differ only in the
comparison the model steps use.

Each comparison gets its own run and report (one primary estimate, one permutation
test per report) instead of several headline results in one report, which would
raise the question of a multiplicity correction. The groups of all comparisons are
still assigned in every run, so the report can say which persons also appear in the
other comparisons.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

MODEL_STEP = "model.dataset"


def _steps(steps: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for step in steps:
        yield step
        yield from _steps(step.get("steps") or [])


def analysed_contrasts(resolved: dict[str, Any]) -> list[str]:
    """Comparisons the model steps of a resolved config use."""
    steps = (resolved.get("pipeline") or {}).get("steps") or []
    return [
        str(s["params"]["contrast"])
        for s in _steps(steps)
        if s.get("step") == MODEL_STEP and (s.get("params") or {}).get("contrast")
    ]


def default_choice(contrasts: list[dict[str, Any]], current: list[str]) -> list[str]:
    """Pre-selected comparisons: all marked as headline, else the one the plan uses."""
    headline = [c["name"] for c in contrasts if c.get("role") == "headline"]
    return headline or [c for c in current if any(x["name"] == c for x in contrasts)]


def for_contrast(resolved: dict[str, Any], contrast: str) -> dict[str, Any]:
    """Copy of ``resolved`` whose model steps use ``contrast``; the run name gets the
    comparison's name (run folders stay distinguishable)."""
    names = [c.get("name") for c in resolved.get("contrasts") or []]
    if contrast not in names:
        raise ValueError(f"unknown comparison '{contrast}'")
    data = copy.deepcopy(resolved)
    if not set_contrast(data, contrast):
        raise ValueError("the plan has no model step - choose an analysis in the card 'Analysis'")
    data["name"] = f"{data.get('name') or 'run'}_{contrast}"
    return data


def set_contrast(data: dict[str, Any], contrast: str) -> bool:
    """Let the model steps of ``data`` (changed in place) use ``contrast``; False when
    there is no model step."""
    found = False
    for step in _steps((data.get("pipeline") or {}).get("steps") or []):
        if step.get("step") == MODEL_STEP:
            step.setdefault("params", {})["contrast"] = contrast
            found = True
    return found


# steps that make the raw features of the project: kept for the data overview with the
# project's own parameters (e.g. which seconds of the curve, how lengths are handled)
OVERVIEW_KEEP = ("ingest.", "enose.", "ms.", "table.", "qc.replicates", "cohort.assign")
OVERVIEW_STEPS = (
    {"id": "overview", "step": "describe.dataset"},
    {"id": "overview_curves", "step": "describe.curves"},
    {"id": "overview_sensors", "step": "describe.sensors"},
    {"id": "overview_drift", "step": "describe.drift"},
    {"id": "overview_structure", "step": "describe.structure"},
    {"id": "overview_quality", "step": "describe.quality"},
    {"id": "report", "step": "report.html"},
)


def for_overview(resolved: dict[str, Any]) -> dict[str, Any]:
    """Copy of ``resolved`` that only describes the data (dev log U9 part D): the
    project's reading and feature steps up to the cohorts, then the data overview and
    the report - no model, no replicate choice, nothing outcome-dependent beyond the
    descriptive overview. The run name ends in ``_data``."""
    data = copy.deepcopy(resolved)
    steps = (data.get("pipeline") or {}).get("steps") or []
    kept: list[dict[str, Any]] = []
    for step in steps:
        name = str(step.get("step") or "")
        if name.startswith(OVERVIEW_KEEP) or name in OVERVIEW_KEEP:
            kept.append(step)
        if name == "cohort.assign":
            break
    if not any(s.get("step") == "ingest.measurements" for s in kept):
        raise ValueError("the plan reads no files yet - choose an analysis in the card 'Analysis'")
    if not any(s.get("step") == "cohort.assign" for s in kept):
        kept.append({"id": "cohorts", "step": "cohort.assign"})
    taken = {s.get("id") for s in kept}
    kept += [copy.deepcopy(s) for s in OVERVIEW_STEPS if s["id"] not in taken]
    data["pipeline"] = {**(data.get("pipeline") or {}), "steps": kept}
    data.pop("sensitivity", None)  # variants change the analysis, not the overview (U14)
    data["name"] = f"{data.get('name') or 'run'}_data"
    return data
