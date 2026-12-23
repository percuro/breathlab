"""The comparison of a project (dev log R4): groups proposed from the folders, the
folder comparison written into the config, the timepoints a comparison uses."""

from __future__ import annotations

import os
from fnmatch import fnmatch
from pathlib import Path
from typing import Any


def headline_contrast(raw: dict[str, Any]) -> dict[str, Any] | None:
    contrasts = [c for c in (raw.get("contrasts") or []) if isinstance(c, dict)]
    return next((c for c in contrasts if c.get("role") == "headline"), None) or (
        contrasts[0] if contrasts else None
    )


# --- Comparison: pure helpers ----------------------------------------------------------
def _matching(folder: Path, patterns: list[str]) -> int:
    pats = [p.lower() for p in patterns]
    count = 0
    for _dir, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        count += sum(1 for f in files if any(fnmatch(f.lower(), p) for p in pats))
    return count


def propose_groups(root: Path, patterns: list[str]) -> list[dict[str, Any]] | None:
    """Two groups from the subfolders: below ``root`` (descending through single
    folders), exactly two subfolders with measurement files become group A and B.
    Anything else (one, three or more folders) gives no proposal - never a guess."""
    base = Path(root).expanduser()
    for _depth in range(6):
        if not base.is_dir():
            return None
        children = sorted(d for d in base.iterdir() if d.is_dir() and not d.name.startswith("."))
        with_files = [d for d in children if _matching(d, patterns)]
        loose = any(
            f.is_file() and any(fnmatch(f.name.lower(), p.lower()) for p in patterns)
            for f in base.iterdir()
        )
        if len(with_files) == 1 and not loose:
            base = with_files[0]
            continue
        if len(with_files) == 2:
            return [{"name": d.name, "folders": [str(d.resolve())]} for d in with_files]
        return None
    return None


def set_timepoints(state: Any, values: list[str]) -> None:
    """Use only these timepoints in every comparison (contrast ``scope``)."""
    contrasts = [dict(c) for c in (state.raw.get("contrasts") or []) if isinstance(c, dict)]
    for contrast in contrasts:
        contrast["scope"] = {**(contrast.get("scope") or {}), "timepoint": list(values)}
    state.set_value("contrasts", contrasts)


def chosen_timepoints(raw: dict[str, Any]) -> list[str] | None:
    headline = headline_contrast(raw)
    scope = (headline or {}).get("scope") or {}
    value = scope.get("timepoint")
    if value is None:
        return None
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


# why a folder comparison cannot be written (the user interface translates them)
TWO_GROUPS = "two groups with at least one folder each are needed"
NAMES_DIFFER = "group names must differ"
PROBLEMS = (TWO_GROUPS, NAMES_DIFFER)
COMPARE = "compare"  # cohort question used by the folder comparison


# keys of a cohort question that are settings, not cohorts
_NOT_COHORTS = ("members", "unassigned", "auto_from", "rename", "drop", "rules")


def folder_groups(state: Any) -> list[dict[str, Any]]:
    """Current groups of the folder comparison (from the raw config)."""
    spec = (state.raw.get("cohorts") or {}).get(COMPARE) or {}
    groups = []
    for name, rule in spec.items():
        if name in _NOT_COHORTS:
            continue
        groups.append({"name": name, "folders": [str(f) for f in (rule or {}).get("folders", [])]})
    return groups


def apply_folder_comparison(state: Any, groups: list[dict[str, Any]]) -> str:
    """Write the folder groups as cohorts, the first two as contrast (case vs control),
    and point the analysis data step(s) at the contrast. Returns the contrast name."""
    import re

    usable = [g for g in groups if g["name"] and g["folders"]]
    if len(usable) < 2:
        raise ValueError(TWO_GROUPS)
    names = [re.sub(r"[^A-Za-z0-9_\-]", "_", g["name"]) for g in usable]
    if len(set(names)) != len(names):
        raise ValueError(NAMES_DIFFER)
    cohorts = dict(state.raw.get("cohorts") or {})
    cohorts[COMPARE] = {
        "members": "all",
        **{n: {"folders": g["folders"]} for n, g in zip(names, usable, strict=True)},
    }
    state.raw["cohorts"] = cohorts
    contrast = f"{names[0]}_vs_{names[1]}"
    previous = next(
        (
            c
            for c in (state.raw.get("contrasts") or [])
            if isinstance(c, dict)
            and c.get("role") == "headline"
            and str((c.get("case") or [""])[0]).startswith(f"{COMPARE}.")
        ),
        None,
    )

    def still_valid(c: dict[str, Any]) -> bool:
        """Other comparisons stay unless they name a folder group that is gone."""
        refs = [*(c.get("case") or []), *(c.get("control") or [])]
        return all(
            str(r).partition(".")[2] in names for r in refs if str(r).startswith(f"{COMPARE}.")
        )

    contrasts = [
        c
        for c in (state.raw.get("contrasts") or [])
        if isinstance(c, dict)
        and not str(c.get("name", "")).startswith(f"{COMPARE}_")
        and c.get("name") != contrast
        and c is not previous
        and still_valid(c)
    ]
    contrasts.insert(
        0,
        {
            "name": contrast,
            "case": [f"{COMPARE}.{names[0]}"],
            "control": [f"{COMPARE}.{names[1]}"],
            "role": "headline",
            # keep an answer given before (e.g. which timepoints are used)
            **({"scope": previous["scope"]} if previous and previous.get("scope") else {}),
        },
    )
    state.set_value("contrasts", contrasts)
    known = {c["name"] for c in contrasts}
    for step in state.resolved_steps():
        if (
            step.get("step") == "model.dataset"
            and step.get("params", {}).get("contrast") not in known
        ):
            state.set_step_params(step["id"], {**step.get("params", {}), "contrast": contrast})
    return contrast
