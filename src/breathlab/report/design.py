"""The study design of every comparison in plain words (dev log M15 part C).

Built from the cohort summary (``CohortSet.summary()``: counts only), so the report
states for each comparison what is compared (outcome), how the persons relate to the
conditions (design) and how complete the data are - before any result.
"""

from __future__ import annotations

from typing import Any

OUTCOME_TEXT = {
    "binary": "two groups (case vs control)",
    "multiclass": "{n} classes ({names})",
    "continuous": "the value of '{value}' (continuous)",
}


def _counts(info: dict[str, Any]) -> str:
    if info.get("outcome") == "continuous":
        low, high = info.get("value_min"), info.get("value_max")
        span = f", range {low:g} to {high:g}" if low is not None and high is not None else ""
        return f"{info['measurements']} measurements of {info['subjects']} persons{span}"
    groups = info.get("groups") or {}
    return "; ".join(
        f"{name}: {g['measurements']} measurements of {g['subjects']} persons"
        for name, g in groups.items()
    )


def design_sentences(info: dict[str, Any]) -> list[str]:
    """What the design of one comparison means for its analysis, in short sentences."""
    design = info.get("design", "independent")
    subjects = info.get("subjects", 0)
    complete = info.get("complete_subjects")
    if design == "independent":
        return ["Independent groups: every person belongs to one group."]
    if design == "paired":
        return [
            f"Paired: the same persons under both conditions; {complete} of {subjects} "
            "persons have both. Comparisons are made within each person."
        ]
    if design == "repeated":
        points = info.get("time_points") or {}
        listed = ", ".join(f"{k}: {v}" for k, v in points.items())
        return [
            f"Repeated measurements: {subjects} persons at {len(points)} time points "
            f"(persons per time point - {listed}). The group is a property of the person; "
            "the cross-validation and the permutation keep each person's measurements "
            "together.",
            "Time is in explain.mixed (group x time); the other steps do not model it.",
        ]
    sequences = info.get("sequences") or {}
    listed = ", ".join(f"{k}: {v}" for k, v in sequences.items())
    out = [
        f"Crossover: every person receives the conditions in periods; {complete} of "
        f"{subjects} persons received every condition. Sequences (persons) - "
        f"{listed or 'none complete'}.",
        "Carryover cannot be estimated reliably from these data; breathlab does not test "
        "for it and choose the analysis afterwards, because that two-stage procedure "
        "exceeds the nominal significance level (Freeman 1989). Whether carryover is "
        "excluded is a question of the washout between the periods.",
    ]
    if len(set(sequences.values())) > 1:
        out.append(
            "The sequences are not equally frequent, so period and condition are partly "
            "confounded; explain.mixed adjusts the condition for the period, the model "
            "steps do not."
        )
    return out


def design_rows(summary: dict[str, Any]) -> list[dict[str, str]]:
    """One row per comparison: name, outcome, design, counts, what the design means."""
    rows = []
    for name, info in (summary.get("contrasts") or {}).items():
        outcome = info.get("outcome", "binary")
        groups = list((info.get("groups") or {}).keys())
        rows.append(
            {
                "comparison": name,
                "outcome": OUTCOME_TEXT[outcome].format(
                    n=len(groups), names=", ".join(groups), value=info.get("value")
                ),
                "design": info.get("design", "independent"),
                "data": _counts(info),
                "meaning": " ".join(design_sentences(info)),
            }
        )
    return rows
