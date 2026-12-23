"""Checks before a run starts: everything cheap that would otherwise stop the run.

Reads the files of the comparison (not the signals of a whole study), assigns the
groups and, for eNose curves/features, checks whether the recording-length question
is answered. Returns findings in plain words with the stage where to fix them;
counts only, never IDs (the findings are shown in the UI and may be logged).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# kind -> (stage, English text with {n}); texts are translated by the UI
MEASUREMENT_ERRORS: dict[str, tuple[str, str]] = {
    "duplicate_id": (
        "data",
        "{n} files share their measurement ID (same person, repeat letter, timepoint and "
        "device) with another file in the compared folders, and they are not identical "
        "copies. Choose in the card 'Files' whether the latest recording is kept.",
    ),
    "duplicate_across_groups": (
        "question",
        "{n} files: the same measurement lies in more than one compared group. A person "
        "can only be in one group - check the chosen folders.",
    ),
}
# comparison-level problems, one finding per comparison (its name is no ID)
CONTRAST_ERRORS: dict[str, str] = {
    "contrast_overlap": "Comparison {name}: some persons appear in both groups. A person "
    "can only be in one group (unless the comparison is paired).",
    "contrast_empty": "Comparison {name}: one group has no measurements.",
    "contrast_cohort": "Comparison {name}: a chosen group has no measurements.",
    "class_changes": "Comparison {name}: some persons change group over time. In a "
    "repeated design the group belongs to the person; conditions that change within a "
    "person are a paired or crossover design.",
    "period_clash": "Comparison {name}: some persons have two conditions in the same "
    "period. Check the period field of the crossover.",
    "aliased": "Comparison {name}: every person received the conditions in the same "
    "order, so the condition cannot be told apart from the period.",
    "no_order": "Comparison {name}: some measurements have no time point or period, "
    "which this design needs.",
    "value_not_numeric": "Comparison {name}: some values of the compared field are not numbers.",
}
NO_FILES = "No measurement file in the compared folders could be used."
OTHER_DATA = "{n} problem(s) while reading the files ({kind})."
OTHER_QUESTION = "{n} problem(s) with the groups ({kind})."
LENGTHS = (
    "The recordings have different lengths and no choice is saved yet. Choose in the "
    "card 'Analysis' how to handle them."
)
LENGTH_STEPS = ("enose.curve", "enose.features")


def all_texts() -> list[str]:
    """Every finding text (for the UI translation catalogs)."""
    return [
        *(t for _s, t in MEASUREMENT_ERRORS.values()),
        *CONTRAST_ERRORS.values(),
        NO_FILES,
        OTHER_DATA,
        OTHER_QUESTION,
        LENGTHS,
    ]


@dataclass(frozen=True)
class Finding:
    stage: str  # journey stage where it is fixed: data | question | plan
    text: str  # English source text (placeholders filled from values)
    values: dict[str, Any] = field(default_factory=dict)


def length_steps(config: Any) -> list[Any]:
    """The enabled eNose curve/features steps (the recording length matters for them)."""
    return [s for s in config.pipeline.walk() if s.enabled and s.step in LENGTH_STEPS]


def length_question_open(config: Any) -> bool:
    """An enabled eNose curve/features step still says 'ask' for recording lengths."""
    return any(s.params.get("seconds", "ask") == "ask" for s in length_steps(config))


def preflight(config: Any) -> list[Finding]:
    from breathlab.cohort import assign_cohorts
    from breathlab.metadata import build_measurements

    findings: list[Finding] = []
    m = build_measurements(config, hash_files=True)
    if m.table.empty:
        return [Finding("data", NO_FILES)]
    for kind, n in sorted(Counter(m.errors["kind"]).items()):
        stage, text = MEASUREMENT_ERRORS.get(kind, ("data", OTHER_DATA))
        findings.append(Finding(stage, text, {"n": n, "kind": kind}))
    if findings:
        return findings  # groups cannot be built from a broken measurement table
    cohorts = assign_cohorts(m, config)
    errors = cohorts.errors
    per_contrast = errors["source"].astype(str).str.startswith("contrast:") & errors["kind"].isin(
        list(CONTRAST_ERRORS)
    )
    # one finding per comparison (an empty chosen group also makes a side empty)
    by_name: dict[str, str] = {}
    for kind, source in zip(
        errors.loc[per_contrast, "kind"], errors.loc[per_contrast, "source"], strict=True
    ):
        name = str(source)[len("contrast:") :]
        if name not in by_name or list(CONTRAST_ERRORS).index(kind) < list(CONTRAST_ERRORS).index(
            by_name[name]
        ):
            by_name[name] = kind
    for name, kind in sorted(by_name.items()):
        findings.append(Finding("question", CONTRAST_ERRORS[kind], {"name": name, "kind": kind}))
    for kind, n in sorted(Counter(errors.loc[~per_contrast, "kind"]).items()):
        findings.append(Finding("question", OTHER_QUESTION, {"n": n, "kind": kind}))
    if length_question_open(config):
        from breathlab.preprocess.steps import recording_lengths

        if len(recording_lengths(config, m)["all"]) > 1:
            findings.append(Finding("plan", LENGTHS))
    return findings
