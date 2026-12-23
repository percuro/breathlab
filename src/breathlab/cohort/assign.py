"""Cohort assignment per research question and contrast building (DESIGN §3.1).

Rules (decided 2026-11-19): a question's member that matches no cohort is a hard
stop (unless ``unassigned: exclude`` is set explicitly); a member that matches
several cohorts is always a hard stop. The UI resolves both by writing a manual
cohort assignment, which is applied before the checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.config.models import ContrastConfig, QuestionCohorts, RunConfig
from breathlab.features import ROLE_COLUMN, study_mask
from breathlab.metadata.fields import build_registry, normalise
from breathlab.metadata.issues import ISSUE_COLUMNS, Issue, issue
from breathlab.metadata.measurements import Measurements
from breathlab.metadata.tables import load_manual_cohorts

ASSIGN_COLUMNS = ["measurement_id", "subject_id", "question", "cohort", "status", "via"]
CONTRAST_COLUMNS = ["measurement_id", "subject_id", "question", "cohort", "y"]


class CohortError(Exception):
    """Cohort/contrast problems that stop a run (message holds counts only)."""


@dataclass
class CohortSet:
    """Labels for the analysis: cohort per member and one table per contrast."""

    assignments: pd.DataFrame  # ASSIGN_COLUMNS; status assigned|unassigned|ambiguous|dropped
    contrasts: dict[str, pd.DataFrame]  # name -> CONTRAST_COLUMNS (y: 1 case, 0 control)
    definitions: dict[str, ContrastConfig]
    issues: pd.DataFrame
    stard: dict[str, Any] = field(default_factory=dict)

    @property
    def errors(self) -> pd.DataFrame:
        return self.issues[self.issues["severity"] == "error"]

    def contrast(self, name: str) -> pd.DataFrame:
        return self.contrasts[name]

    def summary(self) -> dict[str, Any]:
        """Counts only (shareable)."""
        questions: dict[str, Any] = {}
        for question, group in self.assignments.groupby("question", sort=True):
            assigned = group[group["status"] == "assigned"]
            questions[str(question)] = {
                "cohorts": {
                    str(c): {
                        "measurements": len(g),
                        "subjects": int(g["subject_id"].nunique()),
                    }
                    for c, g in assigned.groupby("cohort", sort=True)
                },
                "status": {str(k): int(v) for k, v in group["status"].value_counts().items()},
            }
        contrasts = {
            name: contrast_summary(self.definitions[name], frame)
            for name, frame in self.contrasts.items()
        }
        issues = self.issues.groupby(["severity", "kind"]).size()
        return {
            "questions": questions,
            "contrasts": contrasts,
            "issues": {
                f"{item.severity}:{item.kind}": int(item.n)  # type: ignore[arg-type]
                for item in issues.reset_index(name="n").itertuples(index=False)
            },
            "stard": self.stard,
        }


def _wanted(value: Any) -> list[Any]:
    return list(value) if isinstance(value, list | tuple | set) else [value]


def _equal(a: Any, b: Any) -> bool:
    if a is None or (isinstance(a, float) and pd.isna(a)):
        return False
    if a == b:
        return True
    return str(a).strip().lower() == str(b).strip().lower() if isinstance(b, str) else False


def where_mask(frame: pd.DataFrame, where: dict[str, Any], registry: dict[str, Any]) -> pd.Series:
    """Rows satisfying every ``field: value | [values]`` condition."""
    mask = pd.Series(True, index=frame.index)
    for name, raw in where.items():
        if name not in frame.columns:
            return pd.Series(False, index=frame.index)
        wanted = []
        for value in _wanted(raw):
            if name in registry:
                n = normalise(registry[name], value)
                wanted.append(n.value if n.value is not None else value)
            else:
                wanted.append(value)
        mask &= frame[name].map(lambda x, w=wanted: any(_equal(x, v) for v in w))
    return mask


def folder_mask(frame: pd.DataFrame, folders: list[Any]) -> pd.Series:
    """Rows whose measurement file lies in (or below) one of ``folders``."""
    if not folders:
        return pd.Series(True, index=frame.index)
    roots = [Path(f).expanduser().resolve() for f in folders]

    def inside(path: Any) -> bool:
        if path is None or (isinstance(path, float) and pd.isna(path)):
            return False
        resolved = Path(str(path)).resolve()
        return any(resolved.is_relative_to(root) for root in roots)

    return (
        frame["path"].map(inside)
        if "path" in frame.columns
        else pd.Series(False, index=frame.index)
    )


def _members(m: Measurements, question: str) -> pd.DataFrame:
    members = m.membership[m.membership["question"] == question]
    labels = [c for c in members.columns if c not in ("measurement_id", "subject_id", "question")]
    labels = [c for c in labels if members[c].notna().any()]
    measured = m.table.drop(columns=[c for c in labels if c in m.table.columns], errors="ignore")
    return members[["measurement_id", "question", *labels]].merge(
        measured, on="measurement_id", how="left"
    )


def _assign_question(
    question: str,
    spec: QuestionCohorts,
    frame: pd.DataFrame,
    manual: dict[tuple[str, str], str],
    registry: dict[str, Any],
    unassigned_mode: str,
    issues: list[Issue],
) -> pd.DataFrame:
    if frame.empty or not {"measurement_id", "subject_id"} <= set(frame.columns):
        # no measurement matched (e.g. no layout fits the file names): nothing to assign
        frame = pd.DataFrame(columns=["measurement_id", "subject_id"])
    out = frame[["measurement_id", "subject_id"]].copy()
    out["question"] = question
    out["cohort"] = None
    out["status"] = "unassigned"
    out["via"] = "rule"
    if spec.auto_from:
        values = (
            frame[spec.auto_from]
            if spec.auto_from in frame.columns
            else pd.Series(None, index=frame.index)
        )
        dropped = values.map(lambda v: v is not None and str(v) in spec.drop)
        present = values.notna() & ~dropped
        out.loc[present, "cohort"] = values[present].map(lambda v: spec.rename.get(str(v), str(v)))
        out.loc[present, "status"] = "assigned"
        out.loc[dropped, "status"] = "dropped"
    else:
        matches = pd.DataFrame(
            {
                name: where_mask(frame, rule.where, registry) & folder_mask(frame, rule.folders)
                for name, rule in spec.rules.items()
            },
            index=frame.index,
        )
        count = matches.sum(axis=1)
        single = count == 1
        out.loc[single, "cohort"] = matches[single].idxmax(axis=1)
        out.loc[single, "status"] = "assigned"
        out.loc[count > 1, "status"] = "ambiguous"

    for index, row in out.iterrows():
        decision = manual.get((str(row["measurement_id"]), question))
        if decision is not None:
            known = set(spec.rules) if spec.rules else None
            if known is not None and decision not in known:
                issues.append(
                    issue(
                        "error",
                        "manual_unknown_cohort",
                        f"question:{question}",
                        str(row["measurement_id"]),
                        None,
                        "manual cohort assignment names an unknown cohort",
                    )
                )
                continue
            out.loc[index, ["cohort", "status", "via"]] = [decision, "assigned", "manual"]

    for member in out[out["status"] == "ambiguous"].itertuples():
        issues.append(
            issue(
                "error",
                "ambiguous",
                f"question:{question}",
                str(member.measurement_id),
                None,
                "member matches several cohorts",
            )
        )
    severity = "error" if unassigned_mode == "error" else "info"
    for member in out[out["status"] == "unassigned"].itertuples():
        issues.append(
            issue(
                severity,
                "unassigned",
                f"question:{question}",
                str(member.measurement_id),
                None,
                "member matches no cohort",
            )
        )
    return out


def level_key(value: str) -> tuple[int, float, str]:
    """Order of time points / periods given as text: numbers by value, the rest by text
    (``T2`` before ``T10`` is not guaranteed - use numbers or zero-padded labels)."""
    try:
        return (0, float(value), "")
    except ValueError:
        return (1, 0.0, value)


def _outcome_values(
    contrast: ContrastConfig, frame: pd.DataFrame, m: Measurements, source: str, issues: list[Issue]
) -> pd.DataFrame:
    """Continuous outcome: the value of every member (measurement field, covariate or a
    label of the member's question); members without a value are left out (counted)."""
    name = str(contrast.value)
    if name in m.table.columns:
        values = frame["measurement_id"].map(
            dict(zip(m.table["measurement_id"], m.table[name], strict=True))
        )
    elif name in m.membership.columns:
        labels = m.membership[["measurement_id", "question", name]].drop_duplicates(
            subset=["measurement_id", "question"]
        )
        values = frame[["measurement_id", "question"]].merge(
            labels, on=["measurement_id", "question"], how="left"
        )[name]
        values.index = frame.index
    else:
        values = pd.Series(None, index=frame.index, dtype=object)
    present = values.notna() & (values.astype(str).str.strip() != "")
    numbers = pd.to_numeric(values.where(present), errors="coerce")
    not_numbers = int((present & numbers.isna()).sum())
    if not_numbers:
        issues.append(
            issue(
                "error",
                "value_not_numeric",
                source,
                None,
                name,
                f"{not_numbers} value(s) of '{name}' are not numbers",
            )
        )
    absent = int((~present).sum())
    if absent:
        issues.append(
            issue(
                "warning",
                "value_missing",
                source,
                None,
                name,
                f"{absent} measurement(s) without a value of '{name}' left out",
            )
        )
    return frame.assign(y=numbers.astype(float))[present & numbers.notna()]


def _check_design(
    contrast: ContrastConfig, frame: pd.DataFrame, source: str, issues: list[Issue]
) -> None:
    """The data against the design (dev log M15 part A); counts only."""

    def report(severity: str, kind: str, message: str) -> None:
        issues.append(issue(severity, kind, source, None, None, message))

    if frame.empty:
        return
    categorical = contrast.outcome != "continuous"
    n_classes = len(contrast.sides())
    classes = frame.groupby("subject_id")["y"].nunique() if categorical else None
    if contrast.design == "independent" and classes is not None:
        several = int((classes > 1).sum())
        if several:
            where = "on both sides of the contrast" if n_classes == 2 else "in more than one class"
            report("error", "contrast_overlap", f"{several} subject(s) {where}")
    elif contrast.design == "paired" and classes is not None:
        unpaired = int((classes < 2).sum())
        if unpaired:
            report(
                "warning",
                "unpaired",
                f"{unpaired} subject(s) only on one side of a paired contrast",
            )
    elif contrast.design == "repeated":
        if classes is not None and int((classes > 1).sum()):
            report(
                "error",
                "class_changes",
                f"{int((classes > 1).sum())} subject(s) change class over time (conditions "
                "that change within a subject: design paired or crossover)",
            )
        times = frame.groupby("subject_id")["time"].nunique()
        once = int((times < 2).sum())
        if once:
            report("warning", "single_time", f"{once} subject(s) measured at one time point only")
    elif contrast.design == "crossover" and classes is not None:
        per_period = frame.groupby(["subject_id", "period"])["y"].nunique()
        clash = int(per_period[per_period > 1].index.get_level_values(0).nunique())
        if clash:
            report("error", "period_clash", f"{clash} subject(s) with two conditions in one period")
        missing = int((classes < n_classes).sum())
        if missing:
            report("warning", "incomplete", f"{missing} subject(s) without every condition")
        sequences = crossover_sequences(frame)
        if sequences and len(sequences) == 1 and not clash:
            report(
                "error",
                "aliased",
                "every subject received the conditions in the same order: condition and "
                "period cannot be told apart",
            )


def crossover_sequences(frame: pd.DataFrame) -> dict[str, int]:
    """Sequence (conditions in period order, joined by '-'; binary: case / control) ->
    number of subjects, for the subjects that received every condition of the contrast
    in periods of their own."""
    names = {1: "case", 0: "control"}
    n_conditions = frame["y"].nunique()
    counts: dict[str, int] = {}
    for _subject, group in frame.groupby("subject_id"):
        firsts = group.drop_duplicates(subset=["period", "y"])
        if firsts["y"].nunique() < n_conditions or firsts["period"].duplicated().any():
            continue
        ordered = sorted(firsts.itertuples(index=False), key=lambda r: level_key(str(r.period)))
        sequence = "-".join(str(names.get(r.y, r.y)) for r in ordered)
        counts[sequence] = counts.get(sequence, 0) + 1
    return dict(sorted(counts.items()))


def _build_contrast(
    contrast: ContrastConfig,
    assignments: pd.DataFrame,
    m: Measurements,
    registry: dict[str, Any],
    issues: list[Issue],
) -> pd.DataFrame:
    source = f"contrast:{contrast.name}"
    table = m.table
    assigned = assignments[assignments["status"] == "assigned"]
    sides = []
    for y, refs in contrast.sides().items():
        for ref in refs:
            question, cohort = ref.split(".")
            part = assigned[(assigned["question"] == question) & (assigned["cohort"] == cohort)]
            if part.empty:
                known = sorted(assigned.loc[assigned["question"] == question, "cohort"].unique())
                issues.append(
                    issue(
                        "error",
                        "contrast_cohort",
                        source,
                        None,
                        None,
                        f"cohort '{ref}' has no members "
                        f"(known in {question}: {', '.join(map(str, known)) or 'none'})",
                    )
                )
            sides.append(part.assign(y=y))
    frame = pd.concat(sides, ignore_index=True) if sides else pd.DataFrame(columns=CONTRAST_COLUMNS)
    if contrast.scope and not frame.empty:
        context = frame[["measurement_id"]].merge(table, on="measurement_id", how="left")
        keep = where_mask(context, contrast.scope, registry).to_numpy()
        frame = frame[keep]
    if contrast.outcome == "continuous" and not frame.empty:
        frame = _outcome_values(contrast, frame, m, source, issues)
    frame = frame.drop_duplicates(subset=["measurement_id", "y"])[CONTRAST_COLUMNS]
    order = contrast.design_field()
    if order is not None:
        column = "time" if contrast.design == "repeated" else "period"
        raw = frame["measurement_id"].map(
            dict(zip(table["measurement_id"], table[order], strict=True))
            if order in table.columns
            else {}
        )
        given = raw.notna() & (raw.astype(str).str.strip() != "")
        if not given.all():
            issues.append(
                issue(
                    "error",
                    "no_order",
                    source,
                    None,
                    order,
                    f"{int((~given).sum())} measurement(s) without a value of '{order}' "
                    f"(the {contrast.design} design needs it)",
                )
            )
        frame = frame.assign(**{column: raw.where(given).astype("string")})[given]
    _check_design(contrast, frame, source, issues)
    for y, label in contrast_labels(contrast).items():
        empty = frame.empty if y is None else not (frame["y"] == y).any()
        if empty:
            issues.append(
                issue("error", "contrast_empty", source, None, None, f"no {label} measurements")
            )
    return frame.reset_index(drop=True)


def contrast_labels(contrast: ContrastConfig) -> dict[Any, str]:
    """Value of ``y`` -> what it is called in messages and summaries."""
    if contrast.outcome == "binary":
        return {1: "case", 0: "control"}
    if contrast.outcome == "multiclass":
        return {name: f"class '{name}'" for name in contrast.classes}
    return {None: "member"}


def _unassigned_mode(spec: QuestionCohorts, config: RunConfig) -> str:
    if spec.unassigned is not None:
        return spec.unassigned
    return config.unassigned if spec.members == "table" else "exclude"


def assign_cohorts(m: Measurements, config: RunConfig, today: date | None = None) -> CohortSet:
    registry = build_registry(config.fields)
    issues: list[Issue] = []
    manual, manual_issues = load_manual_cohorts(config.manual)
    issues.extend(manual_issues)
    parts = []
    for question, spec in config.cohorts.items():
        if spec.members == "all":
            frame = m.table.assign(question=question)
        else:
            frame = _members(m, question)
        # reference samples (QC, blank, room air) are never members (dev log M19 A)
        frame = frame[study_mask(frame).to_numpy()]
        parts.append(
            _assign_question(
                question, spec, frame, manual, registry, _unassigned_mode(spec, config), issues
            )
        )
    assignments = (
        pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ASSIGN_COLUMNS)
    )
    contrasts = {
        c.name: _build_contrast(c, assignments, m, registry, issues) for c in config.contrasts
    }
    issue_frame = pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    cohort_set = CohortSet(
        assignments=assignments,
        contrasts=contrasts,
        definitions={c.name: c for c in config.contrasts},
        issues=issue_frame,
    )
    cohort_set.stard = stard_flow(m, cohort_set)
    return cohort_set


def stard_flow(m: Measurements, cohorts: CohortSet) -> dict[str, Any]:
    """Counts from files found to analysed measurements (STARD 2015 style, no IDs)."""
    files = m.files
    excluded = files[files["status"] != "included"]
    flow: dict[str, Any] = {
        "files_found": len(files),
        "files_excluded": {str(k): int(v) for k, v in excluded["reason"].value_counts().items()},
        "measurements": len(m.table),
        # persons: study samples only (a QC sample's subject_id is not a person)
        "subjects": int(m.table.loc[study_mask(m.table), "subject_id"].nunique())
        if "subject_id" in m.table
        else 0,
    }
    if ROLE_COLUMN in m.table.columns:
        roles = m.table.loc[~study_mask(m.table), ROLE_COLUMN]
        flow["reference_samples"] = {
            str(k): int(v) for k, v in roles.value_counts().sort_index().items()
        }
    if m.table_stats:
        in_scope = set(m.membership["measurement_id"])
        flow["out_of_scope"] = int((~m.table["measurement_id"].isin(in_scope)).sum())
    a = cohorts.assignments
    flow["questions"] = {
        str(q): {str(k): int(v) for k, v in g["status"].value_counts().items()}
        for q, g in a.groupby("question", sort=True)
    }
    flow["contrasts"] = {}
    for name, frame in cohorts.contrasts.items():
        labels = contrast_labels(cohorts.definitions[name])
        flow["contrasts"][name] = {
            "outcome": cohorts.definitions[name].outcome,
            **{
                ("case" if y == 1 else "control" if y == 0 else str(y)): int(
                    (frame["y"] == y).sum()
                )
                for y in labels
                if y is not None
            },
            "measurements": len(frame),
            "subjects": int(frame["subject_id"].nunique()),
        }
    return flow


def contrast_summary(contrast: ContrastConfig, frame: pd.DataFrame) -> dict[str, Any]:
    """Counts of one contrast by outcome and design (aggregates only, no IDs)."""
    out: dict[str, Any] = {
        "outcome": contrast.outcome,
        "role": contrast.role,
        "design": contrast.design,
        "measurements": len(frame),
        "subjects": int(frame["subject_id"].nunique()),
    }
    labels = contrast_labels(contrast)
    if contrast.outcome == "continuous":
        values = pd.to_numeric(frame["y"], errors="coerce")
        out["value"] = contrast.value
        out["value_min"] = float(values.min()) if len(values) else None
        out["value_max"] = float(values.max()) if len(values) else None
    else:
        out["groups"] = {
            str(y if contrast.outcome == "multiclass" else ("case" if y == 1 else "control")): {
                "measurements": int((frame["y"] == y).sum()),
                "subjects": int(frame.loc[frame["y"] == y, "subject_id"].nunique()),
            }
            for y in labels
        }
    if contrast.outcome == "binary":  # the keys every binary consumer reads
        for side in ("case", "control"):
            out[f"{side}_measurements"] = out["groups"][side]["measurements"]
            out[f"{side}_subjects"] = out["groups"][side]["subjects"]
    if contrast.design in ("paired", "crossover") and not frame.empty:
        classes = frame.groupby("subject_id")["y"].nunique()
        out["complete_subjects"] = int((classes == len(labels)).sum())
    if contrast.design == "repeated" and "time" in frame:
        per_time = frame.groupby("time")["subject_id"].nunique()
        out["time_points"] = {
            str(k): int(per_time[k])
            for k in sorted(per_time.index, key=lambda v: level_key(str(v)))
        }
    if contrast.design == "crossover" and "period" in frame:
        out["sequences"] = crossover_sequences(frame)
    return out


def contrast_text(info: dict[str, Any]) -> str:
    """One line of counts of a contrast summary (``contrast_summary``) for logs and CLI."""
    if info.get("outcome", "binary") == "binary":
        return (
            f"case {info['case_measurements']} ({info['case_subjects']} subj.) vs control "
            f"{info['control_measurements']} ({info['control_subjects']} subj.)"
        )
    if info["outcome"] == "multiclass":
        return " vs ".join(
            f"{name} {g['measurements']} ({g['subjects']} subj.)"
            for name, g in info["groups"].items()
        )
    return f"{info['value']}: {info['measurements']} measurements ({info['subjects']} subj.)"
