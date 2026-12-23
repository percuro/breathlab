"""The modelling data set of one contrast: features, labels and CV groups."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from breathlab.features import OCCASION, FeatureSet


def occasion_units(rows: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Measurement occasion of every row: rows equal in the occasion fields (person,
    timepoint, sample type, modality, device - those present) and in the label are technical
    replicates of one occasion. The label is part of the key, so the two conditions of a
    paired design never merge even without a timepoint field."""
    keys = [c for c in OCCASION if c in rows.columns]
    parts = rows[keys].astype("string").fillna("") if keys else pd.DataFrame(index=rows.index)
    parts = parts.assign(_label=y.astype(str).to_numpy())
    return parts.agg("\x1f".join, axis=1).to_numpy()


class DatasetError(Exception):
    """The data set cannot be built (message holds counts only)."""


@dataclass
class ModelData:
    X: pd.DataFrame  # rows x features (complete, float)
    y: pd.Series  # 1 = case, 0 = control; index = X.index
    groups: pd.Series  # CV groups (subject_id); index = X.index
    rows: pd.DataFrame  # row metadata (covariates for describe steps)
    info: pd.DataFrame  # feature metadata
    contrast: str
    design: str  # independent | paired | repeated | crossover (ContrastConfig.design)
    role: str  # headline | negative_control | descriptive
    history: list[str] = field(default_factory=list)
    fitted: dict[str, dict[str, Any]] = field(default_factory=dict)  # see FeatureSet.fitted
    outcome: str = "binary"  # binary | multiclass (M17 part D)
    classes: list[str] | None = None  # names of the codes 0..K-1 (several classes)

    def __setstate__(self, state: dict[str, Any]) -> None:
        state.setdefault("fitted", {})  # data sets cached before 'fitted' existed
        state.setdefault("outcome", "binary")
        state.setdefault("classes", None)
        self.__dict__.update(state)

    def without_missing(self) -> tuple[ModelData, int]:
        """The data set with only the features without missing values, and how many
        were left out (the same object when none is missing)."""
        complete = self.X.columns[self.X.notna().all()]
        dropped = self.X.shape[1] - len(complete)
        if not dropped:
            return self, 0
        # may leave no feature: steps that need features then say so themselves
        return (
            replace(self, X=self.X[complete], info=self.info.loc[list(complete)]),
            dropped,
        )

    def summary(self) -> dict[str, Any]:
        per_subject = self.groups.value_counts()
        if self.outcome == "continuous":
            values = self.y.astype(float)
            return {
                "contrast": self.contrast,
                "outcome": self.outcome,
                "design": self.design,
                "role": self.role,
                "rows": len(self.X),
                "features": self.X.shape[1],
                "subjects": int(self.groups.nunique()),
                "value_mean": float(values.mean()),
                "value_sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
                "value_min": float(values.min()),
                "value_max": float(values.max()),
                "max_rows_per_subject": int(per_subject.max()) if len(per_subject) else 0,
            }
        if self.outcome == "multiclass":
            return {
                "contrast": self.contrast,
                "outcome": self.outcome,
                "design": self.design,
                "role": self.role,
                "rows": len(self.X),
                "features": self.X.shape[1],
                "classes": {
                    name: {
                        "rows": int((self.y == code).sum()),
                        "subjects": int(self.groups[self.y == code].nunique()),
                    }
                    for code, name in enumerate(self.classes or [])
                },
                "max_rows_per_subject": int(per_subject.max()) if len(per_subject) else 0,
            }
        return {
            "contrast": self.contrast,
            "design": self.design,
            "role": self.role,
            "rows": len(self.X),
            "features": self.X.shape[1],
            "case_rows": int((self.y == 1).sum()),
            "control_rows": int((self.y == 0).sum()),
            "case_subjects": int(self.groups[self.y == 1].nunique()),
            "control_subjects": int(self.groups[self.y == 0].nunique()),
            "max_rows_per_subject": int(per_subject.max()) if len(per_subject) else 0,
        }


def build_model_data(
    features: FeatureSet, cohorts: Any, contrast: str, missing: str = "error"
) -> tuple[ModelData, dict[str, int]]:
    """Attach the labels of ``contrast`` to the feature rows.

    A feature row may stand for several measurements (aggregated replicates); all
    of them that belong to the contrast must carry the same label, otherwise the
    row would mix case and control.
    """
    if contrast not in cohorts.contrasts:
        known = ", ".join(sorted(cohorts.contrasts)) or "none"
        raise DatasetError(f"unknown contrast '{contrast}' (defined: {known})")
    table = cohorts.contrast(contrast)
    definition = cohorts.definitions[contrast]
    continuous = definition.outcome == "continuous"
    classes = list(definition.classes) if definition.outcome == "multiclass" else None
    codes = {name: code for code, name in enumerate(classes or [])}
    label_of = {
        m: (codes[y] if classes else y)
        for m, y in zip(table["measurement_id"], table["y"], strict=True)
    }
    y_values, keep, mixed, partial = [], [], 0, 0
    for row_id, ids in features.rows["measurement_ids"].items():
        labels = {label_of[m] for m in ids if m in label_of}
        if not labels:
            continue
        if len(labels) > 1:
            mixed += 1
            continue
        if any(m not in label_of for m in ids):
            partial += 1
        keep.append(row_id)
        value = labels.pop()
        y_values.append(float(value) if continuous else int(value))
    if mixed:
        raise DatasetError(
            f"{mixed} feature row(s) combine measurements with different labels or values "
            "(aggregate replicates with the contrast field in 'by')"
        )
    counts = {"rows_in": len(features.X), "rows_used": len(keep), "partial_rows": partial}
    if not keep:
        raise DatasetError("no feature row belongs to the contrast")
    X = features.X.loc[keep]
    n_missing = int(X.isna().sum().sum())
    if n_missing:
        if missing == "drop_features":
            X = X.loc[:, X.notna().all()]
        elif missing == "drop_rows":
            X = X[X.notna().all(axis=1)]
        elif missing == "keep":  # imputed inside the CV (model.impute_knn)
            X = X.loc[:, X.notna().any()]  # a feature never observed cannot be imputed
            counts["features_never_observed"] = int(features.X.shape[1] - X.shape[1])
        else:
            raise DatasetError(
                f"{n_missing} missing feature values (set 'missing: keep' and impute them "
                "in the CV with model.impute_knn, or 'drop_rows' / 'drop_features')"
            )
    y = pd.Series(y_values, index=keep, name="y").loc[X.index]
    rows = features.rows.loc[X.index]
    if "subject_id" not in rows:
        raise DatasetError("feature rows have no subject_id (needed as CV group)")
    groups = rows["subject_id"].astype(str).rename("group")
    if y.nunique() < 2:
        raise DatasetError("the contrast has only one class among the feature rows")
    if classes and y.nunique() < len(classes):
        missing = [c for c in classes if codes[c] not in set(y)]
        raise DatasetError(f"class(es) without feature rows: {', '.join(missing)}")
    counts["missing_values"] = n_missing
    data = ModelData(
        X=X.astype(float),
        y=y,
        groups=groups,
        rows=rows,
        info=features.info.loc[list(X.columns)],
        contrast=contrast,
        design=definition.design,
        role=definition.role,
        history=[*features.history, f"model.dataset: contrast {contrast}"],
        fitted=dict(features.fitted),
        outcome=definition.outcome,
        classes=classes,
    )
    return data, counts


@dataclass
class CohortData:
    """Feature rows of several cohorts of one research question (three or more groups;
    describe / explain steps only - never a model input)."""

    X: pd.DataFrame
    cohort: pd.Series  # cohort name per row; index = X.index
    groups: pd.Series  # subject per row
    rows: pd.DataFrame
    question: str
    dropped_features: int = 0  # features with missing values (left out)

    def persons_in_several_cohorts(self) -> int:
        return int((self.cohort.groupby(self.groups).nunique() > 1).sum())


def build_cohort_data(
    features: FeatureSet, cohorts: Any, question: str | None, names: list[str] | None
) -> CohortData:
    """Attach the cohort of ``question`` to the feature rows (assigned members only)."""
    assigned = cohorts.assignments[cohorts.assignments["status"] == "assigned"]
    questions = sorted(assigned["question"].astype(str).unique())
    if question is None:
        if len(questions) != 1:
            raise DatasetError(
                f"{len(questions)} research questions have cohorts; set 'question' "
                f"(one of {', '.join(questions) or 'none'})"
            )
        question = questions[0]
    members = assigned[assigned["question"].astype(str) == question]
    available = sorted(members["cohort"].astype(str).unique())
    names = list(names or available)
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise DatasetError(
            f"unknown cohort(s) of question {question}: {', '.join(unknown)} "
            f"(defined: {', '.join(available) or 'none'})"
        )
    if len(names) < 2:
        raise DatasetError(f"question {question} needs at least two cohorts to compare")
    members = members[members["cohort"].astype(str).isin(names)]
    cohort_of = dict(zip(members["measurement_id"], members["cohort"].astype(str), strict=True))
    keep, labels, mixed = [], [], 0
    for row_id, ids in features.rows["measurement_ids"].items():
        found = {cohort_of[m] for m in ids if m in cohort_of}
        if len(found) > 1:
            mixed += 1
        elif found:
            keep.append(row_id)
            labels.append(found.pop())
    if mixed:
        raise DatasetError(
            f"{mixed} feature row(s) combine measurements of different cohorts "
            "(aggregate replicates with the cohort field in 'by')"
        )
    if not keep:
        raise DatasetError(f"no feature row belongs to the cohorts of question {question}")
    X = features.X.loc[keep]
    complete = X.columns[X.notna().all()]
    rows = features.rows.loc[keep]
    if "subject_id" not in rows:
        raise DatasetError("feature rows have no subject_id")
    return CohortData(
        X=X[complete].astype(float),
        cohort=pd.Series(labels, index=X.index, name="cohort"),
        groups=rows["subject_id"].astype(str).rename("group"),
        rows=rows,
        question=question,
        dropped_features=int(X.shape[1] - len(complete)),
    )
