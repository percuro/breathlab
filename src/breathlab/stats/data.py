"""A data view for statistics on any outcome (dev log M16 part A).

``model.dataset`` builds the two-group data set the models need; statistics steps that
also work for several classes or a continuous value read the features and the groups
directly and build this view: feature rows with the comparison's label (case / control
as 1 / 0, the class name, or the value), the person and the time / period.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from breathlab.features import FeatureSet
from breathlab.ml.data import DatasetError


@dataclass
class ComparisonData:
    X: pd.DataFrame  # rows x features without missing values
    label: pd.Series  # 1 / 0, class name or value; index = X.index
    groups: pd.Series  # person per row
    order: pd.Series | None  # time point / period per row (repeated, crossover)
    rows: pd.DataFrame
    contrast: str
    outcome: str
    design: str
    dropped_features: int = 0


def comparison_data(features: FeatureSet, cohorts: Any, contrast: str) -> ComparisonData:
    """The feature rows of ``contrast`` with their labels. A feature row standing for
    several measurements must carry one label; features with missing values are left
    out (counted)."""
    if contrast not in cohorts.contrasts:
        known = ", ".join(sorted(cohorts.contrasts)) or "none"
        raise DatasetError(f"unknown comparison '{contrast}' (defined: {known})")
    table = cohorts.contrast(contrast)
    definition = cohorts.definitions[contrast]
    label_of: dict[str, set[Any]] = {}
    for m, y in zip(table["measurement_id"], table["y"], strict=True):
        label_of.setdefault(m, set()).add(y)
    order_col = "time" if "time" in table else "period" if "period" in table else None
    order_of = (
        dict(zip(table["measurement_id"], table[order_col], strict=True)) if order_col else {}
    )
    keep, labels, orders, mixed = [], [], [], 0
    for row_id, ids in features.rows["measurement_ids"].items():
        found = set().union(*(label_of.get(m, set()) for m in ids))
        if not found:
            continue
        if len(found) > 1:
            mixed += 1
            continue
        keep.append(row_id)
        labels.append(found.pop())
        orders.append(next((order_of[m] for m in ids if m in order_of), None))
    if mixed:
        raise DatasetError(
            f"{mixed} feature row(s) combine measurements with different labels "
            "(aggregate replicates with the group field in 'by')"
        )
    if not keep:
        raise DatasetError(f"no feature row belongs to comparison '{contrast}'")
    X = features.X.loc[keep]
    complete = X.columns[X.notna().all()]
    rows = features.rows.loc[keep]
    if "subject_id" not in rows:
        raise DatasetError("feature rows have no subject_id")
    return ComparisonData(
        X=X[complete].astype(float),
        label=pd.Series(labels, index=X.index, name="label"),
        groups=rows["subject_id"].astype(str).rename("group"),
        order=pd.Series(orders, index=X.index, name="order").astype("string")
        if order_col
        else None,
        rows=rows,
        contrast=contrast,
        outcome=definition.outcome,
        design=definition.design,
        dropped_features=int(X.shape[1] - len(complete)),
    )
