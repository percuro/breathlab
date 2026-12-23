"""Balance of the compared groups over technical fields (dev log M16 part D).

A device, batch or site used mostly by one group mixes its effect with the group's;
when every level holds one group only, nothing can separate them. Correcting the field
first and testing afterwards exaggerates the confidence in unbalanced designs - group
and field are estimated together instead (Nygaard et al. 2016).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from breathlab.stats.tests import chi2_valid, cramers_v

TECHNICAL_FIELDS = ("device_id", "firmware", "batch", "site", "sample_type", "polarity")
LABELS = {1: "case", 0: "control"}


def balance_rows(
    contrast: pd.DataFrame,
    table: pd.DataFrame,
    fields: list[str],
    within_person: bool = False,
    group_names: dict[Any, str] | None = None,
) -> list[dict[str, Any]]:
    """One row per field: counts per group and level, Cramér's V, a test and the
    confounding flags. ``contrast``: the comparison's table (measurement_id, subject_id,
    y); ``table``: the measurement table with the fields. Fields with fewer than two
    levels among the compared measurements are left out."""
    names = group_names or LABELS
    rows = []
    for field in fields:
        if field not in table.columns:
            continue
        values = dict(zip(table["measurement_id"], table[field], strict=True))
        frame = contrast.assign(level=contrast["measurement_id"].map(values)).dropna(
            subset=["level"]
        )
        frame = frame.assign(level=frame["level"].astype(str))
        if frame["level"].nunique() < 2 or frame["y"].nunique() < 2:
            continue
        unit = ["measurement_id"] if within_person else ["subject_id"]
        counted = frame.drop_duplicates(subset=[*unit, "y", "level"])
        crosstab = pd.crosstab(counted["level"], counted["y"])
        order = [y for y in names if y in crosstab.columns]  # case before control
        crosstab = crosstab[order + [y for y in crosstab.columns if y not in order]]
        single = int((crosstab.gt(0).sum(axis=1) == 1).sum())
        observed = crosstab.to_numpy()
        if observed.shape == (2, 2):
            test, p = "Fisher exact", float(stats.fisher_exact(observed).pvalue)
        elif chi2_valid(observed):
            test, p = "chi-squared", float(stats.chi2_contingency(observed)[1])
        else:
            test, p = "not tested (too sparse for chi-squared)", np.nan
        counts = "; ".join(
            f"{level}: "
            + ", ".join(
                f"{names.get(y, y)} {int(crosstab.loc[level, y])}" for y in crosstab.columns
            )
            for level in crosstab.index
        )
        rows.append(
            {
                "field": field,
                "levels": int(crosstab.shape[0]),
                "counts": counts,
                "cramers_v": cramers_v(observed),
                "test": test,
                "p": p,
                "levels_with_one_group": single,
                "fully_confounded": bool(single == crosstab.shape[0]),
            }
        )
    return rows


def balance_note(rows: list[dict[str, Any]], within_person: bool) -> str:
    unit = "measurement occasions" if within_person else "persons"
    confounded = [r["field"] for r in rows if r["fully_confounded"]]
    note = (
        f"Counts of {unit} per group and level (a person measured on several levels counts "
        "in each); Cramér's V from 0 (balanced) to 1. "
    )
    if confounded:
        note += (
            f"Fully confounded: {', '.join(confounded)} - every level holds one group only, "
            "so no analysis can separate the group from it. "
        )
    return note + (
        "An unbalanced field is estimated together with the group (explain.adjusted with "
        "the field as covariate), not corrected first: correcting first exaggerates the "
        "confidence in the group difference (Nygaard et al. 2016)."
    )
