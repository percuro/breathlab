"""Keep one part of a dataset split into development and validation (dev log M10).

The development part is given by one rule on a measurement field (a date / number
bound, a list of values) or by folders; the validation part is the rest. The unit is
the person: nobody is in both parts, so the validation persons are always new.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import pandas as pd

from breathlab.cohort.assign import folder_mask, where_mask
from breathlab.config.models import SplitConfig
from breathlab.features import study_mask
from breathlab.metadata.fields import build_registry
from breathlab.metadata.measurements import Measurements


class SplitError(Exception):
    """The split cannot be applied (message holds counts only)."""


def _development(
    table: pd.DataFrame, split: SplitConfig, fields: Any
) -> tuple[pd.Series, pd.Series]:
    """(known, development) per measurement: ``known`` = the rule can be decided."""
    if split.folders:
        known = table["path"].notna() if "path" in table else pd.Series(False, index=table.index)
        return known, folder_mask(table, list(split.folders))
    assert split.field is not None
    if split.field not in table.columns:
        raise SplitError(f"split field '{split.field}' is not a measurement field")
    raw = table[split.field]
    if split.before is not None:
        if isinstance(split.before, date):
            values = pd.to_datetime(raw, errors="coerce")
            if getattr(values.dt, "tz", None) is not None:
                values = values.dt.tz_localize(None)
            limit: Any = pd.Timestamp(split.before)
        else:
            values, limit = pd.to_numeric(raw, errors="coerce"), float(split.before)
        known = values.notna()
        return known, known & (values < limit)
    known = raw.notna()
    develop = where_mask(table, {split.field: list(split.values)}, build_registry(fields))
    return known, known & develop


def apply_split(
    m: Measurements, split: SplitConfig, fields: Any
) -> tuple[Measurements, dict[str, Any]]:
    """The measurements of ``split.part`` and the counts of the split (no IDs)."""
    table = m.table
    known, develop = _development(table, split, fields)
    validate = known & ~develop
    # reference samples (QC, blank, room air) follow the rule but are not persons
    subjects = table["subject_id"].astype("string").where(study_mask(table).to_numpy())
    in_dev = set(subjects[develop].dropna())
    in_val = set(subjects[validate].dropna())
    mixed = in_dev & in_val
    if mixed and split.mixed == "error":
        raise SplitError(
            f"{len(mixed)} person(s) have measurements in both parts of the split; set "
            "split.mixed to 'exclude' (leave them out) or 'develop' (development only)"
        )
    is_mixed = subjects.isin(mixed).fillna(False)
    if split.mixed == "exclude":
        develop &= ~is_mixed
    validate &= ~is_mixed  # 'exclude' and 'develop': never in the validation part
    keep = develop if split.part == "develop" else validate
    counts = {
        "part": split.part,
        "develop_measurements": int(develop.sum()),
        "validate_measurements": int(validate.sum()),
        "undecided_measurements": int((~known).sum()),
        "develop_persons": int(subjects[develop].nunique()),
        "validate_persons": int(subjects[validate].nunique()),
        "persons_in_both": len(mixed),
        "mixed": split.mixed,
    }
    if not keep.any():
        raise SplitError(f"the {split.part} part of the split has no measurement")
    ids = set(table.loc[keep, "measurement_id"])
    out = replace(
        m,
        table=table[keep].reset_index(drop=True),
        provenance=m.provenance[m.provenance["measurement_id"].isin(ids)].reset_index(drop=True),
        membership=m.membership[m.membership["measurement_id"].isin(ids)].reset_index(drop=True),
    )
    return out, counts


def describe_split(split: dict[str, Any]) -> str:
    """One line for the report, from the split section (JSON form)."""
    if split.get("folders"):
        rule = f"files in {len(split['folders'])} folder(s)"
    elif split.get("before") is not None:
        rule = f"{split['field']} before {split['before']}"
    else:
        rule = f"{split['field']} in {', '.join(map(str, split['values']))}"
    text = f"development = {rule}, validation = the rest (persons in both: {split['mixed']})"
    return text + (f"; {split['description']}" if split.get("description") else "")
