"""Sample roles: study samples and reference samples (dev log M19 part A).

A reference sample (pooled QC sample, blank, room air) is measured with the study but
is not a member of the study population: it never joins a research question, and no
step fits a statistic of the study population on it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pandas as pd

from breathlab.config.models import SamplesConfig
from breathlab.features import ROLE_COLUMN, STUDY
from breathlab.metadata.fields import build_registry, normalise
from breathlab.metadata.measurements import Measurements


def _key(value: Any) -> str | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return str(value).strip().lower()


def sample_roles(table: pd.DataFrame, samples: SamplesConfig, fields: Any) -> pd.Series:
    """The role of every row of a measurement table (``study`` when the field is
    absent, empty or holds a value of no reference role)."""
    roles = pd.Series(STUDY, index=table.index, dtype=object)
    if samples.field not in table.columns:
        return roles
    registry = build_registry(fields)
    fld = registry.get(samples.field)
    lookup: dict[str, str] = {}
    for role, values in samples.roles.items():
        for value in values:
            normalised = normalise(fld, value).value if fld is not None else None
            for key in (_key(value), _key(normalised)):
                if key is not None:
                    lookup[key] = role
    keys = table[samples.field].map(_key)
    found = keys.map(lambda k: lookup.get(k) if k is not None else None)
    return roles.where(found.isna(), found)


def add_sample_roles(
    m: Measurements, samples: SamplesConfig, fields: Any
) -> tuple[Measurements, dict[str, int]]:
    """Measurements with the column ``sample_role`` when any reference sample exists
    (absent column = every measurement is a study sample); counts per role."""
    if m.table.empty:
        return m, {}
    roles = sample_roles(m.table, samples, fields)
    counts = {str(k): int(v) for k, v in roles.value_counts().sort_index().items()}
    if (roles == STUDY).all():
        return m, counts
    table = m.table.copy()
    table[ROLE_COLUMN] = roles.to_numpy()
    return replace(m, table=table), counts


def role_counts(table: pd.DataFrame) -> dict[str, int]:
    """Measurements per sample role (all study samples when the column is absent)."""
    if ROLE_COLUMN not in table.columns:
        return {STUDY: len(table)} if len(table) else {}
    return {str(k): int(v) for k, v in table[ROLE_COLUMN].value_counts().sort_index().items()}
