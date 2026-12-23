"""Data health before analysis (docs/CONCEPT.md §5.5, U3): how the compared groups are
spread over devices, measurement months and recording lengths, whether one of these
alone separates the groups, and how precise an AUC can be with these group sizes.

Descriptive only (it uses the group labels): the result is shown and reported, it
never feeds a model. Counts only, no IDs. Sentences are ``(template, params)`` pairs
like in ``report/summary.py`` (English templates, translated by the UI).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from breathlab.stats.samplesize import auc_half_width

# A descriptor whose separation (max(AUC, 1 - AUC)) exceeds this is flagged; a
# heuristic, no external source. Descriptive: it marks where to look, it is not a test.
SEPARATION_FLAG = 0.6
# AUC values the precision helper shows (assumed true AUCs, not results)
ASSUMED_AUCS = (0.7, 0.8, 0.9)
EPOCH = pd.Timestamp("2000-01-01")  # origin of measurement days (any fixed date works)

WARN_DEVICE = (
    "The device alone separates {case} from {control} (separation {value}): the model "
    "may learn the device instead of the breath."
)
WARN_DATE = (
    "The measurement date alone separates {case} from {control} (separation {value}): "
    "groups measured at different times can differ for reasons other than breath."
)
WARN_LENGTH = (
    "The recording length alone separates {case} from {control} (separation {value}): "
    "different recording protocols per group can explain a result."
)
PRECISION = "With {a} and {b} persons, an AUC of {auc} would have a 95 % CI of about {lo} to {hi}."
TEMPLATES = (WARN_DEVICE, WARN_DATE, WARN_LENGTH, PRECISION)
_WARN = {"device": WARN_DEVICE, "date": WARN_DATE, "length": WARN_LENGTH}


def separation(y: np.ndarray, value: np.ndarray) -> float | None:
    """max(AUC, 1 - AUC) of one descriptor for the two groups; None when undefined."""
    keep = ~pd.isna(value)
    y, value = np.asarray(y)[keep], np.asarray(value, dtype=float)[keep]
    if len(np.unique(y)) < 2 or len(np.unique(value)) < 2:
        return None if len(np.unique(y)) < 2 else 0.5
    auc = float(roc_auc_score(y, value))
    return max(auc, 1 - auc)


def auc_ci(auc: float, n_case: int, n_control: int) -> tuple[float, float]:
    """Approximate 95 % CI of an AUC with these group sizes (Hanley & McNeil 1982),
    for one measurement per person."""
    half = auc_half_width(auc, n_case, n_control)
    return max(0.0, auc - half), min(1.0, auc + half)


def precision(n_case: int, n_control: int) -> list[tuple[str, dict[str, str]]]:
    """What precision the group sizes allow, for a few assumed AUCs."""
    if n_case < 2 or n_control < 2:
        return []
    out = []
    for auc in ASSUMED_AUCS:
        lo, hi = auc_ci(auc, n_case, n_control)
        params = {"a": str(n_case), "b": str(n_control), "auc": f"{auc:.2f}"}
        out.append((PRECISION, {**params, "lo": f"{lo:.2f}", "hi": f"{hi:.2f}"}))
    return out


def warnings_for(
    found: dict[str, float], names: tuple[str, str]
) -> list[tuple[str, dict[str, str]]]:
    """One warning per descriptor that alone separates the groups (> SEPARATION_FLAG)."""
    params = {"case": names[0], "control": names[1]}
    return [
        (_WARN[key], {**params, "value": f"{value:.2f}"})
        for key, value in found.items()
        if value > SEPARATION_FLAG
    ]


def measurement_day(values: pd.Series) -> pd.Series:
    """Whole days since 2000-01-01 of each acquisition time (NaN when missing); only
    differences between days matter."""
    return (pd.to_datetime(values, errors="coerce") - EPOCH).dt.days


def most_frequent(values: pd.Series) -> str | None:
    """Most frequent non-missing value as text (None when all are missing)."""
    return values.dropna().astype(str).mode().iloc[0] if values.notna().any() else None


def per_person(frame: pd.DataFrame, values: Sequence[str] = ()) -> pd.DataFrame:
    """One row per person from a frame with ``subject_id``, ``y`` and optionally ``day``
    and ``device``: group, mean measurement day, most frequent device and the mean of
    each column in ``values`` (rows of one person are not independent)."""
    by = frame.groupby("subject_id")
    rows = {"y": by["y"].first()}
    if "day" in frame and frame["day"].notna().any():
        rows["day"] = by["day"].mean()
    if "device" in frame and frame["device"].notna().any():
        rows["device"] = by["device"].agg(most_frequent)
    rows |= {column: by[column].mean() for column in values}
    return pd.DataFrame(rows)


def _crosstab(frame: pd.DataFrame, column: str, unit: str) -> list[dict[str, Any]]:
    """Counts per value of ``column`` and group (persons or measurements)."""
    if column not in frame or frame[column].isna().all():
        return []
    sub = frame.dropna(subset=[column])
    count = (lambda g: g["subject_id"].nunique()) if unit == "persons" else len
    out = []
    for value, group in sub.groupby(sub[column].astype(str), sort=True):
        out.append(
            {
                "value": value,
                "case": int(count(group[group["y"] == 1])),
                "control": int(count(group[group["y"] == 0])),
            }
        )
    return out


def length_separation(case: Counter[int], control: Counter[int]) -> float | None:
    """Separation of the recording lengths (seconds per measurement) of two groups."""
    values = [*case.elements(), *control.elements()]
    y = [1] * sum(case.values()) + [0] * sum(control.values())
    return separation(np.array(y), np.array(values, dtype=float)) if values else None


def data_health(
    table: pd.DataFrame,
    contrast: pd.DataFrame,
    names: tuple[str, str] = ("case", "control"),
    lengths: tuple[Counter[int], Counter[int]] | None = None,
) -> dict[str, Any]:
    """Health of one comparison: ``table`` = measurement table, ``contrast`` = its contrast
    frame (measurement_id, subject_id, y); ``lengths`` = recording seconds per group."""
    columns = [c for c in ("measurement_id", "device_id", "acquired_at") if c in table]
    frame = contrast[["measurement_id", "subject_id", "y"]].merge(
        table[columns], on="measurement_id", how="left"
    )
    if "acquired_at" in frame:
        frame["month"] = pd.to_datetime(frame["acquired_at"], errors="coerce").dt.strftime("%Y-%m")
        frame["day"] = measurement_day(frame["acquired_at"])
    if "device_id" in frame:
        frame["device"] = frame["device_id"]
    persons = per_person(frame)
    n_case, n_control = int((persons["y"] == 1).sum()), int((persons["y"] == 0).sum())
    descriptors: dict[str, float | None] = {}
    if "device" in persons:
        # each person scored by the case share of its device (in-sample, descriptive);
        # a device with one person says nothing about the groups and is left out
        by_device = persons.groupby("device")["y"]
        share = by_device.transform("mean").where(by_device.transform("count") > 1)
        descriptors["device"] = separation(persons["y"].to_numpy(), share.to_numpy())
    if "day" in persons:
        descriptors["date"] = separation(persons["y"].to_numpy(), persons["day"].to_numpy())
    if lengths is not None:
        descriptors["length"] = length_separation(*lengths)
    return {
        "persons": {"case": n_case, "control": n_control},
        "measurements": {
            "case": int((frame["y"] == 1).sum()),
            "control": int((frame["y"] == 0).sum()),
        },
        "devices": _crosstab(frame, "device_id", "persons"),
        "months": _crosstab(frame, "month", "measurements") if "month" in frame else [],
        "separation": (found := {k: v for k, v in descriptors.items() if v is not None}),
        "warnings": warnings_for(found, names),
        "precision": precision(n_case, n_control),
    }
