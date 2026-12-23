"""Feature sets: the matrix plus what each row and each column stands for."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

# measurement-table columns that never travel with the features (paths, file names)
_DROP_FROM_ROWS = (
    "path",
    "file",
    "sha256",
    "size",
    "layout",
    "reader",
    "source",
    "table_sample",  # the sample's name inside a feature table
)
# row metadata of one sampling occasion: rows equal on these (present) columns are
# replicates of each other (features.aggregate, qc.replicates). The device belongs to
# it: replicates are repeated under repeatability conditions, which include the same
# measuring system (VIM, JCGM 200:2012, 2.20; dev log U9 B)
OCCASION = ("subject_id", "timepoint", "sample_type", "modality", "device_id")
# sample role per row (dev log M19 part A); the column exists only when the data hold
# reference samples, so an absent column means every row is a study sample
ROLE_COLUMN = "sample_role"
STUDY = "study"


def study_mask(rows: pd.DataFrame) -> pd.Series:
    """True for the rows of study samples (False for QC, blank and room-air rows)."""
    if ROLE_COLUMN not in rows.columns:
        return pd.Series(True, index=rows.index)
    return (rows[ROLE_COLUMN].astype("string").fillna(STUDY) == STUDY).astype(bool)


def mixed_occasions(rows: pd.DataFrame, by: list[str]) -> tuple[int, int]:
    """(occasions in which one replicate label occurs more than once, all occasions) of
    the study rows. A label twice in one occasion means the ``by`` fields do not tell
    the occasions apart, e.g. two sample types, devices or sites of one person without a
    field that separates them: replicate steps would then mix different measurements."""
    if "replicate" not in rows.columns:
        return 0, 0
    keys = [c for c in by if c in rows.columns]
    rows = rows[study_mask(rows).to_numpy() & rows["replicate"].notna().to_numpy()]
    if rows.empty:
        return 0, 0
    occasion = rows[keys].astype("string").fillna("").agg("\x1f".join, axis=1)
    counts = pd.crosstab(occasion, rows["replicate"].astype("string"))
    return int((counts > 1).any(axis=1).sum()), len(counts)


def mixed_occasions_message(step: str, mixed: int, total: int, by: list[str]) -> str:
    """Counts-only explanation of :func:`mixed_occasions` for errors and notes."""
    return (
        f"{step}: in {mixed} of {total} occasions a replicate label occurs more than "
        f"once, so the fields {'+'.join(by)} do not tell the occasions apart (e.g. two "
        "sample types, devices or sites of the same person). Give the measurements a field "
        "that separates them (card Comparison, or a folder level named device_id or "
        "sample_type in the card Files) or set 'by'."
    )


@dataclass
class FeatureSet:
    """``X``: rows x features (float). ``rows``: one row per ``X`` row (same index) with
    ``subject_id`` (CV group), ``measurement_ids`` (tuple) and metadata. ``info``: one row
    per feature (e.g. m/z, sensor). ``history``: processing steps, for the report."""

    X: pd.DataFrame
    rows: pd.DataFrame
    info: pd.DataFrame
    history: list[str] = field(default_factory=list)
    # MS only: background-region values aligned with X, consumed by ms.background
    background: pd.DataFrame | None = None
    # state learnt by label-free global steps (node id -> state), so that a frozen model
    # applies it to new data instead of refitting it (dev log M10)
    fitted: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __setstate__(self, state: dict[str, Any]) -> None:
        # feature sets cached before 'fitted' existed
        state.setdefault("fitted", {})
        self.__dict__.update(state)

    def __post_init__(self) -> None:
        if not self.X.index.equals(self.rows.index):
            raise ValueError("feature rows and row metadata are not aligned")
        if self.background is not None and not (
            self.background.index.equals(self.X.index)
            and self.background.columns.equals(self.X.columns)
        ):
            raise ValueError("background is not aligned with the features")
        missing = [c for c in self.X.columns if c not in self.info.index]
        if missing:
            raise ValueError(f"{len(missing)} feature(s) without feature info")

    @property
    def shape(self) -> tuple[int, int]:
        return self.X.shape  # type: ignore[return-value]

    def with_X(
        self,
        X: pd.DataFrame,
        note: str,
        info: pd.DataFrame | None = None,
        keep_background: bool = False,
        fitted: dict[str, Any] | None = None,
    ) -> FeatureSet:
        """New feature set with transformed values / selected columns, same rows.
        ``keep_background`` only for row/column selections that leave values unchanged;
        ``fitted``: state of the calling global step, recorded under its node id."""
        rows = self.rows.loc[X.index]
        new_info = (info if info is not None else self.info).loc[list(X.columns)]
        background = None
        if keep_background and self.background is not None:
            background = self.background.loc[X.index, X.columns]
        states = {**self.fitted, **(fitted or {})}
        return FeatureSet(X, rows, new_info, [*self.history, note], background, states)


def rows_from_measurements(table: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """Row metadata for un-aggregated features: one measurement per row."""
    rows = table.set_index("measurement_id").loc[ids]
    rows = rows.drop(columns=[c for c in _DROP_FROM_ROWS if c in rows.columns])
    rows.insert(0, "measurement_ids", [(i,) for i in ids])
    rows.insert(1, "n_measurements", 1)
    rows.index.name = "row_id"
    return rows
