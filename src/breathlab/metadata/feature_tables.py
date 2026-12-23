"""Feature tables: one file that holds ready features of many samples (dev log M13).

Peak or concentration tables from other software (CSV / TSV / XLSX with samples as rows
or as columns, mzTab-M, mwTab). Read once into samples x features; nothing is repaired:
a sample or feature name that occurs twice and a non-numeric value stop the import with
counts, never names or values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from breathlab.io.text import decode
from breathlab.metadata.tables import read_raw

_ABUNDANCE = re.compile(r"^abundance_assay\[(\d+)\]$")
_ASSAY = re.compile(r"^assay\[(\d+)\]$")
_MZTAB_MISSING = {"null", "NaN", "nan", ""}


class FeatureTableError(Exception):
    """The table cannot be used (message holds counts and column roles only)."""


@dataclass
class FeatureTable:
    values: pd.DataFrame  # index: sample names, columns: feature names, floats
    info: pd.DataFrame  # one row per feature: its annotation columns (may be empty)


def table_kind(cfg: Any) -> str:
    """csv | xlsx | mztab | mwtab (``format: auto`` goes by the file extension)."""
    if cfg.format != "auto":
        return str(cfg.format)
    suffix = cfg.path.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        return "xlsx"
    if suffix == ".mztab":
        return "mztab"
    return "csv"


def _numbers(frame: pd.DataFrame, decimal: str, what: str) -> pd.DataFrame:
    """Cells as floats; a cell that is neither missing nor a number stops the import."""
    text = frame.astype("string").apply(lambda column: column.str.strip())
    if decimal == ",":
        text = text.apply(lambda column: column.str.replace(",", ".", regex=False))
    numeric = text.apply(pd.to_numeric, errors="coerce")
    bad = int((numeric.isna() & text.notna() & (text != "")).sum().sum())
    if bad:
        raise FeatureTableError(f"{bad} value(s) in {what} are not numbers")
    return numeric.astype(float)


def _is_numeric(column: pd.Series, decimal: str) -> bool:
    text = column.astype("string").str.strip()
    if decimal == ",":
        text = text.str.replace(",", ".", regex=False)
    filled = text[text.notna() & (text != "")]
    return bool(len(filled)) and bool(pd.to_numeric(filled, errors="coerce").notna().all())


def _unique(names: pd.Series, what: str) -> list[str]:
    names = names.astype("string").str.strip()
    missing = int((names.isna() | (names == "")).sum())
    if missing:
        raise FeatureTableError(f"{missing} row(s) without a {what} name")
    repeated = int(names.duplicated(keep=False).sum())
    if repeated:
        raise FeatureTableError(
            f"{repeated} rows share their {what} name with another row - nothing is averaged; "
            "make the names unique"
        )
    return [str(n) for n in names]


def _column(frame: pd.DataFrame, name: str | None, what: str) -> str:
    if name is None:
        return str(frame.columns[0])
    if name not in frame.columns:
        raise FeatureTableError(f"the {what} column named in the config is not in the table")
    return name


def _from_frame(frame: pd.DataFrame, cfg: Any) -> FeatureTable:
    """A plain table with samples as rows or as columns."""
    if frame.empty or frame.shape[1] < 2:
        raise FeatureTableError("the table has no rows or fewer than two columns")
    frame = frame.rename(columns=lambda c: str(c).strip())
    if frame.columns.duplicated().any():
        raise FeatureTableError(f"{int(frame.columns.duplicated().sum())} column name(s) repeat")
    excluded = set(cfg.exclude)
    if cfg.orientation == "rows":
        sample_column = _column(frame, cfg.sample_id, "sample")
        samples = _unique(frame[sample_column], "sample")
        if cfg.features:
            missing = [c for c in cfg.features if c not in frame.columns]
            if missing:
                raise FeatureTableError(f"{len(missing)} feature column(s) are not in the table")
            feature_columns = list(cfg.features)
        else:
            feature_columns = [
                c
                for c in frame.columns
                if c != sample_column and c not in excluded and _is_numeric(frame[c], cfg.decimal)
            ]
        if not feature_columns:
            raise FeatureTableError("no numeric feature column found")
        values = _numbers(frame[feature_columns], cfg.decimal, "the feature columns")
        values.index = pd.Index(samples)
        return FeatureTable(values, pd.DataFrame(index=pd.Index(feature_columns)))
    feature_column = _column(frame, cfg.feature_id, "feature")
    features = _unique(frame[feature_column], "feature")
    sample_columns = [
        c
        for c in frame.columns
        if c != feature_column and c not in excluded and _is_numeric(frame[c], cfg.decimal)
    ]
    if not sample_columns:
        raise FeatureTableError("no numeric sample column found")
    values = _numbers(frame[sample_columns], cfg.decimal, "the sample columns").T
    values.columns = pd.Index(features)
    annotations = [c for c in frame.columns if c != feature_column and c not in sample_columns]
    info = frame[annotations].copy()
    info.index = pd.Index(features)
    return FeatureTable(values, info)


def _read_mztab(cfg: Any) -> FeatureTable:
    """The small-molecule table (SML) of an mzTab-M file: one row per feature, one
    ``abundance_assay[n]`` column per assay; assay names from the metadata section."""
    assays: dict[str, str] = {}
    header: list[str] | None = None
    rows: list[list[str]] = []
    for line in decode(cfg.path.read_bytes()).splitlines():
        cells = line.split("\t")
        if cells[0] == "MTD" and len(cells) >= 3 and (match := _ASSAY.match(cells[1])):
            assays[match.group(1)] = cells[2].strip()
        elif cells[0] == "SMH":
            header = [c.strip() for c in cells[1:]]
        elif cells[0] == "SML":
            rows.append(cells[1:])
    if header is None or not rows:
        raise FeatureTableError("no small-molecule table (SMH / SML lines) in the mzTab file")
    width = len(header)
    frame = pd.DataFrame([[*r, *[""] * width][:width] for r in rows], columns=header)
    abundance = {c: m.group(1) for c in header if (m := _ABUNDANCE.match(c))}
    if not abundance or "SML_ID" not in frame.columns:
        raise FeatureTableError("the mzTab small-molecule table has no SML_ID / abundance columns")
    features = _unique(frame["SML_ID"], "feature")
    cells = frame[list(abundance)].where(~frame[list(abundance)].isin(_MZTAB_MISSING), None)
    values = _numbers(cells, ".", "the abundance columns").T
    values.index = pd.Index(
        _unique(pd.Series([assays.get(n) or f"assay[{n}]" for n in abundance.values()]), "sample")
    )
    values.columns = pd.Index(features)
    info = frame[[c for c in header if c not in abundance and c != "SML_ID"]].copy()
    info.index = pd.Index(features)
    return FeatureTable(values, info)


def _read_mwtab(cfg: Any) -> FeatureTable:
    """The results block of an mwTab file: a ``Samples`` row, an optional ``Factors`` row,
    then one row per metabolite with one value per sample."""
    lines = decode(cfg.path.read_bytes()).splitlines()
    try:
        start = lines.index("MS_METABOLITE_DATA_START")
        end = lines.index("MS_METABOLITE_DATA_END", start)
    except ValueError:
        raise FeatureTableError("no MS_METABOLITE_DATA block in the mwTab file") from None
    block = [line.split("\t") for line in lines[start + 1 : end] if line.strip()]
    if not block or block[0][0].strip() != "Samples":
        raise FeatureTableError("the mwTab results block does not start with a Samples row")
    samples = _unique(pd.Series(block[0][1:]), "sample")
    body = [row for row in block[1:] if row[0].strip() != "Factors"]
    if not body:
        raise FeatureTableError("the mwTab results block has no metabolite rows")
    width = len(samples) + 1
    frame = pd.DataFrame([[*r, *[""] * width][:width] for r in body])
    features = _unique(frame[0], "feature")
    values = _numbers(frame.iloc[:, 1:], ".", "the results block").T
    values.index = pd.Index(samples)
    values.columns = pd.Index(features)
    return FeatureTable(values, pd.DataFrame(index=pd.Index(features)))


def read_feature_table(cfg: Any) -> FeatureTable:
    """Read a feature table as samples x features; raises :class:`FeatureTableError`."""
    kind = table_kind(cfg)
    try:
        if kind == "mztab":
            return _read_mztab(cfg)
        if kind == "mwtab":
            return _read_mwtab(cfg)
        frame = read_raw(cfg)
    except OSError as exc:
        raise FeatureTableError(f"cannot read the table ({exc.strerror})") from None
    except ValueError:
        raise FeatureTableError("cannot decode or parse the table") from None
    return _from_frame(frame, cfg)
