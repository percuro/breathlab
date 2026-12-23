"""Label tables (one per research question) and manual decisions.

Columns are mapped in the config (``key``, ``covariates``, ``labels``). Key values
must equal the values taken from the file names after the *same* field
definition is applied (e.g. ``transform: [lower]`` for ``subject_id``); no other
ID normalisation happens. CSV is the default format, XLSX is accepted.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.config.models import ManualConfig, TableConfig
from breathlab.metadata.fields import Field, normalise
from breathlab.metadata.issues import Issue, issue


@dataclass
class LabelTable:
    question: str
    config: TableConfig
    frame: pd.DataFrame  # key fields + covariates + labels (normalised) + _row
    key_fields: list[str]

    def lookup(self) -> dict[tuple[Any, ...], dict[str, Any]]:
        out: dict[tuple[Any, ...], dict[str, Any]] = {}
        for record in self.frame.to_dict("records"):
            out[tuple(record[k] for k in self.key_fields)] = {str(k): v for k, v in record.items()}
        return out


def table_format(cfg: Any) -> str:
    """xlsx or csv (a label table or a feature table read as a plain table)."""
    if cfg.format in ("csv", "xlsx"):
        return str(cfg.format)
    return "xlsx" if cfg.path.suffix.lower() in (".xlsx", ".xlsm") else "csv"


def read_raw(cfg: Any) -> pd.DataFrame:
    """Read the table with every cell as text (IDs such as '007' stay intact)."""
    if table_format(cfg) == "xlsx":
        return pd.read_excel(
            cfg.path,
            sheet_name=cfg.sheet,
            dtype=str,
            na_values=cfg.na_values,
            keep_default_na=False,
        )
    encodings = [cfg.encoding] if cfg.encoding else ["utf-8-sig", "cp1252"]
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            text = cfg.path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        delimiter = cfg.delimiter
        if delimiter is None:
            try:
                delimiter = csv.Sniffer().sniff(text[:8192], delimiters=",;\t").delimiter
            except csv.Error:
                delimiter = ","
        return pd.read_csv(
            cfg.path,
            sep=delimiter,
            dtype=str,
            encoding=encoding,
            na_values=cfg.na_values,
            keep_default_na=False,
            skipinitialspace=True,
        )
    raise ValueError(f"cannot decode the file ({last_error})")


def _infer(series: pd.Series, decimal: str) -> pd.Series:
    """Undeclared columns: numbers if every value is numeric, else stripped text."""
    text = series.astype("string").str.strip()
    candidate = text.str.replace(",", ".", regex=False) if decimal == "," else text
    numeric = pd.to_numeric(candidate, errors="coerce")
    if text.notna().any() and numeric[text.notna()].notna().all():
        return numeric
    return text.astype(object).where(text.notna(), None)


def load_table(
    cfg: TableConfig, registry: dict[str, Field], today: date | None = None
) -> tuple[LabelTable | None, list[Issue]]:
    q = cfg.question
    source = f"table:{q}"
    issues: list[Issue] = []
    name = cfg.path.name
    try:
        raw = read_raw(cfg)
    except Exception as exc:  # pandas/openpyxl raise many types
        return None, [
            issue(
                "error",
                "table_unreadable",
                source,
                name,
                None,
                f"cannot read ({type(exc).__name__})",
            )
        ]
    raw.columns = [str(c).strip() for c in raw.columns]
    mapping = {**cfg.key, **cfg.covariates, **cfg.labels}
    missing = [f"{f}<-{c}" for f, c in mapping.items() if c not in raw.columns]
    if missing:
        return None, [
            issue(
                "error",
                "table_column",
                source,
                name,
                None,
                f"missing column(s): {', '.join(missing)}",
            )
        ]
    frame = pd.DataFrame({"_row": range(2, len(raw) + 2)})  # spreadsheet row numbers
    for fld_name, column in mapping.items():
        values = raw[column]
        if fld_name in registry:
            fld = registry[fld_name]
            out = []
            for row_number, value in zip(frame["_row"], values, strict=True):
                text = value.strip() if isinstance(value, str) else value
                if fld.type == "float" and cfg.decimal == "," and isinstance(text, str):
                    text = text.replace(",", ".")
                n = normalise(fld, None if pd.isna(text) else text, today)
                if n.issue:
                    issues.append(
                        issue(
                            "warning",
                            n.issue_kind or "invalid",
                            source,
                            f"{name}:row {row_number}",
                            fld_name,
                            n.issue,
                        )
                    )
                out.append(n.value)
            frame[fld_name] = pd.Series(out, dtype=object)
        else:
            frame[fld_name] = _infer(values, cfg.decimal).values
    key_fields = list(cfg.key)
    empty_key = frame[key_fields].isna().any(axis=1)
    for row_number in frame.loc[empty_key, "_row"]:
        issues.append(
            issue(
                "warning",
                "table_empty_key",
                source,
                f"{name}:row {row_number}",
                None,
                "row without key, ignored",
            )
        )
    frame = frame[~empty_key].reset_index(drop=True)
    duplicated = frame.duplicated(subset=key_fields, keep=False)
    for row_number in frame.loc[duplicated, "_row"]:
        issues.append(
            issue(
                "error",
                "table_duplicate_key",
                source,
                f"{name}:row {row_number}",
                None,
                "key appears in several rows",
            )
        )
    return LabelTable(q, cfg, frame, key_fields), issues


def _read_manual(path: Path, needed: set[str]) -> tuple[pd.DataFrame, list[Issue]]:
    """A manual-decisions CSV as text; an issue when a needed column is missing."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not needed <= set(frame.columns):
        message = f"needs columns {', '.join(sorted(needed))}"
        return frame, [issue("error", "manual_file", "manual", path.name, None, message)]
    return frame, []


def load_manual_fields(
    manual: ManualConfig,
) -> tuple[dict[tuple[str, str], list[tuple[str, str]]], list[Issue]]:
    """``source,file,field,value,reason`` -> {(source, file): [(field, value), ...]}."""
    if manual.fields is None or not Path(manual.fields).is_file():
        return {}, []
    frame, issues = _read_manual(Path(manual.fields), {"source", "file", "field", "value"})
    if issues:
        return {}, issues
    out: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for row in frame.itertuples(index=False):
        out.setdefault((str(row.source), str(row.file)), []).append(
            (str(row.field), str(row.value))
        )
    return out, []


def load_manual_cohorts(manual: ManualConfig) -> tuple[dict[tuple[str, str], str], list[Issue]]:
    """``measurement_id,question,cohort,reason`` -> {(measurement_id, question): cohort}."""
    if manual.cohorts is None or not Path(manual.cohorts).is_file():
        return {}, []
    frame, issues = _read_manual(Path(manual.cohorts), {"measurement_id", "question", "cohort"})
    if issues:
        return {}, issues
    return {
        (str(r.measurement_id), str(r.question)): str(r.cohort)
        for r in frame.itertuples(index=False)
    }, []
