"""The one generic reader behind every format description (dev log M11 part C).

``parse`` turns a text file into the ``channels`` signal table, its header and warnings
by following a :class:`FormatDescription`; ``make_reader_class`` wraps a description in a
``Reader`` class so that everything that works with readers works with descriptions.
Messages never contain values or names from a file - only counts and structure.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.io.formats.schema import (
    Column,
    FormatDescription,
    KeyRef,
)
from breathlab.io.readers.base import VALUE_QUANTITY, Reader, ReaderError, ReadResult
from breathlab.io.text import decode, sheet_names, sheet_text

ENGINE_VERSION = "1"  # bump when the engine reads the same description differently
_SECONDS = {"s": 1.0, "ms": 0.001, "min": 60.0, "h": 3600.0}
_HEAD_LINES = 50  # lines looked at for 'header_contains'


@dataclass
class Parsed:
    signal: pd.DataFrame  # t_s, sensor, value, zero_point
    header: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    structure: dict[str, Any] = field(default_factory=dict)  # for `breathlab inspect`


class _File:
    """The sections of one decoded file with ``key = value`` lookup on demand."""

    def __init__(self, description: FormatDescription, text: str):
        self.layout = description.layout
        self.sections: dict[str, list[str]] = {"": []}
        pattern = re.compile(self.layout.section) if self.layout.section else None
        current = self.sections[""]
        for line in text.splitlines():
            match = pattern.match(line.strip()) if pattern else None
            if match:
                current = self.sections.setdefault(match.group("name").strip(), [])
                continue
            current.append(line)
        self._keys: dict[str, dict[str, str]] = {}

    def keys(self, section: str) -> dict[str, str]:
        if section not in self._keys:
            found: dict[str, str] = {}
            separator, comment = self.layout.key_value_separator, self.layout.comment
            for line in self.sections.get(section, []):
                if separator in line and not (comment and line.lstrip().startswith(comment)):
                    key, _, value = line.partition(separator)
                    found[key.strip()] = value.strip()
            self._keys[section] = found
        return self._keys[section]

    def get(self, ref: KeyRef) -> str | None:
        return self.keys(ref.section).get(ref.key)

    def lines(self, section: str) -> list[str]:
        if section not in self.sections:
            raise ReaderError(f"no [{section}] section")
        return self.sections[section]


def _name(section: str) -> str:
    return f"[{section}]" if section else "the table"


def _channels(description: FormatDescription, file: _File, warnings: list[str]) -> pd.DataFrame:
    """Rows of the channel list: name, description, value, role (signal|setting|unnamed)."""
    spec = description.channels
    assert spec is not None
    rows = []
    unnamed = 0
    width = len(spec.columns)
    for line in file.lines(spec.section):
        if spec.delimiter not in line:  # blank or comment lines
            continue
        cells = [c.strip() for c in [*line.split(spec.delimiter), *[""] * width][:width]]
        row = dict(zip(spec.columns, cells, strict=True))
        name, text = row.get("name", ""), row.get("description", "")
        if not name:
            unnamed += 1
            role, name = "unnamed", spec.unnamed.format(n=unnamed)
        elif any(
            name in rule.names
            or (rule.description_startswith and text.startswith(tuple(rule.description_startswith)))
            for rule in spec.rules
        ):
            role = "setting"
        else:
            role = "signal"
        try:
            number = float(row["value"]) if row.get("value") else None
        except ValueError:
            number = None
        rows.append({"name": name, "description": text, "value": number, "role": role})
    channels = pd.DataFrame(rows, columns=["name", "description", "value", "role"])
    if spec.declared_count is not None:
        declared = file.get(spec.declared_count)
        if declared and declared.isdigit() and int(declared) != len(channels):
            warnings.append(
                f"{_name(spec.declared_count.section)} declares {declared} channels, "
                f"{_name(spec.section)} lists {len(channels)}"
            )
    return channels


def _start_formats(
    description: FormatDescription, file: _File, warnings: list[str]
) -> tuple[list[str], list[str], str]:
    """Date formats expected for this file, all others to try, and how to name the
    variant in a warning."""
    expected = list(description.datetime_formats)
    others: list[str] = []
    label = ""
    variant = description.variant
    if variant is not None:
        value = file.get(variant.key)
        label = f"{variant.label} {value}"
        if value in variant.cases:
            expected = list(variant.cases[value].datetime_formats)
        else:
            warnings.append(f"unknown {variant.label} {value!r}")
            expected = []
        for case in variant.cases.values():
            others += [f for f in case.datetime_formats if f not in expected and f not in others]
        others += [f for f in description.datetime_formats if f not in expected + others]
    return expected, others, label


def _parse_start(
    text: str, expected: list[str], others: list[str], label: str, where: str, warnings: list[str]
) -> datetime | None:
    for fmt in [*expected, *others]:
        try:
            value = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if fmt not in expected:
            warnings.append(f"start time in a format not expected for {label}")
        return value
    warnings.append(f"start time in {where} could not be parsed")
    return None


def _positions(
    description: FormatDescription, names: list[str] | None, width: int, n_channels: int
) -> dict[int, Column]:
    """Column position -> its description (positions not described are missing)."""
    table = description.data
    where = _name(table.section)
    assigned: dict[int, Column] = {}
    fixed = sum(1 for c in table.columns if c.index is not None)
    if table.columns[0].from_channels:
        if width < n_channels + fixed:
            raise ReaderError(
                f"{where} has {width} columns, fewer than the {n_channels} channels + "
                f"{fixed} described"
            )
        for position in range(n_channels):
            assigned[position] = table.columns[0]
    for column in table.columns:
        if column.from_channels:
            continue
        if column.index is not None:
            position = column.index if column.index >= 0 else width + column.index
            if not 0 <= position < width:
                raise ReaderError(f"{where} has {width} columns, fewer than described")
            found = [position]
        else:
            assert names is not None
            if column.name is not None:
                found = [i for i, n in enumerate(names) if n == column.name]
            elif column.names:
                found = [i for i, n in enumerate(names) if n in column.names]
            else:
                pattern = re.compile(column.pattern or "")
                found = [i for i, n in enumerate(names) if pattern.fullmatch(n)]
            if not found and column.role != "ignore":
                raise ReaderError(f"{where} has no column for the described {column.role}")
        for position in found:
            assigned.setdefault(position, column)
    return assigned


def _numeric(cells: pd.Series, decimal: str, missing: list[str]) -> pd.Series:
    if missing:
        cells = cells.where(~cells.isin(missing), None)
    if decimal != ".":
        cells = cells.str.replace(decimal, ".", regex=False)
    return pd.to_numeric(cells, errors="raise")


def _whole(seconds: pd.Series) -> pd.Series:
    """Seconds as integers when every value is a whole number."""
    return seconds.round().astype(int) if (seconds == seconds.round()).all() else seconds


def _time(
    cells: pd.Series, column: Column, decimal: str, where: str
) -> tuple[pd.Series, datetime | None]:
    """Seconds per row and, for time stamps, the first one."""
    first = None
    if column.unit == "datetime":
        stamps = None
        for fmt in column.formats:
            try:
                stamps = pd.to_datetime(cells.str.strip(), format=fmt)
                break
            except ValueError:
                continue
        if stamps is None:
            raise ReaderError(f"{where}: the time stamps fit none of the described formats")
        first = stamps.iloc[0].to_pydatetime()
        seconds = (stamps - stamps.iloc[0]).dt.total_seconds()
    else:
        try:
            seconds = _numeric(cells, decimal, []) * _SECONDS[column.unit]
        except ValueError:
            raise ReaderError(f"{where} contains non-numeric values") from None
    return _whole(seconds), first


def file_text(description: FormatDescription, path: Path) -> str:
    """The text of a file as the description reads it: the decoded text file, or the
    named sheet of a workbook as tab-separated lines."""
    sheet = description.text.sheet
    if sheet is not None:
        try:
            return sheet_text(Path(path), sheet)
        except KeyError:
            raise ReaderError("the workbook has no sheet of the described name") from None
        except Exception as exc:  # openpyxl raises many types for a damaged workbook
            raise ReaderError(f"cannot read the workbook ({type(exc).__name__})") from None
    try:
        payload = Path(path).read_bytes()
    except OSError as exc:
        raise ReaderError(f"cannot read file: {exc.strerror}") from None
    encoding = description.text.encoding
    return decode(payload) if encoding == "auto" else payload.decode(encoding, errors="replace")


def parse(description: FormatDescription, path: Path) -> Parsed:
    file = _File(description, file_text(description, path))
    table = description.data
    where = _name(table.section)
    warnings: list[str] = []

    lines = file.lines(table.section)  # the data section is checked first
    channels = _channels(description, file, warnings) if description.channels else None
    expected, others, label = _start_formats(description, file, warnings)

    lines = [line for line in lines[table.skip_rows :] if line.strip()]
    start = None
    if table.start_line is not None:
        prefix = table.start_line.prefix
        if lines and lines[0].lstrip().startswith(prefix):
            stamp = lines[0].lstrip().removeprefix(prefix).lstrip(prefix).strip()
            start = _parse_start(stamp, expected, others, label, where, warnings)
            lines = lines[1:]
        else:
            warnings.append(f"{where} has no start-time line")
    if start is None and description.start_key is not None:
        stated = file.get(description.start_key)
        if stated:
            place = _name(description.start_key.section)
            start = _parse_start(stated, expected, others, label, place, warnings)
        else:
            warnings.append(
                f"no {description.start_key.key} in {_name(description.start_key.section)}"
            )
    if table.quote:
        rows = list(csv.reader(lines, delimiter=table.delimiter, quotechar=table.quote))
    else:
        rows = [line.rstrip("\r\n").split(table.delimiter) for line in lines]
    names = None
    if table.header_rows and rows:
        names, rows = [n.strip() for n in rows[0]], rows[1:]
    if not rows:
        raise ReaderError(f"{where} contains no rows")
    widths = {len(r) for r in rows}
    if len(widths) > 1:
        raise ReaderError(f"{where} rows have different column counts: {sorted(widths)}")
    width = widths.pop()
    if names is not None and len(names) != width:
        raise ReaderError(f"{where}: the header row has {len(names)} columns, the rows {width}")

    n_channels = len(channels) if channels is not None else 0
    assigned = _positions(description, names, width, n_channels)
    rest = width - len(assigned)
    if rest and table.warn_rest:
        warnings.append(f"{where} has {rest} more column(s) than described")

    cells = pd.DataFrame(rows)
    signal_columns: dict[str, pd.Series] = {}
    seconds: pd.Series | None = None
    flag: pd.Series | None = None
    try:
        for position, column in assigned.items():
            if column.role == "time":
                seconds, first = _time(cells[position], column, table.decimal, where)
                start = start or first
            elif column.from_channels:
                assert channels is not None
                values = _numeric(cells[position], table.decimal, table.missing)
                if channels["role"].iloc[position] == "signal":
                    signal_columns[str(channels["name"].iloc[position])] = values
            elif column.role == "signal":
                assert names is not None or column.index is not None
                name = names[position] if names is not None else f"column{position + 1}"
                signal_columns[name] = _numeric(cells[position], table.decimal, table.missing)
            elif column.role == "reference_flag":
                flag = _numeric(cells[position], table.decimal, []) == column.true_value
    except ValueError:
        raise ReaderError(f"{where} contains non-numeric values") from None
    if not signal_columns:
        raise ReaderError(f"{where} has no signal column")
    if seconds is None:  # no time column: row number x interval
        interval = table.sample_interval_s or 1.0
        seconds = _whole(pd.Series([i * interval for i in range(len(cells))]))
    if table.reference == "flag" and flag is not None:
        zero_point = flag
    else:
        zero_point = pd.Series(False, index=cells.index)
        if table.reference == "first_row":
            zero_point.iloc[0] = True

    wide = pd.DataFrame({"t_s": seconds, "zero_point": zero_point, **signal_columns})
    signal = wide.melt(
        id_vars=["t_s", "zero_point"],
        value_vars=list(signal_columns),
        var_name="sensor",
        value_name="value",
    )[["t_s", "sensor", "value", "zero_point"]]

    t = wide["t_s"].to_numpy()
    checks = description.checks
    if checks.time_increasing and len(t) > 1 and (t[1:] <= t[:-1]).any():
        warnings.append("time column is not strictly increasing")
    if checks.time_step is not None:
        interval_text = file.get(checks.time_step)
        stated = interval_text and interval_text.replace(".", "", 1).isdigit() and len(t) > 1
        if stated and set((t[1:] - t[:-1]).tolist()) != {int(float(interval_text or 0))}:
            warnings.append(f"time steps differ from {checks.time_step.key}")
    if checks.first_row_is_reference and not bool(zero_point.iloc[0]):
        warnings.append("first row is not flagged as zero point")
    if checks.single_reference and int(zero_point.sum()) > 1:
        warnings.append("more than one row flagged as zero point")

    measured = wide.loc[~wide["zero_point"], "t_s"]
    header: dict[str, Any] = {"acquired_at": start}
    for name, spec in description.header.items():
        raw = file.get(spec.key)
        if not raw and spec.warn_if_missing:
            message = f"no {spec.key.key} in {_name(spec.key.section)}"
            if message not in warnings:
                warnings.append(message)
        value: str | None = raw or None
        if value is not None and spec.regex is not None:
            match = re.search(spec.regex, value)
            value = match.group(spec.group) if match else None
        if value is not None and spec.strip is not None:
            value = value.strip(spec.strip)
        header[name] = value or None
    header.update(
        {
            "n_rows": len(wide),
            "n_channels": n_channels or len(signal_columns),
            "sensors": list(signal_columns),
            VALUE_QUANTITY: description.value.quantity,
            "t_last": int(measured.max()) if len(measured) else 0,
        }
    )
    if channels is not None and description.channels and description.channels.value_header:
        for row in channels.itertuples():
            if row.role == "signal":
                header[description.channels.value_header.format(name=row.name)] = row.value

    roles = channels["role"].value_counts().to_dict() if channels is not None else {}
    structure = {
        "format": description.id,
        "sections": [s for s in file.sections if s],
        "channels": n_channels or len(signal_columns),
        "sensors": len(signal_columns),
        "settings": int(roles.get("setting", 0)),
        "unnamed_channels": int(roles.get("unnamed", 0)),
        "data_columns": width,
        "data_rows": len(wide),
        "t_range": [int(t.min()), int(t.max())],
        "zero_point_rows": int(zero_point.sum()),
        "start_time_parsed": start is not None,
        # names only, never values: which described fields the file filled
        "header_fields_found": [
            name for name in ("acquired_at", *description.header) if header[name] is not None
        ],
        "warnings": warnings,
    }
    if description.variant is not None:  # a case the description names, never a file value
        found = file.get(description.variant.key)
        structure["variant"] = found if found in description.variant.cases else "unknown"
    return Parsed(signal, header, warnings, structure)


def _sniff(description: FormatDescription, path: Path, container: str, head: bytes) -> float:
    match = description.match
    if description.text.sheet is not None:
        # a workbook is this format only when it has the sheet; the extension alone says
        # nothing (label tables are workbooks too)
        fits = container == "xlsx" and path.suffix.lower() in match.extensions
        return 0.9 if fits and description.text.sheet in sheet_names(path) else 0.0
    if container == "text" and (match.sections or match.header_contains):
        text = decode(head)
        found = True
        if match.sections and description.layout.section:
            pattern = re.compile(description.layout.section)
            present = {
                m.group("name").strip()
                for line in text.splitlines()
                if (m := pattern.match(line.strip()))
            }
            found = set(match.sections) <= present
        if found and match.header_contains:
            first = "\n".join(text.splitlines()[:_HEAD_LINES])
            found = all(item in first for item in match.header_contains)
        if found:
            return 1.0 if match.sections else 0.9
    return 0.5 if path.suffix.lower() in match.extensions else 0.0


@cache
def _reader_class(canonical: str) -> type[Reader]:
    description = FormatDescription.model_validate_json(canonical)

    class DescribedReader(Reader):
        __doc__ = f"{description.title or description.id} (format description)"
        name = description.id
        kind = description.kind
        version = f"d{ENGINE_VERSION}.{description.digest()[:12]}"
        extensions = tuple(description.match.extensions)
        header_fields = ("acquired_at", *description.header, "n_rows")

        @classmethod
        def sniff(cls, path: Path, container: str, head: bytes) -> float:
            return _sniff(description, path, container, head)

        def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
            parsed = parse(description, path)
            return parsed.header, parsed.warnings

        def describe(self, path: Path) -> dict[str, Any]:
            return parse(description, path).structure

        def read(self, path: Path) -> ReadResult:
            parsed = parse(description, path)
            return ReadResult(signal=parsed.signal, header=parsed.header, warnings=parsed.warnings)

    return DescribedReader


def make_reader_class(description: FormatDescription) -> type[Reader]:
    """A ``Reader`` class for a description (the same class for the same description)."""
    return _reader_class(description.model_dump_json())
