"""Propose format descriptions for files of an unknown text format (dev log M11 part D).

``infer_format`` reads a few files, finds the table (sections, delimiter, decimal mark,
header row, start time), gives every column a role and returns *readings*: complete
descriptions, each tried on all files with the generic engine. The proposals are
heuristics for a person to confirm; nothing here is applied by itself. Readings hold
names of sections, keys and columns and counts - never values of a measurement.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from breathlab.io.formats.engine import parse
from breathlab.io.formats.schema import FormatDescription
from breathlab.io.readers.base import RATIO_TO_BASELINE, ReaderError
from breathlab.io.text import decode, is_workbook, sheet_names, sheet_text

SECTION = r"^\[(?P<name>[^\]]+)\]\s*$"
DELIMITERS = ("\t", ";", ",", "|")
PREFIXES = (";", "#", "%", "//")
SEPARATORS = ("=", ":")
SAMPLE = 5  # files whose structure is looked at; every reading is tried on all files
MAX_TRAILING = 4  # data columns after the ones a channel list names
DATETIME_FORMATS = (
    "%d.%m.%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y %H:%M:%S",
    "%m/%d/%Y %H:%M:%S",
    "%d/%m/%Y %I:%M:%S %p",
    "%m/%d/%Y %I:%M:%S %p",
    "%Y-%m-%d %H:%M:%S.%f",
    "%d.%m.%Y %H:%M:%S.%f",
    "%d.%m.%Y %H:%M",
    "%Y-%m-%d %H:%M",
)
_TIME_NAME = re.compile(
    r"^(t|time|zeit|sec|secs|seconds?|sekunden?|s|ms|min|minutes?|t_s|elapsed.*)$", re.I
)
_START_NAME = re.compile(r"start|begin|date|datum|time|zeit|created|erstellt", re.I)
_NUMBER = re.compile(r"\d+")
# points for a person to check (English source texts; the UI translates them)
NOTE_NO_TIME = "No time column was found: one second per row is assumed."
NOTE_RAW = (
    "The values do not look like ratios to a baseline (not all 1 in the first row): they "
    "are read as raw sensor values."
)
NOTE_DATE = "The date format is ambiguous (day and month could be swapped)."
NOTE_NO_START = "No start time was found in the files."


@dataclass
class Reading:
    """One way to read the files, tried on all of them."""

    description: FormatDescription
    files: int = 0
    fits: int = 0
    misfits: dict[str, int] = field(default_factory=dict)  # reason (numbers masked) -> files
    warnings: dict[str, int] = field(default_factory=dict)  # warning -> files
    notes: list[str] = field(default_factory=list)
    channels: int = 0  # signal channels of the first file read
    rows: tuple[int, int] = (0, 0)  # fewest and most rows per file
    score: float = 0.0

    def rank(self) -> tuple[int, float]:
        return (self.fits, self.score)


@dataclass
class _Table:
    """A candidate table inside one block of lines (a section or the whole file)."""

    section: str
    delimiter: str
    decimal: str
    skip_rows: int  # raw lines before the table part
    header: list[str] | None
    prefix: str | None  # of a start line
    start_text: str | None
    rows: list[list[str]]
    score: float


def _number(cell: str, decimal: str) -> float | None:
    text = cell.strip()
    if decimal == ",":
        if "." in text:
            return None
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _stamp(text: str, formats: tuple[str, ...] = DATETIME_FORMATS) -> list[str]:
    """Formats of the list that parse ``text``."""
    found = []
    for fmt in formats:
        try:
            datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
        found.append(fmt)
    return found


def _is_data(cells: list[str], decimal: str) -> bool:
    if len(cells) < 2:
        return False
    valued = sum(1 for c in cells if _number(c, decimal) is not None or _stamp(c))
    return valued * 2 >= len(cells)


def _tables(section: str, lines: list[str]) -> list[_Table]:
    """Candidate tables of a block, one per delimiter and decimal mark that gives data
    rows of one width from somewhere in the block to its end."""
    filled = [(i, line) for i, line in enumerate(lines) if line.strip()]
    found = []
    for delimiter in DELIMITERS:
        if not any(delimiter in line for _i, line in filled):
            continue
        cells = [line.rstrip("\r\n").split(delimiter) for _i, line in filled]
        for decimal in (".", ","):
            if decimal == delimiter:
                continue
            first = len(cells)  # the run of data rows that reaches the end of the block
            while first > 0 and _is_data(cells[first - 1], decimal):
                if len(cells[first - 1]) != len(cells[-1]):
                    break
                first -= 1
            rows = cells[first:]
            if len(rows) < 2:
                continue
            width = len(rows[0])
            numeric = sum(
                1 for c in range(width) if all(_number(r[c], decimal) is not None for r in rows)
            )
            if not numeric:
                continue
            top = first
            header = None
            if top > 0 and len(cells[top - 1]) == width:
                header, top = [c.strip() for c in cells[top - 1]], top - 1
            prefix = start_text = None
            if top > 0:
                above = filled[top - 1][1].strip()
                for candidate in PREFIXES:
                    rest = above.removeprefix(candidate).lstrip(candidate).strip()
                    if above.startswith(candidate) and _stamp(rest):
                        prefix, start_text, top = candidate, rest, top - 1
                        break
            # a decimal comma only counts when it is needed
            unused_comma = decimal == "," and not any("," in c for r in rows for c in r)
            score = len(rows) * numeric - (0.5 if unused_comma else 0)
            found.append(
                _Table(
                    section,
                    delimiter,
                    decimal,
                    filled[top][0],
                    header,
                    prefix,
                    start_text,
                    rows,
                    score,
                )
            )
    return found


def _sections(text: str) -> dict[str, list[str]]:
    lines = text.splitlines()
    pattern = re.compile(SECTION)
    if sum(1 for line in lines if pattern.match(line.strip())) < 2:
        return {"": lines}
    sections: dict[str, list[str]] = {"": []}
    current = sections[""]
    for line in lines:
        match = pattern.match(line.strip())
        if match:
            current = sections.setdefault(match.group("name").strip(), [])
            continue
        current.append(line)
    return sections


def _columns(table: _Table) -> list[list[str]]:
    return [[row[c] for row in table.rows] for c in range(len(table.rows[0]))]


def _roles(
    table: _Table, positions: list[int], names: list[str | None]
) -> dict[int, dict[str, Any]]:
    """Role of each of the given columns: time, reference_flag, signal or ignore."""
    columns = _columns(table)
    roles: dict[int, dict[str, Any]] = {}
    time_candidates: list[tuple[int, int, dict[str, Any]]] = []  # (priority, position, role)
    for position, name in zip(positions, names, strict=True):
        cells = columns[position]
        values = [_number(c, table.decimal) for c in cells]
        if any(v is None for v in values):
            formats = [f for f in DATETIME_FORMATS if all(f in _stamp(c, (f,)) for c in cells)]
            if formats:
                role = {"role": "time", "unit": "datetime", "formats": formats[:1]}
                role["ambiguous"] = len(formats) > 1
                time_candidates.append((0, position, role))
            roles[position] = {"role": "ignore"}
            continue
        numbers = [float(v) for v in values if v is not None]
        steps = {round(b - a, 9) for a, b in itertools.pairwise(numbers)}
        hinted = bool(name and _TIME_NAME.match(name.strip()))
        if len(steps) == 1 and next(iter(steps)) > 0:
            unit = "s"
            if name and re.search(r"ms|milli", name, re.I):
                unit = "ms"
            elif name and re.search(r"min", name, re.I):
                unit = "min"
            edge = position in (positions[0], positions[-1])
            time_candidates.append(
                (1 if hinted else (2 if edge else 3), position, {"role": "time", "unit": unit})
            )
        if (
            set(numbers) <= {0.0, 1.0}
            and numbers[0] == 1.0
            and sum(numbers) <= max(1, len(numbers) // 10)
        ):
            roles[position] = {"role": "reference_flag"}
        elif len(set(numbers)) == 1:
            roles[position] = {"role": "ignore", "constant": True}
        else:
            roles[position] = {"role": "signal"}
    time_candidates.sort(key=lambda item: (item[0], item[1]))
    if time_candidates:
        _priority, position, role = time_candidates[0]
        roles[position] = role
        roles[position]["others"] = [p for _pr, p, _r in time_candidates[1:]]
    return roles


def _channel_list(sections: dict[str, list[str]], table: _Table) -> tuple[str, list[str]] | None:
    """A section that lists the data columns one per row: its name and the row names."""
    width = len(table.rows[0])
    for name, lines in sections.items():
        if name in ("", table.section):
            continue
        rows = [line.split(table.delimiter) for line in lines if table.delimiter in line]
        if len(rows) >= 2 and 0 <= width - len(rows) <= MAX_TRAILING:
            return name, [row[0].strip() for row in rows]
    return None


def _start_key(
    sections: dict[str, list[str]], table: _Table, channel_section: str | None
) -> tuple[str, str, str] | None:
    """A ``key = value`` line whose value is a time stamp: section, key and separator.
    Looked for outside the tables (in the table's own block: in the lines before it);
    keys that sound like a start come first."""
    found = []
    for section, lines in sections.items():
        if section == channel_section:
            continue
        for line in lines[: table.skip_rows] if section == table.section else lines:
            for separator in SEPARATORS:
                key, mark, value = line.partition(separator)
                if mark and key.strip() and _stamp(value):
                    priority = 0 if _START_NAME.search(key) else 1
                    found.append((priority, section, key.strip(), separator))
                    break
    if not found:
        return None
    _priority, section, key, separator = sorted(found, key=lambda item: item[0])[0]
    return section, key, separator


def _describe(
    sections: dict[str, list[str]],
    table: _Table,
    time_position: int | None,
    format_id: str,
    extension: str,
) -> tuple[dict[str, Any], list[str], dict[str, Any]] | None:
    """Description (as plain data) of one candidate table, notes and facts about it."""
    width = len(table.rows[0])
    notes: list[str] = []
    data: dict[str, Any] = {
        "section": table.section,
        "skip_rows": table.skip_rows,
        "delimiter": table.delimiter,
        "decimal": table.decimal,
        "header_rows": 1 if table.header else 0,
    }
    description: dict[str, Any] = {
        "format": 1,
        "id": format_id,
        "match": {"extensions": [extension]},
    }
    sectioned = len(sections) > 1
    if sectioned:
        description["layout"] = {"section": SECTION}
        description["match"]["sections"] = [table.section]
    channel_list = None if table.header else _channel_list(sections, table)
    if channel_list is not None:
        positions = list(range(len(channel_list[1]), width))
        names: list[str | None] = [None] * len(positions)
    else:
        positions = list(range(width))
        names = list(table.header) if table.header else [None] * width
    roles = _roles(table, positions, names)
    if time_position is not None:  # an alternative reading: another time column
        for position, role in roles.items():
            if role["role"] == "time":
                roles[position] = {"role": "signal"}
        unit = "s"
        roles[time_position] = {"role": "time", "unit": unit}
    columns: list[dict[str, Any]] = []
    signal_cells: list[list[str]] = []
    all_columns = _columns(table)
    if channel_list is not None:
        section, channel_names = channel_list
        constant = [
            name
            for name, cells in zip(channel_names, all_columns, strict=False)
            if name and len(set(cells)) == 1
        ]
        description["channels"] = {
            "section": section,
            "delimiter": table.delimiter,
            "rules": [{"names": constant}] if constant else [],
        }
        description["match"]["sections"].append(section)
        columns.append({"from_channels": True})
        signal_cells = [
            cells
            for name, cells in zip(channel_names, all_columns, strict=False)
            if name and name not in constant
        ]
    signals = [p for p, role in roles.items() if role["role"] == "signal"]
    if channel_list is None:
        if not signals:
            return None
        signal_cells = [all_columns[p] for p in signals]
        if table.header:
            columns.append({"names": [table.header[p] for p in signals], "role": "signal"})
        else:
            columns += [{"index": p, "role": "signal"} for p in signals]
    time_role = next(((p, r) for p, r in roles.items() if r["role"] == "time"), None)
    flag = next((p for p, r in roles.items() if r["role"] == "reference_flag"), None)

    def address(position: int) -> dict[str, Any]:
        if table.header and channel_list is None:
            return {"name": table.header[position]}
        return {"index": position - width if channel_list is not None else position}

    if flag is not None:
        columns.append({**address(flag), "role": "reference_flag", "true_value": 1})
        data["reference"] = "flag"
    if time_role is not None:
        position, role = time_role
        entry = {**address(position), "role": "time", "unit": role["unit"]}
        if role["unit"] == "datetime":
            entry["formats"] = role["formats"]
            if role.get("ambiguous"):
                notes.append(NOTE_DATE)
        columns.append(entry)
    else:
        data["sample_interval_s"] = 1.0
        notes.append(NOTE_NO_TIME)
    data["columns"] = columns
    first_values = [_number(cells[0], table.decimal) for cells in signal_cells]
    is_ratio = bool(first_values) and all(v == 1.0 for v in first_values)
    if "reference" not in data:
        data["reference"] = "first_row" if is_ratio else "none"
    description["value"] = {"quantity": RATIO_TO_BASELINE if is_ratio else "raw"}
    if not is_ratio:
        notes.append(NOTE_RAW)
    has_start = time_role is not None and time_role[1]["unit"] == "datetime"
    if table.prefix is not None:
        data["start_line"] = {"prefix": table.prefix}
        has_start = True
    else:
        key = _start_key(sections, table, channel_list[0] if channel_list else None)
        if key is not None and not has_start:
            section, name, separator = key
            description["start_key"] = {"section": section, "key": name}
            description.setdefault("layout", {})["key_value_separator"] = separator
            has_start = True
    if table.header and channel_list is None and time_role is not None:
        description["match"]["header_contains"] = [
            table.header[time_role[0]],
            *[table.header[p] for p in signals[:2]],
        ]
    description["data"] = data
    facts = {
        "others": time_role[1].get("others", []) if time_role else [],
        "has_start": has_start,
        "start_in_text": table.prefix is not None or "start_key" in description,
    }
    return description, notes, facts


def _mask(message: str) -> str:
    return _NUMBER.sub("N", message)


def evaluate(
    description: FormatDescription, paths: list[Path], notes: list[str] | None = None
) -> Reading:
    """Try a description on all files: how many are read, why the others are not, which
    warnings occur (counts; numbers in the messages are masked)."""
    reading = Reading(description, files=len(paths), notes=list(notes or []))
    misfits: Counter[str] = Counter()
    warnings: Counter[str] = Counter()
    rows: list[int] = []
    for path in paths:
        try:
            parsed = parse(description, path)
        except ReaderError as exc:
            misfits[_mask(str(exc))] += 1
            continue
        reading.fits += 1
        rows.append(int(parsed.header["n_rows"]))
        reading.channels = reading.channels or len(parsed.header["sensors"])
        for warning in set(parsed.warnings):
            warnings[_mask(warning)] += 1
    reading.misfits, reading.warnings = dict(misfits), dict(warnings)
    reading.rows = (min(rows), max(rows)) if rows else (0, 0)
    return reading


def _start_formats(texts: list[str]) -> tuple[list[str], bool]:
    """Fewest formats of the list that together parse every start time; whether one
    of them is ambiguous for its texts."""
    remaining = [t for t in texts if t]
    chosen: list[str] = []
    ambiguous = False
    while remaining:
        counts = Counter(f for t in remaining for f in _stamp(t))
        if not counts:
            break
        best, hits = counts.most_common(1)[0]
        ambiguous = ambiguous or sum(1 for n in counts.values() if n == hits) > 1
        chosen.append(best)
        remaining = [t for t in remaining if best not in _stamp(t)]
    return chosen, ambiguous


def _start_texts(description: dict[str, Any], paths: list[Path]) -> list[str]:
    """The start-time texts of the sampled files for a description with a start line or
    a start key (to choose the date formats)."""
    texts = []
    sheet = (description.get("text") or {}).get("sheet")
    for path in paths:
        try:
            text = decode(path.read_bytes()) if sheet is None else sheet_text(path, sheet)
        except Exception:  # an unreadable file or a workbook without the sheet
            continue
        sections = _sections(text)
        data = description["data"]
        if "start_line" in data:
            prefix = data["start_line"]["prefix"]
            lines = [line for line in sections.get(data["section"], []) if line.strip()]
            line = next((x.strip() for x in lines if x.strip().startswith(prefix)), "")
            texts.append(line.removeprefix(prefix).lstrip(prefix).strip())
        elif "start_key" in description:
            key = description["start_key"]
            separator = description.get("layout", {}).get("key_value_separator", "=")
            for line in sections.get(key["section"], []):
                name, mark, value = line.partition(separator)
                if mark and name.strip() == key["key"]:
                    texts.append(value.strip())
                    break
    return texts


# NEW: technical limit without a source (to be confirmed): the sheets of a workbook that
# are looked at when a format is learned, so that a large workbook is read quickly; a
# data table on a later sheet is not found
MAX_SHEETS = 5


def _first_text(
    paths: list[Path],
) -> tuple[Path | None, list[tuple[str | None, dict[str, list[str]]]]]:
    """The first readable file and its text blocks: one for a text file, one per sheet
    (the first ``MAX_SHEETS``) for a workbook."""
    for path in paths:
        try:
            if is_workbook(path):
                blocks: list[tuple[str | None, dict[str, list[str]]]] = [
                    (name, _sections(sheet_text(path, name)))
                    for name in sheet_names(path)[:MAX_SHEETS]
                ]
                if blocks:
                    return path, blocks
                continue
            return path, [(None, _sections(decode(path.read_bytes())))]
        except Exception:  # unreadable: the next file shows the structure
            continue
    return None, []


def infer_format(
    paths: list[Path], format_id: str = "new_format", sample: int = SAMPLE
) -> list[Reading]:
    """Readings of the files, best first (empty: no table of numbers was found). The
    structure comes from the first readable file; date formats from ``sample`` files;
    every reading is tried on all files."""
    paths = [Path(p) for p in paths]
    first, blocks = _first_text(paths)
    if first is None:
        return []
    # every candidate table with the sheet it stands in (None: a text file)
    found = [
        (table, sheet, sections)
        for sheet, sections in blocks
        for name, lines in sections.items()
        for table in _tables(name, lines)
    ]
    found.sort(key=lambda item: -item[0].score)
    readings: list[Reading] = []
    seen: set[str] = set()
    extension = first.suffix.lower()

    def add(
        item: tuple[_Table, str | None, dict[str, list[str]]], time_position: int | None = None
    ) -> dict[str, Any] | None:
        table, sheet, sections = item
        made = _describe(sections, table, time_position, format_id, extension)
        if made is None:
            return None
        description, notes, facts = made
        if sheet is not None:
            description["text"] = {"sheet": sheet}
        if facts["start_in_text"]:
            formats, ambiguous = _start_formats(_start_texts(description, paths[:sample]))
            description["datetime_formats"] = formats
            if ambiguous:
                notes.append(NOTE_DATE)
        if not facts["has_start"]:
            notes.append(NOTE_NO_START)
        try:
            model = FormatDescription.model_validate(description)
        except ValueError:
            return None
        if model.digest() in seen:
            return None
        seen.add(model.digest())
        reading = evaluate(model, paths, notes)
        reading.score = table.score
        readings.append(reading)
        return facts

    for index, item in enumerate(found[:3]):
        facts = add(item)
        if index == 0 and facts:
            for position in facts["others"][:1]:
                add(item, position)
    readings.sort(key=Reading.rank, reverse=True)
    return readings
