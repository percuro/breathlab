"""Synthetic text exports of sensor arrays in many shapes (delimiter, decimal mark,
header row, time column, preamble, flag, extra columns), with the values a correct reader
must return. No real data."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Shape:
    delimiter: str = ";"
    decimal: str = "."
    header: bool = True
    time: str = "seconds"  # seconds | ms | datetime | none
    time_last: bool = False  # the time column after the signals instead of before
    preamble: bool = False  # "Key: value" lines before the table, one with the start time
    flag: bool = False  # a 0/1 column marking the first row
    constant: bool = False  # a column that never changes (a device setting)
    text: bool = False  # a column of words
    ratio: bool = True  # values are 1 in the first row
    channels: int = 4
    rows: int = 20
    newline: str = "\n"
    encoding: str = "utf-8"
    secret: str = ""  # appears in a text cell and a preamble value (privacy tests)

    @property
    def valid(self) -> bool:
        return self.delimiter != self.decimal


START = datetime(2024, 3, 12, 10, 15, 0)


def render(shape: Shape, seed: int = 0) -> tuple[str, dict[str, list[float]], list[float]]:
    """Text of one file, the values per channel and the seconds per row."""
    rng = np.random.default_rng(seed)
    values = np.round(1 + rng.random((shape.rows, shape.channels)), 4)
    if shape.ratio:
        values[0, :] = 1.0
    names = [f"S{i + 1}" for i in range(shape.channels)]

    def number(value: float) -> str:
        return f"{value:.4f}".replace(".", shape.decimal)

    seconds = [float(i) for i in range(shape.rows)]
    if shape.time == "datetime":
        time_cells = [
            (START + timedelta(seconds=i)).strftime("%d.%m.%Y %H:%M:%S") for i in range(shape.rows)
        ]
        time_name = "Timestamp"
    elif shape.time == "ms":
        time_cells, time_name = [str(i * 1000) for i in range(shape.rows)], "t_ms"
    else:
        time_cells, time_name = [str(i) for i in range(shape.rows)], "t"
    columns: list[tuple[str, list[str]]] = [
        (n, [number(v) for v in values[:, i]]) for i, n in enumerate(names)
    ]
    if shape.constant:
        columns.append(("Flow", ["400"] * shape.rows))
    if shape.text:
        columns.append(("Note", [shape.secret or "ok"] * shape.rows))
    if shape.flag:
        columns.append(("Ref", ["1"] + ["0"] * (shape.rows - 1)))
    if shape.time != "none":
        time_column = (time_name, time_cells)
        columns = [*columns, time_column] if shape.time_last else [time_column, *columns]
    lines = []
    if shape.preamble:
        lines += [
            "Device: X-100",
            f"Operator: {shape.secret or 'nobody'}",
            f"Start: {START.strftime('%d.%m.%Y %H:%M:%S')}",
            "",
        ]
    if shape.header:
        lines.append(shape.delimiter.join(name for name, _cells in columns))
    for row in range(shape.rows):
        lines.append(shape.delimiter.join(cells[row] for _name, cells in columns))
    text = shape.newline.join(lines) + shape.newline
    expected = {
        (name if shape.header else f"column{position + 1}"): [float(v) for v in values[:, index]]
        for index, name in enumerate(names)
        for position in [next(i for i, (n, _c) in enumerate(columns) if n == name)]
    }
    return text, expected, seconds


def write(path: Path, shape: Shape, seed: int = 0) -> Path:
    text, _expected, _seconds = render(shape, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(shape.encoding))
    return path
