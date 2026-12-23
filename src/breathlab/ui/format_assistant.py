"""Format assistant: breathlab reads files of an unknown format itself, shows how, and
the user confirms (dev log M11 part E; the pattern of docs/CONCEPT.md §12.1).

The proposal comes from ``io/formats/infer.py``. Three things the files cannot tell are
asked with the proposal preselected: the unit of the time column, the seconds per row
without a time column, and whether the values are ratios or raw sensor values. "Use this
reading" saves the description in the user library.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import ui

from breathlab.i18n import tr
from breathlab.io.formats.engine import parse
from breathlab.io.formats.infer import Reading, infer_format
from breathlab.io.formats.library import (
    FormatError,
    save_description,
    shipped,
    user_dir,
    user_library,
)
from breathlab.io.formats.schema import FormatDescription
from breathlab.io.readers import RATIO_TO_BASELINE, ReaderError, all_readers
from breathlab.ui import theme

_MAX_FILES = 5000  # files of one extension that are read when learning a format
_PREVIEW_ROWS = 8
_DELIMITERS = {"\t": "tab", ";": "semicolon", ",": "comma", "|": "vertical bar"}
_UNITS = {"s": "seconds", "ms": "milliseconds", "min": "minutes", "h": "hours"}


# --- pure helpers ---------------------------------------------------------------------
def files_of(folder: Path, extension: str, limit: int = _MAX_FILES) -> list[Path]:
    """Files with ``extension`` (lower case, '' = none) below ``folder``, hidden ones
    left out, at most ``limit``."""
    found = []
    for path in sorted(Path(folder).expanduser().rglob("*")):
        relative = path.relative_to(folder).parts
        if (
            path.is_file()
            and path.suffix.lower() == extension
            and not any(part.startswith(".") for part in relative)
        ):
            found.append(path)
            if len(found) >= limit:
                break
    return found


def taken_names() -> set[str]:
    """Format names that are in use (built-in readers, shipped and saved descriptions)."""
    return {*all_readers(), *shipped(), *user_library()}


def format_name(extension: str, taken: set[str]) -> str:
    """A free name for a new format, from the file extension: ``csv_format``, ``csv_format_2``."""
    base = re.sub(r"[^A-Za-z0-9_]", "_", extension.lstrip(".")) or "text"
    base = (base if base[0].isalpha() else "f_" + base) + "_format"
    name, number = base, 2
    while name in taken:
        name, number = f"{base}_{number}", number + 1
    return name


NAME_PROBLEMS = (
    "Use letters, digits, - and _ only, starting with a letter.",
    "This name belongs to a format breathlab already reads.",
)


def name_problem(name: str) -> str | None:
    """Why a name cannot be used (English source text), or None. A saved format of the
    same name may be replaced; a built-in or shipped one may not be shadowed."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_\-]*", name or ""):
        return NAME_PROBLEMS[0]
    if name in all_readers() or name in shipped():
        return NAME_PROBLEMS[1]
    return None


def reading_label(reading: Reading) -> str:
    """One reading in plain words: where the table is and how it is separated."""
    table = reading.description.data
    sheet = reading.description.text.sheet
    if sheet is not None:  # a workbook: the sheet says where, cells need no separator
        parts = [tr("sheet '{name}'", name=sheet)]
    else:
        parts = [
            tr("{delimiter}-separated", delimiter=tr(_DELIMITERS.get(table.delimiter, "other"))),
            tr("decimal comma") if table.decimal == "," else tr("decimal point"),
        ]
    parts.append(tr("with a header row") if table.header_rows else tr("without a header row"))
    time = next((c for c in table.columns if c.role == "time"), None)
    if time is not None and time.name:
        parts.append(tr("time in column '{name}'", name=time.name))
    elif time is not None and time.index is not None:
        position = time.index + 1 if time.index >= 0 else time.index
        parts.append(tr("time in column {n}", n=position))
    return ", ".join(parts)


def summary(reading: Reading) -> str:
    """'212 of 212 files read · 12 signal channels · 60-120 rows' (counts only)."""
    low, high = reading.rows
    rows = str(low) if low == high else f"{low}-{high}"
    return " · ".join(
        [
            tr("{fits} of {files} files read", fits=reading.fits, files=reading.files),
            tr("{n} signal channels", n=reading.channels),
            tr("{rows} rows per file", rows=rows),
        ]
    )


def adjust(
    description: FormatDescription,
    *,
    time_unit: str | None = None,
    interval: float | None = None,
    quantity: str | None = None,
) -> FormatDescription:
    """The description with the user's answers to what the files cannot tell."""
    data = description.model_dump(mode="json")
    for column in data["data"]["columns"]:
        if column["role"] == "time" and column["unit"] != "datetime" and time_unit:
            column["unit"] = time_unit
    if interval and data["data"].get("sample_interval_s") is not None:
        data["data"]["sample_interval_s"] = float(interval)
    if quantity:
        data["value"]["quantity"] = quantity
    return FormatDescription.model_validate(data)


def renamed(description: FormatDescription, name: str, title: str) -> FormatDescription:
    return description.model_copy(update={"id": name, "title": title})


def preview(
    description: FormatDescription, path: Path, limit: int = _PREVIEW_ROWS
) -> tuple[list[tuple[str, str]], list[dict[str, Any]]] | None:
    """How a file is read: columns (field, label) and the first rows, one row per time
    point. None when the file cannot be read. Shows values: a local view."""
    try:
        parsed = parse(description, path)
    except ReaderError:
        return None
    wide = parsed.signal.pivot(index="t_s", columns="sensor", values="value")
    wide = wide[parsed.header["sensors"]].head(limit)
    reference = parsed.signal.groupby("t_s")["zero_point"].first()
    columns = [("t", tr("Time (s)")), ("ref", tr("Reference row"))]
    columns += [(f"c{i}", str(name)) for i, name in enumerate(wide.columns)]
    rows = []
    for t, values in wide.iterrows():
        row: dict[str, Any] = {"t": float(t), "ref": tr("yes") if bool(reference.loc[t]) else ""}
        row.update({f"c{i}": round(float(v), 6) for i, v in enumerate(values)})
        rows.append(row)
    return columns, rows


def save(description: FormatDescription) -> Path:
    """Save in the user library (a saved format of the same name is replaced)."""
    return save_description(description, user_dir(), replace=True)


# --- the assistant ----------------------------------------------------------------------
def format_assistant(
    folder: Path, extension: str, on_saved: Callable[[str], Any], on_cancel: Callable[[], Any]
) -> None:
    """Learn the format of the files with ``extension`` below ``folder``."""
    work: dict[str, Any] = {"readings": None, "choice": 0, "files": []}
    answers: dict[str, Any] = {}

    def current() -> FormatDescription | None:
        readings = work["readings"]
        if not readings:
            return None
        return adjust(readings[work["choice"]].description, **answers)

    async def scan() -> None:
        files = await asyncio.to_thread(files_of, folder, extension)
        work["files"] = files
        work["readings"] = await asyncio.to_thread(infer_format, files, "new_format")
        if not holder.is_deleted:  # the assistant was closed while the files were read
            body.refresh()

    def choose(index: int) -> None:
        work["choice"] = index
        answers.clear()
        body.refresh()

    def use() -> None:
        description = current()
        if description is None:
            return
        name = (name_field.value or "").strip()
        problem = name_problem(name)
        if problem:
            ui.notify(tr(problem), type="warning")
            return
        try:
            save(renamed(description, name, (title_field.value or "").strip()))
        except FormatError as exc:
            ui.notify(str(exc), type="negative")
            return
        ui.notify(tr("Format '{name}' saved.", name=name), type="positive")
        on_saved(name)

    @ui.refreshable
    def body() -> None:
        nonlocal name_field, title_field
        readings: list[Reading] | None = work["readings"]
        if readings is None:
            with ui.row().classes("items-center gap-2"):
                ui.spinner(size="sm")
                ui.label(tr("Reading all files ...")).classes("bl-help")
            return
        if not readings:
            theme.status_line(
                tr(
                    "No table of numbers was found in these files. breathlab can learn "
                    "text files with one row per time point and one column per sensor."
                ),
                "warning",
            )
            with theme.footer():
                theme.action(tr("Close"), on_cancel, kind="quiet")
            return
        reading = readings[work["choice"]]
        description = current()
        assert description is not None
        table = description.data
        theme.status_line(
            summary(reading), "positive" if reading.fits == reading.files else "warning"
        )

        if len(readings) > 1:
            ui.label(tr("How the files are read")).classes("bl-label")
            theme.OptionCards(
                {
                    str(i): {"label": reading_label(r), "text": summary(r), "recommended": i == 0}
                    for i, r in enumerate(readings[:3])
                },
                value=str(work["choice"]),
                on_change=lambda e: choose(int(e.value)),
            )
        else:
            ui.label(reading_label(reading)).classes("bl-help")

        shown = preview(description, work["files"][0]) if work["files"] else None
        if shown is not None:
            with ui.row().classes("items-center gap-2"):
                ui.label(tr("The first file as breathlab reads it")).classes("bl-label")
                theme.local_view_chip()
            columns, rows = shown
            theme.data_table(
                rows,
                columns,
                row_key="t",
                numeric=[c for c, _l in columns if c != "ref"],
                max_height="18rem",
            ).props("dense hide-bottom")

        # --- what the files cannot tell ---------------------------------------------------
        time = next((c for c in table.columns if c.role == "time"), None)
        with theme.form_grid(2):
            if time is not None and time.unit != "datetime":
                theme.select_field(
                    tr("The time column counts"),
                    {k: tr(v) for k, v in _UNITS.items()},
                    time.unit,
                    on_change=lambda e: (answers.update(time_unit=e.value), body.refresh()),
                ).mark("time-unit")
            if table.sample_interval_s is not None:
                theme.number_field(
                    tr("Seconds between two rows"),
                    table.sample_interval_s,
                    min=0.001,
                    on_change=lambda e: answers.update(interval=e.value),
                ).mark("interval")
        ui.label(tr("What is a value?")).classes("bl-label")
        theme.OptionCards(
            {
                RATIO_TO_BASELINE: {
                    "label": tr("Ratio to the baseline"),
                    "term": "G/G0",
                    "text": tr("1 means no change; the sensor-curve analyses need this."),
                },
                "raw": {
                    "label": tr("Raw sensor value"),
                    "text": tr(
                        "A resistance, voltage or count. Such files can be read, but the "
                        "sensor-curve analyses do not use them yet."
                    ),
                },
            },
            value=description.value.quantity,
            on_change=lambda e: answers.update(quantity=e.value),
        )

        # --- please check: never blocks ------------------------------------------------------
        checks = [tr(note) for note in reading.notes]
        checks += [
            tr("{n} files are not read: {reason}", n=n, reason=reason)
            for reason, n in sorted(reading.misfits.items())
        ]
        checks += [
            tr("{n} files with a warning: {warning}", n=n, warning=warning)
            for warning, n in sorted(reading.warnings.items())
        ]
        if checks:
            with theme.card(tr("Please check")):
                for text in checks:
                    theme.status_line(text, "warning")

        with theme.form_grid(2):
            name_field = theme.text_field(
                tr("Name of this format"),
                work.setdefault("name", format_name(extension, taken_names())),
                help=tr("Short name without spaces; projects refer to the format by it"),
                mono=True,
                on_change=lambda e: work.update(name=e.value),
            ).mark("format-name")
            title_field = theme.text_field(
                tr("Description"),
                work.setdefault("title", ""),
                help=tr("e.g. the device and its export function"),
                optional=True,
                on_change=lambda e: work.update(title=e.value),
            )
        with theme.footer():
            theme.action(tr("Cancel"), on_cancel, kind="quiet")
            theme.action(tr("Use this reading"), use, kind="primary", icon="check").mark(
                "use-reading"
            )

    name_field: Any = None
    title_field: Any = None
    with theme.card(
        tr("Teach breathlab the {type} files", type=extension or tr("no extension")),
        tr(
            "breathlab reads all files and shows how it understands them. Check the "
            "result and confirm; nothing is used before that."
        ),
    ):
        holder = ui.column().classes("w-full gap-3")
        with holder:
            body()
    ui.timer(0.05, scan, once=True)
