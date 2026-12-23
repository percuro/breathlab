"""Decoding of text files whose encoding is not declared."""

from __future__ import annotations

import codecs
from pathlib import Path

_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def guess_encoding(payload: bytes, *, partial: bool = False) -> str:
    """Encoding of ``payload``: by its byte order mark, else UTF-8 if it decodes, else
    cp1252 (the usual encoding of instrument software on Windows), else latin-1, which
    accepts every byte. ``partial``: the payload is the head of a file and may end inside
    a multi-byte character."""
    for bom, encoding in _BOMS:
        if payload.startswith(bom):
            return encoding
    for cut in range(4 if partial else 1):  # a character has up to 4 bytes
        try:
            payload[: len(payload) - cut].decode("utf-8")
            return "utf-8"
        except UnicodeDecodeError:
            continue
    try:
        payload.decode("cp1252")
        return "cp1252"
    except UnicodeDecodeError:
        return "latin-1"


def decode(payload: bytes) -> str:
    """Text of a whole file in its guessed encoding (never fails)."""
    return payload.decode(guess_encoding(payload), errors="replace")


# --- workbooks ---------------------------------------------------------------------------
CELL = "\t"  # cells of a sheet row are joined by tabs (cell text never holds one)


def is_workbook(path: Path) -> bool:
    """An xlsx workbook (a zip archive that holds ``xl/workbook.xml``)."""
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            return "xl/workbook.xml" in archive.namelist()
    except (zipfile.BadZipFile, OSError):
        return False


def sheet_names(path: Path) -> list[str]:
    """The sheets of a workbook, in their order (empty: not a readable workbook)."""
    from openpyxl import load_workbook

    try:
        book = load_workbook(path, read_only=True, data_only=True)
    except Exception:  # openpyxl raises many types for a damaged file
        return []
    try:
        return list(book.sheetnames)
    finally:
        book.close()


def _cell(value: object) -> str:
    from datetime import date, datetime, time

    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    if isinstance(value, float):
        return repr(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    return " ".join(str(value).split())  # no tab or line break inside a cell


def sheet_text(path: Path, sheet: str) -> str:
    """A sheet of a workbook as text, so the readers of text tables read it: one line
    per row, cells joined by tabs, numbers with a decimal point, date-times as
    ``YYYY-MM-DD HH:MM:SS``, empty cells empty (cached values of formulas)."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet not in book.sheetnames:
            raise KeyError(sheet)
        lines = []
        for row in book[sheet].iter_rows(values_only=True):
            cells = [_cell(value) for value in row]
            while cells and not cells[-1]:
                cells.pop()
            lines.append(CELL.join(cells))
        return "\n".join(lines)
    finally:
        book.close()
