"""Learning a format from workbooks (dev log R3 part B): the rows of a sheet are read
as tab-separated text, so the format assistant and the generic reader work on them as on
text files. Synthetic files only."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook

from breathlab.io.detect import detect, survey
from breathlab.io.formats.engine import make_reader_class, parse
from breathlab.io.formats.infer import infer_format
from breathlab.io.readers.base import ReaderError
from breathlab.io.text import is_workbook, sheet_names, sheet_text

START = datetime(2024, 3, 12, 10, 15, 0)


def write_book(
    path: Path, seed: int = 0, rows: int = 30, sheet: str = "Messung", stamp: bool = False
) -> np.ndarray:
    """A workbook with a note sheet and a data sheet: time, three sensors as ratios."""
    rng = np.random.default_rng(seed)
    values = np.round(1 + rng.random((rows, 3)), 4)
    values[0, :] = 1.0
    book = Workbook()
    notes = book.active
    notes.title = "Info"
    notes.append(["Device", "X-100"])
    notes.append(["Comment", "synthetic"])
    data = book.create_sheet(sheet)
    data.append(["Timestamp" if stamp else "t", "S1", "S2", "S3"])
    for i in range(rows):
        time = START + timedelta(seconds=i) if stamp else i
        data.append([time, *(float(v) for v in values[i])])
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return values


def test_a_sheet_is_read_as_tab_separated_text(tmp_path: Path) -> None:
    values = write_book(tmp_path / "a.xlsx", rows=3)
    assert is_workbook(tmp_path / "a.xlsx") and sheet_names(tmp_path / "a.xlsx") == [
        "Info",
        "Messung",
    ]
    lines = sheet_text(tmp_path / "a.xlsx", "Messung").splitlines()
    assert lines[0] == "t\tS1\tS2\tS3" and lines[1] == "0\t1\t1\t1"  # whole numbers plain
    assert lines[2].split("\t")[1] == repr(float(values[1, 0]))
    assert sheet_text(tmp_path / "a.xlsx", "Info").splitlines() == [
        "Device\tX-100",
        "Comment\tsynthetic",
    ]
    with pytest.raises(KeyError):
        sheet_text(tmp_path / "a.xlsx", "missing")
    (tmp_path / "b.txt").write_text("t;S1\n", encoding="utf-8")
    assert not is_workbook(tmp_path / "b.txt") and sheet_names(tmp_path / "b.txt") == []


@pytest.mark.parametrize("stamp", [False, True])
def test_a_workbook_format_is_learned_and_read_back(tmp_path: Path, stamp: bool) -> None:
    paths = [tmp_path / f"m{i}.xlsx" for i in range(3)]
    expected = [write_book(path, seed=i, stamp=stamp) for i, path in enumerate(paths)]
    best = infer_format(paths, "sensorbook")[0]
    assert best.fits == 3, best.misfits
    description = best.description
    assert description.text.sheet == "Messung" and description.data.delimiter == "\t"
    for path, values in zip(paths, expected, strict=True):
        parsed = parse(description, path)
        assert parsed.header["sensors"] == ["S1", "S2", "S3"]
        wide = parsed.signal.pivot(index="t_s", columns="sensor", values="value")
        assert np.allclose(wide[["S1", "S2", "S3"]].to_numpy(), values)
        assert list(wide.index[:3]) == [0.0, 1.0, 2.0]
    if stamp:
        assert parse(description, paths[0]).header["acquired_at"] is not None


def test_workbooks_are_offered_for_learning_and_recognised_by_their_sheet(tmp_path: Path) -> None:
    from types import SimpleNamespace

    paths = [tmp_path / "data" / f"m{i}.xlsx" for i in range(3)]
    for i, path in enumerate(paths):
        write_book(path, seed=i)
    group = survey(tmp_path / "data")[0]
    assert group.container == "xlsx" and group.reader is None and group.learnable
    description = infer_format(paths, "sensorbook")[0].description
    project = SimpleNamespace(formats={"sensorbook": description})
    assert detect(paths[0], project).reader == "sensorbook"
    # another workbook (a label table) has the extension but not the sheet
    write_book(tmp_path / "labels.xlsx", sheet="Tabelle1")
    assert detect(tmp_path / "labels.xlsx", project).reader is None
    reader = make_reader_class(description)()
    with pytest.raises(ReaderError, match="no sheet of the described name"):
        reader.read(tmp_path / "labels.xlsx")


def test_a_text_format_keeps_its_digest(tmp_path: Path) -> None:
    """The sheet option is new: descriptions of text files hash as before (the hash is
    part of the signal cache key)."""
    import hashlib
    import json

    from breathlab.io.formats.library import shipped

    nos = shipped()["nos"]
    data = nos.model_dump(mode="json")
    assert data["text"].pop("sheet") is None
    before = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    assert nos.digest() == before


def test_the_assistant_names_the_sheet(tmp_path: Path) -> None:
    from breathlab.ui.format_assistant import files_of, reading_label

    for i in range(2):
        write_book(tmp_path / f"m{i}.xlsx", seed=i)
    best = infer_format(files_of(tmp_path, ".xlsx"), "sensorbook")[0]
    assert reading_label(best).startswith("sheet 'Messung', with a header row")
