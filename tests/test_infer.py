"""Inferring format descriptions (dev log M11 part D). Synthetic files only. A reading
must reproduce the generated values exactly, and nothing from a file's cells or name may
appear in a description or on the console."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from reference.nos_reader import NosReader
from synth.nos import write_nos
from synth.text_formats import Shape, render, write
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.io.formats.engine import parse
from breathlab.io.formats.infer import (
    NOTE_DATE,
    NOTE_NO_START,
    NOTE_NO_TIME,
    NOTE_RAW,
    evaluate,
    infer_format,
)
from breathlab.io.formats.library import (
    dump_description,
    load_description,
    shipped,
    user_dir,
    user_library,
)

SECRET = "SUBJ-4711"
runner = CliRunner()


def reads_exactly(reading, path: Path, shape: Shape, seed: int) -> bool:
    _text, expected, seconds = render(shape, seed)
    parsed = parse(reading.description, path)
    if parsed.header["sensors"] != list(expected):
        return False
    for name, values in expected.items():
        got = parsed.signal.loc[parsed.signal["sensor"] == name, "value"].to_numpy()
        if not np.allclose(got, values, rtol=0, atol=1e-9):
            return False
    times = parsed.signal.loc[parsed.signal["sensor"] == next(iter(expected)), "t_s"]
    return bool(np.allclose(times.to_numpy(dtype=float), seconds))


def test_nos_is_learned_from_the_files_alone(tmp_path: Path) -> None:
    """Both file versions and a device with unnamed extra channels: the learned
    description reads every file and returns the signals of the coded reader."""
    paths = [
        write_nos(
            tmp_path / f"f{i}.nos",
            seed=i,
            version="2.1" if i % 2 else "2.3",
            device="DEVB" if i == 3 else "AIRSENSE",
            n_rows=120 if i == 4 else 60,
        )
        for i in range(6)
    ]
    readings = infer_format(paths, "learned")
    best = readings[0]
    assert best.fits == best.files == 6 and best.misfits == {} and best.channels == 10
    assert best.rows == (60, 120)
    description = best.description
    assert description.channels is not None and description.channels.section == "Channels"
    assert description.data.start_line is not None and description.data.reference == "flag"
    assert description.value.quantity == "ratio_to_baseline"
    assert len(description.datetime_formats) == 2  # one per file version
    assert NOTE_DATE in best.notes  # 12/03/2024: day and month could be swapped
    coded = NosReader()  # the frozen former reader, independent of nos.yaml
    for path in paths:
        learned = parse(description, path)
        old = coded.read(path)
        pd.testing.assert_frame_equal(learned.signal, old.signal)
        assert learned.header["acquired_at"] == old.header["acquired_at"]


SHAPES = {
    "csv with header": Shape(),
    "decimal comma": Shape(delimiter=";", decimal=","),
    "tab, no header, time last": Shape(delimiter="\t", header=False, time_last=True),
    "comma, time stamps": Shape(delimiter=",", time="datetime"),
    "milliseconds": Shape(time="ms"),
    "no time column": Shape(time="none"),
    "preamble with start": Shape(preamble=True),
    "flag, setting and note": Shape(flag=True, constant=True, text=True),
    "raw values": Shape(ratio=False),
    "windows export": Shape(delimiter=";", decimal=",", newline="\r\n", encoding="cp1252"),
    "bar separated": Shape(delimiter="|", header=False),
}


@pytest.mark.parametrize("case", list(SHAPES))
def test_typical_exports_are_read_back_exactly(tmp_path: Path, case: str) -> None:
    shape = SHAPES[case]
    paths = [write(tmp_path / f"f{i}.txt", shape, seed=i) for i in range(3)]
    best = infer_format(paths)[0]
    assert best.fits == 3, best.misfits
    assert all(reads_exactly(best, path, shape, i) for i, path in enumerate(paths))
    table = best.description.data
    assert table.delimiter == shape.delimiter and table.decimal in (shape.decimal, ".")
    assert (NOTE_NO_TIME in best.notes) == (shape.time == "none")
    assert (NOTE_RAW in best.notes) == (not shape.ratio)
    has_start = shape.preamble or shape.time == "datetime"
    assert (NOTE_NO_START in best.notes) == (not has_start)
    if has_start:
        assert parse(best.description, paths[0]).header["acquired_at"] is not None
    if shape.flag:
        assert table.reference == "flag"
    elif shape.ratio:
        assert table.reference == "first_row"


shapes = st.builds(
    Shape,
    delimiter=st.sampled_from(["\t", ";", ",", "|"]),
    decimal=st.sampled_from([".", ","]),
    header=st.booleans(),
    time=st.sampled_from(["seconds", "ms", "datetime", "none"]),
    time_last=st.booleans(),
    preamble=st.booleans(),
    flag=st.booleans(),
    constant=st.booleans(),
    text=st.booleans(),
    ratio=st.booleans(),
    channels=st.integers(2, 6),
    rows=st.integers(12, 30),
    newline=st.sampled_from(["\n", "\r\n"]),
    # without a header row nothing says that a time column counts milliseconds: the unit
    # of a time column comes from its name only (the person corrects it in the assistant)
).filter(lambda shape: shape.valid and (shape.header or shape.time != "ms"))


@given(shape=shapes, seed=st.integers(0, 1000))
@settings(
    max_examples=80, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_one_of_the_two_best_readings_reproduces_the_values(
    tmp_path_factory: pytest.TempPathFactory, shape: Shape, seed: int
) -> None:
    folder = tmp_path_factory.mktemp("shapes")
    paths = [write(folder / f"f{i}.dat", shape, seed=seed + i) for i in range(2)]
    readings = infer_format(paths)[:2]
    assert readings, shape
    assert any(
        r.fits == 2 and all(reads_exactly(r, p, shape, seed + i) for i, p in enumerate(paths))
        for r in readings
    ), shape


def test_files_that_do_not_fit_are_counted_by_reason(tmp_path: Path) -> None:
    shape = Shape()
    paths = [write(tmp_path / f"f{i}.csv", shape, seed=i) for i in range(4)]
    wider = write(tmp_path / "wide.csv", Shape(channels=6), seed=9)
    (tmp_path / "words.csv").write_text("just a note\n", encoding="utf-8")
    reading = infer_format([*paths, wider, tmp_path / "words.csv"])[0]
    assert reading.files == 6 and reading.fits == 5  # 'wide' has the named columns too
    assert sum(reading.misfits.values()) == 1
    assert all(SECRET not in reason for reason in reading.misfits)
    assert infer_format([tmp_path / "words.csv"]) == []
    assert infer_format([tmp_path / "missing.csv"]) == []


def test_nothing_from_the_files_reaches_description_or_console(tmp_path: Path) -> None:
    shape = Shape(preamble=True, text=True, secret=SECRET)
    folder = tmp_path / SECRET
    paths = [write(folder / f"{SECRET}_{i}.csv", shape, seed=i) for i in range(3)]
    best = infer_format(paths)[0]
    assert best.fits == 3
    assert SECRET not in dump_description(best.description)
    target = tmp_path / "out" / "learned.yaml"
    result = runner.invoke(
        app,
        ["formats", "infer", str(folder), "--extension", "csv", "--id", "lab", "-o", str(target)],
    )
    assert result.exit_code == 0, result.output
    assert "reading 1: 3 of 3 files read; 4 signal channels; rows 20-20" in result.output
    assert "semicolon-separated, decimal point, header row" in result.output
    assert "start time: found" in result.output
    assert SECRET not in result.output.replace(str(target), "")
    assert SECRET not in target.read_text(encoding="utf-8")
    assert load_description(target).id == "lab"


def test_formats_commands(tmp_path: Path, breathlab_home: Path) -> None:
    folder = tmp_path / "data"
    for i in range(3):
        write(folder / f"f{i}.csv", Shape(), seed=i)
    write_nos(folder / "a.nos", seed=1)
    (folder / "raw.wiff").write_bytes(b"\x00\x01\x02")

    listing = runner.invoke(app, ["formats", "list"]).output
    assert "mzml" in listing and "spectra" in listing and "built-in" in listing
    nos_line = next(line for line in listing.splitlines() if line.startswith("nos "))
    assert "shipped desc." in nos_line and "is used" not in nos_line  # part F: no coded reader
    user_dir().mkdir(parents=True)
    (user_dir() / "nos.yaml").write_text(dump_description(shipped()["nos"]), encoding="utf-8")
    listing = runner.invoke(app, ["formats", "list"]).output
    assert "the shipped description of this name is used" in listing  # saved copy shadowed
    (user_dir() / "nos.yaml").unlink()

    detected = runner.invoke(app, ["formats", "detect", str(folder)]).output
    assert "unknown (can be learned)" in detected and "nos" in detected
    assert any(
        line.split()[:2] == ["1", ".wiff"] and line.endswith("unknown")
        for line in detected.splitlines()
    )

    shown = runner.invoke(app, ["formats", "show", "nos"])
    assert shown.exit_code == 0 and "Airsense PEN3" in shown.output
    assert runner.invoke(app, ["formats", "show", "nothing"]).exit_code == 1

    target = tmp_path / "lab.yaml"
    files = [str(p) for p in sorted(folder.glob("*.csv"))]
    assert (
        runner.invoke(app, ["formats", "infer", *files, "--id", "lab", "-o", str(target)]).exit_code
        == 0
    )
    assert runner.invoke(app, ["formats", "infer", str(folder)]).exit_code == 2  # needs --extension
    assert runner.invoke(app, ["formats", "infer", str(folder / "raw.wiff")]).exit_code == 1

    tested = runner.invoke(app, ["formats", "test", str(target), *files])
    assert tested.exit_code == 0 and "3 of 3 files read" in tested.output
    mixed = runner.invoke(app, ["formats", "test", str(target), *files, str(folder / "a.nos")])
    assert mixed.exit_code == 1 and "not read x1" in mixed.output

    added = runner.invoke(app, ["formats", "add", str(target)])
    assert added.exit_code == 0 and set(user_library()) == {"lab"}
    assert runner.invoke(app, ["formats", "add", str(target)]).exit_code == 1  # exists
    assert runner.invoke(app, ["formats", "add", str(target), "--replace"]).exit_code == 0
    assert "saved desc." in runner.invoke(app, ["formats", "list"]).output
    broken = tmp_path / "broken.yaml"
    broken.write_text("id: x\n", encoding="utf-8")
    assert runner.invoke(app, ["formats", "test", str(broken), *files]).exit_code == 2


def test_evaluate_masks_numbers(tmp_path: Path) -> None:
    paths = [write(tmp_path / f"f{i}.csv", Shape(), seed=i) for i in range(2)]
    description = infer_format(paths)[0].description
    short = tmp_path / "short.csv"
    short.write_text("t;S1;S2;S3;S4\n0;1;1;1;1\n1;1.5;1.2\n", encoding="utf-8")
    reading = evaluate(description, [*paths, short])
    assert reading.fits == 2
    assert list(reading.misfits) == ["the table rows have different column counts: [N, N]"]
