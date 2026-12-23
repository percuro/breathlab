"""Format assistant in the UI (dev log M11 part E): from a folder of files in an
unknown format to a project that reads them. Synthetic files only."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from nicegui import ui
from nicegui.testing import user_simulation
from synth.text_formats import Shape, write

from breathlab.io.detect import survey
from breathlab.io.formats.infer import infer_format
from breathlab.io.formats.library import shipped, user_library
from breathlab.planning.project import ProjectState
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.format_assistant import (
    adjust,
    files_of,
    format_name,
    name_problem,
    preview,
    reading_label,
    renamed,
    save,
    summary,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def lab_files(
    root: Path, shape: Shape | None = None, n: int = 4, extension: str = ".csv"
) -> list[Path]:
    return [write(root / f"p{i}{extension}", shape or Shape(), seed=i) for i in range(n)]


def test_helpers(tmp_path: Path, breathlab_home: Path) -> None:
    root = tmp_path / "data"
    files = lab_files(root)
    write(root / ".hidden" / "x.csv", Shape())
    write(root / "sub" / "deep.CSV", Shape(), seed=9)
    assert [p.name for p in files_of(root, ".csv")] == [
        "p0.csv",
        "p1.csv",
        "p2.csv",
        "p3.csv",
        "deep.CSV",
    ]
    assert len(files_of(root, ".csv", limit=2)) == 2

    assert format_name(".csv", set()) == "csv_format"
    assert format_name(".csv", {"csv_format"}) == "csv_format_2"
    assert format_name(".7z", set()) == "f_7z_format" and format_name("", set()) == "text_format"
    assert name_problem("lab-export_1") is None
    assert "letters" in (name_problem("1abc") or "") and name_problem("") is not None
    assert "already reads" in (name_problem("nos") or "")  # a built-in / shipped format

    reading = infer_format(files)[0]
    assert summary(reading) == "4 of 4 files read · 4 signal channels · 20 rows per file"
    assert reading_label(reading) == (
        "semicolon-separated, decimal point, with a header row, time in column 't'"
    )
    columns, rows = preview(reading.description, files[0], limit=3)  # type: ignore[misc]
    assert [label for _key, label in columns] == [
        "Time (s)",
        "Reference row",
        "S1",
        "S2",
        "S3",
        "S4",
    ]
    assert len(rows) == 3 and rows[0]["ref"] == "yes" and rows[1]["ref"] == ""
    assert rows[0]["c0"] == 1.0
    assert preview(reading.description, tmp_path / "missing.csv") is None

    changed = adjust(reading.description, time_unit="ms", quantity="raw", interval=5)
    time = next(c for c in changed.data.columns if c.role == "time")
    assert time.unit == "ms" and changed.value.quantity == "raw"
    assert changed.data.sample_interval_s is None  # there is a time column: no interval
    no_time = infer_format(lab_files(tmp_path / "nt", Shape(time="none")))[0].description
    assert adjust(no_time, interval=0.5).data.sample_interval_s == 0.5

    path = save(renamed(reading.description, "lab", "Lab export"))
    assert path.name == "lab.yaml" and user_library()["lab"].title == "Lab export"
    assert "lab" not in shipped()
    assert {g.extension: g.reader for g in survey(root)}[".csv"] == "lab"  # recognised now


@pytest.mark.anyio
async def test_from_unknown_files_to_a_project(tmp_path: Path, breathlab_home: Path) -> None:
    root = tmp_path / "study"
    lab_files(root / "A")
    lab_files(root / "B")
    ctx = Ctx(ProjectState())
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        user.find(kind=ui.input, marker="Folder with the measurement files").type(str(root))
        await user.should_see("8 files in a format breathlab does not know yet (.csv)", retries=100)
        user.find(marker="teach").click()
        await user.should_see(
            "8 of 8 files read · 4 signal channels · 20 rows per file", retries=100
        )
        await user.should_see("The first file as breathlab reads it")
        await user.should_see("Local view")
        await user.should_see("No start time was found in the files.")  # a point to check
        user.find(marker="format-name").clear().type("lab_csv")
        user.find(marker="use-reading").click()
        await user.should_see("Format 'lab_csv' saved.", retries=100)
        await user.should_see("8 eNose files (.csv)", retries=100)  # sensor curves, as found
        assert "lab_csv" in user_library()
        user.find(kind=ui.input, marker="Where to keep the project").clear().type(
            str(tmp_path / "projects")
        )
        user.find(marker="continue").click()
        await user.should_see("Did breathlab understand your data?", retries=100)

    state = ctx.state
    assert state.path is not None
    # what is left to do is the usual for a new project (names, groups) - not the format
    assert not any("reader" in p.message or "format" in p.message for p in state.problems)
    raw = yaml.safe_load(state.path.read_text(encoding="utf-8"))
    assert raw["sources"][0]["reader"] == "lab_csv"
    assert raw["sources"][0]["include"] == ["**/*.csv"]
    assert raw["sources"][0]["from_header"] == ["acquired_at"]  # the format has no device id
    assert raw["formats"]["lab_csv"]["data"]["delimiter"] == ";"  # the project's own copy
    assert state.config.formats["lab_csv"].kind == "channels"


@pytest.mark.anyio
async def test_assistant_asks_what_the_files_cannot_tell(
    tmp_path: Path, breathlab_home: Path
) -> None:
    from breathlab.ui.format_assistant import format_assistant

    root = tmp_path / "raw"
    lab_files(root, Shape(time="none", ratio=False, header=False, delimiter="\t"), extension=".dat")
    saved: list[str] = []

    def page() -> None:
        format_assistant(root, ".dat", saved.append, lambda: None)

    async with user_simulation(root=page) as user:
        await user.open("/")
        await user.should_see("4 of 4 files read")
        await user.should_see("No time column was found: one second per row is assumed.")
        await user.should_see("they are read as raw sensor values")
        await user.should_see("Seconds between two rows")
        user.find(marker="option-ratio_to_baseline").click()  # the user knows better
        user.find(marker="use-reading").click()
        await user.should_see("Format 'dat_format' saved.")
    assert saved == ["dat_format"]
    description = user_library()["dat_format"]
    assert description.value.quantity == "ratio_to_baseline"
    assert description.data.sample_interval_s == 1.0


@pytest.mark.anyio
async def test_assistant_says_when_nothing_can_be_learned(tmp_path: Path) -> None:
    from breathlab.ui.format_assistant import format_assistant

    (tmp_path / "notes.txt").write_text("only words here\n", encoding="utf-8")

    def page() -> None:
        format_assistant(tmp_path, ".txt", lambda _n: None, lambda: None)

    async with user_simulation(root=page) as user:
        await user.open("/")
        await user.should_see("No table of numbers was found in these files.")


@pytest.mark.anyio
async def test_add_source_lists_every_known_format(tmp_path: Path, breathlab_home: Path) -> None:
    save(renamed(infer_format(lab_files(tmp_path / "d"))[0].description, "lab", "Lab export"))
    config = tmp_path / "p" / "config.yaml"
    config.parent.mkdir()
    config.write_text("name: p\n", encoding="utf-8")
    ctx = Ctx(ProjectState(config))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/files")
        user.find(kind=ui.button, content="Add source").click()
        await user.should_see("Sensor curves: Lab export (.csv)")
        await user.should_see("Sensor curves: Airsense PEN3 (.nos)")  # shipped description
        await user.should_see("Mass spectra: mzml (.mzml)")
        await user.should_see("Learn a new format ...")
        user.find(kind=ui.menu_item, marker="Lab export").click()
        user.find(marker="source-id").type("bench").trigger("keydown.enter")
    source = ctx.state.raw["sources"][0]
    assert source["reader"] == "lab" and source["include"] == ["**/*.csv"]
    assert ctx.state.raw["formats"]["lab"]["title"] == "Lab export"
