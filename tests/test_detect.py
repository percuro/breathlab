"""Detection by content (dev log M11 part B): containers, reader sniffing, the survey
of a folder. Synthetic files only; nothing here may print names or values."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from synth.mzml import write_mzml
from synth.nos import write_nos
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.io.detect import detect, sniff_container, survey
from breathlab.io.text import decode, guess_encoding


def test_containers_from_the_first_bytes(tmp_path: Path) -> None:
    def container(name: str, payload: bytes) -> tuple[str, str | None]:
        path = tmp_path / name
        path.write_bytes(payload)
        return sniff_container(path)

    assert container("a", b"") == ("empty", None)
    assert container("b", b"\x89HDF\r\n\x1a\n" + b"\x00" * 20) == ("hdf5", None)
    assert container("c", b"CDF\x01" + b"\x00" * 20) == ("netcdf3", None)
    assert container("d", b"CDF\x02" + b"\x00" * 20) == ("netcdf3", None)
    assert container("e", b"\x00\x01\x02\x03binary\x00stuff") == ("binary", None)
    assert container("f", b"t;S1;S2\r\n0;1,0;1,0\r\n") == ("text", "utf-8")
    assert container("g", "Gerät;°C\n".encode("cp1252")) == ("text", "cp1252")
    assert container("h", "\ufefft\tS1\n".encode("utf-8")) == ("text", "utf-8-sig")
    assert container("i", "t\tS1\n0\t1\n".encode("utf-16")) == ("text", "utf-16")
    xml = b'<?xml version="1.0" encoding="utf-8"?>\n<!-- note -->\n<ns:root a="1">'
    assert container("j", xml) == ("xml:root", "utf-8")
    assert container("k", b"PK\x03\x04broken") == ("zip", None)
    with zipfile.ZipFile(tmp_path / "l.xlsx", "w") as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
    assert sniff_container(tmp_path / "l.xlsx") == ("xlsx", None)
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as archive:
        archive.writestr("a.txt", "x")
    assert sniff_container(tmp_path / "m.zip") == ("zip", None)


def test_encoding_of_a_whole_file_and_of_a_cut_head() -> None:
    text = "Messung ä"
    whole = text.encode("utf-8")
    assert guess_encoding(whole) == "utf-8" and decode(whole) == text
    assert guess_encoding(whole[:-1], partial=True) == "utf-8"  # cut inside 'ä'
    latin = "Temperatur 20°".encode("cp1252")  # ends with a byte that is no UTF-8
    assert guess_encoding(latin) == "cp1252" and decode(latin) == "Temperatur 20°"


def test_readers_recognise_their_content_whatever_the_extension(tmp_path: Path) -> None:
    nos = write_nos(tmp_path / "a.nos", seed=1)
    renamed = tmp_path / "export.txt"
    renamed.write_bytes(nos.read_bytes())
    mzml = write_mzml(tmp_path / "run.mzML")
    as_xml = tmp_path / "run.xml"
    as_xml.write_bytes(mzml.read_bytes())
    damaged = tmp_path / "broken.nos"
    damaged.write_text("not a nos file", encoding="utf-8")
    table = tmp_path / "table.csv"
    table.write_text("t,S1\n0,1\n", encoding="utf-8")

    assert detect(nos).reader == "nos" and detect(nos).confidence == 1.0
    assert detect(renamed).reader == "nos"  # content, not extension
    assert detect(mzml).reader == "mzml" and detect(as_xml).reader == "mzml"
    found = detect(damaged)  # the extension alone: still its reader, with less confidence
    assert found.reader == "nos" and found.confidence == 0.5
    unknown = detect(table)
    assert unknown.reader is None and unknown.container == "text" and unknown.encoding == "utf-8"


def test_survey_groups_by_extension(tmp_path: Path) -> None:
    root = tmp_path / "data"
    for i in range(4):
        write_nos(root / "a" / f"f{i}.nos", seed=i)
    for i in range(2):
        (root / "b").mkdir(exist_ok=True)
        (root / "b" / f"t{i}.CSV").write_text("t;S1\n0;1\n", encoding="utf-8")
    (root / "raw.wiff").write_bytes(b"\x00\x01\x02\x00vendor")
    (root / ".hidden.csv").write_text("x", encoding="utf-8")
    (root / ".cache").mkdir()
    (root / ".cache" / "x.nos").write_text("x", encoding="utf-8")
    groups = {g.extension: g for g in survey(root)}
    assert list(groups) == [".nos", ".csv", ".wiff"]  # largest first; hidden left out
    assert groups[".nos"].count == 4 and groups[".nos"].reader == "nos"
    assert groups[".csv"].count == 2 and groups[".csv"].reader is None
    assert groups[".csv"].learnable and groups[".csv"].container == "text"
    assert not groups[".wiff"].learnable and groups[".wiff"].container == "binary"
    assert not groups[".nos"].learnable


def test_inspect_names_the_container_of_an_unknown_file(tmp_path: Path) -> None:
    secret = "SUBJ-4711"
    table = tmp_path / f"{secret}.csv"
    table.write_text(f"id;S1\n{secret};1,0\n", encoding="utf-8")
    renamed = tmp_path / f"{secret}.dat"
    renamed.write_bytes(write_nos(tmp_path / "a.nos", seed=1).read_bytes())
    result = CliRunner().invoke(app, ["inspect", str(table), str(renamed)])
    assert result.exit_code == 1
    assert "file 1: unknown format (container text, utf-8)" in result.output
    assert "file 2 (nos):" in result.output  # recognised by its content
    assert "extension only" not in result.output
    damaged = tmp_path / "x.nos"
    damaged.write_text("[FileInfo]\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["inspect", str(tmp_path / "a.nos"), str(damaged)])
    assert "file 2 (nos): unreadable" in result.output
    assert secret not in result.output.split("file numbers")[0]


@pytest.mark.anyio
async def test_start_page_reports_unknown_formats(tmp_path: Path) -> None:
    from nicegui import ui
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    root = tmp_path / "data"
    root.mkdir()
    for i in range(3):
        (root / f"m{i}.csv").write_text("t;S1\n0;1\n", encoding="utf-8")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/")
        user.find(kind=ui.input, marker="Folder with the measurement files").type(str(root))
        await user.should_see("3 files in a format breathlab does not know yet (.csv)")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_xml_and_hdf5_are_not_offered_for_learning(tmp_path: Path) -> None:
    (tmp_path / "a.xml").write_text("<?xml version='1.0'?><run><v>1</v></run>", encoding="utf-8")
    (tmp_path / "b.h5").write_bytes(b"\x89HDF\r\n\x1a\n" + b"\x00" * 64)
    (tmp_path / "c.txt").write_text("t;S1\n0;1\n1;2\n", encoding="utf-8")
    groups = {g.extension: g for g in survey(tmp_path)}
    assert groups[".txt"].learnable
    assert groups[".xml"].container == "xml:run" and not groups[".xml"].learnable
    assert groups[".h5"].container == "hdf5" and not groups[".h5"].learnable


def test_a_project_brings_its_own_formats_to_the_detection(tmp_path: Path) -> None:
    """A learned format lives in the project config: its files are recognised on a
    computer whose format library does not have it (dev log R3)."""
    from types import SimpleNamespace

    from synth.text_formats import Shape, write

    from breathlab.io.formats.infer import infer_format

    paths = [write(tmp_path / f"f{i}.xyz", Shape(), seed=i) for i in range(3)]
    description = infer_format(paths)[0].description.model_copy(update={"id": "mine"})
    assert detect(paths[0]).reader is None  # no library entry, no project
    project = SimpleNamespace(formats={"mine": description})
    assert detect(paths[0], project).reader == "mine"
    group = survey(tmp_path, config=project)[0]
    assert group.reader == "mine" and not group.learnable
