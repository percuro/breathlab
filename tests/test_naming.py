"""Automatic reading of file names: ID + repeat letter + timepoint (made-up names only)."""

from datetime import datetime
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing import user_simulation
from synth.nos import write_nos

from breathlab.config import load_config
from breathlab.metadata import build_measurements
from breathlab.metadata.naming import (
    NameRule,
    apply_names,
    id_case,
    infer_names,
    preview,
    spelling_variants,
)
from breathlab.planning.project import ProjectState
from breathlab.planning.projects import create_project
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.recognise import marked_name


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def nos_names() -> list[str]:
    names = []
    for i in range(1, 7):
        for rep in "ab":
            for tp in ("", "_T0", "_T1"):
                names.append(f"G{i % 2}/2024031{i}-10{i:02d}_P_{i:03d}{rep}{tp}_SN12345.nos")
    names.append("20240315-1000_P_002a_T0_rerun_SN12345.nos")  # re-run token
    names.append("sample_broken.nos")
    return names


def test_infer_id_with_repeat_and_timepoint() -> None:
    readings = infer_names(nos_names())
    best = readings[0]
    assert best.rule.as_config() == {
        "subject_id": r"[A-Za-z]+_\d+",
        "replicate": "[ab]",
        "replicate_required": True,
        "timepoint": r"[Tt]\d+",
    }
    assert best.example_id == "P_001" and best.subjects == 6
    assert best.matched == len(nos_names()) - 1  # sample_broken has no ID
    assert best.replicates == {"a": 19, "b": 18} and best.timepoints == {"T0": 13, "T1": 12}
    # the ID without its letter prefix is offered as the alternative
    assert readings[1].example_id == "001"
    # the re-run file: 're_12345' is not read as an ID (repeat letter required)
    fields = best.rule.match("20240315-1000_P_002a_T0_rerun_SN12345.nos")
    assert fields == {"subject_id": "P_002", "replicate": "a", "timepoint": "T0"}


def test_infer_ms_names_prefers_id_over_dates_and_polarity() -> None:
    names = [f"{p}_s{i}_bag_2024110{i % 9}-1.mzML" for i in range(1, 12) for p in ("pos", "neg")]
    best = infer_names(names)[0]
    assert best.rule.subject_id == r"[A-Za-z]+\d+[A-Za-z]?" and best.rule.replicate is None
    assert best.subjects == 11 and best.rule.timepoint is None


def test_trailing_letter_without_pairs_stays_part_of_the_id() -> None:
    # every ID has exactly one letter: not a repeat
    names = [f"run_k{i}{chr(97 + i)}_x.nos" for i in range(6)]
    best = infer_names(names)[0]
    assert best.rule.replicate is None and best.example_id == "k0a" and best.subjects == 6


def test_dates_rank_below_ids() -> None:
    names = [f"2024031{i}_{i:02d}.nos" for i in range(1, 9)]
    readings = infer_names(names)
    assert all(r.rule.subject_id == r"\d+[A-Za-z]?" for r in readings)
    assert NameRule(r"\d+").match("sample_7.nos") == {"subject_id": "7"}


def test_spans_mark_id_repeat_and_timepoint() -> None:
    rule = NameRule(r"[A-Za-z]+_\d+", "[ab]", True, r"[Tt]\d+")
    name = "20240101_P_001a_T2_99.nos"
    spans = rule.spans("folder/" + name)
    assert [(name[a:b], f) for a, b, f in spans] == [
        ("P_001", "subject_id"),
        ("a", "replicate"),
        ("T2", "timepoint"),
    ]
    html = marked_name("<b>_P_001a.nos", [(4, 9, "subject_id")])
    assert html.startswith("&lt;b&gt;_<span") and 'bl-hl-subject_id">P_001</span>' in html


def test_preview_checks() -> None:
    rule = NameRule(r"[A-Za-z]+_?\d+", "[ab]", False, r"[Tt]\d+")
    files = [
        "x_P_001a_T0.nos",
        "x_P_001b_T0.nos",
        "x_P001a_T1.nos",  # spelled without '_'
        "x_P_002a.nos",  # only one repeat letter
        "x_P_002a_1.nos",  # same measurement twice
        "notes.nos",
    ]
    result = preview(rule, files, id_case(["P_001"]))
    assert result.unmatched == ["notes.nos"]
    assert result.variants == [["P001", "P_001"]]
    assert result.single_replicate == ["P001", "P_002"]
    assert result.duplicates == [("P_002 a", 2)]
    assert result.subjects == 3
    assert spelling_variants(["p_01", "P1", "m_2"]) == [["P1", "p_01"]]


def make_files(root: Path) -> list[str]:
    names = [
        "20240312-1015_P_001a_T0_SN12345.nos",
        "20240312-1030_P_001b_T0_SN12345.nos",
        "20240313-0900_p_002A_SN12345.nos",  # lower-case ID, upper-case letter
        "20240313-0910_P_002b_SN12345.nos",
        "20240313-0950_P_002b_SN12345.nos",  # recorded twice
        "notes.nos",
    ]
    for i, name in enumerate(names[:-1]):
        write_nos(root / name, start=datetime(2024, 3, 12, 10, i), seed=i, version="2.3")
    (root / names[-1]).write_text("not a measurement", encoding="utf-8")
    return names


def test_names_config_end_to_end(tmp_path: Path) -> None:
    data = tmp_path / "data"
    names = make_files(data)
    path = create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", data)
    state = ProjectState(path)
    best = infer_names(names)[0]
    case = id_case([best.example_id])
    apply_names(state, "enose", best.rule, case, keep_latest=True)
    state.save()
    config = load_config(path).config
    assert config.sources[0].names is not None and config.sources[0].layouts == []
    m = build_measurements(config, hash_files=False)
    table = m.table.set_index("file")
    assert set(table["subject_id"]) == {"P_001", "P_002"}
    assert table.loc["20240313-0900_p_002A_SN12345.nos", "replicate"] == "a"
    assert table.loc["20240312-1015_P_001a_T0_SN12345.nos", "timepoint"] == "T0"
    assert len(table) == 4  # one of the two recordings of P_002 b kept
    assert m.files.set_index("file").loc["notes.nos", "status"] == "excluded"


def test_names_and_layouts_exclusive(tmp_path: Path) -> None:
    from breathlab.config.errors import ConfigError

    path = tmp_path / "c.yaml"
    path.write_text(
        "sources:\n  - id: s\n    root: .\n    reader: nos\n    layouts: ['{subject_id}.nos']\n"
        "    names: {subject_id: '\\d+'}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="either 'names'"):
        load_config(path)


@pytest.mark.anyio
async def test_files_page_reads_names_and_saves(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_files(data)
    path = create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", data)
    ctx = Ctx(ProjectState(path))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        user.find(marker="change-data").click()
        await user.should_see("6 files · 2 persons", retries=100)
        await user.should_see("Person ID like P_001")
        await user.should_see("1 file(s) without a recognisable person ID")
        await user.should_see("recorded more than once")
        user.find(kind=ui.button, content="Use this reading").click()
        await user.should_see("File names saved", retries=50)
    config = ctx.state.loaded.config
    assert config.sources[0].names is not None
    assert ctx.state.raw["resolve"]["duplicates"] == "keep_latest"
    assert config.measurement_id.endswith("_{device_id}")


@pytest.mark.anyio
async def test_saved_reading_without_device_is_offered_again(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_files(data)
    path = create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", data)
    state = ProjectState(path)
    best = infer_names(make_files(data))[0]
    state.upsert_item("sources", "enose", {"names": best.rule.as_config()})  # saved by U6
    assert "{device_id}" not in state.loaded.config.measurement_id
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        user.find(marker="change-data").click()
        await user.should_see("Use this reading", retries=100)
        user.find(kind=ui.button, content="Use this reading").click()
        await user.should_see("File names saved", retries=50)
    assert ctx.state.loaded.config.measurement_id.endswith("_{device_id}")
