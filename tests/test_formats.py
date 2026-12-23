"""Format descriptions (dev log M11 parts C and F): the shipped ``.nos`` description
reads every synthetic case exactly like the former coded reader (kept frozen as a test
oracle in ``reference/nos_reader.py``); a plain table is described without code;
descriptions live in the project config. Synthetic files only."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from reference.nos_reader import NosReader
from synth.nos import nos_text, write_nos

from breathlab.config import ConfigError, load_config
from breathlab.io.detect import detect
from breathlab.io.formats.engine import make_reader_class, parse
from breathlab.io.formats.library import (
    FormatError,
    load_description,
    parse_description,
    resolve_reader,
    shipped,
    user_dir,
    user_library,
)
from breathlab.io.readers import RATIO_TO_BASELINE, VALUE_QUANTITY, ReaderError, get_reader
from breathlab.runner import execute_run


def coded():
    """The frozen former reader - the oracle the description is held to."""
    return NosReader()


def described():
    return make_reader_class(shipped()["nos"])()


def same_warning(text: str) -> str:
    """The two readers word three warnings differently; everything else is identical."""
    text = text.replace("more column(s) than channels + flag + t", "more column(s) than described")
    text = text.replace("not expected for version", "not expected for file version")
    return text


# every way the synthetic generator can vary a file
CASES = {
    "v2.3": {},
    "v2.1 DEVB": {"version": "2.1", "device": "DEVB"},
    "v2.1 AIRSENSE": {"version": "2.1"},
    "v2.3 DEVB": {"device": "DEVB"},
    "long": {"n_rows": 120, "seed": 7},
    "unknown version": {"version": "9.9"},
    "declared count": {"channels_declared": 3},
    "no zero flag": {"zero_flag": False},
    "no device info": {"device_info": None},
    "device without firmware": {"device_info": "4711"},
    "device without digits": {"device_info": "PEN"},
    "no start line": {"data_start_line": False},
    "all warnings": {
        "version": "9.9",
        "channels_declared": 3,
        "zero_flag": False,
        "device_info": None,
        "data_start_line": False,
    },
}


@pytest.mark.parametrize("case", list(CASES))
def test_nos_description_reads_like_the_coded_reader(tmp_path: Path, case: str) -> None:
    path = write_nos(tmp_path / "a.nos", **CASES[case])
    old, new = coded().read(path), described().read(path)
    pd.testing.assert_frame_equal(new.signal, old.signal)  # values, order and types
    assert new.header == old.header
    assert sorted(new.warnings) == sorted(same_warning(w) for w in old.warnings)
    old_header, old_warnings = coded().read_header(path)
    new_header, new_warnings = described().read_header(path)
    assert new_header == old_header
    assert sorted(new_warnings) == sorted(same_warning(w) for w in old_warnings)


MUTATIONS = {
    "lf and cp1252": lambda t: t.replace("\r\n", "\n").replace("synthetic file", "Messung grün"),
    "start in the other version's format": lambda t: t.replace(
        "; 12.03.2024 10:15:00", "; 12/03/2024 10:15:00 AM"
    ),
    "start not a date": lambda t: t.replace("; 12.03.2024 10:15:00", "; yesterday"),
    "time goes back": lambda t: t.replace("\t0\t30\r\n", "\t0\t3\r\n"),
    "two zero points": lambda t: t.replace("\t0\t5\r\n", "\t1\t5\r\n"),
    "other interval": lambda t: t.replace("SampleInterval=1", "SampleInterval=2"),
    "blank lines in data": lambda t: t.replace("\t0\t10\r\n", "\t0\t10\r\n\r\n"),
    "section twice": lambda t: t + "\r\n[FileInfo]\r\nNote=x\r\n",
}


@pytest.mark.parametrize("case", list(MUTATIONS))
def test_nos_description_agrees_on_unusual_files(tmp_path: Path, case: str) -> None:
    path = tmp_path / "m.nos"
    encoding = "cp1252" if "cp1252" in case else "utf-8"
    path.write_bytes(MUTATIONS[case](nos_text()).encode(encoding))
    old, new = coded().read(path), described().read(path)
    pd.testing.assert_frame_equal(new.signal, old.signal)
    assert new.header == old.header
    assert sorted(new.warnings) == sorted(same_warning(w) for w in old.warnings)


def truncate_columns(text: str) -> str:
    lines = text.split("\r\n")
    start, end = lines.index("[Data]") + 2, lines.index("[Result]") - 1
    for i in range(start, end):
        lines[i] = "\t".join(lines[i].split("\t")[:5])
    return "\r\n".join(lines)


UNREADABLE = {
    "no data section": (lambda t: t.replace("[Data]", "[Daten]"), "no \\[Data\\]"),
    "no channels section": (lambda t: t.replace("[Channels]", "[Kanäle]"), "no \\[Channels\\]"),
    "no rows": (
        lambda t: t.split("[Data]")[0] + "[Data]\r\n; 12.03.2024 10:15:00\r\n",
        "no rows",
    ),
    "row widths": (lambda t: t.replace("\t0\t59", "\t59"), "different column counts"),
    "non-numeric": (lambda t: t.replace("\t1\t0\r\n", "\tx\t0\r\n", 1), "non-numeric"),
    "too few columns": (truncate_columns, "fewer than"),
}


@pytest.mark.parametrize("case", list(UNREADABLE))
def test_nos_description_refuses_what_the_coded_reader_refuses(tmp_path: Path, case: str) -> None:
    mutate, message = UNREADABLE[case]
    path = tmp_path / "bad.nos"
    path.write_bytes(mutate(nos_text()).encode("utf-8"))
    for reader in (coded(), described()):
        with pytest.raises(ReaderError, match=message):
            reader.read(path)
    with pytest.raises(ReaderError, match="cannot read"):
        described().read(tmp_path / "missing.nos")


def test_described_reader_class() -> None:
    description = shipped()["nos"]
    cls = make_reader_class(description)
    assert cls is make_reader_class(description)  # one class per description
    assert cls.name == "nos" and cls.kind == "channels" and cls.extensions == (".nos",)
    assert cls.header_fields == NosReader.header_fields
    changed = description.model_copy(deep=True)
    changed.data.warn_rest = False
    other = make_reader_class(changed)
    assert other is not cls and other.version != cls.version  # cached signals are re-read
    assert cls.version.startswith("d1.")


def test_inspect_structure_like_the_coded_reader(tmp_path: Path) -> None:
    path = write_nos(tmp_path / "a.nos", device="DEVB", version="2.1")
    old, new = coded().describe(path), described().describe(path)
    for key in (
        "sections",
        "channels",
        "sensors",
        "settings",
        "unnamed_channels",
        "data_columns",
        "data_rows",
        "t_range",
        "zero_point_rows",
        "start_time_parsed",
        "warnings",
    ):
        assert new[key] == old[key], key
    assert new["variant"] == old["version"] == "2.1"
    assert ("device_id" in new["header_fields_found"]) == old["device_number_found"]
    assert ("firmware" in new["header_fields_found"]) == old["firmware_found"]


# --- a plain table, described without code ----------------------------------------------

LAB_CSV = """
format: 1
id: lab_csv
title: Lab eNose export
match: {extensions: [.csv], header_contains: [Timestamp, S1]}
datetime_formats: []
data:
  header_rows: 1
  delimiter: ";"
  decimal: ","
  quote: '"'
  missing: ["", "NA"]
  columns:
    - {name: Timestamp, role: time, unit: datetime, formats: ["%d.%m.%Y %H:%M:%S"]}
    - {pattern: 'S\\d+', role: signal}
    - {name: Comment, role: ignore}
  reference: first_row
value: {quantity: ratio_to_baseline}
"""


def write_lab_csv(path: Path, seconds: int = 5, seed: int = 0, step: int = 1) -> Path:
    rng = np.random.default_rng(seed)
    lines = ['Timestamp;S1;S2;S3;"Comment"']
    for i in range(seconds + 1):
        stamp = datetime(2024, 3, 12, 10, 15, i * step).strftime("%d.%m.%Y %H:%M:%S")
        values = [1.0] * 3 if i == 0 else list(1 + rng.random(3))
        cells = [f"{v:.4f}".replace(".", ",") for v in values]
        lines.append(";".join([stamp, *cells, '"ok; fine"']))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def lab_description():
    return parse_description(yaml.safe_load(LAB_CSV))


def test_plain_table_with_header_row_and_time_stamps(tmp_path: Path) -> None:
    path = write_lab_csv(tmp_path / "m.csv", seconds=5)
    parsed = parse(lab_description(), path)
    assert list(parsed.signal.columns) == ["t_s", "sensor", "value", "zero_point"]
    assert parsed.header["sensors"] == ["S1", "S2", "S3"]  # the quoted comment is ignored
    assert parsed.signal["t_s"].drop_duplicates().tolist() == [0, 1, 2, 3, 4, 5]
    assert parsed.signal.loc[parsed.signal["t_s"] == 0, "zero_point"].all()
    assert parsed.signal.loc[parsed.signal["t_s"] > 0, "zero_point"].sum() == 0
    assert parsed.signal["value"].between(1, 2).all()  # decimal comma read
    assert parsed.header["acquired_at"] == datetime(2024, 3, 12, 10, 15, 0)
    assert parsed.header[VALUE_QUANTITY] == RATIO_TO_BASELINE
    assert parsed.header["t_last"] == 5 and parsed.header["n_rows"] == 6
    assert parsed.warnings == []
    assert parsed.structure["data_columns"] == 5


def test_table_details(tmp_path: Path) -> None:
    description = lab_description()
    path = write_lab_csv(tmp_path / "m.csv")
    text = path.read_text(encoding="utf-8")
    missing = tmp_path / "na.csv"
    missing.write_text(text.replace(text.splitlines()[2].split(";")[1], "NA", 1), encoding="utf-8")
    assert parse(description, missing).signal["value"].isna().sum() == 1
    bad = tmp_path / "bad.csv"
    bad.write_text(text.replace("12.03.2024", "2024-03-12"), encoding="utf-8")
    with pytest.raises(ReaderError, match="time stamps fit none"):
        parse(description, bad)
    no_signal = tmp_path / "other.csv"
    no_signal.write_text("Timestamp;A;B\n12.03.2024 10:15:00;1;2\n", encoding="utf-8")
    with pytest.raises(ReaderError, match="no column for the described signal"):
        parse(description, no_signal)
    # no time column: row number x interval; minutes are converted to seconds
    plain = parse_description(
        {
            "id": "rows",
            "data": {
                "delimiter": ",",
                "columns": [{"index": 0}, {"index": 1}],
                "sample_interval_s": 0.5,
            },
        }
    )
    table = tmp_path / "rows.txt"
    table.write_text("1.0,2.0\n1.5,2.5\n1.7,2.7\n", encoding="utf-8")
    parsed = parse(plain, table)
    assert parsed.signal["t_s"].drop_duplicates().tolist() == [0.0, 0.5, 1.0]
    assert parsed.header["sensors"] == ["column1", "column2"]
    assert not parsed.signal["zero_point"].any()  # reference: none
    minutes = parse_description(
        {
            "id": "minutes",
            "data": {
                "delimiter": ",",
                "columns": [{"index": 0, "role": "time", "unit": "min"}, {"index": 1}],
            },
        }
    )
    assert parse(minutes, table).signal["t_s"].tolist() == [60, 90, 102]


def test_descriptions_are_validated() -> None:
    with pytest.raises(FormatError, match="exactly one of"):
        parse_description({"id": "x", "data": {"columns": [{"index": 0, "name": "a"}]}})
    with pytest.raises(FormatError, match="sample_interval_s"):
        parse_description({"id": "x", "data": {"columns": [{"index": 0}]}})
    with pytest.raises(FormatError, match="header_rows"):
        parse_description({"id": "x", "data": {"columns": [{"name": "a"}], "sample_interval_s": 1}})
    with pytest.raises(FormatError, match="needs a 'channels' list"):
        parse_description(
            {"id": "x", "data": {"columns": [{"from_channels": True}], "sample_interval_s": 1}}
        )
    with pytest.raises(FormatError, match="group"):
        parse_description(
            {
                "id": "x",
                "layout": {"section": "^\\[.*\\]$"},
                "data": {"columns": [{"index": 0}], "sample_interval_s": 1},
            }
        )
    with pytest.raises(FormatError, match="Extra inputs"):
        parse_description({"id": "x", "data": {"columns": [{"index": 0}]}, "script": "rm"})


def test_library_and_resolution(tmp_path: Path, write_config, breathlab_home: Path) -> None:
    assert set(shipped()) == {"nos"}
    assert user_library() == {}
    user_dir().mkdir(parents=True)
    (user_dir() / "lab_csv.yaml").write_text(LAB_CSV, encoding="utf-8")
    (user_dir() / "broken.yaml").write_text("id: [", encoding="utf-8")
    assert set(user_library()) == {"lab_csv"}  # the broken file is left out
    with pytest.raises(FormatError, match=r"broken\.yaml"):
        load_description(user_dir() / "broken.yaml")
    assert get_reader("nos") is None  # part F: no coded reader, the description answers
    assert resolve_reader("nos") is make_reader_class(shipped()["nos"])
    assert resolve_reader("lab_csv").name == "lab_csv"  # type: ignore[union-attr]
    assert resolve_reader("unknown") is None
    # content detection also asks the described formats
    found = detect(write_lab_csv(tmp_path / "data" / "m.csv"))
    assert found.reader == "lab_csv" and found.confidence == 0.9
    other = tmp_path / "data" / "labels.csv"
    other.write_text("ID;Group\na;b\n", encoding="utf-8")
    assert detect(other).reader == "lab_csv" and detect(other).confidence == 0.5  # extension


def config_with_format(root: Path, step: str = "enose.curve") -> str:
    description = "\n".join("    " + line for line in LAB_CSV.strip().splitlines())
    return f"""
name: described
formats:
  lab_csv:
{description}
sources:
  - id: s
    root: {root}
    reader: lab_csv
    include: "**/*.csv"
    layouts: ["**/{{subject_id}}.csv"]
    from_header: [acquired_at]
pipeline:
  steps:
    - {{id: measurements, step: ingest.measurements}}
    - {{id: signals, step: ingest.signals}}
    - {{id: features, step: {step}}}
"""


def test_project_with_its_own_format_runs(tmp_path: Path, write_config) -> None:
    root = tmp_path / "data"
    for i in range(3):
        write_lab_csv(root / f"p{i}.csv", seed=i)
    config = write_config(config_with_format(root))
    loaded = load_config(config)
    assert loaded.config.formats["lab_csv"].title == "Lab eNose export"
    assert "lab_csv" in loaded.resolved["formats"]  # part of the run snapshot
    outcome = execute_run(config)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "enose curve: 3 measurements x 15 values (3 sensors x 5 seconds)" in log
    snapshot = yaml.safe_load((outcome.run.path / "config.yaml").read_text(encoding="utf-8"))
    assert snapshot["formats"]["lab_csv"]["data"]["decimal"] == ","


def test_config_checks_formats(tmp_path: Path, write_config) -> None:
    text = config_with_format(tmp_path).replace("  lab_csv:\n", "  other:\n", 1)
    with pytest.raises(ConfigError, match="both must be the same"):
        load_config(write_config(text))
    unknown = config_with_format(tmp_path).replace("reader: lab_csv", "reader: nothing")
    from breathlab.runner import check_all

    _pipeline, problems = check_all(load_config(write_config(unknown)))
    assert any("unknown reader 'nothing'" in p.message for p in problems)
