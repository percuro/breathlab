"""Signal kinds (DESIGN §4.0, M11 part A): steps and UI depend on the kind of signal a
reader yields, never on a reader's name. A second 'channels' reader that exists only in
this test runs through the eNose steps like the built-in one."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from synth.nos import write_nos

from breathlab.config import load_config
from breathlab.io.formats.library import resolve_reader
from breathlab.io.readers import (
    CHANNELS,
    RATIO_TO_BASELINE,
    SPECTRA,
    VALUE_QUANTITY,
    Reader,
    ReadResult,
    all_readers,
    base,
    get_reader,
    project_kinds,
    reader_kind,
    register_reader,
)
from breathlab.runner import execute_run


class TableReader(Reader):
    """Plain table ``t,S1,S2``; the first row is the reference. Parameters: ``quantity``
    (what the values are) for the tests of the refusals."""

    name = "testtable"
    kind = CHANNELS
    extensions = (".ttab",)
    header_fields = ()

    def _frame(self, path: Path) -> pd.DataFrame:
        return pd.read_csv(path)

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        frame = self._frame(path)
        header = {
            VALUE_QUANTITY: self.params.get("quantity", RATIO_TO_BASELINE),
            "t_last": int(frame["t"].iloc[1:].max()),
        }
        return header, []

    def read(self, path: Path) -> ReadResult:
        frame = self._frame(path)
        frame["zero_point"] = [1] + [0] * (len(frame) - 1)
        long = frame.melt(
            id_vars=["t", "zero_point"], var_name="sensor", value_name="value"
        ).rename(columns={"t": "t_s"})[["t_s", "sensor", "value", "zero_point"]]
        return ReadResult(signal=long, header=self.read_header(path)[0])


@pytest.fixture
def table_reader(monkeypatch: pytest.MonkeyPatch) -> type[Reader]:
    all_readers()  # load the built-in readers first
    monkeypatch.setitem(base._READERS, TableReader.name, TableReader)
    return TableReader


def write_table(path: Path, seconds: int = 5, step: float = 1.0, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds + 1) * step
    frame = pd.DataFrame({"t": t, "S1": 1 + rng.random(len(t)), "S2": 1 - rng.random(len(t)) / 2})
    frame.loc[0, ["S1", "S2"]] = 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def config_text(root: Path, step: str = "enose.curve", reader_params: str = "{}") -> str:
    return f"""
name: kinds
sources:
  - id: s
    root: {root}
    reader: testtable
    reader_params: {reader_params}
    include: "**/*.ttab"
    layouts: ["**/{{subject_id}}.ttab"]
pipeline:
  steps:
    - {{id: measurements, step: ingest.measurements}}
    - {{id: signals, step: ingest.signals}}
    - {{id: features, step: {step}}}
"""


def test_a_reader_must_declare_a_known_kind() -> None:
    class NoKind(Reader):
        name = "nokind"

    class OddKind(Reader):
        name = "oddkind"
        kind = "images"

    for cls in (NoKind, OddKind):
        with pytest.raises(ValueError, match="needs a signal kind"):
            register_reader(cls)
    assert get_reader("nokind") is None and get_reader("oddkind") is None


def test_kinds_of_readers_and_projects(tmp_path: Path, write_config, table_reader) -> None:
    assert reader_kind("mzml") == SPECTRA and reader_kind("nos") == CHANNELS
    assert reader_kind("testtable") == CHANNELS and reader_kind("unknown") is None
    assert project_kinds(None) == []
    loaded = load_config(
        write_config(
            f"""
            name: k
            sources:
              - {{id: a, root: {tmp_path}, reader: mzml, layouts: ["**/{{subject_id}}.mzML"]}}
              - {{id: b, root: {tmp_path}, reader: testtable, layouts: ["**/{{subject_id}}.ttab"]}}
              - {{id: c, root: {tmp_path}, reader: nos, layouts: ["**/{{subject_id}}.nos"]}}
            pipeline: {{steps: [{{id: m, step: ingest.measurements}}]}}
            """
        )
    )
    assert project_kinds(loaded.config) == [SPECTRA, CHANNELS]  # source order, no repeats


def test_nos_header_states_quantity_and_last_second(tmp_path: Path) -> None:
    from breathlab.preprocess.steps import last_second

    path = write_nos(tmp_path / "a.nos", seed=1, n_rows=90)
    reader = resolve_reader("nos")()  # type: ignore[misc]
    header, _warnings = reader.read_header(path)
    assert header[VALUE_QUANTITY] == RATIO_TO_BASELINE
    assert header["t_last"] == last_second(reader.read(path).signal) == 89


@pytest.mark.parametrize("step", ["enose.curve", "enose.features"])
def test_another_channels_reader_runs_through_the_enose_steps(
    tmp_path: Path, write_config, table_reader, step: str
) -> None:
    root = tmp_path / "data"
    for i in range(3):
        write_table(root / f"p{i}.ttab", seed=i)
    outcome = execute_run(write_config(config_text(root, step)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    expected = (
        "enose curve: 3 measurements x 10 values (2 sensors x 5 seconds)"
        if step == "enose.curve"
        else "enose features: 3 measurements x 8 features"
    )
    assert expected in log


@pytest.mark.parametrize("step", ["enose.curve", "enose.features"])
def test_enose_steps_refuse_values_that_are_no_ratios(
    tmp_path: Path, write_config, table_reader, step: str
) -> None:
    root = tmp_path / "data"
    for i in range(2):
        write_table(root / f"p{i}.ttab", seed=i)
    outcome = execute_run(write_config(config_text(root, step, "{quantity: raw}")))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "failed"
    assert f"{step}: 2 of 2 measurements do not hold ratios to the baseline (G/G0)" in log


@pytest.mark.parametrize("step", ["enose.curve", "enose.features"])
def test_enose_steps_refuse_time_points_between_seconds(
    tmp_path: Path, write_config, table_reader, step: str
) -> None:
    root = tmp_path / "data"
    write_table(root / "p0.ttab", seed=0)
    write_table(root / "p1.ttab", seed=1, step=0.5)
    outcome = execute_run(write_config(config_text(root, step)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "failed"
    assert f"{step}: 1 of 2 measurements have time points that are not whole seconds" in log


def test_recording_lengths_come_from_the_reader_header(
    tmp_path: Path, write_config, table_reader
) -> None:
    from breathlab.preprocess.steps import recording_lengths

    root = tmp_path / "data"
    write_table(root / "p0.ttab", seconds=5)
    write_table(root / "p1.ttab", seconds=5)
    write_table(root / "p2.ttab", seconds=9)
    loaded = load_config(write_config(config_text(root)))
    assert recording_lengths(loaded.config)["all"] == {5: 2, 9: 1}


def test_ui_chooses_by_kind(tmp_path: Path, write_config, table_reader) -> None:
    from breathlab.io.detect import survey
    from breathlab.planning.analysis import kind_of
    from breathlab.planning.project import ProjectState
    from breathlab.ui.guide import analysis_choices
    from breathlab.ui.start import count_types, extensions, needs_lengths

    root = tmp_path / "data"
    write_table(root / "p0.ttab")
    write_nos(root / "x.NOS", seed=1)
    assert extensions()[".ttab"] == "testtable"
    assert count_types(survey(root)) == {"testtable": 1, "nos": 1}  # registered extensions
    state = ProjectState(write_config(config_text(root)))
    assert kind_of(state) == CHANNELS and kind_of(ProjectState()) is None
    assert set(analysis_choices(kind_of(state))) == {"curve", "features"}
    assert needs_lengths(state.config)  # sensor curves: the recording length matters
