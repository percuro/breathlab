"""The data profile (dev log R3): read once, stored next to the config, counts only.
Synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

from test_start import nos, project, timepoint_study

from breathlab import profile
from breathlab.planning.comparison import set_timepoints


def test_the_profile_holds_what_the_project_data_are(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    config = project(tmp_path, root).loaded.config
    found = profile.read(config)
    assert found.kinds == ("channels",)
    source = found.sources["enose"]
    assert (source.files, source.persons, source.kind) == (16, 5, "channels")
    assert source.timepoints == ("T0", "T1") and source.replicates == ("a", "b")
    assert found.measurements == 16 and found.persons == 5 and found.repeats
    comparison = found.comparison
    assert comparison is not None and (comparison.outcome, comparison.design) == (
        "binary",
        "independent",
    )
    assert (comparison.case_persons, comparison.case_measurements) == (3, 12)
    assert comparison.timepoints == {"T0": (3, 2), "T1": (3, 0)}
    assert comparison.shared_persons == 0 and comparison.errors == ()
    assert found.roles == {} and found.health  # no reference samples; the data check ran


def test_persons_on_both_sides_are_counted(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    for name in ("P_001a_T0.nos", "P_001b_T0.nos"):  # a patient measured as a control too
        nos(root / "controls" / name, seed=3)
    state = project(tmp_path, root)
    found = profile.read(state.loaded.config)
    assert found.comparison is not None and found.comparison.shared_persons == 1


def test_the_stored_profile_is_used_until_the_config_or_the_files_change(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    folder = tmp_path / "project"
    first = profile.profile_of(state.loaded.config, folder)
    assert profile.stored(folder) == first
    text = (folder / profile.FILE).read_text(encoding="utf-8")
    assert json.loads(text)["version"] == profile.VERSION
    (folder / profile.FILE).write_text(text.replace('"persons": 5', '"persons": 99'), "utf-8")
    assert profile.profile_of(state.loaded.config, folder).persons == 99  # not read again
    nos(root / "patients" / "P_077a_T0.nos", seed=5)  # a new file: read again
    again = profile.profile_of(state.loaded.config, folder)
    assert again.persons == 6 and again.key != first.key
    set_timepoints(state, ["T0"])  # the comparison changed: read again
    scoped = profile.profile_of(state.loaded.config, folder)
    assert scoped.key != again.key and scoped.comparison.case_measurements < 14
    assert profile.profile_of(state.loaded.config).key == scoped.key  # no folder: not stored


def test_the_profile_names_no_person_and_no_file(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    profile.profile_of(state.loaded.config, tmp_path / "project")
    text = (tmp_path / "project" / profile.FILE).read_text(encoding="utf-8")
    assert "P_0" not in text and ".nos" not in text


def test_the_command_prints_counts_and_stores_the_profile(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from breathlab.cli import app

    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    state.save()
    result = CliRunner().invoke(app, ["profile", str(state.path)])
    assert result.exit_code == 0, result.output
    assert "kind of data: channels" in result.output
    assert "source enose: 16 files, reader nos; names give a person in 16, 5 persons" in (
        result.output
    )
    assert "comparison" in result.output and "patients 3 persons / 12 measurements" in result.output
    assert "timepoint T1: 3 / 0 persons" in result.output
    assert "P_0" not in result.output  # no person named
    assert (state.path.parent / profile.FILE).is_file()
    as_json = CliRunner().invoke(app, ["profile", str(state.path), "--json"])
    assert json.loads(as_json.output)["persons"] == 5
