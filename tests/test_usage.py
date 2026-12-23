"""What is remembered about using the files of a format (dev log R3 part B): the name
reading and what raw values are, proposed to the next project. Synthetic data."""

from __future__ import annotations

from pathlib import Path

from test_start import RULE, nos, timepoint_study

from breathlab.io.formats.usage import Usage, remember, usage_of
from breathlab.metadata.naming import (
    apply_remembered,
    propose_names,
    remembered_reading,
)
from breathlab.planning.project import ProjectState
from breathlab.planning.projects import create_project


def test_answers_are_kept_per_reader_and_merged(breathlab_home: Path) -> None:
    assert usage_of("nos") == Usage()
    remember("nos", names=RULE.as_config(), id_case="upper")
    remember("nos", raw_signal="resistance")
    remember("other", raw_signal="conductance")
    kept = usage_of("nos")
    assert kept.names == RULE.as_config() and kept.id_case == "upper"
    assert kept.raw_signal == "resistance" and usage_of("other").names is None
    text = (breathlab_home / "formats" / "usage.yaml").read_text(encoding="utf-8")
    assert "nos:" in text and "P_0" not in text  # patterns, never a name


def test_a_file_that_cannot_be_used_means_nothing_is_remembered(breathlab_home: Path) -> None:
    (breathlab_home / "formats").mkdir(parents=True)
    (breathlab_home / "formats" / "usage.yaml").write_text("- not a mapping\n", encoding="utf-8")
    assert usage_of("nos") == Usage()
    (breathlab_home / "formats" / "usage.yaml").write_text(
        "nos: {raw_signal: volts, id_case: Title, names: 3}\n", encoding="utf-8"
    )
    assert usage_of("nos") == Usage()


def test_the_remembered_reading_is_proposed_only_when_it_fits_every_name() -> None:
    names = ["P_001a_T0.nos", "P_001b_T0.nos", "P_002a_T0.nos"]
    assert remembered_reading("nos", names) is None  # nothing remembered yet
    remember("nos", names=RULE.as_config())
    reading = remembered_reading("nos", names)
    assert reading is not None and reading.subjects == 2
    assert propose_names(names, "nos")[0].rule == reading.rule
    other = ["sample-17.nos", "sample-18.nos"]  # another naming: read afresh
    assert remembered_reading("nos", other) is None
    assert propose_names(other, "nos") == propose_names(other)


def test_a_new_project_takes_the_reading_over(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    first = ProjectState(create_project("enose_generic", tmp_path / "a" / "config.yaml", "a", root))
    assert apply_remembered(first, "enose") is None  # first project: the user confirms
    remember("nos", names=RULE.as_config(), id_case="upper")
    second = ProjectState(
        create_project("enose_generic", tmp_path / "b" / "config.yaml", "b", root)
    )
    reading = apply_remembered(second, "enose")
    assert reading is not None and reading.subjects == 5
    assert second.loaded.config.sources[0].names is not None
    assert not [p for p in second.problems if "file names not set up" in str(p)]
    assert apply_remembered(second, "enose") is None  # a source that has a reading keeps it
    nos(root / "patients" / "unnamed.nos", seed=9)  # a file the reading does not fit
    third = ProjectState(create_project("enose_generic", tmp_path / "c" / "config.yaml", "c", root))
    assert apply_remembered(third, "enose") is None


def test_what_raw_values_are_is_remembered_for_the_format(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from breathlab.planning import addons

    state = SimpleNamespace(loaded=SimpleNamespace(config=None), raw={"pipeline": {}})
    monkeypatch.setattr(addons, "_raw_readers", lambda config: ["sensorbox"])
    assert addons.remembered_signal(state) is None and addons.raw_ratio_step(state) is None
    addons.remember_signal(state, "conductance")
    assert usage_of("sensorbox").raw_signal == "conductance"
    assert addons.remembered_signal(state) == "conductance"
    step = addons.raw_ratio_step(state)  # a new project of this format: proposed
    assert step["step"] == "enose.ratio" and step["params"]["signal"] == "conductance"
    assert addons.raw_ratio_step(state, "resistance")["params"]["signal"] == "resistance"
    monkeypatch.setattr(addons, "_raw_readers", lambda config: ["sensorbox", "other"])
    assert addons.remembered_signal(state) is None  # two formats, one answer: ask
