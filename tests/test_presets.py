"""Golden tests of the shipped presets on synthetic studies (DESIGN §8)."""

import json
from datetime import datetime
from pathlib import Path

import pytest
from synth.study import make_ms_study, make_nos_study

from breathlab.config import load_config
from breathlab.metadata import build_measurements, check_config


def load(write_config, preset: str, source: str, root: Path, extra: str = ""):
    text = f"use: preset:{preset}\nsources:\n  - {{id: {source}, root: {root}}}\n{extra}"
    loaded = load_config(write_config(text))
    assert not [p for p in check_config(loaded.config) if p.severity == "error"]
    return loaded.config


def issues(m, kind: str) -> list[str]:
    return sorted(m.issues.loc[m.issues["kind"] == kind, "file"].tolist())


@pytest.fixture
def study(tmp_path: Path, write_config):
    root = make_nos_study(tmp_path / "study")
    return build_measurements(load(write_config, "example_nos", "enose", root))


def test_nos_measurements(study) -> None:
    table = study.table.set_index("measurement_id")
    assert sorted(table.index) == [
        "abc12_A_T0_enose_12345",
        "abc12_B_T0_enose_12345",
        "qq3_A_T0_enose_12345",
        "xyz7_A_T1_enose_12345",
        "xyz7_A_enose_12345",  # no timepoint -> no collision with T0 files
    ]
    assert table.loc["abc12_B_T0_enose_12345", "replicate"] == "B"  # lower-case 'b' normalised
    assert table.loc["abc12_B_T0_enose_12345", "acquired_at"] == datetime(2024, 3, 12, 10, 30)
    assert bool(table.loc["qq3_A_T0_enose_12345", "rerun"]) is True  # the re-run was kept
    assert (table["device_id"] == "12345").all()
    assert set(table["modality"]) == {"enose"}
    assert len(table["sha256"].unique()) == 5


def test_nos_issues(study) -> None:
    assert issues(study, "fallback_layout") == ["B/20240314-0900_xyz7-A_T1.nos"]
    assert issues(study, "implausible") == ["B/20290315-0900_qq3-A_T0_SN12345.nos"]
    # path date 2029 disagrees with the header; the header wins
    assert "B/20290315-0900_qq3-A_T0_SN12345.nos" in issues(study, "conflict")
    assert issues(study, "superseded") == ["B/20290315-0900_qq3-A_T0_SN12345.nos"]
    assert issues(study, "review") == ["B/20290315-0900_qq3-A_T0_SN12345.nos"]
    assert issues(study, "unmatched") == ["sample_broken.nos"]  # notes.txt is not even included
    assert study.errors.empty
    files = study.files.set_index("file")
    assert files.loc["sample_broken.nos", "reason"] == "no layout matched"
    assert files.loc["B/20240314-0900_xyz7-A_T1.nos", "layout"] == 1


def test_nos_provenance_and_summary_are_id_free(study) -> None:
    prov = study.provenance
    sources = prov[prov["field"] == "acquired_at"]["source"].unique().tolist()
    assert sources == ["header"]
    summary = study.summary()
    assert summary["measurements"] == 5 and summary["subjects"] == 3
    assert summary["sources"]["enose"]["excluded_by_reason"] == {
        "no layout matched": 1,
        "superseded by a later acquisition": 1,
    }
    text = json.dumps(summary)
    for secret in ("abc12", "xyz7", "qq3", "broken"):  # masked shapes only
        assert secret not in text


def test_nos_duplicates_error_mode(tmp_path: Path, write_config) -> None:
    root = make_nos_study(tmp_path / "study")
    config = load(write_config, "example_nos", "enose", root, "resolve: {duplicates: error}\n")
    m = build_measurements(config)
    assert len(issues(m, "duplicate_id")) == 2
    assert not m.errors.empty


@pytest.fixture
def ms(tmp_path: Path, write_config):
    root = make_ms_study(tmp_path / "ms")
    return build_measurements(load(write_config, "example_mzml", "ms", root))


def test_ms_measurements(ms) -> None:
    table = ms.table.set_index("measurement_id")
    assert sorted(table.index) == [
        "ab12_bag_ms_neg",
        "ab12_bag_ms_pos",
        "ab12_direct_ms_pos",
        "cd34_bag_ms_pos",
        "ef56_bag_ms_pos",  # leading letters+digits of the second field
    ]
    kept = table.loc["cd34_bag_ms_pos", "file"]
    assert kept == "pos/pos_cd34_bag_20240313-Sample 2.mzML"  # latest startTimeStamp
    assert table.loc["ab12_bag_ms_neg", "polarity"] == "neg"


def test_ms_issues(ms) -> None:
    assert issues(ms, "superseded") == ["pos/pos_cd34_bag_20240313-Sample 1.mzML"]
    assert issues(ms, "review") == ["pos/pos_cd34_bag_20240313-Sample 1.mzML"]
    assert issues(ms, "conflict") == ["pos/pos_ef56x_20240314.mzML"]  # name vs acquisition date
    assert not any("excluded/" in f for f in ms.files["file"])  # excluded folder ignored
    assert ms.errors.empty


def test_check_config_reports_bad_layout(write_config, tmp_path: Path) -> None:
    text = """
    sources:
      - id: s
        root: .
        reader: nos
        layouts: ["{nope}.nos", "{subject_id"]
        constants: {unknown_field: 1}
        from_header: [n_spectra]
      - id: t
        root: .
        reader: nope
        layouts: ["{subject_id}.x"]
    measurement_id: "{subject_id}_{missing}"
    """
    problems = [str(p) for p in check_config(load_config(write_config(text)).config)]
    joined = "\n".join(problems)
    assert "layouts[0]: unknown field 'nope'" in joined
    assert "layouts[1]: unbalanced" in joined
    assert "unknown field 'unknown_field'" in joined
    assert "cannot provide n_spectra" in joined
    assert "unknown reader 'nope'" in joined
    assert "measurement_id: unknown field 'missing'" in joined


def test_source_without_root_is_rejected(write_config) -> None:
    from breathlab.config import ConfigError

    with pytest.raises(ConfigError, match="'root'"):
        load_config(write_config("use: preset:example_nos\n"))


def test_private_presets_of_this_installation(tmp_path: Path, write_config, monkeypatch) -> None:
    """A file-name scheme kept in <BREATHLAB_HOME>/presets is found by its name."""
    from breathlab.config import ConfigError
    from breathlab.config.loader import saved_presets_dir

    monkeypatch.setenv("BREATHLAB_HOME", str(tmp_path / "home"))
    root = make_nos_study(tmp_path / "study")
    with pytest.raises(ConfigError, match="unknown preset 'mine'"):
        load(write_config, "mine", "enose", root)
    saved_presets_dir().mkdir(parents=True)
    (saved_presets_dir() / "mine.yaml").write_text("use: preset:example_nos\n", encoding="utf-8")
    assert len(build_measurements(load(write_config, "mine", "enose", root)).table) == 5
