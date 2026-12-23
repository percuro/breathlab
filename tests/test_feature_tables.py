"""Feature tables (dev log M13): one file with ready features of many samples.
Synthetic tables only."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.config import ConfigError, load_config
from breathlab.metadata import build_measurements
from breathlab.metadata.feature_tables import FeatureTableError, read_feature_table
from breathlab.runner import execute_run

SECRET = "SUBJ-4711"


def table_config(path: Path, **options) -> SimpleNamespace:
    """What ``read_feature_table`` needs, with the defaults of the config model."""
    defaults = dict(
        path=path,
        format="auto",
        orientation="rows",
        sample_id=None,
        feature_id=None,
        features=[],
        exclude=[],
        sheet=0,
        delimiter=None,
        decimal=".",
        encoding=None,
        na_values=["", "NA", "n/a", "-"],
    )
    return SimpleNamespace(**{**defaults, **options})


def peak_frame(n: int = 12, features: int = 6, seed: int = 0, shift: float = 0.0) -> pd.DataFrame:
    """Samples as rows: name (person + repeat letter), group, features."""
    rng = np.random.default_rng(seed)
    rows = []
    for person in range(n):
        group = "case" if person % 2 == 0 else "control"
        for letter in "ab":
            values = rng.normal(10 + (shift if group == "case" else 0), 1, features)
            rows.append([f"P_{person:03d}{letter}", group, *np.round(values, 4)])
    return pd.DataFrame(
        rows, columns=["Sample", "Group", *[f"mz{60 + i}" for i in range(features)]]
    )


def test_rows_and_columns_orientation_give_the_same_matrix(tmp_path: Path) -> None:
    frame = peak_frame()
    by_rows = tmp_path / "rows.csv"
    frame.to_csv(by_rows, index=False)
    table = read_feature_table(table_config(by_rows))
    assert table.values.shape == (24, 6)
    assert list(table.values.index[:2]) == ["P_000a", "P_000b"]
    assert list(table.values.columns) == [f"mz{60 + i}" for i in range(6)]  # 'Group' is text
    assert table.values.dtypes.eq(float).all()

    # samples as columns, with an annotation column, tab-separated (as a MetaboLights MAF)
    features = frame.drop(columns="Group").set_index("Sample").T
    features.insert(0, "name", [f"compound {i}" for i in range(6)])
    by_columns = tmp_path / "columns.tsv"
    features.to_csv(by_columns, sep="\t", index_label="feature")
    other = read_feature_table(table_config(by_columns, orientation="columns"))
    pd.testing.assert_frame_equal(other.values, table.values, check_names=False)
    assert list(other.info.columns) == ["name"] and other.info.loc["mz60", "name"] == "compound 0"

    xlsx = tmp_path / "rows.xlsx"
    frame.to_excel(xlsx, index=False)
    pd.testing.assert_frame_equal(read_feature_table(table_config(xlsx)).values, table.values)

    comma = tmp_path / "comma.csv"
    comma.write_text(frame.to_csv(index=False, sep=";", decimal=","), encoding="utf-8")
    again = read_feature_table(table_config(comma, decimal=",", features=["mz60", "mz61"]))
    pd.testing.assert_frame_equal(again.values, table.values[["mz60", "mz61"]])


def test_missing_values_and_refusals(tmp_path: Path) -> None:
    frame = peak_frame(n=3)
    path = tmp_path / "t.csv"

    def read(changed: pd.DataFrame, **options):
        changed.to_csv(path, index=False)
        return read_feature_table(table_config(path, **options))

    gaps = frame.astype(object)
    gaps.loc[0, "mz60"] = "NA"
    assert read(gaps).values.isna().sum().sum() == 1  # a missing-value token stays missing

    twice = frame.copy()
    twice.loc[1, "Sample"] = twice.loc[0, "Sample"]
    with pytest.raises(FeatureTableError, match="2 rows share their sample name") as error:
        read(twice)
    assert "P_000" not in str(error.value)  # counts only

    words = frame.astype(object)
    words.loc[2, "mz61"] = "high"
    with pytest.raises(FeatureTableError, match=r"1 value\(s\) in the feature columns"):
        read(words, features=["mz60", "mz61"])
    assert "mz61" not in read(words).values.columns  # by default a text column is no feature

    with pytest.raises(FeatureTableError, match="not in the table"):
        read(frame, sample_id="Probe")
    with pytest.raises(FeatureTableError, match="no numeric feature column"):
        read(frame[["Sample", "Group"]])
    with pytest.raises(FeatureTableError, match="cannot read"):
        read_feature_table(table_config(tmp_path / "missing.csv"))


def test_mztab_small_molecule_table(tmp_path: Path) -> None:
    lines = [
        "MTD\tmzTab-version\t2.0.0-M",
        "MTD\tassay[1]\tP_001a",
        "MTD\tassay[1]-sample_ref\tsample[1]",
        "MTD\tassay[2]\tP_002a",
        "MTD\tassay[3]\tP_003a",
        "",
        "SMH\tSML_ID\tSMF_ID_REFS\tchemical_name\tabundance_assay[1]\tabundance_assay[2]"
        "\tabundance_assay[3]\tabundance_study_variable[1]",
        "SML\t1\t1\tacetone\t10.5\t11.5\tnull\t11.0",
        "SML\t2\t2\tisoprene\t3.25\t4.0\t5.0\t4.1",
        "SMF\t1\tignored",
    ]
    path = tmp_path / "study.mzTab"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = read_feature_table(table_config(path))
    assert list(table.values.index) == ["P_001a", "P_002a", "P_003a"]
    assert list(table.values.columns) == ["1", "2"]
    assert table.values.loc["P_002a", "2"] == 4.0 and np.isnan(table.values.loc["P_003a", "1"])
    assert table.info.loc["1", "chemical_name"] == "acetone"
    assert "abundance_study_variable[1]" in table.info.columns  # a summary, not a sample
    path.write_text("MTD\tmzTab-version\t2.0.0-M\n", encoding="utf-8")
    with pytest.raises(FeatureTableError, match="no small-molecule table"):
        read_feature_table(table_config(path))


def test_mwtab_results_block(tmp_path: Path) -> None:
    lines = [
        "#METABOLOMICS WORKBENCH",
        "#MS_METABOLITE_DATA",
        "MS_METABOLITE_DATA:UNITS\tpeak area",
        "MS_METABOLITE_DATA_START",
        "Samples\tP_001a\tP_002a\tP_003a",
        "Factors\tGroup:case\tGroup:control\tGroup:case",
        "acetone\t10.5\t11.5\t9.0",
        "isoprene\t3.25\t4.0\t",
        "MS_METABOLITE_DATA_END",
        "#METABOLITES",
    ]
    path = tmp_path / "study.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = read_feature_table(table_config(path, format="mwtab"))
    assert list(table.values.index) == ["P_001a", "P_002a", "P_003a"]
    assert list(table.values.columns) == ["acetone", "isoprene"]
    assert table.values.loc["P_002a", "acetone"] == 11.5
    assert np.isnan(table.values.loc["P_003a", "isoprene"])
    path.write_text("nothing\n", encoding="utf-8")
    with pytest.raises(FeatureTableError, match="no MS_METABOLITE_DATA block"):
        read_feature_table(table_config(path, format="mwtab"))


def project(tmp_path: Path, write_config, frame: pd.DataFrame, extra: str = "", steps: str = ""):
    path = tmp_path / "data" / "peaks.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return write_config(
        f"""
name: table
feature_tables:
  - id: peaks
    path: {path}
    names: {{subject_id: 'P_\\d+', replicate: '[ab]'}}
    constants: {{modality: gcms}}
{extra}
tables:
  - question: q
    path: {path}
    key: {{subject_id: Sample}}
    labels: {{group: Group}}
cohorts:
  q: {{auto_from: group}}
contrasts:
  - {{name: case_vs_control, case: [q.case], control: [q.control], role: headline}}
measurement_id: "{{subject_id}}_{{replicate}}"
pipeline:
  use: [template:standard_table, template:smoke]
  steps:
    - {{id: data, params: {{contrast: case_vs_control}}}}
{steps}
"""
    )


def test_samples_become_measurements(tmp_path: Path, write_config) -> None:
    frame = peak_frame(n=4)
    frame["Sample"] = frame["Sample"].str.replace(r"([ab])$", r"\1", regex=True)
    config = project(tmp_path, write_config, frame)
    # the label table matches persons: its key column holds the ID without the letter
    labels = frame.assign(Sample=frame["Sample"].str[:-1]).drop_duplicates("Sample")
    labels.to_csv(tmp_path / "data" / "labels.csv", index=False)
    text = config.read_text(encoding="utf-8").replace(
        f"path: {tmp_path / 'data' / 'peaks.csv'}\n    key",
        f"path: {tmp_path / 'data' / 'labels.csv'}\n    key",
    )
    config.write_text(text, encoding="utf-8")
    loaded = load_config(config)
    m = build_measurements(loaded.config)
    assert len(m.table) == 8 and m.errors.empty, m.issues
    assert set(m.table["reader"]) == {"table"} and set(m.table["source"]) == {"peaks"}
    assert sorted(m.table["measurement_id"])[:2] == ["P_000_a", "P_000_b"]
    assert m.table["subject_id"].nunique() == 4 and set(m.table["replicate"]) == {"a", "b"}
    assert set(m.table["modality"]) == {"gcms"}
    assert m.table["sha256"].nunique() == 8  # the file plus each row's values
    assert list(m.table["table_sample"])[:2] == ["P_000a", "P_000b"]
    assert len(m.membership) == 8


def test_table_project_runs_and_says_where_the_features_come_from(
    tmp_path: Path, write_config
) -> None:
    frame = peak_frame(n=16, shift=2.0)
    labels = frame.assign(Sample=frame["Sample"].str[:-1]).drop_duplicates("Sample")
    config = project(tmp_path, write_config, frame)
    labels.to_csv(tmp_path / "data" / "labels.csv", index=False)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            f"path: {tmp_path / 'data' / 'peaks.csv'}\n    key",
            f"path: {tmp_path / 'data' / 'labels.csv'}\n    key",
        ),
        encoding="utf-8",
    )
    outcome = execute_run(config)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "measurements: 32 included" in log
    assert "features from table: 32 samples x 6 features" in log
    assert "the features were computed outside breathlab" in log
    assert "P_0" not in log  # sample names stay out of the shareable log
    inputs = (outcome.run.private / "inputs.json").read_text(encoding="utf-8")
    assert inputs.count("peaks.csv") == 1  # one input file, not one per sample

    result = CliRunner().invoke(app, ["import", str(config)])
    assert result.exit_code == 0, result.output
    assert "measurements: 32 (16 subjects)" in result.output


def test_table_problems_are_reported(tmp_path: Path, write_config) -> None:
    frame = peak_frame(n=4)
    frame.loc[1, "Sample"] = frame.loc[0, "Sample"]  # the same sample name twice
    config = project(tmp_path, write_config, frame)
    m = build_measurements(load_config(config).config)
    mine = m.errors[m.errors["source"] == "peaks"]  # (the label table has its own finding)
    assert m.table.empty and list(mine["kind"]) == ["unreadable"]
    assert "share their sample name" in mine["message"].iloc[0]

    ok = peak_frame(n=4)
    ok.loc[1, "Sample"] = "rerun_P_000a"  # another name for the same measurement
    ok.loc[1, "mz60"] = 99.0
    config = project(tmp_path, write_config, ok, extra="resolve: {duplicates: error}")
    m = build_measurements(load_config(config).config)
    mine = m.errors[m.errors["source"] == "peaks"]
    assert set(mine["kind"]) == {"duplicate_id"} and len(mine) == 2  # never 'identical copy'

    with pytest.raises(ConfigError, match="duplicate source / feature table ids"):
        load_config(
            write_config(
                f"""
                name: x
                sources: [{{id: peaks, root: {tmp_path}, reader: nos}}]
                feature_tables: [{{id: peaks, path: {tmp_path / "a.csv"}}}]
                pipeline: {{steps: [{{id: m, step: ingest.measurements}}]}}
                """
            )
        )


def test_features_export_writes_a_data_package(tmp_path: Path, write_config) -> None:
    import json

    frame = peak_frame(n=16, shift=2.0)
    labels = frame.assign(Sample=frame["Sample"].str[:-1]).drop_duplicates("Sample")
    config = project(
        tmp_path,
        write_config,
        frame,
        steps="    - {id: export, step: features.export, after: table}",
    )
    labels.to_csv(tmp_path / "data" / "labels.csv", index=False)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            f"path: {tmp_path / 'data' / 'peaks.csv'}\n    key",
            f"path: {tmp_path / 'data' / 'labels.csv'}\n    key",
        ),
        encoding="utf-8",
    )
    outcome = execute_run(config)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "features exported: 32 rows x 6 features" in log
    folder = outcome.run.private / "nodes" / "export"
    package = json.loads((folder / "datapackage.json").read_text(encoding="utf-8"))
    assert package["profile"] == "tabular-data-package"
    assert [r["name"] for r in package["resources"]] == ["features", "rows", "feature-info"]
    fields = {f["name"]: f["type"] for f in package["resources"][0]["schema"]["fields"]}
    assert fields["row_id"] == "string" and fields["mz60"] == "number"
    exported = pd.read_csv(folder / "features.csv")
    assert exported.shape == (32, 7) and exported.columns[0] == "row_id"
    back = pd.read_parquet(folder / "features.parquet")
    pd.testing.assert_frame_equal(back, exported, check_dtype=False)
    rows = pd.read_csv(folder / "rows.csv")
    assert {"row_id", "subject_id", "measurement_ids"} <= set(rows.columns)
    assert not list((outcome.run.path / "shareable").rglob("features.csv"))  # private only
