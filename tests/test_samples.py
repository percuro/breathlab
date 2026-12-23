"""Reference samples - QC, blank, room air - in the data model (dev log M19 part A).
Synthetic data only."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synth.nos import write_nos
from test_ml import SMOKE, config, enose_study
from test_qc import ctx
from test_validation import measurements

from breathlab.config.models import RunConfig, SamplesConfig, SplitConfig
from breathlab.features import ROLE_COLUMN, FeatureSet, study_mask
from breathlab.metadata.samples import add_sample_roles, sample_roles
from breathlab.preprocess import normalise as norm
from breathlab.preprocess.fusion import JoinFeatures, JoinParams
from breathlab.preprocess.steps import (
    AggregateParams,
    AggregateReplicates,
    GlobalNormaliseParams,
    GlobalPrevalenceParams,
    Normalise,
    PickReplicate,
    PickReplicateParams,
    PrevalenceFilterStep,
)
from breathlab.report.summary import read_section
from breathlab.runner import execute_run


def test_roles_from_the_sample_type_field() -> None:
    table = pd.DataFrame({"sample_type": ["bag", "QC", None, "blank", "room_air", "direct"]})
    roles = sample_roles(table, SamplesConfig(), {})
    assert roles.tolist() == ["study", "qc", "study", "blank", "room_air", "study"]
    custom = SamplesConfig(field="kind", roles={"qc": ["pool", "PoolQC"], "blank": ["zero"]})
    other = pd.DataFrame({"kind": ["pool", "poolqc", "zero", "qc"]})
    assert sample_roles(other, custom, {}).tolist() == ["qc", "qc", "blank", "study"]
    assert (sample_roles(pd.DataFrame({"x": [1]}), SamplesConfig(), {}) == "study").all()
    with pytest.raises(ValueError, match="listed for qc and blank"):
        SamplesConfig(roles={"qc": ["x"], "blank": ["X"]})


def test_role_column_only_with_reference_samples() -> None:
    m = measurements([("m1", "p1", "2024-03-01"), ("m2", "p2", "2024-03-02")])
    same, counts = add_sample_roles(m, SamplesConfig(), {})
    assert same is m and ROLE_COLUMN not in same.table and counts == {"study": 2}
    m.table["sample_type"] = ["bag", "qc"]
    out, counts = add_sample_roles(m, SamplesConfig(), {})
    assert out.table[ROLE_COLUMN].tolist() == ["study", "qc"]
    assert counts == {"qc": 1, "study": 1}
    assert study_mask(out.table).tolist() == [True, False]


def test_reference_samples_are_never_cohort_members() -> None:
    from breathlab.cohort.assign import assign_cohorts

    m = measurements([("m1", "p1", "2024-03-01"), ("m2", "p2", "2024-03-02")])
    m.table["sample_type"] = ["bag", "direct"]
    qc = pd.DataFrame(
        {"measurement_id": ["q1"], "subject_id": ["qc"], "sample_type": ["qc"]}
    ).assign(acquired_at=pd.Timestamp("2024-03-01"))
    m.table = pd.concat([m.table, qc], ignore_index=True)
    m.files = pd.DataFrame(columns=["source", "file", "status", "reason", "layout"])
    m, _ = add_sample_roles(m, SamplesConfig(), {})
    cfg = RunConfig.model_validate(
        {
            "cohorts": {
                "bags": {
                    "members": "all",
                    "unassigned": "error",
                    "rules": {
                        "bag": {"where": {"sample_type": "bag"}},
                        "direct": {"where": {"sample_type": "direct"}},
                    },
                }
            }
        }
    )
    cohorts = assign_cohorts(m, cfg)
    assert cohorts.errors.empty  # the QC sample is no unassigned member
    assert set(cohorts.assignments["measurement_id"]) == {"m1", "m2"}
    assert cohorts.stard["reference_samples"] == {"qc": 1}
    assert cohorts.stard["subjects"] == 2


def reference_block() -> FeatureSet:
    """Six study rows and two QC rows; feature 'b' is positive only in the QC rows."""
    index = pd.Index([f"r{i}" for i in range(8)], name="row_id")
    rows = pd.DataFrame(
        {
            "measurement_ids": [(f"m{i}",) for i in range(8)],
            "n_measurements": 1,
            "subject_id": ["s1", "s1", "s2", "s2", "s3", "s3", "qc", "qc"],
            "replicate": ["A", "B"] * 4,
            "timepoint": "T0",
            ROLE_COLUMN: ["study"] * 6 + ["qc"] * 2,
        },
        index=index,
    )
    rng = np.random.default_rng(3)
    X = pd.DataFrame(
        {
            "a": rng.uniform(1, 2, 8),
            "b": [0, 0, 0, 0, 0, 0, 5, 5],
            "c": rng.uniform(1, 9, 8) * np.array([1] * 6 + [40, 40]),
        },
        index=index,
        dtype=float,
    )
    return FeatureSet(X, rows, pd.DataFrame(index=X.columns))


def test_global_steps_fit_on_study_rows_only(tmp_path: Path) -> None:
    fs = reference_block()
    # 'b' is positive in 2 of 8 rows (25 %) but in none of the study rows
    out = PrevalenceFilterStep(GlobalPrevalenceParams(min_frac=0.2)).run(
        {"features": fs}, ctx(tmp_path)
    )["features"]
    assert list(out.X.columns) == ["a", "c"] and out.fitted["node"]["columns"] == ["a", "c"]
    assert len(out.X) == 8  # the QC rows are kept, only not counted
    pqn = Normalise(GlobalNormaliseParams(method="pqn")).run({"features": fs}, ctx(tmp_path))
    reference = pqn["features"].fitted["node"]["reference"]
    study = fs.X.iloc[:6].to_numpy()
    expected = norm.pqn_reference(study, True)
    assert np.allclose([reference[c] for c in fs.X.columns], expected)
    # without reference rows nothing changes
    plain = fs.with_X(fs.X.iloc[:6], "study only")
    plain.rows = plain.rows.drop(columns=ROLE_COLUMN)
    again = Normalise(GlobalNormaliseParams(method="pqn")).run({"features": plain}, ctx(tmp_path))
    assert again["features"].fitted["node"]["reference"] == reference


def test_aggregation_and_replicate_choice_keep_reference_rows(tmp_path: Path) -> None:
    fs = reference_block()
    agg = AggregateReplicates(AggregateParams()).run({"features": fs}, ctx(tmp_path))["features"]
    assert len(agg.X) == 3 + 2  # three persons averaged, both QC injections kept
    assert (agg.rows[ROLE_COLUMN] == "qc").sum() == 2
    picked = PickReplicate(PickReplicateParams(which="A")).run({"features": fs}, ctx(tmp_path))
    rows = picked["features"].rows
    assert len(rows) == 3 + 2 and (rows[ROLE_COLUMN] == "qc").sum() == 2


def test_join_on_keys_leaves_reference_rows_out(tmp_path: Path) -> None:
    ms = reference_block()
    ms = AggregateReplicates(AggregateParams()).run({"features": ms}, ctx(tmp_path))["features"]
    enose = reference_block()
    enose = AggregateReplicates(AggregateParams()).run({"features": enose}, ctx(tmp_path))
    enose = enose["features"]
    keep = (enose.rows["subject_id"] != "s1").to_numpy()
    enose = enose.with_X(enose.X[keep], "drop one person")  # different rows: key join
    joined = JoinFeatures(JoinParams()).run({"features": [ms, enose]}, ctx(tmp_path))["features"]
    assert sorted(joined.rows["subject_id"]) == ["s2", "s3"]


def test_reference_samples_are_not_persons_in_a_split() -> None:
    from breathlab.metadata.split import apply_split

    m = measurements(
        [
            ("m1", "p1", "2024-03-01"),
            ("q1", "qc", "2024-03-01"),
            ("m2", "p2", "2024-07-01"),
            ("q2", "qc", "2024-07-01"),  # the same QC token in both parts
        ]
    )
    m.table["sample_type"] = ["bag", "qc", "bag", "qc"]
    m, _ = add_sample_roles(m, SamplesConfig(), {})
    rule = SplitConfig(field="acquired_at", before="2024-06-01")
    dev, counts = apply_split(m, rule, {})
    assert list(dev.table["measurement_id"]) == ["m1", "q1"]
    assert counts["persons_in_both"] == 0 and counts["develop_persons"] == 1


def qc_study_config(tmp_path: Path, write_config, extra: str = "") -> Path:
    """An eNose study of 12 persons with four pooled QC injections in their own folder."""
    root = enose_study(tmp_path, n_subjects=12)
    for i in range(4):  # pooled QC injections, measured between the persons
        write_nos(
            root / "qc" / f"20240312-{1100 + i:04d}_qc{i + 1}-A_T0_SN12345.nos",
            seed=500 + i,
            response=0.7,
            start=datetime(2024, 3, 12, 10, 10 * i),  # 10:00-10:30 around the persons
        )
    layout = (
        "**/{acquired_at:\\\\d{8}|\\\\d{6}}-{_hhmm:\\\\d{4}}_{subject_id}-{replicate}"
        "[_{timepoint}][_{rerun}]_SN{device_id}.nos"
    )
    text = config(root, SMOKE).replace(
        f"sources: [{{id: enose, root: {root / 'raw'}}}]",
        f"""sources:
  - {{id: enose, root: {root / "raw"}}}
  - id: qc
    root: {root / "qc"}
    reader: nos
    include: "**/*.nos"
    constants: {{modality: enose, sample_type: qc}}
    from_header: [acquired_at, device_id, firmware]
    layouts: ["{layout}"]""",
    )
    return write_config(text + extra)


def test_qc_files_run_through_a_standard_pipeline(tmp_path: Path, write_config) -> None:
    config = qc_study_config(
        tmp_path,
        write_config,
        """
    - {id: qcs, step: qc.samples, after: select}
    - {id: qcfilter, step: features.qc_filter, after: qcs, params: {rsd_max: 100, d_ratio_max: null}}
""",
    )
    outcome = execute_run(config)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "sample roles: qc 4, study 24" in log
    assert "QC samples: 4 QC, 24 study rows, 40 features" in log
    assert "QC filter (4 QC samples): 40 ->" in log
    assert "step data (model.dataset)" in log.split("QC filter (4 QC samples)")[1]
    report = (outcome.run.path / "shareable" / "report" / "report.html").read_text(encoding="utf-8")
    assert "Reference samples and quality control (no labels used)" in report
    assert "RSD of the QC samples &lt; 100 %" in report  # the methods draft names the rule
    assert "Fewer QC samples than recommended (at least 5 per batch)" in report
    assert "reference samples: qc" in report  # STARD flow
    shared = outcome.run.path / "shareable"
    roles = json.loads((shared / "measurements" / "sample_roles.json").read_text(encoding="utf-8"))
    assert roles == {"qc": 4, "study": 24}
    assert "12 case / 12 control rows, 6 / 6 subjects" in log  # no QC row in the model
    for name in ("qc_pca.png", "qc_rsd.png"):  # M19 G / U11 B2
        assert list(shared.glob(f"qcs/{name}")), name
    quality = read_section(outcome.run.path, "quality")
    assert [f["kind"] for f in quality["figures"]] == ["qc_pca", "qc_rsd"]


# --- part B: QC metrics and the QC filter --------------------------------------------------
def qc_block(n_qc: int = 6, batches: bool = False) -> FeatureSet:
    """Study rows with a wide spread; QC rows: 'good' precise, 'noisy' imprecise,
    'rare' seldom detected; two blanks with 'contam' high."""
    rng = np.random.default_rng(5)
    n_study = 20
    roles = ["study"] * n_study + ["qc"] * n_qc + ["blank"] * 2
    index = pd.Index([f"r{i}" for i in range(len(roles))], name="row_id")
    study = {
        "good": rng.uniform(10, 100, n_study),
        "noisy": rng.uniform(10, 100, n_study),
        "rare": rng.uniform(10, 100, n_study),
        "contam": rng.uniform(10, 20, n_study),
    }
    qc = {
        "good": 50 + rng.normal(0, 1, n_qc),
        "noisy": 50 * rng.lognormal(0, 0.8, n_qc),
        "rare": np.r_[np.full(2, 40.0), np.zeros(n_qc - 2)],
        "contam": 15 + rng.normal(0, 0.2, n_qc),
    }
    blank = {"good": [0, 0], "noisy": [0, 0], "rare": [0, 0], "contam": [30.0, 32.0]}
    X = pd.DataFrame({k: np.r_[study[k], qc[k], blank[k]] for k in study}, index=index, dtype=float)
    rows = pd.DataFrame(
        {
            "measurement_ids": [(f"m{i}",) for i in range(len(roles))],
            "n_measurements": 1,
            "subject_id": [f"s{i}" for i in range(n_study)] + ["qc"] * n_qc + ["blank"] * 2,
            ROLE_COLUMN: roles,
        },
        index=index,
    )
    if batches:
        rows["batch"] = (["b1", "b2"] * len(roles))[: len(roles)]
    return FeatureSet(X, rows, pd.DataFrame(index=X.columns))


def test_qc_metrics_match_the_definitions() -> None:
    from breathlab.qc.samples import qc_metrics

    fs = qc_block()
    frame, info = qc_metrics(fs.X, fs.rows)
    qc = fs.X.iloc[20:26]
    study = fs.X.iloc[:20]
    assert info == {"qc": 6, "study": 20, "blanks": 2}
    expected_rsd = qc["good"].std(ddof=1) / qc["good"].mean() * 100
    assert frame.loc["good", "rsd"] == pytest.approx(expected_rsd)
    expected_d = qc["good"].std(ddof=1) / study["good"].std(ddof=1) * 100
    assert frame.loc["good", "d_ratio"] == pytest.approx(expected_d)
    assert frame.loc["rare", "detection"] == pytest.approx(100 * 2 / 6)
    assert frame.loc["contam", "blank_ratio"] == pytest.approx(31.0 / study["contam"].median())
    robust, _ = qc_metrics(fs.X, fs.rows, robust=True)
    mad = (qc["good"] - qc["good"].median()).abs().median()
    assert robust.loc["good", "rsd"] == pytest.approx(1.4826 * mad / qc["good"].median() * 100)


def test_qc_filter_keeps_reproducible_features(tmp_path: Path) -> None:
    from breathlab.preprocess.steps import PreprocessError
    from breathlab.qc.samples import QcFilter, QcFilterParams

    fs = qc_block()
    out = QcFilter(QcFilterParams()).run({"features": fs}, ctx(tmp_path))["features"]
    assert list(out.X.columns) == ["good", "contam"]  # noisy: RSD; rare: detection
    assert out.fitted["node"]["columns"] == ["good", "contam"] and len(out.X) == len(fs.X)
    strict = QcFilter(QcFilterParams(blank_ratio_max=1.0)).run({"features": fs}, ctx(tmp_path))
    assert list(strict["features"].X.columns) == ["good"]
    frozen = QcFilter(QcFilterParams(frozen={"columns": ["good", "contam"]}))
    new = fs.with_X(fs.X.iloc[:20], "study only")  # new data need no QC samples
    applied = frozen.run({"features": new}, ctx(tmp_path))["features"]
    assert list(applied.X.columns) == ["good", "contam"]
    few = fs.with_X(fs.X.drop(index=[f"r{i}" for i in range(21, 26)]), "one QC")
    with pytest.raises(PreprocessError, match="1 QC sample"):
        QcFilter(QcFilterParams()).run({"features": few}, ctx(tmp_path))
    no_blank = fs.with_X(fs.X.iloc[:26], "no blanks")
    with pytest.raises(PreprocessError, match="no blank"):
        QcFilter(QcFilterParams(blank_ratio_max=1.0)).run({"features": no_blank}, ctx(tmp_path))
    assert QcFilter(QcFilterParams(rsd_max=None, d_ratio_max=None, detection_min=None)).check() == [
        "every criterion is switched off"
    ]


def test_qc_samples_table_warns_with_few_qc_per_batch(tmp_path: Path) -> None:
    from breathlab.qc.samples import QcSamples, QcSamplesParams

    table = QcSamples(QcSamplesParams()).run({"features": qc_block()}, ctx(tmp_path))["table"]
    values = dict(zip(table.frame["quantity"], table.frame["value"], strict=True))
    assert values["QC samples"] == 6 and values["blank samples"] == 2
    assert "Warning" not in table.notes and "not validated for breath" in table.notes
    assert (tmp_path / "share" / "qc_samples.csv").is_file()
    assert (tmp_path / "share" / "qc_pca.png").is_file()
    assert (tmp_path / "share" / "qc_rsd.png").is_file()
    batched = QcSamples(QcSamplesParams()).run({"features": qc_block(batches=True)}, ctx(tmp_path))[
        "table"
    ]
    assert "Warning: fewer than 5 QC samples in batch(es) b1, b2" in batched.notes
    values = dict(zip(batched.frame["quantity"], batched.frame["value"], strict=True))
    assert values["batch b1: QC samples"] == 3
    none = QcSamples(QcSamplesParams()).run({"features": block_without_qc()}, ctx(tmp_path))
    assert none["table"].notes.startswith("Not computed: 0 QC")


def block_without_qc() -> FeatureSet:
    fs = qc_block()
    return fs.with_X(fs.X.iloc[:20], "study only")
