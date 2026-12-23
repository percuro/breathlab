"""Data fusion (dev log M18): a clinical block, joining blocks, the added value of
breath over a clinical baseline on the same folds. Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_qc import ctx
from test_ui import config_file, study

from breathlab.features import FeatureSet
from breathlab.preprocess.fusion import ClinicalFeatures, ClinicalParams, JoinFeatures, JoinParams
from breathlab.preprocess.steps import PreprocessError


def block(n: int = 6, seed: int = 0, keys: list[tuple[str, str]] | None = None) -> FeatureSet:
    rng = np.random.default_rng(seed)
    keys = keys or [(f"s{i}", "T0") for i in range(n)]
    index = pd.Index([f"r{seed}_{i}" for i in range(len(keys))], name="row_id")
    rows = pd.DataFrame(
        {
            "measurement_ids": [(f"m{seed}_{i}",) for i in range(len(keys))],
            "n_measurements": 1,
            "subject_id": [k[0] for k in keys],
            "timepoint": [k[1] for k in keys],
            "age": rng.integers(30, 70, len(keys)).astype(float),
            "sex": ["f", "m"] * (len(keys) // 2) + ["f"] * (len(keys) % 2),
        },
        index=index,
    )
    X = pd.DataFrame(rng.normal(size=(len(keys), 3)), index=index, columns=["a", "b", "c"])
    return FeatureSet(X, rows, pd.DataFrame(index=X.columns))


def test_clinical_block_on_the_same_rows(tmp_path: Path) -> None:
    fs = block()
    out = ClinicalFeatures(ClinicalParams(fields=["age", "sex"])).run(
        {"features": fs}, ctx(tmp_path)
    )["features"]
    assert list(out.X.columns) == ["age", "sex=m"] and out.X.index.equals(fs.X.index)
    assert out.X["sex=m"].tolist() == [0.0, 1.0] * 3
    state = out.fitted["node"]
    assert state["levels"] == {"sex": ["f", "m"]}
    frozen = ClinicalFeatures(ClinicalParams(fields=["age", "sex"], frozen=state))
    new = block(seed=1)
    new.rows["sex"] = "m"  # one level only in the new data: the stored levels still apply
    applied = frozen.run({"features": new}, ctx(tmp_path))["features"]
    assert list(applied.X.columns) == ["age", "sex=m"] and (applied.X["sex=m"] == 1).all()
    with pytest.raises(PreprocessError, match="no field"):
        ClinicalFeatures(ClinicalParams(fields=["bmi"])).run({"features": fs}, ctx(tmp_path))


def test_join_same_rows_and_by_key(tmp_path: Path) -> None:
    from breathlab.pipeline.step import StepContext

    a, b = block(), block()
    b.X = b.X * 10
    context = StepContext("join", 1, input_sources={"features": ["curve", "clinical"]})
    joined = JoinFeatures(JoinParams()).run({"features": [a, b]}, context)["features"]
    assert list(joined.X.columns) == [
        "curve:a",
        "curve:b",
        "curve:c",
        "clinical:a",
        "clinical:b",
        "clinical:c",
    ]
    assert len(joined.X) == 6
    # two instruments with different rows: joined on person and time point
    ms = block(seed=2, keys=[("s0", "T0"), ("s1", "T0"), ("s2", "T0")])
    enose = block(seed=3, keys=[("s1", "T0"), ("s2", "T0"), ("s3", "T0")])
    both = JoinFeatures(JoinParams()).run({"features": [ms, enose]}, ctx(tmp_path))["features"]
    assert both.rows["subject_id"].tolist() == ["s1", "s2"]
    assert both.rows["measurement_ids"].tolist() == [("m2_1", "m3_0"), ("m2_2", "m3_1")]
    twice = block(seed=4, keys=[("s1", "T0"), ("s1", "T0")])
    with pytest.raises(PreprocessError, match="aggregate the block"):
        JoinFeatures(JoinParams()).run({"features": [ms, twice]}, ctx(tmp_path))


ADDED = """
    - {id: clinical, step: features.clinical, after: cohorts, params: {fields: [age]}}
    - {id: combined, step: features.join, after: clinical, inputs: {features: [curve, clinical]}}
    - {id: data, params: {contrast: asthma}, inputs: {features: combined}}
    - {id: data_clinical, step: model.dataset, after: univariate, params: {contrast: asthma}, inputs: {features: clinical}}
    - id: cv_clinical
      step: model.nested_cv
      after: data_clinical
      inputs: {data: data_clinical}
      params: {outer_k: 3, outer_repeats: 1, inner_k: 3, n_jobs: 1, primary: false, label: Clinical baseline}
      steps:
        - {id: enet_clinical, step: model.enet, params: {grid: {C: [1.0], l1_ratio: [0.5]}}}
    - {id: compare, step: compare.models, after: cv_clinical, params: {thresholds: [0.3, 0.5], n_boot: 200}}
"""


def test_added_value_of_breath_over_a_clinical_baseline(tmp_path: Path) -> None:
    from breathlab.config import load_config
    from breathlab.runner import check_all, execute_run

    path = config_file(study(tmp_path))
    text = path.read_text(encoding="utf-8").replace(
        "use: template:standard_enose", "use: [template:standard_enose, template:smoke]"
    )
    text = text.replace("    - {id: data, params: {contrast: asthma}}\n", ADDED.lstrip("\n"))
    path.write_text(text, encoding="utf-8")
    _pipeline, problems = check_all(load_config(path))
    assert not [p for p in problems if p.severity == "error"], problems
    outcome = execute_run(path)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "join: 2 blocks (curve, clinical)" in log
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "Added value: net benefit" in report and "Clinical baseline" in report
    assert "not comparable" not in report  # the same rows and folds for both models


def test_a_cohort_field_as_clinical_feature_is_refused(tmp_path: Path) -> None:
    from breathlab.config import load_config
    from breathlab.runner import check_all

    path = config_file(study(tmp_path))
    text = path.read_text(encoding="utf-8") + (
        "    - {id: clinical, step: features.clinical, after: cohorts, params: {fields: [diagnosis]}}\n"
    )
    path.write_text(text, encoding="utf-8")
    _pipeline, problems = check_all(load_config(path))
    assert any(
        p.node == "clinical"
        and p.severity == "error"
        and "put the label into the model" in p.message
        for p in problems
    )
