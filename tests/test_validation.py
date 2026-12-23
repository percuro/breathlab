"""Frozen model and its validation on new data (dev log M10) - synthetic data only."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_ml import config, enose_study

from breathlab.config import ConfigError, load_config
from breathlab.features import FeatureSet
from breathlab.ml.steps import AnalysisError
from breathlab.ml.validation import align_features
from breathlab.pipeline.step import StepContext
from breathlab.preprocess.steps import (
    GlobalNormaliseParams,
    GlobalPrevalenceParams,
    Normalise,
    PrevalenceFilterStep,
)
from breathlab.runner import execute_run

DEVELOP = """
pipeline:
  use: [template:standard_enose, template:smoke]
  steps:
    - {id: data, params: {contrast: asthma}}
    - {id: select, step: features.select, after: curve, params: {include: {sensor: [W1C, W5S], t: {max: 20}}}}
    - {id: normalise, step: features.normalise, after: select, params: {method: pqn}}
    - {id: prevalence, step: features.prevalence_filter, after: normalise, params: {min_frac: 0.3}}
    - {id: freeze, step: model.freeze, after: cv}
"""


def feature_set(columns: list[str], values: np.ndarray) -> FeatureSet:
    index = pd.Index([f"r{i}" for i in range(len(values))], name="row_id")
    X = pd.DataFrame(values, index=index, columns=columns)
    rows = pd.DataFrame({"subject_id": [f"p{i}" for i in range(len(values))]}, index=index)
    info = pd.DataFrame({"kind": "ms_bin"}, index=columns)
    return FeatureSet(X, rows, info)


def test_global_steps_record_and_apply_their_state() -> None:
    dev = feature_set(["a", "b", "c"], np.array([[1.0, 0, 2], [2, 0, 4], [3, 1, 1]]))
    ctx = StepContext(node_id="prev", seed=0)
    out = PrevalenceFilterStep(GlobalPrevalenceParams(min_frac=0.5)).run({"features": dev}, ctx)
    state = out["features"].fitted["prev"]
    assert state["columns"] == ["a", "c"]
    # new data: 'b' is everywhere, 'c' absent - the frozen list is applied, not refitted
    new = feature_set(["a", "b"], np.array([[1.0, 1], [2, 1]]))
    frozen = GlobalPrevalenceParams(min_frac=0.5, frozen=state)
    applied = PrevalenceFilterStep(frozen).run({"features": new}, ctx)["features"]
    assert list(applied.X.columns) == ["a"]
    # PQN: the reference of the development rows is applied to new rows
    ctx = StepContext(node_id="norm", seed=0)
    fitted = Normalise(GlobalNormaliseParams(method="pqn")).run({"features": dev}, ctx)
    norm_state = fitted["features"].fitted["norm"]
    assert set(norm_state["reference"]) == {"a", "b", "c"}
    one = feature_set(["a", "b", "c"], np.array([[2.0, 0, 4]]))
    step = Normalise(GlobalNormaliseParams(method="pqn", frozen=norm_state))
    again = step.run({"features": one}, ctx)["features"].X
    assert np.allclose(again.to_numpy(), fitted["features"].X.iloc[[1]].to_numpy())
    assert Normalise(GlobalNormaliseParams(method="total", frozen=norm_state)).check()


def test_alignment_fills_absent_ms_bins_and_refuses_other_features() -> None:
    X = pd.DataFrame({"b": [1.0], "x": [5.0]})
    out, counts = align_features(X, ["a", "b"], ["ms_bin", "ms_bin"])
    assert list(out.columns) == ["a", "b"] and out.iloc[0].tolist() == [0.0, 1.0]
    assert counts == {"model_features": 2, "absent_ms_bins_zero": 1, "extra": 1}
    with pytest.raises(AnalysisError, match="1 of the model's 2 features"):
        align_features(X, ["a", "b"], ["enose", "enose"])


def test_freeze_then_validate_on_new_data(tmp_path: Path, write_config) -> None:
    dev_root = enose_study(tmp_path / "dev")
    dev = execute_run(write_config(config(dev_root, DEVELOP), "dev.yaml"))
    log = (dev.run.logs / "run.log").read_text(encoding="utf-8")
    assert dev.state == "done", log
    package = dev.run.private / "nodes" / "freeze"
    meta = json.loads((package / "package.json").read_text(encoding="utf-8"))
    assert (package / "model.skops").is_file() and not (package / "model.joblib").exists()
    assert meta["schema"] == 2 and meta["format"] == "skops"
    assert "Stored as: skops" in (package / "model_card.md").read_text(encoding="utf-8")
    assert meta["contrast"]["name"] == "asthma" and meta["unit"] == "occasion"
    frozen = {
        s["id"]: s["params"]["frozen"] for s in meta["steps"] if "frozen" in s.get("params", {})
    }
    assert set(frozen) == {"normalise", "prevalence"}
    assert "frozen model Random forest" in log
    assert not re.search(r"\bs1?[0-9]\b", json.dumps(meta))  # no subject IDs in the package
    report = (dev.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "Frozen model: Random forest" in report

    val_root = enose_study(tmp_path / "val", n_subjects=12, seed_offset=1000)
    text = config(val_root, f"validation: {{model: {dev.run.path}}}").replace(
        "name: ml", "name: val"
    )
    loaded = load_config(write_config(text, "val.yaml"))
    ids = [s.id for s in loaded.config.pipeline.steps]
    assert (
        ids[-4:] == ["apply", "validation", "casemix", "report"]
        and "cv" not in ids
        and "freeze" not in ids
    )
    val = execute_run(loaded)
    log = (val.run.logs / "run.log").read_text(encoding="utf-8")
    assert val.state == "done", log
    assert "nothing fitted" in log and "applying the state of the frozen model" in log
    snapshot = (val.run.path / "config.yaml").read_text(encoding="utf-8")
    assert "model.apply" in snapshot and "frozen:" in snapshot  # what ran, in the run folder
    report = (val.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    for heading in (
        "Validation: Random forest, contrast asthma",
        "External validation",
        "classification at the frozen threshold",
        "recalibration",
        "development vs validation data",
        "calibration-in-the-large",
        "Small validation set",
    ):
        assert heading in report, heading
    text = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", report)
    assert not re.search(r"\bs1?[0-9]\b", text)
    predictions = pd.read_csv(val.run.private / "nodes" / "apply" / "predictions.csv")
    assert len(predictions) == 24  # 12 persons x A/B, per row (private)
    tables = json.loads(
        (val.run.shareable / "report" / "tables" / "index.json").read_text(encoding="utf-8")
    )
    assert any(t["title"].startswith("Validation: Random forest") for t in tables)
    for heading in ("case mix, development vs validation", "score drift", "SD ratio"):
        assert heading in report, heading
    assert "age" in report and "Model evaluation (validation)" in report  # TRIPOD row
    summary = json.loads(
        (val.run.shareable / "report" / "results.json").read_text(encoding="utf-8")
    )
    (entry,) = summary["comparisons"]
    first, second = entry["headline"][:2]
    assert first[0].startswith("External validation") and "never saw" in second[0]
    assert entry["auc"]["kind"] == "validation" and entry["icons"]  # x of 100, frozen threshold
    warnings = [w[0] for w in entry["evidence"]["warnings"]]
    assert any(w.startswith("The validation set is small") for w in warnings)
    meta = json.loads((package / "package.json").read_text(encoding="utf-8"))
    assert meta["casemix"]["variables"]["age"]["type"] == "numeric"
    assert meta["data_config"] is None and meta["split"] is None  # no split: nothing stored


def test_validation_config_errors(tmp_path: Path, write_config) -> None:
    root = enose_study(tmp_path / "val", n_subjects=6)
    with pytest.raises(ConfigError, match="no frozen model"):
        load_config(write_config(config(root, f"validation: {{model: {tmp_path}}}")))


def test_recalibration_flags_perfect_separation() -> None:
    from breathlab.ml import evaluate as ev

    y = np.array([0, 0, 0, 1, 1, 1])
    assert ev.recalibration(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9]))["separated"] == 1.0
    mixed = ev.recalibration(y, np.array([0.1, 0.6, 0.3, 0.4, 0.8, 0.9]))
    assert mixed["separated"] == 0.0 and np.isfinite(mixed["slope"])


def measurements(rows: list[tuple[str, str, str]]):
    """Measurements of (measurement, person, YYYY-MM-DD) - the columns the split reads."""
    from breathlab.metadata.measurements import Measurements

    table = pd.DataFrame(rows, columns=["measurement_id", "subject_id", "acquired_at"])
    table["acquired_at"] = pd.to_datetime(table["acquired_at"])
    empty = pd.DataFrame({"measurement_id": pd.Series(dtype=str)})
    return Measurements(table=table, provenance=empty, issues=pd.DataFrame(), files=pd.DataFrame())


def test_split_by_person_never_puts_anyone_in_both_parts() -> None:
    from breathlab.config.models import SplitConfig
    from breathlab.metadata.split import SplitError, apply_split

    m = measurements(
        [
            ("m1", "p1", "2024-03-01"),
            ("m2", "p2", "2024-03-02"),
            ("m3", "p2", "2024-07-01"),  # p2 in both parts
            ("m4", "p3", "2024-07-02"),
            ("m5", "p4", None),  # no date: in neither part
        ]
    )
    rule = {"field": "acquired_at", "before": "2024-06-01"}
    with pytest.raises(SplitError, match="1 person"):
        apply_split(m, SplitConfig(**rule), {})
    dev, counts = apply_split(m, SplitConfig(**rule, mixed="develop"), {})
    assert list(dev.table["measurement_id"]) == ["m1", "m2"]
    assert counts["undecided_measurements"] == 1 and counts["persons_in_both"] == 1
    val, _ = apply_split(m, SplitConfig(**rule, mixed="develop", part="validate"), {})
    assert list(val.table["measurement_id"]) == ["m4"]
    dev, _ = apply_split(m, SplitConfig(**rule, mixed="exclude"), {})
    assert list(dev.table["measurement_id"]) == ["m1"]
    with pytest.raises(ValueError, match="exactly one"):
        SplitConfig(field="acquired_at")


SPLIT = (
    DEVELOP
    + """
split: {field: acquired_at, before: 2024-05-01, description: temporal}
"""
)


def test_temporal_split_develop_then_validate(tmp_path: Path, write_config) -> None:
    root = enose_study(tmp_path / "data", n_subjects=24, late_from=14)
    dev = execute_run(write_config(config(root, SPLIT), "dev.yaml"))
    log = (dev.run.logs / "run.log").read_text(encoding="utf-8")
    assert dev.state == "done", log
    assert "split (develop part used): development 28 measurements / 14 persons" in log
    meta = json.loads(
        (dev.run.private / "nodes" / "freeze" / "package.json").read_text(encoding="utf-8")
    )
    assert meta["split"]["field"] == "acquired_at" and meta["data_config"]["split"]
    assert meta["casemix"]["period"] == {"first": "2024-03", "last": "2024-03"}

    text = f"name: valsplit\nvalidation: {{model: {dev.run.path}, design: split}}\n"
    val = execute_run(write_config(text, "val.yaml"))
    log = (val.run.logs / "run.log").read_text(encoding="utf-8")
    assert val.state == "done", log
    assert "split (validate part used)" in log and "validation 20 / 10" in log
    report = (val.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "not an external validation" in report and "acquired_at before 2024-05-01" in report
    assert "2024-06 to 2024-06" in report  # case mix: the later period
    summary = json.loads(
        (val.run.shareable / "report" / "results.json").read_text(encoding="utf-8")
    )
    assert summary["comparisons"][0]["headline"][0][0].startswith("Validation on a held-out")
    # a split validation reads the development data description, nothing else
    own = config(root, f"validation: {{model: {dev.run.path}, design: split}}")
    with pytest.raises(ConfigError, match="development data description"):
        load_config(write_config(own, "own.yaml"))


def test_split_design_needs_a_split_model(tmp_path: Path, write_config) -> None:
    from breathlab.ml.frozen import PackageError, expand_validation

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "package.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "contrast": {"name": "asthma"},
                "steps": [],
                "dataset_node": "data",
                "data_config": None,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PackageError, match="developed on all its data"):
        expand_validation({"validation": {"model": str(package), "design": "split"}}, tmp_path)
