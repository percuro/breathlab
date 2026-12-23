"""Internal-external cross-validation (dev log M10 part C / M15 part D): every value of
a field is left out in turn. Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_ml import make_data, rf
from test_qc import ctx, model_data

from breathlab.ml.cv import CVResult, CVSettings
from breathlab.ml.internal_external import EvalInternalExternal, InternalExternalParams
from breathlab.ml.steps import AnalysisError


def study(sites: int = 3, effect: float = 1.5, seed: int = 0):
    X, y, groups = make_data(n_subjects=24, reps=2, effect=effect, seed=seed)
    data, _ = model_data(X, y, per_person=2)
    person = np.array([int(g[1:]) for g in groups])
    data.rows["site"] = [f"site{p % sites}" for p in person]
    result = CVResult(
        row_ids=[str(i) for i in data.X.index],
        y=y,
        groups=data.groups.to_numpy(),
        feature_names=list(data.X.columns),
        folds=[],
        settings=CVSettings(outer_k=3, outer_repeats=1, inner_k=3, seed=1),
        children=rf(),
        label="rf",
        primary=True,
        probabilistic=True,
        contrast=data.contrast,
        design="independent",
    )
    return data, result


def run(tmp_path: Path, data, result, **params):
    step = EvalInternalExternal(InternalExternalParams(n_boot=200, **params))
    return step.run({"data": data, "cv": result}, ctx(tmp_path))["table"]


def test_every_cluster_is_left_out_once(tmp_path: Path) -> None:
    data, result = study()
    table = run(tmp_path, data, result, field="site")
    frame = table.frame
    assert frame["cluster"].tolist() == ["site0", "site1", "site2"]
    assert frame["persons"].tolist() == [8, 8, 8]
    # one score per occasion: the two replicates of a person are averaged
    assert (frame["cases"] + frame["controls"]).tolist() == [8, 8, 8]
    assert (frame["auc"] > 0.8).all()  # a clear effect is found in every left-out site
    assert {"citl", "slope", "sensitivity", "specificity", "auc_low", "auc_high"} <= set(frame)
    facts = table.facts
    assert facts["clusters"] == facts["clusters_with_auc"] == 3
    assert facts["auc_min"] <= facts["auc_median"] <= facts["auc_max"]
    assert "Royston" in table.notes and "not an external validation" in table.notes
    assert any("Royston" in c for c in table.citations)


def test_no_effect_gives_chance_level(tmp_path: Path) -> None:
    data, result = study(effect=0.0, seed=3)
    frame = run(tmp_path, data, result, field="site").frame
    assert abs(frame["auc"].median() - 0.5) < 0.25


def test_one_class_cluster_and_refusals(tmp_path: Path) -> None:
    data, result = study()
    person = data.groups.str[1:].astype(int)
    late_case = (person >= 16) & (data.y == 1)
    data.rows["site"] = np.where(late_case, "cases_only", np.where(person % 2, "a", "b"))
    data.rows.loc[data.rows.index[2], "site"] = "b"  # one row of person 1 (in a otherwise)
    with pytest.raises(AnalysisError, match="more than one value of 'site'"):
        run(tmp_path, data, result, field="site")  # person 1 spans both clusters
    table = run(tmp_path, data, result, field="site", mixed="exclude")
    assert table.facts["persons_left_out"] == 1
    notes = dict(zip(table.frame["cluster"], table.frame.get("note"), strict=True))
    assert notes["cases_only"] == "one class only: no AUC"
    with pytest.raises(AnalysisError, match="grouped CV already does that"):
        run(tmp_path, data, result, field="subject_id")
    with pytest.raises(AnalysisError, match="no field 'hospital'"):
        run(tmp_path, data, result, field="hospital")


def test_a_single_cluster_is_not_computed(tmp_path: Path) -> None:
    data, result = study(sites=1)
    table = run(tmp_path, data, result, field="site")
    assert table.frame.empty and "at least two are needed" in table.notes


def test_step_runs_in_a_pipeline_after_the_cv(tmp_path: Path) -> None:
    from test_ui import config_file
    from test_ui import study as enose_study

    from breathlab.runner import execute_run

    path = config_file(enose_study(tmp_path))
    text = path.read_text(encoding="utf-8").replace(
        "use: template:standard_enose", "use: [template:standard_enose, template:smoke]"
    )
    text += (
        "    - {id: iecv, step: eval.internal_external, after: cv, params: {field: device_id}}\n"
    )
    path.write_text(text, encoding="utf-8")
    outcome = execute_run(path)
    assert outcome.state == "done"
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "Internal-external validation: asthma (left out in turn: device_id)" in report
    assert "at least two are needed" in report  # one device in the synthetic study
