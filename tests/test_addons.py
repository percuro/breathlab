"""Additional analyses in the guided path (dev log U8 part A): packages of steps that
keep the template, read back from the project, and run end to end. Synthetic data."""

from __future__ import annotations

from pathlib import Path

import yaml
from test_ui import config_file, study

from breathlab import profile
from breathlab.planning import addons
from breathlab.planning.analysis import current_plan, set_analysis
from breathlab.planning.project import ProjectState
from breathlab.runner import execute_run


def project(tmp_path: Path) -> ProjectState:
    state = ProjectState(config_file(study(tmp_path, n=12)))
    set_analysis(state, "curve", quick=True)
    assert state.ok, state.problems
    return state


def facts(state: ProjectState) -> addons.Facts:
    return addons.facts_of(state.loaded.config, profile.read(state.loaded.config))


def test_facts_offer_what_fits_the_project(tmp_path: Path) -> None:
    state = project(tmp_path)
    f = facts(state)
    assert f.contrast == "asthma" and f.outcome == "binary" and f.design == "independent"
    assert f.covariates == ("age",) and f.roles == {} and not f.has_missing
    offered = addons.all_that_apply(f)
    assert {
        "models",
        "calibration",
        "decision_curve",
        "effects",
        "adjusted",
        "clinical",
        "cnn",
    } <= set(offered)
    assert f.curves
    for key in ("within", "mixed", "correlation", "cohorts", "qc", "missing"):
        assert key not in offered, key  # independent design, two cohorts, no QC, no gaps
    assert addons.BY_KEY["within"].applies(f) == "Not for this study design."
    assert offered["adjusted"] == {}  # a required input is never guessed
    assert addons.missing_inputs(addons.BY_KEY["adjusted"], offered["adjusted"])


def test_packages_keep_the_template_and_read_back(tmp_path: Path) -> None:
    state = project(tmp_path)
    f = facts(state)
    chosen = addons.all_that_apply(f)
    chosen["adjusted"] = {"covariates": ["age"]}
    chosen["clinical"] = {"fields": ["age"], "thresholds": [0.3, 0.5]}
    chosen["models"] = {"thresholds": [0.4]}
    skipped = addons.apply(state, chosen, f)
    assert state.ok, state.problems
    assert "balance" not in chosen or "balance" not in skipped
    assert current_plan(state)[0] == "curve"  # the template is still in use
    back = addons.current(state)
    assert set(back) == set(chosen) - set(skipped)
    assert back["models"]["thresholds"] == [0.4] and back["clinical"]["fields"] == ["age"]
    ids = {n.id for n in state.pipeline.nodes}
    assert {"x_cv_enet", "x_cv_lda", "x_cv_nsc", "x_cv_svm", "x_compare"} <= ids
    # the comparison blocks run on the same outer folds as the main block
    resolved = {s["id"]: s for s in state.resolved_steps()}
    assert resolved["x_cv_enet"]["params"]["seed"] == resolved["x_cv_lda"]["params"]["seed"]
    # changing the analysis keeps the packages
    set_analysis(state, "features", quick=True)
    assert state.ok, state.problems
    assert set(addons.current(state)) == set(back)
    # switching everything off leaves the plain template
    addons.apply(state, {}, f)
    assert addons.current(state) == {} and state.ok
    assert not any(s["id"].startswith("x_") for s in state.resolved_steps())


def test_a_continuous_outcome_gets_a_regression_model(tmp_path: Path) -> None:
    state = project(tmp_path)
    contrasts = state.raw["contrasts"]
    contrasts[0] = {
        "name": "age",
        "outcome": "continuous",
        "value": "age",
        "members": ["q01.asthma", "q01.control"],
        "role": "headline",
    }
    state._changed()
    set_analysis(state, "curve", quick=True)
    cv = next(s for s in state.resolved_steps() if s["id"] == "cv")
    assert [c["step"] for c in cv["steps"]][-1] == "model.rf_regression"


def test_all_packages_run_end_to_end(tmp_path: Path) -> None:
    state = project(tmp_path)
    f = facts(state)
    chosen = addons.all_that_apply(f)
    chosen["adjusted"] = {"covariates": ["age"]}
    chosen["clinical"] = {"fields": ["age"], "thresholds": [0.5]}
    addons.apply(state, chosen, f)
    state.save()
    outcome = execute_run(state.path)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    for node in ("x_compare", "x_decision_curve", "x_adjusted", "x_compare_clinical"):
        assert f"step {node} (" in log, node
    import json

    results = json.loads(
        (outcome.run.path / "shareable" / "report" / "results.json").read_text(encoding="utf-8")
    )
    assert results["comparisons"]
    further = results["further"]
    models = {c["model"] for c in further["model_comparison"]}
    assert {"Elastic net", "Shrinkage LDA", "Breath + clinical", "CNN"} <= models
    assert further["net_benefit"] and "adjusted" in further["screens"]
    config = yaml.safe_load((outcome.run.path / "config.yaml").read_text(encoding="utf-8"))
    assert any(s["id"] == "x_cv_enet" for s in config["pipeline"]["steps"])


def test_comparison_models_copy_the_in_fold_filters_of_the_main_block(tmp_path: Path) -> None:
    state = project(tmp_path)
    state.raw["pipeline"]["use"] = ["template:standard_ms", "template:ms_strict"]
    state._changed()
    f = addons.Facts(contrast="asthma", covariates=("age",))
    addons.apply(state, {"models": {}, "clinical": {"fields": ["age"]}}, f, check=False)
    blocks = {s["id"]: s for s in state.resolved_steps()}
    children = [c["step"] for c in blocks["x_cv_enet"]["steps"]]
    # a scale-sensitive comparison model gets a z-score fitted in the training fold
    assert children == ["features.prevalence_in_fold", "model.scale", "model.enet"]
    assert [c["step"] for c in blocks["x_cv_svm"]["steps"]][-2:] == ["model.scale", "model.svm"]
    assert "model.scale" not in [c["step"] for c in blocks["x_cv_nsc"]["steps"]]
    # the clinical blocks get no breath filter (it would drop clinical indicators)
    assert [c["step"] for c in blocks["x_cv_clinical"]["steps"]] == ["model.scale", "model.enet"]
    assert blocks["x_clinical"]["inputs"] == {"features": "background"}  # feeds 'data'


def test_missing_values_package_on_a_feature_table(tmp_path: Path, write_config) -> None:
    from test_impute import table_project

    state = ProjectState(table_project(tmp_path, write_config, ""))
    config = state.loaded.config
    found = profile.read(config)
    assert found.has_missing and found.kinds == ("table",)
    f = addons.facts_of(config, found)
    assert "missing" in addons.all_that_apply(f)
    addons.apply(state, {"missing": {}, "models": {}}, f)
    assert state.ok, state.problems
    blocks = {s["id"]: s for s in state.resolved_steps()}
    assert blocks["data"]["params"]["missing"] == "keep"
    assert blocks["cv"]["steps"][0]["step"] == "model.impute_knn"
    assert blocks["x_cv_lda"]["steps"][0]["step"] == "model.impute_knn"
    state.save()
    outcome = execute_run(state.path)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")


def test_qc_package_with_qc_files(tmp_path: Path, write_config) -> None:
    from test_samples import qc_study_config

    state = ProjectState(qc_study_config(tmp_path, write_config))
    f = addons.facts_of(state.loaded.config, profile.read(state.loaded.config))
    assert f.roles == {"qc": 4} and f.has_order
    chosen = addons.all_that_apply(f)
    assert chosen["qc"] == {"filter": True, "drift": True, "skip_first": 0, "room_air": True}
    chosen["qc"]["filter"] = False  # four synthetic QC files: keep every feature
    addons.apply(state, {"qc": chosen["qc"]}, f)
    assert state.ok, state.problems
    order = [s["id"] for s in state.resolved_steps()]
    assert order.index("x_qc_drift") == order.index("curve") + 1  # before any aggregation
    state.save()
    outcome = execute_run(state.path)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "QC drift correction" in log and "QC samples: 4 QC" in log


def test_new_projects_get_the_elastic_net_and_keep_it(tmp_path: Path) -> None:
    """dev log U12: the guide's new projects have the elastic net as primary model,
    standardised in the training fold; a new choice of analysis keeps it, and projects
    without it keep the random forest."""
    from breathlab.planning.analysis import NEW_PROJECT_MODEL, primary_model

    state = ProjectState(config_file(study(tmp_path, n=12)))
    set_analysis(state, "curve", quick=True, model=NEW_PROJECT_MODEL)
    assert state.ok, state.problems
    cv = next(s for s in state.resolved_steps() if s["id"] == "cv")
    assert [c["step"] for c in cv["steps"]] == ["model.scale", "model.enet"]
    assert cv["params"]["label"] == "Elastic net" and primary_model(state) == "enet"
    set_analysis(state, "features", quick=True)  # model not given: kept
    assert primary_model(state) == "enet"
    # the model comparison then compares with the random forest, not the elastic net
    f = facts(state)
    addons.apply(state, {"models": {}}, f)
    ids = {n.id for n in state.pipeline.nodes}
    assert "x_cv_rf" in ids and "x_cv_enet" not in ids
    blocks = {s["id"]: s for s in state.resolved_steps()}
    assert blocks["x_cv_rf"]["steps"][-1]["params"] == {"n_estimators": 50}  # quick
    # an existing project (random forest) keeps its model on a new choice
    old = project(tmp_path / "old")
    set_analysis(old, "features", quick=True)
    assert primary_model(old) == "rf"
    assert [
        c["step"] for c in next(s for s in old.resolved_steps() if s["id"] == "cv")["steps"]
    ] == ["model.rf"]


def test_elastic_net_project_runs_end_to_end(tmp_path: Path) -> None:
    state = ProjectState(config_file(study(tmp_path, n=12)))
    set_analysis(state, "curve", quick=True, model="enet")
    state.save()
    outcome = execute_run(state.path)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")


def test_continuous_outcome_with_the_elastic_net(tmp_path: Path) -> None:
    state = project(tmp_path)
    state.raw["contrasts"][0] = {
        "name": "age",
        "outcome": "continuous",
        "value": "age",
        "members": ["q01.asthma", "q01.control"],
        "role": "headline",
    }
    state._changed()
    set_analysis(state, "curve", quick=True, model="enet")
    cv = next(s for s in state.resolved_steps() if s["id"] == "cv")
    assert [c["step"] for c in cv["steps"]] == ["model.scale", "model.enet_regression"]
