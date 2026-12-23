"""M17 model catalogue (dev log): new models, selection stability, calibration,
several classes, continuous outcomes. Synthetic data only."""

from __future__ import annotations

import numpy as np
import pytest
from test_ml import make_data

from breathlab.ml.cv import CVSettings, nested_cv
from breathlab.ml.models import NearestShrunkenCentroids
from breathlab.ml.steps import GridParams, ModelLDA, ModelNSC, NSCParams


# --- part A: shrinkage LDA, nearest shrunken centroids -----------------------------------
def test_nsc_follows_the_equations_of_the_paper() -> None:
    X = np.array([[1.0, 5.0], [2.0, 5.5], [3.0, 4.0], [6.0, 5.0], [7.0, 4.5], [8.0, 5.5]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = NearestShrunkenCentroids().fit(X, y)
    n, means, overall = 6, np.array([X[:3].mean(0), X[3:].mean(0)]), X.mean(0)
    s = np.sqrt((((X[:3] - means[0]) ** 2).sum(0) + ((X[3:] - means[1]) ** 2).sum(0)) / (n - 2))
    s0 = np.median(s)
    m = np.sqrt(1 / 3 - 1 / n)
    d = (means - overall) / (m * (s + s0))
    assert np.allclose(model.centroids_, overall + m * (s + s0) * d)  # no shrinkage: class means
    x = np.array([[4.0, 5.0]])
    delta = (((x - model.centroids_) / (s + s0)) ** 2).sum(1) - 2 * np.log(0.5)
    expected = np.exp(-delta / 2) / np.exp(-delta / 2).sum()
    assert np.allclose(model.predict_proba(x)[0], expected)
    shrunk = NearestShrunkenCentroids(threshold_quantile=0.6).fit(X, y)
    assert shrunk.active_.tolist() == [True, False]  # the noise feature drops out
    assert np.allclose(shrunk.centroids_[:, 1], overall[1])


def test_nsc_shrinks_classes_of_unequal_size_on_the_same_scale() -> None:
    """Without class differences the d_ik have the same spread in a small and in a large
    class: that is what m_k is for (Tibshirani et al. 2003)."""
    rng = np.random.default_rng(4)
    X, y = rng.normal(size=(60, 4000)), np.repeat([0, 1], [6, 54])
    fit = NearestShrunkenCentroids(threshold_quantile=0.9).fit(X, y)
    moved = np.abs(fit.centroids_ - X.mean(0)) > 1e-12
    # two classes: d_1 = -d_2, so exactly the same features stay in both
    assert (moved[0] == moved[1]).all() and np.isclose(moved.mean(), 0.1, atol=0.005)


def test_nsc_with_one_class_keeps_the_overall_mean() -> None:
    X = np.random.default_rng(0).normal(size=(5, 3))
    fit = NearestShrunkenCentroids().fit(X, np.zeros(5))
    assert np.allclose(fit.centroids_[0], X.mean(0)) and np.isfinite(fit.predict_proba(X)).all()


def test_lda_and_nsc_in_the_nested_cv() -> None:
    X, y, groups = make_data(n_subjects=24, n_features=40, effect=1.5)
    X = np.log(X)
    settings = CVSettings(outer_k=3, outer_repeats=1, inner_k=3, seed=1)
    for step in (ModelLDA(GridParams()), ModelNSC(NSCParams())):
        folds = nested_cv(X, y, groups, [(step.name or "m", step)], settings)
        assert np.mean([f["auc"] for f in folds]) > 0.8, step.name
    assert ModelNSC(NSCParams(priors="equal")).build().priors == "equal"


def test_nsc_probabilities_for_several_classes() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    X = rng.normal(size=(60, 10))
    X[:, 0] += y * 2.0
    prob = NearestShrunkenCentroids(threshold_quantile=0.5).fit(X, y).predict_proba(X)
    assert prob.shape == (60, 3) and np.allclose(prob.sum(1), 1)
    assert (prob.argmax(1) == y).mean() > 0.8


@pytest.mark.parametrize("quantile", [0.0, 0.99])
def test_nsc_is_defined_for_constant_features(quantile: float) -> None:
    X = np.column_stack([np.r_[np.zeros(5), np.ones(5)], np.zeros(10)])
    model = NearestShrunkenCentroids(threshold_quantile=quantile).fit(
        X, np.r_[np.zeros(5), np.ones(5)]
    )
    assert np.isfinite(model.predict_proba(X)).all()


# --- part B: stability of the selected features ----------------------------------------
def test_selection_stability_equals_fleiss_kappa_and_covers() -> None:
    from statsmodels.stats.inter_rater import fleiss_kappa

    from breathlab.stats.tests import selection_stability

    rng = np.random.default_rng(0)
    p = np.r_[np.full(5, 0.9), np.full(45, 0.1)]
    Z = (rng.random((100, 50)) < p).astype(int)
    kappa = fleiss_kappa(np.column_stack([Z.sum(0), 100 - Z.sum(0)]))
    assert np.isclose(selection_stability(Z)["stability"], kappa)  # Theorem 6 of the paper
    assert selection_stability(np.tile(np.r_[np.ones(3), np.zeros(7)], (10, 1)))["stability"] == 1
    random = np.array([rng.permutation(np.r_[np.ones(5), np.zeros(45)]) for _ in range(200)])
    assert abs(selection_stability(random)["stability"]) < 0.05
    true = 1 - np.mean(p * (1 - p)) / (p.mean() * (1 - p.mean()))
    hits = 0
    for _ in range(300):
        r = selection_stability((rng.random((100, 50)) < p).astype(int))
        hits += r["low"] <= true <= r["high"]
    assert 0.91 < hits / 300 < 0.98


def test_importance_step_reports_the_selection_of_an_l1_model(tmp_path) -> None:
    from test_qc import ctx

    from breathlab.ml.cv import CVResult
    from breathlab.ml.steps import ExplainImportance, ImportanceParams, ModelEnet

    X, y, groups = make_data(n_subjects=24, n_features=30, effect=2.0)
    settings = CVSettings(outer_k=3, outer_repeats=2, inner_k=3, seed=1)
    children = [("enet", ModelEnet(GridParams(grid={"C": [0.1], "l1_ratio": [0.9]})))]
    folds = nested_cv(np.log(X), y, groups, children, settings)
    assert all(f["selected"] is not None for f in folds)
    result = CVResult(
        row_ids=[str(i) for i in range(len(y))],
        y=y,
        groups=groups,
        feature_names=[f"f{i}" for i in range(30)],
        folds=folds,
        settings=settings,
        children=children,
        label="enet",
        primary=True,
        probabilistic=True,
        contrast="c",
        design="independent",
    )
    table = ExplainImportance(ImportanceParams()).run({"cv": result}, ctx(tmp_path))["table"]
    frame = table.frame.set_index("feature")
    signal = frame.loc[["f0", "f1", "f2"], "selected_frac"]
    noise = frame.drop(index=["f0", "f1", "f2"])["selected_frac"]
    assert signal.min() >= 0.8 and signal.mean() > noise.mean() + 0.3  # the true signal
    assert table.facts["fits"] == 6 and 0 < table.facts["stability"] <= 1
    assert "Nogueira" in table.notes and "not therefore a marker" in table.notes
    rf_folds = nested_cv(X, y, groups, [("rf", small_rf())], settings)
    assert all(f["selected"] is None for f in rf_folds)  # a forest uses every feature


def small_rf():
    from test_ml import rf

    return rf(n_estimators=20)[0][1]


# --- part C: sigmoid calibration inside the training folds -------------------------------
def test_sigmoid_calibration_turns_a_score_into_a_probability() -> None:
    from breathlab.ml.cv import fit_procedure
    from breathlab.ml.evaluate import recalibration
    from breathlab.ml.models import SigmoidCalibrated
    from breathlab.ml.steps import ModelEnet

    X, y, groups = make_data(n_subjects=40, n_features=15, effect=1.0)
    X = np.log(X)
    children = [("enet", ModelEnet(GridParams(grid={"C": [1.0], "l1_ratio": [0.5]})))]
    plain = CVSettings(outer_k=3, outer_repeats=1, inner_k=3, seed=1)
    calibrated = CVSettings(outer_k=3, outer_repeats=1, inner_k=3, seed=1, calibration="sigmoid")
    fitted = fit_procedure(X, y, groups, children, calibrated)
    assert isinstance(fitted.estimator, SigmoidCalibrated) and 0 < fitted.threshold < 1
    folds_plain = nested_cv(X, y, groups, children, plain)
    folds_cal = nested_cv(X, y, groups, children, calibrated)
    # a monotone map: the ranking (AUC) of every fold is unchanged
    assert np.allclose([f["auc"] for f in folds_plain], [f["auc"] for f in folds_cal])
    prob = np.concatenate([f["y_prob"] for f in folds_cal])
    truth = np.concatenate([f["y_true"] for f in folds_cal])
    recal = recalibration(truth, prob)
    assert abs(recal["citl"]) < 0.5 and 0.5 < recal["slope"] < 2  # near calibrated
    # importances / selection are read from the wrapped model, as without calibration
    for a, b in zip(folds_plain, folds_cal, strict=True):
        assert (a["importances"] is None) == (b["importances"] is None)


# --- part D: several classes ----------------------------------------------------------
def three_group_study(root):
    from synth.nos import write_nos

    rows = ["ID,Diagnose,Alter"]
    for i in range(18):
        for rep in "AB":
            write_nos(
                root
                / "raw"
                / f"20240312-{1000 + 2 * i + (rep == 'B'):04d}_s{i}-{rep}_T0_SN12345.nos",
                seed=10 * i + (rep == "B"),
                response=(0.3, 0.6, 0.9)[i % 3],
            )
        rows.append(f"s{i},{('mild', 'moderate', 'severe')[i % 3]},{50 + i}")
    (root / "q01.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def three_group_config(root) -> str:
    return f"""name: three
use: preset:example_nos
sources: [{{id: enose, root: {root / "raw"}}}]
tables:
  - {{question: q01, path: {root / "q01.csv"}, key: {{subject_id: ID}}, covariates: {{age: Alter}}, labels: {{diagnosis: Diagnose}}}}
cohorts:
  q01: {{auto_from: diagnosis}}
contrasts:
  - {{name: severity, outcome: multiclass, classes: {{mild: [q01.mild], moderate: [q01.moderate], severe: [q01.severe]}}, role: headline}}
pipeline:
  use: [template:standard_enose, template:smoke]
  steps:
    - {{id: data, params: {{contrast: severity}}}}
"""


def test_several_classes_run_through_the_standard_template(tmp_path) -> None:
    from breathlab.config import load_config
    from breathlab.runner import check_all, execute_run

    root = three_group_study(tmp_path)
    path = root / "run.yaml"
    path.write_text(three_group_config(root), encoding="utf-8")
    _pipeline, problems = check_all(load_config(path))
    assert not [p for p in problems if p.severity == "error"], problems
    skipped = {p.node for p in problems if "handles two groups" in p.message}
    assert {"calibration", "univariate"} <= skipped
    outcome = execute_run(path)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "Hand &amp; Till" in report and "Confusion matrix" in report
    assert "balanced accuracy" in report
    assert "Not computed: eval.calibration handles two groups" in report
    assert "told the classes mild, moderate, severe apart" in report  # the headline
    assert "against" not in report.split("told the classes")[0][-300:]


def test_hand_till_is_the_mean_pairwise_auc() -> None:
    from itertools import combinations

    from sklearn.metrics import roc_auc_score

    from breathlab.ml.multiclass import hand_till

    rng = np.random.default_rng(3)
    y = np.repeat([0, 1, 2], 15)
    prob = rng.dirichlet([1, 1, 1], 45)
    prob[np.arange(45), y] += 0.3
    prob /= prob.sum(1, keepdims=True)
    pairs = []
    for i, j in combinations(range(3), 2):  # Hand & Till: A(i|j) and A(j|i) averaged
        mask = np.isin(y, [i, j])
        a_ij = roc_auc_score(y[mask] == i, prob[mask, i])
        a_ji = roc_auc_score(y[mask] == j, prob[mask, j])
        pairs.append((a_ij + a_ji) / 2)
    assert np.isclose(hand_till(y, prob, 3), np.mean(pairs))
    assert np.isnan(hand_till(y[y < 2], prob[y < 2], 3))


def test_multiclass_permutation_and_classification() -> None:
    from test_ml import rf

    from breathlab.ml.cv import CVResult
    from breathlab.ml.evaluate import permutation_test
    from breathlab.ml.multiclass import auc_table, classification_tables

    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 10)
    X = rng.normal(size=(30, 8))
    X[:, 0] += y * 2.0
    groups = np.array([f"s{i}" for i in range(30)])
    settings = CVSettings(outer_k=3, outer_repeats=1, inner_k=3, seed=1)
    children = rf(n_estimators=30)
    folds = nested_cv(X, y, groups, children, settings)
    result = CVResult(
        row_ids=[str(i) for i in range(30)],
        y=y,
        groups=groups,
        feature_names=[f"f{i}" for i in range(8)],
        folds=folds,
        settings=settings,
        children=children,
        label="rf",
        primary=True,
        probabilistic=True,
        contrast="c",
        design="independent",
        classes=["a", "b", "c"],
    )
    assert result.multiclass and result.outcome == "multiclass"
    test = permutation_test(X, result, mode="fixed", n_permutations=19, seed=1)
    assert test["observed"] > 0.8 and test["p_value"] <= 0.05
    confusion, table = classification_tables(result, 200, 1)
    assert int(confusion.drop(columns="true class").to_numpy().sum()) == 30
    measures = table.set_index("measure")
    assert measures.loc["balanced accuracy", "estimate"] > 0.6
    assert measures.loc["sensitivity a", "ci_method"] == "Wilson"
    pooled = auc_table(result, 200, 1, 0.95).iloc[1]
    assert pooled["ci_low"] < pooled["value"] <= pooled["ci_high"]
    assert "(200 resamples)" in pooled["method"]


def test_person_bootstrap_needs_every_class_of_the_data() -> None:
    from breathlab.ml.evaluate import subject_bootstrap_ci

    def share(rows: np.ndarray) -> float:
        return float(np.mean(rows))

    who = np.arange(12)
    y = np.repeat([0, 1, 2], [5, 5, 2])
    used = subject_bootstrap_ci(share, y, who, n_boot=400)[2]
    # a resample misses the two persons of the rare class with (10/12)^12 = 0.11
    assert 300 < used < 390
    assert subject_bootstrap_ci(share, None, who, n_boot=400)[2] == 400
    assert subject_bootstrap_ci(share, np.zeros(12), who, n_boot=50)[2] == 0  # one class


# --- part E: continuous outcome --------------------------------------------------------
def test_regression_table_has_person_bootstrap_intervals() -> None:
    from breathlab.ml.cv import CVResult
    from breathlab.ml.regression import regression_table

    rng = np.random.default_rng(1)
    value, who = rng.normal(50, 10, 60), np.arange(60)
    pred = value + rng.normal(size=60) * 5
    folds = [{"test_idx": who[i::5], "y_pred": pred[i::5]} for i in range(5)]
    settings = CVSettings(outer_k=5, outer_repeats=1, task="regression")
    result = CVResult(
        row_ids=[str(i) for i in who],
        y=value,
        groups=who,
        feature_names=["f"],
        folds=folds,
        settings=settings,
        children=[],
        label="m",
        primary=True,
        probabilistic=False,
        contrast="c",
        design="independent",
    )
    table = regression_table(result, 300, 1, 0.95)
    assert (table["resamples"] == 300).all()
    assert (table["ci_low"] < table["value"]).all() and (table["value"] < table["ci_high"]).all()


def test_regression_models_in_the_nested_cv() -> None:
    from breathlab.ml.cv import regression_scores
    from breathlab.ml.steps import (
        ModelEnetRegression,
        ModelPLSRegression,
        ModelRFRegression,
        RegressionForestParams,
    )

    rng = np.random.default_rng(1)
    n = 40
    value = rng.normal(50, 10, n)
    groups = np.repeat([f"s{i}" for i in range(n)], 2)
    y = np.repeat(value, 2)
    X = rng.normal(size=(2 * n, 12))
    X[:, 0] += (y - 50) / 5
    settings = CVSettings(outer_k=4, outer_repeats=1, inner_k=3, seed=1, task="regression")
    for step in (
        ModelEnetRegression(GridParams()),
        ModelPLSRegression(GridParams(grid={"n_components": [1, 2]})),
        ModelRFRegression(RegressionForestParams(n_estimators=40, grid={"max_features": [0.33]})),
    ):
        folds = nested_cv(X, y, groups, [(step.name or "m", step)], settings, units=groups)
        assert np.mean([f["r2"] for f in folds]) > 0.2, step.name  # a forest learns slower
        for f in folds:  # persons never split, one prediction per person
            assert len(f["test_idx"]) == len(np.unique(groups[f["test_idx"]]))
    perfect = regression_scores(np.array([1.0, 2, 3]), np.array([1.0, 2, 3]))
    assert perfect["r2"] == 1 and perfect["slope"] == 1 and perfect["citl"] == 0


def test_continuous_outcome_through_the_standard_template(tmp_path) -> None:
    from breathlab.config import load_config
    from breathlab.runner import check_all, execute_run

    root = three_group_study(tmp_path)
    text = three_group_config(root).replace(
        "  - {name: severity, outcome: multiclass, classes: {mild: [q01.mild], moderate: "
        "[q01.moderate], severe: [q01.severe]}, role: headline}",
        "  - {name: severity, outcome: continuous, value: age, members: [q01.mild, "
        "q01.moderate, q01.severe], role: headline}",
    )
    text += (
        "    - id: cv\n      steps:\n        - {id: rf, step: model.rf_regression, "
        "params: {n_estimators: 30}}\n"
        "    - {id: regression, step: eval.regression, after: auc, params: {n_boot: 200}}\n"
    )
    path = root / "run.yaml"
    path.write_text(text, encoding="utf-8")
    _pipeline, problems = check_all(load_config(path))
    assert not [p for p in problems if p.severity == "error"], problems
    outcome = execute_run(path)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "Prediction of the value" in report and "calibration" in report.lower()
    assert "breath predicted age: out-of-sample R²" in report
    assert "Not computed: eval.auc handles two groups" in report


def test_svm_calibrates_with_scikit_learn_also_in_small_folds() -> None:
    """No. 55: CalibratedClassifierCV(SVC, sigmoid, ensemble=False) instead of
    SVC(probability=True); folds limited by the smallest class (at least 2)."""
    import warnings

    import numpy as np
    import pytest
    from sklearn.calibration import CalibratedClassifierCV

    from breathlab.ml.models import SmallClassFolds
    from breathlab.ml.steps import ModelSVM

    step = ModelSVM(ModelSVM.Params())
    model = step.build(0)
    assert isinstance(model, CalibratedClassifierCV) and not model.ensemble
    assert set(step.grid(10)) == {"estimator__C", "estimator__gamma"}
    old = ModelSVM(ModelSVM.Params(grid={"C": [1.0], "gamma": [0.1]}))
    assert old.grid(10) == {"estimator__C": [1.0], "estimator__gamma": [0.1]}
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 4))
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1])  # 3 of the smaller class
    X[y == 1] += 1.5
    assert SmallClassFolds(5).get_n_splits(X, y) == 3
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        prob = model.fit(X, y).predict_proba(X)[:, 1]
    assert prob.shape == (9,) and np.all((prob > 0) & (prob < 1))
    with pytest.raises(ValueError, match="two rows of every class"):
        SmallClassFolds(5).get_n_splits(X[:7], y[:7])
