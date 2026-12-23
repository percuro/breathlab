"""Model, evaluation and description steps (M5) - synthetic data only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from synth.nos import write_nos

from breathlab.ml import evaluate as ev
from breathlab.ml.cv import (
    CVError,
    CVResult,
    CVSettings,
    fixed_params,
    nested_cv,
    oof_scores,
    outer_splits,
    pick_threshold,
    separates,
)
from breathlab.ml.steps import ModelRF, RFParams
from breathlab.preprocess.steps import PrevalenceInFold, PrevalenceParams
from breathlab.runner import execute_run
from breathlab.stats import tests as st


def make_data(
    n_subjects: int = 24, reps: int = 2, n_features: int = 15, effect: float = 1.5, seed: int = 0
):
    rng = np.random.default_rng(seed)
    y_subject = np.array([0, 1] * (n_subjects // 2))
    rows, ys, groups = [], [], []
    for s in range(n_subjects):
        base = rng.normal(0, 1, n_features)
        base[:3] += effect * y_subject[s]
        for _ in range(reps):
            rows.append(np.exp(base + rng.normal(0, 0.3, n_features)))
            ys.append(y_subject[s])
            groups.append(f"s{s}")
    return np.array(rows), np.array(ys), np.array(groups)


def rf(**params):
    return [
        (
            "rf",
            ModelRF(
                RFParams(**{"n_estimators": 50, "grid": {"max_features": ["sqrt", 0.5]}, **params})
            ),
        )
    ]


SMALL = CVSettings(outer_k=3, outer_repeats=2, inner_k=3, seed=1)


def test_grouped_outer_and_inner_splits_never_split_subjects() -> None:
    X, y, groups = make_data()
    for _, train, test in outer_splits(y, groups, SMALL):
        assert not set(groups[train]) & set(groups[test])
    folds = nested_cv(X, y, groups, rf(), SMALL)
    assert len(folds) == 6 and all(f["auc"] > 0.7 for f in folds)
    for fold in folds:  # every subject in a test fold has all its rows there
        test = set(fold["test_idx"].tolist())
        for g in set(groups[fold["test_idx"]]):
            assert set(np.flatnonzero(groups == g).tolist()) <= test


def test_ungrouped_cv_refuses_replicates_and_small_classes() -> None:
    X, y, groups = make_data()
    with pytest.raises(CVError, match="leak"):
        nested_cv(
            X, y, groups, rf(), CVSettings(grouping="none", outer_k=3, outer_repeats=1, inner_k=3)
        )
    with pytest.raises(CVError, match="fewer than outer_k"):
        nested_cv(X[:8], y[:8], groups[:8], rf(), CVSettings(outer_k=5, outer_repeats=1, inner_k=2))


def test_leakage_permuted_labels_give_chance_auc() -> None:
    """DESIGN §8: with labels unrelated to the data the CV must not find signal."""
    X, y, groups = make_data(n_subjects=40, effect=0.0, seed=3)
    folds = nested_cv(X, y, groups, rf(), CVSettings(outer_k=4, outer_repeats=3, inner_k=3, seed=3))
    assert abs(np.nanmean([f["auc"] for f in folds]) - 0.5) < 0.15


def test_reproducible_with_same_seed() -> None:
    X, y, groups = make_data()
    a = nested_cv(X, y, groups, rf(), SMALL)
    b = nested_cv(X, y, groups, rf(), SMALL)
    assert [f["auc"] for f in a] == [f["auc"] for f in b]
    assert [f["threshold"] for f in a] == [f["threshold"] for f in b]


def test_threshold_rules() -> None:
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])
    assert pick_threshold(y, p, "min_sensitivity", 1.0) == 0.4
    assert pick_threshold(y, p, "min_sensitivity", 0.75) == 0.7
    assert pick_threshold(y, p, "youden") in (0.7, 0.4)
    with pytest.raises(ValueError):
        pick_threshold(y, p, "nope")


def test_threshold_with_tied_scores_and_without_discrimination() -> None:
    # 3 cases on top, then two levels with one case and one control each: 0.6 reaches
    # 80 % of the 5 cases with one false alarm, 0.5 needs two
    y = np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.9, 0.9, 0.6, 0.6, 0.5, 0.5, 0.1, 0.1, 0.1])
    assert pick_threshold(y, p, "min_sensitivity", 0.8) == 0.6
    assert separates(y, p, 0.6)
    # scores that point the wrong way: a finite threshold, and it is said
    for method in ("youden", "min_sensitivity", "f1"):
        threshold = pick_threshold(1 - y, p, method)
        assert np.isfinite(threshold) and threshold in p
    assert not separates(1 - y, p, pick_threshold(1 - y, p, "youden"))


def test_importances_map_back_through_in_fold_filter() -> None:
    X, y, groups = make_data(n_features=6)
    X[:, 5] = 0.0  # never detected -> removed by the in-fold prevalence filter
    children = [("prev", PrevalenceInFold(PrevalenceParams(min_frac=0.5))), *rf(grid={})]
    folds = nested_cv(X, y, groups, children, SMALL)
    for fold in folds:
        assert fold["importances"].shape == (6,) and fold["importances"][5] == 0.0
    assert fixed_params(
        [{"best_params": {"a": 1, "b": None}}, {"best_params": {"a": 3, "b": None}}]
    ) == {"a": 2, "b": None}


def test_delong_matches_mann_whitney_auc_and_known_variance() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0] * 50 + [1] * 50)
    score = np.concatenate([rng.normal(0, 1, 50), rng.normal(1, 1, 50)])
    auc, lo, hi = ev.delong_ci(y, score, interval="wald")
    assert auc == pytest.approx(roc_auc_score(y, score))
    # Hanley-McNeil approximation is close to DeLong for this design
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    se_hm = np.sqrt((auc * (1 - auc) + 49 * (q1 - auc**2) + 49 * (q2 - auc**2)) / 2500)
    assert (hi - lo) / 2 == pytest.approx(1.96 * se_hm, rel=0.25)


def test_delong_interval_on_the_logit_scale() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0] * 20 + [1] * 20)
    score = rng.normal(0, 1, 40) + 1.5 * y
    auc, lo, hi = ev.delong_ci(y, score)
    logit = np.log(np.array([auc, lo, hi]) / (1 - np.array([auc, lo, hi])))
    assert logit[0] - logit[1] == pytest.approx(logit[2] - logit[0])  # symmetric there
    assert 0 < lo < auc < hi < 1 and hi - auc < auc - lo
    # the two groups exchanged: the mirrored interval
    assert ev.delong_ci(1 - y, score) == pytest.approx((1 - auc, 1 - hi, 1 - lo))
    with pytest.raises(ValueError, match="logit or wald"):
        ev.delong_ci(y, score, interval="exact")


def test_an_auc_of_one_or_zero_has_no_interval() -> None:
    y = np.repeat([0, 1], 10)
    groups = np.array([f"p{i}" for i in range(20)])
    for score, value in ((np.arange(20.0), 1.0), (-np.arange(20.0), 0.0)):
        for found in (
            ev.delong_ci(y, score),
            ev.bootstrap_auc_ci(y, score, groups, n_boot=20)[:3],
        ):
            assert found[0] == value and np.isnan(found[1:]).all()
        assert ev.delong_ci(y, score, interval="wald") == (value, value, value)  # as pROC
    same = ev.bootstrap_auc_difference(y, np.arange(20.0), np.arange(20.0) ** 2, groups, 20)
    assert same[0] == 0 and np.isnan(same[1:3]).all()
    # one of the two has an interval, so the difference has one
    mixed = np.arange(20.0)
    mixed[[9, 10]] = mixed[[10, 9]]
    assert np.isfinite(ev.bootstrap_auc_difference(y, np.arange(20.0), mixed, groups, 20)).all()


def test_bootstrap_resamples_subjects() -> None:
    rng = np.random.default_rng(1)
    groups = np.repeat([f"s{i}" for i in range(30)], 2)
    y = np.repeat([0, 1] * 15, 2)
    score = y + rng.normal(0, 1, 60)
    point, lo, hi, n = ev.bootstrap_auc_ci(y, score, groups, n_boot=300, seed=1)
    assert lo < point < hi and n == 300


def test_wilson_and_classification_ci() -> None:
    lo, hi = ev.wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    table = pd.DataFrame(
        {"y_true": [1, 1, 0, 0], "y_pred": [1, 0, 0, 0], "group": ["a", "b", "c", "d"]}
    )
    out = ev.classification_with_ci(table).set_index("measure")
    assert out.loc["sensitivity", "estimate"] == 0.5 and out.loc["specificity", "estimate"] == 1.0
    assert out.loc["sensitivity", "ci_method"] == "Wilson"
    # the level reaches every interval
    assert out.loc["sensitivity", "ci_low"] == ev.wilson_ci(1, 2)[0]
    wide = pd.DataFrame(
        {"y_true": [1] * 20 + [0] * 20, "y_pred": ([1] * 15 + [0] * 5) + ([1] * 4 + [0] * 16)}
    )
    for groups in (range(40), np.repeat(np.arange(20), 2)):
        low, high = (
            ev.classification_with_ci(wide.assign(group=groups), 200, level=level)
            for level in (0.8, 0.95)
        )
        width = [table["ci_high"] - table["ci_low"] for table in (low, high)]
        assert (width[0] < width[1]).all()
    clustered = ev.classification_with_ci(table.assign(group=["a", "a", "b", "b"]), n_boot=200)
    proportions = clustered[~clustered["measure"].str.startswith("lr_")]
    assert set(proportions["ci_method"]) == {"subject bootstrap"}


def test_calibration_of_well_calibrated_probabilities() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, 4000)
    y = rng.binomial(1, p)
    measures, curve = ev.calibration(y, p)
    assert measures["calibration_slope"] == pytest.approx(1.0, abs=0.15)
    assert measures["calibration_intercept"] == pytest.approx(0.0, abs=0.1)
    assert len(curve) == 10
    assert measures["slope_estimable"] == 1.0


def test_calibration_slope_is_not_estimable_under_perfect_separation() -> None:
    y = np.array([0] * 20 + [1] * 20)
    p = np.concatenate([np.linspace(0.05, 0.4, 20), np.linspace(0.6, 0.95, 20)])
    measures, _ = ev.calibration(y, p)
    assert np.isnan(measures["calibration_slope"])
    assert measures["slope_estimable"] == 0.0
    assert np.isfinite(measures["calibration_intercept"])  # slope fixed at 1: estimable


def test_permute_labels_units() -> None:
    rng = np.random.default_rng(0)
    groups = np.repeat(["a", "b", "c", "d"], 2)
    y = np.repeat([1, 1, 0, 0], 2)
    for _ in range(20):
        perm = ev.permute_labels(y, groups, "independent", rng)
        assert all(len(set(perm[groups == g])) == 1 for g in "abcd")  # one label per subject
        assert perm.sum() == y.sum()
    paired_y = np.array([1, 0] * 4)
    for _ in range(20):
        perm = ev.permute_labels(paired_y, groups, "paired", rng)
        assert all(sorted(perm[groups == g]) == [0, 1] for g in "abcd")  # swapped within subject


def test_paired_permutation_keeps_replicates_of_a_condition_together() -> None:
    """Review 2026-11-24 (P0.2): one person, two conditions with two replicates each;
    a row-wise shuffle gave [1, 0, 0, 1] (seed 0) and split both replicate pairs."""
    rng = np.random.default_rng(0)
    groups = np.repeat(["p", "q", "r"], [4, 4, 2])
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1])  # r: one condition only
    seen = set()
    for _ in range(200):
        perm = ev.permute_labels(y, groups, "paired", rng)
        for g in "pq":
            idx = groups == g
            assert (perm[idx] == y[idx]).all() or (perm[idx] == 1 - y[idx]).all()
            seen.add((g, bool((perm[idx] == y[idx]).all())))
        assert (perm[groups == "r"] == 1).all()
    assert len(seen) == 4  # both persons were kept and swapped


def test_permutation_test_detects_signal_and_not_noise() -> None:
    X, y, groups = make_data(n_subjects=20, effect=2.0)
    settings = CVSettings(outer_k=3, outer_repeats=1, inner_k=3, seed=2)
    result = CVResult(
        [str(i) for i in range(len(y))],
        y,
        groups,
        [f"f{i}" for i in range(X.shape[1])],
        nested_cv(X, y, groups, rf(grid={}), settings),
        settings,
        rf(grid={}),
        "RF",
        True,
        True,
        "c",
        "independent",
    )
    out = ev.permutation_test(X, result, mode="full", n_permutations=19, seed=0)
    assert out["p_value"] == pytest.approx(0.05) and out["permutation_unit"] == "subject"
    fixed = ev.permutation_test(X, result, mode="fixed", n_permutations=19, seed=0)
    assert fixed["p_value"] <= 0.1
    oof = oof_scores(result)
    assert oof["n_test"].eq(1).all()


def test_univariate_and_group_comparison() -> None:
    rng = np.random.default_rng(5)
    y = pd.Series([0] * 20 + [1] * 20)
    X = pd.DataFrame(
        {
            "signal": np.r_[rng.normal(0, 1, 20), rng.normal(2, 1, 20)],
            "noise": rng.normal(0, 1, 40),
            "sparse": np.r_[np.zeros(15), rng.uniform(1, 2, 5), rng.uniform(1, 2, 20)],
        }
    )
    screen = st.univariate_screen(X, y).set_index("feature")
    assert screen.loc["signal", "significant_mwu"] and not screen.loc["noise", "significant_mwu"]
    assert screen.loc["sparse", "significant_fisher"]  # detected in 25% vs 100%
    assert screen.loc["signal", "auc_univariate"] > 0.9  # P(case > control): higher in cases
    frame = pd.DataFrame({"age": rng.normal(50, 5, 40), "sex": ["m", "f"] * 20})
    table = st.compare_groups(frame, y)
    assert set(table["test"]) == {"Mann-Whitney U", "Fisher exact"}
    assert table.loc[table["variable"] == "sex", "smd"].abs().max() < 1e-9


def test_mean_over_repeats_for_one_and_several_columns() -> None:
    from types import SimpleNamespace

    from breathlab.ml.cv import mean_over_repeats

    folds = [
        {"test_idx": np.array([0, 1]), "one": np.array([1.0, 2.0]), "two": np.eye(2)},
        {"test_idx": np.array([0]), "one": np.array([3.0]), "two": np.array([[0.0, 1.0]])},
    ]
    result = SimpleNamespace(row_ids=["a", "b", "c"], folds=folds)
    mean, count = mean_over_repeats(result, "one")
    assert np.array_equal(mean, [2.0, 2.0, np.nan], equal_nan=True)
    assert count.tolist() == [2, 1, 0]
    mean, _ = mean_over_repeats(result, "two")
    assert np.array_equal(mean, [[0.5, 0.5], [0, 1], [np.nan, np.nan]], equal_nan=True)


# --- steps end to end --------------------------------------------------------------------
def enose_study(
    root: Path, n_subjects: int = 16, seed_offset: int = 0, late_from: int | None = None
) -> Path:
    """Persons s0.. (even: ASTHMA), replicates A/B; persons from ``late_from`` on are
    measured in June instead of March (a temporal split)."""
    from datetime import datetime

    rows = ["ID,Diagnose,Alter,Geschlecht"]
    for i in range(n_subjects):
        case = i % 2 == 0
        late = late_from is not None and i >= late_from
        day = datetime(2024, 6, 3, 10, 15) if late else datetime(2024, 3, 12, 10, 15)
        for rep in "AB":
            write_nos(
                root
                / "raw"
                / f"{day:%Y%m%d}-{1000 + 2 * i + (rep == 'B'):04d}_s{i}-{rep}_T0_SN12345.nos",
                seed=10 * i + (rep == "B") + seed_offset,
                response=0.9 if case else 0.5,
                start=day,
            )
        rows.append(f"s{i},{'ASTHMA' if case else 'Kontrolle'},{50 + i},{'m' if i % 3 else 'f'}")
    (root / "q01.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def config(root: Path, pipeline: str) -> str:
    return f"""
name: ml
use: preset:example_nos
sources: [{{id: enose, root: {root / "raw"}}}]
tables:
  - {{question: q01, path: {root / "q01.csv"}, key: {{subject_id: ID}}, covariates: {{age: Alter, sex: Geschlecht}}, labels: {{diagnosis: Diagnose}}}}
cohorts:
  q01: {{asthma: {{where: {{diagnosis: ASTHMA}}}}, control: {{where: {{diagnosis: Kontrolle}}}}}}
contrasts:
  - {{name: asthma, case: [q01.asthma], control: [q01.control], role: headline}}
{pipeline}
"""


SMOKE = """
pipeline:
  use: [template:standard_enose, template:smoke]
  steps:
    - {id: data, params: {contrast: asthma}}
    - {id: select, step: features.select, after: curve, params: {include: {sensor: [W1C, W5S], t: {max: 20}}}}
"""


def test_standard_enose_template_end_to_end(tmp_path: Path, write_config) -> None:
    root = enose_study(tmp_path)
    outcome = execute_run(write_config(config(root, SMOKE)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert (
        "grouping subject" in log and "pooled OOF AUC" in log and "permutation test (fixed" in log
    )
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    for heading in (
        "Data set: asthma",
        "Study design",
        "Independent groups: every person belongs to one group.",
        "Characteristics: asthma",
        "Fold metrics",
        "Discrimination",
        "Classification at the tuned threshold",
        "Calibration",
        "Permutation test",
        "Feature importance",
        "Univariate screen",
        "Technical descriptors: asthma",
        "PCA: asthma",
        "Outlier flags: asthma",
        "PCA by group: asthma",
        "Score drift",
        "Quality checks (descriptive",
        "ICC(2,1) absolute agreement",  # qc.replicates on the A/B replicates
        "TRIPOD+AI",
        "Data flow",
        "In persons the model never saw",  # floor 1: the headline
        "from the checks",  # evidence status
    ):
        assert heading in report, heading
    import json

    summary = json.loads(
        (outcome.run.shareable / "report" / "results.json").read_text(encoding="utf-8")
    )
    (entry,) = summary["comparisons"]
    assert entry["contrast"] == "asthma" and entry["auc"]["kind"] == "discrimination"
    assert {f["kind"] for f in entry["figures"]} == {"roc", "calibration", "permutation"}
    assert entry["evidence"]["status"] == "warnings"  # smoke: fixed permutation test
    assert entry["health"]["persons"] == {"case": 8, "control": 8}  # data check in the run
    descriptors = {r["descriptor"] for r in entry["descriptors"]["rows"]}
    assert descriptors == {"total_signal", "n_detected"}
    # one recording day in this study: the score drift cannot be tested
    assert {r["class"] for r in entry["score_drift"]["rows"]} == {"case", "control"}
    assert all(r["p"] is None for r in entry["score_drift"]["rows"])
    assert (outcome.run.shareable / "pca" / "pca_group.png").is_file()
    report_dir = outcome.run.shareable / "report"
    methods = (report_dir / "methods.md").read_text(encoding="utf-8")
    assert "nested cross-validation" in methods and "grouped by person" in methods
    assert "@misc{varma2006," in (report_dir / "references.bib").read_text(encoding="utf-8")
    for text in ("Methods (draft)", "needs your input", "References"):
        assert text in report, text
    crate = json.loads((outcome.run.path / "ro-crate-metadata.json").read_text(encoding="utf-8"))
    ids = {item["@id"] for item in crate["@graph"]}
    assert {"./", "#run", "config.yaml", "shareable/report/report.html"} <= ids
    assert not any(i.startswith("private") for i in ids)  # never the private folder
    import re

    text = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", report)
    assert not re.search(r"\bs1?[0-9]\b", text)  # no subject IDs
    oof = pd.read_csv(outcome.run.private / "nodes" / "cv" / "oof_scores.csv")
    # 32 rows (replicates A/B) are evaluated as 16 occasions, one mean score each
    assert len(oof) == 16 and oof["group"].nunique() == 16
    from typer.testing import CliRunner

    from breathlab.cli import app

    out = CliRunner().invoke(app, ["results", str(outcome.run.path), "--grep", "discrimination"])
    assert (
        out.exit_code == 0
        and "pooled out-of-fold AUC" in out.output
        and "not estimable (the scores of the groups do not overlap)" in out.output  # AUC 1
    )


def test_contrast_needed_and_negative_control_without_p(tmp_path: Path, write_config) -> None:
    root = enose_study(tmp_path)
    from breathlab.config import ConfigError

    with pytest.raises(ConfigError, match="contrast"):
        execute_run(
            write_config(
                config(root, "pipeline: {use: [template:standard_enose, template:smoke]}"), "a.yaml"
            )
        )
    text = config(root, SMOKE).replace("role: headline", "role: negative_control")
    outcome = execute_run(write_config(text, "b.yaml"))
    assert outcome.state == "done"
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "No p-value for a negative-control contrast" in report


def test_model_comparison_and_aggregated_rows(tmp_path: Path, write_config) -> None:
    root = enose_study(tmp_path)
    pipeline = (
        SMOKE
        + """    - {id: replicates, step: features.aggregate, after: select}
    - id: cv_enet
      step: model.nested_cv
      after: cv
      params: {outer_k: 3, outer_repeats: 1, inner_k: 3, n_jobs: 1, primary: false, label: Elastic net}
      steps:
        - {id: scale, step: model.scale}
        - {id: enet, step: model.enet, params: {grid: {C: [0.1, 1.0]}}}
    - {id: compare, step: compare.models, after: univariate}
"""
    )
    outcome = execute_run(write_config(config(root, pipeline)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "aggregate (mean by subject_id+timepoint+modality+device_id): 32 -> 16 rows" in log
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "Model comparison" in report and "Elastic net" in report
    assert "p_mcnemar" in report and "lr_positive" in report  # one unit per person here


def test_templates_with_analysis_compile(tmp_path: Path, write_config) -> None:
    from breathlab.config import load_config
    from breathlab.runner import check_all

    root = enose_study(tmp_path)
    for template in ("standard_enose", "standard_ms"):
        text = config(
            root,
            f"pipeline:\n  use: template:{template}\n  steps:\n    - {{id: data, params: {{contrast: asthma}}}}\n",
        )
        if template == "standard_ms":
            text = text.replace(
                "preset:example_nos", "preset:example_nos"
            )  # sources are eNose; compile only
        _, problems = check_all(load_config(write_config(text, f"{template}.yaml")))
        assert not [p for p in problems if p.severity == "error"], problems
    assert json.dumps({"ok": True})


def test_characteristics_skip_file_fields_sparse_tables_and_varying_columns() -> None:
    import numpy as np
    import pandas as pd

    from breathlab.config.models import RunConfig
    from breathlab.ml.steps import default_characteristics, within_subject_varying
    from breathlab.stats.tests import chi2_valid, compare_groups

    config = RunConfig.model_validate(
        {
            "name": "x",
            "project": {"name": "x"},
            "sources": [
                {
                    "id": "s",
                    "root": "/tmp",
                    "reader": "nos",
                    "layouts": ["**/P_{subject_id}_{tube_nr:\\\\d{4}}.nos"],
                    "constants": {"site": "a"},
                }
            ],
            "pipeline": {"steps": []},
        }
    )
    rows = pd.DataFrame(
        {
            "subject_id": ["1", "1", "2", "2"],
            "tube_nr": ["10", "11", "12", "13"],
            "site": ["a"] * 4,
            "sex": ["f", "f", "m", "m"],
            "age": [30, 30, 40, 40],
        }
    )
    assert default_characteristics(rows, config) == ["sex", "age"]
    groups = rows["subject_id"]
    assert within_subject_varying(rows, groups, ["tube_nr", "sex", "age"]) == ["tube_nr"]

    assert chi2_valid(np.array([[20, 25], [30, 22], [25, 28]]))
    assert not chi2_valid(np.array([[1, 0], [3, 3], [1, 4], [0, 2], [2, 1]]))
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"tube": [str(i) for i in rng.integers(0, 30, 60)]})
    y = pd.Series([0, 1] * 30)
    table = compare_groups(frame, y)
    assert table["p"].isna().all() and table["test"].str.startswith("not tested").all()

    empty = compare_groups(pd.DataFrame({"sex": ["m", None, "f", None]}), pd.Series([1, 0, 1, 0]))
    assert (
        empty["control"].tolist() == ["no data"] * 2 and empty["case"].tolist() == ["1 (50%)"] * 2
    )
    assert empty["test"].tolist() == ["not tested (no data in one group)"] * 2
    assert empty[["p", "smd", "cramers_v"]].isna().all().all()
