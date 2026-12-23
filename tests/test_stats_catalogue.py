"""Statistics catalogue (M6 part B) - synthetic data only, known values where possible."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from breathlab.features import FeatureSet
from breathlab.ml import evaluate as ev
from breathlab.ml.cv import CVResult, CVSettings
from breathlab.ml.steps import (
    CompareModels,
    CompareParams,
    DecisionCurveParams,
    DiscriminationParams,
    EvalAuc,
    EvalDecisionCurve,
)
from breathlab.pipeline import StepContext
from breathlab.qc import replicates as rp
from breathlab.stats import tests as st

# the synthetic CV results below have a single outer fold: no SD over folds
pytestmark = pytest.mark.filterwarnings("ignore:Degrees of freedom:RuntimeWarning")


# --- multiple testing ------------------------------------------------------------------
def _screen_data(seed: int = 5) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    y = pd.Series([0] * 20 + [1] * 20)
    X = pd.DataFrame(
        {
            "signal": np.r_[rng.normal(0, 1, 20), rng.normal(2, 1, 20)],
            "weak": np.r_[rng.normal(0, 1, 20), rng.normal(0.8, 1, 20)],
            "noise": rng.normal(0, 1, 40),
            "noise2": rng.normal(0, 1, 40),
        }
    )
    return X, y


def test_corrections_match_hand_calculation() -> None:
    X, y = _screen_data()
    raw = st.univariate_screen(X, y).set_index("feature")
    p = raw["p_mwu"].sort_values()
    m = len(p)
    bonferroni = np.minimum(p * m, 1)
    holm = np.minimum(np.maximum.accumulate(p * (m - np.arange(m))), 1)
    for method, expected in (("bonferroni", bonferroni), ("holm", holm)):
        got = st.univariate_screen(X, y, correction=method).set_index("feature")["q_mwu"]
        assert got.loc[p.index].to_numpy() == pytest.approx(expected.to_numpy())
    # BY = BH x harmonic number (before the monotone step-up, which keeps the order)
    by = st.univariate_screen(X, y, correction="by").set_index("feature")["q_mwu"]
    harmonic = sum(1 / i for i in range(1, m + 1))
    assert by["signal"] == pytest.approx(min(1.0, raw.loc["signal", "q_mwu"] * harmonic))
    # default unchanged: Benjamini-Hochberg
    assert raw["q_mwu"].min() == pytest.approx(p.min() * m)


def test_cliffs_delta_is_two_auc_minus_one() -> None:
    X, y = _screen_data()
    screen = st.univariate_screen(X, y).set_index("feature")
    for feature in X.columns:
        auc = roc_auc_score(y, X[feature])
        assert screen.loc[feature, "cliffs_delta"] == pytest.approx(2 * auc - 1)
    assert st.cliffs_delta(0, 3, 4) == -1.0 and st.cliffs_delta(12, 3, 4) == 1.0
    groups = st.compare_groups(pd.DataFrame({"age": X["signal"], "sex": ["m", "f"] * 20}), y)
    age = groups.set_index("variable").loc["age"]
    assert age["cliffs_delta"] == pytest.approx(2 * roc_auc_score(y, X["signal"]) - 1)
    assert groups.loc[groups["variable"] == "sex", "cliffs_delta"].isna().all()


# --- CV results with known out-of-fold probabilities -----------------------------------
def cv_result(
    prob: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    label: str = "model",
    primary: bool = True,
    probabilistic: bool = True,
) -> CVResult:
    """One outer fold holding every row: the out-of-fold probability is ``prob``."""
    n = len(y)
    groups = groups if groups is not None else np.array([f"p{i}" for i in range(n)])
    fold = {
        "test_idx": np.arange(n),
        "y_prob": np.asarray(prob, dtype=float),
        "y_true": y,
        "auc": roc_auc_score(y, prob),
    }
    return CVResult(
        row_ids=[f"r{i}" for i in range(n)],
        y=y,
        groups=groups,
        feature_names=[],
        folds=[fold],
        settings=CVSettings(outer_repeats=1),
        children=[],
        label=label,
        primary=primary,
        probabilistic=probabilistic,
        contrast="c",
        design="independent",
    )


def run_step(step: Any, inputs: dict[str, Any], folder: Path | None = None) -> dict[str, Any]:
    return step.run(inputs, StepContext(node_id="node", seed=1, shareable_dir=folder))


def _scores(n: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    return y, 1 / (1 + np.exp(-(1.5 * y + rng.normal(0, 1, n) - 0.75)))


# --- average precision -----------------------------------------------------------------
def test_average_precision_row_and_facts() -> None:
    y = np.array([0, 0, 0, 1, 1])
    out = run_step(
        EvalAuc(DiscriminationParams(n_boot=100)),
        {"cv": cv_result(np.array([0.1, 0.2, 0.3, 0.8, 0.9]), y)},
    )
    table = out["table"]
    ap = table.frame[table.frame["estimate"].str.contains("average precision")]
    assert ap["value"].item() == 1.0  # perfect ranking
    assert table.facts["ap"] == 1.0 and table.facts["ap_baseline"] == pytest.approx(0.4)
    assert "case share of the rows (0.400)" in table.notes
    assert table.facts["kind"] == "discrimination" and table.facts["value"] == 1.0


# --- model comparison ------------------------------------------------------------------
def test_bootstrap_difference_of_a_model_with_itself_is_zero() -> None:
    y, prob = _scores()
    groups = np.repeat([f"p{i}" for i in range(30)], 2)
    diff, lo, hi, n = ev.bootstrap_auc_difference(y, prob, prob, groups, n_boot=200, seed=1)
    assert diff == lo == hi == 0.0 and n == 200
    test = ev.delong_paired_test(y, prob, prob)
    assert test["difference"] == 0.0 and np.isnan(test["p"])


def test_delong_paired_se_matches_simulation() -> None:
    """The paired DeLong SE of an AUC difference agrees with its spread over repeated
    synthetic studies (correlated scores, as for two models on the same rows)."""
    rng = np.random.default_rng(2)
    diffs, ses = [], []
    for _ in range(300):
        y = np.array([0, 1] * 50)
        shared = rng.normal(0, 1, 100)
        a = y + shared + rng.normal(0, 0.7, 100)
        b = 0.7 * y + shared + rng.normal(0, 0.7, 100)
        test = ev.delong_paired_test(y, a, b)
        diffs.append(test["difference"])
        ses.append((test["ci_high"] - test["ci_low"]) / (2 * 1.959964))
    assert np.mean(ses) == pytest.approx(np.std(diffs, ddof=1), rel=0.15)


def test_bootstrap_refactor_keeps_numbers() -> None:
    """subject_resamples draws exactly as the former inline loop did."""
    y, prob = _scores()
    groups = np.repeat([f"p{i}" for i in range(30)], 2)
    rng = np.random.default_rng(7)
    unique = np.unique(groups)
    expected = []
    for _ in range(50):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([np.flatnonzero(groups == g) for g in drawn])
        if len(np.unique(y[idx])) == 2:
            expected.append(roc_auc_score(y[idx], prob[idx]))
    _, lo, hi, n = ev.bootstrap_auc_ci(y, prob, groups, n_boot=50, seed=7)
    assert (lo, hi) == tuple(np.percentile(expected, [2.5, 97.5])) and n == len(expected)


def test_compare_models_paired_difference() -> None:
    y, good = _scores(seed=0)
    _, other = _scores(seed=3)
    primary = cv_result(good, y, label="RF")
    same = cv_result(good, y, label="RF again", primary=False)
    worse = cv_result(other * 0.5 + good * 0.1, y, label="other", primary=False)
    fewer = cv_result(good[:-2], y[:-2], label="fewer rows", primary=False)
    out = run_step(CompareModels(CompareParams(n_boot=200)), {"cv": [primary, same, worse, fewer]})
    frame = out["table"].frame.set_index("model")
    assert frame.loc["RF", "ci_method"] == "reference"
    assert frame.loc["RF again", ["auc_difference", "ci_low", "ci_high"]].tolist() == [0, 0, 0]
    expected = roc_auc_score(y, worse.folds[0]["y_prob"]) - roc_auc_score(y, good)
    assert frame.loc["other", "auc_difference"] == pytest.approx(expected)
    assert frame.loc["other", "ci_low"] < expected < frame.loc["other", "ci_high"]
    assert 0 <= frame.loc["other", "p_delong"] <= 1  # one row per person -> DeLong
    assert frame.loc["fewer rows", "ci_method"] == "not comparable (different rows)"
    assert "never replaces the pre-specified primary model" in out["table"].notes
    facts = out["table"].facts
    assert facts["kind"] == "model_comparison" and len(facts["comparisons"]) == 3
    assert [c["comparable"] for c in facts["comparisons"]] == [True, True, False]
    # several rows per person: bootstrap only, no DeLong
    groups = np.repeat([f"p{i}" for i in range(30)], 2)
    clustered = run_step(
        CompareModels(CompareParams(n_boot=100)),
        {"cv": [cv_result(good, y, groups), cv_result(other, y, groups, "b", False)]},
    )["table"].frame
    assert clustered["p_delong"].isna().all() and np.isfinite(clustered["ci_low"].iloc[1])


# --- decision curve --------------------------------------------------------------------
@pytest.mark.parametrize("threshold", [-0.1, 1.0, 1.5])
def test_net_benefit_needs_thresholds_below_one(threshold: float) -> None:
    y, prob = _scores()
    with pytest.raises(ValueError, match="at least 0 and below 1"):
        ev.decision_curve(y, prob, np.array([0.5, threshold]))


def test_net_benefit_known_values(tmp_path: Path) -> None:
    y, prob = _scores()
    t = np.array([0.1, 0.3, 0.5])
    curve = ev.decision_curve(y, prob, t)
    share = y.mean()
    assert curve["net_benefit_treat_all"].to_numpy() == pytest.approx(
        share - (1 - share) * t / (1 - t)
    )
    assert (curve["net_benefit_treat_none"] == 0).all()
    tp = ((prob >= 0.3) & (y == 1)).sum()
    fp = ((prob >= 0.3) & (y == 0)).sum()
    assert curve["net_benefit_model"][1] == pytest.approx(tp / 60 - fp / 60 * 0.3 / 0.7)
    # a perfect model reaches the case share at every threshold
    perfect = ev.decision_curve(y, y.astype(float), t)["net_benefit_model"]
    assert perfect.to_numpy() == pytest.approx(share)

    out = run_step(EvalDecisionCurve(), {"cv": cv_result(prob, y)}, tmp_path)
    table = out["table"]
    assert len(table.frame) == 19 and table.frame["threshold"].iloc[0] == pytest.approx(0.05)
    assert len(pd.read_csv(tmp_path / "decision_curve.csv")) == 91
    assert out["figure"].facts["kind"] == "decision_curve"
    assert (tmp_path / "decision_curve.png").stat().st_size > 0
    assert table.facts["case_share"] == 0.5 and "not a clinical prevalence" in table.notes
    assert 0 < table.facts["model_best_share"] <= 1
    score_only = run_step(EvalDecisionCurve(), {"cv": cv_result(prob, y, probabilistic=False)})
    assert score_only["table"].frame.empty and score_only["figure"] is None
    assert EvalDecisionCurve(DecisionCurveParams(t_min=0.6, t_max=0.4)).check()


# --- replicate agreement ---------------------------------------------------------------
def test_icc_shrout_fleiss_example() -> None:
    """Shrout & Fleiss 1979, Table 2 (6 targets x 4 judges): ICC(2,1) = .29,
    ICC(3,1) = .71."""
    ratings = np.array(
        [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]],
        dtype=float,
    )[:, :, None]
    assert rp.icc(ratings, "agreement")[0] == pytest.approx(0.29, abs=0.005)
    assert rp.icc(ratings, "consistency")[0] == pytest.approx(0.71, abs=0.005)
    identical = np.repeat(np.arange(5.0)[:, None, None], 2, axis=1)
    assert rp.icc(identical)[0] == pytest.approx(1.0)
    assert np.isnan(rp.icc(np.ones((4, 2, 1)))[0])  # constant feature


def _replicate_features(shift: float = 0.0) -> FeatureSet:
    """Eight subjects x replicates A/B (+ one subject with A only); feature f0 is
    identical in A and B, f1 noisy, f2 constant."""
    rng = np.random.default_rng(4)
    rows, values = [], []
    for s in range(8):
        base = rng.normal(10, 3, 2)
        for rep in "AB":
            rows.append({"subject_id": f"s{s}", "replicate": rep, "timepoint": "T0"})
            noise = rng.normal(0, 3) + (shift if rep == "B" else 0)
            values.append([base[0], base[1] + noise, 1.0])
    rows.append({"subject_id": "s9", "replicate": "A", "timepoint": "T0"})
    values.append([1.0, 2.0, 1.0])
    index = pd.Index([f"r{i}" for i in range(len(rows))], name="row_id")
    X = pd.DataFrame(values, index=index, columns=["f0", "f1", "f2"])
    meta = pd.DataFrame(rows, index=index)
    return FeatureSet(X, meta, pd.DataFrame(index=X.columns))


def test_replicate_agreement_step(tmp_path: Path) -> None:
    out = run_step(rp.ReplicateAgreement(), {"features": _replicate_features()}, tmp_path)
    table = out["table"]
    values = dict(zip(table.frame["quantity"], table.frame["value"], strict=True))
    assert values["occasions with every replicate once"] == 8
    assert values["occasions left out (a replicate missing or repeated)"] == 1
    assert values["features with an ICC"] == 2  # constant feature has none
    icc = pd.read_csv(tmp_path / "replicate_icc.csv").set_index("feature")["icc"]
    assert icc["f0"] == pytest.approx(1.0) and icc["f1"] < 1 and np.isnan(icc["f2"])
    facts = table.facts
    assert facts["kind"] == "replicates" and facts["occasions"] == 8
    assert facts["icc_median"] == pytest.approx((1 + icc["f1"]) / 2)  # two valid features
    assert facts["icc_q1"] < facts["icc_median"] < facts["icc_q3"]
    assert sum(facts["bands"].values()) == pytest.approx(1.0)
    assert facts["ba_loa_low"] < facts["ba_bias"] < facts["ba_loa_high"]
    assert facts["ba_loa_high"] - facts["ba_bias"] == pytest.approx(1.96 * facts["ba_sd"])
    assert out["figure"].facts == {"kind": "bland_altman"}
    assert (tmp_path / "bland_altman.png").stat().st_size > 0
    assert "s1" not in table.frame.to_string() + table.notes  # no subject IDs
    # a systematic B - A shift lowers absolute agreement but not consistency
    shifted = _replicate_features(shift=20.0)
    agreement = run_step(rp.ReplicateAgreement(), {"features": shifted})["table"].facts
    consistency = run_step(
        rp.ReplicateAgreement(rp.ReplicateParams(form="consistency")), {"features": shifted}
    )["table"].facts
    assert agreement["icc_q1"] < consistency["icc_q1"]
    # no replicate field (e.g. already averaged): no table rows, a reason instead
    plain = _replicate_features()
    plain = FeatureSet(plain.X, plain.rows.drop(columns="replicate"), plain.info)
    empty = run_step(rp.ReplicateAgreement(), {"features": plain})
    assert empty["table"].frame.empty and "no replicate field" in empty["table"].notes
