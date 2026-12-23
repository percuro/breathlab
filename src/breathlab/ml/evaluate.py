"""Performance measures, confidence intervals, calibration and permutation tests.

Notes on what the numbers mean (reported with them):

* Fold mean / SD describe the spread over *partitions* of the same subjects; the SD
  is not a confidence interval.
* The pooled out-of-fold (OOF) AUC uses probabilities averaged over repeats.
  Its CIs (DeLong; subject bootstrap) treat the fitted models as fixed and so
  ignore model-fitting variability; they are likely too narrow (bates2024).
* DeLong assumes independent rows; with several rows per subject the subject
  (cluster) bootstrap is used instead.
"""

from __future__ import annotations

import math
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np
import pandas as pd
from joblib import delayed
from scipy import stats
from sklearn.metrics import roc_auc_score

from breathlab import resources
from breathlab.config.models import within_person
from breathlab.ml.cv import (
    RANKING_METRICS,
    THRESHOLD_METRICS,
    CVResult,
    CVSettings,
    build_pipeline,
    check_design,
    fixed_params,
    nested_cv,
    outer_splits,
    per_unit,
    regression_scores,
)
from breathlab.stats.common import at_least_observed, permutation_p


def _fold_values(result: CVResult, metric: str) -> dict[str, float]:
    """Mean, SD, median and range of one metric over the folds that have it (the SD over
    folds is not a confidence interval: the folds share training data)."""
    values = np.array([f.get(metric, np.nan) for f in result.folds], dtype=float)
    ok = values[np.isfinite(values)]
    return {
        "folds": len(ok),
        "mean": float(ok.mean()) if len(ok) else np.nan,
        "sd": float(ok.std(ddof=1)) if len(ok) > 1 else np.nan,
        "median": float(np.median(ok)) if len(ok) else np.nan,
        "min": float(ok.min()) if len(ok) else np.nan,
        "max": float(ok.max()) if len(ok) else np.nan,
    }


def fold_summary(result: CVResult) -> pd.DataFrame:
    """Fold metrics of two groups (ranking and threshold metrics)."""
    metrics = (
        list(RANKING_METRICS)
        + [f"{m}_{label}" for label in ("default", "tuned") for m in THRESHOLD_METRICS]
        + ["threshold"]
    )
    rows = []
    for metric in metrics:
        found = _fold_values(result, metric)
        rows.append({"metric": metric, "n_folds": found.pop("folds"), **found})
    return pd.DataFrame(rows)


def fold_table(result: CVResult, metrics: tuple[str, ...]) -> pd.DataFrame:
    """Fold metrics of several classes or of a continuous outcome."""
    rows = []
    for metric in metrics:
        found = _fold_values(result, metric)
        folds = found.pop("folds")
        rows.append({"metric": metric, **found, "folds": folds})
    return pd.DataFrame(rows)


# --- AUC confidence intervals -------------------------------------------------------
def _midranks(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def _delong_components(y: np.ndarray, score: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """AUC and its structural components per case and per control (fast midrank
    algorithm, Sun & Xu 2014)."""
    pos, neg = score[y == 1], score[y == 0]
    m, n = len(pos), len(neg)
    tx, ty, tz = _midranks(pos), _midranks(neg), _midranks(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    return float(auc), v01, v10


def delong_auc_variance(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    """AUC and its DeLong variance."""
    auc, v01, v10 = _delong_components(y, score)
    var = np.var(v01, ddof=1) / len(v01) + np.var(v10, ddof=1) / len(v10)
    return auc, float(var)


def no_overlap(auc: float) -> bool:
    """AUC of 1 or 0: every score of one group lies above every score of the other. The
    data then say nothing about the width of an interval: neither the variance nor a
    resample can give anything but the same AUC (Obuchowski & Lieber 2002)."""
    return not 1e-12 < auc < 1 - 1e-12  # rounding


# how the tables name the interval
DELONG = {"logit": "DeLong, logit scale", "wald": "DeLong"}
NO_OVERLAP = "not estimable (the scores of the groups do not overlap)"


def delong_ci(
    y: np.ndarray, score: np.ndarray, level: float = 0.95, interval: str = "logit"
) -> tuple[float, float, float]:
    """AUC with its interval from the DeLong variance.

    ``logit``: symmetric for log(AUC / (1 - AUC)) and transformed back, so it stays
    between 0 and 1; NaN for an AUC of 1 or 0. ``wald``: AUC +- z x SE, cut at 0 and 1, as
    pROC computes it; of width 0 for an AUC of 1 or 0."""
    auc, var = delong_auc_variance(y, score)
    half = stats.norm.ppf(0.5 + level / 2) * math.sqrt(max(var, 0.0))
    if interval == "wald":
        return auc, max(0.0, auc - half), min(1.0, auc + half)
    if interval != "logit":
        raise ValueError("interval must be logit or wald")
    if no_overlap(auc):
        return auc, np.nan, np.nan
    # NEW: default since 0.3.0. In simulations the plain interval missed the true AUC in
    # up to 14 % of the data sets instead of 5 % (groups of 15 to 100 persons), this one in
    # 4 to 5 % (scripts/benchmarks/public/auc_interval.py). Variance of the logit by the
    # delta method; qin2008 and kottas2014 compare such intervals (abstracts only)
    centre, half = math.log(auc / (1 - auc)), half / (auc * (1 - auc))
    low, high = (1 / (1 + math.exp(-(centre + side * half))) for side in (-1, 1))
    return auc, low, high


def delong_paired_test(
    y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray, level: float = 0.95
) -> dict[str, float]:
    """DeLong test of AUC(b) - AUC(a) for two scores on the same independent rows
    (DeLong et al. 1988): the covariance of the two AUCs comes from the structural
    components. p and CI are NaN when the variance is zero (e.g. identical rankings)."""
    auc_a, a01, a10 = _delong_components(y, score_a)
    auc_b, b01, b10 = _delong_components(y, score_b)
    s01, s10 = np.cov(np.vstack([a01, b01])), np.cov(np.vstack([a10, b10]))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / len(a01) + (
        s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]
    ) / len(a10)
    diff = auc_b - auc_a
    se = math.sqrt(var) if var > 0 else np.nan
    z = stats.norm.ppf(0.5 + level / 2)
    return {
        "difference": diff,
        "ci_low": diff - z * se,
        "ci_high": diff + z * se,
        "p": float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else np.nan,
    }


# who hears of the resamples (dev log R13): set by a step around its bootstrap
RESAMPLES: ContextVar[Callable[[int, int], None] | None] = ContextVar(
    "breathlab_resamples", default=None
)


@contextmanager
def resample_progress(hook: Callable[[int, int], None]) -> Iterator[None]:
    """``hook(done, total)`` hears of the subject resamples drawn inside the block."""
    token = RESAMPLES.set(hook)
    try:
        yield
    finally:
        RESAMPLES.reset(token)


def subject_resamples(groups: np.ndarray, n_boot: int, seed: int) -> Iterator[np.ndarray]:
    """Row indices of ``n_boot`` bootstrap samples of *subjects*: all rows of a drawn
    subject enter (rows of a subject are not independent)."""
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    index_of = {g: np.flatnonzero(groups == g) for g in unique}
    hook = RESAMPLES.get()
    for i in range(n_boot):
        drawn = rng.choice(unique, size=len(unique), replace=True)
        yield np.concatenate([index_of[g] for g in drawn])
        if hook is not None and ((i + 1) % 100 == 0 or i + 1 == n_boot):
            hook(i + 1, n_boot)


def subject_bootstrap_ci(
    statistic: Callable[[np.ndarray], float],
    y: np.ndarray | None,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[float, float, int]:
    """Percentile CI of ``statistic(row_indices)`` over subject resamples that give a
    finite value (e.g. a model fit that converged); returns (low, high, number of usable
    resamples). ``y``: class labels, of which a resample must contain every one that the
    data have (two or more); None for a continuous outcome, which sets no condition."""
    classes = 0 if y is None else max(2, len(np.unique(y)))
    values = [
        value
        for idx in subject_resamples(groups, n_boot, seed)
        if (y is None or len(np.unique(y[idx])) == classes) and np.isfinite(value := statistic(idx))
    ]
    if not values:
        return np.nan, np.nan, 0
    alpha = (1 - level) / 2
    lo, hi = np.percentile(values, [100 * alpha, 100 * (1 - alpha)])
    return float(lo), float(hi), len(values)


def bootstrap_auc_ci(
    y: np.ndarray,
    score: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[float, float, float, int]:
    """Percentile CI resampling *subjects* (all rows of a drawn subject enter); none for an
    AUC of 1 or 0, which every resample repeats (``no_overlap``)."""
    point = float(roc_auc_score(y, score))
    if no_overlap(point):
        return point, np.nan, np.nan, 0
    lo, hi, n_ok = subject_bootstrap_ci(
        lambda idx: roc_auc_score(y[idx], score[idx]), y, groups, n_boot, seed, level
    )
    return point, lo, hi, n_ok


def bootstrap_auc_difference(
    y: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    level: float = 0.95,
) -> tuple[float, float, float, int]:
    """AUC(b) - AUC(a) of two scores on the same rows with a paired percentile CI: each
    resample draws subjects once and evaluates both scores on the same rows. No interval
    when both AUCs are 1 or 0 (``no_overlap``)."""

    def diff(idx: np.ndarray) -> float:
        return float(roc_auc_score(y[idx], score_b[idx]) - roc_auc_score(y[idx], score_a[idx]))

    point = diff(np.arange(len(y)))
    if no_overlap(roc_auc_score(y, score_a)) and no_overlap(roc_auc_score(y, score_b)):
        return point, np.nan, np.nan, 0
    lo, hi, n_ok = subject_bootstrap_ci(diff, y, groups, n_boot, seed, level)
    return point, lo, hi, n_ok


def wilson_ci(successes: int, total: int, level: float = 0.95) -> tuple[float, float]:
    if total == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(0.5 + level / 2)
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def oof_classification(result: CVResult) -> pd.DataFrame:
    """One prediction per evaluation unit at the tuned threshold: each outer fold
    classifies its test units with its own threshold; across repeats the majority vote is taken
    (ties count as positive)."""
    n = len(result.row_ids)
    votes, count = np.zeros(n), np.zeros(n)
    for fold in result.folds:
        votes[fold["test_idx"]] += (fold["y_prob"] >= fold["threshold"]).astype(int)
        count[fold["test_idx"]] += 1
    return pd.DataFrame(
        {
            "row_id": result.row_ids,
            "group": result.groups,
            "y_true": result.y,
            "y_pred": (votes / np.where(count > 0, count, np.nan) >= 0.5).astype(int),
        }
    )[count > 0].reset_index(drop=True)  # one row per evaluation unit


def percentile_interval(values: list[float], level: float) -> tuple[float, float]:
    """Percentile interval of resampled values; NaN without any."""
    if not values:
        return np.nan, np.nan
    low, high = np.percentile(values, [100 * (0.5 - level / 2), 100 * (0.5 + level / 2)])
    return float(low), float(high)


def classification_with_ci(
    table: pd.DataFrame, n_boot: int = 2000, seed: int = 42, level: float = 0.95
) -> pd.DataFrame:
    """Sensitivity, specificity, PPV, NPV with intervals: Wilson when every subject has
    one row, subject bootstrap otherwise (rows of a subject are not independent)."""
    y, pred, groups = (table[c].to_numpy() for c in ("y_true", "y_pred", "group"))

    def measures(yy: np.ndarray, pp: np.ndarray) -> dict[str, tuple[int, int]]:
        tp = int(((yy == 1) & (pp == 1)).sum())
        tn = int(((yy == 0) & (pp == 0)).sum())
        fp = int(((yy == 0) & (pp == 1)).sum())
        fn = int(((yy == 1) & (pp == 0)).sum())
        return {
            "sensitivity": (tp, tp + fn),
            "specificity": (tn, tn + fp),
            "ppv": (tp, tp + fp),
            "npv": (tn, tn + fn),
            "accuracy": (tp + tn, len(yy)),
        }

    base = measures(y, pred)
    clustered = len(np.unique(groups)) < len(groups)
    boot: dict[str, list[float]] = {k: [] for k in base}
    ratio_boot: dict[str, list[float]] = {"lr_positive": [], "lr_negative": []}
    if clustered:
        for idx in subject_resamples(groups, n_boot, seed):
            drawn = measures(y[idx], pred[idx])
            for key, (num, den) in drawn.items():
                if den:
                    boot[key].append(num / den)
            for key, value in likelihood_ratios(drawn).items():
                if np.isfinite(value) and value > 0:
                    ratio_boot[key].append(value)
    rows = []
    for key, (num, den) in base.items():
        if clustered:
            lo, hi = percentile_interval(boot[key], level)
            method = "subject bootstrap"
        else:
            lo, hi = wilson_ci(num, den, level)
            method = "Wilson"
        rows.append(
            {
                "measure": key,
                "estimate": num / den if den else np.nan,
                "numerator": num,
                "denominator": den,
                "ci_low": lo,
                "ci_high": hi,
                "ci_method": method,
            }
        )
    ratios = likelihood_ratios(base)
    simel = likelihood_ratio_ci(base, level)
    for key, value in ratios.items():
        if not np.isfinite(value) or value == 0:
            lo, hi, method = np.nan, np.nan, "not estimable (a zero cell)"
        elif clustered:
            lo, hi = percentile_interval(ratio_boot[key], level)
            method = "subject bootstrap"
        else:
            lo, hi = simel[key]
            method = "log method (Simel et al. 1991)"
        rows.append(
            {
                "measure": key,
                "estimate": value,
                "numerator": np.nan,
                "denominator": np.nan,
                "ci_low": lo,
                "ci_high": hi,
                "ci_method": method,
            }
        )
    return pd.DataFrame(rows)


def likelihood_ratios(counts: dict[str, tuple[int, int]]) -> dict[str, float]:
    """LR+ = sens / (1 - spec), LR- = (1 - sens) / spec from (numerator, denominator)
    pairs of ``classification_with_ci``; inf / 0 / NaN when a cell is zero."""
    (tp, n1), (tn, n0) = counts["sensitivity"], counts["specificity"]
    if not n1 or not n0:
        return {"lr_positive": np.nan, "lr_negative": np.nan}
    sens, spec = tp / n1, tn / n0
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "lr_positive": float(np.divide(sens, 1 - spec)),
            "lr_negative": float(np.divide(1 - sens, spec)),
        }


def likelihood_ratio_ci(
    counts: dict[str, tuple[int, int]], level: float = 0.95
) -> dict[str, tuple[float, float]]:
    """Log-method intervals of the likelihood ratios (Simel et al. 1991): SE(ln LR+) =
    sqrt((1 - sens) / tp + spec / fp), SE(ln LR-) = sqrt(sens / fn + (1 - spec) / tn),
    written with the cell counts."""
    (tp, n1), (tn, n0) = counts["sensitivity"], counts["specificity"]
    fn, fp = n1 - tp, n0 - tn
    z = stats.norm.ppf(0.5 + level / 2)
    out = {"lr_positive": (np.nan, np.nan), "lr_negative": (np.nan, np.nan)}
    ratios = likelihood_ratios(counts)
    if min(tp, fp) > 0:
        se = math.sqrt(1 / tp - 1 / n1 + 1 / fp - 1 / n0)
        out["lr_positive"] = tuple(ratios["lr_positive"] * math.exp(s * z * se) for s in (-1, 1))
    if min(fn, tn) > 0:
        se = math.sqrt(1 / fn - 1 / n1 + 1 / tn - 1 / n0)
        out["lr_negative"] = tuple(ratios["lr_negative"] * math.exp(s * z * se) for s in (-1, 1))
    return out  # type: ignore[return-value]


def mcnemar_mid_p(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Discordant pairs (a right / b wrong, a wrong / b right) and the mid-p McNemar
    test (Fagerland et al. 2013): 2 P(X <= min) - P(X = min), X ~ Bin(n, 1/2)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return only_a, only_b, 1.0
    p = 2 * stats.binom.cdf(k, n, 0.5) - stats.binom.pmf(k, n, 0.5)
    return only_a, only_b, float(min(p, 1.0))


# --- calibration ----------------------------------------------------------------------
def recalibration(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    """Logistic recalibration on logit(prob) (Van Calster et al. 2019): ``citl`` =
    intercept with the slope fixed at 1 (calibration-in-the-large, ideal 0);
    ``intercept`` and ``slope`` of the logistic model with free slope (slope ideal 1).
    Updated probabilities: expit(citl + logit p), or expit(intercept + slope logit p).
    ``separated`` = 1.0 when the scores separate the classes perfectly: the free slope
    then has no finite estimate (Albert & Anderson 1984) and its value is meaningless."""
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    p = np.clip(prob, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", PerfectSeparationWarning)
        slope_fit = sm.GLM(y, sm.add_constant(logit), family=sm.families.Binomial()).fit()
    separated = any(issubclass(w.category, PerfectSeparationWarning) for w in caught)
    intercept_fit = sm.GLM(
        y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=logit
    ).fit()
    return {
        "citl": float(intercept_fit.params[0]),
        "intercept": float(slope_fit.params[0]),
        "slope": float(slope_fit.params[1]),
        "separated": float(separated),
    }


def calibration(
    y: np.ndarray, prob: np.ndarray, n_bins: int = 10
) -> tuple[dict[str, float], pd.DataFrame]:
    """Calibration intercept (calibration-in-the-large, slope fixed at 1), slope
    (logistic recalibration) and Brier score (Van Calster et al. 2019); binned curve
    over quantiles of the predicted probability. Under perfect separation the slope has
    no finite estimate (Albert & Anderson 1984): it is NaN and ``slope_estimable`` 0."""
    fit = recalibration(y, prob)
    separated = bool(fit["separated"])
    measures = {
        "calibration_intercept": fit["citl"],
        "calibration_slope": np.nan if separated else fit["slope"],
        "slope_estimable": float(not separated),
        "brier": float(np.mean((prob - y) ** 2)),
        "brier_reference": float(np.mean(y) * (1 - np.mean(y))),  # predicting prevalence
        "n": len(y),
    }
    bins = pd.qcut(prob, q=min(n_bins, len(np.unique(prob))), duplicates="drop")
    curve = (
        pd.DataFrame({"bin": bins, "p": prob, "y": y})
        .groupby("bin", observed=True)
        .agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size"))
        .reset_index(drop=True)
    )
    return measures, curve


# --- clinical utility -----------------------------------------------------------------
def decision_curve(y: np.ndarray, prob: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """Net benefit per threshold probability t (Vickers & Elkin 2006): treat when
    prob >= t; NB = TP/n - FP/n * t/(1 - t). Treat all: share - (1 - share) * t/(1 - t)
    with share = case share of the rows; treat none: 0."""
    if np.any((thresholds < 0) | (thresholds >= 1)):
        raise ValueError("threshold probabilities must be at least 0 and below 1")
    n, share = len(y), float(np.mean(y))
    odds = thresholds / (1 - thresholds)
    treated = prob[None, :] >= thresholds[:, None]
    tp = (treated & (y[None, :] == 1)).sum(axis=1)
    fp = (treated & (y[None, :] == 0)).sum(axis=1)
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "net_benefit_model": tp / n - fp / n * odds,
            "net_benefit_treat_all": share - (1 - share) * odds,
            "net_benefit_treat_none": 0.0,
        }
    )


# --- permutation tests ----------------------------------------------------------------
def permute_labels(
    y: np.ndarray, groups: np.ndarray, design: str, rng: np.random.Generator
) -> np.ndarray:
    """Labels under the null hypothesis.

    independent: shuffle the labels between *subjects* (all rows of a subject keep
    one label). paired: the exchangeable unit is a person's whole condition, not a row:
    for every person measured in both groups, the two conditions swap their labels
    with probability 1/2, so replicates of one condition always stay together (a
    row-wise shuffle could give one visit both labels). Persons with one condition keep
    theirs. This tests "no difference between the conditions"; with a fixed order
    (before / after) a time trend would still count as a difference - a question of
    interpretation, not of the test. (scikit-learn's ``groups`` argument of
    permutation_test_score permutes rows *within* groups.)
    """
    y = np.asarray(y)
    if within_person(design):
        out = y.copy()
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            if len(np.unique(y[idx])) == 2 and rng.random() < 0.5:
                out[idx] = 1 - y[idx]
        return out
    subjects = pd.Series(y).groupby(groups).first()
    shuffled = pd.Series(rng.permutation(subjects.to_numpy()), index=subjects.index)
    return shuffled.loc[groups].to_numpy()


def _mean_fold_auc(folds: Sequence[dict[str, Any]]) -> float:
    """Mean fold AUC; for a regression the mean fold R² (M17 part E)."""
    key = "r2" if folds and "r2" in folds[0] else "auc"
    return float(np.nanmean([f[key] for f in folds]))


def _fixed_cv_auc(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    children: Sequence[tuple[str, Any]],
    params: dict[str, Any],
    settings: CVSettings,
    units: np.ndarray | None = None,
) -> float:
    aucs = []
    for _, train, test in outer_splits(y, groups, settings):
        pipe, _ = build_pipeline(children, settings.seed, X.shape[1])
        pipe.set_params(**params)
        pipe.fit(X[train], y[train])
        if getattr(settings, "task", "classification") == "regression":
            rows, pred = per_unit(
                test,
                np.ravel(pipe.predict(X[test])),
                units if settings.unit == "occasion" else None,
            )
            if len(rows) > 1:
                aucs.append(regression_scores(y[rows], pred)["r2"])
            continue
        classes = np.unique(y)
        scores = pipe.predict_proba(X[test])
        if len(classes) == 2:
            scores = scores[:, 1]
        rows, prob = per_unit(test, scores, units if settings.unit == "occasion" else None)
        if len(np.unique(y[rows])) < len(classes):
            continue  # a class missing in the test part: no AUC
        if len(classes) == 2:
            aucs.append(roc_auc_score(y[rows], prob))
        else:  # Hand & Till (M17 part D)
            aucs.append(roc_auc_score(y[rows], prob, multi_class="ovo", labels=classes))
    return float(np.mean(aucs))


def permutation_test(
    X: np.ndarray,
    result: CVResult,
    mode: str = "full",
    n_permutations: int = 1000,
    cv_repeats: int | None = None,
    seed: int = 42,
    n_jobs: int = 1,
    progress: Callable[..., None] | None = None,
    cancel: threading.Event | None = None,
) -> dict[str, Any]:
    """Permutation test of the mean fold AUC against chance; p = (C + 1) / (n + 1).

    full: every permutation re-runs the whole nested procedure (tuning, threshold),
    as the observed result did - the null includes the selection step (Ojala &
    Garriga 2010). fixed: one hyperparameter configuration derived from the outer
    folds; fast but the configuration was chosen with the real labels,
    so the p-value is only approximate (likely too small).
    """
    y, groups = result.y, result.groups
    settings = result.settings
    if cv_repeats is not None:
        settings = CVSettings(**{**settings.__dict__, "outer_repeats": cv_repeats, "n_jobs": 1})
    else:
        settings = CVSettings(**{**settings.__dict__, "n_jobs": 1})
    check_design(y, groups, settings)
    rng = np.random.default_rng(seed)
    permuted = [permute_labels(y, groups, result.design, rng) for _ in range(n_permutations)]

    if mode == "full":
        if cv_repeats is None or cv_repeats == result.settings.outer_repeats:
            observed = _mean_fold_auc(result.folds)
        else:  # the observed value with the permutations' folds (shown, dev log R13)

            def first(fraction: float, message: str | None = None, **_units: Any) -> None:
                if progress is not None:
                    progress(
                        0.0,
                        f"observed value with {settings.outer_repeats} x "
                        f"{settings.outer_k} folds: {message}",
                        done=0,
                        total=n_permutations,
                        unit="permutation",
                    )

            observed = _mean_fold_auc(
                nested_cv(
                    X, y, groups, result.children, settings, first, cancel, units=result.units
                )
            )

        def one(y_perm: np.ndarray) -> float:
            return _mean_fold_auc(
                nested_cv(X, y_perm, groups, result.children, settings, units=result.units)
            )

        params: dict[str, Any] = {}
    elif mode == "fixed":
        params = fixed_params(result.folds)
        observed = _fixed_cv_auc(X, y, groups, result.children, params, settings, result.units)

        def one(y_perm: np.ndarray) -> float:
            return _fixed_cv_auc(X, y_perm, groups, result.children, params, settings, result.units)
    else:
        raise ValueError("mode must be full or fixed")

    scores = []
    runner = resources.parallel(resources.n_jobs(n_jobs), return_as="generator")  # dev log R8
    for score in runner(delayed(one)(y_perm) for y_perm in permuted):
        scores.append(score)
        if progress is not None:
            progress(
                len(scores) / n_permutations,
                f"permutation {len(scores)}/{n_permutations}",
                done=len(scores),
                total=n_permutations,
                unit="permutation",
            )
        if cancel is not None and cancel.is_set():
            break
    null = np.asarray(scores)
    return {
        "mode": mode,
        "statistic": "mean fold AUC",
        "observed": observed,
        "n_permutations": len(null),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)) if len(null) > 1 else np.nan,
        "count_ge_observed": at_least_observed(observed, null),
        "p_value": permutation_p(observed, null),
        "smallest_attainable_p": 1 / (len(null) + 1),
        "cv": f"{settings.outer_repeats} x {settings.outer_k}-fold ({settings.grouping})",
        "permutation_unit": "within subject" if within_person(result.design) else "subject",
        "fixed_params": params,
        "null": null,
    }
