"""Nested cross-validation with inner tuning and an inner-loop decision threshold.

Folds are grouped by subject: replicate measurements of one subject never sit in training
and test at the same time, in the outer *and* the inner loop. ``grouping: none``
(one run per subject) is refused when a subject has several rows.

Hyperparameters, the decision threshold and every fitted transform see only the
outer training partition; the outer test fold is used for evaluation only.

Evaluation unit (external method review 2026-11-24, P1.4): with ``unit: occasion`` the
rows of one measurement occasion (technical replicates, see ``ml.data.occasion_units``)
are still separate rows for fitting, but the decision threshold, the fold metrics and
the out-of-fold scores use one score per occasion (the mean over its rows), so an
occasion with more replicates does not weigh more.
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    ParameterGrid,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline

from breathlab import resources, ticks
from breathlab.ml.models import SigmoidCalibrated

THRESHOLD_METRICS = ("f1", "recall", "specificity", "precision", "accuracy")
RANKING_METRICS = ("auc", "ap")


class CVError(Exception):
    pass


@dataclass(frozen=True)
class CVSettings:
    outer_k: int = 5
    outer_repeats: int = 20
    inner_k: int = 5
    grouping: str = "subject"  # subject | none
    scoring: str = "roc_auc"
    threshold: str = "min_sensitivity"  # min_sensitivity | youden | f1
    min_sensitivity: float = 0.9
    max_candidates: int | None = None
    seed: int = 42
    n_jobs: int = 1
    unit: str = "occasion"  # occasion | row: what threshold and metrics count
    calibration: str = "none"  # none | sigmoid (M17 part C)
    task: str = "classification"  # classification | regression (M17 part E)


@dataclass
class CVResult:
    row_ids: list[str]
    y: np.ndarray
    groups: np.ndarray
    feature_names: list[str]
    folds: list[dict[str, Any]]
    settings: CVSettings
    children: list[tuple[str, Any]]  # (id, InFoldStep) - the recipe, for re-runs
    label: str
    primary: bool
    probabilistic: bool  # predict_proba is a probability (calibration meaningful)
    contrast: str
    design: str
    warnings: dict[str, int] = field(default_factory=dict)
    units: np.ndarray | None = None  # occasion per row (None: every row its own unit)
    classes: list[str] | None = None  # class names of the codes 0..K-1 (several classes)

    @property
    def multiclass(self) -> bool:
        return getattr(self, "classes", None) is not None and len(self.classes or []) > 2

    @property
    def regression(self) -> bool:
        return getattr(self.settings, "task", "classification") == "regression"

    @property
    def outcome(self) -> str:
        if self.regression:
            return "continuous"
        return "multiclass" if self.multiclass else "binary"

    @property
    def unit(self) -> str:
        """'occasion' when scores were averaged over the rows of an occasion, else 'row'."""
        if self.units is None or self.settings.unit != "occasion":
            return "row"
        return "occasion" if len(np.unique(self.units)) < len(self.units) else "row"

    @property
    def n_folds(self) -> int:
        return len(self.folds)


def specificity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan


def pick_threshold(
    y_true: np.ndarray, y_prob: np.ndarray, method: str, min_sensitivity: float = 0.9
) -> float:
    """Decision threshold from out-of-fold *training* probabilities; always one of them.

    ``min_sensitivity``: among the thresholds that reach the sensitivity the one with the
    fewest false alarms, of several the one that finds more cases. ``youden``: max
    TPR - FPR. ``f1``: max F1.
    """
    if method == "youden":
        # without the first point of roc_curve: its threshold is infinite (nobody positive)
        fpr, tpr, thr = (values[1:] for values in roc_curve(y_true, y_prob))
        return float(thr[np.argmax(tpr - fpr)])
    if method == "f1":
        prec, rec, thr = precision_recall_curve(y_true, y_prob)
        f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
        return float(thr[np.argmax(f1)])
    if method == "min_sensitivity":
        # every threshold: roc_curve otherwise leaves out points on a straight line, which
        # tied scores make diagonal, and with them thresholds with fewer false alarms
        fpr, tpr, thr = roc_curve(y_true, y_prob, drop_intermediate=False)
        reached = np.flatnonzero(tpr >= min_sensitivity)  # the last point has 1
        return float(thr[reached[np.lexsort((-tpr[reached], fpr[reached]))[0]]])
    raise ValueError("threshold must be min_sensitivity, youden or f1")


def separates(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> bool:
    """Does the threshold find a larger share of the cases than of the controls?"""
    found = y_prob >= thr
    return bool(found[y_true == 1].mean() - found[y_true == 0].mean() > 1e-12)  # rounding


def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, float]:
    y_pred = (y_prob >= thr).astype(int)
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def build_pipeline(
    children: Sequence[tuple[str, Any]], seed: int, n_features: int
) -> tuple[Pipeline, dict[str, list[Any]]]:
    steps, grid = [], {}
    for child_id, step in children:
        steps.append((child_id, step.build(seed)))
        for name, values in step.grid(n_features).items():
            grid[f"{child_id}__{name}"] = list(values)
    return Pipeline(steps), grid


def check_design(y: np.ndarray, groups: np.ndarray, settings: CVSettings) -> None:
    if settings.grouping == "none" and len(np.unique(groups)) < len(groups):
        raise CVError(
            "grouping 'none' with several rows per subject would leak between folds; "
            "use grouping: subject"
        )
    frame = pd.DataFrame({"y": y, "g": groups})
    if getattr(settings, "task", "classification") == "regression":
        n = frame["g"].nunique()
        if n < settings.outer_k:
            raise CVError(f"{n} subject(s), fewer than outer_k = {settings.outer_k}")
        return
    for cls in np.unique(y):
        n = frame.loc[frame["y"] == cls, "g"].nunique()
        if n < settings.outer_k:
            raise CVError(
                f"class {cls} has {n} subject(s), fewer than outer_k = {settings.outer_k}"
            )


def outer_splits(
    y: np.ndarray, groups: np.ndarray, settings: CVSettings
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(repeat, train_idx, test_idx) for every outer fold."""
    X_dummy = np.zeros((len(y), 1))
    out = []
    if getattr(settings, "task", "classification") == "regression":  # no classes to stratify
        for repeat in range(settings.outer_repeats):
            seed = settings.seed + repeat
            if settings.grouping == "none":
                folds = KFold(n_splits=settings.outer_k, shuffle=True, random_state=seed)
                parts = folds.split(X_dummy)
            else:
                folds = GroupKFold(n_splits=settings.outer_k, shuffle=True, random_state=seed)
                parts = folds.split(X_dummy, y, groups)
            out += [(repeat, train, test) for train, test in parts]
        return out
    if settings.grouping == "none":
        splitter = RepeatedStratifiedKFold(
            n_splits=settings.outer_k, n_repeats=settings.outer_repeats, random_state=settings.seed
        )
        for i, (train, test) in enumerate(splitter.split(X_dummy, y)):
            out.append((i // settings.outer_k, train, test))
        return out
    for repeat in range(settings.outer_repeats):
        splitter = StratifiedGroupKFold(
            n_splits=settings.outer_k, shuffle=True, random_state=settings.seed + repeat
        )
        for train, test in splitter.split(X_dummy, y, groups):
            out.append((repeat, train, test))
    return out


def inner_cv(settings: CVSettings) -> Any:
    if getattr(settings, "task", "classification") == "regression":
        if settings.grouping == "none":
            return KFold(n_splits=settings.inner_k, shuffle=True, random_state=settings.seed)
        return GroupKFold(n_splits=settings.inner_k, shuffle=True, random_state=settings.seed)
    if settings.grouping == "none":
        return StratifiedKFold(n_splits=settings.inner_k, shuffle=True, random_state=settings.seed)
    return StratifiedGroupKFold(n_splits=settings.inner_k, shuffle=True, random_state=settings.seed)


def _search(pipe: Pipeline, grid: dict[str, list[Any]], settings: CVSettings) -> Any:
    if not grid:
        return None
    n_grid = len(ParameterGrid(grid))
    if settings.max_candidates is not None and settings.max_candidates < n_grid:
        return RandomizedSearchCV(
            pipe,
            grid,
            cv=inner_cv(settings),
            scoring=settings.scoring,
            n_iter=settings.max_candidates,
            n_jobs=1,
            random_state=settings.seed,
        )
    return GridSearchCV(pipe, grid, cv=inner_cv(settings), scoring=settings.scoring, n_jobs=1)


def feature_importances(estimator: Pipeline, n_features: int) -> np.ndarray | None:
    """Impurity importances / |coefficients| mapped back to the input features."""
    estimator = getattr(estimator, "estimator", estimator)  # a calibrated wrapper
    mask = np.ones(n_features, dtype=bool)
    for _, step in estimator.steps[:-1]:
        if hasattr(step, "get_support"):
            support = np.asarray(step.get_support())
            new = np.zeros(n_features, dtype=bool)
            new[np.flatnonzero(mask)[support]] = True
            mask = new
    clf = estimator.steps[-1][1]
    if hasattr(clf, "feature_importances_"):
        values = np.asarray(clf.feature_importances_)
    elif hasattr(clf, "coef_"):  # several classes: the largest |coefficient|
        values = np.abs(np.atleast_2d(clf.coef_)).max(axis=0)
    else:
        return None
    if len(values) != mask.sum():
        return None
    out = np.zeros(n_features)
    out[mask] = values
    return out


def _has_l1(clf: Any) -> bool:
    """An L1 part in the penalty (scikit-learn >= 1.8: ``l1_ratio`` alone; before:
    ``penalty='l1'`` or ``'elasticnet'``)."""
    penalty = getattr(clf, "penalty", None)
    ratio = getattr(clf, "l1_ratio", None)
    return penalty in ("l1", "elasticnet") or (
        penalty in (None, "deprecated") and ratio is not None and float(ratio) > 0
    )


def feature_selection(estimator: Pipeline, n_features: int) -> np.ndarray | None:
    """The input features the fitted model uses (dev log M17 part B): kept by in-fold
    filters, and of those the ones with a non-zero coefficient (L1) or a non-zero
    shrunken difference (``model.nsc``). None: nothing was selected."""
    estimator = getattr(estimator, "estimator", estimator)  # a calibrated wrapper
    mask = np.ones(n_features, dtype=bool)
    filtered = False
    for _, step in estimator.steps[:-1]:
        if hasattr(step, "get_support"):
            support = np.asarray(step.get_support())
            new = np.zeros(n_features, dtype=bool)
            new[np.flatnonzero(mask)[support]] = True
            mask, filtered = new, True
    clf = estimator.steps[-1][1]
    used = None
    if hasattr(clf, "active_"):
        used = np.asarray(clf.active_, dtype=bool)
    elif hasattr(clf, "coef_") and _has_l1(clf):
        used = np.any(np.atleast_2d(clf.coef_) != 0, axis=0)
    if used is not None and len(used) == mask.sum():
        new = np.zeros(n_features, dtype=bool)
        new[np.flatnonzero(mask)[used]] = True
        return new
    return mask if filtered else None


def regression_scores(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, out-of-sample R² (against the mean of ``y``), calibration-in-the-large
    (mean of y - prediction) and calibration slope (y regressed on the prediction)."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    resid = y - pred
    total = float(((y - y.mean()) ** 2).sum())
    spread = float(((pred - pred.mean()) ** 2).sum())
    return {
        "rmse": float(np.sqrt(np.mean(resid**2))),
        "mae": float(np.mean(np.abs(resid))),
        "r2": 1 - float((resid**2).sum()) / total if total > 0 else np.nan,
        "citl": float(resid.mean()),
        "slope": float(((pred - pred.mean()) * (y - y.mean())).sum() / spread)
        if spread > 0
        else np.nan,
    }


def _regression_fold(
    index: int,
    repeat: int,
    test: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    best: Any,
    fitted: FittedProcedure,
    units: np.ndarray | None,
) -> dict[str, Any]:
    """One outer fold of a regression: predictions (mean per occasion) and their errors."""
    test, pred = per_unit(test, np.ravel(best.predict(X[test])), units)
    y_te = y[test]
    scores = regression_scores(y_te, pred) if len(y_te) > 1 else {}
    return {
        "fold": index,
        "repeat": repeat,
        "test_idx": test,
        "y_true": y_te,
        "y_pred": pred,
        "best_params": fitted.best_params,
        "auc": np.nan,
        **{k: scores.get(k, np.nan) for k in ("rmse", "mae", "r2")},
        "importances": feature_importances(best, X.shape[1]),
        "selected": feature_selection(best, X.shape[1]),
        "n_convergence_warnings": fitted.n_convergence_warnings,
    }


def _multiclass_fold(
    index: int,
    repeat: int,
    test: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    best: Any,
    fitted: FittedProcedure,
    units: np.ndarray | None,
) -> dict[str, Any]:
    """One outer fold with several classes: probabilities per class, the class with the
    highest probability, Hand & Till's AUC (NaN when the test part lacks a class)."""
    classes = np.unique(y)
    test, prob = per_unit(test, best.predict_proba(X[test]), units)
    y_te = y[test]
    pred = classes[np.argmax(prob, axis=1)]
    complete = len(np.unique(y_te)) == len(classes)
    auc = roc_auc_score(y_te, prob, multi_class="ovo", labels=classes) if complete else np.nan
    return {
        "fold": index,
        "repeat": repeat,
        "test_idx": test,
        "y_true": y_te,
        "y_prob": prob,  # units x classes
        "y_pred": pred,
        "best_params": fitted.best_params,
        "auc": auc,
        "accuracy": float(np.mean(pred == y_te)),
        "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
        "importances": feature_importances(best, X.shape[1]),
        "selected": feature_selection(best, X.shape[1]),
        "n_convergence_warnings": fitted.n_convergence_warnings,
    }


def per_unit(
    idx: np.ndarray, prob: np.ndarray, units: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Rows ``idx`` with scores ``prob`` -> (first row of every unit, mean score of the
    unit). Without units every row is its own unit."""
    if units is None:
        return idx, prob
    keys = units[idx]
    matrix = np.asarray(prob).reshape(len(idx), -1)
    frame = pd.DataFrame(matrix, columns=[f"p{j}" for j in range(matrix.shape[1])])
    frame.insert(0, "key", keys)
    frame.insert(0, "row", idx)
    grouped = frame.groupby("key", sort=False)
    first = grouped["row"].min().to_numpy()
    mean = grouped[[f"p{j}" for j in range(matrix.shape[1])]].mean().to_numpy()
    order = np.argsort(first)
    mean = mean[order]
    return first[order], (mean[:, 0] if np.asarray(prob).ndim == 1 else mean)


@dataclass
class FittedProcedure:
    """Outcome of the modelling procedure on one training set."""

    estimator: Pipeline  # tuned and refitted on every training row
    best_params: dict[str, Any]
    threshold: float  # from inner out-of-fold scores of the training rows
    n_convergence_warnings: int
    separates: bool = True  # False: no better than chance there at the threshold


def fit_procedure(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    children: Sequence[tuple[str, Any]],
    settings: CVSettings,
    units: np.ndarray | None = None,
) -> FittedProcedure:
    """Inner (grouped) search, refit on all given rows, threshold by the settings' rule
    from inner out-of-fold scores (one mean score per occasion with ``unit: occasion``).
    The training part of every outer fold and the final model (``model.freeze``) run
    exactly this."""
    pipe, grid = build_pipeline(children, settings.seed, X.shape[1])
    split_kwargs = {"groups": groups} if settings.grouping == "subject" else {}
    regression = getattr(settings, "task", "classification") == "regression"
    multiclass = not regression and len(np.unique(y)) > 2
    if regression:  # squared error in the inner search; no threshold (M17 part E)
        settings = CVSettings(**{**settings.__dict__, "scoring": "neg_mean_squared_error"})
    if multiclass:  # Hand & Till's AUC in the inner search; no threshold (M17 part D)
        settings = CVSettings(**{**settings.__dict__, "scoring": "roc_auc_ovo"})
        if getattr(settings, "calibration", "none") != "none":
            raise ValueError("sigmoid calibration is a two-group method")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        search = _search(pipe, grid, settings)
        if search is None:
            best = clone(pipe).fit(X, y)
            best_params: dict[str, Any] = {}
        else:
            search.fit(X, y, **split_kwargs)
            best, best_params = search.best_estimator_, dict(search.best_params_)
        inner_prob = cross_val_predict(
            clone(best),
            X,
            y,
            cv=inner_cv(settings),
            method="predict" if regression else "predict_proba",
            n_jobs=1,
            **split_kwargs,
        )
    n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    if multiclass or regression:
        return FittedProcedure(best, best_params, np.nan, n_conv)
    inner_prob = inner_prob[:, 1]
    if getattr(settings, "calibration", "none") == "sigmoid":
        best = SigmoidCalibrated(best).fit_map(inner_prob, y)
        inner_prob = best.map(inner_prob)
    if settings.unit != "occasion":
        units = None
    rows, prob = per_unit(np.arange(len(y)), inner_prob, units)
    thr = pick_threshold(y[rows], prob, settings.threshold, settings.min_sensitivity)
    return FittedProcedure(best, best_params, thr, n_conv, separates(y[rows], prob, thr))


def run_fold(
    index: int,
    repeat: int,
    train: np.ndarray,
    test: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    children: Sequence[tuple[str, Any]],
    settings: CVSettings,
    units: np.ndarray | None = None,
    tick_folder: Path | None = None,
) -> dict[str, Any]:
    ticks.use(tick_folder)  # long fits count their epochs into it (dev log R13)
    if settings.unit != "occasion":
        units = None
    fitted = fit_procedure(
        X[train],
        y[train],
        groups[train],
        children,
        settings,
        None if units is None else units[train],
    )
    best, thr = fitted.estimator, fitted.threshold
    if getattr(settings, "task", "classification") == "regression":
        return _regression_fold(index, repeat, test, X, y, best, fitted, units)
    if len(np.unique(y)) > 2:
        return _multiclass_fold(index, repeat, test, X, y, best, fitted, units)
    test, y_prob = per_unit(test, best.predict_proba(X[test])[:, 1], units)
    y_te = y[test]
    two_classes = len(np.unique(y_te)) == 2
    result: dict[str, Any] = {
        "fold": index,
        "repeat": repeat,
        "test_idx": test,  # one row per evaluation unit (its first row)
        "y_true": y_te,
        "y_prob": y_prob,
        "threshold": thr,
        "separates": fitted.separates,
        "best_params": fitted.best_params,
        "auc": roc_auc_score(y_te, y_prob) if two_classes else np.nan,
        "ap": average_precision_score(y_te, y_prob) if two_classes else np.nan,
        "importances": feature_importances(best, X.shape[1]),
        "selected": feature_selection(best, X.shape[1]),
        "n_convergence_warnings": fitted.n_convergence_warnings,
    }
    for label, t in (("default", 0.5), ("tuned", thr)):
        for name, value in threshold_metrics(y_te, y_prob, t).items():
            result[f"{name}_{label}"] = value
    return result


def fits_per_fold(
    children: Sequence[tuple[str, Any]], settings: CVSettings, n_features: int
) -> int:
    """Model fits in one outer fold: every candidate of the inner search in every inner
    fold, the refit, and the inner folds once more for the threshold (``fit_procedure``)."""
    _pipe, grid = build_pipeline(children, settings.seed, n_features)
    if not grid:
        return 1 + settings.inner_k
    candidates = len(ParameterGrid(grid))
    if settings.max_candidates is not None:
        candidates = min(candidates, settings.max_candidates)
    return candidates * settings.inner_k + 1 + settings.inner_k


def _ticks_per_fit(children: Sequence[tuple[str, Any]]) -> int:
    """Units a single fit reports from its worker (the epochs of the CNN; 0: none)."""
    return sum(int(getattr(step, "ticks_per_fit", lambda: 0)()) for _id, step in children)


def nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    children: Sequence[tuple[str, Any]],
    settings: CVSettings,
    progress: Callable[..., None] | None = None,
    cancel: threading.Event | None = None,
    units: np.ndarray | None = None,
    tick_folder: Path | None = None,
) -> list[dict[str, Any]]:
    """The outer folds, in parallel. ``progress(fraction, message, done=, total=,
    unit=)`` hears of every finished fold; with ``tick_folder`` and an estimator that
    counts its epochs (the CNN), also of the epochs inside the folds (dev log R13)."""
    check_design(y, groups, settings)
    splits = outer_splits(y, groups, settings)
    per_fit = _ticks_per_fit(children) if progress is not None and tick_folder else 0
    folder = tick_folder if per_fit else None
    expected = len(splits) * fits_per_fold(children, settings, X.shape[1]) * per_fit
    tasks = (
        delayed(run_fold)(i, r, train, test, X, y, groups, children, settings, units, folder)
        for i, (r, train, test) in enumerate(splits)
    )
    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def report() -> None:
        if progress is None:
            return
        with lock:
            folds = f"fold {len(results)}/{len(splits)}"
            if folder is None:
                progress(
                    len(results) / len(splits),
                    folds,
                    done=len(results),
                    total=len(splits),
                    unit="fold",
                )
                return
            done = len(results) * expected // len(splits)
            done = max(done, min(ticks.total(folder), expected))
            progress(done / expected, folds, done=done, total=expected, unit="epoch")

    stop = threading.Event()
    watcher = None
    if folder is not None:

        def watch() -> None:
            while not stop.wait(2.0):
                try:
                    report()
                except Exception:  # cancelled, or the status could not be written
                    return

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    # the cores of this run (dev log R8): -1 is the budget, more is capped at it
    runner = resources.parallel(resources.n_jobs(settings.n_jobs), return_as="generator_unordered")
    try:
        for result in runner(tasks):
            results.append(result)
            report()
            if cancel is not None and cancel.is_set():
                break
    finally:
        stop.set()
        if watcher is not None:
            watcher.join()
        ticks.use(None)
    return sorted(results, key=lambda r: r["fold"])


def mean_over_repeats(result: CVResult, key: str) -> tuple[np.ndarray, np.ndarray]:
    """(mean of ``fold[key]`` per row over the folds that tested it, NaN where none did;
    number of tests per row). ``fold[key]`` has one value or one row of values per test
    row."""
    n = len(result.row_ids)
    columns = np.shape(result.folds[0][key])[1:] if result.folds else ()
    total, count = np.zeros((n, *columns)), np.zeros(n)
    for fold in result.folds:
        total[fold["test_idx"]] += fold[key]
        count[fold["test_idx"]] += 1
    tests = count.reshape((n,) + (1,) * len(columns))
    return total / np.where(tests > 0, tests, np.nan), count


def oof_scores(result: CVResult) -> pd.DataFrame:
    """Out-of-fold probability per evaluation unit (a row, or the first row of an
    occasion carrying the occasion's mean score), averaged over the outer repeats (each
    value still comes only from models that did not see the row)."""
    prob, count = mean_over_repeats(result, "y_prob")
    return pd.DataFrame(
        {
            "row_id": result.row_ids,
            "group": result.groups,
            "y_true": result.y,
            "oof_prob": prob,
            "n_test": count.astype(int),
        }
    )[count > 0].reset_index(drop=True)  # occasions: the other rows of a unit drop out


def fixed_params(folds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One configuration from the outer folds: median for numbers, mode otherwise."""
    keys = list(dict.fromkeys(k for f in folds for k in f["best_params"]))
    out: dict[str, Any] = {}
    for key in keys:
        values = [f["best_params"].get(key) for f in folds]
        numeric = [v for v in values if isinstance(v, int | float) and not isinstance(v, bool)]
        if len(numeric) == len(values) and all(isinstance(v, int) for v in numeric):
            out[key] = round(float(np.median(numeric)))
        else:
            tokens = pd.Series(["None" if v is None else repr(v) for v in values])
            mode = tokens.mode().iloc[0]
            out[key] = next(v for v, t in zip(values, tokens, strict=True) if t == mode)
    return out
