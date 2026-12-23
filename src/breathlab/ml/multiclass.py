"""Evaluation of a cross-validated model with several classes (dev log M17 part D).

The multi-class AUC of Hand & Till (2001): the AUC of every pair of classes, averaged
over the pairs. Out-of-fold class probabilities are averaged over the outer repeats; the
out-of-fold class is the one with the highest averaged probability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from breathlab.ml.cv import CVResult
from breathlab.ml.evaluate import (
    NO_OVERLAP,
    no_overlap,
    percentile_interval,
    subject_bootstrap_ci,
    subject_resamples,
    wilson_ci,
)


def hand_till(y: np.ndarray, prob: np.ndarray, n_classes: int) -> float:
    """Hand & Till's AUC; NaN when a class is missing."""
    if len(np.unique(y)) < n_classes:
        return np.nan
    return float(roc_auc_score(y, prob, multi_class="ovo", labels=np.arange(n_classes)))


def oof_probabilities(result: CVResult) -> tuple[pd.DataFrame, np.ndarray]:
    """Per evaluation unit: row id, person, true class; and the class probabilities
    averaged over the outer repeats (units x classes)."""
    n, k = len(result.row_ids), len(result.classes or [])
    total, count = np.zeros((n, k)), np.zeros(n)
    for fold in result.folds:
        total[fold["test_idx"]] += fold["y_prob"]
        count[fold["test_idx"]] += 1
    used = count > 0
    frame = pd.DataFrame({"row_id": result.row_ids, "group": result.groups, "y_true": result.y})[
        used
    ].reset_index(drop=True)
    return frame, total[used] / count[used][:, None]


def auc_table(result: CVResult, n_boot: int, seed: int, level: float) -> pd.DataFrame:
    k = len(result.classes or [])
    folds = np.array([f["auc"] for f in result.folds], dtype=float)
    frame, prob = oof_probabilities(result)
    y, groups = frame["y_true"].to_numpy(), frame["group"].to_numpy()
    pooled = hand_till(y, prob, k)
    method = NO_OVERLAP
    lo = hi = np.nan
    if not no_overlap(pooled):
        lo, hi, n_ok = subject_bootstrap_ci(
            lambda idx: hand_till(y[idx], prob[idx], k), y, groups, n_boot, seed, level
        )
        method = f"person bootstrap, {100 * level:.0f}% CI ({n_ok} resamples)"
    return pd.DataFrame(
        [
            {
                "estimate": "mean fold AUC (Hand & Till)",
                "value": float(np.nanmean(folds)),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "method": f"SD over {int(np.isfinite(folds).sum())} folds "
                f"{np.nanstd(folds, ddof=1):.3f} (not a CI)",
            },
            {
                "estimate": "pooled out-of-fold AUC (Hand & Till)",
                "value": pooled,
                "ci_low": lo,
                "ci_high": hi,
                "method": method,
            },
        ]
    )


def classification_tables(
    result: CVResult, n_boot: int, seed: int, level: float = 0.95
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Confusion matrix of the out-of-fold classes, and per class sensitivity (recall)
    and precision with Wilson (one unit per person) or person-bootstrap intervals, and
    the balanced accuracy."""
    names = list(result.classes or [])
    frame, prob = oof_probabilities(result)
    y = frame["y_true"].to_numpy()
    pred = np.argmax(prob, axis=1)
    groups = frame["group"].to_numpy()
    k = len(names)
    confusion = pd.crosstab(
        pd.Categorical([names[i] for i in y], categories=names),
        pd.Categorical([names[i] for i in pred], categories=names),
        rownames=["true class"],
        colnames=["predicted"],
        dropna=False,
    )
    clustered = len(np.unique(groups)) < len(groups)

    def measures(yy: np.ndarray, pp: np.ndarray) -> dict[str, tuple[int, int]]:
        out = {}
        for c, name in enumerate(names):
            out[f"sensitivity {name}"] = (int(((yy == c) & (pp == c)).sum()), int((yy == c).sum()))
            out[f"precision {name}"] = (int(((yy == c) & (pp == c)).sum()), int((pp == c).sum()))
        return out

    base = measures(y, pred)
    boot: dict[str, list[float]] = {key: [] for key in base}
    balanced_boot: list[float] = []
    if clustered:
        for idx in subject_resamples(groups, n_boot, seed):
            for key, (num, den) in measures(y[idx], pred[idx]).items():
                if den:
                    boot[key].append(num / den)
            recalls = [
                np.mean(pred[idx][y[idx] == c] == c) for c in range(k) if (y[idx] == c).any()
            ]
            balanced_boot.append(float(np.mean(recalls)))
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
    balanced = float(np.mean([np.mean(pred[y == c] == c) for c in range(k) if (y == c).any()]))
    lo, hi = percentile_interval(balanced_boot, level)
    rows.append(
        {
            "measure": "balanced accuracy",
            "estimate": balanced,
            "numerator": np.nan,
            "denominator": np.nan,
            "ci_low": lo,
            "ci_high": hi,
            "ci_method": "subject bootstrap"
            if clustered
            else "not computed (mean of the rows above)",
        }
    )
    return confusion.reset_index(), pd.DataFrame(rows)


FOLD_METRICS = ("auc", "accuracy", "balanced_accuracy")
