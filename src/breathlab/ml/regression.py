"""Evaluation of a cross-validated model of a continuous outcome (dev log M17 part E):
RMSE, MAE, out-of-sample R², calibration in the large and slope (Archer et al. 2021)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from breathlab.ml.cv import CVResult, regression_scores
from breathlab.ml.evaluate import subject_bootstrap_ci

MEASURES = ("r2", "rmse", "mae", "citl", "slope")


def oof_predictions(result: CVResult) -> pd.DataFrame:
    """Per evaluation unit: row id, person, value and the out-of-fold prediction
    averaged over the outer repeats."""
    n = len(result.row_ids)
    total, count = np.zeros(n), np.zeros(n)
    for fold in result.folds:
        total[fold["test_idx"]] += fold["y_pred"]
        count[fold["test_idx"]] += 1
    used = count > 0
    return pd.DataFrame(
        {
            "row_id": np.asarray(result.row_ids)[used],
            "group": np.asarray(result.groups)[used],
            "y_true": np.asarray(result.y, float)[used],
            "oof_pred": total[used] / count[used],
        }
    )


def regression_table(result: CVResult, n_boot: int, seed: int, level: float) -> pd.DataFrame:
    frame = oof_predictions(result)
    y, pred, groups = (frame[c].to_numpy() for c in ("y_true", "oof_pred", "group"))
    point = regression_scores(y, pred)
    rows = []
    for name in MEASURES:
        lo, hi, n_ok = subject_bootstrap_ci(
            lambda idx, k=name: regression_scores(y[idx], pred[idx])[k],
            None,
            groups,
            n_boot,
            seed,
            level,
        )
        rows.append(
            {
                "measure": name,
                "value": point[name],
                "ci_low": lo,
                "ci_high": hi,
                "resamples": n_ok,
                "ideal": {"r2": "1", "rmse": "0", "mae": "0", "citl": "0", "slope": "1"}[name],
            }
        )
    return pd.DataFrame(rows)


FOLD_METRICS = ("r2", "rmse", "mae")
