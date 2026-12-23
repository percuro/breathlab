"""Label-free dataset-level transforms: prevalence filter, total and PQN normalisation.

Each exists as a plain function (global step: fitted on all samples, no labels) and
as a scikit-learn transformer for use *inside* the CV (fitted on the training folds
only), which avoids even label-free information flow from test samples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def prevalence(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Fraction of rows with a positive value, per feature."""
    values = np.asarray(X, dtype=float)
    return (np.nan_to_num(values) > 0).mean(axis=0)


def prevalence_keep(X: pd.DataFrame | np.ndarray, min_frac: float) -> np.ndarray:
    return prevalence(X) >= min_frac


def total_normalise(X: pd.DataFrame) -> pd.DataFrame:
    """Each row divided by its sum (compositional / closure); all-zero rows stay 0."""
    totals = X.sum(axis=1)
    return X.div(totals.where(totals != 0), axis=0).fillna(0.0)


def pqn_reference(X: np.ndarray, integral_first: bool = True) -> np.ndarray:
    values = _integral(X) if integral_first else X
    return np.median(values, axis=0)


def _integral(X: np.ndarray) -> np.ndarray:
    totals = X.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(totals > 0, X / totals, 0.0)
    return out


def pqn_apply(
    X: np.ndarray, reference: np.ndarray, integral_first: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Divide every row by the median quotient row / reference.

    Quotients are taken only where sample and reference are positive. Dieterle et
    al. use all variables; in sparse breath spectra zeros would dominate the median
    (NEW: adaptation for sparse data). Rows without any usable quotient keep factor 1.
    """
    values = _integral(X) if integral_first else X.astype(float)
    factors = np.ones(values.shape[0])
    usable = reference > 0
    for i, row in enumerate(values):
        mask = usable & (row > 0)
        if mask.any():
            factors[i] = float(np.median(row[mask] / reference[mask]))
    return values / factors[:, None], factors


def pqn(
    X: pd.DataFrame, integral_first: bool = True, reference: pd.Series | None = None
) -> tuple[pd.DataFrame, np.ndarray, pd.Series]:
    """PQN of all rows -> (normalised rows, dilution factors, reference per feature).
    ``reference`` given (a frozen model): it is applied, not estimated; features it does
    not know get no quotient."""
    values = X.to_numpy(dtype=float)
    if reference is None:
        ref = pqn_reference(values, integral_first)
    else:
        ref = reference.reindex(X.columns).fillna(0.0).to_numpy(dtype=float)
    out, factors = pqn_apply(values, ref, integral_first)
    frame = pd.DataFrame(out, index=X.index, columns=X.columns)
    return frame, factors, pd.Series(ref, index=X.columns)


class PrevalenceFilter(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Keep features positive in at least ``min_frac`` of the *training* rows."""

    def __init__(self, min_frac: float = 0.3):
        self.min_frac = min_frac

    def fit(self, X, y=None):  # type: ignore[no-untyped-def]
        self.keep_ = prevalence_keep(X, self.min_frac)
        if not self.keep_.any():
            raise ValueError("prevalence filter removed every feature in a training fold")
        return self

    def transform(self, X):  # type: ignore[no-untyped-def]
        return np.asarray(X, dtype=float)[:, self.keep_]

    def get_support(self) -> np.ndarray:
        return self.keep_


class PQNTransformer(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """PQN with the reference spectrum estimated on the training rows only."""

    def __init__(self, integral_first: bool = True):
        self.integral_first = integral_first

    def fit(self, X, y=None):  # type: ignore[no-untyped-def]
        self.reference_ = pqn_reference(np.asarray(X, dtype=float), self.integral_first)
        return self

    def transform(self, X):  # type: ignore[no-untyped-def]
        out, _ = pqn_apply(np.asarray(X, dtype=float), self.reference_, self.integral_first)
        return out
