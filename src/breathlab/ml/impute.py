"""Imputation of missing feature values inside the CV (dev log M19 part C).

KNN on observations with variable pre-selection ("KNN-obs-sel"), the method recommended
by Do et al. 2018 (Metabolomics 14:128), following their code (krumsieklab/
MissingValues, ``do.imp.met.r``, branch ``knn.sample.euc.sel``). One change: everything
the method estimates (correlations, means and SDs for the z-scores, donor rows) comes
from the training rows, so a test row is imputed from training rows only.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# NEW: values of Do et al. 2018 - "we recommend KNN-based imputation on observations with
# K = 10"; pre-selection |r| > 0.2, j plus 5 to 10 variables (their code)
K = 10
COR_CUTOFF = 0.2
MIN_OTHERS = 5
MAX_OTHERS = 10


def pairwise_correlation(X: np.ndarray, j: int) -> np.ndarray:
    """Pearson r of column ``j`` with every column over the rows where both are
    observed (R ``cor(use = "pairwise.complete.obs")``); NaN with fewer than 2 pairs or
    no variance."""
    observed = ~np.isnan(X)
    both = observed & observed[:, [j]]
    n = both.sum(axis=0).astype(float)
    x = np.where(both, X[:, [j]], 0.0)
    y = np.where(both, X, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = x.sum(axis=0) / n
        my = y.sum(axis=0) / n
        dx = np.where(both, x - mx, 0.0)
        dy = np.where(both, y - my, 0.0)
        r = (dx * dy).sum(axis=0) / np.sqrt((dx**2).sum(axis=0) * (dy**2).sum(axis=0))
    r[n < 2] = np.nan
    return r


def select_variables(r: np.ndarray, j: int, cutoff: float, low: int, high: int) -> np.ndarray:
    """The pre-selected variables of ``j`` (``j`` included, as in the reference code):
    |r| > cutoff; more than j + ``high`` -> the j + ``high`` strongest; fewer than
    j + ``low`` -> the j + ``low`` strongest. Missing correlations rank last."""
    strength = np.abs(r)
    strength[j] = np.inf  # j first, whatever its own correlation (constant columns)
    order = np.argsort(-np.nan_to_num(strength, nan=-1.0), kind="stable")
    chosen = np.flatnonzero(np.nan_to_num(strength, nan=-1.0) > cutoff)
    if len(chosen) > high:  # reference: length(varsel) > 10 -> the 11 strongest
        return order[: high + 1]
    if len(chosen) < low:  # the reference counts j: fewer than 5 including j
        return order[: low + 1]
    return order[np.isin(order, chosen)]


def scaled_distances(row: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Euclidean distance of ``row`` to every row of ``rows`` over the coordinates both
    have, the sum scaled up to all coordinates (R ``dist``); NaN with none shared."""
    diff = rows - row
    used = ~np.isnan(diff)
    q_used = used.sum(axis=1)
    total = np.where(used, diff**2, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sqrt(total * row.size / q_used)
    out[q_used == 0] = np.nan
    return out


class KnnObsSelImputer(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """KNN-obs-sel imputation fitted on the training rows (see module docstring)."""

    def __init__(
        self,
        k: int = K,
        cor_cutoff: float = COR_CUTOFF,
        min_others: int = MIN_OTHERS,
        max_others: int = MAX_OTHERS,
    ):
        self.k = k
        self.cor_cutoff = cor_cutoff
        self.min_others = min_others
        self.max_others = max_others

    def fit(self, X, y=None):  # type: ignore[no-untyped-def]
        X = np.asarray(X, dtype=float)
        self.train_ = X
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-missing columns
            self.mean_ = np.nanmean(X, axis=0)
            sd = np.nanstd(X, axis=0, ddof=1)
        self.sd_ = np.where(sd > 0, sd, np.nan)  # constant -> NaN coordinates, as R scale
        self.z_ = (X - self.mean_) / self.sd_
        self.selected_: dict[int, np.ndarray] = {}
        return self

    def fit_transform(self, X, y=None, **_fit_params):  # type: ignore[no-untyped-def]
        self.fit(X)
        return self._impute(np.asarray(X, dtype=float), training=True)

    def transform(self, X):  # type: ignore[no-untyped-def]
        return self._impute(np.asarray(X, dtype=float), training=False)

    def _variables(self, j: int) -> np.ndarray:
        if j not in self.selected_:
            r = pairwise_correlation(self.train_, j)
            self.selected_[j] = select_variables(
                r, j, self.cor_cutoff, self.min_others, self.max_others
            )
        return self.selected_[j]

    def _impute(self, X: np.ndarray, training: bool) -> np.ndarray:
        out = X.copy()
        missing = np.isnan(X)
        if not missing.any():
            return out
        Z = (X - self.mean_) / self.sd_
        p = X.shape[1]
        n_train = self.train_.shape[0]
        half = self.k // 2
        for i in np.flatnonzero(missing.any(axis=1)):
            fallback: np.ndarray | None = None
            for j in np.flatnonzero(missing[i]):
                cols = self._variables(int(j))
                d = scaled_distances(Z[i, cols], self.z_[:, cols])
                if np.isnan(d).any():
                    if fallback is None:
                        fallback = scaled_distances(Z[i], self.z_) * np.sqrt(len(cols) / p)
                    d = np.where(np.isnan(d), fallback, d)
                if training:
                    d = d.copy()
                    d[i] = np.nan  # a row is not its own neighbour (diag NA in the code)
                order = np.argsort(np.nan_to_num(d, nan=np.inf), kind="stable")
                if training:
                    order = order[order != i]
                observed = ~np.isnan(self.train_[:, j])
                eligible = order[observed[order]]
                donors = order[: min(self.k, n_train)]
                donors = donors[observed[donors]]
                if len(donors) == 0 or len(donors) < half:
                    donors = eligible[: min(half, len(eligible))]
                value = np.nan
                if len(donors):
                    weights = np.exp(-d[donors])
                    usable = ~np.isnan(weights)
                    denominator = weights[usable].sum()
                    if denominator > 0:
                        value = float((self.train_[donors, j][usable] * weights[usable]).sum())
                        value /= denominator
                out[i, j] = value if np.isfinite(value) else self.mean_[j]
        return out
