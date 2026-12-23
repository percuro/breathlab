"""Transforms and classifiers used inside the CV."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression


class LogTransformer(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """``log(x + eps)`` with ``eps`` half the smallest positive *training* value.

    For features far below 1 (TIC fractions) ``log(1 + x)`` would be almost the
    identity; a pseudo-count on the scale of the data is needed.
    Negative values (possible for eNose deviations) are clipped at 0 first, so the
    transform is meant for non-negative intensities only.
    """

    def fit(self, X, y=None):  # type: ignore[no-untyped-def]
        X = np.asarray(X, dtype=float)
        positive = X[X > 0]
        self.eps_ = float(positive.min() / 2) if positive.size else 1.0
        return self

    def transform(self, X):  # type: ignore[no-untyped-def]
        return np.log(np.clip(np.asarray(X, dtype=float), 0, None) + self.eps_)


class NearestShrunkenCentroids(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Nearest shrunken centroids (Tibshirani et al. 2002, PNAS 99:6567, Eqs. 1-8, with
    the m_k of Tibshirani et al. 2003).

    ``threshold_quantile``: the soft threshold Δ as a quantile of the |d_ik| of the
    training data (0 = no shrinkage). ``priors``: "sample" (n_k / n) or "equal".
    """

    def __init__(self, threshold_quantile: float = 0.0, priors: str = "sample") -> None:
        self.threshold_quantile = threshold_quantile
        self.priors = priors

    def fit(self, X: Any, y: Any) -> NearestShrunkenCentroids:
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.classes_ = np.unique(y)
        n, K = len(y), len(self.classes_)
        overall = X.mean(axis=0)
        means = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        counts = np.array([(y == c).sum() for c in self.classes_], dtype=float)
        within = sum(((X[y == c] - means[k]) ** 2).sum(axis=0) for k, c in enumerate(self.classes_))
        s = np.sqrt(within / max(n - K, 1))  # Eq. 2
        s0 = float(np.median(s))
        if s0 <= 0:  # most features constant within classes: guard the division
            s0 = float(s[s > 0].min()) if (s > 0).any() else 1.0
        # NEW: minus, not the plus printed in 2002: the standard error of (class mean -
        # overall mean) is s sqrt(1/n_k - 1/n) (Tibshirani et al. 2003, Stat Sci 18:104,
        # and the authors' R package pamr). With plus, classes of unequal size are shrunk
        # by different amounts.
        m = np.sqrt(np.maximum(1 / counts - 1 / n, 0.0))
        scale = s + s0
        width = m[:, None] * scale  # 0 for a class that holds every row
        d = np.divide(means - overall, width, out=np.zeros_like(means), where=width > 0)  # Eq. 1
        delta = (
            float(np.quantile(np.abs(d), self.threshold_quantile))
            if self.threshold_quantile > 0
            else 0.0
        )
        d_shrunk = np.sign(d) * np.maximum(np.abs(d) - delta, 0.0)  # Eq. 5
        self.centroids_ = overall + m[:, None] * scale * d_shrunk  # Eq. 4
        self.scale_ = scale
        self.threshold_ = delta
        self.active_ = np.any(d_shrunk != 0, axis=0)
        priors = counts / n if self.priors == "sample" else np.full(K, 1 / K)
        self.log_priors_ = np.log(priors)
        return self

    def _scores(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        dist = (((X[:, None, :] - self.centroids_[None, :, :]) / self.scale_) ** 2).sum(axis=2)
        return dist - 2 * self.log_priors_  # Eq. 6

    def predict_proba(self, X: Any) -> np.ndarray:
        logits = -0.5 * self._scores(X)  # Eq. 8
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        return prob / prob.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmin(self._scores(X), axis=1)]  # Eq. 7


class SigmoidCalibrated(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A fitted two-class model whose probabilities pass through a logistic map
    a + b * logit(p), fitted on held-out (inner out-of-fold) probabilities - Platt-type
    sigmoid scaling (Niculescu-Mizil & Caruana 2005). dev log M17 part C."""

    def __init__(self, estimator: Any = None) -> None:
        self.estimator = estimator

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def fit_map(self, held_out: np.ndarray, y: np.ndarray) -> SigmoidCalibrated:
        from sklearn.linear_model import LogisticRegression

        fit = LogisticRegression(C=np.inf).fit(self._logit(held_out)[:, None], y)
        self.intercept_, self.slope_ = float(fit.intercept_[0]), float(fit.coef_[0, 0])
        self.classes_ = self.estimator.classes_
        return self

    def map(self, prob: np.ndarray) -> np.ndarray:
        return expit(self.intercept_ + self.slope_ * self._logit(prob))

    def predict_proba(self, X: Any) -> np.ndarray:
        p = self.map(self.estimator.predict_proba(X)[:, 1])
        return np.column_stack([1 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


class PLSRegressor(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """PLS regression with a one-dimensional prediction (scikit-learn's PLSRegression
    returns a column for a single target in some versions)."""

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, X: Any, y: Any) -> PLSRegressor:
        n_components = min(self.n_components, np.asarray(X).shape[1], len(y) - 1)
        self.model_ = PLSRegression(n_components=max(n_components, 1)).fit(X, y)
        self.coef_ = np.ravel(self.model_.coef_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.ravel(self.model_.predict(X))


class SmallClassFolds:
    """Stratified folds for the sigmoid calibration of ``model.svm`` (dev log M23 A,
    no. 55): ``max_splits`` folds, fewer when the smallest class of the rows it splits
    has fewer members (at least 2). ``SVC(probability=True)``, which this replaces, also
    calibrated small training parts. No ``n_splits`` attribute on purpose: the number
    depends on the rows. Not shuffled, so the folds are fixed by the row order."""

    def __init__(self, max_splits: int = 5) -> None:
        self.max_splits = max_splits

    def _folds(self, y: Any) -> Any:
        from sklearn.model_selection import StratifiedKFold

        smallest = int(np.unique(np.asarray(y), return_counts=True)[1].min())
        if smallest < 2:
            raise ValueError("the sigmoid calibration needs two rows of every class")
        return StratifiedKFold(min(self.max_splits, smallest))

    def split(self, X: Any, y: Any = None, groups: Any = None) -> Any:
        return self._folds(y).split(X, y)

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        if y is None:
            return self.max_splits
        return int(self._folds(y).get_n_splits())
