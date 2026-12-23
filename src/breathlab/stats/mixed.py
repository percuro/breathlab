"""Linear mixed models per feature for repeated measurements (Laird & Ware 1982).

value ~ fixed effects + (1 | person): a random intercept per person carries the
correlation of the measurements of one person (replicates, time points), so all
measurements are used instead of one average per person, and a paired design (both
groups within a person) is handled by the same model.

Fitted by REML in closed form per person (``V_i = s2 (I + g J)``; the residual variance
is profiled out and the variance ratio ``g`` found by a bounded one-dimensional search).
Fixed effects are tested with t / F tests whose denominator degrees of freedom come from
Satterthwaite's approximation, as lmerTest does (Kuznetsova et al. 2017); the Wald
z-test is too liberal in small samples (Luke 2017). dev log M16 part A.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests

from breathlab.stats.tests import CORRECTIONS

# NEW: numerical settings of the own REML / Satterthwaite code (no literature value;
# chosen so the balanced closed forms are met to 1e-6 in the tests)
_LOG_RATIO = (-10.0, 8.0)  # search range of log10(person variance / residual variance)
_BOUNDARY = 1e-8  # a variance ratio below this is the boundary (person variance 0)
_STEP = 1e-4  # relative step of the central differences


def _level_key(value: str) -> tuple[int, float, str]:
    try:
        return (0, float(value), "")
    except ValueError:
        return (1, 0.0, value)


def level_columns(values: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Levels (numbers by value, the rest as text) and indicator columns of all but the
    first level."""
    levels = sorted({str(v) for v in values}, key=_level_key)
    text = np.array([str(v) for v in values])
    columns = [(text == level).astype(float) for level in levels[1:]]
    return levels, (np.column_stack(columns) if columns else np.empty((len(values), 0)))


def period_columns(period: np.ndarray) -> np.ndarray:
    """Indicator columns of the periods (the first period, in sorted order, is the
    reference), for a crossover: the period is a fixed effect next to the condition."""
    return level_columns(period)[1]


# --- the model ----------------------------------------------------------------------------
class _Blocks:
    """Per-person sums that make V^-1 products cheap: V_i = s2 (I + g J), so
    H_i^-1 = I - g / (1 + n_i g) J."""

    def __init__(self, y: np.ndarray, X: np.ndarray, persons: np.ndarray) -> None:
        _, inverse, counts = np.unique(persons, return_inverse=True, return_counts=True)
        self.n_i = counts.astype(float)
        k = len(counts)
        self.sx = np.zeros((k, X.shape[1]))
        np.add.at(self.sx, inverse, X)
        self.sy = np.bincount(inverse, weights=y, minlength=k)
        self.xx, self.xy, self.yy = X.T @ X, X.T @ y, float(y @ y)
        self.n, self.p = X.shape

    def products(self, ratio: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        """X'H^-1X, X'H^-1y, y'H^-1y and log|H| for V = s2 H, H_i = I + ratio J."""
        c = ratio / (1.0 + self.n_i * ratio)
        xhx = self.xx - (self.sx * c[:, None]).T @ self.sx
        xhy = self.xy - (self.sx * (c * self.sy)[:, None]).sum(axis=0)
        yhy = self.yy - float(np.sum(c * self.sy**2))
        return xhx, xhy, yhy, float(np.sum(np.log1p(self.n_i * ratio)))

    def profiled(self, ratio: float) -> float:
        """Negative REML log-likelihood with the residual variance profiled out."""
        xhx, xhy, yhy, logdet_h = self.products(ratio)
        beta = np.linalg.solve(xhx, xhy)
        rss = max(yhy - float(xhy @ beta), 1e-300)
        _, logdet_x = np.linalg.slogdet(xhx)
        return 0.5 * (logdet_h + logdet_x + (self.n - self.p) * np.log(rss))

    def negll(self, theta: np.ndarray) -> float:
        """Negative REML log-likelihood in theta = (person variance, residual variance)."""
        person, residual = float(theta[0]), float(theta[1])
        if residual <= 0 or person < 0:
            return np.inf
        xhx, xhy, yhy, logdet_h = self.products(person / residual)
        beta = np.linalg.solve(xhx, xhy)
        rss = yhy - float(xhy @ beta)
        _, logdet_x = np.linalg.slogdet(xhx / residual)
        return 0.5 * (logdet_h + self.n * np.log(residual) + logdet_x + rss / residual)

    def phi(self, theta: np.ndarray) -> np.ndarray:
        """Covariance of the fixed effects, (X'V^-1X)^-1."""
        xhx = self.products(float(theta[0]) / float(theta[1]))[0]
        return np.linalg.inv(xhx / float(theta[1]))


@dataclass
class MixedFit:
    beta: np.ndarray
    theta: np.ndarray  # (person variance, residual variance)
    phi: np.ndarray  # covariance of beta
    blocks: _Blocks
    boundary: bool  # person variance estimated at 0: the ordinary linear model
    converged: bool
    _cov_theta: np.ndarray | None = None

    @property
    def person_share(self) -> float:
        total = float(self.theta.sum())
        return float(self.theta[0]) / total if total > 0 else np.nan

    def cov_theta(self) -> np.ndarray:
        """Asymptotic covariance of theta: inverse Hessian of the negative REML
        log-likelihood (central differences)."""
        if self._cov_theta is None:
            self._cov_theta = np.linalg.pinv(_hessian(self.blocks.negll, self.theta))
        return self._cov_theta

    def df(self, c: np.ndarray) -> float:
        """Satterthwaite degrees of freedom of c'beta (n - p at the boundary)."""
        if self.boundary:
            return float(self.blocks.n - self.blocks.p)
        variance = float(c @ self.phi @ c)
        grad = _gradient(lambda t: float(c @ self.blocks.phi(t) @ c), self.theta)
        denominator = float(grad @ self.cov_theta() @ grad)
        return 2 * variance**2 / denominator if denominator > 0 else np.inf


def _steps(theta: np.ndarray) -> np.ndarray:
    return np.maximum(np.abs(theta), 1e-12) * _STEP


def _gradient(fn: Callable[[np.ndarray], float], theta: np.ndarray) -> np.ndarray:
    h = _steps(theta)
    out = np.zeros(len(theta))
    for i in range(len(theta)):
        e = np.zeros(len(theta))
        e[i] = h[i]
        out[i] = (fn(theta + e) - fn(theta - e)) / (2 * h[i])
    return out


def _hessian(fn: Callable[[np.ndarray], float], theta: np.ndarray) -> np.ndarray:
    h = _steps(theta)
    k = len(theta)
    out = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            out[i, j] = (
                fn(theta + ei + ej)
                - fn(theta + ei - ej)
                - fn(theta - ei + ej)
                + fn(theta - ei - ej)
            ) / (4 * h[i] * h[j])
    return out


def fit_mixed(y: np.ndarray, X: np.ndarray, persons: np.ndarray) -> MixedFit:
    """REML fit of y ~ X + (1 | person)."""
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    # NEW: with an intercept (first column) the mean is taken out before the fit and added to
    # the intercept again. The model is the same, but sums of squares of values far from zero
    # would cancel and leave too few digits for the variances.
    mean = float(y.mean()) if np.all(X[:, 0] == 1) else 0.0
    blocks = _Blocks(y - mean, X, persons)
    if np.linalg.matrix_rank(blocks.xx) < blocks.p:
        raise np.linalg.LinAlgError("the fixed effects are not estimable (collinear columns)")
    if blocks.n <= blocks.p:
        raise ValueError("no residual degrees of freedom")
    search = optimize.minimize_scalar(
        lambda t: blocks.profiled(10.0**t),
        bounds=_LOG_RATIO,
        method="bounded",
        options={"xatol": 1e-9},
    )
    ratio = 10.0 ** float(search.x)
    if ratio < _BOUNDARY or blocks.profiled(0.0) <= blocks.profiled(ratio):
        ratio = 0.0
    xhx, xhy, yhy, _ = blocks.products(ratio)
    beta = np.linalg.solve(xhx, xhy)
    residual = (yhy - float(xhy @ beta)) / (blocks.n - blocks.p)
    if residual <= 0:
        raise ValueError("no residual variance")
    beta[0] += mean
    return MixedFit(
        beta=beta,
        theta=np.array([ratio * residual, residual]),
        phi=np.linalg.inv(xhx / residual),
        blocks=blocks,
        boundary=ratio == 0.0,
        converged=bool(search.success),
    )


def t_test(fit: MixedFit, c: np.ndarray) -> dict[str, float]:
    """c'beta with its standard error, Satterthwaite df, t and two-sided p."""
    effect = float(c @ fit.beta)
    se = float(np.sqrt(c @ fit.phi @ c))
    df = fit.df(c)
    t = effect / se if se > 0 else np.nan
    p = float(2 * stats.t.sf(abs(t), df)) if np.isfinite(t) else np.nan
    return {"effect": effect, "se": se, "df": df, "t": t, "p": p}


def f_test(fit: MixedFit, L: np.ndarray) -> dict[str, float]:
    """H0: L beta = 0 (q rows) - F with Satterthwaite denominator df from the
    eigen-decomposition of L Phi L' (Kuznetsova et al. 2017)."""
    L = np.atleast_2d(L)
    q = L.shape[0]
    estimate = L @ fit.beta
    middle = L @ fit.phi @ L.T
    F = float(estimate @ np.linalg.solve(middle, estimate)) / q
    if fit.boundary:
        df2 = float(fit.blocks.n - fit.blocks.p)
    else:
        _values, vectors = np.linalg.eigh(middle)
        nus = np.array([fit.df(vectors[:, m] @ L) for m in range(q)])
        big = nus[nus > 2]
        E = float(np.sum(big / (big - 2)))
        # NEW: when a direction has df <= 2 (E not above q) the smallest direction df is
        # used - lmerTest's rule for this case was not checked
        df2 = 2 * E / (E - q) if len(big) == q and q < E else float(nus.min())
    return {"F": F, "df1": float(q), "df2": df2, "p": float(stats.f.sf(F, q, df2))}


# --- per feature --------------------------------------------------------------------------
def fit_feature(
    values: np.ndarray,
    group: np.ndarray,
    persons: np.ndarray,
    extra: np.ndarray | None = None,
) -> dict[str, float]:
    """Group effect (group 1 minus group 0) adjusted for ``extra`` fixed effects (e.g.
    the period columns of a crossover): estimate, standard error, Satterthwaite df, t,
    p, the share of variance between persons and whether the fit converged."""
    X = np.column_stack([np.ones(len(values)), np.asarray(group, dtype=float)])
    if extra is not None and extra.size:
        X = np.column_stack([X, extra])
    empty = {"effect": np.nan, "se": np.nan, "df": np.nan, "t": np.nan, "p": np.nan}
    try:
        fit = fit_mixed(values, X, persons)
    except (np.linalg.LinAlgError, ValueError):
        return {**empty, "person_share": np.nan, "converged": False}
    c = np.zeros(X.shape[1])
    c[1] = 1.0
    return {**t_test(fit, c), "person_share": fit.person_share, "converged": fit.converged}


def time_course(
    values: np.ndarray, group: np.ndarray, time: np.ndarray, persons: np.ndarray
) -> dict[str, float]:
    """value ~ group x time + (1 | person), time as a factor: the group x time F test
    (``F``, ``df1``, ``df2``, ``p``) and the group difference (1 minus 0) at every time
    point (``diff:<level>``, ``p:<level>``)."""
    levels, T = level_columns(time)
    g = np.asarray(group, dtype=float)
    k = T.shape[1]
    X = np.column_stack([np.ones(len(values)), g, T, T * g[:, None]])
    try:
        fit = fit_mixed(values, X, persons)
    except (np.linalg.LinAlgError, ValueError):
        return {"F": np.nan, "df1": float(k), "df2": np.nan, "p": np.nan, "converged": False}
    out: dict[str, float] = {}
    if k:
        L = np.zeros((k, X.shape[1]))
        for j in range(k):
            L[j, 2 + k + j] = 1.0
        out.update(f_test(fit, L))
    for j, level in enumerate(levels):
        c = np.zeros(X.shape[1])
        c[1] = 1.0
        if j:
            c[2 + k + j - 1] = 1.0
        test = t_test(fit, c)
        out[f"diff:{level}"], out[f"p:{level}"] = test["effect"], test["p"]
    out["converged"] = fit.converged
    return out


def _adjust(result: pd.DataFrame, column: str, alpha: float, correction: str) -> pd.Series:
    q = pd.Series(np.nan, index=result.index)
    ok = result[column].notna()
    if ok.any():
        q[ok] = multipletests(result.loc[ok, column], alpha=alpha, method=CORRECTIONS[correction])[
            1
        ]
    return q


def mixed_screen(
    X: pd.DataFrame,
    group: np.ndarray,
    persons: np.ndarray,
    alpha: float = 0.05,
    correction: str = "bh",
    progress: Callable[[float], None] | None = None,
    extra: np.ndarray | None = None,
) -> pd.DataFrame:
    """One mixed model per feature; ``q`` = p adjusted over the features (features whose
    fit failed keep p = NaN and are left out of the adjustment). ``extra``: further fixed
    effects of every row (see ``fit_feature``)."""
    rows = []
    for i, feature in enumerate(X.columns):
        if progress is not None and i % 20 == 0:
            progress(i / max(X.shape[1], 1))
        values = X[feature].to_numpy(dtype=float)
        fit = (
            fit_feature(values, group, persons, extra)
            if np.ptp(values) > 0
            else {
                "effect": 0.0,
                "se": np.nan,
                "df": np.nan,
                "t": np.nan,
                "p": 1.0,
                "person_share": np.nan,
                "converged": True,
            }
        )
        rows.append({"feature": feature, **fit})
    result = pd.DataFrame(rows)
    result["q"] = _adjust(result, "p", alpha, correction)
    result["significant"] = result["q"] < alpha
    return result.sort_values(["q", "p"]).reset_index(drop=True)


def time_screen(
    X: pd.DataFrame,
    group: np.ndarray,
    time: np.ndarray,
    persons: np.ndarray,
    alpha: float = 0.05,
    correction: str = "bh",
    progress: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    """``time_course`` per feature; the interaction p and every time point's p are
    adjusted over the features separately (one test family each)."""
    rows = []
    for i, feature in enumerate(X.columns):
        if progress is not None and i % 20 == 0:
            progress(i / max(X.shape[1], 1))
        values = X[feature].to_numpy(dtype=float)
        if np.ptp(values) == 0:
            rows.append({"feature": feature, "p": 1.0, "converged": True})
            continue
        rows.append({"feature": feature, **time_course(values, group, time, persons)})
    result = pd.DataFrame(rows)
    for column in [c for c in result.columns if c == "p" or c.startswith("p:")]:
        result["q" + column[1:]] = _adjust(result, column, alpha, correction)
    result["significant"] = result["q"] < alpha
    return result.sort_values(["q", "p"]).reset_index(drop=True)
