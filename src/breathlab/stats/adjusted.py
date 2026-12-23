"""Covariate-adjusted linear model per feature with moderated t-statistics
(dev log M16 part C).

value ~ group + covariates by least squares for every feature at once (one design
matrix); the residual variances are shrunk towards a prior estimated from all features
(empirical Bayes, Smyth 2004) - the method behind limma.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import special, stats
from statsmodels.stats.multitest import multipletests

from breathlab.stats.tests import CORRECTIONS


def trigamma_inverse(x: float) -> float:
    """y with trigamma(y) = x (Newton iteration as in Smyth 2004 / limma)."""
    if x > 1e7:
        return 1 / np.sqrt(x)
    if x < 1e-6:
        return 1 / x
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = float(special.polygamma(1, y))
        step = tri * (1 - tri / x) / float(special.polygamma(2, y))
        y += step
        if -step / y < 1e-8:
            break
    return y


def fit_prior(s2: np.ndarray, d: float) -> tuple[float, float]:
    """Prior degrees of freedom d0 and scale s0^2 of the feature variances: moments of
    log s^2 (Smyth 2004, section 6). d0 = inf when the variances vary no more than
    sampling alone explains. Variances of exactly zero stay in, raised to a small
    positive value: left out, a constant feature would change d0 and s0^2, and with them
    the p-value of every other feature."""
    s2 = np.asarray(s2, float)
    s2 = s2[np.isfinite(s2)]
    if len(s2) < 3:
        s2 = s2[s2 > 0]
        return 0.0, float(np.mean(s2)) if len(s2) else np.nan
    # NEW: floor of 1e-5 x median (median 0: 1), as fitFDist of limma 3.62.2 does
    s2 = np.maximum(s2, 1e-5 * (float(np.median(s2)) or 1.0))
    e = np.log(s2) - special.digamma(d / 2) + np.log(d / 2)
    mean = float(e.mean())
    spread = float(np.var(e, ddof=1)) - float(special.polygamma(1, d / 2))
    if spread <= 0:
        return np.inf, float(np.exp(mean))
    d0 = 2 * trigamma_inverse(spread)
    s0 = float(np.exp(mean + special.digamma(d0 / 2) - np.log(d0 / 2)))
    return float(d0), s0


def design_matrix(group: pd.Series, covariates: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Intercept, group, numeric covariates as they are and indicators of all but the
    first level of categorical ones."""
    columns = [np.ones(len(group)), group.to_numpy(dtype=float)]
    names = ["intercept", "group"]
    for name in covariates.columns:
        values = covariates[name]
        if pd.api.types.is_bool_dtype(values):
            columns.append(values.astype(float).to_numpy())
            names.append(name)
        elif pd.api.types.is_numeric_dtype(values):
            columns.append(values.to_numpy(dtype=float))
            names.append(name)
        else:
            levels = sorted(values.astype(str).unique())
            for level in levels[1:]:
                columns.append((values.astype(str) == level).to_numpy(dtype=float))
                names.append(f"{name}={level}")
    return np.column_stack(columns), names


def adjusted_screen(
    X: pd.DataFrame,
    group: pd.Series,
    covariates: pd.DataFrame,
    moderate: bool = True,
    alpha: float = 0.05,
    correction: str = "bh",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Group coefficient (group 1 minus group 0, adjusted) of every feature with its
    standard error, t, df, p and q; ``info`` holds the design and the prior."""
    D, names = design_matrix(group, covariates)
    n, k = D.shape
    if np.linalg.matrix_rank(D) < k:
        raise ValueError(
            "the covariates are collinear with each other or with the group (e.g. a "
            "device that only one group used); leave one out"
        )
    if n - k < 1:
        raise ValueError(f"{n} persons are too few for {k - 1} model terms")
    Y = X.to_numpy(dtype=float)
    coef, _res, _rank, _sv = np.linalg.lstsq(D, Y, rcond=None)
    resid = Y - D @ coef
    d = n - k
    s2 = (resid**2).sum(axis=0) / d
    # a constant feature has no variance and no effect; least squares leaves rounding noise
    flat = np.ptp(Y, axis=0) == 0
    s2[flat], coef[1, flat] = 0.0, 0.0
    unscaled = float(np.linalg.inv(D.T @ D)[1, 1])
    d0, s0 = fit_prior(s2, d) if moderate else (0.0, np.nan)
    if moderate and np.isinf(d0):
        post, df = np.full_like(s2, s0), np.inf
    elif moderate and d0 > 0:
        post, df = (d0 * s0 + d * s2) / (d0 + d), d + d0
    else:
        post, df = s2, float(d)
    se = np.sqrt(post * unscaled)
    effect = coef[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, effect / se, np.nan)
    p = 2 * (stats.norm.sf(np.abs(t)) if np.isinf(df) else stats.t.sf(np.abs(t), df))
    result = pd.DataFrame(
        {"feature": X.columns, "effect": effect, "se": se, "t": t, "df": df, "p": p}
    )
    ok = result["p"].notna()
    result["q"], result["significant"] = np.nan, False
    if ok.any():
        reject, q, _, _ = multipletests(
            result.loc[ok, "p"], alpha=alpha, method=CORRECTIONS[correction]
        )
        result.loc[ok, "q"], result.loc[ok, "significant"] = q, reject
    info = {
        "terms": names[1:],
        "persons": n,
        "residual_df": d,
        "prior_df": d0,
        "prior_var": s0,
        "without_variance": int((s2 == 0).sum()),
    }
    return result.sort_values(["q", "p"]).reset_index(drop=True), info
