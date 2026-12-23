"""Small calculations that statistics, quality control and models share.

Nothing is imported from those packages here, so that all of them can use this module.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

# Multiple-testing corrections (statsmodels names): bh / by control the false discovery
# rate (by: under any dependence between the tests), holm / bonferroni the family-wise
# error rate (holm is uniformly more powerful than bonferroni).
CORRECTIONS = {"bh": "fdr_bh", "by": "fdr_by", "holm": "holm", "bonferroni": "bonferroni"}
# the source of each correction (keys of the reference register)
CORRECTION_SOURCE = {
    "bh": "benjamini1995",
    "by": "benjamini2001",
    "holm": "holm1979",
    "bonferroni": "dunn1961",
}


def adjust_p(
    p: np.ndarray, alpha: float = 0.05, correction: str = "bh"
) -> tuple[np.ndarray, np.ndarray]:
    """(adjusted p-values, significant at ``alpha``) over the tests that have a p-value. A
    missing one stays missing, is not significant and does not count as a test."""
    p = np.asarray(p, dtype=float)
    adjusted, significant = np.full(len(p), np.nan), np.zeros(len(p), dtype=bool)
    ok = np.isfinite(p)
    if not ok.any():
        return adjusted, significant
    if correction == "holm":
        # Holm 1979, step-down; statsmodels gives the same but forces a garbage collection
        # per call (about 100 ms), which adds up with one call per feature
        order = np.argsort(p[ok], kind="stable")
        factor = np.arange(len(order), 0, -1)
        steps = np.minimum(np.maximum.accumulate(p[ok][order] * factor), 1.0)
        values = np.empty(len(order))
        values[order] = steps
        adjusted[ok], significant[ok] = values, values <= alpha
    else:
        reject, values, _, _ = multipletests(p[ok], alpha=alpha, method=CORRECTIONS[correction])
        adjusted[ok], significant[ok] = values, reject
    return adjusted, significant


def at_least_observed(observed: float, permuted: np.ndarray) -> int:
    """Number of permutations whose statistic reaches the observed one. Values that differ
    by rounding only are ties and count."""
    return int(np.sum(np.asarray(permuted) >= observed - 1e-12))


def permutation_p(observed: float, permuted: np.ndarray) -> float:
    """(1 + #{permuted >= observed}) / (1 + n): never 0 (Phipson & Smyth 2010)."""
    if np.isnan(observed):
        return np.nan
    return float((1 + at_least_observed(observed, permuted)) / (1 + len(permuted)))


def person_values(frame: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """One row per person: mean of numeric columns, first value of the others."""
    numeric = frame.select_dtypes(include="number")
    other = frame.drop(columns=numeric.columns)
    parts = [numeric.groupby(groups).mean()]  # by block: fast with thousands of columns
    if not other.empty:
        parts.append(other.groupby(groups).first())
    return pd.concat(parts, axis=1)[list(frame.columns)]


def standardised_difference(difference: float, var_a: float, var_b: float) -> float:
    """The difference over the root of the mean of the two variances; NaN when that is
    not above 0."""
    pooled = np.sqrt((var_a + var_b) / 2)
    return float(difference / pooled) if pooled > 0 else np.nan
