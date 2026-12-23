"""Confounder and drift checks beside the model (DESIGN §5.4): technical descriptors,
drift of the model score over time, PCA and outlier flags.

The descriptors come from the feature matrix, so they exist for every modality.
Observations are persons wherever a test assumes independence (rows of one person are
averaged first). Everything here is descriptive: it may look at the labels, and its
results never feed a model.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from breathlab.ml.models import LogTransformer
from breathlab.qc.health import EPOCH, measurement_day, most_frequent, separation

# Technical descriptors per measurement: quantities
# a classifier could use without any molecule being involved. The MS-only ones (scan
# count, TIC of background and window) need the raw runs and are not computed here.
DESCRIPTORS = {
    "total_signal": "total signal (sum of all features)",
    "n_detected": "detected features (value > 0)",
}
# Score drift per class needs this many persons; a heuristic, no
# external source.
MIN_DRIFT_N = 8
# Robust distance cut-off: the 0.975 quantile of chi-squared with k degrees of freedom
# (Rousseeuw & Van Zomeren 1990)
OUTLIER_QUANTILE = 0.975
# NEW: the MCD estimate is reliable with more than 5 observations per dimension
# (Rousseeuw & Van Driessen 1999 [unverified]); fewer -> no outlier flags
MCD_MIN_PER_DIMENSION = 5


def row_context(rows: pd.DataFrame, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Measurement day and device of every feature row.

    From the measurement table through the row's ``measurement_ids`` when given (an
    aggregated row: mean day and most frequent device of its measurements; aggregation
    drops ``acquired_at`` from the row metadata when replicates differ in time), else
    from the row metadata itself."""
    if table is not None and "measurement_ids" in rows:
        ids = rows["measurement_ids"].explode()
        meta = table.set_index("measurement_id").reindex(ids.to_numpy())
        meta.index = ids.index
    else:
        meta = rows
    out = pd.DataFrame(index=rows.index)
    if "acquired_at" in meta and meta["acquired_at"].notna().any():
        out["day"] = measurement_day(meta["acquired_at"]).groupby(level=0).mean()
    if "device_id" in meta and meta["device_id"].notna().any():
        out["device"] = meta["device_id"].groupby(level=0).agg(most_frequent)
    return out


def month_of(day: pd.Series) -> pd.Series:
    """'YYYY-MM' of a measurement day (see ``measurement_day``)."""
    return (EPOCH + pd.to_timedelta(day.round(), unit="D")).dt.strftime("%Y-%m")


def technical_descriptors(X: pd.DataFrame) -> pd.DataFrame:
    """Per row: total signal (row sum) and number of detected features (value > 0)."""
    return pd.DataFrame(
        {"total_signal": X.sum(axis=1), "n_detected": (X > 0).sum(axis=1)}, index=X.index
    )


def spearman(x: pd.Series, y: pd.Series, min_n: int = 3) -> tuple[float, float]:
    """Spearman rho and p over complete pairs; NaN with fewer than ``min_n`` pairs or a
    constant variable (rho undefined)."""
    pairs = pd.concat([x, y], axis=1).dropna()
    if len(pairs) < min_n or (pairs.nunique() < 2).any():
        return np.nan, np.nan
    result = stats.spearmanr(pairs.iloc[:, 0], pairs.iloc[:, 1])
    return float(result.statistic), float(result.pvalue)


def descriptor_report(persons: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Each descriptor against the groups and against time / device, one value per person.

    ``persons``: one row per person with ``y`` (1 = case), the descriptor columns and
    optionally ``day`` and ``device``. Per descriptor: the univariate AUC (normalised
    Mann-Whitney U, cases first) with its two-sided p, the separation max(AUC, 1 - AUC),
    Spearman rho / p against the measurement day (instrument drift) and a Kruskal-Wallis
    p across devices."""
    y = persons["y"].to_numpy()
    rows = []
    for name in names:
        values = persons[name].astype(float)
        a, b = values[y == 1].dropna(), values[y == 0].dropna()
        row: dict[str, Any] = {
            "descriptor": name,
            "median_case": a.median(),
            "median_control": b.median(),
            "auc": np.nan,
            "separation": separation(y, values.to_numpy()),
            "p": np.nan,
        }
        if len(a) and len(b) and values.nunique() > 1:
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
            row["auc"], row["p"] = float(u / (len(a) * len(b))), float(p)
        if "day" in persons:
            row["rho_day"], row["p_day"] = spearman(persons["day"], values)
        if "device" in persons:
            samples = [g.dropna() for _, g in values.groupby(persons["device"])]
            samples = [s for s in samples if len(s)]
            tested = len(samples) > 1 and pd.concat(samples).nunique() > 1
            row["p_device"] = float(stats.kruskal(*samples).pvalue) if tested else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def score_drift(frame: pd.DataFrame, min_n: int = MIN_DRIFT_N) -> list[dict[str, Any]]:
    """Spearman correlation of the out-of-fold score with the measurement day within each
    class: within one class every person carries the
    same label, so a correlation there cannot come from the labels - the score carries
    time. ``frame``: per CV row ``y``, ``group`` (person), ``score`` and ``day``; rows of a
    person are averaged per class. A class with fewer than ``min_n`` persons is not tested."""
    out = []
    for value, name in ((1, "case"), (0, "control")):
        sub = frame[frame["y"] == value].dropna(subset=["score", "day"])
        persons = sub.groupby("group")[["score", "day"]].mean()
        rho, p = spearman(persons["score"], persons["day"], min_n)
        out.append({"class": name, "n": len(persons), "rho": rho, "p": p})
    return out


def pca_scores(
    X: np.ndarray, n_components: int, seed: int, log: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised PCA as quality control:
    ``log(x + eps)`` (eps = half the smallest positive value) when ``log``, standardise,
    PCA. Returns the scores and the explained variance ratio of each component."""
    if log:
        X = LogTransformer().fit(X).transform(X)
    X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=n_components, random_state=seed)
    return pca.fit_transform(X), pca.explained_variance_ratio_


def robust_outliers(
    scores: np.ndarray, seed: int, quantile: float = OUTLIER_QUANTILE
) -> tuple[np.ndarray, float | None]:
    """Flags from the robust (minimum covariance determinant) Mahalanobis distance of the
    PC scores: squared distance above the chi-squared ``quantile`` with k = number of
    columns degrees of freedom (Rousseeuw & Van Zomeren 1990). Returns the flags and the
    cut-off (None without enough rows, see ``MCD_MIN_PER_DIMENSION``); nothing is removed."""
    if len(scores) <= MCD_MIN_PER_DIMENSION * scores.shape[1]:
        return np.zeros(len(scores), dtype=bool), None
    mcd = MinCovDet(random_state=seed).fit(scores)
    cutoff = float(stats.chi2.ppf(quantile, scores.shape[1]))
    return mcd.mahalanobis(scores) > cutoff, cutoff
