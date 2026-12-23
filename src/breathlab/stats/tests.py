"""Descriptive statistics: group comparisons, effect sizes, univariate screens.

All of these are *descriptive* (DESIGN §5.5): they may look at labels, but their
results never feed a model. Observations are subjects: rows of the same subject
are averaged first (``unit='subject'``), because the tests assume independence.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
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


def per_subject(
    frame: pd.DataFrame, y: pd.Series, groups: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Average numeric columns per subject; non-numeric columns take the first value.

    Only for independent groups: a subject whose rows carry different labels (a paired
    design) raises, instead of silently taking the label of whichever row comes first."""
    if (y.groupby(groups).nunique() > 1).any():
        raise ValueError(
            "rows of one subject carry different labels (paired design); a per-subject "
            "summary would depend on the row order"
        )
    numeric = frame.select_dtypes(include="number")
    other = frame.drop(columns=numeric.columns)
    parts = [numeric.groupby(groups).mean()]
    if not other.empty:
        parts.append(other.groupby(groups).first())
    out = pd.concat(parts, axis=1)[list(frame.columns)]
    labels = y.groupby(groups).first()
    return out, labels.loc[out.index]


def smd_continuous(a: np.ndarray, b: np.ndarray) -> float:
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else np.nan


def smd_binary(p1: float, p0: float) -> float:
    pooled = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    return float((p1 - p0) / pooled) if pooled > 0 else np.nan


def cliffs_delta(u: float, n_a: int, n_b: int) -> float:
    """Cliff's delta P(a > b) - P(a < b) from the Mann-Whitney U of sample ``a``
    (ties count half): 2 * U / (n_a * n_b) - 1, equal to the rank-biserial correlation
    and to 2 * AUC - 1 (Cliff 1993)."""
    return float(2 * u / (n_a * n_b) - 1)


def chi2_valid(table: np.ndarray) -> bool:
    """Cochran's rule for the chi-squared approximation: no expected count below 1 and
    at most 20 % of the cells below 5 (Cochran 1954, Biometrics 10:417-451)."""
    expected = stats.contingency.expected_freq(table)
    return bool(expected.min() >= 1 and (expected < 5).mean() <= 0.2)


def compare_groups(frame: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Case vs control per variable: numeric -> median [IQR], Mann-Whitney U, SMD and
    Cliff's delta (case vs control); categorical -> counts, Fisher exact (2x2) or
    chi-squared, SMD for binary. No normality pre-tests (they would choose the test from
    the data)."""
    rows = []
    case, ctrl = y == 1, y == 0
    for column in frame.columns:
        values = frame[column]
        a, b = values[case].dropna(), values[ctrl].dropna()
        missing = int(values.isna().sum())
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            if len(a) < 2 or len(b) < 2:
                continue
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
            rows.append(
                {
                    "variable": column,
                    "level": "",
                    "case": f"{a.median():.3g} [{a.quantile(0.25):.3g}-{a.quantile(0.75):.3g}]",
                    "control": f"{b.median():.3g} [{b.quantile(0.25):.3g}-{b.quantile(0.75):.3g}]",
                    "test": "Mann-Whitney U",
                    "p": float(p),
                    "smd": smd_continuous(a.to_numpy(float), b.to_numpy(float)),
                    "cliffs_delta": cliffs_delta(u, len(a), len(b)),
                    "delta_ci": "{:.2f} to {:.2f}".format(
                        *cliffs_delta_ci(a.to_numpy(float), b.to_numpy(float))
                    ),
                    "cramers_v": np.nan,
                    "missing": missing,
                }
            )
            continue
        levels = sorted(values.dropna().astype(str).unique())
        if len(levels) < 2:
            continue
        table = pd.crosstab(values.astype(str), y).reindex(
            index=levels, columns=[1, 0], fill_value=0
        )
        if table.shape == (2, 2):
            p = stats.fisher_exact(table.to_numpy()).pvalue
            test = "Fisher exact"
        elif chi2_valid(table.to_numpy()):
            p = stats.chi2_contingency(table.to_numpy())[1]
            test = "chi-squared"
        else:
            p = np.nan
            test = "not tested (too sparse for chi-squared)"
        n1, n0 = table[1].sum(), table[0].sum()
        v = cramers_v(table.to_numpy())
        for level in levels:
            p1, p0 = table.loc[level, 1] / n1, table.loc[level, 0] / n0
            rows.append(
                {
                    "variable": column,
                    "level": level,
                    "case": f"{table.loc[level, 1]} ({p1:.0%})",
                    "control": f"{table.loc[level, 0]} ({p0:.0%})",
                    "test": test,
                    "p": float(p),
                    "smd": smd_binary(p1, p0) if len(levels) == 2 else np.nan,
                    "cliffs_delta": np.nan,
                    "delta_ci": "",
                    "cramers_v": v,
                    "missing": missing,
                }
            )
    return pd.DataFrame(rows)


def _summary(values: pd.Series) -> str:
    return f"{values.median():.3g} [{values.quantile(0.25):.3g}-{values.quantile(0.75):.3g}]"


def _count(k: int, total: int) -> str:
    return f"{k} ({k / total:.0%})" if total else ""


def compare_cohorts(frame: pd.DataFrame, labels: pd.Series, names: list[str]) -> pd.DataFrame:
    """Several groups per variable: numeric -> median [IQR] per group and Kruskal-Wallis;
    categorical -> counts per group and chi-squared where Cochran's rule holds. No
    normality pre-tests, no post-hoc tests (descriptive table of characteristics)."""
    rows = []
    for column in frame.columns:
        values = frame[column]
        missing = int(values.isna().sum())
        parts = {name: values[labels == name].dropna() for name in names}
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            usable = [v for v in parts.values() if len(v)]
            if len(usable) < 2:
                continue
            constant = values.dropna().nunique() < 2
            p = 1.0 if constant else float(stats.kruskal(*usable).pvalue)
            rows.append(
                {
                    "variable": column,
                    "level": "",
                    **{name: _summary(v) if len(v) else "" for name, v in parts.items()},
                    "test": "Kruskal-Wallis",
                    "p": p,
                    "missing": missing,
                }
            )
            continue
        levels = sorted(values.dropna().astype(str).unique())
        if len(levels) < 2:
            continue
        table = pd.crosstab(values.astype(str), labels).reindex(
            index=levels, columns=names, fill_value=0
        )
        if chi2_valid(table.to_numpy()):
            p, test = float(stats.chi2_contingency(table.to_numpy())[1]), "chi-squared"
        else:
            p, test = np.nan, "not tested (too sparse for chi-squared)"
        totals = table.sum()
        for level in levels:
            rows.append(
                {
                    "variable": column,
                    "level": level,
                    **{name: _count(table.loc[level, name], totals[name]) for name in names},
                    "test": test,
                    "p": p,
                    "missing": missing,
                }
            )
    return pd.DataFrame(rows)


def kruskal_screen(
    X: pd.DataFrame, labels: pd.Series, alpha: float = 0.05, correction: str = "bh"
) -> pd.DataFrame:
    """Per feature across several groups: Kruskal-Wallis H (tie-corrected), epsilon^2 =
    H / (N - 1) as effect size (0 to 1; Tomczak & Tomczak 2014), median per group and
    the p-value adjusted over the features (``correction``)."""
    names = sorted(labels.unique())
    masks = {name: (labels == name).to_numpy() for name in names}
    n = len(labels)
    rows = []
    for feature in X.columns:
        v = X[feature].to_numpy(dtype=float)
        if np.all(v == v[0]):
            h, p = 0.0, 1.0
        else:
            h, p = stats.kruskal(*(v[m] for m in masks.values()))
        rows.append(
            {
                "feature": feature,
                "h": float(h),
                "epsilon2": float(h / (n - 1)),
                **{f"median_{name}": float(np.median(v[m])) for name, m in masks.items()},
                "p": float(p),
            }
        )
    result = pd.DataFrame(rows)
    reject, q, _, _ = multipletests(result["p"], alpha=alpha, method=CORRECTIONS[correction])
    result["q"], result["significant"] = q, reject
    return result.sort_values(["q", "p"]).reset_index(drop=True)


def dunn_pairs(values: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Dunn's test (1964) for all pairs of groups on the joint ranks, tie-corrected
    variance N(N+1)/12 - sum(t^3 - t) / (12 (N - 1)); two-sided p and Holm-adjusted p over
    the pairs. For two groups z^2 equals the tie-corrected Kruskal-Wallis H."""
    ranks = stats.rankdata(values)
    n = len(values)
    _, ties = np.unique(values, return_counts=True)
    variance = n * (n + 1) / 12 - (ties**3 - ties).sum() / (12 * (n - 1))
    names = sorted(set(labels))
    mean_rank = {g: ranks[labels == g].mean() for g in names}
    size = {g: int((labels == g).sum()) for g in names}
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            se = np.sqrt(variance * (1 / size[a] + 1 / size[b]))
            z = (mean_rank[a] - mean_rank[b]) / se if se > 0 else 0.0
            rows.append(
                {"group_a": a, "group_b": b, "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}
            )
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["p"], method="holm")[1]
    return out


def compare_paired(frame: pd.DataFrame, y: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Characteristics of a paired comparison (the same persons in both groups).

    Per variable, by how it varies:

    * constant within a person (age, sex): one summary over all persons, no test - the
      groups are the same persons;
    * constant within a person and group but different between the groups (e.g. a value
      recorded at each visit): one value per person and group; numeric -> median [IQR]
      per group and the Wilcoxon signed-rank test of the within-person differences
      (persons with both values); categorical -> counts per group, not tested.

    Numeric values are averaged per person and group; categorical variables that vary
    between rows of the same person and group are measurement-level and are left out by
    the caller. Independent of the row order (each person's value
    is taken per group, never "the first row")."""
    rows = []
    case, control = y == 1, y == 0
    for column in frame.columns:
        values = frame[column]
        numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        per_person = values.groupby(groups).nunique(dropna=True)
        missing = int(values.isna().sum())
        if (per_person <= 1).all():  # a property of the person
            persons = values.groupby(groups).first().dropna()
            if numeric:
                summaries = {"": _summary(persons)}
            else:
                counts = persons.astype(str).value_counts().sort_index()
                summaries = {lvl: _count(int(k), len(persons)) for lvl, k in counts.items()}
            for level, text in summaries.items():
                rows.append(
                    {
                        "variable": column,
                        "level": level,
                        "case": "",
                        "control": "",
                        "all persons": text,
                        "test": "same persons in both groups (not compared)",
                        "p": np.nan,
                        "missing": missing,
                    }
                )
            continue
        how = "mean" if numeric else "first"  # categorical: constant per person and group
        a = values[case].groupby(groups[case]).agg(how)
        b = values[control].groupby(groups[control]).agg(how)
        if numeric:
            both = a.dropna().index.intersection(b.dropna().index)
            diff = (a.loc[both] - b.loc[both]).astype(float)
            p = (
                float(stats.wilcoxon(diff).pvalue)
                if len(both) >= 2 and (diff != 0).any()
                else np.nan
            )
            rows.append(
                {
                    "variable": column,
                    "level": "",
                    "case": _summary(a.dropna()),
                    "control": _summary(b.dropna()),
                    "all persons": "",
                    "test": f"Wilcoxon signed-rank ({len(both)} pairs)",
                    "p": p,
                    "missing": missing,
                }
            )
            continue
        levels = sorted(values.dropna().astype(str).unique())
        for level in levels:
            rows.append(
                {
                    "variable": column,
                    "level": level,
                    "case": _count(int((a.astype(str) == level).sum()), int(a.notna().sum())),
                    "control": _count(int((b.astype(str) == level).sum()), int(b.notna().sum())),
                    "all persons": "",
                    "test": "not tested (categorical, paired)",
                    "p": np.nan,
                    "missing": missing,
                }
            )
    return pd.DataFrame(rows)


def univariate_screen(
    X: pd.DataFrame,
    y: pd.Series,
    alpha: float = 0.05,
    correction: str = "bh",
    detection: bool = True,
    level: float = 0.95,
    equivalence: float | None = None,
) -> pd.DataFrame:
    """Per feature: Mann-Whitney U on values (normalised U = univariate AUC, Cliff's
    delta = 2 * AUC - 1, with its DeLong interval; Hodges-Lehmann shift case minus
    control with its rank interval), with ``equivalence`` (a bound in
    delta units) the TOST decision from the (1 - 2 alpha) interval of delta, and, when
    ``detection``, Fisher exact on "detected" (> 0), each
    adjusted for multiple testing on its own (``correction``, see CORRECTIONS; default
    Benjamini-Hochberg). ``q_*`` = adjusted
    p-values. The two screens are separate test families: their adjustments do not
    control the FDR over the union of both lists. Descriptive only - never for
    preselection."""
    case, ctrl = (y == 1).to_numpy(), (y == 0).to_numpy()
    tests = ("mwu", "fisher") if detection else ("mwu",)
    rows = []
    for feature in X.columns:
        v = X[feature].to_numpy(dtype=float)
        a, b = v[case], v[ctrl]
        if np.all(v == v[0]):
            u, p_mwu = len(a) * len(b) / 2, 1.0
        else:
            u, p_mwu = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
        delta_low, delta_high = cliffs_delta_ci(a, b, level)
        shift, shift_low, shift_high = hodges_lehmann(a, b, level)
        row = {
            "feature": feature,
            "auc_univariate": float(u / (len(a) * len(b))),
            "cliffs_delta": cliffs_delta(u, len(a), len(b)),
            "delta_low": delta_low,
            "delta_high": delta_high,
            "hl_shift": shift,
            "hl_low": shift_low,
            "hl_high": shift_high,
            "median_case": float(np.median(a)),
            "median_control": float(np.median(b)),
            "p_mwu": float(p_mwu),
        }
        if equivalence is not None:
            lo, hi = cliffs_delta_ci(a, b, 1 - 2 * alpha)
            row["equivalent"] = bool(-equivalence < lo and hi < equivalence)
        if detection:
            det_a, det_b = int((a > 0).sum()), int((b > 0).sum())
            _, p_fisher = stats.fisher_exact([[det_a, len(a) - det_a], [det_b, len(b) - det_b]])
            row |= {
                "detection_case": det_a / len(a),
                "detection_control": det_b / len(b),
                "p_fisher": float(p_fisher),
            }
        rows.append(row)
    result = pd.DataFrame(rows)
    for test in tests:
        reject, q, _, _ = multipletests(
            result[f"p_{test}"], alpha=alpha, method=CORRECTIONS[correction]
        )
        result[f"q_{test}"] = q
        result[f"significant_{test}"] = reject
    return result.sort_values("q_mwu").reset_index(drop=True)


def aggregate_importances(
    folds: list[dict], feature_names: list[str], top_k: int = 20
) -> pd.DataFrame:
    """Mean / SD of per-fold model importances and how often a feature is in a fold's
    top k (impurity importances are unstable with correlated features)."""
    usable = [f for f in folds if f.get("importances") is not None]
    if not usable:
        return pd.DataFrame()
    matrix = np.vstack([f["importances"] for f in usable])
    ranks = np.argsort(-matrix, axis=1)[:, :top_k]
    top_counts = np.zeros(matrix.shape[1])
    for row in ranks:
        top_counts[row] += 1
    out = pd.DataFrame(
        {
            "feature": feature_names,
            "mean": matrix.mean(axis=0),
            "sd": matrix.std(axis=0, ddof=1) if len(usable) > 1 else np.nan,
            f"top{top_k}_frac": top_counts / len(usable),
        }
    )
    return out.sort_values("mean", ascending=False).reset_index(drop=True)


def complete_blocks(
    X: pd.DataFrame, label: pd.Series, groups: pd.Series, conditions: list[Any]
) -> tuple[dict[Any, pd.DataFrame], int, int]:
    """Mean per person and condition for the persons with every condition (rows of one
    person and condition are replicates). Returns condition -> persons x features (same
    person order), the persons kept and the persons left out."""
    means = X.groupby([groups.to_numpy(), label.to_numpy()]).mean()
    persons = means.index.get_level_values(0)
    present = pd.Series(means.index.get_level_values(1), index=persons).groupby(level=0).nunique()
    full = sorted(present[present == len(conditions)].index)
    blocks = {c: means.xs(c, level=1).loc[full] for c in conditions}
    return blocks, len(full), int(len(present) - len(full))


def within_screen(
    blocks: dict[Any, pd.DataFrame], alpha: float = 0.05, correction: str = "bh"
) -> pd.DataFrame:
    """Per feature on complete blocks: two conditions -> Wilcoxon signed-rank test of the
    differences (first minus second condition) with the median difference and the
    matched-pairs rank-biserial correlation r = (R+ - R-) / (R+ + R-); three or more ->
    Friedman test with Kendall's W = chi2 / (n (k - 1))."""
    conditions = list(blocks)
    first = blocks[conditions[0]]
    rows = []
    for feature in first.columns:
        values = [blocks[c][feature].to_numpy(dtype=float) for c in conditions]
        row: dict[str, Any] = {"feature": feature}
        if len(conditions) == 2:
            diff = values[0] - values[1]
            nonzero = diff[diff != 0]
            row["median_diff"] = float(np.median(diff))
            row["hl_shift"], row["hl_low"], row["hl_high"] = hodges_lehmann_paired(diff)
            if len(nonzero) == 0:
                row.update({"r_rank_biserial": 0.0, "p": 1.0})
            else:
                ranks = stats.rankdata(np.abs(nonzero))
                plus, minus = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
                row["r_rank_biserial"] = float((plus - minus) / (plus + minus))
                row["p"] = float(stats.wilcoxon(values[0], values[1]).pvalue)
        else:
            n, k = len(values[0]), len(values)
            if np.ptp(np.concatenate(values)) == 0:
                row.update({"chi2": 0.0, "kendall_w": 0.0, "p": 1.0})
            else:
                chi2, p_value = stats.friedmanchisquare(*values)
                row.update(
                    {
                        "chi2": float(chi2),
                        "kendall_w": float(chi2 / (n * (k - 1))),
                        "p": float(p_value),
                    }
                )
            for c, v in zip(conditions, values, strict=True):
                row[f"median:{c}"] = float(np.median(v))
        rows.append(row)
    result = pd.DataFrame(rows)
    ok = result["p"].notna()
    result["q"], result["significant"] = np.nan, False
    if ok.any():
        reject, q, _, _ = multipletests(
            result.loc[ok, "p"], alpha=alpha, method=CORRECTIONS[correction]
        )
        result.loc[ok, "q"], result.loc[ok, "significant"] = q, reject
    return result.sort_values(["q", "p"]).reset_index(drop=True)


# --- effect sizes with intervals (dev log M16 part B) ------------------------------------
def _z(level: float) -> float:
    return float(stats.norm.ppf(0.5 + level / 2))


# NEW: from this size on (both groups / the pairs) the normal approximation gives the rank of
# the interval; below, the exact distribution. The limit is that of wilcox.test in R. With 50
# values and above both ways gave the same order statistic for 95 % (own check, sizes to 80 in
# two groups and to 120 pairs); for 99 % the approximation was 1 to 4 positions wider.
EXACT_BELOW = 50


@lru_cache(maxsize=4096)
def _rank_two(n1: int, n2: int, level: float) -> int:
    """0-based position of the lower bound among the sorted n1 x n2 differences: the largest
    k with P(U <= k) < (1 - level) / 2; -1 when there is none (Bauer 1972)."""
    n1, n2 = max(n1, n2), min(n1, n2)
    if n2 >= EXACT_BELOW:
        return int(np.floor(n1 * n2 / 2 - _z(level) * np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)))
    # number of orders with U = 0, 1, ...: coefficients of the Gaussian binomial
    # prod_i (1 - q^(n1 + i)) / (1 - q^i), i = 1..n2
    counts = np.zeros(n1 * n2 + 1)
    counts[0] = 1.0
    for i in range(1, n2 + 1):
        counts[n1 + i :] -= counts[: -(n1 + i)].copy()
        padded = np.append(counts, np.zeros(-len(counts) % i))
        counts = padded.reshape(-1, i).cumsum(axis=0).ravel()[: len(counts)]
    return int(np.searchsorted(np.cumsum(counts) / counts.sum(), (1 - level) / 2)) - 1


@lru_cache(maxsize=4096)
def _rank_one(n: int, level: float) -> int:
    """As ``_rank_two`` for the n (n + 1) / 2 Walsh averages and the signed-rank statistic."""
    if n >= EXACT_BELOW:
        return int(np.floor(n * (n + 1) / 4 - _z(level) * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    counts = np.zeros(n * (n + 1) // 2 + 1)  # subsets of the ranks 1..n with sum 0, 1, ...
    counts[0] = 1.0
    for i in range(1, n + 1):
        counts[i:] += counts[:-i].copy()
    return int(np.searchsorted(np.cumsum(counts) / counts.sum(), (1 - level) / 2)) - 1


def hodges_lehmann(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Shift a minus b: median of all pairwise differences, with the distribution-free
    interval from their order statistics (Bauer 1972; exact ranks, for large groups the
    normal approximation of U; no tie correction). NaN bounds when the samples are too
    small for the level."""
    diffs = np.sort(np.subtract.outer(np.asarray(a, float), np.asarray(b, float)).ravel())
    m = len(diffs)
    shift = float(np.median(diffs))
    k = _rank_two(len(a), len(b), level)
    if k < 0:
        return shift, np.nan, np.nan
    return shift, float(diffs[k]), float(diffs[m - k - 1])


def hodges_lehmann_paired(d: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Within-person shift: median of the Walsh averages of the differences ``d`` with
    the signed-rank interval (exact ranks, for many pairs the normal approximation)."""
    d = np.asarray(d, float)
    n = len(d)
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2)
    shift = float(np.median(walsh))
    k = _rank_one(n, level)
    if k < 0:
        return shift, np.nan, np.nan
    return shift, float(walsh[k]), float(walsh[len(walsh) - k - 1])


def cliffs_delta_ci(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Interval of Cliff's delta (a vs b) = 2 x the DeLong interval of the AUC - 1."""
    from breathlab.ml.evaluate import delong_ci

    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    score = np.r_[np.asarray(a, float), np.asarray(b, float)]
    if np.ptp(score) == 0:
        return 0.0, 0.0
    _auc, lo, hi = delong_ci(y, score, level)
    return 2 * lo - 1, 2 * hi - 1


def hedges_g(a: np.ndarray, b: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Standardised mean difference a minus b with the small-sample correction (Hedges
    1981) and its approximate interval (Hedges & Olkin 1985)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if pooled == 0:
        return np.nan, np.nan, np.nan
    g = (a.mean() - b.mean()) / pooled * (1 - 3 / (4 * (n1 + n2) - 9))
    se = np.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2)))
    return float(g), float(g - _z(level) * se), float(g + _z(level) * se)


def cramers_v(table: np.ndarray) -> float:
    """Cramér's V = sqrt(chi2 / (n (min(r, c) - 1))), chi2 without continuity correction."""
    table = np.asarray(table, float)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if min(table.shape) < 2:
        return np.nan
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def parametric_screen(
    X: pd.DataFrame, y: pd.Series, alpha: float = 0.05, correction: str = "bh", level: float = 0.95
) -> pd.DataFrame:
    """Per feature: Hedges' g case minus control with its interval and Welch's t-test,
    ``q_welch`` adjusted over the features (its own test family)."""
    case, ctrl = (y == 1).to_numpy(), (y == 0).to_numpy()
    rows = []
    for feature in X.columns:
        v = X[feature].to_numpy(dtype=float)
        g, low, high = hedges_g(v[case], v[ctrl], level)
        p = stats.ttest_ind(v[case], v[ctrl], equal_var=False).pvalue if np.ptp(v) > 0 else 1.0
        rows.append(
            {"feature": feature, "hedges_g": g, "g_low": low, "g_high": high, "p_welch": float(p)}
        )
    result = pd.DataFrame(rows)
    result["q_welch"] = multipletests(
        result["p_welch"], alpha=alpha, method=CORRECTIONS[correction]
    )[1]
    return result


# --- correlation with a continuous outcome (dev log M16 part F) -------------------------
def spearman_ci(rho: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Fisher-z interval of Spearman's rho with Bonett & Wright's variance
    (1 + rho^2 / 2) / (n - 3)."""
    if n <= 3 or not np.isfinite(rho) or abs(rho) >= 1:
        return np.nan, np.nan
    half = _z(level) * np.sqrt((1 + rho**2 / 2) / (n - 3))
    z = np.arctanh(rho)
    return float(np.tanh(z - half)), float(np.tanh(z + half))


def _residual_ranks(values: np.ndarray, design: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(values)
    coef, *_ = np.linalg.lstsq(design, ranks, rcond=None)
    return ranks - design @ coef


def correlation_screen(
    X: pd.DataFrame,
    value: pd.Series,
    covariates: np.ndarray | None = None,
    alpha: float = 0.05,
    correction: str = "bh",
    level: float = 0.95,
) -> pd.DataFrame:
    """Per feature: Spearman's rho with the value, its interval and p; with
    ``covariates`` (a design matrix with an intercept) the partial Spearman correlation
    - the correlation of the ranks after removing the covariates by least squares - and
    its t-test on n - 2 - k df. p and p_partial are adjusted over the features."""
    v = value.to_numpy(dtype=float)
    n = len(v)
    rows = []
    v_rest = _residual_ranks(v, covariates) if covariates is not None else None
    k = covariates.shape[1] - 1 if covariates is not None else 0
    for feature in X.columns:
        x = X[feature].to_numpy(dtype=float)
        row: dict[str, Any] = {"feature": feature}
        if np.ptp(x) == 0:
            row.update({"rho": np.nan, "p": np.nan})
        else:
            rho, p = stats.spearmanr(x, v)
            lo, hi = spearman_ci(float(rho), n, level)
            row.update({"rho": float(rho), "rho_low": lo, "rho_high": hi, "p": float(p)})
            if v_rest is not None:
                x_rest = _residual_ranks(x, covariates)
                denom = np.sqrt((x_rest @ x_rest) * (v_rest @ v_rest))
                partial = float(x_rest @ v_rest / denom) if denom > 0 else np.nan
                df = n - 2 - k
                t = partial * np.sqrt(df / max(1 - partial**2, 1e-300))
                row.update({"partial_rho": partial, "p_partial": float(2 * stats.t.sf(abs(t), df))})
        rows.append(row)
    result = pd.DataFrame(rows)
    for column in [c for c in ("p", "p_partial") if c in result]:
        ok = result[column].notna()
        target = "q" + column[1:]
        result[target] = np.nan
        if ok.any():
            result.loc[ok, target] = multipletests(
                result.loc[ok, column], alpha=alpha, method=CORRECTIONS[correction]
            )[1]
    result["significant"] = result["q"] < alpha
    return result.sort_values(["q", "p"]).reset_index(drop=True)


# --- stability of a feature selection (dev log M17 part B) ---------------------------
def selection_stability(Z: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Nogueira et al. 2018: Definition 4 (estimate), Theorem 7 (variance) and Corollary
    8 (interval) for M selections (rows of the 0/1 matrix ``Z``) over d features."""
    Z = np.asarray(Z, dtype=float)
    M, d = Z.shape
    p_hat = Z.mean(axis=0)
    k_bar = float(Z.sum(axis=1).mean())
    denom = (k_bar / d) * (1 - k_bar / d)
    if M < 2 or denom == 0:
        return {"stability": np.nan, "low": np.nan, "high": np.nan, "selections": M}
    s2 = M / (M - 1) * p_hat * (1 - p_hat)
    phi = float(1 - s2.mean() / denom)
    k_i = Z.sum(axis=1)
    phi_i = (
        (Z @ p_hat) / d
        - k_i * k_bar / d**2
        + phi / 2 * (2 * k_bar * k_i / d**2 - k_i / d - k_bar / d + 1)
    ) / denom
    variance = 4 / M**2 * float(((phi_i - phi_i.mean()) ** 2).sum())
    half = _z(level) * np.sqrt(variance)
    return {"stability": phi, "low": phi - half, "high": phi + half, "selections": M}
