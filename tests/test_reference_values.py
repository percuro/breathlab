"""Reference values (dev log M24 part A, second half): breathlab's own implementations
against published worked examples and against independent implementations (scipy,
statsmodels). Published data are copied from the cited source; nothing is study data."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from scipy.stats.contingency import association
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

from breathlab.ml import evaluate as ev
from breathlab.qc.replicates import LOA_Z, bland_altman
from breathlab.stats import tests as st

# Bland JM, Altman DG. Lancet 1986;1(8476):307-10, PEFR data (l/min), first reading of the
# Wright and of the mini Wright meter, 17 subjects; text at
# https://www-users.york.ac.uk/~mb55/meas/ba.htm (seen 2026-11-26)
WRIGHT = [494, 395, 516, 434, 476, 557, 413, 442, 650, 433, 417, 656, 267, 478, 178, 423, 427]
MINI = [512, 430, 520, 428, 500, 600, 364, 380, 658, 445, 432, 626, 260, 477, 259, 350, 451]


def test_bland_altman_1986_pefr_example() -> None:
    """Published: mean difference -2.1, s 38.8, 95 % CI of the bias -22.0 to 17.8; the
    standard error of a limit 'about root(3 s^2 / n)' = 16.3 (the paper's approximation
    for limits at d +- 2 s; breathlab uses s sqrt(1/n + z^2 / (2 (n - 1))), Bland &
    Altman 1999, with z = 1.96)."""
    out = bland_altman(np.array(WRIGHT, float), np.array(MINI, float))
    assert out["bias"] == pytest.approx(-2.1, abs=0.05)
    assert out["sd"] == pytest.approx(38.8, abs=0.05)
    assert out["bias_ci_low"] == pytest.approx(-22.0, abs=0.1)
    assert out["bias_ci_high"] == pytest.approx(17.8, abs=0.1)
    assert out["loa_low"] == pytest.approx(out["bias"] - LOA_Z * out["sd"])
    t = stats.t.ppf(0.975, 16)
    se_limit = (out["loa_low_ci_high"] - out["loa_low_ci_low"]) / (2 * t)
    assert se_limit == pytest.approx(16.3, abs=0.3)  # 16.4 here, 16.3 approximated


@pytest.mark.parametrize("total", [1, 5, 20, 263])
def test_wilson_interval_equals_statsmodels(total: int) -> None:
    for successes in range(total + 1):
        expected = proportion_confint(successes, total, alpha=0.05, method="wilson")
        assert ev.wilson_ci(successes, total) == pytest.approx(expected, abs=1e-9)


def test_cramers_v_equals_scipy() -> None:
    rng = np.random.default_rng(3)
    for shape in [(2, 2), (2, 4), (3, 5)]:
        table = rng.integers(1, 30, size=shape)
        expected = association(table, method="cramer", correction=False)
        assert st.cramers_v(table) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("only_a", "only_b"), [(0, 0), (1, 0), (3, 9), (12, 5), (20, 20)])
def test_mcnemar_mid_p_is_the_exact_p_minus_the_point_probability(only_a: int, only_b: int) -> None:
    """Mid-p (Fagerland et al. 2013) = exact conditional p (statsmodels) - P(X = min)."""
    a = np.array([True] * only_a + [False] * only_b + [True] * 7)
    b = np.array([False] * only_a + [True] * only_b + [True] * 7)
    got_a, got_b, p = ev.mcnemar_mid_p(a, b)
    assert (got_a, got_b) == (only_a, only_b)
    n = only_a + only_b
    if n == 0:
        assert p == 1.0
        return
    if only_a == only_b:  # symmetric: mid-p is exactly 1 (statsmodels caps exact p at 1)
        assert p == pytest.approx(1.0)
        return
    exact = mcnemar([[7, only_a], [only_b, 0]], exact=True).pvalue
    expected = exact - stats.binom.pmf(min(only_a, only_b), n, 0.5)
    assert p == pytest.approx(expected, abs=1e-12)


def test_hodges_lehmann_shift_is_the_median_of_pairwise_differences() -> None:
    rng = np.random.default_rng(5)
    a, b = rng.normal(1, 1, 17), rng.normal(0, 1, 13)
    shift, lo, hi = st.hodges_lehmann(a, b)
    assert shift == pytest.approx(np.median([x - y for x in a for y in b]))
    assert lo < shift < hi
    d = rng.normal(0.5, 1, 15)
    walsh = [(d[i] + d[j]) / 2 for i in range(15) for j in range(i, 15)]
    assert st.hodges_lehmann_paired(d)[0] == pytest.approx(np.median(walsh))


def test_hedges_g_equals_the_textbook_formula() -> None:
    """g = J d, J = 1 - 3 / (4 (n1 + n2) - 9), d with the pooled SD (Hedges & Olkin
    1985); checked against scipy's pooled t statistic: d = t sqrt(1/n1 + 1/n2)."""
    rng = np.random.default_rng(6)
    a, b = rng.normal(1, 2, 12), rng.normal(0, 2, 9)
    t = stats.ttest_ind(a, b, equal_var=True).statistic
    d = t * np.sqrt(1 / 12 + 1 / 9)
    assert st.hedges_g(a, b)[0] == pytest.approx(d * (1 - 3 / (4 * 21 - 9)), abs=1e-12)


def test_delong_auc_equals_the_mann_whitney_statistic() -> None:
    rng = np.random.default_rng(7)
    y = np.r_[np.zeros(23), np.ones(31)]
    score = np.r_[rng.normal(0, 1, 23), rng.normal(0.8, 1, 31)].round(1)  # with ties
    u = stats.mannwhitneyu(score[y == 1], score[y == 0]).statistic
    assert ev.delong_ci(y, score)[0] == pytest.approx(u / (23 * 31), abs=1e-12)
