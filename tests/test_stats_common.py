"""Shared small calculations (``stats/common.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from breathlab.stats.common import (
    CORRECTIONS,
    adjust_p,
    at_least_observed,
    permutation_p,
    person_values,
    standardised_difference,
)


@pytest.mark.parametrize("correction", CORRECTIONS)
def test_adjusted_p_values_leave_missing_ones_out(correction: str) -> None:
    rng = np.random.default_rng(1)
    p = np.append(rng.uniform(size=40) ** 3, [0.01, 0.01, 0.0, 1.0])  # with ties
    reject, q, _, _ = multipletests(p, alpha=0.05, method=CORRECTIONS[correction])
    adjusted, significant = adjust_p(p, 0.05, correction)
    assert np.allclose(adjusted, q, rtol=1e-15, atol=0) and np.array_equal(significant, reject)
    # missing values change nothing for the others
    gaps = np.insert(p, [0, 7, len(p)], np.nan)
    again, chosen = adjust_p(pd.Series(gaps), 0.05, correction)
    missing = np.isnan(gaps)
    assert np.array_equal(again[~missing], adjusted) and np.isnan(again[missing]).all()
    assert np.array_equal(chosen[~missing], significant) and not chosen[missing].any()


def test_adjusted_p_values_of_nothing() -> None:
    q, significant = adjust_p(np.array([np.nan, np.nan]))
    assert np.isnan(q).all() and not significant.any()
    assert len(adjust_p(np.array([]))[0]) == 0


def test_permutations_that_differ_by_rounding_are_ties() -> None:
    observed = 0.1 + 0.2  # 0.30000000000000004
    permuted = np.array([0.3, 0.2, 0.4])
    assert at_least_observed(observed, permuted) == 2
    assert permutation_p(observed, permuted) == pytest.approx(3 / 4)
    assert np.isnan(permutation_p(np.nan, permuted))


def test_screens_with_a_missing_value_adjust_the_other_features() -> None:
    from breathlab.stats.tests import kruskal_screen, univariate_screen

    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(24, 4)), columns=list("abcd"))
    y = pd.Series([0, 1] * 12)
    full = univariate_screen(X[["a", "b", "c"]], y).set_index("feature")
    X.loc[0, "d"] = np.nan
    some = univariate_screen(X, y).set_index("feature")
    assert np.allclose(some.loc[["a", "b", "c"], "q_mwu"], full.loc[["a", "b", "c"], "q_mwu"])
    labels = pd.Series(list("xyz") * 8)
    q = kruskal_screen(X, labels).set_index("feature")["q"]
    assert q.drop("d").notna().all()


def test_one_row_per_person_averages_numbers_and_takes_the_first_of_the_rest() -> None:
    frame = pd.DataFrame(
        {
            "text": [None, "a", "b"],
            "number": [1.0, 3.0, np.nan],
            "flag": [True, False, False],
        }
    )
    out = person_values(frame, pd.Series(["p", "p", "q"]))
    assert list(out.columns) == ["text", "number", "flag"] and list(out.index) == ["p", "q"]
    assert out.loc["p"].tolist() == ["a", 2.0, True]
    assert out.loc["q", "text"] == "b" and np.isnan(out.loc["q", "number"])


def test_standardised_difference() -> None:
    assert standardised_difference(3.0, 1.0, 7.0) == pytest.approx(1.5)
    assert np.isnan(standardised_difference(1.0, 0.0, 0.0))
    assert np.isnan(standardised_difference(1.0, np.nan, 1.0))
