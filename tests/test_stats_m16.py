"""M16 statistics catalogue (dev log): Satterthwaite degrees of freedom, time courses,
within-person screens. Checked against closed forms and established implementations on
synthetic data."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLM
from test_design import measurements, run
from test_qc import ctx, model_data

from breathlab.config.models import ContrastConfig
from breathlab.features import FeatureSet
from breathlab.stats import mixed
from breathlab.stats import tests as st


# --- part A: mixed models with Satterthwaite df ------------------------------------------
def test_estimates_equal_statsmodels_reml_on_unbalanced_data() -> None:
    rng = np.random.default_rng(4)
    persons = np.repeat(np.arange(14), rng.integers(1, 6, 14))
    group = (persons % 2).astype(float)
    y = rng.normal(size=14)[persons] * 1.5 + rng.normal(size=len(persons)) + 0.4 * group
    X = np.column_stack([np.ones(len(y)), group])
    fit = mixed.fit_mixed(y, X, persons)
    reference = MixedLM(y, X, groups=persons).fit(reml=True)
    assert np.allclose(fit.beta, reference.fe_params, atol=1e-5)
    assert np.allclose(np.sqrt(np.diag(fit.phi)), reference.bse_fe, rtol=2e-3)
    assert np.isclose(fit.theta[1], reference.scale, rtol=1e-3)
    df = fit.df(np.array([0.0, 1.0]))
    assert 2 < df < len(y) - 2  # between the person count and the row count


def test_person_variance_at_the_boundary_gives_the_linear_model() -> None:
    # replicates of a person differ more than persons do: person variance 0
    persons = np.repeat(np.arange(10), 2)
    group = (persons % 2).astype(float)
    y = np.tile([-1.0, 1.0], 10) + 0.5 * group
    fit = mixed.fit_mixed(y, np.column_stack([np.ones(20), group]), persons)
    assert fit.boundary and fit.person_share == 0
    test = mixed.t_test(fit, np.array([0.0, 1.0]))
    ols = stats.ttest_ind(y[group == 1], y[group == 0])
    assert test["df"] == 18 and np.isclose(test["t"], ols.statistic)


def split_plot(n: int = 12, k: int = 3, seed: int = 0, interaction: float = 2.0):
    rng = np.random.default_rng(seed)
    persons = np.repeat(np.arange(n), k)
    time = np.tile([f"T{j}" for j in range(k)], n)
    group = (persons < n // 2).astype(int)
    y = (
        rng.normal(size=n)[persons] * 1.5
        + rng.normal(size=n * k)
        + interaction * group * (time == f"T{k - 1}")
    )
    return y, group, time, persons


def test_group_by_time_equals_the_split_plot_anova_when_balanced() -> None:
    y, group, time, persons = split_plot(interaction=4.0)
    out = mixed.time_course(y, group, time, persons)
    # classical mixed ANOVA: interaction against subject x time within groups
    frame = pd.DataFrame({"y": y, "g": group, "t": time, "s": persons})
    grand = frame["y"].mean()
    cell = frame.groupby(["g", "t"])["y"].transform("mean")
    g_mean = frame.groupby("g")["y"].transform("mean")
    t_mean = frame.groupby("t")["y"].transform("mean")
    s_mean = frame.groupby("s")["y"].transform("mean")
    ss_inter = float(((cell - g_mean - t_mean + grand) ** 2).sum())
    ss_error = float(((frame["y"] - cell - s_mean + g_mean) ** 2).sum())
    n, k = 12, 3
    df_inter, df_error = (2 - 1) * (k - 1), (n - 2) * (k - 1)
    F = (ss_inter / df_inter) / (ss_error / df_error)
    assert np.isclose(out["F"], F, rtol=1e-5)
    assert out["df1"] == 2 and np.isclose(out["df2"], df_error, atol=1e-3)
    assert out["p:T2"] < 0.05 < out["p:T0"]  # the groups part at the last time point


def test_explain_mixed_on_a_repeated_design(tmp_path: Path) -> None:
    from breathlab.stats.steps import ExplainMixed, MixedParams

    y, group, time, persons = split_plot(n=16, seed=1, interaction=3.0)
    order = np.lexsort((time, persons))
    X = np.column_stack([y[order], np.random.default_rng(2).normal(size=len(y))])
    data, _ = model_data(X, group[order], per_person=3, design="repeated")
    data.rows["timepoint"] = time[order]
    context = ctx(tmp_path)
    contrast = ContrastConfig(name="asthma", case=["q.a"], control=["q.b"], design="repeated")
    context.config = SimpleNamespace(contrasts=[contrast])
    table = ExplainMixed(MixedParams(log=False)).run({"data": data}, context)["table"]
    top = table.frame.iloc[0]
    assert top["feature"] == "f0" and top["q"] < 0.05
    assert {"F", "df1", "df2", "diff:T0", "p:T2", "q:T2"} <= set(table.frame.columns)
    assert "value ~ group x time + (1 | person)" in table.notes
    assert table.facts["kind"] == "mixed_time" and table.facts["time_points"] == 3


# --- part A: within-person screens -------------------------------------------------------
def within_inputs(sequences: list[list[str]], shift: dict[str, float], seed: int = 0):
    """Persons receiving conditions; feature f0 shifted per condition, f1 noise."""
    rng = np.random.default_rng(seed)
    rows = [
        {"subject_id": f"s{i}", "timepoint": str(period), "condition": condition}
        for i, sequence in enumerate(sequences)
        for period, condition in enumerate(sequence, 1)
    ]
    m = measurements(rows)
    level = rng.normal(size=len(sequences)) * 2
    person = np.array([int(r["subject_id"][1:]) for r in rows])
    f0 = (
        level[person]
        + np.array([shift[r["condition"]] for r in rows])
        + rng.normal(scale=0.3, size=len(rows))
    )
    index = pd.Index([f"r{i}" for i in range(len(rows))])
    features = FeatureSet(
        X=pd.DataFrame({"f0": f0, "f1": rng.normal(size=len(rows))}, index=index),
        rows=pd.DataFrame(
            {
                "measurement_ids": [(f"m{i}",) for i in range(len(rows))],
                "subject_id": [r["subject_id"] for r in rows],
            },
            index=index,
        ),
        info=pd.DataFrame(index=["f0", "f1"]),
    )
    return m, features


def test_within_screen_two_conditions_is_the_wilcoxon_test(tmp_path: Path) -> None:
    from breathlab.stats.steps import ExplainWithin, WithinParams

    m, features = within_inputs([["A", "B"], ["B", "A"]] * 6, {"A": 1.0, "B": 0.0})
    cohorts, _ = run(m, {"case": ["c.A"], "control": ["c.B"], "design": "crossover"})
    table = ExplainWithin(WithinParams(contrast="x")).run(
        {"features": features, "cohorts": cohorts}, ctx(tmp_path)
    )["table"]
    top = table.frame.set_index("feature").loc["f0"]
    case_ids = set(cohorts.contrast("x").query("y == 1")["measurement_id"])
    rows = features.rows.assign(
        case=[ids[0] in case_ids for ids in features.rows["measurement_ids"]]
    )
    per = (
        features.X.assign(person=rows["subject_id"], case=rows["case"])
        .groupby(["person", "case"])["f0"]
        .mean()
        .unstack()
    )
    reference = stats.wilcoxon(per[True], per[False])
    assert np.isclose(top["p"], reference.pvalue) and top["r_rank_biserial"] == 1.0
    assert top["median_diff"] > 0.5 and top["q"] < 0.05
    assert (
        table.facts["persons"] == 12
        and "period of the crossover is not in this test" in table.notes
    )


def test_within_screen_three_conditions_is_the_friedman_test(tmp_path: Path) -> None:
    from breathlab.stats.steps import ExplainWithin, WithinParams

    sequences = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]] * 4
    m, features = within_inputs(sequences, {"A": 0.0, "B": 1.0, "C": 2.0})
    cohorts, _ = run(
        m,
        {
            "outcome": "multiclass",
            "classes": {"a": ["c.A"], "b": ["c.B"], "c": ["c.C"]},
            "design": "crossover",
        },
    )
    table = ExplainWithin(WithinParams(contrast="x")).run(
        {"features": features, "cohorts": cohorts}, ctx(tmp_path)
    )["table"]
    top = table.frame.set_index("feature").loc["f0"]
    assert np.isclose(top["kendall_w"], 1.0) and top["q"] < 0.05  # the same order in everybody
    assert {"median:a", "median:b", "median:c"} <= set(table.frame.columns)
    assert table.facts["persons"] == 12 and table.facts["conditions"] == 3


def test_within_screen_needs_a_within_person_design(tmp_path: Path) -> None:
    from breathlab.stats.steps import ExplainWithin, WithinParams

    m, features = within_inputs([["A"], ["B"]] * 4, {"A": 1.0, "B": 0.0})
    cohorts, _ = run(m, {"case": ["c.A"], "control": ["c.B"]})
    table = ExplainWithin(WithinParams(contrast="x")).run(
        {"features": features, "cohorts": cohorts}, ctx(tmp_path)
    )["table"]
    assert table.frame.empty and "within the same persons" in table.notes


@pytest.mark.parametrize("design", ["independent", "paired"])
def test_check_before_the_run_for_steps_reading_a_comparison(tmp_path: Path, design: str) -> None:
    from test_ui import config_file, study

    from breathlab.config import load_config
    from breathlab.runner import check_all

    path = config_file(study(tmp_path))
    text = path.read_text(encoding="utf-8").replace(
        "role: headline}", f"role: headline, design: {design}}}"
    )
    text += "    - {id: within, step: explain.within, params: {contrast: asthma}}\n"
    path.write_text(text, encoding="utf-8")
    _pipeline, problems = check_all(load_config(path))
    warned = [p for p in problems if p.node == "within" and p.severity == "warning"]
    assert bool(warned) == (design == "independent")
    assert not [p for p in problems if p.node == "within" and p.severity == "error"]


# --- part B: effect sizes with intervals, equivalence -----------------------------------
def test_hodges_lehmann_estimate_and_interval_coverage() -> None:
    a, b = np.array([3.0, 5.0, 8.0]), np.array([1.0, 2.0])
    assert st.hodges_lehmann(a, b)[0] == np.median([2, 1, 4, 3, 7, 6])
    rng = np.random.default_rng(0)
    hits = paired_hits = 0
    for _ in range(600):
        x, y = rng.standard_t(4, 15) + 1.0, rng.standard_t(4, 10)
        _, lo, hi = st.hodges_lehmann(x, y)
        hits += lo <= 1.0 <= hi
        _, lo, hi = st.hodges_lehmann_paired(rng.standard_t(4, 12) + 0.5)
        paired_hits += lo <= 0.5 <= hi
    assert 0.93 < hits / 600 < 0.97 and 0.93 < paired_hits / 600 < 0.97
    assert np.isnan(st.hodges_lehmann(a, b)[1])  # too few values for a 95% interval


def test_ranks_of_the_shift_intervals_are_exact() -> None:
    from itertools import combinations, product

    def largest(statistic: list[int], level: float) -> int:
        """Largest k with P(statistic <= k) < (1 - level) / 2, by counting all orders."""
        values = np.array(statistic)
        ks = [k for k in range(values.max() + 1) if np.mean(values <= k) < (1 - level) / 2]
        return ks[-1] if ks else -1

    for n1, n2 in ((3, 2), (4, 4), (5, 7), (8, 6)):
        ranks = [sum(c) - n1 * (n1 - 1) // 2 for c in combinations(range(n1 + n2), n1)]
        for level in (0.8, 0.95, 0.99):
            assert st._rank_two(n1, n2, level) == st._rank_two(n2, n1, level)
            assert st._rank_two(n1, n2, level) == largest(ranks, level)
    for n in (3, 6, 10):
        sums = [int(np.dot(signs, range(1, n + 1))) for signs in product((0, 1), repeat=n)]
        for level in (0.8, 0.95, 0.99):
            assert st._rank_one(n, level) == largest(sums, level)
    # no jump where the normal approximation takes over (50): the steps grow evenly
    for rank in (lambda n: st._rank_two(n, n, 0.95), lambda n: st._rank_one(n, 0.95)):
        steps = np.diff([rank(n) for n in range(44, 57)])
        assert np.all(np.abs(np.diff(steps)) <= 2)


def test_mixed_model_does_not_depend_on_where_the_values_lie() -> None:
    y, group, _time, persons = split_plot(n=16, seed=1, interaction=0.0)
    X = np.column_stack([np.ones(len(y)), group])
    near, far = mixed.fit_mixed(y, X, persons), mixed.fit_mixed(y + 1e7, X, persons)
    assert far.beta[0] - 1e7 == pytest.approx(near.beta[0], abs=1e-6)
    assert far.beta[1] == pytest.approx(near.beta[1], abs=1e-6)
    assert np.allclose(far.theta, near.theta, rtol=1e-5)
    c = np.array([0.0, 1.0])
    assert far.df(c) == pytest.approx(near.df(c), rel=1e-3)
    # without an intercept nothing is taken out
    cells = np.column_stack([1 - group, group])
    assert np.allclose(mixed.fit_mixed(y, cells, persons).beta, [near.beta[0], near.beta.sum()])


def test_hedges_g_cliffs_delta_interval_and_cramers_v() -> None:
    from breathlab.ml.evaluate import delong_ci

    rng = np.random.default_rng(1)
    a, b = rng.normal(1, 1, 20), rng.normal(0, 1, 25)
    g, lo, hi = st.hedges_g(a, b)
    pooled = np.sqrt((19 * a.var(ddof=1) + 24 * b.var(ddof=1)) / 43)
    assert np.isclose(g, (a.mean() - b.mean()) / pooled * (1 - 3 / (4 * 45 - 9)))
    assert lo < g < hi
    d_lo, d_hi = st.cliffs_delta_ci(a, b)
    _auc, auc_lo, auc_hi = delong_ci(np.r_[np.ones(20), np.zeros(25)], np.r_[a, b])
    assert np.isclose(d_lo, 2 * auc_lo - 1) and np.isclose(d_hi, 2 * auc_hi - 1)
    wald = delong_ci(np.r_[np.ones(20), np.zeros(25)], np.r_[a, b], interval="wald")
    assert np.allclose(st.cliffs_delta_ci(a, b, interval="wald"), 2 * np.array(wald[1:]) - 1)
    assert np.isnan(st.cliffs_delta_ci(a + 100, b)).all()  # no overlap
    table = np.array([[10, 5], [3, 12]])
    phi = (10 * 12 - 5 * 3) / np.sqrt(15 * 15 * 13 * 17)
    assert np.isclose(st.cramers_v(table), abs(phi))


def test_univariate_screen_with_parametric_effects_and_equivalence(tmp_path: Path) -> None:
    from breathlab.ml.steps import ExplainUnivariate, UnivariateParams

    rng = np.random.default_rng(2)
    y = np.array([i % 2 for i in range(120)])  # 60 persons per group, one row each
    X = np.exp(rng.normal(size=(120, 3)))
    X[y == 1, 0] *= 4  # f0 differs, f1 and f2 do not
    data, _ = model_data(X, y, per_person=1)
    params = UnivariateParams(parametric=True, equivalence=0.35)
    table = ExplainUnivariate(params).run({"data": data}, ctx(tmp_path))["table"]
    frame = table.frame.set_index("feature")
    assert frame.loc["f0", "delta_low"] > 0 and frame.loc["f0", "hl_low"] > 0
    assert frame.loc["f0", "hedges_g"] > 1 and frame.loc["f0", "q_welch"] < 0.01
    assert not frame.loc["f0", "equivalent"]
    assert frame.loc[["f1", "f2"], "equivalent"].any()  # no difference: within +-0.35
    assert "TOST, Lakens 2017" in table.notes and "log(x + eps)" in table.notes
    plain = ExplainUnivariate(UnivariateParams()).run({"data": data}, ctx(tmp_path))["table"]
    assert (
        "hedges_g" not in plain.frame and "does not show that there is no difference" in plain.notes
    )


def test_no_welch_test_without_variance_within_the_groups() -> None:
    from breathlab.stats.tests import parametric_screen

    y = pd.Series([1, 1, 1, 0, 0, 0])
    X = pd.DataFrame(
        {"split": [2.0] * 3 + [1.0] * 3, "constant": [1.0] * 6, "varying": [5, 6, 7, 1, 2, 3.0]}
    )
    out = parametric_screen(X, y).set_index("feature")
    assert np.isnan(out.loc["split", ["p_welch", "q_welch"]].astype(float)).all()
    assert out.loc["constant", "p_welch"] == 1.0 and out.loc["varying", "q_welch"] < 0.05


# --- part C: covariate-adjusted model per feature ----------------------------------------
def test_adjusted_screen_without_moderation_equals_ols() -> None:
    import statsmodels.api as sm

    from breathlab.stats.adjusted import adjusted_screen

    rng = np.random.default_rng(3)
    n = 40
    group = pd.Series(rng.integers(0, 2, n))
    cov = pd.DataFrame({"age": rng.normal(50, 10, n), "sex": rng.choice(["f", "m"], n)})
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    X["a"] += 0.8 * group + 0.05 * cov["age"]
    table, info = adjusted_screen(X, group, cov, moderate=False)
    D = sm.add_constant(np.column_stack([group, cov["age"], cov["sex"] == "m"]).astype(float))
    for feature in "abcd":
        ols = sm.OLS(X[feature].to_numpy(), D).fit()
        row = table.set_index("feature").loc[feature]
        assert np.isclose(row["effect"], ols.params[1]) and np.isclose(row["t"], ols.tvalues[1])
        assert np.isclose(row["p"], ols.pvalues[1]) and row["df"] == n - 4
    assert info["terms"] == ["group", "age", "sex=m"]


def test_prior_of_the_feature_variances_is_recovered() -> None:
    from breathlab.stats.adjusted import fit_prior

    rng = np.random.default_rng(0)
    sigma2 = 4 * 1.0 / rng.chisquare(4, 5000)  # prior: d0 = 4, s0^2 = 1
    s2 = sigma2 * rng.chisquare(10, 5000) / 10
    d0, s0 = fit_prior(s2, 10)
    assert 3.5 < d0 < 4.5 and 0.9 < s0 < 1.1
    no_spread = fit_prior(rng.chisquare(10, 5000) / 10, 10)[0]  # sampling variation only
    assert no_spread > 100 or np.isinf(no_spread)


def test_a_constant_feature_leaves_the_other_moderated_tests_alone() -> None:
    from breathlab.stats.adjusted import adjusted_screen, fit_prior

    rng = np.random.default_rng(7)
    group = pd.Series(np.repeat([0, 1], 8))
    spread = np.sqrt(4 / rng.chisquare(4, 400))
    X = pd.DataFrame(rng.normal(size=(16, 400)) * spread).add_prefix("f")
    none = pd.DataFrame(index=X.index)
    before, info = adjusted_screen(X, group, none)
    after, with_flat = adjusted_screen(X.assign(flat=0.1), group, none)
    assert (info["without_variance"], with_flat["without_variance"]) == (0, 1)
    flat = after.set_index("feature").loc["flat"]
    assert flat["effect"] == 0 and flat["t"] == 0 and flat["p"] == 1
    # one more variance moves the prior a little: prior df 4.2 -> 3.0 and p by at most
    # 0.041; with the rounding noise of the constant feature it was 4.2 -> 0.5 and 0.143
    assert 0.5 < with_flat["prior_df"] / info["prior_df"] <= 1
    p = before.set_index("feature")["p"]
    assert np.allclose(after.set_index("feature")["p"][p.index], p, rtol=0, atol=0.06)
    s2 = rng.chisquare(5, 99)
    floor = 1e-5 * np.median(np.r_[s2, 0.0])  # the rule of limma's fitFDist
    assert fit_prior(np.r_[s2, 0.0], 5) == fit_prior(np.r_[s2, floor], 5)
    # more than half without variance: defined (floor 1e-5 x 1)
    assert np.isfinite(fit_prior(np.r_[np.zeros(6), np.ones(4)], 5)).all()


def test_adjusting_for_the_true_cause_removes_the_group_effect(tmp_path: Path) -> None:
    from breathlab.stats.steps import AdjustedParams, ExplainAdjusted

    rng = np.random.default_rng(5)
    n = 80
    y = np.array([i % 2 for i in range(n)])
    smoking = np.where(rng.random(n) < np.where(y == 1, 0.8, 0.2), "yes", "no")  # confounder
    X = np.exp(rng.normal(size=(n, 20)) * 0.3)
    X[:, 0] *= np.where(smoking == "yes", 3.0, 1.0)  # smoking, not the group, raises f0
    data, _ = model_data(X, y, per_person=1)
    data.rows["smoking"] = smoking
    data.rows["age"] = rng.normal(50, 10, n)
    data.rows.loc[data.rows.index[0], "age"] = np.nan
    adjusted = ExplainAdjusted(AdjustedParams(covariates=["smoking", "age"])).run(
        {"data": data}, ctx(tmp_path)
    )["table"]
    row = adjusted.frame.set_index("feature").loc["f0"]
    assert row["q"] > 0.05 and 0.7 < row["ratio"] < 1.4
    plain = st.univariate_screen(data.X, data.y)
    assert plain.set_index("feature").loc["f0", "q_mwu"] < 0.01  # unadjusted: a difference
    assert "1 person(s) with a missing covariate left out" in adjusted.notes
    assert adjusted.facts["persons"] == n - 1 and "prior_df_infinite" in adjusted.facts

    data.rows["device_id"] = np.where(y == 1, "D1", "D0")  # only one group per device
    with pytest.raises(Exception, match="collinear"):
        ExplainAdjusted(AdjustedParams(covariates=["device_id"])).run({"data": data}, ctx(tmp_path))


# --- part D: balance of the groups over technical fields ---------------------------------
def test_balance_flags_a_device_used_by_one_group_only(tmp_path: Path) -> None:
    from breathlab.report.html import _balance
    from breathlab.stats.balance import balance_rows
    from breathlab.stats.steps import BalanceParams, QcBalance

    rows = [
        {
            "subject_id": f"s{i}",
            "condition": "AB"[i % 2],
            "device_id": "D1" if i % 2 else "D0",  # each group on its own device
            "site": "north" if i < 8 else "south",  # both groups at both sites
        }
        for i in range(16)
    ]
    m = measurements(rows)
    cohorts, _ = run(m, {"case": ["c.A"], "control": ["c.B"]})
    found = {
        r["field"]: r
        for r in balance_rows(cohorts.contrast("x"), m.table, ["device_id", "site", "nothing"])
    }
    assert set(found) == {"device_id", "site"}
    assert found["device_id"]["fully_confounded"] and np.isclose(found["device_id"]["cramers_v"], 1)
    assert not found["site"]["fully_confounded"] and found["site"]["cramers_v"] == 0
    assert found["site"]["counts"] == "north: case 4, control 4; south: case 4, control 4"
    assert found["site"]["test"] == "Fisher exact" and found["site"]["p"] == 1.0

    html = _balance(cohorts, m)  # the report: every technical field that is present
    assert "device_id" in html and "north" in html and "Fully confounded: device_id" in html
    assert _balance(cohorts, None) == ""

    table = QcBalance(BalanceParams(fields=["site", "device_id"])).run(
        {"cohorts": cohorts, "measurements": m}, ctx(tmp_path)
    )["table"]
    assert table.facts["fully_confounded"] == ["device_id"] and len(table.frame) == 2
    with pytest.raises(Exception, match="unknown field"):
        QcBalance(BalanceParams(fields=["operator"])).run(
            {"cohorts": cohorts, "measurements": m}, ctx(tmp_path)
        )


def test_balance_counts_occasions_in_within_person_designs() -> None:
    from breathlab.stats.balance import balance_rows

    rows = [
        {"subject_id": f"s{i}", "condition": c, "device_id": "D0" if c == "A" else "D1"}
        for i in range(5)
        for c in "AB"
    ]
    m = measurements(rows)
    cohorts, _ = run(m, {"case": ["c.A"], "control": ["c.B"], "design": "paired"})
    (row,) = balance_rows(cohorts.contrast("x"), m.table, ["device_id"], within_person=True)
    assert row["counts"] == "D0: case 5, control 0; D1: case 0, control 5"
    assert row["fully_confounded"]


# --- part E: likelihood ratios, McNemar ------------------------------------------------
def test_likelihood_ratio_intervals_by_the_log_method() -> None:
    from breathlab.ml.evaluate import likelihood_ratio_ci, likelihood_ratios

    counts = {"sensitivity": (80, 100), "specificity": (90, 100)}
    ratios = likelihood_ratios(counts)
    assert np.isclose(ratios["lr_positive"], 8) and np.isclose(ratios["lr_negative"], 0.2 / 0.9)
    sens, spec = 0.8, 0.9  # Simel et al. 1991 written with sensitivity and specificity
    se = np.sqrt((1 - sens) / (100 * sens) + spec / (100 * (1 - spec)))
    lo, hi = likelihood_ratio_ci(counts)["lr_positive"]
    assert np.isclose(lo, 8 * np.exp(-1.959964 * se)) and np.isclose(hi, 8 * np.exp(1.959964 * se))
    assert np.isinf(
        likelihood_ratios({"sensitivity": (5, 10), "specificity": (10, 10)})["lr_positive"]
    )
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(1000):
        c = {
            "sensitivity": (rng.binomial(60, 0.8), 60),
            "specificity": (rng.binomial(60, 0.85), 60),
        }
        lo, hi = likelihood_ratio_ci(c)["lr_positive"]
        hits += lo <= 0.8 / 0.15 <= hi
    assert 0.93 < hits / 1000 < 0.975


def test_classification_table_has_the_likelihood_ratios() -> None:
    from breathlab.ml.evaluate import classification_with_ci

    y = np.array([1] * 20 + [0] * 20)
    pred = np.array([1] * 16 + [0] * 4 + [1] * 3 + [0] * 17)
    table = classification_with_ci(pd.DataFrame({"y_true": y, "y_pred": pred, "group": range(40)}))
    lr = table.set_index("measure").loc["lr_positive"]
    assert np.isclose(lr["estimate"], 0.8 / 0.15) and lr["ci_method"].startswith("log method")


def test_mcnemar_mid_p() -> None:
    from breathlab.ml.evaluate import mcnemar_mid_p

    a = np.array([True] * 30 + [False] * 10)
    b = np.array([True] * 22 + [False] * 8 + [True] * 2 + [False] * 8)
    only_a, only_b, p = mcnemar_mid_p(a, b)
    assert (only_a, only_b) == (8, 2)
    exact = stats.binomtest(2, 10, 0.5).pvalue
    assert np.isclose(p, exact - stats.binom.pmf(2, 10, 0.5))  # mid-p = exact - P(X = k)
    assert mcnemar_mid_p(a, a)[2] == 1.0 and mcnemar_mid_p(b, a)[:2] == (2, 8)


# --- part F: correlation with a continuous outcome ---------------------------------------
def test_correlation_screen_and_partial_correlation() -> None:
    rng = np.random.default_rng(6)
    n = 50
    age = rng.normal(50, 10, n)
    value = pd.Series(age + rng.normal(0, 5, n))
    X = pd.DataFrame({"f0": age + rng.normal(0, 5, n), "f1": rng.normal(size=n)})
    design = np.column_stack([np.ones(n), stats.rankdata(age)])
    table = st.correlation_screen(X, value, design).set_index("feature")
    assert np.isclose(table.loc["f0", "rho"], stats.spearmanr(X["f0"], value)[0])
    r = np.corrcoef([stats.rankdata(X["f0"]), stats.rankdata(value), stats.rankdata(age)])
    classical = (r[0, 1] - r[0, 2] * r[1, 2]) / np.sqrt((1 - r[0, 2] ** 2) * (1 - r[1, 2] ** 2))
    assert np.isclose(table.loc["f0", "partial_rho"], classical)
    assert table.loc["f0", "q"] < 0.01 and table.loc["f0", "q_partial"] > 0.05  # age explains it
    lo, hi = st.spearman_ci(0.5, 30)
    assert lo < 0.5 < hi and np.isnan(st.spearman_ci(0.5, 3)[0])


def test_explain_correlation_step(tmp_path: Path) -> None:
    from breathlab.stats.steps import CorrelationParams, ExplainCorrelation

    rng = np.random.default_rng(7)
    n = 30
    fev1 = rng.normal(80, 15, n)
    rows = [
        {
            "subject_id": f"s{i}",
            "condition": "A",
            "fev1": fev1[i],
            "smoking": "yes" if i % 3 else "no",
        }
        for i in range(n)
        for _replicate in range(2)
    ]
    m = measurements(rows)
    index = pd.Index([f"r{i}" for i in range(2 * n)])
    f0 = np.repeat(fev1, 2) * 0.1 + rng.normal(0, 0.5, 2 * n)
    features = FeatureSet(
        X=pd.DataFrame({"f0": f0, "f1": rng.normal(size=2 * n)}, index=index),
        rows=pd.DataFrame(
            {
                "measurement_ids": [(f"m{i}",) for i in range(2 * n)],
                "subject_id": [r["subject_id"] for r in rows],
                "smoking": [r["smoking"] for r in rows],
            },
            index=index,
        ),
        info=pd.DataFrame(index=["f0", "f1"]),
    )
    cohorts, _ = run(m, {"outcome": "continuous", "value": "fev1", "members": ["c.A"]})
    table = ExplainCorrelation(CorrelationParams(contrast="x", covariates=["smoking"])).run(
        {"features": features, "cohorts": cohorts}, ctx(tmp_path)
    )["table"]
    top = table.frame.set_index("feature").loc["f0"]
    assert top["rho"] > 0.8 and top["q"] < 0.01 and top["partial_rho"] > 0.8
    assert table.facts["persons"] == n and "between persons" in table.notes


# --- part G: precision of an AUC -------------------------------------------------------
def test_hanley_mcneil_standard_error_and_persons_for_a_width() -> None:
    from sklearn.metrics import roc_auc_score

    from breathlab.stats import samplesize as ss

    a = 0.8
    q1, q2 = a / (2 - a), 2 * a**2 / (1 + a)
    expected = np.sqrt((a * (1 - a) + 49 * (q1 - a**2) + 49 * (q2 - a**2)) / 2500)
    assert np.isclose(ss.auc_se(a, 50, 50), expected)
    # simulation: scores of cases exponential with the rate giving AUC 0.8 (the model
    # behind Hanley & McNeil's approximations)
    rng = np.random.default_rng(0)
    rate = a / (1 - a)  # P(case > control) for Exp(1) controls, Exp(rate)^-1 scale cases
    aucs = [
        roc_auc_score(
            np.r_[np.ones(50), np.zeros(50)],
            np.r_[rng.exponential(rate, 50), rng.exponential(1.0, 50)],
        )
        for _ in range(2000)
    ]
    assert np.isclose(np.mean(aucs), a, atol=0.01)
    assert np.isclose(np.std(aucs), expected, rtol=0.1)
    n1, n0 = ss.persons_for_width(a, 0.1)
    assert ss.auc_half_width(a, n1, n0) <= 0.1 < ss.auc_half_width(a, n1 - 1, n0 - 1)
    with pytest.raises(ValueError):
        ss.auc_se(1.2, 10, 10)


def test_size_command() -> None:
    from typer.testing import CliRunner

    from breathlab.cli import app

    out = CliRunner().invoke(app, ["size", "auc", "--auc", "0.8", "--width", "0.1"])
    assert out.exit_code == 0 and "38 cases and 39 controls" in out.output
    out = CliRunner().invoke(app, ["size", "auc", "--auc", "0.8"])
    assert out.exit_code == 2
