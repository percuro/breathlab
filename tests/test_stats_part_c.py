"""M6 part C steps: PERMANOVA/PERMDISP, three or more cohorts, mixed models (synthetic)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_qc import alternating, ctx, model_data

from breathlab.stats.steps import DescribePermanova, PermanovaParams


# --- PERMANOVA ---------------------------------------------------------------------------
def test_permanova_step_independent_groups(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    y = alternating(48)
    X = rng.lognormal(size=(48, 12))
    X[y == 1, :4] *= 4
    data, _ = model_data(X, y)
    table = DescribePermanova(PermanovaParams(n_permutations=199)).run(
        {"data": data}, ctx(tmp_path)
    )["table"]
    facts = table.facts
    assert facts["kind"] == "permanova" and facts["p"] < 0.01 and 0 < facts["r2"] < 1
    assert facts["dispersion_p"] is not None
    assert list(table.frame["test"]) == ["PERMANOVA (location)", "PERMDISP (spread)"]
    assert "one row per person (24)" in table.notes


def test_permanova_step_no_difference_and_braycurtis(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    y = alternating(40)
    data, _ = model_data(rng.lognormal(size=(40, 10)), y)
    p = PermanovaParams(n_permutations=199, distance="braycurtis")
    facts = DescribePermanova(p).run({"data": data}, ctx(tmp_path))["table"].facts
    assert facts["p"] > 0.05 and facts["distance"] == "braycurtis"
    negative = data.X - 5
    data.X = negative
    out = DescribePermanova(p).run({"data": data}, ctx(tmp_path))["table"]
    assert out.frame.empty and "non-negative" in out.notes


def test_permanova_step_paired_permutes_within_person(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    y = np.tile([0, 1], 20)  # every person measured in both groups
    person = np.repeat(rng.normal(scale=3, size=20), 2)[:, None]
    X = np.exp(person + rng.normal(size=(40, 8)) + 0.8 * y[:, None])
    data, _ = model_data(X, y, design="paired")
    table = DescribePermanova(PermanovaParams(n_permutations=199)).run(
        {"data": data}, ctx(tmp_path)
    )["table"]
    assert table.facts["p"] < 0.05
    assert "dispersion_p" not in table.facts
    assert "permuted within each person" in table.notes


@pytest.mark.parametrize("seed", [3])
def test_permanova_seed_reproducible(tmp_path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    data, _ = model_data(rng.lognormal(size=(30, 6)), alternating(30))
    step = DescribePermanova(PermanovaParams(n_permutations=99))
    a = step.run({"data": data}, ctx(tmp_path, seed))["table"].facts
    b = step.run({"data": data}, ctx(tmp_path, seed))["table"].facts
    assert a == b


# --- three or more cohorts ---------------------------------------------------------------
def cohort_inputs(n_per: int = 10, shift: float = 1.5, seed: int = 0, shared: bool = False):
    """Three cohorts a/b/c of question q1, two measurements per person; feature f0 shifts
    with the cohort, f1..f5 are noise; age (numeric) and sex (categorical) per person."""
    from types import SimpleNamespace

    import pandas as pd

    from breathlab.features import FeatureSet

    rng = np.random.default_rng(seed)
    cohorts = np.repeat(["a", "b", "c"], n_per * 2)
    persons = [f"p{i // 2}" for i in range(len(cohorts))]
    if shared:  # the first person of b is also the first person of a
        persons[n_per * 2] = persons[0]
        persons[n_per * 2 + 1] = persons[1]
    index = pd.Index([f"r{i}" for i in range(len(cohorts))], name="row_id")
    level = pd.Series(cohorts).map({"a": 0.0, "b": shift, "c": 2 * shift}).to_numpy()
    X = pd.DataFrame(
        rng.normal(size=(len(cohorts), 6)), index=index, columns=[f"f{j}" for j in range(6)]
    )
    X["f0"] += level
    ages = {p: 40 + rng.integers(0, 30) for p in persons}
    rows = pd.DataFrame(
        {
            "measurement_ids": [(f"m{i}",) for i in range(len(cohorts))],
            "subject_id": persons,
            "age": [ages[p] for p in persons],
            "sex": [("f" if int(p[1:]) % 2 else "m") for p in persons],
        },
        index=index,
    )
    features = FeatureSet(X=X, rows=rows, info=pd.DataFrame(index=X.columns))
    assignments = pd.DataFrame(
        {
            "measurement_id": [f"m{i}" for i in range(len(cohorts))],
            "subject_id": persons,
            "question": "q1",
            "cohort": cohorts,
            "status": "assigned",
            "via": "rule",
        }
    )
    return {"features": features, "cohorts": SimpleNamespace(assignments=assignments)}


def test_dunn_with_two_groups_equals_kruskal_wallis() -> None:
    from scipy import stats

    from breathlab.stats.tests import dunn_pairs

    rng = np.random.default_rng(0)
    values = np.round(rng.normal(size=30), 1)  # ties on purpose
    labels = np.repeat(["x", "y"], 15)
    values[labels == "y"] += 0.7
    pairs = dunn_pairs(values, labels)
    h = stats.kruskal(values[labels == "x"], values[labels == "y"]).statistic
    assert np.isclose(pairs["z"].iloc[0] ** 2, h)
    assert np.isclose(
        pairs["p"].iloc[0], stats.kruskal(values[labels == "x"], values[labels == "y"]).pvalue
    )


def test_kruskal_screen_finds_the_shifted_feature() -> None:
    import pandas as pd

    from breathlab.stats.tests import kruskal_screen

    inputs = cohort_inputs()
    X = inputs["features"].X
    labels = pd.Series(np.repeat(["a", "b", "c"], 20), index=X.index)
    screen = kruskal_screen(X, labels)
    assert screen.iloc[0]["feature"] == "f0" and screen.iloc[0]["q"] < 0.001
    assert 0 < screen.iloc[0]["epsilon2"] <= 1
    assert {"median_a", "median_b", "median_c"} <= set(screen.columns)


def test_explain_kruskal_step_per_person_with_dunn_pairs(tmp_path: Path) -> None:
    from breathlab.stats.steps import ExplainKruskal, KruskalParams

    out = ExplainKruskal(KruskalParams()).run(cohort_inputs(), ctx(tmp_path))
    table, pairs = out["table"], out["pairs"]
    assert table.facts["question"] == "q1" and table.facts["cohorts"] == ["a", "b", "c"]
    assert table.facts["significant"] >= 1
    assert "One row per person (a 10, b 10, c 10)" in table.notes
    f0 = pairs.frame[pairs.frame["feature"] == "f0"]
    assert len(f0) == 3 and (f0["p_holm"] >= f0["p"]).all()
    ac = f0[(f0["group_a"] == "a") & (f0["group_b"] == "c")].iloc[0]
    assert ac["z"] < 0 and ac["p_holm"] < 0.01  # a lower than c


def test_cohort_steps_refuse_persons_in_several_cohorts(tmp_path: Path) -> None:
    from breathlab.stats.steps import DescribeCohorts, ExplainKruskal, KruskalParams

    inputs = cohort_inputs(shared=True)
    out = ExplainKruskal(KruskalParams()).run(inputs, ctx(tmp_path))
    assert out["table"].frame.empty and "several of these cohorts" in out["table"].notes
    assert out["pairs"] is None
    assert DescribeCohorts().run(inputs, ctx(tmp_path))["table"].frame.empty


def test_describe_cohorts_characteristics(tmp_path: Path) -> None:
    from breathlab.stats.steps import CohortsParams, DescribeCohorts

    table = DescribeCohorts(CohortsParams(cohorts=["a", "c", "b"])).run(
        cohort_inputs(), ctx(tmp_path)
    )["table"]
    frame = table.frame
    age = frame[frame["variable"] == "age"].iloc[0]
    assert age["test"] == "Kruskal-Wallis" and {"a", "b", "c"} <= set(frame.columns)
    sex = frame[frame["variable"] == "sex"]
    assert set(sex["level"]) == {"f", "m"}


def test_cohort_data_errors() -> None:
    from breathlab.ml.data import DatasetError, build_cohort_data

    inputs = cohort_inputs()
    with pytest.raises(DatasetError, match="unknown cohort"):
        build_cohort_data(inputs["features"], inputs["cohorts"], None, ["a", "z"])
    with pytest.raises(DatasetError, match="at least two"):
        build_cohort_data(inputs["features"], inputs["cohorts"], "q1", ["a"])
    two = inputs["cohorts"].assignments.copy()
    two.loc[two.index[:4], "question"] = "q2"
    inputs["cohorts"].assignments = two
    with pytest.raises(DatasetError, match="set 'question'"):
        build_cohort_data(inputs["features"], inputs["cohorts"], None, None)


# --- mixed models ------------------------------------------------------------------------
def test_mixed_model_equals_t_tests_on_balanced_data() -> None:
    from scipy import stats

    from breathlab.stats.mixed import fit_feature

    rng = np.random.default_rng(0)
    persons = np.repeat(np.arange(20), 2)
    group = (persons >= 10).astype(int)
    v = np.repeat(rng.normal(size=20) * 2, 2) + rng.normal(size=40) + 0.8 * group
    fit = fit_feature(v, group, persons)
    means = np.array([v[persons == i].mean() for i in range(20)])
    assert np.isclose(fit["effect"], means[10:].mean() - means[:10].mean())
    classical = stats.ttest_ind(means[10:], means[:10])
    assert np.isclose(fit["t"], classical.statistic, rtol=1e-5)
    # Satterthwaite df of a between-person effect with equal replicates: persons - 2
    assert np.isclose(fit["df"], 18, atol=1e-3) and np.isclose(
        fit["p"], classical.pvalue, rtol=1e-4
    )
    persons = np.repeat(np.arange(15), 2)
    group = np.tile([0, 1], 15)
    v = np.repeat(rng.normal(size=15) * 2, 2) + rng.normal(size=30) + 0.5 * group
    fit = fit_feature(v, group, persons)
    paired = stats.ttest_rel(v[group == 1], v[group == 0])
    assert np.isclose(fit["t"], paired.statistic, rtol=1e-5) and fit["converged"]
    assert np.isclose(fit["df"], 14, atol=1e-3) and np.isclose(fit["p"], paired.pvalue, rtol=1e-4)


def test_explain_mixed_step(tmp_path: Path) -> None:
    from breathlab.stats.steps import ExplainMixed, MixedParams

    rng = np.random.default_rng(1)
    y = alternating(60, per_person=3)
    person = np.repeat(rng.normal(size=20), 3)[:, None]
    X = np.exp(person + rng.normal(scale=0.5, size=(60, 5)))
    X[y == 1, 0] *= 3
    data, _ = model_data(X, y, per_person=3)
    table = ExplainMixed(MixedParams()).run({"data": data}, ctx(tmp_path))["table"]
    top = table.frame.iloc[0]
    assert top["feature"] == "f0" and top["q"] < 0.01
    assert 2 < top["ratio"] < 4.5  # geometric-mean ratio about 3
    assert table.facts["kind"] == "mixed" and table.facts["significant"] >= 1
    assert "60 rows of 20 persons (groups between persons)" in table.notes


def test_explain_mixed_needs_repeated_rows(tmp_path: Path) -> None:
    from breathlab.stats.steps import ExplainMixed

    rng = np.random.default_rng(2)
    data, _ = model_data(rng.lognormal(size=(20, 3)), alternating(20, 1), per_person=1)
    table = ExplainMixed().run({"data": data}, ctx(tmp_path))["table"]
    assert table.frame.empty and "explain.univariate" in table.notes
