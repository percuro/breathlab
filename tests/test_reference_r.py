"""breathlab against R reference implementations (dev log M24 B). The R numbers were
computed once in the container of scripts/reference_r/ (R 4.4.2, versions in the JSON)
from the synthetic inputs in tests/fixtures/reference_r/; these tests need no R."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "reference_r"
R = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
EXACT = 1e-9  # the same computation: equal up to floating-point rounding
NUMERIC = 1e-4  # Satterthwaite df: both sides use numerical derivatives (relative)
REML = 1e-6  # both sides find the REML optimum numerically (relative, estimates and SE)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / f"{name}.csv")


def test_versions_of_the_reference_are_recorded() -> None:
    assert R["versions"]["R"].startswith("R version 4.4.2")
    assert set(R["versions"]["packages"]) == {"pROC", "lme4", "lmerTest", "vegan", "irr"}


def test_delong_variance_interval_and_paired_test_as_proc() -> None:
    from breathlab.ml import evaluate as ev

    d = read("roc")
    y = d["y"].to_numpy()
    for column, key in (("score_a", "a"), ("score_b", "b")):
        auc, var = ev.delong_auc_variance(y, d[column].to_numpy())
        assert auc == pytest.approx(R["roc"][f"auc_{key}"], abs=EXACT)
        assert var == pytest.approx(R["roc"][f"var_{key}"], rel=EXACT)
    _auc, low, high = ev.delong_ci(y, d["score_a"].to_numpy(), interval="wald")
    assert [low, high] == pytest.approx(R["roc"]["ci_a"], rel=EXACT)
    for column, key in (("score_a", "ci_a_logit"), ("score_b", "ci_b_logit")):
        _auc, low, high = ev.delong_ci(y, d[column].to_numpy())
        assert [low, high] == pytest.approx(R["roc"][key], rel=EXACT)
    test = ev.delong_paired_test(y, d["score_a"].to_numpy(), d["score_b"].to_numpy())
    assert test["p"] == pytest.approx(R["roc"]["paired_p"], rel=EXACT)
    # breathlab reports b - a, pROC a - b
    assert [-test["ci_high"], -test["ci_low"]] == pytest.approx(R["roc"]["paired_ci"], rel=EXACT)


def test_satterthwaite_in_an_unbalanced_design_as_lmertest() -> None:
    from breathlab.stats import mixed

    m = read("mixed")
    X = np.column_stack([np.ones(len(m)), m["group"], m["condition"]])
    fit = mixed.fit_mixed(m["y"].to_numpy(), X, m["person"].to_numpy())
    assert fit.theta == pytest.approx(
        [R["mixed"]["var_person"], R["mixed"]["var_residual"]], rel=10 * REML
    )
    for i in range(3):
        result = mixed.t_test(fit, np.eye(3)[i])
        assert result["effect"] == pytest.approx(R["mixed"]["estimate"][i], rel=REML)
        assert result["se"] == pytest.approx(R["mixed"]["se"][i], rel=REML)
        assert result["df"] == pytest.approx(R["mixed"]["df"][i], rel=NUMERIC)
        assert result["p"] == pytest.approx(R["mixed"]["p"][i], rel=1e-3, abs=1e-12)
    joint = mixed.f_test(fit, np.eye(3)[1:])
    assert joint["F"] == pytest.approx(R["mixed"]["joint_F"], rel=REML)
    assert joint["df2"] == pytest.approx(R["mixed"]["joint_df2"], rel=NUMERIC)
    assert joint["p"] == pytest.approx(R["mixed"]["joint_p"], rel=1e-4)


@pytest.mark.parametrize(("metric", "key"), [("euclidean", "euclidean"), ("braycurtis", "bray")])
def test_permanova_and_permdisp_as_vegan(metric: str, key: str) -> None:
    from breathlab.stats import multivariate as mv

    x = read("multivariate")
    labels = x["group"].to_numpy()
    D = mv.distance_matrix(x.drop(columns="group").to_numpy(), metric)
    codes, k = mv._codes(labels)
    f, r2 = mv.pseudo_f(D**2, codes, k)
    assert f == pytest.approx(R["multivariate"][key]["pseudo_f"], rel=EXACT)
    assert r2 == pytest.approx(R["multivariate"][key]["r2"], rel=EXACT)
    z = mv.centroid_distances(D, labels)
    assert z == pytest.approx(R["multivariate"][key]["distances"], rel=1e-9)
    assert mv._anova_f(z, codes, k) == pytest.approx(R["multivariate"][key]["permdisp_f"], rel=1e-9)


@pytest.mark.parametrize("form", ["agreement", "consistency"])
def test_icc_and_interval_as_irr(form: str) -> None:
    from breathlab.qc import replicates

    values = read("icc").to_numpy()[:, :, None]
    value = replicates.icc(values, form)[0]
    low, high = replicates.icc_ci(values, form)[:, 0]
    assert [value, low, high] == pytest.approx(R["icc"][form], rel=EXACT)


def test_hodges_lehmann_as_wilcox_test() -> None:
    """Without ties the order-statistic interval of breathlab equals R's exact one."""
    from breathlab.stats import tests

    s = read("shifts")
    a, b, d = (s[c].dropna().to_numpy() for c in ("a", "b", "d"))
    assert list(tests.hodges_lehmann(a, b)) == pytest.approx(
        R["hodges_lehmann"]["two_exact"], abs=1e-12
    )
    assert list(tests.hodges_lehmann_paired(d)) == pytest.approx(
        R["hodges_lehmann"]["paired_exact"], abs=1e-12
    )


def test_calibration_intercept_and_slope_as_glm() -> None:
    from breathlab.ml import evaluate as ev

    c = read("calibration")
    fit = ev.recalibration(c["y"].to_numpy(), c["prob"].to_numpy())
    for key in ("citl", "intercept", "slope"):
        assert fit[key] == pytest.approx(R["calibration"][key], rel=1e-7)
