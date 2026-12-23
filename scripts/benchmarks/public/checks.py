"""The comparisons of breathlab with published and independently computed results on
public data sets (docs/VALIDATION_PUBLIC_DATA.md).

One ``Check`` per comparison: which function, which data set, where the target comes
from and which deviation is accepted. Targets are in
``tests/fixtures/reference_public/expected.json``; both were fixed before breathlab
computed anything. ``compare.py`` runs them and writes the table, and
``tests/test_reference_public.py`` runs the same checks as tests.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
EXPECTED = REPO / "tests" / "fixtures" / "reference_public" / "expected.json"
DATA = Path(
    os.environ.get("BREATHLAB_BENCHMARKS", Path.home() / "data" / "breathlab" / "benchmarks")
)


# --- tolerances -----------------------------------------------------------------------
@dataclass(frozen=True)
class Tolerance:
    """``digits``: matching significant digits (NIST's log relative error), at least
    ``value``. ``printed``: equal after rounding to ``value`` decimals. ``relative``:
    largest relative deviation (absolute below ``floor``). ``absolute``: largest
    absolute deviation."""

    kind: str
    value: float
    floor: float = 1e-12

    def deviation(self, got: np.ndarray, want: np.ndarray) -> float:
        """The largest deviation in the unit of the tolerance (for ``digits`` the
        smallest number of matching digits)."""
        got, want = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(want, float))
        if got.shape != want.shape or np.any(np.isnan(got) != np.isnan(want)):
            return 0.0 if self.kind == "digits" else np.inf
        keep = ~np.isnan(want)
        got, want = got[keep], want[keep]
        same = got == want  # also equal infinities
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = np.where(same, 0.0, np.abs(got - want))
            scale = np.where(want == 0, 1.0, np.abs(want))
            if self.kind == "digits":
                lre = np.where(gap == 0, 15.0, -np.log10(np.maximum(gap / scale, 1e-300)))
                return float(np.clip(lre, 0, 15).min())
            if self.kind == "relative":
                gap = np.where(gap <= self.floor, 0.0, gap / scale)
        return float(np.nan_to_num(gap, nan=np.inf).max()) if len(gap) else 0.0

    def accepts(self, got: np.ndarray, want: np.ndarray) -> bool:
        size = self.deviation(got, want)
        if self.kind == "digits":
            return size >= self.value
        if self.kind == "printed":  # half a unit of the last printed digit
            return size <= 0.5 * 10.0**-self.value * (1 + 1e-9)
        return size <= self.value

    def __str__(self) -> str:
        return {
            "digits": f"at least {self.value:g} digits",
            "printed": f"equal at {self.value:g} decimals",
            "relative": f"relative {self.value:g}",
            "absolute": f"absolute {self.value:g}",
        }[self.kind]


CERTIFIED = Tolerance("digits", 6)
CLOSED = Tolerance("relative", 1e-6)  # the same closed formula
ITERATIVE = Tolerance("relative", 1e-3)  # both sides iterate to an optimum


def printed(decimals: int) -> Tolerance:
    return Tolerance("printed", decimals)


@dataclass(frozen=True)
class Check:
    id: str
    area: str
    method: str
    function: str  # what of breathlab computes it
    data: str
    origin: str  # certified | published | computed
    reference: str
    tolerance: Tolerance
    compute: Callable[[], dict[str, Any]]
    needs: tuple[str, ...]  # files below DATA; empty: the numbers are in this file


CHECKS: list[Check] = []


def check(
    id: str,
    area: str,
    method: str,
    function: str,
    data: str,
    origin: str,
    reference: str,
    tolerance: Tolerance,
    *needs: str,
) -> Callable[[Callable[[], dict[str, Any]]], Any]:
    def add(compute: Callable[[], dict[str, Any]]) -> Callable[[], dict[str, Any]]:
        CHECKS.append(
            Check(id, area, method, function, data, origin, reference, tolerance, compute, needs)
        )
        return compute

    return add


def available(item: Check) -> bool:
    return all((DATA / name).is_file() for name in item.needs)


@cache
def table(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / "r-packages" / f"{name}.csv")


def package(name: str) -> str:
    return f"r-packages/{name}.csv"


# --- NIST Statistical Reference Datasets ----------------------------------------------
NIST = "NIST StRD, certified values"
NUMBER = re.compile(r"^[\s\d.eE+-]+$")


def nist_rows(path: str) -> np.ndarray:
    """The data lines of a .dat file: "Data (lines 61 to 96)" in its head says where."""
    lines = (DATA / path).read_text(encoding="latin-1").splitlines()
    head = next(x for x in lines if re.search(r"^\s*Data\s*(\(|:\s*)lines", x))
    first, last = map(int, re.findall(r"\d+", head)[:2])
    rows = [x.split() for x in lines[first - 1 : last] if NUMBER.match(x) and x.strip()]
    return np.array(rows, dtype=float)


def anova_f(path: str) -> dict[str, Any]:
    from breathlab.stats import multivariate as mv

    rows = nist_rows(path)
    codes = np.unique(rows[:, 0], return_inverse=True)[1]
    d2 = mv.distance_matrix(rows[:, 1:2], "euclidean") ** 2
    f, r2 = mv.pseudo_f(d2, codes, int(codes.max()) + 1)
    return {"F": f, "R2": r2}


ANOVA = {
    "SiRstv": "resistivity of silicon, 5 x 5",
    "AtmWtAg": "atomic weight of silver, 2 x 24",
    "SmLs01": "simulated, 9 x 21",
    "SmLs02": "simulated, 9 x 201",
    "SmLs04": "simulated, 9 x 21, 7 constant digits",
    "SmLs05": "simulated, 9 x 201, 7 constant digits",
    "SmLs07": "simulated, 9 x 21, 13 constant digits",
    "SmLs08": "simulated, 9 x 201, 13 constant digits",
}
# SmLs03, 06, 09 hold 18009 values: their distance matrix needs 2.6 GB (not run)
for _name, _what in ANOVA.items():
    check(
        f"nist_{_name}",
        "Group differences",
        "One-way ANOVA F through PERMANOVA",
        "stats.multivariate.pseudo_f",
        f"NIST {_name} ({_what})",
        "certified",
        NIST,
        CERTIFIED,
        f"nist-anova/{_name}.dat",
    )(lambda n=_name: anova_f(f"nist-anova/{n}.dat"))


def exact_f(path: str) -> dict[str, Any]:
    """F and R² of the numbers as the computer stores them, in exact fractions: for
    1000000000000.4 the nearest double is off by up to 6e-5, which no program can undo."""
    rows = nist_rows(path)
    values = [Fraction(float(v)) for v in rows[:, 1]]
    mean = sum(values) / len(values)
    total = sum((v - mean) ** 2 for v in values)
    within, groups = Fraction(0), np.unique(rows[:, 0])
    for g in groups:
        part = [v for v, code in zip(values, rows[:, 0], strict=True) if code == g]
        centre = sum(part) / len(part)
        within += sum((v - centre) ** 2 for v in part)
    between, k = total - within, len(groups)
    f = (between / (k - 1)) / (within / (len(values) - k))
    return {"F": float(f), "R2": float(between / total)}


for _name in ("SmLs07", "SmLs08"):
    check(
        f"nist_{_name}_stored",
        "Group differences",
        "One-way ANOVA F through PERMANOVA",
        "stats.multivariate.pseudo_f",
        f"NIST {_name} as stored in double precision",
        "computed",
        "exact fractions of the stored numbers",
        CERTIFIED,
        f"nist-anova/{_name}.dat",
    )(lambda n=_name: anova_f(f"nist-anova/{n}.dat"))


# NoInt1 has no intercept: no step of breathlab fits such a model
def ols(path: str, powers: int | None = None) -> dict[str, Any]:
    """Every slope of a linear model as the "group" of the adjusted comparison, the
    other terms as covariates (no moderation): ordinary least squares."""
    from breathlab.stats.adjusted import adjusted_screen

    rows = nist_rows(path)
    y, x = rows[:, 0], rows[:, 1:]
    if powers:
        x = np.column_stack([x[:, 0] ** p for p in range(1, powers + 1)])
    out: dict[str, Any] = {"B": [], "se": []}
    for j in range(x.shape[1]):
        rest = pd.DataFrame(np.delete(x, j, axis=1)).rename(columns=str)
        try:
            result, _info = adjusted_screen(
                pd.DataFrame({"y": y}), pd.Series(x[:, j]), rest, moderate=False
            )
        except ValueError:  # refused: no value to compare
            return {key: np.full(x.shape[1], np.nan) for key in out}
        out["B"].append(float(result["effect"][0]))
        out["se"].append(float(result["se"][0]))
    return out


for _name, _powers, _what in (
    ("Norris", None, "ozone monitors, 36 rows"),
    ("Longley", None, "employment, 16 rows, 6 collinear terms"),
    ("Wampler1", 5, "polynomial of degree 5"),
    ("Pontius", 2, "load cells, polynomial of degree 2"),
    ("Filip", 10, "polynomial of degree 10, numerically hard"),
):
    check(
        f"nist_{_name}",
        "Group differences",
        "Least squares with covariates",
        "stats.adjusted.adjusted_screen",
        f"NIST {_name} ({_what})",
        "certified",
        NIST,
        CERTIFIED,
        f"nist-lls/{_name}.dat",
    )(lambda n=_name, p=_powers: ols(f"nist-lls/{n}.dat", p))


@check(
    "nist_norris_r2",
    "Prediction models",
    "R², slope and mean error of a regression",
    "ml.cv.regression_scores",
    "NIST Norris (ozone monitors, 36 rows)",
    "certified",
    NIST,
    CERTIFIED,
    "nist-lls/Norris.dat",
)
def _norris_scores() -> dict[str, Any]:
    from breathlab.ml.cv import regression_scores

    rows = nist_rows("nist-lls/Norris.dat")
    fitted = -0.262323073774029 + 1.00211681802045 * rows[:, 1]  # the certified line
    scores = regression_scores(rows[:, 0], fitted)
    n = len(rows)
    return {
        "R2": scores["r2"],
        "residual_sd": scores["rmse"] * np.sqrt(n / (n - 2)),
        "slope": scores["slope"],
    }


@check(
    "nist_lottery_rsd",
    "Quality control",
    "Relative standard deviation of QC samples",
    "qc.samples.qc_metrics",
    "NIST Lottery (218 numbers)",
    "certified",
    NIST,
    CERTIFIED,
    "nist-univ/Lottery.dat",
)
def _lottery() -> dict[str, Any]:
    from breathlab.qc.samples import qc_metrics

    values = nist_rows("nist-univ/Lottery.dat")[:, 0]
    X = pd.DataFrame({"f": np.concatenate([values, [1.0, 2.0]])})
    rows = pd.DataFrame({"sample_role": ["qc"] * len(values) + ["study"] * 2})
    metrics, _info = qc_metrics(X, rows)
    return {"rsd": float(metrics["rsd"].iloc[0])}


# --- PERMANOVA and PERMDISP -----------------------------------------------------------
VEGAN = 'R vegan adonis2, betadisper(type = "centroid")'


def permanova_of(name: str, group: str, metric: str) -> dict[str, Any]:
    from breathlab.stats import multivariate as mv

    d = table(name)
    labels = d[group].to_numpy()
    D = mv.distance_matrix(d.drop(columns=group).to_numpy(float), metric)
    codes, k = mv._codes(labels)
    f, r2 = mv.pseudo_f(D**2, codes, k)
    rng = np.random.default_rng(1)
    return {
        "F": f,
        "R2": r2,
        "disp_F": mv.permdisp(D, labels, 99, rng)["f"],
        "disp_distances": mv.centroid_distances(D, labels),
    }


for _id, _data, _group, _metric, _what in (
    ("dune_bray", "dune", "Management", "braycurtis", "dune meadow, 20 sites, 30 species"),
    ("dune_euclidean", "dune", "Management", "euclidean", "dune meadow, 20 sites, 30 species"),
    ("varespec_bray", "varespec", "grazing", "braycurtis", "lichen pastures, 24 sites"),
):
    check(
        _id,
        "Group differences",
        f"PERMANOVA and PERMDISP, {_metric}",
        "stats.multivariate",
        f"vegan {_what}",
        "computed",
        VEGAN,
        CLOSED,
        package(_data),
    )(lambda d=_data, g=_group, m=_metric: permanova_of(d, g, m))


@check(
    "dune_permutation_p",
    "Group differences",
    "PERMANOVA permutation p-value",
    "stats.multivariate.permanova",
    "vegan dune meadow, 20 sites",
    "computed",
    "R vegan adonis2, 9999 permutations",
    Tolerance("absolute", 0.003),
    package("dune"),
)
def _dune_p() -> dict[str, Any]:
    """Both p are estimates: 4 x sqrt(2 p (1 - p) / 9999) = 0.003 for p near 0.003."""
    from breathlab.stats import multivariate as mv

    d = table("dune")
    D = mv.distance_matrix(d.drop(columns="Management").to_numpy(float), "braycurtis")
    rng = np.random.default_rng(1)
    return {"p": mv.permanova(D, d["Management"].to_numpy(), 9999, rng.permutation)["p"]}


# --- AUC ------------------------------------------------------------------------------
PROC = "R pROC (DeLong)"
ASAH = "pROC aSAH (113 patients, outcome after haemorrhage)"


def asah() -> tuple[pd.DataFrame, np.ndarray]:
    d = table("aSAH")
    return d, (d["outcome"] == "Poor").to_numpy(int)


for _marker in ("s100b", "ndka", "wfns"):

    def _asah_auc(marker: str = _marker) -> dict[str, Any]:
        from breathlab.ml import evaluate as ev

        d, y = asah()
        score = d[marker].to_numpy(float)
        auc, low, high = ev.delong_ci(y, score, interval="wald")
        return {"auc": auc, "var": ev.delong_auc_variance(y, score)[1], "low": low, "high": high}

    check(
        f"asah_{_marker}",
        "Prediction models",
        "AUC with the DeLong interval",
        "ml.evaluate.delong_ci",
        f"{ASAH}, {_marker}",
        "computed",
        PROC,
        CLOSED,
        package("aSAH"),
    )(_asah_auc)

    def _asah_logit(marker: str = _marker) -> dict[str, Any]:
        from breathlab.ml import evaluate as ev

        d, y = asah()
        _auc, low, high = ev.delong_ci(y, d[marker].to_numpy(float))
        return {"low": low, "high": high}

    check(
        f"asah_{_marker}_logit",
        "Prediction models",
        "DeLong interval of the AUC on the logit scale",
        "ml.evaluate.delong_ci",
        f"{ASAH}, {_marker}",
        "computed",
        "variance from R pROC (DeLong), transformed in R",
        CLOSED,
        package("aSAH"),
    )(_asah_logit)


@check(
    "asah_paired",
    "Prediction models",
    "Comparison of two AUCs on the same persons",
    "ml.evaluate.delong_paired_test",
    f"{ASAH}, s100b and wfns",
    "computed",
    "R pROC roc.test (DeLong, paired)",
    CLOSED,
    package("aSAH"),
)
def _asah_paired() -> dict[str, Any]:
    from breathlab.ml import evaluate as ev

    d, y = asah()
    test = ev.delong_paired_test(y, d["wfns"].to_numpy(float), d["s100b"].to_numpy(float))
    return {"p": test["p"], "conf": [test["ci_low"], test["ci_high"]]}


@check(
    "iris_hand_till",
    "Prediction models",
    "AUC for several classes (Hand & Till)",
    "ml.multiclass.hand_till",
    "iris (150 flowers, 3 species), LDA leave-one-out",
    "computed",
    "R pROC multiclass.roc",
    CLOSED,
    package("iris_lda"),
)
def _iris() -> dict[str, Any]:
    from breathlab.ml.multiclass import hand_till

    d = table("iris_lda")
    codes = np.unique(d["Species"], return_inverse=True)[1]
    return {"auc": hand_till(codes, d.drop(columns="Species").to_numpy(float), 3)}


# --- mixed models ---------------------------------------------------------------------
LMER = "R lmerTest (REML, Satterthwaite)"


def mixed_effect(y: np.ndarray, X: np.ndarray, persons: np.ndarray, column: int) -> dict[str, Any]:
    from breathlab.stats import mixed

    fit = mixed.fit_mixed(y, X, persons)
    test = mixed.t_test(fit, np.eye(X.shape[1])[column])
    return {
        **{k: test[k] for k in ("effect", "se", "df", "p")},
        "var_person": fit.theta[0],
        "var_residual": fit.theta[1],
    }


def sleepstudy(drop: bool) -> dict[str, Any]:
    d = table("sleepstudy")
    if drop:
        d = d.drop(index=range(2, 180, 7))
    X = np.column_stack([np.ones(len(d)), d["Days"]])
    return mixed_effect(d["Reaction"].to_numpy(float), X, d["Subject"].to_numpy(), 1)


check(
    "sleepstudy",
    "Repeated measurements",
    "Mixed model, random intercept",
    "stats.mixed.fit_mixed, t_test",
    "lme4 sleepstudy (18 persons, 180 rows)",
    "computed",
    LMER,
    ITERATIVE,
    package("sleepstudy"),
)(lambda: sleepstudy(False))
check(
    "sleepstudy_holes",
    "Repeated measurements",
    "Mixed model, unbalanced",
    "stats.mixed.fit_mixed, t_test",
    "lme4 sleepstudy, every seventh row left out",
    "computed",
    LMER,
    ITERATIVE,
    package("sleepstudy"),
)(lambda: sleepstudy(True))
for _name, _what in (
    ("Dyestuff", "6 batches x 5"),
    ("Dyestuff2", "6 batches x 5, variance between batches 0"),
):

    def _dyestuff(name: str = _name) -> dict[str, Any]:
        d = table(name)
        return mixed_effect(
            d["Yield"].to_numpy(float), np.ones((len(d), 1)), d["Batch"].to_numpy(), 0
        )

    check(
        _name.lower(),
        "Repeated measurements",
        "Mixed model, intercept only",
        "stats.mixed.fit_mixed, t_test",
        f"lme4 {_name} ({_what})",
        "computed",
        LMER,
        ITERATIVE,
        package(_name),
    )(_dyestuff)


@check(
    "dyestuff_shifted",
    "Repeated measurements",
    "Mixed model, values far from zero",
    "stats.mixed.fit_mixed, t_test",
    "lme4 Dyestuff plus 100000 (standard error, variances and df do not change)",
    "computed",
    LMER,
    ITERATIVE,
    package("Dyestuff"),
)
def _dyestuff_shifted() -> dict[str, Any]:
    d = table("Dyestuff")
    y = d["Yield"].to_numpy(float) + 1e5
    got = mixed_effect(y, np.ones((len(d), 1)), d["Batch"].to_numpy(), 0)
    return {k: got[k] for k in ("se", "df", "var_person", "var_residual")}


def orthodont(drop: bool) -> dict[str, Any]:
    from breathlab.stats.mixed import time_course

    d = table("Orthodont")
    if drop:
        d = d.drop(index=range(3, 108, 9))
    r = time_course(
        d["distance"].to_numpy(float),
        (d["Sex"] == "Male").to_numpy(int),
        d["age"].to_numpy(),
        d["Subject"].to_numpy(),
    )
    levels = sorted(d["age"].unique())
    return {
        **{k: r[k] for k in ("F", "df1", "df2", "p")},
        "diff": [r[f"diff:{a}"] for a in levels],
        "p_time": [r[f"p:{a}"] for a in levels],
    }


check(
    "orthodont",
    "Repeated measurements",
    "Time course: group x time",
    "stats.mixed.time_course",
    "nlme Orthodont (27 children, 4 ages)",
    "computed",
    "R lmerTest contest",
    ITERATIVE,
    package("Orthodont"),
)(lambda: orthodont(False))
check(
    "orthodont_holes",
    "Repeated measurements",
    "Time course, unbalanced",
    "stats.mixed.time_course",
    "nlme Orthodont, every ninth row left out",
    "computed",
    "R lmerTest contest",
    ITERATIVE,
    package("Orthodont"),
)(lambda: orthodont(True))


# --- rank tests, tables ---------------------------------------------------------------
RSTATS = "R stats"


@check(
    "depression_shift",
    "Repeated measurements",
    "Paired Hodges-Lehmann shift",
    "stats.tests.hodges_lehmann_paired",
    "Hollander & Wolfe, depression scale (9 patients)",
    "computed",
    "R wilcox.test (exact interval)",
    CLOSED,
    package("depression"),
)
def _depression() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = table("depression")
    shift, low, high = st.hodges_lehmann_paired((d["x"] - d["y"]).to_numpy())
    return {"shift": shift, "conf": [low, high]}


@check(
    "depression_p",
    "Repeated measurements",
    "Wilcoxon signed-rank test",
    "stats.tests.within_screen",
    "Hollander & Wolfe, depression scale (9 patients)",
    "computed",
    "R wilcox.test (exact)",
    CLOSED,
    package("depression"),
)
def _depression_p() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = table("depression")
    r = st.within_screen(
        {"x": d[["x"]].set_axis(["f"], axis=1), "y": d[["y"]].set_axis(["f"], axis=1)}
    )
    return {"p": float(r["p"].iloc[0])}


PERMEABILITY = (
    np.array([0.80, 0.83, 1.89, 1.04, 1.45, 1.38, 1.91, 1.64, 0.73, 1.46]),
    np.array([1.15, 0.88, 0.90, 0.74, 1.21]),
)


@check(
    "permeability",
    "Group differences",
    "Hodges-Lehmann shift with its interval",
    "stats.tests.hodges_lehmann",
    "Hollander & Wolfe, permeability (10 and 5 values)",
    "computed",
    "R wilcox.test (exact interval)",
    CLOSED,
)
def _permeability() -> dict[str, Any]:
    from breathlab.stats import tests as st

    shift, low, high = st.hodges_lehmann(*PERMEABILITY)
    return {"shift": shift, "conf": [low, high]}


@check(
    "plant_growth",
    "Group differences",
    "Hodges-Lehmann shift with its interval",
    "stats.tests.hodges_lehmann",
    "PlantGrowth, control and treatment 2 (10 and 10 plants)",
    "computed",
    "R wilcox.test (exact interval)",
    CLOSED,
    package("PlantGrowth"),
)
def _plant_growth() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = table("PlantGrowth")
    a, b = (d.loc[d["group"] == g, "weight"].to_numpy(float) for g in ("ctrl", "trt2"))
    shift, low, high = st.hodges_lehmann(a, b)
    return {"shift": shift, "conf": [low, high]}


def ozone() -> pd.DataFrame:
    d = table("airquality")
    return d[d["Ozone"].notna()].reset_index(drop=True)


@check(
    "ozone_two",
    "Group differences",
    "Mann-Whitney U with ties",
    "stats.tests.univariate_screen",
    "airquality, ozone in May and August",
    "computed",
    "R wilcox.test(exact = FALSE)",
    CLOSED,
    package("airquality"),
)
def _ozone_two() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = ozone()
    d = d[d["Month"].isin([5, 8])].reset_index(drop=True)
    r = st.univariate_screen(d[["Ozone"]].astype(float), (d["Month"] == 5).astype(int)).iloc[0]
    n1, n0 = int((d["Month"] == 5).sum()), int((d["Month"] == 8).sum())
    return {"U": (r["cliffs_delta"] + 1) / 2 * n1 * n0, "p": r["p_mwu"]}


@check(
    "ozone_kruskal",
    "Group differences",
    "Kruskal-Wallis test",
    "stats.tests.kruskal_screen",
    "airquality, ozone in five months",
    "computed",
    "R kruskal.test",
    CLOSED,
    package("airquality"),
)
def _ozone_kruskal() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = ozone()
    r = st.kruskal_screen(d[["Ozone"]].astype(float), d["Month"].astype(str)).iloc[0]
    return {"H": r["h"], "p": r["p"], "epsilon2": r["epsilon2"]}


@check(
    "ozone_dunn",
    "Group differences",
    "Dunn's test, Holm-adjusted",
    "stats.tests.dunn_pairs",
    "airquality, ozone in five months (10 pairs)",
    "computed",
    "R dunn.test",
    CLOSED,
    package("airquality"),
)
def _ozone_dunn() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = ozone()
    r = st.dunn_pairs(d["Ozone"].to_numpy(float), d["Month"].astype(str).to_numpy())
    r = r.sort_values([c for c in r.columns if c.startswith("group")][::-1])  # order of dunn.test
    return {
        "abs_z": r["z"].abs().to_numpy(),
        "p": r["p"].to_numpy(),
        "p_holm": r["p_holm"].to_numpy(),
    }


@check(
    "rounding",
    "Repeated measurements",
    "Friedman test with Kendall's W",
    "stats.tests.within_screen",
    "Hollander & Wolfe, rounding first base (22 runners)",
    "computed",
    "R friedman.test",
    CLOSED,
    package("rounding_times"),
)
def _rounding() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = table("rounding_times").drop(columns="runner")
    r = st.within_screen({c: d[[c]].set_axis(["f"], axis=1) for c in d.columns}).iloc[0]
    return {"p": r["p"], "W": r["kendall_w"]}


@check(
    "sleep_welch",
    "Group differences",
    "Welch's t-test and Hedges' g",
    "stats.tests.parametric_screen",
    "Student's sleep data (10 and 10)",
    "computed",
    "R t.test; g by hand",
    CLOSED,
    package("sleep"),
)
def _sleep() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = table("sleep")
    r = st.parametric_screen(d[["extra"]], (d["group"] == 1).astype(int)).iloc[0]
    return {"p": r["p_welch"], "hedges_g": r["hedges_g"]}


@check(
    "ozone_spearman",
    "Associations",
    "Spearman's rho, partial Spearman",
    "stats.tests.correlation_screen",
    "airquality, ozone and temperature (111 days)",
    "computed",
    "R cor.test; partial: residuals of the ranks",
    CLOSED,
    package("airquality"),
)
def _ozone_spearman() -> dict[str, Any]:
    from breathlab.stats import tests as st

    d = table("airquality").dropna().reset_index(drop=True)
    design = np.column_stack([np.ones(len(d)), d["Wind"], d["Solar.R"]])
    r = st.correlation_screen(d[["Ozone"]], d["Temp"], design).iloc[0]
    return {k: r[k] for k in ("rho", "p", "partial_rho", "p_partial")}


@check(
    "spearman_interval",
    "Associations",
    "Interval of Spearman's rho (Bonett & Wright)",
    "stats.tests.spearman_ci",
    "example of statpsych ci.spear",
    "published",
    "statpsych, printed example (rho given with 7 digits)",
    printed(6),
)
def _spearman_interval() -> dict[str, Any]:
    from breathlab.stats import tests as st

    return {"conf": st.spearman_ci(0.8699639, 15)}


@check(
    "approval_mcnemar",
    "Prediction models",
    "McNemar's test, mid-p",
    "ml.evaluate.mcnemar_mid_p",
    "Agresti, approval ratings (1600 persons)",
    "computed",
    "R pbinom, dbinom",
    CLOSED,
)
def _approval() -> dict[str, Any]:
    from breathlab.ml import evaluate as ev

    a = np.repeat([True, True, False, False], [794, 150, 86, 570])
    b = np.repeat([True, False, True, False], [794, 150, 86, 570])
    return {"mid_p": ev.mcnemar_mid_p(a, b)[2]}


def categorical_p(counts: list[list[int]]) -> float:
    """The p-value of ``compare_groups`` for one categorical variable (columns: groups)."""
    from breathlab.stats import tests as st

    values, y = [], []
    for i, row in enumerate(counts):
        for group, n in enumerate(row):
            values += [f"level{i}"] * n
            y += [group] * n
    r = st.compare_groups(pd.DataFrame({"v": values}), pd.Series(y))
    return float(r["p"].dropna().iloc[0])


@check(
    "hair_sex",
    "Group differences",
    "Chi-squared test and Cramér's V",
    "stats.tests.compare_groups, cramers_v",
    "HairEyeColor (592 students)",
    "computed",
    "R chisq.test(correct = FALSE)",
    CLOSED,
)
def _hair() -> dict[str, Any]:
    from breathlab.stats import tests as st

    counts = [[56, 52], [143, 143], [34, 37], [46, 81]]
    return {"p": categorical_p(counts), "V": st.cramers_v(np.array(counts))}


@check(
    "convictions",
    "Group differences",
    "Fisher's exact test",
    "stats.tests.compare_groups",
    "Fisher, convictions of twins (30 persons)",
    "computed",
    "R fisher.test",
    CLOSED,
)
def _convictions() -> dict[str, Any]:
    return {"p": categorical_p([[2, 15], [10, 3]])}


@check(
    "epir_ratios",
    "Prediction models",
    "Likelihood ratios with intervals",
    "ml.evaluate.likelihood_ratio_ci",
    "epiR epi.tests (Scott et al. 2008, 1586 persons)",
    "published",
    "epiR, printed example",
    printed(2),
)
def _epir() -> dict[str, Any]:
    from breathlab.ml import evaluate as ev

    counts = {"sensitivity": (670, 744), "specificity": (640, 842)}
    ratios, conf = ev.likelihood_ratios(counts), ev.likelihood_ratio_ci(counts)
    return {
        "sensitivity": 670 / 744,
        "specificity": 640 / 842,
        "lr_positive": [ratios["lr_positive"], *conf["lr_positive"]],
    }


# --- agreement ------------------------------------------------------------------------
SHROUT = np.array(
    [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float
)


@check(
    "shrout_fleiss_printed",
    "Quality control",
    "Intraclass correlation",
    "qc.replicates.icc",
    "Shrout & Fleiss (1979), 6 targets, 4 judges",
    "published",
    "Shrout & Fleiss 1979, table 4",
    printed(2),
)
def _shrout_printed() -> dict[str, Any]:
    from breathlab.qc import replicates as rp

    v = SHROUT[:, :, None]
    return {"icc21": rp.icc(v)[0], "icc31": rp.icc(v, "consistency")[0]}


@check(
    "shrout_fleiss",
    "Quality control",
    "Intraclass correlation with its interval",
    "qc.replicates.icc, icc_ci",
    "Shrout & Fleiss (1979), 6 targets, 4 judges",
    "computed",
    "R irr icc",
    CLOSED,
)
def _shrout() -> dict[str, Any]:
    from breathlab.qc import replicates as rp

    v = SHROUT[:, :, None]
    return {
        form: [rp.icc(v, form)[0], *rp.icc_ci(v, form)[:, 0]]
        for form in ("agreement", "consistency")
    }


# --- moderated comparison with covariates ---------------------------------------------
LIMMA = "R limma lmFit, eBayes"


def adjusted_against_limma(
    X: pd.DataFrame, group: pd.Series, covariates: pd.DataFrame, step: int
) -> dict[str, Any]:
    from breathlab.stats.adjusted import adjusted_screen

    r, info = adjusted_screen(X, group, covariates)
    ordinary, _ = adjusted_screen(X, group, covariates, moderate=False)
    r, ordinary = (x.set_index("feature").loc[X.columns] for x in (r, ordinary))
    return {
        "prior_df": info["prior_df"],
        "prior_var": info["prior_var"],
        "df_total": float(r["df"].iloc[0]),
        **{k: r[k].to_numpy()[::step] for k in ("effect", "se", "t", "p")},
        "significant": int(r["significant"].sum()),
        "p_ordinary": ordinary["p"].to_numpy()[::step],
    }


@check(
    "golub",
    "Group differences",
    "Moderated t-test",
    "stats.adjusted.adjusted_screen",
    "Golub leukaemia (38 patients, 3051 genes)",
    "computed",
    LIMMA,
    CLOSED,
    package("golub"),
)
def _golub() -> dict[str, Any]:
    d = table("golub")
    return adjusted_against_limma(
        d.drop(columns="class"), d["class"], pd.DataFrame(index=d.index), 150
    )


@check(
    "golub_twelve",
    "Group differences",
    "Moderated t-test, twelve features",
    "stats.adjusted.adjusted_screen",
    "Golub leukaemia, first 12 genes",
    "computed",
    LIMMA,
    CLOSED,
    package("golub"),
)
def _golub_twelve() -> dict[str, Any]:
    from breathlab.stats.adjusted import adjusted_screen

    d = table("golub")
    X = d.drop(columns="class").iloc[:, :12]
    r, info = adjusted_screen(X, d["class"], pd.DataFrame(index=d.index))
    r = r.set_index("feature").loc[X.columns]
    return {
        "prior_df": info["prior_df"],
        "prior_var": info["prior_var"],
        "df_total": float(r["df"].iloc[0]),
        "p": r["p"].to_numpy(),
    }


@check(
    "golub_constant",
    "Group differences",
    "Moderated t-test, one constant feature",
    "stats.adjusted.adjusted_screen",
    "Golub leukaemia plus one constant column",
    "computed",
    LIMMA,
    CLOSED,
    package("golub"),
)
def _golub_constant() -> dict[str, Any]:
    from breathlab.stats.adjusted import adjusted_screen

    d = table("golub")
    X = d.drop(columns="class").assign(constant=1.0)
    _r, info = adjusted_screen(X, d["class"], pd.DataFrame(index=d.index))
    return {"prior_df": info["prior_df"], "prior_var": info["prior_var"]}


SACURINE = "sacurine (183 persons, 109 urinary metabolites)"


def sacurine() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = table("sacurine")
    return d.iloc[:, 3:].astype(float), d.iloc[:, :3]


@check(
    "sacurine_adjusted",
    "Group differences",
    "Moderated t-test with two covariates",
    "stats.adjusted.adjusted_screen",
    f"{SACURINE}: sex, adjusted for age and BMI",
    "computed",
    LIMMA,
    CLOSED,
    package("sacurine"),
)
def _sacurine_adjusted() -> dict[str, Any]:
    X, info = sacurine()
    return adjusted_against_limma(X, info["male"], info[["age", "bmi"]], 9)


@check(
    "sacurine_age",
    "Associations",
    "Spearman's rho of all features",
    "stats.tests.correlation_screen",
    f"{SACURINE}: age",
    "computed",
    "R cor.test(exact = FALSE)",
    CLOSED,
    package("sacurine"),
)
def _sacurine_age() -> dict[str, Any]:
    from breathlab.stats import tests as st

    X, info = sacurine()
    r = st.correlation_screen(X, info["age"]).set_index("feature").loc[X.columns]
    return {"rho": r["rho"].to_numpy(), "p": r["p"].to_numpy()}


@check(
    "sacurine_gender",
    "Group differences",
    "Mann-Whitney U of all features, BH-adjusted",
    "stats.tests.univariate_screen",
    f"{SACURINE}: sex",
    "computed",
    "R wilcox.test(exact = FALSE), p.adjust",
    CLOSED,
    package("sacurine"),
)
def _sacurine_gender() -> dict[str, Any]:
    from breathlab.stats import tests as st

    X, info = sacurine()
    r = st.univariate_screen(X, info["male"]).set_index("feature").loc[X.columns]
    return {
        "p": r["p_mwu"].to_numpy(),
        "q": r["q_mwu"].to_numpy(),
        "significant": int((r["q_mwu"] < 0.05).sum()),
    }


# --- models ---------------------------------------------------------------------------
for _q in ("0", "0.5", "0.9", "0.99"):

    def _khan(quantile: str = _q) -> dict[str, Any]:
        from breathlab.ml.models import NearestShrunkenCentroids

        d = table("khan")
        train = (d["part"] == "train").to_numpy()
        X, y = d.iloc[:, 2:].to_numpy(float), d["class"].to_numpy()
        fit = NearestShrunkenCentroids(threshold_quantile=float(quantile)).fit(X[train], y[train])
        prob = fit.predict_proba(X[~train])
        return {
            "delta": fit.threshold_,
            "genes": int(fit.active_.sum()),
            "errors": int((fit.predict(X[~train]) != y[~train]).sum()),
            "posterior": prob.ravel(order="F"),
        }

    check(
        f"khan_q{_q}",
        "Prediction models",
        "Nearest shrunken centroids",
        "ml.models.NearestShrunkenCentroids",
        f"Khan tumours (63 + 20 samples, 2308 genes), threshold at quantile {_q}",
        "computed",
        "R pamr",
        CLOSED,
        package("khan"),
    )(_khan)


def pls(name: str, train: Callable[[pd.DataFrame], np.ndarray]) -> dict[str, Any]:
    from breathlab.ml.cv import regression_scores
    from breathlab.ml.models import PLSRegressor

    d = table(name)
    use = train(d)
    y = d.iloc[:, 0].to_numpy(float)
    X = d.drop(columns=[d.columns[0], "train"], errors="ignore").to_numpy(float)
    fits = [PLSRegressor(k).fit(X[use], y[use]).predict(X[~use]) for k in range(1, 6)]
    return {"rmsep": [regression_scores(y[~use], p)["rmse"] for p in fits], "pred3": fits[2]}


check(
    "gasoline",
    "Prediction models",
    "PLS regression, 1 to 5 components",
    "ml.models.PLSRegressor",
    "gasoline (60 NIR spectra, octane number)",
    "computed",
    "R pls plsr(scale = TRUE)",
    CLOSED,
    package("gasoline"),
)(lambda: pls("gasoline", lambda d: np.arange(len(d)) < 50))
check(
    "yarn",
    "Prediction models",
    "PLS regression, 1 to 5 components",
    "ml.models.PLSRegressor",
    "yarn (28 NIR spectra, density)",
    "computed",
    "R pls plsr(scale = TRUE)",
    CLOSED,
    package("yarn"),
)(lambda: pls("yarn", lambda d: d["train"].to_numpy(bool)))


@check(
    "df_binary_net_benefit",
    "Prediction models",
    "Decision curve",
    "ml.evaluate.decision_curve",
    "dcurves df_binary (750 patients)",
    "computed",
    "R dcurves dca",
    CLOSED,
    package("df_binary"),
)
def _net_benefit() -> dict[str, Any]:
    from breathlab.ml import evaluate as ev

    d = table("df_binary")
    t = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35])
    r = ev.decision_curve(d["cancer"].to_numpy(), d["cancerpredmarker"].to_numpy(), t)
    return {
        "model": r["net_benefit_model"].to_numpy(),
        "all": r["net_benefit_treat_all"].to_numpy(),
    }


@check(
    "df_binary_calibration",
    "Prediction models",
    "Calibration and Brier score",
    "ml.evaluate.calibration",
    "dcurves df_binary (750 patients)",
    "computed",
    "R glm",
    ITERATIVE,
    package("df_binary"),
)
def _calibration() -> dict[str, Any]:
    from breathlab.ml import evaluate as ev

    d = table("df_binary")
    m, _curve = ev.calibration(d["cancer"].to_numpy(), d["cancerpredmarker"].to_numpy())
    return {
        "slope": m["calibration_slope"],
        "citl": m["calibration_intercept"],
        "brier": m["brier"],
    }


# --- preprocessing --------------------------------------------------------------------
def mtbls79() -> tuple[pd.DataFrame, np.ndarray]:
    d = table("mtbls79")
    first = 1 + list(d.columns).index("Class2") if "Class2" in d.columns else 1 + 4
    return d.iloc[:, first:].astype(float), (d["Class"] == "QC").to_numpy()


@check(
    "mtbls79_rsd",
    "Quality control",
    "RSD of the QC samples, missing values left out",
    "qc.samples.qc_metrics",
    "MTBLS79 (172 runs, 38 QC, 2488 features)",
    "computed",
    "R pmp filter_peaks_by_rsd (gives two decimals)",
    printed(2),
    package("mtbls79"),
)
def _mtbls79_rsd() -> dict[str, Any]:
    from breathlab.qc.samples import qc_metrics

    X, qc = mtbls79()
    rows = pd.DataFrame({"sample_role": np.where(qc, "qc", "study")})
    metrics, _info = qc_metrics(X, rows)
    rsd = metrics["rsd"]
    return {"rsd": rsd.loc[X.columns].to_numpy()[::50], "kept": int((rsd <= 30).sum())}


@check(
    "mtbls79_pqn",
    "Preprocessing",
    "Probabilistic quotient normalisation",
    "preprocess.normalise.pqn_apply",
    "MTBLS79, features without missing values",
    "computed",
    "R pmp pqn_normalisation (reference: QC samples)",
    CLOSED,
    package("mtbls79"),
)
def _mtbls79_pqn() -> dict[str, Any]:
    from breathlab.preprocess.normalise import pqn_apply

    X, qc = mtbls79()
    X = X.loc[:, X.notna().all()]
    reference = X[qc].mean().to_numpy()  # pmp's default (ref_method = "mean")
    _values, factor = pqn_apply(X.to_numpy(), reference, integral_first=False)
    return {"features": X.shape[1], "factor": factor}


@check(
    "retention_index",
    "Preprocessing",
    "Linear retention index",
    "preprocess.gcms.retention_index",
    "five alkanes, five peaks (made up)",
    "computed",
    "R MetaboCoreUtils indexRtime",
    CLOSED,
)
def _retention_index() -> dict[str, Any]:
    from breathlab.preprocess import gcms

    rt = [130, 200.5, 262, 300, 440]
    points = pd.DataFrame({"scan": range(5), "rt_s": rt, "mz": 50.0, "intensity": 1.0})
    out, _dropped = gcms.retention_index(points, [8, 9, 10, 11, 12], [120, 185, 262, 349, 441])
    return {"ri": out["ri"].to_numpy()}


RIASSIGNER = "riassigner/RECETOX-RIAssigner-6a306d8/tests/data/csv"
PEAKS = ("aplcms_aligned_peaks", "xcms_variable_metadata")


@check(
    "retention_index_published",
    "Preprocessing",
    "Linear retention index",
    "preprocess.gcms.retention_index",
    "RIAssigner: 30 alkanes, two peak tables of GC-MS runs",
    "published",
    "RIAssigner 0.6.1, expected values of its tests",
    CLOSED,
    f"{RIASSIGNER}/Alkanes_20210325.csv",
    *(f"{RIASSIGNER}/{name}.csv" for name in PEAKS),
)
def _retention_index_published() -> dict[str, Any]:
    from breathlab.preprocess import gcms

    alkanes = pd.read_csv(DATA / RIASSIGNER / "Alkanes_20210325.csv")
    out = {}
    for name in PEAKS:
        rt = np.sort(pd.read_csv(DATA / RIASSIGNER / f"{name}.csv")["rt"].to_numpy())
        points = pd.DataFrame({"scan": range(len(rt)), "rt_s": rt, "mz": 50.0, "intensity": 1.0})
        ri, _dropped = gcms.retention_index(points, alkanes["Carbon_Number"], 60 * alkanes["RT"])
        out[name] = ri["ri"].to_numpy()[::25]
    return out


@check(
    "gaschrom_baseline",
    "Preprocessing",
    "Asymmetric least squares baseline",
    "preprocess.gcms.asls",
    "ptw gaschrom (gas chromatogram, 5000 points)",
    "computed",
    "R ptw asysm",
    ITERATIVE,
    package("gaschrom"),
)
def _gaschrom_baseline() -> dict[str, Any]:
    from breathlab.preprocess import gcms

    y = table("gaschrom").iloc[:, 0].to_numpy(float)
    return {"z": gcms.asls(y, 1e7, 0.001, 50)[::100]}


@check(
    "gaschrom_align",
    "Preprocessing",
    "Alignment of two runs by parametric time warping",
    "preprocess.gcms.fit_warp",
    "ptw gaschrom, runs 1 and 16",
    "computed",
    "R ptw (correlation of the two runs before and after)",
    Tolerance("absolute", 0.02),  # the same polynomial, another scaling of the residuals
    package("gaschrom"),
)
def _gaschrom_align() -> dict[str, Any]:
    from breathlab.preprocess import gcms

    y = table("gaschrom").to_numpy(float)
    t = np.arange(len(y), dtype=float)
    first, last = y[:, 0], y[:, 15]
    warped = gcms.fit_warp((t, last), (t, first), 2)(t)
    inside = (warped >= t[0]) & (warped <= t[-1])
    moved = np.interp(warped[inside], t, last)
    return {
        "before": np.corrcoef(first, last)[0, 1],
        "after": np.corrcoef(first[inside], moved)[0, 1],
    }


# --- reading files --------------------------------------------------------------------
RAW = {
    "mzml_tof": "msdata/msdata/inst/microtofq/MM14.mzML",
    "mzml_ion_trap": "msdata/msdata/inst/iontrap/extracted.mzML",
    "mzml_fticr": "msdata/msdata/inst/fticr-mzML/ham4/HAM004_641fE_14-11-07--Exp1.extracted.mzML",
    "mzml_ce_ms": "msdata/msdata/inst/CE-MS/CEMS_10ppm.mzML",
    "andi_gcms": "pymassspec/gc01_0812_066.cdf",
    "andi_lcms_ko15": "faahko/faahKO/inst/cdf/KO/ko15.CDF",
    "andi_lcms_wt15": "faahko/faahKO/inst/cdf/WT/wt15.CDF",
}


def read_raw(name: str, reader: str) -> dict[str, Any]:
    from breathlab.io.readers.base import ReaderError, get_reader

    cls = get_reader(reader)
    assert cls is not None
    try:
        reading = cls(**({"tic_cutoff": 0.0} if reader == "mzml" else {})).read(DATA / RAW[name])
    except ReaderError:  # refused: no value to compare
        return dict.fromkeys(expected()[f"{name}_chromatogram"], np.nan)
    signal = reading.signal
    points = signal[signal["intensity"] > 0]
    mz, intensity = points["mz"].to_numpy(float), points["intensity"].to_numpy(float)
    out = {
        "points": len(points),
        "intensity": intensity.sum(),
        "weighted_mz": (mz * intensity).sum() / intensity.sum(),
        "base_peak_mz": mz[np.argmax(intensity)],
    }
    if reader == "mzml":  # empty scans are not counted there
        return out
    scans = signal.groupby("scan")
    total, times = scans["intensity"].sum().to_numpy(), scans["rt_s"].first().to_numpy()
    step = max(len(total) // 40, 1)
    seconds = [times[0], times[-1]]
    return {**out, "scans": len(total), "seconds": seconds, "scan_intensity": total[::step]}


for _name, _file in RAW.items():
    for _reader in ("gcms_mzml", "mzml") if _name.startswith("mzml") else ("andi_ms",):
        check(
            f"{_name}_{'spectra' if _reader == 'mzml' else 'chromatogram'}",
            "Reading files",
            {
                "gcms_mzml": "mzML, chromatogram",
                "mzml": "mzML, spectra",
                "andi_ms": "ANDI-MS netCDF",
            }[_reader],
            f"io.readers, {_reader}",
            {"msdata": "msdata", "faahko": "faahKO", "pymassspec": "PyMassSpec"}[
                _file.split("/")[0]
            ]
            + f" {Path(_file).name}",
            "computed",
            "own decoding of the file (reference_readers.py)",
            CLOSED,
            _file,
        )(partial(read_raw, _name, _reader))


@check(
    "andi_gcms_documented",
    "Reading files",
    "ANDI-MS netCDF",
    "io.readers, andi_ms",
    "PyMassSpec gc01_0812_066.cdf",
    "published",
    "PyMassSpec documentation, Reading ANDI GC-MS data",
    printed(3),
    RAW["andi_gcms"],
)
def _andi_documented() -> dict[str, Any]:
    from breathlab.io.readers.base import get_reader

    cls = get_reader("andi_ms")
    assert cls is not None
    signal = cls().read(DATA / RAW["andi_gcms"]).signal
    scans, first = signal.groupby("scan"), signal[signal["scan"] == signal["scan"].min()]
    seconds, points = scans["rt_s"].first().to_numpy(), scans.size().to_numpy()
    return {
        "scans": len(seconds),
        "first_times": seconds[:10],
        "last_time": seconds[-1],
        "time_step_min_max": [np.diff(seconds).mean(), signal["mz"].min(), signal["mz"].max()],
        "first_scan_mz": first["mz"][:10],
        "first_scan_intensity": first["intensity"][:10],
        "first_scan_last_mz": first["mz"].max(),
        "points_per_scan": [np.rint(points.mean()), np.rint(np.median(points))],  # as printed
    }


# --- features of raw files ------------------------------------------------------------
@cache
def gcms_run() -> pd.DataFrame:
    """Nominal mass traces of 600 to 1800 s and m/z 50 to 200."""
    from breathlab.io.readers.base import get_reader
    from breathlab.preprocess import gcms

    cls = get_reader("andi_ms")
    assert cls is not None
    signal = cls().read(DATA / RAW["andi_gcms"]).signal
    return gcms.bin_mz(gcms.crop(signal, 600, 1800, 50, 200), "nominal", None)


@check(
    "gcms_grid",
    "Preprocessing",
    "GC-MS areas per time cell and nominal mass",
    "preprocess.gcms.crop, bin_mz, grid_areas",
    "PyMassSpec gc01_0812_066.cdf",
    "computed",
    "own computation from the definition (reference_readers.py)",
    CLOSED,
    RAW["andi_gcms"],
)
def _gcms_grid() -> dict[str, Any]:
    from breathlab.preprocess import gcms

    edges = 600 + 60.0 * np.arange(21)
    cells = gcms.grid_areas(gcms_run(), "rt_s", edges, np.array([73.0, 91.0, 105.0, 147.0]))
    return {"cells": cells.ravel(), "whole_trace": cells.sum(axis=0)}


@check(
    "gcms_targeted",
    "Preprocessing",
    "GC-MS areas of target windows",
    "preprocess.gcms.crop, bin_mz, target_areas",
    "PyMassSpec gc01_0812_066.cdf",
    "computed",
    "own computation from the definition (reference_readers.py)",
    CLOSED,
    RAW["andi_gcms"],
)
def _gcms_targeted() -> dict[str, Any]:
    from breathlab.preprocess import gcms

    ion, centre, half = np.array([[73, 900, 15], [91, 1200, 10], [147, 1500, 30]], float).T
    return {"windows": gcms.target_areas(gcms_run(), "rt_s", ion, centre, half)}


@check(
    "ms_profile",
    "Preprocessing",
    "MS bins: scan normalisation, mean of the window minus background",
    "preprocess.ms.features (scan_normalise, bin_peaks, region_means, subtract_background)",
    "msdata MM14.mzML",
    "computed",
    "own computation from the definition (reference_readers.py)",
    CLOSED,
    RAW["mzml_tof"],
)
def _ms_profile() -> dict[str, Any]:
    from breathlab.io.readers.base import get_reader
    from breathlab.preprocess.ms import features as ms

    cls = get_reader("mzml")
    assert cls is not None
    peaks = cls(tic_cutoff=0.0).read(DATA / RAW["mzml_tof"]).signal
    peaks = peaks.drop(columns="intensity_norm")
    window = {"start_scan": 40, "end_scan": 99, "background_start": 0, "background_end": 30}
    values = ms.run_features(peaks, window, ms.FeatureParams(bin_width=0.1)).sort_index()
    return {
        "bins": len(values),
        "above_background": (values > 0).sum(),
        "sum": values.sum(),
        "bin": values.index.to_numpy(float)[::100],
        "value": values.to_numpy(float)[::100],
    }


# --- stability of a selection ---------------------------------------------------------
@check(
    "stability",
    "Prediction models",
    "Stability of the selected features",
    "stats.tests.selection_stability",
    "12 selections of 40 features (random)",
    "computed",
    "R stabm stabilityNogueira",
    CLOSED,
)
def _stability() -> dict[str, Any]:
    from breathlab.stats import tests as st

    Z = np.zeros((12, 40))
    for i, chosen in enumerate(expected()["stability_input"]["selections"]):
        Z[i, np.asarray(chosen) - 1] = 1
    result = st.selection_stability(Z)
    return {"phi": result["stability"]}


@cache
def expected() -> dict[str, Any]:
    import json

    content: dict[str, Any] = json.loads(EXPECTED.read_text(encoding="utf-8"))["targets"]
    return content
