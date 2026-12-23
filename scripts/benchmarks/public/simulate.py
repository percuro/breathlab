"""Do the tests of breathlab keep their error rate, and do the intervals cover?

    uv run python scripts/benchmarks/public/simulate.py

A formula can be computed exactly and still be the wrong one for the data. Here the truth
is known because the data are drawn: without an effect a test at 5 % may reject in 5 % of
the repetitions, and a 95 % interval has to contain the true value in 95 %. The rules were
fixed before the first run:

- ``level``: the observed rate is compatible with a true rate between 4.5 % and 5.5 %
  (the strict criterion of Bradley 1978, 10.1111/j.2044-8317.1978.tb00581.x) - the limits
  are widened by the 99.9 % range of the simulation error.
- ``at most``: rank and permutation tests on few persons can only be conservative; the
  upper limit alone counts.
- ``chance``: a cross-validated AUC on labels without information is 0.5; the mean over
  the repetitions lies within 3.29 standard errors, plus 0.01.

- ``leak``: the counter-check; with a leak built in on purpose the AUC has to rise above
  0.7, otherwise the check above could not notice one.

The whole procedure is also run on real data (UCI sonar) with exchanged labels.
"""

from __future__ import annotations

import os
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks

SEED = 20261223
CHUNKS = 16
Z = 3.29  # 99.9 % of a normal distribution

# kind, method, function, setting, repetitions, simulation(rng, repetitions) -> values
Simulation = tuple[str, str, str, str, int, Callable[[np.random.Generator, int], Any]]
SIMULATIONS: list[Simulation] = []


def simulation(kind: str, method: str, function: str, setting: str, repetitions: int) -> Any:
    def add(f: Callable[[np.random.Generator, int], Any]) -> Any:
        SIMULATIONS.append((kind, method, function, setting, repetitions, f))
        return f

    return add


def table(values: np.ndarray) -> pd.DataFrame:
    """Rows = persons, columns = independent repetitions, all positive values."""
    return pd.DataFrame(values, columns=[f"r{i}" for i in range(values.shape[1])])


def groups(n0: int, n1: int) -> pd.Series:
    return pd.Series(np.r_[np.zeros(n0, int), np.ones(n1, int)])


def rejected(p: Any) -> np.ndarray:
    return np.asarray(p, float) <= 0.05


# --- error rate without an effect ---------------------------------------------------------
@simulation("at most", "Mann-Whitney U", "univariate_screen", "12 and 20 persons", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    X = table(rng.lognormal(size=(32, m)))
    return rejected(tests.univariate_screen(X, groups(12, 20), detection=False)["p_mwu"])


@simulation("level", "Welch's t-test", "parametric_screen", "15 and 30 persons, SD 3 : 1", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    X = table(rng.normal(size=(45, m)) * np.r_[np.full(15, 3.0), np.ones(30)][:, None])
    return rejected(tests.parametric_screen(X, groups(15, 30))["p_welch"])


@simulation("at most", "Kruskal-Wallis", "kruskal_screen", "4 groups of 10", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    labels = pd.Series(np.repeat(list("abcd"), 10))
    return rejected(tests.kruskal_screen(table(rng.normal(size=(40, m))), labels)["p"])


@simulation("at most", "paired Wilcoxon", "within_screen", "15 persons", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    person = rng.normal(size=(15, m))
    blocks = {c: table(person + rng.normal(size=(15, m))) for c in ("a", "b")}
    return rejected(tests.within_screen(blocks)["p"])


@simulation("at most", "Friedman", "within_screen", "15 persons, 3 conditions", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    person = rng.normal(size=(15, m))
    blocks = {c: table(person + rng.normal(size=(15, m))) for c in ("a", "b", "c")}
    return rejected(tests.within_screen(blocks)["p"])


@simulation("level", "Spearman correlation", "correlation_screen", "30 persons", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    value = pd.Series(rng.normal(size=30))
    return rejected(tests.correlation_screen(table(rng.normal(size=(30, m))), value)["p"])


@simulation("level", "partial Spearman correlation", "correlation_screen",
            "30 persons, a covariate behind both variables", 10000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    # one covariate per call: many calls, so that its draw does not decide
    out = []
    for _i in range(25):
        c = rng.normal(size=30)
        X = table(rng.normal(size=(30, m // 25)) + c[:, None])
        design = np.column_stack([np.ones(30), pd.Series(c).rank()])
        value = pd.Series(c + rng.normal(size=30))
        out.append(rejected(tests.correlation_screen(X, value, design)["p_partial"]))
    return np.concatenate(out)


@simulation("level", "moderated t-test with a covariate", "adjusted_screen",
            "8 and 8 persons, variances drawn per feature", 10000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import adjusted

    sd = np.sqrt(4 / rng.chisquare(4, size=m))
    age = rng.normal(size=16)
    X = table(rng.normal(size=(16, m)) * sd + 0.5 * age[:, None])
    screen, _info = adjusted.adjusted_screen(X, groups(8, 8), pd.DataFrame({"age": age}))
    return rejected(screen["p"])


@simulation("level", "mixed model, two groups", "mixed_screen",
            "10 and 10 persons, 1 to 4 measurements each", 3000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import mixed

    who = np.repeat(np.arange(20), np.tile([1, 2, 3, 4], 5))
    X = table(rng.normal(size=(20, m))[who] + rng.normal(size=(len(who), m)))
    return rejected(mixed.mixed_screen(X, (who >= 10).astype(int), who)["p"])


@simulation("level", "mixed model, group x time", "time_screen",
            "10 and 10 persons, 4 time points, 10 % missing", 3000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import mixed

    who, time = np.repeat(np.arange(20), 4), np.tile(np.array(list("abcd")), 20)
    keep = np.sort(rng.permutation(80)[:72])
    X = table((rng.normal(size=(20, m))[who] + rng.normal(size=(80, m)))[keep])
    return rejected(mixed.time_screen(X, (who >= 10).astype(int)[keep], time[keep], who[keep])["p"])


@simulation("level", "PERMANOVA", "permanova", "12 and 12 persons, 99 permutations", 4000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import multivariate

    labels = groups(12, 12).to_numpy()
    return [rejected(multivariate.permanova(
        multivariate.distance_matrix(rng.normal(size=(24, 5)), "euclidean"), labels, 99,
        rng.permutation)["p"]) for _i in range(m)]  # fmt: skip


@simulation("level", "PERMDISP", "permdisp", "20 and 20 persons, 99 permutations", 4000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import multivariate

    labels = groups(20, 20).to_numpy()
    return [rejected(multivariate.permdisp(
        multivariate.distance_matrix(rng.normal(size=(40, 5)), "euclidean"), labels, 99,
        rng)["p"]) for _i in range(m)]  # fmt: skip


@simulation("level", "paired DeLong test", "delong_paired_test",
            "50 and 50 persons, two equally good scores", 10000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.ml import evaluate

    y = groups(50, 50).to_numpy()
    out = []
    for _i in range(m):
        shared = rng.normal(size=100) + y
        a, b = shared + rng.normal(size=100), shared + rng.normal(size=100)
        out.append(rejected(evaluate.delong_paired_test(y, a, b)["p"]))
    return out


@simulation("level", "McNemar mid-p", "mcnemar_mid_p", "100 persons, 40 % discordant", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.ml import evaluate

    a, b = rng.random((m, 100)) < 0.72, rng.random((m, 100)) < 0.72
    return [rejected(evaluate.mcnemar_mid_p(x, z)[2]) for x, z in zip(a, b, strict=True)]


# --- coverage: the value is True when the interval misses the truth -------------------------
def missed(low: Any, high: Any, truth: float) -> np.ndarray:
    return ~((np.asarray(low, float) <= truth) & (truth <= np.asarray(high, float)))


def shift_for(auc: float) -> float:
    from scipy import stats

    return float(np.sqrt(2) * stats.norm.ppf(auc))


@simulation("level", "DeLong interval of the AUC", "delong_ci", "40 and 40 persons, AUC 0.8", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.ml import evaluate

    y = groups(40, 40).to_numpy()
    out = []
    for _i in range(m):
        _auc, low, high = evaluate.delong_ci(y, rng.normal(size=80) + shift_for(0.8) * y)
        out.append(missed(low, high, 0.8))
    return out


def fast_auc(y: np.ndarray, score: np.ndarray) -> float:
    ranks = np.empty(len(y))
    ranks[np.argsort(score)] = np.arange(1, len(y) + 1)
    # rows drawn twice are ties: mean rank
    _values, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, ranks) / counts)[inverse]
    n1 = int(y.sum())
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


@simulation("level", "person bootstrap interval of the AUC", "subject_bootstrap_ci",
            "40 and 40 persons with 2 rows each, AUC 0.8, 400 resamples", 4000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.ml import evaluate

    who = np.repeat(np.arange(80), 2)
    y = (who >= 40).astype(int)
    out = []
    for i in range(m):  # person and row share the variance 1 of a score
        score = np.sqrt(0.5) * (rng.normal(size=80)[who] + rng.normal(size=160))
        score = score + shift_for(0.8) * y
        low, high, _n = evaluate.subject_bootstrap_ci(
            lambda idx, s=score: fast_auc(y[idx], s[idx]), y, who, 400, i
        )
        out.append(missed(low, high, 0.8))
    return out


@simulation("level", "Hodges-Lehmann interval", "hodges_lehmann", "10 and 10 persons", 40000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    return [missed(*tests.hodges_lehmann(rng.normal(size=10) + 1, rng.normal(size=10))[1:], 1.0)
            for _i in range(m)]  # fmt: skip


@simulation("level", "Hodges-Lehmann interval", "hodges_lehmann", "5 and 5 persons", 40000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    return [missed(*tests.hodges_lehmann(rng.normal(size=5) + 1, rng.normal(size=5))[1:], 1.0)
            for _i in range(m)]  # fmt: skip


@simulation("level", "Hodges-Lehmann interval, paired", "hodges_lehmann_paired",
            "12 persons", 40000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    return [missed(*tests.hodges_lehmann_paired(rng.normal(size=12) + 1)[1:], 1.0)
            for _i in range(m)]  # fmt: skip


@simulation("level", "interval of Hedges' g", "hedges_g", "15 and 25 persons, d = 0.8", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.stats import tests

    return [missed(*tests.hedges_g(rng.normal(size=15) + 0.8, rng.normal(size=25))[1:], 0.8)
            for _i in range(m)]  # fmt: skip


@simulation("level", "interval of Spearman's rho", "spearman_ci",
            "40 persons, rho = 0.58", 10000)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from scipy import stats

    from breathlab.stats import tests

    r = 0.6
    truth = 6 / np.pi * np.arcsin(r / 2)
    out = []
    for _i in range(m):
        x = rng.normal(size=40)
        y = r * x + np.sqrt(1 - r**2) * rng.normal(size=40)
        out.append(missed(*tests.spearman_ci(float(stats.spearmanr(x, y)[0]), 40), truth))
    return out


@simulation(
    "level", "interval of the ICC, consistency", "icc_ci", "20 persons, 3 replicates", 10000
)
def _(rng: np.random.Generator, m: int) -> Any:
    return replicates(rng, m, "consistency", 0.0)


@simulation("level", "interval of the ICC, agreement", "icc_ci", "20 persons, 3 replicates", 10000)
def _(rng: np.random.Generator, m: int) -> Any:
    return replicates(rng, m, "agreement", 0.3)


def replicates(rng: np.random.Generator, m: int, form: str, sd_replicate: float) -> np.ndarray:
    """Persons with variance 1, rest 0.5; the replicates' own shift is a random effect."""
    from breathlab.qc import replicates as qc

    values = rng.normal(size=(20, 1, m)) + np.sqrt(0.5) * rng.normal(size=(20, 3, m))
    values = values + sd_replicate * rng.normal(size=(1, 3, m))
    low, high = np.asarray(qc.icc_ci(values, form))
    return missed(low, high, 1 / (1.5 + sd_replicate**2))


# --- the whole procedure on labels without information ----------------------------------------
def fold_auc(X: np.ndarray, y: np.ndarray, who: np.ndarray, model: str, **more: Any) -> float:
    from breathlab.ml import cv, steps

    step = (
        steps.ModelNSC(steps.NSCParams()) if model == "nsc" else steps.ModelLDA(steps.GridParams())
    )
    settings = cv.CVSettings(outer_k=5, outer_repeats=1, inner_k=5, seed=1, **more)
    folds = cv.nested_cv(X, y, who, [(model, step)], settings)
    return float(np.mean([f["auc"] for f in folds]))


@simulation("chance", "nested cross-validation, sonar with exchanged labels", "nested_cv",
            "208 objects, 60 features, discriminant analysis", 240)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    d = pd.read_csv(checks.DATA / "uci-sonar" / "sonar.all-data", header=None)
    X, y = d.iloc[:, :60].to_numpy(float), (d[60] == "M").to_numpy(int)
    return [fold_auc(X, rng.permutation(y), np.arange(208), "lda") for _i in range(m)]


@simulation("chance", "feature selection inside the folds", "nested_cv, model.nsc",
            "40 persons, 2000 features of noise", 160)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    return [fold_auc(rng.normal(size=(40, 2000)), rng.permutation(groups(20, 20).to_numpy()),
                     np.arange(40), "nsc") for _i in range(m)]  # fmt: skip


@simulation("chance", "replicates of a person stay on one side of the split", "nested_cv",
            "40 persons with 4 nearly equal rows, labels without information", 240)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    who, out = np.repeat(np.arange(40), 4), []
    for _i in range(m):
        X = rng.normal(size=(40, 30))[who] + 0.1 * rng.normal(size=(160, 30))
        out.append(fold_auc(X, rng.permutation(groups(20, 20).to_numpy())[who], who, "lda"))
    return out


@simulation("level", "permutation test of the whole procedure", "permutation_test",
            "60 sonar objects, exchanged labels, 19 permutations", 320)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    from breathlab.ml import cv, evaluate, steps

    d = pd.read_csv(checks.DATA / "uci-sonar" / "sonar.all-data", header=None)
    settings = cv.CVSettings(outer_k=3, outer_repeats=1, inner_k=3, seed=1)
    children = [("lda", steps.ModelLDA(steps.GridParams()))]
    out = []
    for i in range(m):
        rows = rng.permutation(208)[:60]
        X, who = d.iloc[rows, :60:6].to_numpy(float), np.arange(60)
        y = rng.permutation(groups(30, 30).to_numpy())
        folds = cv.nested_cv(X, y, who, children, settings)
        result = cv.CVResult(
            [str(k) for k in who],
            y,
            who,
            [str(k) for k in range(X.shape[1])],
            folds,
            settings,
            children,
            "lda",
            True,
            True,
            "c",
            "independent",
        )
        p = evaluate.permutation_test(X, result, n_permutations=19, seed=i)["p_value"]
        out.append(rejected(p))
    return out  # fmt: skip


# --- counter-checks: a leak built in on purpose has to show ------------------------------------
@simulation("leak", "rows of a person declared as different persons", "nested_cv",
            "as above, without the grouping", 80)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    who, out = np.repeat(np.arange(40), 4), []
    for _i in range(m):
        X = rng.normal(size=(40, 30))[who] + 0.1 * rng.normal(size=(160, 30))
        y = rng.permutation(groups(20, 20).to_numpy())[who]
        out.append(fold_auc(X, y, np.arange(160), "lda"))
    return out


@simulation("leak", "features chosen with all labels before the split", "nested_cv",
            "40 persons, the best 20 of 2000 features of noise", 80)  # fmt: skip
def _(rng: np.random.Generator, m: int) -> Any:
    out = []
    for _i in range(m):
        X, y = rng.normal(size=(40, 2000)), rng.permutation(groups(20, 20).to_numpy())
        best = np.argsort(-np.abs(X[y == 1].mean(0) - X[y == 0].mean(0)))[:20]
        out.append(fold_auc(X[:, best], y, np.arange(40), "lda"))
    return out


# --- running ------------------------------------------------------------------------------------
def chunk(number: int, part: int) -> np.ndarray:
    warnings.filterwarnings("ignore")
    *_rest, repetitions, f = SIMULATIONS[number]
    rng = np.random.default_rng([SEED, number, part])
    return np.asarray(f(rng, repetitions // CHUNKS), float).ravel()


def verdict(kind: str, values: np.ndarray) -> tuple[float, float, float, bool]:
    n, rate = len(values), float(values.mean())
    if kind == "chance":
        half = 0.01 + Z * float(values.std(ddof=1)) / np.sqrt(n)
        return rate, 0.5 - half, 0.5 + half, abs(rate - 0.5) <= half
    if kind == "leak":
        return rate, 0.7, 1.0, rate >= 0.7
    low, high = (p + s * Z * np.sqrt(p * (1 - p) / n) for p, s in ((0.045, -1), (0.055, 1)))
    low = 0.0 if kind == "at most" else max(low, 0.0)
    return rate, low, high, low <= rate <= high


def main() -> int:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per worker
        os.environ[key] = "1"
    tasks = [(i, c) for i in range(len(SIMULATIONS)) for c in range(CHUNKS)]
    tasks.sort(key=lambda t: t[0] < len(SIMULATIONS) - 6)  # the slow ones first
    done = Parallel(n_jobs=8, batch_size=1)(delayed(chunk)(*t) for t in tasks)
    rows = []
    for i, (kind, method, function, setting, _n, _f) in enumerate(SIMULATIONS):
        values = np.concatenate([v for (k, _c), v in zip(tasks, done, strict=True) if k == i])
        rate, low, high, ok = verdict(kind, values)
        rows.append({"method": method, "function": function, "setting": setting, "rule": kind,
                     "repetitions": len(values), "observed": rate, "low": low, "high": high,
                     "agrees": ok})  # fmt: skip
        print(f"{'ok ' if ok else 'NO '} {method} ({setting}): {rate:.4f} "
              f"[{low:.4f}, {high:.4f}], {len(values)} repetitions")  # fmt: skip
    path = checks.DATA / "results" / "simulations.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"{sum(r['agrees'] for r in rows)} of {len(rows)} as expected, table in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
