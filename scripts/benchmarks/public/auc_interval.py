"""How often does the 95 % DeLong interval of the AUC miss the true value?

    uv run python scripts/benchmarks/public/auc_interval.py

Follows up the one simulation of ``simulate.py`` outside its limits: groups of 15 to 250
persons, true AUC 0.7 to 0.9, normally distributed scores. For comparison the same
variance on the logit scale (the interval is computed for log(AUC / (1 - AUC)) and
transformed back). Writes ``results/auc_interval.csv`` (docs/VALIDATION_PUBLIC_DATA.md).
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks

from breathlab.ml.evaluate import delong_auc_variance, delong_ci

SIZES, AUCS = (15, 20, 40, 100, 250), (0.7, 0.8, 0.9)
PARTS, REPETITIONS = 4, 5000  # 20 000 data sets per row


def one(job: tuple[int, float, int]) -> tuple[int, float, int, int]:
    """Number of data sets whose interval misses the true AUC: DeLong, logit scale."""
    n, auc, part = job
    rng = np.random.default_rng([20261224, n, round(auc * 100), part])
    cases = rng.normal(norm.ppf(auc) * np.sqrt(2), 1, (REPETITIONS, n))
    controls = rng.normal(0, 1, (REPETITIONS, n))
    y, z = np.repeat([1, 0], n), norm.ppf(0.975)
    plain = scaled = 0
    for a, b in zip(cases, controls, strict=True):
        score = np.r_[a, b]
        _, low, high = delong_ci(y, score)
        plain += not low <= auc <= high
        estimate, variance = delong_auc_variance(y, score)
        if estimate < 1:  # perfect separation: no logit, the interval has to be open to 1
            half = z * np.sqrt(variance) / (estimate * (1 - estimate))
            scaled += not abs(logit(estimate) - logit(auc)) <= half
    return n, auc, plain, scaled


def main() -> int:
    jobs = [(n, auc, part) for n in SIZES for auc in AUCS for part in range(PARTS)]
    with ProcessPoolExecutor(7) as pool:
        rows = pd.DataFrame(pool.map(one, jobs), columns=["persons", "auc", "delong", "logit"])
    table = rows.groupby(["persons", "auc"], as_index=False).sum()
    table[["delong", "logit"]] /= PARTS * REPETITIONS
    target = checks.DATA / "results" / "auc_interval.csv"
    table.to_csv(target, index=False)
    print(table.to_string(index=False), f"\n{target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
