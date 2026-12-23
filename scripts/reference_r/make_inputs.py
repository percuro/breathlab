"""Synthetic inputs of the R reference values (dev log M24 B), written to
tests/fixtures/reference_r/. Deterministic (fixed seeds); no real data.

    uv run python scripts/reference_r/make_inputs.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "reference_r"


def roc(rng: np.random.Generator) -> pd.DataFrame:
    """Two scores on the same 60 rows (25 cases); score_a has ties."""
    y = np.r_[np.ones(25), np.zeros(35)].astype(int)
    latent = rng.normal(size=60) + 1.0 * y
    score_a = np.round(latent + rng.normal(0, 0.6, 60), 1)  # rounding gives ties
    score_b = latent + rng.normal(0, 0.9, 60)
    return pd.DataFrame({"y": y, "score_a": score_a, "score_b": score_b})


def mixed(rng: np.random.Generator) -> pd.DataFrame:
    """Unbalanced repeated measurements: 14 persons with 1-4 replicates; a group between
    persons and a condition that varies within persons (not every person has both)."""
    rows = []
    for person in range(14):
        group = person % 2
        effect = rng.normal(0, 1.0)
        for _rep in range(int(rng.integers(1, 5))):
            condition = int(rng.integers(0, 2))
            value = 10 + 0.8 * group + 0.5 * condition + effect + rng.normal(0, 0.7)
            rows.append(
                {"person": f"p{person}", "group": group, "condition": condition, "y": value}
            )
    return pd.DataFrame(rows)


def multivariate(rng: np.random.Generator) -> pd.DataFrame:
    """30 samples x 5 positive features in 3 groups (one with a larger spread)."""
    groups = np.repeat(["a", "b", "c"], 10)
    X = rng.gamma(2.0, 1.0, size=(30, 5))
    X[groups == "b"] *= 1.4
    X[groups == "c"] *= rng.gamma(2.0, 0.7, size=(10, 1))
    frame = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    frame.insert(0, "group", groups)
    return frame


def icc(rng: np.random.Generator) -> pd.DataFrame:
    """12 units x 3 replicates with a systematic shift of replicate 3."""
    unit = rng.normal(0, 1.0, size=(12, 1))
    values = unit + rng.normal(0, 0.5, size=(12, 3)) + np.array([0.0, 0.0, 0.4])
    return pd.DataFrame(values, columns=["r1", "r2", "r3"])


def shifts(rng: np.random.Generator) -> pd.DataFrame:
    """Two samples (9 and 11, no ties) and 10 paired differences (no ties, no zero)."""
    a = np.round(rng.normal(1.0, 1.0, 9), 4)
    b = np.round(rng.normal(0.0, 1.0, 11), 4)
    d = np.round(rng.normal(0.5, 1.0, 10), 4)
    n = max(len(a), len(b), len(d))
    pad = lambda v: np.r_[v, [np.nan] * (n - len(v))]  # noqa: E731
    return pd.DataFrame({"a": pad(a), "b": pad(b), "d": pad(d)})


def calibration(rng: np.random.Generator) -> pd.DataFrame:
    """80 predicted probabilities and outcomes drawn from a miscalibrated truth."""
    logit = rng.normal(0, 1.5, 80)
    truth = 1 / (1 + np.exp(-(0.3 + 0.7 * logit)))
    y = (rng.random(80) < truth).astype(int)
    return pd.DataFrame({"y": y, "prob": np.round(1 / (1 + np.exp(-logit)), 6)})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    makers = {
        "roc": roc,
        "mixed": mixed,
        "multivariate": multivariate,
        "icc": icc,
        "shifts": shifts,
        "calibration": calibration,
    }
    for i, (name, make) in enumerate(makers.items()):
        make(np.random.default_rng(2400 + i)).to_csv(OUT / f"{name}.csv", index=False)
    print(f"{len(makers)} inputs in {OUT}")


if __name__ == "__main__":
    main()
