"""Nested cross-validation of the projects in runs.py, written again with scikit-learn.

    uv run python scripts/benchmarks/public/reference_cv.py

Imports nothing from breathlab. It reads the same CSV files, draws the same splits (the
seeds are documented: SHA-256 of "<seed of the run>:<id of the step>") and has to arrive
at the same predictions for persons the models never saw. What this checks is the order
of the work - split, logarithm and scaling learned on the training part, inner search,
refit, threshold - and not scikit-learn's estimators, which both sides use.

Writes ``runs/reference/<project>__<table>.csv`` below the folder of the data sets.
"""

from __future__ import annotations

import hashlib
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.svm import SVC

DATA = Path(
    os.environ.get("BREATHLAB_BENCHMARKS", Path.home() / "data" / "breathlab" / "benchmarks")
)
RUNS = DATA / "runs"
OUT = RUNS / "reference"
SENSITIVITY = 0.9  # default of model.nested_cv


def seed_of(step: str, run_seed: int = 42) -> int:
    digest = hashlib.sha256(f"{run_seed}:{step}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 2**31


# --- the models: (candidates, fit(X, y, candidate, seed) -> prediction function) --------
def lda(X: np.ndarray, y: np.ndarray, _c: Any, _seed: int) -> Any:
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X, y)


def forest(X: np.ndarray, y: np.ndarray, c: Any, seed: int) -> Any:
    return RandomForestClassifier(
        200, max_features=c, class_weight="balanced_subsample", random_state=seed
    ).fit(X, y)


def machine(X: np.ndarray, y: np.ndarray, c: Any, seed: int) -> Any:
    svc = SVC(C=c[0], gamma=c[1], class_weight="balanced", random_state=seed)
    return CalibratedClassifierCV(svc, method="sigmoid", ensemble=False, cv=5).fit(X, y)


def elastic(X: np.ndarray, y: np.ndarray, c: Any, seed: int) -> Any:
    return LogisticRegression(
        C=c, l1_ratio=0.5, solver="saga", class_weight="balanced", max_iter=10000,
        random_state=seed,
    ).fit(X, y)  # fmt: skip


def pls(X: np.ndarray, y: np.ndarray, c: Any, _seed: int) -> Any:
    return PLSRegression(n_components=c).fit(X, y)


MODELS: dict[str, tuple[list[Any], Callable[..., Any]]] = {
    "lda": ([None], lda),
    "rf": (["sqrt", 0.33], forest),
    # scikit-learn walks through a grid with the last parameter fastest
    "svm": ([(1.0, 0.01), (1.0, 0.1), (10.0, 0.01), (10.0, 0.1)], machine),
    "enet": ([0.1, 1.0], elastic),
    "pls": ([1, 2, 3, 4, 5], pls),
}


class Fitted:
    """Logarithm and scaling learned on the training rows, then the model."""

    def __init__(self, model: str, X: np.ndarray, y: np.ndarray, c: Any, seed: int) -> None:
        self.continuous = model == "pls"
        if not self.continuous:
            self.eps = X[X > 0].min() / 2
            logged = np.log(np.where(X > 0, X, 0.0) + self.eps)
            self.mean, self.sd = logged.mean(axis=0), logged.std(axis=0)
            self.sd[self.sd == 0] = 1.0
        self.model = MODELS[model][1](self.prepared(X), y, c, seed)

    def prepared(self, X: np.ndarray) -> np.ndarray:
        if self.continuous:
            return X
        return (np.log(np.where(X > 0, X, 0.0) + self.eps) - self.mean) / self.sd

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.continuous:
            return np.ravel(self.model.predict(X))
        prob = self.model.predict_proba(self.prepared(X))
        return prob if prob.shape[1] > 2 else prob[:, 1]


def folds(y: np.ndarray, k: int, seed: int, continuous: bool) -> list[Any]:
    persons = np.arange(len(y))  # one row per person in these projects
    kind = GroupKFold if continuous else StratifiedGroupKFold
    split = kind(n_splits=k, shuffle=True, random_state=seed)
    return list(split.split(np.zeros((len(y), 1)), y, persons))


def score(y: np.ndarray, prob: np.ndarray, continuous: bool) -> float:
    if continuous:
        return -mean_squared_error(y, prob)
    if prob.ndim == 2:
        return roc_auc_score(y, prob, multi_class="ovo")
    return roc_auc_score(y, prob)


def threshold(y: np.ndarray, prob: np.ndarray) -> float:
    """At least 90 % of the cases found; among these thresholds the fewest false alarms,
    then the most cases, then the highest."""
    best = None
    for t in np.unique(prob):
        found, alarms = np.mean(prob[y == 1] >= t), np.mean(prob[y == 0] >= t)
        if found >= SENSITIVITY:
            key = (-alarms, found, t)
            best = key if best is None or key > best else best
    assert best is not None  # the smallest score finds every case
    return float(best[2])


def procedure(model: str, X: np.ndarray, y: np.ndarray, seed: int) -> tuple[Fitted, float]:
    """Inner search, refit on every row, threshold from inner predictions."""
    continuous = model == "pls"
    inner = folds(y, 5, seed, continuous)
    candidates = MODELS[model][0]
    chosen, inner_prob = candidates[0], None
    if len(candidates) > 1:
        means = []
        for c in candidates:
            fits = [Fitted(model, X[a], y[a], c, seed) for a, _b in inner]
            means.append(np.mean([score(y[b], f.predict(X[b]), continuous)
                                  for f, (_a, b) in zip(fits, inner, strict=True)]))  # fmt: skip
        chosen = candidates[int(np.argmax(means))]
    cut = np.nan
    if not continuous and len(np.unique(y)) == 2:
        inner_prob = np.empty(len(y))
        for a, b in inner:
            inner_prob[b] = Fitted(model, X[a], y[a], chosen, seed).predict(X[b])
        cut = threshold(y, inner_prob)
    return Fitted(model, X, y, chosen, seed), cut


# --- the projects -----------------------------------------------------------------------
def load(project: str, classes: list[str], value: str | None = None) -> tuple[Any, ...]:
    """Rows in the order of the person's name, like the table of breathlab. ``classes``:
    in the order 0, 1, ... (two groups: control, case)."""
    X = pd.read_csv(RUNS / project / "features.csv").set_index("Sample").sort_index()
    labels = pd.read_csv(RUNS / project / "labels.csv").set_index("Person").loc[X.index]
    if value is not None:
        return X.index, X.to_numpy(float), labels[value].to_numpy(float), labels
    y = labels["Group"].map({c: i for i, c in enumerate(classes)}).to_numpy(int)
    return X.index, X.to_numpy(float), y, labels


JOBS: list[dict[str, Any]] = [
    *(
        {"project": p, "classes": c, "id": i, "model": m, "repeats": 4}
        for p, c in (("wdbc", ["benign", "malignant"]), ("sonar", ["rock", "metal"]))
        for i, m in (("cv_rf", "rf"), ("cv_svm", "svm"), ("cv_enet", "enet"), ("cv", "lda"))
    ),
    {"project": "gasoline", "classes": [], "id": "cv", "model": "pls", "repeats": 4,
     "value": "octane"},
    {"project": "khan", "classes": ["bl", "ews", "nb", "rms"], "id": "cv", "model": "lda",
     "repeats": 1},
    {"project": "gas_drift", "classes": ["ethylene", "ethanol"], "id": "cv", "model": "lda",
     "repeats": 1},
]  # fmt: skip


def one_fold(job: int, repeat: int, fold: int) -> tuple[int, int, np.ndarray, np.ndarray, float]:
    spec = JOBS[job]
    _ids, X, y, _labels = load(spec["project"], spec["classes"], spec.get("value"))
    seed = seed_of(spec["id"])
    train, test = folds(y, 5, seed + repeat, "value" in spec)[fold]
    fitted, cut = procedure(spec["model"], X[train], y[train], seed)
    return job, repeat, test, fitted.predict(X[test]), cut


def leave_out(batch: str | None) -> tuple[str | None, pd.DataFrame, float]:
    """One batch left out (None: the model of all batches, applied to the later ones)."""
    ids, X, y, labels = load("gas_drift", ["ethylene", "ethanol"])
    seed = seed_of("cv")
    if batch is None:
        fitted, cut = procedure("lda", X, y, seed)
        ids, X_new, y_new, _l = load("gas_drift_later", ["ethylene", "ethanol"])
    else:
        held = (labels["batch"] == batch).to_numpy()
        fitted, cut = procedure("lda", X[~held], y[~held], seed)
        ids, X_new, y_new = ids[held], X[held], y[held]
    prob = fitted.predict(X_new)
    frame = pd.DataFrame({"row_id": ids, "y_true": y_new, "prob": prob})
    return batch, frame, cut


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per worker
        os.environ[key] = "1"
    tasks = [delayed(one_fold)(j, r, f) for j, s in enumerate(JOBS)
             for r in range(s["repeats"]) for f in range(5)]  # fmt: skip
    later = [delayed(leave_out)(b) for b in ("b01", "b02", "b03", None)]
    done = Parallel(n_jobs=8)(tasks + later)
    for j, spec in enumerate(JOBS):
        ids, _X, y, _labels = load(spec["project"], spec["classes"], spec.get("value"))
        parts = [r[1:] for r in done[: len(tasks)] if r[0] == j]
        width = parts[0][2].shape[1:]
        total, votes, scores = np.zeros((len(y), *width)), np.zeros(len(y)), []
        for _repeat, test, prob, cut in parts:
            total[test] += prob
            if not np.isnan(cut):
                votes[test] += prob >= cut
            if "value" not in spec:
                scores.append(score(y[test], prob, False))
        mean = total / spec["repeats"]
        frame = pd.DataFrame({"row_id": ids, "y_true": y})
        if width:
            for k, name in enumerate(spec["classes"]):
                frame[f"prob_{name}"] = mean[:, k]
        else:
            frame["oof_pred" if "value" in spec else "oof_prob"] = mean
        if not width and "value" not in spec:
            frame["y_pred"] = (votes / spec["repeats"] >= 0.5).astype(int)
        frame.to_csv(OUT / f"{spec['project']}__oof_{spec['id']}.csv", index=False)
        if scores:
            row = {"mean_fold_auc": [np.mean(scores)], "sd_fold_auc": [np.std(scores, ddof=1)]}
            pd.DataFrame(row).to_csv(
                OUT / f"{spec['project']}__folds_{spec['id']}.csv", index=False
            )
    for batch, frame, cut in done[len(tasks) :]:
        frame["y_pred"] = (frame["prob"] >= cut).astype(int)
        name = "gas_drift_later__predictions" if batch is None else f"gas_drift__left_out_{batch}"
        if batch is None:
            ap = average_precision_score(frame["y_true"], frame["prob"])
            pd.DataFrame({"average_precision": [ap], "threshold": [cut]}).to_csv(
                OUT / "gas_drift_later__scores.csv", index=False
            )
        frame.to_csv(OUT / f"{name}.csv", index=False)
    print(f"{len(tasks) + len(later)} fits of the whole procedure written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
