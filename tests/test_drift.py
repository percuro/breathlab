"""Drift correction within a batch from QC samples - QC-RLSC (dev log M19 part D).
Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.nonparametric.smoothers_lowess import lowess
from test_qc import ctx

from breathlab.features import ROLE_COLUMN, FeatureSet
from breathlab.preprocess.steps import PreprocessError
from breathlab.qc.drift import (
    DriftParams,
    QcDrift,
    choose,
    fit_matrix,
    tricube,
)


def smoother_row(  # the plain per-point form, an oracle for the vectorised one
    x: np.ndarray, x0: float, degree: int, span: int
) -> np.ndarray | None:
    """Weights l with fitted value at ``x0`` = l @ y: LOESS of ``degree`` over the
    ``span`` nearest points, tri-cube weights scaled by the distance of the span-th
    nearest point (Cleveland 1979). None when the local fit is not determined."""
    distance = np.abs(x - x0)
    span = min(span, len(x))
    d_max = np.sort(distance)[span - 1]
    if d_max <= 0:
        return None
    w = tricube(distance / d_max)
    used = w > 0
    if len(np.unique(x[used])) < degree + 1:
        return None
    A = np.vander(x - x0, degree + 1, increasing=True)
    sw = np.sqrt(w)[:, None]
    B = A * sw
    if np.linalg.matrix_rank(B[used]) < degree + 1:
        return None
    # fitted value = intercept = first row of (A'WA)^-1 A'W
    solution = np.linalg.pinv(B) * sw.T
    return solution[0]


def test_local_linear_fit_matches_statsmodels_lowess() -> None:
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 1, 15))
    y = np.sin(3 * x) + rng.normal(0, 0.1, 15)
    for span in (5, 8, 15):
        ours = fit_matrix(x, 1, span) @ y  # type: ignore[operator]
        reference = lowess(y, x, frac=span / 15, it=0, return_sorted=False)
        assert np.allclose(ours, reference, atol=1e-12)


def test_loess_reproduces_polynomials_of_its_degree() -> None:
    x = np.linspace(0, 1, 9)
    quadratic = 2 + x - 3 * x**2
    F = fit_matrix(x, 2, 6)
    assert F is not None and np.allclose(F @ quadratic, quadratic)
    assert np.allclose(F.sum(axis=1), 1)
    assert smoother_row(x, 0.5, 2, 2) is None  # too few points for a quadratic
    for degree in (1, 2):
        for span in range(degree + 2, 10):
            rows = [smoother_row(x, xi, degree, span) for xi in x]
            matrix = fit_matrix(x, degree, span)
            if matrix is not None and all(r is not None for r in rows):
                assert np.allclose(matrix, np.vstack(rows))  # type: ignore[arg-type]


def test_cross_validation_prefers_the_smooth_curve_for_a_line() -> None:
    x = np.linspace(0, 1, 10)
    rng = np.random.default_rng(1)
    Y = np.column_stack([1 + x + rng.normal(0, 0.01, 10), np.sin(6 * x) + 2])
    best, candidates = choose(x, Y)
    degree, span = candidates[best[0]]
    assert degree == 1 and span >= 8  # a line: wide linear fit
    assert candidates[best[1]] != (1, 10)  # a wave needs a local fit


def drift_block(
    n_study: int = 30, qc_every: int = 4, batches: int = 1, seed: int = 2
) -> tuple[FeatureSet, np.ndarray]:
    """Injection sequence QC, s, s, s, QC, ... ending with a QC; signal falls over the
    run (multiplicative drift). Returns the feature set and the true study values."""
    rng = np.random.default_rng(seed)
    rows, values, truth = [], [], []
    position = 0
    for b in range(batches):
        drift = lambda t, b=b: (1.0 - 0.5 * t / 40) * (1 + 0.2 * b)  # noqa: E731
        for i in range(n_study):
            if i % qc_every == 0:
                position += 1
                rows.append(("qc", f"qc{position}", position, f"b{b + 1}"))
                values.append(np.array([100.0, 50.0, 10.0]) * drift(position % 40))
                truth.append(None)
            position += 1
            true = rng.uniform(50, 150, 3)
            rows.append(("study", f"s{b}_{i}", position, f"b{b + 1}"))
            values.append(true * drift(position % 40))
            truth.append(true)
        position += 1
        rows.append(("qc", f"qc{position}", position, f"b{b + 1}"))
        values.append(np.array([100.0, 50.0, 10.0]) * drift(position % 40))
        truth.append(None)
    index = pd.Index([f"r{i}" for i in range(len(rows))], name="row_id")
    frame = pd.DataFrame(rows, columns=[ROLE_COLUMN, "subject_id", "run_order", "batch"])
    frame.index = index
    frame.insert(0, "measurement_ids", [(f"m{i}",) for i in range(len(rows))])
    X = pd.DataFrame(np.vstack(values), index=index, columns=["a", "b", "c"])
    fs = FeatureSet(X, frame, pd.DataFrame(index=X.columns))
    study_truth = np.vstack([t for t in truth if t is not None])
    return fs, study_truth


def test_qc_rlsc_removes_a_known_drift(tmp_path: Path) -> None:
    fs, truth = drift_block()
    before = fs.X[fs.rows[ROLE_COLUMN] == "study"]
    out = QcDrift(DriftParams()).run({"features": fs}, ctx(tmp_path))
    corrected = out["features"].X[out["features"].rows[ROLE_COLUMN] == "study"]
    ratio = corrected.to_numpy() / truth  # true value / QC level, should be constant
    spread_after = ratio.std(axis=0) / ratio.mean(axis=0)
    raw_ratio = before.to_numpy() / truth
    spread_before = raw_ratio.std(axis=0) / raw_ratio.mean(axis=0)
    assert (spread_after < 0.02).all() and (spread_before > 0.1).all()
    table = out["table"].frame.set_index("quantity")["value"]
    assert table["features corrected"] == 3 and table["order"] == "run_order"
    assert table["batch b1: median RSD after (%)"] < 1.0  # QC values flat after
    assert table["batch b1: median RSD of the QC samples before (%)"] > 10.0


def test_batches_are_corrected_separately_and_joined(tmp_path: Path) -> None:
    fs, truth = drift_block(batches=2)
    out = QcDrift(DriftParams()).run({"features": fs}, ctx(tmp_path))["features"]
    corrected = out.X[out.rows[ROLE_COLUMN] == "study"].to_numpy()
    ratio = corrected / truth  # the second batch is 20 % more sensitive: gone after
    assert (ratio.std(axis=0) / ratio.mean(axis=0) < 0.02).all()


def test_extrapolation_is_refused_or_rows_left_out(tmp_path: Path) -> None:
    fs, _ = drift_block()
    late = fs.rows.index[-1]
    fs.rows.loc[late, ROLE_COLUMN] = "study"  # the last QC becomes a study row: no bracket
    with pytest.raises(PreprocessError, match="3 row\\(s\\) lie before the first or after"):
        QcDrift(DriftParams()).run({"features": fs}, ctx(tmp_path))
    out = QcDrift(DriftParams(outside="exclude")).run({"features": fs}, ctx(tmp_path))
    assert late not in out["features"].X.index


def test_conditioning_injections_and_missing_order(tmp_path: Path) -> None:
    fs, _ = drift_block()
    out = QcDrift(DriftParams(skip_first=1, outside="exclude")).run({"features": fs}, ctx(tmp_path))
    table = out["table"].frame.set_index("quantity")["value"]
    assert table["conditioning QC injections left out"] == 1
    assert fs.rows.index[0] not in out["features"].X.index
    no_order = fs.with_X(fs.X, "copy")
    no_order.rows = no_order.rows.drop(columns="run_order")
    with pytest.raises(PreprocessError, match="needs the injection order"):
        QcDrift(DriftParams()).run({"features": no_order}, ctx(tmp_path))


def test_features_without_enough_detected_qc_values_are_left_out(tmp_path: Path) -> None:
    fs, _ = drift_block()
    qc = fs.rows[ROLE_COLUMN] == "qc"
    fs.X.loc[qc[qc].index[2:], "c"] = 0.0  # 'c' detected in two QC samples only
    out = QcDrift(DriftParams()).run({"features": fs}, ctx(tmp_path))
    assert list(out["features"].X.columns) == ["a", "b"]
    assert "Warning" not in out["table"].notes  # 9 QC samples in the batch
    small, _ = drift_block(n_study=12)
    few = QcDrift(DriftParams()).run({"features": small}, ctx(tmp_path))["table"]
    assert "fewer than 8 QC samples" in few.notes
