"""Quality checks (M6 part A): technical descriptors, score drift, PCA with outlier flags."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from breathlab.ml.cv import CVResult, CVSettings
from breathlab.ml.data import ModelData
from breathlab.pipeline.step import StepContext
from breathlab.qc import checks
from breathlab.qc.steps import DescribePca, EvalScoreDrift, PcaParams, QcDescriptors
from breathlab.report import summary as s

START = pd.Timestamp("2024-01-01")


def model_data(X: np.ndarray, y: np.ndarray, per_person: int = 2, design: str = "independent"):
    """ModelData with ``per_person`` consecutive rows per person and a measurement table
    (one measurement per row, a day per person, devices D0/D1 alternating by person)."""
    n = len(y)
    index = pd.Index([f"r{i}" for i in range(n)], name="row_id")
    subjects = [f"p{i // per_person}" for i in range(n)]
    rows = pd.DataFrame(
        {"measurement_ids": [(f"m{i}",) for i in range(n)], "subject_id": subjects}, index=index
    )
    table = pd.DataFrame(
        {
            "measurement_id": [f"m{i}" for i in range(n)],
            "acquired_at": [START + pd.Timedelta(days=7 * (i // per_person)) for i in range(n)],
            "device_id": [f"D{(i // per_person) % 2}" for i in range(n)],
        }
    )
    data = ModelData(
        X=pd.DataFrame(X, index=index, columns=[f"f{j}" for j in range(X.shape[1])]),
        y=pd.Series(y, index=index, name="y"),
        groups=pd.Series(subjects, index=index, name="group"),
        rows=rows,
        info=pd.DataFrame(index=[f"f{j}" for j in range(X.shape[1])]),
        contrast="asthma",
        design=design,
        role="headline",
    )
    return data, SimpleNamespace(table=table)


def alternating(n: int, per_person: int = 2) -> np.ndarray:
    """Persons alternate between case and control (balanced over time and devices)."""
    return np.array([(i // per_person) % 2 for i in range(n)])


def ctx(tmp_path: Path, seed: int = 1) -> StepContext:
    (tmp_path / "work").mkdir(exist_ok=True)
    (tmp_path / "share").mkdir(exist_ok=True)
    return StepContext("node", seed, workdir=tmp_path / "work", shareable_dir=tmp_path / "share")


# --- technical descriptors ---------------------------------------------------------------
def test_descriptor_that_differs_by_group_is_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    y = alternating(40)
    X = rng.lognormal(size=(40, 30))
    X[y == 1] *= 3  # cases have a higher total signal
    data, measurements = model_data(X, y)
    out = QcDescriptors().run({"data": data, "measurements": measurements}, ctx(tmp_path))
    table = out["table"]
    rows = {r["descriptor"]: r for r in table.facts["rows"]}
    assert table.facts["kind"] == "descriptors" and table.facts["contrast"] == "asthma"
    assert rows["total_signal"]["separation"] > 0.9 and rows["total_signal"]["p"] < 0.001
    assert rows["n_detected"]["separation"] == pytest.approx(0.5)  # all > 0: constant
    assert rows["n_detected"]["p"] is None  # not tested
    assert {"rho_day", "p_day", "p_device"} <= set(rows["total_signal"])
    assert "One value per person (20" in table.notes
    entry = {"case": "asthma", "control": "healthy", "descriptors": table.facts}
    (warning,) = s.check_warnings(entry)
    assert warning[0] == s.WARN_TOTAL_SIGNAL and warning[1]["case"] == "asthma"


def test_balanced_descriptors_are_not_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    y = alternating(40)
    X = np.empty((40, 30))
    X[y == 0] = rng.lognormal(size=(20, 30)) * (rng.random((20, 30)) > 0.3)
    X[y == 1] = X[y == 0][::-1]  # the same measurements in both groups, other order
    data, measurements = model_data(X, y)
    table = QcDescriptors().run({"data": data, "measurements": measurements}, ctx(tmp_path))
    rows = table["table"].facts["rows"]
    assert all(r["separation"] < s.SEPARATION_FLAG for r in rows)
    entry = {"case": "a", "control": "b", "descriptors": table["table"].facts}
    assert s.check_warnings(entry) == []


def test_descriptor_drift_over_time_and_device() -> None:
    days = np.arange(20, dtype=float)
    persons = pd.DataFrame(
        {
            "y": np.arange(20) % 2,
            "total_signal": 100 - 3 * days,  # sensitivity falls over time
            "day": days,
            "device": ["A"] * 10 + ["B"] * 10,
        }
    )
    row = checks.descriptor_report(persons, ["total_signal"]).iloc[0]
    assert row["rho_day"] == pytest.approx(-1.0) and row["p_day"] < 1e-6
    assert row["p_device"] < 0.001  # device A measured early: higher signal


def test_aggregated_rows_take_day_and_device_from_the_measurement_table() -> None:
    rows = pd.DataFrame({"measurement_ids": [("a", "b"), ("c",)]}, index=["r0", "r1"])
    table = pd.DataFrame(
        {
            "measurement_id": ["a", "b", "c"],
            "acquired_at": pd.to_datetime(["2024-01-01", "2024-01-03", "2024-02-10"]),
            "device_id": ["7", "7", "9"],
        }
    )
    context = checks.row_context(rows, table)
    assert context.loc["r0", "day"] - context.loc["r1", "day"] == pytest.approx(1 - 40)
    assert list(context["device"]) == ["7", "9"]
    assert list(checks.month_of(context["day"])) == ["2024-01", "2024-02"]
    assert checks.row_context(rows).empty  # nothing known without the table


def test_paired_contrast_is_not_compared(tmp_path: Path) -> None:
    data, measurements = model_data(np.ones((8, 3)), alternating(8, 1), 1, design="paired")
    out = QcDescriptors().run({"data": data, "measurements": measurements}, ctx(tmp_path))
    assert out["table"].frame.empty and "independent groups" in out["table"].notes


# --- score drift --------------------------------------------------------------------------
def cv_result(data: ModelData, score: np.ndarray) -> CVResult:
    return CVResult(
        row_ids=[str(i) for i in data.X.index],
        y=data.y.to_numpy(),
        groups=data.groups.to_numpy(),
        feature_names=list(data.X.columns),
        folds=[{"test_idx": np.arange(len(score)), "y_prob": score}],
        settings=CVSettings(),
        children=[],
        label="Random forest",
        primary=True,
        probabilistic=True,
        contrast=data.contrast,
        design=data.design,
    )


def test_score_that_grows_with_the_date_within_a_class_is_flagged(tmp_path: Path) -> None:
    n = 48
    y = alternating(n)
    rng = np.random.default_rng(2)
    person = np.arange(n) // 2
    score = np.where(y == 1, 0.3 + 0.02 * person, 0.4) + rng.normal(0, 0.005, n)
    data, measurements = model_data(np.ones((n, 2)), y)
    inputs = {"data": data, "cv": cv_result(data, score), "measurements": measurements}
    table = EvalScoreDrift().run(inputs, ctx(tmp_path))["table"]
    rows = {r["class"]: r for r in table.facts["rows"]}
    assert table.facts["kind"] == "score_drift" and table.facts["model"] == "Random forest"
    assert rows["case"]["n"] == 12 and rows["case"]["rho"] > 0.9 and rows["case"]["p"] < 0.001
    assert rows["control"]["p"] > 0.05
    entry = {"case": "asthma", "control": "healthy", "score_drift": table.facts}
    (warning,) = s.check_warnings(entry)
    assert warning[0] == s.WARN_SCORE_DRIFT and warning[1]["group"] == "asthma"
    assert "within asthma" in s.render(warning)


def test_score_drift_needs_enough_persons_and_a_date(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"y": [1] * 6, "group": list("abcdef"), "score": np.arange(6.0), "day": np.arange(6.0)}
    )
    case, control = checks.score_drift(frame)
    assert case["n"] == 6 and np.isnan(case["rho"])  # fewer than MIN_DRIFT_N persons
    assert control["n"] == 0
    data, _ = model_data(np.ones((8, 2)), alternating(8))
    inputs = {"data": data, "cv": cv_result(data, np.linspace(0, 1, 8)), "measurements": None}
    table = EvalScoreDrift().run(inputs, ctx(tmp_path))["table"]
    assert table.frame.empty and "no measurement date" in table.notes


# --- PCA and outlier flags ----------------------------------------------------------------
def test_pca_counts_an_injected_outlier_and_keeps_ids_private(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    n = 60
    y = alternating(n)
    X = rng.lognormal(size=(n, 20))
    X[4] *= 400  # one measurement far from the rest (person p2, a control)
    data, measurements = model_data(X, y)
    context = ctx(tmp_path)
    out = DescribePca(PcaParams()).run({"data": data, "measurements": measurements}, context)
    counts = out["outliers"].frame.set_index("group")
    assert counts["measurements"].sum() == n
    assert counts.loc["control", "flagged"] >= 1
    assert counts.loc["control", "persons with a flag"] >= 1
    private = pd.read_csv(tmp_path / "work" / "outliers.csv")
    assert "m4" in set(private["measurement_ids"])
    shareable = " ".join(
        [out["outliers"].notes, out["table"].notes, out["outliers"].frame.to_string()]
    )
    assert "m4" not in shareable and "p2" not in shareable  # no IDs in shareable output
    variance = out["table"].frame["explained variance (%)"]
    assert len(variance) == 2 and variance.iloc[0] >= variance.iloc[1] > 0
    for key in ("group", "device", "month"):
        figure = out[f"figure_{key}"]
        assert Path(figure.path).is_file() and figure.facts["kind"] == "pca"
    assert out["figure_group"].facts["colour"] == "group"


def test_pca_without_enough_rows_flags_nothing(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    data, _ = model_data(rng.lognormal(size=(8, 5)), alternating(8))
    out = DescribePca(PcaParams()).run({"data": data, "measurements": None}, ctx(tmp_path))
    assert out["outliers"].frame["flagged"].sum() == 0
    assert "too few measurements" in out["outliers"].notes
    assert out["figure_device"] is None and out["figure_month"] is None  # no table: no colours


def test_pca_skips_the_log_for_negative_features(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    data, _ = model_data(rng.normal(size=(30, 6)), alternating(30))
    out = DescribePca(PcaParams()).run({"data": data, "measurements": None}, ctx(tmp_path))
    assert "log skipped" in out["table"].notes
