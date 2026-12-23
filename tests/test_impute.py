"""Missing values and values below the detection limit, imputed inside the CV
(dev log M19 part C; KNN-obs-sel after Do et al. 2018). Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_feature_tables import peak_frame, project

from breathlab.ml.impute import (
    KnnObsSelImputer,
    pairwise_correlation,
    scaled_distances,
    select_variables,
)
from breathlab.runner import execute_run


def test_pairwise_correlation_matches_pandas() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 5))
    X[rng.random(X.shape) < 0.2] = np.nan
    expected = pd.DataFrame(X).corr(min_periods=2).to_numpy()[2]
    assert np.allclose(pairwise_correlation(X, 2), expected, equal_nan=True)


def test_variable_selection_follows_the_reference_code() -> None:
    # j = 0; the reference counts j among the selected variables
    many = np.r_[1.0, np.linspace(0.9, 0.3, 14)]  # 14 others above 0.2
    assert list(select_variables(many, 0, 0.2, 5, 10)) == list(range(11))  # j + 10
    few = np.r_[1.0, 0.5, -0.4, 0.1, 0.05, np.nan, 0.01, 0.0]  # 2 others above 0.2
    chosen = select_variables(few, 0, 0.2, 5, 10)
    assert list(chosen) == [0, 1, 2, 3, 4, 6]  # j + the 5 strongest; NaN ranks last
    middle = np.r_[1.0, 0.5, 0.4, 0.3, 0.25, 0.1, 0.0]  # j + 4 above: no fallback
    assert list(select_variables(middle, 0, 0.2, 5, 10)) == [0, 1, 2, 3, 4]


def test_distances_scale_up_over_the_shared_coordinates() -> None:
    row = np.array([0.0, np.nan, 1.0])
    rows = np.array([[1.0, 5.0, 1.0], [np.nan, np.nan, 3.0], [np.nan, 2.0, np.nan]])
    d = scaled_distances(row, rows)
    assert d[0] == pytest.approx(np.sqrt(1.0 * 3 / 2))  # R dist: sum x p / p_used
    assert d[1] == pytest.approx(np.sqrt(4.0 * 3 / 1))
    assert np.isnan(d[2])  # no shared coordinate


def correlated(n: int = 60, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 1))
    return latent @ np.ones((1, 8)) + rng.normal(scale=0.3, size=(n, 8)) + 10


def test_imputation_uses_the_correlated_features_and_training_rows_only() -> None:
    X = correlated()
    holes = X.copy()
    rng = np.random.default_rng(2)
    mask = rng.random(X.shape) < 0.1
    holes[mask] = np.nan
    train, test = holes[:40], holes[40:]
    imputer = KnnObsSelImputer().fit(train)
    filled = imputer.transform(test)
    assert not np.isnan(filled).any()
    test_mask = mask[40:]
    knn_error = np.abs(filled[test_mask] - X[40:][test_mask]).mean()
    mean_error = np.abs(np.nanmean(train, axis=0)[np.where(test_mask)[1]] - X[40:][test_mask])
    assert knn_error < 0.5 * mean_error.mean()  # neighbours beat the column mean
    # a test row is imputed from training rows only: other test rows do not matter
    alone = imputer.transform(test[:1])
    assert np.allclose(alone, filled[:1])
    # observed values are never changed
    assert np.array_equal(filled[~test_mask], test[~test_mask])


def test_a_training_row_is_not_its_own_neighbour() -> None:
    X = correlated(n=12)
    X[0, 3] = np.nan
    out = KnnObsSelImputer(k=2).fit_transform(X)
    assert np.isfinite(out[0, 3])
    # donors are the nearest rows with the value observed; never row 0 itself
    imputer = KnnObsSelImputer(k=2).fit(X)
    assert np.allclose(imputer._impute(X, training=True), out)


def test_a_value_without_donors_gets_the_training_mean() -> None:
    X = np.array([[1.0, np.nan], [2.0, np.nan], [3.0, 4.0]])
    out = KnnObsSelImputer(k=1).fit_transform(X)
    assert out[0, 1] == pytest.approx(4.0) and out[1, 1] == pytest.approx(4.0)


def lod_table(tmp_path: Path) -> pd.DataFrame:
    frame = peak_frame(n=16, shift=2.0, features=6)
    rng = np.random.default_rng(4)
    cells = frame[["mz61", "mz63"]].astype(object)  # two features with gaps
    cells = cells.mask(rng.random(cells.shape) < 0.2, "<LOD")
    frame[cells.columns] = cells
    return frame


def table_project(tmp_path: Path, write_config, steps: str):
    frame = lod_table(tmp_path)
    labels = frame.assign(Sample=frame["Sample"].str[:-1]).drop_duplicates("Sample")
    config = project(
        tmp_path,
        write_config,
        frame,
        extra='    na_values: ["", "NA", "<LOD"]',
        steps=steps,
    )
    labels.to_csv(tmp_path / "data" / "labels.csv", index=False)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            f"path: {tmp_path / 'data' / 'peaks.csv'}\n    key",
            f"path: {tmp_path / 'data' / 'labels.csv'}\n    key",
        ),
        encoding="utf-8",
    )
    return config


KEEP = """    - {id: data, params: {contrast: case_vs_control, missing: keep}}
"""


def test_values_below_the_limit_are_imputed_in_the_cv(tmp_path: Path, write_config) -> None:
    steps = (
        KEEP
        + """    - id: cv
      steps:
        - {id: impute, step: model.impute_knn, before: rf}
"""
    )
    outcome = execute_run(table_project(tmp_path, write_config, steps))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "feature(s) with missing values left out (imputed in the CV only)" in log
    assert "step characteristics" in log and "2 feature(s) with missing values left out" in log


def test_missing_values_without_imputation_stop_the_cv(tmp_path: Path, write_config) -> None:
    outcome = execute_run(table_project(tmp_path, write_config, KEEP))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "failed", log
    message = (outcome.run.private / "errors" / f"{outcome.error_id}.txt").read_text(
        encoding="utf-8"
    )
    assert "put model.impute_knn into the CV block" in message
