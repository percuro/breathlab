"""model.cnn: the FCN on the sensor curves (dev log U9 part F), synthetic data only.
Small networks and few epochs keep the tests fast; the defaults are checked by value."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

pytest.importorskip("torch")

from breathlab.ml.cnn import (
    EPOCHS,
    INSTALL_HINT,
    WIDTHS,
    CNNParams,
    FCNClassifier,
    ModelCNN,
    curve_layout,
)

SENSORS, SECONDS = 4, 20


def columns() -> list[str]:
    return [f"S{s}_t{t}" for s in range(SENSORS) for t in range(1, SECONDS + 1)]


def curves(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sensor responses; class 1 responds more on the first sensor."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    t = np.arange(1, SECONDS + 1)
    amp = rng.uniform(0.2, 0.6, (n, SENSORS))
    amp[:, 0] += 0.3 * y
    X = 1 + amp[:, :, None] * (1 - np.exp(-t / 5)) + rng.normal(0, 0.02, (n, SENSORS, SECONDS))
    return X.reshape(n, -1), y


def test_layout_orders_columns_by_sensor_and_second() -> None:
    names = ["B_t2", "A_t1", "B_t1", "A_t2"]
    n_sensors, n_seconds, order = curve_layout(names)
    assert (n_sensors, n_seconds) == (2, 2)
    assert [names[i] for i in order] == ["A_t1", "A_t2", "B_t1", "B_t2"]
    with pytest.raises(ValueError, match="every sensor at the same seconds"):
        curve_layout(["A_t1", "A_t2", "B_t1"])
    with pytest.raises(ValueError, match="raw sensor curves"):
        curve_layout(["total_signal", "A_t1"])


def test_defaults_follow_the_design() -> None:
    assert EPOCHS == 300 and WIDTHS == (0.25, 1.0)
    assert ModelCNN().grid(100) == {"width": [0.25, 1.0]}


def test_fcn_learns_and_is_reproducible() -> None:
    layout = curve_layout(columns())
    X, y = curves(120, 1)
    X_test, y_test = curves(80, 2)

    def fit() -> FCNClassifier:
        return FCNClassifier(layout, width=0.25, epochs=40, random_state=7).fit(X, y)

    model = fit()
    prob = model.predict_proba(X_test)
    assert prob.shape == (80, 2) and np.allclose(prob.sum(axis=1), 1)
    assert roc_auc_score(y_test, prob[:, 1]) > 0.8
    assert np.array_equal(prob, fit().predict_proba(X_test))  # same seed, same model
    # a frozen model (model.freeze pickles the fitted recipe) predicts the same
    again = pickle.loads(pickle.dumps(model))
    assert np.array_equal(again.predict_proba(X_test), prob)
    assert set(model.predict(X_test)) <= {0, 1}


def test_fcn_refuses_a_selection_of_curve_values() -> None:
    model = FCNClassifier(curve_layout(columns()), width=0.25, epochs=1)
    X, y = curves(20, 3)
    with pytest.raises(ValueError, match="expects 80 curve values"):
        model.fit(X[:, :50], y)


def test_check_names_the_extra_when_pytorch_is_missing(monkeypatch) -> None:
    import breathlab.ml.cnn as cnn

    monkeypatch.setattr(cnn, "torch_available", lambda: False)
    assert ModelCNN(CNNParams()).check() == [INSTALL_HINT]


def test_cnn_runs_in_the_nested_cv(tmp_path: Path, write_config) -> None:
    from test_overview import config_text, make_study

    from breathlab.runner import execute_run

    analysis = """  use: [template:standard_enose, template:smoke]
  steps:
  - {id: data, params: {contrast: DEVA}}
  - id: cv
    params: {label: CNN}
    steps:
    - {id: rf, remove: true}
    - {id: cnn, step: model.cnn, params: {epochs: 15, grid: {width: [0.25]}}}"""
    root = make_study(tmp_path / "data")
    outcome = execute_run(write_config(config_text(root, analysis)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "CNN on DEVA: 3 outer folds (1 x 3, grouping subject)" in log
    assert "pooled OOF AUC" in log


def test_cnn_on_a_selection_of_whole_sensors_and_seconds_runs(tmp_path: Path, write_config) -> None:
    from test_overview import config_text, make_study

    from breathlab.runner import execute_run

    analysis = """  use: [template:standard_enose, template:smoke]
  steps:
  - {id: data, params: {contrast: DEVA}}
  - {id: select, step: features.select, after: curve,
     params: {include: {t: {min: 1, max: 10}, sensor: [W1C, W5S]}}}
  - id: cv
    steps:
    - {id: rf, remove: true}
    - {id: cnn, step: model.cnn, params: {epochs: 2, grid: {width: [0.25]}}}"""
    root = make_study(tmp_path / "data")
    outcome = execute_run(write_config(config_text(root, analysis)))
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")


def test_cnn_on_summary_features_stops_with_the_reason(tmp_path: Path, write_config) -> None:
    from test_overview import config_text, make_study

    from breathlab.runner import execute_run

    analysis = """  use: [template:enose_features, template:analysis, template:smoke]
  steps:
  - {id: data, params: {contrast: DEVA}}
  - id: cv
    steps:
    - {id: rf, remove: true}
    - {id: cnn, step: model.cnn, params: {epochs: 2}}"""
    root = make_study(tmp_path / "data")
    outcome = execute_run(write_config(config_text(root, analysis)))
    assert outcome.state == "failed"
    errors = "".join(
        p.read_text(encoding="utf-8") for p in outcome.run.private.rglob("errors/*.txt")
    )
    assert "model.cnn needs the raw sensor curves" in errors
