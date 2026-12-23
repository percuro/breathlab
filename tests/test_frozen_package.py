"""Safe frozen model packages (dev log M23 A): skops with an allowlist of types, pickle
only when trusted. Synthetic data only."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from test_ml import config, enose_study
from test_validation import DEVELOP

from breathlab.io.files import sha256_file
from breathlab.ml.frozen import (
    PackageError,
    load_estimator,
    read_meta,
    trust_model,
    trust_types,
    trusted_models,
    trusted_types,
    write_package,
)
from breathlab.ml.models import SigmoidCalibrated
from breathlab.pipeline.registry import all_steps, get_step
from breathlab.pipeline.step import InFoldStep
from breathlab.runner import execute_run

RNG = np.random.default_rng(0)
X = np.abs(RNG.normal(size=(60, 8))) + 0.1
Y = (RNG.random(60) > 0.5).astype(int)
YC = RNG.normal(size=60)


def _build(name: str):
    cls = get_step(name)
    return cls(cls.Params()).build(0)


def shipped_models():
    """Every shipped model step (no CNN) inside log, imputation and scaling, with and
    without the sigmoid calibration."""
    X_missing = X.copy()
    X_missing[3, 2] = np.nan
    for name, cls in sorted(all_steps().items()):
        if not (isinstance(cls, type) and issubclass(cls, InFoldStep)) or cls.role != "estimator":
            continue
        if name in ("model.cnn",) or name.startswith("demo."):
            continue
        regression = cls.task == "regression"
        pipe = Pipeline(
            [
                ("log", _build("model.log")),
                ("impute", _build("model.impute_knn")),
                ("scale", _build("model.scale")),
                ("m", _build(name)),
            ]
        ).fit(X_missing, YC if regression else Y)
        yield name, pipe, regression
        if not regression and cls.probabilistic:
            calibrated = SigmoidCalibrated(pipe).fit_map(pipe.predict_proba(X)[:, 1], Y)
            yield f"{name}+sigmoid", calibrated, False


def test_every_shipped_model_survives_skops_unchanged(tmp_path: Path) -> None:
    names = []
    for name, model, regression in shipped_models():
        folder = tmp_path / name
        meta = write_package(folder, model, {"hashes": {}})
        assert meta["format"] == "skops" and (folder / "model.skops").is_file(), name
        loaded = load_estimator(folder, meta)
        method = "predict" if regression else "predict_proba"
        assert np.array_equal(getattr(model, method)(X), getattr(loaded, method)(X)), name
        names.append(name)
    assert {"model.rf", "model.enet", "model.nsc", "model.svm", "model.rf+sigmoid"} <= set(names)


class Opaque(ClassifierMixin, BaseEstimator):
    """An estimator breathlab does not know (as a plugin could bring)."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.weight_ = np.ones(X.shape[1])
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(X @ self.weight_ - X.shape[1])))
        return np.column_stack([1 - p, p])


def test_an_unknown_type_is_refused_or_stored_as_a_trusted_pickle(tmp_path: Path) -> None:
    model = Opaque().fit(X, Y)
    name = f"{Opaque.__module__}.Opaque"
    with pytest.raises(PackageError, match=re.escape("does not trust: " + name)):
        write_package(tmp_path / "a", model, {"hashes": {}})
    assert not (tmp_path / "a" / "model.skops").exists()
    meta = write_package(tmp_path / "b", model, {"hashes": {}}, "pickle")
    assert meta["format"] == "pickle" and (tmp_path / "b" / "model.joblib").is_file()
    with pytest.raises(PackageError, match="trust_pickle"):
        load_estimator(tmp_path / "b", meta)
    # the config's word alone is not enough: this computer must have trusted it
    with pytest.raises(PackageError, match="not trusted on this computer"):
        load_estimator(tmp_path / "b", meta, trust_pickle=True)
    trust_model(meta)
    assert load_estimator(tmp_path / "b", meta, trust_pickle=True).predict_proba(X).shape == (60, 2)


def test_a_skops_file_with_an_untrusted_type_is_not_loaded(tmp_path: Path) -> None:
    """A package whose model file was replaced (with a matching hash) by one holding a
    type nobody trusts: the type is named and nothing is built."""
    from skops import io as sio

    folder = tmp_path / "p"
    meta = write_package(folder, LogisticRegression().fit(X, Y), {"hashes": {}})
    sio.dump(Opaque().fit(X, Y), folder / "model.skops")
    meta["hashes"]["model"] = sha256_file(folder / "model.skops")
    with pytest.raises(PackageError, match=r"does not trust: .*Opaque"):
        load_estimator(folder, meta)


def test_a_plugin_can_trust_its_types(tmp_path: Path, monkeypatch) -> None:
    import breathlab.ml.frozen as frozen

    monkeypatch.setattr(frozen, "_PLUGIN_TYPES", set())
    trust_types(f"{Opaque.__module__}.Opaque")
    assert f"{Opaque.__module__}.Opaque" in trusted_types()
    meta = write_package(tmp_path, Opaque().fit(X, Y), {"hashes": {}})
    assert meta["format"] == "skops"
    assert load_estimator(tmp_path, meta).predict_proba(X).shape == (60, 2)


def test_changed_file_and_old_packages(tmp_path: Path) -> None:
    folder = tmp_path / "p"
    meta = write_package(folder, LogisticRegression().fit(X, Y), {"hashes": {}})
    (folder / "model.skops").write_bytes(b"changed")
    with pytest.raises(PackageError, match="does not match its recorded hash"):
        load_estimator(folder, meta)
    # a schema-1 package (before M23): a pickle without "format"
    old = tmp_path / "old"
    old.mkdir()
    joblib.dump(LogisticRegression().fit(X, Y), old / "model.joblib")
    old_meta = {"schema": 1, "hashes": {"model": sha256_file(old / "model.joblib")}}
    (old / "package.json").write_text(json.dumps(old_meta), encoding="utf-8")
    assert read_meta(old)["schema"] == 1
    with pytest.raises(PackageError, match="pickle"):
        load_estimator(old, old_meta)
    trust_model(old_meta)
    assert load_estimator(old, old_meta, trust_pickle=True) is not None
    (old / "package.json").write_text(json.dumps({**old_meta, "schema": 9}), encoding="utf-8")
    with pytest.raises(PackageError, match="unsupported package schema 9"):
        read_meta(old)


def test_a_pickle_package_validates_only_when_trusted(tmp_path: Path, write_config) -> None:
    develop = DEVELOP.replace(
        "{id: freeze, step: model.freeze, after: cv}",
        "{id: freeze, step: model.freeze, after: cv, params: {format: pickle}}",
    )
    dev = execute_run(write_config(config(enose_study(tmp_path / "dev"), develop), "dev.yaml"))
    assert dev.state == "done", (dev.run.logs / "run.log").read_text(encoding="utf-8")
    package = dev.run.private / "nodes" / "freeze"
    assert json.loads((package / "package.json").read_text(encoding="utf-8"))["format"] == "pickle"
    assert "Stored as: pickle" in (package / "model_card.md").read_text(encoding="utf-8")
    val_root = enose_study(tmp_path / "val", n_subjects=12, seed_offset=1000)
    untrusted = config(val_root, f"validation: {{model: {dev.run.path}}}").replace(
        "name: ml", "name: val"
    )
    val = execute_run(write_config(untrusted, "val.yaml"))
    assert val.state == "failed"
    error = (val.run.private / "errors" / f"{val.error_id}.txt").read_text(encoding="utf-8")
    assert "stores the model as a pickle" in error and "trust_pickle" in error
    trusted = config(
        val_root, f"validation: {{model: {dev.run.path}, trust_pickle: true}}"
    ).replace("name: ml", "name: val2")
    val = execute_run(write_config(trusted, "val2.yaml"))
    assert val.state == "done", (val.run.logs / "run.log").read_text(
        encoding="utf-8"
    )  # frozen here
    report = (val.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "loaded from a pickle package" in report
    # the same package on another computer (an empty trusted list): refused
    meta = json.loads((package / "package.json").read_text(encoding="utf-8"))
    assert meta["hashes"]["model"] in trusted_models()
    (Path(os.environ["BREATHLAB_HOME"]) / "trusted_models.json").unlink()
    # (without cache: a cached result was computed when the package was trusted and loads
    # nothing)
    again = trusted.replace("name: val2", "name: val3") + "\noutput: {cache: false}\n"
    val = execute_run(write_config(again, "val3.yaml"))
    assert val.state == "failed"
    error = (val.run.private / "errors" / f"{val.error_id}.txt").read_text(encoding="utf-8")
    assert "not trusted on this computer" in error


def test_trust_model_on_the_command_line(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from breathlab.cli import app

    meta = write_package(tmp_path / "p", Opaque().fit(X, Y), {"hashes": {}, "label": "x"}, "pickle")
    refused = CliRunner().invoke(app, ["trust-model", str(tmp_path / "p")], input="n\n")
    assert refused.exit_code == 1 and meta["hashes"]["model"] not in trusted_models()
    result = CliRunner().invoke(app, ["trust-model", str(tmp_path / "p"), "--yes"])
    assert result.exit_code == 0 and "trusted on this computer" in result.output
    assert trusted_models()[meta["hashes"]["model"]]["label"] == "x"
    write_package(tmp_path / "s", LogisticRegression().fit(X, Y), {"hashes": {}})
    skops = CliRunner().invoke(app, ["trust-model", str(tmp_path / "s")])
    assert skops.exit_code == 0 and "nothing to trust" in skops.output
