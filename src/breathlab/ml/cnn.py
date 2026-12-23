"""1D convolutional network on the sensor curves (dev log U9 part F).

The fully convolutional network (FCN) of Wang, Yan & Oates 2017, the usual deep
baseline for time-series classification (Ismail Fawaz et al. 2019): three blocks of
convolution, batch normalisation and ReLU, global average pooling, softmax. Sensors are
the channels, seconds the length. It is an estimator of the nested CV like every other
model: fitted on the training part of each fold only, grouped by person.

PyTorch is the optional extra ``breathlab[deep]``; it is imported when a network is
fitted, so the rest of breathlab works without it.
"""

from __future__ import annotations

import copy
import importlib.util
from typing import Any, ClassVar

import numpy as np
from pydantic import Field
from sklearn.base import BaseEstimator, ClassifierMixin

from breathlab import ticks
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import TECHNICAL, Basis, InFoldStep, StepParams, own
from breathlab.pipeline.types import Stage
from breathlab.preprocess.enose import split_curve_name

FILTERS = (128, 256, 128)  # Wang et al. 2017
KERNELS = (8, 5, 3)  # Wang et al. 2017
# training as in the code of Ismail Fawaz et al. 2019 (dl-4-tsc) [unverified]
LEARNING_RATE = 1e-3
MAX_BATCH = 16
PLATEAU_FACTOR, PLATEAU_PATIENCE, MIN_LEARNING_RATE = 0.5, 50, 1e-4
# NEW: 300 instead of the review's 2000 epochs - the network is fitted about 16 times
# per outer fold (inner search and refit); to be confirmed against a longer run
EPOCHS = 300
# NEW: inner search over the width (x the FCN filters): about 100 persons against about
# 270 000 weights of the full network; to be confirmed
WIDTHS = (0.25, 1.0)
INSTALL_HINT = "model.cnn needs PyTorch: install the extra 'deep' (pip install 'breathlab[deep]')"


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def curve_layout(columns: list[str]) -> tuple[int, int, tuple[int, ...]]:
    """(sensors, seconds, column order) of curve features named ``<sensor>_t<s>``: the
    order puts the columns sensor by sensor, second by second. Every sensor must have
    the same seconds."""
    try:
        parts = [split_curve_name(str(c)) for c in columns]
    except ValueError:
        raise ValueError(
            "model.cnn needs the raw sensor curves (enose.curve: features named <sensor>_t<second>)"
        ) from None
    sensors = sorted({s for s, _ in parts})
    seconds = sorted({t for _, t in parts})
    if len(parts) != len(sensors) * len(seconds) or len(set(parts)) != len(parts):
        raise ValueError(
            "model.cnn needs every sensor at the same seconds (a curve with gaps or a "
            "selection of single values cannot be read as a time series)"
        )
    position = {part: i for i, part in enumerate(parts)}
    order = tuple(position[(s, t)] for s in sensors for t in seconds)
    return len(sensors), len(seconds), order


def _network(n_channels: int, n_classes: int, width: float) -> Any:
    import torch.nn as nn

    filters = [max(1, round(f * width)) for f in FILTERS]
    layers: list[Any] = []
    previous = n_channels
    for f, k in zip(filters, KERNELS, strict=True):
        left = (k - 1) // 2  # 'same' padding, written out (even kernels: one more right)
        layers += [
            nn.ConstantPad1d((left, k - 1 - left), 0.0),
            nn.Conv1d(previous, f, k),
            nn.BatchNorm1d(f),
            nn.ReLU(),
        ]
        previous = f
    layers += [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(previous, n_classes)]
    return nn.Sequential(*layers)


class FCNClassifier(ClassifierMixin, BaseEstimator):
    """scikit-learn classifier around the FCN (fit / predict_proba on flat rows)."""

    def __init__(
        self,
        layout: tuple[int, int, tuple[int, ...]] | None = None,
        width: float = 1.0,
        epochs: int = EPOCHS,
        threads: int = 1,
        random_state: int = 0,
    ) -> None:
        self.layout = layout
        self.width = width
        self.epochs = epochs
        self.threads = threads
        self.random_state = random_state

    def _series(self, X: Any) -> np.ndarray:
        if self.layout is None:
            raise ValueError("model.cnn: the curve layout is not set (model.nested_cv sets it)")
        n_sensors, n_seconds, order = self.layout
        X = np.asarray(X, dtype=np.float32)
        if X.shape[1] != len(order):
            raise ValueError(
                f"model.cnn expects {len(order)} curve values per row, got {X.shape[1]} "
                "(a feature selection before it in the CV block removes values)"
            )
        return X[:, list(order)].reshape(len(X), n_sensors, n_seconds)

    def fit(self, X: Any, y: Any) -> FCNClassifier:
        if not torch_available():
            raise ValueError(INSTALL_HINT)
        import torch

        torch.manual_seed(self.random_state)
        torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(True)
        series = self._series(X)
        # per-sensor scaling from the training rows (NEW, dev log U9 F)
        self.mean_ = series.mean(axis=(0, 2), keepdims=True)
        self.scale_ = series.std(axis=(0, 2), keepdims=True)
        self.scale_[self.scale_ == 0] = 1.0
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        data = torch.from_numpy((series - self.mean_) / self.scale_)
        target = torch.from_numpy(codes.astype(np.int64))
        model = _network(series.shape[1], len(self.classes_), self.width)
        optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser,
            mode="min",
            factor=PLATEAU_FACTOR,
            patience=PLATEAU_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
        )
        loss_fn = torch.nn.CrossEntropyLoss()
        batch = max(1, min(len(data) // 10, MAX_BATCH))
        generator = torch.Generator().manual_seed(self.random_state)
        best_loss, best_state = np.inf, None
        for _ in range(self.epochs):
            model.train()
            total, seen = 0.0, 0
            for index in torch.randperm(len(data), generator=generator).split(batch):
                if len(index) < 2:  # batch norm needs two rows
                    continue
                optimiser.zero_grad()
                loss = loss_fn(model(data[index]), target[index])
                loss.backward()
                optimiser.step()
                total += float(loss.detach()) * len(index)
                seen += len(index)
            epoch_loss = total / max(seen, 1)
            ticks.tick()  # progress of the run (dev log R13); no influence on the fit
            plateau.step(epoch_loss)
            if epoch_loss < best_loss:  # the weights with the lowest training loss
                best_loss, best_state = epoch_loss, copy.deepcopy(model.state_dict())
        ticks.flush()
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        import torch

        series = (self._series(X) - self.mean_) / self.scale_
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(series.astype(np.float32)))
            return torch.softmax(logits, dim=1).numpy().astype(float)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class CNNParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "epochs": own("300 instead of the 2000 of the source, to keep the run time usable"),
        "threads": TECHNICAL,
    }
    epochs: int = Field(EPOCHS, ge=1, description="Training epochs (NEW: 300; review: 2000)")
    threads: int = Field(
        1, ge=1, description="CPU threads per network (the outer folds run in parallel)"
    )
    grid: dict[str, list[Any]] | None = Field(
        None, description="Inner search grid (default: width 0.25 and 1)"
    )


@register_step("model.cnn")
class ModelCNN(InFoldStep):
    """1D convolutional network (FCN) on the sensor curves; tuned: width. Needs the
    optional extra 'deep' (PyTorch)."""

    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own("a quarter and the full width of the network; the source fixes one")
    Params = CNNParams
    evidence = ("wang2017", "ismailfawaz2019", "kingma2015")

    def __init__(self, params: StepParams | None = None):
        super().__init__(params)
        self.layout: tuple[int, int, tuple[int, ...]] | None = None

    def check(self) -> list[str]:
        return [] if torch_available() else [INSTALL_HINT]

    def bind_features(self, columns: list[str]) -> None:
        """Called by model.nested_cv with the data set's columns (raises ValueError)."""
        self.layout = curve_layout(columns)

    def build(self, seed: int = 0) -> Any:
        p: CNNParams = self.params  # type: ignore[assignment]
        return FCNClassifier(self.layout, epochs=p.epochs, threads=p.threads, random_state=seed)

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        p: CNNParams = self.params  # type: ignore[assignment]
        return p.grid if p.grid is not None else {"width": list(WIDTHS)}

    def ticks_per_fit(self) -> int:
        """Epochs a fit counts from its worker (progress, dev log R13)."""
        return int(self.params.epochs)  # type: ignore[attr-defined]
