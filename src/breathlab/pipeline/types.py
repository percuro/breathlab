"""Stages, scopes and artefact types of the analysis pipeline (DESIGN §5.5)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import joblib


class Stage(StrEnum):
    """Fixed frame of the pipeline; data only flows to the same or a later stage."""

    INGEST = "ingest"
    PREPROCESS = "preprocess"
    FILTER = "filter"
    DESCRIBE = "describe"
    MODEL = "model"
    EVALUATE = "evaluate"
    EXPLAIN = "explain"
    COMPARE = "compare"
    REPORT = "report"

    @property
    def order(self) -> int:
        return list(Stage).index(self)


class Scope(StrEnum):
    """What a step may see and where it may run (basis of the leakage rules)."""

    PER_SAMPLE = "per_sample"  # each sample on its own, no labels
    GLOBAL_UNSUPERVISED = "global_unsupervised"  # all samples, no labels
    CV_BLOCK = "cv_block"  # owns the CV split, fits its nested steps per fold
    IN_FOLD = "in_fold"  # fitted on the training part of each fold only
    POST_HOC = "post_hoc"  # works on CV results
    # fits the final model on all development rows (labels); nothing evaluates it on
    # the same rows (dev log M10)
    FINAL_FIT = "final_fit"
    DESCRIPTIVE = "descriptive"  # may use labels; output never feeds a model


# Stages whose steps build the model input: nothing derived from labels outside the
# CV may flow into them.
MODEL_INPUT_STAGES = frozenset({Stage.INGEST, Stage.PREPROCESS, Stage.FILTER, Stage.MODEL})


class Artefact:
    """Base type of everything that flows between steps.

    Subclasses are *types* used for wiring and validation; the values passed
    between steps are ordinary Python objects (data frames, dicts, …). ``save`` /
    ``load`` define how a value is stored in the step cache.
    """

    description: ClassVar[str] = ""

    @classmethod
    def save(cls, value: Any, directory: Path, name: str) -> None:
        joblib.dump(value, directory / f"{name}.joblib")

    @classmethod
    def load(cls, directory: Path, name: str) -> Any:
        return joblib.load(directory / f"{name}.joblib")


class MeasurementTable(Artefact):
    description = "One row per measurement file with metadata and provenance"


class SignalStore(Artefact):
    description = "Raw signals per measurement (MS scans, eNose curves)"


class FeatureMatrix(Artefact):
    description = "Rows = measurements (or subjects), columns = features"


class Labels(Artefact):
    description = "Class labels, CV groups and covariates per row of the feature matrix"


class Dataset(Artefact):
    description = "Features, labels and CV groups of one contrast"


class CVResult(Artefact):
    description = "Per-fold results of a cross-validation"


class MsRunSet(Artefact):
    description = "MS runs with pending per-scan operations (normalisation, binning)"


class Windows(Artefact):
    description = "MS measurement / background windows per run"


class FrozenModel(Artefact):
    description = "A model fitted on all development rows, saved as a package"


class Predictions(Artefact):
    description = "Scores of a frozen model on new rows, with their labels"


class StatTable(Artefact):
    description = "Table of statistics (tests, metrics, summaries)"


class Figure(Artefact):
    description = "A figure written to the run folder"

    @classmethod
    def save(cls, value: Any, directory: Path, name: str) -> None:
        super().save(value, directory, name)
        from breathlab.report.figdata import keep_in_cache

        keep_in_cache(value, directory, name)  # PNG and drawing data (dev log M29)


class Report(Artefact):
    description = "A report written to the run folder"


@dataclass(frozen=True)
class Input:
    """Declaration of one step input."""

    type: type[Artefact]
    optional: bool = False
    many: bool = False  # collects every matching upstream output (e.g. for reports)
    description: str = ""


def as_input(spec: Input | type[Artefact]) -> Input:
    return spec if isinstance(spec, Input) else Input(spec)
