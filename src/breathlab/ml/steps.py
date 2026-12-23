"""Model, evaluation, explanation and description steps (DESIGN §5.3, §5.5)."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field, field_validator
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from breathlab.config.models import within_person
from breathlab.ml import evaluate as ev
from breathlab.ml import impute
from breathlab.ml import multiclass as mc
from breathlab.ml import regression as rg
from breathlab.ml.cv import CVResult, CVSettings, nested_cv, oof_scores
from breathlab.ml.data import ModelData, build_model_data, occasion_units
from breathlab.ml.models import (
    LogTransformer,
    NearestShrunkenCentroids,
    PLSRegressor,
)
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import (
    BOOTSTRAP,
    DISPLAY,
    LEVEL,
    TECHNICAL,
    Basis,
    BlockStep,
    BoundChild,
    InFoldStep,
    Step,
    StepContext,
    StepParams,
    backed,
    own,
)
from breathlab.pipeline.types import (
    CVResult as CVResultType,
)
from breathlab.pipeline.types import (
    Dataset,
    FeatureMatrix,
    Figure,
    Input,
    Labels,
    Scope,
    Stage,
    StatTable,
)
from breathlab.references import Evidence, cite
from breathlab.results import FigureRef, Table, json_number, result_facts, result_title
from breathlab.stats import tests as st
from breathlab.stats.common import CORRECTION_SOURCE
from breathlab.stats.params import CORRECTION_NAMES, AucIntervalParams, ScreenParams

# the number of trees is not tuned: a large number that is computationally feasible
TREES = backed(Evidence("probst2018", note="a large, computationally feasible number; not tuned"))


class AnalysisError(Exception):
    """Analysis cannot continue (message holds counts only)."""


def check_missing(data: ModelData, steps: Sequence[Any]) -> None:
    """Missing feature values need an imputing step in the CV recipe, preceded only by
    steps that keep missing values (dev log M19 C)."""
    n_missing = int(data.X.isna().sum().sum())
    if not n_missing:
        return
    for step in steps:
        if getattr(step, "imputes", False):
            return
        if not getattr(step, "keeps_missing", False):
            break
    raise AnalysisError(
        f"{n_missing} missing feature values reach the CV: put model.impute_knn into the "
        "CV block before the model (only model.log / model.scale may come before it)"
    )


# --- data set -------------------------------------------------------------------------
class DatasetParams(StepParams):
    contrast: str = Field(description="Contrast name from the config (case vs control)")
    missing: str = Field(
        "error",
        pattern="^(error|drop_rows|drop_features|keep)$",
        description="Missing feature values: stop, drop rows / features, or keep them for "
        "model.impute_knn inside the CV",
    )


@register_step("model.dataset")
class ModelDataset(Step):
    """Join the features with the labels of one contrast; CV groups = subjects."""

    data_handling = True
    stage = Stage.FILTER
    scope = Scope.PER_SAMPLE  # attaches labels, learns nothing from them
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"data": Dataset, "table": StatTable}
    Params = DatasetParams
    outcomes = frozenset({"binary", "multiclass", "continuous"})

    def _multiclass(
        self, data: ModelData, summary: dict[str, Any], ctx: StepContext
    ) -> dict[str, Any]:
        sizes = ", ".join(
            f"{name} {v['rows']} rows / {v['subjects']} subj."
            for name, v in summary["classes"].items()
        )
        ctx.log.info(
            "data set %s (%s, %s, several classes): %s, %d features",
            data.contrast,
            data.design,
            data.role,
            sizes,
            summary["features"],
        )
        rows = [
            {"quantity": f"{name}: {key}", "value": value}
            for name, v in summary["classes"].items()
            for key, value in v.items()
        ]
        rows += [{"quantity": k, "value": v} for k, v in summary.items() if k != "classes"]
        notes = "Processing: " + " | ".join(data.history)
        table = Table(
            ctx.node_id,
            f"Data set: {data.contrast}",
            pd.DataFrame(rows),
            notes,
            facts={"kind": "dataset", **summary},
        )
        return {"data": data, "table": table}

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: DatasetParams = self.params  # type: ignore[assignment]
        cohorts = inputs["cohorts"]
        if not hasattr(cohorts, "contrasts"):
            raise AnalysisError("model.dataset needs the output of cohort.assign")
        data, counts = build_model_data(inputs["features"], cohorts, p.contrast, p.missing)
        summary = {**data.summary(), **counts}
        if data.outcome == "multiclass":
            return self._multiclass(data, summary, ctx)
        if data.outcome == "continuous":
            ctx.log.info(
                "data set %s (%s, %s, continuous value): %d rows of %d subjects, %d features",
                data.contrast,
                data.design,
                data.role,
                summary["rows"],
                summary["subjects"],
                summary["features"],
            )
            frame = pd.DataFrame([{"quantity": k, "value": v} for k, v in summary.items()])
            table = Table(
                ctx.node_id,
                f"Data set: {data.contrast}",
                frame,
                "Processing: " + " | ".join(data.history),
                facts={"kind": "dataset", **summary},
            )
            return {"data": data, "table": table}
        ctx.log.info(
            "data set %s (%s, %s): %d case / %d control rows, %d / %d subjects, %d features",
            data.contrast,
            data.design,
            data.role,
            summary["case_rows"],
            summary["control_rows"],
            summary["case_subjects"],
            summary["control_subjects"],
            summary["features"],
        )
        if counts["partial_rows"]:
            ctx.log.warning(
                "%d aggregated row(s) contain measurements outside the contrast",
                counts["partial_rows"],
            )
        frame = pd.DataFrame([{"quantity": k, "value": v} for k, v in summary.items()])
        notes = "Processing: " + " | ".join(data.history)
        return {
            "data": data,
            "table": Table(
                ctx.node_id,
                f"Data set: {data.contrast}",
                frame,
                notes,
                facts={"kind": "dataset", **summary},
            ),
        }


# --- in-fold transforms and models ----------------------------------------------------
class GridParams(StepParams):
    grid: dict[str, list[Any]] | None = Field(
        None, description="Inner-search grid; None = default grid, {} = no tuning"
    )


@register_step("model.log")
class ModelLog(InFoldStep):
    """log(x + eps), eps = half the smallest positive training value (non-negative data)."""

    stage = Stage.PREPROCESS
    role = "transform"
    evidence = ("vandenberg2006", "own_method")  # the transform; its pseudo-count
    keeps_missing = True

    def build(self, seed: int = 0) -> Any:
        return LogTransformer()


@register_step("model.scale")
class ModelScale(InFoldStep):
    """Standardise each feature with training-fold mean and SD."""

    stage = Stage.PREPROCESS
    role = "transform"
    evidence = ("vandenberg2006",)
    keeps_missing = True  # scikit-learn ignores missing values in fit and keeps them

    def build(self, seed: int = 0) -> Any:
        return StandardScaler()


class ImputeParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "k": backed(Evidence("do2018", claim="10 neighbours")),
    }
    k: int = Field(impute.K, ge=1, description="Neighbours (Do et al. 2018 recommend 10)")


@register_step("model.impute_knn")
class ModelImputeKnn(InFoldStep):
    """Missing values (e.g. below the detection limit) by k nearest training rows on the
    correlated features (KNN-obs-sel, Do et al. 2018), fitted in each training fold."""

    stage = Stage.PREPROCESS
    role = "transform"
    imputes = True
    Params = ImputeParams
    evidence = ("do2018",)

    def build(self, seed: int = 0) -> Any:
        return impute.KnnObsSelImputer(k=self.params.k)  # type: ignore[attr-defined]


class RFParams(GridParams):
    basis: ClassVar[dict[str, Basis]] = {
        "n_estimators": TREES,
    }
    n_estimators: int = Field(500, ge=10, description="Trees; fixed, not tuned")
    class_weight: str | None = Field(
        "balanced_subsample",
        description="Class weights: by class frequency in every bootstrap sample, or none",
    )


@register_step("model.rf")
class ModelRF(InFoldStep):
    """Random forest (primary model); tuned: max_features, leaf size, depth."""

    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own("tuning grid")
    Params = RFParams
    evidence = ("breiman2001", "probst2018", "probst2019")

    def build(self, seed: int = 0) -> Any:
        p: RFParams = self.params  # type: ignore[assignment]
        return RandomForestClassifier(
            n_estimators=p.n_estimators, class_weight=p.class_weight, random_state=seed, n_jobs=1
        )

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        p: RFParams = self.params  # type: ignore[assignment]
        if p.grid is not None:
            return p.grid
        return {
            "max_features": ["log2", "sqrt", 0.1, 0.33],
            "min_samples_leaf": [1, 2, 3, 5, 8],
            "max_depth": [3, 5, None],
        }


@register_step("model.enet")
class ModelEnet(InFoldStep):
    """Elastic-net logistic regression (saga); tuned: C and the L1/L2 mix."""

    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own("tuning grid")
    Params = GridParams
    evidence = ("zou2005",)

    def build(self, seed: int = 0) -> Any:
        return LogisticRegression(
            solver="saga",
            l1_ratio=0.5,
            C=1.0,
            class_weight="balanced",
            max_iter=10000,
            random_state=seed,
        )

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        if self.params.grid is not None:  # type: ignore[attr-defined]
            return self.params.grid  # type: ignore[attr-defined, no-any-return]
        return {"C": [float(c) for c in np.logspace(-2, 2, 9)], "l1_ratio": [0.1, 0.5, 0.9]}


@register_step("model.svm")
class ModelSVM(InFoldStep):
    """RBF support vector machine (Platt-scaled probabilities); tuned: C and gamma.

    The probabilities come from scikit-learn's sigmoid calibration on 5-fold
    cross-validated decision values of the training rows (``ensemble=False``: one SVC
    fitted on all of them), the replacement of ``SVC(probability=True)`` (dev log M23 A,
    no. 55)."""

    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own("tuning grid")
    evidence = ("cortes1995", "platt1999")
    Params = GridParams
    version = "2"  # 2: CalibratedClassifierCV instead of SVC(probability=True)

    def build(self, seed: int = 0) -> Any:
        from sklearn.calibration import CalibratedClassifierCV

        from breathlab.ml.models import SmallClassFolds

        svc = SVC(kernel="rbf", class_weight="balanced", random_state=seed)
        return CalibratedClassifierCV(svc, method="sigmoid", ensemble=False, cv=SmallClassFolds(5))

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        given = self.params.grid  # type: ignore[attr-defined]
        if given is not None:  # names of the SVC itself are accepted (before version 2)
            return {
                (k if k.startswith("estimator__") else f"estimator__{k}"): v
                for k, v in given.items()
            }
        return {
            "estimator__C": [0.1, 1.0, 10.0, 100.0],
            "estimator__gamma": [g / n_features for g in (0.1, 1.0, 10.0)],
        }


@register_step("model.lda")
class ModelLDA(InFoldStep):
    """Linear discriminant analysis with Ledoit-Wolf shrinkage of the covariance (works
    with more features than persons; nothing to tune)."""

    stage = Stage.MODEL
    role = "estimator"
    Params = GridParams
    evidence = ("ledoit2004",)

    def build(self, seed: int = 0) -> Any:
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        if self.params.grid is not None:  # type: ignore[attr-defined]
            return self.params.grid  # type: ignore[attr-defined, no-any-return]
        return {}


class NSCParams(GridParams):
    priors: str = Field(
        "sample",
        pattern="^(sample|equal)$",
        description="Class priors: sample shares n_k / n (as the paper) or equal",
    )


@register_step("model.nsc")
class ModelNSC(InFoldStep):
    """Nearest shrunken centroids (Tibshirani et al. 2002); tuned: the shrinkage
    threshold, which also selects the features."""

    version = "2"  # m_k = sqrt(1/n_k - 1/n), Tibshirani et al. 2003 (0.3.0)
    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own(
        "thresholds as quantiles of |d| in the training fold; the paper gives no fixed grid"
    )
    Params = NSCParams
    evidence = ("tibshirani2002", "tibshirani2003")

    def build(self, seed: int = 0) -> Any:
        p: NSCParams = self.params  # type: ignore[assignment]
        return NearestShrunkenCentroids(priors=p.priors)

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        if self.params.grid is not None:  # type: ignore[attr-defined]
            return self.params.grid  # type: ignore[attr-defined, no-any-return]
        # NEW: thresholds as quantiles of |d| on the training fold (scale-free grid; the
        # paper chooses the threshold by cross-validation without a fixed grid)
        return {"threshold_quantile": [0.0, 0.5, 0.75, 0.9, 0.95, 0.99]}


class RegressionForestParams(GridParams):
    basis: ClassVar[dict[str, Basis]] = {
        "n_estimators": TREES,
    }
    n_estimators: int = Field(500, ge=10, description="Fixed, not tuned (as model.rf)")


@register_step("model.rf_regression")
class ModelRFRegression(InFoldStep):
    """Random forest for a continuous outcome; tuned as model.rf."""

    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own("the tuning grid of the classification forest")
    task = "regression"
    probabilistic = False
    Params = RegressionForestParams
    evidence = ModelRF.evidence

    def build(self, seed: int = 0) -> Any:
        p: RegressionForestParams = self.params  # type: ignore[assignment]
        return RandomForestRegressor(n_estimators=p.n_estimators, random_state=seed, n_jobs=1)

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        if self.params.grid is not None:  # type: ignore[attr-defined]
            return self.params.grid  # type: ignore[attr-defined, no-any-return]
        return {
            "max_features": ["log2", "sqrt", 0.1, 0.33],
            "min_samples_leaf": [1, 2, 3, 5, 8],
            "max_depth": [3, 5, None],
        }


@register_step("model.enet_regression")
class ModelEnetRegression(InFoldStep):
    """Elastic-net linear regression for a continuous outcome; tuned: penalty strength
    and the L1 / L2 mix."""

    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own("penalty 0.001 to 10 in 9 steps on a log scale; the mixes of model.enet")
    task = "regression"
    probabilistic = False
    Params = GridParams
    evidence = ModelEnet.evidence

    def build(self, seed: int = 0) -> Any:
        return ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=10000, random_state=seed)

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        if self.params.grid is not None:  # type: ignore[attr-defined]
            return self.params.grid  # type: ignore[attr-defined, no-any-return]
        return {"alpha": [float(a) for a in np.logspace(-3, 1, 9)], "l1_ratio": [0.1, 0.5, 0.9]}


@register_step("model.pls_regression")
class ModelPLSRegression(InFoldStep):
    """PLS regression for a continuous outcome; tuned: number of components."""

    stage = Stage.MODEL
    role = "estimator"
    grid_basis = own("1 to 5 components")
    evidence = ("wold2001",)
    task = "regression"
    probabilistic = False
    Params = GridParams

    def build(self, seed: int = 0) -> Any:
        return PLSRegressor()

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        if self.params.grid is not None:  # type: ignore[attr-defined]
            return self.params.grid  # type: ignore[attr-defined, no-any-return]
        return {"n_components": [1, 2, 3, 4, 5]}


# --- nested CV --------------------------------------------------------------------------
class NestedCVParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "outer_k": backed("molinaro2005"),
        "outer_repeats": own(
            "repeating the split is backed, the number of repeats is not",
            "krstajic2014",
            "braganeto2004",
        ),
        "inner_k": backed("molinaro2005"),
        "min_sensitivity": own("a clinical choice: what the intended use of the test needs"),
        "n_jobs": TECHNICAL,
    }
    outer_k: int = Field(
        5,
        ge=2,
        description="Test folds: every person is scored once by a model trained on the other "
        "folds (default 5)",
    )
    outer_repeats: int = Field(
        20,
        ge=1,
        description="Repeats of the outer split in a new random order, pooled; less "
        "dependence on one split (default 20)",
    )
    inner_k: int = Field(
        5,
        ge=2,
        description="Folds of the inner search that tunes the model inside each training "
        "part, never on the test fold (default 5)",
    )
    grouping: str = Field(
        "subject",
        pattern="^(subject|none)$",
        description="subject: all rows of a person stay in one fold (required with "
        "replicates or repeated measures)",
    )
    scoring: str = Field("roc_auc", description="Criterion of the inner search")
    threshold: str = Field(
        "min_sensitivity",
        pattern="^(min_sensitivity|youden|f1)$",
        description="Rule for the decision threshold, chosen on the training part only "
        "(the AUC does not depend on it)",
    )
    min_sensitivity: float = Field(
        0.9, gt=0, le=1, description="Share of cases the threshold must find (min_sensitivity)"
    )
    max_candidates: int | None = Field(None, ge=1, description="Random subset of the grid")
    seed: int | None = Field(None, description="Default: derived from the run seed")
    n_jobs: int = Field(
        -1,
        description="Parallel outer folds (-1: the cores of the run, see `breathlab resources`; "
        "a larger number is capped at them)",
    )
    label: str = Field("", description="Name of the model in tables and figures")
    primary: bool = Field(True, description="The pre-specified primary model")
    evaluation_unit: str = Field(
        "occasion",
        pattern="^(occasion|row)$",
        description="occasion: replicate rows of one measurement occasion are fitted as "
        "separate rows, but threshold and metrics use one mean score per occasion (an "
        "occasion with more replicates does not weigh more); row: every row counts",
    )
    calibration: str = Field(
        "none",
        pattern="^(none|sigmoid)$",
        description="sigmoid: map the model's output to a probability with a logistic "
        "model fitted on the inner out-of-fold predictions of each training part "
        "(Platt-type scaling, Niculescu-Mizil & Caruana 2005); no isotonic option",
    )


@register_step("model.nested_cv")
class ModelNestedCV(BlockStep):
    """Repeated, subject-grouped nested CV of the nested steps (inner tuning and
    threshold on the training partition only)."""

    inputs = {"data": Dataset}
    outputs = {"cv": CVResultType}
    Params = NestedCVParams
    missing_ok = True  # the recipe imputes in the fold (model.impute_knn)
    outcomes = frozenset({"binary", "multiclass", "continuous"})
    # 2: evaluation per measurement occasion (replicates averaged) by default
    # 3: the device is part of the occasion (dev log U9 B)
    # 4: thresholds with tied scores; youden always finite (0.3.0)
    version = "4"
    evidence = (
        "varma2006",
        "cawley2010",
    )

    def run_block(
        self, inputs: dict[str, Any], ctx: StepContext, children: Sequence[BoundChild]
    ) -> dict[str, Any]:
        p: NestedCVParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        task = "regression" if data.outcome == "continuous" else "classification"
        estimator = children[-1].step
        if getattr(estimator, "task", "classification") != task:
            kind = "a continuous value" if task == "regression" else "classes"
            raise AnalysisError(
                f"{estimator.name} does not fit {kind}; for a continuous outcome use "
                "model.enet_regression, model.pls_regression or model.rf_regression, for "
                "classes a classifier"
            )
        if task == "regression" and p.calibration != "none":
            raise AnalysisError("sigmoid calibration is for classes")
        if data.outcome == "multiclass":
            if p.calibration != "none":
                raise AnalysisError("sigmoid calibration is a two-group method")
            if not getattr(children[-1].step, "probabilistic", True):
                raise AnalysisError(
                    f"{children[-1].step.name} handles two groups only; for several classes "
                    "use model.rf, model.enet, model.lda, model.nsc or model.svm"
                )
        settings = CVSettings(
            outer_k=p.outer_k,
            outer_repeats=p.outer_repeats,
            inner_k=p.inner_k,
            grouping=p.grouping,
            scoring=p.scoring,
            threshold=p.threshold,
            min_sensitivity=p.min_sensitivity,
            max_candidates=p.max_candidates,
            seed=p.seed if p.seed is not None else ctx.seed % (2**31),
            n_jobs=p.n_jobs,
            unit=p.evaluation_unit,
            calibration=p.calibration,
            task=task,
        )
        check_missing(data, [c.step for c in children])
        for child in children:  # steps that read the feature layout (model.cnn)
            if hasattr(child.step, "bind_features"):
                try:
                    child.step.bind_features(list(data.X.columns))
                except ValueError as exc:
                    raise AnalysisError(str(exc)) from None
        recipe = [(c.id, c.step) for c in children]
        label = p.label or " + ".join(c.step.name for c in children)
        X, y, groups = data.X.to_numpy(), data.y.to_numpy(), data.groups.to_numpy()
        try:
            units = occasion_units(data.rows, data.y)
            tick_folder = ctx.workdir / "ticks" if ctx.workdir is not None else None
            folds = nested_cv(
                X,
                y,
                groups,
                recipe,
                settings,
                ctx.progress,
                ctx.cancel_event,
                units=units,
                tick_folder=tick_folder,
            )
        except ValueError as exc:
            raise AnalysisError(str(exc)) from None
        finally:  # progress counts only; not part of the step's files
            if ctx.workdir is not None:
                shutil.rmtree(ctx.workdir / "ticks", ignore_errors=True)
        ctx.check_cancelled()
        result = CVResult(
            row_ids=[str(i) for i in data.X.index],
            y=y,
            groups=groups,
            feature_names=list(data.X.columns),
            folds=folds,
            settings=settings,
            children=recipe,
            label=label,
            primary=p.primary,
            probabilistic=p.calibration == "sigmoid"
            or bool(getattr(children[-1].step, "probabilistic", True)),
            classes=data.classes if data.outcome == "multiclass" else None,
            contrast=data.contrast,
            design=data.design,
            warnings={
                "convergence": sum(f["n_convergence_warnings"] for f in folds),
                "no_separation": sum(not f.get("separates", True) for f in folds),
            },
            units=units,
        )
        if result.unit == "occasion":
            ctx.log.info(
                "evaluation per occasion: %d rows in %d occasions (replicates averaged "
                "after prediction)",
                len(units),
                len(np.unique(units)),
            )
        key, word = ("r2", "R²") if task == "regression" else ("auc", "AUC")
        aucs = np.array([f[key] for f in folds], dtype=float)
        ctx.log.info(
            "%s on %s: %d outer folds (%d x %d, grouping %s), mean fold "
            + word
            + " %.3f (SD %.3f)",
            label,
            data.contrast,
            len(folds),
            settings.outer_repeats,
            settings.outer_k,
            settings.grouping,
            np.nanmean(aucs),
            np.nanstd(aucs, ddof=1),
        )
        if np.isnan(aucs).any() and task != "regression":
            ctx.log.warning(
                "%d fold(s) without every class in the test set", int(np.isnan(aucs).sum())
            )
        if result.warnings["convergence"]:
            ctx.log.warning("%d convergence warnings", result.warnings["convergence"])
        if result.warnings["no_separation"]:
            ctx.log.warning("%s", _no_separation(result))
        if ctx.workdir is not None:  # per row: private
            if result.regression:
                rg.oof_predictions(result).to_csv(ctx.workdir / "oof_scores.csv", index=False)
            elif result.multiclass:
                frame, prob = mc.oof_probabilities(result)
                for code, name in enumerate(result.classes or []):
                    frame[f"prob_{name}"] = prob[:, code]
                frame.to_csv(ctx.workdir / "oof_scores.csv", index=False)
            else:
                oof_scores(result).to_csv(ctx.workdir / "oof_scores.csv", index=False)
        return {"cv": result}


# --- evaluation ------------------------------------------------------------------------
def _no_separation(result: CVResult) -> str:
    return (
        f"In {result.warnings['no_separation']} of {result.n_folds} folds the chosen threshold "
        "was no better than chance on the training partition: it found no larger share of the "
        "cases than of the controls."
    )


@register_step("eval.folds")
class EvalFolds(Step):
    """Metrics per outer fold: mean, SD, median, range (SD over partitions is not a CI)."""

    data_handling = True
    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"cv": CVResultType}
    outputs = {"table": StatTable, "params": StatTable}
    outcomes = frozenset({"binary", "multiclass", "continuous"})

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        result: CVResult = inputs["cv"]
        summary = (
            ev.fold_table(result, rg.FOLD_METRICS)
            if result.regression
            else ev.fold_table(result, mc.FOLD_METRICS)
            if result.multiclass
            else ev.fold_summary(result)
        )
        params = pd.DataFrame([f["best_params"] for f in result.folds]).astype(str)
        chosen = (
            params.apply(
                lambda c: c.value_counts(normalize=True).head(3).round(2).to_dict()
            ).to_frame("selected (share of folds)")
            if not params.empty
            else pd.DataFrame()
        )
        s = result.settings
        notes = (
            f"{result.n_folds} outer folds = {s.outer_repeats} repeats x {s.outer_k} folds, "
            "grouped by "
            f"{s.grouping}; inner {s.inner_k}-fold search on {s.scoring}; threshold rule "
            f"{s.threshold}"
            + (f" (sensitivity >= {s.min_sensitivity})" if s.threshold == "min_sensitivity" else "")
            + ", chosen on inner out-of-fold predictions of the training partition (data-derived, "
            "not pre-specified). 'default' = threshold 0.5."
        )
        if result.warnings.get("no_separation"):
            notes += " " + _no_separation(result)
        return {
            "table": Table(ctx.node_id, result_title(result, "Fold metrics"), summary, notes),
            "params": Table(
                ctx.node_id,
                result_title(result, "Selected hyperparameters"),
                chosen.reset_index(names="parameter"),
            ),
        }


class AucParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "n_boot": BOOTSTRAP,
        "level": LEVEL,
    }
    n_boot: int = Field(2000, ge=100, description="Bootstrap resamples (persons drawn)")
    level: float = Field(0.95, gt=0.5, lt=1, description="Confidence level of the intervals")


class DiscriminationParams(AucParams, AucIntervalParams):
    pass


def interval_note(auc: float, interval: str) -> str:
    """What a reader must know when the scores of the groups do not overlap."""
    if not ev.no_overlap(auc):
        return ""
    return (
        " The scores of the two groups do not overlap: the data say nothing about the "
        "uncertainty of the AUC, so no interval is given (Obuchowski & Lieber 2002)."
        + (" The DeLong interval of width zero is not one." if interval == "wald" else "")
    )


@register_step("eval.auc")
class EvalAuc(Step):
    """Pooled out-of-fold AUC with DeLong (independent rows) and subject-bootstrap CIs;
    average precision (PR AUC) with its baseline."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"cv": CVResultType}
    outputs = {"table": StatTable, "figure": Figure}
    outcomes = frozenset({"binary", "multiclass"})
    Params = DiscriminationParams
    # 3: person-bootstrap interval for several classes; DeLong interval on the logit
    # scale; no interval of an AUC of 1 or 0 (0.3.0)
    version = "3"
    evidence = (
        "delong1988",
        "sun2014",
        "bates2024",
        "saito2015",
        Evidence("parker2007", note="a pooled AUC below 0.5 without signal"),
        Evidence("obuchowski2002", note="no interval of an AUC of 1"),
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: DiscriminationParams = self.params  # type: ignore[assignment]
        result: CVResult = inputs["cv"]
        if result.multiclass:
            return _multiclass_auc(result, p, ctx)
        oof = oof_scores(result)
        y, score, groups = (
            oof["y_true"].to_numpy(),
            oof["oof_prob"].to_numpy(),
            oof["group"].to_numpy(),
        )
        independent = len(np.unique(groups)) == len(groups)
        rows = []
        with ev.resample_progress(_bootstrap_progress(ctx)):
            point, lo, hi, n_ok = ev.bootstrap_auc_ci(
                y, score, groups, p.n_boot, ctx.seed % (2**31), p.level
            )
        rows.append(
            {
                "estimate": "pooled out-of-fold AUC",
                "value": point,
                "ci_low": lo,
                "ci_high": hi,
                "method": ev.NO_OVERLAP
                if ev.no_overlap(point)
                else f"subject bootstrap ({n_ok} resamples)",
            }
        )
        if independent:
            auc, dlo, dhi = ev.delong_ci(y, score, p.level, p.interval)
            rows.append(
                {
                    "estimate": "pooled out-of-fold AUC",
                    "value": auc,
                    "ci_low": dlo,
                    "ci_high": dhi,
                    "method": ev.DELONG[p.interval],
                }
            )
        fold_aucs = np.array([f["auc"] for f in result.folds], dtype=float)
        rows.append(
            {
                "estimate": "mean fold AUC",
                "value": np.nanmean(fold_aucs),
                "ci_low": np.nan,
                "ci_high": np.nan,
                "method": f"SD over folds {np.nanstd(fold_aucs, ddof=1):.3f} (not a CI)",
            }
        )
        ap, ap_baseline = float(average_precision_score(y, score)), float(np.mean(y))
        rows.append(
            {
                "estimate": "pooled out-of-fold average precision (PR AUC)",
                "value": ap,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "method": f"baseline = case share {ap_baseline:.3f}",
            }
        )
        notes = (
            "Out-of-fold probabilities are averaged over the outer repeats; the pooled AUC is a "
            "different quantity from the mean of fold AUCs. CIs treat the fitted models as fixed "
            "and are likely too narrow."
            f" Average precision (area under the precision-recall curve): its no-skill baseline "
            f"is the case share of the rows ({ap_baseline:.3f}), not 0.5, and it changes with "
            "the case share (Saito & Rehmsmeier 2015)."
        )
        if not independent:
            notes += " DeLong omitted: several rows per subject (not independent)."
        notes += interval_note(point, p.interval)
        notes += (
            " Performance refers to new subjects (CV grouped by subject)."
            if result.settings.grouping == "subject"
            else " CV not grouped: valid only with one row per subject."
        )
        figure = None
        if ctx.shareable_dir is not None:
            from breathlab.report import figdata

            path = ctx.shareable_dir / "roc.png"
            folds = [{"y_true": f["y_true"], "y_prob": f["y_prob"]} for f in result.folds]
            drawn = oof[["y_true", "oof_prob"]]  # what is drawn: no row or group IDs
            figdata.make(ctx, "roc", path, result.label, folds=folds, oof=drawn)
            figure = FigureRef(
                ctx.node_id, result_title(result, "ROC"), str(path), result_facts(result, "roc")
            )
        shown = (
            "no interval: the scores of the groups do not overlap"
            if ev.no_overlap(point)
            else f"{100 * p.level:.0f}% CI {lo:.3f}-{hi:.3f}, subject bootstrap"
        )
        ctx.log.info("pooled OOF AUC %.3f (%s)", point, shown)
        return {
            "table": Table(
                ctx.node_id,
                result_title(result, "Discrimination"),
                pd.DataFrame(rows),
                notes,
                self.citations,
                result_facts(
                    result,
                    "discrimination",
                    value=json_number(point),
                    ci_low=json_number(lo),
                    ci_high=json_number(hi),
                    level=p.level,
                    n_boot=n_ok,
                    independent=bool(independent),
                    unit=result.unit,
                    ap=json_number(ap),
                    ap_baseline=json_number(ap_baseline),
                ),
            ),
            "figure": figure,
        }


class ClassificationParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {"level": LEVEL}
    level: float = Field(0.95, gt=0.5, lt=1, description="Confidence level of the intervals")


@register_step("eval.classification")
class EvalClassification(Step):
    """Sensitivity, specificity, PPV, NPV at the tuned thresholds, with their intervals."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"cv": CVResultType}
    outputs = {"table": StatTable, "confusion": StatTable}
    outcomes = frozenset({"binary", "multiclass"})
    Params = ClassificationParams
    # 2: likelihood ratios (M16 part E); 3: the level can be set, the default is unchanged
    version = "3"  # (0.3.0)
    evidence = ("wilson1927", "simel1991")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: ClassificationParams = self.params  # type: ignore[assignment]
        result: CVResult = inputs["cv"]
        if result.multiclass:
            return _multiclass_classification(result, p.level, ctx)
        table = ev.classification_with_ci(
            ev.oof_classification(result), seed=ctx.seed % (2**31), level=p.level
        )
        notes = (
            "Each outer fold classifies its test rows with its own inner-loop threshold; one "
            "prediction per row = majority over repeats. PPV/NPV depend on the case share of "
            "this data set, not on a clinical prevalence. lr_positive = sensitivity / (1 - "
            "specificity), lr_negative = (1 - sensitivity) / specificity: how much a "
            "positive / negative result changes the odds of being a case (Simel et al. 1991); "
            "they do not depend on the case share."
            f" Intervals at {100 * p.level:.0f}%."
        )
        return {
            "confusion": None,
            "table": Table(
                ctx.node_id,
                result_title(result, "Classification at the tuned threshold"),
                table,
                notes,
                self.citations,
                result_facts(
                    result,
                    "classification",
                    measures={
                        r["measure"]: {
                            k: json_number(r[k]) for k in ("estimate", "ci_low", "ci_high")
                        }
                        for r in table.to_dict("records")
                    },
                    ci_method=str(table["ci_method"].iloc[0]) if len(table) else "",
                    level=p.level,
                ),
            ),
        }


@register_step("eval.calibration")
class EvalCalibration(Step):
    """Calibration intercept and slope, Brier score and calibration curve (OOF)."""

    version = "2"  # slope not estimable under perfect separation (dev log U11 B1)
    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"cv": CVResultType}
    outputs = {"table": StatTable, "figure": Figure}
    evidence = ("vancalster2019",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        result: CVResult = inputs["cv"]
        title = result_title(result, "Calibration")
        if not result.probabilistic:
            note = "Not reported: this model outputs a score, not a probability."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        oof = oof_scores(result)
        measures, curve = ev.calibration(oof["y_true"].to_numpy(), oof["oof_prob"].to_numpy())
        figure = None
        if ctx.shareable_dir is not None:
            from breathlab.report import figdata

            path = ctx.shareable_dir / "calibration.png"
            figdata.make(ctx, "calibration", path, result.label, curve=curve)
            figure = FigureRef(ctx.node_id, title, str(path), result_facts(result, "calibration"))
        notes = (
            "Intercept: calibration-in-the-large (ideal 0); slope: ideal 1 (< 1: predictions too "
            "extreme). Class weights shift probabilities towards balance; the case share of the "
            "data set is not a population prevalence."
        )
        if not measures["slope_estimable"]:
            notes += (
                " Calibration slope not estimable: the out-of-fold scores separate the "
                "classes completely, so the logistic slope has no finite value (Albert & "
                "Anderson 1984)."
            )
            ctx.log.warning("calibration: slope not estimable (perfect separation)")
        frame = pd.DataFrame([{"measure": k, "value": v} for k, v in measures.items()])
        facts = result_facts(
            result, "calibration", **{k: json_number(v) for k, v in measures.items()}
        )
        table = Table(ctx.node_id, title, frame, notes, self.citations, facts)
        return {"table": table, "figure": figure}


class DecisionCurveParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "t_min": DISPLAY,
        "t_max": DISPLAY,
        "step": DISPLAY,
        "report_step": DISPLAY,
    }
    t_min: float = Field(0.05, gt=0, lt=1, description="Lowest threshold probability")
    t_max: float = Field(0.95, gt=0, lt=1, description="Highest threshold probability")
    # NEW: grid resolution of the curve (display choice; finer than any threshold a
    # clinician would name, Vickers & Elkin 2006 plot the curve over a continuous range)
    step: float = Field(0.01, gt=0, lt=0.5, description="Threshold spacing of figure and CSV")
    # NEW: display choice - the report table lists every 5th percentage point only
    report_step: float = Field(
        0.05, gt=0, lt=0.5, description="Threshold spacing of the rows in the report table"
    )


@register_step("eval.decision_curve")
class EvalDecisionCurve(Step):
    """Decision-curve analysis: net benefit of the model vs treat-all / treat-none over
    threshold probabilities, from the out-of-fold probabilities (probabilistic models).

    Not in the standard templates; enable it with::

        pipeline:
          steps:
            - {id: decision_curve, step: eval.decision_curve, after: calibration}
    """

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"cv": CVResultType}
    outputs = {"table": StatTable, "figure": Figure}
    Params = DecisionCurveParams
    evidence = ("vickers2006",)

    def check(self) -> list[str]:
        p: DecisionCurveParams = self.params  # type: ignore[assignment]
        return [] if p.t_min < p.t_max else ["t_min must be below t_max"]

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: DecisionCurveParams = self.params  # type: ignore[assignment]
        result: CVResult = inputs["cv"]
        title = result_title(result, "Decision curve")
        if not result.probabilistic:
            note = (
                "Not reported: this model outputs a score, not a probability; net benefit "
                "needs probabilities."
            )
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        oof = oof_scores(result)
        y, prob = oof["y_true"].to_numpy(), oof["oof_prob"].to_numpy()
        thresholds = np.round(np.arange(p.t_min, p.t_max + p.step / 2, p.step), 10)
        curve = ev.decision_curve(y, prob, thresholds)
        share = float(np.mean(y))
        best = curve["net_benefit_model"] > np.maximum(curve["net_benefit_treat_all"], 0)
        figure = None
        if ctx.shareable_dir is not None:
            from breathlab.report import figdata

            curve.to_csv(ctx.shareable_dir / "decision_curve.csv", index=False)
            path = ctx.shareable_dir / "decision_curve.png"
            figdata.make(ctx, "decision_curve", path, result.label, curve=curve)
            figure = FigureRef(
                ctx.node_id, title, str(path), result_facts(result, "decision_curve")
            )
        on_grid = np.isclose(np.round(thresholds / p.report_step) * p.report_step, thresholds)
        notes = (
            "Net benefit = TP/n - FP/n x t/(1 - t) when everyone with an out-of-fold "
            "probability >= t is treated (Vickers & Elkin 2006); the model is useful at "
            "thresholds where it lies above both treat-all and treat-none. One value per row "
            "(probabilities averaged over the outer repeats); persons with several rows count "
            f"several times. The case share of this data set ({share:.3f}) is not a clinical "
            "prevalence: treat-all and the model's net benefit hold for a population with "
            "this case share only. Class weights shift the probabilities towards balance "
            "(see calibration)."
        )
        facts = result_facts(
            result,
            "decision_curve",
            case_share=json_number(share),
            t_min=p.t_min,
            t_max=p.t_max,
            model_best_share=json_number(best.mean()),
            model_best_from=json_number(thresholds[best].min()) if best.any() else None,
            model_best_to=json_number(thresholds[best].max()) if best.any() else None,
        )
        frame = curve[on_grid].reset_index(drop=True)
        table = Table(ctx.node_id, title, frame, notes, self.citations, facts)
        return {"table": table, "figure": figure}


class PermutationParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "n": own("the smallest attainable p is 1 / (n + 1)", "phipson2010"),
        "n_jobs": TECHNICAL,
    }
    mode: str = Field(
        "full", pattern="^(full|fixed)$", description="full: re-run the whole nested CV"
    )
    n: int = Field(1000, ge=10, description="Permutations; smallest p = 1/(n+1)")
    cv_repeats: int | None = Field(
        None,
        ge=1,
        description="Outer repeats inside the test; default: 1 for full (decided 2026-11-19: "
        "the observed value is recomputed with the same scheme), 5 for fixed",
    )
    n_jobs: int = Field(
        -1,
        description="Parallel permutations (-1: the cores of the run, see `breathlab "
        "resources`; a larger number is capped at them)",
    )


@register_step("eval.permutation")
class EvalPermutation(Step):
    """Permutation test of the mean fold AUC (labels shuffled between subjects, or
    within subjects for paired designs)."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    missing_ok = True  # refits the CV recipe, which imputes in the fold
    inputs = {"data": Dataset, "cv": CVResultType}
    outputs = {"table": StatTable, "figure": Figure}
    outcomes = frozenset({"binary", "multiclass", "continuous"})
    Params = PermutationParams
    # 2: paired: whole conditions swap (replicates stay together); 3: permutations that
    # equal the observed value except for rounding count as ties (0.3.0)
    version = "3"
    evidence = ("ojala2010",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: PermutationParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        result: CVResult = inputs["cv"]
        title = result_title(result, "Permutation test")
        if result.regression:
            varies = pd.Series(result.y).groupby(np.asarray(result.groups)).nunique().max() > 1
            if varies:
                note = (
                    "Not computed: the value changes within persons; permuting it between "
                    "persons would not keep each person's values together."
                )
                return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        if data.role == "negative_control":
            note = (
                "No p-value for a negative-control contrast (DESIGN §5.3); "
                "read its AUC as an equivalence check."
            )
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        out = ev.permutation_test(
            data.X.to_numpy(),
            result,
            p.mode,
            p.n,
            p.cv_repeats if p.cv_repeats is not None else (1 if p.mode == "full" else 5),
            ctx.seed % (2**31),
            p.n_jobs,
            ctx.progress,
            ctx.cancel_event,
        )
        ctx.check_cancelled()
        null = out.pop("null")
        params = out.pop("fixed_params")
        frame = pd.DataFrame([{"quantity": k, "value": v} for k, v in out.items()])
        notes = (
            "full: each permutation repeats tuning and threshold selection. "
            if p.mode == "full"
            else f"fixed: one configuration from the outer folds ({params}); chosen with the real "
            "labels, so the p-value is approximate (likely too small). "
        ) + f"Permutation unit: {out['permutation_unit']}."
        figure = None
        if ctx.shareable_dir is not None:
            from breathlab.report import figdata

            path = ctx.shareable_dir / "permutation.png"
            figdata.make(
                ctx,
                "permutation",
                path,
                result.label,
                null=np.asarray(null, dtype=float),
                observed=float(out["observed"]),
                p=float(out["p_value"]),
            )
            figure = FigureRef(ctx.node_id, title, str(path), result_facts(result, "permutation"))
        ctx.log.info(
            "permutation test (%s, n=%d): p = %.4g", p.mode, out["n_permutations"], out["p_value"]
        )
        facts = result_facts(
            result,
            "permutation",
            p=json_number(out["p_value"]),
            n=int(out["n_permutations"]),
            mode=p.mode,
            unit=str(out["permutation_unit"]),
        )
        table = Table(ctx.node_id, title, frame, notes, self.citations, facts)
        return {"table": table, "figure": figure}


# --- explanation / description -------------------------------------------------------
class ImportanceParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "top_k": own("how many features count as the top ones"),
        "show": DISPLAY,
    }
    top_k: int = Field(
        20, ge=1, description="Stability: share of folds with the feature in the top k"
    )
    show: int = Field(30, ge=1, description="Rows in the report")


@register_step("explain.importance")
class ExplainImportance(Step):
    """Model importances averaged over the outer folds, with top-k stability."""

    stage = Stage.EXPLAIN
    scope = Scope.POST_HOC
    evidence = (
        Evidence("breiman2001", note="random forest", claim="impurity importance"),
        Evidence("strobl2007", note="random forest"),
        "nogueira2018",
    )
    inputs = {"cv": CVResultType}
    outputs = {"table": StatTable}
    outcomes = frozenset({"binary", "multiclass", "continuous"})
    Params = ImportanceParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: ImportanceParams = self.params  # type: ignore[assignment]
        result: CVResult = inputs["cv"]
        table = st.aggregate_importances(result.folds, result.feature_names, p.top_k)
        title = result_title(result, "Feature importance")
        selections = [f["selected"] for f in result.folds if f.get("selected") is not None]
        if table.empty and not selections:
            return {"table": Table(ctx.node_id, title, table, "The model has no importances.")}
        notes = (
            "Impurity importances (RF) or |coefficients|; descriptive, unstable with "
            "correlated features."
            if not table.empty
            else "The model has no importances; the table lists how often each feature was used."
        )
        facts: dict[str, Any] = {}
        citations: tuple[str, ...] = ()
        if selections:
            Z = np.vstack(selections)
            frequency = pd.DataFrame(
                {"feature": result.feature_names, "selected_frac": Z.mean(axis=0)}
            )
            table = (
                frequency.sort_values("selected_frac", ascending=False)
                if table.empty
                else table.merge(frequency, on="feature", how="left")
            ).reset_index(drop=True)
            stability = st.selection_stability(Z)
            facts = {
                "kind": "selection",
                "stability": json_number(stability["stability"]),
                "stability_low": json_number(stability["low"]),
                "stability_high": json_number(stability["high"]),
                "fits": len(selections),
                "mean_selected": float(Z.sum(axis=1).mean()),
            }
            notes += (
                f" selected_frac: share of the {len(selections)} outer fits whose model used "
                f"the feature (on average {facts['mean_selected']:.1f} of "
                f"{Z.shape[1]}). Stability of the selection (Nogueira et al. 2018): "
                f"{stability['stability']:.2f} (95% CI {stability['low']:.2f} to "
                f"{stability['high']:.2f}); 0 = no better than random selections of that "
                "size, 1 = the same features in every fit. The outer fits share training "
                "rows, so this describes the procedure on this data set. A feature used "
                "often is not therefore a marker."
            )
            citations = (cite("nogueira2018"),)
        if ctx.shareable_dir is not None:
            table.to_csv(ctx.shareable_dir / "importances.csv", index=False)
        return {"table": Table(ctx.node_id, title, table.head(p.show), notes, citations, facts)}


class UnivariateParams(ScreenParams, AucIntervalParams):
    basis: ClassVar[dict[str, Basis]] = {"level": LEVEL}
    unit: str = Field(
        "subject",
        pattern="^(subject|row)$",
        description="subject: one value per person (rows averaged); row: every measurement",
    )
    detection: str = Field(
        "auto",
        pattern="^(auto|on|off)$",
        description="Fisher test on 'value > 0': auto = only for MS bins (a positive "
        "residual after background subtraction); eNose responses are ratios around 1, "
        "where a positive value is no detection",
    )
    level: float = Field(0.95, gt=0.5, lt=1, description="Confidence level of the intervals")
    parametric: bool = Field(
        False,
        description="Also Hedges' g with its interval and Welch's t-test (on log(x + eps) "
        "when the features are non-negative)",
    )
    equivalence: float | None = Field(
        None,
        gt=0,
        lt=1,
        description="Equivalence bound in Cliff's delta units (smallest effect of interest; "
        "no default): a feature is equivalent when the (1 - 2 alpha) interval of delta "
        "lies inside (-bound, bound) (TOST, Lakens 2017)",
    )


def detection_defined(info: pd.DataFrame) -> bool:
    """'value > 0' means something only for MS bins (signal above the background)."""
    return "kind" in info and len(info) > 0 and bool((info["kind"] == "ms_bin").all())


@register_step("explain.univariate")
class ExplainUnivariate(Step):
    """Per-feature Mann-Whitney U (with Cliff's delta) and Fisher (detection) tests,
    adjusted for multiple testing (descriptive)."""

    stage = Stage.EXPLAIN
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    designs = frozenset({"independent", "repeated"})
    design_note = "the screen assumes independent groups"
    requires = frozenset({"labels"})
    inputs = {"data": Dataset}
    outputs = {"table": StatTable}
    Params = UnivariateParams
    # 3: detection test only where 'value > 0' is defined (MS bins); 4: intervals of the
    # effect sizes, optional Hedges' g / Welch and equivalence (M16 part B); 5: exact ranks
    # of the Hodges-Lehmann interval in small groups, interval of delta from the logit
    # scale (0.3.0)
    version = "5"
    evidence = ("benjamini1995", "cliff1993")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: UnivariateParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        if within_person(data.design):
            note = (
                "Not computed: the screen assumes independent groups; the contrast compares "
                f"within persons ({data.design})."
            )
            return {
                "table": Table(
                    ctx.node_id, f"Univariate screen: {data.contrast}", pd.DataFrame(), note
                )
            }
        X, y = data.X, data.y
        if p.unit == "subject":
            X, y = st.per_subject(X, y, data.groups)
        detection = p.detection == "on" or (p.detection == "auto" and detection_defined(data.info))
        table = st.univariate_screen(
            X,
            y,
            p.alpha,
            p.correction,
            detection,
            p.level,
            equivalence=p.equivalence,
            interval=p.interval,
        )
        logged = False
        no_welch = 0
        if p.parametric:
            values = X.to_numpy(dtype=float)
            logged = not (values < 0).any()
            Xp = (
                pd.DataFrame(
                    LogTransformer().fit(values).transform(values), index=X.index, columns=X.columns
                )
                if logged
                else X
            )
            extra = st.parametric_screen(Xp, y, p.alpha, p.correction, p.level)
            no_welch = int(extra["p_welch"].isna().sum())
            table = table.merge(extra, on="feature", how="left")
        if ctx.shareable_dir is not None:
            table.to_csv(ctx.shareable_dir / "univariate.csv", index=False)
        level = "FDR" if p.correction in ("bh", "by") else "FWER"
        n_mwu = int(table["significant_mwu"].sum())
        if detection:
            found = (
                f"{n_mwu} (values, Mann-Whitney U), "
                f"{int(table['significant_fisher'].sum())} (detection, Fisher). Detection = "
                "value > 0 (for MS bins after background subtraction: a positive residual, "
                "not a validated limit of detection). The two screens are separate test "
                "families, each adjusted on its own - not a joint FDR over both lists."
            )
        else:
            found = f"{n_mwu} (values, Mann-Whitney U). No detection test: " + (
                "switched off."
                if p.detection == "off"
                else "'value > 0' is defined only for MS bins (eNose responses are ratios "
                "around 1)."
            )
        notes = (
            f"{len(table)} features, unit = {p.unit}; significant at {level} {p.alpha}: "
            f"{found} Descriptive only - never used to select features for the model."
            f" q = p-value adjusted by {CORRECTION_NAMES[p.correction]}. Cliff's delta = "
            "2 x univariate AUC - 1 (> 0: higher in cases), delta_low / delta_high = 2 x the "
            f"{ev.DELONG[p.interval]} {100 * p.level:.0f}% interval of the AUC - 1 "
            + (
                "(empty where the values of the groups do not overlap)"
                if p.interval == "logit"
                else "(too narrow in small groups and for a delta near 1 or -1)"
            )
            + "; hl_shift = Hodges-Lehmann shift case minus control "
            "(median of all pairwise differences) with its rank interval hl_low / hl_high "
            "(Bauer 1972)."
            + (
                f" hedges_g (bias-corrected, with interval) and Welch's t-test (q_welch, its "
                f"own test family) on {'log(x + eps)' if logged else 'the values as given'}."
                if p.parametric
                else ""
            )
            + (
                f" No Welch test for {no_welch} of them (no variance within the groups, or a "
                "group of one person)."
                if no_welch
                else ""
            )
            + (
                f" equivalent = the {100 * (1 - 2 * p.alpha):.0f}% interval of delta lies inside "
                f"+-{p.equivalence} (TOST, Lakens 2017); {int(table['equivalent'].sum())} "
                "features."
                if p.equivalence is not None
                else " A p-value above the level does not show that there is no difference "
                "(set 'equivalence' for an equivalence test)."
            )
        )
        citations = (
            cite(CORRECTION_SOURCE[p.correction]),
            cite("cliff1993"),
            cite("delong1988"),
            cite("hodges1963"),
            cite("bauer1972"),
        )
        if p.parametric:
            citations = (*citations, cite("hedges1981"), cite("hedges1985"))
            citations = (*citations, cite("welch1947"))
        if p.equivalence is not None:
            citations = (*citations, cite("lakens2017"))
        return {
            "table": Table(
                ctx.node_id,
                f"Univariate screen: {data.contrast}",
                table.head(p.show),
                notes,
                citations,
            )
        }


_TECHNICAL = {
    "measurement_ids",
    "n_measurements",
    "subject_id",
    "modality",
    "replicate",
    "timepoint",
    "acquired_at",
    "device_id",
    "firmware",
    "polarity",
    "rerun",
    "sample_role",  # set by breathlab (dev log M19 A)
}


class GroupParams(AucIntervalParams):
    variables: list[str] | None = Field(
        None,
        description="Variables to compare. Default: subject characteristics from label "
        "tables / manual entries; fields read from file names, headers or constants are "
        "technical and only compared when listed here",
    )


def file_fields(config: Any) -> set[str]:
    """Fields that come from file names / folders, file headers or constants."""
    names: set[str] = set()
    for source in getattr(config, "sources", None) or []:
        for layout in source.layouts:
            names.update(re.findall(r"\{([A-Za-z][A-Za-z0-9_]*)[:}]", layout))
        names.update(source.from_header)
        names.update(source.constants)
    return names


def default_characteristics(rows: pd.DataFrame, config: Any) -> list[str]:
    technical = _TECHNICAL | file_fields(config)
    return [c for c in rows.columns if c not in technical]


def within_subject_varying(rows: pd.DataFrame, groups: pd.Series, columns: list[str]) -> list[str]:
    """Non-numeric columns with more than one value within a subject (measurement-level,
    e.g. a tube number): a per-subject summary would pick an arbitrary value."""
    out = []
    for column in columns:
        values = rows[column]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            continue
        if (values.astype("string").groupby(groups).nunique(dropna=True) > 1).any():
            out.append(column)
    return out


@register_step("describe.groups")
class DescribeGroups(Step):
    """Case vs control characteristics per subject (median [IQR] / counts, tests, SMD,
    Cliff's delta)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"data": Dataset}
    outputs = {"table": StatTable}
    Params = GroupParams
    # 3: paired contrasts: no per-person label from the first row; 4: interval of
    # Cliff's delta, Cramér's V (M16 part B); 5: that interval from the logit scale, a group
    # without data is named (0.3.0)
    version = "5"
    evidence = (
        "austin2009",
        "cliff1993",
        "wilcoxon1945",
        "delong1988",
        "cramer1946",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: GroupParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        columns = p.variables or default_characteristics(data.rows, ctx.config)
        missing = [c for c in columns if c not in data.rows.columns]
        if missing:
            raise AnalysisError(f"unknown variables: {', '.join(missing)}")
        paired = within_person(data.design)
        # paired: the same person is in both groups, so "within a measurement occasion"
        # means within a person and group
        units = data.groups + "|" + data.y.astype(str) if paired else data.groups
        varying = within_subject_varying(data.rows, units, columns)
        columns = [c for c in columns if c not in varying]
        n_subjects = int(data.groups.nunique())
        if not columns:
            table = pd.DataFrame(columns=["variable", "level", "case", "control", "test", "p"])
        elif paired:
            table = st.compare_paired(data.rows[columns], data.y, data.groups)
        else:
            frame, y = st.per_subject(data.rows[columns], data.y, data.groups)
            table = st.compare_groups(frame, y, p.interval)
        notes = (
            ""
            if columns
            else "No subject characteristics available (e.g. age, sex from a label table). "
            "Fields from file names are technical and only compared when listed under "
            "'variables'. "
        )
        if paired:
            notes += (
                f"Paired contrast: the same persons ({n_subjects}) in both groups. Properties "
                "of the person (constant over the visits) are summarised once ('all "
                "persons') and not compared; values that differ between the groups are "
                "averaged per person and group and compared with the Wilcoxon signed-rank "
                "test of the within-person differences (numeric only). p-values "
                "descriptive, unadjusted."
            )
            where = "within a person and group"
        else:
            notes += (
                f"One row per subject ({n_subjects}); p-values descriptive, unadjusted. "
                "|SMD| > 0.1 is a common flag for imbalance. Cliff's delta (numeric "
                "variables, next to the Mann-Whitney test) = P(case > control) - "
                "P(case < control), from -1 to 1, delta_ci its 95% interval (2 x the "
                f"{ev.DELONG[p.interval]} interval of the AUC - 1). cramers_v (categorical "
                "variables) from 0 to 1. "
                "Chi-squared only where Cochran's rule holds (Cochran 1954)."
            )
            where = "within a subject"
        if varying:
            notes += (
                f" Not compared, differ {where} (measurement-level): " + ", ".join(varying) + "."
            )
        return {
            "table": Table(
                ctx.node_id, f"Characteristics: {data.contrast}", table, notes, self.citations
            )
        }


def _paired_difference(
    primary: pd.DataFrame, other: pd.DataFrame, p: AucParams, seed: int
) -> dict[str, Any]:
    """AUC(other) - AUC(primary) on the same rows (out-of-fold scores): paired bootstrap
    over persons; DeLong paired test only when every person has one row."""
    other = other.set_index("row_id").reindex(primary["row_id"])
    same = (
        len(primary) == len(other)
        and other["y_true"].notna().all()
        and (other["y_true"].to_numpy() == primary["y_true"].to_numpy()).all()
        and (other["group"].to_numpy() == primary["group"].to_numpy()).all()
    )
    if not same:
        return {"ci_method": "not comparable (different rows)"}
    y, groups = primary["y_true"].to_numpy(), primary["group"].to_numpy()
    a, b = primary["oof_prob"].to_numpy(), other["oof_prob"].to_numpy()
    diff, lo, hi, n_ok = ev.bootstrap_auc_difference(y, a, b, groups, p.n_boot, seed, p.level)
    out = {
        "auc_difference": diff,
        "ci_low": lo,
        "ci_high": hi,
        "ci_method": f"paired person bootstrap ({n_ok} resamples)"
        if n_ok
        else "not estimable (both AUCs are 1 or 0)",
        "p_delong": np.nan,
    }
    if len(np.unique(groups)) == len(groups):
        out["p_delong"] = ev.delong_paired_test(y, a, b, p.level)["p"]
    return out


class CompareParams(AucParams):
    thresholds: list[float] = Field(
        default_factory=list,
        description="Threshold probabilities for the net-benefit difference (a clinical "
        "choice, no default), e.g. [0.1, 0.2]",
    )

    @field_validator("thresholds")
    @classmethod
    def _in_range(cls, value: list[float]) -> list[float]:
        if any(not 0 < t < 1 for t in value):
            raise ValueError("thresholds lie between 0 and 1")
        return value


def _net_benefit_difference(
    base: tuple[CVResult, pd.DataFrame],
    other: tuple[CVResult, pd.DataFrame],
    p: CompareParams,
    seed: int,
) -> list[dict[str, Any]]:
    """Net benefit of the comparison model minus the primary model per threshold."""
    primary, compared = base[1], other[1].set_index("row_id").reindex(base[1]["row_id"])
    if compared["oof_prob"].isna().any():
        return []
    y, groups = primary["y_true"].to_numpy(), primary["group"].to_numpy()
    a, b = primary["oof_prob"].to_numpy(), compared["oof_prob"].to_numpy()
    rows = []
    for t in p.thresholds:
        grid = np.array([t])

        def diff(idx: np.ndarray, t_grid: np.ndarray = grid) -> float:
            nb_a = ev.decision_curve(y[idx], a[idx], t_grid)["net_benefit_model"].iloc[0]
            nb_b = ev.decision_curve(y[idx], b[idx], t_grid)["net_benefit_model"].iloc[0]
            return float(nb_b - nb_a)

        lo, hi, _n = ev.subject_bootstrap_ci(diff, y, groups, p.n_boot, seed, p.level)
        rows.append(
            {
                "model": other[0].label,
                "primary_model": base[0].label,
                "threshold": t,
                "net_benefit_primary": float(
                    ev.decision_curve(y, a, grid)["net_benefit_model"].iloc[0]
                ),
                "net_benefit_model": float(
                    ev.decision_curve(y, b, grid)["net_benefit_model"].iloc[0]
                ),
                "difference": diff(np.arange(len(y))),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return rows


def _mcnemar(primary: CVResult, other: CVResult) -> dict[str, Any]:
    """McNemar mid-p of the correct classifications of two models on the same units."""
    if not all("threshold" in f for r in (primary, other) for f in r.folds):
        return {}  # results without tuned thresholds (e.g. built from scores only)
    a, b = ev.oof_classification(primary), ev.oof_classification(other)
    if list(a["row_id"]) != list(b["row_id"]) or a["group"].duplicated().any():
        return {}
    right_a = (a["y_true"] == a["y_pred"]).to_numpy()
    right_b = (b["y_true"] == b["y_pred"]).to_numpy()
    only_a, only_b, p = ev.mcnemar_mid_p(right_a, right_b)
    return {"mcnemar_only_primary": only_a, "mcnemar_only_model": only_b, "p_mcnemar": p}


def _bootstrap_progress(ctx: StepContext) -> Callable[[int, int], None]:
    """The resamples of a bootstrap as progress of the step (dev log R13)."""

    def hook(done: int, total: int) -> None:
        ctx.progress(
            done / total, f"bootstrap {done}/{total}", done=done, total=total, unit="resample"
        )

    return hook


@register_step("compare.models")
class CompareModels(Step):
    """Side-by-side performance of several CV results and the AUC difference of each
    comparison model vs the primary model (sensitivity analysis only: the primary model
    is fixed in advance and never replaced by the best one)."""

    stage = Stage.COMPARE
    scope = Scope.POST_HOC
    inputs = {"cv": Input(CVResultType, many=True)}
    outputs = {"table": StatTable, "net_benefit": StatTable}
    Params = CompareParams
    # 2: AUC difference vs the primary model; 3: McNemar (M16 part E); 4: no interval of
    # the difference when both AUCs are 1 or 0 (0.3.0)
    version = "4"
    evidence = (
        "delong1988",
        ModelNestedCV.evidence[0],
        "mcnemar1947",
        "fagerland2013",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: CompareParams = self.params  # type: ignore[assignment]
        results = list(inputs["cv"])
        oofs = [oof_scores(r) for r in results]
        benefit_rows: list[dict[str, Any]] = []
        primaries: dict[str, tuple[CVResult, pd.DataFrame]] = {}
        for result, oof in zip(results, oofs, strict=True):
            if result.primary:
                primaries.setdefault(result.contrast, (result, oof))
        rows, compared = [], []
        for number, (result, oof) in enumerate(zip(results, oofs, strict=True)):
            if not result.primary:
                ctx.progress(
                    number / len(results),
                    f"model {result.label}",
                    done=number,
                    total=len(results),
                    unit="model",
                )
            aucs = np.array([f["auc"] for f in result.folds], dtype=float)
            row: dict[str, Any] = {
                "model": result.label,
                "role": "primary" if result.primary else "comparison",
                "contrast": result.contrast,
                "mean_fold_auc": np.nanmean(aucs),
                "sd_fold_auc": np.nanstd(aucs, ddof=1),
                "pooled_oof_auc": roc_auc_score(oof["y_true"], oof["oof_prob"]),
                "auc_difference": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "ci_method": "",
                "p_delong": np.nan,
                "mcnemar_only_primary": np.nan,
                "mcnemar_only_model": np.nan,
                "p_mcnemar": np.nan,
            }
            base = primaries.get(result.contrast)
            if result.primary:
                row["ci_method"] = "reference"
            elif base is None:
                row["ci_method"] = "no primary model for this contrast"
            else:
                row.update(_paired_difference(base[1], oof, p, ctx.seed % (2**31)))
                row.update(_mcnemar(base[0], result))
                if p.thresholds and base[0].probabilistic and result.probabilistic:
                    benefit_rows += _net_benefit_difference(
                        base, (result, oof), p, ctx.seed % (2**31)
                    )
                compared.append(
                    {
                        "contrast": result.contrast,
                        "primary_model": base[0].label,
                        "model": result.label,
                        "comparable": bool(np.isfinite(row["auc_difference"])),
                        **{
                            k: json_number(row[k])
                            for k in (
                                "auc_difference",
                                "ci_low",
                                "ci_high",
                                "p_delong",
                                "p_mcnemar",
                            )
                        },
                        "level": p.level,
                    }
                )
            rows.append(row)
        notes = (
            "Model comparison is a sensitivity analysis; selecting the best model afterwards "
            "would bias the estimate upwards (Varma & Simon 2006)."
            " auc_difference = pooled out-of-fold AUC of the comparison model minus that of "
            f"the primary model on the same rows; {100 * p.level:.0f}% CI from a paired "
            "bootstrap over persons (each resample draws persons once and scores both models "
            "on the same rows). DeLong's paired test (DeLong et al. 1988) only when every "
            "person has one row. Not adjusted for several comparisons; the CIs treat the "
            "fitted models as fixed. A comparison never replaces the pre-specified primary "
            "model, whatever the difference (DESIGN §5.3)."
            " McNemar's test (mid-p, Fagerland et al. 2013) compares the correct / wrong "
            "classifications of both models at their tuned thresholds on the same units "
            "(mcnemar_only_primary / mcnemar_only_model: units only that model classified "
            "correctly); computed only when every person has one unit."
        )
        benefit = (
            Table(
                ctx.node_id,
                "Added value: net benefit",
                pd.DataFrame(benefit_rows),
                "Net benefit (Vickers & Elkin 2006) = TP/n - FP/n x t / (1 - t) at threshold "
                "probability t, from the out-of-fold probabilities of both models on the "
                "same units; difference = comparison model minus primary model, "
                f"{100 * p.level:.0f}% interval from a paired person bootstrap. Thresholds as "
                "set in the step (a clinical choice). The case share of the data set is not a "
                "prevalence, so the net benefit describes these data.",
                (cite("vickers2006"),),
                {
                    "kind": "net_benefit_difference",
                    "rows": [
                        {k: json_number(v) if isinstance(v, float) else v for k, v in r.items()}
                        | {"level": p.level}
                        for r in benefit_rows
                    ],
                },
            )
            if benefit_rows
            else None
        )
        return {
            "net_benefit": benefit,
            "table": Table(
                ctx.node_id,
                "Model comparison",
                pd.DataFrame(rows),
                notes,
                self.citations,
                {"kind": "model_comparison", "comparisons": compared},
            ),
        }


# --- several classes (M17 part D) ------------------------------------------------------
def _multiclass_auc(result: CVResult, p: AucParams, ctx: StepContext) -> dict[str, Any]:
    table = mc.auc_table(result, p.n_boot, ctx.seed % (2**31), p.level)
    notes = (
        f"Hand & Till's multi-class AUC ({len(result.classes or [])} classes: "
        f"{', '.join(result.classes or [])}): the AUC of every pair of classes, averaged "
        "over the pairs; 0.5 = chance. Pooled = out-of-fold class probabilities averaged "
        "over the repeats; folds whose test part lacks a class have no AUC."
        + interval_note(float(table["value"].iloc[1]), "logit")
    )
    facts = result_facts(
        result,
        "discrimination",
        value=json_number(table["value"].iloc[1]),
        ci_low=json_number(table["ci_low"].iloc[1]),
        ci_high=json_number(table["ci_high"].iloc[1]),
        level=p.level,
        mean_fold=json_number(table["value"].iloc[0]),
        unit=result.unit,
        classes=result.classes,
        multiclass=True,
    )
    title = result_title(result, "Discrimination")
    return {
        "table": Table(ctx.node_id, title, table, notes, (cite("hand2001"),), facts),
        "figure": None,
    }


def _multiclass_classification(result: CVResult, level: float, ctx: StepContext) -> dict[str, Any]:
    confusion, table = mc.classification_tables(result, 2000, ctx.seed % (2**31), level)
    notes = (
        "The out-of-fold class is the one with the highest probability (averaged over the "
        "repeats); there is no threshold. sensitivity <class> = share of that class "
        "classified correctly, precision <class> = share of those predicted as the class "
        "that are of it; balanced accuracy = mean sensitivity over the classes. Precision "
        f"depends on the class shares of this data set. Intervals at {100 * level:.0f}%."
    )
    facts = result_facts(
        result,
        "classification",
        measures={
            r["measure"]: {k: json_number(r[k]) for k in ("estimate", "ci_low", "ci_high")}
            for r in table.to_dict("records")
        },
        level=level,
    )
    return {
        "table": Table(
            ctx.node_id,
            result_title(result, "Classification (several classes)"),
            table,
            notes,
            (cite("wilson1927"),),
            facts,
        ),
        "confusion": Table(
            ctx.node_id,
            result_title(result, "Confusion matrix"),
            confusion,
            "Rows: true class; columns: out-of-fold class (evaluation units).",
        ),
    }


@register_step("eval.regression")
class EvalRegression(Step):
    """Prediction of a continuous outcome: RMSE, MAE, out-of-sample R², calibration in
    the large and slope from the pooled out-of-fold predictions, with person-bootstrap
    intervals."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"cv": CVResultType}
    outputs = {"table": StatTable}
    Params = AucParams
    outcomes = frozenset({"continuous"})
    version = "2"  # the person bootstrap gives intervals (0.3.0)
    evidence = ("archer2021",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: AucParams = self.params  # type: ignore[assignment]
        result: CVResult = inputs["cv"]
        table = rg.regression_table(result, p.n_boot, ctx.seed % (2**31), p.level)
        notes = (
            "From the out-of-fold predictions (averaged over the repeats; persons the model "
            "never saw). R² = 1 - squared error / variance of the value: 0 = no better than "
            "predicting the mean, negative = worse. Calibration in the large = mean of value "
            "minus prediction (ideal 0); slope = value regressed on the prediction (ideal 1; "
            "< 1: predictions too extreme). Measures as named by Archer et al. 2021 for "
            f"validating models with a continuous outcome; {100 * p.level:.0f}% intervals "
            "from a person bootstrap (column resamples: how many could be used)."
        )
        values = {r["measure"]: r for r in table.to_dict("records")}
        facts = result_facts(
            result,
            "regression",
            **{
                k: {
                    "value": json_number(v["value"]),
                    "ci_low": json_number(v["ci_low"]),
                    "ci_high": json_number(v["ci_high"]),
                }
                for k, v in values.items()
            },
            level=p.level,
        )
        title = result_title(result, "Prediction of the value")
        return {"table": Table(ctx.node_id, title, table, notes, self.citations, facts)}
