"""Engine test steps on synthetic data (``demo.*``): they exercise the engine, the CLI,
the job queue and the UI end to end without study data.

They are *not* analysis methods and not part of the package (dev log R2): the tests
load this module as a plugin under development (``BREATHLAB_PLUGINS``, see
``conftest.py``); ``tests/templates/demo.yaml`` is their pipeline template.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import (
    BlockStep,
    BoundChild,
    InFoldStep,
    Step,
    StepContext,
    StepParams,
)
from breathlab.pipeline.types import (
    CVResult,
    FeatureMatrix,
    Input,
    Labels,
    Report,
    Scope,
    Stage,
    StatTable,
)


@register_step("demo.generate")
class Generate(Step):
    """Synthetic two-class data with replicate measurements per subject."""

    stage = Stage.INGEST
    scope = Scope.PER_SAMPLE
    outputs = {"features": FeatureMatrix, "labels": Labels}
    hidden = True

    class Params(StepParams):
        n_subjects: int = Field(40, ge=4, description="Subjects (half cases, half controls)")
        replicates: int = Field(2, ge=1, description="Measurements per subject")
        n_features: int = Field(20, ge=2)
        n_informative: int = Field(3, ge=0)
        effect: float = Field(0.5, ge=0, description="Mean shift of informative features")

    def check(self) -> list[str]:
        p = self.params
        assert isinstance(p, self.Params)
        if p.n_informative > p.n_features:
            return ["n_informative must not exceed n_features"]
        return []

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p = self.params
        assert isinstance(p, self.Params)
        rng = np.random.default_rng(ctx.seed)
        subject_y = np.array([0, 1] * (p.n_subjects // 2) + [0] * (p.n_subjects % 2))
        subject_mean = rng.normal(0.0, 0.5, size=(p.n_subjects, p.n_features))
        subject_mean[:, : p.n_informative] += np.outer(
            subject_y, np.full(p.n_informative, p.effect)
        )
        rows, ids, ys, groups = [], [], [], []
        for s in range(p.n_subjects):
            for r in range(p.replicates):
                rows.append(subject_mean[s] + rng.normal(0.0, 0.3, size=p.n_features))
                ids.append(f"m{s:03d}_{r}")
                ys.append(int(subject_y[s]))
                groups.append(f"s{s:03d}")
        index = pd.Index(ids, name="measurement_id")
        features = pd.DataFrame(
            np.exp(np.array(rows)),
            index=index,
            columns=[f"f{j:02d}" for j in range(p.n_features)],
        )
        labels = pd.DataFrame({"y": ys, "group": groups}, index=index)
        ctx.log.info("generated %d measurements x %d features", *features.shape)
        return {"features": features, "labels": labels}


@register_step("demo.log")
class LogTransform(Step):
    """Natural log of positive features (per sample, label-free)."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    hidden = True

    class Params(StepParams):
        eps: float = Field(1e-6, gt=0)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        eps = self.params.eps  # type: ignore[attr-defined]
        return {"features": np.log(inputs["features"].clip(lower=0) + eps)}


@register_step("demo.variance_filter")
class VarianceFilter(Step):
    """Keep the features with the highest variance over all samples (label-free)."""

    stage = Stage.FILTER
    scope = Scope.GLOBAL_UNSUPERVISED
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    hidden = True

    class Params(StepParams):
        keep: int = Field(10, ge=1)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        features: pd.DataFrame = inputs["features"]
        keep = min(self.params.keep, features.shape[1])  # type: ignore[attr-defined]
        columns = features.var().sort_values(ascending=False).index[:keep]
        ctx.log.info("variance filter: %d -> %d features", features.shape[1], keep)
        return {"features": features[sorted(columns)]}


@register_step("demo.group_means")
class GroupMeans(Step):
    """Mean of each feature per class (descriptive; never feeds the model)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "labels": Labels}
    outputs = {"table": StatTable}
    hidden = True

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        features: pd.DataFrame = inputs["features"]
        y = inputs["labels"]["y"]
        table = features.groupby(y.values).mean().T
        table.columns = [f"mean_class_{c}" for c in table.columns]
        return {"table": table}


@register_step("demo.standardise")
class Standardise(InFoldStep):
    """Z-scaling fitted on the training part of each fold."""

    stage = Stage.PREPROCESS
    role = "transform"
    hidden = True

    def build(self, seed: int = 0) -> Any:
        return StandardScaler()


@register_step("demo.logistic")
class Logistic(InFoldStep):
    """L2 logistic regression (demo model)."""

    stage = Stage.MODEL
    role = "estimator"
    hidden = True

    class Params(StepParams):
        C: float = Field(1.0, gt=0)

    def build(self, seed: int = 0) -> Any:
        return LogisticRegression(C=self.params.C, max_iter=1000)  # type: ignore[attr-defined]


@register_step("demo.cv")
class DemoCV(BlockStep):
    """Repeated stratified group k-fold CV of the nested steps (subjects kept together)."""

    inputs = {"features": FeatureMatrix, "labels": Labels}
    outputs = {"cv": CVResult}
    hidden = True

    class Params(StepParams):
        k: int = Field(5, ge=2)
        repeats: int = Field(1, ge=1)

    def run_block(
        self, inputs: dict[str, Any], ctx: StepContext, children: Sequence[BoundChild]
    ) -> dict[str, Any]:
        p = self.params
        assert isinstance(p, self.Params)
        X = inputs["features"].to_numpy()
        labels = inputs["labels"]
        y, groups = labels["y"].to_numpy(), labels["group"].to_numpy()
        folds, oof = [], []
        total = p.k * p.repeats
        for repeat in range(p.repeats):
            splitter = StratifiedGroupKFold(
                n_splits=p.k, shuffle=True, random_state=ctx.seed + repeat
            )
            for fold, (train, test) in enumerate(splitter.split(X, y, groups)):
                model = SkPipeline([(c.id, c.step.build()) for c in children])
                model.fit(X[train], y[train])
                score = model.predict_proba(X[test])[:, 1]
                auc = roc_auc_score(y[test], score) if len(set(y[test])) == 2 else float("nan")
                folds.append({"repeat": repeat, "fold": fold, "auc": auc, "n_test": len(test)})
                oof.append(
                    pd.DataFrame(
                        {"repeat": repeat, "y": y[test], "score": score},
                        index=inputs["features"].index[test],
                    )
                )
                ctx.progress((repeat * p.k + fold + 1) / total, f"fold {len(folds)}/{total}")
        return {"cv": {"folds": pd.DataFrame(folds), "oof": pd.concat(oof)}}


@register_step("demo.cv_summary")
class CVSummary(Step):
    """Mean, SD and pooled out-of-fold AUC of a CV result."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"cv": CVResult}
    outputs = {"table": StatTable}
    hidden = True

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        cv = inputs["cv"]
        folds, oof = cv["folds"], cv["oof"]
        pooled = [roc_auc_score(g["y"], g["score"]) for _, g in oof.groupby("repeat")]
        table = pd.DataFrame(
            {
                "metric": ["fold_auc_mean", "fold_auc_sd", "oof_auc_mean"],
                "value": [folds["auc"].mean(), folds["auc"].std(), float(np.mean(pooled))],
            }
        )
        ctx.log.info("mean fold AUC %.3f", table["value"].iloc[0])
        return {"table": table}


@register_step("demo.wait")
class Wait(Step):
    """Sleep in small slices (tests of progress and cancellation)."""

    stage = Stage.REPORT
    scope = Scope.POST_HOC
    outputs = {"table": StatTable}
    cacheable = False
    hidden = True

    class Params(StepParams):
        seconds: float = Field(1.0, ge=0)
        deaf: bool = Field(False, description="Never look at the cancel request")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        seconds = self.params.seconds  # type: ignore[attr-defined]
        deaf = self.params.deaf  # type: ignore[attr-defined]
        start = time.monotonic()
        while (elapsed := time.monotonic() - start) < seconds:
            if not deaf:
                ctx.progress(elapsed / seconds if seconds else 1.0)
            time.sleep(min(0.05, seconds))
        return {"table": pd.DataFrame({"waited_s": [seconds]})}


@register_step("demo.report")
class DemoReport(Step):
    """Write all upstream tables as Markdown into the shareable folder."""

    stage = Stage.REPORT
    scope = Scope.POST_HOC
    inputs = {"tables": Input(StatTable, many=True)}
    outputs = {"report": Report}
    cacheable = False
    hidden = True

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        parts = ["# Demo report", ""]
        for index, table in enumerate(inputs["tables"]):
            parts += [f"## Table {index + 1}", "", "```", table.to_string(), "```", ""]
        text = "\n".join(parts)
        path = None
        if ctx.shareable_dir is not None:
            path = ctx.shareable_dir / "report.md"
            path.write_text(text, encoding="utf-8")
        return {"report": {"path": str(path) if path else None, "n_tables": len(inputs["tables"])}}
