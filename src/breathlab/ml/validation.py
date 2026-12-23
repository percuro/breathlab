"""Freeze a model, apply it to new data, evaluate it there (dev log M10).

``model.freeze`` fits the procedure the nested CV evaluated on all development rows and
saves it as a package (``ml/frozen.py``). A validation run (a config with a
``validation:`` section) gets its pipeline from the package: the development steps up to
the data set with every global step frozen, ``model.apply`` (nothing is fitted) and
``eval.validation``.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field
from sklearn.metrics import average_precision_score, roc_auc_score

import breathlab
from breathlab.io.files import sha256_json
from breathlab.metadata.split import describe_split
from breathlab.ml import evaluate as ev
from breathlab.ml.cv import CVResult, fit_procedure, fixed_params, per_unit
from breathlab.ml.data import ModelData, occasion_units
from breathlab.ml.frozen import (
    DATA_SECTIONS,
    FORMATS,
    PackageError,
    find_package,
    load_estimator,
    model_file,
    model_format,
    read_meta,
    trust_model,
    write_package,
)
from breathlab.ml.steps import (
    AnalysisError,
    DiscriminationParams,
    ModelNestedCV,
    default_characteristics,
    interval_note,
    within_subject_varying,
)
from breathlab.pipeline.graph import compile_pipeline
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Step, StepContext, StepParams
from breathlab.pipeline.types import (
    CVResult as CVResultType,
)
from breathlab.pipeline.types import (
    Dataset,
    Figure,
    FrozenModel,
    Input,
    MeasurementTable,
    Predictions,
    Scope,
    Stage,
    StatTable,
)
from breathlab.plugins import config_step_types, plugin_steps
from breathlab.qc import checks
from breathlab.qc.health import most_frequent
from breathlab.qc.steps import DriftParams, json_rows, table_of
from breathlab.references import Evidence, cite
from breathlab.results import FigureRef, Table, json_number
from breathlab.stats import tests as st

# Rule of thumb for an external validation: at least 100 events and 100 non-events
# (vergouwe2005; collins2016: a minimum of 100 events, ideally 200; both abstracts seen
# 2026-11-30); riley2024 derive the size from the precision wanted instead, so this is a
# note, never a stop.
MIN_EVENTS = 100
NO_SEPARATION = (
    "the decision threshold was no better than chance on the inner out-of-fold scores (it "
    "found no larger share of the cases than of the controls)"
)

DESIGN_TEXT = {
    "external": "External validation: the frozen model applied to another dataset "
    "(other site, device or period); nothing was refitted.",
    "split": "Validation on a held-out part of the development dataset: the frozen model "
    "applied to measurements kept out of its development; nothing was refitted. This is "
    "not an external validation.",
}


# --- freeze ---------------------------------------------------------------------------
def _plain(value: Any) -> Any:
    """JSON-safe hyperparameter value."""
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _step_config(step: Any) -> dict[str, Any]:
    raw = step.model_dump(mode="json")
    keep = {"id": raw["id"], "step": raw["step"]}
    keep.update({k: raw[k] for k in ("label", "params", "inputs") if raw.get(k)})
    return keep


def upstream_steps(config: Any, node_id: str, data: ModelData) -> tuple[list[dict[str, Any]], str]:
    """Configs of every step the data set of ``node_id`` derives from (config order),
    global steps with their recorded state as ``frozen``; and the data set's step id."""
    pipeline = compile_pipeline(config.pipeline)
    by_id = {n.id: n for n in pipeline.nodes}
    (edge,) = by_id[node_id].inputs["data"]
    needed: set[str] = set()
    stack = [edge.source]
    while stack:
        current = stack.pop()
        if current not in needed:
            needed.add(current)
            stack.extend(e.source for es in by_id[current].inputs.values() for e in es)
    steps = []
    for cfg in config.pipeline.steps:
        if cfg.id not in needed:
            continue
        entry = _step_config(cfg)
        cls = by_id[cfg.id].cls
        if cls is not None and cls.scope == Scope.GLOBAL_UNSUPERVISED:
            if not cls.freezable:
                raise AnalysisError(
                    f"step '{cfg.id}' ({cfg.step}) is fitted on all rows and cannot be "
                    "frozen: on new data it would be fitted again. Fit it inside the CV "
                    "instead (in-fold variant) or remove it."
                )
            state = data.fitted.get(cfg.id)
            if state is None:
                raise AnalysisError(
                    f"step '{cfg.id}' recorded no fitted state; run again without the cache"
                )
            entry.setdefault("params", {})["frozen"] = state
        steps.append(entry)
    return steps, edge.source


def _matrix_hash(data: ModelData) -> str:
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, data.X.columns)).encode())
    digest.update(np.ascontiguousarray(data.X.to_numpy(dtype=float)).tobytes())
    digest.update(np.ascontiguousarray(data.y.to_numpy(dtype=np.int64)).tobytes())
    return digest.hexdigest()


def _params_text(params: dict[str, Any]) -> str:
    return ", ".join(f"{k} = {v}" for k, v in params.items()) or "none tuned"


class FreezeParams(StepParams):
    format: str = Field(
        "skops",
        pattern="^(" + "|".join(FORMATS) + ")$",
        description="How the model is stored: skops (only trusted types are built when "
        "it is loaded) or pickle (for a model skops cannot hold; runs code when loaded, so "
        "whoever validates it must trust the package). dev log M23 A",
    )


@register_step("model.freeze")
class ModelFreeze(Step):
    """Fit the final model on all development rows with the procedure the nested CV
    evaluated (tuning, refit, threshold) and save it as a package for validation on new
    data.

    Add it after the CV block::

        - {id: freeze, step: model.freeze, after: cv}
    """

    stage = Stage.MODEL
    scope = Scope.FINAL_FIT
    missing_ok = True  # refits the CV recipe, which imputes in the fold
    requires = frozenset({"labels"})
    inputs = {
        "data": Dataset,
        "cv": CVResultType,
        "measurements": Input(MeasurementTable, optional=True),  # period, devices
    }
    outputs = {"model": FrozenModel, "table": StatTable}
    Params = FreezeParams
    version = "2"  # thresholds with tied scores; youden always finite (0.3.0)
    cacheable = False  # the package is written into the run folder
    evidence = (
        *ModelNestedCV.evidence,
        Evidence("krstajic2014", claim="the final model is fitted on all data"),
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        data: ModelData = inputs["data"]
        result: CVResult = inputs["cv"]
        if result.contrast != data.contrast or result.row_ids != [str(i) for i in data.X.index]:
            raise AnalysisError("model.freeze needs the data set its CV result was computed on")
        if ctx.workdir is None or ctx.config is None:
            raise AnalysisError("model.freeze needs a run folder")
        if ctx.config.split is not None and ctx.config.split.part != "develop":
            raise AnalysisError("model.freeze runs on the development part of a split")
        steps, data_id = upstream_steps(ctx.config, ctx.node_id, data)
        units = occasion_units(data.rows, data.y)
        X, y, groups = data.X.to_numpy(), data.y.to_numpy(), data.groups.to_numpy()
        try:
            fitted = fit_procedure(X, y, groups, result.children, result.settings, units)
        except ValueError as exc:
            raise AnalysisError(str(exc)) from None
        ctx.check_cancelled()
        dev_rows, dev_scores = per_unit(
            np.arange(len(y)), fitted.estimator.predict_proba(X)[:, 1], units
        )
        casemix = casemix_summary(
            data,
            ctx.config,
            y[dev_rows],
            dev_scores,
            result.probabilistic,
            table_of(inputs.get("measurements")),
        )
        contrast = next(c for c in ctx.config.contrasts if c.name == data.contrast)
        summary = data.summary()
        n_units = len(np.unique(units)) if result.unit == "occasion" else len(y)
        settings = asdict(result.settings)
        settings.pop("n_jobs")
        final = {k: _plain(v) for k, v in fitted.best_params.items()}
        split = ctx.config.split.model_dump(mode="json") if ctx.config.split else None
        meta = {
            "created": datetime.now().isoformat(timespec="seconds"),
            "versions": {
                "breathlab": breathlab.__version__,
                "scikit-learn": package_version("scikit-learn"),
            },
            "plugins": plugin_steps(config_step_types(ctx.config)),  # M23 B
            "label": result.label,
            "primary": result.primary,
            "probabilistic": result.probabilistic,
            "contrast": contrast.model_dump(mode="json"),
            "features": {
                "names": [str(c) for c in data.X.columns],
                "kinds": [
                    str(k)
                    for k in (
                        data.info["kind"] if "kind" in data.info else ["unknown"] * X.shape[1]
                    )
                ],
            },
            "threshold": {
                "value": float(fitted.threshold),
                "rule": result.settings.threshold,
                "min_sensitivity": result.settings.min_sensitivity,
            },
            "unit": result.unit,
            "hyperparameters": final,
            "cv_settings": settings,
            "steps": steps,
            "dataset_node": data_id,
            "development": {
                **{k: v for k, v in summary.items() if k not in ("contrast", "role")},
                "units": n_units,
                "case_share_units": float(
                    np.mean(per_unit(np.arange(len(y)), y.astype(float), units)[1])
                ),
            },
            "split": split,
            "casemix": casemix,  # aggregates only (eval.casemix compares them)
            # a split validation reads the same data with the other part of the split
            "data_config": ctx.config.model_dump(mode="json", include=set(DATA_SECTIONS))
            if split
            else None,
            "hashes": {
                "config": sha256_json(ctx.config.model_dump(mode="json")),
                "training_data": _matrix_hash(data),
            },
        }
        try:
            meta = write_package(
                ctx.workdir,
                fitted.estimator,
                meta,
                self.params.format,  # type: ignore[attr-defined]
            )
        except PackageError as exc:
            raise AnalysisError(f"model.freeze: {exc}") from None
        if meta["format"] == "pickle":  # made here by this person: trusted here (M23 E)
            trust_model(meta)
        package_id = meta["hashes"]["model"][:12]
        (ctx.workdir / "model_card.md").write_text(model_card(meta, result), encoding="utf-8")
        ctx.log.info(
            "frozen model %s: %d rows, %d features, threshold %.3f (%s); package %s",
            result.label,
            len(y),
            X.shape[1],
            fitted.threshold,
            result.settings.threshold,
            package_id,
        )
        if not fitted.separates:
            ctx.log.warning("frozen model %s: %s", result.label, NO_SEPARATION)
        frozen = [s["id"] for s in steps if "frozen" in s.get("params", {})]
        rows = [
            ("model", f"{result.label} ({'primary' if result.primary else 'comparison'})"),
            ("contrast", data.contrast),
            (
                "development rows (case / control)",
                f"{summary['case_rows']} / {summary['control_rows']}",
            ),
            (
                "persons (case / control)",
                f"{summary['case_subjects']} / {summary['control_subjects']}",
            ),
            ("features", str(X.shape[1])),
            ("hyperparameters, final fit", _params_text(final)),
            (
                "hyperparameters, most frequent in the outer folds",
                _params_text({k: _plain(v) for k, v in fixed_params(result.folds).items()}),
            ),
            ("decision threshold", f"{fitted.threshold:.4g} (rule {result.settings.threshold})"),
            ("global steps frozen", ", ".join(frozen) or "none"),
            ("package", package_id),
            ("stored as", meta["format"]),
        ]
        notes = (
            "Final model = the procedure evaluated by the nested CV (inner grouped search, "
            "refit, threshold from inner out-of-fold scores), fitted once on all "
            "development rows. Its expected performance is the nested-CV estimate above; "
            "this fit is never evaluated on its own development rows. The package (private "
            "part of the run folder) holds the fitted pipeline and every state learnt from "
            "the development data; a validation run applies it without refitting anything."
        )
        if not fitted.separates:
            notes += f" Caution: {NO_SEPARATION}."
        table = Table(
            ctx.node_id,
            f"Frozen model: {result.label}, contrast {data.contrast}",
            pd.DataFrame(rows, columns=["quantity", "value"]),
            notes,
            self.citations,
            {
                "kind": "frozen_model",
                "contrast": data.contrast,
                "model": result.label,
                "primary": result.primary,
                "threshold": json_number(fitted.threshold),
                "package": package_id,
            },
        )
        return {"model": {"package": package_id}, "table": table}


# --- apply ----------------------------------------------------------------------------
@dataclass
class ValidationPredictions:
    """Scores of a frozen model on new rows (one per evaluation unit)."""

    y: np.ndarray
    groups: np.ndarray
    prob: np.ndarray
    row_prob: np.ndarray  # score of every row of the data set (before averaging)
    meta: dict[str, Any]  # the package description
    contrast: dict[str, Any]  # the validation config's contrast
    design: str  # external | split
    alignment: dict[str, int]

    @property
    def label(self) -> str:
        return str(self.meta["label"])

    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"]["value"])

    @property
    def probabilistic(self) -> bool:
        return bool(self.meta["probabilistic"])

    def facts(self, kind: str, **values: Any) -> dict[str, Any]:
        return {
            "kind": kind,
            "contrast": self.contrast["name"],
            "model": self.label,
            "primary": bool(self.meta["primary"]),
            "validation_design": self.design,
            **values,
        }

    def title(self, what: str) -> str:
        return f"{what}: {self.label}, contrast {self.contrast['name']}"


class ApplyParams(StepParams):
    package: str = Field(description="Folder of the frozen model package (set by breathlab)")
    trust_pickle: bool = Field(
        False, description="Load a pickle package (set from validation.trust_pickle)"
    )


def align_features(
    X: pd.DataFrame, names: list[str], kinds: list[str]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Columns in the model's order. A model feature absent from the new data is 0 when
    it is an MS bin - the rule ms.aggregate applies within one dataset (a bin without a
    peak in a run is 0) - and stops the run otherwise. Extra columns are dropped."""
    absent = [(n, k) for n, k in zip(names, kinds, strict=True) if n not in X.columns]
    other = [n for n, k in absent if k != "ms_bin"]
    if other:
        raise AnalysisError(
            f"{len(other)} of the model's {len(names)} features are missing in these data "
            "(same preprocessing and feature settings needed)"
        )
    extra = len(set(X.columns) - set(names))
    counts = {"model_features": len(names), "absent_ms_bins_zero": len(absent), "extra": extra}
    return X.reindex(columns=names, fill_value=0.0), counts


@register_step("model.apply")
class ModelApply(Step):
    """Apply a frozen model to new rows: scores, threshold and every preprocessing state
    come from the package; nothing is fitted. Generated for validation runs."""

    data_handling = True
    stage = Stage.MODEL
    scope = Scope.PER_SAMPLE  # a fixed model, row by row
    missing_ok = True  # refits the CV recipe, which imputes in the fold
    inputs = {"data": Dataset}
    outputs = {"predictions": Predictions}
    Params = ApplyParams

    def cache_salt(self, ctx: StepContext) -> str:
        try:
            return str(read_meta(Path(self.params.package))["hashes"]["model"])  # type: ignore[attr-defined]
        except (PackageError, KeyError):
            return ""

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: ApplyParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        try:
            folder = find_package(Path(p.package))
            meta = read_meta(folder)
            estimator = load_estimator(folder, meta, trust_pickle=p.trust_pickle)
        except PackageError as exc:
            raise AnalysisError(str(exc)) from None
        ctx.register_input(model_file(folder, meta), meta["hashes"]["model"])
        if model_format(meta) == "pickle":
            ctx.log.warning(
                "the frozen model was loaded from a pickle (trusted by the config: "
                "validation.trust_pickle)"
            )
        if data.design != meta["contrast"]["design"]:
            raise AnalysisError(
                f"the model was developed on a {meta['contrast']['design']} contrast; "
                f"'{data.contrast}' is {data.design}"
            )
        X, counts = align_features(data.X, meta["features"]["names"], meta["features"]["kinds"])
        prob = estimator.predict_proba(X.to_numpy(dtype=float))[:, 1]
        units = occasion_units(data.rows, data.y) if meta["unit"] == "occasion" else None
        rows, unit_prob = per_unit(np.arange(len(prob)), prob, units)
        if ctx.workdir is not None:  # per row: private
            ctx.workdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                {
                    "row_id": [str(i) for i in data.X.index],
                    "group": data.groups.to_numpy(),
                    "y_true": data.y.to_numpy(),
                    "prob": prob,
                }
            ).to_csv(ctx.workdir / "predictions.csv", index=False)
        ctx.log.info(
            "frozen model %s applied: %d rows (%d evaluation units), %d features "
            "(%d MS bins absent -> 0, %d extra dropped); nothing fitted",
            meta["label"],
            len(prob),
            len(rows),
            counts["model_features"],
            counts["absent_ms_bins_zero"],
            counts["extra"],
        )
        config = ctx.config
        contrast = next(
            (c.model_dump(mode="json") for c in config.contrasts if c.name == data.contrast),
            {"name": data.contrast, "design": data.design},
        )
        design = (
            config.validation.design if config is not None and config.validation else "external"
        )
        out = ValidationPredictions(
            y=data.y.to_numpy()[rows],
            groups=data.groups.to_numpy()[rows],
            prob=unit_prob,
            row_prob=prob,
            meta=meta,
            contrast=contrast,
            design=design,
            alignment=counts,
        )
        return {"predictions": out}


# --- evaluate -------------------------------------------------------------------------
def _ci_row(
    estimate: str, value: float, ci: tuple[float, float, int] | None, method: str, ideal: str
) -> dict[str, Any]:
    lo, hi, _ = ci if ci is not None else (np.nan, np.nan, 0)
    return {
        "estimate": estimate,
        "value": value,
        "ci_low": lo,
        "ci_high": hi,
        "ideal": ideal,
        "method": method,
    }


@register_step("eval.validation")
class EvalValidation(Step):
    """Performance of a frozen model on new data: discrimination, calibration (mean,
    slope), classification at the frozen threshold, recalibration next to the frozen
    result, and the development vs validation counts."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {"predictions": Predictions}
    outputs = {
        "table": StatTable,
        "classification": StatTable,
        "recalibration": StatTable,
        "samples": StatTable,
        "roc": Figure,
        "calibration": Figure,
    }
    Params = DiscriminationParams
    # 2: DeLong interval on the logit scale; no interval of an AUC of 1 or 0; the level
    # also holds for the classification (0.3.0)
    version = "2"
    evidence = (
        "vancalster2019",
        "delong1988",
        "obuchowski2002",
        "wilson1927",
        "vergouwe2005",
        "collins2016",
        "riley2024",
        "collins2024",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: DiscriminationParams = self.params  # type: ignore[assignment]
        pred: ValidationPredictions = inputs["predictions"]
        y, prob, groups = pred.y, pred.prob, pred.groups
        if len(np.unique(y)) < 2:
            raise AnalysisError("the validation data hold only one class")
        seed = ctx.seed % (2**31)
        independent = len(np.unique(groups)) == len(groups)
        boot = f"person bootstrap, {100 * p.level:.0f}% CI"
        auc, lo, hi, n_ok = ev.bootstrap_auc_ci(y, prob, groups, p.n_boot, seed, p.level)
        method = ev.NO_OVERLAP if ev.no_overlap(auc) else boot
        rows = [_ci_row("AUC (c-statistic)", auc, (lo, hi, n_ok), method, "1; 0.5 = chance")]
        if independent:
            d_auc, d_lo, d_hi = ev.delong_ci(y, prob, p.level, p.interval)
            method = ev.DELONG[p.interval]
            rows.append(_ci_row("AUC (c-statistic)", d_auc, (d_lo, d_hi, 0), method, ""))
        share = float(np.mean(y))
        rows.append(
            _ci_row(
                "average precision (PR AUC)",
                float(average_precision_score(y, prob)),
                None,
                f"baseline = case share {share:.3f}",
                "1",
            )
        )
        recal: dict[str, float] = {}
        if pred.probabilistic:
            recal = ev.recalibration(y, prob)
            if recal["separated"]:  # no finite slope: report none (and no slope update)
                recal["slope"] = recal["intercept"] = np.nan

            def stat(name: str):  # type: ignore[no-untyped-def]
                def compute(idx: np.ndarray) -> float:
                    try:
                        fit = ev.recalibration(y[idx], prob[idx])
                    except (ValueError, np.linalg.LinAlgError):
                        return np.nan
                    # perfect separation: no finite slope (resample left out)
                    return np.nan if fit["separated"] and name != "citl" else fit[name]

                return compute

            def oe(idx: np.ndarray) -> float:
                return float(np.sum(y[idx]) / np.sum(prob[idx]))

            def brier(idx: np.ndarray) -> float:
                return float(np.mean((prob[idx] - y[idx]) ** 2))

            def ci(fn: Any) -> tuple[float, float, int]:
                return ev.subject_bootstrap_ci(fn, y, groups, p.n_boot, seed, p.level)

            rows += [
                _ci_row(
                    "calibration-in-the-large (intercept, slope fixed at 1)",
                    recal["citl"],
                    ci(stat("citl")),
                    boot,
                    "0",
                ),
                _ci_row(
                    "observed / expected cases (O/E)",
                    float(np.sum(y) / np.sum(prob)),
                    ci(oe),
                    boot,
                    "1",
                ),
                _ci_row("calibration slope", recal["slope"], ci(stat("slope")), boot, "1"),
                _ci_row(
                    "Brier score",
                    float(np.mean((prob - y) ** 2)),
                    ci(brier),
                    boot,
                    f"0; {share * (1 - share):.3f} = predicting the case share",
                ),
            ]
        meta = pred.meta
        dev = meta["development"]
        n_events, n_non = int(np.sum(y == 1)), int(np.sum(y == 0))
        design_line = DESIGN_TEXT[pred.design]
        if pred.design == "split" and meta.get("split"):
            design_line += f" Split: {describe_split(meta['split'])}."
        per = "measurement occasion (replicates averaged)" if meta["unit"] == "occasion" else "row"
        notes = design_line + (
            f" One score per {per}"
            f" ({len(y)} units from {len(pred.row_prob)} rows, {len(np.unique(groups))} persons); "
            "CIs resample persons. "
        )
        if not pred.probabilistic:
            notes += "Calibration not reported: the model outputs a score, not a probability. "
        else:
            notes += (
                "Calibration hierarchy (Van Calster et al. 2019): calibration-in-the-large "
                "(mean) and slope (< 1: predictions too extreme, > 1: too modest). The case "
                f"share here ({share:.3f}) vs development ({dev['case_share_units']:.3f}) "
                "moves the calibration-in-the-large; neither is a clinical prevalence. "
            )
        if recal.get("separated"):
            notes += (
                "Calibration slope not estimable: the scores separate cases and controls "
                "perfectly in these data (no finite logistic slope); bootstrap resamples "
                "with perfect separation are left out of the slope CI. "
            )
        if min(n_events, n_non) < MIN_EVENTS:
            notes += (
                f"Small validation set: {n_events} case and {n_non} control units, below the "
                f"rule of thumb of {MIN_EVENTS} each (Collins et al. 2016); read the CI widths "
                "as the precision reached (Riley et al. 2024). "
            )
        absent = pred.alignment["absent_ms_bins_zero"]
        if absent:
            notes += f"{absent} MS bin(s) of the model never occur in these data and count as 0. "
        if model_format(pred.meta) == "pickle":
            notes += (
                "The frozen model was loaded from a pickle package, trusted by the "
                "validation config (trust_pickle). "
            )
        notes = notes.strip() + interval_note(auc, p.interval)
        table = Table(
            ctx.node_id,
            pred.title("Validation"),
            pd.DataFrame(rows),
            notes,
            self.citations,
            pred.facts(
                "validation",
                value=json_number(auc),
                independent=bool(independent),
                unit="occasion"
                if meta["unit"] == "occasion" and len(y) < len(pred.row_prob)
                else "row",
                separated=bool(recal.get("separated")),
                design_text=design_line,
                ci_low=json_number(lo),
                ci_high=json_number(hi),
                level=p.level,
                citl=json_number(recal.get("citl", np.nan)),
                slope=json_number(recal.get("slope", np.nan)),
                events=n_events,
                non_events=n_non,
                min_events=MIN_EVENTS,
                package=meta["hashes"]["model"][:12],
            ),
        )
        classes = pd.DataFrame(
            {"y_true": y, "y_pred": (prob >= pred.threshold).astype(int), "group": groups}
        )
        classes_table = ev.classification_with_ci(classes, seed=seed, level=p.level)
        classification = Table(
            ctx.node_id,
            pred.title("Validation: classification at the frozen threshold"),
            classes_table,
            f"Threshold {pred.threshold:.4g} fixed during development (rule "
            f"{meta['threshold']['rule']}); not re-chosen on these data. PPV/NPV depend on "
            "the case share of these data.",
            (cite("wilson1927"),),
            pred.facts(
                "validation_classification",
                threshold=pred.threshold,
                level=p.level,
                measures={
                    r["measure"]: {k: json_number(r[k]) for k in ("estimate", "ci_low", "ci_high")}
                    for r in classes_table.to_dict("records")
                },
            ),
        )
        recal_rows = []
        if recal:
            recal_rows = [
                {
                    "update": "intercept only",
                    "formula": "expit(a + logit p)",
                    "a": recal["citl"],
                    "b": 1.0,
                },
                {
                    "update": "logistic recalibration"
                    + (" (not estimable: perfect separation)" if recal["separated"] else ""),
                    "formula": "expit(a + b logit p)",
                    "a": recal["intercept"],
                    "b": recal["slope"],
                },
            ]
        recalibration = Table(
            ctx.node_id,
            pred.title("Validation: recalibration"),
            pd.DataFrame(recal_rows),
            "Updates fitted on these validation data, reported next to the frozen result and "
            "never instead of it: for a future use of the model in a setting like this one. "
            "They are not a performance estimate (the AUC is unchanged; calibration on the "
            "same rows is ideal by construction)."
            if recal
            else "Not computed: the model outputs a score, not a probability.",
            (cite("vancalster2019"),),
        )
        contrast_dev = meta["contrast"]
        samples = pd.DataFrame(
            [
                ("contrast", contrast_dev["name"], pred.contrast["name"]),
                (
                    "case cohorts",
                    ", ".join(contrast_dev["case"]),
                    ", ".join(pred.contrast.get("case", [])),
                ),
                (
                    "control cohorts",
                    ", ".join(contrast_dev["control"]),
                    ", ".join(pred.contrast.get("control", [])),
                ),
                ("rows", dev["rows"], len(pred.row_prob)),
                ("evaluation units", dev["units"], len(y)),
                (
                    "persons (case / control)",
                    f"{dev['case_subjects']} / {dev['control_subjects']}",
                    f"{len(np.unique(groups[y == 1]))} / {len(np.unique(groups[y == 0]))}",
                ),
                ("case share (units)", round(dev["case_share_units"], 3), round(share, 3)),
            ],
            columns=["quantity", "development", "validation"],
        ).astype(str)
        samples_table = Table(
            ctx.node_id,
            pred.title("Validation: development vs validation data"),
            samples,
            "Check that case and control mean the same in both datasets (cohort names may "
            "differ between configs). Package "
            f"{meta['hashes']['model'][:12]}, frozen {meta['created'][:10]}.",
        )
        figures: dict[str, Any] = {"roc": None, "calibration": None}
        if ctx.shareable_dir is not None:
            from breathlab.report import figdata

            ctx.shareable_dir.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame({"y_true": y, "oof_prob": prob})
            path = ctx.shareable_dir / "roc.png"
            figdata.make(
                ctx, "roc", path, pred.label, folds=[], oof=frame, curve_label="validation"
            )
            figures["roc"] = FigureRef(
                ctx.node_id, pred.title("Validation ROC"), str(path), pred.facts("roc")
            )
            if pred.probabilistic:
                _, curve = ev.calibration(y, prob)
                path = ctx.shareable_dir / "calibration.png"
                figdata.make(ctx, "calibration", path, pred.label, curve=curve)
                figures["calibration"] = FigureRef(
                    ctx.node_id,
                    pred.title("Validation calibration"),
                    str(path),
                    pred.facts("calibration"),
                )
        ctx.log.info(
            "validation (%s): AUC %.3f (%.0f%% CI %.3f-%.3f), %d case / %d control units",
            pred.design,
            auc,
            100 * p.level,
            lo,
            hi,
            n_events,
            n_non,
        )
        return {
            "table": table,
            "classification": classification,
            "recalibration": recalibration,
            "samples": samples_table,
            **figures,
        }


# --- case mix -------------------------------------------------------------------------
def _per_person(rows: pd.DataFrame, groups: pd.Series, columns: list[str]) -> pd.DataFrame:
    """One value per person: mean of numeric columns, first value otherwise."""
    out = {}
    for column in columns:
        values = rows[column]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            out[column] = values.groupby(groups).mean()
        else:
            out[column] = values.groupby(groups).first()
    return pd.DataFrame(out)


def _describe(values: pd.Series) -> dict[str, Any] | None:
    """Aggregate of one characteristic over persons; None for identifier-like columns
    (a distinct value for every person - never stored or shown)."""
    values = values.dropna()
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        v = values.to_numpy(dtype=float)
        if not len(v):
            return None
        q1, median, q3 = np.percentile(v, [25, 50, 75])
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
        return {
            "type": "numeric",
            "n": len(v),
            "mean": float(np.mean(v)),
            "sd": json_number(sd),
            "median": float(median),
            "q1": float(q1),
            "q3": float(q3),
        }
    text = values.astype(str)
    if len(text) > 1 and text.nunique() == len(text):
        return None
    return {"type": "categorical", "n": len(text), "counts": text.value_counts().to_dict()}


def _score_summary(score: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    out = {}
    for name, mask in (("all", np.ones(len(y), bool)), ("case", y == 1), ("control", y == 0)):
        v = score[mask]
        sd = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
        out[name] = {"n": len(v), "mean": json_number(np.mean(v)), "sd": json_number(sd)}
    return out


def casemix_summary(
    data: ModelData,
    config: Any,
    y_units: np.ndarray,
    scores: np.ndarray,
    probabilistic: bool,
    table: pd.DataFrame | None,
) -> dict[str, Any]:
    """Aggregates of one dataset for the case-mix comparison (no IDs): person
    characteristics, the model's linear predictor per class (Debray et al. 2015),
    measurement period and persons per device."""
    columns = default_characteristics(data.rows, config)
    columns = [
        c for c in columns if c not in within_subject_varying(data.rows, data.groups, columns)
    ]
    persons = _per_person(data.rows, data.groups, columns)
    variables = {c: d for c in columns if (d := _describe(persons[c])) is not None}
    if probabilistic:
        p = np.clip(scores, 1e-6, 1 - 1e-6)
        scores = np.log(p / (1 - p))
    context = checks.row_context(data.rows, table)
    period = devices = None
    if "day" in context and context["day"].notna().any():
        months = checks.month_of(context["day"].dropna())
        period = {"first": str(months.min()), "last": str(months.max())}
    if "device" in context and context["device"].notna().any():
        device = context["device"].groupby(data.groups.to_numpy()).agg(most_frequent)
        devices = {str(k): int(v) for k, v in device.value_counts().items()}
    return {
        "persons": int(data.groups.nunique()),
        "variables": variables,
        "score": {
            "scale": "logit" if probabilistic else "score",
            **_score_summary(scores, y_units),
        },
        "period": period,
        "devices": devices,
    }


def _sd_text(summary: dict[str, Any]) -> str:
    return f"{summary['sd']:.3g}" if summary["sd"] is not None else "-"


def _smd(dev: dict[str, Any], val: dict[str, Any]) -> float:
    pooled = np.sqrt(((dev["sd"] or np.nan) ** 2 + (val["sd"] or np.nan) ** 2) / 2)
    return float((val["mean"] - dev["mean"]) / pooled) if pooled > 0 else np.nan


def casemix_table(dev: dict[str, Any], val: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Development vs validation, one row per variable / level; standardised difference
    (validation - development) for characteristics, SD ratio and difference of means for
    the linear predictor. Returns the frame and the variables found in one set only."""
    rows: list[dict[str, Any]] = []

    def add(variable: str, level: str, d: str, v: str, measure: str, value: float) -> None:
        rows.append(
            {
                "variable": variable,
                "level": level,
                "development": d,
                "validation": v,
                "measure": measure,
                "value": value,
            }
        )

    for name in [n for n in dev["variables"] if n in val["variables"]]:
        d, v = dev["variables"][name], val["variables"][name]
        if d["type"] == "numeric" and v["type"] == "numeric":
            text = "{mean:.3g} ({sd}), median {median:.3g} [{q1:.3g}-{q3:.3g}], n {n}"
            add(
                name,
                "mean (SD)",
                text.format(**{**d, "sd": _sd_text(d)}),
                text.format(**{**v, "sd": _sd_text(v)}),
                "SMD",
                _smd(d, v),
            )
            continue
        if d["type"] != v["type"]:
            continue
        for level in sorted(set(d["counts"]) | set(v["counts"])):
            pd_, pv = d["counts"].get(level, 0) / d["n"], v["counts"].get(level, 0) / v["n"]
            add(
                name,
                level,
                f"{d['counts'].get(level, 0)} ({100 * pd_:.0f} %)",
                f"{v['counts'].get(level, 0)} ({100 * pv:.0f} %)",
                "SMD",
                st.smd_binary(pv, pd_),
            )
    scale = dev["score"]["scale"]
    label = "linear predictor (logit of the score)" if scale == "logit" else "model score"
    for group in ("all", "case", "control"):
        d, v = dev["score"][group], val["score"][group]
        if d["mean"] is None or v["mean"] is None:
            continue
        ratio = v["sd"] / d["sd"] if d["sd"] and v["sd"] is not None else np.nan
        add(
            label,
            f"{group}: mean (SD)",
            f"{d['mean']:.3g} ({_sd_text(d)}), n {d['n']}",
            f"{v['mean']:.3g} ({_sd_text(v)}), n {v['n']}",
            "SD ratio",
            ratio,
        )
    period = (dev.get("period"), val.get("period"))
    if all(period):
        add(
            "measurement period",
            "months",
            f"{period[0]['first']} to {period[0]['last']}",  # type: ignore[index]
            f"{period[1]['first']} to {period[1]['last']}",  # type: ignore[index]
            "",
            np.nan,
        )
    if dev.get("devices") and val.get("devices"):
        for device in sorted(set(dev["devices"]) | set(val["devices"])):
            add(
                "device",
                device,
                f"{dev['devices'].get(device, 0)} persons",
                f"{val['devices'].get(device, 0)} persons",
                "",
                np.nan,
            )
    one_set = sorted(set(dev["variables"]) ^ set(val["variables"]))
    return pd.DataFrame(rows), one_set


@register_step("eval.casemix")
class EvalCasemix(Step):
    """Development vs validation case mix (person characteristics, the model's linear
    predictor, period, devices) and score drift with the measurement day in the
    validation data (descriptive)."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {
        "data": Dataset,
        "predictions": Predictions,
        "measurements": Input(MeasurementTable, optional=True),
    }
    outputs = {"table": StatTable, "drift": StatTable}
    Params = DriftParams
    evidence = ("austin2009", "debray2015", "spearman1904")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: DriftParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        pred: ValidationPredictions = inputs["predictions"]
        table = table_of(inputs.get("measurements"))
        dev = pred.meta.get("casemix")
        val = casemix_summary(data, ctx.config, pred.y, pred.prob, pred.probabilistic, table)
        frame, one_set = (pd.DataFrame(), []) if not dev else casemix_table(dev, val)
        notes = (
            "Descriptive: one value per person (characteristics), one score per evaluation "
            "unit (linear predictor of the frozen model). SMD = standardised difference, "
            "validation minus development (Austin 2009); |SMD| > 0.1 is a common flag. "
            "Linear predictor (Debray et al. 2015): a larger SD in the validation data "
            "(SD ratio > 1) means a more heterogeneous case mix, which alone raises the AUC; "
            "a shifted mean moves the calibration-in-the-large. The development values are "
            "the frozen model's own (apparent) scores, used only to describe the case mix."
        )
        if not dev:
            notes = "Not computed: the package holds no development case mix."
        if one_set:
            notes += " In one dataset only (not compared): " + ", ".join(one_set) + "."
        casemix = Table(
            ctx.node_id,
            pred.title("Validation: case mix, development vs validation"),
            frame,
            notes,
            (cite("austin2009"), cite("debray2015")),
        )
        context = checks.row_context(data.rows, table)
        title = pred.title("Validation: score drift")
        if "day" not in context:
            note = "Not computed: no measurement date (acquired_at) for these measurements."
            return {"table": casemix, "drift": Table(ctx.node_id, title, pd.DataFrame(), note)}
        rows = pd.DataFrame(
            {
                "y": data.y.to_numpy(),
                "group": data.groups.to_numpy(),
                "score": pred.row_prob,
                "day": context["day"].reindex(data.rows.index).to_numpy(),
            }
        )
        drift = pd.DataFrame(checks.score_drift(rows, p.min_n))
        notes = (
            "Spearman correlation of the frozen model's score with the measurement day within "
            "each class of the validation data: within a class every person has the same "
            "label, so a correlation means the score carries time (instrument drift, "
            f"recruitment periods). One value per person; classes with fewer than {p.min_n} "
            "persons are not tested."
        )
        facts = pred.facts("validation_drift", rows=json_rows(drift))
        citations = (cite("spearman1904"),)
        return {
            "table": casemix,
            "drift": Table(ctx.node_id, title, drift, notes, citations, facts),
        }


# --- model card (dev log M17 part F) ------------------------------------------------
def model_card(meta: dict[str, Any], result: CVResult) -> str:
    """The frozen model described in the sections of Mitchell et al. 2019 (aggregates
    only, generated from the package and the CV result)."""
    from breathlab.ml.cv import oof_scores

    dev = meta["development"]
    contrast = meta["contrast"]
    oof = oof_scores(result)
    pooled = float(roc_auc_score(oof["y_true"], oof["oof_prob"]))
    folds = np.array([f["auc"] for f in result.folds], dtype=float)
    casemix = meta.get("casemix") or {}
    devices = casemix.get("devices") or {}
    period = casemix.get("period") or {}
    hyper = ", ".join(f"{k} = {v}" for k, v in meta["hyperparameters"].items()) or "none tuned"
    lines = [
        f"# Model card: {meta['label']} ({contrast['name']})",
        "",
        "Generated by breathlab from the frozen package; aggregates only. Sections after "
        "Mitchell et al. 2019, Model Cards for Model Reporting.",
        "",
        "## Model details",
        f"- Model: {meta['label']} ({'primary' if meta['primary'] else 'comparison'} model "
        "of the development run).",
        f"- Procedure: the one the nested cross-validation evaluated (inner grouped search, "
        f"refit, threshold rule {meta['threshold']['rule']}), fitted once on all "
        "development rows.",
        f"- Hyperparameters: {hyper}. Decision threshold: {meta['threshold']['value']:.4g}.",
        f"- Versions: breathlab {meta['versions']['breathlab']}, scikit-learn "
        f"{meta['versions']['scikit-learn']}. Model hash: {meta['hashes']['model'][:12]}.",
        "- Stored as: "
        + (
            "skops (loading builds only trusted types)."
            if meta.get("format") == "skops"
            else "pickle (loading runs code: load it only if you trust its source)."
        ),
        "",
        "## Intended use",
        "- Research use only; not a medical device and not for decisions about individual "
        "persons (docs/INTENDED_USE.md).",
        f"- Question: {contrast['name']} ({contrast.get('design', 'independent')} design).",
        "",
        "## Factors",
        f"- Devices in the development data: {', '.join(map(str, devices)) or 'not recorded'}.",
        f"- Measurement period: {period.get('first', '?')} to {period.get('last', '?')}."
        if period
        else "- Measurement period: not recorded.",
        "- Performance may differ on other devices, sites, periods and populations; it was "
        "not measured there.",
        "",
        "## Metrics",
        "- Discrimination: AUC (probability that a case scores higher than a control); "
        "estimated by the nested cross-validation grouped by person, which measures the "
        "procedure, not this one fit.",
        "",
        "## Evaluation data",
        "- The development data themselves, through the outer folds of the nested "
        "cross-validation (persons the model of a fold never saw). No external data.",
        "",
        "## Training data",
        f"- Rows: {dev.get('rows')} ({dev.get('case_rows')} case / {dev.get('control_rows')} "
        f"control); persons: {dev.get('case_subjects')} / {dev.get('control_subjects')}; "
        f"features: {dev.get('features')}.",
        f"- Case share of the evaluation units: {dev.get('case_share_units', float('nan')):.3f} "
        "(not a prevalence).",
        "",
        "## Quantitative analyses",
        f"- Mean AUC over {int(np.isfinite(folds).sum())} outer folds: "
        f"{np.nanmean(folds):.3f} (SD {np.nanstd(folds, ddof=1):.3f}).",
        f"- Pooled out-of-fold AUC: {pooled:.3f}. Intervals, calibration and the "
        "permutation test are in the report of the development run.",
        "",
        "## Ethical considerations",
        "- Breath profiles depend on smoking, age, sex and BMI and on the device; a model "
        "can learn these instead of the condition. The report's balance and covariate "
        "sections show how far this was checked.",
        "",
        "## Caveats and recommendations",
        "- Small development samples give optimistic and unstable models; validate on "
        "external data (breathlab: 'Validate this model') before any further use.",
        "- The decision threshold was chosen on the development data.",
        "",
    ]
    return "\n".join(lines)
