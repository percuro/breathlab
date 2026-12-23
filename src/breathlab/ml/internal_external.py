"""Internal-external cross-validation (dev log M10 part C / M15 part D).

Each value of a field of the feature rows - a site, a device, a period: a *cluster* - is
left out in turn. The procedure the nested CV evaluated (tuning, refit, threshold; the
one ``model.freeze`` runs) is fitted on the other clusters and the fitted model scores
the left-out cluster. Royston, Parmar & Sylvester 2004 (each study omitted in turn);
Steyerberg & Harrell 2016 (splits by hospital or calendar time).
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab.ml import evaluate as ev
from breathlab.ml.cv import CVResult, fit_procedure, per_unit, threshold_metrics
from breathlab.ml.data import ModelData, occasion_units
from breathlab.ml.steps import AnalysisError
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import BOOTSTRAP, LEVEL, Basis, Step, StepContext, StepParams
from breathlab.pipeline.types import CVResult as CVResultType
from breathlab.pipeline.types import Dataset, Scope, Stage, StatTable
from breathlab.results import Table

IDENTIFIERS = ("subject_id", "measurement_id")
AT_CHANCE = "threshold no better than chance in the other clusters"
NO_INTERVAL = "the scores of the groups do not overlap: no interval of the AUC"


class InternalExternalParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "n_boot": BOOTSTRAP,
        "level": LEVEL,
    }
    field: str = Field(
        description="Field of the feature rows whose values are left out in turn "
        "(site, device_id, period, ...)"
    )
    mixed: Literal["error", "exclude"] = Field(
        "error",
        description="A person with rows in more than one cluster: stop (default) or leave "
        "the person out (a left-out cluster must hold only new persons)",
    )
    n_boot: int = Field(2000, ge=100, description="Bootstrap resamples (persons drawn)")
    level: float = Field(0.95, gt=0.5, lt=1, description="Confidence level of the intervals")


def clusters_of(data: ModelData, field: str, mixed: str) -> tuple[pd.Series, int]:
    """Cluster of every feature row (text) and the number of persons left out because
    their rows lie in several clusters (``mixed: exclude``)."""
    if field in IDENTIFIERS:
        raise AnalysisError(
            f"'{field}' as cluster leaves out one person at a time - the grouped CV "
            "already does that; choose a field such as site, device or period"
        )
    if field not in data.rows.columns:
        raise AnalysisError(
            f"the feature rows have no field '{field}' (aggregate replicates with it in 'by')"
        )
    values = data.rows[field]
    if values.isna().any():
        raise AnalysisError(
            f"{int(values.isna().sum())} feature row(s) without a value of '{field}'"
        )
    cluster = values.astype(str)
    spread = cluster.groupby(data.groups).nunique()
    several = spread[spread > 1].index
    if len(several) and mixed == "error":
        raise AnalysisError(
            f"{len(several)} person(s) with rows in more than one value of '{field}' "
            "(set 'mixed: exclude' to leave them out)"
        )
    keep = ~data.groups.isin(several)
    return cluster[keep], len(several)


def _cluster_row(
    name: str,
    y: np.ndarray,
    prob: np.ndarray,
    groups: np.ndarray,
    threshold: float,
    probabilistic: bool,
    p: InternalExternalParams,
    seed: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "cluster": name,
        "persons": len(np.unique(groups)),
        "cases": int(np.sum(y == 1)),
        "controls": int(np.sum(y == 0)),
    }
    if len(np.unique(y)) < 2:
        return {**row, "note": "one class only: no AUC"}
    auc, lo, hi, _n = ev.bootstrap_auc_ci(y, prob, groups, p.n_boot, seed, p.level)
    row.update({"auc": auc, "auc_low": lo, "auc_high": hi})
    if probabilistic:
        recal = ev.recalibration(y, prob)
        row["citl"] = recal["citl"]
        row["slope"] = np.nan if recal["separated"] else recal["slope"]
        if recal["separated"]:
            row["note"] = "perfect separation: slope not estimable"
    if ev.no_overlap(auc):
        row["note"] = "; ".join(filter(None, [row.get("note"), NO_INTERVAL]))
    at = threshold_metrics(y, prob, threshold)
    row.update({"sensitivity": at["recall"], "specificity": at["specificity"]})
    return row


@register_step("eval.internal_external")
class EvalInternalExternal(Step):
    """Internal-external cross-validation: every value of a field (site, device,
    period) is left out in turn; the CV's procedure is fitted on the others and
    evaluated on the left-out one."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    missing_ok = True  # refits the CV recipe, which imputes in the fold
    requires = frozenset({"labels"})
    inputs = {"data": Dataset, "cv": CVResultType}
    outputs = {"table": StatTable}
    Params = InternalExternalParams
    # 2: thresholds with tied scores, youden always finite; no interval of an AUC of 1 or 0
    version = "2"  # (0.3.0)
    evidence = ("royston2004", "steyerberg2016", "vancalster2019")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: InternalExternalParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        result: CVResult = inputs["cv"]
        if result.contrast != data.contrast or result.row_ids != [str(i) for i in data.X.index]:
            raise AnalysisError("eval.internal_external needs the data set its CV result used")
        cluster, left_out = clusters_of(data, p.field, p.mixed)
        names = sorted(cluster.unique(), key=str)
        title = f"Internal-external validation: {data.contrast} (left out in turn: {p.field})"
        if len(names) < 2:
            note = f"Not computed: '{p.field}' has {len(names)} value(s); at least two are needed."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        index = cluster.index
        X = data.X.loc[index].to_numpy()
        y = data.y.loc[index].to_numpy()
        groups = data.groups.loc[index].to_numpy()
        units = occasion_units(data.rows.loc[index], data.y.loc[index])
        labels = cluster.to_numpy()
        seed = ctx.seed % (2**31)
        rows = []
        for i, name in enumerate(names):
            ctx.check_cancelled()
            ctx.progress(
                i / len(names),
                f"cluster {i + 1} of {len(names)}",
                done=i,
                total=len(names),
                unit="cluster",
            )
            held = labels == name
            dev = ~held
            base = {"cluster": name, "persons": len(np.unique(groups[held]))}
            if len(np.unique(y[dev])) < 2:
                rows.append({**base, "note": "the other clusters hold one class only: no fit"})
                continue
            try:
                fitted = fit_procedure(
                    X[dev], y[dev], groups[dev], result.children, result.settings, units[dev]
                )
            except ValueError as exc:
                rows.append({**base, "note": f"not fitted: {exc}"})
                continue
            idx = np.flatnonzero(held)
            prob = fitted.estimator.predict_proba(X[idx])[:, 1]
            unit_rows, unit_prob = per_unit(
                idx, prob, units if result.settings.unit == "occasion" else None
            )
            row = _cluster_row(
                name,
                y[unit_rows],
                unit_prob,
                groups[unit_rows],
                fitted.threshold,
                result.probabilistic,
                p,
                seed,
            )
            if not fitted.separates:
                row["note"] = "; ".join(filter(None, [row.get("note"), AT_CHANCE]))
            rows.append(row)
        frame = pd.DataFrame(rows)
        aucs = frame["auc"].dropna() if "auc" in frame else pd.Series(dtype=float)
        facts: dict[str, Any] = {
            "kind": "internal_external",
            "field": p.field,
            "clusters": len(names),
            "clusters_with_auc": len(aucs),
            "persons_left_out": left_out,
        }
        if len(aucs):
            facts.update(
                {
                    "auc_median": float(aucs.median()),
                    "auc_min": float(aucs.min()),
                    "auc_max": float(aucs.max()),
                }
            )
        notes = (
            f"Each value of '{p.field}' ({len(names)}) was left out in turn; the procedure "
            "the nested CV evaluated (inner grouped search, refit, threshold) was fitted on "
            "the others and scored the left-out cluster (Royston et al. 2004; Steyerberg & "
            "Harrell 2016). AUC with a person-bootstrap interval"
            + (
                "; calibration-in-the-large (ideal 0) and slope (ideal 1) per cluster"
                if result.probabilistic
                else "; no calibration (the model outputs a score, not a probability)"
            )
            + "; sensitivity and specificity at the threshold of each fit. "
            + (
                f"AUC over clusters: median {facts['auc_median']:.3f}, range "
                f"{facts['auc_min']:.3f} to {facts['auc_max']:.3f}; no pooled estimate. "
                if len(aucs)
                else ""
            )
            + (f"{left_out} person(s) with rows in several clusters left out. " if left_out else "")
            + "Label-free steps before the CV (filters, normalisation) were fitted on all "
            "rows, the left-out cluster included. Small clusters give wide intervals; this "
            "is not an external validation."
        )
        return {"table": Table(ctx.node_id, title, frame, notes, self.citations, facts)}
