"""Quality-check steps (DESIGN §5.4): technical descriptors against the groups and time,
drift of the model score within a class, PCA with outlier flags.

Descriptive or post hoc only: the outputs are tables and figures, never model input.
Shareable outputs hold counts and statistics; flagged measurement IDs go to the node's
private folder.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pandas as pd
from pydantic import Field

from breathlab.config.models import within_person
from breathlab.ml.cv import CVResult, oof_scores
from breathlab.ml.data import ModelData
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Basis, Step, StepContext, StepParams, backed, own
from breathlab.pipeline.types import (
    CVResult as CVResultType,
)
from breathlab.pipeline.types import (
    Dataset,
    Figure,
    Input,
    MeasurementTable,
    Scope,
    Stage,
    StatTable,
)
from breathlab.qc import checks
from breathlab.qc.health import SEPARATION_FLAG, per_person
from breathlab.references import Evidence
from breathlab.report.summary import sides
from breathlab.results import FigureRef, Table, json_number, result_facts, result_title


def table_of(measurements: Any) -> pd.DataFrame | None:
    return getattr(measurements, "table", None)


def json_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows of a result frame for ``facts`` (numbers JSON-safe, NaN -> None)."""
    return [
        {k: v if isinstance(v, str) else json_number(v) for k, v in row.items()}
        for row in frame.to_dict("records")
    ]


@register_step("qc.descriptors")
class QcDescriptors(Step):
    """Technical descriptors (total signal, detected features) against the groups, the
    measurement day and the device, one value per person (descriptive)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    designs = frozenset({"independent", "repeated"})
    design_note = "the group comparison assumes independent groups"
    requires = frozenset({"labels"})
    inputs = {"data": Dataset, "measurements": Input(MeasurementTable, optional=True)}
    outputs = {"table": StatTable}
    evidence = ("kruskal1952", "spearman1904")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        data: ModelData = inputs["data"]
        title = f"Technical descriptors: {data.contrast}"
        if within_person(data.design):
            note = "Not computed: the group comparison assumes independent groups."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        values = checks.technical_descriptors(data.X)
        frame = pd.concat(
            [values, checks.row_context(data.rows, table_of(inputs["measurements"]))], axis=1
        )
        frame["subject_id"], frame["y"] = data.groups, data.y
        persons = per_person(frame, list(values.columns))
        report = checks.descriptor_report(persons, list(values.columns))
        report.insert(1, "meaning", report["descriptor"].map(checks.DESCRIPTORS))
        flagged = report.loc[report["separation"] > SEPARATION_FLAG, "descriptor"].tolist()
        ctx.log.info(
            "technical descriptors (%d persons): separating alone (> %.1f): %s",
            len(persons),
            SEPARATION_FLAG,
            ", ".join(flagged) or "none",
        )
        notes = (
            f"One value per person ({len(persons)}; rows averaged). auc = normalised "
            "Mann-Whitney U (cases first), p two-sided; separation = max(AUC, 1 - AUC), "
            f"flagged above {SEPARATION_FLAG} (a heuristic, not a test). "
            "rho_day / p_day: Spearman against the measurement day (instrument drift); "
            "p_device: Kruskal-Wallis across devices. Descriptive, unadjusted; computed on "
            "all persons of the comparison and never used by the model."
        )
        facts = {"kind": "descriptors", "contrast": data.contrast, "rows": json_rows(report)}
        return {
            "table": Table(ctx.node_id, title, report, notes, self.citations, facts),
        }


class DriftParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "min_n": own("a guard: fewer persons give no usable rank correlation", asked=False),
    }
    min_n: int = Field(checks.MIN_DRIFT_N, ge=3, description="Persons a class needs")


@register_step("eval.score_drift")
class EvalScoreDrift(Step):
    """Spearman correlation of the out-of-fold score with the measurement day within each
    class (does the score carry time?)."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    inputs = {
        "data": Dataset,
        "cv": CVResultType,
        "measurements": Input(MeasurementTable, optional=True),
    }
    outputs = {"table": StatTable}
    Params = DriftParams
    evidence = ("spearman1904",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: DriftParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        result: CVResult = inputs["cv"]
        title = result_title(result, "Score drift")
        context = checks.row_context(data.rows, table_of(inputs["measurements"]))
        if "day" not in context:
            note = "Not computed: no measurement date (acquired_at) for these measurements."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        oof = oof_scores(result).rename(columns={"y_true": "y", "oof_prob": "score"})
        day = context["day"].set_axis(context.index.astype(str))
        oof["day"] = oof["row_id"].map(day).to_numpy()
        frame = pd.DataFrame(checks.score_drift(oof, p.min_n))
        notes = (
            "Within one class every person has the same label, so a correlation between the "
            "out-of-fold score and the measurement day cannot come from the labels: the "
            "score carries time (instrument drift, recruitment periods). One value per "
            f"person (rows averaged); classes with fewer than {p.min_n} persons are not "
            "tested; p two-sided, unadjusted for the two classes."
        )
        facts = result_facts(result, "score_drift", rows=json_rows(frame))
        return {"table": Table(ctx.node_id, title, frame, notes, self.citations, facts)}


class PcaParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "outlier_components": own(
            "the two plotted components; flags for review only, nothing is removed",
            asked=False,
        ),
        "quantile": backed(
            Evidence("rousseeuw1990", claim="the 0.975 quantile of the chi-squared distribution")
        ),
    }
    log: bool = Field(
        True,
        description="log(x + eps) before scaling; skipped with a note when "
        "the features contain negative values",
    )
    outlier_components: int = Field(
        # NEW: the two plotted components, so every flag can be seen in the figure
        2,
        ge=1,
        description="Leading components for the robust outlier distance",
    )
    quantile: float = Field(
        checks.OUTLIER_QUANTILE,
        gt=0.5,
        lt=1,
        description="Chi-squared quantile of the outlier cut-off (Rousseeuw & Van Zomeren 1990)",
    )


@register_step("describe.pca")
class DescribePca(Step):
    """Unsupervised PCA coloured by group, device and month, with robust outlier flags
    (counts only; nothing is removed)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE  # the PCA ignores the labels; the colouring uses them
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"data": Dataset, "measurements": Input(MeasurementTable, optional=True)}
    outputs = {
        "table": StatTable,
        "outliers": StatTable,
        "figure_group": Figure,
        "figure_device": Figure,
        "figure_month": Figure,
    }
    Params = PcaParams
    evidence = (
        "leek2010",
        "rousseeuw1990",
        "rousseeuw1999",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: PcaParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        X = data.X.to_numpy(dtype=float)
        log = p.log and not (X < 0).any()
        n_components = min(max(2, p.outlier_components), *X.shape)
        seed = ctx.seed % (2**31)
        scores, variance = checks.pca_scores(X, n_components, seed, log)
        flagged, cutoff = checks.robust_outliers(
            scores[:, : p.outlier_components], seed, p.quantile
        )
        case, control = sides(ctx.config, data.contrast)
        group = data.y.map({1: case, 0: control})
        counts = pd.DataFrame(
            [
                {
                    "group": name,
                    "measurements": int(mask.sum()),
                    "flagged": int((flagged & mask).sum()),
                    "persons with a flag": int(data.groups[flagged & mask].nunique()),
                }
                for name, mask in (
                    (case, (data.y == 1).to_numpy()),
                    (control, (data.y == 0).to_numpy()),
                )
            ]
        )
        ctx.log.info(
            "PCA (%d components%s): %s; outlier flags: %d",
            n_components,
            ", log" if log else "",
            ", ".join(f"PC{i + 1} {100 * v:.1f}%" for i, v in enumerate(variance)),
            int(flagged.sum()),
        )
        if ctx.workdir is not None and flagged.any():  # measurement IDs: private only
            pd.DataFrame(
                {
                    "row_id": data.X.index[flagged],
                    "measurement_ids": data.rows["measurement_ids"][flagged].map(";".join)
                    if "measurement_ids" in data.rows
                    else "",
                    "group": group[flagged].to_numpy(),
                }
            ).to_csv(ctx.workdir / "outliers.csv", index=False)
            ctx.private(f"{int(flagged.sum())} outlier flag(s) written to outliers.csv")
        transform = "log(x + eps), eps = half the smallest positive value, then " if log else ""
        skipped = " log skipped: the features contain negative values." if p.log and not log else ""
        notes = (
            f"Unsupervised: {transform}standardised features, PCA ({n_components} components). "
            "Used as a quality check: leading components often follow technical factors "
            "(device, date) rather than the groups." + skipped
        )
        variance_table = pd.DataFrame(
            {
                "component": [f"PC{i + 1}" for i in range(n_components)],
                "explained variance (%)": 100 * variance,
            }
        )
        outlier_notes = (
            f"Robust Mahalanobis distance (minimum covariance determinant) on the first "
            f"{p.outlier_components} components; flagged above the chi-squared {p.quantile} "
            f"quantile ({cutoff:.2f}). Flags are for review only: nothing is removed; the "
            "flagged measurements are listed in the private folder."
            if cutoff is not None
            else "No outlier flags: too few measurements for a robust covariance estimate "
            f"(needs more than {checks.MCD_MIN_PER_DIMENSION} per component)."
        )
        out: dict[str, Any] = {
            "table": Table(
                ctx.node_id, f"PCA: {data.contrast}", variance_table, notes, self.citations[:1]
            ),
            "outliers": Table(
                ctx.node_id,
                f"Outlier flags: {data.contrast}",
                counts,
                outlier_notes,
                self.citations[1:],
            ),
            "figure_group": None,
            "figure_device": None,
            "figure_month": None,
        }
        if ctx.shareable_dir is None:
            return out
        context = checks.row_context(data.rows, table_of(inputs["measurements"]))
        colourings = {"group": (group, [case, control])}
        if "device" in context:
            device = context["device"].fillna("unknown").astype(str)
            colourings["device"] = (device, sorted(set(device)))
        if "day" in context:
            month = checks.month_of(context["day"]).fillna("unknown")
            colourings["month"] = (month, sorted(set(month)))
        from breathlab.report import figdata

        for key, (labels, levels) in colourings.items():
            if len(levels) < 2 or n_components < 2:
                continue  # one colour (or one component) says nothing
            path = ctx.shareable_dir / f"pca_{key}.png"
            figure_title = f"PCA by {key}: {data.contrast}"
            figdata.make(
                ctx,
                "pca",
                path,
                figure_title,
                scores=scores[:, :2],
                variance=variance,
                labels=pd.Series(labels).reset_index(drop=True),
                levels=list(levels),
                flagged=flagged,
                legend=key,
            )
            facts = {"kind": "pca", "contrast": data.contrast, "colour": key}
            out[f"figure_{key}"] = FigureRef(ctx.node_id, figure_title, str(path), facts)
        return out
