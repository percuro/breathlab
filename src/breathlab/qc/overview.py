"""Data overview (dev log U9 part C): what the data set holds and what the sensor
curves look like, per cohort of one research question.

Descriptive only: the cohorts colour tables and figures, nothing feeds a model and
nothing is tested. The unit is the person within a cohort: a person's replicates are
averaged first, so a person with more measurements does not weigh more. Every cohort
keeps its own line or colour (devices are never pooled). Shareable outputs hold counts
and quantiles only; no sample names.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab.io.readers import CHANNELS
from breathlab.ml.data import CohortData, DatasetError, build_cohort_data
from breathlab.ml.steps import AnalysisError
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Basis, Step, StepContext, StepParams, backed, own
from breathlab.pipeline.types import (
    FeatureMatrix,
    Figure,
    Input,
    Labels,
    MeasurementTable,
    Scope,
    SignalStore,
    Stage,
    StatTable,
)
from breathlab.preprocess.enose import split_curve_name
from breathlab.qc import checks
from breathlab.qc.health import measurement_day, most_frequent
from breathlab.qc.steps import json_rows
from breathlab.references import Evidence, cite
from breathlab.results import FigureRef, Table

TOTAL = "total signal"
BASELINE_PREFIX = "baseline_ohm_"  # header fields of the .nos reader (DESIGN §4.2)


class OverviewParams(StepParams):
    question: str | None = Field(
        None, description="Research question whose cohorts are described (needed with several)"
    )
    cohorts: list[str] | None = Field(
        None, description="Cohorts to describe (at least two); default: all of the question"
    )


def cohort_data(
    inputs: dict[str, Any], question: str | None, names: list[str] | None
) -> CohortData:
    cohorts = inputs["cohorts"]
    if not hasattr(cohorts, "assignments"):
        raise AnalysisError("needs the output of cohort.assign")
    try:
        return build_cohort_data(inputs["features"], cohorts, question, names)
    except DatasetError as exc:
        raise AnalysisError(str(exc)) from None


def not_computed(
    ctx: StepContext, title: str, reason: str, outputs: dict[str, Any]
) -> dict[str, Any]:
    """A descriptive overview never stops a run: it says why it is empty instead."""
    out: dict[str, Any] = dict.fromkeys(outputs)
    out["table"] = Table(ctx.node_id, title, pd.DataFrame(), f"Not computed: {reason}")
    ctx.log.warning("%s: not computed (%s)", title, reason)
    return out


def levels_of(data: CohortData) -> list[str]:
    return sorted(data.cohort.unique())


def person_means(values: pd.DataFrame, data: CohortData) -> tuple[pd.DataFrame, pd.Series]:
    """One row per person and cohort (mean of the person's rows) and its cohort."""
    keys = [data.cohort.rename("_cohort"), data.groups.rename("_person")]
    means = values.groupby(keys).mean()
    return means.reset_index(drop=True), pd.Series(
        means.index.get_level_values("_cohort"), name="cohort"
    )


def _quartiles(values: pd.Series) -> str:
    values = values.dropna()
    if values.empty:
        return "-"
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return f"{median:.3g} [{q1:.3g}-{q3:.3g}]"


def _counts(values: pd.Series) -> str:
    counts = values.dropna().astype(str).value_counts().sort_index()
    return ", ".join(f"{k} x{v}" for k, v in counts.items()) or "-"


def _dates(rows: pd.DataFrame) -> pd.Series:
    if "acquired_at" not in rows:
        return pd.Series(pd.NaT, index=rows.index)
    return pd.to_datetime(rows["acquired_at"], errors="coerce")


def blind_summary(data: CohortData, parts: list[tuple[str, int]]) -> pd.DataFrame:
    """The curves without the groups (dev log U9 D): per device - never pooled - the
    median and quartiles over persons (a person's rows averaged first). For choices such
    as the seconds to use, made without seeing the groups."""
    if "device_id" in data.rows:
        device = data.rows["device_id"].astype("string").fillna("unknown")
    else:
        device = pd.Series("all", index=data.X.index, dtype="string")
    means = data.X.groupby([device.rename("_device"), data.groups.rename("_person")]).mean()
    frames = []
    for name, part in means.groupby(level="_device"):
        q = part.quantile([0.25, 0.5, 0.75])
        frames.append(
            pd.DataFrame(
                {
                    "device": str(name),
                    "sensor": [s for s, _ in parts],
                    "t": [t for _, t in parts],
                    "persons": len(part),
                    "q1": q.loc[0.25].to_numpy(),
                    "median": q.loc[0.5].to_numpy(),
                    "q3": q.loc[0.75].to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@register_step("describe.dataset")
class DescribeDataset(Step):
    """What the data set holds per cohort: persons, measurements, replicates, devices,
    firmware and measurement period, with the measurement dates as a figure
    (descriptive)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"table": StatTable, "months": StatTable, "figure": Figure}
    Params = OverviewParams
    evidence = ("marco2012",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: OverviewParams = self.params  # type: ignore[assignment]
        try:
            data = cohort_data(inputs, p.question, p.cohorts)
        except AnalysisError as exc:
            return not_computed(ctx, "Data set", str(exc), self.outputs)
        levels = levels_of(data)
        rows, dates = data.rows, _dates(data.rows)
        records = []
        for level in levels:
            mask = (data.cohort == level).to_numpy()
            part, when = rows[mask], dates[mask].dropna()
            per_person = data.groups[mask].value_counts()
            records.append(
                {
                    "cohort": level,
                    "persons": int(per_person.size),
                    "measurements": int(mask.sum()),
                    "per person": f"{per_person.median():g} ({per_person.min()}-"
                    f"{per_person.max()})",
                    "replicates": _counts(part["replicate"]) if "replicate" in part else "-",
                    "devices": _counts(part["device_id"]) if "device_id" in part else "-",
                    "firmware": _counts(part["firmware"]) if "firmware" in part else "-",
                    "first": f"{when.min():%Y-%m}" if len(when) else "-",
                    "last": f"{when.max():%Y-%m}" if len(when) else "-",
                }
            )
        frame = pd.DataFrame(records)
        notes = (
            "Per cohort of question "
            f"{data.question}; 'per person': median (range) of the measurements of a person. "
            "A cohort measured in another period, on another device or firmware can be "
            "told apart by the instrument's drift instead of the breath (Marco & "
            "Gutierrez-Galvez 2012): compare the columns between the cohorts."
        )
        months = pd.crosstab(
            dates.dt.strftime("%Y-%m").fillna("unknown").to_numpy(),
            data.cohort.to_numpy(),
            rownames=["month"],
            colnames=[None],
        ).reset_index()
        ctx.log.info(
            "data set (persons/measurements): %s",
            ", ".join(f"{r['cohort']} {r['persons']}/{r['measurements']}" for r in records),
        )
        facts = {"kind": "data_dataset", "question": data.question, "rows": records}
        out: dict[str, Any] = {
            "table": Table(
                ctx.node_id,
                f"Data set: cohorts of {data.question}",
                frame,
                notes,
                self.citations,
                facts,
            ),
            "months": Table(
                ctx.node_id,
                f"Measurements per month: cohorts of {data.question}",
                months,
                "Counts of measurements per calendar month of the acquisition time.",
            ),
            "figure": None,
        }
        if ctx.shareable_dir is not None and dates.notna().any():
            from breathlab.report import figdata

            path = ctx.shareable_dir / "dates.png"
            title = f"Measurement dates: cohorts of {data.question}"
            figdata.make(
                ctx,
                "dates",
                path,
                title,
                dates=pd.Series(dates).reset_index(drop=True),
                cohort=pd.Series(data.cohort).reset_index(drop=True),
                levels=list(levels),
            )
            out["figure"] = FigureRef(ctx.node_id, title, str(path), {"kind": "data_dates"})
        return out


@register_step("describe.curves")
class DescribeCurves(Step):
    """What the sensor curves look like per cohort: median and quartiles over persons
    of every sensor at every second (descriptive)."""

    version = "2"  # + the curves without the groups (curves_all.csv)
    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"table": StatTable, "figure": Figure}
    Params = OverviewParams
    evidence = ("lazic2010", "weissgerber2015")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: OverviewParams = self.params  # type: ignore[assignment]
        try:
            data = cohort_data(inputs, p.question, p.cohorts)
        except AnalysisError as exc:
            return not_computed(ctx, "Sensor curves", str(exc), self.outputs)
        title = f"Sensor curves: cohorts of {data.question}"
        try:
            parts = [split_curve_name(c) for c in data.X.columns]
        except ValueError:
            note = "Not computed: the features are not sensor curves (enose.curve)."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        means, cohort = person_means(data.X, data)
        levels = levels_of(data)
        long = []
        for level in levels:
            part = means[(cohort == level).to_numpy()]
            q = part.quantile([0.25, 0.5, 0.75])
            long.append(
                pd.DataFrame(
                    {
                        "cohort": level,
                        "sensor": [s for s, _ in parts],
                        "t": [t for _, t in parts],
                        "persons": len(part),
                        "q1": q.loc[0.25].to_numpy(),
                        "median": q.loc[0.5].to_numpy(),
                        "q3": q.loc[0.75].to_numpy(),
                    }
                )
            )
        summary = pd.concat(long, ignore_index=True)
        blind = blind_summary(data, parts)
        last = int(summary["t"].max())
        at_end = summary[summary["t"] == last]
        compact = at_end.pivot(index="sensor", columns="cohort", values="median").reindex(
            columns=levels
        )
        for level in levels:
            one = at_end[at_end["cohort"] == level].set_index("sensor")
            compact[level] = [
                f"{one.at[s, 'median']:.3g} [{one.at[s, 'q1']:.3g}-{one.at[s, 'q3']:.3g}]"
                for s in compact.index
            ]
        compact = compact.reset_index()
        persons = ", ".join(
            f"{level} {int(summary.loc[summary['cohort'] == level, 'persons'].iloc[0])}"
            for level in levels
        )
        notes = (
            f"G/G0 at the last second used (t = {last} s): median [quartiles] over persons "
            f"({persons}); a person's replicates are averaged first. The figure shows every "
            "second. Descriptive: no test per sensor and second."
        )
        facts: dict[str, Any] = {
            "kind": "data_curves",
            "question": data.question,
            "last_second": last,
        }
        out: dict[str, Any] = {
            "table": Table(ctx.node_id, title, compact, notes, self.citations, facts),
            "figure": None,
        }
        if ctx.shareable_dir is not None:
            from breathlab.report import figdata

            summary.to_csv(ctx.shareable_dir / "curves.csv", index=False)
            blind.to_csv(ctx.shareable_dir / "curves_all.csv", index=False)
            folder = ctx.shareable_dir.name  # paths relative to the run's shareable folder
            facts["csv"] = {"groups": f"{folder}/curves.csv", "all": f"{folder}/curves_all.csv"}
            path = ctx.shareable_dir / "curves.png"
            figdata.make(
                ctx, "curves", path, title, summary=summary, levels=list(levels), unit="G/G0"
            )
            out["figure"] = FigureRef(ctx.node_id, title, str(path), {"kind": "data_curves"})
        return out


@register_step("describe.sensors")
class DescribeSensors(Step):
    """The sensors themselves: baseline resistance (R0, from the file header) per
    sensor and cohort, and against the measurement date (descriptive)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {
        "features": FeatureMatrix,
        "cohorts": Labels,
        "signals": Input(SignalStore, optional=True),
    }
    outputs = {"table": StatTable, "figure": Figure}
    Params = OverviewParams
    evidence = ("marco2012", "lazic2010")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: OverviewParams = self.params  # type: ignore[assignment]
        try:
            data = cohort_data(inputs, p.question, p.cohorts)
        except AnalysisError as exc:
            return not_computed(ctx, "Sensor baselines", str(exc), self.outputs)
        title = f"Sensor baselines: cohorts of {data.question}"
        signals = inputs.get("signals")
        headers = getattr(signals, "headers", None)
        columns = (
            [c for c in headers.columns if str(c).startswith(BASELINE_PREFIX)]
            if headers is not None
            else []
        )
        if not columns or "measurement_ids" not in data.rows:
            note = "Not computed: the files carry no baseline resistances (R0) in their header."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        ids = data.rows["measurement_ids"].explode()
        found = headers.reindex(ids.to_numpy())[columns].apply(pd.to_numeric, errors="coerce")
        found.index = ids.index
        R0 = found.groupby(level=0).mean().reindex(data.X.index)
        R0.columns = [str(c)[len(BASELINE_PREFIX) :] for c in columns]
        R0 = R0.where(R0 > 0)
        means, cohort = person_means(R0, data)
        levels = levels_of(data)
        frame = pd.DataFrame(
            {
                level: [_quartiles(means.loc[(cohort == level).to_numpy(), s]) for s in R0]
                for level in levels
            },
            index=pd.Index(R0.columns, name="sensor"),
        ).reset_index()
        notes = (
            "Baseline resistance R0 (Ohm) of every sensor before the breath, from the file "
            "header: median [quartiles] over persons (a person's replicates averaged). R0 "
            "does not depend on the breath, so differences between cohorts or a trend over "
            "the measurement dates point to sensor drift or ageing (Marco & "
            "Gutierrez-Galvez 2012)."
        )
        facts = {"kind": "data_sensors", "question": data.question}
        out: dict[str, Any] = {
            "table": Table(ctx.node_id, title, frame, notes, self.citations, facts),
            "figure": None,
        }
        dates = _dates(data.rows)
        if ctx.shareable_dir is not None and dates.notna().any():
            from breathlab.report import figdata

            long = (
                R0.assign(date=dates.to_numpy(), cohort=data.cohort.to_numpy())
                .melt(id_vars=["date", "cohort"], var_name="sensor", value_name="value")
                .dropna()
            )
            path = ctx.shareable_dir / "baseline_time.png"
            figure_title = f"Sensor baselines over time: cohorts of {data.question}"
            figdata.make(
                ctx,
                "sensor_time",
                path,
                figure_title,
                frame=long,
                levels=list(levels),
                unit="R0 (Ohm)",
            )
            out["figure"] = FigureRef(
                ctx.node_id, figure_title, str(path), {"kind": "data_baseline_time"}
            )
        ctx.log.info(
            "sensor baselines: %d sensors, %d measurements with R0",
            R0.shape[1],
            int(R0.notna().any(axis=1).sum()),
        )
        return out


def device_of(rows: pd.DataFrame) -> pd.Series:
    """Device per feature row ('all' without a device field, 'unknown' when empty)."""
    if "device_id" in rows:
        return rows["device_id"].astype("string").fillna("unknown").astype(str)
    return pd.Series("all", index=rows.index, dtype=str)


def unit_means(
    values: pd.DataFrame, data: CohortData, device: pd.Series, agg: Any = "mean"
) -> pd.DataFrame:
    """One row per device, cohort and person (mean of the person's rows; a person's
    replicates count once). Index levels: device, cohort, person."""
    keys = [device.rename("device"), data.cohort.rename("cohort"), data.groups.rename("person")]
    return values.groupby(keys).agg(agg)


def end_values(data: CohortData) -> tuple[pd.DataFrame, int]:
    """G/G0 of every sensor at the last second used, one column per sensor."""
    parts = [split_curve_name(c) for c in data.X.columns]
    last = max(t for _, t in parts)
    columns = [c for c, (_, t) in zip(data.X.columns, parts, strict=True) if t == last]
    end = data.X[columns]
    end.columns = [split_curve_name(c)[0] for c in columns]
    return end, last


@register_step("describe.drift")
class DescribeDrift(Step):
    """Drift of the response over the measurement dates, per device: the total signal and
    every sensor's value at the last second against the measurement day (descriptive)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"table": StatTable, "figure_all": Figure, "figure_groups": Figure}
    Params = OverviewParams
    evidence = ("marco2012", "lazic2010", "spearman1904")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: OverviewParams = self.params  # type: ignore[assignment]
        try:
            data = cohort_data(inputs, p.question, p.cohorts)
        except AnalysisError as exc:
            return not_computed(ctx, "Drift of the response", str(exc), self.outputs)
        title = f"Drift of the response: cohorts of {data.question}"
        empty = {"figure_all": None, "figure_groups": None}
        try:
            end, last = end_values(data)
        except ValueError:
            note = "Not computed: the features are not sensor curves (enose.curve)."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), **empty}
        dates = _dates(data.rows)
        if dates.isna().all():
            note = "Not computed: the measurements carry no acquisition time."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), **empty}
        values = end.assign(**{TOTAL: checks.technical_descriptors(data.X)["total_signal"]})
        device = device_of(data.rows)
        day = measurement_day(dates)
        units = unit_means(values.assign(_day=day), data, device)
        records = []
        for name, part in units.groupby(level="device", sort=True):
            for quantity in [TOTAL, *end.columns]:
                rho, _ = checks.spearman(part["_day"], part[quantity])
                n = int(part[["_day", quantity]].dropna().shape[0])
                records.append({"device": str(name), "quantity": quantity, "rho": rho, "n": n})
        long = pd.DataFrame(records)
        frame = long.assign(
            value=[
                f"{r:+.2f} ({n})" if np.isfinite(r) else f"- ({n})"
                for r, n in zip(long["rho"], long["n"], strict=True)
            ]
        ).pivot(index="quantity", columns="device", values="value")
        frame = frame.reindex([TOTAL, *end.columns]).reset_index()
        frame.columns.name = None
        notes = (
            f"Spearman rho of each quantity with the measurement day, per device (persons in "
            f"brackets; a person's replicates averaged, per cohort). Quantities: the {TOTAL} "
            f"(sum of all curve values of a measurement) and each sensor's G/G0 at the last "
            f"second used (t = {last} s). A size, not a test. A trend within one device "
            "points to drift of the sensors or of the sampling, independent of the groups "
            "(Marco & Gutierrez-Galvez 2012); compare with the cohorts' measurement periods."
        )
        strongest = long.dropna(subset=["rho"])
        ctx.log.info(
            "drift of the response: %d device(s), largest |rho| %s",
            long["device"].nunique(),
            f"{strongest['rho'].abs().max():.2f}" if len(strongest) else "-",
        )
        facts = {
            "kind": "data_drift",
            "question": data.question,
            "last_second": last,
            "rows": json_rows(long),
        }
        out: dict[str, Any] = {
            "table": Table(ctx.node_id, title, frame, notes, self.citations, facts),
            **empty,
        }
        if ctx.shareable_dir is not None:
            from breathlab.report import figdata

            points = values.assign(date=dates.to_numpy(), device=device, cohort=data.cohort)
            points = points.dropna(subset=["date"])
            for key, by, kind, label in (
                ("figure_all", "device", "data_drift_all", "by device"),
                ("figure_groups", "cohort", "data_drift_groups", "by cohort"),
            ):
                long_points = (
                    points.drop(columns=["device", "cohort"])
                    .assign(cohort=points[by].to_numpy())
                    .melt(id_vars=["date", "cohort"], var_name="sensor", value_name="value")
                    .dropna()
                )
                path = ctx.shareable_dir / f"drift_{by}.png"
                figure_title = f"Response over time ({label}): cohorts of {data.question}"
                levels = sorted(long_points["cohort"].unique())
                figdata.make(
                    ctx,
                    "sensor_time",
                    path,
                    figure_title,
                    frame=long_points,
                    levels=list(levels),
                    unit="G/G0 (total: sum)",
                    log=False,
                )
                out[key] = FigureRef(ctx.node_id, figure_title, str(path), {"kind": kind})
        return out


class StructureParams(OverviewParams):
    basis: ClassVar[dict[str, Basis]] = {
        "outlier_components": own(
            "the two plotted components; flags for review only, nothing is removed",
            asked=False,
        ),
        "quantile": backed(
            Evidence("rousseeuw1990", claim="the 0.975 quantile of the chi-squared distribution")
        ),
    }
    outlier_components: int = Field(
        # as describe.pca: the two plotted components, so every flag can be seen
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


@register_step("describe.structure")
class DescribeStructure(Step):
    """Structure of the curves per device: PCA of the persons coloured by month and by
    cohort, robust outlier flags (counts only) and the correlation between the sensors
    (descriptive)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE  # the PCA ignores the cohorts; only the colouring uses them
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {
        "table": StatTable,
        "correlation": StatTable,
        "figure_all": Figure,
        "figure_groups": Figure,
    }
    Params = StructureParams
    evidence = (
        "leek2010",
        "rousseeuw1990",
        "rousseeuw1999",
        "spearman1904",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: StructureParams = self.params  # type: ignore[assignment]
        try:
            data = cohort_data(inputs, p.question, p.cohorts)
        except AnalysisError as exc:
            return not_computed(ctx, "Structure of the curves", str(exc), self.outputs)
        title = f"Structure of the curves: cohorts of {data.question}"
        device = device_of(data.rows)
        dates = _dates(data.rows)
        month = dates.dt.strftime("%Y-%m").fillna("unknown")
        units = unit_means(data.X, data, device)
        first_month = unit_means(pd.DataFrame({"m": month}), data, device, agg=most_frequent)["m"]
        seed = ctx.seed % (2**31)
        records, panels_all, panels_groups, flagged_units = [], [], [], []
        for name, part in units.groupby(level="device", sort=True):
            n = len(part)
            if n < 3 or part.shape[1] < 2:
                records.append(
                    {
                        "device": str(name),
                        "persons": n,
                        "PC1 %": np.nan,
                        "PC2 %": np.nan,
                        "outlier flags": None,
                    }
                )
                continue
            scores, variance = checks.pca_scores(part.to_numpy(), 2, seed, log=False)
            k = min(p.outlier_components, scores.shape[1])
            flagged, _ = checks.robust_outliers(scores[:, :k], seed, p.quantile)
            records.append(
                {
                    "device": str(name),
                    "persons": n,
                    "PC1 %": round(100 * float(variance[0]), 1),
                    "PC2 %": round(100 * float(variance[1]), 1),
                    "outlier flags": int(flagged.sum()),
                }
            )
            months = first_month.loc[part.index].reset_index(drop=True)
            cohorts = pd.Series(part.index.get_level_values("cohort"), dtype=str)
            panels_all.append((str(name), scores, variance, months, flagged))
            panels_groups.append((str(name), scores, variance, cohorts, flagged))
            flagged_units += [idx for idx, f in zip(part.index, flagged, strict=True) if f]
        frame = pd.DataFrame(records)
        try:
            end, last = end_values(data)
        except ValueError:
            end, last = data.X, None
        correlation = []
        for name, part in unit_means(end, data, device).groupby(level="device", sort=True):
            if len(part) < 3:
                continue
            matrix = part.reset_index(drop=True).corr(method="spearman").round(2)
            matrix.insert(0, "sensor", matrix.index)
            matrix.insert(0, "device", str(name))
            correlation.append(matrix.reset_index(drop=True))
        corr = pd.concat(correlation, ignore_index=True) if correlation else pd.DataFrame()
        if ctx.workdir is not None and flagged_units:  # persons: private only
            pd.DataFrame(flagged_units, columns=["device", "cohort", "subject_id"]).to_csv(
                ctx.workdir / "outliers.csv", index=False
            )
            ctx.private(f"{len(flagged_units)} outlier flag(s) written to outliers.csv")
        ctx.log.info(
            "structure of the curves: %s",
            ", ".join(
                f"{r['device']} {r['persons']} persons, {r['outlier flags']} flag(s)"
                for r in records
            ),
        )
        notes = (
            "Per device a principal component analysis of the standardised curve values, "
            "one point per person and cohort (replicates averaged); the cohorts are not "
            "used to find the components. Points that order by month point to drift; "
            "outlier flags: robust Mahalanobis distance on the leading components above the "
            f"chi-squared {p.quantile} quantile (Rousseeuw & Van Zomeren 1990); counts "
            "only, nothing is removed. Fewer than three persons on a device: no PCA."
        )
        corr_notes = (
            "Spearman correlation between the sensors' G/G0 "
            + (f"at the last second used (t = {last} s)" if last is not None else "")
            + ", over persons, per device. Highly correlated sensors carry the same "
            "information."
        )
        facts = {"kind": "data_structure", "question": data.question, "rows": json_rows(frame)}
        out: dict[str, Any] = {
            "table": Table(ctx.node_id, title, frame, notes, self.citations, facts),
            "correlation": Table(
                ctx.node_id,
                f"Correlation between sensors: cohorts of {data.question}",
                corr,
                corr_notes,
                (cite("spearman1904"),),
            ),
            "figure_all": None,
            "figure_groups": None,
        }
        if ctx.shareable_dir is not None and panels_all:
            from breathlab.report import figdata

            for key, panels, by, kind in (
                ("figure_all", panels_all, "month", "data_structure_all"),
                ("figure_groups", panels_groups, "cohort", "data_structure_groups"),
            ):
                path = ctx.shareable_dir / f"structure_{by}.png"
                figure_title = f"Structure of the curves by {by}: cohorts of {data.question}"
                figdata.make(ctx, "pca_panels", path, figure_title, panels=panels)
                out[key] = FigureRef(ctx.node_id, figure_title, str(path), {"kind": kind})
        return out


def recording_quality(signal: pd.DataFrame) -> dict[str, Any]:
    """Exact defects of one recording (no thresholds): last second, a gap (a step between
    two time points larger than the recording's most common step), sensors constant over
    the recording, non-finite values. Zero-point rows are left out."""
    data = signal[~signal["zero_point"].astype(bool)]
    values = pd.to_numeric(data["value"], errors="coerce")
    finite = np.isfinite(values.to_numpy(dtype=float))
    t = pd.to_numeric(data["t_s"], errors="coerce")
    gap = False
    constant: list[str] = []
    for sensor, part in data.assign(_v=values, _t=t).groupby("sensor", sort=True):
        times = np.unique(part["_t"].dropna().to_numpy(dtype=float))
        if len(times) > 2:
            steps = np.round(np.diff(times), 6)
            common = pd.Series(steps).mode().min()
            gap |= bool((steps > common * (1 + 1e-6)).any())
        v = part["_v"].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if len(v) > 1 and np.all(v == v[0]):
            constant.append(str(sensor))
    return {
        "last_second": float(t.max()) if t.notna().any() else np.nan,
        "gap": gap,
        "constant": constant,
        "non_finite": bool((~finite).any()),
    }


@register_step("describe.quality")
class DescribeQuality(Step):
    """Data quality of every eNose recording read, per device: recording lengths, gaps,
    constant sensors and non-finite values (counts; which recordings in private/). No
    labels, no thresholds (descriptive)."""

    data_handling = True
    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"table": StatTable}

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        signals = inputs["signals"]
        table = getattr(inputs["measurements"], "table", None)
        title = "Data quality of the recordings"
        ids = signals.ids(CHANNELS) if hasattr(signals, "ids") else []
        if not ids:
            note = "Not computed: no sensor recordings (eNose) were read."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        device = (
            table.set_index("measurement_id")["device_id"].astype("string")
            if table is not None and "device_id" in table
            else pd.Series(dtype="string")
        )
        per_file = []
        for mid in ids:
            found = recording_quality(signals.load(mid))
            name = device.get(mid, pd.NA)
            found["device"] = "unknown" if pd.isna(name) else str(name)
            found["measurement_id"] = mid
            per_file.append(found)
        files = pd.DataFrame(per_file)
        records = []
        for name, part in files.groupby("device", sort=True):
            lengths = part["last_second"].dropna()
            sensors = pd.Series([s for c in part["constant"] for s in c], dtype=str)
            records.append(
                {
                    "device": str(name),
                    "recordings": len(part),
                    "length (s)": ", ".join(
                        f"{sec:g} x{n}" for sec, n in lengths.value_counts().sort_index().items()
                    )
                    or "-",
                    "with a gap": int(part["gap"].sum()),
                    "with a constant sensor": int(part["constant"].map(bool).sum()),
                    "constant sensors": ", ".join(
                        f"{s} x{n}" for s, n in sensors.value_counts().sort_index().items()
                    )
                    or "-",
                    "non-finite values": int(part["non_finite"].sum()),
                }
            )
        frame = pd.DataFrame(records)
        problems = files["gap"] | files["constant"].map(bool) | files["non_finite"]
        if ctx.workdir is not None and problems.any():  # measurement IDs: private only
            files.loc[problems].assign(
                constant=files.loc[problems, "constant"].map(";".join)
            ).to_csv(ctx.workdir / "quality.csv", index=False)
            ctx.private(f"{int(problems.sum())} recording(s) with a finding in quality.csv")
        ctx.log.info(
            "data quality: %d recordings, %d with a finding", len(files), int(problems.sum())
        )
        notes = (
            "Every eNose recording read, before any group or selection; zero point left "
            "out. Length: last second recorded. Gap: a step between two time points larger "
            "than the recording's most common step. Constant sensor: the same value over the "
            "whole recording (a dead or disconnected channel). Exact definitions without "
            "thresholds; saturated or noisy recordings are not flagged (no sourced "
            "threshold). Which recordings: in the private folder of the run."
        )
        facts = {"kind": "data_quality", "rows": json_rows(frame)}
        return {"table": Table(ctx.node_id, title, frame, notes, (), facts)}
