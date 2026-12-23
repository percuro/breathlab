"""GC-IMS steps (dev log M21): from raw GC-IMS runs to a feature matrix.

Built like the GC-MS steps (``gcms_steps``): every step looks at one run only, signal
steps write derived runs into the signal cache, and the store's headers record what was
done: ``drift_unit`` (``ms`` / ``rip_relative``), ``ims_cropped``, ``ims_smoothed``,
``ims_aligned``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab.io.readers import IMS
from breathlab.io.readers.mea import DRIFT_UNIT
from breathlab.io.signals import SignalSet
from breathlab.metadata.measurements import Measurements
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Basis, Step, StepContext, StepParams, backed
from breathlab.pipeline.types import FeatureMatrix, MeasurementTable, Scope, SignalStore, Stage
from breathlab.preprocess import ims
from breathlab.preprocess.gcms_steps import (
    SelectRuns,
    derive,
    feature_set,
    file_salt,
    header_values,
    position_list,
    read_reference,
    runs_marked,
    window_problems,
)
from breathlab.preprocess.steps import PreprocessError
from breathlab.references import Evidence


def _runs(signals: SignalSet, step: str) -> list[str]:
    ids = signals.ids(IMS)
    if not ids:
        raise PreprocessError(f"{step}: no GC-IMS run (signal kind ims)")
    return ids


def _drift_unit(signals: SignalSet, ids: list[str]) -> str:
    units = set(header_values(signals, ids, DRIFT_UNIT).fillna("ms").astype(str))
    if len(units) != 1:
        raise PreprocessError("the GC-IMS runs have different drift axes")
    return units.pop()


def _history(signals: SignalSet, ids: list[str]) -> list[str]:
    done = [f"drift axis {_drift_unit(signals, ids)}"]
    for key, label in (
        ("ims_aligned", "aligned"),
        ("ims_cropped", "cropped"),
        ("ims_smoothed", "smoothed"),
    ):
        values = sorted(set(header_values(signals, ids, key).dropna().astype(str)))
        if values:
            done.append(f"{label} {'/'.join(values)}")
    return [f"GC-IMS runs: {len(ids)} ({'; '.join(done)})"]


@register_step("ims.select")
class ImsSelect(SelectRuns):
    """Choose the GC-IMS runs (signal kind ims) of one modality."""

    signal_kind = IMS
    instrument = "GC-IMS"


class CropParams(StepParams):
    rt_min: float | None = Field(None, ge=0, description="First retention time (s) to keep")
    rt_max: float | None = Field(None, gt=0, description="Last retention time (s) to keep")
    dt_min: float | None = Field(None, ge=0, description="Smallest drift time (current axis)")
    dt_max: float | None = Field(None, gt=0, description="Largest drift time (current axis)")


@register_step("ims.crop")
class ImsCrop(Step):
    """Keep an a priori window of retention time and drift time (e.g. without the RIP)."""

    data_handling = True
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = CropParams
    cacheable = False

    def check(self) -> list[str]:
        return window_problems(self.params, ("rt", "dt"))

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: CropParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _runs(signals, self.name)
        unit = _drift_unit(signals, ids)

        def one(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            out = ims.crop(frame, p.rt_min, p.rt_max, p.dt_min, p.dt_max)
            return out, {"spectra": len(out), "drift": out.shape[1] - 1}

        material = {**p.model_dump(mode="json"), "unit": unit}
        out, infos = derive(self.name, signals, ids, material, one, ctx, {"ims_cropped": "yes"})
        ctx.log.info(
            "GC-IMS crop (drift axis %s): spectra kept per run %d-%d, drift points %d-%d",
            unit,
            min(i["spectra"] for i in infos),
            max(i["spectra"] for i in infos),
            min(i["drift"] for i in infos),
            max(i["drift"] for i in infos),
        )
        return {"signals": out}


class RipParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "n_spectra": backed(
            Evidence("christmann2022", note="the first spectrum holds the RIP only")
        ),
    }
    # 1 as gc-ims-tools (the first spectrum holds the RIP only); not from a publication
    n_spectra: int = Field(1, ge=1, description="Spectra at the start averaged to find the RIP")


@register_step("ims.rip_relative")
class ImsRipRelative(Step):
    """Drift time relative to the reactant ion peak (RIP at 1) of each run."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = RipParams
    cacheable = False
    evidence = ("christmann2022", "vautz2009")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: RipParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _runs(signals, self.name)
        if _drift_unit(signals, ids) != "ms":
            raise PreprocessError("ims.rip_relative: the drift axis is RIP-relative already")
        if runs_marked(signals, ids, "ims_cropped"):
            raise PreprocessError(
                "ims.rip_relative finds the RIP in the runs as read: put it before ims.crop"
            )

        def one(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            out, rip = ims.rip_relative(frame, p.n_spectra)
            return out, {"rip_ms": rip}

        out, infos = derive(
            self.name,
            signals,
            ids,
            p.model_dump(mode="json"),
            one,
            ctx,
            {DRIFT_UNIT: "rip_relative"},
        )
        rips = np.array([i["rip_ms"] for i in infos])
        ctx.log.info(
            "GC-IMS RIP position: median %.3f ms, range %.3f-%.3f ms over %d run(s)",
            float(np.median(rips)),
            float(rips.min()),
            float(rips.max()),
            len(rips),
        )
        return {"signals": out}


class SmoothParams(StepParams):
    # no literature default: the user sets the window and the order
    window: int = Field(..., ge=3, description="Points in the filter window")
    order: int = Field(..., ge=1, le=5, description="Order of the fitted polynomial")
    direction: Literal["drift", "retention", "both"] = Field(
        "both", description="Axis or axes along which to smooth"
    )


@register_step("ims.smooth")
class ImsSmooth(Step):
    """Savitzky-Golay smoothing along the drift and / or the retention axis."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = SmoothParams
    cacheable = False
    evidence = ("savitzky1964",)

    def check(self) -> list[str]:
        p: SmoothParams = self.params  # type: ignore[assignment]
        return ["order must be smaller than window"] if p.order >= p.window else []

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: SmoothParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _runs(signals, self.name)
        if runs_marked(signals, ids, "ims_smoothed"):
            raise PreprocessError("ims.smooth: the runs are smoothed already")

        def one(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            return ims.smooth(frame, p.window, p.order, p.direction), {}

        label = f"savgol {p.window}/{p.order} {p.direction}"
        out, _ = derive(
            self.name, signals, ids, p.model_dump(mode="json"), one, ctx, {"ims_smoothed": label}
        )
        ctx.log.info("GC-IMS smoothing (%s): %d run(s)", label, len(ids))
        return {"signals": out}


class AlignParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "order": backed(
            "eilers2004", Evidence("bloemberg2010", claim="the quadratic warp as the default")
        ),
    }
    reference: Path = Field(
        ..., description="External reference run (a file, never a mean of the samples)"
    )
    reader: str | None = Field(None, description="Reader of the reference (default: the runs')")
    dt_min: float = Field(..., ge=0, description="Drift range summed for the alignment: from")
    dt_max: float = Field(..., gt=0, description="... to (leave the RIP out)")
    # NEW: quadratic warp as gcms.align (Eilers 2004; R package ptw, unverified)
    order: int = Field(2, ge=1, le=5, description="Degree of the warping polynomial")


@register_step("ims.align")
class ImsAlign(Step):
    """Align the retention axis of every run to an external reference run (parametric
    time warping of the summed drift range); intensities unchanged."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = AlignParams
    cacheable = False
    evidence = ("eilers2004", "bloemberg2010")

    def check(self) -> list[str]:
        p: AlignParams = self.params  # type: ignore[assignment]
        return ["dt_max must be larger than dt_min"] if p.dt_max <= p.dt_min else []

    def cache_salt(self, ctx: StepContext) -> str:
        return file_salt(self.params.reference)  # type: ignore[attr-defined]

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: AlignParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        m: Measurements = inputs["measurements"]
        ids = _runs(signals, self.name)
        for key, what in (("ims_cropped", "ims.crop"), ("ims_smoothed", "ims.smooth")):
            if runs_marked(signals, ids, key):
                raise PreprocessError(
                    f"ims.align compares the runs with the reference as read: put it before {what}"
                )
        if _drift_unit(signals, ids) != "ms":
            raise PreprocessError(
                "ims.align reads the reference as read (drift in ms): put it before "
                "ims.rip_relative"
            )
        frame = read_reference(self.name, p.reference, p.reader, m, ids, ctx, IMS)
        reference = ims.summed(frame, p.dt_min, p.dt_max)

        def one(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            out, shift, _warp = ims.align(table, reference, p.dt_min, p.dt_max, p.order)
            return out, {"shift": shift}

        material = {**p.model_dump(mode="json"), "reference": file_salt(p.reference)}
        out, infos = derive(self.name, signals, ids, material, one, ctx, {"ims_aligned": "ptw"})
        shifts = np.array([i["shift"] for i in infos])
        ctx.log.info(
            "GC-IMS alignment (PTW, order %d) to an external reference: %d run(s); largest "
            "shift per run median %.2f s, max %.2f s",
            p.order,
            len(ids),
            float(np.median(shifts)),
            float(shifts.max()),
        )
        return {"signals": out}


def _edges(start: float, end: float, width: float) -> np.ndarray:
    cells = int(np.ceil((end - start) / width - 1e-9))
    return start + width * np.arange(cells + 1)


class GridParams(StepParams):
    # no literature default: the grid follows the method and is set by the user
    rt_start: float = Field(..., ge=0, description="First retention edge (s)")
    rt_end: float = Field(..., gt=0, description="Last retention edge (s)")
    rt_width: float = Field(..., gt=0, description="Retention cell width (s)")
    dt_start: float = Field(..., ge=0, description="First drift edge (current axis)")
    dt_end: float = Field(..., gt=0, description="Last drift edge (current axis)")
    dt_width: float = Field(..., gt=0, description="Drift cell width (current axis)")


@register_step("ims.grid")
class ImsGrid(Step):
    """Volume per cell of a fixed grid retention time x drift time: the same columns for
    every run and for new data."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    # the volume in cells the user names; nothing is fitted and no value has a default
    data_handling = True
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"features": FeatureMatrix}
    Params = GridParams

    def check(self) -> list[str]:
        p: GridParams = self.params  # type: ignore[assignment]
        problems = []
        if p.rt_end <= p.rt_start:
            problems.append("rt_end must be larger than rt_start")
        if p.dt_end <= p.dt_start:
            problems.append("dt_end must be larger than dt_start")
        return problems

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: GridParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _runs(signals, self.name)
        unit = _drift_unit(signals, ids)
        rt_edges = _edges(p.rt_start, p.rt_end, p.rt_width)
        dt_edges = _edges(p.dt_start, p.dt_end, p.dt_width)
        n_rt, n_dt = len(rt_edges) - 1, len(dt_edges) - 1
        values = np.empty((len(ids), n_rt * n_dt))
        for i, mid in enumerate(ids):
            ctx.progress(i / max(len(ids), 1))
            values[i] = ims.grid_volumes(signals.load(mid), rt_edges, dt_edges).ravel()
        rt_lo = np.repeat(rt_edges[:-1], n_dt)
        dt_lo = np.tile(dt_edges[:-1], n_rt)
        tag = "rdt" if unit == "rip_relative" else "dt"
        names = [f"ims_rt{a:g}_{tag}{b:g}" for a, b in zip(rt_lo, dt_lo, strict=True)]
        X = pd.DataFrame(values, index=ids, columns=names)
        info = pd.DataFrame(
            {
                "kind": "ims_cell",
                "drift_unit": unit,
                "rt_lo": rt_lo,
                "rt_hi": rt_lo + p.rt_width,
                "dt_lo": dt_lo,
                "dt_hi": dt_lo + p.dt_width,
            },
            index=names,
        )
        history = [
            *_history(signals, ids),
            f"ims.grid: volume per cell, retention {p.rt_start:g}-{p.rt_end:g} s in steps of "
            f"{p.rt_width:g}, drift ({unit}) {p.dt_start:g}-{p.dt_end:g} in steps of "
            f"{p.dt_width:g}",
        ]
        ctx.log.info("GC-IMS grid: %d runs x %d cells (%d x %d)", len(ids), n_rt * n_dt, n_rt, n_dt)
        return feature_set(X, info, inputs["measurements"], history, ctx)


class TargetedParams(StepParams):
    positions: Path = Field(
        ...,
        description="CSV with name, rt, rt_half_width, dt, dt_half_width (frozen windows)",
    )


def read_windows(path: Path) -> pd.DataFrame:
    return position_list(
        path,
        "ims.targeted",
        ("rt", "rt_half_width", "dt", "dt_half_width"),
        ("rt_half_width", "dt_half_width"),
        "the positions must be numbers (half widths > 0)",
    )


@register_step("ims.targeted")
class ImsTargeted(Step):
    """Volume in frozen windows (retention x drift) from a position list; a window
    without signal has volume 0."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    # the volume in windows the user names; nothing is fitted
    data_handling = True
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"features": FeatureMatrix}
    Params = TargetedParams

    def cache_salt(self, ctx: StepContext) -> str:
        return file_salt(self.params.positions)  # type: ignore[attr-defined]

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: TargetedParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _runs(signals, self.name)
        unit = _drift_unit(signals, ids)
        pos = read_windows(p.positions)
        args = (
            pos["rt"].to_numpy(),
            pos["rt_half_width"].to_numpy(),
            pos["dt"].to_numpy(),
            pos["dt_half_width"].to_numpy(),
        )
        values = np.empty((len(ids), len(pos)))
        for i, mid in enumerate(ids):
            ctx.progress(i / max(len(ids), 1))
            values[i] = ims.window_volumes(signals.load(mid), *args)
        names = pos["name"].astype(str).tolist()
        X = pd.DataFrame(values, index=ids, columns=names)
        info = pd.DataFrame(
            {
                "kind": "ims_target",
                "drift_unit": unit,
                "rt": args[0],
                "rt_half_width": args[1],
                "dt": args[2],
                "dt_half_width": args[3],
            },
            index=names,
        )
        history = [
            *_history(signals, ids),
            f"ims.targeted: volume in {len(pos)} frozen windows (drift axis {unit})",
        ]
        ctx.log.info("GC-IMS targeted: %d runs x %d windows", len(ids), len(pos))
        return feature_set(X, info, inputs["measurements"], history, ctx)
