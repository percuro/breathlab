"""Preprocessing steps (DESIGN §5.1 / §5.2)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab import paths
from breathlab.config.models import RunConfig
from breathlab.features import (
    OCCASION,
    FeatureSet,
    mixed_occasions,
    mixed_occasions_message,
    rows_from_measurements,
    study_mask,
)
from breathlab.io.files import sha256_file, sha256_json
from breathlab.io.formats.library import resolve_reader
from breathlab.io.readers import CHANNELS, RATIO_TO_BASELINE, SPECTRA, VALUE_QUANTITY
from breathlab.io.signals import SignalSet, write_parquet_atomic
from breathlab.metadata.measurements import Measurements
from breathlab.paths import safe_name
from breathlab.pipeline.executor import atomic_write_json
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import (
    Basis,
    InFoldStep,
    Step,
    StepContext,
    StepParams,
    own,
)
from breathlab.pipeline.types import (
    FeatureMatrix,
    MeasurementTable,
    MsRunSet,
    Scope,
    SignalStore,
    Stage,
    StatTable,
    Windows,
)
from breathlab.preprocess import enose
from breathlab.preprocess import normalise as norm
from breathlab.preprocess.enose import (
    SUMMARY_FEATURES,
    EnoseParams,
    curve_features,
    curve_values,
    split_curve_name,
)
from breathlab.preprocess.ms.features import (
    FeatureParams,
    feature_name,
    region_means,
    subtract_background,
)
from breathlab.preprocess.ms.runs import MsRuns
from breathlab.preprocess.ms.window import (
    WindowParams,
    breath_scans,
    detect_window,
    full_trace,
    window_from_detection,
)
from breathlab.references import Evidence


class PreprocessError(Exception):
    """Preprocessing cannot continue (message holds counts only)."""


def ids_for(signals: SignalSet, m: Measurements, kind: str, modality: str | None) -> list[str]:
    """Measurements of one signal kind (and one modality when several are present)."""
    ids = signals.ids(kind)
    # 'modality' is an optional field: a source that sets none has no such column
    known = (
        m.table.set_index("measurement_id")["modality"].dropna()
        if "modality" in m.table.columns
        else pd.Series(dtype=object)
    )
    if modality is not None:
        allowed = set(known.index[known == modality])
        ids = [i for i in ids if i in allowed]
    else:
        modalities = set(known[known.index.isin(ids)])
        if len(modalities) > 1:
            raise PreprocessError(
                f"several modalities ({', '.join(sorted(map(str, modalities)))}): set the "
                "step parameter 'modality' (one step per modality)"
            )
    return ids


def load_window_overrides(path: Path | None) -> dict[str, dict[str, Any]]:
    """``measurement_id,start_scan,end_scan,exclude`` (empty cells keep the detection)."""
    if path is None or not Path(path).is_file():
        return {}
    frame = pd.read_csv(path, dtype={"measurement_id": str})
    out: dict[str, dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        entry: dict[str, Any] = {}
        for bound in ("start_scan", "end_scan"):
            value = row.get(bound)
            if value is not None and not pd.isna(value):
                entry[bound] = int(value)
        exclude = row.get("exclude")
        entry["exclude"] = exclude is not None and not pd.isna(exclude) and int(exclude) == 1
        out[str(row["measurement_id"])] = entry
    return out


# --- MS -------------------------------------------------------------------------------
class SelectParams(StepParams):
    modality: str | None = Field(None, description="e.g. ms_pos; required if several")


@register_step("ms.select")
class MsSelect(Step):
    """Choose the MS runs of one modality (e.g. positive mode) for the following steps."""

    data_handling = True
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"runs": MsRunSet}
    Params = SelectParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: SelectParams = self.params  # type: ignore[assignment]
        ids = ids_for(inputs["signals"], inputs["measurements"], SPECTRA, p.modality)
        if not ids:
            raise PreprocessError("no MS run selected")
        ctx.log.info("ms runs selected: %d (modality %s)", len(ids), p.modality or "single")
        return {"runs": MsRuns(inputs["signals"], ids, p.modality)}


class ScanNormaliseParams(StepParams):
    method: str = Field("tic", pattern="^tic$", description="tic: intensity / TIC of its scan")


@register_step("ms.scan_normalise")
class MsScanNormalise(Step):
    """Divide every peak by the TIC of its scan (before binning; the default)."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = ("own_method",)
    inputs = {"runs": MsRunSet}
    outputs = {"runs": MsRunSet}
    Params = ScanNormaliseParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        try:
            return {"runs": inputs["runs"].with_op({"op": "scan_normalise", "method": "tic"})}
        except ValueError as exc:
            raise PreprocessError(str(exc)) from None


class BinParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "width": own("m/z bin width; depends on the resolution of the instrument"),
    }
    width: float = Field(0.1, gt=0, description="m/z bin width in Da: floor(mz / width) * width")


@register_step("ms.bin")
class MsBin(Step):
    """Sum the peaks of every scan into m/z bins of fixed width."""

    version = "2"  # m/z on a bin edge (0.3.0)
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = ("own_method",)
    inputs = {"runs": MsRunSet}
    outputs = {"runs": MsRunSet}
    Params = BinParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        width = self.params.width  # type: ignore[attr-defined]
        try:
            return {"runs": inputs["runs"].with_op({"op": "bin", "width": width})}
        except ValueError as exc:
            raise PreprocessError(str(exc)) from None


# the numbers of the window detection depend on the instrument and the breathing manoeuvre
WINDOW_VALUE = own("window detection; depends on instrument and breathing manoeuvre")


class WindowStepParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "baseline_scans": WINDOW_VALUE,
        "k": WINDOW_VALUE,
        "min_consecutive": WINDOW_VALUE,
        "rise_scans": WINDOW_VALUE,
        "meas_baseline_scans": WINDOW_VALUE,
        "window_length": WINDOW_VALUE,
        "breath_min_run": WINDOW_VALUE,
    }
    baseline_scans: int = Field(90, ge=1, description="Background scans before the start")
    k: float = Field(5.0, gt=0, description="Threshold factor: median ± k * MAD (unscaled)")
    min_consecutive: int = Field(10, ge=1, description="Consecutive scans for a transition")
    rise_scans: int = Field(12, ge=0, description="Scans skipped after the start")
    meas_baseline_scans: int = Field(42, ge=1, description="Plateau scans for the end search")
    mode: str = Field(
        "fixed",
        pattern="^(fixed|variable)$",
        description="fixed: window_length scans after the rise; variable: up to the "
        "detected end of the measurement",
    )
    window_length: int = Field(
        36, ge=1, description="Fixed window; a variable length scales sporadic bins by 1/length"
    )
    direct_field: str = Field("sample_type", description="Field that marks direct runs")
    direct_values: list[str] = Field(
        default_factory=lambda: ["direct"], description="Values of that field for direct runs"
    )
    breath_min_run: int = Field(
        1, ge=1, description="Direct runs: minimum consecutive scans per breath (1 = legacy)"
    )


@register_step("ms.windows")
class MsWindows(Step):
    """Measurement and background window per MS run from the TIC trace (+ manual review)."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = ("own_method",)
    inputs = {"measurements": MeasurementTable, "runs": MsRunSet}
    outputs = {"windows": Windows}
    Params = WindowStepParams

    def cache_salt(self, ctx: StepContext) -> str:
        config = ctx.config
        path = config.manual.windows if isinstance(config, RunConfig) else None
        if path is not None and Path(path).is_file():
            return sha256_file(Path(path))
        return ""

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: WindowStepParams = self.params  # type: ignore[assignment]
        wp = WindowParams(
            baseline_scans=p.baseline_scans,
            k=p.k,
            min_consecutive=p.min_consecutive,
            rise_scans=p.rise_scans,
            meas_baseline_scans=p.meas_baseline_scans,
            mode=p.mode,
            window_length=p.window_length,
        )
        m: Measurements = inputs["measurements"]
        runs: MsRuns = inputs["runs"]
        config = ctx.config if isinstance(ctx.config, RunConfig) else None
        overrides = load_window_overrides(config.manual.windows if config else None)
        ids = runs.ids
        unknown = set(overrides) - set(runs.signals.ids(SPECTRA))
        if unknown:
            ctx.log.warning("manual windows: %d entries for unknown runs ignored", len(unknown))
        meta = m.table.set_index("measurement_id")
        rows = []
        for i, mid in enumerate(ids):
            ctx.progress(i / max(len(ids), 1))
            trace = full_trace(runs.raw(mid))  # always the raw TIC, whatever comes later
            override = overrides.get(mid, {})
            row: dict[str, Any] = {"measurement_id": mid, "manual": bool(override)}
            if override.get("exclude"):
                rows.append({**row, "status": "excluded"})
                continue
            if trace.empty:
                rows.append({**row, "status": "empty"})
                continue
            last = int(trace["spec_id"].max())
            direct = str(meta.loc[mid].get(p.direct_field)) in p.direct_values
            if direct:
                scans = breath_scans(trace, wp, p.breath_min_run)
                if not scans:
                    rows.append({**row, "mode": "breaths", "status": "no_breaths"})
                    continue
                start = min(scans)
                rows.append(
                    {
                        **row,
                        "mode": "breaths",
                        "status": "ok",
                        "start_scan": start,
                        "end_scan": max(scans),
                        "background_end": start,
                        "background_start": max(0, start - wp.baseline_scans),
                        "breath_scans": scans,
                        "n_scans": len(scans),
                    }
                )
                continue
            detected = detect_window(trace, wp, start=override.get("start_scan"))
            if "end_scan" in override:
                detected["end_scan"], detected["end_found"] = override["end_scan"], True
            if not detected["start_found"]:
                rows.append({**row, "mode": "window", "status": "no_start"})
                continue
            window = window_from_detection(detected, wp, last)
            status = "ok" if window["valid"] else "invalid"
            rows.append(
                {
                    **row,
                    "mode": "window",
                    "status": status,
                    "detected_start": detected["start_scan"],
                    "zero_mad_background": detected["baseline_mad"] == 0,
                    "end_found": detected["end_found"],
                    "start_scan": window["start_scan"],
                    "end_scan": window["end_scan"],
                    "background_end": window["background_end"],
                    "background_start": max(0, window["background_end"] - wp.baseline_scans),
                    "overshoot": window["overshoot"],
                    "past_last_scan": window["past_last_scan"],
                    "n_scans": window["end_scan"] - window["start_scan"] + 1,
                }
            )
        windows = pd.DataFrame(rows).set_index("measurement_id") if rows else pd.DataFrame()
        summary = window_summary(windows, wp)
        ctx.log.info(
            "windows: %d runs, %d ok, status %s; fixed window past adaptive end: %d "
            "(median %s, max %s scans); past the last scan: %d; zero-MAD background: %d",
            summary["runs"],
            summary["status"].get("ok", 0),
            summary["status"],
            summary["past_adaptive_end"],
            summary["overshoot_median"],
            summary["overshoot_max"],
            summary["past_last_scan"],
            summary["zero_mad_background"],
        )
        if ctx.workdir is not None:
            windows.drop(columns=["breath_scans"], errors="ignore").to_csv(
                ctx.workdir / "windows.csv"
            )
        if ctx.shareable_dir is not None:
            atomic_write_json(ctx.shareable_dir / "windows_summary.json", summary)
        if summary["status"].get("ok", 0) == 0:
            raise PreprocessError("no MS run with a usable window")
        return {"windows": windows}


def window_summary(windows: pd.DataFrame, wp: WindowParams) -> dict[str, Any]:
    ok = windows[windows.get("status") == "ok"] if len(windows) else windows
    over = ok["overshoot"].dropna() if "overshoot" in ok else pd.Series(dtype=float)
    over = over[over > 0]
    return {
        "runs": len(windows),
        "status": {str(k): int(v) for k, v in windows["status"].value_counts().items()}
        if len(windows)
        else {},
        "manual": int(windows["manual"].sum()) if len(windows) else 0,
        "mode": wp.mode,
        "window_length": wp.window_length,
        "rise_scans": wp.rise_scans,
        "past_adaptive_end": len(over),
        "overshoot_median": float(over.median()) if len(over) else 0.0,
        "overshoot_max": int(over.max()) if len(over) else 0,
        "past_last_scan": int((ok.get("past_last_scan", pd.Series(dtype=float)) > 0).sum()),
        "no_end_found": int((ok.get("end_found", pd.Series(dtype=bool)) == False).sum()),  # noqa: E712
        # MAD 0 in the background: the start threshold equals the median (check these runs)
        "zero_mad_background": int(
            ok.get("zero_mad_background", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
        ),
    }


class AggregateRegionParams(StepParams):
    meas_agg: str = Field("mean", pattern="^(mean|median)$", description="Measurement region")
    base_agg: str = Field("mean", pattern="^(mean|median)$", description="Background region")
    implicit_zero: bool = Field(True, description="Bins absent from a scan count as 0 (mean)")
    divisor: str = Field(
        "positions",
        pattern="^(positions|legacy)$",
        description="positions: scans in the region (NEW, as documented); legacy: scans "
        "holding any peak",
    )


@register_step("ms.aggregate")
class MsAggregate(Step):
    """Mean (or median) per m/z bin over the measurement window and over the background
    region of every run; rows = runs, columns = bins (background kept for ms.background)."""

    version = "2"  # m/z on a bin edge (0.3.0)
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = ("own_method",)
    inputs = {"measurements": MeasurementTable, "runs": MsRunSet, "windows": Windows}
    outputs = {"features": FeatureMatrix}
    Params = AggregateRegionParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: AggregateRegionParams = self.params  # type: ignore[assignment]
        runs: MsRuns = inputs["runs"]
        width = runs.bin_width
        if width is None:
            raise PreprocessError("ms.aggregate needs binned runs (add ms.bin before it)")
        fp = FeatureParams(
            bin_width=width,
            meas_agg=p.meas_agg,
            base_agg=p.base_agg,
            implicit_zero=p.implicit_zero,
            divisor=p.divisor,
        )
        windows: pd.DataFrame = inputs["windows"]
        ok = windows[(windows["status"] == "ok") & windows.index.isin(runs.ids)]
        meas, base = {}, {}
        for i, (mid, w) in enumerate(ok.iterrows()):
            ctx.progress(i / max(len(ok), 1))
            binned = runs.load(str(mid))
            window = {str(k): v for k, v in w.items()}
            scans = window["breath_scans"] if window.get("mode") == "breaths" else None
            last = int(runs.raw(str(mid))["spec_id"].max())
            meas[str(mid)], base[str(mid)] = region_means(binned, window, fp, last, scans)
        if not meas:
            raise PreprocessError("no MS run with a usable window")
        X = pd.DataFrame(meas).T.sort_index(axis=1).fillna(0.0)
        background = pd.DataFrame(base).T.reindex(index=X.index, columns=X.columns).fillna(0.0)
        bins = list(X.columns)
        names = [feature_name(float(b), width) for b in bins]
        X.columns = background.columns = names
        X.index.name = background.index.name = "row_id"
        info = pd.DataFrame({"kind": "ms_bin", "mz": bins, "bin_width": width}, index=names)
        rows = rows_from_measurements(inputs["measurements"].table, list(X.index))
        history = [
            f"ms runs: {runs.describe()} ({runs.value_kind})",
            f"ms.aggregate: {p.meas_agg} (measurement) / {p.base_agg} (background), "
            f"implicit_zero={p.implicit_zero}, divisor={p.divisor}",
        ]
        features = FeatureSet(X, rows, info, history, background=background)
        ctx.log.info("ms features: %d runs x %d m/z bins (%s)", *X.shape, runs.value_kind)
        _write_feature_summary(ctx, features)
        return {"features": features}


class BackgroundParams(StepParams):
    clip_negative: bool = Field(True, description="Set negative corrected values to 0")


@register_step("ms.background")
class MsBackground(Step):
    """Subtract the background region from the measurement window, per run and bin."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = ("own_method",)
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = BackgroundParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        clip = self.params.clip_negative  # type: ignore[attr-defined]
        fs: FeatureSet = inputs["features"]
        if fs.background is None:
            raise PreprocessError(
                "no background available: ms.background must follow ms.aggregate "
                "without value-changing steps in between"
            )
        corrected = subtract_background(fs.X, fs.background, clip)
        negative = int((fs.X - fs.background < 0).to_numpy().sum())
        ctx.log.info(
            "background subtracted; %d negative values %s",
            negative,
            "clipped to 0" if clip else "kept",
        )
        out = fs.with_X(corrected, f"ms.background: subtract, clip_negative={clip}")  # type: ignore[arg-type]
        return {"features": out}


# --- eNose ----------------------------------------------------------------------------
def split_feature_name(column: str) -> tuple[str, str]:
    """'W1C_time_to_peak' -> ('W1C', 'time_to_peak') (feature names contain '_')."""
    for feature in sorted(SUMMARY_FEATURES, key=len, reverse=True):
        if column.endswith("_" + feature):
            return column[: -len(feature) - 1], feature
    sensor, _, feature = column.rpartition("_")
    return sensor, feature


def _ratio_signals(
    signals: SignalSet, ids: list[str], step: str, log: Any
) -> dict[str, pd.DataFrame]:
    """Signals of channel measurements for the eNose steps, which compute on G/G0 ratios
    sampled at whole seconds (DESIGN §4.0, §5.2). Anything else stops with counts only
    (also in the shareable log): turning raw sensor values into ratios and resampling
    are steps of their own."""
    quantity = (
        signals.headers[VALUE_QUANTITY]
        if VALUE_QUANTITY in signals.headers.columns
        else pd.Series(dtype=object)
    )
    other = [mid for mid in ids if quantity.get(mid) != RATIO_TO_BASELINE]
    if other:
        message = (
            f"{step}: {len(other)} of {len(ids)} measurements do not hold ratios to the "
            "baseline (G/G0); this step computes on such ratios only"
        )
        log.error(message)
        raise PreprocessError(message)
    loaded = {mid: signals.load(mid) for mid in ids}
    uneven = sum(
        1
        for signal in loaded.values()
        if not np.allclose(signal["t_s"], np.round(signal["t_s"].astype(float)))
    )
    if uneven:
        message = (
            f"{step}: {uneven} of {len(ids)} measurements have time points that are not "
            "whole seconds; this step needs one value per sensor and second"
        )
        log.error(message)
        raise PreprocessError(message)
    return loaded


def last_second(signal: pd.DataFrame) -> int:
    data = signal[~signal["zero_point"].astype(bool)]
    return int(data["t_s"].max()) if len(data) else 0


def clip_seconds(signal: pd.DataFrame, t_min: int | None, t_max: int | None) -> pd.DataFrame:
    """Keep the zero point and the seconds t_min..t_max."""
    keep = signal["zero_point"].astype(bool)
    inside = pd.Series(True, index=signal.index)
    if t_min is not None:
        inside &= signal["t_s"] >= t_min
    if t_max is not None:
        inside &= signal["t_s"] <= t_max
    return signal[keep | inside]


def _lengths_differ(
    lengths: pd.Series, seconds: str, log: Callable[[str, str], Any], step: str
) -> None:
    """Report that recording lengths differ (counts only); stop while ``seconds`` is
    still 'ask'."""
    log(
        "warning",
        f"recording lengths differ: {_counts(lengths)} files - check that the length "
        "does not differ between the groups",
    )
    if seconds == "ask":
        log(
            "error",
            "files do not all cover the chosen seconds; choose how to handle it: UI stage "
            f"'Plan' (tab 'Analysis plan', recording length), or {step} 'seconds': common | "
            "drop_incomplete (with t_min/t_max) | all",
        )
        raise PreprocessError(f"recording lengths differ - choose {step} 'seconds'")


def resolve_window(
    lengths: pd.Series,
    seconds: str,
    t_max: int | None,
    log: Callable[[str, str], Any],
    step: str,
) -> tuple[int | None, list[Any]]:
    """Last second to use and the files to keep, for recordings of different length.
    Nothing is cut silently: 'ask' stops the run."""
    target = t_max if t_max is not None else int(lengths.max())
    short = lengths < target
    if not short.any():
        return t_max, list(lengths.index)
    _lengths_differ(lengths, seconds, log, step)
    if seconds == "common":
        common = int(lengths.min()) if t_max is None else min(t_max, int(lengths.min()))
        log("info", f"used seconds up to {common} (the part every file has)")
        return common, list(lengths.index)
    if seconds == "drop_incomplete":
        log(
            "warning",
            f"left out {int(short.sum())} of {len(lengths)} files shorter than {target} s "
            f"(lengths of the left-out files: {_counts(lengths[short])})",
        )
        return target, list(lengths.index[~short])
    log(
        "warning",
        "each file used over its own length (seconds: all) - AUC, end value and time to "
        "peak are not comparable between files of different length",
    )
    return t_max, list(lengths.index)


class EnoseFeatureParams(StepParams):
    features: list[str] = Field(
        default_factory=lambda: ["peak", "time_to_peak", "auc", "end"],
        description=f"Any of {', '.join(SUMMARY_FEATURES)}",
    )
    window: tuple[int, int] | None = Field(
        None, description="Seconds [from, to] for window_mean (set from your protocol)"
    )
    rise: tuple[int, int] | None = Field(
        None, description="Seconds [from, to] for rise_slope (set from your protocol)"
    )
    sensors: list[str] | None = Field(
        None, description="Sensor subset, chosen a priori (never on outcome)"
    )
    # NEW: peak, AUC, end value and time to peak depend on the recording length; files
    # of different length are not comparable. Same rule as enose.curve: ask, never cut
    # silently (decision 2026-11-19).
    seconds: Literal["ask", "common", "drop_incomplete", "all"] = Field(
        "ask",
        description="Recordings of different length - ask: stop and ask (default); "
        "common: compute over the seconds every file has; drop_incomplete: compute over "
        "t_min..t_max and leave out shorter files; all: each file over its own length "
        "(not comparable)",
    )
    t_min: int | None = Field(None, ge=0, description="First second to use (a priori)")
    t_max: int | None = Field(None, ge=0, description="Last second to use (a priori)")
    modality: str | None = Field(
        None, description="Measurements of this modality (needed when the data hold several)"
    )

    def model_post_init(self, _context: Any) -> None:
        unknown = set(self.features) - set(SUMMARY_FEATURES)
        if unknown:
            raise ValueError(f"unknown eNose features: {', '.join(sorted(unknown))}")
        if "window_mean" in self.features and self.window is None:
            raise ValueError("window_mean needs 'window: [from, to]' (seconds)")
        if "rise_slope" in self.features and self.rise is None:
            raise ValueError("rise_slope needs 'rise: [from, to]' (seconds)")


@register_step("enose.features")
class EnoseFeatures(Step):
    """Curve features per sensor from G/G0 responses (zero point excluded)."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = ("yan2015",)
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"features": FeatureMatrix}
    Params = EnoseFeatureParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: EnoseFeatureParams = self.params  # type: ignore[assignment]
        ep = EnoseParams(
            features=tuple(p.features),
            window=p.window,
            rise=p.rise,
            sensors=tuple(p.sensors) if p.sensors else None,
        )
        m: Measurements = inputs["measurements"]
        signals: SignalSet = inputs["signals"]
        ids = ids_for(signals, m, CHANNELS, p.modality)
        if not ids:
            raise PreprocessError("no eNose measurement")
        loaded = _ratio_signals(signals, ids, "enose.features", ctx.log)
        lengths = pd.Series({mid: last_second(sig) for mid, sig in loaded.items()})
        t_max, ids = resolve_window(
            lengths,
            p.seconds,
            p.t_max,
            lambda level, msg: getattr(ctx.log, level)("enose features: %s", msg),
            "enose.features",
        )
        if not ids:
            raise PreprocessError("no eNose measurement left")
        X = pd.DataFrame(
            {mid: curve_features(clip_seconds(loaded[mid], p.t_min, t_max), ep) for mid in ids}
        ).T
        X.index.name = "row_id"
        n_missing = int(X.isna().sum().sum())
        if n_missing:
            ctx.log.warning(
                "enose features: %d missing values (sensor absent or window empty)", n_missing
            )
        names = [split_feature_name(c) for c in X.columns]
        info = pd.DataFrame(
            {
                "kind": "enose",
                "sensor": [sensor for sensor, _ in names],
                "feature": [feature for _, feature in names],
            },
            index=X.columns,
        )
        rows = rows_from_measurements(m.table, ids)
        history = [
            f"enose.features: {', '.join(p.features)}; window {p.window}, rise {p.rise}, "
            f"sensors={p.sensors or 'all'}, seconds {p.t_min or 1}-{t_max or 'end'} "
            f"({p.seconds})"
        ]
        features = FeatureSet(X, rows, info, history)
        ctx.log.info("enose features: %d measurements x %d features", *X.shape)
        _write_feature_summary(ctx, features)
        return {"features": features}


class RatioParams(StepParams):
    signal: str | None = Field(
        None,
        pattern="^(resistance|conductance)$",
        description="What raw values are (the file does not say); needed for raw values",
    )
    baseline: str = Field(
        "zero_point",
        pattern="^(zero_point|window)$",
        description="Reference: the zero-point row(s), or the mean over 'window'",
    )
    window: tuple[float, float] | None = Field(
        None, description="Pre-exposure period [start, end] in seconds (baseline: window)"
    )
    resample: bool = Field(
        False, description="Interpolate linearly onto whole seconds (inside the range)"
    )


@register_step("enose.ratio")
class EnoseRatio(Step):
    """Raw sensor values (resistance or conductance) to G/G0 against each measurement's
    own reference, and optional resampling onto whole seconds."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = (Evidence("gutierrez2002", claim="the response as a ratio to the baseline"),)
    inputs = {"signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = RatioParams
    cacheable = False  # derived signals live in the signal cache, keyed below

    def check(self) -> list[str]:
        p: RatioParams = self.params  # type: ignore[assignment]
        if p.baseline == "window" and p.window is None:
            return ["baseline 'window' needs a window [start, end]"]
        return []

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: RatioParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = signals.ids(CHANNELS)
        quantity = (
            signals.headers[VALUE_QUANTITY]
            if VALUE_QUANTITY in signals.headers.columns
            else pd.Series(dtype=object)
        )
        raw = [m for m in ids if quantity.get(m) != RATIO_TO_BASELINE]
        if raw and p.signal is None:
            raise PreprocessError(
                f"enose.ratio: {len(raw)} measurement(s) hold raw values; state 'signal: "
                "resistance' or 'conductance'"
            )
        tag = sha256_json(p.model_dump(mode="json"))[:12]
        root = paths.cache_dir() / "signals_derived"
        files = dict(signals.files)
        headers = signals.headers.copy()
        failed = 0
        for i, mid in enumerate(ids):
            ctx.progress(i / max(len(ids), 1))
            source = signals.files[mid]
            target = root / source.stem[:2] / f"{source.stem}_ratio_{tag}.parquet"
            if not target.is_file():
                signal = signals.load(mid)
                try:
                    if mid in raw:
                        signal = enose.to_ratio(signal, str(p.signal), p.baseline, p.window)
                    if p.resample:
                        signal = enose.resample_whole_seconds(signal)
                except enose.SignalError as exc:
                    failed += 1
                    ctx.private(f"{mid}: {exc}")
                    continue
                write_parquet_atomic(signal, target)
            files[mid] = target
        if failed:
            raise PreprocessError(
                f"enose.ratio: {failed} of {len(ids)} measurement(s) could not be converted "
                "(reasons in the private log)"
            )
        if VALUE_QUANTITY in headers.columns:
            headers.loc[headers.index.isin(ids), VALUE_QUANTITY] = RATIO_TO_BASELINE
        else:
            headers[VALUE_QUANTITY] = [
                RATIO_TO_BASELINE if m in ids else None for m in headers.index
            ]
        ctx.log.info(
            "eNose ratio: %d measurement(s), %d converted from raw %s values%s",
            len(ids),
            len(raw),
            p.signal or "-",
            ", resampled to whole seconds" if p.resample else "",
        )
        out = SignalSet(dict(signals.kind), files, headers, list(signals.warnings))
        return {"signals": out}


class CurveParams(StepParams):
    include_zero_point: bool = Field(
        False, description="Keep t = 0 (G/G0 = 1 by definition, constant)"
    )
    # NEW: recordings of different length (60 s / 120 s protocols). Nothing is cut
    # silently (decision 2026-11-19): 'ask' stops and asks how to handle it.
    # All options are label-free (they use which seconds exist, never the outcome).
    seconds: Literal["ask", "common", "drop_incomplete", "all"] = Field(
        "ask",
        description="Recordings of different length - ask: stop and ask (default); "
        "common: only the seconds every file has; drop_incomplete: keep the seconds "
        "t_min..t_max and leave out files that do not cover them; all: keep everything "
        "(missing values must then be handled in model.dataset)",
    )
    t_min: int | None = Field(None, ge=0, description="First second to use (a priori)")
    t_max: int | None = Field(None, ge=0, description="Last second to use (a priori)")
    sensors: list[str] = Field(
        default_factory=list, description="Use only these sensors (empty: all)"
    )
    modality: str | None = Field(
        None, description="Measurements of this modality (needed when the data hold several)"
    )


@register_step("enose.curve")
class EnoseCurve(Step):
    """The raw eNose response: every sensor at every second (G/G0) as a feature."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    evidence = ("yan2015",)
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"features": FeatureMatrix}
    Params = CurveParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: CurveParams = self.params  # type: ignore[assignment]
        m: Measurements = inputs["measurements"]
        signals: SignalSet = inputs["signals"]
        ids = ids_for(signals, m, CHANNELS, p.modality)
        if not ids:
            raise PreprocessError("no eNose measurement")
        loaded = _ratio_signals(signals, ids, "enose.curve", ctx.log)
        X = pd.DataFrame({mid: curve_values(loaded[mid], p.include_zero_point) for mid in ids}).T
        X = restrict_curve(X, p, lambda level, msg: getattr(ctx.log, level)("enose curve: %s", msg))
        if X.shape[1] == 0 or X.shape[0] == 0:
            raise PreprocessError("no sensor/second left after restricting the curve")
        parts = [split_curve_name(c) for c in X.columns]
        info = pd.DataFrame(
            {
                "kind": "enose_curve",
                "sensor": [s for s, _ in parts],
                "t": [t for _, t in parts],
            },
            index=X.columns,
        ).sort_values(["sensor", "t"])
        X = X[list(info.index)]
        X.index.name = "row_id"
        rows = rows_from_measurements(m.table, list(X.index))
        history = [
            f"enose.curve: raw G/G0, zero point {'kept' if p.include_zero_point else 'left out'}, "
            f"seconds {int(info['t'].min())}-{int(info['t'].max())} ({p.seconds}), "
            f"{info['sensor'].nunique()} sensors"
        ]
        features = FeatureSet(X, rows, info, history)
        ctx.log.info(
            "enose curve: %d measurements x %d values (%d sensors x %d seconds)",
            *X.shape,
            info["sensor"].nunique(),
            info["t"].nunique(),
        )
        _write_feature_summary(ctx, features)
        return {"features": features}


def _counts(length: pd.Series) -> str:
    counts = length.astype(int).value_counts().sort_index()
    return ", ".join(
        f"{sec} s x{n}" for sec, n in zip(counts.index, counts.to_numpy(), strict=True)
    )


def restrict_curve(X: pd.DataFrame, p: CurveParams, log: Callable[[str, str], Any]) -> pd.DataFrame:
    """Sensors / seconds of the raw curve. Recording lengths are reported as counts
    only; if they differ, nothing is cut unless ``seconds`` says how."""
    parts = [split_curve_name(c) for c in X.columns]
    sensor = pd.Series([s for s, _ in parts], index=X.columns)
    second = pd.Series([t for _, t in parts], index=X.columns)
    length = X.notna().mul(second, axis=1).max(axis=1)  # last second per file
    keep = pd.Series(True, index=X.columns)
    if p.sensors:
        keep &= sensor.isin(p.sensors)
    if p.t_min is not None:
        keep &= second >= p.t_min
    if p.t_max is not None:
        keep &= second <= p.t_max
    X = X.loc[:, keep]
    complete = X.notna().all()
    if complete.all():
        return X
    _lengths_differ(length, p.seconds, log, "enose.curve")
    if p.seconds == "common":
        kept = second[complete[complete].index]
        log(
            "info",
            f"kept the {kept.nunique()} seconds every file has (t "
            f"{int(kept.min()) if len(kept) else '-'}-{int(kept.max()) if len(kept) else '-'})",
        )
        return X.loc[:, complete]
    if p.seconds == "drop_incomplete":
        full = X.notna().all(axis=1)
        if not full.all():
            log(
                "warning",
                f"left out {int((~full).sum())} of {len(full)} files that do not cover "
                f"the chosen seconds (lengths of the left-out files: {_counts(length[~full])})",
            )
        return X.loc[full]
    log("warning", f"{int(X.isna().sum().sum())} missing values (seconds: all)")
    return X


def recording_lengths(config: Any, m: Any = None) -> dict[str, Any]:
    """Last second per file of sensor curves (signal kind 'channels'), as counts overall
    and per folder group of the 'compare' question (no IDs). For the setup guide's
    question before a run; ``m``: an already built measurement table."""
    from collections import Counter

    from breathlab.metadata import build_measurements

    if m is None:
        m = build_measurements(config, hash_files=False)
    readers = {}
    for source in config.sources:
        reader_cls = resolve_reader(source.reader, config)
        if reader_cls is not None and reader_cls.kind == CHANNELS:
            readers[source.id] = reader_cls(**source.reader_params)
    lengths: dict[str, int] = {}
    paths: dict[str, Path] = {}
    for row in m.table.itertuples():
        reader = readers.get(str(row.source))
        if reader is None:
            continue
        path = Path(str(row.path))
        try:
            header, _warnings = reader.read_header(path)
        except Exception:
            continue
        if header.get("t_last") is None:
            continue
        lengths[str(row.measurement_id)] = int(header["t_last"])
        paths[str(row.measurement_id)] = path.resolve()
    groups: dict[str, Counter[int]] = {}
    spec = config.cohorts.get("compare") if config.cohorts else None
    if spec is not None:
        for name, rule in spec.rules.items():
            folders = [Path(f).expanduser().resolve() for f in rule.folders]
            groups[name] = Counter(
                n
                for mid, n in lengths.items()
                if any(paths[mid].is_relative_to(f) for f in folders)
            )
    return {"all": Counter(lengths.values()), "groups": groups}


# --- features from a table ------------------------------------------------------------
class FromTableParams(StepParams):
    table: str | None = Field(
        None, description="Id of the feature table (needed when the project has several)"
    )


@register_step("features.from_table")
class FeaturesFromTable(Step):
    """Ready features of the samples of a feature table (computed outside breathlab)."""

    data_handling = True
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE  # values are taken as they are; nothing is fitted
    inputs = {"measurements": MeasurementTable}
    outputs = {"features": FeatureMatrix}
    Params = FromTableParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        from breathlab.metadata.feature_tables import FeatureTableError, read_feature_table
        from breathlab.metadata.measurements import SAMPLE_COLUMN

        p: FromTableParams = self.params  # type: ignore[assignment]
        config = ctx.config if isinstance(ctx.config, RunConfig) else None
        tables = {t.id: t for t in config.feature_tables} if config else {}
        if p.table is None and len(tables) != 1:
            raise PreprocessError(
                f"the project has {len(tables)} feature tables: name one with the step "
                "parameter 'table'"
            )
        table_id = p.table or next(iter(tables))
        if table_id not in tables:
            raise PreprocessError(f"no feature table '{table_id}' in the config")
        try:
            loaded = read_feature_table(tables[table_id])
        except FeatureTableError as exc:
            raise PreprocessError(f"feature table '{table_id}': {exc}") from None
        m: Measurements = inputs["measurements"]
        mine = m.table[m.table["source"] == table_id] if len(m.table) else m.table
        if mine.empty:
            raise PreprocessError(f"no measurement of the feature table '{table_id}' is used")
        ids = [str(i) for i in mine["measurement_id"]]
        X = loaded.values.loc[[str(s) for s in mine[SAMPLE_COLUMN]]].copy()
        X.index = pd.Index(ids, name="row_id")
        info = loaded.info.astype(object).copy()
        info.insert(0, "kind", "table")
        rows = rows_from_measurements(m.table, ids)
        history = [
            f"features.from_table: {X.shape[1]} features of {X.shape[0]} samples from the "
            f"table '{table_id}', computed outside breathlab (preprocessing across all "
            "samples before the import is unknown and not part of the cross-validation)"
        ]
        features = FeatureSet(X, rows, info, history)
        ctx.log.info("features from table: %d samples x %d features", *X.shape)
        ctx.log.warning(
            "the features were computed outside breathlab: any step applied to all samples "
            "before the import (alignment, gap filling, normalisation) is not validated here"
        )
        n_missing = int(X.isna().sum().sum())
        if n_missing:
            ctx.log.info("features from table: %d missing values", n_missing)
        _write_feature_summary(ctx, features)
        return {"features": features}


# --- generic feature steps ------------------------------------------------------------
class FeatureSelectParams(StepParams):
    include: dict[str, list[Any] | dict[str, float]] = Field(
        default_factory=dict,
        description="Keep features whose property (sensor, t, mz, ...) has one of the values "
        "or lies in the range (inclusive)",
        json_schema_extra={"ui": "selection"},
    )
    exclude: dict[str, list[Any] | dict[str, float]] = Field(
        default_factory=dict,
        description="Drop features matching these rules",
        json_schema_extra={"ui": "selection"},
    )

    def model_post_init(self, _context: Any) -> None:
        for rule in [*self.include.values(), *self.exclude.values()]:
            if isinstance(rule, dict) and (not rule or set(rule) - {"min", "max"}):
                raise ValueError("ranges use only 'min' and/or 'max'")


def _feature_mask(info: pd.DataFrame, rules: dict[str, Any], default: bool) -> pd.Series:
    mask = pd.Series(default, index=info.index)
    if not rules:
        return mask
    mask = pd.Series(True, index=info.index)
    for column, rule in rules.items():
        if column not in info.columns:
            available = ", ".join(c for c in info.columns if c != "kind")
            raise PreprocessError(
                f"features.select: no feature property '{column}' (available: {available})"
            )
        values = info[column]
        if isinstance(rule, dict):
            if "min" in rule:
                mask &= values >= rule["min"]
            if "max" in rule:
                mask &= values <= rule["max"]
        else:
            mask &= values.isin(rule) | values.astype(str).isin([str(v) for v in rule])
    return mask


@register_step("features.select")
class FeatureSelect(Step):
    """Keep features by their properties (sensor, second, m/z ...), fixed a priori;
    labels are never used."""

    data_handling = True
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = FeatureSelectParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: FeatureSelectParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        keep = _feature_mask(fs.info, p.include, True)
        if p.exclude:
            keep &= ~_feature_mask(fs.info, p.exclude, False)
        if not keep.any():
            raise PreprocessError("features.select: no feature left")
        columns = [c for c in fs.X.columns if keep[c]]
        note = (
            f"features.select: include={p.include or 'all'}, exclude={p.exclude or 'none'} "
            f"({fs.shape[1]} -> {len(columns)})"
        )
        ctx.log.info("feature selection (a priori): %d -> %d features", fs.shape[1], len(columns))
        return {"features": fs.with_X(fs.X[columns], note, keep_background=True)}


# --- generic feature steps (continued) ----------------------------------------------
class AggregateParams(StepParams):
    by: list[str] = Field(
        default_factory=lambda: list(OCCASION),
        description="Rows with equal values are combined (replicates); missing columns ignored",
    )
    method: str = Field(
        "mean", pattern="^(mean|median)$", description="How the replicates are combined"
    )


@register_step("features.aggregate")
class AggregateReplicates(Step):
    """Combine replicate measurements (e.g. eNose A/B) into one row per group."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE  # within-subject averaging, no information across subjects
    evidence = (
        Evidence("lazic2010", claim="the mean of a person's repeats as one valid analysis"),
    )
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = AggregateParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: AggregateParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        by = [c for c in p.by if c in fs.rows.columns]
        if "subject_id" not in by:
            raise PreprocessError("aggregation must keep subject_id in 'by'")
        mixed, total = mixed_occasions(fs.rows, by)
        if mixed:  # averaging would merge different measurements of a person
            raise PreprocessError(mixed_occasions_message("features.aggregate", mixed, total, by))
        keys = fs.rows[by].astype(str).where(fs.rows[by].notna(), "")
        group_id = keys.apply(lambda r: "_".join(v for v in r if v), axis=1)
        # reference samples (QC, blank, room air) stay one row each (dev log M19 A)
        reference = ~study_mask(fs.rows)
        if reference.any():
            group_id = group_id.where(~reference, "ref\x1f" + fs.rows.index.astype(str))
        X = fs.X.groupby(group_id).agg(p.method)
        meta_cols = [c for c in fs.rows.columns if c not in ("measurement_ids", "n_measurements")]
        grouped = fs.rows.groupby(group_id)
        constant = [c for c in meta_cols if (grouped[c].nunique(dropna=False) <= 1).all()]
        rows = grouped[constant].first()
        rows.insert(0, "measurement_ids", grouped["measurement_ids"].sum())
        rows.insert(1, "n_measurements", grouped["n_measurements"].sum())
        rows = rows.loc[X.index]
        rows.index.name = X.index.name = "row_id"
        sizes = rows["n_measurements"].value_counts().sort_index()
        ctx.log.info(
            "aggregate (%s by %s): %d -> %d rows; rows per group size: %s",
            p.method,
            "+".join(by),
            len(fs.X),
            len(X),
            {str(k): int(v) for k, v in sizes.items()},
        )
        history = [*fs.history, f"features.aggregate: {p.method} by {by}"]
        out = FeatureSet(X, rows, fs.info, history, fitted=fs.fitted)
        return {"features": out}


class PickReplicateParams(StepParams):
    which: str = Field(
        "first",
        description="'first' / 'last' replicate in label order (a, b, ...) of every "
        "occasion, or a fixed label such as 'a' (occasions without it are left out)",
    )
    by: list[str] = Field(
        default_factory=lambda: list(OCCASION),
        description="Rows equal in these fields are replicates of one occasion",
    )


@register_step("features.pick_replicate")
class PickReplicate(Step):
    """Keep one replicate measurement per occasion (e.g. always the first, or always 'a')
    instead of averaging them."""

    data_handling = True
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE  # a choice within each occasion, no information across them
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = PickReplicateParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: PickReplicateParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        if "replicate" not in fs.rows.columns:
            raise PreprocessError("features.pick_replicate: the rows have no replicate field")
        by = [c for c in p.by if c in fs.rows.columns]
        if "subject_id" not in by:
            raise PreprocessError("features.pick_replicate must keep subject_id in 'by'")
        mixed, total = mixed_occasions(fs.rows, by)
        if mixed:  # 'first' would silently keep one sample type and drop the other
            raise PreprocessError(
                mixed_occasions_message("features.pick_replicate", mixed, total, by)
            )
        rep = fs.rows["replicate"].astype("string")
        occasion = fs.rows[by].astype("string").fillna("").agg("\x1f".join, axis=1)
        # reference samples are no replicates of each other: each is kept (dev log M19 A)
        reference = ~study_mask(fs.rows)
        occasion = occasion.where(~reference, "ref\x1f" + fs.rows.index.astype(str))
        frame = pd.DataFrame({"occasion": occasion, "rep": rep.fillna("")}, index=fs.rows.index)
        if p.which in ("first", "last"):
            ordered = frame.sort_values(["occasion", "rep"], kind="stable")
            keep = (
                ordered.groupby("occasion").head(1)
                if p.which == "first"
                else (ordered.groupby("occasion").tail(1))
            )
            kept = fs.rows.index.isin(keep.index)
        else:
            kept = ((frame["rep"] == p.which) | reference).to_numpy()
        dropped_occasions = int(frame["occasion"].nunique() - frame.loc[kept, "occasion"].nunique())
        if not kept.any():
            raise PreprocessError(f"features.pick_replicate: no replicate '{p.which}' found")
        X = fs.X.loc[kept]
        out = fs.with_X(
            X,
            f"features.pick_replicate: {p.which} per occasion ({len(fs.X)} -> {len(X)} rows"
            + (
                f"; {dropped_occasions} occasion(s) without it left out"
                if dropped_occasions
                else ""
            )
            + ")",
            keep_background=True,  # a row selection: values unchanged
        )
        ctx.log.info(
            "pick replicate %s: %d -> %d rows, %d occasion(s) left out",
            p.which,
            len(fs.X),
            len(X),
            dropped_occasions,
        )
        return {"features": out}


class PrevalenceParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "min_frac": own("share of the rows that must have a positive value"),
    }
    min_frac: float = Field(
        0.3, ge=0, le=1, description="Share of the rows with a positive value a feature needs"
    )


_FROZEN_HELP = (
    "State fitted on the development data of a frozen model; set by breathlab for a "
    "validation run (then nothing is fitted here)"
)


class GlobalPrevalenceParams(PrevalenceParams):
    frozen: dict[str, Any] | None = Field(None, description=_FROZEN_HELP)


def frozen_state(step: Step, ctx: StepContext, keys: tuple[str, ...]) -> dict[str, Any] | None:
    """The stored state of a frozen step (checked for its keys), or None when fitting."""
    state = getattr(step.params, "frozen", None)
    if state is None:
        return None
    missing = [k for k in keys if k not in state]
    if missing:
        raise PreprocessError(f"{step.name}: frozen state lacks {', '.join(missing)}")
    ctx.log.info("%s: applying the state of the frozen model (nothing fitted)", step.name)
    return dict(state)


@register_step("features.prevalence_filter")
class PrevalenceFilterStep(Step):
    """Keep features positive in at least ``min_frac`` of all rows (labels never used)."""

    stage = Stage.FILTER
    scope = Scope.GLOBAL_UNSUPERVISED
    evidence = ("own_method",)
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = GlobalPrevalenceParams
    freezable = True
    version = "2"  # records the kept feature list (frozen models)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: GlobalPrevalenceParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        state = frozen_state(self, ctx, ("columns",))
        if state is not None:
            # a feature absent from the new data is left out here; model.apply decides
            # whether it may count as 0 (MS bins) or stops the run
            columns = [c for c in state["columns"] if c in fs.X.columns]
            ctx.log.info(
                "prevalence filter (frozen): %d -> %d features, %d of the model's features "
                "absent from these data",
                fs.shape[1],
                len(columns),
                len(state["columns"]) - len(columns),
            )
            note = f"features.prevalence_filter: frozen feature list ({len(columns)} kept)"
            return {"features": fs.with_X(fs.X[columns], note, keep_background=True)}
        study = study_mask(fs.rows)  # reference samples are not the study population
        frac = norm.prevalence(fs.X[study.to_numpy()])
        keep = frac >= p.min_frac
        info = fs.info.assign(prevalence=frac)
        kept = [str(c) for c in fs.X.columns[keep]]
        out = fs.with_X(
            fs.X.loc[:, keep],
            f"features.prevalence_filter: min_frac={p.min_frac} ({len(keep)} -> {int(keep.sum())})"
            + ("" if study.all() else f", over {int(study.sum())} study rows"),
            info,
            keep_background=True,
            fitted={ctx.node_id: {"step": self.name, "columns": kept}},
        )
        ctx.log.info(
            "prevalence filter (>= %.2f): %d -> %d features", p.min_frac, len(keep), int(keep.sum())
        )
        if not keep.any():
            raise PreprocessError("prevalence filter removed every feature")
        return {"features": out}


class NormaliseParams(StepParams):
    method: str = Field(
        "total",
        pattern="^(total|pqn|none)$",
        description="total: every row divided by its sum; pqn: probabilistic quotient "
        "normalisation; none: unchanged",
    )
    integral_first: bool = Field(True, description="PQN: total-area normalisation first (Dieterle)")


class GlobalNormaliseParams(NormaliseParams):
    frozen: dict[str, Any] | None = Field(None, description=_FROZEN_HELP)


@register_step("features.normalise")
class Normalise(Step):
    """Row normalisation: total (compositional) or PQN, fitted on all rows (no labels)."""

    stage = Stage.FILTER
    scope = Scope.GLOBAL_UNSUPERVISED
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = GlobalNormaliseParams
    evidence = ("dieterle2006",)
    freezable = True
    version = "2"  # records the method and the PQN reference (frozen models)

    def check(self) -> list[str]:
        p: GlobalNormaliseParams = self.params  # type: ignore[assignment]
        if p.frozen is not None and p.frozen.get("method") != p.method:
            return ["the frozen state was fitted with another method"]
        return []

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: GlobalNormaliseParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        if fs.X.isna().any().any():
            raise PreprocessError("normalisation needs complete data (missing values present)")
        state: dict[str, Any] = {"step": self.name, "method": p.method}
        if p.method == "total":
            X = norm.total_normalise(fs.X)  # per row: nothing is fitted
            zero = int((fs.X.sum(axis=1) == 0).sum())
            if zero:
                ctx.log.warning("total normalisation: %d rows with zero total stay 0", zero)
        elif p.method == "pqn":
            frozen = frozen_state(self, ctx, ("reference", "integral_first"))
            if frozen is not None:
                integral_first = bool(frozen["integral_first"])
                given = pd.Series(frozen["reference"], dtype=float)
                X, factors, _ = norm.pqn(fs.X, integral_first, given)
            else:
                study = study_mask(fs.rows).to_numpy()  # reference from study rows only
                reference = None
                if not study.all():
                    _, _, reference = norm.pqn(fs.X[study], p.integral_first)
                X, factors, reference = norm.pqn(fs.X, p.integral_first, reference)
                state.update(
                    integral_first=p.integral_first,
                    reference={str(k): float(v) for k, v in reference.items()},
                )
            ctx.log.info(
                "PQN dilution factors: median %.3g, range %.3g-%.3g",
                float(np.median(factors)),
                float(factors.min()),
                float(factors.max()),
            )
        else:
            X = fs.X
        note = f"features.normalise: {p.method}" + (" (frozen reference)" if p.frozen else "")
        return {"features": fs.with_X(X, note, fitted={ctx.node_id: state})}


class InternalStandardParams(StepParams):
    feature: str = Field(..., min_length=1, description="Feature of the internal standard")
    keep: bool = Field(False, description="Keep the standard's own column (it becomes 1)")


@register_step("features.internal_standard")
class InternalStandard(Step):
    """Divide every feature of a row by the row's internal-standard feature (per sample,
    nothing fitted); rows whose standard is missing or not positive stop the run."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = InternalStandardParams
    evidence = (
        Evidence(
            "arulvasan2024",
            note="section 2.3; several standards matched by correlation or retention time "
            "there, one named standard here",
        ),
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: InternalStandardParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        if p.feature not in fs.X.columns:
            raise PreprocessError(
                f"features.internal_standard: no feature '{p.feature}' in the matrix"
            )
        standard = fs.X[p.feature]
        invalid = standard.isna() | (standard <= 0)
        bad = int(invalid.sum())
        if bad:
            ctx.private(
                f"internal standard missing or not positive: {list(standard.index[invalid])}"
            )
            raise PreprocessError(
                f"features.internal_standard: {bad} of {len(standard)} row(s) have no positive "
                "value of the internal standard (rows in the private log)"
            )
        X = fs.X.div(standard, axis=0)
        if not p.keep:
            X = X.drop(columns=[p.feature])
        ctx.log.info(
            "internal standard: %d rows divided by their standard (median %.3g, range %.3g-%.3g)",
            len(X),
            float(standard.median()),
            float(standard.min()),
            float(standard.max()),
        )
        return {"features": fs.with_X(X, f"features.internal_standard: divided by {p.feature}")}


@register_step("features.prevalence_in_fold")
class PrevalenceInFold(InFoldStep):
    """Prevalence filter fitted on the training rows of each fold."""

    stage = Stage.FILTER
    role = "transform"
    evidence = ("own_method",)
    Params = PrevalenceParams

    def build(self, seed: int = 0) -> Any:
        return norm.PrevalenceFilter(self.params.min_frac)  # type: ignore[attr-defined]


class PqnInFoldParams(StepParams):
    integral_first: bool = Field(True, description="Total-area normalisation first (Dieterle)")


@register_step("features.pqn_in_fold")
class PqnInFold(InFoldStep):
    """PQN with the reference spectrum from the training rows of each fold: the variant
    of ``features.normalise`` (method pqn) that keeps the test rows out of the reference."""

    stage = Stage.FILTER
    role = "transform"
    Params = PqnInFoldParams
    evidence = ("dieterle2006",)

    def build(self, seed: int = 0) -> Any:
        return norm.PQNTransformer(self.params.integral_first)  # type: ignore[attr-defined]


def _field_type(series: pd.Series) -> str:
    """Table Schema type of a column."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_numeric_dtype(series):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "string"


def _plain(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    """A table as written to files: the index as the column ``key``; cells that are
    neither numbers, booleans nor time stamps as text (tuples joined with '|')."""
    out = frame.reset_index(names=key)
    for name in out.columns:
        column = out[name]
        if _field_type(column) == "string":
            out[name] = column.map(
                lambda v: (
                    None
                    if v is None or (not isinstance(v, tuple | list) and pd.isna(v))
                    else ("|".join(map(str, v)) if isinstance(v, tuple | list) else str(v))
                )
            )
    return out


@register_step("features.export")
class FeaturesExport(Step):
    """Write a feature matrix for use in other software: Parquet, CSV and a Frictionless
    data package description, in the step's private folder (one row per measurement)."""

    data_handling = True
    stage = Stage.DESCRIBE
    scope = Scope.PER_SAMPLE  # writes what it gets; nothing is fitted
    inputs = {"features": FeatureMatrix}
    outputs = {"table": StatTable}
    cacheable = False  # the files belong to the run

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        fs: FeatureSet = inputs["features"]
        tables = {
            "features": _plain(fs.X, "row_id"),
            "rows": _plain(fs.rows, "row_id"),
            "feature_info": _plain(fs.info, "feature"),
        }
        resources = []
        for name, frame in tables.items():
            if ctx.workdir is not None:
                write_parquet_atomic(frame, ctx.workdir / f"{name}.parquet")
                frame.to_csv(ctx.workdir / f"{name}.csv", index=False)
            resources.append(
                {
                    "name": name.replace("_", "-"),
                    "path": f"{name}.csv",
                    "profile": "tabular-data-resource",
                    "format": "csv",
                    "mediatype": "text/csv",
                    "encoding": "utf-8",
                    "schema": {
                        "fields": [
                            {"name": str(c), "type": _field_type(frame[c])} for c in frame.columns
                        ],
                        "primaryKey": str(frame.columns[0]),
                    },
                }
            )
        if ctx.workdir is not None:
            atomic_write_json(
                ctx.workdir / "datapackage.json",
                {
                    "profile": "tabular-data-package",
                    "name": f"{safe_name(ctx.node_id).lower()}-features",
                    "description": "Feature matrix of a breathlab run: features (one row "
                    "per measurement), rows (what each row is) and feature_info (what "
                    "each feature is). Processing: " + "; ".join(fs.history),
                    "resources": resources,
                },
            )
        ctx.log.info(
            "features exported: %d rows x %d features (private folder of the step)", *fs.X.shape
        )
        summary = pd.DataFrame(
            {
                "table": list(tables),
                "rows": [len(t) for t in tables.values()],
                "columns": [t.shape[1] for t in tables.values()],
            }
        )
        return {"table": summary}


def _write_feature_summary(ctx: StepContext, features: FeatureSet) -> None:
    if ctx.shareable_dir is not None:
        atomic_write_json(
            ctx.shareable_dir / "features_summary.json",
            {
                "rows": features.shape[0],
                "features": features.shape[1],
                "subjects": int(features.rows["subject_id"].nunique())
                if "subject_id" in features.rows
                else None,
                "history": features.history,
            },
        )
