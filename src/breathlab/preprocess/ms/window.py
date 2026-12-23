"""Measurement window of an MS bag run from its TIC trace.

The defaults are choices without a published source (DESIGN §5.1). Thresholds are robust:
``median ± k * MAD`` (unscaled MAD; k = 5 corresponds to about 3.4 SD for normal
noise), estimated on occupied scans only, so a sparse background cannot pull the
threshold to zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WindowParams:
    baseline_scans: int = 90  # leading scans for the start threshold; background length
    k: float = 5.0  # threshold factor, median ± k * MAD (unscaled)
    min_consecutive: int = 10  # consecutive scans above/below a threshold
    rise_scans: int = 12  # scans skipped after the start (signal rise)
    meas_baseline_scans: int = 42  # plateau scans for the end threshold (diagnostic)
    mode: str = "fixed"  # fixed | variable
    window_length: int = 36  # fixed window length (scans)
    fallback_end: int = 50  # end when none is found: start + 50


def full_trace(peaks: pd.DataFrame) -> pd.DataFrame:
    """TIC per scan position 0..max; scans without peaks (after the cutoff) get TIC 0."""
    if peaks.empty:
        return pd.DataFrame({"spec_id": pd.Series(dtype=int), "tic": pd.Series(dtype=float)})
    tic = peaks.groupby("spec_id")["tic"].first()
    tic = tic.reindex(range(0, int(tic.index.max()) + 1), fill_value=0.0)
    return tic.rename_axis("spec_id").reset_index()


def _robust(tic: pd.Series) -> tuple[float, float]:
    occupied = tic[tic > 0]
    if occupied.empty:
        return 0.0, 0.0
    median = float(occupied.median())
    return median, float(np.median(np.abs(occupied - median)))


def _first_run(mask: pd.Series, n: int) -> int | None:
    """Position of the first run of ``n`` consecutive True values."""
    hits = mask.rolling(n, min_periods=n).sum().eq(n).to_numpy()
    if not hits.any():
        return None
    return int(np.flatnonzero(hits)[0] - n + 1)


def detect_window(
    trace: pd.DataFrame, params: WindowParams, start: int | None = None
) -> dict[str, Any]:
    """Start (first run of ``min_consecutive`` scans above the background threshold)
    and end (first such run below the plateau threshold). ``start`` overrides the
    start search. Callers must check ``start_found`` / ``end_found``."""
    n = params.min_consecutive
    baseline = trace[trace["spec_id"] < params.baseline_scans]
    base_median, base_mad = _robust(baseline["tic"])
    base_threshold = base_median + params.k * base_mad

    if start is None:
        pos = _first_run(trace["tic"] > base_threshold, n)
        start_found = pos is not None
        start_scan = (
            int(trace.iloc[pos]["spec_id"])
            if pos is not None
            else int(trace["spec_id"].min() if len(trace) else 0)
        )
    else:
        start_found, start_scan = True, int(start)

    meas = trace[trace["spec_id"] >= start_scan + params.rise_scans]
    plateau = meas[meas["spec_id"] < start_scan + params.rise_scans + params.meas_baseline_scans]
    meas_median, meas_mad = _robust(plateau["tic"])
    meas_threshold = meas_median - params.k * meas_mad if meas_median > 0 else np.nan
    pos = _first_run(meas["tic"] < meas_threshold, n) if not np.isnan(meas_threshold) else None
    end_found = pos is not None
    end_scan = (
        int(meas.iloc[pos]["spec_id"]) if pos is not None else start_scan + params.fallback_end
    )
    return {
        "start_scan": start_scan,
        "end_scan": end_scan,
        "start_found": start_found,
        "end_found": end_found,
        "baseline_occupied_frac": float((baseline["tic"] > 0).mean()) if len(baseline) else np.nan,
        "baseline_median": base_median,
        "baseline_mad": base_mad,  # 0: threshold = median, any rise starts the window
        "baseline_threshold": base_threshold,
        "measurement_median": meas_median,
        "measurement_threshold": meas_threshold,
    }


def breath_scans(trace: pd.DataFrame, params: WindowParams, min_run: int = 1) -> list[int]:
    """Scans above the background threshold of a direct (multi-breath) run.

    ``min_run`` > 1 keeps only runs of at least that many consecutive scans, which
    removes isolated noise spikes (1 keeps single scans).
    """
    baseline = trace[trace["spec_id"] < params.baseline_scans]
    median, mad = _robust(baseline["tic"])
    above = (trace["tic"] > median + params.k * mad).to_numpy()
    if min_run > 1:
        keep = np.zeros_like(above)
        run_start = None
        for i, flag in enumerate([*above, False]):
            if flag and run_start is None:
                run_start = i
            elif not flag and run_start is not None:
                if i - run_start >= min_run:
                    keep[run_start:i] = True
                run_start = None
        above = keep
    return trace.loc[above, "spec_id"].astype(int).tolist()


def window_from_detection(
    detected: dict[str, Any], params: WindowParams, last_scan: int
) -> dict[str, Any]:
    """Analysis window after the rise; the background stays anchored on the start."""
    start = int(detected["start_scan"])
    w0 = start + params.rise_scans
    if params.mode == "fixed":
        w1 = w0 + params.window_length - 1
    elif params.mode == "variable":
        w1 = int(detected["end_scan"])
    else:
        raise ValueError(f"window mode must be fixed or variable, got {params.mode!r}")
    return {
        "start_scan": w0,
        "end_scan": w1,
        "background_end": start,  # background = baseline_scans scans before the start
        "overshoot": max(0, w1 - int(detected["end_scan"])) if params.mode == "fixed" else 0,
        "past_last_scan": max(0, w1 - last_scan),
        "valid": w1 >= w0,
    }
