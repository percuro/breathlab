"""Per-run MS features: regions, m/z binning, aggregation, background subtraction.

Two choices can be switched:

* ``divisor``: the implicit-zero mean divides by the number of scans in the region.
  ``positions`` (default) counts the scan positions of the region that exist in the run.
  ``legacy`` counts only the scans *that hold any peak*, which inflates the mean of runs
  with scans emptied by the cutoff and so depends on run sparsity.
* ``value``: ``intensity_norm`` (legacy: TIC-normalised per scan, then background
  subtracted) or ``intensity`` (background subtracted on absolute intensities; add a
  normalisation step afterwards). With TIC-normalised values, a compound that rises
  in absolute terms but loses share of a much larger breath TIC can be clipped to 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureParams:
    bin_width: float = 0.1  # Da; floor(mz / width) * width
    value: str = "intensity_norm"  # intensity_norm (legacy) | intensity
    meas_agg: str = "mean"  # mean | median
    base_agg: str = "mean"
    implicit_zero: bool = True  # absent bins count as 0 in the mean
    divisor: str = "positions"  # positions | legacy
    background: str = "subtract"  # subtract | none
    clip_negative: bool = True
    baseline_scans: int = 90


def bin_index(mz: pd.Series, width: float) -> pd.Series:
    """Bin lower edge. For widths 1/n the formula floor(mz * n) / n is used. A value on an
    edge belongs to the bin that starts there (tolerance as in ``gcms.bin_value``)."""
    inverse = 1.0 / width
    if abs(inverse - round(inverse)) < 1e-9:
        scale = round(inverse)
        return np.floor(mz * scale + 1e-9).astype(np.int64) / scale
    return np.floor(mz / width + 1e-9) * width


def _region_positions(first: int, last: int, run_last: int) -> int:
    """Scan positions of [first, last] that exist in the run (0..run_last)."""
    return max(0, min(last, run_last) - max(first, 0) + 1)


def scan_normalise(peaks: pd.DataFrame, source: str = "intensity") -> pd.Series:
    """Per-scan TIC normalisation: intensity / TIC of its scan (TIC after the cutoff)."""
    return peaks[source] / peaks["tic"]


def bin_peaks(peaks: pd.DataFrame, width: float, value: str) -> pd.DataFrame:
    """Sum the peaks of one run per (scan, m/z bin): columns spec_id, mz_bin, value."""
    binned = peaks.assign(mz_bin=bin_index(peaks["mz"], width))
    return binned.groupby(["spec_id", "mz_bin"])[value].sum().reset_index(name="value")


def region_means(
    binned: pd.DataFrame,
    window: dict[str, Any],
    params: FeatureParams,
    run_last: int,
    scans: list[int] | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Aggregate the measurement and the background region per m/z bin.

    ``binned``: spec_id, mz_bin, value (one run). ``window``: start_scan, end_scan,
    background_end, background_start. ``scans``: explicit measurement scans (direct
    runs), replacing the window range.
    """
    bg_end = int(window["background_end"])
    bg_start = int(window.get("background_start", max(0, bg_end - params.baseline_scans)))
    if scans is not None:
        meas_mask = binned["spec_id"].isin(scans)
        meas_positions = len(set(scans))
    else:
        w0, w1 = int(window["start_scan"]), int(window["end_scan"])
        meas_mask = binned["spec_id"].between(w0, w1)
        meas_positions = _region_positions(w0, w1, run_last)
    base_mask = (binned["spec_id"] >= bg_start) & (binned["spec_id"] < bg_end)
    base_positions = _region_positions(bg_start, bg_end - 1, run_last)

    def aggregate(mask: pd.Series, method: str, positions: int) -> pd.Series:
        region = binned[mask]
        if region.empty:
            return pd.Series(dtype=float)
        if method not in ("mean", "median"):
            raise ValueError("aggregation must be mean or median")
        per_bin = region.groupby("mz_bin")["value"]
        if method == "median" or not params.implicit_zero:
            return per_bin.agg(method)
        if params.divisor == "legacy":
            divisor = region["spec_id"].nunique()  # scans holding any peak
        elif params.divisor == "positions":
            divisor = positions
        else:
            raise ValueError("divisor must be positions or legacy")
        return per_bin.sum() / max(divisor, 1)

    return (
        aggregate(meas_mask, params.meas_agg, meas_positions),
        aggregate(base_mask, params.base_agg, base_positions),
    )


def subtract_background[PandasT: (pd.DataFrame, pd.Series)](
    meas: PandasT, base: PandasT, clip_negative: bool = True
) -> PandasT:
    """meas - base (missing background = 0), optionally clipped at 0."""
    corrected = meas - base.reindex_like(meas).fillna(0.0)  # type: ignore[arg-type]
    return corrected.clip(lower=0.0) if clip_negative else corrected


def run_features(
    peaks: pd.DataFrame,
    window: dict[str, Any],
    params: FeatureParams,
    scans: list[int] | None = None,
) -> pd.Series:
    """One run -> corrected value per m/z bin (the chain of the single steps; used by
    the tests). The pipeline runs the same functions as separate steps."""
    if peaks.empty:
        return pd.Series(dtype=float)
    value = params.value
    if value == "intensity_norm" and "intensity_norm" not in peaks:
        peaks = peaks.assign(intensity_norm=scan_normalise(peaks))
    binned = bin_peaks(peaks, params.bin_width, value)
    meas, base = region_means(binned, window, params, int(peaks["spec_id"].max()), scans)
    if params.background == "none":
        return meas.clip(lower=0.0) if params.clip_negative else meas
    if params.background != "subtract":
        raise ValueError("background must be subtract or none")
    # bins seen only in the background get no value (corrected value 0)
    return subtract_background(meas, base, params.clip_negative)


def feature_name(mz_bin: float, width: float) -> str:
    decimals = max(0, int(np.ceil(-np.log10(width))) if width < 1 else 0)
    return f"mz_{mz_bin:.{decimals}f}"
