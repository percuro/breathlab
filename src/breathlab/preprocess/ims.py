"""GC-IMS computations on one run at a time (dev log M21 parts B-C).

Every function takes the signal table of one run (kind ``ims``: ``rt_s`` and one column
per drift time ``dt:<value>``) and nothing from other runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from breathlab.io.readers.mea import ims_frame, ims_matrix
from breathlab.preprocess.gcms import GcmsError as RunError
from breathlab.preprocess.gcms import (
    fit_warp,
    scan_weights,
    tic_agreement,
    warp_times,
)


def crop(
    frame: pd.DataFrame,
    rt_min: float | None,
    rt_max: float | None,
    dt_min: float | None,
    dt_max: float | None,
) -> pd.DataFrame:
    """Spectra inside [rt_min, rt_max] and drift points inside [dt_min, dt_max]."""
    rt, drift, values = ims_matrix(frame)
    rows = np.ones(len(rt), bool)
    if rt_min is not None:
        rows &= rt >= rt_min
    if rt_max is not None:
        rows &= rt <= rt_max
    cols = np.ones(len(drift), bool)
    if dt_min is not None:
        cols &= drift >= dt_min
    if dt_max is not None:
        cols &= drift <= dt_max
    if not rows.any() or not cols.any():
        raise RunError("nothing left inside the window")
    return ims_frame(rt[rows], drift[cols], values[rows][:, cols])


def rip_position(frame: pd.DataFrame, n_spectra: int) -> float:
    """Drift time of the largest value of the mean of the first ``n_spectra`` spectra."""
    _rt, drift, values = ims_matrix(frame)
    mean = values[: max(1, n_spectra)].mean(axis=0)
    return float(drift[int(np.argmax(mean))])


def rip_relative(frame: pd.DataFrame, n_spectra: int) -> tuple[pd.DataFrame, float]:
    """Drift axis divided by the RIP position (the RIP is at 1); returns the table and the
    RIP position on the old axis."""
    rip = rip_position(frame, n_spectra)
    if rip <= 0:
        raise RunError("the RIP lies at drift time 0 (no RIP found)")
    rt, drift, values = ims_matrix(frame)
    return ims_frame(rt, drift / rip, values), rip


def smooth(frame: pd.DataFrame, window: int, order: int, direction: str) -> pd.DataFrame:
    """Savitzky-Golay filter along the drift axis, the retention axis or both."""
    from scipy.signal import savgol_filter

    rt, drift, values = ims_matrix(frame)
    axes = {"drift": (1,), "retention": (0,), "both": (0, 1)}[direction]
    for axis in axes:
        if values.shape[axis] < window:
            raise RunError("fewer points than the smoothing window")
        values = savgol_filter(values, window, order, axis=axis)
    return ims_frame(rt, drift, values)


def summed(frame: pd.DataFrame, dt_min: float, dt_max: float) -> tuple[np.ndarray, np.ndarray]:
    """(retention time, summed intensity of the drift range [dt_min, dt_max])."""
    rt, drift, values = ims_matrix(frame)
    cols = (drift >= dt_min) & (drift <= dt_max)
    if not cols.any():
        raise RunError("no drift point inside the range used for the alignment")
    return rt, values[:, cols].sum(axis=1)


def align(
    frame: pd.DataFrame,
    reference: tuple[np.ndarray, np.ndarray],
    dt_min: float,
    dt_max: float,
    order: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Parametric time warping of the retention axis onto the reference (as
    ``gcms.align``); intensities are not changed. Also returns the largest shift (s) and
    the correlation with the reference before and after."""
    trace = summed(frame, dt_min, dt_max)
    warp = fit_warp(trace, reference, order)
    new, shift = warp_times(trace[0], warp)
    out = frame.copy()
    out["rt_s"] = new
    info = {
        "shift": shift,
        "before": tic_agreement(trace, reference),
        "after": tic_agreement(trace, reference, warp),
    }
    return out, info


def _cells(position: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges, position, side="right") - 1


def grid_volumes(frame: pd.DataFrame, rt_edges: np.ndarray, dt_edges: np.ndarray) -> np.ndarray:
    """Volume per cell (retention cells x drift cells): sum of intensity x retention
    interval x drift interval (half the distance to the neighbours on each axis)."""
    rt, drift, values = ims_matrix(frame)
    weighted = values * scan_weights(rt)[:, None] * scan_weights(drift)[None, :]
    r, d = _cells(rt, rt_edges), _cells(drift, dt_edges)
    out = np.zeros((len(rt_edges) - 1, len(dt_edges) - 1))
    rows = (r >= 0) & (r < len(rt_edges) - 1)
    cols = (d >= 0) & (d < len(dt_edges) - 1)
    if rows.any() and cols.any():
        block = weighted[rows][:, cols]
        # sum over the drift points of each drift cell, then over the spectra of each row cell
        by_drift = np.zeros((block.shape[0], out.shape[1]))
        np.add.at(by_drift.T, d[cols], block.T)
        np.add.at(out, r[rows], by_drift)
    return out


def window_volumes(
    frame: pd.DataFrame,
    rt_centre: np.ndarray,
    rt_half: np.ndarray,
    dt_centre: np.ndarray,
    dt_half: np.ndarray,
) -> np.ndarray:
    """Volume in each window [centre +- half] on both axes (bounds included)."""
    rt, drift, values = ims_matrix(frame)
    weighted = values * scan_weights(rt)[:, None] * scan_weights(drift)[None, :]
    out = np.zeros(len(rt_centre))
    for k in range(len(rt_centre)):
        rows = np.abs(rt - rt_centre[k]) <= rt_half[k]
        cols = np.abs(drift - dt_centre[k]) <= dt_half[k]
        out[k] = float(weighted[rows][:, cols].sum())
    return out
