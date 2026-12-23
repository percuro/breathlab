"""GC-MS computations on one run at a time (dev log M20 parts B-D).

Every function takes the signal table of one run (signal kind ``chromatogram``: ``scan,
rt_s, mz, intensity``, optionally ``ri``) and nothing from other runs, so none of them can
carry information across samples. A scan without points is one row with ``mz`` NaN and
intensity 0 (dev log M20 part A).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


class GcmsError(Exception):
    """A run cannot be processed (message without IDs or values)."""


# --- tables ------------------------------------------------------------------------------
def scan_times(table: pd.DataFrame, column: str = "rt_s") -> pd.Series:
    """One value of ``column`` per scan, indexed by scan."""
    return table.groupby("scan", sort=True)[column].first()


def complete(points: pd.DataFrame, axis: pd.DataFrame) -> pd.DataFrame:
    """``points`` (rows with an m/z) plus one empty row for every scan of ``axis`` (scan
    and its time columns) that has none, sorted by scan and m/z."""
    points = points[points["mz"].notna()]
    empty = axis[~axis["scan"].isin(points["scan"])].copy()
    empty["mz"] = np.nan
    empty["intensity"] = 0.0
    out = pd.concat([points, empty[points.columns]], ignore_index=True)
    return out.sort_values(["scan", "mz"], na_position="first", kind="stable").reset_index(
        drop=True
    )


def axis_of(table: pd.DataFrame) -> pd.DataFrame:
    """Scan and its time columns (``rt_s`` and, when present, ``ri``), one row per scan."""
    columns = ["scan", "rt_s", *(["ri"] if "ri" in table.columns else [])]
    return table[columns].drop_duplicates("scan").sort_values("scan").reset_index(drop=True)


def crop(
    table: pd.DataFrame,
    rt_min: float | None,
    rt_max: float | None,
    mz_min: float | None,
    mz_max: float | None,
) -> pd.DataFrame:
    """Scans inside [rt_min, rt_max] and points inside [mz_min, mz_max] (bounds included)."""
    keep = pd.Series(True, index=table.index)
    if rt_min is not None:
        keep &= table["rt_s"] >= rt_min
    if rt_max is not None:
        keep &= table["rt_s"] <= rt_max
    table = table[keep]
    axis = axis_of(table)
    mz_keep = table["mz"].notna()
    if mz_min is not None:
        mz_keep &= table["mz"] >= mz_min
    if mz_max is not None:
        mz_keep &= table["mz"] <= mz_max
    return complete(table[mz_keep], axis)


def bin_value(mz: np.ndarray | float, mode: str, width: float | None) -> np.ndarray:
    """m/z bin of each value: nearest integer (nominal mass) or ``floor(mz / width) *
    width`` (rounded to remove floating-point noise, as ``ms.bin``)."""
    mz = np.asarray(mz, dtype=float)
    if mode == "nominal":
        return np.floor(mz + 0.5)
    assert width is not None
    digits = max(0, -math.floor(math.log10(width))) + 3
    return np.round(np.floor(mz / width + 1e-9) * width, digits)


def bin_mz(table: pd.DataFrame, mode: str, width: float | None) -> pd.DataFrame:
    """Points summed per scan and m/z bin."""
    axis = axis_of(table)
    points = table[table["mz"].notna()].copy()
    points["mz"] = bin_value(points["mz"].to_numpy(), mode, width)
    summed = points.groupby([*axis.columns, "mz"], sort=True, as_index=False)["intensity"].sum()
    return complete(summed, axis)


def to_dense(table: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """(axis, m/z bins, scans x bins matrix; absent points are 0)."""
    axis = axis_of(table)
    points = table[table["mz"].notna()]
    mzs = np.sort(points["mz"].unique())
    matrix = np.zeros((len(axis), len(mzs)))
    if len(mzs):
        rows = np.searchsorted(axis["scan"].to_numpy(), points["scan"].to_numpy())
        cols = np.searchsorted(mzs, points["mz"].to_numpy())
        np.add.at(matrix, (rows, cols), points["intensity"].to_numpy())
    return axis, mzs, matrix


def from_dense(axis: pd.DataFrame, mzs: np.ndarray, matrix: np.ndarray) -> pd.DataFrame:
    """Long table of the positive entries of ``matrix`` (plus empty scans)."""
    rows, cols = np.nonzero(matrix > 0)
    points = axis.iloc[rows].reset_index(drop=True)
    points["mz"] = mzs[cols]
    points["intensity"] = matrix[rows, cols]
    return complete(points, axis)


# --- baseline ----------------------------------------------------------------------------
def _penalty_bands(n: int) -> np.ndarray:
    """Upper banded form of D'D, D the second-difference matrix (n x n, n >= 3)."""
    main = np.full(n, 6.0)
    main[[0, -1]] = 1.0
    main[[1, -2]] = 5.0
    first = np.full(n - 1, -4.0)
    first[[0, -1]] = -2.0
    bands = np.zeros((3, n))
    bands[2] = main
    bands[1, 1:] = first
    bands[0, 2:] = 1.0
    return bands


def asls(y: np.ndarray, lam: float, p: float, iterations: int) -> np.ndarray:
    """Asymmetric least squares baseline of one trace (Eilers & Boelens 2005): minimise
    ``sum w (y - z)^2 + lam sum (D2 z)^2`` with weights ``p`` where y > z and ``1 - p``
    elsewhere, starting from w = 1 and re-weighting ``iterations`` times."""
    from scipy.linalg import solveh_banded

    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3:
        return np.minimum(y, y.min()) if n else y.copy()
    bands = lam * _penalty_bands(n)
    w = np.ones(n)
    z = y
    for _ in range(iterations):
        system = bands.copy()
        system[2] += w
        z = solveh_banded(system, w * y, check_finite=False)
        w = np.where(y > z, p, 1.0 - p)
    return z


def baseline_correct(
    table: pd.DataFrame, lam: float, p: float, iterations: int, clip_negative: bool
) -> tuple[pd.DataFrame, int]:
    """Subtract the AsLS baseline of every ion trace; returns the table and the number of
    negative values (set to 0 when ``clip_negative``). Without clipping, negative values
    are kept as points."""
    axis, mzs, matrix = to_dense(table)
    corrected = np.empty_like(matrix)
    for j in range(matrix.shape[1]):
        corrected[:, j] = matrix[:, j] - asls(matrix[:, j], lam, p, iterations)
    negative = int((corrected < 0).sum())
    if clip_negative:
        corrected = np.clip(corrected, 0.0, None)
        return from_dense(axis, mzs, corrected), negative
    rows, cols = np.nonzero(corrected != 0)
    points = axis.iloc[rows].reset_index(drop=True)
    points["mz"] = mzs[cols]
    points["intensity"] = corrected[rows, cols]
    return complete(points, axis), negative


# --- retention index ---------------------------------------------------------------------
def check_alkanes(carbon: Sequence[float], rt: Sequence[float]) -> list[str]:
    problems = []
    if len(carbon) < 2:
        problems.append("needs at least two alkanes")
    order = np.argsort(np.asarray(carbon, dtype=float))
    times = np.asarray(rt, dtype=float)[order]
    if len(set(carbon)) != len(carbon):
        problems.append("a carbon number occurs twice")
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        problems.append("retention times must rise with the carbon number")
    return problems


def retention_index(
    table: pd.DataFrame, carbon: Sequence[float], rt: Sequence[float]
) -> tuple[pd.DataFrame, int]:
    """Add the linear retention index ``ri`` (van den Dool & Kratz 1963) between the
    bracketing alkanes; scans outside the first and last alkane are dropped. Returns the
    table and the number of dropped scans."""
    order = np.argsort(np.asarray(carbon, dtype=float))
    c = np.asarray(carbon, dtype=float)[order]
    t = np.asarray(rt, dtype=float)[order]
    table = table.drop(columns=["ri"], errors="ignore")
    times = table["rt_s"].to_numpy()
    inside = (times >= t[0]) & (times <= t[-1])
    dropped = int(table.loc[~inside, "scan"].nunique())
    table = table[inside].copy()
    # piecewise linear in time between consecutive alkanes: RI = 100 (n + (t - t_n) / (t_n+1 - t_n))
    table["ri"] = np.interp(table["rt_s"].to_numpy(), t, 100.0 * c)
    columns = ["scan", "rt_s", "ri", "mz", "intensity"]
    return table[columns].reset_index(drop=True), dropped


# --- alignment ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Warp:
    coefficients: tuple[float, ...]  # of u in [0, 1] over the reference time range
    t0: float
    t1: float

    def __call__(self, t: np.ndarray) -> np.ndarray:
        u = (np.asarray(t, dtype=float) - self.t0) / (self.t1 - self.t0)
        w = np.polynomial.polynomial.polyval(u, self.coefficients)
        return self.t0 + w * (self.t1 - self.t0)


def tic(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(retention time, total ion current) per scan."""
    grouped = table.groupby("scan", sort=True).agg(rt_s=("rt_s", "first"), tic=("intensity", "sum"))
    return grouped["rt_s"].to_numpy(), grouped["tic"].to_numpy()


def _unit(values: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(values))
    if norm == 0:
        raise GcmsError("a total ion current that is zero everywhere cannot be aligned")
    return values / norm


def best_shift(
    sample: tuple[np.ndarray, np.ndarray], reference: tuple[np.ndarray, np.ndarray]
) -> float:
    """Shift d (s) that maximises the cross-correlation of reference(t) and sample(t + d),
    on a uniform grid with the median scan interval of the reference."""
    from scipy.signal import correlate

    t_ref, y_ref = reference
    t_smp, y_smp = sample
    step = float(np.median(np.diff(t_ref)))
    if not step > 0:
        return 0.0
    lo, hi = min(t_ref[0], t_smp[0]), max(t_ref[-1], t_smp[-1])
    grid = np.arange(lo, hi + step / 2, step)
    a = np.interp(grid, t_ref, y_ref, left=0.0, right=0.0)
    b = np.interp(grid, t_smp, y_smp, left=0.0, right=0.0)
    corr = correlate(b, a, mode="full")
    lag = int(np.argmax(corr)) - (len(grid) - 1)
    return lag * step


def fit_warp(
    sample: tuple[np.ndarray, np.ndarray], reference: tuple[np.ndarray, np.ndarray], order: int
) -> Warp:
    """Parametric time warping (Eilers 2004): the polynomial ``w`` of ``order`` that makes
    the sample's TIC at ``w(t)`` closest (least squares) to the reference TIC at ``t``.
    Both TICs are scaled to unit length. Fitted degree by degree, so that a higher order
    never fits worse than a lower one."""
    from scipy.optimize import least_squares

    t_ref, y_ref = reference
    t_smp, y_smp = sample
    t0, t1 = float(t_ref[0]), float(t_ref[-1])
    if t1 <= t0:
        raise GcmsError("the reference run needs at least two scans")
    y_ref, y_smp = _unit(y_ref), _unit(y_smp)
    best = np.array([0.0, 1.0])  # identity
    # NEW: start from the shift with the best cross-correlation of the two TICs (as
    # icoshift, Savorani et al. 2010, J Magn Reson 202:190, unverified): least squares
    # alone stays at the start when narrow peaks of the two runs do not overlap
    best[0] = best_shift((t_smp, y_smp), (t_ref, y_ref)) / (t1 - t0)

    def residual(coefficients: np.ndarray) -> np.ndarray:
        warped = Warp(tuple(coefficients), t0, t1)(t_ref)
        return y_ref - np.interp(warped, t_smp, y_smp, left=0.0, right=0.0)

    # NEW: every degree starts from the optimum of the one before. Fitted at once, the
    # quadratic warp ended in a worse optimum than the linear one in 2 of 15 public runs (own
    # comparison with the R package ptw, docs/VALIDATION_PUBLIC_DATA.md)
    for degree in range(1, order + 1):
        start = best if degree == 1 else np.append(best, 0.0)
        method = "lm" if degree + 1 <= len(t_ref) else "trf"
        best = least_squares(residual, start, method=method).x
    return Warp(tuple(float(x) for x in best), t0, t1)


def tic_agreement(
    sample: tuple[np.ndarray, np.ndarray],
    reference: tuple[np.ndarray, np.ndarray],
    warp: Warp | None = None,
) -> float:
    """Correlation of the reference TIC with the sample's TIC at the same time, or at
    ``warp(t)``, over the part of the reference that the sample covers; NaN when it cannot
    be computed."""
    t_ref, y_ref = reference
    t_smp, y_smp = sample
    at = np.asarray(t_ref, dtype=float) if warp is None else warp(t_ref)
    inside = (at >= t_smp[0]) & (at <= t_smp[-1])
    a, b = np.asarray(y_ref, dtype=float)[inside], np.interp(at[inside], t_smp, y_smp)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def warp_times(times: np.ndarray, warp: Warp) -> tuple[np.ndarray, float]:
    """Retention times of a sample mapped onto the reference axis (the inverse of ``w``)
    and the largest shift in seconds. ``w`` must rise over the run."""
    times = np.asarray(times, dtype=float)
    lo = min(warp.t0, float(times.min()))
    hi = max(warp.t1, float(times.max()))
    pad = hi - lo
    grid = np.linspace(lo - pad, hi + pad, 20001)
    warped = warp(grid)
    if np.any(np.diff(warped) <= 0):
        raise GcmsError("the fitted warp does not rise over the run (alignment refused)")
    new = np.interp(times, warped, grid)
    if len(new) > 1 and np.any(np.diff(new) <= 0):
        raise GcmsError("aligned retention times do not rise (alignment refused)")
    shift = float(np.max(np.abs(new - times))) if len(times) else 0.0
    return new, shift


def apply_warp(table: pd.DataFrame, warp: Warp) -> tuple[pd.DataFrame, float]:
    """Map the sample's retention times onto the reference axis; returns the table and
    the largest shift in seconds."""
    times = scan_times(table)
    new, shift = warp_times(times.to_numpy(), warp)
    out = table.copy()
    out["rt_s"] = out["scan"].map(pd.Series(new, index=times.index)).to_numpy()
    return out, shift


# --- features ----------------------------------------------------------------------------
def scan_weights(times: np.ndarray) -> np.ndarray:
    """Half the distance to the neighbouring scans (s): trapezoid weights of the run."""
    n = len(times)
    if n < 2:
        return np.zeros(n)
    weights = np.empty(n)
    weights[1:-1] = (times[2:] - times[:-2]) / 2.0
    weights[0] = (times[1] - times[0]) / 2.0
    weights[-1] = (times[-1] - times[-2]) / 2.0
    return weights


def weighted_points(table: pd.DataFrame) -> pd.DataFrame:
    """Points with ``area`` = intensity x scan weight (s)."""
    times = scan_times(table)
    weight = pd.Series(scan_weights(times.to_numpy()), index=times.index)
    points = table[table["mz"].notna()].copy()
    points["area"] = points["intensity"].to_numpy() * points["scan"].map(weight).to_numpy()
    return points


def grid_areas(table: pd.DataFrame, axis: str, edges: np.ndarray, mzs: np.ndarray) -> np.ndarray:
    """Area per cell (len(edges) - 1 axis cells x len(mzs) m/z bins), cells [lo, hi)."""
    points = weighted_points(table)
    areas = np.zeros((len(edges) - 1, len(mzs)))
    if points.empty:
        return areas
    position = points[axis].to_numpy()
    cell = np.searchsorted(edges, position, side="right") - 1
    column = np.searchsorted(mzs, points["mz"].to_numpy())
    column_ok = (column < len(mzs)) & (mzs[np.minimum(column, len(mzs) - 1)] == points["mz"])
    ok = (cell >= 0) & (cell < len(edges) - 1) & column_ok.to_numpy()
    np.add.at(areas, (cell[ok], column[ok]), points["area"].to_numpy()[ok])
    return areas


def target_areas(
    table: pd.DataFrame, axis: str, mz: np.ndarray, centre: np.ndarray, half_width: np.ndarray
) -> np.ndarray:
    """Area of the m/z bin ``mz[k]`` within ``centre[k] +- half_width[k]`` (bounds
    included) for every target k."""
    points = weighted_points(table)
    out = np.zeros(len(mz))
    if points.empty:
        return out
    for k in range(len(mz)):
        hit = (
            (points["mz"].to_numpy() == mz[k])
            & (points[axis].to_numpy() >= centre[k] - half_width[k])
            & (points[axis].to_numpy() <= centre[k] + half_width[k])
        )
        out[k] = float(points["area"].to_numpy()[hit].sum())
    return out
