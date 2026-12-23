"""eNose (PEN3) curve features (DESIGN §5.2; no single consensus standard exists).

Values are G/G0 ratios; the zero-point row (t = 0) is the reference and never a
feature. Per sensor the deviation d(t) = G/G0 - 1 is summarised. The PEN3 response
has no plateau (unlike the MS bag runs), so the default features assume no curve
shape: signed peak, time to peak, AUC and end value. Features over a time window
(``window_mean``, ``rise_slope``) need the window set explicitly from the sampling
protocol; there is no default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SUMMARY_FEATURES = (
    "peak",  # signed deviation at the largest |d|
    "time_to_peak",  # t of the largest |d| (s)
    "window_mean",  # mean G/G0 in an explicitly set time window
    "auc",  # trapezoidal integral of d over the whole curve (s)
    "rise_slope",  # OLS slope of G/G0 over an explicitly set rise window (1/s)
    "max",
    "min",
    "mean",
    "end",  # G/G0 at the last time point
)


@dataclass(frozen=True)
class EnoseParams:
    features: tuple[str, ...] = ("peak", "time_to_peak", "auc", "end")
    window: tuple[int, int] | None = None  # for window_mean (seconds, inclusive)
    rise: tuple[int, int] | None = None  # for rise_slope (seconds, inclusive)
    sensors: tuple[str, ...] | None = None  # None: all sensors in the file


def curve_features(signal: pd.DataFrame, params: EnoseParams) -> pd.Series:
    """Long signal (t_s, sensor, value, zero_point) of one file -> named features."""
    data = signal[~signal["zero_point"].astype(bool)]
    if params.sensors is not None:
        data = data[data["sensor"].isin(params.sensors)]
    out: dict[str, float] = {}
    for sensor, group in data.groupby("sensor", sort=True):
        g = group.sort_values("t_s")
        t = g["t_s"].to_numpy(dtype=float)
        v = g["value"].to_numpy(dtype=float)
        d = v - 1.0
        if len(v) == 0:
            continue
        peak_pos = int(np.argmax(np.abs(d)))
        window = (
            (t >= params.window[0]) & (t <= params.window[1])
            if params.window
            else np.zeros_like(t, dtype=bool)
        )
        rise = (
            (t >= params.rise[0]) & (t <= params.rise[1])
            if params.rise
            else np.zeros_like(t, dtype=bool)
        )
        values = {
            "peak": d[peak_pos],
            "time_to_peak": t[peak_pos],
            "window_mean": v[window].mean() if window.any() else np.nan,
            "auc": float(np.trapezoid(d, t)) if len(t) > 1 else np.nan,
            "rise_slope": np.polyfit(t[rise], v[rise], 1)[0] if rise.sum() >= 2 else np.nan,
            "max": v.max(),
            "min": v.min(),
            "mean": v.mean(),
            "end": v[-1],
        }
        for name in params.features:
            out[f"{sensor}_{name}"] = float(values[name])
    return pd.Series(out, dtype=float)


def curve_values(signal: pd.DataFrame, include_zero_point: bool = False) -> pd.Series:
    """The raw response: one value (G/G0) per sensor and second, named ``<sensor>_t<s>``.

    The zero point (t = 0, G/G0 = 1 by definition) is left out unless requested: a
    constant column carries no information.
    """
    data = signal if include_zero_point else signal[~signal["zero_point"].astype(bool)]
    data = data.sort_values(["sensor", "t_s"])
    names = data["sensor"].astype(str) + "_t" + data["t_s"].astype(int).astype(str)
    if names.duplicated().any():
        raise ValueError("several values for the same sensor and second")
    return pd.Series(data["value"].to_numpy(dtype=float), index=names.to_numpy())


def split_curve_name(column: str) -> tuple[str, int]:
    """'W1C_t12' -> ('W1C', 12): sensor and second of a :func:`curve_values` name."""
    sensor, second = column.rsplit("_t", 1)
    return sensor, int(second)


class SignalError(ValueError):
    """A signal cannot be converted (message without IDs or values)."""


def to_ratio(
    signal: pd.DataFrame,
    quantity: str,
    baseline: str = "zero_point",
    window: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Raw sensor values -> G/G0 against the measurement's own reference (dev log M19
    F): conductance G/G0 = x / x0, resistance G/G0 = R0 / R. Reference = mean of the
    zero-point rows, or of the rows inside ``window`` (these become zero-point rows)."""
    out = signal.copy()
    if baseline == "window":
        if window is None:
            raise SignalError("baseline 'window' needs a window [start, end] in seconds")
        t = out["t_s"].astype(float)
        out["zero_point"] = (t >= window[0]) & (t <= window[1])
    reference = out[out["zero_point"].astype(bool)].groupby("sensor")["value"].mean()
    sensors = out["sensor"].unique()
    if reference.reindex(sensors).isna().any():
        raise SignalError("a sensor has no reference value (no zero-point row / none in window)")
    if (reference <= 0).any():
        raise SignalError("a reference value is not positive")
    x0 = out["sensor"].map(reference).astype(float)
    x = out["value"].astype(float)
    if quantity == "conductance":
        out["value"] = x / x0
    elif quantity == "resistance":
        with np.errstate(divide="ignore"):
            out["value"] = np.where(x > 0, x0 / x, np.nan)
    else:
        raise SignalError(f"unknown signal quantity '{quantity}'")
    return out


def resample_whole_seconds(signal: pd.DataFrame) -> pd.DataFrame:
    """Each sensor linearly interpolated onto the whole seconds inside its measured
    range (never beyond); zero-point rows keep their values at rounded seconds."""
    parts = []
    reference = signal[signal["zero_point"].astype(bool)].copy()
    reference["t_s"] = reference["t_s"].astype(float).round().astype(int)
    reference = reference.groupby(["sensor", "t_s"], as_index=False).agg(
        value=("value", "mean"), zero_point=("zero_point", "first")
    )
    parts.append(reference)
    measured = signal[~signal["zero_point"].astype(bool)]
    for sensor, group in measured.groupby("sensor", sort=False):
        g = group.sort_values("t_s")
        t = g["t_s"].to_numpy(dtype=float)
        v = g["value"].to_numpy(dtype=float)
        grid = np.arange(np.ceil(t.min()), np.floor(t.max()) + 1) if len(t) else np.array([])
        grid = grid[~np.isin(grid, reference.loc[reference["sensor"] == sensor, "t_s"])]
        parts.append(
            pd.DataFrame(
                {
                    "t_s": grid.astype(int),
                    "sensor": sensor,
                    "value": np.interp(grid, t, v),
                    "zero_point": False,
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["t_s", "sensor"], kind="stable").reset_index(drop=True)[
        ["t_s", "sensor", "value", "zero_point"]
    ]
