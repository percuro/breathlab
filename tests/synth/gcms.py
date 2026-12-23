"""Synthetic GC-MS runs (dev log M20): Gaussian peaks with a few fragment ions each, a
drifting baseline per ion, noise, optionally an alkane series; written as ANDI-MS netCDF
(``scipy.io.netcdf_file``) or as mzML. Everything here is invented; no real data."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# fragment ions of the n-alkanes (the CnH2n+1 series)
ALKANE_IONS = {57: 1.0, 71: 0.6, 85: 0.35}


@dataclass(frozen=True)
class Compound:
    rt_s: float
    sigma_s: float
    ions: dict[int, float]  # nominal m/z -> relative intensity
    amount: float = 1.0e5  # peak height of the base ion


@dataclass
class Run:
    rt: np.ndarray  # seconds
    mz: np.ndarray  # nominal masses
    intensity: np.ndarray  # scans x masses (true signal + baseline + noise)
    signal: np.ndarray  # scans x masses (peaks only)
    baseline: np.ndarray  # scans x masses
    compounds: list[Compound] = field(default_factory=list)


def alkanes(rts: list[float], amount: float = 5.0e4) -> list[Compound]:
    """An alkane series: one peak per retention time."""
    return [Compound(rt, 1.5, ALKANE_IONS, amount) for rt in rts]


def simulate(
    compounds: list[Compound],
    *,
    rt_range: tuple[float, float] = (60.0, 660.0),
    scan_interval: float = 0.5,
    mz_range: tuple[int, int] = (35, 120),
    baseline: float = 200.0,
    drift: float = 400.0,
    noise: float = 0.0,
    shift: float = 0.0,
    stretch: float = 1.0,
    seed: int = 0,
) -> Run:
    """A run: peaks at ``shift + stretch * rt`` on a baseline that rises by ``drift`` over
    the run (plus a slow bump), the same for every ion up to a factor."""
    rng = np.random.default_rng(seed)
    rt = np.arange(rt_range[0], rt_range[1], scan_interval)
    mz = np.arange(mz_range[0], mz_range[1] + 1)
    frac = (rt - rt[0]) / (rt[-1] - rt[0])
    shape = baseline + drift * frac + 0.25 * drift * np.sin(math.pi * frac)
    ion_factor = rng.uniform(0.5, 1.5, len(mz))
    base = shape[:, None] * ion_factor[None, :]
    signal = np.zeros((len(rt), len(mz)))
    for c in compounds:
        centre = shift + stretch * c.rt_s
        profile = c.amount * np.exp(-0.5 * ((rt - centre) / c.sigma_s) ** 2)
        for ion, rel in c.ions.items():
            if mz_range[0] <= ion <= mz_range[1]:
                signal[:, ion - mz_range[0]] += rel * profile
    intensity = signal + base
    if noise:
        intensity = intensity + rng.normal(0.0, noise, intensity.shape)
    return Run(rt, mz, np.clip(intensity, 0.0, None), signal, base, list(compounds))


def peak_area(c: Compound, ion: int, stretch: float = 1.0) -> float:
    """Area (intensity x s) of one ion of a compound: height x sigma x sqrt(2 pi)."""
    return c.ions.get(ion, 0.0) * c.amount * c.sigma_s * stretch * math.sqrt(2 * math.pi)


def _points(run: Run, mz_offset: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    mzs, ints = [], []
    for row in run.intensity:
        keep = row > 0
        mzs.append(run.mz[keep].astype(float) + mz_offset)
        ints.append(row[keep])
    return mzs, ints


def write_andi(
    path: Path,
    run: Run,
    *,
    stamp: str | None = "20240312091500+0100",
    mz_offset: float = 0.1,
    minutes: bool = False,
    scale: float | None = None,
    point_count: bool = True,
) -> Path:
    """ANDI-MS netCDF 3 with the variables the reader uses."""
    from scipy.io import netcdf_file

    path.parent.mkdir(parents=True, exist_ok=True)
    mzs, ints = _points(run, mz_offset)
    counts = np.array([len(m) for m in mzs], dtype=np.int32)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int32)
    with netcdf_file(str(path), "w", version=2) as f:
        if stamp is not None:
            f.experiment_date_time_stamp = stamp
        f.dataset_origin = "synthetic"
        f.createDimension("scan_number", len(run.rt))
        f.createDimension("point_number", int(counts.sum()))
        times = f.createVariable("scan_acquisition_time", "d", ("scan_number",))
        times[:] = run.rt / 60.0 if minutes else run.rt
        times.units = "minutes" if minutes else "seconds"
        index = f.createVariable("scan_index", "i", ("scan_number",))
        index[:] = starts
        if point_count:
            count = f.createVariable("point_count", "i", ("scan_number",))
            count[:] = counts
        tic = f.createVariable("total_intensity", "d", ("scan_number",))
        tic[:] = [i.sum() for i in ints]
        mass = f.createVariable("mass_values", "d", ("point_number",))
        mass[:] = np.concatenate(mzs)
        values = f.createVariable("intensity_values", "d", ("point_number",))
        flat = np.concatenate(ints)
        if scale is not None:
            values[:] = flat / scale
            values.scale_factor = scale
        else:
            values[:] = flat
    return path


def write_mzml(path: Path, run: Run, *, mz_offset: float = 0.1) -> Path:
    """mzML (64-bit, uncompressed) of the same run; scan times in minutes."""
    from synth.mzml import _HEAD, _TAIL, _spectrum

    mzs, ints = _points(run, mz_offset)
    parts = [
        _HEAD.format(
            source="synthetic_gc.raw",
            start=' startTimeStamp="2024-03-12T09:15:00"',
            count=f' count="{len(run.rt)}"',
        )
    ]
    for i, (t, mz, inten) in enumerate(zip(run.rt, mzs, ints, strict=True)):
        parts.append(_spectrum(i, t / 60.0, mz, inten))
    parts.append(_TAIL)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")
    return path
