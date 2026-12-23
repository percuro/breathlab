"""Synthetic GC-IMS runs (dev log M21): a reactant ion peak (RIP) that loses intensity
where analytes elute, two-dimensional Gaussian analyte peaks at fixed RIP-relative drift
times, written in the ``.mea`` layout of ``breathlab.io.readers.mea``. Invented values."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Analyte:
    rt_s: float
    rt_sigma: float
    rel_drift: float  # drift time relative to the RIP
    dt_sigma_ms: float
    height: float


@dataclass
class ImsRun:
    rt_s: np.ndarray
    drift_ms: np.ndarray
    values: np.ndarray  # spectra x drift points (int16 range)
    rip_ms: float


def simulate(
    analytes: list[Analyte],
    *,
    n_spectra: int = 300,
    averages: int = 31,
    repetition_ms: float = 21.0,
    n_drift: int = 600,
    rate_khz: float = 50.0,
    rip_ms: float = 6.0,
    rip_height: float = 8000.0,
    noise: float = 0.0,
    shift_s: float = 0.0,
    seed: int = 0,
) -> ImsRun:
    rng = np.random.default_rng(seed)
    rt = np.arange(n_spectra) * (averages + 1) * repetition_ms / 1000.0
    drift = np.arange(n_drift) / rate_khz
    rip = rip_height * np.exp(-0.5 * ((drift - rip_ms) / 0.08) ** 2)
    values = np.tile(rip, (n_spectra, 1)).astype(float)
    for a in analytes:
        profile = np.exp(-0.5 * ((rt - a.rt_s - shift_s) / a.rt_sigma) ** 2)
        peak = a.height * np.exp(-0.5 * ((drift - a.rel_drift * rip_ms) / a.dt_sigma_ms) ** 2)
        values += profile[:, None] * peak[None, :]
        values -= 0.5 * a.height / rip_height * profile[:, None] * rip[None, :]  # RIP loss
    if noise:
        values += rng.normal(0, noise, values.shape)
    return ImsRun(rt, drift, np.clip(np.round(values), -32768, 32767), rip_ms)


def volume(a: Analyte) -> float:
    """Volume (intensity x s x ms) of a two-dimensional Gaussian peak."""
    return a.height * 2 * math.pi * a.rt_sigma * a.dt_sigma_ms


def write_mea(
    path: Path,
    run: ImsRun,
    *,
    averages: int = 31,
    repetition_ms: float = 21.0,
    rate_khz: float = 50.0,
    timestamp: str | None = "2024-03-12T09:15:00",
) -> Path:
    n_spectra, n_drift = run.values.shape
    lines = [
        "Program = synthetic",
        f"Chunks count = {n_spectra}",
        f"Chunk averages = {averages}",
        f"Chunk sample count = {n_drift}",
        f"Chunk sample rate = {rate_khz:g} [kHz]",
        f"Chunk trigger repetition = {repetition_ms:g} [ms]",
    ]
    if timestamp is not None:
        lines.append(f'Timestamp = "{timestamp}"')
    head = ("\n".join(lines) + "\n").encode("windows-1252")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + b"\x00" + run.values.astype("<i2").tobytes())
    return path
