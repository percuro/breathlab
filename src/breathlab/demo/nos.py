"""Synthetic Airsense PEN3 ``.nos`` files (structure per DESIGN §4.2).

No real data: every value is generated. Used by the demo project (dev log M25 A) and
the tests (``tests/synth/nos.py`` imports it from here).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

SENSORS = ("W1C", "W5S", "W3C", "W6S", "W5C", "W1S", "W1W", "W2S", "W2W", "W3S")
SENSOR_DESC = {
    "W1C": "Aromatic compounds",
    "W5S": "Broad range, nitrogen oxides",
    "W3C": "Ammonia, aromatic",
    "W6S": "Hydrogen",
    "W5C": "Alkanes, aromatic",
    "W1S": "Methane, broad range",
    "W1W": "Sulfur compounds",
    "W2S": "Alcohols, broad range",
    "W2W": "Aromatics, organic sulfur",
    "W3S": "Methane, high concentration",
}
SETTINGS = (
    ("Dilution", "[-]", 1),
    ("ChamberFlow", "[ml/min]", 400),
    ("DilutionFlow", "[ml/min]", 0),
    ("Autosampler", "(on/off)", 0),
)


def _fmt_time(value: datetime, version: str) -> str:
    if version == "2.1":
        return value.strftime("%d/%m/%Y %I:%M:%S %p")
    return value.strftime("%d.%m.%Y %H:%M:%S")


def nos_text(
    *,
    version: str = "2.3",
    device: str = "AIRSENSE",
    start: datetime = datetime(2024, 3, 12, 10, 15, 0),
    device_info: str | None = "12345 V1.2.3",
    n_rows: int = 60,
    seed: int = 0,
    response: float = 0.5,
    channels_declared: int | None = None,
    zero_flag: bool = True,
    data_start_line: bool = True,
    amplitudes: np.ndarray | None = None,
) -> str:
    """Text of a synthetic .nos file. ``device='DEVB'`` adds two unnamed channels."""
    rng = np.random.default_rng(seed)
    unnamed = 2 if device == "DEVB" else 0
    n_channels = len(SENSORS) + len(SETTINGS) + unnamed
    lines = [
        "[FileInfo]",
        f"Version={version}",
        f"Created={_fmt_time(start + timedelta(minutes=2), version)}",
    ]
    lines.append(f"Channels={channels_declared if channels_declared is not None else n_channels}")
    if device_info is not None:
        lines.append(f"DeviceInfo={device_info}")
    lines += ["", "[Channels]"]
    baselines = rng.uniform(5e3, 5e5, size=len(SENSORS))
    for sensor, baseline in zip(SENSORS, baselines, strict=True):
        lines.append(f"{sensor}\t{SENSOR_DESC[sensor]}\t{baseline:.1f}")
    for name, desc, value in SETTINGS:
        lines.append(f"{name}\t{desc}\t{value}")
    lines += ["\t\t0"] * unnamed
    lines += ["", "[Comment]", "synthetic file made by breathlab", ""]
    lines += [
        "[Measurement-Method]",
        "SampleInterval=1",
        "MeasurementTime=60",
        "ZeroPointCount=1",
        "",
    ]
    if version == "2.3":
        lines += ["[Calibration]", "Calibrated=0", ""]
    lines += ["[Edu-Method]", "Mode=0", "", "[Online-Method]", "Driftcompensation=0", ""]
    lines.append("[Data]")
    if data_start_line:
        lines.append(f"; {_fmt_time(start, version)}")
    drawn = rng.uniform(0.05, 1.0, size=len(SENSORS)) * response
    if amplitudes is not None:  # a given response per sensor (demo study)
        drawn = np.asarray(amplitudes, dtype=float)
    amplitudes = drawn
    taus = rng.uniform(5, 15, size=len(SENSORS))
    for t in range(n_rows):
        if t == 0:
            values = np.ones(len(SENSORS))
        else:
            values = 1 + amplitudes * (1 - np.exp(-t / taus)) + rng.normal(0, 0.005, len(SENSORS))
        row = [f"{v:.5f}" for v in values]
        row += [str(value) for _, _, value in SETTINGS]
        row += ["0"] * unnamed
        row += ["1" if (t == 0 and zero_flag) else "0", str(t)]
        lines.append("\t".join(row))
    lines += ["", "[Result]", "Result=0", ""]
    return "\r\n".join(lines)


def write_nos(path: Path, **kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(nos_text(**kwargs).encode("utf-8"))
    return path
