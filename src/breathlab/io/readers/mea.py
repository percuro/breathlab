"""Reader for G.A.S. Dortmund GC-IMS ``.mea`` files (dev log M21 part A).

Layout (from the reader of gc-ims-tools, BSD-3-Clause, Copyright (c) 2021 Competency Center
for Chemometrics Mannheim; own code, no format specification is public): a text header in
windows-1252 with lines ``key = value [unit]`` up to the first zero byte, then signed
16-bit integers, ``Chunks count`` spectra x ``Chunk sample count`` drift points.
Retention time of spectrum i: ``i (Chunk averages + 1) Chunk trigger repetition / 1000``
s; drift time of point j: ``j / Chunk sample rate`` ms (rate in kHz). Byte order
little-endian (unverified: the source reads the machine's order).

Signal (kind ``ims``): one row per spectrum, ``rt_s`` and one column per drift time named
``dt:<value>``; header ``drift_unit`` = ``ms``.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from breathlab.io.readers.base import IMS, Reader, ReaderError, ReadResult, register_reader

_HEAD_LIMIT = 1 << 20  # the header is a few kB
_KEY = re.compile(r"^\s*([^=]+?)\s*=\s*(.*?)\s*(\[[^\]]*\])?\s*$")
REQUIRED = (
    "Chunks count",
    "Chunk averages",
    "Chunk sample count",
    "Chunk sample rate",
    "Chunk trigger repetition",
)
DRIFT_PREFIX = "dt:"
DRIFT_UNIT = "drift_unit"


def drift_column(value: float) -> str:
    return f"{DRIFT_PREFIX}{value:.6g}"


def drift_values(columns: Any) -> np.ndarray:
    """Drift times of the ``dt:`` columns, in column order."""
    return np.array(
        [float(c[len(DRIFT_PREFIX) :]) for c in columns if str(c).startswith(DRIFT_PREFIX)]
    )


def ims_frame(rt_s: np.ndarray, drift: np.ndarray, values: np.ndarray) -> pd.DataFrame:
    """Wide signal table of kind ``ims``."""
    frame = pd.DataFrame(values.astype(np.float32), columns=[drift_column(d) for d in drift])
    frame.insert(0, "rt_s", np.asarray(rt_s, float))
    return frame


def ims_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(retention times, drift times, spectra x drift values) of an ``ims`` table."""
    columns = [c for c in frame.columns if str(c).startswith(DRIFT_PREFIX)]
    return (
        frame["rt_s"].to_numpy(float),
        drift_values(columns),
        frame[columns].to_numpy(float),
    )


def _split(content: bytes) -> tuple[dict[str, str], bytes]:
    end = content.find(b"\x00", 0, _HEAD_LIMIT)
    if end < 0:
        raise ReaderError("no end of the .mea header found")
    text = content[:end].decode("windows-1252", errors="replace")
    header: dict[str, str] = {}
    for line in text.splitlines():
        match = _KEY.match(line)
        if match:
            header[match.group(1).strip()] = match.group(2).strip()
    return header, content[end + 1 :]


def _number(header: dict[str, str], key: str) -> float:
    try:
        return float(header[key])
    except (KeyError, ValueError):
        raise ReaderError(f"the .mea header has no number for '{key}'") from None


def _timestamp(header: dict[str, str]) -> datetime | None:
    value = header.get("Timestamp", "").strip('"')
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
    except ValueError:
        return None


@register_reader
class MeaReader(Reader):
    """G.A.S. GC-IMS ``.mea``; signal = spectra x drift times (``rt_s``, ``dt:<ms>``)."""

    name = "gas_mea"
    kind = IMS
    version = "1"
    extensions = (".mea",)
    header_fields = ("acquired_at", "n_spectra", "drift_points")

    @classmethod
    def sniff(cls, path: Path, container: str, head: bytes) -> float:
        if b"Chunks count" in head and b"Chunk sample count" in head:
            return 1.0
        return super().sniff(path, container, head)

    def _read(self, path: Path, header_only: bool) -> tuple[dict[str, str], bytes]:
        try:
            with Path(path).open("rb") as fh:
                content = fh.read(_HEAD_LIMIT) if header_only else fh.read()
        except OSError as exc:
            raise ReaderError(f"cannot read file: {exc.strerror}") from None
        return _split(content)

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        raw, _ = self._read(path, header_only=True)
        header = {
            "acquired_at": _timestamp(raw),
            "n_spectra": int(_number(raw, "Chunks count")) if "Chunks count" in raw else None,
            "drift_points": int(_number(raw, "Chunk sample count"))
            if "Chunk sample count" in raw
            else None,
        }
        warnings = [] if header["acquired_at"] else ["no Timestamp in the .mea header"]
        return header, warnings

    def read(self, path: Path) -> ReadResult:
        raw, data = self._read(path, header_only=False)
        missing = [k for k in REQUIRED if k not in raw]
        if missing:
            raise ReaderError(f"not a G.A.S. .mea file (missing {', '.join(missing)})")
        n_spectra = int(_number(raw, "Chunks count"))
        n_drift = int(_number(raw, "Chunk sample count"))
        rate_khz = _number(raw, "Chunk sample rate")
        repetition_ms = _number(raw, "Chunk trigger repetition")
        averages = _number(raw, "Chunk averages")
        if n_spectra <= 0 or n_drift <= 0 or rate_khz <= 0 or repetition_ms <= 0:
            raise ReaderError("the .mea header gives no positive size or rate")
        expected = n_spectra * n_drift * 2
        if len(data) < expected:
            raise ReaderError("the .mea file is shorter than its header says")
        values = np.frombuffer(data[:expected], dtype="<i2").reshape(n_spectra, n_drift)
        rt_s = np.arange(n_spectra) * (averages + 1) * repetition_ms / 1000.0
        drift_ms = np.arange(n_drift) / rate_khz
        header, warnings = self.read_header(path)
        header[DRIFT_UNIT] = "ms"
        if len(data) > expected:
            warnings.append("bytes after the data block were ignored")
        return ReadResult(ims_frame(rt_s, drift_ms, values), header, warnings)

    def describe(self, path: Path) -> dict[str, Any]:
        header, warnings = self.read_header(path)
        return {
            "start_timestamp_found": header["acquired_at"] is not None,
            "spectra": header["n_spectra"],
            "drift_points": header["drift_points"],
            "warnings": warnings,
        }
