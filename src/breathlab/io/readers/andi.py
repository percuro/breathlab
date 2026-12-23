"""Reader for ANDI-MS netCDF files (GC-MS runs; dev log M20 part A).

ANDI-MS (AIA, ASTM E2077) stores a run in a netCDF 3 file: per scan its acquisition time
(``scan_acquisition_time``), where its points start (``scan_index``) and how many there
are (``point_count``; when these numbers would make scans overlap, the distance to the
next start is used); all points in ``mass_values`` / ``intensity_values``. The variable
names follow the layout as open readers use it; the text of ASTM E2077 was not seen
(unverified). ANDI-Chrom files (ASTM E1947: one detector trace in ``ordinate_values``)
are not mass spectra and are not read here.

Read with ``scipy.io.netcdf_file`` (netCDF 3 only; no new dependency).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from breathlab.io.readers.base import (
    CHROMATOGRAM,
    Reader,
    ReaderError,
    ReadResult,
    register_reader,
)
from breathlab.io.readers.chromatogram import chromatogram_result

_REQUIRED = ("scan_acquisition_time", "scan_index", "mass_values", "intensity_values")
_STAMP = re.compile(r"(\d{14})")


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes | np.bytes_):
        value = value.decode("latin-1")
    return str(value).strip("\x00 ").strip() or None


def acquired_at(stamp: str | None) -> datetime | None:
    """``YYYYMMDDHHMMSS[+-ZZZZ]`` -> the wall-clock time as written (offset ignored, like
    the dates in file names)."""
    match = _STAMP.match(stamp or "")
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def _values(var: Any) -> np.ndarray:
    data = np.asarray(var.data, dtype=float).copy()
    scale = getattr(var, "scale_factor", None)
    if scale is not None:
        data *= float(np.asarray(scale).ravel()[0])
    return data


def _room(start: np.ndarray, points: int) -> np.ndarray:
    """Points from the start of every scan to that of the next one (or to the end)."""
    order = np.argsort(start, kind="stable")
    room = np.empty(len(start), dtype=np.int64)
    room[order] = np.diff(np.append(start[order], points))
    return room


def _open(path: Path) -> Any:
    from scipy.io import netcdf_file

    try:
        return netcdf_file(str(path), "r", mmap=False)
    except (OSError, TypeError, ValueError) as exc:
        raise ReaderError(f"not a readable netCDF 3 file ({type(exc).__name__})") from None


@register_reader
class AndiMsReader(Reader):
    """ANDI-MS netCDF (``.cdf``); signal = points ``scan, rt_s, mz, intensity``."""

    name = "andi_ms"
    kind = CHROMATOGRAM
    version = "2"  # point_count checked against scan_index (0.3.0)
    extensions = (".cdf",)
    header_fields = ("acquired_at", "n_scans")

    @classmethod
    def sniff(cls, path: Path, container: str, head: bytes) -> float:
        if container == "netcdf3":
            # variable names sit in the header at the start of the file
            if b"mass_values" in head and b"intensity_values" in head:
                return 1.0
            return 0.0  # another netCDF file (e.g. ANDI-Chrom)
        return super().sniff(path, container, head)

    @property
    def min_intensity(self) -> float:
        return float(self.params.get("min_intensity", 0.0))

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        handle = _open(path)
        try:
            stamp = _text(getattr(handle, "experiment_date_time_stamp", None))
            times = handle.variables.get("scan_acquisition_time")
            n_scans = int(times.shape[0]) if times is not None else None
        finally:
            handle.close()
        header = {"acquired_at": acquired_at(stamp), "n_scans": n_scans}
        warnings = []
        if header["acquired_at"] is None:
            warnings.append("no experiment_date_time_stamp in the file")
        return header, warnings

    def _scans(
        self, handle: Any, warnings: list[str]
    ) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
        variables = handle.variables
        missing = [v for v in _REQUIRED if v not in variables]
        if missing:
            raise ReaderError(f"not an ANDI-MS file (missing {', '.join(missing)})")
        times = _values(variables["scan_acquisition_time"])
        unit = _text(getattr(variables["scan_acquisition_time"], "units", None)) or "seconds"
        if unit.lower().startswith("min"):
            times = times * 60.0
        start = np.array(variables["scan_index"].data, dtype=np.int64)
        mz = _values(variables["mass_values"])
        intensity = _values(variables["intensity_values"])
        if len(mz) != len(intensity):
            raise ReaderError("mass_values and intensity_values differ in length")
        if "point_count" in variables:
            count = np.array(variables["point_count"].data, dtype=np.int64)
        else:
            count = np.diff(np.append(start, len(mz)))
        if not len(times) == len(start) == len(count):
            raise ReaderError("scan variables differ in length")
        room = _room(start, len(mz))
        filled = count > 0
        if np.any(count[filled] > _room(start[filled], len(mz))):
            # two scans cannot share points: the counts are not of this file (e.g. a run that
            # was shortened without adapting them); scan_index says where every scan ends
            count = room
            warnings.append(
                "the number of points per scan does not fit the start of the scans; the "
                "points up to the next scan were read"
            )
        if np.any(start < 0) or np.any(count < 0) or np.any(start + count > len(mz)):
            raise ReaderError("scan_index / point_count point outside the data")
        for t, s, n in zip(times, start, count, strict=True):
            yield float(t), mz[s : s + n], intensity[s : s + n]

    def read(self, path: Path) -> ReadResult:
        header, warnings = self.read_header(path)
        handle = _open(path)
        try:
            # materialise inside the open file (arrays are copies, mmap is off)
            scans = list(self._scans(handle, warnings))
        except ReaderError:
            raise
        except Exception as exc:  # malformed variables (shapes, types)
            raise ReaderError(f"ANDI-MS could not be parsed ({type(exc).__name__})") from None
        finally:
            handle.close()
        return chromatogram_result(scans, header, warnings, self.min_intensity, "ANDI-MS")

    def describe(self, path: Path) -> dict[str, Any]:
        result = self.read(path)
        signal = result.signal
        return {
            "start_timestamp_found": result.header.get("acquired_at") is not None,
            "scans": int(signal["scan"].nunique()) if len(signal) else 0,
            "points": int(signal["mz"].notna().sum()) if len(signal) else 0,
            "min_intensity": self.min_intensity,
            "warnings": result.warnings,
        }
