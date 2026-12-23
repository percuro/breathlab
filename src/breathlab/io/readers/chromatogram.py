"""Signal kind ``chromatogram`` (GC-MS runs, dev log M20 part A): shared table rules and
the readers that read mzML / mzXML files as chromatograms.

Table: one row per point of a scan, ``scan`` (counted from 0 in file order), ``rt_s``
(retention time in seconds), ``mz``, ``intensity``. A scan without any point keeps one row
with ``mz`` empty (NaN) and intensity 0, so the time axis of the run stays complete.

An mzML or mzXML file does not say whether its run had a GC separation, so these readers
never claim a file by its content; the user names them in the source.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from breathlab.io.readers.base import (
    CHROMATOGRAM,
    Reader,
    ReaderError,
    ReadResult,
    register_reader,
)

COLUMNS = ["scan", "rt_s", "mz", "intensity"]


def chromatogram_table(
    scans: Iterable[tuple[float, np.ndarray, np.ndarray]], min_intensity: float = 0.0
) -> pd.DataFrame:
    """Point table of scans given as (seconds, m/z, intensity). Points below
    ``min_intensity`` and points without a positive intensity are dropped; every scan
    keeps at least one row."""
    scan_ids, times, mzs, ints = [], [], [], []
    for scan, (seconds, mz, intensity) in enumerate(scans):
        mz = np.asarray(mz, dtype=float)
        intensity = np.asarray(intensity, dtype=float)
        if len(mz) != len(intensity):
            raise ReaderError("a scan with different numbers of m/z and intensity values")
        keep = (intensity > 0) & (intensity >= min_intensity) & np.isfinite(mz)
        if not keep.any():
            mz, intensity = np.array([np.nan]), np.array([0.0])
        else:
            mz, intensity = mz[keep], intensity[keep]
        scan_ids.append(np.full(len(mz), scan, dtype=np.int64))
        times.append(np.full(len(mz), float(seconds)))
        mzs.append(mz)
        ints.append(intensity)
    if not scan_ids:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in COLUMNS})
    return pd.DataFrame(
        {
            "scan": np.concatenate(scan_ids),
            "rt_s": np.concatenate(times),
            "mz": np.concatenate(mzs),
            "intensity": np.concatenate(ints),
        }
    )


def check_times(table: pd.DataFrame) -> list[str]:
    """Warnings about the time axis (free of values)."""
    times = table.groupby("scan")["rt_s"].first().to_numpy()
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        return ["retention times do not rise from scan to scan"]
    return []


def chromatogram_result(
    scans: Iterable[tuple[float, np.ndarray, np.ndarray]],
    header: dict[str, Any],
    warnings: list[str],
    min_intensity: float,
    what: str,
) -> ReadResult:
    try:
        table = chromatogram_table(scans, min_intensity)
    except ReaderError:
        raise
    except Exception as exc:  # parsers raise many types on malformed files
        raise ReaderError(f"{what} could not be parsed ({type(exc).__name__})") from None
    if table.empty:
        warnings.append("no scan in the file")
    else:
        warnings += check_times(table)
        header["n_scans"] = int(table["scan"].max()) + 1
    return ReadResult(table, header, warnings)


def _seconds(scans: Iterable[tuple[float, np.ndarray, np.ndarray]]) -> Iterator[Any]:
    for minutes, mz, intensity in scans:
        yield minutes * 60.0, mz, intensity


class _GcReader(Reader):
    kind = CHROMATOGRAM
    version = "1"

    @classmethod
    def sniff(cls, path: Path, container: str, head: bytes) -> float:
        return 0.0  # the content does not say whether the run had a GC separation

    @property
    def min_intensity(self) -> float:
        return float(self.params.get("min_intensity", 0.0))

    def describe(self, path: Path) -> dict[str, Any]:
        result = self.read(path)
        signal = result.signal
        return {
            "scans": int(signal["scan"].nunique()) if len(signal) else 0,
            "points": int(signal["mz"].notna().sum()) if len(signal) else 0,
            "min_intensity": self.min_intensity,
            "warnings": result.warnings,
        }


@register_reader
class GcmsMzmlReader(_GcReader):
    """mzML of a GC-MS run as a chromatogram (every MS1 scan, no intensity cut-off)."""

    name = "gcms_mzml"
    extensions = (".mzml",)
    header_fields = ("acquired_at", "n_spectra", "source_file")

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        from breathlab.io.readers.mzml import MzmlReader

        return MzmlReader().read_header(path)

    def read(self, path: Path) -> ReadResult:
        from breathlab.io.readers.mzml import ms1_scans

        header, warnings = self.read_header(path)
        return chromatogram_result(
            _seconds(ms1_scans(path)), header, warnings, self.min_intensity, "mzML"
        )


@register_reader
class GcmsMzxmlReader(_GcReader):
    """mzXML of a GC-MS run as a chromatogram (every MS1 scan, no intensity cut-off)."""

    name = "gcms_mzxml"
    extensions = (".mzxml",)
    header_fields = ("n_spectra", "source_file")

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        from breathlab.io.readers.mzxml import MzxmlReader

        return MzxmlReader().read_header(path)

    def read(self, path: Path) -> ReadResult:
        from breathlab.io.readers.mzxml import ms1_scans

        header, warnings = self.read_header(path)
        return chromatogram_result(
            _seconds(ms1_scans(path)), header, warnings, self.min_intensity, "mzXML"
        )
