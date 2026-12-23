"""Reader for centroided MS1 mzML.

Input is centroided MS1 data (msconvert ``--filter "peakPicking vendor msLevel=1-"``).

Import rules:

* MS1 scans that are empty after centroiding are removed and not counted.
* Peaks below ``tic_cutoff`` (absolute intensity, default 50) are dropped *before*
  the TIC is formed. Scans emptied by the cutoff keep their number (``spec_id``)
  but contribute no rows, so the time axis is not shifted.
* A run without any peak above the cutoff yields an empty table and a warning.

pymzml downloads the PSI-MS ontology when the version named in a file is not
bundled; the reader always pins a bundled version so no network call can happen.
"""

from __future__ import annotations

import contextlib
import io
import re
from collections.abc import Iterator
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from breathlab.io.readers.base import (
    SPECTRA,
    Reader,
    ReaderError,
    ReadResult,
    register_reader,
)
from breathlab.io.readers.spectra import TIC_CUTOFF_DEFAULT, spectra_table

_TS = re.compile(rb'startTimeStamp="([^"]+)"')
_SRC = re.compile(rb'<sourceFile\b[^>]*\bname="([^"]+)"')
_COUNT = re.compile(rb'<spectrumList[^>]*\bcount="(\d+)"')


@cache
def bundled_obo_version() -> str | None:
    """Highest PSI-MS ontology version shipped with pymzml (avoids downloads)."""
    import pymzml

    folder = Path(pymzml.__file__).parent / "obo"
    versions = []
    for item in folder.glob("psi-ms-*.obo.gz"):
        text = item.name[len("psi-ms-") : -len(".obo.gz")]
        parts = text.split(".")
        if all(p.isdigit() for p in parts):
            versions.append((tuple(int(p) for p in parts), text))
    return max(versions)[1] if versions else None


def header_info(path: Path, limit: int = 4 << 20) -> dict[str, Any]:
    """startTimeStamp, spectrum count and source file name from the mzML header."""
    buf = b""
    try:
        with path.open("rb") as fh:
            while len(buf) < limit:
                chunk = fh.read(1 << 16)
                if not chunk:
                    break
                buf += chunk
                if b"<spectrumList" in buf and _COUNT.search(buf):
                    break
    except OSError as exc:
        raise ReaderError(f"cannot read file: {exc.strerror}") from None
    ts, count, src = _TS.search(buf), _COUNT.search(buf), _SRC.search(buf)
    acquired = None
    if ts:
        text = ts.group(1).decode()
        try:
            stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
            # local wall-clock time, like the date in the file names
            acquired = stamp.astimezone().replace(tzinfo=None) if stamp.tzinfo else stamp
        except ValueError:
            acquired = None
    return {
        "acquired_at": acquired,
        "n_spectra": int(count.group(1)) if count else None,
        "source_file": src.group(1).decode() if src else None,
    }


def ms1_scans(path: Path) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
    """MS1 scans of an mzML file as (minutes, m/z, intensity), in file order."""
    import pymzml

    # pymzml prints index notices to stdout; keep the console clean
    with contextlib.redirect_stdout(io.StringIO()):
        run = pymzml.run.Reader(str(path), obo_version=bundled_obo_version())
    for spec in run:
        if spec.ms_level == 1:
            yield (
                float(spec.scan_time_in_minutes()),
                np.asarray(spec.mz, dtype=float),
                np.asarray(spec.i, dtype=float),
            )


@register_reader
class MzmlReader(Reader):
    """Centroided MS1 mzML; signal = peaks ``spec_id, time, tic, mz, intensity, intensity_norm``."""

    name = "mzml"
    kind = SPECTRA
    version = "1"
    extensions = (".mzml",)
    header_fields = ("acquired_at", "n_spectra", "source_file")

    @classmethod
    def sniff(cls, path: Path, container: str, head: bytes) -> float:
        if container in ("xml:mzML", "xml:indexedmzML"):
            return 1.0
        return super().sniff(path, container, head)

    @property
    def tic_cutoff(self) -> float:
        return float(self.params.get("tic_cutoff", TIC_CUTOFF_DEFAULT))

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        header = header_info(path)
        warnings = []
        if header["acquired_at"] is None:
            warnings.append("no startTimeStamp in the mzML header")
        if header["n_spectra"] is None:
            warnings.append("no spectrumList count in the mzML header")
        return header, warnings

    def describe(self, path: Path) -> dict[str, Any]:
        header, _ = self.read_header(path)
        result = self.read(path)
        return {
            "start_timestamp_found": header["acquired_at"] is not None,
            "spectrum_count_in_header": header["n_spectra"],
            "source_file_found": header["source_file"] is not None,
            "ms1_scans_with_peaks": result.header.get("n_ms1_scans", 0),
            "peak_rows_after_cutoff": len(result.signal),
            "tic_cutoff": self.tic_cutoff,
            "warnings": result.warnings,
        }

    def read(self, path: Path) -> ReadResult:
        header, warnings = self.read_header(path)
        cutoff = self.tic_cutoff

        try:
            signal, counted = spectra_table(ms1_scans(path), cutoff)
        except ReaderError:
            raise
        except Exception as exc:  # pymzml raises many types on malformed files
            raise ReaderError(f"mzML could not be parsed ({type(exc).__name__})") from None
        if signal.empty:
            warnings.append(f"no peak >= tic_cutoff ({cutoff:g}) in any scan")
            return ReadResult(signal, header, warnings)
        header["n_ms1_scans"] = counted
        return ReadResult(signal, header, warnings)
