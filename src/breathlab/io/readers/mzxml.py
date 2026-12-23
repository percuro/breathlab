"""Reader for centroided MS1 mzXML, the older open format of mass spectrometry runs
(dev log M13). Same import rules as the mzML reader (``io/readers/spectra.py``).

Read with the standard library: ``<scan>`` elements (attributes ``msLevel``,
``retentionTime`` as an XML duration) hold a ``<peaks>`` element with base64 m/z -
intensity pairs in network byte order, 32 or 64 bit (``precision``), optionally zlib
compressed (``compressionType``). Structure from the mzXML 3.x schema; **not verified on
files written by instrument software** - check a file with ``breathlab inspect``.
mzXML states no acquisition time stamp, so ``acquired_at`` cannot come from the header.
"""

from __future__ import annotations

import base64
import re
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np

from breathlab.io.readers.base import (
    SPECTRA,
    Reader,
    ReaderError,
    ReadResult,
    register_reader,
)
from breathlab.io.readers.spectra import TIC_CUTOFF_DEFAULT, spectra_table

_DURATION = re.compile(
    r"^PT(?:(?P<h>\d+(?:\.\d+)?)H)?(?:(?P<m>\d+(?:\.\d+)?)M)?(?:(?P<s>\d+(?:\.\d+)?)S)?$"
)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _minutes(duration: str | None) -> float:
    match = _DURATION.match(duration or "")
    if match is None:
        raise ReaderError("a scan has no readable retention time")
    hours, minutes, seconds = (float(match.group(k) or 0) for k in ("h", "m", "s"))
    return hours * 60 + minutes + seconds / 60


def _peaks(element: Any) -> tuple[np.ndarray, np.ndarray]:
    payload = base64.b64decode(element.text or "")
    if element.get("compressionType") == "zlib":
        payload = zlib.decompress(payload)
    precision = element.get("precision", "32")
    if precision not in ("32", "64"):
        raise ReaderError("peaks with an unknown precision")
    if element.get("byteOrder", "network") != "network":
        raise ReaderError("peaks in an unknown byte order")
    order = element.get("contentType") or element.get("pairOrder") or "m/z-int"
    if order != "m/z-int":
        raise ReaderError("peaks that are not m/z - intensity pairs")
    values = np.frombuffer(payload, dtype=">f4" if precision == "32" else ">f8").astype(float)
    if len(values) % 2:
        raise ReaderError("peaks with an odd number of values")
    return values[0::2], values[1::2]


def ms1_scans(path: Path) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
    """MS1 scans as (minutes, m/z, intensity); scans may be nested (MSn inside MS1)."""
    open_scans: list[dict[str, str]] = []
    for event, element in ElementTree.iterparse(path, events=("start", "end")):
        tag = _local(element.tag)
        if tag == "scan":
            if event == "start":
                open_scans.append(dict(element.attrib))
            else:
                open_scans.pop()
                element.clear()
        elif tag == "peaks" and event == "end" and open_scans:
            scan = open_scans[-1]
            if scan.get("msLevel", "1") == "1":
                mz, intensity = _peaks(element)
                yield _minutes(scan.get("retentionTime")), mz, intensity


def _header(path: Path, limit: int = 1 << 20) -> dict[str, Any]:
    try:
        with path.open("rb") as fh:
            head = fh.read(limit)
    except OSError as exc:
        raise ReaderError(f"cannot read file: {exc.strerror}") from None
    count = re.search(rb'<msRun\b[^>]*\bscanCount="(\d+)"', head)
    source = re.search(rb'<parentFile\b[^>]*\bfileName="([^"]+)"', head)
    return {
        "n_spectra": int(count.group(1)) if count else None,
        "source_file": source.group(1).decode(errors="replace") if source else None,
    }


@register_reader
class MzxmlReader(Reader):
    """Centroided MS1 mzXML; signal as the mzML reader's."""

    name = "mzxml"
    kind = SPECTRA
    version = "1"
    extensions = (".mzxml",)
    header_fields = ("n_spectra", "source_file")

    @classmethod
    def sniff(cls, path: Path, container: str, head: bytes) -> float:
        if container == "xml:mzXML":
            return 1.0
        return super().sniff(path, container, head)

    @property
    def tic_cutoff(self) -> float:
        return float(self.params.get("tic_cutoff", TIC_CUTOFF_DEFAULT))

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        header = _header(path)
        warnings = [] if header["n_spectra"] is not None else ["no scan count in the mzXML header"]
        return header, warnings

    def describe(self, path: Path) -> dict[str, Any]:
        result = self.read(path)
        return {
            "scan_count_in_header": result.header["n_spectra"],
            "source_file_found": result.header["source_file"] is not None,
            "ms1_scans_with_peaks": result.header.get("n_ms1_scans", 0),
            "peak_rows_after_cutoff": len(result.signal),
            "tic_cutoff": self.tic_cutoff,
            "warnings": result.warnings,
        }

    def read(self, path: Path) -> ReadResult:
        header, warnings = self.read_header(path)
        try:
            signal, counted = spectra_table(ms1_scans(path), self.tic_cutoff)
        except ReaderError:
            raise
        except Exception as exc:  # malformed XML, base64 or zlib data
            raise ReaderError(f"mzXML could not be parsed ({type(exc).__name__})") from None
        if signal.empty:
            warnings.append(f"no peak >= tic_cutoff ({self.tic_cutoff:g}) in any scan")
        else:
            header["n_ms1_scans"] = counted
        return ReadResult(signal, header, warnings)
