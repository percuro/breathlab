"""Reader interface and registry (plugins: entry point ``breathlab.readers``).

Every reader declares the *kind* of signal it yields (DESIGN §4.0); steps and the UI ask
for the kind, never for a reader name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from breathlab.plugins import load_plugins

ENTRY_POINT_GROUP = "breathlab.readers"

# Signal kinds: the table a reader returns per measurement.
SPECTRA = "spectra"  # spec_id, time, tic, mz, intensity, intensity_norm
CHANNELS = "channels"  # t_s, sensor, value, zero_point
CHROMATOGRAM = "chromatogram"  # scan, rt_s, mz, intensity (GC-MS runs, dev log M20)
IMS = "ims"  # rt_s + one column per drift time 'dt:<value>' (GC-IMS runs, dev log M21)
KINDS = (SPECTRA, CHANNELS, CHROMATOGRAM, IMS)
# Header key of 'channels' readers: what a value is. The eNose steps need G/G0 ratios.
VALUE_QUANTITY = "value_quantity"
RATIO_TO_BASELINE = "ratio_to_baseline"
BUILTIN_MODULES = (
    "breathlab.io.readers.mzml",
    "breathlab.io.readers.mzxml",
    "breathlab.io.readers.andi",
    "breathlab.io.readers.chromatogram",
    "breathlab.io.readers.mea",
)


class ReaderError(Exception):
    """A file cannot be read. The message must not contain sample IDs or values."""


@dataclass
class ReadResult:
    signal: pd.DataFrame  # tidy long table (MS: spec_id,time,tic,mz,...; eNose: t_s,sensor,...)
    header: dict[str, Any]  # metadata from the file content
    warnings: list[str] = field(default_factory=list)  # free of IDs and values


class Reader:
    """Base class. ``read_header`` must be cheap; ``read`` returns the full signal."""

    name: ClassVar[str] = ""
    kind: ClassVar[str] = ""  # one of KINDS
    version: ClassVar[str] = "1"  # bump when the signal or header output changes
    extensions: ClassVar[tuple[str, ...]] = ()
    header_fields: ClassVar[tuple[str, ...]] = ()  # what read_header can provide

    def __init__(self, **params: Any):
        self.params = params

    @classmethod
    def sniff(cls, path: Path, container: str, head: bytes) -> float:
        """How sure this reader is that the file is its format, 0..1 (``container`` and
        ``head``: see ``io.detect``). Default: 0.5 for the reader's file extensions.
        Override to recognise the content; keep 0.5 for the extension alone, so that a
        damaged file still belongs to its reader and is reported as unreadable."""
        return 0.5 if path.suffix.lower() in cls.extensions else 0.0

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        raise NotImplementedError

    def read(self, path: Path) -> ReadResult:
        raise NotImplementedError

    def describe(self, path: Path) -> dict[str, Any]:
        """Structure of a file *without* values or names (for `breathlab inspect`)."""
        header, warnings = self.read_header(path)
        return {
            "header_fields_present": sorted(k for k, v in header.items() if v is not None),
            "warnings": warnings,
        }


_READERS: dict[str, type[Reader]] = {}
_LOADED = False


def register_reader(cls: type[Reader]) -> type[Reader]:
    if not cls.name:
        raise ValueError("reader needs a name")
    if cls.kind not in KINDS:
        raise ValueError(
            f"reader '{cls.name}' needs a signal kind (one of {', '.join(KINDS)}), got {cls.kind!r}"
        )
    _READERS[cls.name] = cls
    return cls


def _load() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    load_plugins(BUILTIN_MODULES, ENTRY_POINT_GROUP)


def get_reader(name: str) -> type[Reader] | None:
    _load()
    return _READERS.get(name)


def all_readers() -> dict[str, type[Reader]]:
    _load()
    return dict(sorted(_READERS.items()))


def reader_kind(name: str, config: Any = None) -> str | None:
    """Signal kind of the reader or format description ``name`` (None: unknown)."""
    from breathlab.io.formats.library import resolve_reader

    reader = resolve_reader(name, config)
    return reader.kind if reader else None


def project_kinds(config: Any) -> list[str]:
    """Signal kinds of the project's sources, in source order without repeats (sources
    with an unknown reader are left out). The first one is the project's main kind."""
    kinds: list[str] = []
    for source in config.sources if config is not None else []:
        kind = reader_kind(source.reader, config)
        if kind is not None and kind not in kinds:
            kinds.append(kind)
    return kinds
