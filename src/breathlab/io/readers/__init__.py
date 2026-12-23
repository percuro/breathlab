"""File readers (one per format) behind a common interface."""

from breathlab.io.readers.base import (
    CHANNELS,
    CHROMATOGRAM,
    IMS,
    KINDS,
    RATIO_TO_BASELINE,
    SPECTRA,
    VALUE_QUANTITY,
    Reader,
    ReaderError,
    ReadResult,
    all_readers,
    get_reader,
    project_kinds,
    reader_kind,
    register_reader,
)

__all__ = [
    "CHANNELS",
    "CHROMATOGRAM",
    "IMS",
    "KINDS",
    "RATIO_TO_BASELINE",
    "SPECTRA",
    "VALUE_QUANTITY",
    "ReadResult",
    "Reader",
    "ReaderError",
    "all_readers",
    "get_reader",
    "project_kinds",
    "reader_kind",
    "register_reader",
]
