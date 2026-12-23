#!/usr/bin/env python3
"""Pre-commit guard: refuse to commit study data.

The repository holds code and *synthetic* test data only. This hook rejects
measurement files (MS raw / mzML, eNose .nos), tabular data and serialised data
frames anywhere outside ``tests/fixtures/``, and anything inside the local data /
run / private folders, whatever its extension.

Usage (pre-commit passes the staged file names):
    python scripts/check_no_data.py FILE [FILE ...]
Exit code 1 if any file is refused.
"""

from __future__ import annotations

import sys
from pathlib import PurePosixPath

# Measurement files and data tables (compared case-insensitively against the
# combined suffixes of the file name, e.g. ".wiff.scan").
BLOCKED_SUFFIXES: tuple[str, ...] = (
    # eNose
    ".nos",
    # mass spectrometry
    ".mzml",
    ".mzxml",
    ".mzdata",
    ".mgf",
    ".wiff",
    ".wiff2",
    ".wiff.scan",
    ".raw",
    ".d",
    # tables / serialised data
    ".xlsx",
    ".xlsm",
    ".xls",
    ".ods",
    ".csv",
    ".tsv",
    ".parquet",
    ".feather",
    ".arrow",
    ".pkl",
    ".pickle",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".sav",
    ".dta",
    ".sas7bdat",
    ".rds",
    ".rdata",
)

# Folders whose content is never committed, whatever the extension.
BLOCKED_DIRS: frozenset[str] = frozenset({".data", "data", "runs", "private"})

# Synthetic test data may live here.
ALLOWED_PREFIXES: tuple[str, ...] = ("tests/fixtures/",)


def refusal_reason(path: str) -> str | None:
    """Return why ``path`` must not be committed, or ``None`` if it is fine."""
    posix = PurePosixPath(path.replace("\\", "/"))
    text = posix.as_posix()
    if any(text.startswith(prefix) for prefix in ALLOWED_PREFIXES):
        return None
    blocked_dir = next((part for part in posix.parts[:-1] if part in BLOCKED_DIRS), None)
    if blocked_dir is not None:
        return f"inside data folder '{blocked_dir}/'"
    name = posix.name.lower()
    for suffix in BLOCKED_SUFFIXES:
        if name.endswith(suffix):
            return f"data file type '{suffix}'"
    return None


def main(argv: list[str]) -> int:
    refused = [(path, reason) for path in argv if (reason := refusal_reason(path))]
    for path, reason in refused:
        print(f"refused: {path} ({reason})", file=sys.stderr)
    if refused:
        print(
            "Study data must never enter git. Synthetic fixtures belong in tests/fixtures/.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
