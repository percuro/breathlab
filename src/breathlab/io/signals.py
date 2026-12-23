"""Signal store: one parquet file per measurement, cached by content hash."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab import paths
from breathlab.io.readers import Reader


def signal_cache_path(sha256: str, reader: Reader, root: Path | None = None) -> Path:
    params = json.dumps(reader.params, sort_keys=True, default=str)
    tag = hashlib.sha256(f"{reader.name}:{reader.version}:{params}".encode()).hexdigest()[:12]
    base = root or (paths.cache_dir() / "signals")
    return base / sha256[:2] / f"{sha256}_{reader.name}_{tag}.parquet"


def write_parquet_atomic(frame: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    os.close(fd)
    try:
        frame.to_parquet(tmp, index=False)
        Path(tmp).replace(target)
    finally:
        Path(tmp).unlink(missing_ok=True)


@dataclass
class SignalSet:
    """Signals of all measurements (lazy: data stays in parquet files)."""

    kind: dict[str, str]  # measurement_id -> signal kind (io.readers.KINDS)
    files: dict[str, Path]  # measurement_id -> parquet file
    headers: pd.DataFrame  # one row per measurement (header metadata, no signal)
    warnings: list[dict[str, Any]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.files)

    def ids(self, kind: str | None = None) -> list[str]:
        """Measurements of one signal kind (all when ``kind`` is None)."""
        return [m for m in self.files if kind is None or self.kind[m] == kind]

    def load(self, measurement_id: str) -> pd.DataFrame:
        path = self.files[measurement_id]
        if not path.is_file():
            raise FileNotFoundError(
                "signal cache entry is missing; re-run the pipeline without cached ingest steps"
            )
        return pd.read_parquet(path)
