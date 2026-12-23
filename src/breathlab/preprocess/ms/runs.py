"""MS runs with lazily applied per-run operations.

Per-scan operations (TIC normalisation, m/z binning) are pipeline steps of their
own so that each is visible and optional, but materialising every intermediate
table for every run would be wasteful. Each step therefore appends an operation;
the operations run per run when the data is aggregated.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from breathlab.io.signals import SignalSet
from breathlab.preprocess.ms.features import bin_peaks, scan_normalise


@dataclass
class MsRuns:
    signals: SignalSet
    ids: list[str]
    modality: str | None
    ops: list[dict[str, Any]] = field(default_factory=list)

    def with_op(self, op: dict[str, Any]) -> MsRuns:
        if op["op"] == "scan_normalise" and self.bin_width is not None:
            raise ValueError("TIC normalisation per scan must come before m/z binning")
        if op["op"] in {o["op"] for o in self.ops}:
            raise ValueError(f"operation '{op['op']}' is applied twice")
        return replace(self, ops=[*self.ops, op])

    @property
    def bin_width(self) -> float | None:
        for op in self.ops:
            if op["op"] == "bin":
                return float(op["width"])
        return None

    @property
    def value_kind(self) -> str:
        normalised = any(o["op"] == "scan_normalise" for o in self.ops)
        return "intensity / scan TIC" if normalised else "intensity"

    def raw(self, measurement_id: str) -> pd.DataFrame:
        return self.signals.load(measurement_id)

    def load(self, measurement_id: str) -> pd.DataFrame:
        """Peaks after all operations: ``spec_id, mz_bin, value`` once binned, else
        the peak table with an added ``value`` column."""
        peaks = self.raw(measurement_id)
        value = "intensity"
        for op in self.ops:
            if op["op"] == "scan_normalise":
                peaks = peaks.assign(value_norm=scan_normalise(peaks))
                value = "value_norm"
            elif op["op"] == "bin":
                return bin_peaks(peaks, float(op["width"]), value)
            else:
                raise ValueError(f"unknown MS operation {op['op']!r}")
        return peaks.assign(value=peaks[value])

    def describe(self) -> str:
        parts = [
            f"{o['op']}" + (f"({o['width']} Da)" if o["op"] == "bin" else "") for o in self.ops
        ]
        return " -> ".join(parts) or "raw peaks"
