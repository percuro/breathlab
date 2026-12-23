"""Result containers passed to the report (aggregates only; never per-sample data)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Table:
    key: str  # producing step id
    title: str
    frame: pd.DataFrame
    notes: str = ""
    citations: tuple[str, ...] = ()
    # key numbers for the summary (report/summary.py): kind, contrast, model, values
    facts: dict[str, Any] = field(default_factory=dict)


@dataclass
class FigureRef:
    key: str
    title: str
    path: str  # PNG in the shareable folder of the producing step
    facts: dict[str, Any] = field(default_factory=dict)  # kind, contrast, model


def result_title(result: Any, what: str) -> str:
    """Title of a result table of one CV result (``what``: model, role, contrast)."""
    role = "primary" if result.primary else "comparison"
    return f"{what}: {result.label} ({role}), contrast {result.contrast}"


def result_facts(result: Any, kind: str, **values: Any) -> dict[str, Any]:
    """Key numbers of one CV result for the summary (report/summary.py)."""
    return {
        "kind": kind,
        "contrast": result.contrast,
        "model": result.label,
        "primary": result.primary,
        **values,
    }


def json_number(v: Any) -> Any:
    """JSON-safe number (NaN -> None)."""
    return float(v) if isinstance(v, int | float | np.number) and np.isfinite(v) else None
