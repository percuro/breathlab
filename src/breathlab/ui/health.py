"""Data check (U3, docs/CONCEPT.md §5.5): how the compared groups are spread over devices,
measurement months and recording lengths, and what precision the group sizes allow.

Shown on "Check & start" before a run and per comparison on the Results stage; the
numbers come from ``qc/health.py`` (descriptive, never fed to a model)."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from breathlab.i18n import say, tr
from breathlab.qc.health import SEPARATION_FLAG
from breathlab.report.explain import EXPLAIN
from breathlab.ui import theme

_PROPERTY = {"device": "Device", "date": "Measurement date", "length": "Recording length"}


def _counts(rows: list[dict[str, Any]], column: str, case: str, control: str) -> None:
    columns = [
        {"name": "value", "label": column, "field": "value", "align": "left"},
        {"name": "case", "label": case, "field": "case"},
        {"name": "control", "label": control, "field": "control"},
    ]
    ui.table(columns=columns, rows=rows, row_key="value").props("dense flat").classes("w-full")


def health_view(health: dict[str, Any], case: str, control: str) -> None:
    """Warnings, separation per property, precision helper and the count tables."""
    separation = health.get("separation") or {}
    for warning in health.get("warnings", []):
        theme.status_line(say(warning), "warning")
    if separation and not health.get("warnings"):
        theme.status_line(tr("None of these properties alone separates the groups."), "neutral")
    if separation:
        with ui.element("div").classes("bl-stats"):
            for key, value in separation.items():
                theme.stat(
                    f"{value:.2f}",
                    tr(_PROPERTY[key]),
                    warn=value > SEPARATION_FLAG,
                    explanation=EXPLAIN["separation"],
                )
    lines = health.get("precision") or []
    if lines:
        with ui.row().classes("items-center gap-1 no-wrap"):
            ui.label(tr("Precision with these group sizes")).classes("bl-label")
            theme.explain_button(EXPLAIN["precision"])
        for line in lines:
            ui.label(say(line)).classes("bl-help")
    devices, months = health.get("devices") or [], health.get("months") or []
    if devices or months:
        with theme.expansion_section(
            tr("Counts per device and month"), tr("Persons per device, measurements per month")
        ):
            if devices:
                _counts(devices, tr("Device"), case, control)
            if months:
                _counts(months, tr("Month"), case, control)
