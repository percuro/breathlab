"""The issue record shared by measurement table, label tables and cohort assignment."""

from __future__ import annotations

from typing import Any

ISSUE_COLUMNS = ["severity", "kind", "source", "file", "field", "message"]
Issue = dict[str, Any]


def issue(
    severity: str, kind: str, source: str, file: str | None, field: str | None, message: str
) -> Issue:
    """One issue row (columns :data:`ISSUE_COLUMNS`)."""
    return {
        "severity": severity,
        "kind": kind,
        "source": source,
        "file": file,
        "field": field,
        "message": message,
    }
