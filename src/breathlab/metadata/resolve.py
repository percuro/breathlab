"""Combine candidate values from several sources into one value per field."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any

from breathlab.metadata.fields import FieldValue, same_value

# The label table beats file and folder names (decided 2026-11-19); explicit manual
# assignments beat everything.
DEFAULT_PRECEDENCE: tuple[str, ...] = ("manual", "table", "header", "path", "constant", "default")
_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


def precedence_for(field: str, config: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    order = tuple(config.get(field) or config.get("default") or DEFAULT_PRECEDENCE)
    # sources not named keep their default order behind the named ones
    return order + tuple(s for s in DEFAULT_PRECEDENCE if s not in order)


def resolve_field(
    candidates: Sequence[FieldValue], order: Sequence[str]
) -> tuple[FieldValue | None, list[FieldValue]]:
    """Pick the value of the highest-precedence source; return it and disagreeing ones."""
    present = [c for c in candidates if c.value is not None]
    if not present:
        return None, []
    rank = {source: i for i, source in enumerate(order)}
    present.sort(key=lambda c: rank.get(c.source, len(rank)))
    chosen = present[0]
    # a default is only a fallback: overriding it is not a conflict
    rest = [c for c in present[1:] if c.source != "default"]
    return chosen, [c for c in rest if not same_value(chosen, c)]


def template_fields(template: str) -> list[str]:
    return _PLACEHOLDER.findall(template)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.strftime("%Y%m%dT%H%M%S")
    if isinstance(value, date):
        return value.strftime("%Y%m%d")
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def format_id(template: str, values: Mapping[str, Any]) -> str:
    """Fill ``{field}`` placeholders; empty parts and their separators are dropped."""
    text = _PLACEHOLDER.sub(lambda m: _text(values.get(m.group(1))), template)
    text = re.sub(r"([_\-.])[_\-.]+", r"\1", text)
    return text.strip("_-.")
