"""Field registry: built-in metadata fields, user overrides, value normalisation."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from breathlab.config.models import FieldSpec

# Default template pattern per type. Deliberately narrow (no '_', '-', '/'), so that
# separators in file names stay separators.
TYPE_PATTERNS: dict[str, str] = {
    "str": r"[A-Za-z0-9]+",
    "category": r"[A-Za-z0-9]+",
    "bool": r"[A-Za-z0-9]+",
    "int": r"\d+",
    "float": r"[-+]?\d+(?:\.\d+)?",
    "date": r"\d[\d.\-]*\d",
    "datetime": r"\d[\dT:.\-]*\d",
}

# Built-in fields (DESIGN §3 Measurement). Config `fields:` entries override or extend.
BUILTIN_FIELDS: dict[str, dict[str, Any]] = {
    "subject_id": {
        "type": "str",
        "required": True,
        "description": "Subject (proband) ID; CV group, label-table key",
    },
    "replicate": {"type": "str", "description": "Replicate of the same subject/timepoint"},
    "timepoint": {"type": "str", "description": "Visit / timepoint (e.g. T0)"},
    "modality": {"type": "category", "description": "ms_pos / ms_neg / enose"},
    "polarity": {
        "type": "category",
        "pattern": r"(?i:pos|neg)",
        "transform": ["lower"],
        "description": "MS ion mode",
    },
    "sample_type": {"type": "category", "description": "bag / direct / blank / room_air / qc"},
    "device_id": {"type": "str", "description": "Instrument / device number"},
    "firmware": {"type": "str", "pattern": r"[^/]+?", "description": "Device firmware"},
    "acquired_at": {"type": "datetime", "description": "Start of the acquisition"},
    "site": {"type": "category", "description": "Recruiting site"},
    # dev log M19 part A: order and batch of the measurement sequence (QC, drift)
    "run_order": {"type": "int", "description": "Position in the measurement sequence"},
    "batch": {"type": "category", "description": "Analytical batch"},
}

_DEFAULT_DATE_FORMATS = ("%Y-%m-%d", "%Y%m%d", "%d.%m.%Y")
_DEFAULT_DATETIME_FORMATS = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    *_DEFAULT_DATE_FORMATS,
)
_TIME_DIRECTIVES = re.compile(r"%[HIMSfp]")
_TRANSFORMS: dict[str, Callable[[str], str]] = {
    "lower": str.lower,
    "upper": str.upper,
    "strip": str.strip,
}
_TRUE = {"true", "1", "yes", "y", "ja", "j"}
_FALSE = {"false", "0", "no", "n", "nein"}


@dataclass(frozen=True)
class Field:
    name: str
    type: str = "str"
    pattern: str = TYPE_PATTERNS["str"]
    transform: tuple[str, ...] = ()
    map: dict[str, Any] | None = None
    map_strict: bool = False
    formats: tuple[str, ...] = ()
    plausible: tuple[str, str] | None = None
    default: Any = None
    required: bool = False
    description: str = ""


@dataclass(frozen=True)
class Normalised:
    value: Any
    date_only: bool = False  # parsed without a time part (compare at day resolution)
    issue: str | None = None  # problem description (never contains the value)
    issue_kind: str | None = None


def build_registry(overrides: dict[str, FieldSpec] | None = None) -> dict[str, Field]:
    """Built-in fields merged with the config's ``fields:`` section."""
    merged: dict[str, dict[str, Any]] = {k: dict(v) for k, v in BUILTIN_FIELDS.items()}
    for name, spec in (overrides or {}).items():
        merged.setdefault(name, {}).update(spec.model_dump(exclude_none=True))
    registry: dict[str, Field] = {}
    for name, data in merged.items():
        type_ = data.get("type", "str")
        registry[name] = Field(
            name=name,
            type=type_,
            pattern=data.get("pattern") or TYPE_PATTERNS[type_],
            transform=tuple(data.get("transform") or ()),
            map={str(k): v for k, v in data["map"].items()} if data.get("map") else None,
            map_strict=bool(data.get("map_strict", False)),
            formats=tuple(data.get("formats") or ()),
            plausible=tuple(data["plausible"]) if data.get("plausible") else None,  # type: ignore[arg-type]
            default=data.get("default"),
            required=bool(data.get("required", False)),
            description=data.get("description", ""),
        )
    return registry


def _bound(text: str, today: date) -> date:
    return today if text == "today" else date.fromisoformat(text)


def _parse_datetime(fld: Field, text: str, today: date) -> Normalised:
    formats = fld.formats or (
        _DEFAULT_DATE_FORMATS if fld.type == "date" else _DEFAULT_DATETIME_FORMATS
    )
    parsed: list[tuple[datetime, bool]] = []
    for fmt in formats:
        try:
            value = datetime.strptime(text, fmt)
        except ValueError:
            continue
        # all-digit strings are ambiguous ("202411" parses as %Y%m%d): require round trip
        if text.isdigit() and value.strftime(fmt) != text:
            continue
        parsed.append((value, not _TIME_DIRECTIVES.search(fmt)))
    if not parsed:
        return Normalised(
            None, issue=f"cannot parse {fld.name} as {fld.type}", issue_kind="invalid"
        )
    if fld.plausible:
        low, high = (_bound(b, today) for b in fld.plausible)
        for value, date_only in parsed:
            if low <= value.date() <= high:
                return Normalised(_as_type(fld, value), date_only)
        value, date_only = parsed[0]
        return Normalised(
            _as_type(fld, value),
            date_only,
            issue=f"{fld.name} outside the plausible range {fld.plausible[0]}..{fld.plausible[1]}",
            issue_kind="implausible",
        )
    value, date_only = parsed[0]
    return Normalised(_as_type(fld, value), date_only)


def _as_type(fld: Field, value: datetime) -> Any:
    return value.date() if fld.type == "date" else value


def normalise(fld: Field, raw: Any, today: date | None = None) -> Normalised:
    """Transform, map and convert a raw value according to its field definition."""
    today = today or date.today()
    if raw is None or (isinstance(raw, str) and raw == ""):
        return Normalised(None)
    value = raw
    if isinstance(value, str):
        for step in fld.transform:
            value = _TRANSFORMS[step](value)
    if fld.map is not None:
        key = str(value)
        if key in fld.map:
            value = fld.map[key]
        elif fld.map_strict:
            return Normalised(None, issue=f"{fld.name}: value not in map", issue_kind="invalid")
    if value is None:
        return Normalised(None)
    if fld.type in ("str", "category"):
        return Normalised(str(value))
    if fld.type == "int":
        try:
            return Normalised(int(value))
        except (TypeError, ValueError):
            return Normalised(None, issue=f"{fld.name} is not an integer", issue_kind="invalid")
    if fld.type == "float":
        try:
            return Normalised(float(value))
        except (TypeError, ValueError):
            return Normalised(None, issue=f"{fld.name} is not a number", issue_kind="invalid")
    if fld.type == "bool":
        if isinstance(value, bool):
            return Normalised(value)
        text = str(value).strip().lower()
        if text in _TRUE:
            return Normalised(True)
        if text in _FALSE:
            return Normalised(False)
        return Normalised(None, issue=f"{fld.name} is not a yes/no value", issue_kind="invalid")
    # date / datetime
    if isinstance(value, datetime):
        result = _as_type(fld, value)
        if fld.plausible:
            low, high = (_bound(b, today) for b in fld.plausible)
            if not low <= value.date() <= high:
                return Normalised(
                    result,
                    issue=f"{fld.name} outside the plausible range",
                    issue_kind="implausible",
                )
        return Normalised(result)
    if isinstance(value, date):
        return Normalised(
            value if fld.type == "date" else datetime(value.year, value.month, value.day),
            date_only=True,
        )
    return _parse_datetime(fld, str(value), today)


@dataclass
class FieldValue:
    """A candidate value for one field from one source."""

    value: Any
    source: str  # manual | table | header | path | constant | default
    raw: Any = None
    date_only: bool = False
    detail: str = ""  # e.g. layout index or table column
    extra: dict[str, Any] = field(default_factory=dict)


def same_value(a: FieldValue, b: FieldValue) -> bool:
    """Equality that compares datetimes at day resolution if one side is date-only."""
    x, y = a.value, b.value
    if isinstance(x, datetime) and isinstance(y, datetime) and (a.date_only or b.date_only):
        return x.date() == y.date()
    return bool(x == y)
