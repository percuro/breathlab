"""Parameter forms generated from a step's pydantic parameter model.

Layout (docs/UI_GUIDELINES.md §3, §7): label above each control (the field's ``title``
or the humanised name), help below = description, the parameter name in mono and the
default. Short fields share a two-column grid; lists, ranges and rule editors span it.
"""

from __future__ import annotations

import html
import inspect
import re
import types
import typing
from collections.abc import Callable, Sequence
from typing import Any

import yaml
from nicegui import ui
from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo

from breathlab.i18n import tr
from breathlab.ui import theme
from breathlab.ui.widgets import remove_button

_CHOICE = re.compile(r"^\^\(([^()]+)\)\$$")
# Row editor of selection rules: property | rule | values | remove (header once above).
_RULE_COLUMNS = "10rem auto minmax(0, 1fr) 2.5rem"


def _choices(field: FieldInfo) -> list[str] | None:
    for meta in field.metadata:
        pattern = getattr(meta, "pattern", None)
        if isinstance(pattern, str) and (m := _CHOICE.match(pattern)):
            return m.group(1).split("|")
    annotation = field.annotation
    if typing.get_origin(annotation) is typing.Literal:
        return [str(a) for a in typing.get_args(annotation)]
    return None


def _base_type(annotation: Any) -> tuple[Any, bool]:
    """(type without None, optional?)"""
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return (args[0] if len(args) == 1 else annotation), True
    return annotation, False


FEATURE_PROPERTIES = ["sensor", "t", "mz", "feature", "kind"]


def field_kind(field: FieldInfo) -> str:
    extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
    if extra.get("ui") == "selection":
        return "selection"
    if _choices(field):
        return "choice"
    base, _ = _base_type(field.annotation)
    origin, args = typing.get_origin(base), typing.get_args(base)
    if origin is list and args == (str,):
        return "list_str"
    if origin is tuple and len(args) == 2 and all(a in (int, float) for a in args):
        return "range"
    if base is bool:
        return "bool"
    if base is int:
        return "int"
    if base is float:
        return "float"
    if base is str:
        return "str"
    return "yaml"


def clean_params(model: type[BaseModel], values: dict[str, Any]) -> dict[str, Any]:
    """Only values that differ from the defaults (keeps the YAML short)."""
    out = {}
    for name, field in model.model_fields.items():
        if name not in values:
            continue
        default = field.get_default(call_default_factory=True)
        if values[name] != default:
            out[name] = values[name]
    return out


# --- labels, help, bounds ---------------------------------------------------------------
_WIDE = {"list_str", "range", "selection", "yaml"}
_LONG_HELP = 120  # characters; a longer description gets the full row (no narrow column)


def field_label(name: str, field: FieldInfo) -> str:
    """Readable label: the model's ``title``, else the name humanised (outer_k -> Outer k)."""
    if field.title:
        return field.title
    text = name.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def _default_text(field: FieldInfo) -> str:
    default = field.get_default(call_default_factory=True)
    if default is None or default in ("", [], {}, ()):
        return ""
    if isinstance(default, bool):
        return tr("Default on") if default else tr("Default off")
    if isinstance(default, tuple) and len(default) == 2:
        value = f"[{default[0]}, {default[1]}]"
    elif isinstance(default, list):
        value = ", ".join(map(str, default))
    elif isinstance(default, dict):
        value = yaml.safe_dump(default, default_flow_style=True).strip()
    else:
        value = str(default)
    return tr("Default {value}", value=value)


def _help_html(name: str, field: FieldInfo, model: type[BaseModel] | None = None) -> str:
    """Description first, then the parameter name (mono), the default and where the
    default comes from (``StepParams.basis``, dev log R1)."""
    parts = []
    if field.description:
        parts.append(html.escape(field.description))
    parts.append(f'<code class="bl-mono" style="font-size: inherit">{html.escape(name)}</code>')
    default = _default_text(field)
    if default:
        parts.append(html.escape(default))
    origin = model.basis_of(name) if model is not None and hasattr(model, "basis_of") else None
    if origin is not None:
        parts.append(html.escape(origin.text()))
    return " · ".join(parts)


def _bounds(field: FieldInfo) -> dict[str, float]:
    """min / max for number inputs from the model's constraints (ge, gt, le, lt)."""
    out: dict[str, float] = {}
    for meta in field.metadata:
        for attr, key in (("ge", "min"), ("gt", "min"), ("le", "max"), ("lt", "max")):
            value = getattr(meta, attr, None)
            if isinstance(value, int | float) and not isinstance(value, bool):
                out[key] = value
    return out


def _unit(field: FieldInfo) -> str:
    extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
    unit = extra.get("unit")
    return str(unit) if unit else ""


# --- step header ------------------------------------------------------------------------
def step_summary(cls: Any) -> str:
    """The first paragraph of the step's docstring, never cut at a line break."""
    doc = inspect.getdoc(cls) or ""
    first = doc.split("\n\n", 1)[0]
    return " ".join(first.split()) or (cls.summary() if hasattr(cls, "summary") else "")


def step_header(cls: Any, step_id: str, step_type: str) -> None:
    """Title (id + type in mono), the full summary, stage/scope, citations as footnotes."""
    with ui.column().classes("w-full gap-1"):
        with ui.row().classes("items-baseline gap-2"):
            ui.label(step_id).classes("bl-h2")
            ui.label(step_type).classes("bl-mono bl-muted")
        summary = step_summary(cls)
        if summary:
            ui.label(summary).classes("bl-lead")
        stage, scope = getattr(cls, "stage", None), getattr(cls, "scope", None)
        if stage is not None and scope is not None:
            ui.label(
                tr(
                    "Stage {stage} · scope {scope}",
                    stage=getattr(stage, "value", stage),
                    scope=getattr(scope, "value", scope),
                )
            ).classes("bl-help")
        citations: Sequence[str] = getattr(cls, "citations", ()) or ()
        if citations:
            with ui.column().classes("gap-0 q-mt-xs"):
                for number, citation in enumerate(citations, start=1):
                    ui.label(f"[{number}] {citation}").classes("bl-help")
        elif getattr(cls, "data_handling", False):
            ui.label(tr("Handles data only: it makes no claim about a method.")).classes("bl-help")


# --- the form ---------------------------------------------------------------------------
def params_form(
    model: type[BaseModel],
    values: dict[str, Any],
    on_change: Callable[[dict[str, Any]], None],
) -> None:
    """Render one widget per parameter; ``on_change`` gets the cleaned, valid params."""
    current: dict[str, Any] = {
        name: values.get(name, field.get_default(call_default_factory=True))
        for name, field in model.model_fields.items()
    }
    if not model.model_fields:
        ui.label(tr("This step has no parameters.")).classes("bl-help")
        return

    helps: dict[str, Any] = {}
    errors: dict[str, Any] = {}
    with ui.row().classes("items-start gap-2 no-wrap text-negative") as general:
        ui.icon("error")
        general_text = ui.label()
    general.set_visibility(False)

    def show_errors(by_field: dict[str, str], other: str = "") -> None:
        for key, label in errors.items():
            message = by_field.get(key, "")
            label.set_text(message)
            label.set_visibility(bool(message))
            helps[key].set_visibility(not message)
        general_text.set_text(other)
        general.set_visibility(bool(other))

    def commit() -> None:
        try:
            model.model_validate(current)
        except ValidationError as exc:
            by_field: dict[str, str] = {}
            other: list[str] = []
            for err in exc.errors():
                loc = [str(part) for part in err["loc"]]
                if loc and loc[0] in errors:
                    detail = f"{'.'.join(loc[1:])}: " if len(loc) > 1 else ""
                    by_field[loc[0]] = (
                        by_field.get(loc[0], "") + " " + detail + err["msg"]
                    ).strip()
                else:
                    other.append(err["msg"])
            show_errors(by_field, "; ".join(other))
            return
        show_errors({})
        on_change(clean_params(model, current))

    with theme.form_grid(2):
        for name, field in model.model_fields.items():
            _param_field(name, field, current, commit, helps, errors, model)


def _param_field(
    name: str,
    field: FieldInfo,
    current: dict[str, Any],
    commit: Callable[[], None],
    helps: dict[str, Any],
    errors: dict[str, Any],
    model: type[BaseModel],
) -> None:
    kind = field_kind(field)
    label = field_label(name, field)
    value = current[name]

    def setter(new: Any, key: str = name, k: str = kind) -> None:
        if k == "yaml":
            try:
                new = yaml.safe_load(new) if isinstance(new, str) and new.strip() else None
            except yaml.YAMLError:
                errors[key].set_text(tr("Enter valid YAML, e.g. [1, 2] or key: value"))
                errors[key].set_visibility(True)
                helps[key].set_visibility(False)
                return
        if k in ("int", "float") and new is not None:
            new = int(new) if k == "int" else float(new)
        if k == "str" and new == "":
            new = None if _base_type(model.model_fields[key].annotation)[1] else ""
        current[key] = new
        commit()

    def help_and_error() -> None:
        helps[name] = ui.html(_help_html(name, field, model)).classes("bl-help")
        errors[name] = ui.label().classes("bl-help text-negative")
        errors[name].set_visibility(False)

    if kind == "bool":
        # A switch carries its own label (written as the ON state); aligned with the
        # controls of the neighbouring cell, below their labels.
        with ui.element("div").classes("bl-field pt-6"):
            ui.switch(label, value=bool(value), on_change=lambda e, s=setter: s(e.value))
            help_and_error()
        return

    wide = kind in _WIDE or len(field.description or "") > _LONG_HELP
    with theme.field(label, span=wide) as uid:
        if kind == "choice":
            options = _choices(field) or []
            ui.select(
                options,
                value=value,
                with_input=len(options) > 15,
                on_change=lambda e, s=setter: s(e.value),
            ).props(f"for={uid}").classes("w-full")
        elif kind in ("int", "float"):
            number = (
                ui.number(
                    value=value,
                    format="%d" if kind == "int" else None,
                    on_change=lambda e, s=setter: s(e.value),
                    **_bounds(field),
                )
                .props(f"for={uid}")
                .classes("w-full")
            )
            if unit := _unit(field):
                number.props(f'suffix="{unit}"')
        elif kind == "str":
            ui.input(value=value or "", on_change=lambda e, s=setter: s(e.value)).props(
                f"for={uid}"
            ).classes("w-full")
        elif kind == "list_str":
            optional = _base_type(field.annotation)[1]

            def set_list(values: list[str], key: str = name, opt: bool = optional) -> None:
                current[key] = list(values) or (None if opt else [])
                commit()

            ui.input_chips(
                value=list(value or []),
                new_value_mode="add-unique",
                on_change=lambda e, s=set_list: s(e.value),
            ).props(f"{theme.FIELD_PROPS} for={uid}").classes("w-full")
        elif kind == "range":
            _range_inputs(name, value, current, commit, uid)
        elif kind == "selection":

            def set_rules(rules: dict[str, Any], key: str = name) -> None:
                current[key] = rules
                commit()

            _rule_rows(value or {}, set_rules)
        else:
            text = "" if value is None else yaml.safe_dump(value, default_flow_style=True).strip()
            ui.input(value=text, on_change=lambda e, s=setter: s(e.value)).props(
                f"for={uid} debounce=600"
            ).classes("w-full bl-mono")
        help_and_error()


def _range_inputs(
    name: str, value: Any, current: dict[str, Any], commit: Callable[[], None], uid: str
) -> None:
    low, high = value or (None, None)
    pair: dict[str, Any] = {"low": low, "high": high}

    def set_pair(which: str, v: Any) -> None:
        pair[which] = None if v in (None, "") else v
        both = pair["low"] is not None and pair["high"] is not None
        current[name] = (pair["low"], pair["high"]) if both else None
        commit()

    with ui.row().classes("items-center gap-3 no-wrap"):
        ui.number(value=low, on_change=lambda e: set_pair("low", e.value)).props(
            f'for={uid} aria-label="{tr("from")}"'
        ).classes("bl-w-s")
        ui.label(tr("to")).classes("bl-muted")
        ui.number(value=high, on_change=lambda e: set_pair("high", e.value)).props(
            f'aria-label="{tr("to")}"'
        ).classes("bl-w-s")


def _rule_rows(rules: dict[str, Any], on_change: Callable[[dict[str, Any]], None]) -> None:
    rows: list[dict[str, Any]] = []
    for prop, rule in rules.items():
        if isinstance(rule, dict):
            rows.append(
                {
                    "prop": prop,
                    "mode": "range",
                    "values": [],
                    "min": rule.get("min"),
                    "max": rule.get("max"),
                }
            )
        else:
            rows.append(
                {
                    "prop": prop,
                    "mode": "values",
                    "values": [str(v) for v in rule],
                    "min": None,
                    "max": None,
                }
            )
    box = ui.column().classes("w-full gap-2")

    def emit() -> None:
        out: dict[str, Any] = {}
        for row in rows:
            if not row["prop"]:
                continue
            if row["mode"] == "range":
                bounds = {k: row[k] for k in ("min", "max") if row[k] is not None}
                if bounds:
                    out[row["prop"]] = bounds
            elif row["values"]:
                out[row["prop"]] = [
                    int(v) if str(v).lstrip("-").isdigit() else v for v in row["values"]
                ]
        on_change(out)

    def render() -> None:
        box.clear()
        with box:
            if rows:
                with ui.grid(columns=_RULE_COLUMNS).classes("w-full items-center gap-x-3 gap-y-2"):
                    for header in (tr("Property"), tr("Rule"), tr("Values")):
                        ui.label(header).classes("bl-label")
                    ui.element("div")
                    for index, row in enumerate(rows):
                        _rule_row(index, row)
            theme.action(
                tr("Add rule"),
                lambda: (
                    rows.append(
                        {"prop": "", "mode": "values", "values": [], "min": None, "max": None}
                    ),
                    render(),
                ),
                kind="quiet",
                icon="add",
            )

    def _rule_row(index: int, row: dict[str, Any]) -> None:
        ui.select(
            FEATURE_PROPERTIES,
            value=row["prop"] or None,
            with_input=True,
            new_value_mode="add-unique",
            on_change=lambda e, r=row: (r.update(prop=e.value or ""), emit()),
        ).props(f'aria-label="{tr("Property")}"').classes("w-full")
        theme.segmented(
            {"values": tr("is one of"), "range": tr("in range")},
            row["mode"],
            lambda e, r=row: (r.update(mode=e.value), render(), emit()),
            label=tr("Rule"),
        )
        if row["mode"] == "values":
            ui.input_chips(
                value=row["values"],
                new_value_mode="add-unique",
                on_change=lambda e, r=row: (r.update(values=list(e.value)), emit()),
            ).props(f'{theme.FIELD_PROPS} aria-label="{tr("Values")}"').classes("w-full")
        else:
            with ui.row().classes("items-center gap-3 no-wrap w-full"):
                ui.number(
                    value=row["min"],
                    on_change=lambda e, r=row: (r.update(min=e.value), emit()),
                ).props(f'aria-label="{tr("from")}"').classes("bl-w-xs grow")
                ui.label(tr("to")).classes("bl-muted")
                ui.number(
                    value=row["max"],
                    on_change=lambda e, r=row: (r.update(max=e.value), emit()),
                ).props(f'aria-label="{tr("to")}"').classes("bl-w-xs grow")
        remove_button(tr("Remove rule"), lambda i=index: (rows.pop(i), render(), emit()))

    render()
