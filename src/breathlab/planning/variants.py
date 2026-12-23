"""Sensitivity variants in the guided path (dev log U14 A): pure helpers, no NiceGUI.

A variant (``sensitivity:``, dev log M27) is a name, a reason and step overrides. Here
a variant is written as a list of *changes*: a new value of one parameter of one step of
the current plan, or leaving a step out. A step inside a block (the model inside the CV
block) is addressed as ``<block>/<child>``. Each value is checked on its one field by the
step's own parameter model, so nothing the step refuses is written; whole variants are
checked with the config (``sensitivity.check_variants``).
"""

from __future__ import annotations

import re
import types
import typing
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

from pydantic import ValidationError

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,40}$")  # SensitivityVariant.name
_CHOICE = re.compile(r"^\^\(([^()]+)\)\$$")  # a pattern "^(a|b)$", as in ui/forms.py


def choices(field: Any) -> list[str] | None:
    """The allowed values of a choice field (Literal or a pattern of alternatives)."""
    for meta in field.metadata:
        pattern = getattr(meta, "pattern", None)
        if isinstance(pattern, str) and (m := _CHOICE.match(pattern)):
            return m.group(1).split("|")
    if typing.get_origin(field.annotation) is typing.Literal:
        return [str(a) for a in typing.get_args(field.annotation)]
    return None


def _base_type(annotation: Any) -> Any:
    """The type without None (an optional field)."""
    if typing.get_origin(annotation) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return args[0] if len(args) == 1 else annotation
    return annotation


@dataclass(frozen=True)
class Change:
    """One change of a variant: ``param = value`` of step ``target``, or ``remove``."""

    target: str  # "<id>" or "<block id>/<child id>"
    param: str | None = None
    value: Any = None
    remove: bool = False


def _split(target: str) -> tuple[str, str | None]:
    block, _, child = target.partition("/")
    return block, (child or None)


def _steps(state: Any) -> list[dict[str, Any]]:
    return list(state.resolved_steps())


def find_step(state: Any, target: str) -> dict[str, Any] | None:
    """The resolved step (or child step) ``target`` of the current plan."""
    block, child = _split(target)
    top = next((s for s in _steps(state) if s.get("id") == block), None)
    if top is None or child is None:
        return top
    return next((c for c in top.get("steps") or [] if c.get("id") == child), None)


def _params_model(step: dict[str, Any]) -> Any:
    from breathlab.pipeline.registry import get_step

    try:
        return get_step(str(step.get("step"))).Params
    except KeyError:
        return None


def scalar_kind(field: Any) -> str | None:
    """choice | bool | int | float | str for a field a variant can change, else None
    (lists, tables, files and nested values are left to the YAML)."""
    if choices(field):
        return "choice"
    base = _base_type(field.annotation)
    if isinstance(base, type) and issubclass(base, PurePath):
        return None
    if typing.get_origin(base) is not None:
        return None
    for kind, cls in (("bool", bool), ("int", int), ("float", float), ("str", str)):
        if base is cls:
            return kind
    return None


def parameters(state: Any, target: str) -> dict[str, Any]:
    """The parameters of ``target`` a variant can change: name -> pydantic field."""
    step = find_step(state, target)
    model = _params_model(step) if step is not None else None
    if model is None:
        return {}
    return {
        name: field
        for name, field in model.model_fields.items()
        if name != "seed" and scalar_kind(field) is not None
    }


def targets(state: Any) -> dict[str, str]:
    """Steps of the current plan a variant can change or leave out: key -> label."""
    out: dict[str, str] = {}
    for step in _steps(state):
        sid, kind = str(step.get("id")), str(step.get("step"))
        if not kind.startswith(("ingest.", "report.")):
            out[sid] = f"{sid} ({kind})"
        for child in step.get("steps") or []:
            out[f"{sid}/{child.get('id')}"] = f"{sid} / {child.get('id')} ({child.get('step')})"
    return out


def current_value(state: Any, target: str, param: str) -> Any:
    """The value the primary analysis uses (own value or template, else the default)."""
    step = find_step(state, target) or {}
    params = step.get("params") or {}
    if param in params:
        return params[param]
    field = parameters(state, target).get(param)
    if field is None or field.is_required():
        return None
    return field.get_default(call_default_factory=True)


def check(state: Any, change: Change) -> str | None:
    """None when the change can be written, else the reason (plain words)."""
    step = find_step(state, change.target)
    if step is None:
        return f"'{change.target}' is not a step of the current plan"
    if change.remove:
        return None
    if change.param is None or change.param not in parameters(state, change.target):
        return f"'{change.param}' is not a parameter a variant can change"
    model = _params_model(step)
    try:  # this field only: other required fields of the step may be set elsewhere
        model.__pydantic_validator__.validate_assignment(
            model.model_construct(), change.param, change.value
        )
    except ValidationError as exc:
        return "; ".join(e["msg"] for e in exc.errors())
    if change.value == current_value(state, change.target, change.param):
        return "the same value as in the primary analysis"
    return None


def overrides(changes: list[Change]) -> list[dict[str, Any]]:
    """The step overrides of a variant (merge rules of ``pipeline.steps``)."""
    out: list[dict[str, Any]] = []

    def entry(items: list[dict[str, Any]], sid: str) -> dict[str, Any]:
        found = next((i for i in items if i["id"] == sid), None)
        if found is None:
            found = {"id": sid}
            items.append(found)
        return found

    for change in changes:
        block, child = _split(change.target)
        top = entry(out, block)
        item = top if child is None else entry(top.setdefault("steps", []), child)
        if change.remove:
            item.clear()
            item.update({"id": child or block, "remove": True})
        else:
            item.setdefault("params", {})[change.param] = change.value
    return out


def changes_of(variant: dict[str, Any]) -> list[Change]:
    """The changes a variant's overrides describe (the inverse of ``overrides``)."""
    out: list[Change] = []

    def walk(items: list[dict[str, Any]], prefix: str) -> None:
        for item in items or []:
            target = f"{prefix}{item.get('id')}"
            if item.get("remove"):
                out.append(Change(target, remove=True))
                continue
            for param, value in (item.get("params") or {}).items():
                out.append(Change(target, param, value))
            if not prefix:
                walk(item.get("steps") or [], f"{target}/")

    walk(variant.get("steps") or [], "")
    return out


def describe(change: Change) -> str:
    """One change in plain words (English source text; parameter names stay as they are)."""
    if change.remove:
        return f"leave out {change.target}"
    return f"{change.target}: {change.param} = {change.value}"


def variants(state: Any) -> list[dict[str, Any]]:
    """The variants written in the project (``sensitivity:``)."""
    found = state.raw.get("sensitivity")
    return [v for v in found if isinstance(v, dict)] if isinstance(found, list) else []


def write_variant(
    state: Any,
    name: str,
    description: str,
    changes: list[Change],
    replaces: str | None = None,
) -> None:
    """Add (or replace ``replaces``) a variant; raises ValueError with the reason when the
    name is not valid or taken, there is no change, or a change is refused."""
    name = name.strip()
    if not NAME.match(name):
        raise ValueError(
            "the name may hold letters, digits, '_' and '-' (up to 41 characters, "
            "starting with a letter or digit)"
        )
    if name.startswith("cmp-"):  # planning.compare.PREFIX: written from the plan's answers
        raise ValueError("names starting with 'cmp-' are kept for the comparisons of the plan")
    existing = variants(state)
    if any(v.get("name") == name for v in existing if v.get("name") != replaces):
        raise ValueError(f"a variant named '{name}' exists already")
    if not changes:
        raise ValueError("a variant needs at least one change")
    for change in changes:
        problem = check(state, change)
        if problem:
            raise ValueError(f"{describe(change)}: {problem}")
    entry: dict[str, Any] = {"name": name}
    if description.strip():
        entry["description"] = description.strip()
    entry["steps"] = overrides(changes)
    kept = [v for v in existing if v.get("name") != replaces]
    position = next((i for i, v in enumerate(existing) if v.get("name") == replaces), None)
    if position is None:
        kept.append(entry)
    else:
        kept.insert(position, entry)
    state.set_value("sensitivity", kept)


def remove_variant(state: Any, name: str) -> None:
    state.set_value("sensitivity", [v for v in variants(state) if v.get("name") != name])
