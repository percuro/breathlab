"""Comparisons between the options of a decision (dev log R11): pure helpers, no NiceGUI.

One answer of a decision is the pre-specified primary analysis. Further options can be
computed as comparisons: each is a pre-specified sensitivity variant (M27) next to the
primary analysis; nothing picks the best-looking one and there is no test across them
(Steegen et al. 2016; Simonsohn et al. 2020).

The record holds what is compared (``decisions.<key>.compare``: answers as
``build.apply`` takes them). The variants are derived from it by ``sync`` whenever the
analysis is written, and are named ``cmp-...``:

- a decision that rebuilds the pipeline (representation, repeat measurements, recording
  lengths): a variant with a whole ``pipeline``, written by ``build.apply`` on a copy of
  the project with the other answer - so it differs in that answer only. When the plan
  was changed in the expert area, a rebuild would undo those changes: the comparison is
  then not built and ``notes`` says why;
- a value without a published source: a variant with one changed parameter.

The comparison of models is the further analysis "Other models" (``addons``), not a
variant: it fits the models on the same rows and compares them paired.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

from breathlab.planning.proposal import VALUE

PREFIX = "cmp-"
COMPARABLE = ("representation", "replicates", "lengths")
# choices that cannot be a comparison (own seconds need the user's numbers)
NOT_COMPARED = {"lengths": ("custom",)}
_NAME_LENGTH = 41  # SensitivityVariant.name
DESCRIPTION = "Comparison: {question} -> {option}"
R_UNANSWERED = "Answer the question first; then add comparisons."
R_EXPERT = (
    "the plan was changed in the expert area; computing another answer would undo those "
    "changes. Write a variant under More settings instead."
)


@dataclass(frozen=True)
class Note:
    """A comparison that could not be built (English source texts)."""

    key: str  # the decision
    option: str  # the answer in words
    reason: str


def offered(decision: Any) -> list[str]:
    """The options of ``decision`` that can be computed as comparisons (none while the
    decision is not answered: the primary analysis must be settled first)."""
    if decision.status != "answered":
        return []
    if decision.key.startswith(VALUE):
        return [] if decision.key.endswith(".grid") else ["value"]
    if decision.key not in COMPARABLE:
        return []
    skip = NOT_COMPARED.get(decision.key, ())
    return [key for key in decision.choices if key not in skip and key != decision.value]


def _entry(state: Any, key: str) -> dict[str, Any]:
    entry = (state.raw.get("decisions") or {}).get(key)
    return entry if isinstance(entry, dict) else {}


def compared(state: Any, key: str) -> list[Any]:
    """The answers of ``key`` computed as comparisons (from the record)."""
    found = _entry(state, key).get("compare")
    return list(found) if isinstance(found, list) else []


def is_comparison(name: Any) -> bool:
    return str(name).startswith(PREFIX)


def _slug(value: Any) -> str:
    if isinstance(value, dict):  # the parameters of the recording lengths
        if value.get("seconds") == "common":
            return "common"
        return f"{value.get('t_min') or 1}-{value.get('t_max')}s"
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(value)).strip("_") or "x"


def variant_name(key: str, value: Any, taken: set[str]) -> str:
    """``cmp-<decision>-<answer>``, cut to the length a variant name may have, unique."""
    head = key.removeprefix(VALUE).replace(".", "-") if key.startswith(VALUE) else key
    base = f"{PREFIX}{_slug(head)}-{_slug(value)}"[:_NAME_LENGTH].rstrip("-_")
    name, i = base, 2
    while name in taken:
        suffix = f"-{i}"
        name, i = base[: _NAME_LENGTH - len(suffix)] + suffix, i + 1
    return name


def _copy(state: Any) -> Any:
    """A copy of the project to build another answer on (never saved)."""
    from breathlab.planning.project import ProjectState

    scratch = ProjectState()
    scratch.path = state.path
    scratch.raw = copy.deepcopy(state.raw)
    scratch.raw.pop("sensitivity", None)
    scratch.revalidate()
    return scratch


def current(state: Any, key: str) -> Any:
    """The primary answer of ``key`` as ``build.apply`` takes it: the record (the
    recording lengths also as the project states them); None: not answered."""
    from breathlab.planning.build import _window_params

    value = _entry(state, key).get("value")
    if value is None and key == "lengths":
        return _window_params(state)
    return value


def option_label(state: Any, key: str, value: Any) -> str:
    """An answer of ``key`` in words (English source text)."""
    from breathlab.planning import analysis
    from breathlab.planning.proposal import C_LENGTHS

    if key == "representation":
        found = analysis.representations(analysis.kind_of(state)).get(str(value))
        return found[0] if found else str(value)
    if key == "replicates":
        return analysis.replicate_options().get(str(value), {}).get("label", str(value))
    if key == "lengths" and isinstance(value, dict):
        if value.get("seconds") == "common":
            return C_LENGTHS["common"]
        return f"{value.get('t_min') or 1}-{value.get('t_max')} s"
    return str(value)


def described(description: str) -> tuple[str, str] | None:
    """(question, answer) of a comparison's description, to translate them apart."""
    found = re.fullmatch(r"Comparison: (.+) -> (.+)", description or "", flags=re.S)
    return (found.group(1), found.group(2)) if found else None


def _answered(state: Any, key: str, value: Any) -> Any:
    """A copy of the project with ``key`` answered ``value``; raises ValueError."""
    from breathlab.planning import build

    scratch = _copy(state)
    build.apply(scratch, {key: value}, compare=False)
    return scratch


def _steps_of(state: Any) -> list[dict[str, Any]]:
    return state.resolved_steps()


def _decision_variants(
    state: Any, key: str, values: list[Any], question: str, taken: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Note]]:
    variants: list[dict[str, Any]] = []
    notes: dict[str, Note] = {}
    primary = current(state, key)
    try:
        if primary is None:
            raise ValueError(R_UNANSWERED)
        same = _steps_of(_answered(state, key, primary)) == _steps_of(state)
    except ValueError as exc:
        same, reason = False, str(exc)
    else:
        reason = R_EXPERT
    for value in values:
        name = variant_name(key, value, taken)
        taken.add(name)
        label = option_label(state, key, value)
        if not same:
            notes[name] = Note(key, label, reason)
            continue
        try:
            other = _answered(state, key, value)
        except ValueError as exc:
            notes[name] = Note(key, label, str(exc))
            continue
        variants.append(
            {
                "name": name,
                "description": DESCRIPTION.format(question=question, option=label),
                "pipeline": copy.deepcopy(other.raw["pipeline"]),
            }
        )
    return variants, notes


def _target(state: Any, node: str) -> str:
    from breathlab.planning.build import _parents

    parent = _parents(state).get(node)
    return node if parent is None else f"{parent}/{node}"


def _value_variants(
    state: Any, key: str, values: list[Any], taken: set[str]
) -> tuple[list[dict[str, Any]], dict[str, Note]]:
    from breathlab.planning import variants as helpers

    node, _, param = key.removeprefix(VALUE).partition(".")
    out: list[dict[str, Any]] = []
    notes: dict[str, Note] = {}
    for value in values:
        name = variant_name(key, value, taken)
        taken.add(name)
        change = helpers.Change(_target(state, node), param, value)
        problem = helpers.check(state, change)
        if problem:
            notes[name] = Note(key, str(value), problem)
            continue
        out.append(
            {
                "name": name,
                "description": DESCRIPTION.format(question=f"{node}.{param}", option=value),
                "steps": helpers.overrides([change]),
            }
        )
    return out, notes


def wanted(state: Any) -> list[tuple[str, list[Any]]]:
    """(decision key, answers to compare) from the record, in the record's order."""
    out = []
    for key, entry in (state.raw.get("decisions") or {}).items():
        values = entry.get("compare") if isinstance(entry, dict) else None
        if isinstance(values, list) and values and (key in COMPARABLE or key.startswith(VALUE)):
            out.append((key, list(values)))
    return out


def sync(state: Any) -> dict[str, Note]:
    """Write the comparison variants (``cmp-...``) from the record; the variants written
    by hand stay as they are, before them. Returns the comparisons not built (variant
    name -> note). Does not revalidate ``state``."""
    from breathlab.planning.proposal import QUESTIONS

    existing = state.raw.get("sensitivity")
    existing = [v for v in existing if isinstance(v, dict)] if isinstance(existing, list) else []
    own = [v for v in existing if not is_comparison(v.get("name"))]
    taken = {str(v.get("name")) for v in own}
    made: list[dict[str, Any]] = []
    notes: dict[str, Note] = {}
    pending = wanted(state)
    if pending and state.config is None:
        return {}
    for key, values in pending:
        if key.startswith(VALUE):
            found, problems = _value_variants(state, key, values, taken)
        else:
            found, problems = _decision_variants(state, key, values, QUESTIONS.get(key, key), taken)
        made += found
        notes.update(problems)
    if made or own:
        state.raw["sensitivity"] = own + made
    else:
        state.raw.pop("sensitivity", None)
    state.compare_notes = notes
    return notes


def drop_answer(state: Any, key: str, value: Any) -> None:
    """The primary answer is no longer also a comparison."""
    entry = _entry(state, key)
    if entry.get("compare") and value in entry["compare"]:
        entry["compare"] = [v for v in entry["compare"] if v != value]
        if not entry["compare"]:
            del entry["compare"]


def set_compare(state: Any, key: str, values: list[Any]) -> dict[str, Note]:
    """Compute ``values`` of decision ``key`` as comparisons (an empty list: none). The
    primary answer is never one of them. Returns the comparisons not built (name ->
    note); a project the change leaves with errors is restored and ValueError raised."""
    before = copy.deepcopy(state.raw)
    try:
        decisions = dict(state.raw.get("decisions") or {})
        entry = dict(decisions.get(key) or {})
        primary = entry.get("value") if key.startswith(VALUE) else current(state, key)
        if primary is None and not key.startswith(VALUE):
            raise ValueError(R_UNANSWERED)
        kept: list[Any] = []
        for value in values:
            if value != primary and value not in kept:
                kept.append(value)
        if kept:
            entry["compare"] = kept
        else:
            entry.pop("compare", None)
        decisions[key] = entry
        state.raw["decisions"] = decisions
        notes = sync(state)
        state._changed()
        if state.errors:
            raise ValueError("; ".join(str(p) for p in state.errors[:3]))
        state.compare_notes = notes
        return notes
    except Exception:
        state.raw.clear()
        state.raw.update(before)
        state._changed()
        raise
