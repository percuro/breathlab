"""The one place that writes the analysis of a project (dev log R4): the answers to the
decisions of ``planning/proposal.py`` go into the config, and each is recorded in
``decisions:`` (value, and whether it was breathlab's proposal or the user's own).

The record is the source of truth for the answers: a value without a source that was
given once is written again whenever the pipeline is rebuilt (e.g. after another model
was chosen). The screens and the command line call ``apply``; nothing else writes
``pipeline``, apart from the expert area (graph and YAML), whose edits are shown as a
deviation from the proposal.
"""

from __future__ import annotations

import copy
from typing import Any

from breathlab.planning.proposal import ALL_TIMEPOINTS, VALUE, Decision

# answers that rebuild the pipeline (``analysis.set_analysis``)
_REBUILD = ("representation", "replicates", "lengths", "signal", "model", "budget")


def _plain(value: Any) -> Any:
    """A value as the YAML of a config holds it."""
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    return value


def _record(state: Any, key: str, value: Any, by: str) -> None:
    """Record an answer; what is computed as a comparison (R11) stays recorded."""
    decisions = dict(state.raw.get("decisions") or {})
    before = decisions.get(key)
    kept = {k: v for k, v in before.items() if k == "compare"} if isinstance(before, dict) else {}
    decisions[key] = {"value": _plain(value), "by": by, **kept}
    state.raw["decisions"] = decisions


def recorded(state: Any) -> dict[str, Any]:
    """Recorded answers by key."""
    decisions = state.raw.get("decisions") or {}
    return {
        key: entry.get("value")
        for key, entry in decisions.items()
        if isinstance(entry, dict) and "value" in entry
    }


def _window_params(state: Any) -> dict[str, Any] | None:
    """The answer about recording lengths as the project holds it (curve / features)."""
    for step in (state.raw.get("pipeline") or {}).get("steps") or []:
        if isinstance(step, dict) and step.get("id") in ("curve", "features"):
            params = {
                k: v
                for k, v in (step.get("params") or {}).items()
                if k in ("seconds", "t_min", "t_max")
            }
            if params:
                return params
    return None


def _rebuild(state: Any, answers: dict[str, Any]) -> None:
    from breathlab.planning.addons import raw_ratio_step
    from breathlab.planning.analysis import (
        current_plan,
        current_replicates,
        kind_of,
        primary_model,
        representations,
        set_analysis,
    )

    choice, quick = current_plan(state)
    choice = answers.get("representation") or choice or next(iter(representations(kind_of(state))))
    if "budget" in answers:
        quick = answers["budget"] == "quick"
    lengths = answers.get("lengths")
    curve = lengths if isinstance(lengths, dict) else _window_params(state)
    signal = answers.get("signal") or ((raw_ratio_step(state) or {}).get("params") or {}).get(
        "signal"
    )
    set_analysis(
        state,
        choice,
        quick=quick,
        curve=curve,
        replicates=answers.get("replicates") or current_replicates(state),
        signal=signal,
        model=answers.get("model") or primary_model(state),
    )


def _set_design(state: Any, design: str) -> None:
    from breathlab.planning.comparison import headline_contrast

    head = headline_contrast(state.raw)
    if head is None:
        return
    contrasts = [
        {**c, "design": design} if c is head else c for c in state.raw.get("contrasts") or []
    ]
    state.set_value("contrasts", contrasts)


def _set_timepoints(state: Any, value: str, decisions: dict[str, Decision]) -> None:
    from breathlab.planning.comparison import set_timepoints

    choices = decisions["timepoints"].choices if "timepoints" in decisions else {}
    every = [tp for tp in choices if tp != ALL_TIMEPOINTS]
    set_timepoints(state, every if value == ALL_TIMEPOINTS else [value])


def _parents(state: Any) -> dict[str, str | None]:
    """Node id -> id of the block it sits in (None: top level) of the compiled pipeline."""
    from breathlab.pipeline import compile_pipeline

    out: dict[str, str | None] = {}
    for node in compile_pipeline(state.config.pipeline).nodes:
        out[node.id] = None
        for child in node.children:
            out[child.id] = node.id
    return out


def set_param(state: Any, node: str, param: str, value: Any) -> None:
    """One parameter of a step of the pipeline, as an override of the project."""
    from breathlab.planning.project import override_entry

    parent = _parents(state).get(node)
    steps = state.raw.setdefault("pipeline", {}).setdefault("steps", [])
    entry = (
        override_entry(steps, node, None, create=True)
        if parent is None
        else override_entry(steps, parent, node, create=True)
    )
    assert entry is not None
    entry.setdefault("params", {})[param] = value
    state._changed()


def _set_value(state: Any, key: str, value: Any) -> None:
    node, _, param = key.removeprefix(VALUE).partition(".")
    if param == "grid" and value == "step":  # the step's own grid, accepted as such
        return
    set_param(state, node, param, value)


def apply(
    state: Any,
    answers: dict[str, Any],
    decisions: list[Decision] | None = None,
    *,
    compare: bool = True,
) -> None:
    """Write ``answers`` (decision key -> value) into the project and record them.
    ``decisions``: the proposal they answer (to record whether an answer was the
    proposal); without it every answer counts as the user's own. A value the step
    refuses raises ValueError; the project is then left as it was. ``compare``: write
    the comparisons of the record again (``planning.compare``, R11); off for the copies
    the comparisons are built on."""
    from breathlab.planning import addons, settings
    from breathlab.planning import compare as comparisons

    by_key = {d.key: d for d in decisions or []}
    before = copy.deepcopy(state.raw)
    try:
        if any(key in answers for key in _REBUILD) or not state.raw.get("pipeline"):
            _rebuild(state, answers)
        if "design" in answers:
            _set_design(state, answers["design"])
        if "timepoints" in answers:
            _set_timepoints(state, answers["timepoints"], by_key)
        if "outer_k" in answers:
            settings.write(state, {"cv.outer_k": answers["outer_k"]})
        if "extras" in answers:
            chosen = answers["extras"] or {}
            chosen = chosen if isinstance(chosen, dict) else {key: {} for key in chosen}
            addons.apply(state, chosen, addons.facts_of(state.config), check=False)
        for key, value in answers.items():
            proposal = by_key[key].proposal if key in by_key else None
            by = "proposal" if proposal is not None and proposal == value else "user"
            _record(state, key, value, by)
        # the values without a source, from the record (also the ones given before a
        # rebuild of the pipeline)
        present = _parents(state)  # a value of a step that is no longer used stays recorded
        for key, value in recorded(state).items():
            node = key.removeprefix(VALUE).partition(".")[0]
            if key.startswith(VALUE) and value is not None and node in present:
                _set_value(state, key, value)
        state._changed()
        if state.errors:
            raise ValueError("; ".join(str(p) for p in state.errors[:3]))
        if compare:
            for key, value in answers.items():  # the primary answer is no comparison
                comparisons.drop_answer(state, key, _plain(value))
            refresh(state, comparisons)
    except Exception:
        state.raw.clear()
        state.raw.update(before)
        state._changed()
        raise


def accept_proposals(state: Any, decisions: list[Decision]) -> list[str]:
    """Take every proposal that is not answered yet; returns their keys."""
    answers = {d.key: d.proposal for d in decisions if d.status == "proposed"}
    if answers:
        apply(state, answers, decisions)
    return list(answers)


def refresh(state: Any, comparisons: Any = None) -> dict[str, Any]:
    """Write the comparison variants again from the record (R11; e.g. before the start,
    after other settings changed the primary analysis); revalidates only on a change.
    Returns the comparisons not built (variant name -> ``compare.Note``)."""
    if comparisons is None:
        from breathlab.planning import compare as comparisons

    before = copy.deepcopy(state.raw.get("sensitivity"))
    notes = comparisons.sync(state)
    if state.raw.get("sensitivity") != before:
        state._changed()
        if state.errors:
            raise ValueError("; ".join(str(p) for p in state.errors[:3]))
    state.compare_notes = notes
    return notes
