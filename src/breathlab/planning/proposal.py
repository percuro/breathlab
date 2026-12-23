"""The proposal of an analysis (dev log R4): what an analysis of a project's data needs
to settle, in a fixed order, each as a decision with a status.

- *proposed*: breathlab suggests a value and says why: from the data (the profile) or
  with evidence (keys of the reference register). Never a value
  without a source and never a guess.
- *asked*: the data cannot tell and no source decides it; the user answers.
- *answered*: the project states it (the decision record ``decisions:`` of the config,
  or the config itself where it holds the answer).
- *optional*: may be added (further analyses that fit the data); nothing is needed.

``planning/build.py`` writes the answers into the project. Texts are English source
texts (the constants below; ``{placeholders}`` filled from ``Decision.params``); the
user interface translates them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

Status = Literal["proposed", "asked", "answered", "optional"]
VALUE = "value:"  # key prefix of a value without a source (``asked_values``)
ALL_TIMEPOINTS = "__all__"
DEFAULT_FOLDS = 5  # molinaro2005

# --- texts: Q_ questions, R_ reasons, C_ choices, H_ hints ---------------------------------
Q_REPRESENTATION = "How should the data be used?"
Q_DESIGN = "How do the persons relate to the groups?"
Q_TIMEPOINTS = "Which timepoints are compared?"
Q_REPLICATES = "How are repeat measurements of one occasion used?"
Q_LENGTHS = "The recordings differ in length. Which seconds are used?"
Q_SIGNAL = "The files hold raw sensor values. What are they?"
Q_MODEL = "Which model is the pre-specified primary model?"
Q_FOLDS = "Into how many parts are the persons split for testing?"
Q_BUDGET = "How thorough?"
Q_EXTRAS = "Further analyses that fit these data"
QUESTIONS = {  # the decisions whose options can be compared (planning/compare.py)
    "representation": Q_REPRESENTATION,
    "replicates": Q_REPLICATES,
    "lengths": Q_LENGTHS,
}
R_ONLY = "The only representation of this kind of data."
R_IN_FOLD = (
    "The feature filter is fitted inside the training folds: preprocessing fitted on all "
    "measurements before the cross-validation can bias its estimate."
)
R_ENOSE = "Both are used for electronic noses; no source shows one to be better."
R_SHARED = (
    "{n} person(s) are on both sides of the comparison: their measurements are not "
    "independent. The files do not tell which within-person design it is."
)
R_INDEPENDENT = "No person is on both sides of the comparison."
R_TIMEPOINTS = (
    "Measurements at different timepoints answer different questions; mixing them changes "
    "what is compared."
)
R_REPLICATES = (
    "Repeats of one occasion are not independent: all of them train the model and every "
    "occasion counts once in the results."
)
R_LENGTHS = (
    "Recording lengths found (seconds: files): {counts}. Features are comparable only over "
    "the same seconds; which part matters is a question of the measurement protocol."
)
R_REMEMBERED = "As answered in your last project with files of this format."
R_SIGNAL = "The files do not say whether they hold resistances or conductances."
R_MODEL = (
    "Penalised regression is as accurate as machine learning in comparisons at low risk of "
    "bias, and machine-learning models need more data. Other models can be added as "
    "comparisons; they never replace the primary model."
)
R_FOLDS = "In small studies with many features 5- and 10-fold cross-validation estimate best."
R_FEW_PERSONS = (
    "The smaller group has {n} persons: every test fold needs a person of each group, so "
    "there can be no more folds than that."
)
R_EXTRAS = "Each adds tables to the report; none replaces the primary analysis."
H_VALUE = "If you leave it, the step uses {value}: {basis}."
GRID = "its own tuning grid"
C_ALL_TIMEPOINTS = "All timepoints together"
C_WITHIN = {
    "paired": "Paired: each person once under each condition",
    "repeated": "Repeated: each person at several time points",
    "crossover": "Crossover: each person under each condition, in periods",
}
C_INDEPENDENT = {"independent": "Independent: every person is in one group"}
C_LENGTHS = {
    "common": "The seconds every recording has",
    "typical": "The most common length; shorter recordings are left out",
    "custom": "Seconds I choose; shorter recordings are left out",
}
C_MODEL = {"enet": "Elastic net (penalised regression)", "rf": "Random forest"}
C_BUDGET = {
    "quick": "Quick check: minutes, rough numbers, to test that everything is set up",
    "full": "Full analysis: can take hours; for results you report",
}


@dataclass(frozen=True)
class Decision:
    key: str
    question: str
    status: Status
    choices: dict[str, str] = field(default_factory=dict)  # value -> label ({}: free)
    value: Any = None  # the answer in the project (answered) or the proposal (proposed)
    proposal: Any = None  # what breathlab would take (also when answered differently)
    reason: str = ""
    evidence: tuple[str, ...] = ()
    hint: str = ""  # orientation for an asked value (never preselected)
    params: dict[str, Any] = field(default_factory=dict)  # placeholders of reason / hint
    # further answers computed as comparisons (R11; ``planning/compare.py``), as choices
    compare: tuple[Any, ...] = ()
    # a proposal that is not taken while the project holds something else (the model of
    # its template): what a run would use now. The user takes the proposal or chooses.
    held: Any = None

    @property
    def open(self) -> bool:
        """The analysis cannot start before the user answers: an asked decision, or a
        proposal that a run would not follow (``held``)."""
        return self.status == "asked" or (self.status == "proposed" and self.held is not None)


def _record(state: Any) -> dict[str, Any]:
    decisions = (state.raw or {}).get("decisions") or {}
    return decisions if isinstance(decisions, dict) else {}


def _recorded(state: Any, key: str) -> Any:
    entry = _record(state).get(key)
    return entry.get("value") if isinstance(entry, dict) else None


def _compared(state: Any, key: str) -> tuple[Any, ...]:
    entry = _record(state).get(key)
    found = entry.get("compare") if isinstance(entry, dict) else None
    return tuple(found) if isinstance(found, list) else ()


def _held(state: Any, key: str, current: Any, proposal: Any) -> Any:
    """The answer the project itself states: ``current`` when the record names the
    decision, or when it differs from the proposal (a project made before the record, or
    edited in the expert area or the YAML; the defaults are the proposals, so another
    value was written by someone). Such a value is what a run uses, so it is never shown
    as the proposal and "take all proposals" never overwrites it."""
    if current is None:
        return None
    if _recorded(state, key) or (proposal is not None and current != proposal):
        return current
    return None


def _decide(
    state: Any,
    key: str,
    question: str,
    proposal: Any,
    *,
    choices: dict[str, str] | None = None,
    reason: str = "",
    evidence: tuple[str, ...] = (),
    answered: Any = None,
    params: dict[str, Any] | None = None,
) -> Decision:
    """A decision with a proposal: answered when the record or the project holds it."""
    value = answered if answered is not None else _recorded(state, key)
    status: Status = "answered"
    if value is None:
        status = "proposed" if proposal is not None else "asked"
        value = proposal
    return Decision(
        key,
        question,
        status,
        choices or {},
        value,
        proposal,
        reason,
        evidence,
        "",
        params or {},
        _compared(state, key),
    )


# --- the decisions ----------------------------------------------------------------------
def _representation(state: Any) -> Decision | None:
    from breathlab.io.readers import SPECTRA
    from breathlab.planning.analysis import current_plan, kind_of, representations

    kind = kind_of(state)
    options = representations(kind)
    if not options:
        return None
    choices = {key: label for key, (label, _templates) in options.items()}
    current = current_plan(state)[0]
    if len(options) == 1:
        only = next(iter(options))
        return _decide(
            state, "representation", Q_REPRESENTATION, only,
            choices=choices, reason=R_ONLY,
            answered=_held(state, "representation", current, only),
        )  # fmt: skip
    if kind == SPECTRA:
        return _decide(
            state, "representation", Q_REPRESENTATION, "ms",
            choices=choices, reason=R_IN_FOLD, evidence=("moscovich2022",),
            answered=_held(state, "representation", current, "ms"),
        )  # fmt: skip
    return _decide(  # eNose: curves or summary features - no source favours one
        state, "representation", Q_REPRESENTATION, None,
        choices=choices, reason=R_ENOSE, evidence=("yan2015",),
        answered=_held(state, "representation", current, None),
    )  # fmt: skip


def _design(state: Any, found: Any) -> Decision | None:
    comparison = found.comparison if found is not None else None
    if comparison is None:
        return None
    if comparison.shared_persons:
        stated = comparison.design if _recorded(state, "design") else None
        if comparison.design in C_WITHIN:
            stated = comparison.design
        return _decide(
            state, "design", Q_DESIGN, None,
            choices=dict(C_WITHIN), reason=R_SHARED, evidence=("lazic2010",),
            answered=stated, params={"n": comparison.shared_persons},
        )  # fmt: skip
    return _decide(
        state, "design", Q_DESIGN, "independent",
        choices={**C_INDEPENDENT, **C_WITHIN}, reason=R_INDEPENDENT,
        answered=_held(state, "design", comparison.design, "independent"),
    )  # fmt: skip


def _timepoints(state: Any, found: Any) -> Decision | None:
    from breathlab.planning.comparison import chosen_timepoints

    comparison = found.comparison if found is not None else None
    if comparison is None or len(comparison.timepoints) <= 1:
        return None
    choices = {tp: tp for tp in comparison.timepoints}
    choices[ALL_TIMEPOINTS] = C_ALL_TIMEPOINTS
    chosen = chosen_timepoints(state.raw)
    answered = None
    if chosen is not None:
        answered = chosen[0] if len(chosen) == 1 else ALL_TIMEPOINTS
    return _decide(
        state, "timepoints", Q_TIMEPOINTS, None,
        choices=choices, reason=R_TIMEPOINTS, answered=answered,
    )  # fmt: skip


def _replicates(state: Any, found: Any) -> Decision | None:
    from breathlab.planning.analysis import current_replicates, replicate_options

    if found is None or not found.repeats:
        return None
    choices = {key: option["label"] for key, option in replicate_options().items()}
    return _decide(
        state, "replicates", Q_REPLICATES, "occasion",
        choices=choices, reason=R_REPLICATES, evidence=("lazic2010",),
        answered=_held(state, "replicates", current_replicates(state), "occasion"),
    )  # fmt: skip


def length_choice(params: Any, counts: dict[int, int]) -> str | None:
    """Which answer about recording lengths the curve parameters are (``common``,
    ``typical``, ``custom``); the record holds the parameters, the page shows the choice."""
    from breathlab.planning.analysis import curve_params

    if not isinstance(params, dict) or not params.get("seconds"):
        return None
    if params["seconds"] == "common":
        return "common"
    typical = curve_params("typical", counts) if len(counts) > 1 else {}
    if params.get("t_min") in (None, 1) and params.get("t_max") == typical.get("t_max"):
        return "typical" if "t_min" not in params else "custom"
    return "custom"


def _lengths(state: Any, lengths: dict[str, Any] | None) -> Decision | None:
    from breathlab.preflight import length_question_open, length_steps

    counts = (lengths or {}).get("all") or {}
    if len(counts) <= 1 or state.config is None:
        return None
    answered = None
    if _recorded(state, "lengths") is not None or not length_question_open(state.config):
        # the record holds the curve parameters (a dict): shown as the choice they are
        recorded = _recorded(state, "lengths")
        steps = length_steps(state.config)
        params = recorded if isinstance(recorded, dict) else (steps[0].params if steps else None)
        answered = length_choice(params, counts) or "custom"
    shown = ", ".join(f"{sec} s: {n}" for sec, n in sorted(counts.items()))
    decision = _decide(
        state, "lengths", Q_LENGTHS, None,
        choices=dict(C_LENGTHS), reason=R_LENGTHS, answered=answered, params={"counts": shown},
    )  # fmt: skip
    # the record holds the curve parameters of a comparison: shown as the choice they are
    compare = tuple(length_choice(c, counts) or "custom" for c in decision.compare)
    return replace(decision, compare=compare)


def _signal(state: Any) -> Decision | None:
    from breathlab.planning.addons import (
        RAW_CHOICES,
        raw_sources,
        remembered_signal,
        stated_signal,
    )

    if state.config is None or not raw_sources(state.config):
        return None
    remembered = remembered_signal(state)
    return _decide(
        state, "signal", Q_SIGNAL, remembered,
        choices=dict(RAW_CHOICES), reason=R_REMEMBERED if remembered else R_SIGNAL,
        answered=_held(state, "signal", stated_signal(state), remembered),
    )  # fmt: skip


def _model(state: Any) -> Decision:
    from breathlab.planning.analysis import NEW_PROJECT_MODEL, primary_model

    current = primary_model(state)
    decision = _decide(
        state, "model", Q_MODEL, NEW_PROJECT_MODEL,
        choices=dict(C_MODEL), reason=R_MODEL,
        evidence=("christodoulou2019", "vanderploeg2014", "zou2005", "varma2006"),
        answered=current if _recorded(state, "model") else None,
    )  # fmt: skip
    if decision.status == "proposed" and current != decision.proposal:
        # the model of a template is no statement of the project (a new project starts
        # with its template's random forest, dev log U12 / R5), and an existing project
        # keeps its model unless the user says so: neither is decided silently, so the
        # proposal has to be taken or another model chosen before the start
        return replace(decision, held=current)
    return decision


def _budget(state: Any) -> Decision:
    from breathlab.planning.analysis import current_plan

    answered = None
    if _recorded(state, "budget"):
        answered = "quick" if current_plan(state)[1] else "full"
    return _decide(state, "budget", Q_BUDGET, None, choices=dict(C_BUDGET), answered=answered)


def smallest_class(found: Any) -> int | None:
    """Persons in the smaller side of the main comparison (None: no comparison)."""
    comparison = found.comparison if found is not None else None
    if comparison is None or comparison.outcome != "binary":
        return None
    return min(comparison.case_persons, comparison.control_persons)


def _folds(state: Any, found: Any) -> Decision | None:
    from breathlab.planning import settings

    if "cv" not in state.step_ids():
        return None
    smallest = smallest_class(found)
    proposal, reason, params = DEFAULT_FOLDS, R_FOLDS, {}
    if smallest is not None and 2 <= smallest < DEFAULT_FOLDS:
        proposal, reason, params = smallest, R_FEW_PERSONS, {"n": smallest}
    answered = None
    if _recorded(state, "outer_k") or _stated(state, "model.nested_cv", "outer_k"):
        # the record, or a template that states it (the quick check takes fewer folds)
        answered = settings.value(state, settings.BY_KEY["cv.outer_k"])
    return _decide(
        state, "outer_k", Q_FOLDS, proposal,
        reason=reason, evidence=("molinaro2005",), answered=answered, params=params,
    )  # fmt: skip


def _stated(state: Any, step: str, param: str) -> bool:
    """The config states ``param`` of a step of type ``step`` (a template or an
    override), so the step's default is not in use."""
    from breathlab.pipeline import compile_pipeline

    return any(
        node.step_name == step and node.params is not None and param in node.params.model_fields_set
        for node in compile_pipeline(state.config.pipeline).walk()
    )


def _values(state: Any) -> list[Decision]:
    """Values in use that no published source gives: the user's to give."""
    from breathlab.pipeline import compile_pipeline

    config = state.config
    if config is None:
        return []
    out = []
    for asked in compile_pipeline(config.pipeline).asked_values():
        key = f"{VALUE}{asked.node}.{asked.param}"
        shown = GRID if asked.param == "grid" else asked.value
        answered = asked.value if asked.confirmed else _recorded(state, key)
        out.append(
            Decision(
                key,
                f"{asked.step}: {asked.param}",
                "answered" if answered is not None else "asked",
                value=answered,
                proposal=None,
                reason=asked.basis.note,
                evidence=tuple(e if isinstance(e, str) else e.key for e in asked.basis.evidence),
                hint=H_VALUE,
                params={"value": shown, "basis": asked.basis.text(), "default": asked.value},
                compare=_compared(state, key),
            )
        )
    return out


def _extras(state: Any, found: Any) -> Decision | None:
    from breathlab.planning import addons

    if state.config is None:
        return None
    fitting = addons.all_that_apply(addons.facts_of(state.config, found))
    if not fitting:
        return None
    choices = {key: addons.BY_KEY[key].label for key in fitting}
    chosen = list(addons.current(state))
    return Decision(
        "extras",
        Q_EXTRAS,
        "answered" if chosen else "optional",
        choices,
        value=chosen or None,
        reason=R_EXTRAS,
    )


def propose(state: Any, found: Any = None, lengths: dict[str, Any] | None = None) -> list[Decision]:
    """The decisions of an analysis of the project, in the order a user settles them.
    ``found``: the data profile (``breathlab.profile``); ``lengths``: the recording
    lengths (``preprocess.steps.recording_lengths``) when they were read."""
    if state.config is None:
        return []
    decisions = [
        _representation(state),
        _design(state, found),
        _timepoints(state, found),
        _replicates(state, found),
        _lengths(state, lengths),
        _signal(state),
        _model(state),
        _folds(state, found),
        _budget(state),
        *_values(state),
        _extras(state, found),
    ]
    return [d for d in decisions if d is not None]
