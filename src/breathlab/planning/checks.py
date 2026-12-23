"""Checks before the start (dev log R4; CONCEPT §5.1): does the plan fit the data?

From the data profile and the compiled pipeline, before any file is read for the run.
A *block* stops the start and says what to change; a *warning* can be passed with a
short reason, which the report prints (``accepted:`` of the config); a *note* only
informs. Texts are English source texts with ``{placeholders}``; the user interface
translates them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from breathlab.io.readers import CHANNELS, CHROMATOGRAM, IMS, SPECTRA
from breathlab.qc.health import SEPARATION_FLAG

Level = Literal["block", "warning", "note"]
# steps that read one kind of data (by the namespace of the step)
STEP_KINDS = {"enose.": CHANNELS, "ms.": SPECTRA, "gcms.": CHROMATOGRAM, "ims.": IMS}

WRONG_KIND = "The plan reads {kind} data, but the project has {kinds}."
FEW_PERSONS = (
    "The smaller group has {n} person(s): a test of a model needs at least two persons in "
    "each group."
)
FEWER_THAN_FOLDS = (
    "The smaller group has {n} persons but the persons are split into {k} parts: every "
    "part needs a person of each group."
)
SHARED_INDEPENDENT = (
    "{n} person(s) are on both sides of the comparison, but it is set as independent groups."
)
SEPARATES = (
    "The {what} alone separates the groups (separation {value}): the model may learn it "
    "instead of the breath."
)
UNCONFIRMED = "{n} value(s) without a published source are left at the step's default."
WHAT = {"device": "device", "date": "measurement date", "length": "recording length"}


@dataclass(frozen=True)
class Finding:
    key: str
    level: Level
    text: str  # English source text
    params: dict[str, Any] = field(default_factory=dict)
    fix: str | None = None  # key of the decision that resolves it
    accepted: str | None = None  # the user's reason for passing a warning

    @property
    def stops(self) -> bool:
        return self.level == "block" or (self.level == "warning" and self.accepted is None)


def _kinds(pipeline: Any) -> set[str]:
    return {
        kind
        for node in pipeline.walk()
        for prefix, kind in STEP_KINDS.items()
        if node.step_name.startswith(prefix)
    }


def _outer_k(pipeline: Any) -> int | None:
    for node in pipeline.walk():
        if node.step_name == "model.nested_cv" and node.params is not None:
            return int(node.params.outer_k)
    return None


def check(config: Any, found: Any) -> list[Finding]:
    """What speaks against starting this plan on these data."""
    from breathlab.pipeline import compile_pipeline

    pipeline = compile_pipeline(config.pipeline)
    accepted = dict(getattr(config, "accepted", None) or {})
    out: list[Finding] = []
    have = set(found.kinds) if found is not None else set()
    for kind in sorted(_kinds(pipeline) - have):
        out.append(
            Finding(
                f"kind:{kind}",
                "block",
                WRONG_KIND,
                {"kind": kind, "kinds": ", ".join(sorted(have)) or "none"},
                "representation",
            )
        )
    comparison = found.comparison if found is not None else None
    if comparison is not None and comparison.outcome == "binary" and _outer_k(pipeline):
        smallest = min(comparison.case_persons, comparison.control_persons)
        folds = _outer_k(pipeline)
        if smallest < 2:
            out.append(Finding("persons", "block", FEW_PERSONS, {"n": smallest}))
        elif folds is not None and smallest < folds:
            out.append(
                Finding("folds", "block", FEWER_THAN_FOLDS, {"n": smallest, "k": folds}, "outer_k")
            )
    if comparison is not None and comparison.shared_persons and comparison.design == "independent":
        out.append(
            Finding(
                "design",
                "block",
                SHARED_INDEPENDENT,
                {"n": comparison.shared_persons},
                "design",
            )
        )
    separation = (found.health or {}).get("separation") or {} if found is not None else {}
    for what, value in sorted(separation.items()):
        if value is not None and value > SEPARATION_FLAG:
            key = f"separates:{what}"
            out.append(
                Finding(
                    key,
                    "warning",
                    SEPARATES,
                    {"what": WHAT.get(what, what), "value": f"{value:.2f}"},
                    accepted=accepted.get(key),
                )
            )
    open_values = [v for v in pipeline.asked_values() if not v.confirmed]
    recorded = set(getattr(config, "decisions", None) or {})
    open_values = [v for v in open_values if f"value:{v.node}.{v.param}" not in recorded]
    if open_values:
        out.append(Finding("values", "note", UNCONFIRMED, {"n": len(open_values)}))
    return out


def accept(state: Any, key: str, reason: str, findings: list[Finding] | None = None) -> None:
    """Pass a warning with the user's reason (printed in the report). ``findings``: the
    checks as they stand; with them only a warning among them is taken (a block cannot
    be passed, and a key that names no check would be printed as a passed warning)."""
    reason = reason.strip()
    if not reason:
        raise ValueError("a reason is needed to pass a warning")
    if findings is not None and key not in {f.key for f in findings if f.level == "warning"}:
        raise ValueError(f"'{key}' is not a warning of the checks (a block cannot be passed)")
    accepted = dict(state.raw.get("accepted") or {})
    accepted[key] = reason
    state.set_value("accepted", accepted)
