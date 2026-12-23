"""The analysis journey: four stages, the expert area, the cards of the Data screen and
their state (dev log R5).

The rail shows *Data · Plan · Run · Results* and, set apart, the *Expert area*. Old
addresses (the former "Check & start" and its "More options" pages) lead to their new
place (``REDIRECTS``).

Pure logic (no NiceGUI) so it can be tested directly. The navigation rail, the cards and
the Checks panel in ``ui/app.py`` / ``ui/start.py`` render what these functions return.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

StageState = Literal["todo", "attention", "running", "done"]
CardState = Literal["open", "attention", "ready"]


@dataclass(frozen=True)
class Tab:
    path: str
    label: str  # English source text, translated when rendered


@dataclass(frozen=True)
class Stage:
    key: str
    label: str
    icon: str
    question: str  # the one question this stage answers (shown as lead)
    tabs: tuple[Tab, ...]

    @property
    def path(self) -> str:
        return self.tabs[0].path


@dataclass(frozen=True)
class Card:
    """One card of "Check & start"; ``tabs`` are its "More options" pages."""

    key: str  # also the config area of its checks: data | question | plan
    label: str
    purpose: str
    tabs: tuple[Tab, ...]

    @property
    def path(self) -> str:
        """The check page with this card opened."""
        return f"/check/{self.key}"


STAGES: tuple[Stage, ...] = (
    Stage(
        "data", "Data", "folder_special", "Did breathlab understand your data?", (Tab("/", "Data"),)
    ),
    Stage("plan", "Plan", "fact_check", "Is this the right analysis?", (Tab("/plan", "Plan"),)),
    Stage("run", "Run", "play_circle", "What is running, and what has run?", (Tab("/run", "Run"),)),
    Stage(
        "results",
        "Results",
        "insights",
        "What did we find, and how sure are we?",
        (Tab("/results", "Results"),),
    ),
)
EXPERT = Stage(
    "expert",
    "Expert area",
    "tune",
    "The same analysis as steps, graph and YAML. Changes here are deviations from the "
    "proposal; the report names the decisions of the plan.",
    (
        Tab("/expert", "Steps and graph"),
        Tab("/expert/sources", "Sources"),
        Tab("/expert/comparisons", "Comparisons"),
        Tab("/expert/signals", "Signals"),
        Tab("/expert/yaml", "YAML"),
    ),
)
NEW_ANALYSIS = "/new"  # the start page while a project is open (stage Data)

CARDS: tuple[Card, ...] = (
    Card("data", "Files", "What breathlab reads from the files and their names", ()),
    Card("question", "Comparison", "Which groups are compared", ()),
)

# former addresses -> their place now
REDIRECTS = {
    "/check": "/plan",
    "/check/data": "/",
    "/check/question": "/",
    "/check/plan": "/plan",
    "/check/extra": "/plan",
    "/data": "/",
    "/names": "/",
    "/question": "/",
    "/files": "/expert/sources",
    "/cohorts": "/expert/comparisons",
    "/review": "/expert/signals",
    "/project": "/expert/yaml",
    "/pipeline": "/expert",
    "/runs": "/run",
}


def stage_by_key(key: str) -> Stage:
    return next(s for s in (*STAGES, EXPERT) if s.key == key)


def stage_of_path(path: str) -> Stage | None:
    """The stage a page belongs to (the expert area counts as a stage here)."""
    if path == NEW_ANALYSIS:
        return stage_by_key("data")
    for stage in (*STAGES, EXPERT):
        if any(tab.path == path for tab in stage.tabs):
            return stage
    return None


# Which config section a problem belongs to (problem.path starts with the prefix).
_SECTION_AREA = (
    ("pipeline", "plan"),
    ("contrasts", "question"),
    ("cohorts", "question"),
    ("questions", "question"),
    ("tables", "question"),
    ("manual", "question"),
    ("unassigned", "question"),
    ("measurement_id", "data"),
    ("sources", "data"),
    ("fields", "data"),
    ("resolve", "data"),
    ("read", "data"),
    ("output", "project"),
    ("project", "project"),
    ("use", "project"),
)


def area_of_problem(problem: Any) -> str:
    """project | data | question | plan: where a check is fixed."""
    path = str(getattr(problem, "path", "") or "")
    if path.startswith("sensitivity"):  # "sensitivity (<variant>): ..." (U14 A)
        return "plan"
    if path.startswith("pipeline") and path.endswith(".params.contrast"):
        return "question"  # the analysis has no comparison yet: choose the groups
    for prefix, area in _SECTION_AREA:
        if path == prefix or path.startswith((prefix + ".", prefix + "[")):
            return area
    return "project"


def area_path(area: str) -> str:
    """Where a check of ``area`` is fixed: the Data screen, the Plan, or the YAML."""
    return {"data": "/", "question": "/", "plan": "/plan"}.get(area, "/expert/yaml")


def area_label(area: str) -> str:
    return {"data": "Data", "question": "Data", "plan": "Plan"}.get(area, "YAML")


def card_states(state: Any, facts: dict[str, Any] | None = None) -> dict[str, CardState]:
    """Readiness of the cards of the Data screen from the project and what was read
    from the files (``facts``: ``occasions`` - persons in folders the occasions cannot
    tell apart)."""
    facts = facts or {}
    blocked = {area_of_problem(p) for p in getattr(state, "errors", [])}
    raw = getattr(state, "raw", {}) or {}
    loaded = getattr(state, "loaded", None)
    config = loaded.config if loaded is not None else None
    sources = list(config.sources) if config is not None else []
    tables = raw.get("feature_tables") or []
    ready = {
        "data": (bool(sources) and all(s.layouts or getattr(s, "names", None) for s in sources))
        or (not sources and bool(tables) and all(_table_confirmed(t) for t in tables)),
        "question": bool(raw.get("contrasts")) and not facts.get("occasions"),
    }
    return {
        key: "attention" if key in blocked else ("ready" if done else "open")
        for key, done in ready.items()
    }


def _table_confirmed(entry: Any) -> bool:
    from breathlab.ui.feature_table import confirmed

    return isinstance(entry, dict) and confirmed(entry)


def stage_states(
    state: Any,
    jobs: list[Any] | None = None,
    runs: int = 0,
    facts: dict[str, Any] | None = None,
) -> dict[str, StageState]:
    """State of every stage from the project, its jobs, its run count and what the
    screens found (``facts``: ``plan_open`` - open decisions and checks that stop the
    start, set by the Plan screen).

    ``todo``: nothing there yet; ``attention``: blocked by a check (Run: the newest job
    failed); ``running``: the newest job is queued or running; ``done``: usable.
    """
    facts = facts or {}
    blocked = {area_of_problem(p) for p in getattr(state, "errors", [])}
    raw = getattr(state, "raw", {}) or {}
    result: dict[str, StageState] = {}
    has_project = getattr(state, "path", None) is not None and bool(raw)
    cards = card_states(state, facts)
    if not has_project:
        result["data"] = "todo"
    elif "attention" in cards.values() or "project" in blocked:
        result["data"] = "attention"
    else:
        result["data"] = "done" if all(v == "ready" for v in cards.values()) else "todo"
    open_items = facts.get("plan_open")
    if not has_project or open_items is None:
        result["plan"] = "todo"
    elif "plan" in blocked:
        result["plan"] = "attention"
    else:
        result["plan"] = "done" if open_items == 0 else "todo"
    latest = max(jobs or [], key=lambda j: j.id, default=None)
    if latest is None:
        result["run"] = "todo"
    elif not latest.state.finished:
        result["run"] = "running"
    elif latest.state.value == "failed":
        result["run"] = "attention"
    else:
        result["run"] = "done"
    result["results"] = "done" if runs else "todo"
    return result
