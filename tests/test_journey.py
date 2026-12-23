"""Journey stages: state per stage and the stage each check belongs to (pure logic,
dev log R5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from breathlab.config import Problem
from breathlab.jobs.queue import JobState
from breathlab.ui.journey import (
    EXPERT,
    REDIRECTS,
    STAGES,
    area_of_problem,
    area_path,
    card_states,
    stage_of_path,
    stage_states,
)


@dataclass
class FakeState:
    path: Path | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    loaded: Any = None
    problems: list[Problem] = field(default_factory=list)

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == "error"]

    @property
    def ok(self) -> bool:
        return self.loaded is not None and not self.errors


def loaded(*layouts: list[str]) -> Any:
    sources = [SimpleNamespace(layouts=list(lay)) for lay in layouts]
    return SimpleNamespace(config=SimpleNamespace(sources=sources))


def job(state: JobState, job_id: int = 1) -> Any:
    return SimpleNamespace(state=state, id=job_id)


def test_every_route_belongs_to_exactly_one_stage() -> None:
    paths = [tab.path for stage in (*STAGES, EXPERT) for tab in stage.tabs]
    assert len(paths) == len(set(paths))
    assert [s.key for s in STAGES] == ["data", "plan", "run", "results"]
    assert stage_of_path("/expert/yaml").key == "expert"
    assert stage_of_path("/new").key == "data"  # the start page while a project is open
    assert stage_of_path("/nowhere") is None
    # every former address leads to a page that exists
    assert all(stage_of_path(new) is not None for new in REDIRECTS.values())
    assert REDIRECTS["/check"] == "/plan" and REDIRECTS["/files"] == "/expert/sources"


def test_problems_point_to_their_screen() -> None:
    cases = {
        "pipeline.steps[2] (id=perm).params.n": "plan",
        "contrasts[0].case": "question",
        "cohorts.q01": "question",
        "sources[0].layouts[1]": "data",
        "measurement_id": "data",
        "": "project",
        "pipelineish": "project",  # prefix must end at a separator
        "pipeline.steps[4] (id=data).params.contrast": "question",  # no groups yet
    }
    for path, area in cases.items():
        assert area_of_problem(Problem(path, "x")) == area, path
    assert area_path("plan") == "/plan" and area_path("question") == "/"
    assert area_path("project") == "/expert/yaml"


def test_no_project_means_every_stage_todo() -> None:
    states = stage_states(FakeState())
    assert set(states.values()) == {"todo"}


def test_states_follow_the_configuration_and_the_plan() -> None:
    state = FakeState(
        path=Path("/p/config.yaml"),
        raw={"name": "x", "contrasts": [{"name": "c"}], "pipeline": {"use": ["t"]}},
        loaded=loaded(["{subject_id}.nos"]),
    )
    assert card_states(state) == {"data": "ready", "question": "ready"}
    states = stage_states(state, jobs=[job(JobState.DONE)], runs=1)
    assert states == {"data": "done", "plan": "todo", "run": "done", "results": "done"}
    assert stage_states(state, facts={"plan_open": 2})["plan"] == "todo"
    assert stage_states(state, facts={"plan_open": 0})["plan"] == "done"


def test_errors_mark_their_screen_and_running_jobs_show() -> None:
    state = FakeState(
        path=Path("/p/config.yaml"),
        raw={"name": "x", "pipeline": {"use": ["t"]}},
        loaded=loaded([]),  # a source without layouts
        problems=[Problem("pipeline.steps[0]", "bad"), Problem("contrasts", "w", "warning")],
    )
    cards = card_states(state)
    assert cards["data"] == "open"
    assert cards["question"] == "open"  # a warning does not block
    states = stage_states(state, jobs=[job(JobState.RUNNING)], facts={"plan_open": 0})
    assert (states["plan"], states["run"]) == ("attention", "running")


def test_persons_in_folders_the_occasions_cannot_tell_apart_open_the_comparison() -> None:
    raw = {"name": "x", "contrasts": [{"name": "c", "role": "headline"}], "pipeline": {}}
    state = FakeState(path=Path("/p/config.yaml"), raw=raw, loaded=loaded(["x"]))
    assert card_states(state, {"occasions": {"mixed": 2}})["question"] == "open"
    assert card_states(state, {})["question"] == "ready"


def test_the_newest_job_decides_the_run_stage() -> None:
    state = FakeState(
        path=Path("/p/config.yaml"),
        raw={"name": "x", "contrasts": [{"name": "c"}], "pipeline": {"use": ["t"]}},
        loaded=loaded(["{subject_id}.nos"]),
    )
    done, new = job(JobState.DONE, 1), job(JobState.QUEUED, 2)
    assert stage_states(state, [done], runs=1)["run"] == "done"
    assert stage_states(state, [done, new], runs=1)["run"] == "running"
    assert stage_states(state, [done, job(JobState.FAILED, 2)], runs=2)["run"] == "attention"
    assert stage_states(state, [], runs=1) == {
        "data": "done",
        "plan": "todo",
        "run": "todo",
        "results": "done",  # runs from the CLI
    }


def test_failures_are_explained_in_plain_words() -> None:
    from breathlab.ui.guide import explain_failure

    lines = [
        "INFO issues warning:unreadable: 2",
        "ERROR enose curve: files do not all cover the chosen seconds; choose how ...",
        "ERROR error 1c0940b2: PreprocessError",
    ]
    explanation, target, _button = explain_failure(lines)
    assert target == "/plan" and "different lengths" in explanation
    assert explain_failure(["ERROR error 1: KeyError"]) is None
