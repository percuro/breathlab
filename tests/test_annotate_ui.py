"""GC-MS annotation as an additional analysis of the guided path (dev log U14 B).
Synthetic data and an invented library only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_addons import project
from test_annotate import write_library
from test_gcms import config, study

from breathlab.planning import addons
from breathlab.planning.project import ProjectState
from breathlab.report.summary import run_sections

GC_STEPS = """    - {id: crop, params: {rt_min: 90, mz_min: 35, mz_max: 120}}
    - {id: baseline, params: {lam: 1.0e6, p: 0.001}}
    - {id: grid, params: {start: 90, end: 660, width: 30, mz_min: 35, mz_max: 120}}
    - {id: data, params: {contrast: case_vs_control}}"""


def gc_project(tmp_path: Path, write_config) -> ProjectState:
    text = config(study(tmp_path, n=8), GC_STEPS, "  use: [template:standard_gcms, template:smoke]")
    state = ProjectState(write_config(text))
    assert state.ok, state.problems
    return state


def test_the_package_is_offered_for_gcms_plans_only(tmp_path: Path, write_config) -> None:
    enose = addons.facts_of(project(tmp_path / "e").loaded.config)
    assert not enose.gcms
    assert addons.BY_KEY["annotate"].applies(enose) == addons.NEEDS_GCMS
    gc = addons.facts_of(gc_project(tmp_path / "g", write_config).loaded.config)
    assert gc.gcms and gc.importance and gc.contrast == "case_vs_control"
    assert addons.BY_KEY["annotate"].applies(gc) is None
    # the library has no default: 'all that apply' leaves it empty, so it is not used yet
    values = addons.all_that_apply(gc)["annotate"]
    assert values == {"top": 10, "candidates": 3}
    assert addons.missing_inputs(addons.BY_KEY["annotate"], values) == [
        "Spectral library (MSP file)"
    ]


def test_the_library_is_checked_when_chosen(tmp_path: Path) -> None:
    library = write_library(tmp_path)
    assert addons.library_facts(library) == (3, 2)
    assert addons.library_facts("library.msp") == addons.NOT_ABSOLUTE
    assert addons.library_facts(tmp_path / "missing.msp") == addons.NO_FILE
    empty = tmp_path / "empty.msp"
    empty.write_text("not a library\n", encoding="utf-8")
    assert addons.library_facts(empty) == addons.NO_SPECTRUM
    item = addons.BY_KEY["annotate"]
    assert addons.missing_inputs(item, {"library": str(empty), "top": 10}) == [
        "Spectral library (MSP file)"
    ]
    assert addons.missing_inputs(item, {"library": str(library), "top": 10}) == []


def test_the_package_writes_the_step_and_keeps_it(tmp_path: Path, write_config) -> None:
    state = gc_project(tmp_path, write_config)
    f = addons.facts_of(state.loaded.config)
    library = write_library(tmp_path)
    chosen = {"annotate": {"library": str(library), "top": 5, "candidates": 2, "ri_tolerance": 30}}
    assert addons.apply(state, chosen, f) == []
    assert state.ok, state.problems
    step = next(s for s in state.resolved_steps() if s["id"] == "x_annotate")
    assert step["step"] == "explain.annotate"
    assert step["params"] == {
        "library": str(library),
        "top": 5,
        "importance": "importance",
        "candidates": 2,
        "ri_tolerance": 30.0,
    }
    ids = [s["id"] for s in state.resolved_steps()]
    assert ids.index("x_annotate") == ids.index("report") - 1
    assert addons.current(state)["annotate"] == {
        "library": str(library),
        "top": 5,
        "candidates": 2,
        "ri_tolerance": 30.0,
    }
    # a bad library is not written
    assert addons.apply(state, {"annotate": {"library": "x.msp", "top": 5}}, f) == ["annotate"]
    assert "x_annotate" not in [s["id"] for s in state.resolved_steps()]


def test_the_run_shows_the_candidates_on_the_results_page(tmp_path: Path, write_config) -> None:
    from breathlab.config import load_config
    from breathlab.runner import execute_run

    state = gc_project(tmp_path, write_config)
    library = write_library(tmp_path)
    f = addons.facts_of(state.loaded.config)
    assert addons.apply(state, {"annotate": {"library": str(library), "top": 3}}, f) == []
    state.save()
    outcome = execute_run(load_config(state.path))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "annotation: 3 feature(s), 3 library spectra" in log
    results = json.loads(
        next(outcome.run.shareable.rglob("results.json")).read_text(encoding="utf-8")
    )
    found = results["further"]["annotation"]
    assert found["features"] == 3 and found["library"] == 3 and found["by_importance"]
    assert found["level"] == "putatively annotated (MSI level 2)"
    assert len(found["best"]) == found["with_candidate"]
    assert all(set(r) == {"feature", "candidate", "score"} for r in found["best"])


def test_run_sections_collect_the_annotation() -> None:
    facts = [{"kind": "annotation", "features": 2, "with_candidate": 1, "best": []}]
    assert run_sections(facts)["further"]["annotation"]["features"] == 2


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_results_page_names_the_candidates() -> None:
    from nicegui.testing import user_simulation
    from test_results_page import fake_run

    from breathlab.ui.app import Ctx, create_root

    run = fake_run("20260102-000000_gc")
    results = next(run.rglob("results.json"))
    data = json.loads(results.read_text(encoding="utf-8"))
    data["further"] = {
        "annotation": {
            "features": 2,
            "with_candidate": 2,
            "library": 3,
            "by_importance": True,
            "best": [
                {"feature": "gc_rt90_mz43", "candidate": "Compound A", "score": 0.97},
                {"feature": "gc_rt180_mz71", "candidate": "Compound B", "score": 0.91},
            ],
        }
    }
    results.write_text(json.dumps(data), encoding="utf-8")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see(marker="annotation", retries=50)
        await user.should_see("2 of 2 features have a library candidate")
        await user.should_see("gc_rt90_mz43: Compound A (similarity 0.97)")
        await user.should_see("chosen by model importance")
