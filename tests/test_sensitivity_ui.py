"""Sensitivity variants in the guided path (dev log U14 A): writing variants from
changes, linking variant runs to their primary run by config, the results section.
Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from test_addons import project
from test_results_page import fake_run

from breathlab import paths, sensitivity
from breathlab.config import dump_yaml
from breathlab.planning import variants
from breathlab.planning.variants import Change
from breathlab.ui.journey import area_of_problem


def test_steps_and_parameters_a_variant_can_change(tmp_path: Path) -> None:
    state = project(tmp_path)
    found = variants.targets(state)
    assert "cv" in found and "cv/rf" in found
    assert not any(k.startswith("measurements") for k in found)  # ingest is not offered
    assert "n_estimators" in variants.parameters(state, "cv/rf")
    assert "outer_k" in variants.parameters(state, "cv")
    assert variants.current_value(state, "cv", "outer_k") == 3  # quick check
    # checked on the one field by the step's own model
    assert variants.check(state, Change("cv", "outer_k", 1)) is not None
    assert "same value" in variants.check(state, Change("cv", "outer_k", 3))
    assert variants.check(state, Change("cv", "outer_k", 4)) is None
    assert variants.check(state, Change("nope", "x", 1)) is not None
    assert variants.check(state, Change("univariate", remove=True)) is None


def test_changes_become_overrides_and_back() -> None:
    changes = [
        Change("cv", "outer_k", 4),
        Change("cv/rf", "n_estimators", 200),
        Change("cv", "inner_k", 3),
        Change("univariate", remove=True),
    ]
    steps = variants.overrides(changes)
    assert steps == [
        {
            "id": "cv",
            "params": {"outer_k": 4, "inner_k": 3},
            "steps": [{"id": "rf", "params": {"n_estimators": 200}}],
        },
        {"id": "univariate", "remove": True},
    ]
    assert sorted(variants.changes_of({"steps": steps}), key=repr) == sorted(changes, key=repr)


def test_a_variant_is_written_checked_and_removed(tmp_path: Path) -> None:
    state = project(tmp_path)
    variants.write_variant(
        state, "more_trees", "twice the trees", [Change("cv/rf", "n_estimators", 1000)]
    )
    assert state.ok, state.problems
    assert state.raw["sensitivity"] == [
        {
            "name": "more_trees",
            "description": "twice the trees",
            "steps": [{"id": "cv", "steps": [{"id": "rf", "params": {"n_estimators": 1000}}]}],
        }
    ]
    assert sensitivity.variant_names(state.loaded.resolved) == ["more_trees"]
    with pytest.raises(ValueError, match="exists already"):
        variants.write_variant(state, "more_trees", "", [Change("cv", "outer_k", 4)])
    with pytest.raises(ValueError, match="the name may hold"):
        variants.write_variant(state, "two words", "", [Change("cv", "outer_k", 4)])
    with pytest.raises(ValueError, match="at least one change"):
        variants.write_variant(state, "empty", "", [])
    with pytest.raises(ValueError, match="outer_k"):
        variants.write_variant(state, "bad", "", [Change("cv", "outer_k", 1)])
    assert variants.variants(state)[0]["name"] == "more_trees"  # nothing else was written
    variants.remove_variant(state, "more_trees")
    assert "sensitivity" not in state.raw


def test_a_variant_that_breaks_the_plan_is_sent_to_the_card_analysis(tmp_path: Path) -> None:
    state = project(tmp_path)
    variants.write_variant(state, "no_data", "", [Change("data", remove=True)])
    problems = [p for p in state.errors if str(p.path).startswith("sensitivity (no_data)")]
    assert problems, state.problems
    assert {area_of_problem(p) for p in problems} == {"plan"}


def _write_run(run: Path, config: dict) -> None:
    (run / "config.yaml").write_text(dump_yaml(config), encoding="utf-8")


PRIMARY = {
    "name": "study",
    "seed": 7,
    "pipeline": {"steps": [{"id": "grid", "step": "gcms.grid", "params": {"width": 30}}]},
    "sensitivity": [
        {
            "name": "wide",
            "description": "twice the width",
            "steps": [{"id": "grid", "params": {"width": 60}}],
        },
        {"name": "narrow", "steps": [{"id": "grid", "params": {"width": 15}}]},
    ],
}


def test_variant_runs_are_linked_to_their_primary_run_by_config(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    primary, old, new, other, changed = (
        root / n for n in ("20260101-1", "20260101-2", "20260101-3", "20260101-4", "20260101-5")
    )
    for run in (primary, old, new, other, changed):
        run.mkdir(parents=True)
    _write_run(primary, PRIMARY)
    _write_run(old, sensitivity.for_variant(PRIMARY, "wide"))
    _write_run(new, sensitivity.for_variant(PRIMARY, "wide"))
    _write_run(other, sensitivity.for_variant({**PRIMARY, "seed": 8}, "wide"))  # other primary
    tampered = sensitivity.for_variant(PRIMARY, "narrow")
    tampered["pipeline"]["steps"][0]["params"]["width"] = 16  # not the pre-specified variant
    _write_run(changed, tampered)
    found = sensitivity.variant_runs(primary, sorted(root.iterdir()))
    assert found == {"wide": new, "narrow": None}  # the newest run of 'wide' counts


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_results_page_runs_the_variants_and_shows_the_summary(monkeypatch) -> None:
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui import views
    from breathlab.ui.app import Ctx, create_root

    primary = fake_run("20260101-000000_study")
    _write_run(primary, PRIMARY)
    submitted: list[dict] = []
    monkeypatch.setattr(
        views, "submit_variant", lambda _ctx, _run, resolved: submitted.append(resolved) or 1
    )
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("Sensitivity analyses", retries=50)
        await user.should_see("twice the width")
        await user.should_see(marker="variant-state-wide")
        user.find(marker="run-variants").click()
        await user.should_see("Variants started", retries=20)
    assert sorted(c["sensitivity_variant"] for c in submitted) == ["narrow", "wide"]

    # both variants finished: the summary appears and is written into the primary run
    for i, name in enumerate(("wide", "narrow"), start=1):
        run = fake_run(f"20260101-00000{i}_study_sens_{name}")
        _write_run(run, sensitivity.for_variant(PRIMARY, name))
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        # the newest run is shown first: a variant names its primary analysis
        await user.should_see("Sensitivity variant narrow of an analysis", retries=50)
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("Sensitivity variant", retries=50)
        select = user.find(marker="run-select")
        select.elements.pop().set_value(primary.name)
        await user.should_see(marker="sensitivity-summary", retries=50)
        await user.should_see("The primary analysis is the result.")
        await user.should_not_see(marker="run-variants")
    summary = json.loads((primary / "shareable" / "sensitivity.json").read_text(encoding="utf-8"))
    assert [r["variant"] for r in summary["rows"]] == ["primary", "wide", "narrow"]
    assert summary["rows"][1]["description"] == "twice the width"
    assert yaml.safe_load((primary / "config.yaml").read_text(encoding="utf-8"))["sensitivity"]
    assert paths.runs_dir() == primary.parent


@pytest.mark.anyio
async def test_the_card_analysis_writes_a_variant(tmp_path: Path) -> None:
    from nicegui import ui
    from nicegui.testing import user_simulation

    from breathlab.ui.app import Ctx, create_root

    state = project(tmp_path)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see("Sensitivity analyses (optional)", retries=100)
        user.find(marker="variant-name").elements.pop().set_value("more_trees")
        user.find(marker="variant-description").elements.pop().set_value("twice the trees")
        user.find(marker="variant-step").elements.pop().set_value("cv/rf")
        await user.should_see(marker="variant-param", retries=20)
        user.find(marker="variant-param").elements.pop().set_value("n_estimators")
        await user.should_see(marker="variant-value", retries=20)
        await user.should_see("In the primary analysis: 50")
        user.find(kind=ui.number, marker="variant-value").elements.pop().set_value(1000)
        user.find(marker="variant-save").click()
        await user.should_see("Variant more_trees saved.", retries=20)
        await user.should_see(marker="variant-more_trees")
        await user.should_see("cv/rf: n_estimators = 1000")
    assert variants.changes_of(variants.variants(state)[0]) == [
        Change("cv/rf", "n_estimators", 1000)
    ]
    assert state.ok, state.problems


def test_the_data_overview_carries_no_variants(tmp_path: Path) -> None:
    """A variant of the model steps would not compile in the overview (no model)."""
    from breathlab.config import config_from_resolved
    from breathlab.jobs.variants import for_overview
    from breathlab.runner import check_all

    state = project(tmp_path)
    variants.write_variant(state, "more_trees", "", [Change("cv/rf", "n_estimators", 1000)])
    overview = for_overview(state.loaded.resolved)
    assert "sensitivity" not in overview
    _pipeline, problems = check_all(config_from_resolved(overview, state.base_dir))
    assert not [p for p in problems if p.severity == "error"], problems
