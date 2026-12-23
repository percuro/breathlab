"""Comparisons between the options of a decision (dev log R11): one answer is the
primary analysis, further options run as pre-specified variants next to it. Synthetic
data."""

from __future__ import annotations

from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing import user_simulation
from test_start import length_study, project, timepoint_study

from breathlab import profile, sensitivity
from breathlab.planning import addons, build, compare, variants
from breathlab.planning.proposal import propose
from breathlab.ui.app import Ctx, create_root


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def answered(tmp_path: Path, **more: object):
    state = project(tmp_path, timepoint_study(tmp_path / "data", timepoints=("T0",)))
    found = profile.read(state.config)
    answers = {
        "representation": "curve",
        "budget": "quick",
        "model": "enet",
        "outer_k": 2,
        "replicates": "occasion",
        **more,
    }
    build.apply(state, answers, propose(state, found))
    assert state.ok, state.problems
    return state, found


def by_name(state) -> dict[str, dict]:
    return {v["name"]: v for v in state.raw.get("sensitivity") or []}


def steps_of(resolved: dict) -> list[dict]:
    return resolved["pipeline"]["steps"]


def test_a_compared_option_is_a_variant_that_differs_in_that_answer_only(
    tmp_path: Path,
) -> None:
    state, _found = answered(tmp_path)
    notes = compare.set_compare(state, "replicates", ["mean", "one"])
    assert notes == {} and state.ok, state.problems
    assert state.raw["decisions"]["replicates"]["compare"] == ["mean", "one"]
    found = by_name(state)
    assert set(found) == {"cmp-replicates-mean", "cmp-replicates-one"}
    assert (
        "pipeline" in found["cmp-replicates-mean"] and "steps" not in found["cmp-replicates-mean"]
    )
    assert found["cmp-replicates-mean"]["description"] == (
        "Comparison: How are repeat measurements of one occasion used? -> Average of the repeats"
    )
    assert sensitivity.check_variants(state.loaded) == []
    resolved = state.loaded.resolved
    primary = steps_of(resolved)
    for name, step in (
        ("cmp-replicates-mean", "features.aggregate"),
        ("cmp-replicates-one", "features.pick_replicate"),
    ):
        other = steps_of(sensitivity.for_variant(resolved, name))
        added = [s for s in other if s not in primary]
        assert [s["step"] for s in added] == [step]  # the repeat step, nothing else
        assert [s for s in other if s["id"] != "replicates"] == primary
        assert sensitivity.matching_variant(resolved, sensitivity.for_variant(resolved, name))
    # the decision carries the comparisons; the page offers the other options
    decision = next(d for d in propose(state, _found) if d.key == "replicates")
    assert decision.compare == ("mean", "one")
    assert compare.offered(decision) == ["mean", "one"]


def test_the_primary_answer_is_never_also_a_comparison(tmp_path: Path) -> None:
    state, found = answered(tmp_path)
    compare.set_compare(state, "replicates", ["occasion", "mean", "one"])
    assert state.raw["decisions"]["replicates"]["compare"] == ["mean", "one"]
    build.apply(state, {"replicates": "mean"}, propose(state, found))
    record = state.raw["decisions"]["replicates"]
    assert record["value"] == "mean" and record["compare"] == ["one"]
    assert set(by_name(state)) == {"cmp-replicates-one"}
    # another answer rebuilds the primary analysis: the comparisons follow it
    build.apply(state, {"model": "rf"}, propose(state, found))
    cv = next(
        s
        for s in steps_of(sensitivity.for_variant(state.loaded.resolved, "cmp-replicates-one"))
        if s["id"] == "cv"
    )
    assert any(c["id"] == "rf" for c in cv["steps"])
    compare.set_compare(state, "replicates", [])
    assert "compare" not in state.raw["decisions"]["replicates"]
    assert "sensitivity" not in state.raw


def test_another_representation_is_compared_and_hand_written_variants_stay(
    tmp_path: Path,
) -> None:
    state, _found = answered(tmp_path)
    variants.write_variant(state, "fewer", "", [variants.Change("cv", "outer_repeats", 2)])
    compare.set_compare(state, "representation", ["features"])
    assert [v["name"] for v in state.raw["sensitivity"]] == ["fewer", "cmp-representation-features"]
    other = sensitivity.for_variant(state.loaded.resolved, "cmp-representation-features")
    kinds = {s.get("step") for s in steps_of(other)}
    assert "enose.features" in kinds and "enose.curve" not in kinds
    with pytest.raises(ValueError, match="cmp-"):
        variants.write_variant(state, "cmp-mine", "", [variants.Change("cv", "outer_repeats", 2)])


def test_a_plan_changed_in_the_expert_area_gets_no_comparison(tmp_path: Path) -> None:
    state, _found = answered(tmp_path)
    described = next(s["id"] for s in state.resolved_steps() if s["step"] == "describe.pca")
    state.remove_step(described)  # an edit in the expert area no answer reproduces
    notes = compare.set_compare(state, "replicates", ["mean"])
    assert set(notes) == {"cmp-replicates-mean"}
    assert notes["cmp-replicates-mean"].reason == compare.R_EXPERT
    assert notes["cmp-replicates-mean"].option == "Average of the repeats"
    assert "sensitivity" not in state.raw
    assert state.raw["decisions"]["replicates"]["compare"] == ["mean"]  # still wanted


def test_an_unanswered_question_takes_no_comparison(tmp_path: Path) -> None:
    state = project(tmp_path, timepoint_study(tmp_path / "data", timepoints=("T0",)))
    before = dict(state.raw)
    with pytest.raises(ValueError, match="Answer the question first"):
        compare.set_compare(state, "representation", ["features"])
    assert state.raw == before


def test_a_value_without_a_source_is_compared_with_another_value(tmp_path: Path) -> None:
    state, found = answered(tmp_path, **{"value:cv.outer_repeats": 3})
    compare.set_compare(state, "value:cv.outer_repeats", [5, 3])
    assert state.raw["decisions"]["value:cv.outer_repeats"]["compare"] == [5]
    variant = by_name(state)["cmp-cv-outer_repeats-5"]
    assert variant["steps"] == [{"id": "cv", "params": {"outer_repeats": 5}}]
    decision = next(d for d in propose(state, found) if d.key == "value:cv.outer_repeats")
    assert decision.compare == (5,) and compare.offered(decision) == ["value"]


def test_recording_lengths_are_compared_as_their_choice(tmp_path: Path) -> None:
    from breathlab.planning.analysis import curve_params
    from breathlab.ui.plan_page import read_facts

    state = project(tmp_path, length_study(tmp_path / "data"))
    state.set_step_params("curve", {"seconds": "ask"})
    facts = read_facts(state.config)
    counts = facts["lengths"]["all"]
    decisions = propose(state, facts["profile"], facts["lengths"])
    build.apply(state, {"lengths": curve_params("typical", counts)}, decisions)
    decision = next(
        d for d in propose(state, facts["profile"], facts["lengths"]) if d.key == "lengths"
    )
    assert compare.offered(decision) == ["common"]  # own seconds only as the primary answer
    compare.set_compare(state, "lengths", [curve_params("common", counts)])
    assert set(by_name(state)) == {"cmp-lengths-common"}
    curve = next(
        s
        for s in steps_of(sensitivity.for_variant(state.loaded.resolved, "cmp-lengths-common"))
        if s["id"] == "curve"
    )
    assert curve["params"]["seconds"] == "common"
    decision = next(
        d for d in propose(state, facts["profile"], facts["lengths"]) if d.key == "lengths"
    )
    assert decision.compare == ("common",)


def test_a_whole_pipeline_variant_keeps_the_comparison_of_its_run() -> None:
    from breathlab.jobs.variants import analysed_contrasts, for_contrast

    def model(contrast: str) -> dict:
        return {"id": "data", "step": "model.dataset", "params": {"contrast": contrast}}

    resolved = {
        "name": "p",
        "contrasts": [{"name": "a"}, {"name": "b"}],
        "pipeline": {"steps": [model("a")]},
        "sensitivity": [{"name": "cmp-x-y", "pipeline": {"steps": [model("a"), {"id": "z"}]}}],
    }
    run = for_contrast(resolved, "b")
    variant = sensitivity.for_variant(run, "cmp-x-y")
    assert analysed_contrasts(variant) == ["b"]
    assert [s["id"] for s in steps_of(variant)] == ["data", "z"]
    assert variant["name"] == "p_b_sens_cmp-x-y" and "sensitivity" not in variant
    assert sensitivity.matching_variant(run, variant) == "cmp-x-y"


def test_a_variant_has_overrides_or_a_pipeline() -> None:
    from pydantic import ValidationError

    from breathlab.config.models import SensitivityVariant

    SensitivityVariant(name="a", steps=[{"id": "x"}])
    SensitivityVariant(name="a", pipeline={"steps": []})
    for wrong in ({}, {"steps": [{"id": "x"}], "pipeline": {"steps": []}}):
        with pytest.raises(ValidationError):
            SensitivityVariant(name="a", **wrong)


def test_the_locked_plan_covers_the_variants_of_a_run_per_comparison(tmp_path: Path) -> None:
    from breathlab.jobs.variants import for_contrast
    from breathlab.plan import _accepted_hashes, plan_hash

    state, _found = answered(tmp_path)
    compare.set_compare(state, "replicates", ["mean"])
    resolved = state.loaded.resolved
    contrast = resolved["contrasts"][0]["name"]
    run = for_contrast(resolved, contrast)
    assert plan_hash(sensitivity.for_variant(run, "cmp-replicates-mean")) in _accepted_hashes(
        resolved
    )


def test_the_comparison_models_can_be_chosen(tmp_path: Path) -> None:
    state, found = answered(tmp_path, representation="features")
    facts = addons.facts_of(state.config, found)
    assert addons.comparison_models("binary", "enet") == {
        "rf": "Random forest",
        "lda": "Shrinkage LDA",
        "nsc": "Nearest shrunken centroids",
        "svm": "SVM",
    }
    addons.apply(state, {"models": {}}, facts)
    assert addons.current(state)["models"] == {"thresholds": []}  # all of them
    addons.apply(state, {"models": {"which": ["rf", "svm"]}}, facts)
    assert addons.current(state)["models"] == {"thresholds": [], "which": ["rf", "svm"]}
    ids = {s["id"] for s in state.resolved_steps()}
    assert {"x_cv_rf", "x_cv_svm"} <= ids and "x_cv_lda" not in ids
    assert state.ok, state.problems


def test_start_queues_the_variants_with_the_primary_analysis(tmp_path: Path) -> None:
    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.ui.views import submit_job, submit_variants

    state, _found = answered(tmp_path)
    compare.set_compare(state, "replicates", ["mean"])
    state.save()
    ctx = Ctx(state)
    primary = submit_job(ctx)
    queued = submit_variants(ctx)
    queue = JobQueue(paths.jobs_db())
    assert len(queued) == 1
    job = queue.get(queued[0])
    assert job.resolved_config["sensitivity_variant"] == "cmp-replicates-mean"
    config = queue.get(primary).resolved_config
    assert sensitivity.matching_variant(config, job.resolved_config) == "cmp-replicates-mean"


@pytest.mark.anyio
async def test_the_plan_page_ticks_a_comparison_without_changing_the_answer(
    tmp_path: Path,
) -> None:
    state, _found = answered(tmp_path)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see("How are repeat measurements of one occasion used?", retries=300)
        box = user.find(marker="compare-mean").elements.pop()
        assert isinstance(box, ui.checkbox)
        box.set_value(True)
        await user.should_see("Also computed as comparisons: Average of the repeats", retries=100)
        await user.should_see("primary analysis")
    record = state.raw["decisions"]["replicates"]
    assert record["value"] == "occasion" and record["compare"] == ["mean"]
    assert "cmp-replicates-mean" in by_name(state)
