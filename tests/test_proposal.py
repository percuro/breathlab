"""The proposal of an analysis, the one writer and the checks before the start (dev log
R4). Synthetic data."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from test_start import nos, project, timepoint_study
from typer.testing import CliRunner

from breathlab import profile
from breathlab.cli import app
from breathlab.planning import build, checks
from breathlab.planning.proposal import ALL_TIMEPOINTS, propose


def by_key(decisions):
    return {d.key: d for d in decisions}


def test_the_proposal_says_what_is_proposed_and_what_is_asked(tmp_path: Path) -> None:
    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    found = profile.read(state.config)
    decisions = by_key(propose(state, found))
    # eNose: curves or summary features - no source favours one: asked
    assert decisions["representation"].status == "asked"
    assert set(decisions["representation"].choices) == {"curve", "features"}
    assert decisions["design"].status == "proposed" and decisions["design"].value == "independent"
    assert decisions["timepoints"].status == "asked"
    assert set(decisions["timepoints"].choices) == {"T0", "T1", ALL_TIMEPOINTS}
    assert decisions["replicates"].proposal == "occasion"
    assert decisions["replicates"].evidence == ("lazic2010",)
    model = decisions["model"]
    assert model.proposal == "enet" and "christodoulou2019" in model.evidence
    # two control persons: no more test folds than that
    assert decisions["outer_k"].proposal == 2 and decisions["outer_k"].evidence == ("molinaro2005",)
    assert decisions["budget"].status == "asked"
    values = [d for d in decisions.values() if d.key.startswith("value:")]
    assert {d.key for d in values} >= {"value:cv.outer_repeats", "value:auc.n_boot"}
    assert all(d.status == "asked" and "without a source" in d.params["basis"] for d in values)
    assert decisions["extras"].status == "optional"
    # a proposal never takes a value without a source
    assert not any(
        d.proposal is not None and d.key.startswith("value:") for d in decisions.values()
    )


def test_answers_are_written_recorded_and_kept_through_a_rebuild(tmp_path: Path) -> None:
    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    found = profile.read(state.config)
    decisions = propose(state, found)
    build.apply(
        state,
        {
            "representation": "curve",
            "timepoints": "T0",
            "budget": "quick",
            "model": "enet",
            "outer_k": 2,
            "value:cv.outer_repeats": 3,
        },
        decisions,
    )
    assert state.ok, state.problems
    record = state.raw["decisions"]
    assert record["model"] == {"value": "enet", "by": "proposal"}
    assert record["representation"] == {"value": "curve", "by": "user"}
    cv = next(s for s in state.resolved_steps() if s["id"] == "cv")
    assert cv["params"]["outer_k"] == 2 and cv["params"]["outer_repeats"] == 3
    # another model: the pipeline is rebuilt, the answers stay
    build.apply(state, {"model": "rf"}, propose(state, found))
    cv = next(s for s in state.resolved_steps() if s["id"] == "cv")
    assert cv["params"]["outer_repeats"] == 3 and cv["params"]["outer_k"] == 2
    assert any(c["id"] == "rf" for c in cv["steps"])
    after = by_key(propose(state, profile.read(state.config)))
    assert after["model"].status == "answered" and after["model"].value == "rf"
    assert after["model"].proposal == "enet"  # shown next to the answer
    assert after["timepoints"].value == "T0" and after["value:cv.outer_repeats"].value == 3


def test_a_refused_value_leaves_the_project_as_it_was(tmp_path: Path) -> None:
    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    before = state.yaml_text()
    with pytest.raises(ValueError):
        build.apply(state, {"value:cv.outer_repeats": -1})
    assert state.yaml_text() == before


def test_persons_on_both_sides_ask_for_a_design_and_block_independent(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    for name in ("P_001a_T0.nos", "P_001b_T0.nos"):
        nos(root / "controls" / name, seed=3)
    state = project(tmp_path, root)
    found = profile.read(state.config)
    design = by_key(propose(state, found))["design"]
    assert design.status == "asked" and "independent" not in design.choices
    assert design.evidence == ("lazic2010",)
    keys = {f.key: f for f in checks.check(state.config, found)}
    assert keys["design"].level == "block" and keys["design"].fix == "design"


def test_the_checks_block_too_few_persons_and_let_a_warning_pass_with_a_reason(
    tmp_path: Path,
) -> None:
    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    found = profile.read(state.config)
    findings = {f.key: f for f in checks.check(state.config, found)}
    assert findings["folds"].stops and findings["folds"].fix == "outer_k"
    assert findings["values"].level == "note" and not findings["values"].stops
    build.apply(state, {"outer_k": 2})
    assert "folds" not in {f.key for f in checks.check(state.config, found)}
    with pytest.raises(ValueError):
        checks.accept(state, "separates:device", "  ")
    checks.accept(state, "separates:device", "one device per site, known")
    assert state.config.accepted == {"separates:device": "one device per site, known"}


def test_the_plan_command(tmp_path: Path) -> None:
    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    state.save()
    shown = CliRunner().invoke(app, ["plan", str(state.path)])
    assert shown.exit_code == 3, shown.output  # open decisions
    assert "[asked] representation = -" in shown.output
    assert "[proposed] model = enet" in shown.output and "Christodoulou E" in shown.output
    assert "check [block]" in shown.output and "- change: outer_k" in shown.output
    written = CliRunner().invoke(
        app,
        [
            "plan",
            str(state.path),
            "--accept",
            "--set",
            "representation=curve",
            "--set",
            "timepoints=T0",
            "--set",
            "budget=quick",
        ],
    )
    assert "[answered] model = enet" in written.output, written.output
    assert "[answered] outer_k = 2" in written.output
    text = state.path.read_text(encoding="utf-8")
    assert "decisions:" in text and "by: proposal" in text


def test_the_report_names_the_decisions_and_the_passed_warnings(tmp_path: Path) -> None:
    from breathlab.pipeline import compile_pipeline
    from breathlab.report.methods import methods_text

    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    build.apply(state, {"model": "enet", "value:auc.n_boot": 500}, propose(state))
    checks.accept(state, "separates:date", "recruitment in two periods, both groups")
    text = " ".join(methods_text(compile_pipeline(state.config.pipeline), {}, {}, state.config))
    assert "Decisions of the analysis plan: " in text
    assert "model = enet (proposal of breathlab)" in text
    assert "value:auc.n_boot = 500 (own choice)" in text
    assert "auc.n_boot = 500 (choice of breathlab" in text
    assert "separates:date: recruitment in two periods, both groups" in text


def test_a_value_of_a_step_no_longer_used_stays_recorded_but_is_not_written(
    tmp_path: Path,
) -> None:
    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    build.apply(state, {"model": "rf", "value:rf.n_estimators": 300})
    rf = next(c for s in state.resolved_steps() if s["id"] == "cv" for c in s["steps"])
    assert rf["params"]["n_estimators"] == 300
    build.apply(state, {"model": "enet"})  # the forest is gone: nothing is written for it
    assert state.ok, state.problems
    assert state.raw["decisions"]["value:rf.n_estimators"]["value"] == 300
    assert "rf" not in {
        c["id"] for s in state.resolved_steps() if s["id"] == "cv" for c in s["steps"]
    }


def test_the_quick_check_keeps_its_fewer_folds(tmp_path: Path) -> None:
    from breathlab.planning.analysis import set_analysis

    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    set_analysis(state, "curve", quick=True)  # the template smoke states 3 outer folds
    folds = by_key(propose(state, profile.read(state.config)))["outer_k"]
    assert folds.status == "answered" and folds.value == 3


def test_what_the_project_holds_is_never_shown_as_the_proposal(tmp_path: Path) -> None:
    """Code review 2026-12-04: a value of the config was shown as the proposal while the
    run used the config, and "take all proposals" overwrote it."""
    from breathlab.planning.analysis import current_replicates, primary_model, set_analysis

    state = project(tmp_path, timepoint_study(tmp_path / "data"))
    found = profile.read(state.config)
    model = by_key(propose(state, found))["model"]
    # the template's forest is what a run would use: the proposal is open until taken
    assert model.status == "proposed" and model.proposal == "enet"
    assert model.held == "rf" and model.open
    # written in the YAML or the expert area, without a record: the project's answer
    set_analysis(state, "curve", quick=True, replicates="mean")
    state.set_value("contrasts", [{**c, "design": "repeated"} for c in state.raw["contrasts"]])
    assert state.ok, state.problems
    found = profile.read(state.config)
    decisions = by_key(propose(state, found))
    design, replicates = decisions["design"], decisions["replicates"]
    assert (design.status, design.value, design.proposal) == ("answered", "repeated", "independent")
    assert (replicates.status, replicates.value) == ("answered", "mean")
    assert replicates.proposal == "occasion"
    taken = build.accept_proposals(state, propose(state, found))
    assert "model" in taken and "design" not in taken and "replicates" not in taken
    assert state.raw["contrasts"][0]["design"] == "repeated"
    assert current_replicates(state) == "mean" and primary_model(state) == "enet"
    model = by_key(propose(state, profile.read(state.config)))["model"]
    assert model.status == "answered" and model.held is None and not model.open
    # a model chosen against the proposal is an answer, not an open proposal
    build.apply(state, {"model": "rf"})
    model = by_key(propose(state, profile.read(state.config)))["model"]
    assert (model.status, model.value, model.held) == ("answered", "rf", None)


def test_the_plan_command_reads_the_files_again_and_names_what_stops(tmp_path: Path) -> None:
    """Code review 2026-12-04: after ``--set design=...`` the command judged the project
    by the profile read before; a check alone read "0 open decision(s)"; ``--pass`` took
    any key."""
    root = timepoint_study(tmp_path / "data")
    for name in ("P_001a_T0.nos", "P_001b_T0.nos"):  # a person on both sides
        nos(root / "controls" / name, seed=3)
    state = project(tmp_path, root)
    state.save()
    shown = CliRunner().invoke(app, ["plan", str(state.path)])
    assert "[asked] design = -" in shown.output, shown.output
    assert "[proposed] model = enet" in shown.output
    assert "not taken yet: the project still uses rf" in shown.output
    written = CliRunner().invoke(app, ["plan", str(state.path), "--set", "design=paired"])
    assert "[answered] design = paired" in written.output, written.output
    assert "set as independent groups" not in written.output
    passed = CliRunner().invoke(app, ["plan", str(state.path), "--pass", "folds=known"])
    assert passed.exit_code == 1 and "not a warning of the checks" in passed.output
    assert "accepted" not in state.path.read_text(encoding="utf-8")
    # the design block is gone, the folds block still stops: named next to the decisions
    assert written.exit_code == 3
    assert re.search(
        r"not ready: \d+ open decision\(s\); 1 check\(s\) stop the start \(folds\)",
        written.output,
    )
