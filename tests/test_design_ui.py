"""M15 part E (dev log): outcome and design in the comparison editor, freezing and
validating a model from the Results page. Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from nicegui import ui
from nicegui.testing import user_simulation
from test_ui import config_file, study

from breathlab.config import load_config
from breathlab.planning.project import ProjectState
from breathlab.runner import check_all, execute_run
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.cohorts_page import classes_of, clean_contrast
from breathlab.ui.validate import (
    can_freeze,
    freezable_cv,
    package_meta,
    validation_config,
    validation_target,
    with_freeze,
    write_validation,
)


# --- comparison editor: pure helpers ------------------------------------------------------
def test_clean_contrast_keeps_only_what_belongs_to_the_outcome() -> None:
    row = {
        "name": "x",
        "outcome": "multiclass",
        "case": ["q.a"],
        "control": [],
        "classes": {"a": ["q.a"], "b": ["q.b"], "c": ["q.c"]},
        "design": "paired",  # not allowed with several classes
        "role": "descriptive",
        "time": "visit",
    }
    assert clean_contrast(row) == {
        "name": "x",
        "outcome": "multiclass",
        "classes": {"a": ["q.a"], "b": ["q.b"], "c": ["q.c"]},
    }
    binary = {"name": "y", "case": ["q.a"], "control": ["q.b"], "design": "crossover"}
    assert clean_contrast({**binary, "period": "timepoint"}) == binary  # default not written
    assert clean_contrast({**binary, "period": "visit"})["period"] == "visit"
    continuous = {"name": "z", "outcome": "continuous", "value": "fev1", "members": ["q.a"]}
    assert clean_contrast({**continuous, "design": "repeated", "time": "day"}) == {
        **continuous,
        "design": "repeated",
        "time": "day",
    }


def test_classes_of_names_a_class_after_its_cohort() -> None:
    assert classes_of(["q1.mild", "q1.severe"]) == {"mild": ["q1.mild"], "severe": ["q1.severe"]}
    assert classes_of(["q1.a", "q2.a"]) == {"q1_a": ["q1.a"], "q2_a": ["q2.a"]}


@pytest.mark.anyio
async def test_editor_writes_a_multiclass_comparison(tmp_path: Path) -> None:
    path = config_file(study(tmp_path))
    text = path.read_text(encoding="utf-8").replace(
        "  q01: {asthma: {where: {diagnosis: ASTHMA}}, control: {where: {diagnosis: Kontrolle}}}",
        "  q01: {asthma: {where: {diagnosis: ASTHMA}}, control: {where: {diagnosis: Kontrolle}},"
        " other: {where: {diagnosis: X}}}",
    )
    path.write_text(text, encoding="utf-8")
    ctx = Ctx(ProjectState(path))
    async with user_simulation(root=create_root(ctx)) as sim:
        await sim.open("/cohorts")
        await sim.should_see("3 Comparisons")
        sim.find(marker="outcome-0").elements.pop().set_value("multiclass")
        classes = sim.find(marker="classes-0").elements.pop()
        classes.set_value(["q01.control", "q01.asthma", "q01.other"])
        designs = sim.find(marker="design-0").elements.pop()
        assert set(designs.options) == {"independent", "repeated", "crossover"}  # no paired
        sim.find(kind=ui.button, content="Apply comparisons").click()
    (written,) = ctx.state.raw["contrasts"]
    assert written["outcome"] == "multiclass" and "case" not in written
    assert written["classes"] == {
        "control": ["q01.control"],
        "asthma": ["q01.asthma"],
        "other": ["q01.other"],
    }


# --- freeze and validate ------------------------------------------------------------------
def smoke_project(tmp_path: Path) -> Path:
    path = config_file(study(tmp_path))
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            "use: template:standard_enose", "use: [template:standard_enose, template:smoke]"
        ),
        encoding="utf-8",
    )
    return path


def test_freeze_then_validate_on_another_folder(tmp_path: Path) -> None:
    path = smoke_project(tmp_path)
    first = execute_run(path)
    assert first.state == "done"
    snapshot = yaml.safe_load((first.run.path / "config.yaml").read_text(encoding="utf-8"))
    assert freezable_cv(snapshot) == "cv" and can_freeze(first.run.path)
    frozen = with_freeze(snapshot, "cv")
    ids = [s["id"] for s in frozen["pipeline"]["steps"]]
    assert ids[ids.index("cv") + 1] == "freeze" and freezable_cv(frozen) is None
    again = tmp_path / "frozen.yaml"
    again.write_text(yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8")
    second = execute_run(again)
    assert second.state == "done"
    meta = package_meta(second.run.path)
    assert meta is not None and meta["contrast"]["name"] == "asthma"
    from breathlab.ml.frozen import find_package

    card = (find_package(second.run.path) / "model_card.md").read_text(encoding="utf-8")
    for section in (
        "Model details",
        "Intended use",
        "Factors",
        "Metrics",
        "Evaluation data",
        "Training data",
        "Quantitative analyses",
        "Ethical considerations",
        "Caveats and recommendations",
    ):
        assert f"## {section}" in card
    assert "not a medical device" in card and "Pooled out-of-fold AUC" in card
    assert "s0" not in card.split("## Training data")[1]  # aggregates only, no person IDs
    assert not can_freeze(second.run.path)

    project = load_config(path).resolved
    with pytest.raises(ValueError, match="developed on all its data"):
        validation_config(project, second.run.path, meta, "split")
    new_data = study(tmp_path / "site2")  # the same synthetic design at "another site"
    config, notes = validation_config(project, second.run.path, meta, "external", new_data / "raw")
    assert notes == ["groups"] and config["sources"][0]["root"] == str(new_data / "raw")
    assert "pipeline" not in config and config["validation"]["design"] == "external"
    target = validation_target(path)
    assert target.name == "run_validation.yaml"
    write_validation(target, config)
    assert validation_target(path).name == "run_validation_2.yaml"  # never overwritten
    with pytest.raises(FileExistsError):
        write_validation(target, config)
    _pipeline, problems = check_all(load_config(target))
    assert not [p for p in problems if p.severity == "error"], problems
    checked = execute_run(target)
    assert checked.state == "done"
    report = (checked.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "External validation" in report


def test_validation_config_with_several_sources_leaves_the_folders_to_the_person(
    tmp_path: Path,
) -> None:
    project = {"name": "p", "sources": [{"id": "a", "root": "x"}, {"id": "b", "root": "y"}]}
    meta = {"contrast": {"name": "c"}}
    config, notes = validation_config(project, tmp_path, meta, "external", tmp_path / "new")
    assert notes == ["folders", "groups"]
    assert [s["root"] for s in config["sources"]] == ["x", "y"]


@pytest.mark.anyio
async def test_results_page_offers_freezing_a_run_with_a_cv(tmp_path: Path) -> None:
    path = smoke_project(tmp_path)
    outcome = execute_run(path)
    ctx = Ctx(ProjectState(path))
    async with user_simulation(root=create_root(ctx)) as sim:
        await sim.open("/results")
        sim.find(ui.select).elements.pop().set_value(outcome.run.name)
        await sim.should_see("Freeze this model", retries=200)
        await sim.should_not_see("Validate this model")
