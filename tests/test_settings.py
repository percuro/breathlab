"""Analysis settings of the guided path (dev log U10): registry, reading and writing
the overrides, survival of a new analysis choice, add-on blocks. Synthetic data."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_addons import project

from breathlab.planning import addons, settings
from breathlab.planning.analysis import set_analysis
from breathlab.references import cite


def resolved(state, step_id: str, child: str | None = None) -> dict:
    step = next(s for s in state.resolved_steps() if s["id"] == step_id)
    if child is not None:
        step = next(c for c in step["steps"] if c["id"] == child)
    return step.get("params") or {}


def test_every_setting_names_its_default_and_a_real_parameter() -> None:
    for setting in settings.SETTINGS:
        default = settings.default_of(setting)  # raises if the parameter does not exist
        assert setting.group in settings.GROUPS
        if default is None:  # GC-MS values without a literature default (U13)
            assert setting.why.startswith("No default"), setting.key
            continue
        assert f"Default {default}" in setting.why, setting.key
        assert settings.validate(setting, default) is None


def test_the_basis_of_a_default_comes_from_the_reference_register() -> None:
    assert settings.basis_of(settings.BY_KEY["cv.outer_k"]) == cite("molinaro2005")
    assert cite("probst2018") in settings.basis_of(settings.BY_KEY["cv.rf.n_estimators"])
    asked = settings.basis_of(settings.BY_KEY["cv.outer_repeats"])  # no source for the number
    assert asked.startswith("Choice of breathlab without a source")
    assert asked.endswith("to be confirmed by you") and cite("krstajic2014") in asked
    assert "cv.n_jobs" not in settings.BY_KEY  # cores: per computer (dev log R8)
    assert settings.basis_of(settings.BY_KEY["cv.threshold"]) == ""


def test_quick_check_values_are_shown_and_own_values_win(tmp_path: Path) -> None:
    state = project(tmp_path)  # quick check
    keys = {s.key for s in settings.available(state)}
    assert {"cv.outer_k", "cv.rf.n_estimators", "auc.n_boot", "permutation.n"} <= keys
    outer = settings.BY_KEY["cv.outer_k"]
    assert settings.value(state, outer) == 3  # from template:smoke
    settings.write(state, {"cv.outer_k": 10, "cv.rf.n_estimators": 200})
    assert state.ok, state.problems
    assert resolved(state, "cv")["outer_k"] == 10
    assert resolved(state, "cv", "rf")["n_estimators"] == 200
    assert settings.own(state) == {"cv.outer_k": 10, "cv.rf.n_estimators": 200}
    settings.write(state, {"cv.outer_k": None, "cv.rf.n_estimators": None})
    assert settings.value(state, outer) == 3 and settings.own(state) == {}
    # nothing empty is left behind in the overrides
    assert all(set(s) != {"id"} for s in state.raw["pipeline"].get("steps", []))


def test_a_value_the_step_refuses_is_not_written(tmp_path: Path) -> None:
    state = project(tmp_path)
    with pytest.raises(ValueError, match="Test folds"):
        settings.write(state, {"cv.outer_k": 1})
    assert settings.own(state) == {}


def test_own_settings_survive_a_new_choice_of_analysis(tmp_path: Path) -> None:
    state = project(tmp_path)
    settings.write(state, {"cv.outer_repeats": 7, "permutation.mode": "fixed"})
    set_analysis(state, "curve", quick=False)
    assert state.ok, state.problems
    assert resolved(state, "cv")["outer_repeats"] == 7
    assert resolved(state, "permutation")["mode"] == "fixed"
    assert settings.own(state) == {"cv.outer_repeats": 7, "permutation.mode": "fixed"}


def test_comparison_blocks_follow_the_cv_settings(tmp_path: Path) -> None:
    state = project(tmp_path)
    f = addons.Facts(contrast="asthma", curves=True)
    addons.apply(state, {"models": {}}, f, check=False)
    settings.write(state, {"cv.outer_k": 4})
    assert resolved(state, "x_cv_enet")["outer_k"] == 4


def test_cnn_epochs_are_an_input_of_its_package(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    state = project(tmp_path)  # quick check
    f = addons.Facts(contrast="asthma", curves=True)
    addons.apply(state, {"cnn": {}}, f, check=False)
    assert resolved(state, "x_cv_cnn", "x_cv_cnn_cnn")["epochs"] == 30  # quick default
    assert addons.current(state)["cnn"] == {}  # the quick value is not the user's
    addons.apply(state, {"cnn": {"epochs": 50}}, f, check=False)
    assert resolved(state, "x_cv_cnn", "x_cv_cnn_cnn") == {"epochs": 50}
    assert addons.current(state)["cnn"] == {"epochs": 50}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_analysis_card_shows_and_changes_a_setting(tmp_path: Path) -> None:
    from nicegui import ui
    from nicegui.testing import user_simulation

    from breathlab.ui.app import Ctx, create_root

    state = project(tmp_path)
    state.save()
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/plan")
        await user.should_see("Settings: folds, repeats, permutations", retries=100)
        await user.should_see("Test folds (outer)")
        await user.should_see("never saw them", retries=10)
        field = user.find(kind=ui.number, marker="input-cv.outer_k")
        field.elements.pop().set_value(4)
        user.find(kind=ui.number, marker="input-cv.outer_k").trigger("blur")
        await user.should_see(marker="reset-cv.outer_k", retries=50)
    assert settings.own(state) == {"cv.outer_k": 4}


def test_gcms_project_asks_for_the_values_without_a_default(tmp_path: Path) -> None:
    """dev log U13: the GC-MS project template, its open values as settings, each
    checked on its own field."""
    from test_gcms import study as gcms_study

    from breathlab.planning.project import ProjectState
    from breathlab.planning.projects import create_project

    data = gcms_study(tmp_path, n=4)
    path = create_project("gcms_generic", tmp_path / "gc" / "project.yaml", "GC study", data)
    state = ProjectState(path)
    assert state.loaded is not None  # the config loads; the pipeline names what is open
    keys = [s.key for s in settings.available(state) if s.group == "GC-MS"]
    assert keys == [
        "crop.rt_min",
        "crop.mz_min",
        "crop.mz_max",
        "baseline.lam",
        "baseline.p",
        "grid.start",
        "grid.end",
        "grid.width",
        "grid.mz_min",
        "grid.mz_max",
    ]
    open_problems = {p.path for p in state.errors}
    assert "pipeline.steps[5] (id=baseline).params.lam" in open_problems
    # one field at a time, although the step's other required fields are still open
    with pytest.raises(ValueError, match="Baseline smoothness"):
        settings.write(state, {"baseline.lam": -1.0})
    settings.write(
        state,
        {
            "crop.rt_min": 90.0,
            "baseline.lam": 1.0e6,
            "baseline.p": 0.001,
            "grid.start": 90.0,
            "grid.end": 660.0,
            "grid.width": 10.0,
            "grid.mz_min": 35.0,
            "grid.mz_max": 120.0,
        },
    )
    gc_steps = ("(id=crop)", "(id=baseline)", "(id=grid)")
    assert not [p for p in state.errors if any(s in p.path for s in gc_steps)], state.errors
    assert settings.value(state, settings.BY_KEY["baseline.lam"]) == 1.0e6
    assert settings.value(state, settings.BY_KEY["crop.mz_max"]) is None  # optional, unset


def test_gc_files_get_a_chromatogram_reader() -> None:
    from breathlab.io.readers import KINDS
    from breathlab.ui.start import TEMPLATE_OF_KIND, reader_for

    assert set(TEMPLATE_OF_KIND) == set(KINDS)  # every signal kind has a project template
    assert reader_for("gcms_generic", "mzml") == "gcms_mzml"  # chosen as GC-MS by hand
    assert reader_for("gcms_generic", "mzxml") == "gcms_mzxml"
    assert reader_for("gcms_generic", "andi_ms") == "andi_ms"
    assert reader_for("ms_generic", "mzml") == "mzml"
    assert reader_for("enose_generic", "mzml") is None  # keeps the template's reader


def test_gcms_projects_of_the_guide_log_the_areas(tmp_path: Path) -> None:
    """a recorded decision (confirmed 2026-11-26): log(x + eps) in the training fold
    before the elastic net, as for MS spectra (U12)."""
    from test_gcms import study as gcms_study

    from breathlab.planning.project import ProjectState
    from breathlab.planning.projects import create_project

    data = gcms_study(tmp_path, n=4)
    path = create_project("gcms_generic", tmp_path / "gc" / "project.yaml", "GC study", data)
    state = ProjectState(path)
    set_analysis(state, "gcms", quick=True, model="enet")
    cv = next(s for s in state.resolved_steps() if s["id"] == "cv")
    assert [c["step"] for c in cv["steps"]] == ["model.log", "model.scale", "model.enet"]


def test_gcims_project_lists_its_open_values(tmp_path: Path) -> None:
    """dev log M21: the GC-IMS project template and its settings without default."""
    from test_ims import study as ims_study

    from breathlab.planning.project import ProjectState
    from breathlab.planning.projects import create_project

    data = ims_study(tmp_path, n=2)
    path = create_project("gcims_generic", tmp_path / "im" / "project.yaml", "IMS study", data)
    state = ProjectState(path)
    keys = [s.key for s in settings.available(state) if s.group == "GC-IMS"]
    assert keys[:4] == ["crop.dt_min", "crop.dt_max", "smooth.window", "smooth.order"]
    assert len(keys) == 10
    assert not [s for s in settings.available(state) if s.group == "GC-MS"]
    with pytest.raises(ValueError, match="Smoothing window"):
        settings.write(state, {"smooth.window": 1})
    settings.write(
        state,
        {
            "smooth.window": 7,
            "smooth.order": 2,
            "grid.rt_start": 40.0,
            "grid.rt_end": 200.0,
            "grid.rt_width": 20.0,
            "grid.dt_start": 1.1,
            "grid.dt_end": 1.6,
            "grid.dt_width": 0.05,
        },
    )
    steps = ("(id=smooth)", "(id=grid)")
    assert not [p for p in state.errors if any(s in p.path for s in steps)], state.errors
