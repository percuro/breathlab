"""Further analyses on the Plan screen (dev log U8 part B, R5), in the simulated
browser. Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing import user_simulation
from test_ui import config_file, study

from breathlab.planning import addons, build
from breathlab.planning.analysis import set_analysis
from breathlab.planning.project import ProjectState
from breathlab.planning.proposal import propose
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.journey import area_of_problem


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def until(condition, seconds: float = 20.0) -> None:
    import asyncio

    for _ in range(int(seconds / 0.1)):
        if condition():
            return
        await asyncio.sleep(0.1)
    raise AssertionError("condition not met in time")


def project(tmp_path: Path) -> ProjectState:
    state = ProjectState(config_file(study(tmp_path, n=8)))
    set_analysis(state, "curve", quick=True)
    state.save()
    return state


def test_a_package_without_its_input_needs_attention(tmp_path: Path) -> None:
    state = project(tmp_path)
    f = addons.Facts(contrast="asthma", covariates=("age",))
    addons.apply(state, {"decision_curve": {}}, f)
    assert state.ok, state.problems
    # a required input that is gone again (e.g. edited in YAML) marks the card
    state.raw["pipeline"]["steps"].append(
        {
            "id": "x_adjusted",
            "step": "explain.adjusted",
            "before": "report",
            "inputs": {"data": "data"},
            "params": {"covariates": []},
        }
    )
    state._changed()
    assert {area_of_problem(p) for p in state.errors} == {"plan"}  # the Plan screen is marked


@pytest.mark.anyio
async def test_switch_on_all_that_apply_and_use_them(tmp_path: Path) -> None:
    state = project(tmp_path)
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/plan")
        await user.should_see("Further analyses", retries=300)
        await user.should_see("Other models", retries=200)
        await user.should_see("Not for this study design.")  # within-person: greyed
        user.find(marker="addons-all").click()
        await user.should_see("Adjust for", retries=50)  # the input of a chosen package
        user.find(marker="addons-use").click()
        await user.should_see("Not used yet - an input is missing", retries=50)
        await until(lambda: "models" in addons.current(state))
    chosen = addons.current(state)
    assert {"models", "calibration", "decision_curve", "effects", "export"} <= set(chosen)
    assert "adjusted" not in chosen and "clinical" not in chosen  # inputs never guessed
    assert state.ok, state.problems


@pytest.mark.anyio
async def test_a_required_input_is_taken(tmp_path: Path) -> None:
    state = project(tmp_path)
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/plan")
        await user.should_see("Adjusted for covariates", retries=200)
        user.find(marker="addon-adjusted").click()
        await user.should_see("Adjust for", retries=50)
        user.find(kind=ui.select, marker="input-adjusted-covariates").elements.pop().set_value(
            ["age"]
        )
        user.find(marker="addons-use").click()
        await until(lambda: "adjusted" in addons.current(state))
    assert addons.current(state)["adjusted"] == {"covariates": ["age"]}


@pytest.mark.anyio
async def test_a_choice_survives_facts_that_arrive_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recording lengths are read after the groups; when they arrive, every card is
    redrawn. A ticked but not yet used package stays ticked (it was lost on slow
    machines: CI on macOS)."""
    import asyncio
    import time

    from breathlab.preprocess import steps as preprocess_steps

    slow = preprocess_steps.recording_lengths

    def recording_lengths(config):  # type: ignore[no-untyped-def]
        time.sleep(1.5)
        return slow(config)

    monkeypatch.setattr(preprocess_steps, "recording_lengths", recording_lengths)
    state = project(tmp_path)
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see("Adjusted for covariates", retries=200)
        user.find(marker="addon-adjusted").click()
        await user.should_see("Adjust for", retries=50)
        await asyncio.sleep(3)  # the lengths arrive, the cards are redrawn
        await user.should_see("Adjust for")


# --- part C: sample roles and raw sensor values -------------------------------------------
def test_sample_roles_section_only_when_it_differs_from_the_defaults() -> None:
    from breathlab.config.models import SamplesConfig
    from breathlab.ui.extras import roles_of_values, samples_section

    roles = roles_of_values(SamplesConfig(), ["bag", "QC", "pool"])
    assert roles == {"bag": "study", "QC": "qc", "pool": "study"}
    assert samples_section(roles, None) is None  # the defaults cover it
    roles["pool"] = "qc"
    assert samples_section(roles, "pooled") == {
        "roles": {"qc": ["QC", "pool"]},
        "qc_material": "pooled",
    }


@pytest.mark.anyio
async def test_files_card_shows_and_saves_the_sample_roles(tmp_path: Path, write_config) -> None:
    from test_samples import qc_study_config

    state = ProjectState(qc_study_config(tmp_path, write_config))
    set_analysis(state, "curve", quick=True)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/")
        user.find(marker="change-data").click()
        await user.should_see("Reference samples: qc 4", retries=300)
        await user.should_see("Sample types", retries=100)
        user.find(kind=ui.select, marker="qc-material").elements.pop().set_value(
            "reference_mixture"
        )
        user.find(marker="save-roles").click()
        await user.should_see("Reference samples: qc 4", retries=300)
    assert state.raw["samples"] == {"roles": {"qc": ["qc"]}, "qc_material": "reference_mixture"}
    assert state.ok, state.problems


def test_raw_sensor_values_are_asked_before_the_analysis(tmp_path: Path) -> None:
    from breathlab.io.formats.library import as_config, description_for
    from breathlab.planning import addons

    state = project(tmp_path)
    description = as_config(description_for("nos"))
    description["id"] = "nosraw"
    description["value"] = {"quantity": "raw"}
    state.raw["formats"] = {"nosraw": description}
    state.raw["sources"][0]["reader"] = "nosraw"
    state._changed()
    assert state.ok, state.problems
    assert addons.raw_sources(state.loaded.config) == 1
    signal = next(d for d in propose(state) if d.key == "signal")
    assert signal.status == "asked"  # the answer is missing
    build.apply(state, {"signal": "resistance"}, propose(state))
    assert next(d for d in propose(state) if d.key == "signal").value == "resistance"
    ratio = next(s for s in state.resolved_steps() if s["id"] == "ratio")
    assert ratio["step"] == "enose.ratio" and ratio["params"]["signal"] == "resistance"
    set_analysis(state, "features", quick=True)  # the answer is kept
    assert addons.raw_ratio_step(state)["params"]["signal"] == "resistance"
