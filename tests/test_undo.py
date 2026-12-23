"""Undo / redo of pipeline changes (dev log M25 E, follow-up no. 26)."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_ui import config_file, study

from breathlab.planning import settings
from breathlab.planning.project import ProjectState


def test_every_pipeline_change_can_be_undone_and_redone(tmp_path: Path) -> None:
    state = ProjectState(config_file(study(tmp_path)))
    original = state.raw["pipeline"]
    assert not state.can_undo and not state.can_redo
    new_id = state.add_step("features.select", after="curve")
    assert new_id in state.step_ids() and state.can_undo
    state.set_step_params(new_id, {"include": {"sensor": ["W1C"]}})
    assert state.undo_pipeline()
    assert state.step_config(new_id).get("params") is None
    assert state.undo_pipeline()
    assert state.raw["pipeline"] == original and new_id not in state.step_ids()
    assert not state.undo_pipeline()
    assert state.redo_pipeline() and new_id in state.step_ids()
    state.remove_step("univariate")  # a new change drops what could be redone
    assert not state.can_redo
    assert state.ok, state.problems


def test_settings_of_the_card_analysis_are_part_of_the_history(tmp_path: Path) -> None:
    state = ProjectState(config_file(study(tmp_path)))
    settings.write(state, {"cv.outer_k": 4})
    assert settings.own(state) == {"cv.outer_k": 4}
    state.undo_pipeline()
    assert settings.own(state) == {}


def test_history_is_bounded_and_starts_again_with_another_project(tmp_path: Path) -> None:
    state = ProjectState(config_file(study(tmp_path)))
    for n in range(ProjectState.HISTORY + 5):
        state.set_step_params("cv", {"outer_repeats": n + 1})
    assert len(state._undo) == ProjectState.HISTORY
    state.load(state.path)
    assert not state.can_undo


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_undo_button_on_the_pipeline_page(tmp_path: Path) -> None:
    from nicegui.testing import user_simulation

    from breathlab.ui.app import Ctx, create_root

    state = ProjectState(config_file(study(tmp_path)))
    state.add_step("features.select", after="curve")
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/pipeline")
        await user.should_see(marker="undo", retries=50)
        user.find(marker="undo").click()
        await user.should_see(marker="redo", retries=20)
    assert "select" not in state.step_ids() and state.can_redo
