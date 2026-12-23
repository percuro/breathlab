"""Figure styles on the results page (dev log M29): adjust, preview, save, choose,
and the figure route. Synthetic data only."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from nicegui.testing import user_simulation
from test_figure_styles import figure_inputs
from test_results_page import fake_run

from breathlab import paths
from breathlab.planning.project import ProjectState
from breathlab.report import figdata
from breathlab.report.restyle import restyle, styles_of
from breathlab.report.style import FigureStyle
from breathlab.ui import figure_styles
from breathlab.ui.app import Ctx, create_root, styled_file


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def run_with_drawing_data(name: str) -> Path:
    """A fake run whose ROC has drawing data (the PCA has none: an older figure)."""
    run = fake_run(name)
    step = SimpleNamespace(
        workdir=run / "private" / "nodes" / "eval",
        shareable_dir=run / "shareable" / "eval",
        config=None,
    )
    figdata.make(step, "roc", step.shareable_dir / "roc.png", "ROC", **figure_inputs()["roc"])
    return run


async def _until(condition, seconds: float = 20.0) -> None:
    for _ in range(int(seconds / 0.1)):
        if condition():
            return
        await asyncio.sleep(0.1)
    raise AssertionError("condition not met in time")


@pytest.mark.anyio
async def test_adjust_preview_save_and_choose_a_style() -> None:
    run = run_with_drawing_data("20240101_000000_study")
    figure_styles.choose(run, None)
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see(marker="adjust-figures", retries=50)
        await user.should_not_see(marker="figure-style")  # no style saved yet
        user.find(marker="adjust-figures").click()
        await user.should_see("Draws the figures of this run again", retries=50)
        preview = user.find(marker="style-preview")
        image = next(iter(preview.elements))
        await _until(lambda: str(image.props.get("src", "")).startswith("data:image/png"))
        user.find(marker="style-name").clear().type("poster_1")
        user.find(marker="style-save").click()
        await _until(lambda: styles_of(run) == ["poster_1"])
        await user.should_see(marker="figure-style", retries=50)
        await user.should_see(marker="download-style")
        assert figure_styles.chosen_style(run) == "poster_1"
        tile = next(iter(user.find(marker="figure-roc").elements))
        assert "?style=poster_1" in str(tile.props.get("src"))
    figure_styles.choose(run, None)


@pytest.mark.anyio
async def test_a_run_without_drawing_data_offers_no_adjusting() -> None:
    fake_run("20240101_000000_old")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("Download PDF", retries=50)
        await user.should_not_see(marker="adjust-figures")


def test_styled_files_stay_inside_the_style_folder() -> None:
    run = run_with_drawing_data("20240101_000000_study")
    restyle(run, "paper", FigureStyle(preset="paper", dpi=60))
    root = paths.runs_dir()
    assert styled_file(root, run.name, "paper", "eval/roc.png") == (
        run / "figures" / "paper" / "eval" / "roc.png"
    )
    assert styled_file(root, run.name, "paper", "pca/pca_group.png") is None  # not redrawn
    assert styled_file(root, run.name, "paper", "../../manifest.json") is None
    assert styled_file(root, run.name, "..", "paper/style.json") is None
    assert styled_file(root, run.name, "original", "eval/roc.png") is None
    assert styled_file(root, "..", "paper", "eval/roc.png") is None
    link = run / "figures" / "paper" / "eval" / "link.png"
    try:
        link.symlink_to(run / "manifest.json")
    except OSError:  # no symlinks (Windows without the right): nothing to check
        return
    assert styled_file(root, run.name, "paper", "eval/link.png") is None


def test_the_figure_url_names_the_chosen_style(tmp_path: Path) -> None:
    run = tmp_path / "20240101_000000_x"
    figure_styles.choose(run, "paper")
    try:
        assert figure_styles.figure_url(tmp_path, run.name, "eval/roc.png") == (
            "/figure/20240101_000000_x/eval/roc.png?style=paper"
        )
        assert figure_styles.chosen_style(run) is None  # no such style folder
    finally:
        figure_styles.choose(run, None)
    assert figure_styles.figure_url(tmp_path, run.name, "a b.png") == (
        "/figure/20240101_000000_x/a%20b.png"
    )
