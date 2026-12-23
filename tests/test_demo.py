"""The demo project (dev log M25 A): synthetic data made by breathlab, every card ready,
the quick check runs, marked as synthetic in the report and the app."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from breathlab import paths
from breathlab.cli import app
from breathlab.demo import GROUPS, PERSONS, make_demo
from breathlab.planning.project import ProjectState
from breathlab.runner import execute_run
from breathlab.ui.journey import card_states
from breathlab.ui.start import facts_groups, facts_names


def test_the_demo_project_is_ready_and_marked(tmp_path: Path) -> None:
    project = make_demo(tmp_path / "demo")
    data = tmp_path / "demo" / "data"
    assert sorted(p.name for p in data.iterdir()) == sorted(GROUPS)
    assert len(list(data.rglob("*.nos"))) == 2 * PERSONS
    raw = yaml.safe_load(project.read_text(encoding="utf-8"))
    assert raw["project"]["synthetic"] is True
    state = ProjectState(project)
    assert state.ok, state.problems
    groups = facts_groups(state.config)
    facts = {
        "names": facts_names(state.config),
        "groups": groups,
        "timepoints": list((groups.get("timepoints") or {}).keys()),
        "occasions": groups.get("occasions"),
    }
    assert set(card_states(state, facts).values()) == {"ready"}
    assert make_demo(tmp_path / "demo") == project  # kept unless made fresh
    (project.parent / "marker").write_text("x", encoding="utf-8")
    make_demo(tmp_path / "demo", fresh=True)
    assert not (project.parent / "marker").exists()


def test_the_demo_quick_check_runs_and_says_synthetic(tmp_path: Path) -> None:
    outcome = execute_run(make_demo(tmp_path / "demo"))
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "Synthetic demo data made by breathlab - not a study" in report
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert "pooled OOF AUC" in log


def test_demo_cli_makes_it_in_the_data_home() -> None:
    result = CliRunner().invoke(app, ["demo"])
    assert result.exit_code == 0, result.output
    assert (paths.data_home() / "demo" / "project.yaml").is_file()
    assert "not a study" in result.output


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_start_page_opens_the_demo() -> None:
    from nicegui.testing import user_simulation

    from breathlab.ui.app import Ctx, create_root

    ctx = Ctx(ProjectState())
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        await user.should_see("Try it with demo data", retries=50)
        user.find(marker="demo").click()
        await user.should_see(marker="synthetic", retries=200)
    assert ctx.state.config is not None and ctx.state.config.project.synthetic
