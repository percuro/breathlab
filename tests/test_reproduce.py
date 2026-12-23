"""Reproducibility check and cross-project comparison on the Results page (dev log R9).
Synthetic data only."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from nicegui.testing import user_simulation
from test_rerun import study_config
from typer.testing import CliRunner

from breathlab import paths, reproduce
from breathlab.cli import app
from breathlab.jobs import JobQueue, Worker
from breathlab.planning.project import ProjectState
from breathlab.runner import execute_run
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.views import compare_choices


def test_a_check_is_remembered_and_answered(tmp_path: Path, write_config) -> None:
    original = execute_run(study_config(tmp_path, write_config)).run.path
    assert reproduce.status(original) is None
    repeat = reproduce.repeat_config(original)
    assert repeat.resolved["output"]["cache"] is False  # else "identical" would be trivial
    queue = JobQueue(paths.jobs_db())
    job = queue.submit(
        name="again",
        project=repeat.loaded.config.project.name,
        user="alice",
        resolved_config=repeat.resolved,
        base_dir=repeat.base_dir,
        config_source=repeat.source,
    )
    reproduce.record(original, job)
    waiting = reproduce.status(original)
    assert waiting is not None and waiting["state"] == "queued" and waiting["result"] is None
    Worker(queue, poll_interval=0.1).run(once=True)
    done = reproduce.status(original)
    assert done is not None and done["state"] == "done"
    assert done["result"]["identical"], done["result"]["tables"]
    assert not (original / "reproduction.json").exists()  # the finished run stays as it was


def test_rerun_queue_is_remembered_for_the_results_page(tmp_path: Path, write_config) -> None:
    original = execute_run(study_config(tmp_path, write_config)).run.path
    result = CliRunner().invoke(app, ["rerun", str(original), "--queue"])
    assert result.exit_code == 0, result.output
    found = reproduce.status(original)
    assert found is not None and found["state"] == "queued"


def _run(root: Path, name: str, project: str | None) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    if project is not None:
        (folder / "manifest.json").write_text(json.dumps({"project": project}), encoding="utf-8")


def test_compare_lists_the_runs_of_other_projects(tmp_path: Path) -> None:
    root = tmp_path / "runs"
    _run(root, "20261101-100000_round1", "old study")
    _run(root, "20261130-100000_quick", "study")
    _run(root, "20261130-120000_full", "study")
    _run(root, "notes", None)  # not a run folder of breathlab
    choices = compare_choices(
        root, "20261130-120000_full", ["20261130-120000_full", "20261130-100000_quick"]
    )
    assert list(choices) == ["20261130-100000_quick", "20261101-100000_round1"]  # own first
    assert choices["20261101-100000_round1"].endswith("· project old study")


@pytest.mark.anyio
async def test_the_results_page_checks_reproducibility(tmp_path: Path, write_config) -> None:
    original = execute_run(study_config(tmp_path, write_config)).run.path
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("Check reproducibility", retries=50)
        user.find(marker="reproduce").click()
        found = reproduce.status(original)
        assert found is not None and found["state"] == "queued"
        await asyncio.to_thread(Worker(JobQueue(paths.jobs_db()), poll_interval=0.1).run, once=True)
        await user.open("/results")  # the newest run first: the repetition
        await user.should_see("This run repeats", retries=50)
        await user.should_see("Reproducible: all")
    again = reproduce.status(original)
    assert again is not None and again["again"] is not None
    assert reproduce.status(again["again"])["original"] == original.resolve()
