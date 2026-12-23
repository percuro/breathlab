"""Operation of runs, tables, queue, recent projects and saved formats (dev log R14).
Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from breathlab import paths
from breathlab.jobs import JobQueue, JobState
from breathlab.runs import RunInUse, delete_run, extended_by, read_label, write_label


def _run(name: str, **manifest: object) -> Path:
    run = paths.runs_dir() / name
    (run / "shareable" / "report" / "tables").mkdir(parents=True)
    (run / "manifest.json").write_text(
        json.dumps({"state": "done", "seed": 1, **manifest}), encoding="utf-8"
    )
    tables = run / "shareable" / "report" / "tables"
    (tables / "00_discrimination.csv").write_text("estimate,value\nauc,0.81\n", "utf-8")
    (tables / "01_models.csv").write_text("model,auc\nLDA,0.7\n", "utf-8")
    index = [
        {"file": "00_discrimination.csv", "title": "Discrimination", "notes": ""},
        {"file": "01_models.csv", "title": "Model comparison", "notes": ""},
    ]
    (tables / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return run


def test_label_archive_and_delete_a_run() -> None:
    run = _run("20260101-000000_study")
    later = _run("20260102-000000_study", extends={"run": run.name, "added": ["CNN"]})
    assert read_label(run) == {}
    write_label(run, name="first try", note="before the new sensor")
    write_label(run, archived=True)
    assert read_label(run) == {
        "name": "first try",
        "note": "before the new sensor",
        "archived": True,
    }
    write_label(run, archived=False, note="")
    assert read_label(run) == {"name": "first try"}
    assert json.loads((run / "manifest.json").read_text("utf-8"))["state"] == "done"
    assert extended_by(run) == [later.name]
    with pytest.raises(RunInUse):
        delete_run(run, {str(run)})
    with pytest.raises(RunInUse):
        delete_run(paths.runs_dir(), set())  # not a run folder
    delete_run(run, set())
    assert not run.exists() and later.exists()


def test_tables_are_found_by_title() -> None:
    from breathlab.report.summary import report_tables

    run = _run("20260101-000000_study")
    assert [e["title"] for _p, e in report_tables(run)] == ["Discrimination", "Model comparison"]
    assert [e["title"] for _p, e in report_tables(run, "MODEL")] == ["Model comparison"]


def _submit(queue: JobQueue, name: str = "study", user: str = "u") -> int:
    return queue.submit(
        name=name, project="p", user=user, resolved_config={"name": name}, base_dir=Path()
    )


def test_queue_place_retry_and_clearing() -> None:
    queue = JobQueue(paths.jobs_db())
    first, second, third = (_submit(queue) for _ in range(3))
    assert queue.waiting_place(second) == (2, 3)
    claimed = queue.claim_next("w")
    assert claimed is not None and claimed.id == first
    assert queue.waiting_place(second) == (1, 2) and queue.waiting_place(first) is None
    queue.finish(first, JobState.FAILED, error_id="abc")
    again = queue.resubmit(first, "u")  # "Try again" for a failed job
    assert again is not None and queue.get(again).resumed_from == first
    for job in (second, third):
        queue.claim_next("w")
        queue.finish(job, JobState.DONE)
    removed = queue.remove_finished(keep={third})
    # the failed job is kept while another one continues it; 'keep' stays as well
    assert removed == 1
    assert {j.id for j in queue.list()} == {first, third, again}


def test_the_place_follows_the_order_the_worker_takes() -> None:
    """Code review 2026-12-04: the place counted by age, but the worker takes the job of
    the user with the fewest running jobs first."""
    queue = JobQueue(paths.jobs_db())
    running, waiting = _submit(queue, user="a"), _submit(queue, user="a")
    other = _submit(queue, user="b")
    assert queue.claim_next("w").id == running
    assert queue.waiting_place(other) == (1, 2) and queue.waiting_place(waiting) == (2, 2)
    assert queue.claim_next("w").id == other


def test_a_project_can_leave_the_recent_list(tmp_path: Path) -> None:
    from breathlab.ui.start import forget_project, recent_projects, remember_project

    study = paths.data_home() / "studies" / "asthma" / "config.yaml"
    study.parent.mkdir(parents=True)
    study.write_text("name: asthma\n", encoding="utf-8")
    other = tmp_path / "elsewhere" / "config.yaml"
    other.parent.mkdir()
    other.write_text("name: x\n", encoding="utf-8")
    remember_project(other)
    assert set(recent_projects()) == {study.resolve(), other.resolve()}
    forget_project(study)  # a project in the default place is not added back
    forget_project(other)
    assert recent_projects() == []
    assert study.is_file() and other.is_file()
    remember_project(study)
    assert recent_projects() == [study.resolve()]


def test_a_saved_format_can_be_deleted() -> None:
    from breathlab.io.formats.library import (
        delete_description,
        parse_description,
        save_description,
        user_dir,
        user_library,
    )

    description = parse_description(
        {
            "id": "mytxt",
            "data": {
                "delimiter": ",",
                "columns": [{"index": 0}, {"index": 1}],
                "sample_interval_s": 0.5,
            },
        }
    )
    save_description(description, user_dir())
    assert "mytxt" in user_library()
    assert delete_description("mytxt") and "mytxt" not in user_library()
    assert not delete_description("mytxt")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_results_page_names_archives_and_filters() -> None:
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    run = _run("20260101-000000_study")
    _run("20260102-000000_study")
    write_label(run, name="first try", note="before the new sensor")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see(marker="run-select", retries=50)
        await user.should_see("Plan")
        await user.should_see("not locked")
        user.find(marker="table-filter").type("model")
        await user.should_see("Model comparison")
        await user.should_see(marker="csv-01_models")
    write_label(run, archived=True)
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("Show archived runs (1)", retries=50)
