import sqlite3
import time
from pathlib import Path

import pytest
from conftest import DEMO_SMALL

from breathlab import paths
from breathlab.config import load_config
from breathlab.jobs import JobQueue, JobState, PermissionDenied, Worker
from breathlab.runs import RunDir


def submit(queue: JobQueue, config: Path, user: str = "alice") -> int:
    loaded = load_config(config)
    return queue.submit(
        name=loaded.config.name,
        project=loaded.config.project.name,
        user=user,
        resolved_config=loaded.resolved,
        base_dir=loaded.base_dir,
        config_source=loaded.source,
    )


def wait_for(predicate, timeout: float = 60.0, interval: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(interval)
    return False


def test_queue_submit_claim_finish(tmp_path: Path, write_config) -> None:
    queue = JobQueue(tmp_path / "jobs.db")
    job_id = submit(queue, write_config(DEMO_SMALL))
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.QUEUED
    assert job.resolved_config["pipeline"]["steps"][0]["id"] == "data"  # snapshot

    claimed = queue.claim_next()
    assert claimed is not None and claimed.id == job_id and claimed.state == JobState.RUNNING
    assert queue.claim_next() is None
    queue.finish(job_id, JobState.DONE)
    queue.finish(job_id, JobState.FAILED)  # finished jobs are not overwritten
    assert queue.get(job_id).state == JobState.DONE  # type: ignore[union-attr]


def test_queue_fairness_between_users(tmp_path: Path, write_config) -> None:
    queue = JobQueue(tmp_path / "jobs.db")
    config = write_config(DEMO_SMALL)
    a1 = submit(queue, config, "alice")
    a2 = submit(queue, config, "alice")
    b1 = submit(queue, config, "bob")
    assert queue.claim_next().id == a1  # type: ignore[union-attr]
    assert queue.claim_next().id == b1  # type: ignore[union-attr]  # alice already running
    assert queue.claim_next().id == a2  # type: ignore[union-attr]


def test_cancel_queued_job(tmp_path: Path, write_config) -> None:
    queue = JobQueue(tmp_path / "jobs.db")
    job_id = submit(queue, write_config(DEMO_SMALL))
    assert queue.request_cancel(job_id, "alice") == JobState.CANCELLED
    assert queue.claim_next() is None
    assert queue.request_cancel(999, "alice") is None


def test_permissions_are_consulted(tmp_path: Path, write_config) -> None:
    class Deny:
        def can(self, user, action, project, *, owner=None) -> bool:
            return False

    queue = JobQueue(tmp_path / "jobs.db", permissions=Deny())
    with pytest.raises(PermissionDenied):
        submit(queue, write_config(DEMO_SMALL))


def test_worker_runs_job_in_subprocess(write_config, breathlab_home: Path) -> None:
    queue = JobQueue(paths.jobs_db())
    job_id = submit(queue, write_config(DEMO_SMALL))
    Worker(queue, poll_interval=0.1).run(once=True)
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.DONE, (
        paths.jobs_log_dir() / f"job-{job_id}.log"
    ).read_text(encoding="utf-8")
    run = RunDir(Path(job.run_dir))  # type: ignore[arg-type]
    manifest = run.read_manifest()
    assert manifest["job_id"] == job_id
    assert manifest["state"] == "done"
    assert run.path.parent == breathlab_home / "runs"


def test_worker_cancels_running_job(write_config) -> None:
    queue = JobQueue(paths.jobs_db())
    config = write_config(
        "pipeline: {steps: [{id: wait, step: demo.wait, params: {seconds: 60}}]}\n"
    )
    job_id = submit(queue, config)
    worker = Worker(queue, poll_interval=0.1, grace_seconds=20)
    worker.step()
    assert wait_for(lambda: queue.get(job_id).run_dir is not None)  # type: ignore[union-attr]
    run = RunDir(Path(queue.get(job_id).run_dir))  # type: ignore[arg-type, union-attr]
    assert wait_for(
        lambda: (run.read_status() or {}).get("nodes", {}).get("wait", {}).get("state") == "running"
    )
    queue.request_cancel(job_id, "alice")
    assert wait_for(lambda: worker.step() is not None and not worker.running, timeout=30)
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.CANCELLED
    assert run.read_manifest()["state"] == "cancelled"


# --- life cycle (dev log M12) ----------------------------------------------------------

WAIT = "pipeline: {steps: [{id: wait, step: demo.wait, params: {seconds: 120}}]}\n"


def start_waiting_job(queue: JobQueue, config: Path, **worker_options) -> tuple[int, Worker]:
    """A job that sits in its wait step, started by a fresh worker."""
    job_id = submit(queue, config)
    options = {"poll_interval": 0.1, "grace_seconds": 5, **worker_options}
    worker = Worker(queue, **options)
    # the worker keeps running its rounds while the job starts (its beat is the job's
    # sign of life)
    assert wait_for(
        lambda: worker.step() is not None and queue.get(job_id).run_dir is not None  # type: ignore[union-attr]
    )
    run = RunDir(Path(queue.get(job_id).run_dir))  # type: ignore[arg-type, union-attr]
    assert wait_for(
        lambda: (
            worker.step() is not None
            and (run.read_status() or {}).get("nodes", {}).get("wait", {}).get("state") == "running"
        )
    )
    return job_id, worker


def test_old_job_database_is_upgraded(tmp_path: Path) -> None:
    db = tmp_path / "jobs.db"
    with sqlite3.connect(db) as con:  # the schema before the life-cycle columns
        con.execute(
            "CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT NOT NULL,"
            " user TEXT NOT NULL, project TEXT NOT NULL, name TEXT NOT NULL, config_source TEXT,"
            " base_dir TEXT NOT NULL, config_json TEXT NOT NULL, state TEXT NOT NULL,"
            " started TEXT, ended TEXT, pid INTEGER, run_dir TEXT,"
            " cancel_requested INTEGER NOT NULL DEFAULT 0, error_id TEXT)"
        )
        con.execute(
            "INSERT INTO jobs (created, user, project, name, base_dir, config_json, state)"
            " VALUES ('2026-01-01T00:00:00', 'alice', 'p', 'old', '.', '{}', 'done')"
        )
    queue = JobQueue(db)
    job = queue.get(1)
    assert job is not None and job.name == "old" and job.state == JobState.DONE
    assert job.detached is False and job.end_reason is None and job.resumed_from is None
    JobQueue(db)  # opening again changes nothing
    with sqlite3.connect(db) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == 1


def test_closing_stops_attached_jobs(write_config) -> None:
    queue = JobQueue(paths.jobs_db())
    config = write_config(WAIT)
    job_id, worker = start_waiting_job(queue, config)
    process = worker.running[job_id].process
    waiting = queue.submit(
        name="later",
        project="p",
        user="alice",
        resolved_config=load_config(config).resolved,
        base_dir=config.parent,
        origin=worker.owner,
    )
    foreign = submit(queue, config)  # queued by someone else: stays in the queue
    worker.shutdown()
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.INTERRUPTED and job.end_reason == "closed"
    assert process.poll() is not None  # the job process has ended
    assert queue.get(waiting).state == JobState.INTERRUPTED  # type: ignore[union-attr]
    assert queue.get(foreign).state == JobState.QUEUED  # type: ignore[union-attr]


def test_detached_job_survives_and_can_still_be_cancelled(write_config) -> None:
    queue = JobQueue(paths.jobs_db())
    job_id, worker = start_waiting_job(queue, write_config(WAIT), owner_timeout=1.0)
    process = worker.running[job_id].process
    assert queue.set_detached(job_id, "alice", True)
    worker.shutdown()
    time.sleep(2.5)  # longer than the owner timeout: a detached job does not care
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.RUNNING and process.poll() is None
    # a new worker (breathlab started again) leaves the living job alone ...
    other = Worker(queue, poll_interval=0.1, lost_seconds=1.0, owner="second")
    for _ in range(20):
        other.step()
        time.sleep(0.1)
    assert queue.get(job_id).state == JobState.RUNNING  # type: ignore[union-attr]
    # ... and a cancel still reaches it, although it is nobody's child any more
    queue.request_cancel(job_id, "alice")
    assert wait_for(lambda: queue.get(job_id).state.finished, timeout=30)  # type: ignore[union-attr]
    assert queue.get(job_id).state == JobState.CANCELLED  # type: ignore[union-attr]
    process.wait(timeout=30)


def test_attached_job_stops_when_its_worker_vanishes(write_config) -> None:
    queue = JobQueue(paths.jobs_db())
    job_id, worker = start_waiting_job(queue, write_config(WAIT), owner_timeout=1.0)
    process = worker.running[job_id].process
    # the worker never runs another round: for the job its owner has gone silent
    assert wait_for(lambda: queue.get(job_id).state.finished, timeout=30)  # type: ignore[union-attr]
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.INTERRUPTED and job.end_reason == "owner_lost"
    process.wait(timeout=30)
    worker.shutdown()


def test_running_row_without_a_process_becomes_interrupted(tmp_path: Path, write_config) -> None:
    queue = JobQueue(tmp_path / "jobs.db")
    job_id = submit(queue, write_config(DEMO_SMALL))
    assert queue.claim_next("crashed-worker") is not None  # claimed, never started
    worker = Worker(queue, poll_interval=0.1, lost_seconds=0.5, owner="next")
    assert wait_for(
        lambda: worker.step() is not None and queue.get(job_id).state.finished,  # type: ignore[union-attr]
        timeout=10,
    )
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.INTERRUPTED and job.end_reason == "lost"
    worker.shutdown()


def test_job_that_ignores_the_cancel_ends_its_own_process_tree(write_config) -> None:
    queue = JobQueue(paths.jobs_db())
    config = write_config(
        "pipeline: {steps: [{id: wait, step: demo.wait, params: {seconds: 120, deaf: true}}]}\n"
    )
    job_id = submit(queue, config)
    worker = Worker(queue, poll_interval=0.1, grace_seconds=1.0)
    worker.step()
    assert wait_for(lambda: queue.get(job_id).run_dir is not None)  # type: ignore[union-attr]
    process = worker.running[job_id].process
    time.sleep(1.0)  # inside the step that has no cancellation point
    queue.request_cancel(job_id, "alice")
    process.wait(timeout=30)
    assert queue.get(job_id).state == JobState.CANCELLED  # type: ignore[union-attr]
    worker.shutdown()


def test_continue_reuses_finished_steps(write_config) -> None:
    queue = JobQueue(paths.jobs_db())
    config = write_config(
        DEMO_SMALL + "    - {id: wait, step: demo.wait, params: {seconds: 120}}\n"
    )
    job_id, worker = start_waiting_job(queue, config)
    first_run = RunDir(Path(queue.get(job_id).run_dir))  # type: ignore[arg-type, union-attr]
    done = {k for k, n in first_run.read_status()["nodes"].items() if n["state"] == "done"}  # type: ignore[index]
    assert done
    worker.shutdown()
    assert queue.get(job_id).state == JobState.INTERRUPTED  # type: ignore[union-attr]

    again = queue.resubmit(job_id, "alice")
    assert again is not None and queue.get(again).resumed_from == job_id  # type: ignore[union-attr]
    assert queue.first_created(again) == queue.get(job_id).created  # type: ignore[union-attr]
    worker = Worker(queue, poll_interval=0.1, grace_seconds=5)
    worker.step()
    assert wait_for(lambda: queue.get(again).run_dir is not None)  # type: ignore[union-attr]
    run = RunDir(Path(queue.get(again).run_dir))  # type: ignore[arg-type, union-attr]
    assert wait_for(
        lambda: (run.read_status() or {}).get("nodes", {}).get("wait", {}).get("state") == "running"
    )
    nodes = run.read_status()["nodes"]  # type: ignore[index]
    cached = {k for k, n in nodes.items() if n["state"] == "cached"}
    assert "cv" in cached and cached <= done  # every cacheable step is reused
    assert {nodes[k]["state"] for k in done - cached} == {"done"}  # e.g. the report step
    worker.shutdown()
    assert queue.resubmit(999, "alice") is None


def test_finished_job_cannot_be_continued_or_detached(tmp_path: Path, write_config) -> None:
    queue = JobQueue(tmp_path / "jobs.db")
    job_id = submit(queue, write_config(DEMO_SMALL))
    queue.claim_next()
    queue.finish(job_id, JobState.DONE)
    assert queue.resubmit(job_id, "alice") is None
    assert queue.set_detached(job_id, "alice", True) is False


def test_ingest_key_of_a_continued_job_uses_the_first_date(
    tmp_path: Path, write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    from breathlab.io.steps import KEY_DATE_ENV, IngestMeasurements
    from breathlab.pipeline import StepContext

    (tmp_path / "data").mkdir()
    loaded = load_config(
        write_config(
            f"""
            name: t
            sources:
              - {{id: s, root: {tmp_path / "data"}, reader: nos, include: "**/*.nos",
                 layouts: ["**/{{subject_id}}.nos"]}}
            pipeline: {{steps: [{{id: m, step: ingest.measurements}}]}}
            """
        )
    )
    ctx = StepContext(node_id="m", seed=0, config=loaded.config)
    today = IngestMeasurements().cache_salt(ctx)
    monkeypatch.setenv(KEY_DATE_ENV, "2001-02-03")
    earlier = IngestMeasurements().cache_salt(ctx)
    assert earlier != today
    assert IngestMeasurements().cache_salt(ctx) == earlier  # the same on any later day
