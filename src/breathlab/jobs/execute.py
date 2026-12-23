"""Entry point of one job process: ``python -m breathlab.jobs.execute <job id> --db <path>``.

Started by the worker in its own process group. A watcher thread counts the job's beat
in the job database and sets the cancel event when the cancel flag is set or when the
job is attached and its worker has gone silent; the pipeline then stops at the next
cancellation point. A step without one is ended after the grace period (dev log M12).
"""

from __future__ import annotations

import argparse
import os
import signal
import sqlite3
import sys
import threading
import time
from pathlib import Path

from breathlab.config import ConfigError, config_from_resolved
from breathlab.io.steps import KEY_DATE_ENV
from breathlab.jobs import proc
from breathlab.jobs.codes import (
    EXIT_CANCELLED,
    EXIT_DONE,
    EXIT_FAILED,
    EXIT_INVALID,
    GRACE,
    OWNER_TIMEOUT,
)
from breathlab.jobs.queue import REASON_CLOSED, REASON_OWNER_LOST, JobQueue, JobState
from breathlab.privacy import configure_console, get_logger, report_exception
from breathlab.runner import execute_run


def _watch(
    queue: JobQueue,
    job_id: int,
    cancel: threading.Event,
    done: threading.Event,
    interval: float,
    owner_timeout: float,
    grace: float,
) -> None:
    # Silence is counted in the job's own rounds, not in clock time: after the computer
    # slept, a clock may have jumped while neither the job nor its worker ran.
    owner_beat: int | None = None
    silent = 0  # rounds since the owner's beat last changed
    asked: float | None = None  # when the cancel event was first seen set
    first = True
    while not done.wait(interval):
        now = time.monotonic()
        try:
            view = queue.beat_job(job_id)
        except sqlite3.Error:
            continue  # a busy database must not stop the job
        if not cancel.is_set():
            if view.cancel_requested:
                cancel.set()
            elif view.detached or view.owner is None:
                first = True
            elif first or view.owner_beat != owner_beat:
                first, owner_beat, silent = False, view.owner_beat, 0
            else:
                silent += 1
                if silent * interval >= owner_timeout:
                    queue.request_stop(job_id, REASON_OWNER_LOST)
                    cancel.set()
        if cancel.is_set():
            asked = now if asked is None else asked
            if now - asked >= grace:
                queue.finish(job_id, JobState.CANCELLED)
                proc.end_own_tree(EXIT_CANCELLED)


def run_job(
    job_id: int,
    db: Path,
    poll_interval: float = 1.0,
    owner_timeout: float = OWNER_TIMEOUT,
    grace: float = GRACE,
) -> int:
    os.environ.setdefault("MPLBACKEND", "Agg")
    configure_console()
    queue = JobQueue(db)
    job = queue.get(job_id)
    if job is None:
        get_logger().error("job %s not found", job_id)
        return EXIT_INVALID
    if job.resumed_from is not None:  # continued job: same ingest key as the first one
        first = queue.first_created(job_id)
        if first:
            os.environ[KEY_DATE_ENV] = first[:10]
        get_logger().info("job %d continues job %d", job_id, job.resumed_from)
    cancel, done = threading.Event(), threading.Event()
    terminated = threading.Event()  # SIGTERM: the system or a person ends this process

    def on_term(*_: object) -> None:
        terminated.set()
        cancel.set()

    signal.signal(signal.SIGTERM, on_term)
    watcher = threading.Thread(
        target=_watch,
        args=(queue, job_id, cancel, done, poll_interval, owner_timeout, grace),
        daemon=True,
    )
    watcher.start()
    try:
        loaded = config_from_resolved(
            job.resolved_config,
            Path(job.base_dir),
            Path(job.config_source) if job.config_source else None,
        )
        outcome = execute_run(
            loaded,
            job_id=job_id,
            cancel_event=cancel,
            on_run_created=lambda run: queue.set_run_dir(job_id, run.path),
        )
    except ConfigError as exc:
        for problem in exc.problems:
            get_logger().error("%s", problem)
        queue.finish(job_id, JobState.FAILED)
        return EXIT_INVALID
    except Exception as exc:
        error_id = report_exception(exc)
        queue.finish(job_id, JobState.FAILED, error_id)
        return EXIT_FAILED
    finally:
        done.set()
    state = JobState(outcome.state)
    queue.finish(job_id, state, outcome.error_id, REASON_CLOSED if terminated.is_set() else None)
    return {JobState.DONE: EXIT_DONE, JobState.CANCELLED: EXIT_CANCELLED}.get(state, EXIT_FAILED)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="breathlab.jobs.execute")
    parser.add_argument("job_id", type=int)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--poll", type=float, default=1.0)
    parser.add_argument("--grace", type=float, default=GRACE)
    parser.add_argument("--owner-timeout", type=float, default=OWNER_TIMEOUT)
    args = parser.parse_args(argv)
    return run_job(args.job_id, args.db, args.poll, args.owner_timeout, args.grace)


if __name__ == "__main__":
    sys.exit(main())
