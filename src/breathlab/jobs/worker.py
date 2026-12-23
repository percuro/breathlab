"""Worker: takes jobs from the queue and runs each in its own subprocess.

The worker is the *owner* of the jobs it runs: it counts a beat in the job database every
round, and when it stops, the jobs attached to it stop too; detached jobs keep running
(dev log M12).
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from breathlab import paths, resources
from breathlab.jobs import proc
from breathlab.jobs.codes import EXIT_CANCELLED, EXIT_DONE, GRACE, OWNER_TIMEOUT
from breathlab.jobs.queue import REASON_LOST, JobQueue, JobState
from breathlab.privacy import get_logger

# Technical value, not an analysis parameter (dev log M12).
LOST_SECONDS = 30.0  # a running job of another worker without a beat for this long is lost

_INSTANCE = uuid.uuid4().hex


def instance_id() -> str:
    """Identity of this breathlab process: the origin of the jobs it submits and the
    owner of the jobs its worker runs."""
    return _INSTANCE


@dataclass
class _Running:
    process: subprocess.Popen[bytes]
    log: IO[bytes]
    cancel_seen: float | None = None
    killed: bool = False


@dataclass
class Worker:
    queue: JobQueue
    max_parallel: int | None = None  # None: the setting of this installation, every round
    cpus: int | None = None  # core budget of this worker; None: resources.budget()
    poll_interval: float = 1.0
    grace_seconds: float = GRACE
    owner_timeout: float = OWNER_TIMEOUT
    lost_seconds: float = LOST_SECONDS
    log_dir: Path = field(default_factory=paths.jobs_log_dir)
    running: dict[int, _Running] = field(default_factory=dict)
    owner: str = field(default_factory=instance_id)
    kind: str = "worker"
    _registered: bool = False
    _others: dict[int, tuple[int, int]] = field(default_factory=dict)  # job -> (beat, rounds)

    def limits(self) -> tuple[int, int]:
        """Jobs at the same time and the cores of each (dev log R8): the budget is shared,
        and there are never more jobs than cores in it. Read every round, so a changed
        setting applies to the next job without a restart."""
        total = resources.budget() if self.cpus is None else max(1, self.cpus)
        jobs = resources.parallel_jobs() if self.max_parallel is None else self.max_parallel
        jobs = max(1, min(jobs, total))
        return jobs, resources.share(total, jobs)

    def _spawn(self, job_id: int, cpus: int) -> None:
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
        env[resources.ENV_CPUS] = str(cpus)  # the job's share; kept while it runs
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = (self.log_dir / f"job-{job_id}.log").open("ab")
        from breathlab.app import job_command

        process = subprocess.Popen(
            [
                *job_command(),
                str(job_id),
                "--db",
                str(self.queue.db_path),
                "--poll",
                str(self.poll_interval),
                "--grace",
                str(self.grace_seconds),
                "--owner-timeout",
                str(self.owner_timeout),
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            **proc.spawn_options(),  # own process group: a hard stop reaches its helpers
        )
        self.queue.set_pid(job_id, process.pid)
        self.running[job_id] = _Running(process, log)
        get_logger().info("job %d started (pid %d, %d cores)", job_id, process.pid, cpus)

    def _reap(self) -> None:
        for job_id, entry in list(self.running.items()):
            code = entry.process.poll()
            if code is None:
                continue
            entry.log.close()
            del self.running[job_id]
            fallback = {EXIT_DONE: JobState.DONE, EXIT_CANCELLED: JobState.CANCELLED}.get(
                code, JobState.CANCELLED if entry.cancel_seen else JobState.FAILED
            )
            self.queue.finish(job_id, fallback)  # no-op if the job recorded its own state
            get_logger().info("job %d ended (exit code %d)", job_id, code)

    def _handle_cancellations(self) -> None:
        """A job stops by itself when its cancel flag is set and ends its own process tree
        after the grace period; only a job that did neither is stopped from here."""
        now = time.monotonic()
        for job_id, entry in self.running.items():
            if entry.cancel_seen is None:
                if self.queue.is_cancel_requested(job_id):
                    entry.cancel_seen = now
            elif not entry.killed and now - entry.cancel_seen > 2 * self.grace_seconds:
                proc.kill_tree(entry.process)
                entry.killed = True

    def _watch_others(self) -> None:
        """Running jobs that are not children of this worker: one whose beat stands still
        (its process and its worker are gone) is recorded as interrupted. Silence is
        counted in this worker's rounds, so a clock jump after sleep cannot trigger it."""
        beats = self.queue.running_beats()
        for job_id, beat in beats.items():
            if job_id in self.running:
                continue
            seen = self._others.get(job_id)
            if seen is None or seen[0] != beat:
                self._others[job_id] = (beat, 0)
            elif (seen[1] + 1) * self.poll_interval > self.lost_seconds:
                self.queue.finish(job_id, JobState.INTERRUPTED, end_reason=REASON_LOST)
                get_logger().info("job %d has no running process: interrupted", job_id)
            else:
                self._others[job_id] = (beat, seen[1] + 1)
        for job_id in set(self._others) - set(beats):
            del self._others[job_id]

    def step(self) -> int:
        """One scheduling round; returns the number of newly started jobs."""
        if not self._registered:
            self.queue.register_owner(self.owner, self.kind)
            self._registered = True
        self.queue.beat_owner(self.owner)
        self._reap()
        self._handle_cancellations()
        self._watch_others()
        started = 0
        jobs, cpus = self.limits()
        while len(self.running) < jobs:
            job = self.queue.claim_next(self.owner)
            if job is None:
                break
            self._spawn(job.id, cpus)
            started += 1
        return started

    def shutdown(self) -> None:
        """The worker ends: its attached jobs are asked to stop and waited for (a job
        that does not return is stopped hard); detached jobs are left running."""
        asked = [job_id for job_id in self.queue.release(self.owner) if job_id in self.running]
        deadline = time.monotonic() + 2 * self.grace_seconds
        while any(job_id in self.running for job_id in asked) and time.monotonic() < deadline:
            self.queue.beat_owner(self.owner)
            self._reap()
            time.sleep(min(self.poll_interval, 0.2))
        for job_id in asked:
            entry = self.running.get(job_id)
            if entry is not None:
                entry.cancel_seen = time.monotonic()
                proc.kill_tree(entry.process)
                entry.process.wait()
        self._reap()
        for entry in self.running.values():  # detached: keep running without this worker
            entry.log.close()
        self.running.clear()
        self.queue.remove_owner(self.owner)
        self._registered = False

    def run(self, *, once: bool = False, stop: threading.Event | None = None) -> None:
        """Process jobs until ``stop`` is set; with ``once``, stop when idle."""
        stop = stop or threading.Event()
        try:
            while not stop.is_set():
                self.step()
                if once and not self.running:
                    remaining = self.queue.list(states=[JobState.QUEUED], limit=1)
                    if not remaining:
                        break
                stop.wait(self.poll_interval)
        finally:
            self.shutdown()
