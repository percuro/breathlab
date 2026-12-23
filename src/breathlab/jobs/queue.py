"""Persistent job queue in SQLite (survives restarts of UI and worker).

A job stores a *snapshot* of the resolved config at submission, so later edits of
the YAML file never change a queued run.

Life cycle (dev log M12): a job is *attached* to the breathlab instance that runs it
and stops when that instance ends, unless it was deliberately *detached*. Liveness is
tracked with counters ("beats") in this database, never by signalling a stored PID:
workers register as owners and count up, jobs count up themselves.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from breathlab.jobs.permissions import LocalPermissions, Permissions

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created          TEXT NOT NULL,
    user             TEXT NOT NULL,
    project          TEXT NOT NULL,
    name             TEXT NOT NULL,
    config_source    TEXT,
    base_dir         TEXT NOT NULL,
    config_json      TEXT NOT NULL,
    state            TEXT NOT NULL,
    started          TEXT,
    ended            TEXT,
    pid              INTEGER,
    run_dir          TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    error_id         TEXT
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state);
"""
# schema version 1 (PRAGMA user_version): life-cycle columns and the owners table
_COLUMNS_V1 = {
    "detached": "INTEGER NOT NULL DEFAULT 0",  # keeps running when its owner ends
    "origin": "TEXT",  # instance that submitted the job
    "owner": "TEXT",  # worker instance that runs it
    "beat": "INTEGER NOT NULL DEFAULT 0",  # counted up by the job process
    "end_reason": "TEXT",  # user | closed | owner_lost | lost
    "resumed_from": "INTEGER",  # job this one continues
}
_OWNERS = """
CREATE TABLE IF NOT EXISTS owners (
    id      TEXT PRIMARY KEY,
    kind    TEXT NOT NULL,
    started TEXT NOT NULL,
    beat    INTEGER NOT NULL DEFAULT 0
);
"""
SCHEMA_VERSION = 1

# reasons a job ended without finishing or failing
REASON_USER = "user"  # cancelled by a person
REASON_CLOSED = "closed"  # breathlab was closed
REASON_OWNER_LOST = "owner_lost"  # the worker vanished (killed UI)
REASON_LOST = "lost"  # the job process vanished
_INTERRUPTING = (REASON_CLOSED, REASON_OWNER_LOST, REASON_LOST)


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"  # stopped without a person's cancel; can be continued

    @property
    def finished(self) -> bool:
        return self not in (JobState.QUEUED, JobState.RUNNING)

    @property
    def resumable(self) -> bool:
        """Can be started again with the same settings: stopped, or failed (dev log
        R14: "Try again" after the cause was fixed; finished steps come from the
        cache)."""
        return self in (JobState.CANCELLED, JobState.INTERRUPTED, JobState.FAILED)


@dataclass(frozen=True)
class Job:
    id: int
    created: str
    user: str
    project: str
    name: str
    config_source: str | None
    base_dir: str
    config_json: str
    state: JobState
    started: str | None
    ended: str | None
    pid: int | None
    run_dir: str | None
    cancel_requested: bool
    error_id: str | None
    detached: bool = False
    origin: str | None = None
    owner: str | None = None
    beat: int = 0
    end_reason: str | None = None
    resumed_from: int | None = None

    @property
    def resolved_config(self) -> dict[str, Any]:
        return json.loads(self.config_json)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _row_to_job(row: sqlite3.Row) -> Job:
    data = dict(row)
    data["state"] = JobState(data["state"])
    data["cancel_requested"] = bool(data["cancel_requested"])
    data["detached"] = bool(data["detached"])
    return Job(**data)


@dataclass(frozen=True)
class Liveness:
    """What a job process looks at each round."""

    cancel_requested: bool
    detached: bool
    owner: str | None
    owner_beat: int | None  # None: the owner is not registered (any more)


class PermissionDenied(Exception):
    pass


# the order in which waiting jobs are taken: the user with the fewest running jobs first,
# then the oldest (simple fairness per user); the place shown to a waiting job uses it too
_NEXT = "ORDER BY (SELECT COUNT(*) FROM jobs r WHERE r.state = 'running' AND r.user = j.user), j.id"


class JobQueue:
    def __init__(self, db_path: Path, permissions: Permissions | None = None):
        self.db_path = db_path
        self.permissions = permissions or LocalPermissions()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute("PRAGMA journal_mode=WAL")
            self._migrate(con)

    @staticmethod
    def _migrate(con: sqlite3.Connection) -> None:
        """Create or upgrade the schema (idempotent; safe when two processes start)."""
        if con.execute("PRAGMA user_version").fetchone()[0] >= SCHEMA_VERSION:
            return
        con.execute("BEGIN IMMEDIATE")
        try:
            for statement in (_SCHEMA + _OWNERS).split(";"):
                if statement.strip():
                    con.execute(statement)
            present = {row["name"] for row in con.execute("PRAGMA table_info(jobs)")}
            for name, definition in _COLUMNS_V1.items():
                if name not in present:
                    con.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")
            con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.db_path, timeout=30, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            yield con
        finally:
            con.close()

    # -- submission and inspection ------------------------------------------
    def submit(
        self,
        *,
        name: str,
        project: str,
        user: str,
        resolved_config: dict[str, Any],
        base_dir: Path,
        config_source: Path | None = None,
        origin: str | None = None,
        detached: bool = False,
        resumed_from: int | None = None,
    ) -> int:
        """Queue a job. ``origin`` names the submitting instance: when that instance
        ends, its attached jobs that are still waiting leave the queue."""
        if not self.permissions.can(user, "submit", project):
            raise PermissionDenied(f"user may not submit jobs to project '{project}'")
        with self._connect() as con:
            cur = con.execute(
                "INSERT INTO jobs (created, user, project, name, config_source, base_dir,"
                " config_json, state, origin, detached, resumed_from)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    _now(),
                    user,
                    project,
                    name,
                    str(config_source) if config_source else None,
                    str(base_dir),
                    json.dumps(resolved_config, default=str),
                    JobState.QUEUED.value,
                    origin,
                    int(detached),
                    resumed_from,
                ),
            )
            return int(cur.lastrowid or 0)

    def resubmit(self, job_id: int, user: str, *, origin: str | None = None) -> int | None:
        """Continue a cancelled, interrupted or failed job: the same config snapshot as a
        new job (finished steps come from the node cache). None if it cannot be
        continued."""
        job = self.get(job_id)
        if job is None or not job.state.resumable:
            return None
        return self.submit(
            name=job.name,
            project=job.project,
            user=user,
            resolved_config=job.resolved_config,
            base_dir=Path(job.base_dir),
            config_source=Path(job.config_source) if job.config_source else None,
            origin=origin,
            resumed_from=job.id,
        )

    def first_created(self, job_id: int) -> str | None:
        """Creation time of the job a chain of continued jobs started with."""
        job = self.get(job_id)
        seen: set[int] = set()
        while job is not None and job.resumed_from is not None and job.id not in seen:
            seen.add(job.id)
            earlier = self.get(job.resumed_from)
            if earlier is None:
                break
            job = earlier
        return job.created if job else None

    def get(self, job_id: int) -> Job | None:
        with self._connect() as con:
            row = con.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def list(self, *, states: list[JobState] | None = None, limit: int = 50) -> list[Job]:
        query, args = "SELECT * FROM jobs", []
        if states:
            query += f" WHERE state IN ({','.join('?' * len(states))})"
            args = [s.value for s in states]
        query += " ORDER BY id DESC LIMIT ?"
        with self._connect() as con:
            rows = con.execute(query, (*args, limit)).fetchall()
        return [_row_to_job(r) for r in rows]

    def waiting_place(self, job_id: int) -> tuple[int, int] | None:
        """(place, of how many) of a waiting job in the order the worker takes them as
        things stand (``claim_next``: the user with the fewest running jobs first, then
        the oldest; dev log R14); None when it does not wait."""
        with self._connect() as con:
            ids = [
                r["id"]
                for r in con.execute(
                    f"SELECT j.id FROM jobs j WHERE j.state = 'queued' {_NEXT}"
                ).fetchall()
            ]
        return (ids.index(job_id) + 1, len(ids)) if job_id in ids else None

    def remove_finished(self, keep: set[int] = frozenset()) -> int:  # type: ignore[assignment]
        """Remove finished jobs from the list (their run folders stay); a job another
        one continues and the jobs in ``keep`` stay. Returns how many were removed."""
        finished = [s.value for s in JobState if s.finished]
        with self._connect() as con:
            rows = con.execute(
                f"SELECT id FROM jobs WHERE state IN ({','.join('?' * len(finished))})"
                " AND id NOT IN (SELECT resumed_from FROM jobs WHERE resumed_from IS NOT NULL)",
                finished,
            ).fetchall()
            ids = [r["id"] for r in rows if r["id"] not in keep]
            con.executemany("DELETE FROM jobs WHERE id = ?", [(i,) for i in ids])
        return len(ids)

    # -- worker side ---------------------------------------------------------
    def claim_next(self, owner: str | None = None) -> Job | None:
        """Atomically take the next queued job: fewest running jobs per user first,
        then oldest (simple per-user fairness). ``owner`` is the claiming worker."""
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                row = con.execute(
                    f"SELECT j.id FROM jobs j WHERE j.state = 'queued' {_NEXT} LIMIT 1"
                ).fetchone()
                if row is None:
                    con.execute("COMMIT")
                    return None
                con.execute(
                    "UPDATE jobs SET state = 'running', started = ?, owner = ? WHERE id = ?",
                    (_now(), owner, row["id"]),
                )
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        return self.get(row["id"])

    def set_pid(self, job_id: int, pid: int) -> None:
        with self._connect() as con:
            con.execute("UPDATE jobs SET pid = ? WHERE id = ?", (pid, job_id))

    def set_run_dir(self, job_id: int, run_dir: Path) -> None:
        with self._connect() as con:
            con.execute("UPDATE jobs SET run_dir = ? WHERE id = ?", (str(run_dir), job_id))

    def finish(
        self,
        job_id: int,
        state: JobState,
        error_id: str | None = None,
        end_reason: str | None = None,
    ) -> None:
        """Set a final state (only for jobs that are not finished yet). A cancelled job
        whose stop was not asked for by a person is recorded as interrupted."""
        with self._connect() as con:
            if state == JobState.CANCELLED:
                row = con.execute("SELECT end_reason FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if ((row and row["end_reason"]) or end_reason) in _INTERRUPTING:
                    state = JobState.INTERRUPTED
            con.execute(
                "UPDATE jobs SET state = ?, ended = ?, error_id = COALESCE(?, error_id),"
                " end_reason = COALESCE(end_reason, ?)"
                " WHERE id = ? AND state IN ('queued', 'running')",
                (state.value, _now(), error_id, end_reason, job_id),
            )

    def request_cancel(self, job_id: int, user: str) -> JobState | None:
        """Cancel a queued job at once; flag a running one for the worker."""
        job = self.get(job_id)
        if job is None:
            return None
        if not self.permissions.can(user, "cancel", job.project, owner=job.user):
            raise PermissionDenied(f"user may not cancel job {job_id}")
        with self._connect() as con:
            if job.state == JobState.QUEUED:
                con.execute(
                    "UPDATE jobs SET state = 'cancelled', ended = ?, cancel_requested = 1,"
                    " end_reason = ? WHERE id = ? AND state = 'queued'",
                    (_now(), REASON_USER, job_id),
                )
            elif job.state == JobState.RUNNING:
                con.execute(
                    "UPDATE jobs SET cancel_requested = 1, end_reason = ? WHERE id = ?",
                    (REASON_USER, job_id),
                )
        updated = self.get(job_id)
        return updated.state if updated else None

    def is_cancel_requested(self, job_id: int) -> bool:
        with self._connect() as con:
            row = con.execute(
                "SELECT cancel_requested FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return bool(row and row["cancel_requested"])

    def request_stop(self, job_id: int, reason: str) -> None:
        """Ask a running job to stop for a reason other than a person's cancel (an
        earlier reason is kept)."""
        with self._connect() as con:
            con.execute(
                "UPDATE jobs SET cancel_requested = 1, end_reason = COALESCE(end_reason, ?)"
                " WHERE id = ? AND state = 'running'",
                (reason, job_id),
            )

    def set_detached(self, job_id: int, user: str, detached: bool) -> bool:
        """Let a job keep running when breathlab ends (or bind it again); False if the
        job does not exist or is finished."""
        job = self.get(job_id)
        if job is None or job.state.finished:
            return False
        if not self.permissions.can(user, "cancel", job.project, owner=job.user):
            raise PermissionDenied(f"user may not change job {job_id}")
        with self._connect() as con:
            con.execute("UPDATE jobs SET detached = ? WHERE id = ?", (int(detached), job_id))
        return True

    # -- liveness ------------------------------------------------------------
    def register_owner(self, owner: str, kind: str) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT OR REPLACE INTO owners (id, kind, started, beat) VALUES (?, ?, ?, 0)",
                (owner, kind, _now()),
            )

    def beat_owner(self, owner: str) -> None:
        with self._connect() as con:
            con.execute("UPDATE owners SET beat = beat + 1 WHERE id = ?", (owner,))

    def remove_owner(self, owner: str) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM owners WHERE id = ?", (owner,))

    def beat_job(self, job_id: int) -> Liveness:
        """Count the job's beat up and return what the job process has to react to."""
        with self._connect() as con:
            con.execute("UPDATE jobs SET beat = beat + 1 WHERE id = ?", (job_id,))
            row = con.execute(
                "SELECT j.cancel_requested, j.detached, j.owner, o.beat AS owner_beat"
                " FROM jobs j LEFT JOIN owners o ON o.id = j.owner WHERE j.id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            return Liveness(True, False, None, None)  # the job row is gone: stop
        return Liveness(
            bool(row["cancel_requested"]), bool(row["detached"]), row["owner"], row["owner_beat"]
        )

    def running_beats(self) -> dict[int, int]:
        """Beat of every running job (a worker watches the ones that are not its own)."""
        with self._connect() as con:
            rows = con.execute("SELECT id, beat FROM jobs WHERE state = 'running'").fetchall()
        return {int(row["id"]): int(row["beat"]) for row in rows}

    def release(self, owner: str) -> list[int]:
        """The instance ``owner`` ends: its attached waiting jobs leave the queue and its
        attached running jobs are asked to stop. Returns the running jobs asked."""
        with self._connect() as con:
            con.execute(
                "UPDATE jobs SET state = 'interrupted', ended = ?, end_reason = ?"
                " WHERE state = 'queued' AND origin = ? AND detached = 0",
                (_now(), REASON_CLOSED, owner),
            )
            rows = con.execute(
                "SELECT id FROM jobs WHERE state = 'running' AND owner = ? AND detached = 0",
                (owner,),
            ).fetchall()
            con.execute(
                "UPDATE jobs SET cancel_requested = 1, end_reason = COALESCE(end_reason, ?)"
                " WHERE state = 'running' AND owner = ? AND detached = 0",
                (REASON_CLOSED, owner),
            )
        return [int(row["id"]) for row in rows]
