"""Reproducibility check of a finished run (dev log M25 D, R9): its settings once more,
without the cache, and a comparison of every result table.

``breathlab rerun`` and the Results page share this. A queued check is remembered in
``<BREATHLAB_HOME>/reproductions.json`` (run folder -> job), so the finished run's page
can show the answer when the job is done; nothing is written into the finished run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from breathlab import paths
from breathlab.config import LoadedConfig


@dataclass
class Repeat:
    """What a repetition of a run needs: its config and where to read relative paths."""

    loaded: LoadedConfig
    resolved: dict[str, Any]
    base_dir: Path
    source: Path | None


def repeat_config(run_dir: Path, *, cache: bool = False) -> Repeat:
    """The settings of ``run_dir`` for a repetition; without the cache unless asked (a
    cached step would make the answer trivially "identical"). Raises ``FileNotFoundError``
    without ``config.yaml`` and ``ConfigError`` when the settings no longer load."""
    from breathlab.config import config_from_resolved
    from breathlab.runs import RunDir, source_of

    earlier = RunDir(run_dir)
    if not earlier.config_file.is_file():
        raise FileNotFoundError("this folder has no config.yaml (not a run folder?)")
    resolved = earlier.read_config()
    if not cache:
        resolved["output"] = {**(resolved.get("output") or {}), "cache": False}
    source, base_dir = source_of(run_dir)
    loaded = config_from_resolved(resolved, base_dir, source)
    return Repeat(loaded, resolved, base_dir, source)


def _record_file() -> Path:
    return paths.data_home() / "reproductions.json"


def _key(run_dir: Path) -> str:
    return str(Path(run_dir).expanduser().resolve())


def _records() -> dict[str, Any]:
    try:
        data = json.loads(_record_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def record(run_dir: Path, job_id: int) -> None:
    """Remember that job ``job_id`` repeats ``run_dir`` (a newer check replaces it)."""
    from breathlab.pipeline.executor import atomic_write_json

    data = _records()
    data[_key(run_dir)] = {"job": job_id, "requested": datetime.now().isoformat(timespec="seconds")}
    atomic_write_json(_record_file(), data)


def recorded_jobs() -> set[int]:
    """The jobs of the reproducibility checks remembered (kept in the job list)."""
    return {
        entry["job"]
        for entry in _records().values()
        if isinstance(entry, dict) and isinstance(entry.get("job"), int)
    }


def status(run_dir: Path) -> dict[str, Any] | None:
    """The last check of ``run_dir`` - as the original or as its repetition: None when
    there is none (or its job is gone), else ``{"job", "state", "original", "again",
    "result"}``; ``result`` (see :func:`breathlab.runs.reproduction`) once the repetition
    is done."""
    from breathlab.jobs import JobQueue
    from breathlab.runs import reproduction

    records = _records()
    key = _key(run_dir)
    queue = JobQueue(paths.jobs_db())
    candidates = [(key, records.get(key))] + [(k, v) for k, v in records.items() if k != key]
    for original, entry in candidates:
        if not isinstance(entry, dict) or not isinstance(entry.get("job"), int):
            continue
        job = queue.get(entry["job"])
        if job is None:
            continue
        again = Path(job.run_dir) if job.run_dir else None
        if original != key and (again is None or _key(again) != key):
            continue  # a check of another run
        found: dict[str, Any] = {
            "job": job.id,
            "state": job.state.value,
            "original": Path(original),
            "again": again,
            "result": None,
        }
        if job.state.value == "done" and again is not None and again.is_dir():
            found["result"] = reproduction(Path(original), again)
        return found
    return None
