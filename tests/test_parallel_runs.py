"""Per-run GC-MS / GC-IMS steps in worker processes (dev log M23 D): the same tables
as one after the other, failures reported, the number of workers. Synthetic data only."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from test_gcms import config, study

from breathlab.preprocess.gcms_steps import MAX_DEFAULT, MIN_PARALLEL, N_JOBS_ENV, worker_count
from breathlab.resources import ENV_CPUS, machine_cores
from breathlab.runner import execute_run

STEPS = """    - {id: crop, params: {rt_min: 90, mz_min: 35, mz_max: 120}}
    - {id: baseline, params: {lam: 1.0e6, p: 0.001}}
    - {id: grid, params: {start: 90, end: 660, width: 30, mz_min: 35, mz_max: 120}}
    - {id: data, params: {contrast: case_vs_control}}"""


def test_worker_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(N_JOBS_ENV, raising=False)
    assert worker_count(MIN_PARALLEL - 1) == 1
    assert worker_count(100) >= 1
    assert worker_count(MIN_PARALLEL) <= MIN_PARALLEL
    assert worker_count(1000) <= MAX_DEFAULT  # each worker costs memory
    monkeypatch.setenv(N_JOBS_ENV, "1")
    assert worker_count(100) == 1
    monkeypatch.setenv(N_JOBS_ENV, "3")
    monkeypatch.setenv(ENV_CPUS, "3")
    assert worker_count(100) == min(3, machine_cores())
    monkeypatch.setenv(N_JOBS_ENV, "many")
    assert worker_count(100) >= 1


def test_worker_count_stays_within_the_core_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(N_JOBS_ENV, "5")
    monkeypatch.setenv(ENV_CPUS, "2")
    assert worker_count(100) == min(2, machine_cores())
    monkeypatch.delenv(N_JOBS_ENV)
    monkeypatch.setenv(ENV_CPUS, "1")
    assert worker_count(100) == 1


def _tables(run: Path) -> dict[str, str]:
    return {
        str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(run.glob("shareable/**/*.csv"))
    }


def test_workers_give_the_same_tables(
    tmp_path: Path, write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = config(study(tmp_path, n=8), STEPS, "  use: [template:standard_gcms, template:smoke]")
    text += "\noutput: {cache: false}\n"
    runs = []
    for jobs in ("1", "3"):
        monkeypatch.setenv(N_JOBS_ENV, jobs)
        monkeypatch.setenv(ENV_CPUS, jobs)  # the tests run with a budget of one core
        outcome = execute_run(write_config(text.replace("name: gc", f"name: gc{jobs}")))
        assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
        runs.append(outcome.run.path)
    first, second = (_tables(r) for r in runs)
    assert first and first == second


def test_a_run_that_fails_in_a_worker_is_reported(
    tmp_path: Path, write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(N_JOBS_ENV, "2")
    monkeypatch.setenv(ENV_CPUS, "2")
    steps = STEPS.replace("rt_min: 90", "rt_min: 5000")  # no scan in the window
    text = config(study(tmp_path, n=6), steps, "  use: [template:standard_gcms, template:smoke]")
    outcome = execute_run(write_config(text + "\noutput: {cache: false}\n"))
    assert outcome.state == "failed"
    error = (outcome.run.private / "errors" / f"{outcome.error_id}.txt").read_text(encoding="utf-8")
    assert "6 of 6 run(s) could not be processed" in error
    private = "".join(p.read_text(encoding="utf-8") for p in outcome.run.private.rglob("*.log"))
    assert "no scan inside the retention-time window" in private
