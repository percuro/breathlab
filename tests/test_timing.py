"""Progress in units and the time estimate (dev log R13). Synthetic data."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from test_addons import project

from breathlab import ticks, timing
from breathlab.config import config_from_resolved
from breathlab.runner import execute_run, runs_root
from breathlab.runs import RunDir


def _finished(tmp_path: Path):
    state = project(tmp_path)  # eNose curves, quick check, random forest
    state.save()
    outcome = execute_run(state.path)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    return state, outcome.run.path


def test_a_run_records_units_and_times(tmp_path: Path) -> None:
    _state, run = _finished(tmp_path)
    status = RunDir(run).read_status()
    cv = status["nodes"]["cv"]
    assert cv["unit"] == "fold" and cv["done"] == cv["total"] == 3  # quick check: 3 x 1
    # the scores of these data do not overlap (AUC 1): no interval and no resamples to report
    assert status["nodes"]["auc"]["state"] == "done" and "unit" not in status["nodes"]["auc"]
    assert status["nodes"]["permutation"]["unit"] == "permutation"
    nodes = RunDir(run).read_manifest()["nodes"]
    assert nodes["cv"]["step"] == "model.nested_cv" and nodes["cv"]["seconds"] >= 0
    assert nodes["cv"]["total"] == 3 and "started" in nodes["cv"]
    assert not (run / "private" / "nodes" / "cv" / "ticks").exists()


def test_the_bootstrap_of_an_auc_reports_its_resamples() -> None:
    from types import SimpleNamespace

    from breathlab.ml import evaluate as ev
    from breathlab.ml.steps import _bootstrap_progress

    seen: list[dict[str, object]] = []
    ctx = SimpleNamespace(progress=lambda *_args, **units: seen.append(units))
    y, groups = np.repeat([0, 1], 10), np.arange(20)
    with ev.resample_progress(_bootstrap_progress(ctx)):  # type: ignore[arg-type]
        *_, used = ev.bootstrap_auc_ci(y, np.tile(np.arange(10.0), 2) + y, groups, n_boot=250)
    assert used == 250
    assert seen == [{"done": d, "total": 250, "unit": "resample"} for d in (100, 200, 250)]
    seen.clear()
    with ev.resample_progress(_bootstrap_progress(ctx)):  # type: ignore[arg-type]
        assert ev.bootstrap_auc_ci(y, y.astype(float), groups, n_boot=250)[3] == 0
    assert seen == []


def test_the_second_run_is_estimated_from_the_first(tmp_path: Path) -> None:
    state, first = _finished(tmp_path)
    loaded = state.loaded
    root = runs_root(loaded)
    found = timing.for_config(loaded, root)
    # nothing changed: every cacheable step comes from the cache
    assert "cv" in found.cached and found.seconds["cv"] == 0.0
    assert found.seconds["report"] is not None  # never cached: from the first run
    assert found.basis == [first.name]

    # twice the folds: the CV block is expected to take about twice as long
    resolved = json.loads(json.dumps(loaded.resolved))
    cv = next(s for s in resolved["pipeline"]["steps"] if s["id"] == "cv")
    cv["params"]["outer_repeats"] = 2
    changed = config_from_resolved(resolved, loaded.base_dir, loaded.source)
    again = timing.for_config(changed, root)
    before = RunDir(first).read_manifest()["nodes"]["cv"]["seconds"]
    assert "cv" not in again.cached
    assert np.isclose(again.seconds["cv"], before * 2)


def test_a_new_project_has_no_estimate(tmp_path: Path) -> None:
    state = project(tmp_path)
    found = timing.for_config(state.loaded, runs_root(state.loaded))
    assert found.basis == [] and found.unknown and found.total == 0.0


def test_the_running_step_is_estimated_from_its_own_rate() -> None:
    start = datetime.now() - timedelta(seconds=100)
    status = {
        "nodes": {
            "data": {"state": "cached", "seconds": 0},
            "cv": {
                "state": "running",
                "started": start.isoformat(timespec="seconds"),
                "done": 25,
                "total": 100,
                "estimate": 999,
            },
            "auc": {"state": "waiting", "estimate": 30},
            "report": {"state": "waiting", "estimate": None},
        }
    }
    left, unknown, spent = timing.remaining(status, time.time())
    assert 320 < left < 340  # 300 s for the other 75 folds + 30 s
    assert unknown == 1 and 99 <= spent <= 102


def test_durations_read_well() -> None:
    assert timing.duration_text(12) == "12 s"
    assert timing.duration_text(600) == "10 min"
    assert timing.duration_text(3600 + 120) == "1 h 2 min"
    assert timing.duration_text(5 * 3600 + 7 * 60) == "5 h 5 min"
    assert timing.duration_text(26 * 3600) == "1 d 2 h"
    # the rounding carries into the larger unit (code review 2026-12-04: "3 h", "23 h")
    assert timing.duration_text(3 * 3600 + 58 * 60) == "4 h"
    assert timing.duration_text(23 * 3600 + 58 * 60) == "1 d"
    assert timing.duration_text(2 * 3600 + 58 * 60) == "2 h 58 min"
    assert timing.duration_text(47 * 3600 + 50 * 60) == "2 d"


def test_a_run_estimates_with_the_cores_it_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code review 2026-12-04: inside a job ``BREATHLAB_CPUS`` is the job's share already;
    the estimate divided it again by the analyses at the same time (twice the time)."""
    from breathlab import resources, runner

    state = project(tmp_path)
    seen = []
    real = timing.estimate

    def spy(*args, cores, **kwargs):
        seen.append(cores)
        return real(*args, cores=cores, **kwargs)

    monkeypatch.setattr(timing, "estimate", spy)
    monkeypatch.setattr(resources, "machine_cores", lambda: 8)
    monkeypatch.setattr(resources, "stored_budget", lambda: 8)
    monkeypatch.setattr(resources, "stored_parallel_jobs", lambda: 2)
    monkeypatch.delenv(resources.ENV_CPUS, raising=False)
    root = runs_root(state.loaded)
    timing.for_config(state.loaded, root)  # the Plan screen: the share a job will get
    monkeypatch.setenv(resources.ENV_CPUS, "4")  # the worker gave this job 4 of the 8

    class Status:
        data = {"nodes": {}}

    runner._estimate_into(Status(), state.loaded, root, "run")
    assert seen == [4, 4]


def test_ticks_add_up_over_processes(tmp_path: Path) -> None:
    folder = tmp_path / "ticks"
    ticks.use(folder)
    for _ in range(5):
        ticks.tick()
    ticks.flush()
    (folder / "99999").write_text("7", encoding="utf-8")  # another worker
    assert ticks.total(folder) == 12
    ticks.use(None)
    ticks.tick()  # not counting: nothing written
    assert ticks.total(folder) == 12


def test_cnn_epochs_are_counted_without_changing_the_fit(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from breathlab.ml.cnn import FCNClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 2 * 20))
    y = np.array([0, 1] * 6)
    layout = (2, 20, tuple(range(40)))

    def fit() -> np.ndarray:
        return FCNClassifier(layout, epochs=4, width=0.25).fit(X, y).predict_proba(X)

    ticks.use(None)
    plain = fit()
    ticks.use(tmp_path / "t")
    counted = fit()
    ticks.use(None)
    assert ticks.total(tmp_path / "t") == 4
    assert np.array_equal(plain, counted)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_run_screen_shows_units_and_time_left(tmp_path: Path) -> None:
    from nicegui.testing import user_simulation

    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    queue = JobQueue(paths.jobs_db())
    job = queue.submit(
        name="study", project="p", user="u", resolved_config={"name": "study"}, base_dir=tmp_path
    )
    queue.claim_next("worker")
    run = paths.runs_dir() / "20261203-100000_study"
    run.mkdir(parents=True)
    queue.set_run_dir(job, run)
    started = (datetime.now() - timedelta(seconds=600)).isoformat(timespec="seconds")
    status = {
        "state": "running",
        "started": started,
        "nodes": {
            "data": {"state": "done", "seconds": 5},
            "cv": {
                "state": "running",
                "started": started,
                "progress": 0.25,
                "done": 25,
                "total": 100,
                "unit": "fold",
                "message": "fold 25/100",
            },
            "auc": {"state": "waiting", "estimate": 60},
        },
    }
    (run / "status.json").write_text(json.dumps(status), encoding="utf-8")
    ctx = Ctx(ProjectState())
    ctx.cache["last_jobs"] = [job]
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/run")
        await user.should_see("25 of 100 folds", retries=50)
        await user.should_see("1 of 3 steps finished")
        await user.should_see("time spent 10 min")
        await user.should_see("about 31 min left")  # 30 min for the folds + 1 min
