"""The core budget (dev log R8): where it comes from, how it is shared by the jobs, how
`n_jobs` maps to it, the thread limits, the cache key without technical parameters and
the command `breathlab resources`. Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import DEMO_SMALL
from test_jobs import submit
from test_ml import SMOKE, config, enose_study
from typer.testing import CliRunner

from breathlab import i18n, paths, resources, settings_store
from breathlab.cli import app
from breathlab.jobs import JobQueue, JobState, Worker
from breathlab.runner import execute_run
from breathlab.runs import RunDir

CORES = resources.machine_cores()


@pytest.fixture
def no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the budget of one core the tests run with (conftest)."""
    monkeypatch.delenv(resources.ENV_CPUS, raising=False)


def test_the_default_is_every_core_but_one(no_env: None) -> None:
    assert resources.budget_and_source() == (max(1, CORES - 1), "default")
    assert resources.parallel_jobs() == 1
    assert resources.share() == resources.budget()


def test_environment_wins_over_setting_and_setting_over_default(
    no_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert resources.set_budget(1)
    assert resources.budget_and_source() == (1, "setting")
    monkeypatch.setenv(resources.ENV_CPUS, str(CORES))
    assert resources.budget_and_source() == (CORES, "environment")
    assert resources.set_budget(None)  # back to the default
    monkeypatch.delenv(resources.ENV_CPUS)
    assert resources.budget_and_source()[1] == "default"


@pytest.mark.parametrize("value", ["many", "0", "-3", "", "2.5"])
def test_an_unusable_value_is_ignored(
    value: str, no_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(resources.ENV_CPUS, value)
    assert resources.budget_and_source()[1] == "default"
    settings_store.write(resources.KEY_CPUS, value)
    assert resources.budget_and_source()[1] == "default"


def test_the_budget_stays_within_the_cores(no_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(resources.ENV_CPUS, str(CORES + 100))
    assert resources.budget() == CORES
    resources.set_budget(CORES + 100)
    assert resources.stored_budget() == CORES


def test_jobs_at_the_same_time_share_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resources.share(11, 1) == 11
    assert resources.share(11, 2) == 5
    assert resources.share(11, 3) == 3
    assert resources.share(2, 5) == 1  # at least one core
    monkeypatch.setenv(resources.ENV_CPUS, "1")
    resources.set_parallel_jobs(4)
    assert resources.parallel_jobs() == 1  # never more jobs than cores in the budget


@pytest.mark.parametrize(
    ("requested", "expected"), [(-1, 3), (-2, 3), (0, 3), (1, 1), (2, 2), (32, 3)]
)
def test_n_jobs_maps_to_the_budget(
    requested: int, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(resources.ENV_CPUS, "3")
    assert resources.n_jobs(requested) == min(expected, CORES)


def test_the_settings_file_keeps_the_language(no_env: None) -> None:
    assert i18n.first_start()
    resources.set_budget(1)
    assert i18n.first_start()  # a stored budget is not a chosen language
    i18n.set_language("de")
    resources.set_parallel_jobs(2)
    resources.set_budget(None)
    stored = json.loads(settings_store.settings_file().read_text(encoding="utf-8"))
    assert stored == {"language": "de", "parallel_jobs": 2}
    assert not i18n.first_start()


def _blas_threads() -> int:
    import numpy  # noqa: F401  (loads the BLAS library)
    from threadpoolctl import threadpool_info

    return max((pool["num_threads"] for pool in threadpool_info()), default=1)


@pytest.mark.skipif(CORES < 2, reason="needs two cores")
def test_workers_times_threads_stay_within_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from joblib import delayed

    monkeypatch.setenv(resources.ENV_CPUS, "2")
    runner = resources.parallel(2)
    assert all(n <= 1 for n in runner(delayed(_blas_threads)() for _ in range(2)))
    with resources.limit_main_threads():
        assert _blas_threads() <= 2


def test_the_worker_shares_its_budget(no_env: None) -> None:
    queue = JobQueue(paths.jobs_db())
    assert Worker(queue, cpus=11).limits() == (1, 11)
    resources.set_parallel_jobs(2)
    assert Worker(queue, cpus=11).limits() == (2, 5)  # the setting, read every round
    assert Worker(queue, max_parallel=8, cpus=3).limits() == (3, 1)  # not more than cores


def test_a_job_runs_with_its_share(write_config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(resources.ENV_CPUS, "5")  # the worker's budget, not the job's
    queue = JobQueue(paths.jobs_db())
    job_id = submit(queue, write_config(DEMO_SMALL))
    Worker(queue, max_parallel=2, poll_interval=0.1).run(once=True)
    job = queue.get(job_id)
    assert job is not None and job.state == JobState.DONE
    found = RunDir(Path(job.run_dir)).read_manifest()["resources"]  # type: ignore[arg-type]
    share = resources.share(min(5, CORES), min(2, CORES))
    assert found == {"machine_cores": CORES, "budget": share, "budget_source": "environment"}


def test_another_n_jobs_reuses_the_cache(
    tmp_path: Path, write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(resources.ENV_CPUS, "2")
    root = enose_study(tmp_path / "data", n_subjects=12)
    states = []
    for jobs in (1, 2):
        steps = SMOKE.rstrip("\n") + f"\n    - {{id: cv, params: {{n_jobs: {jobs}}}}}\n"
        text = config(root, steps).replace("name: ml", f"name: jobs{jobs}")
        outcome = execute_run(write_config(text, f"jobs{jobs}.yaml"))
        assert outcome.state == "done"
        states.append(outcome.run.read_status()["nodes"]["cv"]["state"])
    assert states == ["done", "cached"]


runner = CliRunner()


def test_cli_shows_and_sets_the_budget(no_env: None) -> None:
    shown = runner.invoke(app, ["resources"])
    assert shown.exit_code == 0, shown.output
    assert f"cores of this computer:    {CORES}" in shown.output
    assert "every core but one" in shown.output
    changed = runner.invoke(app, ["resources", "--cpus", "1", "--jobs", "2"])
    assert changed.exit_code == 0, changed.output
    assert "core budget:               1 (set with" in changed.output
    assert "analyses at the same time: 1" in changed.output  # capped at the budget
    assert resources.stored_parallel_jobs() == 2
    reset = runner.invoke(app, ["resources", "--cpus", "auto", "--jobs", "auto"])
    assert reset.exit_code == 0 and "every core but one" in reset.output
    assert settings_store.read() == {}
    for bad in (["--cpus", "0"], ["--jobs", "many"]):
        assert runner.invoke(app, ["resources", *bad]).exit_code == 2


def test_cli_run_takes_cores_only_for_a_run_now(write_config) -> None:
    path = str(write_config(DEMO_SMALL))
    queued = runner.invoke(app, ["run", path, "--queue", "--cpus", "2"])
    assert queued.exit_code == 2 and "--cpus is for a run now" in queued.output


@pytest.mark.anyio
async def test_the_run_screen_sets_the_computing_power(tmp_path: Path, no_env: None) -> None:
    from nicegui import ui
    from nicegui.testing import user_simulation
    from test_ui import config_file, study

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    ctx = Ctx(ProjectState(config_file(study(tmp_path))))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/run")
        await user.should_see("Computing power")
        user.find(kind=ui.number, marker="resources-cpus").elements.pop().set_value(1)
        assert resources.stored_budget() == 1
        await user.should_see("Cores per analysis: 1.")
        user.find(kind=ui.number, marker="resources-cpus").elements.pop().set_value(CORES + 5)
        assert resources.stored_budget() == 1  # outside 1..cores: not taken
        user.find(marker="resources-reset").click()
        assert settings_store.read() == {}
