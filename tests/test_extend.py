"""Models added to a finished analysis (dev log R12): a new run from the run's own
settings, every earlier step from the cache (also on a later day), the added models
named as added later. Synthetic data."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from test_addons import project

from breathlab.config import config_from_resolved
from breathlab.planning import extend
from breathlab.runner import execute_run
from breathlab.runs import RunDir, run_key_date


class _Tomorrow(date):
    @classmethod
    def today(cls) -> date:
        return date.fromordinal(date.today().toordinal() + 1)


def _finished(tmp_path: Path) -> Path:
    state = project(tmp_path)  # eNose curves, quick check, random forest
    state.save()
    outcome = execute_run(state.path)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    return outcome.run.path


def _nodes(run: Path) -> dict[str, dict[str, str]]:
    return RunDir(run).read_manifest()["nodes"]


def _results(run: Path) -> dict:
    return json.loads((run / "shareable" / "report" / "results.json").read_text("utf-8"))


def test_options_name_what_can_be_added(tmp_path: Path) -> None:
    run = _finished(tmp_path)
    found = {o.key: o for o in extend.options(RunDir(run).read_config(), extend.base_dir(run))}
    assert {"enet", "lda", "nsc", "svm", "cnn"} <= set(found)
    assert "rf" not in found  # the primary model
    assert found["lda"].reason is None and found["lda"].label == "Shrinkage LDA"
    with pytest.raises(ValueError, match="Choose at least one"):
        extend.extend_run(run, [])
    with pytest.raises(ValueError, match="unknown model"):
        extend.extend_run(run, ["xgboost"])


def test_added_model_on_a_later_day_reuses_every_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _finished(tmp_path)
    assert run_key_date(run) == date.today().isoformat()
    resolved = extend.extend_run(run, ["lda"])
    assert resolved["extends"] == {"run": run.name, "added": ["Shrinkage LDA"]}
    assert resolved["output"]["key_date"] == date.today().isoformat()
    block = next(s for s in resolved["pipeline"]["steps"] if s["id"] == "x_cv_lda")
    cv = next(s for s in resolved["pipeline"]["steps"] if s["id"] == "cv")
    assert block["params"]["primary"] is False
    assert block["params"]["outer_k"] == cv["params"]["outer_k"]
    order = [s["id"] for s in resolved["pipeline"]["steps"]]
    assert order.index("x_compare") < order.index("report")

    monkeypatch.setattr("breathlab.io.steps.date", _Tomorrow)  # the run is a day later
    base = extend.base_dir(run)
    outcome = execute_run(config_from_resolved(resolved, base))
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    before, after = _nodes(run), _nodes(outcome.run.path)
    # every step of the finished run has the same key; only the report sees new tables
    changed = {n for n in before if before[n]["key"] != after[n]["key"]}
    assert changed == {"report"}, changed
    assert after["cv"]["state"] == "cached" and after["x_cv_lda"]["state"] == "done"
    manifest = RunDir(outcome.run.path).read_manifest()
    assert manifest["extends"]["run"] == run.name
    assert manifest["key_date"] == date.today().isoformat()

    results = _results(outcome.run.path)
    models = {c["model"] for c in results["further"]["model_comparison"]}
    assert "Shrinkage LDA" in models
    assert results["further"]["added_later"]["added"] == ["Shrinkage LDA"]
    assert results["comparisons"][0]["model"] == _results(run)["comparisons"][0]["model"]
    methods = (outcome.run.path / "shareable" / "report" / "methods.md").read_text("utf-8")
    assert "not pre-specified" in methods and "Shrinkage LDA" in methods

    # without the date of the finished run, the next day computes everything again
    resolved["output"].pop("key_date")
    again = execute_run(config_from_resolved(resolved, base))
    assert _nodes(again.run.path)["cv"]["key"] != before["cv"]["key"]


def test_a_run_over_midnight_keeps_one_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code review 2026-12-04: the manifest recorded the day the run started, the ingest
    key took the day its step ran; added models then computed every step again."""

    class _Midnight(date):
        asked = 0

        @classmethod
        def today(cls) -> date:  # the first question before midnight, the others after
            cls.asked += 1
            return date.fromordinal(date.today().toordinal() + (cls.asked > 1))

    monkeypatch.setattr("breathlab.io.steps.date", _Midnight)
    run = _finished(tmp_path)
    monkeypatch.setattr("breathlab.io.steps.date", date)
    assert run_key_date(run) == date.today().isoformat()
    outcome = execute_run(
        config_from_resolved(extend.extend_run(run, ["lda"]), extend.base_dir(run))
    )
    assert outcome.state == "done"
    before, after = _nodes(run), _nodes(outcome.run.path)
    assert {n for n in before if before[n]["key"] != after[n]["key"]} == {"report"}
    assert after["cv"]["state"] == "cached"


def test_a_second_addition_joins_the_earlier_comparison(tmp_path: Path) -> None:
    run = _finished(tmp_path)
    first = execute_run(config_from_resolved(extend.extend_run(run, ["lda"]), extend.base_dir(run)))
    assert first.state == "done"
    found = {o.key: o.reason for o in extend.options(RunDir(first.run.path).read_config(), run)}
    assert found["lda"] == extend.PRESENT
    second = extend.extend_run(first.run.path, ["nsc"])
    compare = next(s for s in second["pipeline"]["steps"] if s["id"] == "x_compare")
    assert compare["inputs"]["cv"] == ["cv", "x_cv_lda", "x_cv_nsc"]
    assert second["extends"] == {
        "run": first.run.path.name,
        "added": ["Shrinkage LDA", "Nearest shrunken centroids"],
    }


def test_the_cnn_needs_curves_and_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = _finished(tmp_path)
    monkeypatch.setattr("breathlab.ml.cnn.torch_available", lambda: False)
    found = {o.key: o for o in extend.options(RunDir(run).read_config(), extend.base_dir(run))}
    assert "PyTorch" in (found["cnn"].reason or "")
    with pytest.raises(ValueError, match="PyTorch"):
        extend.extend_run(run, ["cnn"])


def test_freeze_takes_the_date_of_its_run(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from breathlab.ui import validate

    run = _finished(tmp_path)
    queued: dict = {}
    monkey = SimpleNamespace(state=SimpleNamespace(loaded=None, path=None), cache={})

    def fake(resolved, **_kw):
        queued.update(resolved)
        return 1

    import breathlab.ui.views as views

    original = views._enqueue
    views._enqueue = fake
    try:
        validate.freeze_run(monkey, run)
    finally:
        views._enqueue = original
    assert queued["output"]["key_date"] == run_key_date(run)


def test_cli_lists_and_adds(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from breathlab.cli import app

    run = _finished(tmp_path)
    listed = CliRunner().invoke(app, ["extend", str(run)])
    assert listed.exit_code == 0 and "lda" in listed.output
    added = CliRunner().invoke(app, ["extend", str(run), "--models", "nsc"])
    assert added.exit_code == 0, added.output
    assert "state: done" in added.output


def test_dates_older_runs_by_their_creation(tmp_path: Path) -> None:
    run = _finished(tmp_path)
    manifest = RunDir(run).read_manifest()
    manifest.pop("key_date")
    manifest["created"] = (date.today() - timedelta(days=3)).isoformat() + "T10:00:00"
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert run_key_date(run) == (date.today() - timedelta(days=3)).isoformat()


def test_the_cnn_takes_the_quick_check_settings(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    run = _finished(tmp_path)
    resolved = extend.extend_run(run, ["cnn"])
    block = next(s for s in resolved["pipeline"]["steps"] if s["id"] == "x_cv_cnn")
    assert block["steps"][-1]["params"]["epochs"] == 30  # the run was a quick check
    assert resolved["extends"]["added"] == ["CNN"]
    given = extend.extend_run(run, ["cnn"], epochs=12)
    block = next(s for s in given["pipeline"]["steps"] if s["id"] == "x_cv_cnn")
    assert block["steps"][-1]["params"] == {"epochs": 12}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def test_added_models_are_queued_with_the_source_of_their_run(tmp_path: Path) -> None:
    """Code review 2026-12-04: the job took the folder and the config of the project
    that was open, which need not be the one the run was made from (a copied project
    has the same project name and lists the same runs)."""
    import shutil
    from types import SimpleNamespace

    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.planning.project import ProjectState
    from breathlab.ui import extend_view

    run = _finished(tmp_path)
    source = Path(RunDir(run).read_manifest()["config"]["source"])
    copied = tmp_path / "copy" / source.name
    copied.parent.mkdir()
    shutil.copy(source, copied)
    ctx = SimpleNamespace(state=ProjectState(copied), cache={})
    job = JobQueue(paths.jobs_db()).get(extend_view.queue(ctx, run, ["lda"]))
    assert Path(job.config_source) == source and Path(job.base_dir) == source.parent
    assert ctx.cache["last_jobs"] == [job.id]


@pytest.mark.anyio
async def test_results_page_adds_models_and_links_the_runs(tmp_path: Path) -> None:
    from nicegui.testing import user_simulation

    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    run = _finished(tmp_path)
    source = RunDir(run).read_manifest()["config"]["source"]
    async with user_simulation(root=create_root(Ctx(ProjectState(Path(source))))) as user:
        await user.open("/results")
        await user.should_see(marker="add-models", retries=50)
        user.find(marker="add-models").click()
        await user.should_see("not pre-specified")
        user.find(marker="add-lda").click()
        user.find(marker="add-start").click()
        await user.should_see("Run with the added models started", retries=20)
    jobs = JobQueue(paths.jobs_db()).list()
    assert jobs and jobs[0].resolved_config["extends"]["added"] == ["Shrinkage LDA"]

    # a finished run that adds models: both runs name each other
    later = execute_run(config_from_resolved(jobs[0].resolved_config, extend.base_dir(run)))
    assert later.state == "done"
    async with user_simulation(root=create_root(Ctx(ProjectState(Path(source))))) as user:
        await user.open("/results")  # the newest run first
        await user.should_see("Adds models to run", retries=50)
        await user.should_see("added later")
        await user.should_see("pre-specified (exploratory): Shrinkage LDA")
