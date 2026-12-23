import json
import logging
import threading
from pathlib import Path

import pandas as pd
import pytest
from conftest import DEMO_SMALL, SECRET_ID, CounterStep

from breathlab import paths
from breathlab.config import ConfigError, load_config
from breathlab.pipeline import Executor, StatusWriter, compile_pipeline, derive_seed
from breathlab.privacy import configure_console
from breathlab.runner import execute_run
from breathlab.runs import RunDir


def test_demo_run_creates_complete_run_folder(write_config, breathlab_home: Path) -> None:
    outcome = execute_run(write_config(DEMO_SMALL))
    assert outcome.state == "done"
    run = outcome.run
    assert run.path.parent == breathlab_home / "runs"
    assert run.name.endswith("_demo")
    for item in (run.config_file, run.manifest_file, run.status_file, run.logs / "run.log"):
        assert item.is_file(), item
    assert (run.shareable / "report" / "report.md").is_file()
    assert (run.private / "inputs.json").is_file()

    manifest = run.read_manifest()
    assert manifest["state"] == "done"
    assert manifest["seed"] == 42
    assert manifest["ended"] is not None
    assert manifest["config"]["sha256"]
    assert "numpy" in manifest["packages"]
    assert set(manifest["nodes"]) == {"data", "log", "filter", "means", "cv", "summary", "report"}

    status = run.read_status()
    assert status["state"] == "done"
    assert all(n["state"] == "done" for n in status["nodes"].values())

    snapshot = run.config_file.read_text(encoding="utf-8")
    assert "demo.variance_filter" in snapshot  # resolved template, not just `use:`


def test_second_run_uses_cache_and_rerun_only_changed_branch(write_config) -> None:
    text = DEMO_SMALL + "    - {id: count, step: test.counter, inputs: {table: summary}}\n"
    first = execute_run(write_config(text))
    calls = CounterStep.calls
    second = execute_run(write_config(text))
    states = {k: v["state"] for k, v in second.run.read_status()["nodes"].items()}
    assert states["cv"] == "cached" and states["count"] == "cached"
    assert states["report"] == "done"  # not cacheable
    assert CounterStep.calls == calls

    changed = text.replace("test.counter, inputs", "test.counter, params: {tag: b}, inputs")
    third = execute_run(write_config(changed))
    states = {k: v["state"] for k, v in third.run.read_status()["nodes"].items()}
    assert states["count"] == "done" and states["cv"] == "cached"
    assert CounterStep.calls == calls + 1
    assert first.run != second.run != third.run


def test_seed_change_invalidates_cache(write_config) -> None:
    execute_run(write_config(DEMO_SMALL))
    out = execute_run(write_config("seed: 7\n" + DEMO_SMALL))
    states = {k: v["state"] for k, v in out.run.read_status()["nodes"].items()}
    assert states["data"] == "done"


def test_cache_can_be_disabled(write_config) -> None:
    execute_run(write_config(DEMO_SMALL))
    out = execute_run(write_config("output: {cache: false}\n" + DEMO_SMALL))
    states = {k: v["state"] for k, v in out.run.read_status()["nodes"].items()}
    assert "cached" not in states.values()


def test_invalid_pipeline_raises_before_run_folder(write_config, breathlab_home: Path) -> None:
    with pytest.raises(ConfigError):
        execute_run(write_config("pipeline: {steps: [{id: x, step: demo.log}]}\n"))
    assert not (breathlab_home / "runs").exists()


def test_failure_keeps_ids_out_of_console_and_shareable_log(
    write_config, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_console()
    text = DEMO_SMALL + "    - {id: boom, step: test.fail, before: report}\n"
    outcome = execute_run(write_config(text))
    assert outcome.state == "failed"
    assert outcome.error_id
    captured = capsys.readouterr()
    assert SECRET_ID not in captured.err + captured.out
    assert outcome.error_id in captured.err
    run = outcome.run
    assert SECRET_ID not in (run.logs / "run.log").read_text(encoding="utf-8")
    assert SECRET_ID in (run.private / "errors" / f"{outcome.error_id}.txt").read_text(
        encoding="utf-8"
    )
    status = run.read_status()
    assert status["nodes"]["boom"]["state"] == "failed"
    assert status["nodes"]["report"]["state"] == "skipped"
    assert run.read_manifest()["state"] == "failed"


def test_cancellation_before_start(write_config) -> None:
    event = threading.Event()
    event.set()
    outcome = execute_run(write_config(DEMO_SMALL), cancel_event=event)
    assert outcome.state == "cancelled"
    status = outcome.run.read_status()
    assert status["state"] == "cancelled"
    assert status["nodes"]["data"]["state"] == "cancelled"
    assert status["nodes"]["report"]["state"] == "skipped"


def test_cancellation_during_step(write_config) -> None:
    text = """
    pipeline:
      steps:
        - {id: wait, step: demo.wait, params: {seconds: 30}}
    """
    event = threading.Event()
    timer = threading.Timer(0.3, event.set)
    timer.start()
    outcome = execute_run(write_config(text), cancel_event=event)
    timer.cancel()
    assert outcome.state == "cancelled"
    assert outcome.run.read_status()["nodes"]["wait"]["state"] == "cancelled"


def test_executor_without_run_dir_and_derived_seeds() -> None:
    loaded_steps = {"steps": [{"id": "data", "step": "demo.generate"}]}
    from breathlab.config import PipelineConfig

    p = compile_pipeline(PipelineConfig.model_validate(loaded_steps))
    result = Executor(p, seed=1, logger=logging.getLogger("t")).run()
    a = result.outputs["data"]["features"]
    result2 = Executor(p, seed=1).run()
    pd.testing.assert_frame_equal(a, result2.outputs["data"]["features"])
    assert derive_seed(1, "data") != derive_seed(2, "data")
    assert derive_seed(1, "data") != derive_seed(1, "other")


def test_status_writer_is_valid_json(tmp_path: Path) -> None:
    writer = StatusWriter(tmp_path / "status.json", ["a"], min_interval=0)
    writer.set_node("a", "running")
    writer.progress("a", 0.5, "half")
    data = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert data["nodes"]["a"]["progress"] == 0.5


def test_sync_folder_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    synced = tmp_path / "cloud"
    (synced / "deep").mkdir(parents=True)
    (synced / ".sync_abc123.db").write_text("", encoding="utf-8")
    assert paths.sync_folder_of(synced / "deep" / "runs") == synced
    assert paths.sync_warning(synced / "deep", "run folder")

    outside = tmp_path / "data"
    outside.mkdir()
    link = synced / "deep" / ".data"
    link.symlink_to(outside)
    assert paths.sync_folder_of(link) is None  # symlink target is not synced

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Path.home() on Windows
    assert paths.sync_folder_of(tmp_path / "Nextcloud" / "x") == tmp_path / "Nextcloud"
    assert paths.sync_folder_of(tmp_path / "plain" / "x") is None


def test_run_in_synced_folder_logs_warning(write_config, tmp_path: Path) -> None:
    synced = tmp_path / "cloud"
    synced.mkdir()
    (synced / ".stfolder").mkdir()
    out = execute_run(write_config(f"output: {{root: {synced / 'runs'}}}\n" + DEMO_SMALL))
    assert "synced folder" in (out.run.logs / "run.log").read_text(encoding="utf-8")


def test_load_config_keeps_name_from_base(write_config) -> None:
    write_config("name: from_base\n", "base.yaml")
    assert load_config(write_config("use: base.yaml\n", "child.yaml")).config.name == "from_base"


def test_run_dir_helpers(tmp_path: Path) -> None:
    run = RunDir(tmp_path / "r")
    assert run.read_status() is None


def test_failing_log_handler_prints_no_traceback(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """Python's default handleError dumps the exception being handled (may name samples)."""
    from breathlab import privacy

    logger = logging.getLogger("breathlab.test_handler")
    handler = privacy._FileHandler(tmp_path / "x.log", encoding="utf-8")
    logger.addHandler(handler)
    handler.stream.close()  # every write now fails
    try:
        raise ValueError(f"broken {SECRET_ID}")
    except ValueError:
        logger.error("something failed")
    finally:
        logger.removeHandler(handler)
    captured = capfd.readouterr()
    assert SECRET_ID not in captured.err + captured.out
    assert "logging failed" in captured.err
