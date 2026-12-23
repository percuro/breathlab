from conftest import DEMO_SMALL
from typer.testing import CliRunner

from breathlab import __version__
from breathlab.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_info() -> None:
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert "data home" in result.output


def test_validate_ok_and_invalid(write_config) -> None:
    result = runner.invoke(app, ["validate", str(write_config(DEMO_SMALL))])
    assert result.exit_code == 0, result.output
    assert "ok: 'demo' (9 steps, 0 sources)" in result.output

    bad = write_config("pipeline: {steps: [{id: x, step: demo.log}]}\n", "bad.yaml")
    result = runner.invoke(app, ["validate", str(bad)])
    assert result.exit_code == 1
    assert "no earlier step produces FeatureMatrix" in result.output

    broken = write_config("seed: [\n", "broken.yaml")
    result = runner.invoke(app, ["validate", str(broken)])
    assert result.exit_code == 1
    assert "invalid YAML" in result.output


def test_pipeline_show_formats(write_config) -> None:
    config = str(write_config(DEMO_SMALL))
    result = runner.invoke(app, ["pipeline", "show", config])
    assert result.exit_code == 0 and result.output.startswith("flowchart LR")
    result = runner.invoke(app, ["pipeline", "show", config, "--format", "text"])
    assert "cv" in result.output and "features <- filter.features" in result.output
    result = runner.invoke(app, ["pipeline", "show", config, "--format", "json"])
    assert '"step": "demo.cv"' in result.output
    result = runner.invoke(app, ["pipeline", "show", config, "--format", "nope"])
    assert result.exit_code == 2


def test_pipeline_steps_listing() -> None:
    result = runner.invoke(app, ["pipeline", "steps"])
    assert result.exit_code == 0
    result = runner.invoke(app, ["pipeline", "steps", "--all"])
    assert "demo.cv" in result.output and "in: features: FeatureMatrix" in result.output


def test_run_now_and_queue(write_config) -> None:
    config = str(write_config(DEMO_SMALL))
    result = runner.invoke(app, ["run", config])
    assert result.exit_code == 0, result.output
    assert "state: done" in result.output

    result = runner.invoke(app, ["run", config, "--queue"])
    assert result.exit_code == 0 and "queued job 1" in result.output
    result = runner.invoke(app, ["jobs", "list"])
    assert "queued" in result.output
    result = runner.invoke(app, ["jobs", "show", "1"])
    assert "state      queued" in result.output
    result = runner.invoke(app, ["jobs", "cancel", "1"])
    assert "cancelled" in result.output
    result = runner.invoke(app, ["jobs", "show", "99"])
    assert result.exit_code == 1


def test_jobs_detach_attach_resume(write_config) -> None:
    config = str(write_config(DEMO_SMALL))
    assert runner.invoke(app, ["run", config, "--detach"]).exit_code == 2  # needs --queue
    result = runner.invoke(app, ["run", config, "--queue", "--detach"])
    assert result.exit_code == 0 and "queued job 1" in result.output
    assert "(keeps running)" in runner.invoke(app, ["jobs", "list"]).output
    result = runner.invoke(app, ["jobs", "attach", "1"])
    assert result.exit_code == 0 and "stops with it" in result.output
    assert "(keeps running)" not in runner.invoke(app, ["jobs", "list"]).output
    result = runner.invoke(app, ["jobs", "detach", "1"])
    assert result.exit_code == 0 and "keeps running" in result.output

    assert runner.invoke(app, ["jobs", "resume", "1"]).exit_code == 1  # still waiting
    runner.invoke(app, ["jobs", "cancel", "1"])
    result = runner.invoke(app, ["jobs", "resume", "1"])
    assert result.exit_code == 0 and "queued job 2 (continues job 1)" in result.output
    assert runner.invoke(app, ["jobs", "detach", "1"]).exit_code == 1  # finished
    assert runner.invoke(app, ["jobs", "resume", "99"]).exit_code == 1
