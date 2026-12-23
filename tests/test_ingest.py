import json
from pathlib import Path

import pandas as pd
from synth.study import make_ms_study, make_nos_study
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.runner import execute_run

PIPELINE = """
pipeline:
  steps:
    - {id: measurements, step: ingest.measurements}
    - {id: signals, step: ingest.signals}
"""
SECRETS = ("abc12", "xyz7", "qq3", "ab12", "cd34", "sample_broken")


def nos_config(write_config, root: Path, extra: str = "") -> Path:
    text = (
        f"name: study\nuse: preset:example_nos\nsources:\n  - {{id: enose, root: {root}}}\n{extra}"
    )
    return write_config(text + PIPELINE)


def test_ingest_pipeline_end_to_end(tmp_path: Path, write_config) -> None:
    config = nos_config(write_config, make_nos_study(tmp_path / "study"))
    outcome = execute_run(config)
    assert outcome.state == "done"
    run = outcome.run
    private = run.private / "nodes" / "measurements"
    table = pd.read_csv(private / "measurements.csv")
    assert len(table) == 5
    for name in ("issues.csv", "files.csv", "provenance.csv"):
        assert (private / name).is_file()
    summary = json.loads(
        (run.shareable / "measurements" / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["measurements"] == 5
    manifest = run.read_manifest()
    assert manifest["inputs"]["count"] == 5 and manifest["inputs"]["combined_sha256"]
    inputs = json.loads((run.private / "inputs.json").read_text(encoding="utf-8"))
    assert len(inputs) == 5
    shareable_text = (
        (run.logs / "run.log").read_text(encoding="utf-8")
        + json.dumps(summary)
        + json.dumps(manifest)
    )
    for secret in SECRETS:
        assert secret not in shareable_text
    assert "signals: 5 read (0 from cache)" in (run.logs / "run.log").read_text(encoding="utf-8")

    second = execute_run(config)
    log = (second.run.logs / "run.log").read_text(encoding="utf-8")
    assert "step measurements (ingest.measurements): cached" in log
    assert "signals: 5 read (5 from cache)" in log


def test_new_file_invalidates_measurement_cache(tmp_path: Path, write_config) -> None:
    root = make_nos_study(tmp_path / "study")
    config = nos_config(write_config, root)
    execute_run(config)
    from synth.nos import write_nos

    write_nos(root / "20240320-0900_new9-A_T0_SN12345.nos", seed=99)
    out = execute_run(config)
    log = (out.run.logs / "run.log").read_text(encoding="utf-8")
    assert "step measurements (ingest.measurements): running" in log
    assert "measurements: 6 included" in log


def test_metadata_errors_stop_the_run_with_counts_only(tmp_path: Path, write_config) -> None:
    config = nos_config(
        write_config, make_nos_study(tmp_path / "study"), "resolve: {duplicates: error}\n"
    )
    outcome = execute_run(config)
    assert outcome.state == "failed"
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert "MetadataError" in log
    for secret in SECRETS:
        assert secret not in log
    message = (outcome.run.private / "errors" / f"{outcome.error_id}.txt").read_text(
        encoding="utf-8"
    )
    assert "duplicate_id x2" in message


def test_ms_ingest_reads_peaks(tmp_path: Path, write_config) -> None:
    root = make_ms_study(tmp_path / "ms")
    text = f"use: preset:example_mzml\nsources:\n  - {{id: ms, root: {root}}}\n" + PIPELINE
    outcome = execute_run(write_config(text))
    assert outcome.state == "done"
    assert "signals: 5 read" in (outcome.run.logs / "run.log").read_text(encoding="utf-8")


def test_cli_import_and_inspect(tmp_path: Path, write_config, breathlab_home: Path) -> None:
    runner = CliRunner()
    root = make_nos_study(tmp_path / "study")
    config = nos_config(write_config, root)
    result = runner.invoke(app, ["import", str(config)])
    assert result.exit_code == 0, result.output
    assert "measurements: 5 (3 subjects)" in result.output
    assert "by layout: #0: 4, #1: 1" in result.output
    assert "excluded (no layout matched): 1" in result.output
    assert "acquired_at<-header: 5" in result.output
    for secret in SECRETS:
        assert secret not in result.output

    result = runner.invoke(app, ["import", str(config), "--details"])
    assert "details (with IDs, private)" in result.output
    assert list((breathlab_home / "private").glob("import-*/measurements.csv"))

    files = sorted(root.rglob("*.nos"))[:2]
    result = runner.invoke(app, ["inspect", *map(str, files)])
    assert result.exit_code == 0, result.output
    assert "file 1 (nos):" in result.output and "data_columns: 16" in result.output
    assert "sample_" not in result.output.replace("breathlab", "")
    mapping = next((breathlab_home / "private").glob("inspect-*.txt")).read_text(encoding="utf-8")
    assert str(files[0]) in mapping


def test_cli_import_reports_errors(tmp_path: Path, write_config) -> None:
    runner = CliRunner()
    config = nos_config(
        write_config, make_nos_study(tmp_path / "study"), "resolve: {duplicates: error}\n"
    )
    result = runner.invoke(app, ["import", str(config)])
    assert result.exit_code == 1
    assert "error:duplicate_id: 2" in result.output
