"""breathlab rerun (dev log M25 D): the same settings again, compared table by table."""

from __future__ import annotations

import json
from pathlib import Path

from test_ml import SMOKE, config, enose_study
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.runner import execute_run
from breathlab.runs import reproduction, table_hashes


def study_config(tmp_path: Path, write_config, name: str = "ml") -> Path:
    root = tmp_path / "data"
    if not root.exists():
        enose_study(root, n_subjects=10)
    return write_config(config(root, SMOKE).replace("name: ml", f"name: {name}"), f"{name}.yaml")


def test_rerun_of_a_run_is_identical(tmp_path: Path, write_config) -> None:
    first = execute_run(study_config(tmp_path, write_config))
    assert first.state == "done"
    assert table_hashes(first.run.path)
    result = CliRunner().invoke(app, ["rerun", str(first.run.path)])
    assert result.exit_code == 0, result.output
    assert "identical" in result.output.splitlines()[-1]
    assert "input files: the same" in result.output


def test_a_changed_table_is_named(tmp_path: Path, write_config) -> None:
    first = execute_run(study_config(tmp_path, write_config))
    second = execute_run(study_config(tmp_path, write_config, "ml2"))
    table = next(second.run.path.glob("shareable/**/*.csv"))
    table.write_text(table.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    found = reproduction(first.run.path, second.run.path)
    assert not found["identical"]
    assert found["tables"]["different"] == [str(table.relative_to(second.run.path))]
    result = CliRunner().invoke(
        app, ["rerun", str(first.run.path), "--against", str(second.run.path)]
    )
    assert result.exit_code == 3 and "NOT identical" in result.output
    manifest = second.run.manifest_file
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["breathlab_version"] = "9.9"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert reproduction(first.run.path, second.run.path)["breathlab"][1] == "9.9"


def test_rerun_needs_a_run_folder(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["rerun", str(tmp_path)])
    assert result.exit_code == 2 and "no config.yaml" in result.output
