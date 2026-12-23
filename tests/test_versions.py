"""Versions of the files breathlab writes (dev log M23 C): every shipped file loads and
states no version, `breathlab config migrate`, results.json of a newer breathlab.
Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import breathlab
from breathlab.cli import app
from breathlab.config import config_from_resolved, load_config
from breathlab.config import migrate as migration
from breathlab.config.loader import resolve_uses
from breathlab.report.summary import RESULTS_VERSION, read_results, read_section

PACKAGE = Path(breathlab.__file__).parent
ROOT = PACKAGE.parents[1]
TEMPLATES = sorted((PACKAGE / "pipeline" / "templates").glob("*.yaml"))
OVERLAYS = {"smoke", "ms_strict"}  # only change steps of a standard template
PRESETS = sorted((PACKAGE / "presets").glob("*.yaml"))
PROJECTS = sorted((PACKAGE / "projects").glob("*.yaml"))
EXAMPLES = sorted((ROOT / "examples").glob("*.yaml"))


def _load(resolved: dict, base: Path) -> None:
    config_from_resolved(resolve_uses(resolved, base), base)


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
def test_every_pipeline_template_loads(path: Path, tmp_path: Path) -> None:
    use = [f"template:{path.stem}"]
    if path.stem in OVERLAYS:
        use = ["template:standard_ms", *use]
    _load({"name": "x", "pipeline": {"use": use}}, tmp_path)


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: p.stem)
def test_every_preset_loads(path: Path, tmp_path: Path) -> None:
    preset = yaml.safe_load(path.read_text(encoding="utf-8"))
    sources = [{"id": s["id"], "root": str(tmp_path)} for s in preset.get("sources") or []]
    _load({"name": "x", "use": f"preset:{path.stem}", "sources": sources}, tmp_path)


@pytest.mark.parametrize("path", PROJECTS, ids=lambda p: p.stem)
def test_every_project_template_loads(path: Path, tmp_path: Path) -> None:
    from breathlab.planning.projects import create_project

    created = create_project(path.stem, tmp_path / "p" / "project.yaml", "x", tmp_path)
    assert (
        yaml.safe_load(created.read_text(encoding="utf-8"))["schema_version"]
        == migration.SCHEMA_VERSION
    )
    load_config(created)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_every_example_loads(path: Path, tmp_path: Path) -> None:
    """The examples' own data folders are replaced: no study folder is touched."""
    from breathlab.config.loader import read_yaml

    raw = read_yaml(path)
    for source in raw.get("sources") or []:
        source["root"] = str(tmp_path)
    for table in raw.get("tables") or []:
        table["path"] = str(tmp_path / "labels.csv")
    resolved = resolve_uses(raw, path.parent)
    for source in resolved.get("sources") or []:
        source["root"] = str(tmp_path)
    config_from_resolved(resolved, path.parent)


@pytest.mark.parametrize("path", [*TEMPLATES, *PRESETS, *PROJECTS], ids=lambda p: p.stem)
def test_shipped_files_state_no_version(path: Path) -> None:
    """They are always in the current format; the user's file decides the migration."""
    assert "schema_version" not in (yaml.safe_load(path.read_text(encoding="utf-8")) or {})


OLD = """\
# my project (this comment is kept in the copy only)
schema_version: 1
title: from_v1
pipeline: {steps: [{id: wait, step: demo.wait}]}
"""


@pytest.fixture
def version_2(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invented format change: version 1 called the run name 'title'."""
    monkeypatch.setattr(migration, "SCHEMA_VERSION", 2)
    monkeypatch.setitem(
        migration.MIGRATIONS,
        1,
        lambda c: {k: v for k, v in c.items() if k != "title"} | {"name": c.get("title", "x")},
    )


def test_config_migrate_rewrites_an_old_file(tmp_path: Path, version_2) -> None:
    path = tmp_path / "project.yaml"
    path.write_text(OLD, encoding="utf-8")
    result = CliRunner().invoke(app, ["config", "migrate", str(path)])
    assert result.exit_code == 0, result.output
    assert "format version 1 -> 2" in result.output
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2 and data["name"] == "from_v1" and "title" not in data
    assert (tmp_path / "project.yaml.bak").read_text(encoding="utf-8") == OLD
    again = CliRunner().invoke(app, ["config", "migrate", str(path)])
    assert again.exit_code == 0 and "already current" in again.output


def test_config_migrate_refuses_a_newer_file_and_keeps_a_failed_one(
    tmp_path: Path, version_2, monkeypatch: pytest.MonkeyPatch
) -> None:
    newer = tmp_path / "newer.yaml"
    newer.write_text(OLD.replace("schema_version: 1", "schema_version: 3"), encoding="utf-8")
    result = CliRunner().invoke(app, ["config", "migrate", str(newer)])
    assert result.exit_code != 0 and "update breathlab" in result.output
    assert not (tmp_path / "newer.yaml.bak").exists()
    # a migration that produces an invalid file: the original stays, no copy is left
    monkeypatch.setitem(migration.MIGRATIONS, 1, lambda c: {**c, "seed": "not a number"})
    broken = tmp_path / "broken.yaml"
    broken.write_text(OLD.replace("title: from_v1", "name: b"), encoding="utf-8")
    result = CliRunner().invoke(app, ["config", "migrate", str(broken)])
    assert result.exit_code != 0 and "original is restored" in result.output
    assert broken.read_text(encoding="utf-8") == OLD.replace("title: from_v1", "name: b")
    assert not (tmp_path / "broken.yaml.bak").exists()


def test_results_of_a_newer_breathlab_are_not_shown(tmp_path: Path) -> None:
    report = tmp_path / "run" / "shareable" / "report"
    report.mkdir(parents=True)
    (report / "report.html").write_text("<html></html>", encoding="utf-8")
    data = {"version": RESULTS_VERSION, "comparisons": [{"contrast": "a"}], "data": {"x": 1}}
    (report / "results.json").write_text(json.dumps(data), encoding="utf-8")
    assert read_results(tmp_path / "run") == [{"contrast": "a"}]
    assert read_section(tmp_path / "run", "data") == {"x": 1}
    (report / "results.json").write_text(
        json.dumps({**data, "version": RESULTS_VERSION + 1}), encoding="utf-8"
    )
    assert read_results(tmp_path / "run") is None
    assert read_section(tmp_path / "run", "data") is None
