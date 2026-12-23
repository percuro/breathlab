"""Release groundwork (dev log M14): config format version, licence files, licences of
the runtime dependencies."""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

import pytest
import yaml

from breathlab.config import ConfigError, load_config
from breathlab.config import migrate as migration

ROOT = Path(__file__).resolve().parents[1]
MINIMAL = "name: m\npipeline: {{steps: [{{id: wait, step: demo.wait}}]}}\n{extra}"


def test_config_without_a_version_is_version_1(write_config) -> None:
    loaded = load_config(write_config(MINIMAL.format(extra="")))
    assert loaded.config.schema_version == 1
    assert "schema_version" not in loaded.resolved  # nothing is added: hashes stay the same
    stated = load_config(write_config(MINIMAL.format(extra="schema_version: 1\n")))
    assert stated.config.schema_version == 1 and stated.config.name == "m"


def test_config_of_a_newer_breathlab_is_refused(write_config) -> None:
    with pytest.raises(ConfigError, match="reads up to version 1 - update breathlab"):
        load_config(write_config(MINIMAL.format(extra="schema_version: 2\n")))
    for bad in ("0", "one", "true", "1.5"):
        with pytest.raises(ConfigError, match="whole number"):
            load_config(write_config(MINIMAL.format(extra=f"schema_version: {bad}\n")))


def test_older_configs_are_migrated_step_by_step(
    write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A future format change: version 1 called the run name 'title'."""
    monkeypatch.setattr(migration, "SCHEMA_VERSION", 3)
    monkeypatch.setitem(
        migration.MIGRATIONS,
        1,
        lambda c: {k: v for k, v in c.items() if k != "title"} | {"name": c["title"]},
    )
    monkeypatch.setitem(migration.MIGRATIONS, 2, lambda c: {**c, "seed": 7})
    old = "title: from_v1\npipeline: {steps: [{id: wait, step: demo.wait}]}\n"
    migrated = migration.migrate(yaml.safe_load(old))
    assert migrated["name"] == "from_v1" and migrated["seed"] == 7
    assert migrated["schema_version"] == 3 and "title" not in migrated
    current = {"schema_version": 3, "name": "x"}
    assert migration.migrate(current) is current  # already current: untouched


def test_run_manifest_records_the_config_version(write_config) -> None:
    from breathlab.runner import execute_run

    outcome = execute_run(write_config(MINIMAL.format(extra="")))
    assert outcome.run.read_manifest()["config_schema_version"] == 1


def test_new_projects_state_their_version(tmp_path: Path) -> None:
    from breathlab.planning.projects import create_project

    path = create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", tmp_path)
    assert (
        yaml.safe_load(path.read_text(encoding="utf-8"))["schema_version"]
        == migration.SCHEMA_VERSION
    )
    assert load_config(path).config.schema_version == 1


def test_licence_files_and_metadata() -> None:
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in licence and "Version 2.0, January 2004" in licence
    assert "END OF TERMS AND CONDITIONS" in licence
    assert "breathlab" in (ROOT / "NOTICE").read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "Apache-2.0" and "LICENSE" in project["license-files"]
    for name in (
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CODE_OF_CONDUCT.md",
        "CITATION.cff",
        "CHANGELOG.md",
    ):
        assert (ROOT / name).is_file(), name
    assert "not a medical device" in (ROOT / "docs" / "INTENDED_USE.md").read_text(encoding="utf-8")
    assert "not a medical device" in (ROOT / "src/breathlab/report/template.html").read_text(
        encoding="utf-8"
    )


def test_runtime_dependencies_have_no_copyleft_licence() -> None:
    spec = importlib.util.spec_from_file_location(
        "third_party_licenses", ROOT / "scripts" / "third_party_licenses.py"
    )
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    rows = module.report()
    names = {name.lower() for name, _version, _licence in rows}
    assert {"numpy", "pandas", "scikit-learn", "nicegui"} <= names
    assert "pytest" not in names and "ruff" not in names  # development tools are not shipped
    assert not [line for line in module.problems(rows) if "copyleft" in line]
    fake = [("a", "1", "GPL-3.0-only"), ("b", "1", "MIT OR GPL-2.0"), ("c", "1", "LGPL-3.0")]
    found = module.problems(fake)
    assert "copyleft" in found[0] and "several licences" in found[1] and "LGPL" in found[2]
