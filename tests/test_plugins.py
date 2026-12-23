"""Plugin API v1 (dev log M23 B): the stable surface, the version check before
registration, failing plugins skipped and reported, plugin steps named in the run
manifest. Test plugins in tests/fixtures/plugins."""

from __future__ import annotations

import json
import sys
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from typer.testing import CliRunner

from breathlab import api, plugins
from breathlab.pipeline import registry

FIXTURES = Path(__file__).parent / "fixtures" / "plugins"
MODULES = ("bl_plugin_ok", "bl_plugin_old_api", "bl_plugin_broken", "bl_plugin_bad_step")


@pytest.fixture
def fake_plugins(monkeypatch):
    """The four test plugins as entry points of breathlab.steps; registry and plugin
    list restored afterwards."""
    registry.load_steps()  # the built-in steps live in the registry that is restored
    monkeypatch.syspath_prepend(str(FIXTURES))
    for module in MODULES:
        monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))
    monkeypatch.setattr(plugins, "_PLUGINS", {})
    eps = [
        EntryPoint(name=m.removeprefix("bl_"), value=m, group="breathlab.steps") for m in MODULES
    ]
    monkeypatch.setattr(
        plugins, "entry_points", lambda group: eps if group == "breathlab.steps" else []
    )
    plugins.load_plugins([], "breathlab.steps")
    return {p.name: p for p in plugins._PLUGINS.values()}


def test_the_api_surface() -> None:
    assert api.PLUGIN_API_VERSION == 1
    for name in api.__all__:
        assert getattr(api, name) is not None, name
    api.require(1)
    with pytest.raises(api.PluginAPIError, match="plugin API 2"):
        api.require(2)


def test_failing_plugins_are_skipped_and_reported(fake_plugins) -> None:
    found = fake_plugins
    assert found["plugin_ok"].loaded
    assert "plugin_demo.negate" in registry._REGISTRY
    old = found["plugin_old_api"]
    assert not old.loaded and "plugin API 99" in old.error
    assert "plugin_old.step" not in registry._REGISTRY  # checked before registration
    assert found["plugin_broken"].error.startswith("ModuleNotFoundError")
    assert "invalid step 'plugin_bad.uses_labels'" in found["plugin_bad_step"].error
    assert "plugin_bad.uses_labels" not in registry._REGISTRY


def test_plugin_steps_are_named_in_the_manifest(fake_plugins, tmp_path, write_config) -> None:
    from conftest import DEMO_SMALL

    from breathlab.runner import execute_run

    assert plugins.origin(registry._REGISTRY["plugin_demo.negate"]) == {
        "module": "bl_plugin_ok",
        "distribution": None,  # not installed as a distribution in the test
        "version": None,
    }
    assert plugins.origin(registry._REGISTRY["model.enet"]) is None  # breathlab's own
    text = DEMO_SMALL.replace(
        "- {id: cv, params: {k: 3, repeats: 1}}",
        "- {id: cv, params: {k: 3, repeats: 1}, "
        "steps: [{id: negate, step: plugin_demo.negate, before: scale}]}",
    )
    outcome = execute_run(write_config(text))
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    manifest = json.loads(outcome.run.manifest_file.read_text(encoding="utf-8"))
    named = {entry["step"]: entry["module"] for entry in manifest["plugins"]}
    assert named.pop("plugin_demo.negate") == "bl_plugin_ok"
    # the engine test steps of this run are a plugin under development (conftest)
    assert named and set(named.values()) == {"engine_steps"}


def test_the_cli_lists_plugins_and_failures(fake_plugins, monkeypatch) -> None:
    from breathlab.cli import app

    monkeypatch.setattr(
        plugins, "installed", lambda: sorted(fake_plugins.values(), key=lambda p: p.name)
    )
    result = CliRunner().invoke(app, ["plugins"])
    assert result.exit_code == 1  # a plugin failed
    assert "breathlab.steps: plugin_ok (?): loaded" in result.output
    assert "step plugin_demo.negate" in result.output
    assert "plugin_old_api (?): NOT LOADED - PluginAPIError" in result.output


def test_steps_of_breathlab_are_not_listed_as_plugins() -> None:
    own = [
        name
        for name, cls in registry.all_steps().items()
        if cls.__module__.startswith("breathlab.")  # not the steps the tests register
    ]
    assert "model.enet" in own and plugins.plugin_steps(own) == []


def test_a_module_under_development_is_loaded_and_listed() -> None:
    found = {(p.group, p.name): p for p in plugins.installed()}
    info = found[(plugins.DEVELOPMENT, "engine_steps")]  # named in BREATHLAB_PLUGINS
    assert info.loaded and "demo.cv" in registry.all_steps()
    assert plugins.origin(registry.all_steps()["demo.cv"])["module"] == "engine_steps"


def test_a_broken_module_under_development_is_reported(monkeypatch) -> None:
    monkeypatch.setenv(plugins.DEVELOPMENT, "engine_steps, no_such_plugin_module")
    monkeypatch.setattr(plugins, "_PLUGINS", dict(plugins._PLUGINS))
    monkeypatch.setattr(plugins, "entry_points", lambda group: [])  # no installed plugin
    plugins.load_plugins((), "breathlab.steps")
    info = plugins._PLUGINS[(plugins.DEVELOPMENT, "no_such_plugin_module")]
    assert not info.loaded and info.error.startswith("ModuleNotFoundError")
