"""Shared fixtures. Every test runs with its own BREATHLAB_HOME (never ~/data/breathlab)."""

from __future__ import annotations

import os
import shutil
import textwrap
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from breathlab.pipeline import Scope, Stage, Step, StepContext, StepParams, register_step
from breathlab.pipeline.types import FeatureMatrix, Labels, StatTable

SECRET_ID = "SUBJ-4711"  # stands in for a sample ID that must never reach the console

# The engine test steps (demo.*) are a plugin under development: loaded in this process
# and in the processes that run jobs (breathlab/plugins.py: BREATHLAB_PLUGINS)
TESTS = Path(__file__).parent
os.environ["BREATHLAB_PLUGINS"] = "engine_steps"
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (str(TESTS), os.environ.get("PYTHONPATH", "")) if p
)


@register_step("test.fail")
class FailStep(Step):
    """Raises an error whose message names a (fake) sample."""

    stage = Stage.EVALUATE
    scope = Scope.POST_HOC
    outputs = {"table": StatTable}
    hidden = True

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        raise ValueError(f"broken measurement {SECRET_ID}")


@register_step("test.descriptive_features")
class DescriptiveFeatures(Step):
    """A descriptive step that (wrongly) produces features from labels."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "labels": Labels}
    outputs = {"features": FeatureMatrix}
    hidden = True

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        return {"features": inputs["features"]}


@register_step("test.counter")
class CounterStep(Step):
    """Counts executions (cache tests)."""

    stage = Stage.REPORT
    scope = Scope.POST_HOC
    inputs = {"table": StatTable}
    outputs = {"table": StatTable}
    hidden = True
    calls = 0

    class Params(StepParams):
        tag: str = "a"

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        type(self).calls += 1
        return {"table": pd.DataFrame({"tag": [self.params.tag]})}  # type: ignore[attr-defined]


@pytest.fixture(autouse=True)
def breathlab_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("BREATHLAB_HOME", str(home))
    (home / "templates").mkdir(parents=True)  # the template of the engine test steps
    shutil.copy(TESTS / "templates" / "demo.yaml", home / "templates" / "demo.yaml")
    # pytest-xdist runs the tests in parallel already: per-run steps without workers
    # (tests/test_parallel_runs.py sets its own number)
    monkeypatch.setenv("BREATHLAB_N_JOBS", "1")
    # the same for the folds and permutations: one core per test (dev log R8); the tests
    # of the parallel paths set their own budget
    monkeypatch.setenv("BREATHLAB_CPUS", "1")
    # no test talks to GitHub (tests/test_updates.py replaces the request)
    from breathlab import i18n, updates

    def no_network() -> bytes:
        raise OSError("no network in tests")

    monkeypatch.setattr(updates, "_fetch", no_network)
    updates.remember(None)
    i18n.reset()  # UI language: back to the stored default (English in a fresh home)
    return home


@pytest.fixture
def write_config(tmp_path: Path):
    """Write a YAML config (dedented) into tmp_path and return its path."""

    def _write(text: str, name: str = "run.yaml") -> Path:
        path = tmp_path / "configs" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    return _write


DEMO_SMALL = """
name: demo
pipeline:
  use: template:demo
  steps:
    - {id: data, params: {n_subjects: 12, n_features: 6, n_informative: 2}}
    - {id: filter, params: {keep: 4}}
    - {id: cv, params: {k: 3, repeats: 1}}
"""


def settle_plan(state: Any) -> None:
    """Answer every open decision of the Plan screen as a user would quickly do it (the
    proposals, the first choice, the step's own values) - for tests that start a run
    from the user interface (dev log R5)."""
    from breathlab import profile
    from breathlab.planning import build
    from breathlab.planning.proposal import VALUE, propose

    found = profile.read(state.config)
    for _round in range(3):  # a new model brings its own grid: answer again
        decisions = propose(state, found)
        answers: dict[str, Any] = {}
        for decision in decisions:
            if decision.status == "proposed":
                answers[decision.key] = decision.proposal
            elif decision.status == "asked" and decision.key.startswith(VALUE):
                grid = decision.key.endswith(".grid")
                answers[decision.key] = "step" if grid else decision.params["default"]
            elif decision.status == "asked" and decision.choices:
                answers[decision.key] = next(iter(decision.choices))
        if not answers:
            return
        build.apply(state, answers, decisions)
