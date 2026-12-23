"""Reproducibility (dev log M24 C): the result tables do not depend on how many worker
processes compute them. Synthetic data only."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_ml import SMOKE, config, enose_study

from breathlab.resources import ENV_CPUS
from breathlab.runner import execute_run
from breathlab.runs import reproduction


def test_cv_and_permutation_do_not_depend_on_the_number_of_workers(
    tmp_path: Path, write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_CPUS, "4")  # the tests run with a budget of one core (conftest)
    root = enose_study(tmp_path / "data", n_subjects=12)
    runs = []
    for jobs in (1, 4):
        steps = SMOKE.rstrip("\n") + (
            f"\n    - {{id: cv, params: {{n_jobs: {jobs}}}}}"
            f"\n    - {{id: permutation, params: {{n_jobs: {jobs}}}}}\n"
        )
        text = config(root, steps).replace("name: ml", f"name: jobs{jobs}")
        text += "\noutput: {cache: false}\n"
        outcome = execute_run(write_config(text, f"jobs{jobs}.yaml"))
        assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
        runs.append(outcome.run.path)
    found = reproduction(runs[0], runs[1])
    assert found["identical"], found["tables"]["different"]
