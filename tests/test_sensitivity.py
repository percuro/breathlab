"""Pre-specified sensitivity analyses (dev log M27). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.config import load_config
from breathlab.config.errors import ConfigError
from breathlab.plan import lock_plan, plan_status
from breathlab.runner import check_all
from breathlab.sensitivity import for_variant, variant_names

RESOLVED = {
    "name": "study",
    "pipeline": {
        "steps": [
            {"id": "a", "step": "demo.generate"},
            {"id": "b", "step": "demo.standardise", "params": {"x": 1}},
        ]
    },
    "sensitivity": [
        {"name": "wide", "steps": [{"id": "b", "params": {"x": 2}}]},
        {"name": "without_b", "steps": [{"id": "b", "remove": True}]},
    ],
}


def test_a_variant_merges_its_overrides_into_the_pipeline() -> None:
    assert variant_names(RESOLVED) == ["wide", "without_b"]
    wide = for_variant(RESOLVED, "wide")
    assert wide["name"] == "study_sens_wide" and wide["sensitivity_variant"] == "wide"
    assert wide["pipeline"]["steps"][1] == {
        "id": "b",
        "step": "demo.standardise",
        "params": {"x": 2},
    }
    assert "sensitivity" not in wide  # a variant run holds no further variants
    assert [s["id"] for s in for_variant(RESOLVED, "without_b")["pipeline"]["steps"]] == ["a"]
    assert RESOLVED["pipeline"]["steps"][1]["params"] == {"x": 1}  # not modified
    with pytest.raises(ValueError, match="unknown sensitivity variant"):
        for_variant(RESOLVED, "other")


def test_variants_of_a_locked_plan_follow_the_lock(tmp_path: Path) -> None:
    cfg = tmp_path / "project.yaml"
    cfg.write_text("name: study\n", encoding="utf-8")
    lock_plan(cfg, RESOLVED)
    assert plan_status(cfg, for_variant(RESOLVED, "wide"))["follows"]
    changed = for_variant(RESOLVED, "wide")
    changed["pipeline"]["steps"][1]["params"]["x"] = 3  # not pre-specified
    assert not plan_status(cfg, changed)["follows"]


def gcms_config(tmp_path: Path, variants: str) -> str:
    from test_gcms import config, study

    root = study(tmp_path, n=8)
    steps = """    - {id: crop, params: {rt_min: 90, mz_min: 35, mz_max: 120}}
    - {id: baseline, params: {lam: 1.0e6, p: 0.001}}
    - {id: grid, params: {start: 90, end: 660, width: 30, mz_min: 35, mz_max: 120}}
    - {id: data, params: {contrast: case_vs_control}}"""
    text = config(root, steps, "  use: [template:standard_gcms, template:smoke]")
    return text + variants


def test_variant_problems_are_named_before_the_run(tmp_path: Path, write_config) -> None:
    bad = """sensitivity:
  - name: lam_negative
    steps: [{id: baseline, params: {lam: -1}}]
"""
    loaded = load_config(write_config(gcms_config(tmp_path, bad)))
    _pipeline, problems = check_all(loaded)
    assert any(p.path.startswith("sensitivity (lam_negative)") for p in problems), problems
    twice = """sensitivity:
  - {name: a, steps: [{id: grid, params: {width: 20}}]}
  - {name: a, steps: [{id: grid, params: {width: 10}}]}
"""
    with pytest.raises(ConfigError, match="its own name"):
        load_config(write_config(gcms_config(tmp_path / "x", twice), "twice.yaml"))


def test_an_auc_without_interval_is_said_in_words() -> None:
    from breathlab.sensitivity import auc_text

    assert auc_text({"auc": None}) == "-"
    assert auc_text({"auc": 1.0, "ci_low": None, "ci_high": None}) == "1.000 (no interval)"
    assert auc_text({"auc": 0.8, "ci_low": 0.7, "ci_high": 0.9}) == "0.800 (0.700 to 0.900)"


def test_sensitivity_run_and_summary(tmp_path: Path, write_config) -> None:
    variants = """sensitivity:
  - name: grid_wide
    description: twice the cell width
    steps: [{id: grid, params: {width: 60}}]
"""
    path = write_config(gcms_config(tmp_path, variants))
    result = CliRunner().invoke(app, ["sensitivity", "run", str(path)])
    assert result.exit_code == 0, result.output
    assert "primary: done" in result.output and "grid_wide: done" in result.output
    summary_file = next(
        Path(line.split("summary: ")[1])
        for line in result.output.splitlines()
        if line.startswith("summary: ")
    )
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    rows = {r["variant"]: r for r in summary["rows"]}
    assert set(rows) == {"primary", "grid_wide"}
    assert (rows["primary"]["features"], rows["grid_wide"]["features"]) == (19 * 86, 10 * 86)
    assert any("width" in c for c in rows["grid_wide"]["changed"])
    assert summary["auc_range"]["case_vs_control"]["runs"] == 2
    markdown = summary_file.with_suffix(".md").read_text(encoding="utf-8")
    assert "The primary analysis is the result." in markdown
