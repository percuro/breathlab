"""Plan lock (U4): versions, comparison variants, deviation in the run (synthetic)."""

import json
from pathlib import Path

import yaml
from test_ml import SMOKE, config, enose_study

from breathlab.config import load_config
from breathlab.jobs.variants import for_contrast
from breathlab.plan import lock_plan, plan_hash, plan_status, plan_versions
from breathlab.runner import execute_run

RESOLVED = {
    "name": "study",
    "project": {"name": "Study"},
    "output": {"root": "/somewhere"},
    "seed": 1,
    "contrasts": [{"name": "a_vs_b"}, {"name": "c_vs_d"}],
    "pipeline": {"steps": [{"id": "data", "step": "model.dataset", "params": {}}]},
}


def test_lock_versions_never_overwrite(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    assert plan_versions(cfg) == [] and plan_status(cfg, RESOLVED) is None
    first = lock_plan(cfg, RESOLVED, note="before the first full run")
    assert first["version"] == 1 and (tmp_path / "plan" / "v1.yaml").is_file()
    renamed = {**RESOLVED, "name": "other", "output": {"root": "/elsewhere"}}
    assert lock_plan(cfg, renamed) == first  # name and output are not the plan
    changed = {**RESOLVED, "seed": 2}
    assert lock_plan(cfg, changed)["version"] == 2
    assert [v["version"] for v in plan_versions(cfg)] == [1, 2]
    assert plan_hash(renamed) == plan_hash(RESOLVED) != plan_hash(changed)


def test_one_run_per_comparison_follows_the_plan(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    lock_plan(cfg, RESOLVED)
    for name in ("a_vs_b", "c_vs_d"):
        assert plan_status(cfg, for_contrast(RESOLVED, name))["follows"]
    status = plan_status(cfg, {**RESOLVED, "seed": 9})
    assert status["follows"] is False and status["version"] == 1


def test_a_run_after_a_change_is_marked_as_deviation(tmp_path: Path, write_config) -> None:
    path = write_config(config(enose_study(tmp_path / "data"), SMOKE))
    lock_plan(path, load_config(path).resolved, note="pre-specified")
    text = path.read_text(encoding="utf-8").replace("name: ml", "name: ml\nseed: 7")
    path.write_text(text, encoding="utf-8")
    outcome = execute_run(path)
    assert outcome.state == "done"
    manifest = json.loads(outcome.run.manifest_file.read_text(encoding="utf-8"))
    assert manifest["plan"]["follows"] is False
    report = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert "This run does not follow the locked plan" in report
    results = json.loads(
        (outcome.run.shareable / "report" / "results.json").read_text(encoding="utf-8")
    )
    warnings = [w[0] for w in results["comparisons"][0]["evidence"]["warnings"]]
    assert any("does not follow the locked plan" in w for w in warnings)
    assert (
        yaml.safe_load((path.parent / "plan" / "v1.yaml").read_text(encoding="utf-8"))["name"]
        == "ml"
    )
