"""Compare two runs (U4): settings diff and key results (synthetic run folders)."""

import json
from pathlib import Path

import yaml
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.compare import compare_runs, config_diff, flatten


def run(folder: Path, config: dict, auc: float | None) -> Path:
    (folder / "shareable" / "report").mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (folder / "shareable" / "report" / "report.html").write_text("<html></html>", encoding="utf-8")
    entry = {"contrast": "a_vs_b", "persons": {"case": 5, "control": 5}, "model": "RF"}
    if auc is not None:
        entry["auc"] = {"value": auc, "ci_low": auc - 0.1, "ci_high": None}
    entry["evidence"] = {"status": "clean"}
    results = {"version": 1, "comparisons": [entry]}
    (folder / "shareable" / "report" / "results.json").write_text(
        json.dumps(results), encoding="utf-8"
    )
    return folder


STEPS = [{"id": "curve", "params": {"seconds": 60}}, {"id": "cv", "params": {"outer_k": 5}}]


def test_flatten_keys_list_items_by_id() -> None:
    flat = flatten({"pipeline": {"steps": STEPS}, "seed": 1})
    assert flat == {
        "pipeline.steps[curve].params.seconds": 60,
        "pipeline.steps[cv].params.outer_k": 5,
        "seed": 1,
    }
    inserted = [{"id": "new", "step": "features.select"}, *STEPS]
    diff = config_diff({"pipeline": {"steps": STEPS}}, {"pipeline": {"steps": inserted}})
    assert diff == [{"key": "pipeline.steps[new].step", "a": None, "b": "features.select"}]


def test_compare_runs_and_cli(tmp_path: Path) -> None:
    a = run(tmp_path / "a", {"name": "x", "seed": 1, "pipeline": {"steps": STEPS}}, 0.8)
    changed = [{"id": "curve", "params": {"seconds": 50}}, STEPS[1]]
    b = run(tmp_path / "b", {"name": "y", "seed": 1, "pipeline": {"steps": changed}}, None)
    diff = compare_runs(a, b)
    assert diff["settings"] == [{"key": "pipeline.steps[curve].params.seconds", "a": 60, "b": 50}]
    (row,) = diff["results"]
    assert row["a"]["auc"] == 0.8 and row["b"]["auc"] is None
    out = CliRunner().invoke(app, ["compare", str(a), str(b)])
    assert out.exit_code == 0, out.output
    assert "pipeline.steps[curve].params.seconds: 60 -> 50" in out.output
    assert "AUC 0.800 (CI 0.700 to ?)" in out.output and "a_vs_b [B]: -" in out.output
