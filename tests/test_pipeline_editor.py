"""Pipeline editor (M8): edits are accepted only when the compiler accepts them."""

from pathlib import Path
from typing import Any

import pytest

from breathlab.config import PipelineConfig
from breathlab.pipeline import Scope, Stage, Step, compile_pipeline, register_step
from breathlab.pipeline.editor import (
    EditRejected,
    connect,
    disconnect,
    edge_keys,
    flow_graph,
    insert_index,
    insert_step,
    list_templates,
    rewired,
    save_template,
)
from breathlab.pipeline.types import FeatureMatrix, Input, Labels, StatTable


@register_step("edtest.descriptive_features")
class _DescriptiveFeatures(Step):
    """Label-using features (must never feed a model)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    inputs = {"features": FeatureMatrix, "labels": Labels}
    outputs = {"features": FeatureMatrix}
    hidden = True


@register_step("edtest.optional_table")
class _OptionalTable(Step):
    """A report-stage step with an optional input."""

    stage = Stage.REPORT
    scope = Scope.POST_HOC
    inputs = {"table": Input(StatTable, optional=True)}
    outputs = {"table": StatTable}
    hidden = True


def compiled(steps: list[dict[str, Any]]):
    return compile_pipeline(PipelineConfig.model_validate({"steps": steps}))


def demo() -> list[dict[str, Any]]:
    return [
        {"id": "data", "step": "demo.generate"},
        {"id": "log", "step": "demo.log"},
        {"id": "filter", "step": "demo.variance_filter"},
        {"id": "means", "step": "demo.group_means"},
        {
            "id": "cv",
            "step": "demo.cv",
            "steps": [
                {"id": "scale", "step": "demo.standardise"},
                {"id": "model", "step": "demo.logistic"},
            ],
        },
        {"id": "summary", "step": "demo.cv_summary"},
        {"id": "report", "step": "demo.report"},
    ]


def sources(steps: list[dict[str, Any]], target: str, name: str) -> list[str]:
    return [e.source for e in compiled(steps).node(target).inputs[name]]


def test_connect_replaces_single_input_and_writes_explicit_inputs() -> None:
    steps = demo()
    new = connect(steps, "data", "features", "filter", "features")
    assert sources(new, "filter", "features") == ["data"]
    item = next(s for s in new if s["id"] == "filter")
    assert item["inputs"] == {"features": "data.features"}  # data has two outputs
    assert compiled(new).ok
    assert steps == demo()  # the input list is not changed in place


def test_connect_rejects_wrong_type_leakage_and_self() -> None:
    steps = demo()
    with pytest.raises(EditRejected, match="needs FeatureMatrix"):
        connect(steps, "data", "labels", "filter", "features")
    with pytest.raises(EditRejected, match="itself"):
        connect(steps, "log", "features", "log", "features")
    cv = {**steps[4], "inputs": {"features": "filter"}}  # auto-wiring would pick peek
    peek = [*steps[:4], {"id": "peek", "step": "edtest.descriptive_features"}, cv, *steps[5:]]
    assert compiled(peek).ok
    with pytest.raises(EditRejected, match="leakage"):
        connect(peek, "peek", "features", "cv", "features")


def test_connect_rejects_stage_order() -> None:
    with pytest.raises(EditRejected, match="stage order"):
        connect(demo(), "filter", "features", "log", "features")


def test_connect_moves_a_later_source_only_when_nothing_else_changes() -> None:
    steps = [
        {"id": "data", "step": "demo.generate"},
        {"id": "means", "step": "demo.group_means"},
        {"id": "summary_src", "step": "demo.wait"},
        {"id": "report", "step": "demo.report", "inputs": {"tables": ["means"]}},
        {"id": "late", "step": "demo.wait"},
    ]
    new = connect(steps, "late", "table", "report", "tables")
    assert [s["id"] for s in new].index("late") < [s["id"] for s in new].index("report")
    assert sources(new, "report", "tables") == ["means", "late"]
    before, after = edge_keys(compiled(steps)), edge_keys(compiled(new))
    assert after - before == {("late", "table", "report", "tables")}
    assert before <= after


def test_disconnect_optional_and_many_but_not_required() -> None:
    steps = demo()
    new = disconnect(steps, "means", "table", "report", "tables")
    assert sources(new, "report", "tables") == ["summary"]
    with pytest.raises(EditRejected, match="needs this input"):
        disconnect(steps, "log", "features", "filter", "features")
    opt = [*steps, {"id": "opt", "step": "edtest.optional_table"}]
    assert sources(opt, "opt", "table") == ["summary"]
    cut = disconnect(opt, "summary", "table", "opt", "table")
    assert sources(cut, "opt", "table") == []
    assert compiled(cut).ok


def test_explicit_empty_required_input_is_an_error() -> None:
    steps = demo()[:3]
    steps[2]["inputs"] = {"features": []}
    assert "this input is required" in "\n".join(str(p) for p in compiled(steps).errors)


def test_restriction_list_becomes_explicit_mapping() -> None:
    steps = demo()
    steps[3]["inputs"] = ["data"]  # means: features and labels from data
    new = connect(steps, "filter", "features", "means", "features")
    item = next(s for s in new if s["id"] == "means")
    assert item["inputs"] == {"features": "filter", "labels": "data.labels"}


def test_insert_index_by_stage_and_role() -> None:
    steps = demo()
    assert insert_index(steps, "demo.log") == 2  # after the last preprocess step
    assert insert_index(steps, "demo.cv_summary") == 6
    block = steps[4]["steps"]
    assert insert_index(steps, "demo.standardise", block) == 1  # before the model
    assert insert_index(steps, "demo.logistic", block) == 2


def test_rewired_reports_changed_inputs_of_existing_steps() -> None:
    steps = demo()
    added = [*steps[:2], {"id": "log2", "step": "demo.log"}, *steps[2:]]
    changes = rewired(compiled(steps), compiled(added))
    assert [(c.target, c.input, c.before, c.after) for c in changes] == [
        ("filter", "features", ("log.features",), ("log2.features",))
    ]


def test_flow_graph_layout_and_ports() -> None:
    graph = flow_graph(compiled(demo()), status={"log": "running"})
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert nodes["data"]["position"]["y"] < nodes["log"]["position"]["y"]  # layered rows
    assert nodes["cv"]["type"] == "block"
    assert nodes["model"]["parentNode"] == "cv"
    assert nodes["log"]["data"]["state"] == "running"
    report_in = nodes["report"]["data"]["inputs"][0]
    assert report_in["many"] and report_in["accepts"] == ["StatTable"]
    edge = next(e for e in graph["edges"] if e["target"] == "report" and e["source"] == "means")
    assert edge["targetHandle"] == "in:tables" and edge["data"]["removable"]
    assert any(e["source"] == "scale" and e["target"] == "model" for e in graph["edges"])


def test_flow_graph_marks_errors() -> None:
    graph = flow_graph(compiled([{"id": "log", "step": "demo.log"}]))
    assert graph["nodes"][0]["data"]["errors"]


def test_templates_round_trip(tmp_path: Path) -> None:
    path = save_template(demo(), tmp_path, "my pipeline")
    (tmp_path / "other.yaml").write_text("name: not a template\n", encoding="utf-8")
    assert list_templates(tmp_path) == {"my_pipeline": path}
    assert list_templates(tmp_path / "missing") == {}


def test_insert_step_top_level_and_into_block() -> None:
    steps = demo()
    new = insert_step(steps, "demo.log", "log2")
    assert [s["id"] for s in new][:4] == ["data", "log", "log2", "filter"]
    nested = insert_step(steps, "demo.standardise", "scale2", parent="cv")
    assert [c["id"] for c in nested[4]["steps"]] == ["scale", "scale2", "model"]
    assert compiled(nested).ok
    assert steps == demo()


def test_flow_graph_layers_follow_the_data_flow() -> None:
    nodes = {n["id"]: n for n in flow_graph(compiled(demo()))["nodes"]}
    y = {k: v["position"]["y"] for k, v in nodes.items() if v["type"] != "child"}
    assert y["data"] < y["log"] < y["filter"] < y["means"] < y["summary"] < y["report"]
    assert y["means"] == y["cv"]  # both use filter's output: same row, side by side
    assert nodes["means"]["position"]["x"] != nodes["cv"]["position"]["x"]
