from typing import Any

import pytest

from breathlab.config import PipelineConfig
from breathlab.pipeline import (
    BlockStep,
    InFoldStep,
    Scope,
    Stage,
    Step,
    StepContext,
    compile_pipeline,
    register_step,
    to_mermaid,
)
from breathlab.pipeline.types import FeatureMatrix


def compile_steps(steps: list[dict[str, Any]]):
    return compile_pipeline(PipelineConfig.model_validate({"steps": steps}))


def messages(pipeline) -> str:
    return "\n".join(str(p) for p in pipeline.problems)


DEMO = [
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


def test_demo_pipeline_compiles_and_autowires() -> None:
    p = compile_steps(DEMO)
    assert p.ok, messages(p)
    cv = p.node("cv")
    assert [(e.source, e.output) for e in cv.inputs["features"]] == [("filter", "features")]
    assert [(e.source, e.output) for e in cv.inputs["labels"]] == [("data", "labels")]
    assert [c.id for c in cv.children] == ["scale", "model"]
    report = p.node("report")
    assert [e.source for e in report.inputs["tables"]] == ["means", "summary"]


def test_explicit_inputs_and_list_restriction() -> None:
    steps = [*DEMO[:3]]
    steps[2] = {**steps[2], "inputs": {"features": "data.features"}}  # skip the log step
    p = compile_steps(steps)
    assert p.ok, messages(p)
    assert p.node("filter").inputs["features"][0].source == "data"

    restricted = [*DEMO[:3]]
    restricted[2] = {**restricted[2], "inputs": ["data"]}
    p = compile_steps(restricted)
    assert p.node("filter").inputs["features"][0].source == "data"


def test_unknown_step_suggests() -> None:
    p = compile_steps([{"id": "a", "step": "demo.generat"}])
    assert not p.ok
    assert "did you mean demo.generate" in messages(p)


def test_a_removed_step_says_what_to_use() -> None:
    p = compile_steps([{"id": "a", "step": "model.plsda"}])
    assert not p.ok
    assert "unknown step type 'model.plsda': removed in 0.2" in messages(p)
    assert "use model.enet" in messages(p) and "did you mean" not in messages(p)


def test_param_errors_have_yaml_path() -> None:
    p = compile_steps([{"id": "a", "step": "demo.generate", "params": {"n_subjects": 1, "x": 1}}])
    paths = [e.path for e in p.errors]
    assert "pipeline.steps[0] (id=a).params.n_subjects" in paths
    assert "pipeline.steps[0] (id=a).params.x" in paths
    assert all(e.node == "a" for e in p.errors)


def test_step_check_hook() -> None:
    p = compile_steps(
        [{"id": "a", "step": "demo.generate", "params": {"n_features": 2, "n_informative": 5}}]
    )
    assert "n_informative must not exceed n_features" in messages(p)


def test_missing_input() -> None:
    p = compile_steps([{"id": "log", "step": "demo.log"}])
    assert "no earlier step produces FeatureMatrix" in messages(p)


def test_bad_explicit_refs() -> None:
    p = compile_steps(
        [
            {"id": "data", "step": "demo.generate"},
            {"id": "log", "step": "demo.log", "inputs": {"features": "later"}},
            {"id": "later", "step": "demo.log"},
        ]
    )
    assert "'later' is not an earlier, enabled step" in messages(p)
    p = compile_steps(
        [
            {"id": "data", "step": "demo.generate"},
            {"id": "log", "step": "demo.log", "inputs": {"features": "data.labels"}},
        ]
    )
    assert "needs FeatureMatrix" in messages(p)
    p = compile_steps(
        [
            {"id": "data", "step": "demo.generate"},
            {"id": "log", "step": "demo.log", "inputs": {"nope": "data"}},
        ]
    )
    assert "unknown input" in messages(p)


def test_disabled_step_is_skipped_in_wiring() -> None:
    steps = [dict(s) for s in DEMO[:3]]
    steps[1]["enabled"] = False
    p = compile_steps(steps)
    assert p.ok
    assert p.node("filter").inputs["features"][0].source == "data"


def test_stage_order_violation() -> None:
    p = compile_steps(
        [
            {"id": "data", "step": "demo.generate"},
            {"id": "filter", "step": "demo.variance_filter"},
            {"id": "log", "step": "demo.log"},  # preprocess after filter
        ]
    )
    assert "stage order" in messages(p)


def test_leakage_descriptive_output_cannot_feed_model() -> None:
    p = compile_steps(
        [
            {"id": "data", "step": "demo.generate"},
            {"id": "peek", "step": "test.descriptive_features"},
            {
                "id": "cv",
                "step": "demo.cv",
                "steps": [{"id": "model", "step": "demo.logistic"}],
            },
        ]
    )
    assert not p.ok
    assert "leakage" in messages(p)
    assert any(e.node == "cv" for e in p.errors)


def test_descriptive_output_may_feed_report() -> None:
    p = compile_steps([DEMO[0], DEMO[3], {"id": "report", "step": "demo.report"}])
    assert p.ok, messages(p)


def test_in_fold_step_outside_block() -> None:
    p = compile_steps([{"id": "m", "step": "demo.logistic"}])
    assert "must be nested inside a CV block" in messages(p)


def test_block_children_rules() -> None:
    p = compile_steps(
        [
            DEMO[0],
            {"id": "cv", "step": "demo.cv", "steps": [{"id": "s", "step": "demo.standardise"}]},
        ]
    )
    assert "last nested step must be an estimator" in messages(p)
    p = compile_steps(
        [DEMO[0], {"id": "cv", "step": "demo.cv", "steps": [{"id": "x", "step": "demo.log"}]}]
    )
    assert "only in_fold steps can be nested" in messages(p)
    p = compile_steps([{**DEMO[0], "steps": [{"id": "m", "step": "demo.logistic"}]}])
    assert "only CV block steps can contain nested steps" in messages(p)


def test_empty_pipeline() -> None:
    assert not compile_steps([]).ok


def test_class_level_rules() -> None:
    with pytest.raises(TypeError, match="uses labels"):

        @register_step("bad.labels")
        class _A(Step):
            stage = Stage.PREPROCESS
            scope = Scope.PER_SAMPLE
            requires = frozenset({"labels"})

    with pytest.raises(TypeError, match="descriptive steps belong"):

        @register_step("bad.desc")
        class _B(Step):
            stage = Stage.FILTER
            scope = Scope.DESCRIPTIVE

    with pytest.raises(TypeError, match="in_fold steps must subclass"):

        @register_step("bad.infold")
        class _C(Step):
            stage = Stage.MODEL
            scope = Scope.IN_FOLD

    with pytest.raises(TypeError, match="cv_block"):

        @register_step("bad.block")
        class _D(BlockStep):
            stage = Stage.EVALUATE

    with pytest.raises(ValueError, match="namespace"):
        register_step("nonamespace")


def test_registered_infold_and_block_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    from breathlab.pipeline import registry

    # a copy of the registry: the steps of this test must not reach the other tests of
    # this process (tests/test_docs.py lists every registered step)
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))

    @register_step("tmp.ok_infold")
    class _E(InFoldStep):
        stage = Stage.MODEL
        role = "estimator"

    @register_step("tmp.ok_step")
    class _F(Step):
        stage = Stage.PREPROCESS
        scope = Scope.PER_SAMPLE
        inputs = {"features": FeatureMatrix}

        def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
            return {}


def test_mermaid_export() -> None:
    p = compile_steps(DEMO)
    text = to_mermaid(p, status={"data": "done", "cv": "running"})
    assert text.startswith("flowchart LR")
    assert 'subgraph stage_model["model"]' in text
    assert "subgraph b_cv" in text
    assert "n_scale --> n_model" in text
    assert "n_filter -->|FeatureMatrix| b_cv" in text
    assert "class n_data done" in text or "n_data" in text.split("class ")[-1]
    assert "descriptive" in text


def test_mermaid_marks_errors() -> None:
    p = compile_steps([{"id": "log", "step": "demo.log"}])
    text = to_mermaid(p)
    assert "class n_log error" in text
