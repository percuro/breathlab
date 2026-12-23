from pathlib import Path

import pytest

from breathlab.config import ConfigError, deep_merge, load_config


def test_minimal_config_defaults(write_config) -> None:
    loaded = load_config(write_config("pipeline: {steps: [{id: a, step: demo.generate}]}\n"))
    assert loaded.config.name == "run"  # from the file name
    assert loaded.config.seed == 42
    assert loaded.config.project.name == "default"
    assert loaded.config.output.root is None


def test_unknown_key_is_rejected_with_path(write_config) -> None:
    path = write_config("seed: 1\nfoo: 2\npipeline: {steps: [{id: a, step: x, bogus: 1}]}\n")
    with pytest.raises(ConfigError) as info:
        load_config(path)
    paths = [p.path for p in info.value.problems]
    assert "foo" in paths
    assert "pipeline.steps[0] (id=a).bogus" in paths


def test_duplicate_ids_rejected(write_config) -> None:
    text = """
    pipeline:
      steps:
        - {id: a, step: demo.generate}
        - id: cv
          step: demo.cv
          steps: [{id: a, step: demo.logistic}]
    """
    with pytest.raises(ConfigError, match="duplicate step ids: a"):
        load_config(write_config(text))


def test_relative_output_root_resolved_against_config(write_config) -> None:
    path = write_config("output: {root: ../out}\n")
    loaded = load_config(path)
    assert loaded.config.output.root == (path.parent / "../out")


def test_use_base_file_and_override(write_config) -> None:
    write_config("project: {name: base}\nseed: 7\noutput: {cache: false}\n", "base.yaml")
    path = write_config("use: base.yaml\nseed: 8\n")
    cfg = load_config(path).config
    assert cfg.project.name == "base"
    assert cfg.seed == 8  # own key wins
    assert cfg.output.cache is False


def test_use_template_merges_steps_by_id(write_config) -> None:
    text = """
    pipeline:
      use: template:demo
      steps:
        - {id: filter, params: {keep: 3}}
        - {id: extra, step: demo.cv_summary, after: summary}
        - {id: means, remove: true}
    """
    steps = load_config(write_config(text)).config.pipeline.steps
    ids = [s.id for s in steps]
    assert "means" not in ids
    assert ids.index("extra") == ids.index("summary") + 1
    flt = next(s for s in steps if s.id == "filter")
    assert flt.step == "demo.variance_filter" and flt.params == {"keep": 3}
    cv = next(s for s in steps if s.id == "cv")
    assert [c.id for c in cv.steps] == ["scale", "model"]


def test_use_cycle_detected(write_config) -> None:
    write_config("use: b.yaml\n", "a.yaml")
    write_config("use: a.yaml\n", "b.yaml")
    with pytest.raises(ConfigError, match="circular"):
        load_config(write_config("use: a.yaml\n"))


def test_unknown_template(write_config) -> None:
    with pytest.raises(ConfigError, match="unknown template 'nope'"):
        load_config(write_config("pipeline: {use: 'template:nope'}\n"))


def test_invalid_yaml(write_config) -> None:
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(write_config("a: [1, 2\n"))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "nope.yaml")


def test_deep_merge_semantics() -> None:
    base = {"a": {"x": 1, "y": [1, 2]}, "steps": [{"id": "s1", "p": 1}, {"id": "s2"}]}
    over = {"a": {"y": [3]}, "steps": [{"id": "s0", "before": "s1"}, {"id": "s1", "p": 2}]}
    out = deep_merge(base, over)
    assert out["a"] == {"x": 1, "y": [3]}  # plain lists are replaced
    assert out["steps"] == [{"id": "s0"}, {"id": "s1", "p": 2}, {"id": "s2"}]
    assert base["steps"][0]["p"] == 1  # inputs untouched


def test_unknown_anchor() -> None:
    with pytest.raises(ConfigError, match="unknown anchor"):
        deep_merge([{"id": "a"}], [{"id": "b", "after": "zzz"}])


def test_duplicate_yaml_keys_rejected(write_config) -> None:
    with pytest.raises(ConfigError, match="duplicate key 'seed'"):
        load_config(write_config("seed: 1\nseed: 2\n"))
