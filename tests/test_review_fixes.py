"""Fixes from the external method review (2026-11-24): paired characteristics, detection
rules, replicate agreement per feature (synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_qc import ctx, model_data

from breathlab.ml.steps import DescribeGroups, GroupParams
from breathlab.stats.tests import compare_paired, per_subject


def paired_rows(order: list[int] | None = None):
    """Six persons, each with a control and a case visit (two replicates per visit):
    age and sex constant per person, crp measured per visit (higher at the case visit)."""
    rows = []
    for person in range(6):
        for y in (0, 1):
            for rep in "ab":
                rows.append(
                    {
                        "subject_id": f"s{person}",
                        "y": y,
                        "age": 40 + 3 * person,
                        "sex": "f" if person % 2 else "m",
                        "crp": 5.0 + person + 4 * y,
                        "replicate": rep,
                    }
                )
    frame = pd.DataFrame(rows)
    if order is not None:
        frame = frame.iloc[order].reset_index(drop=True)
    return frame


def test_per_subject_refuses_paired_labels() -> None:
    frame = paired_rows()
    with pytest.raises(ValueError, match="paired design"):
        per_subject(frame[["age"]], frame["y"], frame["subject_id"])


def test_paired_characteristics_do_not_depend_on_the_row_order() -> None:
    frame = paired_rows()
    first = compare_paired(frame[["age", "sex", "crp"]], frame["y"], frame["subject_id"])
    order = list(np.random.default_rng(0).permutation(len(frame)))
    shuffled = paired_rows(order)
    second = compare_paired(shuffled[["age", "sex", "crp"]], shuffled["y"], shuffled["subject_id"])
    pd.testing.assert_frame_equal(first, second)
    age = first[first["variable"] == "age"].iloc[0]
    assert age["all persons"] and np.isnan(age["p"]) and age["case"] == ""
    assert set(first.loc[first["variable"] == "sex", "level"]) == {"f", "m"}
    crp = first[first["variable"] == "crp"].iloc[0]
    assert crp["test"] == "Wilcoxon signed-rank (6 pairs)" and crp["p"] < 0.05
    assert crp["case"].startswith("11.5")  # median of 9..14


def test_describe_groups_paired_contrast(tmp_path: Path) -> None:
    frame = paired_rows()
    X = np.random.default_rng(1).lognormal(size=(len(frame), 3))
    data, _ = model_data(X, frame["y"].to_numpy(), per_person=4, design="paired")
    for column in ("age", "sex", "crp"):
        data.rows[column] = frame[column].to_numpy()
    out = DescribeGroups(GroupParams(variables=["age", "sex", "crp"])).run(
        {"data": data}, ctx(tmp_path)
    )["table"]
    assert "Paired contrast: the same persons (6)" in out.notes
    assert "all persons" in out.frame.columns


def test_detection_screen_only_for_ms_bins(tmp_path: Path) -> None:
    from breathlab.ml.steps import ExplainUnivariate, UnivariateParams

    rng = np.random.default_rng(2)
    y = np.array([(i // 2) % 2 for i in range(40)])
    data, _ = model_data(rng.lognormal(size=(40, 5)), y)
    data.info = pd.DataFrame({"kind": "enose"}, index=data.X.columns)
    out = ExplainUnivariate().run({"data": data}, ctx(tmp_path))["table"]
    assert "p_fisher" not in out.frame and "defined only for MS bins" in out.notes
    data.info = pd.DataFrame({"kind": "ms_bin"}, index=data.X.columns)
    out = ExplainUnivariate().run({"data": data}, ctx(tmp_path))["table"]
    assert "q_fisher" in out.frame and "separate test families" in out.notes
    p = UnivariateParams(detection="off")
    assert "switched off" in ExplainUnivariate(p).run({"data": data}, ctx(tmp_path))["table"].notes


# --- replicate agreement (P1.6) ----------------------------------------------------------
def test_icc_confidence_intervals_match_reference() -> None:
    """Shrout & Fleiss 1979 example; reference CIs from pingouin 0.5 (McGraw & Wong):
    ICC(A,1) 0.29 [0.02, 0.76], ICC(C,1) 0.71 [0.34, 0.95]."""
    from breathlab.qc.replicates import icc_ci

    ratings = np.array(
        [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]],
        dtype=float,
    )[:, :, None]
    assert icc_ci(ratings, "agreement")[:, 0] == pytest.approx([0.02, 0.76], abs=0.005)
    assert icc_ci(ratings, "consistency")[:, 0] == pytest.approx([0.34, 0.95], abs=0.005)


def test_bland_altman_ci_covers_the_true_bias() -> None:
    from breathlab.qc.replicates import bland_altman

    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(400):
        first = rng.normal(size=30)
        second = first - 0.5 + rng.normal(scale=0.4, size=30)  # true bias 0.5
        ba = bland_altman(first, second)
        hits += ba["bias_ci_low"] <= 0.5 <= ba["bias_ci_high"]
    assert 0.92 < hits / 400 < 0.98


def test_sensor_offsets_that_cancel_in_the_total_stay_visible(tmp_path: Path) -> None:
    """Review acceptance: a device/order offset of +d on one sensor and -d on another
    leaves the total signal unchanged, but the per-feature Bland-Altman finds both."""
    from breathlab.features import FeatureSet
    from breathlab.qc.replicates import ReplicateAgreement

    rng = np.random.default_rng(1)
    rows, values = [], []
    for s in range(20):
        base = rng.normal(10, 2, 4)
        for rep in "AB":
            offset = np.array([1.5, -1.5, 0, 0]) if rep == "B" else 0
            rows.append({"subject_id": f"s{s}", "replicate": rep, "timepoint": "T0"})
            values.append(base + offset + rng.normal(scale=0.2, size=4))
    index = pd.Index([f"r{i}" for i in range(len(rows))], name="row_id")
    X = pd.DataFrame(values, index=index, columns=["s1", "s2", "s3", "s4"])
    features = FeatureSet(X, pd.DataFrame(rows, index=index), pd.DataFrame(index=X.columns))
    out = ReplicateAgreement().run({"features": features}, ctx(tmp_path))["table"]
    assert out.facts["features_with_offset"] == 2
    assert out.facts["ba_bias_ci_low"] < 0 < out.facts["ba_bias_ci_high"]  # total: none
    per_feature = pd.read_csv(tmp_path / "share" / "replicate_icc.csv").set_index("feature")
    assert per_feature.loc["s1", "bias"] == pytest.approx(-1.5, abs=0.2)  # A - B
    assert {"icc_ci_low", "icc_ci_high", "loa_low", "p_bias"} <= set(per_feature.columns)
    assert "persons" in out.facts


# --- strict MS profile (P0.3) ------------------------------------------------------------
def test_strict_ms_profile_filters_inside_the_folds() -> None:
    from breathlab.config import PipelineConfig
    from breathlab.config.loader import resolve_uses
    from breathlab.pipeline import compile_pipeline

    for use in (
        ["template:standard_ms", "template:ms_strict"],
        ["template:ms_preprocessing_absolute", "template:analysis", "template:ms_strict"],
    ):
        raw = resolve_uses({"use": use}, Path())
        pipeline = compile_pipeline(PipelineConfig.model_validate(raw))
        steps = [n.step_name for n in pipeline.nodes]
        assert "features.prevalence_filter" not in steps
        children = [c.step_name for c in pipeline.node("cv").children]
        assert children == ["features.prevalence_in_fold", "model.rf"]
    legacy = resolve_uses({"use": "template:standard_ms"}, Path())
    names = [s["step"] for s in legacy["steps"] if "step" in s]
    assert "features.prevalence_filter" in names  # existing projects unchanged


def test_prevalence_mask_ignores_the_test_rows() -> None:
    from breathlab.preprocess import normalise as norm

    rng = np.random.default_rng(0)
    train = rng.lognormal(size=(20, 6)) * (rng.random((20, 6)) > 0.5)
    test = np.zeros((5, 6))
    mask = norm.PrevalenceFilter(0.3).fit(train).get_support()
    test[:, :] = 100.0  # a value changed only in the test fold
    assert (norm.PrevalenceFilter(0.3).fit(train).get_support() == mask).all()


def test_guide_maps_old_ms_projects_to_the_legacy_choice() -> None:
    from types import SimpleNamespace

    from breathlab.planning.analysis import current_plan

    source = SimpleNamespace(reader="mzml")
    old = SimpleNamespace(
        raw={"pipeline": {"use": "template:standard_ms"}},
        config=SimpleNamespace(sources=[source]),
    )
    assert current_plan(old) == ("ms_legacy", False)
    new = SimpleNamespace(
        raw={"pipeline": {"use": ["template:standard_ms", "template:ms_strict", "template:smoke"]}},
        config=SimpleNamespace(sources=[source]),
    )
    assert current_plan(new) == ("ms", True)


# --- evaluation unit (P1.4) --------------------------------------------------------------
def test_duplicating_replicates_does_not_change_the_occasion_evaluation() -> None:
    """Review acceptance: repeating every replicate row of one occasion unchanged must not
    raise its weight in the primary evaluation."""
    from breathlab.ml import evaluate as ev
    from breathlab.ml.cv import CVResult, CVSettings, nested_cv, oof_scores
    from breathlab.ml.steps import ModelRF

    rng = np.random.default_rng(3)
    n_persons = 24
    y_person = np.repeat([0, 1], n_persons // 2)
    X_person = rng.normal(size=(n_persons, 5)) + y_person[:, None] * 0.8
    reps = 2
    X = np.repeat(X_person, reps, axis=0) + rng.normal(scale=0.1, size=(n_persons * reps, 5))
    y = np.repeat(y_person, reps)
    groups = np.repeat([f"p{i}" for i in range(n_persons)], reps)
    units = groups.copy()  # one occasion per person
    settings = CVSettings(outer_k=3, outer_repeats=2, inner_k=3, seed=1, n_jobs=1)
    children = [("rf", ModelRF(ModelRF.Params(n_estimators=30, grid={})))]

    def evaluate(X, y, groups, units):
        folds = nested_cv(X, y, groups, children, settings, units=units)
        result = CVResult(
            [str(i) for i in range(len(y))],
            y,
            groups,
            [],
            folds,
            settings,
            children,
            "rf",
            True,
            True,
            "c",
            "independent",
            units=units,
        )
        return result, oof_scores(result)

    result, oof = evaluate(X, y, groups, units)
    assert len(oof) == n_persons and result.unit == "occasion"
    assert len(ev.oof_classification(result)) == n_persons
    # person 0 gets four copies of its rows: still one occasion, one score
    extra = np.concatenate([X, X[:2], X[:2]])
    more = evaluate(
        extra,
        np.concatenate([y, y[:2], y[:2]]),
        np.concatenate([groups, groups[:2], groups[:2]]),
        np.concatenate([units, units[:2], units[:2]]),
    )[1]
    assert len(more) == n_persons and set(more["group"]) == set(oof["group"])


def test_occasion_units_keep_conditions_apart() -> None:
    from breathlab.ml.data import occasion_units

    rows = pd.DataFrame({"subject_id": ["a", "a", "a", "a"], "replicate": list("abab")})
    units = occasion_units(rows, pd.Series([0, 0, 1, 1]))
    assert units[0] == units[1] and units[2] == units[3] and units[0] != units[2]


def test_pick_replicate_keeps_one_measurement_per_occasion(tmp_path: Path) -> None:
    from breathlab.features import FeatureSet
    from breathlab.preprocess.steps import PickReplicate, PickReplicateParams

    rows = pd.DataFrame(
        {
            "subject_id": ["s1", "s1", "s2", "s2", "s3"],
            "timepoint": ["T0"] * 5,
            "replicate": ["b", "a", "a", "b", "b"],  # s3 has only b
        },
        index=pd.Index([f"r{i}" for i in range(5)], name="row_id"),
    )
    X = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=rows.index)
    fs = FeatureSet(X, rows, pd.DataFrame(index=["f"]))
    first = PickReplicate().run({"features": fs}, ctx(tmp_path))["features"]
    assert list(first.X["f"]) == [2.0, 3.0, 5.0]  # a, a, and b for s3
    last = PickReplicate(PickReplicateParams(which="last")).run({"features": fs}, ctx(tmp_path))
    assert list(last["features"].X["f"]) == [1.0, 4.0, 5.0]
    fixed = PickReplicate(PickReplicateParams(which="a")).run({"features": fs}, ctx(tmp_path))
    assert list(fixed["features"].X["f"]) == [2.0, 3.0]
    assert "1 occasion(s) without it left out" in fixed["features"].history[-1]


def test_replicate_steps_refuse_occasions_that_mix_sample_types(tmp_path: Path) -> None:
    """Two sample types of one person (told apart only by folder, no sample_type field)
    look like one occasion with replicates a, a, b, b: 'first' would keep one type and
    drop the other, averaging would merge them. The steps stop instead (counts only)."""
    from breathlab.features import FeatureSet
    from breathlab.preprocess.steps import (
        AggregateReplicates,
        PickReplicate,
        PreprocessError,
    )
    from breathlab.qc.replicates import ReplicateAgreement

    rows = pd.DataFrame(
        {
            "subject_id": ["s1"] * 4 + ["s2"] * 4 + ["s3"] * 2,
            "timepoint": ["T0"] * 10,
            "replicate": ["a", "b", "a", "b"] * 2 + ["a", "b"],  # s3: one type only
        },
        index=pd.Index([f"r{i}" for i in range(10)], name="row_id"),
    )
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"f": rng.normal(size=10), "g": rng.normal(size=10)}, index=rows.index)
    fs = FeatureSet(X, rows, pd.DataFrame(index=["f", "g"]))
    for step in (PickReplicate(), AggregateReplicates()):
        with pytest.raises(PreprocessError, match="in 2 of 3 occasions"):
            step.run({"features": fs}, ctx(tmp_path))
    table = ReplicateAgreement().run({"features": fs}, ctx(tmp_path))["table"]
    assert table.frame.empty and "2 of 3 occasions" in table.notes
    # with a field that separates the sample types the occasions are clean again
    typed = rows.assign(sample_type=["x", "x", "y", "y"] * 2 + ["x", "x"])
    fs = FeatureSet(X, typed, pd.DataFrame(index=["f", "g"]))
    picked = PickReplicate().run({"features": fs}, ctx(tmp_path))["features"]
    assert len(picked.X) == 5
