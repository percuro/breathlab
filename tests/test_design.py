"""Outcome and design of a comparison (dev log M15 part A): config rules, the contrast
table per outcome and the checks of the data against the design. Synthetic tables only."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from breathlab.cohort import assign_cohorts
from breathlab.cohort.assign import contrast_text
from breathlab.config.models import ContrastConfig, RunConfig, within_person
from breathlab.metadata.measurements import Measurements


def measurements(
    rows: list[dict[str, Any]], membership: pd.DataFrame | None = None
) -> Measurements:
    table = pd.DataFrame(rows)
    table.insert(0, "measurement_id", [f"m{i}" for i in range(len(table))])
    extra = {} if membership is None else {"membership": membership}
    return Measurements(
        table=table,
        provenance=pd.DataFrame(),
        issues=pd.DataFrame(),
        files=pd.DataFrame(columns=["status", "reason"]),
        **extra,
    )


def run(m: Measurements, contrast: dict[str, Any], by: str = "condition"):
    config = RunConfig.model_validate(
        {
            "name": "t",
            "cohorts": {"c": {"members": "all", "auto_from": by}},
            "contrasts": [{"name": "x", **contrast}],
        }
    )
    cohorts = assign_cohorts(m, config)
    kinds = {f"{r.severity}:{r.kind}" for r in cohorts.issues.itertuples()}
    return cohorts, kinds


def crossover_rows(sequences: list[list[str]]) -> list[dict[str, Any]]:
    return [
        {"subject_id": f"s{i}", "timepoint": str(period), "condition": condition}
        for i, sequence in enumerate(sequences)
        for period, condition in enumerate(sequence, 1)
    ]


# --- config -------------------------------------------------------------------------------
def test_defaults_keep_existing_contrasts() -> None:
    c = ContrastConfig(name="x", case=["q.a"], control=["q.b"])
    assert (c.outcome, c.design, c.sides(), c.design_field()) == (
        "binary",
        "independent",
        {1: ["q.a"], 0: ["q.b"]},
        None,
    )
    assert within_person("paired") and within_person("crossover")
    assert not within_person("repeated") and not within_person("independent")


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"case": ["q.a"]}, "needs control"),
        ({"outcome": "multiclass", "classes": {"a": ["q.a"], "b": ["q.b"]}}, "three classes"),
        (
            {"outcome": "multiclass", "classes": {"a": ["q.a"], "b": ["q.b"], "c": ["q.a"]}},
            "more than one class",
        ),
        ({"outcome": "continuous", "value": "fev1"}, "needs members"),
        (
            {"outcome": "continuous", "value": "v", "members": ["q.a"], "case": ["q.b"]},
            "do not belong",
        ),
        (
            {
                "outcome": "multiclass",
                "classes": {"a": ["q.a"], "b": ["q.b"], "c": ["q.c"]},
                "design": "paired",
            },
            "paired compares two conditions",
        ),
        (
            {"outcome": "continuous", "value": "v", "members": ["q.a"], "design": "crossover"},
            "crossover compares",
        ),
        ({"case": ["q.a"], "control": ["q.b"], "time": "visit"}, "'time' belongs"),
        (
            {"case": ["q.a"], "control": ["q.b"], "design": "repeated", "period": "p"},
            "'period' belongs",
        ),
    ],
)
def test_outcome_and_design_rules(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ContrastConfig(name="x", **data)


def test_design_field_defaults_to_timepoint() -> None:
    repeated = ContrastConfig(name="x", case=["q.a"], control=["q.b"], design="repeated")
    crossover = ContrastConfig(
        name="x", case=["q.a"], control=["q.b"], design="crossover", period="visit"
    )
    assert repeated.design_field() == "timepoint" and crossover.design_field() == "visit"


# --- outcomes -----------------------------------------------------------------------------
def test_multiclass_contrast_table_and_summary() -> None:
    rows = [{"subject_id": f"s{i}", "condition": "ABC"[i % 3]} for i in range(9)]
    cohorts, kinds = run(
        measurements(rows),
        {
            "outcome": "multiclass",
            "classes": {"mild": ["c.A"], "moderate": ["c.B"], "severe": ["c.C"]},
        },
    )
    assert not kinds
    frame = cohorts.contrast("x")
    assert sorted(frame["y"].unique()) == ["mild", "moderate", "severe"]
    info = cohorts.summary()["contrasts"]["x"]
    assert info["outcome"] == "multiclass"
    assert info["groups"]["severe"] == {"measurements": 3, "subjects": 3}
    assert "case_measurements" not in info
    assert contrast_text(info).startswith("mild 3 (3 subj.) vs moderate")
    assert cohorts.stard["contrasts"]["x"]["severe"] == 3


def test_multiclass_independent_person_in_two_classes() -> None:
    rows = [{"subject_id": "s0", "condition": "A"}, {"subject_id": "s0", "condition": "B"}]
    rows += [{"subject_id": "s1", "condition": "C"}]
    _cohorts, kinds = run(
        measurements(rows),
        {"outcome": "multiclass", "classes": {"a": ["c.A"], "b": ["c.B"], "c": ["c.C"]}},
    )
    assert "error:contrast_overlap" in kinds


def test_continuous_value_from_a_field_and_from_a_label() -> None:
    rows = [
        {"subject_id": f"s{i}", "condition": "A", "fev1": v}
        for i, v in enumerate(["80", "65.5", None, ""])
    ]
    cohorts, kinds = run(
        measurements(rows), {"outcome": "continuous", "value": "fev1", "members": ["c.A"]}
    )
    frame = cohorts.contrast("x")
    assert frame["y"].tolist() == [80.0, 65.5]
    assert kinds == {"warning:value_missing"}  # two members without a value, left out
    info = cohorts.summary()["contrasts"]["x"]
    assert (info["value_min"], info["value_max"], info["subjects"]) == (65.5, 80.0, 2)
    assert contrast_text(info) == "fev1: 2 measurements (2 subj.)"

    plain = measurements(
        [{"subject_id": "s0", "condition": "A"}, {"subject_id": "s1", "condition": "A"}]
    )
    plain.membership = pd.DataFrame(
        {
            "measurement_id": ["m0", "m1"],
            "subject_id": ["s0", "s1"],
            "question": ["c", "c"],
            "score": [3, 4],
        }
    )
    cohorts, kinds = run(plain, {"outcome": "continuous", "value": "score", "members": ["c.A"]})
    assert cohorts.contrast("x")["y"].tolist() == [3.0, 4.0] and not kinds


def test_continuous_value_that_is_not_a_number_stops() -> None:
    rows = [{"subject_id": "s0", "condition": "A", "fev1": "high"}]
    _cohorts, kinds = run(
        measurements(rows), {"outcome": "continuous", "value": "fev1", "members": ["c.A"]}
    )
    assert "error:value_not_numeric" in kinds


# --- designs ------------------------------------------------------------------------------
def test_paired_warns_about_unpaired_persons() -> None:
    rows = [{"subject_id": "s0", "condition": c} for c in "AB"] + [
        {"subject_id": "s1", "condition": "A"}
    ]
    cohorts, kinds = run(
        measurements(rows), {"case": ["c.A"], "control": ["c.B"], "design": "paired"}
    )
    assert kinds == {"warning:unpaired"}
    assert cohorts.summary()["contrasts"]["x"]["complete_subjects"] == 1


def test_repeated_design() -> None:
    rows = [
        {"subject_id": f"s{i}", "condition": "AB"[i % 2], "timepoint": t}
        for i in range(4)
        for t in ("T0", "T1")
    ]
    rows.append({"subject_id": "s9", "condition": "A", "timepoint": "T0"})  # one time point only
    cohorts, kinds = run(
        measurements(rows), {"case": ["c.A"], "control": ["c.B"], "design": "repeated"}
    )
    assert kinds == {"warning:single_time"}
    frame = cohorts.contrast("x")
    assert set(frame["time"]) == {"T0", "T1"}
    assert cohorts.summary()["contrasts"]["x"]["time_points"] == {"T0": 5, "T1": 4}

    changes = [*rows, {"subject_id": "s0", "condition": "B", "timepoint": "T2"}]
    _cohorts, kinds = run(
        measurements(changes), {"case": ["c.A"], "control": ["c.B"], "design": "repeated"}
    )
    assert "error:class_changes" in kinds  # a within-person condition: paired / crossover

    no_time = [{**r, "timepoint": None} if i == 0 else r for i, r in enumerate(rows)]
    _cohorts, kinds = run(
        measurements(no_time), {"case": ["c.A"], "control": ["c.B"], "design": "repeated"}
    )
    assert "error:no_order" in kinds


def test_repeated_continuous_value_may_change_over_time() -> None:
    rows = [
        {"subject_id": "s0", "condition": "A", "timepoint": "1", "fev1": 70},
        {"subject_id": "s0", "condition": "A", "timepoint": "2", "fev1": 75},
    ]
    cohorts, kinds = run(
        measurements(rows),
        {"outcome": "continuous", "value": "fev1", "members": ["c.A"], "design": "repeated"},
    )
    assert not kinds and cohorts.contrast("x")["y"].tolist() == [70.0, 75.0]


def test_crossover_sequences_and_checks() -> None:
    contrast = {"case": ["c.A"], "control": ["c.B"], "design": "crossover"}
    balanced = crossover_rows([["A", "B"], ["B", "A"], ["A", "B"], ["B", "A"], ["A", "B"]])
    cohorts, kinds = run(measurements(balanced), contrast)
    assert not kinds
    info = cohorts.summary()["contrasts"]["x"]
    assert info["sequences"] == {"case-control": 3, "control-case": 2}
    assert info["complete_subjects"] == 5
    assert set(cohorts.contrast("x")["period"]) == {"1", "2"}

    _cohorts, kinds = run(measurements(crossover_rows([["A", "B"]] * 4)), contrast)
    assert "error:aliased" in kinds  # condition and period cannot be told apart

    clash = [*balanced, {"subject_id": "s0", "timepoint": "1", "condition": "B"}]
    _cohorts, kinds = run(measurements(clash), contrast)
    assert "error:period_clash" in kinds

    incomplete = [*balanced, {"subject_id": "s9", "timepoint": "1", "condition": "A"}]
    _cohorts, kinds = run(measurements(incomplete), contrast)
    assert kinds == {"warning:incomplete"}


def test_crossover_with_three_conditions_orders_periods_by_number() -> None:
    sequences = [["A", "B", "C"], ["B", "C", "A"], ["C", "A", "B"]]
    rows = [
        {"subject_id": f"s{i}", "timepoint": str(period * 5), "condition": condition}  # 5, 10, 15
        for i, sequence in enumerate(sequences)
        for period, condition in enumerate(sequence, 1)
    ]
    cohorts, kinds = run(
        measurements(rows),
        {
            "outcome": "multiclass",
            "classes": {"a": ["c.A"], "b": ["c.B"], "c": ["c.C"]},
            "design": "crossover",
        },
    )
    assert not kinds
    assert cohorts.summary()["contrasts"]["x"]["sequences"] == {"a-b-c": 1, "b-c-a": 1, "c-a-b": 1}


def test_config_check_names_unknown_value_and_order_fields() -> None:
    from breathlab.metadata import check_config

    config = RunConfig.model_validate(
        {
            "name": "t",
            "fields": {"condition": {}},
            "cohorts": {"c": {"members": "all", "auto_from": "condition"}},
            "contrasts": [
                {"name": "v", "outcome": "continuous", "value": "fev1", "members": ["c.A"]},
                {
                    "name": "r",
                    "case": ["c.A"],
                    "control": ["c.B"],
                    "design": "repeated",
                    "time": "visit",
                },
            ],
        }
    )
    messages = [f"{p.path}: {p.message}" for p in check_config(config)]
    assert any("v).value: unknown field 'fev1'" in m for m in messages)
    assert any("r).time: unknown field 'visit'" in m and "set 'time'" in m for m in messages)


# --- part B: what the steps handle, checked before the run --------------------------------
def checked(tmp_path, contrast: str) -> list:
    from test_ui import config_file, study

    from breathlab.config import load_config
    from breathlab.runner import check_all

    path = config_file(study(tmp_path))
    text = path.read_text(encoding="utf-8").replace(
        "  - {name: asthma, case: [q01.asthma], control: [q01.control], role: headline}",
        contrast,
    )
    path.write_text(text, encoding="utf-8")
    _pipeline, problems = check_all(load_config(path))
    return problems


def test_a_classifier_on_a_continuous_comparison_is_refused_before_the_run(tmp_path) -> None:
    problems = checked(
        tmp_path,
        "  - {name: asthma, outcome: continuous, value: age, members: [q01.asthma, q01.control]}",
    )
    errors = [p for p in problems if p.severity == "error"]
    assert len(errors) == 1 and errors[0].node == "cv"
    assert "model.rf does not fit a continuous value" in errors[0].message
    assert "model.enet_regression" in errors[0].message


def test_unknown_comparison_is_refused_before_the_run(tmp_path) -> None:
    problems = checked(tmp_path, "  - {name: other, case: [q01.asthma], control: [q01.control]}")
    assert any(
        p.severity == "error" and "unknown comparison 'asthma' (defined: other)" in p.message
        for p in problems
    )


def test_steps_that_skip_a_design_warn_before_the_run(tmp_path) -> None:
    problems = checked(
        tmp_path,
        "  - {name: asthma, case: [q01.asthma], control: [q01.control], design: crossover}",
    )
    warned = {p.node: p.message for p in problems if p.severity == "warning" and p.node}
    assert (
        "explain.univariate is not computed for comparison 'asthma' (crossover)"
        in warned["univariate"]
    )
    assert "qc.descriptors is not computed" in warned["descriptors"]
    assert not [p for p in problems if p.severity == "error"]
    plain = checked(
        tmp_path / "b", "  - {name: asthma, case: [q01.asthma], control: [q01.control]}"
    )
    assert not [p for p in plain if p.node in ("univariate", "descriptors")]


def test_every_design_check_has_a_plain_text_before_the_run() -> None:
    from breathlab.preflight import CONTRAST_ERRORS

    assert {"class_changes", "period_clash", "aliased", "no_order", "value_not_numeric"} <= set(
        CONTRAST_ERRORS
    )


# --- part C: crossover in the mixed model, the design in the report -----------------------
def crossover_data(n_ab: int, n_ba: int, effect: float, period_shift: float, seed: int = 0):
    """Two rows per person (periods 1 and 2), sequences AB / BA; returns values,
    condition (1 = A), period and person of every row."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = n_ab + n_ba
    person = np.repeat(np.arange(n), 2)
    period = np.tile([1, 2], n)
    first_a = np.repeat(np.arange(n) < n_ab, 2)
    condition = np.where(first_a, period == 1, period == 2).astype(int)
    values = (
        np.repeat(rng.normal(scale=2, size=n), 2)
        + effect * condition
        + period_shift * (period == 2)
        + rng.normal(scale=0.5, size=2 * n)
    )
    return values, condition, period, person


def test_period_term_removes_the_bias_of_unequal_sequences() -> None:
    import numpy as np
    import statsmodels.api as sm

    from breathlab.stats.mixed import fit_feature, period_columns

    # no condition effect, a strong period effect, three times more AB than BA persons
    adjusted, naive = [], []
    for seed in range(30):
        values, condition, period, person = crossover_data(18, 6, 0.0, 3.0, seed=seed)
        fit = fit_feature(values, condition, person, period_columns(period))
        adjusted.append(fit["effect"])
        naive.append(values[condition == 1].mean() - values[condition == 0].mean())
        # complete data: the same estimate as the fixed-person OLS (Hills & Armitage)
        dummies = (person[:, None] == np.arange(person.max() + 1)).astype(float)
        ols = sm.OLS(values, np.column_stack([condition, period == 2, dummies])).fit()
        assert np.isclose(fit["effect"], ols.params[0], atol=1e-8)
    assert np.mean(naive) < -1.0  # without the period: -3 x (18 - 6) / 24 = -1.5
    assert abs(np.mean(adjusted)) < 0.1
    assert period_columns(np.array(["10", "2", "2", "10"])).ravel().tolist() == [1, 0, 0, 1]


def test_explain_mixed_on_a_crossover(tmp_path) -> None:
    from types import SimpleNamespace

    import numpy as np
    from test_qc import ctx, model_data

    from breathlab.stats.steps import ExplainMixed, MixedParams

    values, condition, period, _person = crossover_data(10, 10, effect=1.5, period_shift=2.0)
    X = np.column_stack([values, np.random.default_rng(1).normal(size=len(values))])
    data, _ = model_data(X, condition, per_person=2, design="crossover")
    contrast = ContrastConfig(name="asthma", case=["q.a"], control=["q.b"], design="crossover")
    context = ctx(tmp_path)
    context.config = SimpleNamespace(contrasts=[contrast])
    table = ExplainMixed(MixedParams(log=False)).run({"data": data}, context)["table"]
    assert table.frame.empty and "carry no period ('timepoint')" in table.notes
    data.rows["timepoint"] = period.astype(str)
    table = ExplainMixed(MixedParams(log=False)).run({"data": data}, context)["table"]
    top = table.frame.iloc[0]
    assert top["feature"] == "f0" and abs(top["effect"] - 1.5) < 0.5 and top["q"] < 0.01
    assert "value ~ group + period (2 periods, field 'timepoint'" in table.notes
    assert "carryover is not modelled (Freeman 1989)" in table.notes
    assert any("Freeman" in c for c in table.citations)


def test_report_states_the_design_of_every_comparison() -> None:
    from breathlab.report.design import design_rows

    balanced = crossover_rows([["A", "B"], ["B", "A"], ["A", "B"]])
    cohorts, _ = run(
        measurements(balanced), {"case": ["c.A"], "control": ["c.B"], "design": "crossover"}
    )
    (row,) = design_rows(cohorts.summary())
    assert row["outcome"] == "two groups (case vs control)" and row["design"] == "crossover"
    assert "Sequences (persons) - case-control: 2, control-case: 1" in row["meaning"]
    assert "Freeman 1989" in row["meaning"] and "not equally frequent" in row["meaning"]
    assert row["data"].startswith("case: 3 measurements of 3 persons")

    rows = [{"subject_id": f"s{i}", "condition": "A", "fev1": 60 + i} for i in range(3)]
    cohorts, _ = run(
        measurements(rows), {"outcome": "continuous", "value": "fev1", "members": ["c.A"]}
    )
    (row,) = design_rows(cohorts.summary())
    assert row["outcome"] == "the value of 'fev1' (continuous)"
    assert row["data"] == "3 measurements of 3 persons, range 60 to 62"
