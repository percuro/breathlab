"""Results floors 1-2: headline sentences, icon rows and evidence status (U2)."""

from types import SimpleNamespace

import pytest

from breathlab.report import summary as s
from breathlab.report.explain import EXPLAIN


def entry(**auc) -> dict:
    base = {
        "value": 0.81,
        "ci_low": 0.72,
        "ci_high": 0.89,
        "level": 0.95,
        "independent": True,
    }
    return {
        "contrast": "patients_vs_controls",
        "case": "patients",
        "control": "controls",
        "role": "headline",
        "auc": {**base, **auc},
    }


def text(sentences) -> str:
    return " ".join(s.render(x) for x in sentences)


def test_headline_clear_names_unseen_persons_and_pairs() -> None:
    out = text(s.headline(entry()))
    assert "In persons the model never saw, breath separated patients from controls" in out
    assert "AUC 0.81 (95 % CI 0.72 to 0.89)" in out
    assert "A random person from patients" in out and "about 81 of 100 pairs" in out


@pytest.mark.parametrize(
    ("auc", "expected"),
    [
        ({"ci_low": 0.45}, "did not clearly separate"),
        ({"value": 0.4, "ci_low": 0.3, "ci_high": 0.48}, "is below 0.5 (chance)"),
    ],
)
def test_headline_never_claims_more_than_the_interval(auc: dict, expected: str) -> None:
    out = text(s.headline(entry(**auc)))
    assert expected in out and "breath separated" not in out


@pytest.mark.parametrize(
    ("auc", "role", "expected"),
    [
        ({"value": 1.0}, "headline", "separated patients from controls completely"),
        ({"value": 0.0}, "headline", "every score lies on the wrong side"),
        ({"value": 1.0}, "negative_control", "but the scores do not overlap"),
        ({"value": 0.8}, "headline", "interval could not be computed"),
        ({"value": 1.0, "multiclass": True, "classes": ["a", "b"]}, "headline", "a, b apart comp"),
    ],
)
def test_headline_without_an_interval(auc: dict, role: str, expected: str) -> None:
    e = entry(ci_low=None, ci_high=None, **auc) | {"role": role}
    out = text(s.headline(e))
    assert expected in out
    assert "includes 0.5" not in out and "?" not in out
    warned = s.evidence(e, [])["warnings"]
    overlap = 0 < auc["value"] < 1
    assert warned == [(s.WARN_NO_CI if overlap else s.WARN_NO_OVERLAP, {})]


def test_several_rows_per_person_speak_of_measurements() -> None:
    out = text(s.headline(entry(independent=False)))
    assert "A random measurement from patients" in out and "random person" not in out


def test_negative_control_and_permutation() -> None:
    e = entry(ci_low=0.4, ci_high=0.6) | {"role": "negative_control"}
    assert "as expected" in text(s.headline(e))
    e = entry() | {"role": "negative_control"}
    assert "excludes 0.5" in text(s.headline(e))
    e = entry() | {"permutation": {"p": 0.000999, "n": 1000, "mode": "fixed"}}
    out = text(s.headline(e))
    assert "p = 0.000999 (1000 label shuffles; approximate" in out


def test_evidence_comes_from_checks_not_from_the_auc() -> None:
    weak = entry(value=0.52, ci_low=0.4, ci_high=0.64)
    assert s.evidence(weak, [])["status"] == "clean"  # a weak AUC is not a warning
    e = entry() | {"permutation": {"p": 0.01, "n": 100, "mode": "fixed"}}
    shared = [(s.WARN_SHARED, {"shared": "2", "total": "9", "name": e["contrast"], "other": "x"})]
    other = [(s.WARN_SHARED, {"shared": "1", "total": "3", "name": "x", "other": "y"})]
    result = s.evidence(e, shared + other)
    assert result["status"] == "warnings" and len(result["warnings"]) == 2
    assert s.render(result["label"]) == "2 warnings from the checks"


def test_icon_rows_out_of_100() -> None:
    e = entry() | {
        "classification": {
            "measures": {
                "sensitivity": {"estimate": 0.784, "ci_low": 0.6, "ci_high": 0.9},
                "specificity": {"estimate": float("nan"), "ci_low": 0.1, "ci_high": 0.2},
            }
        }
    }
    rows = s.icon_rows(e)
    assert [r["x"] for r in rows] == [78]
    assert s.render(rows[0]["sentence"]) == (
        "Of 100 persons with patients, about 78 are sorted correctly (60 to 90)."
    )


def test_build_summary_picks_the_primary_model_and_its_figures(tmp_path) -> None:
    def table(**facts):
        return SimpleNamespace(facts=facts)

    contrast = "patients_vs_controls"
    auc = {"value": 0.7, "ci_low": 0.6, "ci_high": 0.8, "level": 0.95}
    auc |= {"independent": True}
    tables = [
        table(kind="dataset", contrast=contrast, role="headline", case_subjects=3),
        table(kind="discrimination", contrast=contrast, model="Other", primary=False, **auc),
        table(kind="discrimination", contrast=contrast, model="Main", primary=True, **auc),
        SimpleNamespace(),  # a table without facts is ignored
    ]
    figure = SimpleNamespace(
        title="ROC",
        path=str(tmp_path / "eval" / "roc.png"),
        facts={"kind": "roc", "contrast": contrast, "model": "Main"},
    )
    config = SimpleNamespace(
        contrasts=[SimpleNamespace(name=contrast, case=["q.patients"], control=["q.controls"])]
    )
    out = s.build_summary(tables, [figure], config, shareable_root=tmp_path)
    (only,) = out["comparisons"]
    assert only["model"] == "Main" and only["other_models"] == ["Other"]
    assert (only["case"], only["persons"]["case"]) == ("patients", 3)
    assert only["figures"] == [{"kind": "roc", "title": "ROC", "path": "eval/roc.png"}]
    assert only["evidence"]["status"] == "clean"


def test_every_explanation_and_template_is_plain_text() -> None:
    assert {"auc", "auc_ci", "permutation", "evidence", "icon_array"} <= set(EXPLAIN)
    assert all(t and t[-1] in ".)" for e in EXPLAIN.values() for t in (e.what, e.how))
    assert all(t.strip() == t for t in s.TEMPLATES)


def test_build_summary_turns_check_facts_into_warnings() -> None:
    def table(**facts):
        return SimpleNamespace(facts=facts)

    auc = {"value": 0.7, "ci_low": 0.6, "ci_high": 0.8, "level": 0.95, "independent": True}
    descriptor_rows = [
        {"descriptor": "total_signal", "separation": 0.55},
        {"descriptor": "n_detected", "separation": 0.71},
    ]
    drift_rows = [
        {"class": "case", "n": 5, "rho": None, "p": None},  # too few persons: not tested
        {"class": "control", "n": 10, "rho": -0.7, "p": 0.01},
    ]
    other_rows = [{"class": "case", "n": 10, "rho": 0.9, "p": 0.001}]
    model = {"contrast": "asthma", "model": "RF", "primary": True}
    tables = [
        table(kind="discrimination", **model, **auc),
        table(kind="descriptors", contrast="asthma", rows=descriptor_rows),
        table(kind="score_drift", **model, rows=drift_rows),
        # a comparison model's drift does not count for the main model
        table(kind="score_drift", **(model | {"model": "SVM", "primary": False}), rows=other_rows),
    ]
    (entry,) = s.build_summary(tables, [], None)["comparisons"]
    warnings = entry["evidence"]["warnings"]
    assert [w[0] for w in warnings] == [s.WARN_N_DETECTED, s.WARN_SCORE_DRIFT]
    assert warnings[1][1] == {"group": "control", "rho": "-0.70", "p": "0.01"}
    assert "separation 0.71" in s.render(warnings[0])


def test_score_drift_is_bonferroni_adjusted_over_tested_classes() -> None:
    rows = [
        {"class": "case", "n": 10, "rho": 0.5, "p": 0.03},  # < 0.05 but > 0.05 / 2
        {"class": "control", "n": 10, "rho": 0.1, "p": 0.6},
    ]
    entry = {"case": "a", "control": "b", "score_drift": {"rows": rows}}
    assert s.check_warnings(entry) == []
    rows[0]["p"] = 0.02
    assert [w[0] for w in s.check_warnings(entry)] == [s.WARN_SCORE_DRIFT]
