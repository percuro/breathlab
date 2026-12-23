"""breathlab against published and independently computed results on public data sets
(docs/VALIDATION_PUBLIC_DATA.md). The comparisons are defined in
``scripts/benchmarks/public/checks.py``, the targets are in
``tests/fixtures/reference_public/expected.json``. The data sets are not part of the
repository: without them (``scripts/benchmarks/public/fetch.py``, ``reference.R``) a
comparison is skipped.

A known deviation is a strict ``xfail``: the test fails as soon as the deviation is
gone, so that the report is updated with the fix."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "benchmarks" / "public"
sys.path.insert(0, str(SCRIPTS))
import checks  # noqa: E402

# comparison -> section of the report that describes the deviation
DEVIATIONS = {
    "nist_SmLs07": "5.1", "nist_SmLs08": "5.1", "nist_Filip": "5.2", "plant_growth": "5.3",
    "golub_constant": "5.4", "khan_q0.5": "5.5", "khan_q0.9": "5.5", "khan_q0.99": "5.5",
    "dyestuff": "5.6", "dyestuff_shifted": "5.6", "gaschrom_align": "5.8",
    "andi_lcms_ko15_chromatogram": "5.9", "andi_lcms_wt15_chromatogram": "5.9",
}  # fmt: skip
TARGETS = checks.expected()


def as_test(item: checks.Check) -> object:
    known = DEVIATIONS.get(item.id)
    reason = f"docs/VALIDATION_PUBLIC_DATA.md, section {known}"
    return pytest.param(
        item,
        id=item.id,
        marks=[pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)]
        if known
        else [],
    )


@pytest.mark.parametrize("item", [as_test(item) for item in checks.CHECKS])
def test_public_data(item: checks.Check) -> None:
    if not checks.available(item):
        pytest.skip("data set not on this computer")
    got, want = item.compute(), TARGETS[item.id]
    assert set(got) == set(want)
    off = [
        f"{name}: {item.tolerance.deviation(got[name], target):.3g} ({item.tolerance})"
        for name, target in want.items()
        if not item.tolerance.accepts(got[name], target)
    ]
    assert not off, off


def test_every_file_of_a_check_is_in_the_register() -> None:
    register = json.loads((SCRIPTS / "register.json").read_text(encoding="utf-8"))
    known = {
        f"{folder}/{file['path']}"
        for folder, entry in register["downloads"].items()
        for file in entry["files"]
    }
    needed = {name for item in checks.CHECKS for name in item.needs}
    # what the container writes from R packages and from the registered files
    needed = {name for name in needed if not name.startswith("r-packages/")}
    assert needed <= known, sorted(needed - known)


def test_a_wrong_target_is_noticed() -> None:
    true = np.array([1.0, 250.0])
    for tolerance in (checks.CERTIFIED, checks.CLOSED, checks.ITERATIVE, checks.printed(2)):
        assert tolerance.accepts(true, true)
        assert not tolerance.accepts(true, true * 1.01)
        assert not tolerance.accepts(np.array([1.0, np.nan]), true)


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="docs/VALIDATION_PUBLIC_DATA.md, section 5.7"
)
def test_threshold_rule_takes_the_fewest_false_alarms_with_tied_scores() -> None:
    from breathlab.ml.cv import pick_threshold

    # 17 of 20 cases on top, then three levels with one case and one control each
    case = np.array([0.9] * 17 + [0.7, 0.6, 0.5])
    control = np.array([0.7, 0.6, 0.5] + [0.1] * 17)
    y = np.repeat([1, 0], 20)
    threshold = pick_threshold(y, np.concatenate([case, control]), "min_sensitivity", 0.9)
    assert np.mean(case >= threshold) >= 0.9
    assert np.sum(control >= threshold) == 1  # 0.7 finds 18 of 20 cases with one


@pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="docs/VALIDATION_PUBLIC_DATA.md, section 5.11"
)
@pytest.mark.parametrize("outcome", ["three classes", "continuous"])
def test_person_bootstrap_beyond_two_classes(outcome: str) -> None:
    from breathlab.ml.evaluate import subject_bootstrap_ci

    y = np.repeat([0.0, 1.0, 2.0], 10) if outcome == "three classes" else np.arange(30.0)
    low, high, used = subject_bootstrap_ci(
        lambda rows: float(np.mean(y[rows])), y, np.arange(30), n_boot=50
    )
    assert used == 50
    assert low < high
