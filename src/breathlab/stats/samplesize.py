"""Precision of an AUC for a planned or available data set (dev log M16 part G).

Standard error of Hanley & McNeil (1982) with their approximations Q1 = A / (2 - A) and
Q2 = 2 A^2 / (1 + A): the anticipated AUC is an assumption of the person, nothing is
estimated from data.
"""

from __future__ import annotations

import math

from scipy import stats


def auc_se(auc: float, cases: int, controls: int) -> float:
    """Hanley-McNeil standard error of the AUC for ``cases`` and ``controls`` persons."""
    if not 0 < auc < 1 or cases < 1 or controls < 1:
        raise ValueError("the AUC must lie between 0 and 1 and both groups need persons")
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    variance = (auc * (1 - auc) + (cases - 1) * (q1 - auc**2) + (controls - 1) * (q2 - auc**2)) / (
        cases * controls
    )
    return math.sqrt(variance)


def auc_half_width(auc: float, cases: int, controls: int, level: float = 0.95) -> float:
    """Half-width of the normal-approximation interval of the AUC."""
    return float(stats.norm.ppf(0.5 + level / 2)) * auc_se(auc, cases, controls)


def persons_for_width(
    auc: float, half_width: float, case_share: float = 0.5, level: float = 0.95
) -> tuple[int, int]:
    """Smallest numbers of cases and controls (in the ratio ``case_share``) whose
    interval half-width is at most ``half_width``."""
    if not 0 < case_share < 1 or half_width <= 0:
        raise ValueError("the case share must lie between 0 and 1 and the width be positive")
    total = 4
    while True:
        cases = max(1, round(total * case_share))
        controls = max(1, total - cases)
        if auc_half_width(auc, cases, controls, level) <= half_width:
            return cases, controls
        total += 1
        if total > 10**7:
            raise ValueError("no sample size reaches this width")
