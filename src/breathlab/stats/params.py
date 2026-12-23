"""Parameters shared by the feature-wise screens (one test per feature, adjusted over
the features)."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from breathlab.pipeline.step import ALPHA, DISPLAY, Basis, StepParams, own

CORRECTION_NAMES = {
    "bh": "Benjamini-Hochberg FDR",
    "by": "Benjamini-Yekutieli FDR",
    "holm": "Holm FWER",
    "bonferroni": "Bonferroni FWER",
}


class ScreenParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {"alpha": ALPHA, "show": DISPLAY}
    alpha: float = Field(
        0.05,
        gt=0,
        lt=1,
        description="Level for the adjusted p-values: false discovery rate (bh, by) or "
        "family-wise error rate (holm, bonferroni)",
    )
    correction: str = Field(
        "bh",
        pattern="^(bh|by|holm|bonferroni)$",
        description="Multiple testing over the features: bh = Benjamini-Hochberg FDR; by = "
        "Benjamini-Yekutieli FDR under any dependence; holm / bonferroni = family-wise "
        "error rate",
    )
    show: int = Field(30, ge=1, description="Features listed in the report")


class AucIntervalParams(StepParams):
    """How the DeLong interval of an AUC (or of Cliff's delta = 2 x AUC - 1) is built."""

    basis: ClassVar[dict[str, Basis]] = {
        # NEW: default since 0.3.0, chosen from the simulation (ml.evaluate.delong_ci)
        "interval": own(
            "the logit interval kept its level in a simulation of small groups, the plain "
            "one missed the true AUC too often (validation with public data)",
            "delong1988",
            "qin2008",
            "kottas2014",
            asked=False,
        )
    }
    interval: str = Field(
        "logit",
        pattern="^(logit|wald)$",
        description="Interval from the DeLong variance: logit = computed for log(AUC / (1 - "
        "AUC)) and transformed back, none for an AUC of 1 or 0; wald = AUC +- z x standard "
        "error, as in pROC, too narrow with small groups or an AUC near 1",
    )
