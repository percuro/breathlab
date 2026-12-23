"""Parameters shared by the feature-wise screens (one test per feature, adjusted over
the features)."""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from breathlab.pipeline.step import ALPHA, DISPLAY, Basis, StepParams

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
