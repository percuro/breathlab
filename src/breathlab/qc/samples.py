"""QC samples: precision per feature and a QC-based feature filter (dev log M19 B).

Definitions after Broadhurst et al. 2018 (Metabolomics 14:72, full text seen):
RSD of the QC samples (Eq. 1, robust Eq. 2), D-ratio = spread of the QC samples over the
spread of the study samples (Eq. 3, robust Eq. 4), detection rate of the QC samples.
The acceptance values come from biofluid metabolomics and are not validated for breath,
where a pooled QC sample is not feasible and reference gas mixtures are measured
instead (same source).
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab.features import ROLE_COLUMN, STUDY, FeatureSet, study_mask
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Basis, Step, StepContext, StepParams, backed
from breathlab.pipeline.types import FeatureMatrix, Figure, Scope, Stage, StatTable
from breathlab.preprocess.steps import _FROZEN_HELP, PreprocessError, frozen_state
from breathlab.references import Evidence
from breathlab.results import FigureRef, Table

# NEW: acceptance values quoted in Broadhurst et al. 2018 (percent)
RSD_MAX = 30.0  # "< 20%" or "< 30%" "depending on the sample type"; breath QC is a mixture
D_RATIO_MAX = 50.0  # "at most, < 50% (preferably much lower)"
DETECTION_MIN = 70.0  # "typically set to > 70%"
# NEW: "at least five pooled QCs distributed evenly across a single batch" (same source)
MIN_QC_PER_BATCH = 5
MAD_SCALE = 1.4826  # MAD -> SD under normality (Broadhurst Eq. 2)
ROLE_NAMES = {STUDY: "study sample", "qc": "QC", "blank": "blank", "room_air": "room air"}

MATERIAL_TEXT = {
    "pooled": "QC samples: a pool of the study samples (declared).",
    "reference_mixture": (
        "QC samples: a reference gas mixture (declared). For breath a pooled sample is not "
        "feasible; a reference mixture measures data quality 'at its lowest representative "
        "level' (Broadhurst et al. 2018)."
    ),
    None: "QC material: not stated (pool of the study samples or a reference mixture).",
}


def roles_of(rows: pd.DataFrame) -> pd.Series:
    if ROLE_COLUMN not in rows.columns:
        return pd.Series(STUDY, index=rows.index)
    return rows[ROLE_COLUMN].astype("string").fillna(STUDY)


def _spread(values: pd.DataFrame, robust: bool) -> tuple[pd.Series, pd.Series]:
    """(centre, spread) per feature: mean and SD, or median and 1.4826 x MAD."""
    if robust:
        centre = values.median()
        spread = (values - centre).abs().median() * MAD_SCALE
    else:
        centre = values.mean()
        spread = values.std(ddof=1)
    return centre, spread


def qc_metrics(
    X: pd.DataFrame, rows: pd.DataFrame, robust: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per feature: RSD of the QC samples (%), D-ratio (%), detection rate in the QC
    samples (%) and, with blanks, median blank / median study sample. Missing values
    count as not detected and are left out of the spreads."""
    roles = roles_of(rows)
    qc = X[(roles == "qc").to_numpy()]
    study = X[study_mask(rows).to_numpy()]
    blanks = X[(roles == "blank").to_numpy()]
    centre, spread = _spread(qc, robust)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsd = (spread / centre.where(centre > 0)) * 100.0
        study_spread = _spread(study, robust)[1]
        d_ratio = spread / study_spread.where(study_spread > 0) * 100.0
    detection = (qc.fillna(0) > 0).mean() * 100.0 if len(qc) else pd.Series(np.nan, X.columns)
    frame = pd.DataFrame({"rsd": rsd, "d_ratio": d_ratio, "detection": detection}, index=X.columns)
    if len(blanks):
        study_median = study.median()
        frame["blank_ratio"] = blanks.median() / study_median.where(study_median > 0)
    info: dict[str, Any] = {"qc": len(qc), "study": len(study), "blanks": len(blanks)}
    if "batch" in rows.columns and len(qc):
        batches = rows.loc[qc.index, "batch"].astype("string").fillna("(none)")
        per_batch = {}
        for batch, part in qc.groupby(batches.to_numpy()):
            c, s = _spread(part, robust)
            with np.errstate(divide="ignore", invalid="ignore"):
                values = (s / c.where(c > 0) * 100.0).replace([np.inf, -np.inf], np.nan)
            per_batch[str(batch)] = {
                "qc": len(part),
                "median_rsd": float(values.median()) if values.notna().any() else None,
            }
        info["per_batch"] = per_batch
    frame.index.name = "feature"
    return frame.replace([np.inf, -np.inf], np.nan), info


def passes(
    frame: pd.DataFrame,
    rsd_max: float | None,
    d_ratio_max: float | None,
    detection_min: float | None,
    blank_ratio_max: float | None,
) -> pd.DataFrame:
    """Per feature and criterion: passed (a missing metric fails its criterion)."""
    out = pd.DataFrame(index=frame.index)
    if rsd_max is not None:
        out["rsd"] = frame["rsd"].lt(rsd_max)
    if d_ratio_max is not None:
        out["d_ratio"] = frame["d_ratio"].lt(d_ratio_max)
    if detection_min is not None:
        out["detection"] = frame["detection"].ge(detection_min)
    if blank_ratio_max is not None:
        if "blank_ratio" not in frame.columns:
            raise PreprocessError("blank_ratio_max is set but the data hold no blank samples")
        # a feature absent from the study samples (median 0) cannot be told from the blank
        out["blank_ratio"] = frame["blank_ratio"].lt(blank_ratio_max)
    return out


def _too_few(n_qc: int, step: str) -> None:
    if n_qc < 2:
        raise PreprocessError(
            f"{step}: {n_qc} QC sample(s) in the feature rows; at least 2 are needed for a "
            "spread (declare them under 'samples:')"
        )


class QcSamplesParams(StepParams):
    robust: bool = Field(
        False, description="Median and MAD instead of mean and SD (Broadhurst Eq. 2 and 4)"
    )


@register_step("qc.samples")
class QcSamples(Step):
    """Precision of every feature in the QC samples: RSD, D-ratio, detection rate (and
    blanks against study samples). Label-free and descriptive; never model input."""

    version = "2"  # + QC samples in the PCA, RSD distribution (dev log U11 B2)
    stage = Stage.DESCRIBE
    scope = Scope.GLOBAL_UNSUPERVISED  # QC and study rows, no labels
    kind = "descriptive"
    inputs = {"features": FeatureMatrix}
    outputs = {"table": StatTable, "figure_pca": Figure, "figure_rsd": Figure}
    Params = QcSamplesParams
    evidence = ("broadhurst2018",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: QcSamplesParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        title = "QC samples: precision per feature"
        n_qc = int((roles_of(fs.rows) == "qc").sum())
        if n_qc < 2:
            note = (
                f"Not computed: {n_qc} QC sample(s) in the feature rows; at least 2 are "
                "needed (declare them under 'samples:')."
            )
            return {
                "table": Table(ctx.node_id, title, pd.DataFrame(), note),
                "figure_pca": None,
                "figure_rsd": None,
            }
        frame, info = qc_metrics(fs.X, fs.rows, p.robust)
        crit = passes(frame, RSD_MAX, D_RATIO_MAX, DETECTION_MIN, None)
        n = len(frame)

        def share(column: str) -> float:
            return float(crit[column].mean()) if n else float("nan")

        quantities: dict[str, Any] = {
            "QC samples": info["qc"],
            "study samples": info["study"],
            "blank samples": info["blanks"],
            "features": n,
            "RSD of the QC samples, median (%)": float(frame["rsd"].median()),
            f"share of features with RSD < {RSD_MAX:g} %": share("rsd"),
            "D-ratio, median (%)": float(frame["d_ratio"].median()),
            f"share of features with D-ratio < {D_RATIO_MAX:g} %": share("d_ratio"),
            "detection rate in the QC samples, median (%)": float(frame["detection"].median()),
            f"share of features detected in >= {DETECTION_MIN:g} % of the QC samples": share(
                "detection"
            ),
            "share of features passing all three": float(crit.all(axis=1).mean()),
        }
        if "blank_ratio" in frame.columns:
            quantities["blank / study sample median ratio, median over features"] = float(
                frame["blank_ratio"].median()
            )
        for batch, values in info.get("per_batch", {}).items():
            quantities[f"batch {batch}: QC samples"] = values["qc"]
            quantities[f"batch {batch}: median RSD (%)"] = values["median_rsd"]
        table = pd.DataFrame({"quantity": list(quantities), "value": list(quantities.values())})
        few = [b for b, v in info.get("per_batch", {}).items() if v["qc"] < MIN_QC_PER_BATCH]
        warn = (
            n_qc < MIN_QC_PER_BATCH
            if "per_batch" not in info or not info["per_batch"]
            else bool(few)
        )
        material = getattr(getattr(ctx.config, "samples", None), "qc_material", None)
        notes = (
            ("RSD = robust 1.4826 x MAD / median" if p.robust else "RSD = SD / mean")
            + " of the QC samples; D-ratio = spread of the QC samples / spread of the study "
            "samples (technical vs. total variation); detection = QC samples with a value "
            "> 0. Acceptance values as quoted by Broadhurst et al. 2018 for biofluid "
            "metabolomics (RSD < 20 % or < 30 % depending on the sample type, D-ratio at "
            "most < 50 %, detection > 70 %) - not validated for breath. "
            + MATERIAL_TEXT.get(material, MATERIAL_TEXT[None])
            + " Computed on the features as they reach this step; per feature in "
            "qc_samples.csv. Descriptive, never model input."
        )
        if warn:
            notes += (
                f" Warning: fewer than {MIN_QC_PER_BATCH} QC samples"
                + (f" in batch(es) {', '.join(few)}" if few else "")
                + f" (Broadhurst et al. recommend at least {MIN_QC_PER_BATCH} per batch); the "
                "RSD is imprecise."
            )
        if ctx.shareable_dir is not None:
            frame.reset_index().to_csv(ctx.shareable_dir / "qc_samples.csv", index=False)
        ctx.log.info(
            "QC samples: %d QC, %d study rows, %d features; median RSD %.1f %%, median "
            "D-ratio %.1f %%",
            info["qc"],
            info["study"],
            n,
            float(frame["rsd"].median()),
            float(frame["d_ratio"].median()),
        )
        facts = {
            "kind": "qc_samples",
            "qc": info["qc"],
            "median_rsd": float(frame["rsd"].median()),
            "median_d_ratio": float(frame["d_ratio"].median()),
            "few_qc": warn,
            "min_qc": MIN_QC_PER_BATCH,
        }
        out: dict[str, Any] = {
            "table": Table(ctx.node_id, title, table, notes, self.citations, facts),
            "figure_pca": None,
            "figure_rsd": None,
        }
        if ctx.shareable_dir is not None:
            out.update(qc_figures(fs, frame, ctx))
        return out


def qc_figures(fs: FeatureSet, frame: pd.DataFrame, ctx: StepContext) -> dict[str, Any]:
    """QC samples among the study samples in a PCA (QC samples should cluster tightly,
    Broadhurst et al. 2018) and the distribution of the QC RSD per feature with the
    acceptance value. Label-free; no sample names."""
    from breathlab.qc.checks import pca_scores
    from breathlab.report import figdata

    out: dict[str, Any] = {}
    roles = roles_of(fs.rows)
    X = fs.X.loc[:, fs.X.notna().all()].astype(float)
    if X.shape[1] >= 2 and len(X) >= 3:
        log = not (X.to_numpy() < 0).any()
        scores, variance = pca_scores(X.to_numpy(), 2, ctx.seed % (2**31), log)
        labels = roles.map(lambda r: ROLE_NAMES.get(str(r), str(r))).reset_index(drop=True)
        levels = [n for n in ROLE_NAMES.values() if (labels == n).any()]
        title = "QC samples among the study samples (PCA)"
        path = ctx.shareable_dir / "qc_pca.png"
        flagged = np.zeros(len(X), dtype=bool)
        figdata.make(
            ctx,
            "pca",
            path,
            title,
            scores=scores[:, :2],
            variance=variance,
            labels=labels,
            levels=levels,
            flagged=flagged,
            legend="Sample type",
        )
        out["figure_pca"] = FigureRef(ctx.node_id, title, str(path), {"kind": "qc_pca"})
    rsd = frame["rsd"].replace([np.inf, -np.inf], np.nan).dropna()
    if len(rsd):
        title = "RSD of the features in the QC samples"
        path = ctx.shareable_dir / "qc_rsd.png"
        figdata.make(ctx, "rsd", path, title, rsd=rsd.to_numpy(), limit=RSD_MAX)
        out["figure_rsd"] = FigureRef(ctx.node_id, title, str(path), {"kind": "qc_rsd"})
    return out


class QcFilterParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "rsd_max": backed(Evidence("broadhurst2018", claim="RSD below 30 %")),
        "d_ratio_max": backed(Evidence("broadhurst2018", claim="D-ratio below 50 %")),
        "detection_min": backed(
            Evidence("broadhurst2018", claim="detected in at least 70 % of the QC samples")
        ),
    }
    rsd_max: float | None = Field(
        RSD_MAX, gt=0, description="Keep features with RSD of the QC samples below (%); null: off"
    )
    d_ratio_max: float | None = Field(
        D_RATIO_MAX, gt=0, description="Keep features with D-ratio below (%); null: off"
    )
    detection_min: float | None = Field(
        DETECTION_MIN,
        ge=0,
        le=100,
        description="Keep features detected in at least this share of QC samples (%); null: off",
    )
    blank_ratio_max: float | None = Field(
        None,
        gt=0,
        description="Keep features whose blank median is below this multiple of the study "
        "median; off by default (no agreed criterion, Broadhurst et al. 2018)",
    )
    robust: bool = Field(False, description="Median and MAD instead of mean and SD")
    frozen: dict[str, Any] | None = Field(None, description=_FROZEN_HELP)


@register_step("features.qc_filter")
class QcFilter(Step):
    """Keep features measured reproducibly in the QC samples (RSD, D-ratio, detection
    rate; optionally against blanks). Label-free; the kept list is recorded."""

    stage = Stage.FILTER
    scope = Scope.GLOBAL_UNSUPERVISED
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = QcFilterParams
    evidence = ("broadhurst2018",)
    freezable = True

    def check(self) -> list[str]:
        p: QcFilterParams = self.params  # type: ignore[assignment]
        if p.frozen is None and all(
            v is None for v in (p.rsd_max, p.d_ratio_max, p.detection_min, p.blank_ratio_max)
        ):
            return ["every criterion is switched off"]
        return []

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: QcFilterParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        state = frozen_state(self, ctx, ("columns",))
        if state is not None:
            columns = [c for c in state["columns"] if c in fs.X.columns]
            note = f"features.qc_filter: frozen feature list ({len(columns)} kept)"
            ctx.log.info("QC filter (frozen): %d -> %d features", fs.shape[1], len(columns))
            return {"features": fs.with_X(fs.X[columns], note, keep_background=True)}
        n_qc = int((roles_of(fs.rows) == "qc").sum())
        _too_few(n_qc, self.name)
        frame, _ = qc_metrics(fs.X, fs.rows, p.robust)
        crit = passes(frame, p.rsd_max, p.d_ratio_max, p.detection_min, p.blank_ratio_max)
        keep = crit.all(axis=1).reindex(fs.X.columns).fillna(False).to_numpy(dtype=bool)
        if not keep.any():
            raise PreprocessError("QC filter removed every feature")
        failed = {c: int((~crit[c]).sum()) for c in crit.columns}
        ctx.log.info(
            "QC filter (%d QC samples): %d -> %d features; failing %s",
            n_qc,
            len(keep),
            int(keep.sum()),
            ", ".join(f"{k} {v}" for k, v in failed.items()),
        )
        if ctx.shareable_dir is not None:
            frame.join(crit.add_prefix("pass_")).reset_index().to_csv(
                ctx.shareable_dir / "qc_filter.csv", index=False
            )
        kept = [str(c) for c in fs.X.columns[keep]]
        info = fs.info.assign(
            qc_rsd=frame["rsd"], qc_d_ratio=frame["d_ratio"], qc_detection=frame["detection"]
        )
        rules = ", ".join(
            f"{name} {value:g}"
            for name, value in (
                ("rsd_max", p.rsd_max),
                ("d_ratio_max", p.d_ratio_max),
                ("detection_min", p.detection_min),
                ("blank_ratio_max", p.blank_ratio_max),
            )
            if value is not None
        )
        out = fs.with_X(
            fs.X.loc[:, keep],
            f"features.qc_filter: {rules} ({len(keep)} -> {int(keep.sum())}, {n_qc} QC samples)",
            info,
            keep_background=True,
            fitted={ctx.node_id: {"step": self.name, "columns": kept}},
        )
        return {"features": out}
