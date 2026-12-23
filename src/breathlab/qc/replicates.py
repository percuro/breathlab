"""Replicate agreement (DESIGN §5.5 catalogue: replicates / repeatability).

Rows of the same sampling occasion (equal ``features.OCCASION`` fields) that differ in
the ``replicate`` field (eNose A/B) are replicates. Per feature the intraclass
correlation of the replicates is computed and summarised over the features; the total
signal of the first two replicates is shown in a Bland-Altman plot. Labels are never
used; only aggregates leave the step (no IDs).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field
from statsmodels.stats.multitest import multipletests

from breathlab.features import (
    OCCASION,
    FeatureSet,
    mixed_occasions,
    mixed_occasions_message,
    study_mask,
)
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Step, StepContext, StepParams
from breathlab.pipeline.types import FeatureMatrix, Figure, Scope, Stage, StatTable
from breathlab.results import FigureRef, Table

# NEW: Koo & Li 2016 - ICC below 0.5 poor, 0.5-0.75 moderate, 0.75-0.9 good, above 0.9
# excellent (they apply the bands to the 95 % CI; here to the point estimate per feature;
# a value on a boundary goes to the upper band)
BANDS = ((0.5, "poor"), (0.75, "moderate"), (0.9, "good"), (np.inf, "excellent"))
# Bland & Altman 1986: limits of agreement = mean difference +- 1.96 SD of the differences
LOA_Z = 1.96


def _mean_squares(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two-way ANOVA mean squares per feature of units x replicates x features: units
    (rows), replicates (columns), error; and the total sum of squares."""
    n, k, _ = values.shape
    grand = values.mean(axis=(0, 1))
    ss_units = k * ((values.mean(axis=1) - grand) ** 2).sum(axis=0)
    ss_reps = n * ((values.mean(axis=0) - grand) ** 2).sum(axis=0)
    ss_total = ((values - grand) ** 2).sum(axis=(0, 1))
    ms_error = np.maximum(ss_total - ss_units - ss_reps, 0) / ((n - 1) * (k - 1))
    return ss_units / (n - 1), ss_reps / (k - 1), ms_error, ss_total


def icc(values: np.ndarray, form: str = "agreement") -> np.ndarray:
    """ICC per feature of ``values`` (units x replicates x features), two-way ANOVA
    (Shrout & Fleiss 1979): ``agreement`` = ICC(2,1), absolute agreement of single
    measurements, a systematic difference between the replicates lowers it;
    ``consistency`` = ICC(3,1), systematic differences ignored. NaN for constant
    features and features with missing values."""
    n, k, _ = values.shape
    ms_units, ms_reps, ms_error, ss_total = _mean_squares(values)
    denominator = ms_units + (k - 1) * ms_error
    if form == "agreement":
        denominator = denominator + k * (ms_reps - ms_error) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (ms_units - ms_error) / denominator
    out[~(ss_total > 0)] = np.nan
    return out


def icc_ci(values: np.ndarray, form: str = "agreement", level: float = 0.95) -> np.ndarray:
    """Confidence interval of the ICC per feature (McGraw & Wong 1996): consistency
    ICC(C,1) from the exact F distribution, absolute agreement ICC(A,1) with their
    approximate degrees of freedom (as R irr::icc and pingouin). Returns lower and
    upper bounds, shape (2, features)."""
    from scipy import stats

    n, k, _ = values.shape
    msr, msc, mse, ss_total = _mean_squares(values)
    alpha = 1 - level
    with np.errstate(divide="ignore", invalid="ignore"):
        if form == "consistency":
            f_obs = msr / mse
            f_low = f_obs / stats.f.ppf(1 - alpha / 2, n - 1, (n - 1) * (k - 1))
            f_high = f_obs * stats.f.ppf(1 - alpha / 2, (n - 1) * (k - 1), n - 1)
            low, high = (f_low - 1) / (f_low + k - 1), (f_high - 1) / (f_high + k - 1)
        else:
            r = icc(values, "agreement")
            a = k * r / (n * (1 - r))
            b = 1 + k * r * (n - 1) / (n * (1 - r))
            v = (a * msc + b * mse) ** 2 / (
                (a * msc) ** 2 / (k - 1) + (b * mse) ** 2 / ((n - 1) * (k - 1))
            )
            f_star = stats.f.ppf(1 - alpha / 2, n - 1, v)
            f_star2 = stats.f.ppf(1 - alpha / 2, v, n - 1)
            spread = k * msc + (k * n - k - n) * mse
            low = n * (msr - f_star * mse) / (f_star * spread + n * msr)
            high = n * (f_star2 * msr - mse) / (spread + n * f_star2 * msr)
    out = np.vstack([low, high])
    out[:, ~(ss_total > 0)] = np.nan
    return out


def replicate_array(fs: FeatureSet, by: list[str]) -> tuple[np.ndarray, list[str], dict[str, int]]:
    """Units x replicates x features for the occasions that have every replicate level
    exactly once; also the replicate levels and counts of what was left out."""
    rows = fs.rows
    keys = [c for c in by if c in rows.columns]
    rep = rows["replicate"].astype("string")
    unit = rows[keys].astype("string").fillna("").agg("\x1f".join, axis=1)
    levels = sorted(rep.dropna().unique())
    counts = pd.crosstab(unit[rep.notna()], rep[rep.notna()]).reindex(columns=levels, fill_value=0)
    complete = counts.index[(counts == 1).all(axis=1)]
    info = {
        "rows_without_replicate": int(rep.isna().sum()),
        "occasions_incomplete": int(len(counts) - len(complete)),
        "persons": int(rows.loc[unit.isin(complete), "subject_id"].nunique())
        if "subject_id" in rows
        else 0,
    }
    if len(levels) < 2 or len(complete) == 0:
        return np.empty((0, len(levels), fs.X.shape[1])), levels, info
    parts = []
    for level in levels:
        mask = rep.eq(level).fillna(False).to_numpy(dtype=bool)
        parts.append(fs.X[mask].set_axis(unit[mask].to_numpy()).loc[complete].to_numpy(float))
    return np.stack(parts, axis=1), levels, info


def bland_altman(first: np.ndarray, second: np.ndarray, level: float = 0.95) -> dict[str, float]:
    """Mean difference (first - second), 95 % limits of agreement (Bland & Altman 1986)
    and confidence intervals of both: bias +- t * sd / sqrt(n); limits +- t * sd *
    sqrt(1/n + z^2 / (2 (n - 1))) (Bland & Altman 1999)."""
    from scipy import stats

    diff = first - second
    n = len(diff)
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    t = float(stats.t.ppf(1 - (1 - level) / 2, n - 1))
    se_bias = sd / np.sqrt(n)
    se_loa = sd * np.sqrt(1 / n + LOA_Z**2 / (2 * (n - 1)))
    low, high = bias - LOA_Z * sd, bias + LOA_Z * sd
    return {
        "bias": bias,
        "sd": sd,
        "loa_low": low,
        "loa_high": high,
        "bias_ci_low": bias - t * se_bias,
        "bias_ci_high": bias + t * se_bias,
        "loa_low_ci_low": low - t * se_loa,
        "loa_low_ci_high": low + t * se_loa,
        "loa_high_ci_low": high - t * se_loa,
        "loa_high_ci_high": high + t * se_loa,
    }


def bland_altman_per_feature(values: np.ndarray, levels: list[str]) -> pd.DataFrame:
    """Bland-Altman of the first two replicates for every feature (units x replicates x
    features): a systematic offset of single sensors stays visible even when offsets of
    opposite sign cancel in the total signal. ``p_bias``: paired t-test of the mean
    difference (descriptive)."""
    from scipy import stats

    rows = []
    for j in range(values.shape[2]):
        first, second = values[:, 0, j], values[:, 1, j]
        ok = ~(np.isnan(first) | np.isnan(second))
        diff = first[ok] - second[ok]
        if ok.sum() < 3 or np.allclose(diff, diff[0]):
            rows.append({"bias": np.nan, "p_bias": np.nan})
            continue
        ba = bland_altman(first[ok], second[ok])
        rows.append({**ba, "p_bias": float(stats.ttest_1samp(diff, 0).pvalue)})
    out = pd.DataFrame(rows)
    out.insert(0, "difference", f"{levels[0]} - {levels[1]}")
    return out


class ReplicateParams(StepParams):
    form: str = Field(
        "agreement",
        pattern="^(agreement|consistency)$",
        description="agreement = ICC(2,1): a systematic A-B difference (e.g. drift between "
        "successive measurements) counts as disagreement; consistency = ICC(3,1): ignores it",
    )
    by: list[str] = Field(
        default_factory=lambda: list(OCCASION),
        description="Rows equal in these fields (and differing in 'replicate') are "
        "replicates; missing fields ignored",
    )


@register_step("qc.replicates")
class ReplicateAgreement(Step):
    """Replicate agreement: ICC per feature (median and quartiles) and a Bland-Altman
    plot of the total signal (no labels used).

    Part of ``template:standard_enose``; for other pipelines add::

        - {id: repeatability, step: qc.replicates, after: <feature step>}

    Place it before ``features.aggregate`` (averaged rows have no replicates left).
    """

    stage = Stage.DESCRIBE
    scope = Scope.GLOBAL_UNSUPERVISED
    kind = "descriptive"
    inputs = {"features": FeatureMatrix}
    outputs = {"table": StatTable, "figure": Figure}
    Params = ReplicateParams
    evidence = (
        "shrout1979",
        "mcgraw1996",
        "koo2016",
        "bland1986",
        "bland1999",
    )
    version = "2"  # + ICC CIs, Bland-Altman CIs and per feature

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: ReplicateParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        title = "Replicate agreement"
        if "replicate" not in fs.rows.columns:
            note = (
                "Not computed: the feature rows have no replicate field (no replicates, or "
                "they were averaged before this step)."
            )
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        study = study_mask(fs.rows).to_numpy()
        if not study.all():  # agreement of study samples; QC samples are part B
            fs = fs.with_X(fs.X[study], "study rows")
        by = [c for c in p.by if c in fs.rows.columns]
        mixed, total = mixed_occasions(fs.rows, by)
        if mixed:  # the agreement would rest on the few occasions that happen to be clean
            note = "Not computed: " + mixed_occasions_message("qc.replicates", mixed, total, by)
            ctx.log.warning(note)
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        values, levels, info = replicate_array(fs, p.by)
        n_units = values.shape[0]
        if len(levels) < 2:
            note = "Not computed: fewer than two replicate levels in the feature rows."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        if n_units < 2:
            note = (
                f"Not computed: {n_units} occasion(s) with every replicate "
                f"({', '.join(levels)}) exactly once; at least 2 are needed."
            )
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        name = "ICC(2,1) absolute agreement" if p.form == "agreement" else "ICC(3,1) consistency"
        per_feature = icc(values, p.form)
        valid = per_feature[np.isfinite(per_feature)]
        if not len(valid):
            note = "Not computed: every feature is constant or has missing values."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note), "figure": None}
        q1, median, q3 = (float(v) for v in np.percentile(valid, [25, 50, 75]))
        bounds = icc_ci(values, p.form)
        ci_low, ci_high = (float(np.nanmedian(b)) for b in bounds)
        bands = pd.cut(
            valid, [-np.inf, *(b for b, _ in BANDS)], right=False, labels=[n for _, n in BANDS]
        )
        shares = (
            pd.Series(bands)
            .value_counts(normalize=True)
            .reindex([n for _, n in BANDS], fill_value=0)
        )
        quantities: dict[str, Any] = {
            "replicate levels": ", ".join(levels),
            "occasions with every replicate once": n_units,
            "occasions left out (a replicate missing or repeated)": info["occasions_incomplete"],
            "rows without replicate": info["rows_without_replicate"],
            "features": values.shape[2],
            "features with an ICC": len(valid),
            "ICC form": name,
            "ICC median": median,
            "ICC 25th percentile": q1,
            "ICC 75th percentile": q3,
            "ICC 95 % CI per feature, median lower bound": ci_low,
            "ICC 95 % CI per feature, median upper bound": ci_high,
            **{f"share of features: {band}": float(v) for band, v in shares.items()},
        }
        complete = ~np.isnan(values).any(axis=(0, 1))
        total = values[:, :, complete].sum(axis=2)
        ba, per_feature_ba, offset = None, None, 0
        if len(levels) == 2:
            ba = bland_altman(total[:, 0], total[:, 1])
            quantities.update(
                {
                    f"total signal: mean difference {levels[0]} - {levels[1]}": ba["bias"],
                    "total signal: mean difference, 95 % CI": f"{ba['bias_ci_low']:.4g} to "
                    f"{ba['bias_ci_high']:.4g}",
                    "total signal: lower limit of agreement": ba["loa_low"],
                    "total signal: upper limit of agreement": ba["loa_high"],
                }
            )
            per_feature_ba = bland_altman_per_feature(values, levels)
            tested = per_feature_ba["p_bias"].notna()
            if tested.any():
                reject = multipletests(per_feature_ba.loc[tested, "p_bias"], method="fdr_bh")[0]
                offset = int(reject.sum())
            quantities[
                f"features with a systematic {levels[0]} - {levels[1]} difference "
                "(paired t-test, BH FDR 0.05)"
            ] = offset
        figure = None
        if ctx.shareable_dir is not None:
            per_feature_table = pd.DataFrame(
                {
                    "feature": fs.X.columns,
                    "icc": per_feature,
                    "icc_ci_low": bounds[0],
                    "icc_ci_high": bounds[1],
                }
            )
            if per_feature_ba is not None:
                per_feature_table = pd.concat([per_feature_table, per_feature_ba], axis=1)
            per_feature_table.to_csv(ctx.shareable_dir / "replicate_icc.csv", index=False)
            if ba is not None:
                from breathlab.report import figdata

                path = ctx.shareable_dir / "bland_altman.png"
                figdata.make(
                    ctx,
                    "bland_altman",
                    path,
                    "Total signal",
                    first=total[:, 0],
                    second=total[:, 1],
                    limits={k: float(ba[k]) for k in ("bias", "loa_low", "loa_high")},
                    levels=list(levels),
                )
                figure = FigureRef(
                    ctx.node_id, f"{title}: total signal", str(path), {"kind": "bland_altman"}
                )
        notes = (
            f"{name} per feature (Shrout & Fleiss 1979; McGraw & Wong 1996) over "
            f"{n_units} occasions (fields {', '.join(c for c in p.by if c in fs.rows.columns)})"
            ", summarised as median and quartiles over the features; computed on the "
            "features as they reach this step. Bands after Koo & Li 2016 (< 0.5 poor, "
            "0.5 to < 0.75 moderate, 0.75 to < 0.9 good, >= 0.9 excellent), here applied to "
            "point estimates. Total signal = sum over the features without missing values."
        )
        notes += (
            " 95 % CIs of the ICC after McGraw & Wong 1996 (per feature in "
            "replicate_icc.csv). The CIs treat the occasions as independent"
            + (
                f"; here {info['persons']} persons give {n_units} occasions, so they are "
                "too narrow when a person contributes several visits."
                if info["persons"] and info["persons"] < n_units
                else "."
            )
            + " Replicates on different devices mix device and repeat differences; compare "
            "devices in a separate analysis."
        )
        if ba is not None:
            notes += (
                f" Bland-Altman (Bland & Altman 1986): limits of agreement = mean difference "
                f"+- {LOA_Z} SD of the differences, CIs after Bland & Altman 1999; also per "
                "feature (replicate_icc.csv), because offsets of single sensors with opposite "
                "signs can cancel in the total signal."
            )
        else:
            notes += " Bland-Altman only for exactly two replicates."
        ctx.log.info(
            "replicate agreement: %d occasions, %s median %.2f (IQR %.2f-%.2f)",
            n_units,
            name,
            median,
            q1,
            q3,
        )
        facts = {
            "kind": "replicates",
            "form": p.form,
            "occasions": n_units,
            "features": len(valid),
            "icc_median": median,
            "icc_q1": q1,
            "icc_q3": q3,
            "icc_ci_low_median": ci_low,
            "icc_ci_high_median": ci_high,
            "persons": info["persons"],
            "features_with_offset": offset if ba is not None else None,
            "bands": {band: float(v) for band, v in shares.items()},
            **({f"ba_{k}": v for k, v in ba.items()} if ba is not None else {}),
        }
        frame = pd.DataFrame([{"quantity": k, "value": v} for k, v in quantities.items()])
        table = Table(ctx.node_id, title, frame, notes, self.citations, facts)
        return {"table": table, "figure": figure}
