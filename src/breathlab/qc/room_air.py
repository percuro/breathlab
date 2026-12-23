"""Paired room-air samples: which features come from breath (dev log M19 part E).

Criteria after Arulvasan et al. 2024 (Metabolomics 20:102, section 2.4; also described by
Schulz et al. 2025, Metabolomics 21:138): a feature is on-breath when it passes at least
one of - breath above room air by three standard deviations in at least half of the
samples, a significant increase over room air, a ROC AUC above 0.8. ``SOURCE_DIFFERENCES``
says where this step differs from the source.
No subtraction: the inhaled share that reappears in breath differs per compound.
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field
from scipy import stats
from statsmodels.stats.multitest import multipletests

from breathlab.features import FeatureSet, study_mask
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import ALPHA, Basis, Step, StepContext, StepParams, backed, own
from breathlab.pipeline.types import FeatureMatrix, Scope, Stage, StatTable
from breathlab.preprocess.steps import _FROZEN_HELP, PreprocessError, frozen_state
from breathlab.qc.samples import roles_of
from breathlab.references import Evidence
from breathlab.results import Table

# Arulvasan et al. 2024, section 2.4 (primary text seen 2026-11-26): mean of the background
# + 3 SD in >= 50 % of the breath samples; ROC-AUC >= 0.8 (here > 0.8). The differences are
# a recorded decision.
SOURCE_DIFFERENCES = (
    "the SD is added to the paired room-air value and not to the mean of all backgrounds, "
    "no fold difference is required, p-values are corrected (Benjamini-Hochberg), and the AUC "
    "must be above the limit, not equal to it"
)
K_SD = 3.0
MIN_SHARE = 0.5
MIN_AUC = 0.8
# NEW: a test per feature needs a multiplicity correction; level is this tool's default
FDR = 0.05
# NEW: guard of this tool - with fewer pairs a paired test and an AUC have little power.
# It holds for the whole table and for the complete pairs of every feature.
MIN_PAIRS = 10


def pair_rows(
    fs: FeatureSet, on: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Breath (study rows averaged per key), the paired room-air rows (same order) and
    all room-air rows; counts of what could not be paired."""
    missing = [k for k in on if k not in fs.rows.columns]
    if missing:
        raise PreprocessError(f"features.room_air: the rows have no field(s) {', '.join(missing)}")
    keys = fs.rows[on].astype("string").fillna("").agg("\x1f".join, axis=1)
    air_mask = (roles_of(fs.rows) == "room_air").to_numpy()
    study = study_mask(fs.rows).to_numpy()
    air_all = fs.X[air_mask]
    air_keys = keys[air_mask]
    counts = air_keys.value_counts()
    single = set(counts[counts == 1].index)
    breath = fs.X[study].groupby(keys[study].to_numpy()).mean()
    paired = [k for k in breath.index if k in single]
    air = air_all.set_axis(air_keys.to_numpy()).loc[paired]
    info = {
        "room_air_rows": int(air_mask.sum()),
        "study_occasions": len(breath),
        "pairs": len(paired),
        "study_occasions_without_room_air": int(sum(k not in counts.index for k in breath.index)),
        "study_occasions_with_several_room_air": int(
            sum(k in counts.index and counts[k] > 1 for k in breath.index)
        ),
    }
    return breath.loc[paired], air, air_all, info


def on_breath_metrics(
    breath: pd.DataFrame, air: pd.DataFrame, air_all: pd.DataFrame, k_sd: float
) -> pd.DataFrame:
    """Per feature, all on its complete pairs (a value in breath and in room air): their
    number, the share above room air + k_sd x SD(room air), one-sided paired t-test p
    (breath > room air) and the AUC of breath vs room air, U / (pairs x pairs)."""
    B = breath.to_numpy(dtype=float)
    A = air.to_numpy(dtype=float)
    complete = np.isfinite(B) & np.isfinite(A)
    pairs = complete.sum(axis=0)
    B, A = np.where(complete, B, np.nan), np.where(complete, A, np.nan)
    sd = air_all.std(ddof=1).to_numpy(dtype=float)
    above = (A + k_sd * np.nan_to_num(sd) < B).sum(axis=0)  # a missing value is never above
    share = np.divide(above, pairs, out=np.full(len(pairs), np.nan), where=pairs > 0)
    # constant differences have no variance: p is NaN and the test does not pass
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p = stats.ttest_rel(B, A, alternative="greater", axis=0, nan_policy="omit").pvalue
        u = stats.mannwhitneyu(B, A, alternative="two-sided", axis=0, nan_policy="omit").statistic
        auc = np.asarray(u, dtype=float) / pairs.astype(float) ** 2
    return pd.DataFrame(
        {
            "pairs": pairs,
            "exceeds_share": share,
            "p_paired": np.asarray(p, dtype=float),
            "auc": auc,
        },
        index=breath.columns,
    ).rename_axis("feature")


def _missing_note(few: int, breath_only: int, min_pairs: int) -> str:
    """Note on features that could not be judged for want of complete pairs."""
    if not few:
        return ""
    text = (
        f" {few} feature(s) have fewer than {min_pairs} complete pairs: they could not be "
        "judged and do not count as coming from breath."
    )
    if breath_only:
        text += (
            f" {breath_only} of them have enough values in breath and too few in room air. "
            "If an empty cell means 'not detected', such a feature may well come from breath: "
            "enter a number for 'not detected' in the feature table (e.g. 0 or a value below "
            "the detection limit) and run the step again."
        )
    return text


class RoomAirParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "k_sd": backed("arulvasan2024"),
        "min_share": backed("arulvasan2024"),
        "fdr": ALPHA,
        "min_auc": backed("arulvasan2024"),
        "min_pairs": own(
            "a guard: with fewer pairs a paired test and an AUC have little power", asked=False
        ),
    }
    on: list[str] = Field(
        default_factory=lambda: ["subject_id", "timepoint"],
        description="Fields that pair a breath sample with its room-air sample",
    )
    k_sd: float = Field(K_SD, gt=0, description="Breath above room air + k x SD of room air")
    min_share: float = Field(MIN_SHARE, gt=0, le=1, description="... in at least this share")
    fdr: float = Field(FDR, gt=0, lt=1, description="Paired t-test, BH false discovery rate")
    min_auc: float = Field(MIN_AUC, ge=0.5, lt=1, description="AUC breath vs room air above")
    rule: str = Field(
        "any",
        pattern="^(any|all|exceeds|paired_test|auc)$",
        description="On-breath when any / all criteria pass, or one named criterion",
    )
    action: str = Field(
        "filter",
        pattern="^(filter|flag)$",
        description="filter: keep the on-breath features; flag: keep all and mark them",
    )
    min_pairs: int = Field(
        MIN_PAIRS, ge=3, description="Pairs needed, in total and complete ones per feature"
    )
    frozen: dict[str, Any] | None = Field(None, description=_FROZEN_HELP)


@register_step("features.room_air")
class RoomAir(Step):
    """Keep the features that come from breath: compared with the paired room-air
    sample (exceeds room air, paired test, AUC; Arulvasan et al. 2024). No subtraction."""

    version = "3"  # every criterion on the complete pairs of the feature (0.3.0)
    stage = Stage.FILTER
    scope = Scope.GLOBAL_UNSUPERVISED  # all study rows against their room air, no labels
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix, "table": StatTable}
    Params = RoomAirParams
    evidence = (
        Evidence(
            "arulvasan2024",
            note="section 2.4; the notes of the table say where this step differs",
        ),
        "schulz2025",
    )
    freezable = True

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: RoomAirParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        title = "Room air: features from breath"
        state = frozen_state(self, ctx, ("columns",))
        if state is not None:
            columns = [c for c in state["columns"] if c in fs.X.columns]
            note = f"features.room_air: frozen feature list ({len(columns)} kept)"
            table = Table(ctx.node_id, title, pd.DataFrame(), "Frozen feature list applied.")
            return {"features": fs.with_X(fs.X[columns], note), "table": table}
        breath, air, air_all, info = pair_rows(fs, p.on)
        if info["pairs"] < p.min_pairs:
            raise PreprocessError(
                f"features.room_air: {info['pairs']} breath / room-air pair(s); at least "
                f"{p.min_pairs} are needed (room-air rows: {info['room_air_rows']}; declare "
                f"them under 'samples:' and pair them by {', '.join(p.on)})"
            )
        metrics = on_breath_metrics(breath, air, air_all, p.k_sd)
        assessable = metrics["pairs"].ge(p.min_pairs)
        metrics.insert(1, "assessable", assessable)
        metrics.loc[~assessable, ["exceeds_share", "p_paired", "auc"]] = np.nan
        few = int((~assessable).sum())
        breath_only = int((~assessable & breath.notna().sum().ge(p.min_pairs)).sum())
        missing_note = _missing_note(few, breath_only, p.min_pairs)
        finite = metrics["p_paired"].notna()
        q = pd.Series(np.nan, index=metrics.index)
        if finite.any():
            q[finite] = multipletests(metrics.loc[finite, "p_paired"], method="fdr_bh")[1]
        metrics["q_paired"] = q
        passed = pd.DataFrame(
            {
                "exceeds": metrics["exceeds_share"].ge(p.min_share),
                "paired_test": metrics["q_paired"].lt(p.fdr),
                "auc": metrics["auc"].gt(p.min_auc),
            }
        )
        if p.rule == "any":
            on_breath = passed.any(axis=1)
        elif p.rule == "all":
            on_breath = passed.all(axis=1)
        else:
            on_breath = passed[p.rule]
        metrics = metrics.join(passed.add_prefix("pass_")).assign(on_breath=on_breath)
        kept = [str(c) for c in fs.X.columns[on_breath.reindex(fs.X.columns).fillna(False)]]
        if p.action == "filter" and not kept:
            raise PreprocessError(
                "features.room_air: no feature passes as coming from breath." + missing_note
            )
        if ctx.shareable_dir is not None:
            metrics.reset_index().to_csv(ctx.shareable_dir / "room_air.csv", index=False)
        quantities: dict[str, Any] = {
            **{k.replace("_", " "): v for k, v in info.items()},
            "features": len(metrics),
            f"not assessable (fewer than {p.min_pairs} complete pairs)": few,
            "of these with enough values in breath, too few in room air": breath_only,
            f"exceed room air + {p.k_sd:g} SD in >= {p.min_share:.0%} of pairs": int(
                passed["exceeds"].sum()
            ),
            f"paired t-test breath > room air, BH FDR {p.fdr:g}": int(passed["paired_test"].sum()),
            f"AUC breath vs room air > {p.min_auc:g}": int(passed["auc"].sum()),
            f"on breath (rule: {p.rule})": len(kept),
            "action": p.action,
        }
        notes = (
            "Criteria after Arulvasan et al. 2024 (section 2.4): breath above room air by k "
            "standard deviations (of the feature in all room-air samples) in a share of the "
            "pairs; a significant increase (one-sided paired t-test, Benjamini-Hochberg); AUC "
            f"of breath against room air. Differences from the source: {SOURCE_DIFFERENCES}. "
            "Every feature is judged on its complete pairs (a value in breath and in room "
            "air). Breath = study samples averaged per occasion. Room air is never subtracted: "
            "the inhaled share that reappears in breath differs per compound." + missing_note
        )
        table = Table(
            ctx.node_id,
            title,
            pd.DataFrame({"quantity": list(quantities), "value": list(quantities.values())}),
            notes,
            self.citations,
            {
                "kind": "room_air",
                "pairs": info["pairs"],
                "on_breath": len(kept),
                "rows": [
                    {"quantity": k, "value": v if isinstance(v, str) else float(v)}
                    for k, v in quantities.items()
                ],
            },
        )
        ctx.log.info(
            "room air: %d pairs, %d of %d features on breath (%s)",
            info["pairs"],
            len(kept),
            len(metrics),
            p.action,
        )
        if few:
            ctx.log.warning(
                "room air: %d of %d features not assessable (fewer than %d complete pairs), %d "
                "of them with too few values in room air only",
                few,
                len(metrics),
                p.min_pairs,
                breath_only,
            )
        info_frame = fs.info.assign(on_breath=on_breath.reindex(fs.info.index))
        if p.action == "flag":
            out = fs.with_X(fs.X, "features.room_air: flagged", info_frame, keep_background=True)
        else:
            out = fs.with_X(
                fs.X[kept],
                f"features.room_air: {len(metrics)} -> {len(kept)} on breath ({p.rule})",
                info_frame,
                keep_background=True,
                fitted={ctx.node_id: {"step": self.name, "columns": kept}},
            )
        return {"features": out, "table": table}
