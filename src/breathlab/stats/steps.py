"""Statistics catalogue steps of M6 part C (DESIGN §5.5): PERMANOVA with PERMDISP,
comparisons across three or more cohorts, linear mixed models per feature.

All descriptive: they look at the labels, and their tables never feed a model.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field
from scipy import stats
from sklearn.preprocessing import StandardScaler

from breathlab.config.models import within_person
from breathlab.ml.data import CohortData, DatasetError, ModelData, build_cohort_data
from breathlab.ml.models import LogTransformer
from breathlab.ml.steps import AnalysisError, default_characteristics, within_subject_varying
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import (
    LEVEL,
    Basis,
    Step,
    StepContext,
    StepParams,
    backed,
)
from breathlab.pipeline.types import (
    Dataset,
    FeatureMatrix,
    Labels,
    MeasurementTable,
    Scope,
    Stage,
    StatTable,
)
from breathlab.references import Evidence, cite
from breathlab.report.summary import sides
from breathlab.results import Table, json_number
from breathlab.stats import adjusted as adj
from breathlab.stats import mixed
from breathlab.stats import multivariate as mv
from breathlab.stats import tests as st
from breathlab.stats.params import ScreenParams


class PermanovaParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "n_permutations": backed(Evidence("vegan", claim="999 permutations as the default")),
    }
    distance: str = Field(
        "euclidean",
        pattern="^(euclidean|braycurtis)$",
        description="euclidean: on log-transformed, standardised features (as describe.pca); "
        "braycurtis: on the raw non-negative values (relative composition)",
    )
    log: bool = Field(
        True,
        description="log(x + eps) before standardising (euclidean only); skipped with a note "
        "when the features contain negative values",
    )
    n_permutations: int = Field(mv.N_PERMUTATIONS, ge=99, description="Label permutations")


def _person_level(data: ModelData) -> tuple[pd.DataFrame, np.ndarray, np.ndarray | None]:
    """Rows averaged per person (independent) or per person and group (paired); for a
    paired design also the person of every row (permutation blocks)."""
    if not within_person(data.design):
        X, y = st.per_subject(data.X, data.y, data.groups)
        return X, y.to_numpy(), None
    X = data.X.groupby([data.groups.to_numpy(), data.y.to_numpy()]).mean()
    return X, X.index.get_level_values(1).to_numpy(), X.index.get_level_values(0).to_numpy()


@register_step("describe.permanova")
class DescribePermanova(Step):
    """PERMANOVA (do the groups differ in their overall feature profile?) with PERMDISP
    (do they differ in spread?), one row per person (descriptive)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"data": Dataset}
    outputs = {"table": StatTable}
    Params = PermanovaParams
    evidence = (
        "anderson2001",
        "anderson2006",
        "anderson2013",
        "phipson2010",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: PermanovaParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        title = f"PERMANOVA: {data.contrast}"
        X, y, blocks = _person_level(data)
        values = X.to_numpy(dtype=float)
        notes = []
        if p.distance == "braycurtis":
            if (values < 0).any() or (values.sum(axis=1) <= 0).any():
                note = "Not computed: Bray-Curtis needs non-negative values and no all-zero row."
                return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
            transform = "Bray-Curtis distance on the raw values"
        else:
            log = p.log and not (values < 0).any()
            if log:
                values = LogTransformer().fit(values).transform(values)
            values = StandardScaler().fit_transform(values)
            transform = "Euclidean distance on " + (
                "log(x + eps), standardised features" if log else "standardised features"
            )
            if p.log and not log:
                notes.append("log skipped: the features contain negative values.")
        D = mv.distance_matrix(values, p.distance)
        rng = np.random.default_rng(ctx.seed % (2**32))
        if blocks is None:
            shuffle, unit = rng.permutation, f"one row per person ({len(y)})"
        else:
            shuffle = mv.within_blocks(blocks, rng)
            unit = (
                f"one row per person and group ({len(y)} rows, "
                f"{len(np.unique(blocks))} persons); labels permuted within each person"
            )
        ctx.progress(0.1, "PERMANOVA")
        result = mv.permanova(D, y, p.n_permutations, shuffle)
        case, control = sides(ctx.config, data.contrast)
        rows = [
            {
                "test": "PERMANOVA (location)",
                "statistic": "pseudo-F",
                "value": result["pseudo_f"],
                "r2": result["r2"],
                "p": result["p"],
            }
        ]
        facts: dict[str, Any] = {
            "kind": "permanova",
            "contrast": data.contrast,
            "distance": p.distance,
            "pseudo_f": json_number(result["pseudo_f"]),
            "r2": json_number(result["r2"]),
            "p": json_number(result["p"]),
            "n_permutations": p.n_permutations,
        }
        if blocks is None:
            ctx.progress(0.6, "PERMDISP")
            disp = mv.permdisp(D, y, p.n_permutations, rng)
            spread = disp["mean_distance"]
            rows.append(
                {
                    "test": "PERMDISP (spread)",
                    "statistic": "F",
                    "value": disp["f"],
                    "r2": np.nan,
                    "p": disp["p"],
                    f"mean distance to centroid, {case}": spread.get("1"),
                    f"mean distance to centroid, {control}": spread.get("0"),
                }
            )
            facts.update(dispersion_f=json_number(disp["f"]), dispersion_p=json_number(disp["p"]))
        else:
            notes.append(
                "PERMDISP not computed: its permutation of residuals assumes independent rows."
            )
        notes = [
            f"{transform}; {unit}; {p.n_permutations} permutations, p = (1 + #(F* >= F)) / "
            f"(1 + {p.n_permutations}). R2 = share of the total sum of squared distances "
            "between the groups. Read both rows together: PERMANOVA reacts to a different "
            "spread as well as to a shift, above all with unequal group sizes; a clear "
            "PERMDISP difference means the groups differ (at least) in spread. Descriptive, "
            "never used by the model.",
            *notes,
        ]
        ctx.log.info(
            "PERMANOVA %s: pseudo-F %.3g, R2 %.3f, p %.3g",
            data.contrast,
            result["pseudo_f"],
            result["r2"],
            result["p"],
        )
        return {
            "table": Table(
                ctx.node_id, title, pd.DataFrame(rows), " ".join(notes), self.citations, facts
            )
        }


# --- three or more cohorts of one research question -----------------------------------------
class CohortsParams(StepParams):
    question: str | None = Field(
        None, description="Research question whose cohorts are compared (needed with several)"
    )
    cohorts: list[str] | None = Field(
        None, description="Cohorts to compare (at least two); default: all of the question"
    )


def _cohort_data(inputs: dict[str, Any], p: CohortsParams) -> CohortData:
    cohorts = inputs["cohorts"]
    if not hasattr(cohorts, "assignments"):
        raise AnalysisError("needs the output of cohort.assign")
    try:
        return build_cohort_data(inputs["features"], cohorts, p.question, p.cohorts)
    except DatasetError as exc:
        raise AnalysisError(str(exc)) from None


def _not_independent(ctx: StepContext, title: str, data: CohortData) -> dict[str, Any] | None:
    shared = data.persons_in_several_cohorts()
    if not shared:
        return None
    note = (
        f"Not computed: {shared} person(s) belong to several of these cohorts (repeated "
        "measures); the tests assume independent groups."
    )
    return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}


def _sizes(data: CohortData) -> str:
    persons = data.groups.groupby(data.cohort).nunique()
    return ", ".join(f"{name} {n}" for name, n in persons.items())


@register_step("describe.cohorts")
class DescribeCohorts(Step):
    """Characteristics of two or more cohorts of one research question per person
    (median [IQR] / counts, Kruskal-Wallis / chi-squared)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"table": StatTable}
    Params = CohortsParams
    evidence = ("kruskal1952",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: CohortsParams = self.params  # type: ignore[assignment]
        data = _cohort_data(inputs, p)
        title = f"Characteristics: cohorts of {data.question}"
        stop = _not_independent(ctx, title, data)
        if stop:
            return stop
        columns = default_characteristics(data.rows, ctx.config)
        varying = within_subject_varying(data.rows, data.groups, columns)
        columns = [c for c in columns if c not in varying]
        names = sorted(data.cohort.unique())
        if columns:
            frame, labels = st.per_subject(data.rows[columns], data.cohort, data.groups)
            table = st.compare_cohorts(frame, labels, names)
        else:
            table = pd.DataFrame(columns=["variable", "level", *names, "test", "p"])
        notes = (
            f"One row per person ({_sizes(data)}); p-values descriptive and unadjusted; a "
            "small p says that at least one cohort differs, not which one. Chi-squared only "
            "where Cochran's rule holds (Cochran 1954)."
        )
        if not columns:
            notes = "No subject characteristics available (e.g. from a label table). " + notes
        return {"table": Table(ctx.node_id, title, table, notes, self.citations)}


class KruskalParams(CohortsParams, ScreenParams):
    pass


@register_step("explain.kruskal")
class ExplainKruskal(Step):
    """Per-feature Kruskal-Wallis test across the cohorts of one research question, with
    Dunn's pairwise test for the features that pass the multiple-testing level
    (descriptive)."""

    stage = Stage.EXPLAIN
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"table": StatTable, "pairs": StatTable}
    Params = KruskalParams
    evidence = (
        "kruskal1952",
        "tomczak2014",
        "dunn1964",
        "holm1979",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: KruskalParams = self.params  # type: ignore[assignment]
        data = _cohort_data(inputs, p)
        title = f"Kruskal-Wallis screen: cohorts of {data.question}"
        stop = _not_independent(ctx, title, data)
        if stop:
            return {**stop, "pairs": None}
        X, labels = st.per_subject(data.X, data.cohort, data.groups)
        screen = st.kruskal_screen(X, labels, p.alpha, p.correction)
        if ctx.shareable_dir is not None:
            screen.to_csv(ctx.shareable_dir / "kruskal.csv", index=False)
        hits = screen.loc[screen["significant"], "feature"].tolist()
        pairs = []
        for i, feature in enumerate(hits):
            ctx.progress(i / max(len(hits), 1), "Dunn's test")
            frame = st.dunn_pairs(X[feature].to_numpy(dtype=float), labels.to_numpy())
            frame.insert(0, "feature", feature)
            pairs.append(frame)
        pair_table = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame()
        level = "FDR" if p.correction in ("bh", "by") else "FWER"
        dropped = (
            f" ({data.dropped_features} with missing values left out)"
            if data.dropped_features
            else ""
        )
        notes = (
            f"One row per person ({_sizes(data)}); {len(screen)} features{dropped}; "
            f"{len(hits)} below {level} {p.alpha} (q = p adjusted over the features). "
            "epsilon2 = H / (N - 1), share of rank variance between the cohorts. Descriptive "
            "only - never used to select features for a model."
        )
        pair_notes = (
            "Dunn's test on the joint ranks for every pair of cohorts, only for the features "
            f"with q < {p.alpha} (a two-stage procedure: the screen first, then the pairs); "
            "p_holm = Holm-adjusted over the pairs of one feature. z > 0: higher in group_a."
        )
        facts = {
            "kind": "kruskal",
            "question": data.question,
            "cohorts": sorted(labels.unique()),
            "features": len(screen),
            "significant": len(hits),
        }
        return {
            "table": Table(
                ctx.node_id, title, screen.head(p.show), notes, self.citations[:2], facts
            ),
            "pairs": Table(
                ctx.node_id,
                f"Dunn's pairwise test: cohorts of {data.question}",
                pair_table,
                pair_notes,
                self.citations[2:],
            ),
        }


# --- repeated measurements ----------------------------------------------------------------
class MixedParams(ScreenParams):
    log: bool = Field(
        True,
        description="log(x + eps) before fitting (effects become ratios of geometric means); "
        "skipped with a note when the features contain negative values",
    )


@register_step("explain.mixed")
class ExplainMixed(Step):
    """Per-feature linear mixed model on all measurements with a random intercept per
    person (replicates, paired, crossover, time courses); t / F tests with Satterthwaite
    degrees of freedom (descriptive)."""

    stage = Stage.EXPLAIN
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    # 2: crossover with the period as fixed effect (M15 part C); 3: own REML fit,
    # Satterthwaite t instead of Wald z, group x time for the repeated design (M16 part A);
    # 4: values centred before the fit (0.3.0)
    version = "4"
    requires = frozenset({"labels"})
    inputs = {"data": Dataset}
    outputs = {"table": StatTable}
    Params = MixedParams
    evidence = (
        "laird1982",
        "kuznetsova2017",
        "satterthwaite1946",
        "luke2017",
        "benjamini1995",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: MixedParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        title = f"Mixed models: {data.contrast}"
        if data.design == "repeated":
            return _time_course(self, data, p, ctx, title)
        extra, period_note = None, ""
        if data.design == "crossover":  # dev log M15 part C: period as fixed effect
            field = _design_field(ctx.config, data.contrast)
            if field is None or field not in data.rows or data.rows[field].isna().any():
                note = (
                    f"Not computed: the feature rows carry no period ('{field}'); aggregate "
                    "replicates with the period field in 'by'."
                )
                return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
            extra = mixed.period_columns(data.rows[field].to_numpy())
            period_note = (
                f" + period ({data.rows[field].nunique()} periods, field '{field}'; Hills & "
                "Armitage 1979)"
            )
        per_person = data.groups.value_counts()
        if per_person.max() < 2:
            note = (
                "Not computed: every person has one row, so there is no repeated measurement "
                "to model; explain.univariate gives the same comparison."
            )
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        X, log = _log_values(data, p)
        screen = mixed.mixed_screen(
            X,
            data.y.to_numpy(),
            data.groups.to_numpy(),
            p.alpha,
            p.correction,
            progress=lambda f: ctx.progress(f, "mixed models"),
            extra=extra,
        )
        if log:
            screen.insert(2, "ratio", np.exp(screen["effect"]))
        if ctx.shareable_dir is not None:
            screen.to_csv(ctx.shareable_dir / "mixed.csv", index=False)
        case, control = sides(ctx.config, data.contrast)
        hits = int(screen["significant"].sum())
        failed = int((~screen["converged"]).sum())
        level = "FDR" if p.correction in ("bh", "by") else "FWER"
        scale = (
            f"log(x + eps) values; effect = difference of logs, ratio = exp(effect) = "
            f"geometric-mean ratio {case} / {control}"
            if log
            else f"values as given; effect = {case} minus {control}"
        )
        design = {
            "paired": "both groups within a person (paired)",
            "crossover": "conditions within a person in periods (crossover); the condition "
            "effect is adjusted for the period, carryover is not modelled (Freeman 1989)",
        }.get(data.design, "groups between persons")
        notes = (
            f"value ~ group{period_note} + (1 | person), REML, {len(data.X)} rows of "
            f"{data.groups.nunique()} persons ({design}); {scale}. person_share = share of "
            "variance between persons. p from the t-test with Satterthwaite degrees of "
            "freedom (df; Kuznetsova et al. 2017 - the Wald z-test is too liberal with few "
            f"persons, Luke 2017), q adjusted over the features; {hits} below {level} "
            f"{p.alpha}."
            + (f" {failed} fit(s) did not converge (converged = False)." if failed else "")
            + (" log skipped: the features contain negative values." if p.log and not log else "")
            + " Descriptive only - never used to select features for the model."
        )
        facts = {
            "kind": "mixed",
            "contrast": data.contrast,
            "features": len(screen),
            "significant": hits,
            "not_converged": failed,
        }
        cited = self.citations
        if data.design == "crossover":
            cited = (*cited, cite("hills1979"), cite("freeman1989"))
        return {"table": Table(ctx.node_id, title, screen.head(p.show), notes, cited, facts)}


class WithinParams(ScreenParams):
    contrast: str = Field(description="Comparison (paired or crossover design)")


@register_step("explain.within")
class ExplainWithin(Step):
    """Per-feature comparison of conditions within the same persons: Wilcoxon
    signed-rank test (two conditions) or Friedman test (three or more) on complete
    blocks (descriptive)."""

    version = "2"  # exact ranks for the interval of the shift (0.3.0)
    stage = Stage.EXPLAIN
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"table": StatTable}
    Params = WithinParams
    outcomes = frozenset({"binary", "multiclass"})
    designs = frozenset({"paired", "crossover"})
    design_note = "it compares conditions within the same persons"
    evidence = (
        "wilcoxon1945",
        "kerby2014",
        "hodges1963",
        "friedman1937",
        "kendall1939",
        "benjamini1995",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        from breathlab.stats.data import comparison_data

        p: WithinParams = self.params  # type: ignore[assignment]
        try:
            data = comparison_data(inputs["features"], inputs["cohorts"], p.contrast)
        except DatasetError as exc:
            raise AnalysisError(str(exc)) from None
        title = f"Within-person screen: {p.contrast}"
        if data.design not in self.designs or data.outcome not in self.outcomes:
            note = (
                f"Not computed: comparison '{p.contrast}' is {data.design} with outcome "
                f"{data.outcome}; this screen compares conditions within the same persons."
            )
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        definition = inputs["cohorts"].definitions[p.contrast]
        conditions = list(definition.sides())
        blocks, kept, left_out = st.complete_blocks(data.X, data.label, data.groups, conditions)
        if kept < 2:
            note = f"Not computed: {kept} person(s) with every condition."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        screen = st.within_screen(blocks, p.alpha, p.correction)
        if ctx.shareable_dir is not None:
            screen.to_csv(ctx.shareable_dir / "within.csv", index=False)
        hits = int(screen["significant"].sum())
        level = "FDR" if p.correction in ("bh", "by") else "FWER"
        if len(conditions) == 2:
            case, control = sides(ctx.config, p.contrast)
            test = (
                f"Wilcoxon signed-rank test of the within-person differences {case} minus "
                f"{control} (median_diff); hl_shift = Hodges-Lehmann estimate of the shift "
                "(median of the Walsh averages) with its signed-rank 95% interval; "
                "r_rank_biserial = (R+ - R-) / (R+ + R-), from -1 to 1 (Kerby 2014)"
            )
        else:
            test = (
                f"Friedman test across the {len(conditions)} conditions; kendall_w = "
                "chi2 / (n (k - 1)), from 0 (no consistent order) to 1; median:<condition> "
                "per condition"
            )
        notes = (
            f"Complete blocks: {kept} persons with every condition (mean of their "
            f"replicates per condition), {left_out} without every condition left out; "
            f"{test}; q adjusted over the features; {hits} below {level} {p.alpha}."
            + (
                " The period of the crossover is not in this test; explain.mixed adjusts for it."
                if data.design == "crossover"
                else ""
            )
            + (
                f" {data.dropped_features} features with missing values left out."
                if data.dropped_features
                else ""
            )
            + " Descriptive only - never used to select features for the model."
        )
        facts = {
            "kind": "within",
            "contrast": p.contrast,
            "conditions": len(conditions),
            "persons": kept,
            "features": len(screen),
            "significant": hits,
        }
        return {
            "table": Table(ctx.node_id, title, screen.head(p.show), notes, self.citations, facts)
        }


class AdjustedParams(ScreenParams):
    covariates: list[str] = Field(
        min_length=1,
        description="Fields the group difference is adjusted for (e.g. age, sex, smoking, "
        "device_id); no default - which ones matter is a decision of the study",
    )
    log: bool = Field(True, description="log(x + eps) before fitting (as explain.mixed)")
    moderate: bool = Field(
        True,
        description="Moderated t-statistics: shrink the feature variances towards a common "
        "prior (empirical Bayes, Smyth 2004)",
    )


def _without_variance(flat: int, features: int, moderated: bool) -> str:
    """Note on features without residual variance (constant ones)."""
    if not flat:
        return ""
    text = f" {flat} of {features} features have no variance left (e.g. constant)."
    if moderated and 2 * flat > features:
        text += (
            " That is more than half: the common prior rests on them and the moderated"
            " p-values are unreliable; remove such features first."
        )
    return text


@register_step("explain.adjusted")
class ExplainAdjusted(Step):
    """Per-feature linear model value ~ group + covariates on one row per person, with
    moderated t-statistics (descriptive)."""

    version = "2"  # features without variance stay in the prior (0.3.0)
    stage = Stage.EXPLAIN
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"data": Dataset}
    outputs = {"table": StatTable}
    Params = AdjustedParams
    designs = frozenset({"independent", "repeated"})
    design_note = "person-level covariates need one row per person and group"
    evidence = ("smyth2004", "ritchie2015", "nygaard2016")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: AdjustedParams = self.params  # type: ignore[assignment]
        data: ModelData = inputs["data"]
        title = f"Adjusted screen: {data.contrast} (adjusted for {', '.join(p.covariates)})"
        missing = [c for c in p.covariates if c not in data.rows.columns]
        if missing:
            raise AnalysisError(f"unknown covariate(s): {', '.join(missing)}")
        X, logged = _log_values(data, MixedParams(log=p.log))
        X, y = st.per_subject(X, data.y, data.groups)
        covariates, _ = st.per_subject(data.rows[p.covariates], data.y, data.groups)
        complete = covariates.notna().all(axis=1)
        left_out = int((~complete).sum())
        X, y, covariates = X[complete], y[complete], covariates[complete]
        constant = [c for c in p.covariates if covariates[c].nunique() < 2]
        covariates = covariates.drop(columns=constant)
        try:
            screen, info = adj.adjusted_screen(X, y, covariates, p.moderate, p.alpha, p.correction)
        except ValueError as exc:
            raise AnalysisError(str(exc)) from None
        if logged:
            screen.insert(2, "ratio", np.exp(screen["effect"]))
        if ctx.shareable_dir is not None:
            screen.to_csv(ctx.shareable_dir / "adjusted.csv", index=False)
        case, control = sides(ctx.config, data.contrast)
        hits = int(screen["significant"].sum())
        level = "FDR" if p.correction in ("bh", "by") else "FWER"
        if not p.moderate:
            variance = f"ordinary t-test of the coefficient (df = {info['residual_df']})"
        elif np.isinf(info["prior_df"]):
            variance = (
                "moderated t: the feature variances vary no more than sampling explains, so "
                "the common variance is used (prior df infinite)"
            )
        else:
            variance = (
                f"moderated t (Smyth 2004): variances shrunk towards a common prior with "
                f"{info['prior_df']:.1f} degrees of freedom, t with "
                f"{info['residual_df'] + info['prior_df']:.1f} df"
            )
        notes = (
            f"value ~ group + {' + '.join(info['terms'][1:]) or '(no covariate left)'} on "
            f"one row per person ({info['persons']}; replicates and occasions averaged); "
            + (
                f"log(x + eps), effect = difference of logs, ratio = geometric-mean ratio "
                f"{case} / {control} at equal covariates; "
                if logged
                else f"effect = {case} minus {control} at equal covariates; "
            )
            + f"{variance}; q adjusted over the features; {hits} below {level} {p.alpha}."
            + (f" {left_out} person(s) with a missing covariate left out." if left_out else "")
            + (f" Constant covariate(s) left out: {', '.join(constant)}." if constant else "")
            + _without_variance(info["without_variance"], len(screen), p.moderate)
            + " Categorical covariates enter as indicators of all but their first level."
            " Descriptive only - never used to select features for the model."
        )
        facts = {
            "kind": "adjusted",
            "contrast": data.contrast,
            "covariates": [c for c in p.covariates if c not in constant],
            "features": len(screen),
            "significant": hits,
            "persons": info["persons"],
            "prior_df": json_number(info["prior_df"]),
            "prior_df_infinite": bool(np.isinf(info["prior_df"])),
        }
        return {
            "table": Table(ctx.node_id, title, screen.head(p.show), notes, self.citations, facts)
        }


class BalanceParams(StepParams):
    fields: list[str] = Field(
        min_length=1,
        description="Measurement fields or covariates to check (e.g. site, batch, operator)",
    )
    contrast: str | None = Field(None, description="One comparison (default: every one)")


@register_step("qc.balance")
class QcBalance(Step):
    """Balance of the compared groups over fields such as site, batch or device: counts,
    Cramér's V, a test and the confounding flags (descriptive)."""

    stage = Stage.DESCRIBE
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"cohorts": Labels, "measurements": MeasurementTable}
    outputs = {"table": StatTable}
    Params = BalanceParams
    outcomes = frozenset({"binary", "multiclass"})
    evidence = ("nygaard2016", "cramer1946")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        from breathlab.stats.balance import balance_note, balance_rows

        p: BalanceParams = self.params  # type: ignore[assignment]
        cohorts, table = inputs["cohorts"], inputs["measurements"].table
        names = [p.contrast] if p.contrast else list(cohorts.contrasts)
        unknown = [f for f in p.fields if f not in table.columns]
        if unknown:
            raise AnalysisError(f"unknown field(s): {', '.join(unknown)}")
        rows, notes = [], []
        for name in names:
            if name not in cohorts.contrasts:
                raise AnalysisError(f"unknown comparison '{name}'")
            definition = cohorts.definitions[name]
            if definition.outcome == "continuous":
                continue
            within = within_person(definition.design)
            found = balance_rows(cohorts.contrasts[name], table, p.fields, within)
            rows += [{"comparison": name, **r} for r in found]
            if found and balance_note(found, within) not in notes:
                notes.append(balance_note(found, within))
        frame = pd.DataFrame(rows)
        facts = {
            "kind": "balance",
            "fields": p.fields,
            "fully_confounded": sorted({r["field"] for r in rows if r["fully_confounded"]}),
        }
        note = " ".join(notes) or "No field with two or more levels among the compared groups."
        title = "Balance of the groups: " + ", ".join(p.fields)
        return {"table": Table(ctx.node_id, title, frame, note, self.citations, facts)}


class CorrelationParams(ScreenParams):
    basis: ClassVar[dict[str, Basis]] = {"level": LEVEL}
    contrast: str = Field(description="Comparison with a continuous outcome")
    covariates: list[str] = Field(
        default_factory=list,
        description="Fields for the partial correlation (optional; no default)",
    )
    level: float = Field(0.95, gt=0.5, lt=1, description="Confidence level of the intervals")


@register_step("explain.correlation")
class ExplainCorrelation(Step):
    """Per-feature Spearman correlation with a continuous outcome (and the partial
    correlation adjusted for covariates), one row per person (descriptive)."""

    stage = Stage.EXPLAIN
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    requires = frozenset({"labels"})
    inputs = {"features": FeatureMatrix, "cohorts": Labels}
    outputs = {"table": StatTable}
    Params = CorrelationParams
    outcomes = frozenset({"continuous"})
    designs = frozenset({"independent", "repeated"})
    design_note = "it correlates one value per person"
    evidence = (
        "spearman1904",
        "bonett2000",
        "kim2015",
        "benjamini1995",
    )

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        from breathlab.stats.adjusted import design_matrix
        from breathlab.stats.data import comparison_data

        p: CorrelationParams = self.params  # type: ignore[assignment]
        try:
            data = comparison_data(inputs["features"], inputs["cohorts"], p.contrast)
        except DatasetError as exc:
            raise AnalysisError(str(exc)) from None
        title = f"Correlation with {p.contrast}"
        if data.outcome != "continuous":
            note = f"Not computed: comparison '{p.contrast}' has no continuous outcome."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        missing = [c for c in p.covariates if c not in data.rows.columns]
        if missing:
            raise AnalysisError(f"unknown covariate(s): {', '.join(missing)}")
        groups = data.groups
        X = data.X.groupby(groups.to_numpy()).mean()
        value = data.label.astype(float).groupby(groups.to_numpy()).mean()
        design, left_out = None, 0
        if p.covariates:
            covariates = data.rows[p.covariates].groupby(groups.to_numpy()).first()
            numeric = [c for c in p.covariates if pd.api.types.is_numeric_dtype(data.rows[c])]
            if numeric:
                covariates[numeric] = data.rows[numeric].groupby(groups.to_numpy()).mean()
            complete = covariates.notna().all(axis=1)
            left_out = int((~complete).sum())
            X, value, covariates = X[complete], value[complete], covariates[complete]
            ranked = covariates.apply(
                lambda c: (
                    pd.Series(stats.rankdata(c), index=c.index)
                    if pd.api.types.is_numeric_dtype(c)
                    else c
                )
            )
            design, _names = design_matrix(pd.Series(np.zeros(len(value))), ranked)
            design = np.delete(design, 1, axis=1)  # no group column
        if len(value) < 4:
            note = f"Not computed: {len(value)} person(s) with a value."
            return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
        screen = st.correlation_screen(X, value, design, p.alpha, p.correction, p.level)
        if ctx.shareable_dir is not None:
            screen.to_csv(ctx.shareable_dir / "correlation.csv", index=False)
        hits = int(screen["significant"].sum())
        level = "FDR" if p.correction in ("bh", "by") else "FWER"
        notes = (
            f"Spearman's rho of every feature with '{data_value(inputs, p.contrast)}' on one "
            f"row per person ({len(value)}; features and value averaged over replicates and "
            f"occasions, so the correlation is between persons); rho_low / rho_high: "
            f"{100 * p.level:.0f}% Fisher-z interval with Bonett & Wright's variance; q "
            f"adjusted over the features; {hits} below {level} {p.alpha}."
            + (
                f" partial_rho: correlation of the ranks after removing "
                f"{', '.join(p.covariates)} (ranks of numeric covariates, indicators of "
                f"categorical ones), t-test on n - 2 - k df, q_partial its own family."
                if p.covariates
                else ""
            )
            + (f" {left_out} person(s) with a missing covariate left out." if left_out else "")
            + (
                f" {data.dropped_features} features with missing values left out."
                if data.dropped_features
                else ""
            )
            + " Descriptive only - never used to select features for a model."
        )
        facts = {
            "kind": "correlation",
            "contrast": p.contrast,
            "persons": len(value),
            "features": len(screen),
            "significant": hits,
            "covariates": p.covariates,
        }
        return {
            "table": Table(ctx.node_id, title, screen.head(p.show), notes, self.citations, facts)
        }


def data_value(inputs: dict[str, Any], contrast: str) -> str:
    return str(inputs["cohorts"].definitions[contrast].value)


def _log_values(data: ModelData, p: MixedParams) -> tuple[pd.DataFrame, bool]:
    values = data.X.to_numpy(dtype=float)
    log = p.log and not (values < 0).any()
    if not log:
        return data.X, False
    logged = LogTransformer().fit(values).transform(values)
    return pd.DataFrame(logged, index=data.X.index, columns=data.X.columns), True


def _time_course(
    self: ExplainMixed, data: ModelData, p: MixedParams, ctx: StepContext, title: str
) -> dict[str, Any]:
    """Repeated design: value ~ group x time + (1 | person) per feature (M16 part A)."""
    field = _design_field(ctx.config, data.contrast)
    if field is None or field not in data.rows or data.rows[field].isna().any():
        note = (
            f"Not computed: the feature rows carry no time point ('{field}'); aggregate "
            "replicates with the time field in 'by'."
        )
        return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
    time = data.rows[field].astype(str).to_numpy()
    levels = mixed.level_columns(time)[0]
    if len(levels) < 2:
        note = f"Not computed: '{field}' has one value only, so there is no time course."
        return {"table": Table(ctx.node_id, title, pd.DataFrame(), note)}
    X, log = _log_values(data, p)
    screen = mixed.time_screen(
        X,
        data.y.to_numpy(),
        time,
        data.groups.to_numpy(),
        p.alpha,
        p.correction,
        progress=lambda f: ctx.progress(f, "mixed models (time course)"),
    )
    if ctx.shareable_dir is not None:
        screen.to_csv(ctx.shareable_dir / "mixed_time.csv", index=False)
    case, control = sides(ctx.config, data.contrast)
    hits = int(screen["significant"].sum())
    failed = int((~screen["converged"].astype(bool)).sum())
    scale = (
        f"log(x + eps) values, diff = difference of logs {case} - {control}"
        if log
        else f"values as given, diff = {case} minus {control}"
    )
    notes = (
        f"value ~ group x time + (1 | person), time = '{field}' as a factor "
        f"({len(levels)} levels: {', '.join(levels)}), REML, {len(data.X)} rows of "
        f"{data.groups.nunique()} persons; {scale}. F, df1, df2, p, q: the group x time "
        "interaction - does the difference between the groups change over time? - with "
        "Satterthwaite denominator df (Kuznetsova et al. 2017). diff:<time>, p:<time>, "
        "q:<time>: the group difference at each time point; every column of p-values is "
        f"adjusted over the features on its own. {hits} interactions below "
        f"{'FDR' if p.correction in ('bh', 'by') else 'FWER'} {p.alpha}. The group main "
        "effect is not reported: with an interaction in the model it depends on the coding."
        + (f" {failed} fit(s) did not converge." if failed else "")
        + (" log skipped: the features contain negative values." if p.log and not log else "")
        + " Descriptive only - never used to select features for the model."
    )
    facts = {
        "kind": "mixed_time",
        "contrast": data.contrast,
        "features": len(screen),
        "significant": hits,
        "time_points": len(levels),
        "not_converged": failed,
    }
    return {"table": Table(ctx.node_id, title, screen.head(p.show), notes, self.citations, facts)}


def _design_field(config: Any, contrast: str) -> str | None:
    """The period / time field of a comparison (None: the design has none)."""
    for c in getattr(config, "contrasts", None) or []:
        if c.name == contrast:
            return c.design_field()
    return None
