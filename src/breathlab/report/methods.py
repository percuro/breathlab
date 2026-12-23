"""Methods text, references and the TRIPOD+AI checklist of a run (docs/CONCEPT.md §5.4).

Everything is built from what the run actually did: the compiled pipeline (steps with
their effective parameters and citations), the result summary and the manifest. The
text is a draft for the authors; items the run cannot know are marked "needs your
input" instead of being guessed.
"""

from __future__ import annotations

import re
from typing import Any

from breathlab.pipeline.types import Stage
from breathlab.references import cite, key_of, reference

FILLED, INPUT = "filled", "needs your input"


def _nodes(pipeline: Any) -> list[Any]:
    return [n for n in pipeline.walk() if n.cls is not None]


def _first(pipeline: Any, step: str) -> Any:
    return next((n for n in _nodes(pipeline) if n.step_name == step), None)


def _param(node: Any, name: str, default: Any = None) -> Any:
    return getattr(node.params, name, default) if node is not None and node.params else default


# --- references --------------------------------------------------------------------------
def citations(pipeline: Any, extra: tuple[str, ...] = ()) -> list[str]:
    """Every citation of the steps that ran, plus ``extra``, without duplicates."""
    found = [c for n in _nodes(pipeline) for c in getattr(n.cls, "citations", ())]
    return list(dict.fromkeys([*found, *extra]))


def bibtex(refs: list[str]) -> str:
    """The references as BibTeX ``@misc`` entries, one per source: the key and the DOI
    come from the reference register, the full reference stays in ``note`` (no fields are
    invented). A source the register does not know (a plugin's free text) gets the key
    first author + year."""
    entries: dict[str, str] = {}
    for ref in refs:
        key = key_of(ref)
        if key is not None:
            note, doi = cite(key), reference(key).doi
        else:
            author = re.match(r"\s*([A-Z][A-Za-z'\-]+)", ref)
            year = re.search(r"\b(1[89]\d\d|20\d\d)\b", ref)
            base = f"{author.group(1).lower() if author else 'ref'}{year.group(1) if year else ''}"
            key, suffix = base, 0
            while key in entries:
                suffix += 1
                key = f"{base}{chr(ord('a') + suffix - 1)}"
            note, doi = ref, ""
        if key in entries:
            continue
        fields = [f"  note = {{{note.replace('{', '').replace('}', '')}}}"]
        if doi:
            fields.append(f"  doi = {{{doi}}}")
        entries[key] = f"@misc{{{key},\n" + ",\n".join(fields) + "\n}"
    return "\n\n".join(entries.values()) + ("\n" if entries else "")


# --- methods paragraph -------------------------------------------------------------------
def _quality_methods(pipeline: Any) -> list[str]:
    """Sentences on QC, blank and room-air samples and on missing values (dev log M19)."""
    out = []
    ratio = _first(pipeline, "enose.ratio")
    if ratio is not None:
        out.append(
            "raw sensor values converted to G/G0 against each measurement's own reference ("
            + str(_param(ratio, "signal") or "ratios as read")
            + ")"
            + (
                "; resampled onto whole seconds by linear interpolation"
                if _param(ratio, "resample")
                else ""
            )
        )
    drift = _first(pipeline, "features.qc_drift")
    if drift is not None:
        out.append(
            "signal drift within each batch corrected from the QC samples (QC-RLSC, Dunn et "
            "al. 2011: LOESS of degree 1 or 2 over the injection order, degree and span by "
            "leave-one-out cross-validation, every value divided by the cubic-spline "
            "correction curve)"
            + (
                f", the first {_param(drift, 'skip_first')} QC injections of each batch left out"
                if _param(drift, "skip_first")
                else ""
            )
        )
    qc_filter = _first(pipeline, "features.qc_filter")
    if qc_filter is not None:
        rules = [
            text.format(v)
            for text, v in (
                ("RSD of the QC samples < {:g} %", _param(qc_filter, "rsd_max")),
                ("D-ratio < {:g} %", _param(qc_filter, "d_ratio_max")),
                ("detected in >= {:g} % of the QC samples", _param(qc_filter, "detection_min")),
                ("blank median < {:g} x study median", _param(qc_filter, "blank_ratio_max")),
            )
            if v is not None
        ]
        out.append(
            "features kept when " + ", ".join(rules) + " (Broadhurst et al. 2018; acceptance "
            "values from biofluid metabolomics, not validated for breath)"
        )
    if _first(pipeline, "qc.samples") is not None and qc_filter is None:
        out.append("precision of every feature in the QC samples (RSD, D-ratio, detection rate)")
    room = _first(pipeline, "features.room_air")
    if room is not None:
        out.append(
            "features compared with the paired room-air sample and "
            + ("kept" if _param(room, "action") == "filter" else "flagged")
            + f" as coming from breath when {_param(room, 'rule')} of three criteria passed "
            f"(above room air + {_param(room, 'k_sd'):g} SD in >= "
            f"{_param(room, 'min_share'):.0%} of pairs; one-sided paired t-test, "
            f"Benjamini-Hochberg {_param(room, 'fdr'):g}; AUC > {_param(room, 'min_auc'):g}; "
            "after Arulvasan et al. 2024), every feature on its complete pairs, at least "
            f"{_param(room, 'min_pairs')}; room air was not subtracted"
        )
    for cv in [n for n in _nodes(pipeline) if n.step_name == "model.nested_cv"]:
        if any(c.step_name == "model.impute_knn" for c in cv.children):
            out.append(
                "missing values (including values below the detection limit) imputed inside "
                "each training fold by k nearest neighbours on the correlated features "
                "(KNN-obs-sel, Do et al. 2018)"
            )
            break
    return out


def _gcms_methods(pipeline: Any) -> list[str]:
    """Sentences on the GC-MS steps present (dev log M20)."""
    parts = []
    if (align := _first(pipeline, "gcms.align")) is not None:
        parts.append(
            "retention times aligned to an external reference run by parametric time warping "
            f"of the total ion current (polynomial of degree {_param(align, 'order', 2)})"
        )
    crop = _first(pipeline, "gcms.crop")
    if crop is not None:
        bounds = [_param(crop, k) for k in ("rt_min", "rt_max", "mz_min", "mz_max")]
        shown = ["-" if b is None else f"{b:g}" for b in bounds]
        parts.append(
            f"retention time {shown[0]} to {shown[1]} s and m/z {shown[2]} to {shown[3]} kept "
            "(set a priori)"
        )
    binning = _first(pipeline, "gcms.bin")
    if binning is not None:
        parts.append(
            "points summed per scan into nominal-mass bins"
            if _param(binning, "mode", "nominal") == "nominal"
            else f"points summed per scan into m/z bins of {_param(binning, 'width'):g} Da"
        )
    baseline = _first(pipeline, "gcms.baseline")
    if baseline is not None:
        parts.append(
            "baseline of every ion trace by asymmetric least squares "
            f"(lambda {_param(baseline, 'lam'):g}, p {_param(baseline, 'p'):g}, "
            f"{_param(baseline, 'iterations', 10)} iterations)"
        )
    if _first(pipeline, "gcms.retention_index") is not None:
        parts.append("linear retention index from an alkane run (no extrapolation)")
    grid = _first(pipeline, "gcms.grid")
    if grid is not None:
        axis = "retention index" if _param(grid, "axis") == "ri" else "retention time (s)"
        parts.append(
            f"features as areas in a fixed grid of {axis} {_param(grid, 'start'):g} to "
            f"{_param(grid, 'end'):g} in steps of {_param(grid, 'width'):g} by m/z "
            f"{_param(grid, 'mz_min'):g} to {_param(grid, 'mz_max'):g}"
        )
    if _first(pipeline, "gcms.targeted") is not None:
        parts.append("features as areas in frozen windows of a position list")
    if _first(pipeline, "features.internal_standard") is not None:
        parts.append("areas divided by the internal standard of the same run")
    return parts


def _ims_methods(pipeline: Any) -> list[str]:
    """Sentences on the GC-IMS steps present (dev log M21)."""
    parts = []
    if (align := _first(pipeline, "ims.align")) is not None:
        parts.append(
            "retention times aligned to an external reference run by parametric time warping "
            f"(polynomial of degree {_param(align, 'order', 2)})"
        )
    if (rip := _first(pipeline, "ims.rip_relative")) is not None:
        parts.append(
            "drift time relative to the reactant ion peak, found in the first "
            f"{_param(rip, 'n_spectra', 1)} spectra of each run"
        )
    crop = _first(pipeline, "ims.crop")
    if crop is not None:
        shown = [
            "-" if (b := _param(crop, k)) is None else f"{b:g}"
            for k in ("rt_min", "rt_max", "dt_min", "dt_max")
        ]
        parts.append(
            f"retention time {shown[0]} to {shown[1]} s and drift time {shown[2]} to "
            f"{shown[3]} kept (set a priori)"
        )
    if (smooth := _first(pipeline, "ims.smooth")) is not None:
        parts.append(
            f"Savitzky-Golay smoothing ({_param(smooth, 'window')} points, order "
            f"{_param(smooth, 'order')}, {_param(smooth, 'direction', 'both')})"
        )
    if (grid := _first(pipeline, "ims.grid")) is not None:
        parts.append(
            f"features as volumes in a fixed grid of retention time {_param(grid, 'rt_start'):g} "
            f"to {_param(grid, 'rt_end'):g} s in steps of {_param(grid, 'rt_width'):g} by drift "
            f"time {_param(grid, 'dt_start'):g} to {_param(grid, 'dt_end'):g} in steps of "
            f"{_param(grid, 'dt_width'):g}"
        )
    if _first(pipeline, "ims.targeted") is not None:
        parts.append("features as volumes in frozen windows of a position list")
    return parts


def _decisions(config: Any) -> list[str]:
    """The decisions of the analysis plan and the warnings passed (dev log R4)."""
    out = []
    record = dict(getattr(config, "decisions", None) or {})
    if record:
        origin = {"proposal": "proposal of breathlab", "user": "own choice"}
        items = [
            f"{key} = {entry.value} ({origin[entry.by]})" for key, entry in sorted(record.items())
        ]
        out.append("Decisions of the analysis plan: " + "; ".join(items) + ".")
    accepted = dict(getattr(config, "accepted", None) or {})
    if accepted:
        out.append(
            "Warnings of the checks before the start that were passed, with the reason given: "
            + "; ".join(f"{key}: {reason}" for key, reason in sorted(accepted.items()))
            + "."
        )
    return out


def _asked_values(pipeline: Any, confirmed: set[str] | None = None) -> str:
    """The values of this run that no published source gives (the evidence rule, DESIGN
    §9 R1): choices of breathlab, each with whether
    the settings of this analysis state it or the step's default was left in place."""
    values = pipeline.asked_values() if hasattr(pipeline, "asked_values") else []
    if not values:
        return ""
    items = []
    for value in values:
        shown = "the step's grid" if value.param == "grid" and value.value is None else value.value
        confirmed_here = value.confirmed or f"value:{value.node}.{value.param}" in (confirmed or ())
        state = "set for this analysis" if confirmed_here else "default, not confirmed"
        items.append(f"{value.node}.{value.param} = {shown} (choice of breathlab; {state})")
    return (
        "Values that no published source gives (they are choices of the analyst and "
        "should be reported as such): " + "; ".join(items) + "."
    )


def added_later_text(extends: dict[str, Any] | None) -> str:
    """The sentence for models added to a finished run (dev log R12)."""
    if not extends or not extends.get("added"):
        return ""
    return (
        "Added after the results of run "
        + str(extends.get("run"))
        + " were available, not pre-specified (exploratory): "
        + ", ".join(extends["added"])
        + ". They were fitted on the same outer folds as the primary model, which is "
        "unchanged."
    )


def methods_text(
    pipeline: Any, summary: dict[str, Any], manifest: dict[str, Any], config: Any = None
) -> list[str]:
    """A draft methods section in plain English, one paragraph per topic."""
    paragraphs = []
    for entry in summary.get("comparisons", []):
        persons, rows = entry.get("persons") or {}, entry.get("measurements") or {}
        if persons.get("case") is not None:
            paragraphs.append(
                f"Comparison {entry['contrast']}: {entry['case']} ({persons['case']} persons, "
                f"{rows.get('case')} measurements) against {entry['control']} "
                f"({persons['control']} persons, {rows.get('control')} measurements)."
            )
    steps = [
        n.label or n.step_name
        for n in _nodes(pipeline)
        if n.stage in (Stage.PREPROCESS, Stage.FILTER)
    ]
    if steps:
        paragraphs.append("Processing before the model: " + ", ".join(steps) + ".")
    gc_ims = _ims_methods(pipeline)
    if gc_ims:
        paragraphs.append(
            "GC-IMS raw data, each run on its own (nothing fitted over samples): "
            + "; ".join(gc_ims)
            + "."
        )
    gc = _gcms_methods(pipeline)
    if gc:
        paragraphs.append(
            "GC-MS raw data, each run on its own (nothing fitted over samples): "
            + "; ".join(gc)
            + "."
        )
    quality = _quality_methods(pipeline)
    if quality:
        paragraphs.append(
            "Reference samples and quality control (no labels used): " + "; ".join(quality) + "."
        )
    cv = _first(pipeline, "model.nested_cv")
    if cv is not None:
        chain = " -> ".join(c.step_name for c in cv.children) or "model"
        grouping = (
            "grouped by person, so all measurements of a person were in the same fold"
            if _param(cv, "grouping") == "subject"
            else "not grouped (one measurement per person)"
        )
        paragraphs.append(
            f"The model ({chain}) was evaluated in nested cross-validation: "
            f"{_param(cv, 'outer_k')}-fold outer splits repeated {_param(cv, 'outer_repeats')} "
            f"times and {_param(cv, 'inner_k')}-fold inner splits for tuning, {grouping}. "
            f"The decision threshold was chosen inside each training fold (rule "
            f"'{_param(cv, 'threshold')}', minimum sensitivity {_param(cv, 'min_sensitivity')})."
        )
    evaluation = []
    auc = _first(pipeline, "eval.auc")
    if auc is not None:
        level = round(100 * _param(auc, "level"))
        evaluation.append(
            f"discrimination as pooled out-of-fold AUC with a {level} % "
            f"confidence interval from a bootstrap over persons ({_param(auc, 'n_boot')} "
            "resamples)"
        )
    classes = _first(pipeline, "eval.classification")
    if classes is not None:
        level = round(100 * _param(classes, "level"))
        evaluation.append(f"sensitivity and specificity at the tuned threshold with {level} % CIs")
    if _first(pipeline, "eval.calibration") is not None:
        evaluation.append("calibration intercept, slope and Brier score")
    perm = _first(pipeline, "eval.permutation")
    if perm is not None:
        evaluation.append(
            f"a permutation test with {_param(perm, 'n')} label shuffles "
            f"(mode {_param(perm, 'mode')})"
        )
    if evaluation:
        paragraphs.append("Evaluation: " + "; ".join(evaluation) + ".")
    checks = []
    if _first(pipeline, "qc.descriptors") is not None:
        checks.append(
            "total signal and number of detected features against the groups (single-"
            "descriptor AUC, Mann-Whitney U) and against the measurement day (Spearman), one "
            "value per person"
        )
    pca = _first(pipeline, "describe.pca")
    if pca is not None:
        checks.append(
            "principal component analysis coloured by group, device and month, with robust "
            f"Mahalanobis outlier flags (minimum covariance determinant, chi-squared "
            f"{_param(pca, 'quantile')} quantile; nothing removed)"
        )
    permanova = _first(pipeline, "describe.permanova")
    if permanova is not None:
        distance = (
            "Bray-Curtis distances"
            if _param(permanova, "distance") == "braycurtis"
            else "Euclidean distances of the standardised features"
        )
        checks.append(
            f"PERMANOVA and PERMDISP on {distance}, one row per person, "
            f"{_param(permanova, 'n_permutations')} permutations"
        )
    if _first(pipeline, "eval.score_drift") is not None:
        checks.append(
            "Spearman correlation of the out-of-fold score with the measurement day within "
            "each group"
        )
    if checks:
        paragraphs.append(
            "Quality checks (descriptive, never used by the model): " + "; ".join(checks) + "."
        )
    screens = []
    mixed = _first(pipeline, "explain.mixed")
    if mixed is not None:
        screens.append(
            "a linear mixed model per feature with a random intercept per person on all "
            "measurements (REML; t and F tests with Satterthwaite degrees of freedom; "
            "group x time for repeated designs, the period as fixed effect for crossovers"
            + (", log-transformed values)" if _param(mixed, "log") else ")")
        )
    within = _first(pipeline, "explain.within")
    if within is not None:
        screens.append(
            "a within-person test per feature on complete blocks (Wilcoxon signed-rank for "
            "two conditions, Friedman for more)"
        )
    adjusted = _first(pipeline, "explain.adjusted")
    if adjusted is not None:
        screens.append(
            "a linear model per feature adjusted for "
            + ", ".join(_param(adjusted, "covariates") or [])
            + " on one row per person"
            + (
                " with moderated t-statistics (empirical Bayes)"
                if _param(adjusted, "moderate") is not False
                else ""
            )
        )
    correlation = _first(pipeline, "explain.correlation")
    if correlation is not None:
        screens.append(
            "Spearman's correlation of every feature with the continuous outcome on one row "
            "per person (Fisher-z intervals with Bonett & Wright's variance)"
            + (
                ", and the partial correlation adjusted for "
                + ", ".join(_param(correlation, "covariates"))
                if _param(correlation, "covariates")
                else ""
            )
        )
    kruskal = _first(pipeline, "explain.kruskal")
    if kruskal is not None:
        screens.append(
            "a Kruskal-Wallis test per feature across the cohorts of one question, one value "
            "per person, followed by Dunn's pairwise test (Holm-adjusted) for the features "
            "below the multiple-testing level"
        )
    if screens:
        paragraphs.append(
            "Feature-wise comparisons (descriptive, never used to select features): "
            + "; ".join(screens)
            + "."
        )
    packages = manifest.get("packages") or {}
    software = ", ".join(
        f"{name} {packages[name]}"
        for name in ("numpy", "pandas", "scikit-learn", "scipy", "statsmodels")
        if name in packages
    )
    paragraphs.append(
        f"Analyses used breathlab {manifest.get('breathlab_version', '?')} with Python "
        f"{manifest.get('python', '?')}" + (f" ({software})" if software else "") + "; seed "
        f"{manifest.get('seed', '?')}."
    )
    added = added_later_text(summary.get("extends"))
    if added:
        paragraphs.append(added)
    record = set(getattr(config, "decisions", None) or {})
    asked = _asked_values(pipeline, record)
    if asked:
        paragraphs.append(asked)
    paragraphs += _decisions(config)

    return paragraphs


# --- TRIPOD+AI ---------------------------------------------------------------------------
def _model_rows(pipeline: Any, comparisons: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """TRIPOD+AI rows of a frozen model: the final fit (development run) or the
    validation design and the package (validation run)."""
    rows = []
    if _first(pipeline, "model.freeze") is not None:
        rows.append(
            (
                "Final model",
                "the CV procedure fitted once on all development rows (model.freeze); "
                "package in the private part of the run",
                "",
            )
        )
    validations = [e["validation"] for e in comparisons if e.get("validation")]
    if _first(pipeline, "model.apply") is not None:
        text = "; ".join(f"{v['design_text']} Package {v['package']}." for v in validations)
        rows.append(("Model evaluation (validation)", text, "how the validation data were sampled"))
    return rows


def tripod_rows(
    pipeline: Any, summary: dict[str, Any], manifest: dict[str, Any]
) -> list[dict[str, str]]:
    """TRIPOD+AI items the run can document: what it filled in and what the authors add."""
    comparisons = summary.get("comparisons", [])
    months = sorted(
        m["value"] for e in comparisons for m in (e.get("health") or {}).get("months", [])
    )
    sizes = "; ".join(
        f"{e['case']} {e['persons']['case']} / {e['control']} {e['persons']['control']} persons"
        for e in comparisons
        if (e.get("persons") or {}).get("case") is not None
    )
    dataset = _first(pipeline, "model.dataset")
    cv = _first(pipeline, "model.nested_cv")
    measures = [
        name
        for step, name in (
            ("eval.auc", "AUC with CI"),
            ("eval.classification", "sensitivity / specificity"),
            ("eval.calibration", "calibration"),
            ("eval.permutation", "permutation test"),
            (
                "eval.validation",
                "AUC with CI, calibration-in-the-large and slope, sensitivity / specificity "
                "at the frozen threshold",
            ),
            ("eval.casemix", "case mix development vs validation"),
        )
        if _first(pipeline, step) is not None
    ]
    plan = summary.get("plan")
    rows = [
        (
            "Data source, dates",
            f"measurements from {months[0]} to {months[-1]}" if months else "",
            "study design and setting",
        ),
        ("Participants", sizes, "eligibility and recruitment"),
        (
            "Outcome",
            "; ".join(f"{e['case']} vs {e['control']}" for e in comparisons),
            "reference standard and how groups were defined",
        ),
        (
            "Predictors",
            ", ".join(n.step_name for n in _nodes(pipeline) if n.stage == Stage.PREPROCESS),
            "",
        ),
        ("Sample size", sizes, "justification of the sample size"),
        (
            "Missing data",
            f"policy '{_param(dataset, 'missing')}' in model.dataset" if dataset else "",
            "",
        ),
        (
            "Analytical methods",
            f"nested CV {_param(cv, 'outer_k')}x{_param(cv, 'outer_repeats')}, grouping "
            f"{_param(cv, 'grouping')}, threshold rule {_param(cv, 'threshold')}"
            if cv
            else "",
            "",
        ),
        ("Performance measures", ", ".join(measures), ""),
        *_model_rows(pipeline, comparisons),
        (
            "Pre-specification",
            (
                f"plan locked, version {plan['version']} ({plan['locked_at'][:10]}); run "
                + ("follows it" if plan["follows"] else "deviates from it")
                if plan
                else ""
            )
            + (
                ("; " if plan else "")
                + "models added afterwards: "
                + ", ".join((summary.get("extends") or {}).get("added") or [])
                if (summary.get("extends") or {}).get("added")
                else ""
            ),
            "protocol or registration" if not plan else "",
        ),
        (
            "Reproducibility",
            f"config, seed {manifest.get('seed')}, package versions and input hashes in the "
            "run package",
            "",
        ),
    ]
    out = []
    for item, auto, todo in rows:
        status = INPUT if todo or not auto else FILLED
        out.append({"item": item, "status": status, "from this run": auto, "to add": todo})
    return out
