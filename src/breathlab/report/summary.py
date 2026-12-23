"""Results floors 1-2 (docs/CONCEPT.md §5.3): per comparison the headline sentences, the
evidence status and the key numbers, built from the structured ``facts`` of the result
tables and figures (never by parsing their text).

The report step writes it as ``results.json`` next to ``report.html``; the UI reads that
file, so report and UI say the same. Sentences are ``(template, params)`` pairs: English
templates (translated by the UI catalogs) with preformatted numbers.

Evidence status comes **only from checks** (grouping, independence, how the p-value was
computed, shared persons, technical descriptors, score drift), never from AUC cut-offs
(CONCEPT §5.3).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from breathlab.qc.health import SEPARATION_FLAG, data_health

Sentence = tuple[str, dict[str, str]]
RESULTS_VERSION = 1  # results.json; a newer one is not shown (dev log M23 C)

# --- templates (English source texts; the UI translates them) -----------------------------
UNSEEN_CLEAR = (
    "In persons the model never saw, breath separated {case} from {control}: "
    "AUC {auc} ({level} % CI {lo} to {hi})."
)
UNSEEN_UNCLEAR = (
    "In persons the model never saw, breath did not clearly separate {case} from {control}: "
    "AUC {auc} ({level} % CI {lo} to {hi}); the interval includes 0.5 (chance)."
)
# below chance in CV without signal: parker2007 (abstract seen 2026-11-30; evidence of
# eval.auc)
UNSEEN_BELOW = (
    "In persons the model never saw, breath did not separate {case} from {control}: "
    "AUC {auc} ({level} % CI {lo} to {hi}) is below 0.5 (chance), which cross-validation "
    "can produce when there is no signal."
)
NEGATIVE_EXPECTED = (
    "Negative control: breath should not separate {case} from {control}. "
    "AUC {auc} ({level} % CI {lo} to {hi}); the interval includes 0.5, as expected."
)
NEGATIVE_UNEXPECTED = (
    "Negative control: breath should not separate {case} from {control}, but AUC {auc} "
    "({level} % CI {lo} to {hi}) excludes 0.5. Check for a device, batch or date effect."
)
# an AUC of 1 or 0 has no interval (Obuchowski & Lieber 2002; ml.evaluate.no_overlap)
UNSEEN_COMPLETE = (
    "In persons the model never saw, breath separated {case} from {control} completely: "
    "AUC {auc}. Without any overlap of the scores no confidence interval can be given. "
    "Check first whether a device, batch or date effect explains this."
)
UNSEEN_REVERSED = (
    "In persons the model never saw, breath did not separate {case} from {control}: AUC "
    "{auc}, every score lies on the wrong side. Without any overlap of the scores no "
    "confidence interval can be given."
)
NEGATIVE_COMPLETE = (
    "Negative control: breath should not separate {case} from {control}, but the scores do "
    "not overlap (AUC {auc}; no confidence interval can be given). Check for a device, "
    "batch or date effect."
)
UNSEEN_CLASSES_COMPLETE = (
    "In persons the model never saw, breath told the classes {case} apart completely: "
    "multi-class AUC {auc}. Without any overlap of the scores no confidence interval can be "
    "given. Check first whether a device, batch or date effect explains this."
)
UNSEEN_NO_CI = (
    "In persons the model never saw, the AUC for {case} against {control} is {auc}; its "
    "confidence interval could not be computed."
)
PAIRS_PERSONS = (
    "A random person from {case} scores higher than a random person from {control} in "
    "about {pairs} of 100 pairs."
)
PAIRS_MEASUREMENTS = (
    "A random measurement from {case} scores higher than a random measurement from "
    "{control} in about {pairs} of 100 pairs."
)
PAIRS_OCCASIONS = (
    "A random measurement occasion from {case} scores higher than a random occasion from "
    "{control} in about {pairs} of 100 pairs (repeats of an occasion averaged)."
)
PERMUTATION = "Permutation test: p = {p} ({n} label shuffles)."
PERMUTATION_APPROX = (
    "Permutation test: p = {p} ({n} label shuffles; approximate, likely too small)."
)
NO_AUC = "No AUC for {case} against {control}: the analysis has no discrimination step."
# a continuous value (dev log M17 part E): R² of the out-of-fold predictions
UNSEEN_VALUE = (
    "In persons the model never saw, breath predicted {case}: out-of-sample R² {r2} "
    "({level} % CI {lo} to {hi}; 0 = no better than the mean)."
)
# several classes (dev log M17 part D): the classes are named, there is no case side
UNSEEN_CLASSES = (
    "In persons the model never saw, breath told the classes {case} apart: multi-class "
    "AUC {auc} ({level} % CI {lo} to {hi}; 0.5 = chance)."
)
# validation of a frozen model (dev log M10): the design is named before the AUC
VALIDATED_EXTERNAL = (
    "External validation: the frozen model was applied unchanged to another dataset."
)
VALIDATED_SPLIT = (
    "Validation on a held-out part of the development data (not an external validation): "
    "the frozen model was applied unchanged."
)
VALIDATION_BELOW = (
    "In persons the model never saw, breath did not separate {case} from {control}: AUC "
    "{auc} ({level} % CI {lo} to {hi}) is below 0.5 (chance); the frozen model does not "
    "carry over to these data."
)

ICONS_PERSONS = "Of 100 persons with {group}, about {x} are sorted correctly ({lo} to {hi})."
ICONS_MEASUREMENTS = (
    "Of 100 measurements from {group}, about {x} are sorted correctly ({lo} to {hi})."
)
ICONS_OCCASIONS = (
    "Of 100 measurement occasions from {group}, about {x} are sorted correctly ({lo} to {hi})."
)

WARN_FIXED_PERMUTATION = (
    "The permutation test reused one model setting chosen with the real labels: its "
    "p-value is approximate and likely too small."
)
WARN_SHARED = (
    "{shared} of {total} persons of comparison {name} also appear in comparison {other} "
    "(analysed in its own run): the two results are not independent."
)
WARN_PLAN = (
    "This run does not follow the locked plan (version {version} of {date}): report it as "
    "a deviation from the pre-specified plan."
)
WARN_NO_CI = "The confidence interval of the AUC could not be computed (too few persons)."
WARN_NO_OVERLAP = (
    "The scores of the groups do not overlap: the uncertainty of the AUC cannot be estimated."
)
WARN_TOTAL_SIGNAL = (
    "The total signal (sum of all features) alone separates {case} from {control} "
    "(separation {value}): the model may learn the signal strength instead of a breath "
    "pattern."
)
WARN_N_DETECTED = (
    "The number of detected features alone separates {case} from {control} (separation "
    "{value}): the model may learn how much was detected instead of a breath pattern."
)
WARN_SCORE_DRIFT = (
    "The model score changes with the measurement date within {group} (Spearman rho {rho}, "
    "p {p}): the model may have learned time."
)
WARN_SMALL_VALIDATION = (
    "The validation set is small ({cases} case and {controls} control units, fewer than "
    "{min} each): its confidence intervals are wide."
)
WARN_SLOPE_SEPARATION = (
    "The calibration slope could not be estimated: the scores separate the groups "
    "completely in the validation data."
)
WARN_FEW_QC = (
    "Fewer QC samples than recommended (at least {min} per batch): the precision of the "
    "features and any correction based on the QC samples are uncertain."
)
_WARN_DESCRIPTOR = {"total_signal": WARN_TOTAL_SIGNAL, "n_detected": WARN_N_DETECTED}
# score drift within a class is flagged below this p, Bonferroni-adjusted over the tested
# classes (two tests at 0.025 keep the false-warning rate at <= 5 %; Bonferroni 1936)
DRIFT_ALPHA = 0.05

STATUS_CLEAN = "No warnings from the checks"
STATUS_WARNINGS = "{n} warnings from the checks"
STATUS_ONE_WARNING = "1 warning from the checks"


TEMPLATES = (
    UNSEEN_CLEAR,
    UNSEEN_CLASSES,
    UNSEEN_VALUE,
    UNSEEN_UNCLEAR,
    UNSEEN_BELOW,
    UNSEEN_COMPLETE,
    UNSEEN_REVERSED,
    UNSEEN_CLASSES_COMPLETE,
    UNSEEN_NO_CI,
    NEGATIVE_EXPECTED,
    NEGATIVE_UNEXPECTED,
    NEGATIVE_COMPLETE,
    PAIRS_PERSONS,
    PAIRS_MEASUREMENTS,
    PAIRS_OCCASIONS,
    PERMUTATION,
    PERMUTATION_APPROX,
    NO_AUC,
    VALIDATED_EXTERNAL,
    VALIDATED_SPLIT,
    VALIDATION_BELOW,
    ICONS_PERSONS,
    ICONS_MEASUREMENTS,
    ICONS_OCCASIONS,
    WARN_FIXED_PERMUTATION,
    WARN_SHARED,
    WARN_PLAN,
    WARN_FEW_QC,
    WARN_NO_CI,
    WARN_NO_OVERLAP,
    WARN_TOTAL_SIGNAL,
    WARN_N_DETECTED,
    WARN_SCORE_DRIFT,
    WARN_SMALL_VALIDATION,
    WARN_SLOPE_SEPARATION,
    STATUS_CLEAN,
    STATUS_WARNINGS,
    STATUS_ONE_WARNING,
)


# --- helpers -----------------------------------------------------------------------------
def _num(value: float) -> str:
    return f"{value:.2f}"


def _of100(value: float) -> str:
    return str(round(100 * value))


def _finite(*values: Any) -> bool:
    return all(isinstance(v, int | float) and math.isfinite(v) for v in values)


def _no_overlap(auc: dict[str, Any]) -> bool:
    """No interval because the AUC is 1 or 0 (runs before 0.3.0 gave one of width zero)."""
    value = auc["value"]
    return (
        _finite(value)
        and not _finite(auc["ci_low"], auc["ci_high"])
        and not 1e-9 < value < 1 - 1e-9
    )


def _side(refs: list[str]) -> str:
    """'compare.patients' -> 'patients'; several cohorts joined with ' + '."""
    return " + ".join(r.split(".", 1)[-1] for r in refs)


def sides(config: Any, contrast: str) -> tuple[str, str]:
    for c in getattr(config, "contrasts", None) or []:
        if c.name == contrast:
            if getattr(c, "outcome", "binary") == "multiclass":
                return " / ".join(c.classes), "the other classes"
            if getattr(c, "outcome", "binary") == "continuous":
                return str(c.value), ""
            return _side(list(c.case)), _side(list(c.control))
    return "case", "control"


# --- sentences ---------------------------------------------------------------------------
def headline(entry: dict[str, Any]) -> list[Sentence]:
    """Floor 1: one to three plain sentences for one comparison.

    "Persons the model never saw" always holds: the CV groups by person, and
    ``cv.check_design`` refuses an ungrouped CV when a person has several rows."""
    names = {"case": entry["case"], "control": entry["control"]}
    regression = entry.get("regression")
    if regression and regression.get("r2"):
        r2 = regression["r2"]
        return [
            (
                UNSEEN_VALUE,
                {
                    "case": entry["case"],
                    "r2": _num(r2["value"]),
                    "level": _of100(regression["level"]),
                    "lo": _num(r2["ci_low"]) if _finite(r2["ci_low"]) else "?",
                    "hi": _num(r2["ci_high"]) if _finite(r2["ci_high"]) else "?",
                },
            )
        ]
    auc = entry.get("auc")
    if not auc:
        return [(NO_AUC, names)]
    value, lo, hi = auc["value"], auc["ci_low"], auc["ci_high"]
    params = {
        **names,
        "auc": _num(value),
        "level": _of100(auc["level"]),
        "lo": _num(lo) if _finite(lo) else "?",
        "hi": _num(hi) if _finite(hi) else "?",
    }
    excludes_chance = _finite(lo, hi) and (lo > 0.5 or hi < 0.5)
    complete = _no_overlap(auc)
    if auc.get("multiclass"):
        template = UNSEEN_CLASSES_COMPLETE if complete else UNSEEN_CLASSES
        return [(template, {**params, "case": ", ".join(auc.get("classes") or [])})]
    if complete and entry.get("role") == "negative_control":
        sentences = [(NEGATIVE_COMPLETE, params)]
    elif complete:
        sentences = [(UNSEEN_COMPLETE if value > 0.5 else UNSEEN_REVERSED, params)]
    elif not _finite(lo, hi):
        sentences = [(UNSEEN_NO_CI, params)]
    elif entry.get("role") == "negative_control":
        sentences = [(NEGATIVE_UNEXPECTED if excludes_chance else NEGATIVE_EXPECTED, params)]
    elif _finite(lo) and lo > 0.5:
        sentences = [(UNSEEN_CLEAR, params)]
    elif _finite(hi) and hi < 0.5:
        sentences = [(VALIDATION_BELOW if entry.get("validation") else UNSEEN_BELOW, params)]
    else:
        sentences = [(UNSEEN_UNCLEAR, params)]
    validation = entry.get("validation")
    if validation:  # the design first: external or a held-out part (never mixed up)
        design = validation["validation_design"]
        sentences.insert(0, (VALIDATED_SPLIT if design == "split" else VALIDATED_EXTERNAL, {}))
    # AUC = concordance probability (Hanley & McNeil 1982); over rows, i.e. persons only
    # when every person has one row
    occasions = auc.get("unit") == "occasion"
    pairs = (
        PAIRS_PERSONS
        if auc["independent"]
        else PAIRS_OCCASIONS
        if occasions
        else PAIRS_MEASUREMENTS
    )
    sentences.append((pairs, {**names, "pairs": _of100(value)}))
    perm = entry.get("permutation")
    if perm and _finite(perm["p"]):
        template = PERMUTATION if perm["mode"] == "full" else PERMUTATION_APPROX
        sentences.append((template, {"p": f"{perm['p']:.3g}", "n": str(perm["n"])}))
    return sentences


def icon_rows(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Floor 2: sensitivity / specificity as 'x of 100' per group (Galesic et al. 2009)."""
    measures = (entry.get("classification") or {}).get("measures") or {}
    auc = entry.get("auc") or {}
    template = (
        ICONS_PERSONS
        if auc.get("independent", True)
        else ICONS_OCCASIONS
        if auc.get("unit") == "occasion"
        else ICONS_MEASUREMENTS
    )
    rows = []
    for key, group in (("sensitivity", entry["case"]), ("specificity", entry["control"])):
        m = measures.get(key)
        if not m or not _finite(m["estimate"]):
            continue
        x = round(100 * m["estimate"])
        bounds = _finite(m["ci_low"], m["ci_high"])
        rows.append(
            {
                "measure": key,
                "group": group,
                "x": x,
                "sentence": (
                    template,
                    {
                        "group": group,
                        "x": str(x),
                        "lo": _of100(m["ci_low"]) if bounds else "?",
                        "hi": _of100(m["ci_high"]) if bounds else "?",
                    },
                ),
            }
        )
    return rows


def evidence(
    entry: dict[str, Any], shared: list[Sentence], run_wide: Sequence[Sentence] = ()
) -> dict[str, Any]:
    """Evidence status from the checks only: ``clean`` or ``warnings`` with the reasons."""
    warnings: list[Sentence] = []
    auc = entry.get("auc")
    if auc and not _finite(auc["ci_low"], auc["ci_high"]):
        warnings.append((WARN_NO_OVERLAP if _no_overlap(auc) else WARN_NO_CI, {}))
    perm = entry.get("permutation")
    if perm and perm["mode"] != "full":
        warnings.append((WARN_FIXED_PERMUTATION, {}))
    warnings += [s for s in shared if s[1].get("name") == entry["contrast"]]
    warnings += run_wide
    warnings += [tuple(w) for w in (entry.get("health") or {}).get("warnings", [])]
    warnings += check_warnings(entry)
    status = "warnings" if warnings else "clean"
    label: Sentence = (STATUS_CLEAN, {})
    if len(warnings) == 1:
        label = (STATUS_ONE_WARNING, {})
    elif warnings:
        label = (STATUS_WARNINGS, {"n": str(len(warnings))})
    return {"status": status, "label": label, "warnings": warnings}


def check_warnings(entry: dict[str, Any]) -> list[Sentence]:
    """Warnings from the confounder checks of one comparison: a technical descriptor that
    alone separates the groups (> SEPARATION_FLAG, qc.descriptors) and a model score that
    drifts with the measurement date within a group (p < DRIFT_ALPHA / tested classes,
    eval.score_drift)."""
    names = {"case": entry["case"], "control": entry["control"]}
    out: list[Sentence] = []
    for row in (entry.get("descriptors") or {}).get("rows", []):
        value = row.get("separation")
        if row["descriptor"] in _WARN_DESCRIPTOR and _finite(value) and value > SEPARATION_FLAG:
            out.append((_WARN_DESCRIPTOR[row["descriptor"]], {**names, "value": _num(value)}))
    tested = [
        row
        for row in (entry.get("score_drift") or {}).get("rows", [])
        if _finite(row.get("p"), row.get("rho"))
    ]
    for row in tested:
        if row["p"] < DRIFT_ALPHA / len(tested):
            params = {"group": names[row["class"]], "rho": _num(row["rho"])}
            out.append((WARN_SCORE_DRIFT, {**params, "p": f"{row['p']:.3g}"}))
    validation = entry.get("validation")
    if validation:
        cases, controls = validation["events"], validation["non_events"]
        if min(cases, controls) < validation["min_events"]:
            params = {"cases": str(cases), "controls": str(controls)}
            out.append((WARN_SMALL_VALIDATION, {**params, "min": str(validation["min_events"])}))
        if validation.get("separated"):
            out.append((WARN_SLOPE_SEPARATION, {}))
    return out


def shared_subjects(config: Any, cohorts: Any) -> list[Sentence]:
    """Persons of an analysed comparison who also appear in another comparison of the
    project (each is analysed in its own run): the results are then not independent.
    Counts and comparison names only."""
    frames = getattr(cohorts, "contrasts", None) or {}
    if config is None or len(frames) < 2:
        return []
    analysed = [
        s.params.get("contrast")
        for s in config.pipeline.walk()
        if s.step == "model.dataset" and s.params.get("contrast") in frames
    ]
    notes: list[Sentence] = []
    for name in dict.fromkeys(analysed):
        mine = set(frames[name]["subject_id"].astype(str))
        for other, frame in frames.items():
            shared = mine & set(frame["subject_id"].astype(str)) if other != name else set()
            if shared:
                params = {"shared": str(len(shared)), "total": str(len(mine))}
                notes.append((WARN_SHARED, {**params, "name": name, "other": other}))
    return notes


# --- assembly ----------------------------------------------------------------------------
# facts of a frozen model's validation stand in for those of the CV (same shape)
_VALIDATION_KINDS = {
    "validation": "discrimination",
    "validation_classification": "classification",
    "validation_drift": "score_drift",
}


def build_summary(
    tables: list[Any],
    figures: list[Any],
    config: Any,
    cohorts: Any = None,
    shareable_root: Path | None = None,
    measurements: Any = None,
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """JSON-ready summary of every analysed comparison (aggregates only, no IDs).
    With the measurement table, each comparison also gets its data health (devices,
    dates; qc/health.py), whose warnings join the evidence status."""
    facts = [getattr(t, "facts", None) or {} for t in tables]
    datasets = {f["contrast"]: f for f in facts if f.get("kind") == "dataset"}
    descriptors = {f["contrast"]: f for f in facts if f.get("kind") == "descriptors"}
    permanova = {f["contrast"]: f for f in facts if f.get("kind") == "permanova"}
    replicates = next((f for f in facts if f.get("kind") == "replicates"), None)
    by_model: dict[tuple[str, str], dict[str, Any]] = {}
    for f in facts:
        kind = _VALIDATION_KINDS.get(f.get("kind", ""), f.get("kind"))
        if kind in {
            "discrimination",
            "classification",
            "calibration",
            "permutation",
            "score_drift",
            "regression",
        }:
            model = by_model.setdefault((f["contrast"], f["model"]), {"primary": False})
            model[kind] = f
            model["primary"] = model["primary"] or bool(f.get("primary"))
            if f.get("kind") == "validation":
                model["validation"] = f
    shared = shared_subjects(config, cohorts)
    run_wide: list[Sentence] = []  # checks of the whole run: every comparison carries them
    if plan and not plan["follows"]:
        params = {"version": str(plan["version"]), "date": plan["locked_at"][:10]}
        run_wide.append((WARN_PLAN, params))
    few_qc = [f for f in facts if f.get("kind") in ("qc_samples", "qc_drift") and f.get("few_qc")]
    if few_qc:  # Broadhurst et al. 2018: five per batch, eight for a nonlinear correction
        minimum = max(int(f.get("min_qc", 5)) for f in few_qc)
        run_wide.append((WARN_FEW_QC, {"min": str(minimum)}))
    comparisons = []
    contrasts = list(dict.fromkeys([*datasets, *(c for c, _ in by_model)]))
    for contrast in contrasts:
        models = [(m, r) for (c, m), r in by_model.items() if c == contrast]
        main = next((x for x in models if x[1]["primary"]), models[0] if models else None)
        case, control = sides(config, contrast)
        data = datasets.get(contrast, {})
        entry: dict[str, Any] = {
            "contrast": contrast,
            "case": case,
            "control": control,
            "role": data.get("role", "descriptive"),
            "persons": {
                "case": data.get("case_subjects"),
                "control": data.get("control_subjects"),
            },
            "measurements": {"case": data.get("case_rows"), "control": data.get("control_rows")},
            "model": main[0] if main else None,
            "other_models": [m for m, _ in models if main is None or m != main[0]],
        }
        if main is not None:
            entry["regression"] = main[1].get("regression")
            entry["auc"] = main[1].get("discrimination")
            entry["classification"] = main[1].get("classification")
            entry["calibration"] = main[1].get("calibration")
            entry["permutation"] = main[1].get("permutation")
            entry["score_drift"] = main[1].get("score_drift")
            entry["validation"] = main[1].get("validation")
        entry["descriptors"] = descriptors.get(contrast)
        entry["figures"] = _figures(figures, contrast, entry["model"], shareable_root)
        # structure of the data (descriptive): PERMANOVA and the PCA figures (no model)
        entry["permanova"] = permanova.get(contrast)
        entry["structure_figures"] = [
            f for f in _figures(figures, contrast, None, shareable_root) if f["kind"] == "pca"
        ]
        entry["headline"] = headline(entry)
        entry["icons"] = icon_rows(entry)
        frames = getattr(cohorts, "contrasts", None) or {}
        definitions = getattr(cohorts, "definitions", None) or {}
        two_groups = getattr(definitions.get(contrast), "outcome", "binary") == "binary"
        entry["outcome"] = "binary" if two_groups else definitions[contrast].outcome
        if measurements is not None and contrast in frames and two_groups:
            entry["health"] = data_health(measurements.table, frames[contrast], (case, control))
        entry["evidence"] = evidence(entry, shared, run_wide)
        comparisons.append(entry)
    agreement = None
    if replicates is not None:  # run-wide: the replicates are compared before any contrast
        figure = next(
            (f for f in figures if (getattr(f, "facts", None) or {}).get("kind") == "bland_altman"),
            None,
        )
        path = Path(figure.path) if figure is not None else None
        if path is not None and shareable_root is not None and path.is_relative_to(shareable_root):
            path = path.relative_to(shareable_root)
        agreement = {**replicates, "figure": path.as_posix() if path is not None else None}
    sections = run_sections(facts, figures, shareable_root)
    extends = getattr(config, "extends", None)
    added = extends.model_dump(mode="json") if extends is not None else None
    if added is not None:  # models added after the results were seen (dev log R12)
        sections["further"] = {**(sections["further"] or {}), "added_later": added}
    return {
        "version": RESULTS_VERSION,
        "plan": plan,
        "extends": added,
        "comparisons": comparisons,
        "replicates": agreement,
        "data": data_section(facts, figures, shareable_root),
        **sections,
    }


# figure kinds of the data overview (dev log U9 part C), in the order shown
DATA_FIGURES = (
    "data_drift_all",
    "data_structure_all",
    "data_dates",
    "data_curves",
    "data_baseline_time",
    "data_drift_groups",
    "data_structure_groups",
)
# figures without the groups (dev log U9 D, U11 A): shown first, for choices made blind
DATA_FIGURES_BLIND = ("data_drift_all", "data_structure_all")


def figures_of_kinds(
    figures: list[Any], kinds: tuple[str, ...], root: Path | None
) -> list[dict[str, str]]:
    """The first figure of each kind, in the order of ``kinds`` (paths relative to the
    shareable folder)."""
    found = []
    for kind in kinds:
        figure = next(
            (f for f in figures if (getattr(f, "facts", None) or {}).get("kind") == kind), None
        )
        if figure is None:
            continue
        path = Path(figure.path)
        if root is not None and path.is_relative_to(root):
            path = path.relative_to(root)
        found.append({"kind": kind, "title": figure.title, "path": path.as_posix()})
    return found


def data_section(
    facts: list[dict[str, Any]], figures: list[Any], root: Path | None
) -> dict[str, Any] | None:
    """The data overview of the run: cohorts with persons, measurements and period, and
    the overview figures (paths relative to the shareable folder). Aggregates only."""
    dataset = next((f for f in facts if f.get("kind") == "data_dataset"), None)
    curves = next((f for f in facts if f.get("kind") == "data_curves"), None)
    quality = next((f for f in facts if f.get("kind") == "data_quality"), None)
    found = figures_of_kinds(figures, DATA_FIGURES, root)
    if dataset is None and quality is None and not found:
        return None
    return {
        "question": (dataset or curves or {}).get("question"),
        "cohorts": (dataset or {}).get("rows", []),
        "last_second": (curves or {}).get("last_second"),
        "curves": (curves or {}).get("csv"),
        "quality": (quality or {}).get("rows", []),
        "figures": found,
    }


# fact kinds of the run-wide sections of the results page (dev log U8 part D)
_QUALITY_KINDS = ("qc_samples", "qc_drift", "room_air")
_SCREEN_KINDS = ("adjusted", "mixed", "mixed_time", "within", "correlation", "kruskal")


QC_FIGURES = ("qc_pca", "qc_rsd")


def run_sections(
    facts: list[dict[str, Any]], figures: list[Any] = (), root: Path | None = None
) -> dict[str, Any]:
    """Run-wide sections from table facts: ``quality`` (QC samples, drift correction,
    room air) and ``further`` (model comparisons, net benefit, feature-wise screens,
    selection stability, internal-external validation, balance). Aggregates only."""

    def first(kind: str) -> dict[str, Any] | None:
        found = next((f for f in facts if f.get("kind") == kind), None)
        return {k: v for k, v in found.items() if k != "kind"} if found else None

    quality: dict[str, Any] = {k: v for k in _QUALITY_KINDS if (v := first(k)) is not None}
    qc_figures = figures_of_kinds(list(figures), QC_FIGURES, root)
    if quality and qc_figures:
        quality["figures"] = qc_figures
    comparisons = [
        c for f in facts if f.get("kind") == "model_comparison" for c in f["comparisons"]
    ]
    benefit = [r for f in facts if f.get("kind") == "net_benefit_difference" for r in f["rows"]]
    screens = {k: v for k in _SCREEN_KINDS if (v := first(k)) is not None}
    further: dict[str, Any] = {}
    if comparisons:
        further["model_comparison"] = comparisons
    if benefit:
        further["net_benefit"] = benefit
    if screens:
        further["screens"] = screens
    for kind in ("selection", "internal_external", "balance", "annotation"):
        found = first(kind)
        if found is not None:
            further[kind] = found
    return {"quality": quality or None, "further": further or None}


def _figures(
    figures: list[Any], contrast: str, model: str | None, root: Path | None
) -> list[dict[str, str]]:
    out = []
    for figure in figures:
        f = getattr(figure, "facts", None) or {}
        if f.get("contrast") != contrast or f.get("model") != model:
            continue
        path = Path(figure.path)
        if root is not None and path.is_relative_to(root):
            path = path.relative_to(root)
        item = {"kind": f["kind"], "title": figure.title, "path": path.as_posix()}
        if "colour" in f:  # PCA: group / device / month
            item["colour"] = f["colour"]
        out.append(item)
    return out


def render(sentence: Sentence) -> str:
    """English text of one sentence (the report; the UI translates the template first)."""
    template, params = sentence
    return template.format(**params)


def _readable(path: Path) -> dict[str, Any] | None:
    """A ``results.json`` this breathlab can show; None for one written by a newer
    breathlab (dev log M23 C: its report and tables are still shown)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if int(data.get("version", 1)) <= RESULTS_VERSION else None


def read_results(run_dir: Path) -> list[dict[str, Any]] | None:
    """The comparisons of a run's ``results.json`` (next to its report); None for a run
    without one (made before U2) or with a newer one."""
    files = [p.parent / "results.json" for p in sorted(run_dir.glob("shareable/*/report.html"))]
    found = [d for f in files if f.is_file() and (d := _readable(f)) is not None]
    if not found:
        return None
    return [c for data in found for c in data["comparisons"]]


def read_section(run_dir: Path, name: str) -> dict[str, Any] | None:
    """A run-wide section of ``results.json`` (data | quality | further; None when
    absent)."""
    for path in sorted(run_dir.glob("shareable/*/results.json")):
        section = (_readable(path) or {}).get(name)
        if section:
            return dict(section)
    return None


def read_agreement(run_dir: Path) -> dict[str, Any] | None:
    """The replicate agreement of a run (``results.json``; None when not computed)."""
    for path in sorted(run_dir.glob("shareable/*/results.json")):
        agreement = json.loads(path.read_text(encoding="utf-8")).get("replicates")
        if agreement:
            return dict(agreement)
    return None


def report_tables(run_dir: Path, grep: str | None = None) -> list[tuple[Path, dict[str, Any]]]:
    """The result tables of a run's report as (CSV file, index entry), in the report's
    order; with ``grep`` only those whose title contains it (case ignored) - the same
    for ``breathlab results --grep`` and the Results page (dev log R14)."""
    out = []
    for index_file in sorted(Path(run_dir).glob("shareable/*/tables/index.json")):
        for entry in json.loads(index_file.read_text(encoding="utf-8")):
            if grep and grep.lower() not in str(entry.get("title", "")).lower():
                continue
            out.append((index_file.parent / entry["file"], entry))
    return out
