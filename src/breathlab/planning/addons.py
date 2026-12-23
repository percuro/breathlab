"""Additional analyses for the guided path (dev log U8): packages of steps.

A package answers one question ("Do other models do better?") and brings the steps it
needs as template overrides in ``pipeline.steps`` (ids starting ``x_``), so the template
stays in use. Inputs a step cannot default (covariates, a field, a bound) are asked,
never guessed. Pure logic, no NiceGUI: the card in ``ui/start.py`` renders it.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

PREFIX = "x_"
ANCHOR = "report"  # add-on steps stand before the report
# comparison models per outcome (dev log M17): step, label
MODELS = {
    "classes": (
        ("enet", "model.enet", "Elastic net"),
        ("lda", "model.lda", "Shrinkage LDA"),
        ("nsc", "model.nsc", "Nearest shrunken centroids"),
        ("svm", "model.svm", "SVM"),
    ),
    "continuous": (
        ("enet", "model.enet_regression", "Elastic net"),
        ("pls", "model.pls_regression", "PLS regression"),
    ),
}
_MODEL_KEYS = tuple(dict.fromkeys(key for group in MODELS.values() for key, _s, _l in group))
# the random forest as a comparison model when the primary model is another one (U12)
FOREST = {
    "classes": ("rf", "model.rf", "Random forest"),
    "continuous": ("rf", "model.rf_regression", "Random forest"),
}
TRANSFORMS = ("model.log", "model.scale", "model.impute_knn")
# NEW: estimators that depend on the scale of the features get a z-score fitted in the
# training fold when the main block has none (DESIGN §5.3: comparators with scaling;
# penalties, the RBF kernel, the shrinkage target and PLS components all weigh features
# by their variance - Hsu, Chang & Lin, LIBSVM practical guide [unverified]; van den
# Berg et al. 2006, BMC Genomics 7:142)
SCALE_SENSITIVE = (
    "model.enet",
    "model.svm",
    "model.lda",
    "model.enet_regression",
    "model.pls_regression",
)


@dataclass(frozen=True)
class Facts:
    """What the packages need to know about the project (from config and files)."""

    contrast: str | None = None
    outcome: str = "binary"  # of the headline comparison
    design: str = "independent"
    question: str | None = None  # research question of the headline comparison
    cohorts: dict[str, int] = field(default_factory=dict)  # question -> number of cohorts
    covariates: tuple[str, ...] = ()  # label-table covariates
    technical: tuple[str, ...] = ()  # technical fields with values in the measurements
    groupings: tuple[str, ...] = ()  # fields with >= 2 values for internal-external CV
    roles: dict[str, int] = field(default_factory=dict)  # reference samples per role
    has_order: bool = False  # run_order or acquired_at in the measurements
    has_missing: bool = False  # feature tables with missing values
    curves: bool = False  # the plan models the raw sensor curves (enose.curve)
    gcms: bool = False  # the plan builds GC-MS features (gcms.grid / gcms.targeted)
    importance: bool = False  # the plan has the importance step (id 'importance')


@dataclass(frozen=True)
class Context:
    """The current pipeline as the packages need it."""

    contrast: str | None
    outcome: str
    seed: int  # seed of the main CV block (equal outer folds for comparison models)
    cv: dict[str, Any]  # resolved main CV block (params, steps)
    first_features: str | None  # first node producing features (raw features)
    last_features: str | None  # node feeding the data set
    quick: bool = False


@dataclass(frozen=True)
class Input:
    key: str
    label: str
    kind: str  # fields | field | number | numbers | bool | count | file
    required: bool = False
    help: str = ""
    choices: Callable[[Facts], tuple[str, ...]] | None = None
    default: Any = None
    patterns: tuple[str, ...] = ()  # kind 'file': the file names offered
    check: Callable[[Any], str | None] | None = None  # a given value -> reason it fails


@dataclass(frozen=True)
class Addon:
    key: str
    label: str
    purpose: str
    cost: str  # what it adds to the run
    applies: Callable[[Facts], str | None]  # None: offered; else the reason why not
    steps: Callable[[Context, Facts, dict[str, Any]], list[dict[str, Any]]]
    inputs: tuple[Input, ...] = ()


# --- applicability -------------------------------------------------------------------
NO_COMPARISON = "Needs a comparison (card 'Comparison')."
ONLY_TWO = "Only for a comparison of two groups."
NOT_OUTCOME = "Not for this kind of outcome."
NOT_DESIGN = "Not for this study design."
NEEDS_THREE = "Needs three or more cohorts."
ONLY_CLASSES = "Only for groups or classes."
NO_TECHNICAL = "No technical field (device, batch, site) in the data."
NEEDS_CLINICAL = "Needs clinical fields in a label table (card 'Comparison')."
NEEDS_GROUPING = "Needs a field with several sites, devices or batches."
NO_REFERENCE = "No QC, blank or room-air samples among the measurements."
NO_MISSING = "No missing values in the feature tables."
NEEDS_COVARIATES = "Needs covariates in a label table."
NEEDS_CURVES = "Needs the raw sensor curves (card 'Analysis': raw sensor curves)."
NEEDS_TORCH = "Needs PyTorch: install breathlab with the extra 'deep'."
NEEDS_GCMS = "Needs GC-MS features (grid or targeted windows) and the importance step."
REASONS = (
    NEEDS_GCMS,
    NO_COMPARISON,
    ONLY_TWO,
    NOT_OUTCOME,
    NOT_DESIGN,
    NEEDS_THREE,
    ONLY_CLASSES,
    NO_TECHNICAL,
    NEEDS_CLINICAL,
    NEEDS_GROUPING,
    NO_REFERENCE,
    NO_MISSING,
    NEEDS_COVARIATES,
    NEEDS_CURVES,
    NEEDS_TORCH,
)  # translated in the UI


def _two_groups(f: Facts) -> str | None:
    if f.contrast is None:
        return NO_COMPARISON
    return None if f.outcome == "binary" else ONLY_TWO


def _cnn_applies(f: Facts) -> str | None:
    from breathlab.ml.cnn import torch_available

    if f.contrast is None:
        return NO_COMPARISON
    if f.outcome == "continuous":
        return ONLY_CLASSES
    if not f.curves:
        return NEEDS_CURVES
    return None if torch_available() else NEEDS_TORCH


def _any_comparison(f: Facts) -> str | None:
    return NO_COMPARISON if f.contrast is None else None


def _designs(*designs: str, outcomes: tuple[str, ...] = ("binary",)) -> Callable:
    def check(f: Facts) -> str | None:
        if f.contrast is None:
            return NO_COMPARISON
        if f.outcome not in outcomes:
            return NOT_OUTCOME
        if f.design not in designs:
            return NOT_DESIGN
        return None

    return check


# --- step builders ------------------------------------------------------------------------
def _x(name: str) -> str:
    return PREFIX + name


def _block(
    ctx: Context,
    block_id: str,
    step: str,
    child: str,
    label: str,
    data: str,
    primary: bool,
    transforms: bool = True,
) -> dict[str, Any]:
    """A CV block like the main one (same params and seed, so the same outer folds;
    with ``transforms`` copies of its in-fold transforms) with another estimator."""
    params = {k: v for k, v in (ctx.cv.get("params") or {}).items() if k not in ("label",)}
    params.update({"label": label, "primary": primary, "seed": ctx.seed})
    children = []
    for item in (ctx.cv.get("steps") or []) if transforms else []:
        if item.get("step", "").startswith("model.") and item.get("step") not in TRANSFORMS:
            continue  # the estimator; replaced below
        copied = copy.deepcopy(item)
        copied["id"] = f"{block_id}_{item['id']}"
        children.append(copied)
    if step in SCALE_SENSITIVE and not any(c.get("step") == "model.scale" for c in children):
        children.append({"id": f"{block_id}_scale", "step": "model.scale"})
    estimator: dict[str, Any] = {"id": f"{block_id}_{child}", "step": step}
    if ctx.quick and step in ("model.rf", "model.rf_regression"):
        estimator["params"] = {"n_estimators": 50}  # as template:smoke does for model.rf
    children.append(estimator)
    return {
        "id": block_id,
        "step": "model.nested_cv",
        "before": ANCHOR,
        "inputs": {"data": data},
        "params": params,
        "steps": children,
    }


def _cnn(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    block = _block(ctx, _x("cv_cnn"), "model.cnn", "cnn", "CNN", "data", False)
    epochs = values.get("epochs")
    if epochs:
        block["steps"][-1]["params"] = {"epochs": int(epochs)}
    if ctx.quick and not epochs:
        # NEW: quick check only (a function test, not an estimate): few epochs, the
        # small network
        block["steps"][-1]["params"] = {"epochs": 30, "grid": {"width": [0.25]}}
    compare = {
        "id": _x("compare_cnn"),
        "step": "compare.models",
        "before": ANCHOR,
        "inputs": {"cv": ["cv", block["id"]]},
    }
    return [block, compare]


def comparison_models(outcome: str, primary: str | None = None) -> dict[str, str]:
    """The models "Other models" can compare (key -> label), without ``primary``."""
    group = "continuous" if outcome == "continuous" else "classes"
    found = {key: label for key, _step, label in (FOREST[group], *MODELS[group])}
    found.pop(primary or "", None)
    return found


def primary_estimator(cv: dict[str, Any]) -> str | None:
    """The estimator step of a CV block (its last child that is no transform)."""
    steps = [c.get("step", "") for c in cv.get("steps") or []]
    found = [s for s in steps if s.startswith("model.") and s not in TRANSFORMS]
    return found[-1] if found else None


def _models(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    group = "continuous" if f.outcome == "continuous" else "classes"
    primary = primary_estimator(ctx.cv)
    models = [m for m in MODELS[group] if m[1] != primary]
    if primary != FOREST[group][1]:
        models.insert(0, FOREST[group])
    which = values.get("which")
    if which:  # the comparison models chosen (R11); none given: all of them
        models = [m for m in models if m[0] in which]
    if not models:
        return []
    blocks = [
        _block(ctx, _x(f"cv_{key}"), step, key, label, "data", False) for key, step, label in models
    ]
    compare: dict[str, Any] = {
        "id": _x("compare"),
        "step": "compare.models",
        "before": ANCHOR,
        "inputs": {"cv": ["cv", *[b["id"] for b in blocks]]},
    }
    thresholds = values.get("thresholds") or []
    if thresholds and f.outcome == "binary":
        compare["params"] = {"thresholds": list(thresholds)}
    return [*blocks, compare]


def _calibration(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": "cv", "params": {"calibration": "sigmoid"}}]


def _decision_curve(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": _x("decision_curve"),
            "step": "eval.decision_curve",
            "before": ANCHOR,
            "inputs": {"cv": "cv"},
        }
    ]


def _effects(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"parametric": True}
    if values.get("equivalence") is not None:
        params["equivalence"] = float(values["equivalence"])
    return [{"id": "univariate", "params": params}]


def _adjusted(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": _x("adjusted"),
            "step": "explain.adjusted",
            "before": ANCHOR,
            "inputs": {"data": "data"},
            "params": {"covariates": list(values.get("covariates") or [])},
        }
    ]


def _within(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": _x("within"),
            "step": "explain.within",
            "before": ANCHOR,
            "inputs": {"features": ctx.last_features, "cohorts": "cohorts"},
            "params": {"contrast": ctx.contrast},
        }
    ]


def _mixed(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"id": _x("mixed"), "step": "explain.mixed", "before": ANCHOR, "inputs": {"data": "data"}}
    ]


def _correlation(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"contrast": ctx.contrast}
    if values.get("covariates"):
        params["covariates"] = list(values["covariates"])
    return [
        {
            "id": _x("correlation"),
            "step": "explain.correlation",
            "before": ANCHOR,
            "inputs": {"features": ctx.last_features, "cohorts": "cohorts"},
            "params": params,
        }
    ]


def _several(f: Facts) -> str | None:
    return None if any(n >= 3 for n in f.cohorts.values()) else NEEDS_THREE


def _cohorts(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    question = next(q for q, n in f.cohorts.items() if n >= 3)
    wiring = {"features": ctx.last_features, "cohorts": "cohorts"}
    return [
        {
            "id": _x("cohorts"),
            "step": "describe.cohorts",
            "before": ANCHOR,
            "inputs": wiring,
            "params": {"question": question},
        },
        {
            "id": _x("kruskal"),
            "step": "explain.kruskal",
            "before": ANCHOR,
            "inputs": wiring,
            "params": {"question": question},
        },
    ]


def _technical(f: Facts) -> str | None:
    if f.contrast is None:
        return NO_COMPARISON
    if f.outcome not in ("binary", "multiclass"):
        return ONLY_CLASSES
    return None if f.technical else NO_TECHNICAL


def _balance(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": _x("balance"),
            "step": "qc.balance",
            "before": ANCHOR,
            "inputs": {"cohorts": "cohorts", "measurements": "measurements"},
            "params": {"fields": list(values.get("fields") or f.technical)},
        }
    ]


def _clinical_applies(f: Facts) -> str | None:
    reason = _two_groups(f)
    if reason:
        return reason
    return None if f.covariates else NEEDS_CLINICAL


def _clinical(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    fields = list(values.get("fields") or [])
    clinical = {
        "id": _x("clinical"),
        "step": "features.clinical",
        "before": ANCHOR,
        "inputs": {"features": ctx.last_features},
        "params": {"fields": fields},
    }
    combined = {
        "id": _x("combined"),
        "step": "features.join",
        "before": ANCHOR,
        "inputs": {"features": [ctx.last_features, _x("clinical")]},
    }
    datasets = [
        {
            "id": _x(f"data_{name}"),
            "step": "model.dataset",
            "before": ANCHOR,
            "inputs": {"features": source, "cohorts": "cohorts"},
            "params": {"contrast": ctx.contrast, "missing": "drop_rows"},
        }
        for name, source in (("clinical", _x("clinical")), ("combined", _x("combined")))
    ]
    # the clinical baseline is the reference of this comparison (primary within it)
    # no copies of the breath filters: a prevalence filter would drop clinical indicators
    baseline = _block(
        ctx,
        _x("cv_clinical"),
        "model.enet",
        "enet",
        "Clinical baseline",
        _x("data_clinical"),
        True,
        transforms=False,
    )
    both = _block(
        ctx,
        _x("cv_combined"),
        "model.enet",
        "enet",
        "Breath + clinical",
        _x("data_combined"),
        False,
        transforms=False,
    )
    compare: dict[str, Any] = {
        "id": _x("compare_clinical"),
        "step": "compare.models",
        "before": ANCHOR,
        "inputs": {"cv": [_x("cv_clinical"), _x("cv_combined")]},
    }
    if values.get("thresholds"):
        compare["params"] = {"thresholds": list(values["thresholds"])}
    return [clinical, combined, *datasets, baseline, both, compare]


def _groupings(f: Facts) -> str | None:
    reason = _two_groups(f)
    if reason:
        return reason
    return None if f.groupings else NEEDS_GROUPING


def _internal_external(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": _x("internal_external"),
            "step": "eval.internal_external",
            "before": ANCHOR,
            "inputs": {"data": "data", "cv": "cv"},
            "params": {"field": values.get("field")},
        }
    ]


def _qc_applies(f: Facts) -> str | None:
    return None if f.roles else NO_REFERENCE


def _qc(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    anchor = ctx.first_features
    source = ctx.first_features

    def chain(item: dict[str, Any]) -> None:
        nonlocal anchor, source
        steps.append({**item, "after": anchor})
        anchor = source = item["id"]

    if values.get("drift") and f.roles.get("qc") and f.has_order:
        # rows outside the QC range stop the run with their count (never dropped silently)
        params: dict[str, Any] = {}
        if values.get("skip_first"):
            params["skip_first"] = int(values["skip_first"])
        chain(
            {"id": _x("qc_drift"), "step": "features.qc_drift", "params": params}
            if params
            else {"id": _x("qc_drift"), "step": "features.qc_drift"}
        )
    if values.get("filter") and f.roles.get("qc"):
        chain({"id": _x("qc_filter"), "step": "features.qc_filter"})
    if values.get("room_air") and f.roles.get("room_air"):
        chain({"id": _x("room_air"), "step": "features.room_air"})
    if f.roles.get("qc"):
        steps.append(
            {
                "id": _x("qc_samples"),
                "step": "qc.samples",
                "before": ANCHOR,
                "inputs": {"features": source},
            }
        )
    return steps


def _missing_applies(f: Facts) -> str | None:
    return None if f.has_missing else NO_MISSING


def _missing(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    children = ctx.cv.get("steps") or []
    first = children[0]["id"] if children else None
    impute: dict[str, Any] = {"id": _x("impute"), "step": "model.impute_knn"}
    if first is not None:
        impute["before"] = first
    return [
        {"id": "data", "params": {"missing": "keep"}},
        {"id": "cv", "steps": [impute]},
    ]


def _export(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": _x("export"),
            "step": "features.export",
            "before": ANCHOR,
            "inputs": {"features": ctx.last_features},
        }
    ]


def _annotate_applies(f: Facts) -> str | None:
    if not (f.gcms and f.importance):
        return NEEDS_GCMS
    return NO_COMPARISON if f.contrast is None else None


# NEW: a display choice like the top-10 overlap of M27 (sensitivity.TOP_K), not an
# analysis value; the annotation is descriptive and never feeds the model (dev log U14 B)
ANNOTATE_TOP = 10


# why a library file cannot be used (translated in the UI)
NO_LIBRARY = "no file given"
NOT_ABSOLUTE = "give the full path of the library file"
NO_FILE = "the file does not exist"
UNREADABLE = "the file cannot be read as an MSP library"
NO_SPECTRUM = (
    "no spectrum found (an MSP library has 'Name:', 'Num Peaks:' and m/z - intensity pairs)"
)
LIBRARY_PROBLEMS = (NO_LIBRARY, NOT_ABSOLUTE, NO_FILE, UNREADABLE, NO_SPECTRUM)


def library_facts(path: Any) -> tuple[int, int] | str:
    """(spectra, spectra with a retention index) of an MSP library, else the reason it
    cannot be used (counts only: no compound is shown)."""
    from pathlib import Path

    from breathlab.annotate import read_msp

    if not path:
        return NO_LIBRARY
    file = Path(str(path)).expanduser()
    if not file.is_absolute():
        return NOT_ABSOLUTE
    if not file.is_file():
        return NO_FILE
    try:
        entries = read_msp(file)
    except (OSError, ValueError):
        return UNREADABLE
    if not entries:
        return NO_SPECTRUM
    return len(entries), sum(1 for e in entries if e.ri is not None)


def _library_problem(path: Any) -> str | None:
    found = library_facts(path)
    return found if isinstance(found, str) else None


def _annotate(ctx: Context, f: Facts, values: dict[str, Any]) -> list[dict[str, Any]]:
    from pathlib import Path

    params: dict[str, Any] = {
        "library": str(Path(str(values["library"])).expanduser()),
        "top": int(values.get("top") or ANNOTATE_TOP),
        "importance": "importance",
    }
    if values.get("candidates"):
        params["candidates"] = int(values["candidates"])
    if values.get("ri_tolerance"):
        params["ri_tolerance"] = float(values["ri_tolerance"])
    return [
        {
            "id": _x("annotate"),
            "step": "explain.annotate",
            "before": ANCHOR,
            "inputs": {"features": ctx.last_features},
            "params": params,
        }
    ]


# follow-up no. 19 (dev log M25 F): said where the QC limits are used
QC_LIMITS = (
    "The QC limits (RSD, D-ratio, detection) are conventions of biofluid metabolomics "
    "(Broadhurst et al. 2018), not validated for breath."
)


ADDONS: tuple[Addon, ...] = (
    # applied in this order; 'missing' first so the comparison blocks copy the imputation
    Addon(
        "missing",
        "Missing values",
        "Values below the detection limit or missing are imputed inside each training "
        "fold (k nearest neighbours, Do et al. 2018).",
        "a little time per fold",
        _missing_applies,
        _missing,
    ),
    Addon(
        "models",
        "Other models",
        "Do other models separate the groups better? Elastic net, shrinkage LDA, nearest "
        "shrunken centroids and an SVM on the same persons, compared with the main model.",
        "+1 cross-validation per model",
        _any_comparison,
        _models,
        (
            Input(
                "which",
                "Models to compare",
                "fields",
                help="Leave empty to compare all of them.",
                choices=lambda f: comparison_models(f.outcome),
            ),
            Input(
                "thresholds",
                "Risk thresholds for the net benefit (optional, e.g. 0.3, 0.5)",
                "numbers",
                help="A clinical choice: the risk above which a person would be treated. "
                "Leave empty to compare the AUC only.",
            ),
        ),
    ),
    Addon(
        "cnn",
        "Convolutional network (CNN)",
        "Does a deep network on the sensor curves do better? A 1D convolutional network "
        "(FCN, Wang et al. 2017) on the same persons, compared with the main model.",
        "+1 cross-validation; slow: hours for a full analysis",
        _cnn_applies,
        _cnn,
        (
            Input(
                "epochs",
                "Training epochs",
                "count",
                help="How often the network goes through the training data. More epochs: "
                "it can fit more closely (and over-fit), the run takes proportionally "
                "longer. Default 300 (the review of Ismail Fawaz et al. 2019 used 2000; "
                "fewer here for the run time, DESIGN 9 U9 F). The width of the network is "
                "chosen by the inner cross-validation.",
                default=300,
            ),
        ),
    ),
    Addon(
        "calibration",
        "Calibrated probabilities",
        "The model's probabilities are calibrated inside each training fold (sigmoid).",
        "a little time per fold",
        _two_groups,
        _calibration,
    ),
    Addon(
        "decision_curve",
        "Decision curve",
        "Net benefit of using the model over the range of risk thresholds.",
        "seconds",
        _two_groups,
        _decision_curve,
    ),
    Addon(
        "effects",
        "Effect sizes and equivalence",
        "Hedges' g with Welch's test next to the rank-based effects; with a bound, an "
        "equivalence test shows which features do not differ.",
        "seconds",
        _designs("independent", "repeated"),
        _effects,
        (
            Input(
                "equivalence",
                "Equivalence bound for Cliff's delta (optional, e.g. 0.147)",
                "number",
                help="The largest difference you would call no difference. Without a bound "
                "no equivalence test is run.",
            ),
        ),
    ),
    Addon(
        "adjusted",
        "Adjusted for covariates",
        "Is a difference still there after adjusting for age, sex, smoking ...? A linear "
        "model per feature.",
        "seconds",
        lambda f: (
            _designs("independent", "repeated")(f) or (None if f.covariates else NEEDS_COVARIATES)
        ),
        _adjusted,
        (
            Input(
                "covariates",
                "Adjust for",
                "fields",
                required=True,
                choices=lambda f: f.covariates,
            ),
        ),
    ),
    Addon(
        "within",
        "Within-person tests",
        "Each person compared with themselves (Wilcoxon signed-rank, Friedman).",
        "seconds",
        _designs("paired", "crossover", outcomes=("binary", "multiclass")),
        _within,
    ),
    Addon(
        "mixed",
        "Mixed models / time course",
        "A linear mixed model per feature with a random effect per person (group x time "
        "for repeated measurements).",
        "minutes",
        _designs("paired", "repeated", "crossover"),
        _mixed,
    ),
    Addon(
        "correlation",
        "Correlation with the value",
        "Spearman's correlation of every feature with the continuous outcome.",
        "seconds",
        _designs("independent", "repeated", outcomes=("continuous",)),
        _correlation,
        (
            Input(
                "covariates",
                "Partial correlation adjusted for (optional)",
                "fields",
                choices=lambda f: f.covariates,
            ),
        ),
    ),
    Addon(
        "cohorts",
        "Three or more cohorts",
        "Characteristics and a Kruskal-Wallis test per feature across all cohorts of the question.",
        "seconds",
        _several,
        _cohorts,
    ),
    Addon(
        "balance",
        "Balance of devices, batches, sites",
        "Is a device, batch or site used mostly by one group?",
        "seconds",
        _technical,
        _balance,
        (
            Input(
                "fields",
                "Fields to check",
                "fields",
                required=True,
                choices=lambda f: f.technical,
                default="all",
            ),
        ),
    ),
    Addon(
        "clinical",
        "Added value over clinical data",
        "Does breath add to what the clinic already knows? A clinical baseline and breath "
        "+ clinical on the same persons.",
        "+2 cross-validations",
        _clinical_applies,
        _clinical,
        (
            Input(
                "fields",
                "Clinical fields of the baseline",
                "fields",
                required=True,
                choices=lambda f: f.covariates,
            ),
            Input(
                "thresholds",
                "Risk thresholds for the net benefit (optional)",
                "numbers",
                help="A clinical choice; leave empty to compare the AUC only.",
            ),
        ),
    ),
    Addon(
        "internal_external",
        "Internal-external validation",
        "The model is trained without one site, device or batch and tested on it, in turn.",
        "+1 fit per site / device / batch",
        _groupings,
        _internal_external,
        (
            Input(
                "field",
                "Leave out in turn",
                "field",
                required=True,
                choices=lambda f: f.groupings,
            ),
        ),
    ),
    Addon(
        "qc",
        "QC, blank and room-air samples",
        "Precision of every feature in the QC samples; optionally a QC filter, drift "
        "correction and a filter against room air. " + QC_LIMITS,
        "seconds to minutes",
        _qc_applies,
        _qc,
        (
            Input("filter", "Keep only features measured reproducibly (QC filter)", "bool"),
            Input("drift", "Correct the drift within each batch (QC-RLSC)", "bool"),
            Input(
                "skip_first",
                "Conditioning QC injections to leave out per batch",
                "count",
                help="Dunn et al. 2011: 3 for GC-MS, 8 for LC-MS; 0 when the lab runs none.",
                default=0,
            ),
            Input("room_air", "Keep only features that come from breath (room air)", "bool"),
        ),
    ),
    Addon(
        "annotate",
        "Which compound could it be? (GC-MS library candidates)",
        "The most important GC-MS features are matched against a spectral library you "
        "give (mean apex spectrum, cosine similarity). Descriptive only: a candidate is a "
        "putative annotation (MSI level 2), not an identification, and never feeds the model.",
        "seconds to minutes (every library spectrum is scored)",
        _annotate_applies,
        _annotate,
        (
            Input(
                "library",
                "Spectral library (MSP file)",
                "file",
                required=True,
                help="Nothing is shipped: libraries have their own licences (MassBank and "
                "MoNA export MSP; NIST libraries can be exported by their owners).",
                patterns=("*.msp", "*.MSP", "*.txt"),
                check=_library_problem,
            ),
            Input(
                "top",
                "Number of most important features",
                "count",
                help="The features chosen by model importance (outcome-dependent, so the "
                "result is descriptive only). Default 10, a display choice.",
                default=ANNOTATE_TOP,
            ),
            Input(
                "candidates",
                "Candidates per feature",
                "count",
                help="Library matches listed per feature. Default 3.",
                default=3,
            ),
            Input(
                "ri_tolerance",
                "Retention-index tolerance (optional)",
                "number",
                help="Candidates whose retention index differs by more are dropped. No "
                "default: it depends on the column and the method; leave empty when the "
                "runs or the library have no retention index.",
            ),
        ),
    ),
    Addon(
        "export",
        "Export the features",
        "The feature matrix as Parquet / CSV with a data package description.",
        "seconds",
        lambda f: None,
        _export,
    ),
)
BY_KEY = {a.key: a for a in ADDONS}


def missing_inputs(addon: Addon, values: dict[str, Any]) -> list[str]:
    """Labels of required inputs without a value, or with a value their check refuses."""
    out = []
    for item in addon.inputs:
        value = values.get(item.key)
        if (item.required and not value) or (
            value and item.check is not None and item.check(value) is not None
        ):
            out.append(item.label)
    return out


# --- raw sensor values (a required answer, not a package) ---------------------------------
RATIO_STEP = "ratio"  # not an add-on: a required answer (no x_ prefix)


def raw_sources(config: Any) -> int:
    """Sources whose format description says the values are raw sensor values."""
    return len(_raw_readers(config))


def _raw_readers(config: Any) -> list[str]:
    """Readers of the sources whose format says the values are raw sensor values."""
    from breathlab.io.formats.library import description_for

    formats = getattr(config, "formats", None) or {}
    found = []
    for source in getattr(config, "sources", []) or []:
        reader = getattr(source, "reader", None)
        description = (formats.get(reader) or description_for(reader)) if reader else None
        if description is not None and description.value.quantity == "raw":
            found.append(reader)
    return found


def remembered_signal(state: Any) -> str | None:
    """What raw values are, as answered in an earlier project for files of the same
    format (``io/formats/usage.py``); None unless every raw source has the same answer."""
    from breathlab.io.formats.usage import usage_of

    loaded = getattr(state, "loaded", None)
    readers = _raw_readers(loaded.config) if loaded is not None else []
    answers = {usage_of(reader).raw_signal for reader in readers}
    return answers.pop() if len(answers) == 1 else None


def remember_signal(state: Any, signal: str) -> None:
    """Keep the answer for the next project with files of these formats."""
    from breathlab.io.formats.usage import remember

    loaded = getattr(state, "loaded", None)
    for reader in _raw_readers(loaded.config) if loaded is not None else []:
        remember(reader, raw_signal=signal)


RAW_CHOICES = {
    "resistance": "Resistances (ohm): G/G0 = R0 / R",
    "conductance": "Conductances: G/G0 = G / G0",
}


def stated_signal(state: Any) -> str | None:
    """What raw values are, as the project's own ``enose.ratio`` step states it (None:
    the project has no such step)."""
    pipeline = state.raw.get("pipeline") or {}
    old = next(
        (
            s
            for s in pipeline.get("steps") or []
            if isinstance(s, dict) and s.get("id") == RATIO_STEP
        ),
        None,
    )
    return ((old or {}).get("params") or {}).get("signal")


def raw_ratio_step(state: Any, signal: str | None = None) -> dict[str, Any] | None:
    """``enose.ratio`` for sources with raw sensor values (dev log U8 part C): the
    step stays as chosen; ``signal`` sets a new answer."""
    chosen = signal or stated_signal(state) or remembered_signal(state)
    if chosen is None:
        return None
    return {
        "id": RATIO_STEP,
        "step": "enose.ratio",
        "after": "signals",
        "params": {"signal": chosen, "resample": True},
    }


# --- facts and context from the project ---------------------------------------------------
def facts_of(config: Any, found: Any = None) -> Facts:
    """Facts from the run config and (optional) the data profile of the project
    (``breathlab.profile``): what the data hold comes from the profile, what the plan
    does from the config."""
    contrasts = list(getattr(config, "contrasts", []) or [])
    head = next((c for c in contrasts if c.role == "headline"), contrasts[0] if contrasts else None)
    question = None
    if head is not None and head.case:
        question = str(head.case[0]).partition(".")[0]
    cohorts = {
        str(q): len(spec.rules) if spec.rules else 0
        for q, spec in (getattr(config, "cohorts", {}) or {}).items()
    }
    covariates = tuple(
        dict.fromkeys(c for t in getattr(config, "tables", []) or [] for c in t.covariates)
    )
    technical: tuple[str, ...] = found.technical if found is not None else ()
    groupings: tuple[str, ...] = found.groupings if found is not None else ()
    roles: dict[str, int] = dict(found.roles) if found is not None else {}
    has_order = bool(found is not None and found.has_order)
    has_missing = bool(found is not None and found.has_missing)
    return Facts(
        contrast=head.name if head is not None else None,
        outcome=head.outcome if head is not None else "binary",
        design=head.design if head is not None else "independent",
        question=question,
        cohorts=cohorts,
        covariates=covariates,
        technical=technical,
        groupings=groupings,
        roles=roles,
        has_order=has_order,
        has_missing=has_missing,
        curves=_models_curves(config),
        gcms=bool(_plan_steps(config) & {"gcms.grid", "gcms.targeted"}),
        importance=_has_importance(config),
    )


def _walk(steps: Any) -> Any:
    for step in steps or []:
        yield step
        yield from _walk(getattr(step, "steps", None))


def _plan_steps(config: Any) -> set[str]:
    """The step types of the plan (also inside blocks)."""
    pipeline = getattr(config, "pipeline", None)
    return {str(getattr(s, "step", "")) for s in _walk(getattr(pipeline, "steps", []))}


def _has_importance(config: Any) -> bool:
    pipeline = getattr(config, "pipeline", None)
    return any(
        getattr(s, "id", None) == "importance" and getattr(s, "step", None) == "explain.importance"
        for s in getattr(pipeline, "steps", []) or []
    )


def _models_curves(config: Any) -> bool:
    """Whether the plan builds the raw sensor curves (the input of model.cnn)."""
    return "enose.curve" in _plan_steps(config)


def _feature_nodes(pipeline: Any) -> tuple[str | None, str | None]:
    """(first, last) node of the feature chain that feeds the data set ``data``."""
    by_id = {n.id: n for n in pipeline.nodes}
    data = by_id.get("data")
    if data is None:
        return None, None
    edges = data.inputs.get("features") or []
    if not edges:
        return None, None
    last = edges[0].source
    current = last
    while True:
        node = by_id.get(current)
        upstream = (node.inputs.get("features") if node is not None else None) or []
        if not upstream or upstream[0].type_name != "FeatureMatrix":
            return current, last
        current = upstream[0].source


def context_of(state: Any) -> Context | None:
    """The context of the current (template-based) pipeline; None when it cannot be
    compiled or has no main CV block."""
    from breathlab.pipeline.executor import derive_seed
    from breathlab.pipeline.graph import compile_pipeline

    loaded = getattr(state, "loaded", None)
    if loaded is None:
        return None
    config = loaded.config
    pipeline = getattr(state, "pipeline", None) or compile_pipeline(config.pipeline)
    cv = next((s for s in state.resolved_steps() if s.get("id") == "cv"), None)
    if cv is None:
        return None
    first, last = _feature_nodes(pipeline)
    use = (state.raw.get("pipeline") or {}).get("use") or []
    contrasts = list(config.contrasts)
    head = next((c for c in contrasts if c.role == "headline"), contrasts[0] if contrasts else None)
    return Context(
        contrast=head.name if head is not None else None,
        outcome=head.outcome if head is not None else "binary",
        seed=derive_seed(config.seed, "cv") % (2**31),
        cv=cv,
        first_features=first,
        last_features=last,
        quick="template:smoke" in (use if isinstance(use, list) else [use]),
    )


# --- reading and writing the project -------------------------------------------------------
def _overrides(state: Any) -> list[dict[str, Any]]:
    pipeline = state.raw.get("pipeline") or {}
    return [s for s in pipeline.get("steps") or [] if isinstance(s, dict)]


def find_step(steps: list[dict[str, Any]], step_id: str) -> dict[str, Any] | None:
    return next((s for s in steps if s.get("id") == step_id), None)


def _compared_models(steps: list[dict[str, Any]]) -> list[str] | None:
    """The comparison models of "Other models" when they are a choice (R11); None when
    all of them are compared."""
    by_id = {s.get("id"): s for s in steps}
    blocks = {
        key: by_id[_x(f"cv_{key}")] for key in ("rf", *_MODEL_KEYS) if _x(f"cv_{key}") in by_id
    }
    if not blocks:
        return None
    children = [c.get("step") or "" for b in blocks.values() for c in b.get("steps") or []]
    group = "continuous" if any(s.endswith("_regression") for s in children) else "classes"
    # all of them: every model of the group but the primary one
    return None if len(blocks) >= len(MODELS[group]) else sorted(blocks)


def current(state: Any) -> dict[str, dict[str, Any]]:
    """The packages switched on and their inputs, read back from the overrides."""
    steps = _overrides(state)
    out: dict[str, dict[str, Any]] = {}
    cv = find_step(steps, "cv") or {}
    if (cv.get("params") or {}).get("calibration") == "sigmoid":
        out["calibration"] = {}
    if any(c.get("id") == _x("impute") for c in cv.get("steps") or []):
        out["missing"] = {}
    univariate = (find_step(steps, "univariate") or {}).get("params") or {}
    if univariate.get("parametric"):
        out["effects"] = {"equivalence": univariate.get("equivalence")}
    params = {s["id"]: s.get("params") or {} for s in steps}
    if _x("compare") in params:
        out["models"] = {"thresholds": params[_x("compare")].get("thresholds") or []}
        which = _compared_models(steps)
        if which is not None:
            out["models"]["which"] = which
    if _x("compare_cnn") in params:
        cnn = find_step(steps, _x("cv_cnn")) or {}
        child = next((c for c in cnn.get("steps") or [] if c.get("id") == _x("cv_cnn_cnn")), {})
        net = child.get("params") or {}
        # the quick check's own values (they come with a fixed grid) are not the user's
        epochs = None if "grid" in net else net.get("epochs")
        out["cnn"] = {"epochs": epochs} if epochs else {}
    if _x("adjusted") in params:
        out["adjusted"] = {"covariates": params[_x("adjusted")].get("covariates") or []}
    for key in ("decision_curve", "within", "mixed", "export"):
        if _x(key) in params:
            out[key] = {}
    if _x("correlation") in params:
        out["correlation"] = {"covariates": params[_x("correlation")].get("covariates") or []}
    if _x("kruskal") in params:
        out["cohorts"] = {}
    if _x("balance") in params:
        out["balance"] = {"fields": params[_x("balance")].get("fields") or []}
    if _x("compare_clinical") in params:
        out["clinical"] = {
            "fields": params.get(_x("clinical"), {}).get("fields") or [],
            "thresholds": params[_x("compare_clinical")].get("thresholds") or [],
        }
    if _x("annotate") in params:
        given = params[_x("annotate")]
        out["annotate"] = {
            "library": given.get("library"),
            "top": given.get("top"),
            "candidates": given.get("candidates", 3),
            "ri_tolerance": given.get("ri_tolerance"),
        }
    if _x("internal_external") in params:
        out["internal_external"] = {"field": params[_x("internal_external")].get("field")}
    if _x("qc_samples") in params or any(
        k in params for k in (_x("qc_drift"), _x("qc_filter"), _x("room_air"))
    ):
        drift = params.get(_x("qc_drift"))
        out["qc"] = {
            "filter": _x("qc_filter") in params,
            "drift": drift is not None,
            "skip_first": (drift or {}).get("skip_first", 0),
            "room_air": _x("room_air") in params,
        }
    return out


def _strip(state: Any) -> None:
    """Remove every package override (x_ steps, x_ children, the package params)."""
    pipeline = state.raw.get("pipeline") or {}
    kept = []
    for step in pipeline.get("steps") or []:
        if not isinstance(step, dict) or str(step.get("id", "")).startswith(PREFIX):
            continue
        step = copy.deepcopy(step)
        if step.get("id") == "cv":
            (step.get("params") or {}).pop("calibration", None)
            step["steps"] = [
                c for c in step.get("steps") or [] if not str(c.get("id", "")).startswith(PREFIX)
            ]
        if step.get("id") == "univariate":
            for key in ("parametric", "equivalence"):
                (step.get("params") or {}).pop(key, None)
        if step.get("id") == "data":
            (step.get("params") or {}).pop("missing", None)
        step = {k: v for k, v in step.items() if v not in ({}, [], None) or k == "id"}
        if set(step) - {"id"}:
            kept.append(step)
    if pipeline:
        pipeline["steps"] = kept
        if not kept:
            pipeline.pop("steps")


def _merge(steps: list[dict[str, Any]], item: dict[str, Any]) -> None:
    """Add one override; an override of an existing id is merged (params, children)."""
    existing = find_step(steps, item["id"])
    if existing is None:
        steps.append(item)
        return
    if "params" in item:
        existing.setdefault("params", {}).update(item["params"])
    if "steps" in item:
        existing.setdefault("steps", []).extend(item["steps"])


def apply(
    state: Any, chosen: dict[str, dict[str, Any]], facts: Facts, check: bool = True
) -> list[str]:
    """Write the chosen packages (key -> input values) into the project; returns the
    packages left out (not applicable or without a required input). ``check=False``
    re-applies packages chosen before (the analysis choice changed; the files were
    checked when they were chosen)."""
    _strip(state)
    state._changed()
    skipped = []
    for addon in ADDONS:  # registry order: 'missing' before the comparison blocks
        if addon.key not in chosen:
            continue
        values = chosen[addon.key]
        not_offered = check and addon.applies(facts) is not None
        if not_offered or missing_inputs(addon, values):
            skipped.append(addon.key)
            continue
        ctx = context_of(state)
        if ctx is None:
            skipped.append(addon.key)
            continue
        pipeline = state.raw.setdefault("pipeline", {})
        steps = pipeline.setdefault("steps", [])
        for item in addon.steps(ctx, facts, values):
            _merge(steps, copy.deepcopy(item))
        state._changed()
    return skipped


def all_that_apply(facts: Facts) -> dict[str, dict[str, Any]]:
    """Every applicable package with its defaults - required inputs are left empty
    when they have no default ('fields' defaults to every choice only where stated)."""
    out: dict[str, dict[str, Any]] = {}
    for addon in ADDONS:
        if addon.applies(facts) is not None:
            continue
        values: dict[str, Any] = {}
        for item in addon.inputs:
            if item.default == "all" and item.choices is not None:
                values[item.key] = list(item.choices(facts))
            elif item.default is not None:
                values[item.key] = item.default
            elif item.kind == "bool":
                values[item.key] = True
        out[addon.key] = values
    return out
