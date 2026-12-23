"""Analysis settings of the guided path (dev log U10): the parameters that decide how
an analysis is estimated, each with what it does, why its default and the source.

A registry plus reading and writing the project's overrides (the form is
``ui/settings_view.py``). Bounds and choices come from the
step's parameter model, so the form accepts exactly what the step accepts. A value set
here is an override in ``pipeline.steps`` and wins over the templates (also over the
quick check); it survives a new choice of analysis (``guide.set_analysis``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError


@dataclass(frozen=True)
class Setting:
    key: str  # "<step id>.<param>" or "<step id>.<child id>.<param>"
    step_type: str  # registered step whose parameter model holds the field
    step: str  # step id in the plan
    param: str
    label: str
    what: str  # what it does, in plain words
    why: str  # why the default, with its source
    child: str | None = None  # nested step id (e.g. the forest inside the CV block)
    group: str = "Cross-validation"


SETTINGS: tuple[Setting, ...] = (
    Setting(
        "cv.outer_k",
        "model.nested_cv",
        "cv",
        "outer_k",
        "Test folds (outer)",
        "The persons are split into this many parts. Each part is predicted once by a "
        "model trained on the other parts, so every person is scored by a model that "
        "never saw them. More folds: larger training parts and a longer run.",
        "Default 5. In small studies with many features 5- and 10-fold cross-validation "
        "have the lowest error of the estimate (Molinaro et al. 2005).",
    ),
    Setting(
        "cv.outer_repeats",
        "model.nested_cv",
        "cv",
        "outer_repeats",
        "Repeats of the split",
        "The split into folds is drawn again this many times in a new random order and "
        "the results are pooled. More repeats: the result depends less on one lucky or "
        "unlucky split; the run takes proportionally longer.",
        "Default 20, a choice of breathlab without a source. Repeating the cross-validation is "
        "recommended because one split alone varies (Krstajic et al. 2014, J Cheminform "
        "6:10).",
    ),
    Setting(
        "cv.inner_k",
        "model.nested_cv",
        "cv",
        "inner_k",
        "Folds for tuning (inner)",
        "Inside every training part the model's own settings (e.g. the depth of the "
        "trees) are chosen by a further cross-validation with this many folds - never "
        "with the test part. This keeps the result honest (nested cross-validation).",
        "Default 5, as the outer folds (Molinaro et al. 2005). Nested cross-validation: "
        "Varma & Simon 2006; Cawley & Talbot 2010.",
    ),
    Setting(
        "cv.threshold",
        "model.nested_cv",
        "cv",
        "threshold",
        "Rule for the decision threshold",
        "How the model's score becomes 'case' or 'control'. min_sensitivity: the "
        "threshold that finds at least the minimum share of cases with the fewest false "
        "alarms; youden: the best sum of sensitivity and specificity; f1: the best F1 "
        "score. Chosen in the training part only. The AUC does not depend on it.",
        "Default min_sensitivity (DESIGN 5.3): a screening test should miss few cases. "
        "A threshold chosen from the data is reported as such (STARD 2015).",
    ),
    Setting(
        "cv.min_sensitivity",
        "model.nested_cv",
        "cv",
        "min_sensitivity",
        "Minimum sensitivity",
        "The share of cases the threshold must find (rule min_sensitivity), e.g. 0.9 = "
        "nine of ten cases.",
        "Default 0.9 (DESIGN 5.3), a choice of breathlab without a source. A clinical "
        "choice: set what the intended use of the test needs.",
    ),
    Setting(
        "cv.evaluation_unit",
        "model.nested_cv",
        "cv",
        "evaluation_unit",
        "What counts once in the evaluation",
        "occasion: the repeat measurements of one sampling occasion are fitted as single "
        "rows, but scored as one (their mean score), so an occasion with more repeats "
        "does not weigh more. row: every measurement counts on its own.",
        "Default occasion (DESIGN 9, nested CV version 2): technical repeats are not "
        "independent observations.",
    ),
    # the cores of a run are set per computer since R8 (resources.py, Run screen)
    Setting(
        "cv.rf.n_estimators",
        "model.rf",
        "cv",
        "n_estimators",
        "Trees in the random forest",
        "More trees give steadier predictions; beyond a few hundred the gain is small "
        "and the run gets longer.",
        "Default 500, fixed and not tuned: the number of trees is set to a large number "
        "that is computationally feasible (Probst & Boulesteix 2018).",
        child="rf",
        group="Model",
    ),
    Setting(
        "auc.n_boot",
        "eval.auc",
        "auc",
        "n_boot",
        "Bootstrap draws for the confidence interval",
        "The 95 % interval of the AUC comes from drawing persons with replacement this "
        "many times. More draws: a steadier interval, a little longer run.",
        "Default 2000 (DESIGN 5.3).",
        group="Evaluation",
    ),
    Setting(
        "permutation.mode",
        "eval.permutation",
        "permutation",
        "mode",
        "Permutation test: what is repeated",
        "The groups are shuffled to see how often chance alone reaches the observed "
        "AUC. full: the whole nested cross-validation is repeated for every shuffle "
        "(correct, slow); fixed: the chosen model settings are kept (fast, slightly "
        "optimistic).",
        "Default full (decided 2026-11-19, DESIGN 5.3).",
        group="Evaluation",
    ),
    Setting(
        "permutation.n",
        "eval.permutation",
        "permutation",
        "n",
        "Number of permutations",
        "How often the groups are shuffled. The smallest possible p-value is 1/(n+1): "
        "19 permutations give at best 0.05, 999 give 0.001. With 'full' every "
        "permutation is a whole cross-validation.",
        "Default 1000, p = (C + 1) / (n + 1) (DESIGN 5.3).",
        group="Evaluation",
    ),
    Setting(
        "permanova.n_permutations",
        "describe.permanova",
        "permanova",
        "n_permutations",
        "PERMANOVA permutations",
        "How often the groups are shuffled for the PERMANOVA (a description of how much "
        "the groups differ overall; no model).",
        "Default 999, as in the R package vegan (DESIGN 5.4).",
        group="Evaluation",
    ),
)
# GC-MS (dev log U13): values without a literature default; the user sets them from the
# method and from the TIC view of a few runs - each run on its own, no labels
_GC_CHOICE = (
    "No default: the value follows the method of the laboratory (dev log M20). Take it "
    "from the method and from the total ion current of a few runs on the review page, "
    "never from a comparison of the groups."
)
_GC_GRID = (
    "No default: the grid is a choice of the method, so the columns are the same for "
    "every run and for new data (dev log M20 part D). Set it from the method and the TIC "
    "view, never from a comparison of the groups."
)
SETTINGS = (
    *SETTINGS,
    Setting(
        "crop.rt_min",
        "gcms.crop",
        "crop",
        "rt_min",
        "First retention time (s)",
        "Scans before this time are left out, e.g. the solvent delay or the air peak.",
        _GC_CHOICE,
        group="GC-MS",
    ),
    Setting(
        "crop.mz_min",
        "gcms.crop",
        "crop",
        "mz_min",
        "Smallest m/z",
        "Points below this m/z are left out (the scanned mass range of the method).",
        _GC_CHOICE,
        group="GC-MS",
    ),
    Setting(
        "crop.mz_max",
        "gcms.crop",
        "crop",
        "mz_max",
        "Largest m/z",
        "Points above this m/z are left out (the scanned mass range of the method).",
        _GC_CHOICE,
        group="GC-MS",
    ),
    Setting(
        "baseline.lam",
        "gcms.baseline",
        "baseline",
        "lam",
        "Baseline smoothness (lambda)",
        "How stiff the baseline under every ion trace is: larger values follow slow drift "
        "only, smaller values also follow broad peaks and cut into them.",
        "No default. Eilers & Boelens 2005 (asymmetric least squares) suggest values from "
        "1e2 to 1e9 [unverified]. " + _GC_CHOICE.split(". ", 1)[1],
        group="GC-MS",
    ),
    Setting(
        "baseline.p",
        "gcms.baseline",
        "baseline",
        "p",
        "Baseline asymmetry (p)",
        "Weight of the points above the baseline: small values keep the baseline below the peaks.",
        "No default. Eilers & Boelens 2005 suggest values from 0.001 to 0.1 [unverified]. "
        + _GC_CHOICE.split(". ", 1)[1],
        group="GC-MS",
    ),
    Setting(
        "grid.start",
        "gcms.grid",
        "grid",
        "start",
        "Grid: first edge",
        "Where the grid of retention time (or retention index) starts.",
        _GC_GRID,
        group="GC-MS",
    ),
    Setting(
        "grid.end",
        "gcms.grid",
        "grid",
        "end",
        "Grid: last edge",
        "Where the grid ends; later scans are not used.",
        _GC_GRID,
        group="GC-MS",
    ),
    Setting(
        "grid.width",
        "gcms.grid",
        "grid",
        "width",
        "Grid: cell width",
        "Width of one cell on the retention axis. Every cell x m/z bin is one feature; "
        "narrow cells give many features, wide cells merge neighbouring peaks.",
        _GC_GRID,
        group="GC-MS",
    ),
    Setting(
        "grid.mz_min",
        "gcms.grid",
        "grid",
        "mz_min",
        "Grid: smallest m/z",
        "The smallest m/z bin of the grid.",
        _GC_GRID,
        group="GC-MS",
    ),
    Setting(
        "grid.mz_max",
        "gcms.grid",
        "grid",
        "mz_max",
        "Grid: largest m/z",
        "The largest m/z bin of the grid.",
        _GC_GRID,
        group="GC-MS",
    ),
)
# GC-IMS (dev log M21): as GC-MS, values without a literature default
_IMS_CHOICE = (
    "No default: the value follows the method of the laboratory (dev log M21). Take it "
    "from the method and from the mean spectrum of a few runs on the review page, never "
    "from a comparison of the groups."
)
_IMS_GRID = (
    "No default: the grid is a choice of the method, so the columns are the same for "
    "every run and for new data (dev log M21 part C). Set it from the method and the "
    "review page, never from a comparison of the groups."
)


def _ims(key: str, step_type: str, label: str, what: str, why: str) -> Setting:
    step, param = key.split(".", 1)
    return Setting(key, step_type, step, param, label, what, why, group="GC-IMS")


SETTINGS = (
    *SETTINGS,
    _ims(
        "crop.dt_min",
        "ims.crop",
        "Smallest drift time",
        "Drift points below this value are left out, e.g. the reactant ion peak at 1 on the "
        "RIP-relative axis.",
        _IMS_CHOICE,
    ),
    _ims(
        "crop.dt_max",
        "ims.crop",
        "Largest drift time",
        "Drift points above this value are left out.",
        _IMS_CHOICE,
    ),
    _ims(
        "smooth.window",
        "ims.smooth",
        "Smoothing window (points)",
        "How many neighbouring points the Savitzky-Golay filter fits at once: wider windows "
        "remove more noise and flatten narrow peaks.",
        "No default (Savitzky & Golay 1964 give the method, not a window). "
        + _IMS_CHOICE.split(". ", 1)[1],
    ),
    _ims(
        "smooth.order",
        "ims.smooth",
        "Smoothing order",
        "Order of the polynomial fitted in each window; it must be smaller than the window.",
        "No default (Savitzky & Golay 1964 give the method, not an order). "
        + _IMS_CHOICE.split(". ", 1)[1],
    ),
    _ims(
        "grid.rt_start",
        "ims.grid",
        "Grid: first retention edge (s)",
        "Where the grid of retention time starts.",
        _IMS_GRID,
    ),
    _ims(
        "grid.rt_end",
        "ims.grid",
        "Grid: last retention edge (s)",
        "Where the grid of retention time ends.",
        _IMS_GRID,
    ),
    _ims(
        "grid.rt_width",
        "ims.grid",
        "Grid: retention cell width (s)",
        "Width of one cell on the retention axis.",
        _IMS_GRID,
    ),
    _ims(
        "grid.dt_start",
        "ims.grid",
        "Grid: first drift edge",
        "Where the grid of drift time starts (on the RIP-relative axis after that step).",
        _IMS_GRID,
    ),
    _ims(
        "grid.dt_end",
        "ims.grid",
        "Grid: last drift edge",
        "Where the grid of drift time ends.",
        _IMS_GRID,
    ),
    _ims(
        "grid.dt_width",
        "ims.grid",
        "Grid: drift cell width",
        "Width of one cell on the drift axis. Every retention x drift cell is one feature.",
        _IMS_GRID,
    ),
)
GROUPS = ("Cross-validation", "Model", "Evaluation", "GC-MS", "GC-IMS")  # display order
BY_KEY = {s.key: s for s in SETTINGS}


def field_of(setting: Setting) -> Any:
    """The pydantic field of the setting (default, bounds, choices)."""
    from breathlab.pipeline.registry import get_step

    return get_step(setting.step_type).Params.model_fields[setting.param]


def required(setting: Setting) -> bool:
    """The parameter has no default: the user must set it (e.g. GC-MS, dev log U13)."""
    return bool(field_of(setting).is_required())


def basis_of(setting: Setting) -> str:
    """Where the default comes from (dev log R1): its sources as the reference register
    prints them, or that it is a choice of breathlab and so the user's to confirm. Empty
    for technical and display values."""
    from breathlab.pipeline.registry import get_step

    cls = get_step(setting.step_type)
    basis = cls.Params.basis_of(setting.param) if cls is not None else None
    if basis is None or basis.kind not in ("source", "own"):
        return ""
    return basis.text()


def default_of(setting: Setting) -> Any:
    """The default of the parameter (None for a parameter without one)."""
    if required(setting):
        return None
    return field_of(setting).get_default(call_default_factory=True)


def _resolved(state: Any, setting: Setting) -> dict[str, Any] | None:
    for step in state.resolved_steps():
        if step.get("id") != setting.step:
            continue
        if setting.child is None:
            return step if step.get("step") == setting.step_type else None
        for child in step.get("steps") or []:
            if child.get("id") == setting.child and child.get("step") == setting.step_type:
                return child
    return None


def available(state: Any) -> list[Setting]:
    """The settings whose step is in the current plan."""
    return [s for s in SETTINGS if _resolved(state, s) is not None]


def value(state: Any, setting: Setting) -> Any:
    """The value the run will use (own value, template or quick check, else default)."""
    step = _resolved(state, setting) or {}
    return (step.get("params") or {}).get(setting.param, default_of(setting))


def _overrides(state: Any) -> list[dict[str, Any]]:
    pipeline = state.raw.get("pipeline")
    if not isinstance(pipeline, dict):
        return []
    return pipeline.setdefault("steps", [])


def _entry(steps: list[dict[str, Any]], setting: Setting, create: bool) -> dict[str, Any] | None:
    """The override entry that holds the setting's params (created when asked)."""
    from breathlab.planning.project import override_entry

    return override_entry(steps, setting.step, setting.child, create)


def own(state: Any) -> dict[str, Any]:
    """Values set here (overrides in the project), by setting key."""
    out = {}
    for setting in SETTINGS:
        entry = _entry(_overrides(state), setting, create=False)
        params = (entry or {}).get("params") or {}
        if setting.param in params:
            out[setting.key] = params[setting.param]
    return out


def validate(setting: Setting, new: Any) -> str | None:
    """None when the step accepts ``new`` for this parameter, else the reason."""
    from breathlab.pipeline.registry import get_step

    model = get_step(setting.step_type).Params
    try:  # this field only: other required fields of the step may still be open
        model.__pydantic_validator__.validate_assignment(
            model.model_construct(), setting.param, new
        )
    except ValidationError as exc:
        return "; ".join(e["msg"] for e in exc.errors())
    return None


def write(state: Any, values: dict[str, Any]) -> None:
    """Set (value) or reset (None) settings by key; the add-on packages are applied again
    because their comparison blocks copy the main CV block. Raises ValueError for a value
    the step refuses."""
    steps = _overrides(state)
    for key, new in values.items():
        setting = BY_KEY[key]
        if new is None:
            entry = _entry(steps, setting, create=False)
            if entry is not None and "params" in entry:
                entry["params"].pop(setting.param, None)
                if not entry["params"]:
                    del entry["params"]
            continue
        problem = validate(setting, new)
        if problem:
            raise ValueError(f"{setting.label}: {problem}")
        entry = _entry(steps, setting, create=True)
        assert entry is not None
        entry.setdefault("params", {})[setting.param] = new
    _prune(steps)
    state._changed()
    _reapply_addons(state)


def _prune(steps: list[dict[str, Any]]) -> None:
    """Drop override entries that no longer say anything (only their id left)."""
    for top in steps:
        if "steps" in top:
            top["steps"] = [c for c in top["steps"] if set(c) != {"id"}]
            if not top["steps"]:
                del top["steps"]
    steps[:] = [s for s in steps if set(s) != {"id"}]


def _reapply_addons(state: Any) -> None:
    from breathlab.planning import addons

    kept = addons.current(state)
    if kept and state.ok and state.loaded is not None:
        addons.apply(state, kept, addons.facts_of(state.loaded.config), check=False)
