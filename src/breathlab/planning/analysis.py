"""What an analysis of a project consists of and the writer of its pipeline (dev log
R4): the representations per kind of data, how repeats of an occasion are used, the
primary model, and ``set_analysis``, which builds ``pipeline`` of a project from these
answers. Texts are English source texts; the user interface translates them."""

from __future__ import annotations

from typing import Any

from breathlab.io.readers import CHROMATOGRAM, IMS, SPECTRA, project_kinds

TABLE = "table"  # the data kind of a table project in the guide


def is_table_project(config: Any) -> bool:
    if config is None:
        return False
    return bool(getattr(config, "feature_tables", None)) and not getattr(config, "sources", None)


# Primary model of projects the guide creates (dev log U12, user's decision
# 2026-11-26): elastic-net logistic regression - with small n, penalised linear models
# are at least as accurate and better calibrated (Christodoulou et al. 2019, J Clin
# Epidemiol 110:12; van der Ploeg et al. 2014). Existing projects keep their model.
NEW_PROJECT_MODEL = "enet"


def kind_of(state: Any) -> str | None:
    """The signal kind of the project's first source (None: no readable source yet);
    ``table`` for a project of feature tables only (dev log U11 B3)."""
    if is_table_project(state.config):
        return TABLE
    kinds = project_kinds(state.config)
    return kinds[0] if kinds else None


def representations(kind: str | None) -> dict[str, tuple[str, list[str]]]:
    """Data representation options per signal kind: key -> (label, pipeline templates)."""
    if kind == "table":  # feature_table.TABLE: the features as given (dev log U11 B3)
        return {
            "table": (
                ("The features as given in the table"),
                ["template:standard_table"],
            ),
        }
    if kind == CHROMATOGRAM:  # GC-MS (dev log M20): values without a default stay open
        return {
            "gcms": (
                (
                    "GC-MS: crop, nominal-mass bins, baseline, areas in a fixed grid "
                    "(set the baseline and grid values in the configuration)"
                ),
                ["template:standard_gcms"],
            ),
        }
    if kind == IMS:  # GC-IMS (dev log M21): values without a default stay open
        return {
            "gcims": (
                (
                    "GC-IMS: RIP-relative drift time, window, smoothing, volumes in a fixed "
                    "grid (set the smoothing and grid values in the settings)"
                ),
                ["template:standard_gcims"],
            ),
        }
    if kind == SPECTRA:
        return {
            "ms": (
                ("Original preprocessing; feature filter fitted inside the training folds"),
                ["template:standard_ms", "template:ms_strict"],
            ),
            "ms_absolute": (
                ("Background subtracted on absolute intensities, normalised at the end"),
                ["template:ms_preprocessing_absolute", "template:analysis", "template:ms_strict"],
            ),
            "ms_legacy": (
                ("Original preprocessing with the feature filter on all measurements (legacy)"),
                ["template:standard_ms"],
            ),
        }
    return {
        "curve": (
            ("Raw sensor curves, all sensors x seconds"),
            ["template:standard_enose"],
        ),
        "features": (
            ("Summary features per sensor (peak, time to peak, AUC, end value)"),
            ["template:enose_features", "template:analysis"],
        ),
    }


def curve_params(
    choice: str | None, counts: dict[int, int], t_min: int | None = None, t_max: int | None = None
) -> dict[str, Any]:
    """enose.curve parameters for the guide's answer about recording lengths."""
    if len(counts) <= 1 or choice is None:  # all recordings equally long: nothing to choose
        return {}
    if choice == "common":
        return {"seconds": "common"}
    if choice == "typical":
        typical = max(counts, key=lambda sec: (counts[sec], sec))
        return {"seconds": "drop_incomplete", "t_max": typical}
    return {"seconds": "drop_incomplete", "t_min": t_min or 1, "t_max": t_max}


def has_replicates(state: Any) -> bool:
    """Do the file names carry a replicate (a/b) in any source?"""
    config = state.config
    for source in getattr(config, "sources", None) or []:
        if source.names is not None and source.names.replicate:
            return True
        if any("{replicate" in layout for layout in source.layouts):
            return True
    return False


REPLICATE_STEP = "replicates"  # id of the step the guide adds for "mean" / "one"


def replicate_options() -> dict[str, dict[str, str]]:
    """How repeat measurements of one occasion are used (external review P1.4)."""
    return {
        "occasion": {
            "label": ("Each repeat on its own, judged per occasion"),
            "text": (
                "All repeats train the model; for the results the scores of an occasion are "
                "averaged, so every visit counts once."
            ),
        },
        "mean": {
            "label": ("Average of the repeats"),
            "text": ("The repeats of an occasion are averaged before the analysis."),
        },
        "one": {
            "label": ("One measurement per occasion (the first)"),
            "text": (
                "Only the first repeat (a) is used, the others are left out - as when the "
                "device is later used with a single measurement."
            ),
        },
    }


def current_replicates(state: Any) -> str:
    pipeline = state.raw.get("pipeline") or {}
    for step in pipeline.get("steps") or []:
        if isinstance(step, dict) and step.get("id") == REPLICATE_STEP:
            return "one" if step.get("step") == "features.pick_replicate" else "mean"
    return "occasion"


def _replicate_step(choice: str, kind: str | None) -> dict[str, Any] | None:
    """Pipeline override for the replicate choice; placed after the replicate check
    (qc.replicates needs the repeats) and before the data set; MS: before the filters."""
    if choice == "occasion":
        return None
    where = {"after": "background"} if kind == SPECTRA else {"before": "data"}
    if choice == "mean":
        return {"id": REPLICATE_STEP, "step": "features.aggregate", **where}
    return {
        "id": REPLICATE_STEP,
        "step": "features.pick_replicate",
        "params": {"which": "first"},
        **where,
    }


def set_analysis(
    state: Any,
    choice: str,
    quick: bool,
    curve: dict[str, Any] | None = None,
    replicates: str = "occasion",
    signal: str | None = None,
    model: str | None = None,
) -> str | None:
    """Pipeline from the guide's answers; returns the contrast used (or None). ``signal``:
    what raw sensor values are (resistance | conductance), kept when not given. Packages
    of additional analyses chosen before are kept (dev log U8). ``model``: the
    primary model (``rf`` | ``enet``); None keeps the project's current one, so a new
    choice of analysis never swaps the model of an existing project."""
    from breathlab.planning import addons, settings

    kept = addons.current(state)
    mine = settings.own(state)  # own settings survive a new choice of analysis
    kind = kind_of(state)
    templates = list(representations(kind)[choice][1])
    if quick:
        templates.append("template:smoke")
    contrasts = [c.get("name") for c in (state.raw.get("contrasts") or [])]
    contrast = contrasts[0] if contrasts else None
    steps: list[dict[str, Any]] = (
        [{"id": "data", "params": {"contrast": contrast}}] if contrast else []
    )
    window_step = {"curve": "curve", "features": "features"}.get(choice)
    if curve and window_step:
        steps.append({"id": window_step, "params": curve})
    replicate_step = _replicate_step(replicates, kind)
    if replicate_step:
        steps.append(replicate_step)
    estimator = _estimator_step(state, contrast, quick, model or primary_model(state), kind)
    if estimator:
        steps.append(estimator)
    ratio = addons.raw_ratio_step(state, signal)
    if ratio:
        steps.append(ratio)
    if signal:  # an answer of the user: proposed to the next project of this format
        addons.remember_signal(state, signal)
    report = _report_language(templates)
    if report:
        steps.append(report)
    state.raw["pipeline"] = {"use": templates, **({"steps": steps} if steps else {})}
    state._changed()
    if mine and state.ok:
        applicable = {s.key for s in settings.available(state)}
        settings.write(state, {k: v for k, v in mine.items() if k in applicable})
    if kept and state.ok:
        addons.apply(state, kept, addons.facts_of(state.loaded.config), check=False)
    return contrast


def _report_language(templates: list[str]) -> dict[str, Any] | None:
    """The report in the UI language (dev log M25 H); None for English (the default)
    or a plan without the report step ``report``."""
    from breathlab.config.loader import resolve_uses
    from breathlab.i18n import language

    if language() == "en":
        return None
    resolved = resolve_uses({"use": templates}, None)
    if not any(s.get("id") == "report" for s in resolved.get("steps") or []):
        return None
    return {"id": "report", "params": {"language": language()}}


def primary_model(state: Any) -> str:
    """The primary model the project's pipeline states: ``enet`` when the guide put the
    elastic net into the main CV block, else ``rf`` (the template's random forest)."""
    for item in (state.raw.get("pipeline") or {}).get("steps") or []:
        if isinstance(item, dict) and item.get("id") == "cv":
            for child in item.get("steps") or []:
                if isinstance(child, dict) and child.get("id") == "enet":
                    return "enet"
    return "rf"


def _estimator_step(
    state: Any, contrast: str | None, quick: bool, model: str = "rf", kind: str | None = None
) -> dict[str, Any] | None:
    """The estimator follows the outcome (dev log U8) and the primary model (U12): a
    continuous comparison gets the regression variant of the model; the elastic net
    replaces the template's random forest, standardised in the training fold."""
    outcome = next(
        (c.get("outcome") for c in state.raw.get("contrasts") or [] if c.get("name") == contrast),
        None,
    )
    continuous = outcome == "continuous"
    if model == "enet":
        children: list[dict[str, Any]] = [{"id": "rf", "remove": True}]
        # log(x + eps) for intensities and areas, as the MS comparators (§5.3); GC-MS
        # areas likewise (confirmed by the user 2026-11-26, a recorded decision)
        if kind in (SPECTRA, CHROMATOGRAM):
            children.append({"id": "log", "step": "model.log"})
        # NEW: penalised linear models need features on one scale (Tibshirani 1996,
        # J R Stat Soc B 58:267 [unverified]; Zou & Hastie 2005): z-score fitted in
        # the training fold
        children.append({"id": "scale", "step": "model.scale"})
        step = "model.enet_regression" if continuous else "model.enet"
        children.append({"id": "enet", "step": step})
        return {"id": "cv", "params": {"label": "Elastic net"}, "steps": children}
    if not continuous:
        return None
    regression: dict[str, Any] = {"id": "rf_regression", "step": "model.rf_regression"}
    if quick:
        regression["params"] = {"n_estimators": 50}  # as template:smoke does for model.rf
    return {"id": "cv", "steps": [{"id": "rf", "remove": True}, regression]}


# --- Plan ------------------------------------------------------------------------------
def current_plan(state: Any) -> tuple[str | None, bool]:
    """The guide's answers that the current pipeline corresponds to: (representation
    key or None for a plan edited step by step, quick check?)."""
    pipeline = state.raw.get("pipeline") or {}
    use = pipeline.get("use") or []
    use = [use] if isinstance(use, str) else list(use)
    rest = [u for u in use if u != "template:smoke"]
    choices = representations(kind_of(state))
    choice = next((k for k, (_l, t) in choices.items() if t == rest), None)
    return choice, "template:smoke" in use
