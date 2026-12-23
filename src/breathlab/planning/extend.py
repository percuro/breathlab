"""Models added to a finished analysis (dev log R12): pure helpers, no NiceGUI.

A new run is derived from the finished run's own settings (its ``config.yaml``), never
from the project's current plan. The added models are the packages "Other models" and
"CNN" of :mod:`breathlab.planning.addons`, built by the same builders as on the Plan
screen: same CV parameters and seed (so the same outer folds), ``primary: false``,
compared with the primary model by ``compare.models`` on the same rows. The run records
``extends`` (the finished run, the models added), and the report says that these models
were added after the results were seen and were not pre-specified.

Nothing is computed twice: the new blocks do not change the keys of the existing steps,
and the derived run uses the ingest key date of the run it comes from
(``output.key_date``), so every earlier step comes from the cache.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from breathlab.planning import addons

CNN = "cnn"
CNN_LABEL = "CNN"
NO_CV = "The run has no main cross-validation (step 'cv')."
PRESENT = "Already in this run."
NOT_GIVEN = "Choose at least one model to add."


@dataclass(frozen=True)
class Option:
    key: str  # comparison model key (addons.MODELS / FOREST) or 'cnn'
    label: str
    reason: str | None  # None: can be added; else why not (English, translated in the UI)


def _steps(resolved: dict[str, Any]) -> list[dict[str, Any]]:
    return [s for s in (resolved.get("pipeline") or {}).get("steps") or [] if isinstance(s, dict)]


def _find(steps: list[dict[str, Any]], step_id: str) -> dict[str, Any] | None:
    return next((s for s in steps if s.get("id") == step_id), None)


def base_dir(run_dir: Path) -> Path:
    """The folder the run's relative paths are read against (``runs.source_of``)."""
    from breathlab.runs import source_of

    return source_of(run_dir)[1]


def _quick(resolved: dict[str, Any], cv: dict[str, Any]) -> bool:
    """The run was a quick check: the record says so, or the main CV block has the
    settings of ``template:smoke``."""
    budget = ((resolved.get("decisions") or {}).get("budget") or {}).get("value")
    if budget is not None:
        return budget == "quick"
    params = cv.get("params") or {}
    return params.get("outer_repeats") == 1 and params.get("max_candidates") == 2


def _primary_key(cv: dict[str, Any]) -> str | None:
    step = addons.primary_estimator(cv)
    for key, name, _label in (
        *addons.FOREST.values(),
        *(m for g in addons.MODELS.values() for m in g),
    ):
        if name == step:
            return key
    return None


def _setup(resolved: dict[str, Any], base: Path) -> tuple[addons.Facts, addons.Context] | None:
    from breathlab.config import config_from_resolved
    from breathlab.pipeline.executor import derive_seed
    from breathlab.pipeline.graph import compile_pipeline

    cv = _find(_steps(resolved), "cv")
    if cv is None:
        return None
    config = config_from_resolved(copy.deepcopy(resolved), base).config
    pipeline = compile_pipeline(config.pipeline)
    first, last = addons._feature_nodes(pipeline)
    facts = addons.facts_of(config)
    context = addons.Context(
        contrast=facts.contrast,
        outcome=facts.outcome,
        seed=derive_seed(config.seed, "cv") % (2**31),
        cv=cv,
        first_features=first,
        last_features=last,
        quick=_quick(resolved, cv),
    )
    return facts, context


def options(resolved: dict[str, Any], base: Path) -> list[Option]:
    """Every model that "Other models" and "CNN" offer for this run, with the reason
    when it cannot be added (already in the run, not applicable)."""
    setup = _setup(resolved, base)
    if setup is None:
        return []
    facts, context = setup
    steps = _steps(resolved)
    ids = {str(s.get("id")) for s in steps}
    out = []
    general = addons._any_comparison(facts)
    for key, label in addons.comparison_models(facts.outcome, _primary_key(context.cv)).items():
        present = addons._x(f"cv_{key}") in ids
        out.append(Option(key, label, PRESENT if present else general))
    cnn_present = addons._x("cv_cnn") in ids
    out.append(Option(CNN, CNN_LABEL, PRESENT if cnn_present else addons._cnn_applies(facts)))
    return out


def extend(
    resolved: dict[str, Any],
    chosen: list[str],
    *,
    run_name: str,
    key_date: str | None,
    base: Path,
    epochs: int | None = None,
) -> dict[str, Any]:
    """The finished run's settings with the chosen models added (``ValueError`` when a
    model cannot be added)."""
    from breathlab.config.loader import _merge_by_id

    if not chosen:
        raise ValueError(NOT_GIVEN)
    found = {o.key: o for o in options(resolved, base)}
    setup = _setup(resolved, base)
    if setup is None:
        raise ValueError(NO_CV)
    facts, context = setup
    for key in chosen:
        option = found.get(key)
        if option is None:
            raise ValueError(f"unknown model '{key}'")
        if option.reason is not None:
            raise ValueError(f"{option.label}: {option.reason}")
    out = copy.deepcopy(resolved)
    steps = _steps(out)
    items: list[dict[str, Any]] = []
    models = [k for k in chosen if k != CNN]
    if models:
        built = addons._models(context, facts, {"which": models})
        blocks = [b for b in built if b.get("step") == "model.nested_cv"]
        items += blocks
        compare = _find(steps, addons._x("compare"))
        if compare is None:
            items += [b for b in built if b.get("step") == "compare.models"]
        else:  # the earlier comparison takes the new blocks as well (same rows, paired)
            given = (compare.get("inputs") or {}).get("cv") or ["cv"]
            given = [given] if isinstance(given, str) else list(given)
            items.append(  # moved after the new blocks, so it can read them
                {
                    "id": compare["id"],
                    "inputs": {"cv": [*given, *(b["id"] for b in blocks)]},
                    "before": addons.ANCHOR,
                }
            )
    if CNN in chosen:
        items += addons._cnn(context, facts, {"epochs": epochs} if epochs else {})
    if not any(s.get("id") == addons.ANCHOR for s in steps):
        items = [{k: v for k, v in i.items() if k != "before"} for i in items]
    out.setdefault("pipeline", {})["steps"] = _merge_by_id(steps, items)
    labels = [found[k].label for k in chosen]
    earlier = list((resolved.get("extends") or {}).get("added") or [])
    out["extends"] = {"run": run_name, "added": [*earlier, *labels]}
    if key_date:
        out.setdefault("output", {})["key_date"] = key_date
    return out


def extend_run(run_dir: Path, chosen: list[str], epochs: int | None = None) -> dict[str, Any]:
    """The settings of a new run: the finished run in ``run_dir`` with the models
    added; the config is checked before it is returned."""
    from breathlab.config import config_from_resolved
    from breathlab.runner import compile_or_raise
    from breathlab.runs import RunDir, run_key_date

    resolved = RunDir(run_dir).read_config()
    if not resolved:
        raise ValueError("the run has no settings (config.yaml)")
    base = base_dir(run_dir)
    out = extend(
        resolved,
        chosen,
        run_name=run_dir.name,
        key_date=run_key_date(run_dir),
        base=base,
        epochs=epochs,
    )
    compile_or_raise(config_from_resolved(copy.deepcopy(out), base))
    return out
