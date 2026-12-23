"""Registry of step types: built-in modules plus plugins (entry point ``breathlab.steps``)."""

from __future__ import annotations

import difflib
from collections.abc import Callable

from breathlab.pipeline.step import BlockStep, InFoldStep, Step
from breathlab.pipeline.types import Scope, Stage, as_input
from breathlab.plugins import load_plugins

_REGISTRY: dict[str, type[Step]] = {}
_LOADED = False

# Modules that register the built-in steps (extended in later milestones).
BUILTIN_MODULES: tuple[str, ...] = (
    "breathlab.io.steps",
    "breathlab.preprocess.steps",
    "breathlab.preprocess.gcms_steps",
    "breathlab.preprocess.ims_steps",
    "breathlab.annotate",
    "breathlab.preprocess.fusion",
    "breathlab.ml.steps",
    "breathlab.ml.validation",
    "breathlab.ml.internal_external",
    "breathlab.qc.steps",
    "breathlab.qc.replicates",
    "breathlab.qc.overview",
    "breathlab.ml.cnn",
    "breathlab.qc.samples",
    "breathlab.qc.drift",
    "breathlab.qc.room_air",
    "breathlab.stats.steps",
    "breathlab.report.html",
)
ENTRY_POINT_GROUP = "breathlab.steps"

_DESCRIPTIVE_STAGES = frozenset({Stage.DESCRIBE, Stage.EXPLAIN, Stage.COMPARE, Stage.REPORT})
_POST_HOC_STAGES = frozenset({Stage.EVALUATE, Stage.EXPLAIN, Stage.COMPARE, Stage.REPORT})
_IN_FOLD_STAGES = frozenset({Stage.PREPROCESS, Stage.FILTER, Stage.MODEL})
_LABEL_SCOPES = frozenset(
    {Scope.CV_BLOCK, Scope.IN_FOLD, Scope.POST_HOC, Scope.DESCRIPTIVE, Scope.FINAL_FIT}
)


def check_step_class(cls: type[Step]) -> list[str]:
    """Rules every step class must satisfy (DESIGN §5.5 leakage rules, class level)."""
    problems = []
    if not hasattr(cls, "stage") or not hasattr(cls, "scope"):
        return ["must define 'stage' and 'scope'"]
    stage, scope = cls.stage, cls.scope
    if "labels" in cls.requires and scope not in _LABEL_SCOPES:
        problems.append(
            f"uses labels but has scope '{scope}'; label-using steps must be "
            "cv_block, in_fold, post_hoc or descriptive"
        )
    if scope == Scope.DESCRIPTIVE and stage not in _DESCRIPTIVE_STAGES:
        problems.append(f"descriptive steps belong to describe/explain/compare/report, not {stage}")
    if scope == Scope.POST_HOC and stage not in _POST_HOC_STAGES:
        problems.append(f"post_hoc steps belong to evaluate/explain/compare/report, not {stage}")
    if scope == Scope.IN_FOLD:
        if not issubclass(cls, InFoldStep):
            problems.append("in_fold steps must subclass InFoldStep")
        if stage not in _IN_FOLD_STAGES:
            problems.append(f"in_fold steps belong to preprocess/filter/model, not {stage}")
    if (scope == Scope.CV_BLOCK) != issubclass(cls, BlockStep):
        problems.append("scope cv_block and subclassing BlockStep go together")
    if scope == Scope.CV_BLOCK and stage != Stage.MODEL:
        problems.append("cv_block steps belong to the model stage")
    if scope == Scope.FINAL_FIT and stage != Stage.MODEL:
        problems.append("final_fit steps belong to the model stage")
    if cls.freezable and scope != Scope.GLOBAL_UNSUPERVISED:
        problems.append("only global_unsupervised steps record a state to freeze")
    for name, spec in cls.inputs.items():
        inp = as_input(spec)
        if inp.many and inp.optional:
            problems.append(f"input '{name}': 'many' inputs are optional by nature")
    return problems


def register_step(name: str) -> Callable[[type[Step]], type[Step]]:
    """Class decorator: ``@register_step("stats.group_compare")``."""

    if "." not in name:
        raise ValueError(f"step name '{name}' needs a namespace, e.g. 'stats.{name}'")

    def decorator(cls: type[Step]) -> type[Step]:
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"step '{name}' is already registered")
        problems = check_step_class(cls)
        if problems:
            raise TypeError(f"invalid step '{name}': " + "; ".join(problems))
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def load_steps() -> None:
    """Import built-in step modules and plugins once."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    load_plugins(BUILTIN_MODULES, ENTRY_POINT_GROUP)


def all_steps() -> dict[str, type[Step]]:
    load_steps()
    return dict(sorted(_REGISTRY.items()))


def get_step(name: str) -> type[Step] | None:
    load_steps()
    return _REGISTRY.get(name)


# Steps that existed in an earlier version: what to use instead (dev log R2)
REMOVED = {
    "model.plsda": "removed in 0.2 (no source for a PLS-DA score as a result); use "
    "model.enet or model.lda",
}


def suggest(name: str) -> list[str]:
    load_steps()
    return difflib.get_close_matches(name, list(_REGISTRY), n=3, cutoff=0.5)
