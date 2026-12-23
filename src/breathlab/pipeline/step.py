"""Base classes for pipeline steps and the context they run in."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from breathlab.pipeline.types import Artefact, Input, Scope, Stage
from breathlab.privacy import get_logger, private_logger
from breathlab.references import Evidence, cited


class Cancelled(Exception):
    """Raised inside a step when the run was cancelled."""


@dataclass(frozen=True)
class Basis:
    """Where a default value comes from (dev log R1, the evidence rule).

    ``source``: literature, a standard or a named implementation (keys of the reference
    register); ``convention``: a reporting convention the user is free to change;
    ``technical``: no effect on the result; ``display``: only what is shown; ``off``: the
    default switches the option off; ``own``: a choice of breathlab without a source
    (``evidence``: sources for the method around it, not for the value).

    ``asked``: the value has no evidence, so it is the user's to give (as little as
    possible is taken over silently). The guided path asks it, a
    config that leaves it at the default is told so, and the report names it. Guards
    and flags for review are an own choice that is not asked."""

    kind: Literal["source", "convention", "technical", "display", "off", "own"]
    evidence: tuple[str | Evidence, ...] = ()
    note: str = ""
    asked: bool = False

    def text(self) -> str:
        if self.kind == "source":
            return "; ".join(cited(self.evidence))
        label = {
            "convention": "Convention, free to change",
            "technical": "Technical value: no effect on the result",
            "display": "Display only",
            "off": "Off by default",
            "own": "Choice of breathlab without a source",
        }[self.kind]
        parts = [f"{label}: {self.note}" if self.note else label]
        if self.evidence:
            parts.append("see " + "; ".join(cited(self.evidence)))
        if self.asked:
            parts.append("to be confirmed by you")
        return "; ".join(parts)


def backed(*evidence: str | Evidence) -> Basis:
    return Basis("source", evidence)


def convention(note: str) -> Basis:
    return Basis("convention", note=note)


def own(note: str, *evidence: str | Evidence, asked: bool = True) -> Basis:
    """``evidence``: sources for the method around the value (e.g. that a cross-validation
    is repeated), not for the value."""
    return Basis("own", evidence, note, asked=asked)


TECHNICAL = Basis("technical")
DISPLAY = Basis("display")
OFF = Basis("off")
LEVEL = convention("95 % intervals")
ALPHA = convention("5 % level")
# resamples of a bootstrap: more give a steadier interval; the number has no source
BOOTSTRAP = own("number of bootstrap resamples")


class StepParams(BaseModel):
    """Base of every step's parameter model; unknown parameters are rejected.

    ``basis`` says where the default of a parameter comes from (every numeric default
    has one; ``tests/test_references.py``)."""

    model_config = ConfigDict(extra="forbid")
    basis: ClassVar[dict[str, Basis]] = {}

    @classmethod
    def basis_of(cls, name: str) -> Basis | None:
        """The basis of a parameter's default, from the class that declares it."""
        for klass in cls.__mro__:
            found = vars(klass).get("basis", {}).get(name)
            if found is not None:
                return found  # type: ignore[no-any-return]
        return None


class NoParams(StepParams):
    pass


@dataclass
class StepContext:
    """Everything a running step may use besides its inputs and parameters."""

    node_id: str
    seed: int
    config: Any = None  # the validated RunConfig (ingest steps read sources/fields from it)
    workdir: Path | None = None  # private scratch folder of this node
    shareable_dir: Path | None = None  # aggregate outputs (figures, tables) of this node
    log: logging.Logger = field(default_factory=get_logger)
    private_log: logging.Logger = field(default_factory=private_logger)
    cancel_event: threading.Event | None = None
    on_progress: Callable[..., None] | None = None
    registered_inputs: list[dict[str, str]] = field(default_factory=list)
    # node ids that feed each input (in order), e.g. to name joined feature blocks
    input_sources: dict[str, list[str]] = field(default_factory=dict)

    def progress(
        self,
        fraction: float,
        message: str | None = None,
        *,
        done: int | None = None,
        total: int | None = None,
        unit: str | None = None,
    ) -> None:
        """Report progress in [0, 1], with the units counted where a step knows them
        (``done`` of ``total`` folds, permutations, resamples, epochs; dev log R13);
        also a cancellation point."""
        self.check_cancelled()
        if self.on_progress is not None:
            units = {"done": done, "total": total, "unit": unit} if total else None
            self.on_progress(min(max(fraction, 0.0), 1.0), message, units)

    def check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise Cancelled(self.node_id)

    def private(self, message: str) -> None:
        """Log a message that names samples (private log only)."""
        self.private_log.info("[%s] %s", self.node_id, message)

    def register_input(self, path: Path, sha256: str) -> None:
        """Record an input file for provenance (kept in the private part of the run)."""
        self.registered_inputs.append({"path": str(path), "sha256": sha256})


class Step:
    """One unit of the analysis. Subclass, set the class attributes, implement ``run``.

    Register with ``@register_step("<namespace>.<name>")``.
    """

    name: ClassVar[str] = ""  # set by @register_step
    stage: ClassVar[Stage]
    scope: ClassVar[Scope]
    inputs: ClassVar[dict[str, Input | type[Artefact]]] = {}
    outputs: ClassVar[dict[str, type[Artefact]]] = {}
    Params: ClassVar[type[StepParams]] = NoParams
    requires: ClassVar[frozenset[str]] = frozenset()  # e.g. {"labels", "groups"}
    kind: ClassVar[Literal["descriptive", "inferential"] | None] = None
    version: ClassVar[str] = "1"  # bump when results change -> invalidates the cache
    cacheable: ClassVar[bool] = True
    # Evidence (dev log R1): keys of the reference register (``references.py``), or
    # ``Evidence(key, note=..., claim=...)`` when the step uses the source in a special
    # way. ``citations`` (the printed references) follows from it; a plugin step may set
    # ``citations`` as free text instead. A step that only handles data (selects, joins,
    # reads, writes) and makes no claim about a method sets ``data_handling``.
    evidence: ClassVar[tuple[str | Evidence, ...]] = ()
    data_handling: ClassVar[bool] = False
    # in-fold estimators with a tuning grid: where the grid comes from
    grid_basis: ClassVar[Basis | None] = None
    citations: ClassVar[tuple[str, ...]] = ()
    hidden: ClassVar[bool] = False  # demo/test steps, not offered in the UI
    # global_unsupervised steps: records its fitted state in the feature set and applies
    # a stored state when its 'frozen' parameter is set (needed by model.freeze)
    freezable: ClassVar[bool] = False
    # comparisons (dev log M15 part B): the outcomes a step handles when it reads one
    # comparison, the designs it computes (None: all) and why it skips the others
    outcomes: ClassVar[frozenset[str]] = frozenset({"binary"})
    designs: ClassVar[frozenset[str] | None] = None
    design_note: ClassVar[str] = ""
    # missing feature values (dev log M19 C): steps that handle them in a data set
    # (refit the CV recipe, which imputes in the fold); every other step gets the
    # features without missing values from the executor
    missing_ok: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "evidence" in cls.__dict__:
            cls.citations = cited(cls.evidence)

    def __init__(self, params: StepParams | None = None):
        self.params = params if params is not None else self.Params()

    @classmethod
    def summary(cls) -> str:
        doc = (cls.__doc__ or "").strip()
        return doc.splitlines()[0] if doc else ""

    def check(self) -> list[str]:
        """Static checks beyond the parameter model (cross-parameter rules)."""
        return []

    def cache_salt(self, ctx: StepContext) -> str:
        """Extra cache-key material, e.g. hashes of files read by an ingest step."""
        return ""

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        raise NotImplementedError


class InFoldStep(Step):
    """A step nested in a CV block; fitted on the training part of every fold.

    ``build`` returns a scikit-learn compatible transformer (``role='transform'``)
    or estimator (``role='estimator'``); the block chains them per fold.
    """

    scope = Scope.IN_FOLD
    role: ClassVar[Literal["transform", "estimator"]] = "transform"
    # estimators: does predict_proba return a probability (calibration meaningful)?
    probabilistic: ClassVar[bool] = True
    # estimators: classification (predict_proba) or regression (predict), M17 part E
    task: ClassVar[Literal["classification", "regression"]] = "classification"
    # transforms (M19 C): fills missing values / passes them through unchanged
    imputes: ClassVar[bool] = False
    keeps_missing: ClassVar[bool] = False

    def build(self, seed: int = 0) -> Any:
        raise NotImplementedError

    def grid(self, n_features: int) -> dict[str, list[Any]]:
        """Hyperparameter grid of the inner search (parameter names of ``build()``)."""
        return {}

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        raise TypeError(f"{self.name} runs only inside a CV block")


@dataclass(frozen=True)
class BoundChild:
    """A nested step of a block, as handed to :meth:`BlockStep.run_block`."""

    id: str
    step: InFoldStep


class BlockStep(Step):
    """A step that owns the CV split and runs nested :class:`InFoldStep` s per fold."""

    stage = Stage.MODEL
    scope = Scope.CV_BLOCK
    requires = frozenset({"labels"})

    def check_children(self, children: Sequence[InFoldStep]) -> list[str]:
        """Default rule: transforms first, exactly one estimator last."""
        if not children:
            return ["needs at least one nested step (the model)"]
        problems = []
        if children[-1].role != "estimator":
            problems.append("the last nested step must be an estimator (a model)")
        problems.extend(
            f"nested step '{c.name}' is an estimator but not the last one"
            for c in children[:-1]
            if c.role == "estimator"
        )
        return problems

    def run_block(
        self, inputs: dict[str, Any], ctx: StepContext, children: Sequence[BoundChild]
    ) -> dict[str, Any]:
        raise NotImplementedError

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        raise TypeError("block steps are executed through run_block")
