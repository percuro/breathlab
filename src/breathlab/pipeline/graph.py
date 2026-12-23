"""Compile a pipeline config into a validated DAG of step nodes.

Validation (DESIGN §5.5): known step types, parameters, input wiring and artefact
types, stage order along every edge, nesting rules of CV blocks and the leakage
rule that nothing derived from a descriptive (label-using) step may feed a step
that builds the model input.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from breathlab.config.errors import Problem, format_loc
from breathlab.config.models import PipelineConfig, StepConfig
from breathlab.pipeline.registry import REMOVED, get_step, suggest
from breathlab.pipeline.step import Basis, BlockStep, InFoldStep, Step, StepParams
from breathlab.pipeline.types import MODEL_INPUT_STAGES, Input, Scope, Stage, as_input


@dataclass(frozen=True)
class Edge:
    source: str  # node id
    output: str  # output name of the source node
    type_name: str  # artefact type, for display


@dataclass(frozen=True)
class AskedValue:
    """A value in use that has no evidence (``CompiledPipeline.asked_values``)."""

    node: str
    step: str
    param: str  # 'grid': the tuning grid of a model
    value: Any  # None for a grid left at the step's own
    basis: Basis
    confirmed: bool  # stated in the config

    def text(self) -> str:
        shown = "the step's grid" if self.param == "grid" and self.value is None else self.value
        return f"{self.node}.{self.param} = {shown} ({self.basis.text()})"


@dataclass
class Node:
    id: str
    step_name: str
    path: str  # YAML path, e.g. "pipeline.steps[3]"
    label: str | None = None
    cls: type[Step] | None = None  # None if the step type is unknown
    params: StepParams | None = None  # None if the parameters are invalid
    inputs: dict[str, list[Edge]] = field(default_factory=dict)
    children: list[Node] = field(default_factory=list)
    tainted: bool = False  # derived from a descriptive (label-using) step

    @property
    def stage(self) -> Stage | None:
        return self.cls.stage if self.cls else None

    @property
    def scope(self) -> Scope | None:
        return self.cls.scope if self.cls else None

    @property
    def is_block(self) -> bool:
        return self.cls is not None and issubclass(self.cls, BlockStep)

    def instantiate(self) -> Step:
        assert self.cls is not None and self.params is not None
        return self.cls(self.params)


@dataclass
class CompiledPipeline:
    nodes: list[Node]
    problems: list[Problem]

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def node(self, node_id: str) -> Node:
        for node in self.walk():
            if node.id == node_id:
                return node
        raise KeyError(node_id)

    def walk(self) -> Iterator[Node]:
        """All nodes, top level and nested, in config order."""

        def rec(nodes: list[Node]) -> Iterator[Node]:
            for node in nodes:
                yield node
                yield from rec(node.children)

        yield from rec(self.nodes)

    def asked_values(self) -> list[AskedValue]:
        """Every value in use that has no evidence and is the user's to give (the
        evidence rule, dev log R1): parameters and tuning grids whose basis is a
        choice of breathlab. ``confirmed``: the config states
        the value; otherwise the step's default is in use."""
        found = []
        for node in self.walk():
            if node.cls is None or node.params is None:
                continue
            stated = node.params.model_fields_set
            for name in type(node.params).model_fields:
                basis = type(node.params).basis_of(name)
                if basis is not None and basis.asked:
                    found.append(
                        AskedValue(
                            node.id,
                            node.step_name,
                            name,
                            getattr(node.params, name),
                            basis,
                            name in stated,
                        )
                    )
            grid = node.cls.grid_basis
            if grid is not None and grid.asked:
                given = getattr(node.params, "grid", None)
                found.append(
                    AskedValue(node.id, node.step_name, "grid", given, grid, given is not None)
                )
        return found

    def edges(self) -> Iterator[tuple[Edge, Node, str]]:
        """(edge, target node, input name) for all top-level data edges."""
        for node in self.nodes:
            for name, edges in node.inputs.items():
                for edge in edges:
                    yield edge, node, name


@dataclass
class _Produced:
    node: Node
    output: str
    type: type


class _Compiler:
    def __init__(self) -> None:
        self.problems: list[Problem] = []
        self.produced: list[_Produced] = []
        self.by_id: dict[str, Node] = {}

    def problem(self, node: Node | None, path: str, message: str, severity: str = "error") -> None:
        self.problems.append(
            Problem(path, message, severity=severity, node=node.id if node else None)  # type: ignore[arg-type]
        )

    # -- nodes ---------------------------------------------------------------
    def make_node(self, cfg: StepConfig, path: str) -> Node:
        path_label = f"{path} (id={cfg.id})"
        node = Node(id=cfg.id, step_name=cfg.step, path=path_label, label=cfg.label)
        cls = get_step(cfg.step)
        if cls is None:
            if cfg.step in REMOVED:
                more = f": {REMOVED[cfg.step]}"
            else:
                hint = suggest(cfg.step)
                more = f"; did you mean {', '.join(hint)}?" if hint else ""
            self.problem(node, f"{path_label}.step", f"unknown step type '{cfg.step}'{more}")
            return node
        node.cls = cls
        try:
            node.params = cls.Params.model_validate(cfg.params)
        except ValidationError as exc:
            for err in exc.errors():
                self.problem(node, format_loc(err["loc"], f"{path_label}.params"), err["msg"])
        if node.params is not None:
            for message in cls(node.params).check():
                self.problem(node, f"{path_label}.params", message)
        return node

    def compile_children(self, block: Node, cfg: StepConfig) -> None:
        children_steps: list[InFoldStep] = []
        for index, child_cfg in enumerate(cfg.steps):
            if not child_cfg.enabled:
                continue
            child_path = f"{block.path}.steps[{index}]"
            child = self.make_node(child_cfg, child_path)
            self.by_id[child.id] = child
            block.children.append(child)
            if child_cfg.inputs is not None:
                self.problem(child, child.path, "nested steps are chained by the block; no inputs")
            if child.cls is None:
                continue
            if child.cls.scope != Scope.IN_FOLD:
                self.problem(
                    child,
                    child.path,
                    f"'{child.step_name}' has scope '{child.cls.scope}'; only in_fold steps "
                    "can be nested in a CV block",
                )
            elif child.params is not None:
                children_steps.append(child.instantiate())  # type: ignore[arg-type]
        if block.params is not None and block.cls is not None:
            for message in block.instantiate().check_children(children_steps):  # type: ignore[attr-defined]
                self.problem(block, block.path, message)

    # -- wiring --------------------------------------------------------------
    def _resolve_ref(self, node: Node, path: str, ref: str, spec: Input) -> list[Edge]:
        source_id, _, output = ref.partition(".")
        source = self.by_id.get(source_id)
        if source is None or not any(p.node is source for p in self.produced):
            known = source is not None
            reason = (
                "is nested in a block or produces nothing"
                if known
                else "is not an earlier, enabled step"
            )
            self.problem(node, path, f"input source '{source_id}' {reason}")
            return []
        candidates = [p for p in self.produced if p.node is source]
        if output:
            candidates = [p for p in candidates if p.output == output]
            if not candidates:
                self.problem(node, path, f"step '{source_id}' has no output '{output}'")
                return []
        matching = [p for p in candidates if issubclass(p.type, spec.type)]
        if not matching:
            have = ", ".join(f"{p.output}: {p.type.__name__}" for p in candidates)
            self.problem(
                node, path, f"'{ref}' provides {have or 'nothing'}, needs {spec.type.__name__}"
            )
            return []
        if len(matching) > 1 and not spec.many:
            names = ", ".join(f"{source_id}.{p.output}" for p in matching)
            self.problem(node, path, f"'{ref}' is ambiguous; choose one of {names}")
            return []
        return [Edge(p.node.id, p.output, p.type.__name__) for p in matching]

    def wire(self, node: Node, cfg: StepConfig) -> None:
        assert node.cls is not None
        explicit = cfg.inputs if isinstance(cfg.inputs, dict) else {}
        restrict = set(cfg.inputs) if isinstance(cfg.inputs, list) else None
        for name in explicit:
            if name not in node.cls.inputs:
                valid = ", ".join(node.cls.inputs) or "none"
                self.problem(node, f"{node.path}.inputs.{name}", f"unknown input (valid: {valid})")
        for name, raw_spec in node.cls.inputs.items():
            spec = as_input(raw_spec)
            path = f"{node.path}.inputs.{name}"
            edges: list[Edge] = []
            if name in explicit:
                refs = explicit[name]
                for ref in [refs] if isinstance(refs, str) else refs:
                    edges.extend(self._resolve_ref(node, path, ref, spec))
                if not refs and not (spec.optional or spec.many):
                    self.problem(node, path, "this input is required; name a source step")
            else:
                pool = [p for p in self.produced if issubclass(p.type, spec.type)]
                if restrict is not None:
                    preferred = [p for p in pool if p.node.id in restrict]
                    pool = preferred or pool
                chosen = pool if spec.many else pool[-1:]
                edges = [Edge(p.node.id, p.output, p.type.__name__) for p in chosen]
                if not edges and not (spec.optional or spec.many):
                    self.problem(
                        node,
                        path,
                        f"no earlier step produces {spec.type.__name__}",
                    )
            if len(edges) > 1 and not spec.many:
                self.problem(node, path, "only one source allowed for this input")
            node.inputs[name] = edges

    # -- rules along edges ---------------------------------------------------
    def check_edges(self, nodes: list[Node]) -> None:
        for node in nodes:
            if node.cls is None:
                continue
            sources = [self.by_id[e.source] for edges in node.inputs.values() for e in edges]
            node.tainted = node.scope == Scope.DESCRIPTIVE or any(s.tainted for s in sources)
            for source in sources:
                if source.stage is not None and source.stage.order > node.cls.stage.order:
                    self.problem(
                        node,
                        node.path,
                        f"stage order: '{node.id}' ({node.cls.stage}) cannot use the output "
                        f"of '{source.id}' ({source.stage}), a later stage",
                    )
                if source.tainted and node.cls.stage in MODEL_INPUT_STAGES:
                    self.problem(
                        node,
                        node.path,
                        f"leakage: '{node.id}' ({node.cls.stage}) would use the output of "
                        f"'{source.id}', which is derived from a label-using descriptive step",
                    )


def compile_pipeline(config: PipelineConfig) -> CompiledPipeline:
    """Build and validate the DAG; never raises for config mistakes (see ``problems``)."""
    compiler = _Compiler()
    nodes: list[Node] = []
    for index, cfg in enumerate(config.steps):
        if not cfg.enabled:
            continue
        node = compiler.make_node(cfg, f"pipeline.steps[{index}]")
        compiler.by_id[node.id] = node
        nodes.append(node)
        if node.cls is None:
            continue
        if node.cls.scope == Scope.IN_FOLD:
            compiler.problem(
                node, node.path, "in_fold steps must be nested inside a CV block ('steps:')"
            )
        if node.is_block:
            compiler.compile_children(node, cfg)
        elif cfg.steps:
            compiler.problem(node, node.path, "only CV block steps can contain nested steps")
        compiler.wire(node, cfg)
        for output, type_ in node.cls.outputs.items():
            compiler.produced.append(_Produced(node, output, type_))
    if not nodes:
        compiler.problem(None, "pipeline.steps", "the pipeline has no (enabled) steps")
    compiler.check_edges(nodes)
    return CompiledPipeline(nodes=nodes, problems=compiler.problems)
