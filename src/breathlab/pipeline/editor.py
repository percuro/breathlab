"""Edit operations and the drawable graph of the interactive pipeline editor (M8).

The YAML step list stays the single source of truth (DESIGN §5.5). Every edit is
applied to a copy of the explicit step list and accepted only when the existing
compiler accepts it: no new error and no connection changed other than the one the
user made. The rules (artefact types, stage order, leakage, CV-block nesting) are
therefore never re-implemented here.

Connections are written as explicit ``inputs`` of the target step; a source that
comes later in the list is moved just before the target (or the target just after
the source) when that changes nothing else.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from breathlab.config.errors import Problem
from breathlab.config.models import PipelineConfig
from breathlab.pipeline.graph import CompiledPipeline, Node, compile_pipeline
from breathlab.pipeline.registry import get_step
from breathlab.pipeline.step import InFoldStep
from breathlab.pipeline.types import Artefact, Scope, as_input

EdgeKey = tuple[str, str, str, str]  # (source, output, target, input)
Steps = list[dict[str, Any]]


class EditRejected(Exception):
    """The edit would break the pipeline; ``str(exc)`` says why."""


# --- helpers -------------------------------------------------------------------------------
def _compile(steps: Steps) -> CompiledPipeline | None:
    try:
        return compile_pipeline(PipelineConfig.model_validate({"steps": steps}))
    except ValidationError:
        return None


def edge_keys(pipeline: CompiledPipeline) -> set[EdgeKey]:
    return {(e.source, e.output, target.id, name) for e, target, name in pipeline.edges()}


def _error_keys(pipeline: CompiledPipeline) -> set[tuple[str | None, str]]:
    return {(p.node, p.message) for p in pipeline.errors}


def _index(steps: Steps, step_id: str) -> int:
    for i, step in enumerate(steps):
        if step.get("id") == step_id:
            return i
    raise EditRejected(f"'{step_id}' is not a top-level step")


def _ref(pipeline: CompiledPipeline, source: str, output: str) -> str:
    """'source' when the source has one output, else 'source.output'."""
    cls = pipeline.node(source).cls
    return source if cls is not None and len(cls.outputs) == 1 else f"{source}.{output}"


def _current_refs(pipeline: CompiledPipeline, target: str, name: str) -> list[str]:
    node = pipeline.node(target)
    return [_ref(pipeline, e.source, e.output) for e in node.inputs.get(name, [])]


def _set_input(
    item: dict[str, Any], pipeline: CompiledPipeline, name: str, value: str | list[str]
) -> None:
    inputs = item.get("inputs")
    if isinstance(inputs, list):
        # a restriction list -> the explicit mapping of today's wiring, then the change
        node = pipeline.node(item["id"])
        inputs = {
            n: (refs if as_input(node.cls.inputs[n]).many else refs[0])  # type: ignore[union-attr]
            for n in node.inputs
            if (refs := _current_refs(pipeline, item["id"], n))
        }
    inputs = dict(inputs or {})
    inputs[name] = value
    item["inputs"] = inputs


def _first_reason(before: CompiledPipeline, after: CompiledPipeline | None) -> str | None:
    if after is None:
        return "the step list would not be valid"
    new = _error_keys(after) - _error_keys(before)
    return sorted(m for _, m in new)[0] if new else None


def _input_spec(node: Node, name: str) -> Any:
    if node.cls is None or name not in node.cls.inputs:
        raise EditRejected(f"'{node.id}' has no input '{name}'")
    return as_input(node.cls.inputs[name])


def _apply(
    before: CompiledPipeline,
    orders: list[Steps],
    target: str,
    name: str,
    value: str | list[str],
    expected: set[EdgeKey],
) -> Steps:
    reason = "no valid way to make this change"
    for order in orders:
        candidate = copy.deepcopy(order)
        _set_input(candidate[_index(candidate, target)], before, name, value)
        after = _compile(candidate)
        problem = _first_reason(before, after)
        if problem is None and after is not None and edge_keys(after) == expected:
            return candidate
        reason = problem or "it would change other connections of the pipeline"
    raise EditRejected(reason)


# --- edits ---------------------------------------------------------------------------------
def connect(steps: Steps, source: str, output: str, target: str, name: str) -> Steps:
    """New step list with ``source.output`` feeding input ``name`` of ``target``.

    A single input is replaced, a multi-input gains the source. Raises
    :class:`EditRejected` with the compiler's reason when the result is not valid.
    """
    before = _compile(steps)
    if before is None:
        raise EditRejected("the step list is not valid")
    if source == target:
        raise EditRejected("a step cannot feed itself")
    spec = _input_spec(before.node(target), name)
    if before.node(source).cls is None or output not in before.node(source).cls.outputs:  # type: ignore[union-attr]
        raise EditRejected(f"'{source}' has no output '{output}'")
    edges = edge_keys(before)
    key = (source, output, target, name)
    if key in edges:
        raise EditRejected("already connected")
    ref = _ref(before, source, output)
    old = {k for k in edges if k[2] == target and k[3] == name}
    expected = (edges if spec.many else edges - old) | {key}
    value: str | list[str] = [*_current_refs(before, target, name), ref] if spec.many else ref
    i_source, i_target = _index(steps, source), _index(steps, target)
    if i_source < i_target:
        orders = [steps]
    else:  # the source must come first: move it up, or else move the target down
        up = [s for s in steps if s.get("id") != source]
        up.insert(_index(up, target), steps[i_source])
        down = [s for s in steps if s.get("id") != target]
        down.insert(_index(down, source) + 1, steps[i_target])
        orders = [up, down]
    return _apply(before, orders, target, name, value, expected)


def disconnect(steps: Steps, source: str, output: str, target: str, name: str) -> Steps:
    """New step list without the connection; only optional and multi-inputs can lose one."""
    before = _compile(steps)
    if before is None:
        raise EditRejected("the step list is not valid")
    spec = _input_spec(before.node(target), name)
    if not (spec.optional or spec.many):
        raise EditRejected(
            f"'{target}' needs this input; connect another step to it to replace this one"
        )
    key = (source, output, target, name)
    edges = edge_keys(before)
    if key not in edges:
        raise EditRejected("not connected")
    drop = _ref(before, source, output)
    remaining = [r for r in _current_refs(before, target, name) if r != drop]
    return _apply(before, [steps], target, name, remaining, edges - {key})


def insert_index(steps: Steps, step_type: str, parent: Steps | None = None) -> int:
    """Where a new step of ``step_type`` goes: top level after the last step of its stage
    or an earlier one; in a CV block transforms before the model, a model last."""
    cls = get_step(step_type)
    if parent is not None:
        if cls is not None and issubclass(cls, InFoldStep) and cls.role == "transform":
            roles = [getattr(get_step(s.get("step", "")), "role", None) for s in parent]
            return next((i for i, r in enumerate(roles) if r == "estimator"), len(parent))
        return len(parent)
    if cls is None:
        return len(steps)
    position = 0
    for i, step in enumerate(steps):
        other = get_step(step.get("step", ""))
        if other is None or other.stage.order <= cls.stage.order:
            position = i + 1
    return position


def insert_step(steps: Steps, step_type: str, step_id: str, parent: str | None = None) -> Steps:
    """New step list with a step of ``step_type`` at its :func:`insert_index` (top level,
    or nested in the CV block ``parent``). Not validated: a new step may still lack an
    input; the editor shows that on the node."""
    new = copy.deepcopy(steps)
    container = new
    if parent is not None:
        container = new[_index(new, parent)].setdefault("steps", [])
    position = insert_index(new, step_type, container if parent is not None else None)
    container.insert(position, {"id": step_id, "step": step_type})
    return new


@dataclass(frozen=True)
class Rewired:
    """An input of an existing step whose sources changed through an add/remove."""

    target: str
    input: str
    before: tuple[str, ...]
    after: tuple[str, ...]


def rewired(before: CompiledPipeline | None, after: CompiledPipeline | None) -> list[Rewired]:
    """Inputs of steps present in both pipelines whose sources changed."""
    if before is None or after is None:
        return []
    ids_after = {n.id for n in after.nodes}

    def sources(p: CompiledPipeline) -> dict[tuple[str, str], tuple[str, ...]]:
        out: dict[tuple[str, str], list[str]] = {}
        for edge, target, name in p.edges():
            out.setdefault((target.id, name), []).append(f"{edge.source}.{edge.output}")
        return {k: tuple(v) for k, v in out.items()}

    old, new = sources(before), sources(after)
    return [
        Rewired(target, name, old.get((target, name), ()), new.get((target, name), ()))
        for target, name in sorted(set(old) | set(new))
        if target in ids_after
        and any(n.id == target for n in before.nodes)
        and old.get((target, name), ()) != new.get((target, name), ())
    ]


# --- templates -----------------------------------------------------------------------------
def save_template(steps: Steps, folder: Path, name: str) -> Path:
    """Write the step list as a reusable pipeline template ``<folder>/<name>.yaml``."""
    from breathlab.config import dump_yaml
    from breathlab.paths import safe_name

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{safe_name(name, 'pipeline')}.yaml"
    path.write_text(dump_yaml({"steps": steps}), encoding="utf-8")
    return path


def list_templates(folder: Path) -> dict[str, Path]:
    """Saved templates in ``folder`` (name -> path); files that are not a step list are
    left out."""
    out: dict[str, Path] = {}
    for path in sorted(folder.glob("*.yaml")) if folder.is_dir() else []:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(data, dict) and isinstance(data.get("steps"), list):
            out[path.stem] = path
    return out


# --- drawable graph ------------------------------------------------------------------------
# Top-down layered layout (longest path from the sources, as in Sugiyama-style DAG drawing):
# every step sits one row below its lowest source, so connections always point down and a
# chain of steps stays a column; inside a row, steps are ordered by the mean position of
# their sources (barycentre heuristic, fewer crossings), ties in config order. Inputs are on
# the top edge, outputs on the bottom edge. Sizes in px, matched by flow.css.
PORT_W, NODE_W, CHILD_W, CHILD_H = 96, 200, 150, 60
PORT_H, HEAD_H, HINT_H, GAP_X, GAP_Y, PAD = 20, 62, 18, 36, 48, 14


def _artefact_types() -> list[type[Artefact]]:
    out: list[type[Artefact]] = []
    todo = list(Artefact.__subclasses__())
    while todo:
        cls = todo.pop(0)
        out.append(cls)
        todo.extend(cls.__subclasses__())
    return out


def _ports(node: Node) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if node.cls is None or node.scope == Scope.IN_FOLD:
        return [], []
    types = _artefact_types()
    inputs = []
    for name, raw in node.cls.inputs.items():
        spec = as_input(raw)
        inputs.append(
            {
                "name": name,
                "type": spec.type.__name__,
                "accepts": [t.__name__ for t in types if issubclass(t, spec.type)],
                "optional": spec.optional,
                "many": spec.many,
            }
        )
    outputs = [{"name": n, "type": t.__name__} for n, t in node.cls.outputs.items()]
    return inputs, outputs


def _size(node: Node) -> tuple[int, int]:
    inputs, outputs = _ports(node)
    width = max(NODE_W, PORT_W * max(len(inputs), len(outputs)))
    height = 2 * PORT_H + HEAD_H
    if node.children:
        width = max(width, len(node.children) * (CHILD_W + PAD) + PAD)
        height += HINT_H + CHILD_H + 2 * PAD
    return width, height


def flow_graph(
    pipeline: CompiledPipeline,
    problems: list[Problem] | None = None,
    status: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Nodes and edges for the editor component (layered layout, see above); a CV block
    holds its nested steps; ports carry the artefact types an input accepts, so the
    client can refuse wrong types while dragging."""
    problems = pipeline.problems if problems is None else problems
    status = status or {}
    errors: dict[str, list[str]] = {}
    for p in problems:
        if p.node and p.severity == "error":
            errors.setdefault(p.node, []).append(p.message)

    layer: dict[str, int] = {}
    sources: dict[str, list[str]] = {}
    for node in pipeline.nodes:  # config order: sources come first
        sources[node.id] = [e.source for edges in node.inputs.values() for e in edges]
        layer[node.id] = max((layer[s] + 1 for s in sources[node.id] if s in layer), default=0)
    rows: list[list[Node]] = [[] for _ in range(max(layer.values(), default=-1) + 1)]
    for node in pipeline.nodes:
        rows[layer[node.id]].append(node)

    def data(node: Node) -> dict[str, Any]:
        inputs, outputs = _ports(node)
        return {
            "title": node.label or node.id,
            "step": node.step_name,
            "stage": node.stage.value if node.stage else None,
            "summary": node.cls.summary() if node.cls else "",
            "descriptive": node.scope == Scope.DESCRIPTIVE,
            "inputs": inputs,
            "outputs": outputs,
            "errors": errors.get(node.id, []),
            "state": status.get(node.id),
        }

    def row_width(nodes: list[Node]) -> int:
        return sum(_size(n)[0] for n in nodes) + GAP_X * (len(nodes) - 1)

    centre: dict[str, float] = {}
    for depth, row in enumerate(rows):
        if depth:
            order = {n.id: i for i, n in enumerate(row)}

            def barycentre(node: Node) -> float:
                known = [centre[s] for s in sources[node.id] if s in centre]
                return sum(known) / len(known) if known else float("inf")

            row.sort(key=lambda n: (barycentre(n), order[n.id]))
        x = -row_width(row) / 2
        for node in row:
            centre[node.id] = x + _size(node)[0] / 2
            x += _size(node)[0] + GAP_X

    out: list[dict[str, Any]] = []
    y = 0
    for row in rows:
        for node in row:
            width, height = _size(node)
            out.append(
                {
                    "id": node.id,
                    "type": "block" if node.children else "step",
                    "position": {"x": round(centre[node.id] - width / 2), "y": y},
                    "style": {"width": f"{width}px", "height": f"{height}px"},
                    "data": data(node),
                }
            )
            for i, child in enumerate(node.children):
                out.append(
                    {
                        "id": child.id,
                        "type": "child",
                        "parentNode": node.id,
                        "extent": "parent",
                        "draggable": False,
                        "position": {
                            "x": PAD + i * (CHILD_W + PAD),
                            "y": PORT_H + HEAD_H + HINT_H + PAD,
                        },
                        "style": {"width": f"{CHILD_W}px", "height": f"{CHILD_H}px"},
                        "data": data(child),
                    }
                )
        y += max(_size(n)[1] for n in row) + GAP_Y

    edges: list[dict[str, Any]] = []
    for edge, target, name in pipeline.edges():
        spec = as_input(target.cls.inputs[name]) if target.cls else None
        edges.append(
            {
                "id": f"{edge.source}.{edge.output}->{target.id}.{name}",
                "source": edge.source,
                "sourceHandle": f"out:{edge.output}",
                "target": target.id,
                "targetHandle": f"in:{name}",
                "data": {
                    "type": edge.type_name,
                    "removable": bool(spec and (spec.optional or spec.many)),
                },
            }
        )
    for node in pipeline.nodes:
        for a, b in zip(node.children, node.children[1:], strict=False):
            edges.append(
                {
                    "id": f"{a.id}->{b.id}",
                    "source": a.id,
                    "target": b.id,
                    "class": "bl-flow-chain",
                    "selectable": False,
                    "data": {"removable": False},
                }
            )
    return {"nodes": out, "edges": edges}
