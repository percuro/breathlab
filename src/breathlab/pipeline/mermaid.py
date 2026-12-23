"""Mermaid flowchart of a compiled pipeline (CLI, report, live view in the UI)."""

from __future__ import annotations

import re

from breathlab.pipeline.graph import CompiledPipeline, Node
from breathlab.pipeline.types import Stage

_CLASS_DEFS = {
    "descriptive": "stroke-dasharray: 5 3",
    "infold": "fill:#eef4ff,stroke:#5b7bd5",
    "error": "stroke:#d03030,stroke-width:3px",
    "done": "fill:#e3f5e1,stroke:#3c8c3c",
    "cached": "fill:#eeeeee,stroke:#888888",
    "running": "fill:#fff4d6,stroke:#d49a00,stroke-width:3px",
    "failed": "fill:#fbe0e0,stroke:#d03030,stroke-width:3px",
    "cancelled": "fill:#f2f2f2,stroke:#d03030,stroke-dasharray: 2 2",
    "skipped": "fill:#f7f7f7,stroke:#bbbbbb",
}


def _mid(prefix: str, node_id: str) -> str:
    return f"{prefix}_{re.sub(r'[^A-Za-z0-9_]', '_', node_id)}"


def _text(value: str) -> str:
    return value.replace('"', "#quot;").replace("<", "#lt;").replace(">", "#gt;")


def _label(node: Node) -> str:
    title = _text(node.label or node.id)
    return f'"<b>{title}</b><br/><small>{_text(node.step_name)}</small>"'


def to_mermaid(
    pipeline: CompiledPipeline,
    status: dict[str, str] | None = None,
    direction: str = "LR",
) -> str:
    """Render the pipeline; ``status`` maps node id -> state for live colouring."""
    status = status or {}
    error_nodes = {p.node for p in pipeline.errors if p.node}
    lines = [f"flowchart {direction}"]
    classes: dict[str, list[str]] = {}

    def tag(mermaid_id: str, node: Node) -> None:
        if node.scope is not None and node.scope.value == "descriptive":
            classes.setdefault("descriptive", []).append(mermaid_id)
        if node.scope is not None and node.scope.value == "in_fold":
            classes.setdefault("infold", []).append(mermaid_id)
        state = status.get(node.id)
        if state in _CLASS_DEFS:
            classes.setdefault(state, []).append(mermaid_id)
        if node.id in error_nodes:
            classes.setdefault("error", []).append(mermaid_id)

    by_stage: dict[str, list[Node]] = {}
    for node in pipeline.nodes:
        stage = node.stage.value if node.stage else "unknown"
        by_stage.setdefault(stage, []).append(node)
    stage_order = [s.value for s in Stage] + ["unknown"]

    for stage in stage_order:
        if stage not in by_stage:
            continue
        lines.append(f'  subgraph stage_{stage}["{stage}"]')
        for node in by_stage[stage]:
            if node.is_block or node.children:
                block_id = _mid("b", node.id)
                lines.append(f"    subgraph {block_id}[{_label(node)}]")
                lines.append("      direction LR")
                previous = None
                for child in node.children:
                    child_id = _mid("n", child.id)
                    lines.append(f"      {child_id}[{_label(child)}]")
                    tag(child_id, child)
                    if previous:
                        lines.append(f"      {previous} --> {child_id}")
                    previous = child_id
                lines.append("    end")
                tag(block_id, node)
            else:
                node_id = _mid("n", node.id)
                lines.append(f"    {node_id}[{_label(node)}]")
                tag(node_id, node)
        lines.append("  end")

    def ref(node_id: str) -> str:
        node = pipeline.node(node_id)
        return _mid("b", node_id) if (node.is_block or node.children) else _mid("n", node_id)

    for edge, target, _name in pipeline.edges():
        lines.append(f"  {ref(edge.source)} -->|{edge.type_name}| {ref(target.id)}")

    for name, style in _CLASS_DEFS.items():
        lines.append(f"  classDef {name} {style}")
    for name, ids in classes.items():
        lines.append(f"  class {','.join(ids)} {name}")
    return "\n".join(lines) + "\n"
