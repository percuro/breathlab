"""Static check of the comparisons a pipeline reads (dev log M15 part B).

A ``model.dataset`` node turns one comparison (``contrasts:`` entry) into the data set
the steps after it read. Its outcome must be one the node handles (error); a step after
it that does not compute the comparison's design writes a note instead of a result
(warning, so that existing projects keep running).
"""

from __future__ import annotations

from typing import Any

from breathlab.config.errors import Problem
from breathlab.pipeline.graph import CompiledPipeline, Node

DATASET_STEP = "model.dataset"
OUTCOME_WORDS = {
    "binary": "two groups",
    "multiclass": "several classes",
    "continuous": "a continuous value",
}


def _downstream(pipeline: CompiledPipeline, start: Node) -> list[Node]:
    """Top-level nodes that read, directly or through others, an output of ``start``."""
    readers: dict[str, list[Node]] = {}
    for edge, target, _name in pipeline.edges():
        readers.setdefault(edge.source, []).append(target)
    seen: dict[str, Node] = {}
    todo = [start.id]
    while todo:
        for node in readers.get(todo.pop(), []):
            if node.id not in seen:
                seen[node.id] = node
                todo.append(node.id)
    return list(seen.values())


def cohort_fields(config: Any) -> set[str]:
    """Fields that decide cohort membership (``auto_from`` and the ``where`` keys of the
    cohort rules)."""
    found: set[str] = set()
    for spec in (getattr(config, "cohorts", None) or {}).values():
        if spec.auto_from:
            found.add(spec.auto_from)
        for rule in spec.rules.values():
            found |= set(rule.where)
    return found


def check_comparisons(config: Any, pipeline: CompiledPipeline) -> list[Problem]:
    contrasts = {c.name: c for c in getattr(config, "contrasts", None) or []}
    problems: list[Problem] = []
    defining = cohort_fields(config)
    for node in pipeline.walk():  # a clinical block must not carry the label (M18)
        if node.step_name == "features.clinical" and node.params is not None:
            leak = sorted(set(getattr(node.params, "fields", [])) & defining)
            if leak:
                problems.append(
                    Problem(
                        f"{node.path}.params.fields",
                        f"{', '.join(leak)} decide(s) the cohorts; as a feature it would put "
                        "the label into the model",
                        node=node.id,
                    )
                )
    for node in pipeline.walk():
        if node.cls is None or node.params is None:
            continue
        if node.step_name != DATASET_STEP:
            problems += _direct(node, contrasts)
            continue
        name = getattr(node.params, "contrast", None)
        contrast = contrasts.get(name)  # type: ignore[arg-type]
        if contrast is None:
            known = ", ".join(sorted(contrasts)) or "none"
            problems.append(
                Problem(
                    f"{node.path}.params.contrast",
                    f"unknown comparison '{name}' (defined: {known})",
                    node=node.id,
                )
            )
            continue
        if contrast.outcome not in node.cls.outcomes:
            problems.append(
                Problem(
                    f"{node.path}.params.contrast",
                    f"comparison '{name}' has {OUTCOME_WORDS[contrast.outcome]} as outcome; "
                    "the models handle classes (explain.correlation correlates the features "
                    "with a continuous value)",
                    node=node.id,
                )
            )
            continue
        for later in _downstream(pipeline, node):
            estimator = later.children[-1].cls if later.children else None
            needed = "regression" if contrast.outcome == "continuous" else "classification"
            if estimator is not None and getattr(estimator, "role", "") == "estimator":
                task = getattr(estimator, "task", "classification")
                if task != needed:
                    problems.append(
                        Problem(
                            later.path,
                            f"{estimator.name} does not fit "
                            f"{OUTCOME_WORDS[contrast.outcome]} (comparison '{name}'); "
                            + (
                                "use model.enet_regression, model.pls_regression or "
                                "model.rf_regression"
                                if needed == "regression"
                                else "use a classifier"
                            ),
                            node=later.id,
                        )
                    )
            if later.cls is not None and contrast.outcome not in later.cls.outcomes:
                reporting = all(
                    t.__name__ in ("StatTable", "Figure") for t in later.cls.outputs.values()
                )
                problems.append(
                    Problem(
                        later.path,
                        f"{later.step_name} handles two groups; comparison '{name}' has "
                        f"{OUTCOME_WORDS[contrast.outcome]}"
                        + (" - it is skipped with a note" if reporting else ""),
                        severity="warning" if reporting else "error",
                        node=later.id,
                    )
                )
                continue
            designs = later.cls.designs if later.cls is not None else None
            if designs is not None and contrast.design not in designs:
                problems.append(
                    Problem(
                        later.path,
                        f"{later.step_name} is not computed for comparison '{name}' "
                        f"({contrast.design}): {later.cls.design_note}",  # type: ignore[union-attr]
                        severity="warning",
                        node=later.id,
                    )
                )
    return problems


def _direct(node: Node, contrasts: dict[str, Any]) -> list[Problem]:
    """A step that reads one comparison itself (a ``contrast`` parameter next to the
    groups as input): outcome it cannot handle -> error, design it skips -> warning."""
    name = getattr(node.params, "contrast", None)
    if not isinstance(name, str) or node.cls is None:
        return []
    contrast = contrasts.get(name)
    if contrast is None:
        known = ", ".join(sorted(contrasts)) or "none"
        return [
            Problem(
                f"{node.path}.params.contrast",
                f"unknown comparison '{name}' (defined: {known})",
                node=node.id,
            )
        ]
    if contrast.outcome not in node.cls.outcomes:
        return [
            Problem(
                f"{node.path}.params.contrast",
                f"{node.step_name} does not handle comparison '{name}' "
                f"({OUTCOME_WORDS[contrast.outcome]} as outcome)",
                node=node.id,
            )
        ]
    designs = node.cls.designs
    if designs is not None and contrast.design not in designs:
        return [
            Problem(
                node.path,
                f"{node.step_name} is not computed for comparison '{name}' "
                f"({contrast.design}): {node.cls.design_note}",
                severity="warning",
                node=node.id,
            )
        ]
    return []
