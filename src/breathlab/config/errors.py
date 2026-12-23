"""Problems found while loading or validating a config, located by their YAML path."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Problem:
    """One finding, e.g. ``pipeline.steps[2] (id=perm).params.n: must be >= 1``."""

    path: str
    message: str
    severity: Severity = "error"
    node: str | None = None  # pipeline node the problem belongs to (for graph display)

    def __str__(self) -> str:
        prefix = "" if self.severity == "error" else "warning: "
        return f"{prefix}{self.path}: {self.message}" if self.path else f"{prefix}{self.message}"


class ConfigError(Exception):
    """Raised when a config cannot be loaded or is invalid."""

    def __init__(self, problems: Sequence[Problem] | Problem | str):
        if isinstance(problems, str):
            problems = [Problem("", problems)]
        elif isinstance(problems, Problem):
            problems = [problems]
        self.problems: list[Problem] = list(problems)
        super().__init__("\n".join(str(p) for p in self.problems))


def format_loc(loc: Iterable[int | str], prefix: str = "") -> str:
    """``("pipeline", "steps", 2, "params")`` -> ``pipeline.steps[2].params``."""
    out = prefix
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out
