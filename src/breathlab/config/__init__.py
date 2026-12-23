"""Run configuration: YAML in/out, ``use:`` includes, validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from breathlab.config.errors import ConfigError, Problem, format_loc
from breathlab.config.loader import deep_merge, read_yaml, resolve_uses
from breathlab.config.models import PipelineConfig, RunConfig, StepConfig
from breathlab.io.files import sha256_json
from breathlab.paths import safe_name

__all__ = [
    "ConfigError",
    "LoadedConfig",
    "PipelineConfig",
    "Problem",
    "RunConfig",
    "StepConfig",
    "config_from_resolved",
    "deep_merge",
    "dump_yaml",
    "load_config",
]


@dataclass(frozen=True)
class LoadedConfig:
    config: RunConfig
    resolved: dict[str, Any]  # after `use:` merging, before validation defaults
    base_dir: Path  # folder relative paths are resolved against
    source: Path | None  # the YAML file, if any

    @property
    def sha256(self) -> str:
        return sha256_json(self.resolved)


def _step_label(resolved: dict[str, Any], loc: tuple[int | str, ...]) -> dict[int, str]:
    """Map positions in ``loc`` that index a step list to ' (id=...)' annotations."""
    notes: dict[int, str] = {}
    node: Any = resolved
    for pos, part in enumerate(loc):
        try:
            node = node[part]
        except (KeyError, IndexError, TypeError):
            break
        if isinstance(part, int) and isinstance(node, dict) and "id" in node:
            notes[pos] = f" (id={node['id']})"
    return notes


def _validation_problems(exc: ValidationError, resolved: dict[str, Any]) -> list[Problem]:
    problems = []
    for err in exc.errors():
        loc = tuple(err["loc"])
        notes = _step_label(resolved, loc)
        path = ""
        for pos, part in enumerate(loc):
            path = format_loc([part], path) + notes.get(pos, "")
        problems.append(Problem(path, err["msg"]))
    return problems


def config_from_resolved(
    resolved: dict[str, Any], base_dir: Path, source: Path | None = None
) -> LoadedConfig:
    """Validate an already ``use:``-resolved mapping (e.g. a queued snapshot). A
    ``validation:`` section gets its pipeline from the frozen model's package."""
    from breathlab.config.migrate import migrate
    from breathlab.ml.frozen import PackageError, expand_validation

    resolved = migrate(resolved)
    try:
        resolved = expand_validation(resolved, base_dir)
    except PackageError as exc:
        raise ConfigError(Problem("validation.model", str(exc))) from None
    try:
        config = RunConfig.model_validate(resolved, context={"base_dir": base_dir})
    except ValidationError as exc:
        raise ConfigError(_validation_problems(exc, resolved)) from None
    return LoadedConfig(config=config, resolved=resolved, base_dir=base_dir, source=source)


def load_config(path: Path | str) -> LoadedConfig:
    """Read a run config, resolve ``use:`` includes and validate it."""
    path = Path(path).expanduser().resolve()
    resolved = resolve_uses(read_yaml(path), path.parent, (str(path),))
    resolved.setdefault("name", safe_name(path.stem))
    return config_from_resolved(resolved, path.parent, path)


def dump_yaml(data: dict[str, Any]) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
