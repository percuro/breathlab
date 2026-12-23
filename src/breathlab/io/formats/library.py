"""Where format descriptions come from and which reader a source name means.

Descriptions live in the project config (``formats:``), in the package
(``breathlab/formats/*.yaml``) and in the user library (``<BREATHLAB_HOME>/formats/``).
"""

from __future__ import annotations

from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from breathlab import paths
from breathlab.io.formats.engine import make_reader_class
from breathlab.io.formats.schema import FormatDescription
from breathlab.io.readers.base import Reader, all_readers


class FormatError(Exception):
    """A format description file cannot be used (message names the problem, no values)."""


def parse_description(data: Any, source: str = "description") -> FormatDescription:
    try:
        return FormatDescription.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'description'}: {e['msg']}" for e in exc.errors()
        )
        raise FormatError(f"{source}: {problems}") from None


def load_description(path: Path) -> FormatDescription:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise FormatError(f"{Path(path).name}: cannot be read ({type(exc).__name__})") from None
    return parse_description(data, Path(path).name)


@cache
def shipped() -> dict[str, FormatDescription]:
    """Descriptions that come with breathlab, by id."""
    found = {}
    for entry in sorted(resources.files("breathlab.formats").iterdir(), key=lambda e: e.name):
        if entry.name.endswith(".yaml"):
            description = parse_description(
                yaml.safe_load(entry.read_text(encoding="utf-8")), entry.name
            )
            found[description.id] = description
    return found


def user_dir() -> Path:
    return paths.data_home() / "formats"


def user_library() -> dict[str, FormatDescription]:
    """Descriptions the user saved for reuse, by id (files that cannot be used are
    left out)."""
    found = {}
    folder = user_dir()
    for path in sorted(folder.glob("*.yaml")) if folder.is_dir() else []:
        try:
            description = load_description(path)
        except FormatError:
            continue
        found[description.id] = description
    return found


def delete_description(name: str) -> bool:
    """Remove a saved description from the user library (dev log R14); projects keep
    their own copy. False when no saved description has this id."""
    folder = user_dir()
    for path in sorted(folder.glob("*.yaml")) if folder.is_dir() else []:
        try:
            found = load_description(path).id
        except FormatError:
            continue
        if found == name:
            path.unlink()
            return True
    return False


def dump_description(description: FormatDescription) -> str:
    """The description as YAML (settings left at their default are not written)."""
    return yaml.safe_dump(as_config(description), sort_keys=False, allow_unicode=True)


def save_description(
    description: FormatDescription, folder: Path, *, replace: bool = False
) -> Path:
    """Write ``<folder>/<id>.yaml``; an existing file is only replaced on request."""
    target = Path(folder) / f"{description.id}.yaml"
    if target.exists() and not replace:
        raise FormatError(f"{target.name} exists already")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dump_description(description), encoding="utf-8")
    return target


def description_for(name: str) -> FormatDescription | None:
    """The shipped or saved description a source name means; None for a built-in reader
    or an unknown name."""
    if name in all_readers():
        return None
    return {**user_library(), **shipped()}.get(name)


def as_config(description: FormatDescription) -> dict[str, Any]:
    """The description as it is written into a project config (``formats.<id>``)."""
    data = description.model_dump(mode="json", exclude_defaults=True)
    return {"format": description.format, "id": description.id, **data}


def library_readers() -> dict[str, type[Reader]]:
    """Readers of the shipped and the user's descriptions (shipped wins on the same id),
    without the ids a coded reader answers to."""
    coded = all_readers()
    descriptions = {**user_library(), **shipped()}
    return {
        name: make_reader_class(description)
        for name, description in descriptions.items()
        if name not in coded
    }


def known_readers(config: Any = None) -> dict[str, type[Reader]]:
    """Every format breathlab reads: coded readers and plugins, then shipped and saved
    descriptions (a coded reader wins on the same name), by name. With a project
    ``config`` its own descriptions (``formats:``) come first, as ``resolve_reader``
    reads a source."""
    readers = {**library_readers(), **all_readers()}
    for name, description in (getattr(config, "formats", None) or {}).items():
        readers[name] = make_reader_class(description)
    return dict(sorted(readers.items()))


def resolve_reader(name: str, config: Any = None) -> type[Reader] | None:
    """The reader a source's ``reader`` name means: a description of the project config,
    else a coded reader or plugin, else a shipped description, else one of the user
    library. None: unknown."""
    formats = getattr(config, "formats", None) or {}
    if name in formats:
        return make_reader_class(formats[name])
    return known_readers().get(name)
