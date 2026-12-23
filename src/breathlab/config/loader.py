"""YAML loading with ``use:`` includes and deep merging.

Any mapping may contain ``use:`` (a string or a list). Each entry is loaded and
merged *underneath* the mapping's own keys (own keys win):

* ``base.yaml`` / ``../shared/base.yaml`` — relative to the including file
  (``~`` is expanded, absolute paths work too);
* ``preset:<name>`` — ``breathlab/presets/<name>.yaml`` shipped with the package, else
  ``<data home>/presets/<name>.yaml`` (the file-name schemes of this installation);
* ``template:<name>`` — ``breathlab/pipeline/templates/<name>.yaml``, else a template
  saved on this installation (``<BREATHLAB_HOME>/templates/<name>.yaml``).

Merge rules (:func:`deep_merge`): mappings merge recursively; lists of mappings
that all carry an ``id`` merge item by item (an override item may set
``before: <id>`` / ``after: <id>`` to move or insert it, or ``remove: true`` to
drop it); any other value is replaced.
"""

from __future__ import annotations

import copy
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from breathlab import paths
from breathlab.config.errors import ConfigError, Problem

_PACKAGE_SCHEMES = {
    "preset": ("breathlab", "presets"),
    "template": ("breathlab", "pipeline", "templates"),
}
_MOVE_KEYS = ("before", "after", "remove")


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys (plain YAML silently keeps the last one)."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False) -> Any:
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)  # type: ignore[no-untyped-call]
        if key in seen:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate key '{key}'", key_node.start_mark
            )
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,  # type: ignore[arg-type]
)


def _parse_yaml(text: str, origin: str) -> dict[str, Any]:
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(Problem(origin, f"invalid YAML: {exc}")) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(Problem(origin, "top level must be a mapping"))
    return data


def read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(Problem(str(path), f"cannot read file: {exc.strerror}")) from None
    return _parse_yaml(text, str(path))


def saved_templates_dir() -> Path:
    """Pipeline templates saved on this installation (all projects)."""
    return paths.data_home() / "templates"


def saved_presets_dir() -> Path:
    """Presets of this installation: file-name schemes that stay private."""
    return paths.data_home() / "presets"


def shipped_template(name: str) -> bool:
    parts = _PACKAGE_SCHEMES["template"]
    return resources.files(parts[0]).joinpath(*parts[1:], f"{name}.yaml").is_file()


def _load_reference(ref: str, base_dir: Path | None, stack: tuple[str, ...]) -> dict[str, Any]:
    scheme, sep, name = ref.partition(":")
    if sep and scheme in _PACKAGE_SCHEMES:
        parts = _PACKAGE_SCHEMES[scheme]
        resource = resources.files(parts[0]).joinpath(*parts[1:], f"{name}.yaml")
        key = f"{scheme}:{name}"
        if key in stack:
            raise ConfigError(Problem(key, "circular 'use:' reference: " + " -> ".join(stack)))
        if resource.is_file():
            data = _parse_yaml(resource.read_text(encoding="utf-8"), key)
            return resolve_uses(data, None, (*stack, key))
        folder = saved_templates_dir() if scheme == "template" else saved_presets_dir()
        saved = folder / f"{name}.yaml"
        if not saved.is_file():
            raise ConfigError(Problem(f"use: {ref}", f"unknown {scheme} '{name}'"))
        return resolve_uses(read_yaml(saved), saved.parent, (*stack, key))

    if base_dir is None:
        raise ConfigError(
            Problem(f"use: {ref}", "packaged presets/templates may only use preset:/template:")
        )
    path = Path(ref).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    key = str(path)
    if key in stack:
        raise ConfigError(Problem(key, "circular 'use:' reference: " + " -> ".join(stack)))
    return resolve_uses(read_yaml(path), path.parent, (*stack, key))


def resolve_uses(data: Any, base_dir: Path | None, stack: tuple[str, ...] = ()) -> Any:
    """Recursively replace ``use:`` entries by the merged referenced documents."""
    if isinstance(data, list):
        return [resolve_uses(item, base_dir, stack) for item in data]
    if not isinstance(data, dict):
        return data
    own = {k: resolve_uses(v, base_dir, stack) for k, v in data.items() if k != "use"}
    if "use" not in data:
        return own
    refs = data["use"]
    if isinstance(refs, str):
        refs = [refs]
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        raise ConfigError(Problem("use", "must be a string or a list of strings"))
    merged: dict[str, Any] = {}
    for ref in refs:
        merged = deep_merge(merged, _load_reference(ref, base_dir, stack))
    return deep_merge(merged, own)


def _is_id_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(i, dict) and "id" in i for i in value)


def _merge_by_id(base: list[dict[str, Any]], over: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = [copy.deepcopy(item) for item in base]
    for raw in over:
        item = {k: v for k, v in raw.items() if k not in _MOVE_KEYS}
        ids = [entry["id"] for entry in result]
        item_id = item["id"]
        if raw.get("remove"):
            if item_id not in ids:
                raise ConfigError(Problem(f"id={item_id}", "'remove: true' for an unknown id"))
            result.pop(ids.index(item_id))
            continue
        if item_id in ids:
            index = ids.index(item_id)
            item = deep_merge(result.pop(index), item)
        else:
            index = len(result)
        anchor = raw.get("before") or raw.get("after")
        if anchor is not None:
            remaining = [entry["id"] for entry in result]
            if anchor not in remaining:
                raise ConfigError(Problem(f"id={item_id}", f"unknown anchor id '{anchor}'"))
            index = remaining.index(anchor) + (1 if raw.get("after") else 0)
        result.insert(index, item)
    return result


def deep_merge(base: Any, over: Any) -> Any:
    """Merge ``over`` onto ``base`` (see module docstring); inputs are not modified."""
    if isinstance(base, dict) and isinstance(over, dict):
        out = copy.deepcopy(base)
        for key, value in over.items():
            out[key] = deep_merge(out[key], value) if key in out else copy.deepcopy(value)
        return out
    if _is_id_list(base) and _is_id_list(over):
        return _merge_by_id(base, over)
    if isinstance(over, list) and _is_id_list(over):
        # nothing to merge with: still strip the move keys
        return _merge_by_id([], over)
    return copy.deepcopy(over)
