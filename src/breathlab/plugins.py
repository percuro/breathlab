"""Plugin loading shared by the registries (readers, pipeline steps), dev log M23 B.

A plugin is a distribution with entry points in ``breathlab.steps`` or
``breathlab.readers``; importing the entry point's module registers what it defines. It
imports only ``breathlab.api`` and starts with ``api.require(1)``, so an incompatible
plugin raises before it registers anything. A plugin that fails to load is recorded and
skipped; built-in modules still fail loudly.

While a plugin is being written it need not be installed: the modules named in the
environment variable ``BREATHLAB_PLUGINS`` (comma-separated, importable) are loaded the
same way, also by the processes that run jobs. breathlab's own tests load their engine
test steps like this (``tests/engine_steps.py``).
"""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, entry_points, packages_distributions
from importlib.metadata import version as dist_version
from typing import Any

PLUGIN_API_VERSION = 1
GROUPS = ("breathlab.steps", "breathlab.readers")
DEVELOPMENT = "BREATHLAB_PLUGINS"  # environment variable and the group shown for it


class PluginAPIError(ImportError):
    """The plugin was written for another version of ``breathlab.api``."""


@dataclass(frozen=True)
class PluginInfo:
    group: str
    name: str  # entry point name
    value: str  # entry point target (module)
    distribution: str | None
    version: str | None
    error: str | None = None  # why it was not loaded

    @property
    def loaded(self) -> bool:
        return self.error is None


_PLUGINS: dict[tuple[str, str], PluginInfo] = {}


def require(version: int) -> None:
    """First line of a plugin module: ``api.require(1)``. Raises when this breathlab
    offers another API version, before the plugin registers anything."""
    if version != PLUGIN_API_VERSION:
        raise PluginAPIError(
            f"written for breathlab plugin API {version}; this breathlab offers "
            f"{PLUGIN_API_VERSION}"
        )


def _distribution(ep: Any) -> tuple[str | None, str | None]:
    dist = getattr(ep, "dist", None)
    if dist is not None:
        return dist.metadata["Name"], dist.version
    return distribution_of(str(getattr(ep, "module", "") or ep.value.split(":")[0]))


def distribution_of(module: str) -> tuple[str | None, str | None]:
    """(distribution, version) that installs the top-level package of ``module``."""
    top = module.split(".")[0]
    names = packages_distributions().get(top) or []
    if not names:
        return None, None
    try:
        return names[0], dist_version(names[0])
    except PackageNotFoundError:
        return names[0], None


def load_plugins(modules: Iterable[str], group: str) -> None:
    """Import the built-in ``modules`` and every entry point of ``group``; importing a
    module registers what it defines. A failing plugin is recorded, not raised."""
    for module in modules:
        importlib.import_module(module)
    log = logging.getLogger("breathlab")
    for ep in entry_points(group=group):
        dist, version = _distribution(ep)
        error = None
        try:
            ep.load()
        except Exception as exc:  # a broken plugin must not stop breathlab
            error = f"{type(exc).__name__}: {exc}"
            log.warning("plugin %s (%s) not loaded: %s", ep.name, group, error)
        _PLUGINS[(group, ep.name)] = PluginInfo(group, ep.name, ep.value, dist, version, error)
    for module in filter(None, (m.strip() for m in os.environ.get(DEVELOPMENT, "").split(","))):
        if (DEVELOPMENT, module) in _PLUGINS:
            continue
        error = None
        try:
            importlib.import_module(module)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log.warning("plugin module %s (%s) not loaded: %s", module, DEVELOPMENT, error)
        _PLUGINS[(DEVELOPMENT, module)] = PluginInfo(
            DEVELOPMENT, module, module, *distribution_of(module), error
        )


def installed() -> list[PluginInfo]:
    """Every plugin entry point seen so far (both registries are loaded first)."""
    from breathlab.io.readers.base import all_readers
    from breathlab.pipeline.registry import all_steps

    all_steps()
    all_readers()
    return sorted(_PLUGINS.values(), key=lambda p: (p.group, p.name))


def origin(cls: type) -> dict[str, Any] | None:
    """Where a step or reader class comes from when it is not breathlab's own: module,
    distribution and version (None for breathlab)."""
    module = str(getattr(cls, "__module__", ""))
    if module == "breathlab" or module.startswith("breathlab."):
        return None
    dist, version = distribution_of(module)
    return {"module": module, "distribution": dist, "version": version}


def plugin_steps(step_types: Iterable[str]) -> list[dict[str, Any]]:
    """The step types among ``step_types`` that plugins registered, with their origin
    (run manifest and frozen package: the code that computed a result is named)."""
    from breathlab.pipeline.registry import get_step

    out = []
    for name in sorted(set(step_types)):
        cls = get_step(name)
        found = origin(cls) if cls is not None else None
        if found is not None:
            out.append({"step": name, **found})
    return out


def config_step_types(config: Any) -> list[str]:
    """Every step type of a config's pipeline (also inside blocks)."""

    def walk(steps: Any) -> Iterable[str]:
        for step in steps or []:
            if getattr(step, "step", None):
                yield str(step.step)
            yield from walk(getattr(step, "steps", None))

    return list(walk(getattr(getattr(config, "pipeline", None), "steps", [])))
