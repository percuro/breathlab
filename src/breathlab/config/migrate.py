"""Config format versions (dev log M14).

A config may state ``schema_version``; without it, it is read as version 1. When the
format changes incompatibly, ``SCHEMA_VERSION`` goes up and a function here turns a
config of the version before into the new one, so that older projects keep opening.
A config written by a newer breathlab is refused instead of being misread.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from breathlab.config.errors import ConfigError, Problem

SCHEMA_VERSION = 1
# version -> function that turns a config of that version into the next one
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


def migrate(resolved: dict[str, Any]) -> dict[str, Any]:
    """The config in the current format (unchanged when it already is)."""
    stated = resolved.get("schema_version", 1)
    if not isinstance(stated, int) or isinstance(stated, bool) or stated < 1:
        raise ConfigError(Problem("schema_version", "must be a whole number from 1 on"))
    if stated > SCHEMA_VERSION:
        raise ConfigError(
            Problem(
                "schema_version",
                f"this config has format version {stated}; this breathlab reads up to "
                f"version {SCHEMA_VERSION} - update breathlab",
            )
        )
    version = stated
    while version < SCHEMA_VERSION:
        resolved = MIGRATIONS[version](resolved)
        version += 1
    if stated < SCHEMA_VERSION:
        resolved = {**resolved, "schema_version": SCHEMA_VERSION}
    return resolved
