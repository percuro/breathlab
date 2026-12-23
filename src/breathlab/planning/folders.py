"""File-name patterns of a source (dev log R5: the dialog that turned folder levels into
fields is gone; a layout with folder fields can still be written in YAML)."""

from __future__ import annotations


def name_patterns(include: list[str] | None) -> list[str]:
    """The file-name part of include globs (``**/*.nos`` -> ``*.nos``); none: ``*``."""
    return [p.split("/")[-1] for p in include or []] or ["*"]
