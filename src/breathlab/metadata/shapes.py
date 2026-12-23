"""Masked file-name shapes: show how unrecognised names are built, without IDs.

Digits become ``9``, letters ``a`` / ``A``; separators and a few fixed words (``rerun``,
the extension) stay. ``20240312-1015_s12-A_T0_SN12345.nos``
-> ``99999999-9999_a99-A_A9_AA99999.nos``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

KEEP = {"rerun"}
_TOKEN = re.compile(r"([A-Za-z0-9]+)")


def name_shape(name: str) -> str:
    stem, dot, extension = name.rpartition(".")
    if not dot:
        stem, extension = name, ""

    def mask(match: re.Match[str]) -> str:
        token = match.group(1)
        if token.lower() in KEEP:
            return token
        token = re.sub(r"[0-9]", "9", token)
        token = re.sub(r"[a-z]", "a", token)
        return re.sub(r"[A-Z]", "A", token)

    return _TOKEN.sub(mask, stem) + (f".{extension}" if dot else "")


def top_shapes(names: Iterable[str], n: int = 5) -> list[tuple[str, int]]:
    """Most frequent shapes of the file names (folders stripped)."""
    return Counter(
        name_shape(str(x).replace("\\", "/").rsplit("/", 1)[-1]) for x in names
    ).most_common(n)
