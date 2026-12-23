"""What breathlab remembers about *using* the files of a format (dev log R3 part B).

A format description says how one file is read. Using the files of a project needs two
more answers that the files do not give and that the user confirms once: how the file
names are read (person, repeat letter, timepoint) and, for raw sensor values, whether
they are resistances or conductances. Both are remembered per reader on this
installation (``<BREATHLAB_HOME>/formats/usage.yaml``), so the next project with files
of the same format gets them proposed. A project still holds its own answers in its
config; this file only feeds proposals. It holds patterns and choices, never a name.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import yaml

from breathlab import paths

FILE = "usage.yaml"
SIGNALS = ("resistance", "conductance")


@dataclass(frozen=True)
class Usage:
    names: dict[str, Any] | None = None  # a ``names`` rule as a project config holds it
    id_case: str | None = None  # upper | lower: how the person ID is written
    raw_signal: str | None = None  # resistance | conductance: what raw values are


def _path() -> Any:
    return paths.data_home() / "formats" / FILE


def _all() -> dict[str, Usage]:
    try:
        data = yaml.safe_load(_path().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    found = {}
    for reader, entry in (data if isinstance(data, dict) else {}).items():
        if not isinstance(entry, dict):
            continue
        names = entry.get("names")
        signal = entry.get("raw_signal")
        case = entry.get("id_case")
        found[str(reader)] = Usage(
            names=names if isinstance(names, dict) else None,
            id_case=case if case in ("upper", "lower") else None,
            raw_signal=signal if signal in SIGNALS else None,
        )
    return found


def usage_of(reader: str) -> Usage:
    """What is remembered for the files a reader reads (empty when nothing is)."""
    return _all().get(reader, Usage())


def remember(reader: str, **answers: Any) -> None:
    """Keep answers (``names``, ``id_case``, ``raw_signal``) for the next project with
    files of this reader. A convenience: a file that cannot be written is ignored."""
    known = _all()
    known[reader] = replace(known.get(reader, Usage()), **answers)
    data = {
        name: {k: v for k, v in asdict(usage).items() if v is not None}
        for name, usage in sorted(known.items())
    }
    try:
        _path().parent.mkdir(parents=True, exist_ok=True)
        _path().write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
    except OSError:
        pass
