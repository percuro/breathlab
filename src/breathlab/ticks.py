"""Progress from inside worker processes (dev log R13).

The folds of a cross-validation run in worker processes; the run sees a fold only when
it is finished. A long fit (the CNN: minutes per fit, hours per fold) reports its own
units - epochs - through files: the worker counts in memory and writes its count to
``<folder>/<pid>`` at most once a second; the run adds the files up. Nothing here
touches a result: a tick is a count, never an input of a model.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

_INTERVAL = 1.0  # seconds between writes of one process
_state: dict[str, object] = {"folder": None, "count": 0, "last": 0.0}


def use(folder: Path | None) -> None:
    """Count the ticks of this process into ``folder`` (None: stop counting)."""
    if _state["folder"] != folder:
        _state.update(folder=folder, count=0, last=0.0)


def tick(n: int = 1) -> None:
    """One more unit done (an epoch); written now and then."""
    folder = _state["folder"]
    if folder is None:
        return
    _state["count"] = int(_state["count"]) + n  # type: ignore[call-overload]
    now = time.monotonic()
    if now - float(_state["last"]) >= _INTERVAL:  # type: ignore[arg-type]
        flush()


def flush() -> None:
    """Write this process's count (at the end of a fit)."""
    folder = _state["folder"]
    if not isinstance(folder, Path):
        return
    _state["last"] = time.monotonic()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / str(os.getpid())
        tmp = folder / f".{os.getpid()}.tmp"
        tmp.write_text(str(_state["count"]), encoding="utf-8")
        tmp.replace(target)
    except OSError:  # progress only: never stops a fit
        pass


def total(folder: Path) -> int:
    """The ticks of every process counting into ``folder``."""
    found = 0
    try:
        entries = list(folder.iterdir())
    except OSError:
        return 0
    for entry in entries:
        if entry.name.startswith("."):
            continue
        try:
            found += int(entry.read_text(encoding="utf-8") or 0)
        except (OSError, ValueError):
            continue
    return found
