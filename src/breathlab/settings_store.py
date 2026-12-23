"""Settings of this installation (not of a project): ``<BREATHLAB_HOME>/ui_settings.json``.

One small JSON object shared by the UI language (:mod:`breathlab.i18n`) and the core
budget (:mod:`breathlab.resources`). A missing or broken file reads as empty; writes are
atomic, so a reader never sees half a file.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from breathlab import paths

FILE_NAME = "ui_settings.json"


def settings_file() -> Path:
    return paths.data_home() / FILE_NAME


def read() -> dict[str, Any]:
    try:
        data = json.loads(settings_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write(key: str, value: Any) -> bool:
    """Store ``value`` under ``key`` (``None`` removes it). False when the file cannot be
    written; the caller's choice then holds for this session only."""
    data = read()
    if value is None:
        data.pop(key, None)
    else:
        data[key] = value
    path = settings_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        Path(tmp).replace(path)
    except OSError:
        return False
    return True
