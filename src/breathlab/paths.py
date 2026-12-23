"""Locations of data, runs, cache and job database; detection of synced folders.

Everything lives under one data home, by default ``~/data/breathlab`` (override with
the environment variable ``BREATHLAB_HOME``). Nothing is derived from the location
of the source code.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ENV_HOME = "BREATHLAB_HOME"
DEFAULT_HOME = Path("~/data/breathlab")

# Files or folders that mark the root of a folder synchronised by a desktop client.
_SYNC_MARKER_GLOBS = (
    ".sync_*.db",  # Nextcloud / ownCloud client journal
    "._sync_*.db",
    ".nextcloudsync.log",
    ".owncloudsync.log",
    ".dropbox",
    ".dropbox.cache",
    ".stfolder",  # Syncthing
)
# Typical names of synced folders directly below the home directory.
_SYNC_DIR_PREFIXES = (
    "nextcloud",
    "owncloud",
    "dropbox",
    "onedrive",
    "google drive",
    "googledrive",
    "icloud",
    "seafile",
    "pcloud",
    "tresorit",
)
_SYNC_DIR_NAMES = ("sync", "box", "box sync")


def safe_name(text: str, fallback: str = "run") -> str:
    """``text`` usable as a file or folder name: characters other than letters,
    digits, ``_ . -`` become ``_``; ``fallback`` when empty."""
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", text) or fallback


def data_home() -> Path:
    """Root folder for studies, runs, cache and the job database."""
    raw = os.environ.get(ENV_HOME)
    return (Path(raw) if raw else DEFAULT_HOME).expanduser()


def runs_dir() -> Path:
    return data_home() / "runs"


def cache_dir() -> Path:
    return data_home() / "cache"


def jobs_db() -> Path:
    return data_home() / "jobs.db"


def jobs_log_dir() -> Path:
    return data_home() / "jobs"


def private_dir() -> Path:
    """Private folder for outputs that do not belong to a run (e.g. CLI errors)."""
    return data_home() / "private"


def _has_sync_marker(folder: Path) -> bool:
    try:
        return any(next(folder.glob(pattern), None) is not None for pattern in _SYNC_MARKER_GLOBS)
    except OSError:
        return False


def _looks_like_sync_dir(name: str) -> bool:
    lower = name.lower()
    return lower in _SYNC_DIR_NAMES or lower.startswith(_SYNC_DIR_PREFIXES)


def sync_folder_of(path: Path) -> Path | None:
    """Return the synced folder that contains ``path`` (after resolving symlinks).

    A symlink inside a synced folder that points outside of it (the
    ``.data -> ~/data/breathlab`` pattern) is *not* reported, because the
    resolved target is what gets written.
    """
    resolved = path.expanduser().resolve()
    for folder in (resolved, *resolved.parents):
        if folder.is_dir() and _has_sync_marker(folder):
            return folder
    home = Path.home().resolve()
    try:
        relative = resolved.relative_to(home)
    except ValueError:
        return None
    if relative.parts and _looks_like_sync_dir(relative.parts[0]):
        return home / relative.parts[0]
    return None


def sync_warning(path: Path, what: str) -> str | None:
    """A warning text if ``path`` lies in a synced folder, else ``None``."""
    folder = sync_folder_of(path)
    if folder is None:
        return None
    return (
        f"{what} ({path}) is inside the synced folder {folder}; study data and run "
        "outputs should live outside synced folders (default: ~/data/breathlab)."
    )
