"""File discovery and hashing (SHA-256 with a persistent hash cache)."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from breathlab import paths


@dataclass(frozen=True)
class FoundFile:
    path: Path  # absolute
    relative: str  # posix path relative to the source root
    size: int
    mtime_ns: int


def _matches(relative: str, patterns: Iterable[str]) -> bool:
    name = relative.rsplit("/", 1)[-1]
    for pattern in patterns:
        target = relative if "/" in pattern else name
        # case-insensitive: real data mixes ".mzML" / ".mzml", ".nos" / ".NOS"
        if fnmatch.fnmatchcase(target.lower(), pattern.lower()):
            return True
        if pattern.startswith("**/") and fnmatch.fnmatchcase(relative.lower(), pattern[3:].lower()):
            return True  # '**/x' also matches at the top level
    return False


def discover(root: Path, include: list[str], exclude: list[str]) -> list[FoundFile]:
    """Files below ``root`` matching an include and no exclude pattern (sorted)."""
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        relative = path.relative_to(root).as_posix()
        if not _matches(relative, include) or _matches(relative, exclude):
            continue
        stat = path.stat()
        found.append(FoundFile(path, relative, stat.st_size, stat.st_mtime_ns))
    return found


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(data: Any) -> str:
    """SHA-256 of ``data`` as canonical JSON (sorted keys; other objects via ``str``)."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


class HashCache:
    """Remembers SHA-256 per (path, size, mtime) so unchanged files are not re-read."""

    def __init__(self, db_path: Path | None = None):
        self.db_path = db_path or (paths.cache_dir() / "file_hashes.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS hashes (path TEXT PRIMARY KEY, size INTEGER,"
                " mtime_ns INTEGER, sha256 TEXT)"
            )

    def sha256(self, file: FoundFile) -> str:
        key = str(file.path.resolve())
        with sqlite3.connect(self.db_path) as con:
            row = con.execute(
                "SELECT size, mtime_ns, sha256 FROM hashes WHERE path = ?", (key,)
            ).fetchone()
            if row and row[0] == file.size and row[1] == file.mtime_ns:
                return str(row[2])
            digest = sha256_file(file.path)
            con.execute(
                "INSERT OR REPLACE INTO hashes VALUES (?, ?, ?, ?)",
                (key, file.size, file.mtime_ns, digest),
            )
            return digest
