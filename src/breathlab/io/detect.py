"""What kind of file is this? Detection by content, not by file extension (dev log M11
part B).

``sniff_container`` names the container of a file from its first bytes; every registered
reader then says how sure it is that the file is its format (``Reader.sniff``).
``survey`` does this for a folder: files grouped by extension, a few sampled per group.
Nothing here returns file names or values - only counts, extensions and container names.
"""

from __future__ import annotations

import os
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from breathlab.io.formats.library import known_readers
from breathlab.io.text import guess_encoding

HEAD_BYTES = 1 << 16
ACCEPT = 0.5  # a reader is taken from this confidence on
SAMPLE = 3  # files looked at per extension in a survey
_SCAN_LIMIT = 200_000  # directory entries a survey looks at

EMPTY, TEXT, BINARY, HDF5, NETCDF3, ZIP, XLSX = (
    "empty",
    "text",
    "binary",
    "hdf5",
    "netcdf3",
    "zip",
    "xlsx",
)
XML = "xml:"  # followed by the root element, e.g. 'xml:mzML'
_XML_ROOT = re.compile(rb"<([A-Za-z_][\w.\-]*:)?([A-Za-z_][\w.\-]*)")
_XML_SKIP = re.compile(rb"\s*(<\?.*?\?>|<!--.*?-->|<!DOCTYPE[^>]*>)", re.DOTALL)
_TEXT_CONTROL = bytes(range(32)).translate(None, b"\t\n\r\f\x1b")


@dataclass(frozen=True)
class Detection:
    container: str
    encoding: str | None  # text and XML files
    reader: str | None  # best registered reader, None: unknown format
    confidence: float


@dataclass(frozen=True)
class FileGroup:
    """The files of one extension below a folder."""

    extension: str  # lower case, '' for files without one
    count: int
    container: str  # of the sampled files; 'mixed' when they differ
    reader: str | None  # the reader all sampled files belong to

    @property
    def learnable(self) -> bool:
        """An unknown format breathlab can be taught to read: text files and workbooks
        (the format assistant reads tables of sensor curves from text and from the
        sheets of an xlsx file). Other open containers (XML, HDF5, netCDF) need a
        shipped reader or a plugin; offering to learn them only led to "no table of
        numbers" (dev log R3)."""
        return self.reader is None and self.container in (TEXT, XLSX)


def _xml_root(head: bytes) -> str | None:
    """Name of the first element after the XML declaration, comments and DOCTYPE."""
    position = 0
    while match := _XML_SKIP.match(head, position):
        position = match.end()
    match = _XML_ROOT.match(head[position:].lstrip())
    return match.group(2).decode("ascii", "replace") if match else None


def sniff_container(path: Path, head: bytes | None = None) -> tuple[str, str | None]:
    """Container and (for text and XML) encoding of a file, from its first bytes."""
    if head is None:
        with Path(path).open("rb") as fh:
            head = fh.read(HEAD_BYTES)
    if not head:
        return EMPTY, None
    if head.startswith(b"\x89HDF\r\n\x1a\n"):
        return HDF5, None
    if head[:4] in (b"CDF\x01", b"CDF\x02"):
        return NETCDF3, None
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
        except (zipfile.BadZipFile, OSError):
            return ZIP, None
        return (XLSX if "xl/workbook.xml" in names else ZIP), None
    encoding = guess_encoding(head, partial=True)
    if encoding != "utf-16":
        sample = head[:4096]
        control = len(sample) - len(sample.translate(None, _TEXT_CONTROL))
        if b"\x00" in head or control > 0.02 * len(sample):
            return BINARY, None
    text_head = head.decode(encoding, errors="replace").lstrip("\ufeff").lstrip()
    if text_head.startswith("<"):
        root = _xml_root(text_head.encode("utf-8"))
        if root:
            return XML + root, encoding
    return TEXT, encoding


def detect(path: Path, config: Any = None) -> Detection:
    """Container of a file and the reader that recognises it best: the formats of the
    project ``config`` (a project carries its own copy of a learned format), then every
    format breathlab knows without a project."""
    path = Path(path)
    with path.open("rb") as fh:
        head = fh.read(HEAD_BYTES)
    container, encoding = sniff_container(path, head)
    best: tuple[float, str | None] = (0.0, None)
    for name, cls in known_readers(config).items():
        score = cls.sniff(path, container, head)
        if score > best[0]:
            best = (score, name)
    reader = best[1] if best[0] >= ACCEPT else None
    return Detection(container, encoding, reader, best[0] if reader else 0.0)


def survey(
    folder: Path, limit: int = _SCAN_LIMIT, sample: int = SAMPLE, config: Any = None
) -> list[FileGroup]:
    """Files below ``folder`` by extension (hidden files and folders left out), each
    group with the container and the reader of up to ``sample`` of its files; a group
    belongs to a reader only when all sampled files do. Largest group first."""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        return []
    counts: Counter[str] = Counter()
    samples: dict[str, list[Path]] = {}
    seen = 0
    for directory, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if name.startswith("."):
                continue
            extension = Path(name).suffix.lower()
            counts[extension] += 1
            chosen = samples.setdefault(extension, [])
            if len(chosen) < sample:
                chosen.append(Path(directory) / name)
        seen += len(files) + len(dirs)
        if seen > limit:
            break
    groups = []
    for extension, count in counts.items():
        found = []
        for path in samples[extension]:
            try:
                found.append(detect(path, config))
            except OSError:
                continue
        containers = {d.container for d in found}
        readers = {d.reader for d in found}
        groups.append(
            FileGroup(
                extension,
                count,
                next(iter(containers)) if len(containers) == 1 else "mixed",
                next(iter(readers)) if len(readers) == 1 else None,
            )
        )
    return sorted(groups, key=lambda g: (-g.count, g.extension))
