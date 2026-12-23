"""Download the public data sets of ``register.json`` and check their checksums.

    uv run python scripts/benchmarks/public/fetch.py           # what is missing
    uv run python scripts/benchmarks/public/fetch.py --check   # only check the checksums

The files go to ``~/data/breathlab/benchmarks/<name>/`` (or ``BREATHLAB_BENCHMARKS``),
never into the repository. The data sets of R packages are written by ``reference.R``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("BREATHLAB_BENCHMARKS", Path.home() / "data/breathlab/benchmarks"))


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return bytes(answer.read())


def member(archive: bytes, wanted: str) -> bytes:
    """One file of a zip or tar archive (also of a zip inside a zip), read into memory:
    nothing is unpacked to a path the archive chooses."""
    if zipfile.is_zipfile(io.BytesIO(archive)):
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            if wanted in z.namelist():
                return z.read(wanted)
            for name in z.namelist():
                if name.endswith(".zip"):
                    return member(z.read(name), wanted)
        raise KeyError(wanted)
    with tarfile.open(fileobj=io.BytesIO(archive)) as t:
        content = t.extractfile(wanted)
        if content is None:
            raise KeyError(wanted)
        return content.read()


def matches(path: Path, sha256: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="download nothing")
    args = parser.parse_args()
    register = json.loads((HERE / "register.json").read_text(encoding="utf-8"))["downloads"]
    bad = 0
    for name, entry in register.items():
        missing = [
            f for f in entry["files"] if not matches(DATA / name / f["path"], f["sha256"])
        ]  # fmt: skip
        if missing and not args.check:
            archive = download(entry["archive"]) if "archive" in entry else b""
            for f in list(missing):
                content = download(f["url"]) if "url" in f else member(archive, f["path"])
                if hashlib.sha256(content).hexdigest() != f["sha256"]:
                    continue  # reported below: never stored, never used
                path = DATA / name / f["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                missing.remove(f)
        bad += len(missing)
        state = "ok" if not missing else f"{len(missing)} missing or with another checksum"
        print(f"{name}: {len(entry['files'])} files, {entry['licence'][:40]}: {state}")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
