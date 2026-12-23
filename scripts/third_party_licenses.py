"""Licences of the packages breathlab needs at run time (from the installed metadata).

    python scripts/third_party_licenses.py           # Markdown table
    python scripts/third_party_licenses.py --check   # fail on a licence we must not ship with

breathlab is Apache-2.0. Copyleft licences that would bind the combined work (GPL, AGPL)
are refused for runtime dependencies; LGPL is only acceptable as an optional extra and is
listed for a decision.
"""

from __future__ import annotations

import re
import sys
from importlib.metadata import PackageNotFoundError, distribution

from packaging.requirements import Requirement

ROOT = "breathlab"
_REFUSED = re.compile(r"\b(AGPL|GPL)(?!-compatible)", re.IGNORECASE)
_LESSER = re.compile(r"\bLGPL|Lesser General Public", re.IGNORECASE)


def runtime_closure(root: str = ROOT) -> list[str]:
    """Names of the installed distributions reachable from ``root`` (no extras, no
    development groups)."""
    seen: dict[str, str] = {}
    queue = [root]
    while queue:
        name = queue.pop()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in seen:
            continue
        try:
            dist = distribution(name)
        except PackageNotFoundError:
            continue
        seen[key] = dist.metadata["Name"]
        for line in dist.requires or []:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                queue.append(requirement.name)
    return sorted(v for k, v in seen.items() if k != ROOT)


def licence_of(name: str) -> str:
    meta = distribution(name).metadata
    expression = meta.get("License-Expression")
    if expression:
        return expression
    classifiers = [
        c.split("::")[-1].strip()
        for c in meta.get_all("Classifier") or []
        if c.startswith("License")
    ]
    if classifiers:
        return "; ".join(classifiers)
    text = (meta.get("License") or "").strip().splitlines()
    return text[0][:80] if text else "unknown"


def report() -> list[tuple[str, str, str]]:
    return [(name, distribution(name).version, licence_of(name)) for name in runtime_closure()]


def problems(rows: list[tuple[str, str, str]]) -> list[str]:
    found = []
    for name, _version, licence in rows:
        parts = [p for p in re.split(r";|\bOR\b", licence) if p.strip()]
        copyleft = [p for p in parts if _REFUSED.search(p) and not _LESSER.search(p)]
        if _LESSER.search(licence):
            found.append(f"{name}: {licence} (LGPL: only as an optional extra - decide)")
        elif copyleft and len(copyleft) == len(parts):
            found.append(
                f"{name}: {licence} (copyleft: not compatible with shipping under Apache-2.0)"
            )
        elif copyleft:
            found.append(f"{name}: {licence} (several licences, one is GPL: check which files)")
        elif licence == "unknown":
            found.append(f"{name}: no licence in its metadata - check by hand")
    return found


def main(argv: list[str]) -> int:
    rows = report()
    if "--check" in argv:
        found = problems(rows)
        for line in found:
            print(line)
        print(f"{len(rows)} runtime packages checked, {len(found)} to look at")
        return 1 if any("copyleft" in line for line in found) else 0
    print("| Package | Version | Licence |\n|---|---|---|")
    for name, version, licence in rows:
        print(f"| {name} | {version} | {licence} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
