"""Plan lock (docs/CONCEPT.md §3, optional): the analysis plan is written down before the
first full run, so "the primary model was pre-specified" (DESIGN §5.3; Varma & Simon
2006) is visible instead of a convention.

A lock stores the resolved config as ``plan/v<n>.yaml`` next to the project config and
lists it in ``plan/locks.json`` (version, hash, time, user, note). Locking again after
a change adds a version; nothing is ever overwritten. A run records whether it follows
the newest locked version; the report lists all versions.
"""

from __future__ import annotations

import getpass
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from breathlab.config import dump_yaml
from breathlab.io.files import sha256_json

# Not part of the analysis plan: the run/project name and where the results go.
_NOT_PLAN = ("name", "project", "output")


def plan_hash(resolved: dict[str, Any]) -> str:
    return sha256_json({k: v for k, v in resolved.items() if k not in _NOT_PLAN})


def plan_folder(config_path: Path) -> Path:
    return config_path.parent / "plan"


def plan_versions(config_path: Path | None) -> list[dict[str, Any]]:
    """The locked versions, oldest first ([] when the plan was never locked)."""
    if config_path is None:
        return []
    index = plan_folder(config_path) / "locks.json"
    return json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []


def lock_plan(config_path: Path, resolved: dict[str, Any], note: str = "") -> dict[str, Any]:
    """Lock the plan; returns the newest version (a new one only if the plan changed)."""
    versions = plan_versions(config_path)
    digest = plan_hash(resolved)
    if versions and versions[-1]["sha256"] == digest:
        return versions[-1]
    folder = plan_folder(config_path)
    folder.mkdir(parents=True, exist_ok=True)
    entry = {
        "version": len(versions) + 1,
        "sha256": digest,
        "locked_at": datetime.now().isoformat(timespec="seconds"),
        "user": getpass.getuser(),
        "note": note,
    }
    (folder / f"v{entry['version']}.yaml").write_text(dump_yaml(resolved), encoding="utf-8")
    (folder / "locks.json").write_text(json.dumps([*versions, entry], indent=2), "utf-8")
    return entry


def _accepted_hashes(locked: dict[str, Any]) -> set[str]:
    """The locked plan, its one-comparison variants (one run per comparison) and its
    sensitivity variants."""
    from breathlab.jobs.variants import for_contrast  # jobs imports the runner
    from breathlab.sensitivity import for_variant, variant_names

    hashes = {plan_hash(locked)}
    for name in variant_names(locked):  # pre-specified sensitivity variants (M27)
        hashes.add(plan_hash(for_variant(locked, name)))
    for contrast in locked.get("contrasts") or []:
        try:
            one = for_contrast(locked, contrast["name"])
        except (ValueError, KeyError):
            continue
        hashes.add(plan_hash(one))
        for name in variant_names(one):  # the variants of a run per comparison (R11)
            hashes.add(plan_hash(for_variant(one, name)))
    return hashes


def plan_status(config_path: Path | None, resolved: dict[str, Any]) -> dict[str, Any] | None:
    """Whether ``resolved`` follows the newest locked version; None when never locked."""
    versions = plan_versions(config_path)
    if not versions or config_path is None:
        return None
    newest = versions[-1]
    snapshot = plan_folder(config_path) / f"v{newest['version']}.yaml"
    locked = yaml.safe_load(snapshot.read_text(encoding="utf-8")) or {}
    return {
        "version": newest["version"],
        "locked_at": newest["locked_at"],
        "follows": plan_hash(resolved) in _accepted_hashes(locked),
        "versions": [{k: v[k] for k in ("version", "locked_at", "note")} for v in versions],
    }
