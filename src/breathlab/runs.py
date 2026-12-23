"""Run folders and manifests.

Layout of ``<runs root>/<YYYYmmdd-HHMMSS>_<name>/``::

    config.yaml      resolved config (after `use:` merging) — what actually ran
    manifest.json    versions, hashes, seed, platform, times, user, state
    status.json      live state per pipeline node
    logs/run.log     shareable log (never names a sample)
    shareable/<node> aggregate outputs per node (tables, figures, report)
    private/         per-sample outputs, private log, error tracebacks, input list
"""

from __future__ import annotations

import getpass
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import yaml

import breathlab
from breathlab import resources
from breathlab.config import LoadedConfig, dump_yaml
from breathlab.paths import safe_name
from breathlab.pipeline.executor import atomic_write_json
from breathlab.plan import plan_status

MANIFEST_SCHEMA = 1


@dataclass(frozen=True)
class RunDir:
    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def config_file(self) -> Path:
        return self.path / "config.yaml"

    @property
    def manifest_file(self) -> Path:
        return self.path / "manifest.json"

    @property
    def status_file(self) -> Path:
        return self.path / "status.json"

    @property
    def logs(self) -> Path:
        return self.path / "logs"

    @property
    def shareable(self) -> Path:
        return self.path / "shareable"

    @property
    def private(self) -> Path:
        return self.path / "private"

    def create(self) -> None:
        for folder in (self.path, self.logs, self.shareable, self.private):
            folder.mkdir(parents=True, exist_ok=True)

    def read_manifest(self) -> dict[str, Any]:
        """The manifest; empty when the folder has none or it cannot be read."""
        try:
            data = json.loads(self.manifest_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def read_config(self) -> dict[str, Any]:
        """The resolved config the run was made with (``config.yaml``); empty when the
        folder has none or it cannot be read."""
        try:
            data = yaml.safe_load(self.config_file.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return {}
        return data if isinstance(data, dict) else {}

    def read_status(self) -> dict[str, Any] | None:
        if not self.status_file.is_file():
            return None
        return json.loads(self.status_file.read_text(encoding="utf-8"))


def new_run_dir(root: Path, name: str, now: datetime | None = None) -> RunDir:
    """Create a fresh, uniquely named run folder below ``root``."""
    now = now or datetime.now()
    base = f"{now:%Y%m%d-%H%M%S}_{safe_name(name)}"
    root.mkdir(parents=True, exist_ok=True)
    for counter in range(1, 1000):
        candidate = root / (base if counter == 1 else f"{base}_{counter}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        run = RunDir(candidate)
        run.create()
        return run
    raise RuntimeError(f"cannot create a run folder for '{base}' in {root}")


BUILD_INFO = "BUILD_INFO.json"  # written into an installed copy (dev log R10)


def _git_info() -> dict[str, Any] | None:
    """Commit of the breathlab source tree (code location, not data). An installed copy
    is no git tree: it carries the commit it was built from in ``BUILD_INFO.json``, which
    wins (the folder of a tool could lie inside another repository)."""
    source = Path(breathlab.__file__).resolve().parent
    try:
        built = json.loads((source / BUILD_INFO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        built = None
    if isinstance(built, dict) and isinstance(built.get("commit"), str):
        return {"commit": built["commit"], "dirty": bool(built.get("dirty")), "installed": True}
    try:
        commit = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": commit, "dirty": bool(dirty)}


def package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        if name:
            versions[name.lower()] = dist.version
    return dict(sorted(versions.items()))


def build_manifest(
    run: RunDir, loaded: LoadedConfig, *, job_id: int | None = None
) -> dict[str, Any]:
    from breathlab.io.steps import key_date
    from breathlab.plugins import config_step_types, plugin_steps

    cfg = loaded.config
    return {
        "schema": MANIFEST_SCHEMA,
        "run": run.name,
        "state": "running",
        "created": datetime.now().isoformat(timespec="seconds"),
        "ended": None,
        "breathlab_version": breathlab.__version__,
        "project": cfg.project.name,
        "user": getpass.getuser(),
        "job_id": job_id,
        "seed": cfg.seed,
        # the date the ingest key used: a run derived from this one takes it (dev log R12)
        "key_date": key_date(cfg),
        # the finished run this one adds models to (dev log R12)
        "extends": cfg.extends.model_dump(mode="json") if cfg.extends else None,
        "config_schema_version": cfg.schema_version,
        "config": {
            "source": str(loaded.source) if loaded.source else None,
            "sha256": loaded.sha256,
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        # cores of the computer and of this run (dev log R8): technical, for run times
        "resources": resources.describe(),
        "git": _git_info(),
        "packages": package_versions(),
        # steps of this pipeline that plugins registered (dev log M23 B)
        "plugins": plugin_steps(config_step_types(cfg)),
        "plan": plan_status(loaded.source, loaded.resolved),  # None: never locked
        "inputs": {"count": 0, "combined_sha256": None},
        "nodes": {},
        "error_id": None,
    }


def source_of(run_dir: Path) -> tuple[Path | None, Path]:
    """(the project config a run was made from, the folder its relative paths are read
    against: that config's folder, else the run folder)."""
    stated = RunDir(run_dir).read_manifest().get("config") or {}
    source = Path(stated["source"]) if stated.get("source") else None
    base = source.parent if source is not None and source.parent.is_dir() else run_dir
    return source, base


def run_key_date(run_dir: Path) -> str | None:
    """The date the ingest key of a finished run used (older runs: the day it was
    created); None when the run has no manifest."""
    manifest = RunDir(run_dir).read_manifest()
    found = manifest.get("key_date") or str(manifest.get("created") or "")[:10]
    return found or None


def write_config_snapshot(run: RunDir, loaded: LoadedConfig) -> None:
    run.config_file.write_text(dump_yaml(loaded.resolved), encoding="utf-8")


def write_manifest(run: RunDir, manifest: dict[str, Any]) -> None:
    atomic_write_json(run.manifest_file, manifest)


def record_inputs(run: RunDir, manifest: dict[str, Any], inputs: list[dict[str, str]]) -> None:
    """Input files: full list privately (paths may contain IDs), summary in the manifest."""
    unique = {item["path"]: item["sha256"] for item in inputs}
    atomic_write_json(run.private / "inputs.json", unique)
    combined = hashlib.sha256("".join(sorted(unique.values())).encode()).hexdigest()
    manifest["inputs"] = {"count": len(unique), "combined_sha256": combined if unique else None}


# Process Run Crate (RO-Crate profile for one run of a tool; Leo et al., PLOS ONE 2024
# [unverified]); profile and context versions [unverified].
RO_CRATE_CONTEXT = "https://w3id.org/ro/crate/1.1/context"
PROCESS_RUN_CRATE = "https://w3id.org/ro/wfrun/process/0.5"


def write_ro_crate(run: RunDir, manifest: dict[str, Any]) -> Path:
    """``ro-crate-metadata.json`` describing the run: tool and version, start/end, the
    resolved config as input and every shareable file with its hash. The private folder
    (paths, per-sample output) is never listed; inputs appear as count + combined hash in
    the manifest only."""
    from breathlab.io.files import sha256_file

    files = [run.config_file, run.manifest_file, *sorted(run.logs.glob("*.log"))]
    files += sorted(p for p in run.shareable.rglob("*") if p.is_file())
    parts = [
        {
            "@id": p.relative_to(run.path).as_posix(),
            "@type": "File",
            "contentSize": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in files
        if p.is_file()
    ]
    status = {"done": "CompletedActionStatus", "failed": "FailedActionStatus"}
    action = {
        "@id": "#run",
        "@type": "CreateAction",
        "name": f"breathlab run {run.name}",
        "instrument": {"@id": "#breathlab"},
        "startTime": manifest.get("created"),
        "endTime": manifest.get("ended"),
        "actionStatus": status.get(str(manifest.get("state")), "PotentialActionStatus"),
        "object": [{"@id": "config.yaml"}],
        "result": [{"@id": p["@id"]} for p in parts if p["@id"].startswith("shareable/")],
    }
    graph = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            "about": {"@id": "./"},
        },
        {
            "@id": "./",
            "@type": "Dataset",
            "name": f"breathlab run {run.name}",
            "datePublished": manifest.get("ended") or manifest.get("created"),
            "conformsTo": {"@id": PROCESS_RUN_CRATE},
            "hasPart": [{"@id": p["@id"]} for p in parts],
            "mentions": {"@id": "#run"},
        },
        {"@id": PROCESS_RUN_CRATE, "@type": "CreativeWork", "name": "Process Run Crate"},
        {
            "@id": "#breathlab",
            "@type": "SoftwareApplication",
            "name": "breathlab",
            "version": manifest.get("breathlab_version"),
        },
        action,
        *parts,
    ]
    path = run.path / "ro-crate-metadata.json"
    atomic_write_json(path, {"@context": RO_CRATE_CONTEXT, "@graph": graph})
    return path


# --- reproducibility (dev log M25 D) ----------------------------------------------------
def table_hashes(run: Path) -> dict[str, str]:
    """SHA-256 of every result table (CSV in ``shareable/``), by its path in the run."""
    return {
        str(path.relative_to(run)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(run).glob("shareable/**/*.csv"))
    }


def reproduction(original: Path, again: Path) -> dict[str, Any]:
    """What differs between a run and its repetition: result tables, input files,
    breathlab and package versions (aggregates only)."""

    def manifest(run: Path) -> dict[str, Any]:
        try:
            return json.loads((Path(run) / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    first, second = table_hashes(original), table_hashes(again)
    tables = {
        "identical": sorted(k for k in first if second.get(k) == first[k]),
        "different": sorted(k for k in first if k in second and second[k] != first[k]),
        "only_original": sorted(set(first) - set(second)),
        "only_again": sorted(set(second) - set(first)),
    }
    a, b = manifest(original), manifest(again)
    inputs_a = (a.get("inputs") or {}).get("combined_sha256")
    inputs_b = (b.get("inputs") or {}).get("combined_sha256")
    packages_a, packages_b = a.get("packages") or {}, b.get("packages") or {}
    packages = {
        name: [packages_a.get(name), packages_b.get(name)]
        for name in sorted(set(packages_a) | set(packages_b))
        if packages_a.get(name) != packages_b.get(name)
    }
    same = (
        not tables["different"]
        and not tables["only_original"]
        and not tables["only_again"]
        and bool(first)
        and inputs_a == inputs_b
    )
    return {
        "identical": same,
        "tables": tables,
        "inputs_same": inputs_a == inputs_b,
        "breathlab": [a.get("breathlab_version"), b.get("breathlab_version")],
        "packages": packages,
    }


# --- what the user says about a run (dev log R14) ------------------------------------------
LABEL_FILE = "label.json"


def read_label(run_dir: Path) -> dict[str, Any]:
    """The name, note and archive mark the user gave a run (``label.json``; the
    manifest stays the record of what ran)."""
    try:
        data = json.loads((Path(run_dir) / LABEL_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_label(run_dir: Path, **values: Any) -> dict[str, Any]:
    """Change ``name``, ``note`` or ``archived`` of a run (empty values are dropped)."""
    data = {**read_label(run_dir), **values}
    data = {k: v for k, v in data.items() if v not in (None, "", False)}
    atomic_write_json(Path(run_dir) / LABEL_FILE, data)
    return data


class RunInUse(Exception):
    """A run folder that must not be deleted now."""


def extended_by(run_dir: Path) -> list[str]:
    """The runs that add models to this one (dev log R12)."""
    root = Path(run_dir).parent
    found = []
    for other in sorted(p for p in root.iterdir() if p.is_dir() and p != Path(run_dir)):
        if (RunDir(other).read_manifest().get("extends") or {}).get("run") == Path(run_dir).name:
            found.append(other.name)
    return found


def delete_run(run_dir: Path, active_run_dirs: set[str]) -> None:
    """Remove a run folder (its shareable and private files). Refused for a folder that
    is not a run or whose job still runs (``active_run_dirs``); the step cache stays."""
    import shutil

    path = Path(run_dir)
    if not RunDir(path).manifest_file.is_file():
        raise RunInUse("not a run folder")
    if str(path) in active_run_dirs or str(path.resolve()) in active_run_dirs:
        raise RunInUse("the analysis of this run is still running")
    shutil.rmtree(path)
