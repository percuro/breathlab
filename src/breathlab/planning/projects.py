"""Project templates: complete starting configs, chosen in the UI (no YAML writing)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml

from breathlab.config.migrate import SCHEMA_VERSION
from breathlab.paths import safe_name

TEMPLATES: dict[str, tuple[str, str]] = {
    "enose_generic": (
        "eNose (sensor curves)",
        "File names are read automatically (person ID, repeat letter, timepoint). Raw "
        "sensor curves, nested CV grouped by subject, report.",
    ),
    "ms_generic": (
        "Mass spectrometry (spectra)",
        "File names are read automatically (person ID, repeat letter, timepoint). "
        "Original preprocessing order, nested CV, report.",
    ),
    "gcms_generic": (
        "GC-MS (chromatograms)",
        "ANDI-MS (.cdf) or mzML / mzXML of GC runs. Each run on its own: window, nominal "
        "masses, baseline, areas in a fixed grid (values to set), nested CV, report.",
    ),
    "gcims_generic": (
        "GC-IMS (retention x drift time)",
        "G.A.S. .mea files. Each run on its own: RIP-relative drift time, window, smoothing, "
        "volumes in a fixed grid (values to set), nested CV, report.",
    ),
    "table_generic": (
        "Feature table (ready features)",
        "One table with the features of many samples (CSV, XLSX, mzTab-M) made by other "
        "software. Groups from a label table, nested CV, report.",
    ),
    "empty": ("Empty project", "Start from scratch and add everything on the pages."),
}


def template_text(name: str) -> str:
    return (resources.files("breathlab.projects") / f"{name}.yaml").read_text(encoding="utf-8")


def create_project(
    template: str, config_path: Path, project: str, data_folder: Path | None
) -> Path:
    """Write a new config from a template; refuses to overwrite an existing file."""
    config_path = Path(config_path).expanduser()
    if config_path.exists():
        raise FileExistsError(f"{config_path} exists already")
    data = yaml.safe_load(template_text(template)) or {}
    safe = safe_name(project, "study")
    data = {"schema_version": SCHEMA_VERSION, "name": safe, "project": {"name": project}, **data}
    for source in data.get("sources", []):
        if source.get("root") == "DATA_FOLDER":
            source["root"] = str(Path(data_folder).expanduser()) if data_folder else "."
    config_path.parent.mkdir(parents=True, exist_ok=True)
    header = "".join(
        line + "\n" for line in template_text(template).splitlines() if line.startswith("#")
    )
    config_path.write_text(
        header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return config_path
