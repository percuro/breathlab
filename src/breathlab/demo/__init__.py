"""The demo project (dev log M25 A): a synthetic eNose study made by breathlab itself.

Every value is generated here; the numbers say nothing about breath. The project is
marked ``project.synthetic: true``, and the app and the report say so.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from breathlab import paths
from breathlab.demo.nos import write_nos

GROUPS = ("patients", "controls")
PERSONS = 24  # 12 per group
REPLICATES = "AB"
SEED = 2026
# invented response pattern: every sensor has its own typical response; in "patients"
# three sensors respond more (factor MARKER_GAIN). Persons vary around it (PERSON_SD),
# replicates a little (REPLICATE_SD), so the groups overlap and the AUC lands clearly
# above 0.5 but below 1
MARKERS = ("W1W", "W2S", "W5S")
MARKER_GAIN = 1.35
PERSON_SD = 0.12
REPLICATE_SD = 0.03
DESCRIPTION = "Synthetic demo data made by breathlab - not a study"


def demo_folder() -> Path:
    return paths.data_home() / "demo"


def write_study(data: Path, persons: int = PERSONS, seed: int = SEED) -> Path:
    """``<data>/<group>/<person>_<replicate>.nos``; returns ``data``."""
    from breathlab.demo.nos import SENSORS

    rng = np.random.default_rng(seed)
    typical = rng.uniform(0.2, 0.9, size=len(SENSORS))
    gain = np.array([MARKER_GAIN if s in MARKERS else 1.0 for s in SENSORS])
    start = datetime(2026, 3, 2, 9, 0)
    for i in range(persons):
        group = GROUPS[i % 2]
        person = f"P{i + 1:02d}"
        profile = typical * (gain if group == "patients" else 1.0)
        profile = profile * np.exp(rng.normal(0, PERSON_SD, len(SENSORS)))
        day = start + timedelta(days=int(rng.integers(0, 28)), minutes=15 * i)
        for r, replicate in enumerate(REPLICATES):
            write_nos(
                data / group / f"{person}_{replicate}.nos",
                start=day + timedelta(minutes=5 * r),
                seed=seed + 10 * i + r,
                amplitudes=profile * np.exp(rng.normal(0, REPLICATE_SD, len(SENSORS))),
            )
    return data


def make_demo(folder: Path | None = None, *, fresh: bool = False) -> Path:
    """Make the demo data and project (``<folder>/project.yaml``; default
    ``<BREATHLAB_HOME>/demo``) and return the project file. An existing demo is kept
    unless ``fresh``."""
    from breathlab.planning.analysis import NEW_PROJECT_MODEL, set_analysis
    from breathlab.planning.comparison import apply_folder_comparison, propose_groups
    from breathlab.planning.project import ProjectState
    from breathlab.planning.projects import create_project

    folder = Path(folder or demo_folder()).expanduser()
    project = folder / "project.yaml"
    if project.is_file() and not fresh:
        return project
    if fresh and folder.exists():
        shutil.rmtree(folder)
    data = write_study(folder / "data")
    create_project("enose_generic", project, "demo", data)
    state = ProjectState(project)
    state.raw["project"] = {"name": "demo", "description": DESCRIPTION, "synthetic": True}
    for source in state.raw.get("sources") or []:
        source["layouts"] = ["**/{subject_id}_{replicate}.nos"]
    state._changed()
    groups = propose_groups(data, ["*.nos"])
    if groups is None:  # pragma: no cover - the study always has the two folders
        raise RuntimeError("demo: the group folders were not found")
    ordered = sorted(groups, key=lambda g: GROUPS.index(g["name"]))  # patients first
    apply_folder_comparison(state, ordered)
    set_analysis(state, "curve", quick=True, model=NEW_PROJECT_MODEL)  # U12
    _answer_the_plan(state)
    if not state.ok:
        raise RuntimeError(
            "demo project does not validate: " + "; ".join(map(str, state.errors[:5]))
        )
    state.save()
    return project


def _answer_the_plan(state: Any) -> None:
    """The demo answers its Plan itself (a quick check of the sensor curves, the proposals,
    the steps' own values), so it starts at once; every answer is in its decision record
    and the report names them. A real project answers them on the Plan screen."""
    from breathlab import profile
    from breathlab.planning import build
    from breathlab.planning.proposal import VALUE, propose

    found = profile.read(state.config)
    fixed = {"representation": "curve", "budget": "quick"}
    for _round in range(3):  # a rebuild can bring new values to answer
        decisions = propose(state, found)
        answers: dict[str, Any] = {}
        for decision in decisions:
            if decision.key in fixed and decision.status != "answered":
                answers[decision.key] = fixed[decision.key]
            elif decision.status == "proposed":
                answers[decision.key] = decision.proposal
            elif decision.status == "asked" and decision.key.startswith(VALUE):
                grid = decision.key.endswith(".grid")
                answers[decision.key] = "step" if grid else decision.params["default"]
        if not answers:
            return
        build.apply(state, answers, decisions)
