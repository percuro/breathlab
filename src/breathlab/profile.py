"""Data profile (dev log R3): what breathlab knows about the data of a project.

Read in one place, from the project config and the files it names, and stored next to
the config (``profile.json``). It holds counts and the names of groups and fields only:
never a person or sample ID and no file name, so it may be shown and shared like the run
log. The user interface, the proposal of an analysis (R4) and the command line read the
same profile; it is read again only when the config sections it depends on or the
listing of the source folders change.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from breathlab.io.files import discover, sha256_json
from breathlab.stats.balance import TECHNICAL_FIELDS

VERSION = 1
FILE = "profile.json"
GROUPING = ("site", "device_id", "batch")  # clusters for an internal-external validation
# the sections of a config the profile depends on
SECTIONS = (
    "sources",
    "formats",
    "fields",
    "measurement_id",
    "resolve",
    "tables",
    "manual",
    "cohorts",
    "contrasts",
    "unassigned",
    "read",
    "feature_tables",
    "samples",
)


@dataclass(frozen=True)
class SourceFacts:
    files: int
    reader: str
    kind: str | None  # signal kind of the reader (None: unknown reader)
    matched: int | None = None  # names that give a person (None: no name reading set)
    persons: int | None = None
    replicates: tuple[str, ...] = ()  # repeat letters found in the names
    timepoints: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComparisonFacts:
    """The main comparison (after its scope)."""

    name: str
    outcome: str
    design: str
    case: str
    control: str
    case_persons: int = 0
    control_persons: int = 0
    case_measurements: int = 0
    control_measurements: int = 0
    shared_persons: int = 0  # persons on both sides (a paired or crossover study has them)
    timepoints: dict[str, tuple[int, int]] = field(default_factory=dict)  # persons per side
    no_timepoint: int = 0  # measurements of the two sides without a timepoint
    errors: tuple[str, ...] = ()  # kinds of assignment errors


@dataclass(frozen=True)
class DataProfile:
    key: str
    kinds: tuple[str, ...] = ()
    sources: dict[str, SourceFacts] = field(default_factory=dict)
    measurements: int = 0
    persons: int = 0
    repeats: bool = False  # an occasion has several measurements (repeat letters)
    technical: tuple[str, ...] = ()  # technical fields that carry values
    groupings: tuple[str, ...] = ()  # fields with two or more values
    roles: dict[str, int] = field(default_factory=dict)  # reference samples per role
    has_order: bool = False  # a run order or a measurement date exists
    has_missing: bool = False  # a feature table has missing values
    covariates: tuple[str, ...] = ()  # covariates of the label tables
    cohorts: dict[str, int] = field(default_factory=dict)  # question -> rule-based cohorts
    sample_values: tuple[str, ...] = ()  # values of the sample-type field (up to 20)
    occasions: dict[str, Any] | None = None  # persons in folders an occasion cannot tell apart
    comparison: ComparisonFacts | None = None
    health: dict[str, Any] = field(default_factory=dict)
    version: int = VERSION

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> DataProfile:
        data = dict(data)
        data["sources"] = {
            name: SourceFacts(
                **{**facts, **{k: tuple(facts.get(k) or ()) for k in ("replicates", "timepoints")}}
            )
            for name, facts in (data.get("sources") or {}).items()
        }
        comparison = data.get("comparison")
        if comparison is not None:
            comparison = dict(comparison)
            comparison["timepoints"] = {
                k: (int(v[0]), int(v[1])) for k, v in (comparison.get("timepoints") or {}).items()
            }
            comparison["errors"] = tuple(comparison.get("errors") or ())
            data["comparison"] = ComparisonFacts(**comparison)
        for name in ("kinds", "technical", "groupings", "covariates", "sample_values"):
            data[name] = tuple(data.get(name) or ())
        return cls(**data)


# --- the key ----------------------------------------------------------------------------
def key_of(config: Any) -> str:
    """Changes when a config section the profile depends on changes, or a file of a
    source folder is added, removed or rewritten."""
    sections = config.model_dump(mode="json", include=set(SECTIONS))
    listing = [
        [source.id, [(f.relative, f.size, f.mtime_ns) for f in _files(source)]]
        for source in config.sources
    ]
    tables = []
    for table in [*config.tables, *config.feature_tables]:
        path = Path(getattr(table, "path", "") or "")
        try:
            stat = path.expanduser().stat()
            tables.append([str(path), stat.st_size, stat.st_mtime_ns])
        except OSError:
            tables.append([str(path), None, None])
    return sha256_json({"version": VERSION, "config": sections, "files": listing, "tables": tables})


def _files(source: Any) -> list[Any]:
    return discover(Path(source.root).expanduser(), source.include, source.exclude)


# --- reading ----------------------------------------------------------------------------
def _sources(config: Any) -> dict[str, SourceFacts]:
    from breathlab.io.readers.base import reader_kind
    from breathlab.metadata.naming import NameRule, evaluate

    out = {}
    for source in config.sources:
        files = _files(source)
        facts: dict[str, Any] = {}
        if source.names is not None:
            reading = evaluate(NameRule.from_config(source.names), [f.relative for f in files])
            facts = {
                "matched": reading.matched,
                "persons": reading.subjects,
                "replicates": tuple(sorted(reading.replicates)),
                "timepoints": tuple(sorted(reading.timepoints)),
            }
        out[source.id] = SourceFacts(
            len(files), source.reader, reader_kind(source.reader, config), **facts
        )
    return out


def _has_missing(config: Any) -> bool:
    """A feature table of the project has missing cells (values below the detection
    limit count as missing, dev log M19 C); unreadable tables: no."""
    from breathlab.metadata.feature_tables import FeatureTableError, read_feature_table

    for table in config.feature_tables:
        try:
            if read_feature_table(table).values.isna().any().any():
                return True
        except (FeatureTableError, OSError):
            continue
    return False


def _comparison(config: Any, m: Any) -> tuple[ComparisonFacts | None, dict[str, Any]]:
    from breathlab.cohort import assign_cohorts
    from breathlab.qc.health import data_health

    if not config.contrasts:
        return None, {}
    contrast = next((c for c in config.contrasts if c.role == "headline"), config.contrasts[0])
    cohorts = assign_cohorts(m, config)
    sizes = cohorts.summary()["contrasts"].get(contrast.name, {})
    assigned = cohorts.assignments[cohorts.assignments["status"] == "assigned"]
    has_timepoint = "timepoint" in m.table.columns
    if has_timepoint:
        assigned = assigned.merge(
            m.table[["measurement_id", "timepoint"]], on="measurement_id", how="left"
        )
    sides: dict[str, Any] = {}
    for side, refs in (("case", contrast.case), ("control", contrast.control)):
        mask: Any = False
        for ref in refs:
            question, _, cohort = ref.partition(".")
            mask = mask | ((assigned["question"] == question) & (assigned["cohort"] == cohort))
        sides[side] = assigned[mask] if len(assigned) else assigned
    timepoints: dict[str, list[int]] = {}
    no_timepoint = 0
    if has_timepoint:
        for index, side in enumerate(("case", "control")):
            frame = sides[side]
            known = frame[frame["timepoint"].notna() & (frame["timepoint"].astype(str) != "")]
            no_timepoint += len(frame) - len(known)
            for value, group in known.groupby(known["timepoint"].astype(str)):
                timepoints.setdefault(str(value), [0, 0])[index] = int(
                    group["subject_id"].nunique()
                )
    shared = len(
        set(sides["case"]["subject_id"].dropna()) & set(sides["control"]["subject_id"].dropna())
    )
    label = {
        side: "+".join(r.partition(".")[2] for r in refs)
        for side, refs in (("case", contrast.case), ("control", contrast.control))
    }
    frame = cohorts.contrasts.get(contrast.name)
    health = (
        data_health(m.table, frame, (label["case"], label["control"]))
        if frame is not None and len(frame)
        else {}
    )
    facts = ComparisonFacts(
        name=contrast.name,
        outcome=contrast.outcome,
        design=contrast.design,
        case=label["case"],
        control=label["control"],
        case_persons=int(sizes.get("case_subjects", 0)),
        control_persons=int(sizes.get("control_subjects", 0)),
        case_measurements=int(sizes.get("case_measurements", 0)),
        control_measurements=int(sizes.get("control_measurements", 0)),
        shared_persons=shared,
        timepoints={k: (v[0], v[1]) for k, v in sorted(timepoints.items())},
        no_timepoint=no_timepoint,
        errors=tuple(sorted(set(cohorts.errors["kind"].astype(str)))),
    )
    return facts, health


def _plain(value: Any) -> Any:
    """As it comes back from the stored file (lists for tuples, text for dates)."""
    return json.loads(json.dumps(value, default=str))


def read(config: Any) -> DataProfile:
    """Read the profile from the config and the files it names (file headers are opened
    where the measurement ID needs them; no signal is read)."""
    from breathlab.features import ROLE_COLUMN
    from breathlab.io.readers.base import project_kinds
    from breathlab.metadata import build_measurements
    from breathlab.metadata.occasions import folder_occasions

    m = build_measurements(config, hash_files=False)
    table = m.table
    field_name = config.samples.field
    comparison, health = _comparison(config, m)
    roles: dict[str, int] = {}
    if ROLE_COLUMN in table.columns:
        roles = {
            str(k): int(v) for k, v in table[ROLE_COLUMN].value_counts().items() if k != "study"
        }
    kinds = project_kinds(config)
    if config.feature_tables and "table" not in kinds:
        kinds = [*kinds, "table"]
    return DataProfile(
        key=key_of(config),
        kinds=tuple(kinds),
        sources=_sources(config),
        measurements=len(table),
        persons=int(table["subject_id"].nunique()) if "subject_id" in table.columns else 0,
        repeats="replicate" in table.columns and table["replicate"].dropna().nunique() >= 2,
        technical=tuple(
            c for c in TECHNICAL_FIELDS if c in table.columns and table[c].notna().any()
        ),
        groupings=tuple(
            c for c in GROUPING if c in table.columns and table[c].dropna().nunique() >= 2
        ),
        roles=roles,
        has_order=any(
            c in table.columns and table[c].notna().any() for c in ("run_order", "acquired_at")
        ),
        has_missing=_has_missing(config),
        covariates=tuple(dict.fromkeys(c for t in config.tables for c in t.covariates)),
        cohorts={str(q): len(spec.rules or ()) for q, spec in config.cohorts.items()},
        sample_values=tuple(
            sorted(map(str, table[field_name].dropna().unique()))[:20]
            if field_name in table.columns
            else ()
        ),
        occasions=_plain(folder_occasions(table, config)),
        comparison=comparison,
        health=_plain(health),
    )


# --- stored profile ---------------------------------------------------------------------
def stored(folder: Path) -> DataProfile | None:
    """The profile stored in ``folder`` (None: none, unreadable, or another version)."""
    try:
        data = json.loads((folder / FILE).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != VERSION:
            return None
        return DataProfile.from_json(data)
    except (OSError, ValueError, TypeError):
        return None


def profile_of(config: Any, folder: Path | None = None) -> DataProfile:
    """The profile of the project: the stored one while its key holds, else read again
    and stored (``folder``: where the project config lies; None: not stored)."""
    if folder is not None:
        found = stored(folder)
        if found is not None and found.key == key_of(config):
            return found
    profile = read(config)
    if folder is not None:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            text = json.dumps(profile.to_json(), indent=2, default=str)
            (folder / FILE).write_text(text + "\n", encoding="utf-8")
        except OSError:
            pass  # a convenience: the profile is read again next time
    return profile
