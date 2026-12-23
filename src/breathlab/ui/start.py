"""Simple start (U7, docs/CONCEPT.md §12.2): "New analysis" and "Check & start".

1. **New analysis** (``/``): choose the data folder - nothing else is required. The data
   type comes from the file extensions, the project name from the folder, the project
   location is the default under ``<BREATHLAB_HOME>/studies``; all three are editable
   under "More options". Recent projects are listed for reopening.
2. **Check & start** (``/check``): one page of cards in a fixed order (Files,
   Comparison, Analysis), each with a status (icon + word), a short summary and
   "Change", which opens the card's form inline; the former stage pages are the card's
   "More options" (at most two levels). On top one plain sentence of what will happen
   and a readiness line. The Start button is always enabled: with open points it opens
   and scrolls to the first one instead of starting.

Helpers above the pages are pure logic (tested directly). What is read from the files
(group sizes, timepoints, recording lengths) is shown as counts only, never IDs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from nicegui import background_tasks, ui

from breathlab import i18n, paths
from breathlab.i18n import tr
from breathlab.io.detect import FileGroup, survey
from breathlab.io.formats.library import (
    as_config,
    description_for,
    known_readers,
    resolve_reader,
)
from breathlab.io.readers import (
    CHANNELS,
    CHROMATOGRAM,
    IMS,
    SPECTRA,
    project_kinds,
    reader_kind,
)
from breathlab.metadata.naming import apply_remembered
from breathlab.planning import addons
from breathlab.planning.analysis import is_table_project
from breathlab.planning.comparison import (
    chosen_timepoints,
    headline_contrast,
    propose_groups,
)
from breathlab.ui import theme
from breathlab.ui.app import Ctx
from breathlab.ui.extras import DRAFT_KEY, samples_form
from breathlab.ui.feature_table import entry as table_entry
from breathlab.ui.feature_table import table_files, table_form, table_summary
from breathlab.ui.format_assistant import format_assistant
from breathlab.ui.health import health_view
from breathlab.ui.journey import CARDS, NEW_ANALYSIS, Card, card_states

# project template per signal kind (DESIGN §4.0) and back
TEMPLATE_OF_KIND = {
    CHANNELS: "enose_generic",
    SPECTRA: "ms_generic",
    CHROMATOGRAM: "gcms_generic",
    IMS: "gcims_generic",
}
# the content of an mzML / mzXML file does not say that a run is GC-MS: chosen as GC-MS
# by hand, such files are read as chromatograms (dev log U13)
GC_READER_OF = {"mzml": "gcms_mzml", "mzxml": "gcms_mzxml"}
TABLE_TEMPLATE = "table_generic"  # project of feature tables (dev log U11 B3)
_RECENT = 8
NO_FILES = "No measurement files that breathlab can read in this folder or below."


# --- New analysis: pure helpers --------------------------------------------------------
def extensions() -> dict[str, str]:
    """File extension (lower case) -> name of a known reader for it (built-in readers and
    described formats)."""
    return {ext: cls.name for cls in known_readers().values() for ext in cls.extensions}


def count_types(groups: list[FileGroup]) -> dict[str, int]:
    """Measurement files per reader in a survey of a folder (``io.detect.survey``:
    recognised by content, else by extension)."""
    counts: Counter[str] = Counter()
    for group in groups:
        if group.reader:
            counts[group.reader] += group.count
    return dict(counts)


def use_reader(state: Any, reader: str, extensions: list[str]) -> None:
    """Point the first source of a new project at ``reader`` (a built-in reader or a
    described format): which files it takes, which header fields the format has, and -
    for a described format - a copy of the description in the project, so the project
    does not depend on this computer's format library."""
    source = (state.raw.get("sources") or [{}])[0]
    reader_cls = resolve_reader(reader)
    if not source or reader_cls is None or source.get("reader") == reader:
        return
    state.upsert_item(
        "sources",
        source["id"],
        {
            "reader": reader,
            "include": [f"**/*{ext}" for ext in extensions] or source.get("include"),
            "from_header": [
                f for f in source.get("from_header", []) if f in reader_cls.header_fields
            ],
        },
    )
    description = description_for(reader)
    if description is not None:
        state.set_value(
            "formats", {**(state.raw.get("formats") or {}), reader: as_config(description)}
        )


def found_by_kind(groups: list[FileGroup]) -> dict[str, tuple[int, list[str]]]:
    """Readable files per signal kind: their number and their extensions, most frequent
    first (files without an extension are listed as '')."""
    found: dict[str, Counter[str]] = {}
    for group in groups:
        kind = reader_kind(group.reader) if group.reader else None
        if kind is not None:
            found.setdefault(kind, Counter())[group.extension] += group.count
    return {
        kind: (sum(per.values()), [ext for ext, _ in per.most_common()])
        for kind, per in found.items()
    }


def unknown_formats(groups: list[FileGroup]) -> tuple[int, list[str]]:
    """Files in formats breathlab does not know but could learn (text, tables, open
    containers): their number and their extensions, most frequent first."""
    learnable = [g for g in groups if g.learnable]
    return sum(g.count for g in learnable), [g.extension for g in learnable]


def reader_for(template: str, reader: str | None) -> str | None:
    """The reader a new project of ``template`` uses for the files that ``reader``
    recognised (None: keep the template's reader). mzML / mzXML chosen as GC-MS are read
    as chromatograms (dev log U13)."""
    if template == TEMPLATE_OF_KIND[CHROMATOGRAM] and reader in GC_READER_OF:
        return GC_READER_OF[reader]
    if reader and TEMPLATE_OF_KIND.get(reader_kind(reader) or "") == template:
        return reader
    return None


def main_reader(counts: dict[str, int]) -> str | None:
    """The reader of most files (None: no measurement files)."""
    return max(counts, key=lambda r: counts[r]) if counts else None


def project_name(folder: Path) -> str:
    """Project name from the data folder's name (file-system safe)."""
    name = Path(folder).expanduser().name or "study"
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", name).strip("._") or "study"


def _data_root(config_path: Path) -> Path | None:
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        root = (data.get("sources") or [{}])[0].get("root")
    except (OSError, yaml.YAMLError, AttributeError, IndexError):
        return None
    return Path(root).expanduser().resolve() if root else None


def project_target(where: Path, name: str, folder: Path) -> tuple[Path, bool]:
    """Config path for a new project; (path, True) when a project of the same name
    already analyses the same data folder (it is opened, never overwritten). A project
    of the same name for other data gets a free suffix (``name_2``)."""
    where = Path(where).expanduser()
    folder = Path(folder).expanduser().resolve()
    for index in range(1, 100):
        candidate = where / (name if index == 1 else f"{name}_{index}") / "config.yaml"
        if not candidate.exists():
            return candidate, False
        if _data_root(candidate) == folder:
            return candidate, True
    raise FileExistsError(f"no free project name for {name}")


def _recent_file() -> Path:
    return paths.data_home() / "recent_projects.json"


def recent_projects(limit: int = _RECENT) -> list[Path]:
    """Recently opened project files that still exist, newest first; projects in the
    default location are added (by modification time) when the list is short."""
    try:
        listed = [Path(p) for p in json.loads(_recent_file().read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        listed = []
    found = [p for p in listed if p.is_file()]
    hidden = set(_hidden_projects())
    studies = paths.data_home() / "studies"
    if studies.is_dir() and len(found) < limit:
        others = sorted(
            (
                p
                for p in studies.glob("*/config.yaml")
                if p.resolve() not in found and str(p.resolve()) not in hidden
            ),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        found += [p.resolve() for p in others]
    return found[:limit]


def _read_list(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    return [str(p) for p in data] if isinstance(data, list) else []


def _write_list(path: Path, items: list[str]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except OSError:
        pass  # only a convenience


def _hidden_file() -> Path:
    return paths.data_home() / "recent_hidden.json"


def _hidden_projects() -> list[str]:
    """Projects removed from the list (their files stay; opening one shows it again)."""
    return _read_list(_hidden_file())


def remember_project(path: Path) -> None:
    path = Path(path).expanduser().resolve()
    listed = _read_list(_recent_file())
    _write_list(_recent_file(), [str(path), *(p for p in listed if p != str(path))][:20])
    hidden = _hidden_projects()
    if str(path) in hidden:
        _write_list(_hidden_file(), [p for p in hidden if p != str(path)])


def forget_project(path: Path) -> None:
    """Take a project off *Recent projects* (dev log R14); nothing is deleted."""
    path = Path(path).expanduser().resolve()
    _write_list(_recent_file(), [p for p in _read_list(_recent_file()) if p != str(path)])
    hidden = _hidden_projects()
    if str(path) not in hidden:
        _write_list(_hidden_file(), [*hidden, str(path)])


# --- What is read from the files (counts only) -----------------------------------------
_PROFILES: dict[str, Any] = {}  # the profile last read, by its key (one project at a time)


def data_profile(config: Any) -> Any:
    """The data profile of the project (``breathlab.profile``), read once per state of
    the config and the files; the cards' facts below are views of it."""
    from breathlab import profile

    key = profile.key_of(config)
    if key not in _PROFILES:
        _PROFILES.clear()
        _PROFILES[key] = profile.read(config)
    return _PROFILES[key]


def facts_names(config: Any) -> dict[str, Any]:
    """Per source: files and, with a saved name reading, persons, repeat letters and
    timepoints."""
    out: dict[str, Any] = {}
    for name, source in data_profile(config).sources.items():
        entry: dict[str, Any] = {"files": source.files}
        if source.matched is not None:
            entry.update(
                matched=source.matched,
                subjects=source.persons,
                replicates=list(source.replicates),
                timepoints=list(source.timepoints),
            )
        out[name] = entry
    return out


def facts_groups(config: Any) -> dict[str, Any]:
    """Sizes of the main comparison (after its scope) and, before the scope, persons per
    timepoint on each side - for the question which timepoints are used."""
    found = data_profile(config)
    base = {"sample_values": list(found.sample_values), "occasions": found.occasions}
    comparison = found.comparison
    if comparison is None:
        return base
    return {
        **base,
        "contrast": comparison.name,
        "case": comparison.case,
        "control": comparison.control,
        "case_subjects": comparison.case_persons,
        "control_subjects": comparison.control_persons,
        "case_measurements": comparison.case_measurements,
        "control_measurements": comparison.control_measurements,
        "shared_subjects": comparison.shared_persons,
        "timepoints": {k: list(v) for k, v in comparison.timepoints.items()},
        "no_timepoint": comparison.no_timepoint,
        # reference samples (QC, blank, room air) are never group members (M19 A)
        "reference": dict(found.roles),
        "errors": list(comparison.errors),
        "health": found.health,
        # what the additional analyses need to know (dev log U8)
        "addon_facts": addons.facts_of(config, found),
    }


def health_with_lengths(groups: dict[str, Any], lengths: dict[str, Any]) -> dict[str, Any]:
    """The data health of the main comparison plus the recording-length check (the
    lengths are read per folder group, so they are known only when the two sides are
    folder groups)."""
    from breathlab.qc.health import length_separation, warnings_for

    health = dict(groups.get("health") or {})
    per_group = lengths.get("groups") or {}
    names = (groups.get("case"), groups.get("control"))
    if health and all(n in per_group for n in names):
        value = length_separation(per_group[names[0]], per_group[names[1]])
        if value is not None:
            health["separation"] = {**health["separation"], "length": value}
            health["warnings"] = [
                *health["warnings"],
                *warnings_for({"length": value}, names),
            ]
    return health


def needs_lengths(config: Any) -> bool:
    """eNose data analysed as curves or features (the recording length matters)."""
    from breathlab.preflight import length_steps

    return CHANNELS in project_kinds(config) and bool(length_steps(config))


def _key(raw: dict[str, Any], *sections: str) -> str:
    return yaml.safe_dump(
        {s: raw.get(s) for s in sections}, sort_keys=True, default_flow_style=True
    )


_NAMES_KEY = ("use", "sources", "fields", "measurement_id", "resolve")
_GROUPS_KEY = (
    *_NAMES_KEY,
    "tables",
    "manual",
    "cohorts",
    "contrasts",
    "unassigned",
    "read",
    "feature_tables",
    "samples",
)
_LENGTHS_KEY = (*_NAMES_KEY, "cohorts", "contrasts", "read")


# --- The plain sentence ----------------------------------------------------------------
def plan_sentence(state: Any, facts: dict[str, Any]) -> str:
    """What will happen, in plain words (built from the config and the counts read)."""
    from breathlab.planning.analysis import (
        current_plan,
        current_replicates,
        has_replicates,
        kind_of,
    )
    from breathlab.ui.guide import analysis_choices, replicate_choices

    raw = state.raw
    headline = headline_contrast(raw)
    if headline is None:
        return tr("Choose which groups are compared (card 'Comparison').")
    groups = facts.get("groups") or {}
    case = "+".join(str(r).partition(".")[2] for r in headline.get("case") or [])
    control = "+".join(str(r).partition(".")[2] for r in headline.get("control") or [])
    if groups.get("contrast") == headline.get("name"):
        parts = [
            tr(
                "The breath of group {case} ({a} persons) is compared with group {control} "
                "({b} persons).",
                case=case,
                control=control,
                a=groups.get("case_subjects", 0),
                b=groups.get("control_subjects", 0),
            )
        ]
    else:
        parts = [
            tr(
                "The breath of group {case} is compared with group {control}.",
                case=case,
                control=control,
            )
        ]
    timepoints = chosen_timepoints(raw)
    if timepoints and len(timepoints) == 1:
        parts.append(tr("Only timepoint {tp} is used.", tp=timepoints[0]))
    elif timepoints:
        parts.append(tr("Timepoints {tps} are used together.", tps=", ".join(timepoints)))
    choice, quick = current_plan(state)
    if choice is not None:
        parts.append(tr("Data: {what}.", what=analysis_choices(kind_of(state))[choice][0]))
    if has_replicates(state):
        repeats = replicate_choices()[current_replicates(state)]["label"]
        parts.append(tr("Repeat measurements: {how}.", how=repeats))
    parts.append(
        tr(
            "The model is always tested on persons it never saw (cross-validation grouped "
            "by person)."
        )
    )
    chosen = addons.current(state)
    if chosen:
        parts.append(
            tr(
                "Additional analyses: {labels}.",
                labels=", ".join(tr(addons.BY_KEY[k].label) for k in chosen),
            )
        )
    parts.append(
        tr("Quick check: rough numbers within minutes.")
        if quick
        else tr("Full analysis: can take hours.")
    )
    return " ".join(parts)


# --- Page 1: New analysis --------------------------------------------------------------
def _open(ctx: Ctx, path: Path) -> None:
    ctx.state.load(path)
    remember_project(path)
    for key in ("facts", "facts_keys", "last_jobs"):
        ctx.cache.pop(key, None)
    ctx.changed()
    ui.navigate.to("/")
    again = ctx.cache.pop("reshow_data", None)
    if again is not None:  # already on "/": the screen shows the project now
        with contextlib.suppress(Exception):  # the Data screen of an earlier visit is gone
            again()


def welcome() -> None:
    """The first start (dev log R6): the language, where breathlab keeps its files, the
    demo. Shown once; "Got it" stores the language and so ends the first start."""
    with theme.section(
        tr("Welcome to breathlab"),
        tr("Three things before you start"),
    ) as section:
        ui.label(
            tr(
                "Language: English or German, at the top right (EN / DE); you can change it "
                "at any time."
            )
        )
        ui.label(
            tr(
                "breathlab keeps your projects, runs and learned formats in {home}. Your "
                "measurement files stay where they are; your data never leave this computer.",
                home=str(paths.data_home()),
            )
        )
        ui.label(
            tr("No data at hand? The demo below is a small synthetic study to try every step.")
        )

        def done() -> None:
            i18n.set_language(i18n.language())  # stores the settings: no first start any more
            section_box.delete()

        with section.actions:
            theme.action(tr("Got it"), done, kind="secondary", icon="check").mark("welcome-done")
    section_box = section.body.parent_slot.parent  # type: ignore[union-attr]


def new_analysis(ctx: Ctx) -> None:
    from breathlab.planning.projects import TEMPLATES, create_project
    from breathlab.ui import updates_view
    from breathlab.ui.widgets import path_input

    state = ctx.state
    work: dict[str, Any] = {"counts": None, "scanning": False, "teach": None}
    if i18n.first_start():
        welcome()
    updates_view.notice()

    if state.path is not None:
        with ui.row().classes("w-full items-center justify-between no-wrap gap-3"):
            theme.status_line(tr("Current project: {name}", name=state.path.parent.name))
            theme.action(
                tr("Continue with this project"),
                lambda: ui.navigate.to("/"),
                kind="secondary",
                icon="arrow_forward",
            )

    with theme.section(
        tr("New analysis"),
        tr("Choose the folder with your measurement files - that is all that is needed"),
    ):

        async def detect(value: str) -> None:
            folder = Path(value).expanduser() if value else None
            if folder is None or not folder.is_dir():
                work["counts"] = None
                found.refresh()
                return
            work["scanning"] = True
            found.refresh()
            work["groups"] = await asyncio.to_thread(survey, folder)
            work["counts"] = count_types(work["groups"])
            work["tables"] = await asyncio.to_thread(table_files, folder)
            work["scanning"] = False
            if name.is_deleted:  # left the page meanwhile (kind is no element)
                return
            template = TEMPLATE_OF_KIND.get(reader_kind(main_reader(work["counts"]) or "") or "")
            if template is None and work["tables"]:  # tables only (dev log U11 B3)
                template = TABLE_TEMPLATE
            if template and kind.value not in (template, "empty"):
                kind.select(template)
            if not name.value or name.value == work.get("auto_name"):
                work["auto_name"] = project_name(folder)
                name.value = work["auto_name"]
            found.refresh()

        data = path_input(
            tr("Folder with the measurement files"),
            "",
            patterns=tuple(f"*{ext}" for ext in extensions()),
            on_change=lambda v: background_tasks.create(detect(v)),
        )

        @ui.refreshable
        def found() -> None:
            if work["scanning"]:
                with ui.row().classes("items-center gap-2"):
                    ui.spinner(size="sm")
                    ui.label(tr("Looking for measurement files ...")).classes("bl-help")
                return
            counts = work["counts"]
            if counts is None:
                return
            unknown, unknown_types = unknown_formats(work.get("groups") or [])
            if unknown:
                shown = [t or tr("no extension") for t in unknown_types[:4]]
                with ui.row().classes("w-full items-center justify-between no-wrap gap-3"):
                    theme.status_line(
                        tr(
                            "{n} files in a format breathlab does not know yet ({types}). "
                            "They are not used.",
                            n=unknown,
                            types=", ".join(shown),
                        ),
                        "info" if counts else "warning",
                    )
                    if len(unknown_types) == 1:
                        theme.action(
                            tr("Teach breathlab this format"),
                            lambda t=unknown_types[0]: teach(t),
                            icon="school",
                        ).mark("teach")
                    else:
                        theme.menu_button(
                            tr("Teach breathlab a format"),
                            {
                                (t or tr("no extension")): (lambda t=t: teach(t))
                                for t in unknown_types
                            },
                            icon="school",
                        ).mark("teach")
            tables = work.get("tables") or []
            if tables:
                suffixes = sorted({p.suffix.lower() for p in tables})
                theme.status_line(
                    tr(
                        "{n} table file(s) ({types}): a table of ready features can be "
                        "analysed instead - data type 'Feature table' under 'More options'.",
                        n=len(tables),
                        types=", ".join(suffixes),
                    ),
                    "info",
                )
            if work["teach"] is not None:
                format_assistant(
                    Path(data.value).expanduser(), work["teach"], taught, lambda: teach(None)
                )
            if not counts:
                if not unknown and not tables:
                    theme.status_line(tr(NO_FILES), "warning")
                return
            per_kind = found_by_kind(work.get("groups") or [])

            def types(kind: str) -> str:
                return ", ".join(t or tr("no extension") for t in per_kind[kind][1])

            text = []
            if CHANNELS in per_kind:
                text.append(
                    tr("{n} eNose files ({types})", n=per_kind[CHANNELS][0], types=types(CHANNELS))
                )
            if SPECTRA in per_kind:
                text.append(
                    tr(
                        "{n} mass spectrometry files ({types})",
                        n=per_kind[SPECTRA][0],
                        types=types(SPECTRA),
                    )
                )
            if CHROMATOGRAM in per_kind:
                text.append(
                    tr(
                        "{n} GC-MS files ({types})",
                        n=per_kind[CHROMATOGRAM][0],
                        types=types(CHROMATOGRAM),
                    )
                )
            if IMS in per_kind:
                text.append(tr("{n} GC-IMS files ({types})", n=per_kind[IMS][0], types=types(IMS)))
            theme.status_line(" · ".join(text))
            if len(text) > 1:
                ui.label(
                    tr(
                        "Both kinds of files were found; the analysis uses one kind. Check "
                        "the data type under 'More options'."
                    )
                ).classes("bl-help")

        def teach(extension: str | None) -> None:
            work["teach"] = extension
            found.refresh()

        def taught(_name: str) -> None:
            work["teach"] = None
            background_tasks.create(detect(data.value))  # the files are known now

        found()

        with (
            ui.expansion(tr("More options"), icon="tune").classes("w-full bl-cp-more"),
            ui.column().classes("w-full gap-4"),
        ):
            name = theme.text_field(tr("Project name"), "")
            where = path_input(
                tr("Where to keep the project (outside Nextcloud)"),
                str(paths.data_home() / "studies"),
            )
            ui.label(tr("Data type")).classes("bl-label")
            kind = theme.OptionCards(
                {
                    k: {"label": tr(v[0]), "text": tr(v[1])}
                    for k, v in TEMPLATES.items()
                    if k != "empty"
                },
                value="enose_generic",
            )

        def start() -> None:
            folder = Path(data.value).expanduser() if data.value else None
            if folder is None or not folder.is_dir():
                ui.notify(tr("Choose the folder with the measurement files."), type="warning")
                return
            table_project = kind.value == TABLE_TEMPLATE
            if table_project and not work.get("tables"):
                ui.notify(tr("No table file in this folder."), type="warning")
                return
            if work["counts"] == {} and not table_project:
                ui.notify(tr(NO_FILES), type="warning")
                return
            label = name.value or project_name(folder)
            try:
                target, existed = project_target(
                    Path(where.value), project_name(Path(label)), folder
                )
            except FileExistsError as exc:
                ui.notify(str(exc), type="warning")
                return
            if existed:
                ui.notify(tr("This folder has a project already - it is opened."), type="info")
                _open(ctx, target)
                return
            created = create_project(kind.value, target, label, folder)
            state.load(created)
            if table_project:  # the first table, read with the defaults until confirmed
                state.set_value("feature_tables", [table_entry(work["tables"][0])])
                state.save()
                _open(ctx, created)
                return
            reader = main_reader(work["counts"] or {})
            chosen_reader = reader_for(kind.value, reader)
            if chosen_reader is not None:
                use_reader(
                    state,
                    chosen_reader,
                    [g.extension for g in work.get("groups") or [] if g.reader == reader],
                )
            # nothing of the analysis is chosen here: the Plan screen proposes it
            source = (state.raw.get("sources") or [{}])[0].get("id")
            known = apply_remembered(state, source) if source else None
            if known is not None:  # nothing silent: the user is told and can change it
                ui.notify(
                    tr(
                        "The file names are read as in your last project with files of this "
                        "format ({n} persons). You can change this under Files.",
                        n=known.subjects,
                    ),
                    type="info",
                    multi_line=True,
                )
            state.save()
            _open(ctx, created)

        with theme.footer():
            theme.action(tr("Continue"), start, kind="primary", icon="arrow_forward").mark(
                "continue"
            )

    recent = recent_projects()
    if recent:
        with theme.section(tr("Recent projects"), tr("Click to continue where you left off")):
            for path in recent:

                def forget(p: Path = path) -> None:
                    forget_project(p)
                    ui.notify(tr("Removed from the list; the project's files stay."))
                    ui.navigate.reload()

                theme.list_row(
                    tr("Project"),
                    path.parent.name,
                    str(path.parent),
                    on_click=lambda p=path: _open(ctx, p),
                    actions=[("close", tr("Remove from this list"), forget, False)],
                ).mark(f"recent-{path.parent.name}")

    with theme.section(
        tr("No data at hand?"),
        tr("A small synthetic eNose study to try every step (made by breathlab, not a study)"),
    ):

        async def demo() -> None:
            from breathlab.demo import make_demo

            ui.notify(tr("Making the demo data ..."), type="info")
            try:
                path = await asyncio.to_thread(make_demo)
            except Exception as exc:  # never a traceback on screen
                ui.notify(tr("The demo could not be made ({error}).", error=type(exc).__name__))
                return
            _open(ctx, path)

        theme.action(tr("Try it with demo data"), demo, kind="secondary", icon="science").mark(
            "demo"
        )

    with ui.expansion(tr("Open a project file"), icon="folder_open").classes("w-full bl-cp-more"):
        existing = path_input(
            tr("Project file (config.yaml)"),
            str(state.path or ""),
            folders_only=False,
            patterns=("*.yaml", "*.yml"),
        )

        def open_existing() -> None:
            path = Path(existing.value).expanduser()
            if not path.is_file():
                ui.notify(tr("File not found."), type="warning")
                return
            _open(ctx, path)

        with theme.footer():
            theme.action(tr("Open"), open_existing, kind="secondary", icon="folder_open")


# --- Page 2: Check & start -------------------------------------------------------------
_STATUS = {
    "ready": ("Ready", "positive"),
    "open": ("Please check", "warning"),
    "attention": ("Needs attention", "negative"),
}


KIND_LABELS = {
    "channels": "sensor curves",
    "spectra": "mass spectra",
    "chromatogram": "GC-MS runs",
    "ims": "GC-IMS runs",
    "table": "a feature table",
}


def profile_line(facts: dict[str, Any]) -> None:
    """What breathlab understood of the data, in one line (counts only)."""
    found = facts.get("profile")
    if found is None or isinstance(found, dict):
        return
    kinds = ", ".join(tr(KIND_LABELS.get(k, k)) for k in found.kinds) or tr("no readable files")
    parts = [
        tr(
            "{kinds}: {m} measurements of {n} persons",
            kinds=kinds,
            m=found.measurements,
            n=found.persons,
        )
    ]
    if found.repeats:
        parts.append(tr("repeat measurements per occasion"))
    timepoints = sorted({tp for source in found.sources.values() for tp in source.timepoints})
    if timepoints:
        parts.append(tr("timepoints {tps}", tps=", ".join(timepoints)))
    if found.roles:
        parts.append(
            tr(
                "reference samples: {roles}",
                roles=", ".join(f"{k} {v}" for k, v in found.roles.items()),
            )
        )
    ui.label(" · ".join(parts)).classes("bl-help").mark("profile-line")


def readiness(states: dict[str, str]) -> tuple[int, int]:
    return sum(1 for v in states.values() if v == "ready"), len(states)


def data_page(ctx: Ctx, open_card: str | None = None) -> None:
    """Screen 1, Data (dev log R5): without a project the start page; with one, how
    breathlab reads its files and which groups are compared, and the data check. Drawn
    again when a project is opened from it (the address stays ``/``)."""

    @ui.refreshable
    def body() -> None:
        if ctx.state.path is None or ctx.state.loaded is None:
            new_analysis(ctx)
            return
        _data_view(ctx, open_card)

    ctx.cache["reshow_data"] = body.refresh
    body()


def _data_view(ctx: Ctx, open_card: str | None) -> None:
    state = ctx.state
    work: dict[str, Any] = {"open": open_card, "loading": set()}
    ctx.cache.pop(DRAFT_KEY, None)  # a new visit of the page starts from the project
    facts: dict[str, Any] = ctx.cache.setdefault("facts", {})
    keys: dict[str, str] = ctx.cache.setdefault("facts_keys", {})
    root = ui.column().classes("w-full gap-4")
    lock = asyncio.Lock()

    async def load_facts() -> None:
        """Read what the cards summarise, phase by phase; only what changed is read."""
        async with lock:
            await _load_facts()

    async def _load_facts() -> None:
        config = state.config
        if config is None:
            return
        phases: list[tuple[str, tuple[str, ...], Any, str]] = [
            ("profile", _GROUPS_KEY, data_profile, "data"),
            ("names", _NAMES_KEY, facts_names, "data"),
            ("groups", _GROUPS_KEY, facts_groups, "question"),
        ]
        if needs_lengths(config):
            from breathlab.preprocess.steps import recording_lengths

            phases.append(("lengths", _LENGTHS_KEY, recording_lengths, "plan"))
        else:
            facts.pop("lengths", None)
        for name, sections, function, card in phases:
            key = _key(state.raw, *sections)
            if keys.get(name) == key and name in facts:
                continue
            work["loading"].add(card)
            refresh_card(card)
            try:
                facts[name] = await asyncio.to_thread(function, config)
                keys[name] = key
            except Exception as exc:  # never a traceback on screen (may name files)
                facts[name] = {"failed": type(exc).__name__}
                keys.pop(name, None)
            work["loading"].discard(card)
            _derive()
            refresh_all()

    def _derive() -> None:
        groups = facts.get("groups") or {}
        facts["timepoints"] = list((groups.get("timepoints") or {}).keys())
        facts["occasions"] = groups.get("occasions")
        lengths = facts.get("lengths") or {}
        facts["lengths_differ"] = len(lengths.get("all") or {}) > 1
        facts["health"] = health_with_lengths(groups, lengths)

    def reload() -> None:
        with root:
            ui.timer(0.05, load_facts, once=True)

    def after_change() -> None:
        """A card's form saved: close it, redraw, read again what changed."""
        work["open"] = None
        ctx.cache.pop(DRAFT_KEY, None)
        ctx.changed()
        refresh_all()
        reload()

    def toggle(key: str) -> None:
        work["open"] = None if work["open"] == key else key
        ctx.cache.pop(DRAFT_KEY, None)  # a choice not used is dropped when its card closes
        refresh_all()
        if work["open"]:
            scroll_to(key)

    def scroll_to(key: str) -> None:
        ui.run_javascript(
            f'document.getElementById("card-{key}")?.scrollIntoView({{behavior: "smooth"}})'
        )

    views: dict[str, Any] = {}

    def refresh_card(key: str) -> None:
        if key in views:
            views[key].refresh()

    def refresh_all() -> None:
        header.refresh()
        for view in views.values():
            view.refresh()

    with root:

        @ui.refreshable
        def header() -> None:
            states = card_states(state, facts)
            ready, total = readiness(states)
            with ui.column().classes("bl-card gap-2 w-full"):
                ui.label(plan_sentence(state, facts)).classes("text-base")
                profile_line(facts)
                theme.status_line(
                    tr("{ready} of {total} ready", ready=ready, total=total),
                    "positive" if ready == total else "warning",
                )

        header()

        for card in CARDS:

            @ui.refreshable
            def view(card: Card = card) -> None:
                _card(ctx, card, work, facts, toggle, after_change)

            views[card.key] = view
            view()

        @ui.refreshable
        def health() -> None:
            data = facts.get("health")
            groups = facts.get("groups") or {}
            if data:
                with theme.section(
                    tr("Data check"),
                    tr("How the groups are spread over devices, dates and recording lengths"),
                ):
                    health_view(data, groups["case"], groups["control"])

        views["health"] = health
        health()

        async def overview() -> None:
            from breathlab.ui.views import submit_overview

            await load_facts()
            states = card_states(state, facts)
            pending = next((c for c in CARDS if states[c.key] != "ready"), None)
            if pending is not None:
                work["open"] = pending.key
                refresh_all()
                scroll_to(pending.key)
                ui.notify(tr("Please check first: {card}", card=tr(pending.label)), type="warning")
                return
            try:
                job = submit_overview(ctx)
            except ValueError as exc:
                ui.notify(str(exc), type="negative")
                return
            ctx.cache["last_jobs"] = [job]
            ui.notify(tr("Data overview started (job {id}).", id=job), type="positive")
            ui.navigate.to("/run")

        async def go_on() -> None:
            await load_facts()
            states = card_states(state, facts)
            pending = next((c for c in CARDS if states[c.key] != "ready"), None)
            if pending is not None:
                work["open"] = pending.key
                refresh_all()
                scroll_to(pending.key)
                ui.notify(tr("Please check first: {card}", card=tr(pending.label)), type="warning")
                return
            ui.navigate.to("/plan")

        with theme.footer():
            theme.action(
                tr("New analysis"), lambda: ui.navigate.to(NEW_ANALYSIS), kind="quiet", icon="add"
            ).mark("new-analysis")
            theme.action(
                tr("Look at the data first"), overview, kind="secondary", icon="insights"
            ).mark("overview")
            theme.action(
                tr("Continue to the plan"), go_on, kind="primary", icon="arrow_forward"
            ).mark("to-plan")

    if work["open"]:
        scroll_to(work["open"])
    reload()


@ui.refreshable
def plan_lock(ctx: Ctx) -> None:
    """Optional plan lock (pre-specification): its state and the action to lock."""
    from breathlab.plan import lock_plan, plan_status

    state = ctx.state
    if state.path is None or state.loaded is None:
        return
    status = plan_status(state.path, state.loaded.resolved)

    def lock() -> None:
        from breathlab.planning.build import refresh

        try:  # the comparisons of the plan on the analysis that is locked (R11)
            refresh(state)
        except ValueError as exc:
            ui.notify(tr("Not taken: {problem}", problem=str(exc)), type="warning")
            return
        state.save()
        entry = lock_plan(state.path, state.loaded.resolved)
        ui.notify(tr("Plan locked: version {version}", version=entry["version"]), type="positive")
        plan_lock.refresh()

    if status is None:
        theme.status_line(tr("Plan not locked (optional)"), "neutral")
        label = tr("Lock the plan")
    elif status["follows"]:
        theme.status_line(
            tr(
                "Plan locked: version {version} ({date})",
                version=status["version"],
                date=status["locked_at"][:10],
            ),
            "positive",
        )
        return
    else:
        theme.status_line(
            tr("Changed since the lock (version {version})", version=status["version"]),
            "warning",
        )
        label = tr("Lock again")
    theme.action(
        label,
        lambda: theme.confirm(
            tr("Lock the analysis plan?"),
            tr(
                "The current settings are stored as the pre-specified plan. Later changes "
                "are allowed; they create a new plan version and every report lists all "
                "versions and whether the run follows the newest one."
            ),
            tr("Lock now"),
            lock,
            icon="lock",
            danger=False,
        ),
        kind="quiet",
        icon="lock",
    ).mark("lock-plan")


def _card(
    ctx: Ctx,
    card: Card,
    work: dict[str, Any],
    facts: dict[str, Any],
    toggle: Any,
    after_change: Any,
) -> None:
    state = ctx.state
    status = card_states(state, facts)[card.key]
    opened = work["open"] == card.key
    with theme.section(tr(card.label), tr(card.purpose), anchor=f"card-{card.key}") as section:
        with section.status:
            if card.key in work["loading"]:
                ui.spinner(size="xs")
            word, kind = _STATUS[status]
            theme.status_chip(tr(word), kind)
        with section.actions:
            theme.action(
                tr("Close") if opened else tr("Change"),
                lambda k=card.key: toggle(k),
                kind="quiet",
                icon="expand_less" if opened else "edit",
            ).mark(f"change-{card.key}")
        {"data": _files_summary, "question": _comparison_summary}[card.key](
            ctx, facts, after_change
        )
        if opened:
            with ui.column().classes("w-full gap-4 q-mt-sm"):
                _card_form(ctx, card, facts, after_change)
                with ui.row().classes("items-center gap-1"):
                    ui.label(tr("More options:")).classes("bl-help")
                    theme.action(
                        tr("Expert area"),
                        lambda k=card.key: ui.navigate.to(
                            "/expert/sources" if k == "data" else "/expert/comparisons"
                        ),
                        kind="quiet",
                    )


def _card_form(ctx: Ctx, card: Card, facts: dict[str, Any], after_change: Any) -> None:
    from breathlab.ui.cohorts_page import folder_comparison_widget
    from breathlab.ui.recognise import recognition_view

    table_project = is_table_project(ctx.state.config)
    if card.key == "data" and table_project:
        table_form(ctx, after_change)
    elif card.key == "data":
        recognition_view(ctx, on_saved=after_change)
        samples_form(ctx, facts, after_change)
    elif table_project:
        ui.label(
            tr(
                "The groups of a feature table come from a label table: one row per sample "
                "with its group (or the values to compare)."
            )
        ).classes("bl-help")
        theme.action(
            tr("Add a label table"),
            lambda: ui.navigate.to("/expert/comparisons"),
            kind="secondary",
            icon="table_view",
        ).mark("table-groups")
    else:
        folder_comparison_widget(
            ctx, on_created=lambda _info: after_change(), proposal=_proposal(ctx)
        )


def _proposal(ctx: Ctx) -> list[dict[str, Any]] | None:
    from breathlab.planning.comparison import folder_groups
    from breathlab.planning.folders import name_patterns

    config = ctx.state.config
    if config is None or not config.sources or folder_groups(ctx.state):
        return None
    source = config.sources[0]
    return propose_groups(Path(source.root), name_patterns(source.include))


def _failed(entry: dict[str, Any] | None) -> bool:
    if entry and "failed" in entry:
        theme.status_line(
            tr("Could not read the files ({error}).", error=entry["failed"]), "negative"
        )
        return True
    return False


def _files_summary(ctx: Ctx, facts: dict[str, Any], _after: Any) -> None:
    from breathlab.ui.recognise import names_summary

    config = ctx.state.config
    names = facts.get("names")
    if config is None or _failed(names):
        return
    if is_table_project(config):
        table_summary(ctx)
        return
    for source in config.sources:
        entry = (names or {}).get(source.id)
        if source.names is None and not source.layouts:
            ui.label(
                tr(
                    "Not confirmed yet: the program proposes how to read the file names - "
                    "please check it once."
                )
            ).classes("bl-help")
            continue
        if entry is None:
            continue
        if source.names is None:
            ui.label(
                tr("{files} files; names described by patterns", files=entry["files"])
            ).classes("bl-help")
            continue
        ui.label(
            names_summary(
                entry["files"],
                entry.get("subjects", 0),
                entry.get("replicates"),
                entry.get("timepoints"),
            )
        )
        without = entry["files"] - entry.get("matched", 0)
        if without:
            ui.label(
                tr("{n} file(s) without a recognisable person ID - not used", n=without)
            ).classes("bl-help")
    reference = (facts.get("groups") or {}).get("reference")
    if reference:
        ui.label(
            tr(
                "Reference samples: {roles}",
                roles=", ".join(f"{k} {v}" for k, v in reference.items()),
            )
        )


def occasions_question(ctx: Ctx, info: dict[str, Any], after_change: Any) -> None:
    """The same persons in folders the occasion fields cannot tell apart (dev log U9
    B): ask what tells the folders apart and save that folder level as a field."""
    from breathlab.metadata.occasions import separate_by_folder

    state = ctx.state

    def choose(field: str) -> None:
        template = state.config.measurement_id if state.config is not None else None
        separate_by_folder(state.raw, int(info["level"]), field, template)
        state._changed()
        after_change()

    with ui.column().classes("w-full gap-2").mark("occasions-question"):
        theme.status_line(
            tr(
                "In {mixed} of {total} occasions a person has measurements with the same "
                "repeat letter in different folders ({values}): breathlab would treat them "
                "as one occasion.",
                mixed=info.get("mixed", "?"),
                total=info.get("total", "?"),
                values=", ".join(info.get("values") or []) or "-",
            ),
            "warning",
        )
        if not info.get("level"):
            ui.label(
                tr(
                    "The folders do not tell them apart either: check the names of the "
                    "files (card Files)."
                )
            ).classes("bl-help")
            return
        ui.label(tr("What tells these folders apart?")).classes("bl-h3")
        with ui.row().classes("gap-2"):
            theme.action(
                tr("Different devices"), lambda: choose("device_id"), kind="secondary"
            ).mark("occasions-device")
            theme.action(
                tr("Different sample types"), lambda: choose("sample_type"), kind="secondary"
            ).mark("occasions-sample-type")
        ui.label(
            tr(
                "The folder level is saved as the device or the sample type of every file; "
                "a person's files in both folders are then two occasions. True repeats of "
                "one occasion carry different repeat letters (a, b)."
            )
        ).classes("bl-help")


def _comparison_summary(ctx: Ctx, facts: dict[str, Any], after_change: Any) -> None:
    state = ctx.state
    if facts.get("occasions"):
        occasions_question(ctx, facts["occasions"], after_change)
    headline = headline_contrast(state.raw)
    if headline is None:
        proposal = _proposal(ctx)
        if proposal:
            ui.label(
                tr(
                    "Proposal from the subfolders: {a} compared with {b} - please confirm "
                    "under 'Change'.",
                    a=proposal[0]["name"],
                    b=proposal[1]["name"],
                )
            )
        else:
            ui.label(tr("No groups chosen yet.")).classes("bl-help")
        return
    groups = facts.get("groups")
    if _failed(groups):
        return
    if not groups or groups.get("contrast") != headline.get("name"):
        ui.label(tr("Comparison {name}", name=headline.get("name"))).classes("bl-help")
        return
    ui.label(
        tr(
            "{case}: {a} persons ({ma} measurements) · {control}: {b} persons ({mb} measurements)",
            case=groups["case"],
            control=groups["control"],
            a=groups["case_subjects"],
            b=groups["control_subjects"],
            ma=groups["case_measurements"],
            mb=groups["control_measurements"],
        )
    )
