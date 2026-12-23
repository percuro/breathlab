"""Expert configuration tabs: project settings, sources and layouts, pipeline steps.

Layout rules: docs/UI_GUIDELINES.md (sections, one status strip per tab, list rows,
≤ 2 disclosure levels). The shared helpers at the top are imported by other pages.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd
from nicegui import ui

from breathlab import paths
from breathlab.config import ConfigError
from breathlab.i18n import tr
from breathlab.planning.folders import name_patterns
from breathlab.ui import theme
from breathlab.ui.app import Ctx
from breathlab.ui.forms import params_form, step_header
from breathlab.ui.texts import T


def _packaged(folder: str) -> list[str]:
    parts = folder.split("/")
    root = resources.files("breathlab").joinpath(*parts)
    return sorted(p.name[:-5] for p in root.iterdir() if p.name.endswith(".yaml"))


# --- private building blocks (CSS in theme.CSS) -----------------------------------------
def _definition(label: str, value: Any, *, mono: bool = False, tooltip: str = "") -> None:
    ui.label(label).classes("bl-dt")
    text = ui.label(str(value)).classes("bl-dd bl-ellipsis" + (" bl-mono" if mono else ""))
    if tooltip:
        text.tooltip(tooltip)


# --- project -----------------------------------------------------------------------------
def project_page(ctx: Ctx) -> None:
    state = ctx.state
    theme.intro(T["project_help"])

    @ui.refreshable
    def body() -> None:
        config = state.config
        theme.status_strip(state.problems)
        if state.path is None and config is None:
            theme.empty_state(
                "folder_open",
                tr("No project open"),
                tr("Open a project file or create a new one on the Start tab."),
                tr("Go to Start"),
                lambda: ui.navigate.to("/"),
            )
            return
        theme.section_nav(
            [
                ("project-file", tr("Project file")),
                ("project-summary", tr("Summary")),
                ("project-yaml", tr("Configuration (YAML)")),
            ]
        )

        # 1 the file -------------------------------------------------------------------
        with theme.section(
            tr("Project file"),
            tr("Everything of this analysis lives in this one YAML file."),
            anchor="project-file",
        ) as file_section:
            with ui.element("div").classes("bl-dl"):
                _definition(
                    tr("File"),
                    state.path.name if state.path else T["no_file"],
                    mono=True,
                    tooltip=str(state.path or ""),
                )
                _definition(
                    tr("Folder"),
                    str(state.path.parent) if state.path else "",
                    mono=True,
                    tooltip=str(state.path.parent) if state.path else "",
                )
            with file_section.actions:
                theme.action(tr("Open other project"), lambda: ui.navigate.to("/"), kind="quiet")
                theme.action(T["reload"], reload_file, icon="refresh")
                theme.action(T["save"], save, icon="save")

        # 2 summary ----------------------------------------------------------------------
        with theme.section(
            tr("Summary"), tr("What the configuration contains."), anchor="project-summary"
        ):
            if config is None:
                theme.empty_state(
                    "rule",
                    tr("The configuration is not valid"),
                    tr("Fix the problems listed above, or in the YAML below."),
                )
            else:
                runs = ctx.runs_root()
                with ui.element("div").classes("bl-dl"):
                    _definition(tr("Run name"), config.name, mono=True)
                    _definition(tr("Project"), config.project.name)
                    _definition(tr("Random seed"), config.seed)
                    _definition(tr("Sources"), len(config.sources))
                    _definition(tr("Label tables"), len(config.tables))
                    _definition(tr("Contrasts"), len(config.contrasts))
                    _definition(tr("Pipeline steps"), len(config.pipeline.steps))
                    _definition(tr("Runs folder"), runs, mono=True, tooltip=str(runs))
                warning = paths.sync_warning(runs, "runs folder")
                if warning:
                    theme.status_line(warning, "warning")
                _plugins_view()

        # 3 YAML -------------------------------------------------------------------------
        with theme.section(
            tr("Configuration (YAML)"),
            tr("The complete file; other tabs edit the same content."),
            anchor="project-yaml",
        ) as yaml_section:
            # NiceGUI gives the editor box a fixed 16rem; size the box, the editor scrolls inside
            editor = theme.code_editor(state.yaml_text(), min_height="24rem").style("height: 24rem")
            pending = theme.Pending(yaml_section.status)
            pending.footer(T["apply"], lambda: apply(editor.value), icon="check")
            editor.on_value_change(pending.mark)

    def apply(text: str) -> None:
        try:
            state.set_yaml_text(text)
        except ConfigError as exc:
            ui.notify(str(exc), type="negative", multi_line=True)
            return
        refresh()

    def reload_file() -> None:
        if state.path and state.path.is_file():
            state.load(state.path)
            refresh()

    def save() -> None:
        if ctx.save():
            body.refresh()

    def refresh() -> None:
        body.refresh()
        ctx.changed()

    body()


def _plugins_view() -> None:
    """Installed plugins (dev log M23 B): shown only when there are any."""
    from breathlab.plugins import installed

    found = installed()
    if not found:
        return
    with theme.group(tr("Plugins")):
        for plugin in found:
            label = f"{plugin.name} ({plugin.distribution or '?'} {plugin.version or ''})".strip()
            if plugin.loaded:
                theme.status_line(label, "positive")
            else:
                theme.status_line(
                    tr("{plugin}: not loaded ({error})", plugin=label, error=plugin.error),
                    "negative",
                )


# --- files -------------------------------------------------------------------------------
def registry_fields(state: Any) -> list[str]:
    from breathlab.metadata.fields import build_registry

    config = state.config
    return list(build_registry(config.fields if config else None))


# Fixed preview columns get translated headers; metadata fields keep their own name.
def _preview_labels() -> dict[str, str]:
    return {
        "file": tr("File"),
        "status": tr("Status"),
        "reason": tr("Reason"),
        "layout": tr("Pattern"),
        "source": tr("Source"),
        "measurement_id": tr("Measurement ID"),
        "subject_id": tr("Subject ID"),
    }


def _issue_labels() -> dict[str, str]:
    return {
        "severity": tr("Severity"),
        "kind": tr("Kind"),
        "source": tr("Source"),
        "file": tr("File"),
        "field": tr("Field"),
        "message": tr("Message"),
    }


_STATUS_CELL = (
    '<q-td :props="props"><span class="row inline no-wrap items-center q-gutter-x-xs"'
    " :class=\"props.row._ok ? 'text-positive' : 'text-negative'\">"
    "<q-icon :name=\"props.row._ok ? 'check_circle' : 'block'\" size=\"xs\"/>"
    "<span>{{ props.value }}</span></span></q-td>"
)


def _labels(frame: pd.DataFrame, names: dict[str, str]) -> list[tuple[str, str]]:
    return [(str(c), names.get(str(c), str(c))) for c in frame.columns]


def files_page(ctx: Ctx) -> None:
    from breathlab.io.formats.library import (
        as_config,
        description_for,
        known_readers,
        resolve_reader,
    )
    from breathlab.io.readers import CHANNELS, CHROMATOGRAM, IMS, SPECTRA
    from breathlab.ui.widgets import pairs_editor, path_input

    modality_of_kind = {SPECTRA: "ms", CHANNELS: "enose", CHROMATOGRAM: "gcms", IMS: "gcims"}

    state = ctx.state
    theme.intro(T["files_help"])
    strip = ui.column().classes("w-full gap-0")

    # --- adding a source -------------------------------------------------------------------
    # New sources by data type, never by study: the file names are described afterwards
    # with the file-name builder (study-specific presets stay available in YAML / CLI).
    def format_options(current: str) -> list[str]:
        """Formats a source can switch to: the known ones, the project's own described
        formats and the one it uses now (even if unknown, so the field shows it)."""
        own = state.loaded.config.formats if state.loaded else {}
        return sorted({*known_readers(), *(own or {}), current})

    def source_preset(name: str, root: str) -> dict[str, Any]:
        """A new source for the format ``name`` (file names are described afterwards)."""
        cls = known_readers()[name]
        extensions = list(cls.extensions) or [""]
        return {
            "reader": name,
            "root": root,
            "include": [f"**/*{ext}" for ext in extensions],
            "ignore_case": True,
            "constants": {"modality": modality_of_kind.get(cls.kind, "enose")},
            "from_header": [
                f for f in ("acquired_at", "device_id", "firmware") if f in cls.header_fields
            ],
            "layouts": [f"**/{{subject_id}}{extensions[0]}"],
        }

    def ask_source_id(kind: str, root: str = ".") -> None:
        taken = {s.id for s in state.loaded.config.sources} if state.loaded else set()
        with ui.dialog() as dialog, theme.dialog_card(tr("Add source")):
            new_id = theme.text_field(
                tr("Source ID"),
                help=tr("Short name without spaces, e.g. enose or ms"),
                mono=True,
            )
            new_id.props("autofocus").mark("source-id")

            def create() -> None:
                value = (new_id.value or "").strip()
                if not re.fullmatch(r"[A-Za-z0-9_.\-]+", value):
                    ui.notify(tr("Enter an ID of letters, digits, - or _."), type="warning")
                    return
                if value in taken:
                    ui.notify(tr("A source with this ID exists."), type="warning")
                    return
                dialog.close()
                state.upsert_item("sources", value, source_preset(kind, root))
                description = description_for(kind)
                if description is not None:  # the project carries its own copy
                    state.set_value(
                        "formats",
                        {**(state.raw.get("formats") or {}), kind: as_config(description)},
                    )
                refresh()

            new_id.on("keydown.enter", create)
            with theme.footer():
                theme.action(T["cancel"], dialog.close, kind="quiet")
                theme.action(tr("Add source"), create, kind="primary")
        dialog.open()

    def learn_dialog() -> None:
        """Teach breathlab a new format from a folder of example files, then add a source
        that uses it."""
        from breathlab.io.detect import survey
        from breathlab.ui.format_assistant import format_assistant

        chosen: dict[str, Any] = {"folder": None, "extension": None}

        def learned(name: str) -> None:
            dialog.close()
            ask_source_id(name, str(chosen["folder"]))

        @ui.refreshable
        def content() -> None:
            folder = chosen["folder"]
            if folder is None:
                return
            groups = [g for g in survey(folder, config=state.config) if g.learnable]
            if not groups:
                theme.status_line(
                    tr("No files in a format that can be learned in this folder."), "warning"
                )
                return
            if chosen["extension"] is None:
                chosen["extension"] = groups[0].extension
            if len(groups) > 1:
                theme.select_field(
                    tr("File type"),
                    {
                        g.extension: f"{g.extension or tr('no extension')} ({g.count})"
                        for g in groups
                    },
                    chosen["extension"],
                    on_change=lambda e: (chosen.update(extension=e.value), content.refresh()),
                )
            format_assistant(folder, chosen["extension"], learned, dialog.close)

        def pick(value: str) -> None:
            folder = Path(value).expanduser() if value else None
            chosen.update(folder=folder if folder and folder.is_dir() else None, extension=None)
            content.refresh()

        with ui.dialog() as dialog, theme.dialog_card(tr("Learn a new format"), width="64rem"):
            path_input(tr("Folder with example files"), "", on_change=pick)
            content()
        dialog.on("hide", lambda _e: dialog.delete())
        dialog.open()

    def add_menu() -> None:
        kinds = {
            SPECTRA: tr("Mass spectra"),
            CHANNELS: tr("Sensor curves"),
            CHROMATOGRAM: tr("GC-MS chromatograms"),
            IMS: tr("GC-IMS runs"),
        }
        items: dict[str, Callable[[], Any]] = {}
        for name, cls in sorted(known_readers().items()):
            description = description_for(name)
            title = (description.title if description else "") or name
            types = " ".join(cls.extensions)
            items[f"{kinds.get(cls.kind, cls.kind)}: {title} ({types})"] = lambda n=name: (
                ask_source_id(n)
            )
        items[tr("Learn a new format ...")] = learn_dialog
        theme.menu_button(tr("Add source"), items)

    # --- one source --------------------------------------------------------------------------
    def source_problems(index: int, source_id: str) -> list[Any]:
        return [
            p
            for p in state.problems
            if str(p.path).startswith(f"sources[{index}]") or f"id={source_id})" in str(p.path)
        ]

    def source_item(index: int, source: Any) -> None:
        problems = source_problems(index, source.id)
        expansion = ui.expansion(value=index == 0 or bool(problems)).classes("bl-source")
        with expansion.add_slot("header"), ui.row().classes("w-full items-center no-wrap gap-3"):
            ui.icon("folder", size="sm").classes("bl-muted")
            with ui.column().classes("gap-0 grow min-w-0"):
                ui.label(tr("source {id}", id=source.id)).classes("bl-h3")
                ui.label(
                    tr(
                        "{reader} files · {root}",
                        reader=source.reader,
                        root=f".../{Path(source.root).name}",
                    )
                ).classes("bl-help bl-ellipsis")
            status = ui.row().classes("items-center gap-2 no-wrap")
            with status:
                theme.problem_chip(problems)
        pending = theme.Pending(status)
        edited = pending.mark

        with expansion:
            with theme.group(tr("Location")), theme.form_grid(2):
                root = path_input(
                    tr("Folder with the files"),
                    str(source.root),
                    patterns=tuple(name_patterns(source.include)),
                    on_change=edited,
                )
                include = theme.text_field(
                    tr("Include"),
                    ", ".join(source.include),
                    help=tr("Comma separated, e.g. **/*.nos"),
                    mono=True,
                    on_change=edited,
                )
                exclude = theme.text_field(
                    tr("Exclude"),
                    ", ".join(source.exclude),
                    help=tr("Comma separated, e.g. **/test/*"),
                    optional=True,
                    mono=True,
                    on_change=edited,
                )
                reader = theme.select_field(
                    tr("File format"),
                    format_options(source.reader),
                    source.reader,
                    help=tr("The reader that opens these files"),
                    on_change=edited,
                )
                with theme.field(tr("Letter case"), tr("Sample_ and sample_ count as the same")):
                    ignore_case = ui.switch(
                        tr("ignore case"), value=source.ignore_case, on_change=edited
                    )
            if source.layouts:  # written before R5 or in YAML: shown, edited in the YAML tab
                with theme.group(tr("Name patterns")):
                    for layout in source.layouts:
                        ui.label(layout).classes("bl-mono bl-help")
            with theme.group(tr("Extra fields")), theme.form_grid(2):
                source_reader = resolve_reader(source.reader, state.config)
                header_fields = list(source_reader.header_fields) if source_reader else []
                from_header = theme.select_field(
                    tr("From file header"),
                    header_fields,
                    list(source.from_header),
                    help=tr("Values the reader takes from inside each file"),
                    optional=True,
                    span=True,
                    multiple=True,
                    on_change=edited,
                )
                constants: dict[str, Any] = {
                    "pairs": [(k, str(v)) for k, v in source.constants.items()]
                }

                def set_pairs(pairs: list[tuple[str, str]], c: dict[str, Any] = constants) -> None:
                    c.update(pairs=pairs)
                    edited()

                with theme.field(
                    tr("Fixed values"),
                    tr("Same for every file of this source; may use {field}, e.g. ms_{polarity}"),
                    optional=True,
                    span=True,
                ):
                    pairs_editor(
                        constants["pairs"],
                        left_label=tr("Field"),
                        right_label=tr("Value"),
                        left_options=sorted(registry_fields(state)),
                        on_change=set_pairs,
                    )

            def save_source(
                sid: str = source.id,
                r=root,
                rd=reader,
                inc=include,
                exc=exclude,
                ic=ignore_case,
                fh=from_header,
                const=constants,
            ) -> None:
                consts = dict(const["pairs"]) or None
                state.upsert_item(
                    "sources",
                    sid,
                    {
                        "root": r.value,
                        "reader": rd.value,
                        "include": [s.strip() for s in inc.value.split(",") if s.strip()],
                        "exclude": [s.strip() for s in exc.value.split(",") if s.strip()] or None,
                        "ignore_case": ic.value or None,
                        "from_header": fh.value or None,
                        "constants": consts,
                    },
                )
                refresh()

            def remove(sid: str = source.id) -> None:
                state.remove_item("sources", sid)
                refresh()

            with ui.row().classes("w-full items-center justify-between q-pt-md"):
                theme.action(
                    T["remove"],
                    lambda sid=source.id, rm=remove: theme.confirm(
                        tr("Remove source {id}?", id=sid),
                        tr("Its folder, patterns and fixed values are removed from the project."),
                        T["remove"],
                        rm,
                    ),
                    kind="danger",
                    icon="delete",
                )
                pending.watch(theme.action(tr("Apply source"), save_source, icon="check"))

    # --- layout of the tab --------------------------------------------------------------------
    @ui.refreshable
    def sources() -> None:
        config = state.config
        strip.clear()
        with strip:
            theme.status_strip(state.problems, "sources")
        if config is None:
            theme.empty_state(
                "rule",
                tr("The configuration is not valid"),
                tr("Fix the problems listed above, then the sources appear here."),
            )
            return
        if not config.sources:
            theme.empty_state(
                "folder_open",
                tr("No sources yet"),
                tr("A source is a folder of measurement files and how their names are read."),
            )
        for index, source in enumerate(config.sources):
            source_item(index, source)
        with ui.row().classes("w-full"):
            add_menu()

    with theme.section(
        tr("Sources"), tr("Where the files are, which format they have, and fixed values.")
    ):
        sources()

    # --- preview -------------------------------------------------------------------------------
    with theme.section(
        tr("Preview"), tr("What the patterns find: counts, then every file.")
    ) as preview_section:
        preview_area = ui.column().classes("w-full gap-4 min-w-0")
        with preview_area:
            theme.empty_state(
                "visibility",
                tr("No preview yet"),
                tr("Reads the folders with the applied sources; nothing is changed."),
            )
    with preview_section.status:
        theme.local_view_chip()

    async def preview() -> None:
        from breathlab.metadata import build_measurements

        if state.loaded is None or not state.loaded.config.sources:
            ui.notify(tr("no valid sources"), type="warning")
            return
        preview_area.clear()
        with preview_area:
            spinner = ui.spinner(size="lg").classes("self-center")
        m = await asyncio.to_thread(build_measurements, state.loaded.config, hash_files=False)
        if preview_area.is_deleted:  # redrawn while the files were read
            return
        spinner.delete()
        with preview_area:
            summary = m.summary()
            by_source = summary["sources"]
            ui.label(
                tr(
                    "{measurements} measurements, {subjects} subjects",
                    measurements=summary["measurements"],
                    subjects=summary["subjects"],
                )
            ).classes("bl-h3")
            excluded = sum(info["excluded"] for info in by_source.values())
            unmatched = len(summary.get("unmatched_name_shapes", {}) or {})
            with ui.element("div").classes("bl-stats"):
                theme.stat(sum(info["files"] for info in by_source.values()), tr("Files found"))
                theme.stat(sum(info["included"] for info in by_source.values()), tr("Included"))
                theme.stat(excluded, tr("Excluded"), warn=excluded > 0)
                theme.stat(unmatched, tr("Unmatched name shapes"), warn=unmatched > 0)
                theme.stat(len(m.issues), tr("Issues"), warn=len(m.issues) > 0)
            for source, info in by_source.items():
                parts = [
                    tr("pattern {n}: {count}", n=int(k) + 1 if str(k).isdigit() else k, count=v)
                    for k, v in info["by_layout"].items()
                ]
                parts += [
                    tr("excluded ({reason}): {count}", reason=k, count=v)
                    for k, v in info["excluded_by_reason"].items()
                ]
                with ui.row().classes("items-baseline gap-2 no-wrap w-full"):
                    ui.label(source).classes("bl-mono font-medium")
                    ui.label(
                        tr(
                            "{included} of {files} files included",
                            included=info["included"],
                            files=info["files"],
                        )
                        + (" · " + " · ".join(parts) if parts else "")
                    ).classes("bl-help")
            files = m.files.merge(
                m.table.drop(
                    columns=["path", "sha256", "size", "layout", "reader"], errors="ignore"
                ),
                on=["source", "file"],
                how="left",
            )
            if "layout" in files.columns:
                files["layout"] = files["layout"].map(lambda v: "" if pd.isna(v) else int(v) + 1)
            ok = files["status"] == "included" if "status" in files.columns else None
            if ok is not None:
                words = {"included": tr("Included"), "excluded": tr("Excluded")}
                files["status"] = files["status"].map(lambda s: words.get(str(s), str(s)))
            records = theme.frame_rows(files)
            if ok is not None:
                for record, flag in zip(records, ok.head(len(records)), strict=True):
                    record["_ok"] = bool(flag)
            numeric = [str(c) for c in files.columns if pd.api.types.is_numeric_dtype(files[c])] + [
                "layout"
            ]
            ui.label(tr("Files")).classes("bl-h3 q-mt-sm")
            with ui.element("div").classes("bl-scroll-x"):
                table = theme.data_table(
                    records,
                    _labels(files, _preview_labels()),
                    row_key="_key",
                    numeric=numeric,
                    mono=["file", "measurement_id", "subject_id"],
                    pagination=0,
                ).props("hide-bottom")
                table.add_slot("body-cell-status", _STATUS_CELL)
            if len(m.issues):
                ui.label(tr("Issues")).classes("bl-h3 q-mt-sm")
                with ui.element("div").classes("bl-scroll-x"):
                    theme.data_table(
                        theme.frame_rows(m.issues),
                        _labels(m.issues, _issue_labels()),
                        row_key="_key",
                        mono=["file"],
                        pagination=0,
                    ).props("hide-bottom")

    with preview_section.actions:
        theme.action(T["preview"], preview, icon="visibility")

    def refresh() -> None:
        sources.refresh()
        ctx.changed()

    saved_formats()


@ui.refreshable
def saved_formats() -> None:
    """The formats saved in this installation's library (dev log R14): listed, and
    deleted on request; a project keeps its own copy of a format it uses."""
    from breathlab.io.formats.library import delete_description, user_library

    found = user_library()
    with theme.section(
        tr("Saved formats"),
        tr("Formats learned on this computer, offered for new projects"),
    ):
        if not found:
            ui.label(tr("No saved formats yet.")).classes("bl-help")
            return
        for name, description in sorted(found.items()):

            def remove(n: str = name) -> None:
                def confirm() -> None:
                    delete_description(n)
                    ui.notify(tr("Format {name} deleted.", name=n))
                    saved_formats.refresh()

                theme.confirm(
                    tr("Delete the saved format {name}?", name=n),
                    tr(
                        "New projects no longer offer it; projects that use it keep their "
                        "own copy and still read their files."
                    ),
                    tr("Delete"),
                    confirm,
                )

            theme.list_row(
                description.kind,
                name,
                " ".join(description.match.extensions),
                actions=[("delete", tr("Delete"), remove, True)],
            ).mark(f"format-{name}")


# --- pipeline -----------------------------------------------------------------------------
def _step_menu(
    label: str, groups: dict[str, dict[str, Any]], on_pick: Callable[[str], Any]
) -> None:
    """'Add …' menu button with the step types grouped by stage (type + one-line summary)."""
    button = theme.action(label, icon="add")
    with button, ui.menu().props("content-class=bl-menu max-height=70vh"):
        for stage, steps in groups.items():
            if not steps:
                continue
            ui.label(stage).classes("bl-help font-medium q-px-sm q-pt-sm")
            for name, cls in steps.items():
                with (
                    ui.menu_item(on_click=lambda n=name: on_pick(n)),
                    ui.column().classes("gap-0 min-w-0").style("max-width: 30rem"),
                ):
                    ui.label(name).classes("bl-mono")
                    ui.label(cls.summary()).classes("bl-help bl-ellipsis w-full")


def pipeline_page(ctx: Ctx) -> None:
    from breathlab.pipeline import all_steps, get_step
    from breathlab.pipeline.types import Scope, Stage
    from breathlab.ui import pipeline_editor as pe
    from breathlab.ui.flow import PipelineFlow

    state = ctx.state
    theme.intro(T["pipeline_help"])
    selected: dict[str, str | None] = {"id": None, "parent": None}
    view: dict[str, Any] = {"mode": "list", "job": None, "status": {}}

    def is_block(step_id: str | None) -> bool:
        config = state.step_config(step_id) if step_id else None
        cls = get_step(config["step"]) if config else None
        return cls is not None and hasattr(cls, "run_block")

    def step_groups() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        steps = {n: c for n, c in all_steps().items() if not c.hidden}
        groups: dict[str, dict[str, Any]] = {stage.value: {} for stage in Stage}
        in_fold: dict[str, dict[str, Any]] = {stage.value: {} for stage in Stage}
        for name, cls in steps.items():
            target = in_fold if cls.scope == Scope.IN_FOLD else groups
            target[cls.stage.value][name] = cls
        return groups, in_fold

    @ui.refreshable
    def tools() -> None:
        groups, in_fold = step_groups()
        with theme.toolbar() as right:
            _step_menu(tr("Add step"), groups, lambda n: add(n, None))
            block = selected["parent"] or selected["id"]
            if is_block(block):
                _step_menu(tr("Add to CV block {id}", id=block), in_fold, lambda n: add(n, "block"))
            theme.menu_button(
                tr("Use template"),
                pe.template_items(_packaged("pipeline/templates"), use_template, use_template_file),
                icon="library_books",
                kind="quiet",
            )
            theme.action(
                tr("Save as template"),
                lambda: pe.save_template_dialog(state),
                kind="quiet",
                icon="save",
            )
            undo_button = theme.action(tr("Undo"), undo, kind="quiet", icon="undo").mark("undo")
            redo_button = theme.action(tr("Redo"), redo, kind="quiet", icon="redo").mark("redo")
            undo_button.set_enabled(state.can_undo)
            redo_button.set_enabled(state.can_redo)
            with right:
                theme.segmented(
                    {"list": tr("List"), "graph": tr("Graph")},
                    view["mode"],
                    lambda e: set_mode(e.value),
                    label=tr("View"),
                )

    def undo() -> None:  # dev log M25 E
        if state.undo_pipeline():
            selected.update(id=None, parent=None)
            refresh()

    def redo() -> None:
        if state.redo_pipeline():
            selected.update(id=None, parent=None)
            refresh()

    def keys(event: Any) -> None:
        if not event.action.keydown or not (event.modifiers.ctrl or event.modifiers.meta):
            return
        if str(event.key).lower() == "z":
            (redo if event.modifiers.shift else undo)()

    # Ctrl+Z / Ctrl+Shift+Z outside text fields (ui.keyboard ignores inputs by default)
    ui.keyboard(on_key=keys)

    def use_template(name: str) -> None:
        state.use_template(name)
        selected.update(id=None, parent=None)
        refresh()

    def use_template_file(path: Path) -> None:
        state.use_template_file(path)
        selected.update(id=None, parent=None)
        refresh()

    def set_mode(mode: str) -> None:
        view["mode"] = mode
        list_view.set_visibility(mode == "list")
        graph_view.set_visibility(mode == "graph")
        render_params()
        if mode == "graph":
            flow.fit()

    def add(step_type: str | None, where: str | None) -> None:
        if not step_type:
            return
        before = state.pipeline
        if where == "block":
            block = selected["parent"] or selected["id"]
            if not is_block(block):
                ui.notify(tr("select a CV block first"), type="warning")
                return
            new = state.add_step(
                step_type, after=selected["id"] if selected["parent"] else None, parent=block
            )
            selected.update(id=new, parent=block)
        else:
            after = selected["parent"] or selected["id"]
            new = state.add_step(step_type, after=after)
            selected.update(id=new, parent=None)
        pe.notify_rewired(pe.rewired(before, state.pipeline))
        refresh()

    strip = ui.column().classes("w-full gap-2")
    tools()

    # list view: steps left, parameters of the selected step right (sticky)
    list_view = ui.row().classes("w-full gap-6 items-start no-wrap")
    with list_view:
        with (
            ui.column().classes("bl-steps gap-0"),
            theme.section(tr("Steps"), tr("In run order; select one to edit it.")),
        ):
            step_list = ui.column().classes("w-full gap-1")
        list_params = ui.column().classes("grow min-w-0 bl-sticky gap-0")

    # graph view (M8): palette left, canvas, parameters of the selected step right
    graph_view = ui.column().classes("w-full gap-2")
    with graph_view:
        live = ui.row().classes("w-full")
        with ui.row().classes("w-full gap-4 items-start no-wrap"):

            @ui.refreshable
            def palette() -> None:
                pe.palette(*step_groups())

            palette()
            with ui.column().classes("grow min-w-0 gap-1"):
                flow = PipelineFlow(pe.graph_of(state), texts=pe.flow_texts())
                with ui.row().classes("w-full items-center justify-between gap-2"):
                    ui.label(
                        tr(
                            "Connect: drag from an output (bottom of a step) to an input (top of "
                            "another). Click a connection to remove it."
                        )
                    ).classes("bl-help")
                    theme.action(
                        tr("Tidy up"), flow.reset_layout, kind="quiet", icon="auto_fix_high"
                    )
            graph_params = ui.column().classes("min-w-0 gap-0").style("width: 26rem; flex: none")
    graph_view.set_visibility(False)

    flow.on("connect", lambda e: pe.try_connect(state, e.args) and refresh())
    flow.on("edge", lambda e: pe.edge_dialog(state, e.args, refresh))
    flow.on("select", lambda e: node_clicked(str(e.args.get("id", ""))))
    flow.on("drop", lambda e: dropped(e.args))

    def dropped(args: dict[str, Any]) -> None:
        result = pe.drop_step(state, str(args.get("step", "")), args.get("block"), get_step)
        if result is not None:
            selected.update(id=result[0], parent=result[1])
            refresh()

    def render_list() -> None:
        step_list.clear()
        with step_list:
            steps = state.resolved_steps()
            if not steps:
                theme.empty_state(
                    "account_tree",
                    tr("No steps yet"),
                    tr("Add a step or start from a template."),
                )
            for step in steps:
                _step_row(step, None)
                for child in step.get("steps", []):
                    _step_row(child, step["id"])

    def _step_row(step: dict[str, Any], parent: str | None) -> None:
        cls = get_step(step["step"])
        sid = step["id"]
        theme.list_row(
            cls.stage.value if cls else "?",
            sid,
            step["step"],
            selected=selected["id"] == sid,
            indent=parent is not None,
            on_click=lambda s=sid, p=parent: select(s, p),
            actions=[
                (
                    "arrow_upward",
                    tr("Move up"),
                    lambda s=sid, p=parent: move(s, -1, p),
                    False,
                ),
                (
                    "arrow_downward",
                    tr("Move down"),
                    lambda s=sid, p=parent: move(s, 1, p),
                    False,
                ),
                ("delete", tr("Remove step"), lambda s=sid, p=parent: remove(s, p), True),
            ],
        ).mark(f"step-{sid}")

    def move(step_id: str, offset: int, parent: str | None) -> None:
        before = state.pipeline
        state.move_step(step_id, offset, parent)
        pe.notify_rewired(pe.rewired(before, state.pipeline))
        refresh()

    def remove(step_id: str, parent: str | None) -> None:
        before = state.pipeline
        state.remove_step(step_id, parent)
        pe.notify_rewired(pe.rewired(before, state.pipeline))
        if selected["id"] == step_id:
            selected.update(id=None, parent=None)
        refresh()

    def select(step_id: str | None, parent: str | None) -> None:
        selected.update(id=step_id, parent=parent)
        render_list()
        render_params()
        render_graph()
        tools.refresh()

    def render_params() -> None:
        list_params.clear()
        graph_params.clear()
        graph = view["mode"] == "graph"
        panel = graph and bool(selected["id"])
        if panel != graph_params.visible:  # the canvas changed its width
            graph_params.set_visibility(panel)
            if graph:
                ui.timer(0.1, flow.fit, once=True)
        with graph_params if graph else list_params:
            if not selected["id"]:
                with ui.column().classes("bl-section"):
                    theme.empty_state(
                        "tune",
                        tr("No step selected"),
                        tr("Select a step to edit its parameters."),
                    )
                return
            config = state.step_config(selected["id"])
            if config is None:
                return
            cls = get_step(config["step"])
            with (
                ui.column().classes("bl-section gap-0"),
                ui.column().classes("bl-section-body gap-4 w-full"),
            ):
                if cls is None:
                    ui.label(config["id"]).classes("bl-h2")
                    theme.status_line(tr("unknown step type"), "negative")
                    return
                step_header(cls, config["id"], config["step"])
                if graph:
                    with ui.row().classes("gap-2"):
                        theme.action(
                            tr("Remove step"),
                            lambda sid=config["id"], p=selected["parent"]: remove(sid, p),
                            kind="danger",
                            icon="delete",
                        )
                        theme.action(
                            tr("Close"), lambda: select(None, None), kind="quiet", icon="close"
                        )
                params_form(
                    cls.Params,
                    config.get("params", {}),
                    lambda params, sid=config["id"], parent=selected["parent"]: on_params(
                        sid, params, parent
                    ),
                )

    def on_params(step_id: str, params: dict[str, Any], parent: str | None) -> None:
        state.set_step_params(step_id, params, parent)
        render_graph()
        ctx.changed()

    def render_graph() -> None:
        flow.set_graph(pe.graph_of(state, view["status"]), selected["id"])
        live.clear()
        if view["job"] is not None:
            with live:
                theme.hint(
                    tr("Live: the state of job {id} is shown on the steps.", id=view["job"]),
                    icon="sync",
                )
        strip.clear()
        with strip:
            theme.status_strip(state.problems, "pipeline")
            if state.notice:
                theme.hint(tr(state.notice), icon="info")

    def node_clicked(step_id: str) -> None:
        config = state.step_config(step_id)
        if config is not None:
            select(step_id, config.get("_parent"))

    def poll() -> None:
        """Live node states while a job of this project is queued or running."""
        if view["mode"] != "graph":
            return
        job, status = pe.live_status(state)
        if (job, status) != (view["job"], view["status"]):
            view.update(job=job, status=status)
            render_graph()

    def refresh() -> None:
        render_list()
        render_params()
        render_graph()
        tools.refresh()
        ctx.changed()

    refresh()
    ui.timer(2.0, poll)
