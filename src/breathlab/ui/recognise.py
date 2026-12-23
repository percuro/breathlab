"""Data page: the program reads the file names itself, the user checks the result.

Replaces "describe every part of a file name" as the default way (docs/CONCEPT.md
§12): all file names of a source are read, the subject ID (with replicate letter) and
the timepoint are proposed (metadata/naming.py), the result is shown as a table, and
one click saves it. The pattern builder stays as an expert tab.
"""

from __future__ import annotations

import asyncio
import html
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import background_tasks, ui

from breathlab.i18n import tr
from breathlab.io.formats.usage import remember
from breathlab.metadata.naming import (
    NameRule,
    Preview,
    Reading,
    apply_names,
    evaluate,
    id_case,
    preview,
    propose_names,
    set_keep_latest,
)
from breathlab.ui import theme
from breathlab.ui.app import Ctx
from breathlab.ui.guide import needs_project

_MAX_ROWS = 2000  # rows shown in the table (all files are counted)
_MAX_LIST = 12  # names shown per attention item


def marked_name(name: str, spans: list[tuple[int, int, str]]) -> str:
    """File name as HTML with the recognised parts marked (colour + bold; the columns
    of the table repeat the values, so colour is never the only cue)."""
    out, last = [], 0
    for start, end, fld in spans:
        out.append(html.escape(name[last:start]))
        out.append(f'<span class="bl-hl bl-hl-{fld}">{html.escape(name[start:end])}</span>')
        last = end
    out.append(html.escape(name[last:]))
    return "".join(out)


def reading_label(reading: Reading) -> str:
    """Plain description of one way to read the names."""
    text = tr("Person ID like {example}", example=reading.example_id)
    if reading.rule.replicate:
        letters = "/".join(sorted(reading.replicates)) or "a/b"
        text += tr(", followed by the repeat letter {letters}", letters=letters)
    if reading.rule.timepoint and reading.timepoints:
        text += tr("; timepoint {values}", values=", ".join(sorted(reading.timepoints)))
    return text


def names_summary(files: int, persons: int, replicates: Any, timepoints: Any) -> str:
    """'120 files · 30 persons · repeat a/b · timepoints T0, T1' (counts only)."""
    parts = [tr("{files} files", files=files), tr("{n} persons", n=persons)]
    if replicates:
        parts.append(tr("repeat {letters}", letters="/".join(sorted(replicates))))
    if timepoints:
        parts.append(tr("timepoints {values}", values=", ".join(sorted(timepoints))))
    return " · ".join(parts)


def recognition_view(ctx: Ctx, on_saved: Callable[[], Any] | None = None) -> None:
    from breathlab.io.files import discover

    state = ctx.state
    if needs_project(ctx, sources=True):
        return
    config = state.config
    sources = {s.id: s for s in config.sources}
    work: dict[str, Any] = {"source": next(iter(sources)), "readings": None, "choice": 0}

    def current_rule() -> NameRule | None:
        readings = work["readings"] or []
        return readings[work["choice"]].rule if readings else None

    async def scan() -> None:
        source = sources[work["source"]]
        files = await asyncio.to_thread(discover, Path(source.root), source.include, source.exclude)
        work["paths"] = [f.relative for f in files]
        readings = await asyncio.to_thread(propose_names, work["paths"], source.reader)
        saved = source.names
        work["choice"] = 0
        if saved is not None:  # show the saved reading first, even if not the top guess
            rule = NameRule.from_config(saved)
            index = next((i for i, r in enumerate(readings) if r.rule == rule), None)
            if index is None:
                readings.insert(0, evaluate(rule, work["paths"]))
                index = 0
            work["choice"] = index
        work["readings"] = readings
        await refresh_result()

    async def refresh_result() -> None:
        rule = current_rule()
        if rule is None:
            work["result"] = None
        else:
            ids = [(rule.match(p) or {}).get("subject_id", "") for p in work["paths"]]
            work["case"] = id_case(i for i in ids if i)
            work["result"] = await asyncio.to_thread(
                preview, rule, work["paths"], work["case"], _group_of()
            )
        body.refresh()

    def _live() -> Any:
        return state.config or config  # current, after a save

    def _group_of() -> Callable[[str], str | None] | None:
        """The compared group of a file, as the analysis reads it (None: no folder
        comparison yet - duplicates are then counted per folder)."""
        from breathlab.metadata.measurements import compared_folders

        live = _live()
        scope = compared_folders(live)
        source = next((s for s in live.sources if s.id == work["source"]), None)
        if scope is None or source is None:
            return None
        root = Path(source.root).expanduser().resolve()

        def group_of(relative: str) -> str | None:
            path = (root / relative).resolve()
            refs = [r for r, fs in scope.items() if any(path.is_relative_to(f) for f in fs)]
            return "+".join(sorted(refs)) or None

        return group_of

    def keep_latest_saved() -> bool:
        return _live().resolve.duplicates == "keep_latest"

    def set_keep(value: bool, saved: bool) -> None:
        work["keep_latest"] = value
        if saved:  # the reading is saved already: the switch saves at once
            set_keep_latest(state, value)
            ctx.changed()
            ui.notify(tr("Saved"), type="positive")

    def choose(index: int) -> None:
        work["choice"] = index
        background_tasks.create(refresh_result())

    def save() -> None:
        rule = current_rule()
        if rule is None:
            return
        result: Preview = work["result"]
        try:
            apply_names(
                state,
                work["source"],
                rule,
                work.get("case"),
                keep_latest=work.get("keep_latest", True) if result.duplicates else None,
            )
        except ValueError as exc:
            ui.notify(str(exc), type="negative")
            return
        # proposed to the next project with files of this format (io/formats/usage.py)
        remember(sources[work["source"]].reader, names=rule.as_config(), id_case=work.get("case"))
        ctx.changed()
        ui.notify(tr("File names saved"), type="positive")
        if on_saved is not None:
            on_saved()
        body.refresh()

    @ui.refreshable
    def body() -> None:
        readings: list[Reading] | None = work["readings"]
        if readings is None:
            with ui.row().classes("items-center gap-2"):
                ui.spinner()
                ui.label(tr("Reading the file names ...")).classes("bl-help")
            return
        if not work["paths"]:
            theme.empty_state(
                "search_off",
                tr("No measurement files found"),
                tr("Check the data folder on the Project page."),
            )
            return
        if not readings:
            theme.empty_state(
                "help_outline",
                tr("No person ID found in the file names"),
                tr("Describe the file names yourself on the tab 'Name patterns'."),
                tr("Describe file names"),
                lambda: ui.navigate.to("/names"),
            )
            return
        reading = readings[work["choice"]]
        result: Preview = work["result"]
        live = _live()
        source = next(s for s in live.sources if s.id == work["source"])
        saved = source.names
        device_missing = (
            "device_id" in source.from_header and "{device_id}" not in live.measurement_id
        )
        is_saved = (
            saved is not None and NameRule.from_config(saved) == reading.rule and not device_missing
        )

        with theme.section(
            tr("What the file names say"),
            tr("Read from all {n} file names; please check", n=reading.files),
        ) as section:
            with section.status:
                theme.local_view_chip()
            theme.status_line(
                names_summary(
                    reading.files, result.subjects, reading.replicates, reading.timepoints
                ),
                "positive" if not result.unmatched else "warning",
            )
            others = [
                (i, r)
                for i, r in enumerate(readings)
                if r.matched >= reading.files / 2 and r.rule.subject_id != reading.rule.subject_id
            ][:2]
            if others:
                ui.label(tr("How should the names be read?")).classes("bl-label q-mt-sm")
                shown = [(work["choice"], reading), *others]
                shown.sort(key=lambda x: x[0])
                theme.OptionCards(
                    {
                        str(i): {
                            "label": reading_label(r),
                            "text": tr(
                                "{matched} of {files} files, {n} persons",
                                matched=r.matched,
                                files=r.files,
                                n=r.subjects,
                            ),
                            "recommended": i == 0,
                        }
                        for i, r in shown
                    },
                    value=str(work["choice"]),
                    on_change=lambda e: choose(int(e.value)),
                )
            else:
                ui.label(reading_label(reading)).classes("font-medium")
            _table(result)

        _attention(result, reading, is_saved, scoped=_group_of() is not None)

        with theme.footer():
            theme.action(
                tr("Describe file names myself"),
                lambda: ui.navigate.to("/names"),
                kind="quiet",
            )
            if is_saved:
                theme.status_chip(tr("Saved"))
            else:
                theme.action(tr("Use this reading"), save, kind="primary", icon="check")

    def _table(result: Preview) -> None:
        rows = [
            {
                "_k": i,
                "file": marked_name(Path(r["file"]).name, r["spans"]),
                "folder": str(Path(r["file"]).parent) if "/" in r["file"] else "",
                "subject_id": r["subject_id"],
                "replicate": r["replicate"] or "-",
                "timepoint": r["timepoint"] or "-",
            }
            for i, r in enumerate(result.rows[:_MAX_ROWS])
        ]
        columns = [
            ("file", tr("File name")),
            ("subject_id", tr("Person ID")),
            ("replicate", tr("Repeat")),
            ("timepoint", tr("Timepoint")),
        ]
        if any(r["folder"] for r in rows):
            columns.insert(1, ("folder", tr("Folder")))
        table = theme.data_table(
            rows, columns, row_key="_k", mono=["file", "subject_id"], max_height="24rem"
        )
        table.add_slot(
            "body-cell-file",
            '<q-td :props="props"><span class="bl-mono" v-html="props.value"></span></q-td>',
        )
        if len(result.rows) > _MAX_ROWS:
            ui.label(tr("First {n} files shown", n=_MAX_ROWS)).classes("bl-help")

    def _names_list(names: list[str]) -> None:
        for name in names[:_MAX_LIST]:
            ui.label(name).classes("bl-mono bl-help")
        if len(names) > _MAX_LIST:
            ui.label(tr("... and {n} more", n=len(names) - _MAX_LIST)).classes("bl-help")

    def _attention(result: Preview, reading: Reading, saved: bool, scoped: bool) -> None:
        items = bool(
            result.unmatched or result.single_replicate or result.variants or result.duplicates
        )
        if not items:
            return
        with theme.section(
            tr("Please check"),
            tr("Nothing here stops the analysis; each point is listed in the report"),
        ):
            if result.unmatched:
                with ui.expansion(
                    tr(
                        "{n} file(s) without a recognisable person ID - not used",
                        n=len(result.unmatched),
                    ),
                    icon="help_outline",
                ).classes("w-full"):
                    _names_list(result.unmatched)
                    ui.label(
                        tr(
                            "If these files belong to the study, describe their names on the "
                            "tab 'Name patterns'."
                        )
                    ).classes("bl-help")
            if result.variants:
                with ui.expansion(
                    tr(
                        "{n} ID(s) written in different ways (e.g. P_001 and P001)",
                        n=len(result.variants),
                    ),
                    icon="spellcheck",
                ).classes("w-full"):
                    _names_list([" = ".join(v) for v in result.variants])
                    ui.label(
                        tr(
                            "They count as different persons. If they are the same person, "
                            "correct the file names."
                        )
                    ).classes("bl-help")
            if result.single_replicate:
                with ui.expansion(
                    tr(
                        "{n} person(s) with only one repeat letter",
                        n=len(result.single_replicate),
                    ),
                    icon="looks_one",
                ).classes("w-full"):
                    _names_list(result.single_replicate)
                    ui.label(tr("Allowed; these persons simply have fewer measurements.")).classes(
                        "bl-help"
                    )
            if result.duplicates:
                with ui.expansion(
                    tr(
                        "{n} measurement(s) recorded more than once in a compared group "
                        "(same ID, repeat and timepoint)",
                        n=len(result.duplicates),
                    )
                    if scoped
                    else tr(
                        "{n} measurement(s) recorded more than once in the same folder "
                        "(same ID, repeat and timepoint)",
                        n=len(result.duplicates),
                    ),
                    icon="content_copy",
                ).classes("w-full"):
                    _names_list([f"{k} ({n}x)" for k, n in result.duplicates])
                ui.switch(
                    tr("Keep the latest recording of each (the others are listed in the report)"),
                    value=keep_latest_saved() if saved else work.get("keep_latest", True),
                    on_change=lambda e: set_keep(bool(e.value), saved),
                )
                ui.label(
                    tr(
                        "Identical copies are always reduced to one. This switch is about "
                        "real repeat recordings. Off: the analysis stops and asks, because "
                        "two files for the same measurement would otherwise be counted "
                        "twice. Only the folders you compare are checked."
                    )
                ).classes("bl-help")

    with ui.column().classes("w-full gap-6"):
        if len(sources) > 1:

            def set_source(e: Any) -> None:
                work.update(source=e.value, readings=None)
                body.refresh()
                background_tasks.create(scan())

            theme.select_field(
                tr("Source"), list(sources), work["source"], on_change=set_source
            ).classes("bl-w-m")
        body()
    ui.timer(0.05, scan, once=True)
