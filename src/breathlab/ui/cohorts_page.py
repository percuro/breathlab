"""Cohorts page: label tables, cohort rules and contrasts as forms (YAML only as 'advanced').

Shown as the second tab of the Question stage; the folder comparison is the first tab.
Layout rules: docs/UI_GUIDELINES.md (sections, lists with summary lines, row editors with
column headers once, at most two disclosure levels, one primary action).
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from nicegui import ui

from breathlab.cohort.assign import contrast_text
from breathlab.config.models import TableConfig
from breathlab.i18n import tr
from breathlab.metadata.shapes import top_shapes
from breathlab.planning.comparison import (
    _NOT_COHORTS,
    COMPARE,
    PROBLEMS,
    apply_folder_comparison,
    folder_groups,
)
from breathlab.planning.folders import name_patterns
from breathlab.ui import theme
from breathlab.ui.app import Ctx
from breathlab.ui.texts import T
from breathlab.ui.widgets import pairs_editor, path_input, snake


def _table_columns(table: TableConfig) -> tuple[list[str], dict[str, list[str]]]:
    """Columns of a label table and the distinct values per column (for dropdowns)."""
    from breathlab.metadata.tables import read_raw

    try:
        frame = read_raw(table)
    except Exception:
        return [], {}
    frame.columns = [str(c).strip() for c in frame.columns]
    values = {
        c: sorted(frame[c].dropna().astype(str).str.strip().unique().tolist())[:200]
        for c in frame.columns
    }
    return list(frame.columns), values


def _field_values(ctx: Ctx, question: str) -> dict[str, list[str]]:
    """Known values of the fields usable in this question's rules."""
    config = ctx.state.config
    out: dict[str, list[str]] = {}
    for table in config.tables if config else []:
        _, values = _table_columns(table)
        mapped = dict(table.covariates)
        if table.question == question:
            mapped.update(table.labels)
        for field, column in mapped.items():
            out.setdefault(field, [])
            out[field] = sorted(set(out[field]) | set(values.get(column, [])))
    from breathlab.metadata.fields import build_registry

    for field in build_registry(config.fields if config else None):
        out.setdefault(field, [])
    for field, values in ctx.cache.get("field_values", {}).items():
        out[field] = sorted(set(out.get(field, [])) | set(values))
    return out


def measurement_values(config: Any) -> dict[str, list[str]]:
    """Distinct values of every metadata field over all measurement files."""
    from breathlab.metadata import build_measurements

    m = build_measurements(config, hash_files=False)
    skip = {"measurement_id", "path", "file", "sha256", "size", "layout", "reader", "source"}
    out = {}
    for column in m.table.columns:
        if column in skip:
            continue
        values = m.table[column].dropna().astype(str).unique().tolist()
        if 0 < len(values) <= 200:
            out[column] = sorted(values)
    return out


def write_manual_cohort(
    path: Path, measurement_id: str, question: str, cohort: str, reason: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["measurement_id", "question", "cohort", "reason"]
    frame = (
        pd.read_csv(path, dtype=str, keep_default_na=False)
        if path.is_file()
        else pd.DataFrame(columns=columns)
    )
    frame = frame[~((frame["measurement_id"] == measurement_id) & (frame["question"] == question))]
    frame = pd.concat(
        [frame, pd.DataFrame([[measurement_id, question, cohort, reason]], columns=columns)]
    )
    frame.to_csv(path, index=False)


def group_diagnostics(config: Any, m: Any) -> list[str]:
    """Per folder group: files found, files used, why the others are not used; and
    subject IDs shared between the groups (counts only)."""
    spec = config.cohorts.get(COMPARE)
    if spec is None:
        return []
    roots = {s.id: Path(s.root).expanduser().resolve() for s in config.sources}
    files = m.files.copy()
    files["abs"] = [
        (roots[s] / f).resolve() for s, f in zip(files["source"], files["file"], strict=True)
    ]
    paths_of = (
        m.table.assign(abs=[Path(str(p)).resolve() for p in m.table["path"]])
        if len(m.table)
        else m.table
    )
    lines, subjects = [], {}
    for name, rule in spec.rules.items():
        folders = [Path(f).expanduser().resolve() for f in rule.folders]
        outside = [
            f
            for f in folders
            if not any(f.is_relative_to(r) or r.is_relative_to(f) for r in roots.values())
        ]
        if outside:
            lines.append(
                tr(
                    "{name}: {n} chosen folder(s) lie outside the data folder of the source - files there are not read",
                    name=name,
                    n=len(outside),
                )
            )
        in_group = files[
            files["abs"].map(lambda p, fs=folders: any(p.is_relative_to(f) for f in fs))
        ]
        used = int((in_group["status"] == "included").sum())
        reasons = in_group.loc[in_group["status"] != "included", "reason"].value_counts().to_dict()
        text = tr(
            "{name}: {n} measurement files in the chosen folder(s), {used} used",
            name=name,
            n=len(in_group),
            used=used,
        )
        if reasons:
            text += tr(
                "; not used: {reasons}",
                reasons=", ".join(f"{r} ({n})" for r, n in reasons.items()),
            )
        if len(in_group) == 0:
            text += tr(" - no file with the expected type/name pattern was found there")
        lines.append(text)
        unmatched = in_group.loc[in_group["reason"] == "no layout matched", "file"]
        for shape, count in top_shapes(unmatched, 3):
            lines.append(
                tr(
                    "    unrecognised file names look like: {shape} ({count})  [digits shown as 9, letters as a/A]",
                    shape=shape,
                    count=count,
                )
            )
        if len(paths_of):
            mask = paths_of["abs"].map(lambda p, fs=folders: any(p.is_relative_to(f) for f in fs))
            subjects[name] = set(paths_of.loc[mask, "subject_id"].astype(str))
    names = list(subjects)
    if len(names) >= 2:
        shared = subjects[names[0]] & subjects[names[1]]
        if shared:
            lines.append(
                tr(
                    "{n} subject ID(s) occur in both groups: if the numbering restarts in "
                    "each folder, these are different people with the same ID",
                    n=len(shared),
                )
            )
    return lines


# --- private layout helpers -------------------------------------------------------------
# Row-editor grid and list items of this page (their CSS lives in theme.CSS).
TABLE_PATTERNS = ("*.csv", "*.tsv", "*.txt", "*.xlsx", "*.xlsm")


def _rows(columns: str) -> ui.element:
    """Grid of a row editor; ``columns`` is the grid template (one entry per column)."""
    return ui.element("div").classes("bl-cp-rows").style(f"--bl-cols: {columns}")


def _heads(*labels: str) -> None:
    """Column headers of a row editor, shown once above the rows."""
    for label in labels:
        ui.label(label).classes("bl-cp-head")


def _aria(element: Any, label: str) -> Any:
    """Row controls carry no visible label; the column header is their accessible name."""
    return element.props(f'aria-label="{label}"').classes("w-full")


def _item(open_: bool, on_toggle: Callable[[Any], Any] | None = None) -> tuple[Any, Any]:
    """A list item (expansion) whose header the caller fills (title, summary, status)."""
    exp = ui.expansion(value=open_, on_value_change=on_toggle).classes("bl-cp-item")
    return exp, exp.add_slot("header")


def _item_header(title: str, summary: str) -> tuple[ui.label, ui.label]:
    with ui.column().classes("gap-0 min-w-0 grow"):
        head = ui.label(title).classes("font-medium bl-ellipsis")
        sub = ui.label(summary).classes("bl-help bl-ellipsis")
    return head, sub


def _stop(button: ui.button) -> ui.button:
    """Keep a click on a header action from toggling the expansion."""
    button.on("click.stop", lambda _e: None)
    return button


def _more(title: str) -> Any:
    """The 'More options' disclosure at the end of a section (second and last level)."""
    return ui.expansion(title).props("dense switch-toggle-side").classes("bl-cp-more w-full")


def _problems(state: Any, prefix: str) -> list[Any]:
    return [p for p in state.problems if str(p.path).startswith(prefix)]


def _path_field(
    label: str,
    value: str,
    *,
    help: str = "",
    span: bool = True,
    on_change: Callable[[str], Any] | None = None,
) -> ui.input:
    """Path picker with the label above (widgets.path_input inside a theme field)."""
    with theme.field(label, help, span=span) as uid:
        control = path_input(
            "", value, folders_only=False, patterns=TABLE_PATTERNS, on_change=on_change
        )
        control.props(f"for={uid}").classes("bl-mono")
    return control


async def _assigned(config: Any, area: Any) -> tuple[Any, Any]:
    """Read the measurement files and assign the cohorts (in a thread); ``area`` is
    cleared and shows a spinner meanwhile."""
    from breathlab.cohort import assign_cohorts
    from breathlab.metadata import build_measurements

    def run() -> tuple[Any, Any]:
        m = build_measurements(config, hash_files=False)
        return m, assign_cohorts(m, config)

    area.clear()
    with area:
        spinner = ui.spinner()
    try:
        return await asyncio.to_thread(run)
    finally:
        if not spinner.is_deleted:  # the area may have been redrawn meanwhile
            spinner.delete()


def _rule_summary(conditions: list[list[Any]]) -> str:
    parts = [f"{f} = {', '.join(map(str, v))}" for f, v in conditions if f and v]
    return "  ·  ".join(parts) or tr("No condition yet")


def _size_text(size: dict[str, int] | None) -> str:
    if not size:
        return ""
    return tr(
        "{measurements} measurements, {subjects} subjects",
        measurements=size["measurements"],
        subjects=size["subjects"],
    )


def _roles() -> dict[str, str]:
    return {
        "headline": tr("Headline"),
        "negative_control": tr("Negative control"),
        "descriptive": tr("Descriptive"),
    }


def _designs() -> dict[str, str]:
    return {
        "independent": tr("Independent"),
        "paired": tr("Paired"),
        "repeated": tr("Repeated"),
        "crossover": tr("Crossover"),
    }


OUTCOME_KEYS = {
    "binary": ("case", "control"),
    "multiclass": ("classes",),
    "continuous": ("value", "members"),
}
DESIGNS_OF = {  # dev log M15 part A: which designs an outcome allows
    "binary": ("independent", "paired", "repeated", "crossover"),
    "multiclass": ("independent", "repeated", "crossover"),
    "continuous": ("independent", "repeated"),
}
ORDER_KEY = {"repeated": "time", "crossover": "period"}


def _field_names(state: Any) -> list[str]:
    """Fields a comparison can use as value or order: measurement fields, covariates and
    labels of the label tables."""
    config = state.loaded.config if state.loaded is not None else None
    if config is None:
        return ["timepoint"]
    names = set(config.fields)
    for table in config.tables:
        names |= set(table.covariates) | set(table.labels)
    return sorted(names | {"timepoint"})


def clean_contrast(row: dict[str, Any]) -> dict[str, Any]:
    """One comparison as written to the config: empty values, the defaults and the keys
    of other outcomes or designs dropped; a design the outcome does not allow falls back
    to independent."""
    outcome = row.get("outcome") or "binary"
    design = row.get("design") or "independent"
    if design not in DESIGNS_OF[outcome]:
        design = "independent"
    other = {k for o, keys in OUTCOME_KEYS.items() if o != outcome for k in keys}
    order = ORDER_KEY.get(design)
    item = {
        k: v
        for k, v in row.items()
        if v not in (None, "", [], {}) and k not in other and k not in ("time", "period")
    }
    item["design"] = design
    if order and row.get(order) not in (None, "", "timepoint"):
        item[order] = row[order]
    for key, default in (("outcome", "binary"), ("design", "independent"), ("role", "descriptive")):
        if item.get(key) == default:
            item.pop(key)
    return item


def classes_of(refs: list[str]) -> dict[str, list[str]]:
    """Several classes from chosen cohorts: one class per cohort, named after it (the
    question is added when two questions have a cohort of the same name)."""
    names = [r.partition(".")[2] for r in refs]
    return {
        (n if names.count(n) == 1 else r.replace(".", "_")): [r]
        for r, n in zip(refs, names, strict=True)
    }


def _outcomes() -> dict[str, str]:
    return {
        "binary": tr("Two groups"),
        "multiclass": tr("Several classes"),
        "continuous": tr("Continuous value"),
    }


# --- folder comparison (guided tab) -----------------------------------------------------
def folder_comparison_widget(
    ctx: Ctx,
    on_created: Callable[[dict[str, Any]], Any] | None = None,
    proposal: list[dict[str, Any]] | None = None,
) -> None:
    """Groups of folders -> cohorts + contrast, with sizes and explanations.
    ``proposal``: groups proposed from the subfolders (shown, saved only on confirm)."""
    state = ctx.state

    async def show_sizes(target: Any) -> dict[str, Any]:
        if state.loaded is None:
            return {}
        config = state.loaded.config
        m, result = await _assigned(config, target)
        info = result.summary()["questions"].get(COMPARE, {})
        if target.is_deleted:  # redrawn while the files were read (nicegui #3028)
            return info
        with target:
            for name, sizes in info.get("cohorts", {}).items():
                theme.status_line(
                    tr(
                        "{name}: {measurements} measurements from {subjects} subjects",
                        name=name,
                        measurements=sizes["measurements"],
                        subjects=sizes["subjects"],
                    ),
                    "positive",
                )
            unused = info.get("status", {}).get("unassigned", 0)
            if unused:
                ui.label(tr("{n} measurements are in neither group (not used)", n=unused)).classes(
                    "bl-help"
                )
            for line in group_diagnostics(config, m):
                ui.label(line.strip()).classes("bl-help")
            for issue in result.errors.itertuples():
                theme.status_line(f"{issue.kind}: {issue.message}", "negative")
        return info

    from breathlab.ui.widgets import pick_path

    config = state.config
    data_root = Path(config.sources[0].root) if config and config.sources else Path.home()
    patterns = (
        tuple(name_patterns(config.sources[0].include)) if config and config.sources else ("*",)
    )
    groups = (
        folder_groups(state)
        or copy.deepcopy(proposal or [])
        or [
            {"name": "A", "folders": []},
            {"name": "B", "folders": []},
        ]
    )

    def shown(folder: str) -> str:
        try:
            return str(Path(folder).relative_to(data_root))
        except ValueError:
            return folder

    with theme.section(
        tr("Compare folders"),
        tr(
            "Every measurement file in a chosen folder, or below it, belongs to that group; "
            "the first group is compared with the second"
        ),
    ):
        box = ui.column().classes("w-full gap-3")

        def render() -> None:
            box.clear()
            with box:
                with theme.form_grid(2):
                    for index, group in enumerate(groups):
                        role = (
                            tr("Case group")
                            if index == 0
                            else tr("Control group")
                            if index == 1
                            else tr("Not compared")
                        )
                        with ui.column().classes("bl-cp-group gap-3"):
                            with ui.row().classes("w-full items-center justify-between no-wrap"):
                                ui.label(role).classes("bl-chip")
                                if len(groups) > 2:
                                    theme.icon_button(
                                        "delete",
                                        tr("Remove group"),
                                        lambda i=index: (groups.pop(i), render()),
                                        danger=True,
                                    )
                            theme.text_field(
                                tr("Group name"),
                                group["name"],
                                on_change=lambda e, g=group: g.update(name=e.value),
                            )
                            with ui.column().classes("w-full gap-1"):
                                ui.label(tr("Folders")).classes("bl-label")
                                if not group["folders"]:
                                    ui.label(tr("No folder chosen yet")).classes("bl-help")
                                for folder in group["folders"]:
                                    with ui.row().classes(
                                        "bl-cp-folder items-center no-wrap gap-2"
                                    ):
                                        ui.icon("folder", size="xs").classes("bl-muted")
                                        ui.label(shown(folder)).classes(
                                            "bl-mono bl-ellipsis grow"
                                        ).tooltip(folder)
                                        theme.icon_button(
                                            "close",
                                            tr("Remove folder"),
                                            lambda g=group, f=folder: (
                                                g["folders"].remove(f),
                                                render(),
                                            ),
                                            danger=True,
                                        )

                            async def add_folder(g: dict[str, Any] = group) -> None:
                                chosen = await pick_path(
                                    data_root,
                                    folders_only=True,
                                    patterns=patterns,
                                    title=tr("Folder for group {name}", name=g["name"]),
                                )
                                if chosen is not None and str(chosen) not in g["folders"]:
                                    g["folders"].append(str(chosen))
                                    render()

                            theme.action(tr("Add folder"), add_folder, kind="secondary", icon="add")
                theme.action(
                    tr("Add group"),
                    lambda: (
                        groups.append({"name": chr(ord("A") + len(groups)), "folders": []}),
                        render(),
                    ),
                    kind="quiet",
                    icon="add",
                )

        render()
        scoped = bool(
            config
            and config.sources
            and all(src.subject_scope == "folder" for src in config.sources)
        )

        def set_scope(e: Any) -> None:
            for src in config.sources if config else []:
                state.upsert_item(
                    "sources", src.id, {"subject_scope": "folder" if e.value else None}
                )
            ctx.changed()

        with ui.column().classes("w-full gap-1"):
            ui.switch(tr("Subject IDs restart in every folder"), value=scoped, on_change=set_scope)
            ui.label(
                tr(
                    "The same number in two folders then means two different people. Leave this "
                    "off if the same people were measured in several folders (the comparison is "
                    "then paired)."
                )
            ).classes("bl-help")
        result = ui.column().classes("w-full gap-1")

        async def create() -> None:
            try:
                contrast = apply_folder_comparison(state, groups)
            except ValueError as exc:
                ui.notify(tr(str(exc)) if str(exc) in PROBLEMS else str(exc), type="warning")
                return
            ctx.changed()
            ui.notify(tr("comparison '{name}' set up", name=contrast), type="positive")
            summary = await show_sizes(result)
            if on_created is not None:
                on_created(summary)

        with theme.footer():
            theme.action(tr("Create comparison"), create, kind="primary", icon="check")


# --- expert tab: tables, cohorts, comparisons -------------------------------------------
def cohorts_page(ctx: Ctx) -> None:
    state = ctx.state
    size_labels: dict[str, ui.label] = {}  # "question.cohort" -> size label (after Check)

    theme.intro(
        tr(
            "Label tables link subjects to labels, cohorts are rules over fields, and "
            "comparisons set a case group against a control group."
        )
    )
    theme.section_nav(
        [
            ("tables", tr("1 Label tables")),
            ("cohorts", tr("2 Cohorts")),
            ("comparisons", tr("3 Comparisons")),
        ]
    )

    @ui.refreshable
    def status() -> None:
        theme.status_strip(
            [
                p
                for p in state.problems
                if str(p.path).startswith(("tables", "cohorts", "contrasts", "unassigned"))
            ]
        )

    # --- 1 label tables ------------------------------------------------------------------
    def add_table_dialog() -> Any:
        new = {"question": "", "path": ""}
        with ui.dialog() as dialog, theme.dialog_card(tr("Add label table")):
            theme.text_field(
                tr("Question id"),
                help=tr("Short name of the research question, e.g. q01"),
                mono=True,
                on_change=lambda e: new.update(question=e.value),
            )
            _path_field(
                tr("Table file"),
                "",
                help=tr("CSV or Excel file with one row per subject"),
                on_change=lambda v: new.update(path=v),
            )

            def add() -> None:
                if not new["question"] or not new["path"]:
                    ui.notify(tr("question id and file needed"), type="warning")
                    return
                state.upsert_item(
                    "tables",
                    new["question"],
                    {"path": new["path"], "key": {"subject_id": "ID"}},
                    key="question",
                )
                dialog.close()
                refresh()

            with theme.footer():
                theme.action(tr("Cancel"), dialog.close, kind="quiet")
                theme.action(tr("Add table"), add, kind="primary")
        return dialog

    @ui.refreshable
    def tables_section() -> None:
        config = state.config
        tables = list(config.tables) if config else []
        with theme.section(
            tr("1 Label tables"),
            tr(
                "One table per research question; it links the subject IDs to labels and covariates"
            ),
            anchor="tables",
        ) as sec:
            with sec.status:
                theme.problem_chip(_problems(state, "tables"))
            pending = theme.Pending(sec.status)
            holders: dict[str, dict[str, Any]] = {}
            dirty: set[str] = set()
            dialog = add_table_dialog()
            if not tables:
                theme.empty_state(
                    "table_chart",
                    tr("No label tables yet"),
                    tr(
                        "Add one when diagnoses or other labels come from a table rather than "
                        "from folder names."
                    ),
                    tr("Add label table"),
                    dialog.open,
                )
            for index, table in enumerate(tables):
                columns, _ = _table_columns(table)
                holder: dict[str, Any] = {
                    "path": str(table.path),
                    "key": table.key.get("subject_id"),
                    "covariates": list(table.covariates.items()),
                    "labels": list(table.labels.items()),
                    "delimiter": table.delimiter,
                    "decimal": table.decimal,
                }
                holders[table.question] = holder

                def edit(
                    patch: dict[str, Any], q: str = table.question, h: dict[str, Any] = holder
                ) -> None:
                    h.update(patch)
                    dirty.add(q)
                    pending.mark()

                summary = "  ·  ".join(
                    [
                        *(
                            [tr("ID column {column}", column=holder["key"])]
                            if holder["key"]
                            else []
                        ),
                        tr("{n} label(s)", n=len(holder["labels"])),
                        tr("{n} covariate(s)", n=len(holder["covariates"])),
                    ]
                )
                exp, header = _item(index == 0 or not columns)
                with header, ui.row().classes("w-full items-center no-wrap gap-3"):
                    _item_header(
                        tr(
                            "question {question}: {file}",
                            question=table.question,
                            file=table.path.name,
                        ),
                        summary,
                    )
                    if not columns:
                        theme.status_chip(tr("Cannot be read"), "warning")
                    _stop(
                        theme.icon_button(
                            "delete",
                            tr("Remove table"),
                            lambda q=table.question: theme.confirm(
                                tr("Remove the label table of question {question}?", question=q),
                                "",
                                tr("Remove table"),
                                lambda: (
                                    state.remove_item("tables", q, key="question"),
                                    refresh(),
                                ),
                            ),
                            danger=True,
                        )
                    )
                with exp, ui.column().classes("w-full gap-4"):
                    with theme.form_grid(3):
                        _path_field(
                            tr("Table file"),
                            holder["path"],
                            help=tr("CSV or Excel file with one row per subject"),
                            on_change=lambda v, e=edit: e({"path": v}),
                        )
                        theme.select_field(
                            tr("ID column"),
                            columns or [holder["key"] or ""],
                            holder["key"],
                            help=tr("Must match the ID in the file names"),
                            with_input=True,
                            on_change=lambda ev, e=edit: e({"key": ev.value}),
                        )
                        theme.text_field(
                            tr("Delimiter"),
                            table.delimiter or "",
                            help=tr("Empty: detected automatically"),
                            on_change=lambda ev, e=edit: e({"delimiter": ev.value or None}),
                        )
                        theme.select_field(
                            tr("Decimal mark"),
                            {".": tr("Point"), ",": tr("Comma")},
                            table.decimal,
                            on_change=lambda ev, e=edit: e({"decimal": ev.value}),
                        )
                    if not columns:
                        theme.status_line(
                            tr("The file cannot be read yet - check path, delimiter, decimal."),
                            "warning",
                        )
                    for key, title, help_text in (
                        (
                            "covariates",
                            tr("Covariates"),
                            tr("Subject level, e.g. age or sex; merged across all tables"),
                        ),
                        (
                            "labels",
                            tr("Labels"),
                            tr("Only for this question, e.g. the diagnosis"),
                        ),
                    ):
                        with ui.column().classes("w-full gap-2"):
                            with ui.column().classes("gap-0"):
                                ui.label(title).classes("bl-h3")
                                ui.label(help_text).classes("bl-help")
                            pairs_editor(
                                holder[key],
                                left_label=tr("Field name"),
                                right_label=tr("Table column"),
                                right_options=columns or None,
                                on_change=lambda pairs, e=edit, k=key: e({k: pairs}),
                                suggest=snake,
                            )
            if tables:
                theme.action(tr("Add label table"), dialog.open, kind="quiet", icon="add")

            def apply() -> None:
                for q in sorted(dirty):
                    h = holders[q]
                    state.upsert_item(
                        "tables",
                        q,
                        {
                            "path": h["path"],
                            "key": {"subject_id": h["key"]} if h["key"] else None,
                            "covariates": dict(h["covariates"]) or None,
                            "labels": dict(h["labels"]) or None,
                            "delimiter": h["delimiter"] or None,
                            "decimal": h["decimal"] if h["decimal"] != "." else None,
                        },
                        key="question",
                    )
                refresh()

            pending.footer(tr("Apply tables"), apply)

    # --- 2 cohorts -----------------------------------------------------------------------
    def add_question_dialog() -> Any:
        new = {"question": ""}
        with ui.dialog() as dialog, theme.dialog_card(tr("Add question without table")):
            ui.label(
                tr(
                    "Cohorts from folder or file names, e.g. AS against BS, or bag types. Folder "
                    "names become fields on the Files page ('Use folder names as fields')."
                )
            ).classes("bl-help")
            theme.text_field(
                tr("Question id"),
                help=tr("Short name, e.g. folders"),
                mono=True,
                on_change=lambda e: new.update(question=e.value),
            )

            def add() -> None:
                if not new["question"]:
                    return
                data = dict(state.raw.get("cohorts", {}) or {})
                data[new["question"]] = {"members": "all", "cohort1": {"where": {}}}
                state.set_value("cohorts", data)
                dialog.close()
                refresh()

            with theme.footer():
                theme.action(tr("Cancel"), dialog.close, kind="quiet")
                theme.action(tr("Add question"), add, kind="primary")
        return dialog

    async def load_values() -> None:
        if state.loaded is None:
            return
        ui.notify(tr("reading the file names ..."))
        ctx.cache["field_values"] = await asyncio.to_thread(measurement_values, state.loaded.config)
        ui.notify(
            tr("values of {n} fields loaded", n=len(ctx.cache["field_values"])),
            type="positive",
        )
        cohorts_section.refresh()

    @ui.refreshable
    def cohorts_section() -> None:
        config = state.config
        raw = state.raw.get("cohorts", {}) or {}
        questions = list(
            dict.fromkeys([*(t.question for t in config.tables), *raw]) if config else raw
        )
        sizes: dict[str, dict[str, int]] = ctx.cache.get("cohort_sizes", {})
        size_labels.clear()
        with theme.section(
            tr("2 Cohorts"),
            tr("Cohorts per question: groups of measurements, defined by rules over fields"),
            anchor="cohorts",
        ) as sec:
            with sec.status:
                theme.problem_chip(_problems(state, "cohorts"))
            with sec.actions:
                theme.action(tr("Load values"), load_values, kind="quiet", icon="download").tooltip(
                    tr(
                        "Reads the field values from the file names, so they can be picked in "
                        "the rules"
                    )
                )
            pending = theme.Pending(sec.status)
            drafts: dict[str, tuple[dict[str, Any], str]] = {}
            dirty: set[str] = set()
            dialog = add_question_dialog()
            if not questions:
                theme.empty_state(
                    "groups",
                    tr("No cohorts yet"),
                    tr(
                        "Add a label table above, or a question without table for cohorts "
                        "from folder or file names."
                    ),
                    tr("Add question"),
                    dialog.open,
                )
            for question in questions:
                spec = copy.deepcopy(raw.get(question, {}))
                members = spec.pop("members", "table")
                unassigned = spec.pop("unassigned", None)
                auto = spec.get("auto_from")
                rules = spec.get(
                    "rules",
                    {k: v for k, v in spec.items() if k not in ("auto_from", "rename", "drop")},
                )
                values = _field_values(ctx, question)
                draft: dict[str, Any] = {
                    "unassigned": unassigned,
                    "mode": "auto" if auto else "rules",
                    "auto_from": auto,
                    "drop": list(spec.get("drop", [])),
                    "rules": [
                        [
                            name,
                            [
                                [f, v if isinstance(v, list) else [v]]
                                for f, v in (rule.get("where") or {}).items()
                            ],
                        ]
                        for name, rule in rules.items()
                    ],
                    "open": set(),
                }
                drafts[question] = (draft, members)

                def mark(q: str = question) -> None:
                    dirty.add(q)
                    pending.mark()

                with ui.column().classes("bl-cp-block gap-3"):
                    with ui.row().classes("w-full items-center justify-between no-wrap gap-3"):
                        with ui.column().classes("gap-0 min-w-0"):
                            ui.label(tr("Question {question}", question=question)).classes("bl-h3")
                            if members == "all":
                                ui.label(
                                    tr(
                                        "Measurements outside these cohorts are not used in this comparison."
                                    )
                                ).classes("bl-help")
                        slot: dict[str, Any] = {}
                        with ui.row().classes("items-center gap-2 no-wrap"):
                            theme.segmented(
                                {
                                    "rules": tr("Cohorts by rules"),
                                    "auto": tr("One cohort per value"),
                                },
                                draft["mode"],
                                lambda e, d=draft, b=slot, v=values, q=question, mk=mark: (
                                    d.update(mode=e.value),
                                    mk(),
                                    render_question(q, d, b["body"], v, mk, sizes),
                                ),
                            )
                            theme.icon_button(
                                "delete",
                                tr("Remove cohorts of this question"),
                                lambda q=question: theme.confirm(
                                    tr("Remove all cohorts of question {question}?", question=q),
                                    "",
                                    tr("Remove cohorts"),
                                    lambda: (
                                        state.set_value(
                                            "cohorts",
                                            {
                                                k: v
                                                for k, v in (state.raw.get("cohorts") or {}).items()
                                                if k != q
                                            },
                                        ),
                                        refresh(),
                                    ),
                                ),
                                danger=True,
                            )
                    slot["body"] = ui.column().classes("w-full gap-2")
                    render_question(question, draft, slot["body"], values, mark, sizes)
            if questions:
                theme.action(tr("Add question"), dialog.open, kind="quiet", icon="add")
            with _more(tr("More options")), theme.form_grid(2):
                theme.select_field(
                    tr("Table members that match no cohort"),
                    {"error": tr("Stop the run"), "exclude": tr("Exclude them (reported)")},
                    state.raw.get("unassigned", "error"),
                    help=tr("Applies to every question with a label table"),
                    on_change=lambda e: (
                        state.set_value("unassigned", None if e.value == "error" else e.value),
                        ctx.changed(),
                    ),
                )

            def apply() -> None:
                data = dict(state.raw.get("cohorts", {}) or {})
                for q in sorted(dirty):
                    d, m = drafts[q]
                    entry: dict[str, Any] = {} if m == "table" else {"members": m}
                    if d.get("unassigned"):
                        entry["unassigned"] = d["unassigned"]
                    if d["mode"] == "auto":
                        if not d["auto_from"]:
                            ui.notify(tr("choose a field"), type="warning")
                            return
                        entry["auto_from"] = d["auto_from"]
                        if d["drop"]:
                            entry["drop"] = d["drop"]
                    else:
                        for name, conditions in d["rules"]:
                            where = {
                                f: (v[0] if len(v) == 1 else v) for f, v in conditions if f and v
                            }
                            if name and where:
                                entry[name] = {"where": where}
                    data[q] = entry
                state.set_value("cohorts", data)
                ctx.cache.pop("cohort_sizes", None)
                refresh()

            pending.footer(tr("Apply cohorts"), apply)

    def render_question(
        q: str,
        d: dict[str, Any],
        box: Any,
        vals: dict[str, list[str]],
        mark: Callable[[], None],
        sizes: dict[str, dict[str, int]],
    ) -> None:
        """The cohorts of one question: a field (one cohort per value) or a rule list."""

        def again() -> None:
            render_question(q, d, box, vals, mark, sizes)

        box.clear()
        with box:
            if d["mode"] == "auto":
                with theme.form_grid(2):
                    drop: dict[str, Any] = {}

                    def set_field(e: Any) -> None:
                        d["auto_from"] = e.value
                        drop["el"].set_options(
                            sorted(set(vals.get(e.value or "", [])) | set(d["drop"]))
                        )
                        mark()

                    theme.select_field(
                        tr("Field"),
                        sorted(vals),
                        d["auto_from"],
                        help=tr("Every value of this field becomes one cohort"),
                        with_input=True,
                        on_change=set_field,
                    )
                    drop["el"] = theme.select_field(
                        tr("Values that form no cohort"),
                        sorted(set(vals.get(d["auto_from"] or "", [])) | set(d["drop"])),
                        list(d["drop"]),
                        optional=True,
                        multiple=True,
                        with_input=True,
                        new_value_mode="add-unique",
                        on_change=lambda e: (d.update(drop=list(e.value or [])), mark()),
                    )
                return
            for ci, (name, conditions) in enumerate(d["rules"]):
                exp, header = _item(
                    ci in d["open"],
                    lambda e, i=ci: d["open"].add(i) if e.value else d["open"].discard(i),
                )
                with header, ui.row().classes("w-full items-center no-wrap gap-3"):
                    title, summary = _item_header(name or "-", _rule_summary(conditions))
                    summary.classes("bl-mono")
                    size_labels[f"{q}.{name}"] = ui.label(
                        _size_text(sizes.get(f"{q}.{name}"))
                    ).classes("bl-help")
                    _stop(
                        theme.icon_button(
                            "delete",
                            tr("Remove cohort"),
                            lambda i=ci: (
                                d["rules"].pop(i),
                                d["open"].clear(),
                                mark(),
                                again(),
                            ),
                            danger=True,
                        )
                    )
                with exp, ui.column().classes("w-full gap-4"):
                    with ui.element("div").classes("bl-w-m"):
                        theme.text_field(
                            tr("Cohort name"),
                            name,
                            on_change=lambda e, i=ci, t=title: (
                                d["rules"][i].__setitem__(0, e.value),
                                t.set_text(e.value or "-"),
                                mark(),
                            ),
                        )
                    with _rows("minmax(10rem, 16rem) minmax(0, 1fr) 2rem"):
                        _heads(tr("Field"), tr("Is one of"), "")
                        for ki, (field, chosen) in enumerate(conditions):
                            ref: dict[str, Any] = {}

                            def set_field(
                                e: Any, i: int = ci, k: int = ki, r: dict[str, Any] = ref
                            ) -> None:
                                d["rules"][i][1][k][0] = e.value or ""
                                r["values"].set_options(
                                    sorted(
                                        set(vals.get(e.value or "", []))
                                        | set(r["values"].value or [])
                                    )
                                )
                                r["summary"].set_text(_rule_summary(d["rules"][i][1]))
                                mark()

                            def set_values(
                                e: Any, i: int = ci, k: int = ki, r: dict[str, Any] = ref
                            ) -> None:
                                d["rules"][i][1][k][1] = list(e.value or [])
                                r["summary"].set_text(_rule_summary(d["rules"][i][1]))
                                mark()

                            ref["summary"] = summary
                            _aria(
                                ui.select(
                                    sorted(vals),
                                    value=field or None,
                                    with_input=True,
                                    on_change=set_field,
                                ),
                                tr("Field"),
                            )
                            options = vals.get(field, []) if field else []
                            ref["values"] = _aria(
                                ui.select(
                                    sorted(set(options) | set(map(str, chosen))),
                                    value=[str(c) for c in chosen],
                                    multiple=True,
                                    with_input=True,
                                    new_value_mode="add-unique",
                                    on_change=set_values,
                                ).props("use-chips"),
                                tr("Is one of"),
                            )
                            theme.icon_button(
                                "close",
                                tr("Remove condition"),
                                lambda i=ci, k=ki: (
                                    d["rules"][i][1].pop(k),
                                    mark(),
                                    again(),
                                ),
                                danger=True,
                            )
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        theme.action(
                            tr("Add condition"),
                            lambda i=ci: (d["rules"][i][1].append(["", []]), mark(), again()),
                            kind="quiet",
                            icon="add",
                        )
                        ui.label(
                            tr(
                                "All conditions must hold; within a condition, any of the "
                                "values matches"
                            )
                        ).classes("bl-help")
            if not d["rules"]:
                ui.label(tr("No cohorts defined for this question yet")).classes("bl-help")

            def add_cohort() -> None:
                d["rules"].append([f"cohort{len(d['rules']) + 1}", [["", []]]])
                d["open"].add(len(d["rules"]) - 1)
                mark()
                again()

            theme.action(tr("Add cohort"), add_cohort, kind="quiet", icon="add")

    # --- 3 comparisons -------------------------------------------------------------------
    @ui.refreshable
    def contrasts_section() -> None:
        options: list[str] = []
        for question, spec in (state.raw.get("cohorts", {}) or {}).items():
            names = [k for k in spec if k not in _NOT_COHORTS] + list(spec.get("rules") or {})
            options += [f"{question}.{n}" for n in names]
        rows = [dict(c) for c in (state.raw.get("contrasts") or [])]
        with theme.section(
            tr("3 Comparisons"),
            tr("Contrasts: which cohorts are compared, case group against control group"),
            anchor="comparisons",
        ) as sec:
            with sec.status:
                theme.problem_chip(_problems(state, "contrasts"))
            pending = theme.Pending(sec.status)
            box = ui.column().classes("w-full gap-3")

            def add() -> None:
                rows.append({"name": f"contrast{len(rows) + 1}", "case": [], "control": []})
                pending.mark()
                render()

            fields = _field_names(state)

            def changed(row: dict[str, Any], again: bool = False, **values: Any) -> None:
                row.update(values)
                pending.mark()
                if again:
                    render()

            def refs_select(row: dict[str, Any], key: str, label: str) -> None:
                chosen = row.get(key, [])
                _aria(
                    ui.select(
                        sorted(set(options) | set(chosen)),
                        value=chosen,
                        multiple=True,
                        on_change=lambda e, r=row, k=key: changed(r, **{k: list(e.value or [])}),
                    ).classes("bl-mono"),
                    label,
                )

            def _contrast_row(index: int, row: dict[str, Any]) -> None:
                outcome = row.get("outcome") or "binary"
                _aria(
                    ui.input(
                        value=row.get("name", ""),
                        on_change=lambda e, r=row: changed(r, name=e.value),
                    ),
                    tr("Name"),
                ).classes("bl-mono")
                _aria(
                    ui.select(
                        _outcomes(),
                        value=outcome,
                        on_change=lambda e, r=row: changed(r, True, outcome=e.value),
                    ),
                    tr("Outcome"),
                ).mark(f"outcome-{index}")
                if outcome == "binary":
                    refs_select(row, "case", tr("Case group"))
                    refs_select(row, "control", tr("Control group"))
                elif outcome == "multiclass":
                    chosen = [r for refs in (row.get("classes") or {}).values() for r in refs]
                    _aria(
                        ui.select(
                            sorted(set(options) | set(chosen)),
                            value=chosen,
                            multiple=True,
                            on_change=lambda e, r=row: changed(
                                r, classes=classes_of(list(e.value or []))
                            ),
                        ).classes("bl-mono"),
                        tr("Classes"),
                    ).mark(f"classes-{index}")
                    ui.label(tr("One class per chosen cohort")).classes("bl-help bl-cp-cell")
                else:
                    refs_select(row, "members", tr("Cohorts taking part"))
                    _aria(
                        ui.select(
                            sorted(set(fields) | ({row["value"]} if row.get("value") else set())),
                            value=row.get("value"),
                            on_change=lambda e, r=row: changed(r, value=e.value),
                        ).classes("bl-mono"),
                        tr("Value"),
                    ).mark(f"value-{index}")
                _aria(
                    ui.select(
                        _roles(),
                        value=row.get("role", "descriptive"),
                        on_change=lambda e, r=row: changed(r, role=e.value),
                    ),
                    tr("Role"),
                )
                design = row.get("design") or "independent"
                if design not in DESIGNS_OF[outcome]:
                    design = "independent"
                with ui.column().classes("gap-1 min-w-0"):
                    _aria(
                        ui.select(
                            {k: v for k, v in _designs().items() if k in DESIGNS_OF[outcome]},
                            value=design,
                            on_change=lambda e, r=row: changed(r, True, design=e.value),
                        ),
                        tr("Design"),
                    ).mark(f"design-{index}")
                    key = ORDER_KEY.get(design)
                    if key:
                        current = row.get(key) or "timepoint"
                        _aria(
                            ui.select(
                                sorted(set(fields) | {current}),
                                value=current,
                                on_change=lambda e, r=row, k=key: changed(r, **{k: e.value}),
                            ).classes("bl-mono"),
                            tr("Occasions ordered by"),
                        ).tooltip(tr("Occasions ordered by"))
                theme.icon_button(
                    "close",
                    tr("Remove comparison"),
                    lambda i=index: (rows.pop(i), pending.mark(), render()),
                    danger=True,
                )

            def render() -> None:
                box.clear()
                with box:
                    if not rows:
                        theme.empty_state(
                            "compare_arrows",
                            tr("No comparisons yet"),
                            tr("A comparison sets a case group against a control group."),
                            tr("Add comparison"),
                            add,
                        )
                        return
                    with _rows(
                        "minmax(0, 7rem) 9rem minmax(0, 1fr) minmax(0, 1fr) 10.5rem 9.5rem 2rem"
                    ):
                        _heads(
                            tr("Name"),
                            tr("Outcome"),
                            tr("Groups"),
                            "",
                            tr("Role"),
                            tr("Design"),
                            "",
                        )
                        for index, row in enumerate(rows):
                            _contrast_row(index, row)

                    ui.label(
                        tr(
                            "Headline marks the main result; paired and crossover compare "
                            "conditions within the same persons, repeated measures the same "
                            "persons at several time points"
                        )
                    ).classes("bl-help")
                    theme.action(tr("Add comparison"), add, kind="quiet", icon="add")

            def apply() -> None:
                cleaned = [clean_contrast(row) for row in rows]
                state.set_value("contrasts", cleaned or None)
                refresh()

            render()
            pending.footer(tr("Apply comparisons"), apply)

    # --- YAML (advanced) -----------------------------------------------------------------
    @ui.refreshable
    def yaml_section() -> None:
        exp = ui.expansion(value=False).classes("bl-section bl-cp-yaml").props('id="yaml"')
        with exp.add_slot("header"), ui.column().classes("gap-0 grow min-w-0"):
            ui.label(tr("Edit as YAML")).classes("bl-h2")
            ui.label(
                tr("Advanced: cohorts and comparisons as text; applying replaces the forms above")
            ).classes("bl-help")
        with exp, ui.column().classes("w-full gap-4"):
            with ui.column().classes("w-full gap-1"):
                ui.label(tr("Cohorts")).classes("bl-label")
                cohorts_yaml = theme.code_editor(
                    yaml.safe_dump(state.raw.get("cohorts", {}), sort_keys=False)
                )
            with ui.column().classes("w-full gap-1"):
                ui.label(tr("Comparisons")).classes("bl-label")
                contrasts_yaml = theme.code_editor(
                    yaml.safe_dump(state.raw.get("contrasts", []), sort_keys=False),
                    min_height="8rem",
                )

            def apply_yaml() -> None:
                try:
                    state.set_value("cohorts", yaml.safe_load(cohorts_yaml.value) or None)
                    state.set_value("contrasts", yaml.safe_load(contrasts_yaml.value) or None)
                except yaml.YAMLError as exc:
                    ui.notify(tr("invalid YAML: {error}", error=exc), type="negative")
                    return
                refresh()

            with theme.footer():
                theme.action(tr("Apply YAML"), apply_yaml, kind="secondary")

    status()
    tables_section()
    cohorts_section()
    contrasts_section()
    yaml_section()

    # --- check (the one primary action of the tab) ---------------------------------------
    with theme.footer():
        ui.label(tr("Shows the cohort sizes and lets you resolve unclear assignments")).classes(
            "bl-help"
        )
        check_button = theme.action(T["check"], kind="primary", icon="fact_check").mark("check")
    check_area = ui.column().classes("w-full gap-4")

    async def check() -> None:
        if state.loaded is None:
            ui.notify(tr("config not valid"), type="warning")
            return
        config = state.loaded.config
        _m, result = await _assigned(config, check_area)
        summary = result.summary()
        ctx.cache["cohort_sizes"] = {
            f"{question}.{cohort}": size
            for question, info in summary["questions"].items()
            for cohort, size in info["cohorts"].items()
        }
        for key, label in size_labels.items():
            label.set_text(_size_text(ctx.cache["cohort_sizes"].get(key)))
        statuses = {
            "assigned": tr("assigned"),
            "unassigned": tr("unassigned"),
            "ambiguous": tr("ambiguous"),
        }
        open_items = result.assignments[
            result.assignments["status"].isin(["ambiguous", "unassigned"])
        ]
        with (
            check_area,
            theme.section(
                tr("Check result"),
                tr("Counts from the applied configuration"),
                anchor="check",
            ) as sec,
        ):
            if len(result.issues) or len(open_items):
                with sec.status:
                    theme.local_view_chip()
            ui.label(tr("Cohorts")).classes("bl-h3")
            with _rows("minmax(0, 10rem) minmax(0, 1fr) minmax(0, 14rem)"):
                _heads(tr("Question"), tr("Cohort sizes"), tr("Assignment"))
                for question, info in summary["questions"].items():
                    sizes = ", ".join(
                        tr(
                            "{cohort}: {measurements} ({subjects} subj.)",
                            cohort=c,
                            measurements=v["measurements"],
                            subjects=v["subjects"],
                        )
                        for c, v in info["cohorts"].items()
                    )
                    ui.label(question).classes("bl-mono bl-cp-cell")
                    ui.label(sizes or "-").classes("bl-cp-cell")
                    ui.label(
                        ", ".join(f"{n} {statuses.get(k, k)}" for k, n in info["status"].items())
                    ).classes("bl-help bl-cp-cell")
            if summary["contrasts"]:
                ui.label(tr("Comparisons")).classes("bl-h3")
                with _rows("minmax(0, 10rem) minmax(0, 16rem) minmax(0, 1fr) minmax(0, 1fr)"):
                    _heads(tr("Name"), tr("Role"), tr("Case group"), tr("Control group"))
                    for name, info in summary["contrasts"].items():
                        ui.label(name).classes("bl-mono bl-cp-cell")
                        ui.label(
                            f"{_roles().get(info['role'], info['role'])}  ·  "
                            f"{_designs().get(info['design'], info['design'])}"
                        ).classes("bl-cp-cell")
                        if info.get("outcome", "binary") == "binary":
                            for side in ("case", "control"):
                                ui.label(
                                    tr(
                                        "{measurements} ({subjects} subj.)",
                                        measurements=info[f"{side}_measurements"],
                                        subjects=info[f"{side}_subjects"],
                                    )
                                ).classes("bl-cp-cell")
                        else:  # several classes or a value: one cell for all groups
                            ui.label(contrast_text(info)).classes("bl-cp-cell")
                            ui.label(_outcomes().get(info["outcome"], info["outcome"])).classes(
                                "bl-help bl-cp-cell"
                            )
            if len(result.issues):
                ui.label(tr("Findings")).classes("bl-h3")
                theme.data_table(
                    theme.frame_rows(result.issues, 200),
                    [(str(c), str(c)) for c in result.issues.columns],
                    row_key="_key",
                )
            if len(open_items):
                ui.label(tr("Decide by hand")).classes("bl-h3")
                ui.label(tr("Saved as manual cohort assignments")).classes("bl-help")
                with _rows("minmax(0, 1fr) 6rem 7rem 10rem minmax(0, 1fr) auto"):
                    _heads(
                        tr("Measurement"),
                        tr("Question"),
                        tr("Status"),
                        tr("Cohort"),
                        tr("Reason"),
                        "",
                    )
                    for item in open_items.itertuples():
                        spec = config.cohorts[str(item.question)]
                        names = (
                            sorted(spec.rules)
                            if spec.rules
                            else sorted(
                                result.assignments.loc[
                                    result.assignments["question"] == item.question, "cohort"
                                ]
                                .dropna()
                                .unique()
                            )
                        )
                        ui.label(str(item.measurement_id)).classes("bl-mono bl-cp-cell")
                        ui.label(str(item.question)).classes("bl-mono bl-cp-cell")
                        ui.label(statuses.get(item.status, item.status)).classes("bl-cp-cell")
                        choice = _aria(ui.select(names), tr("Cohort"))
                        reason = _aria(ui.input(), tr("Reason"))

                        def decide(
                            mid: str = str(item.measurement_id),
                            q: str = str(item.question),
                            c: Any = choice,
                            r: Any = reason,
                        ) -> None:
                            if c.value:
                                write_manual_cohort(
                                    ctx.state.manual_file("cohorts"), mid, q, c.value, r.value or ""
                                )
                                ui.notify(
                                    tr(
                                        "saved: {measurement} -> {cohort}",
                                        measurement=mid,
                                        cohort=c.value,
                                    )
                                )
                                ctx.changed()

                        theme.action(tr("Save"), decide, kind="secondary")

    check_button.on_click(check)

    def refresh() -> None:
        status.refresh()
        tables_section.refresh()
        cohorts_section.refresh()
        contrasts_section.refresh()
        yaml_section.refresh()
        ctx.changed()
