"""Reusable UI widgets: server-side folder / file browser, path field, pair editor.

Layout and controls follow docs/UI_GUIDELINES.md (§3 path picker and row editors).
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nicegui import ui

from breathlab.i18n import tr
from breathlab.ui import theme

# Row editors: one grid for header and rows, so the columns line up (remove = 2.5 rem).
_PAIR_COLUMNS = "minmax(0, 1fr) minmax(0, 1fr) 2.5rem"


def remove_button(tooltip: str, on_click: Callable[..., Any]) -> ui.button:
    """Row remove action: neutral icon button, red only on hover (UI_GUIDELINES §4).

    The button's Quasar colour is dropped: it would win over the neutral token colour.
    """
    return theme.icon_button("close", tooltip, on_click, danger=True).props(remove="color")


def _matches(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name.lower(), p.lower()) for p in patterns)


async def pick_path(
    start: Path | str | None = None,
    *,
    folders_only: bool = True,
    patterns: Sequence[str] = ("*",),
    title: str | None = None,
) -> Path | None:
    """Browse the local file system in the page (no native dialog needed)."""
    title = title or tr("Choose a folder")
    current = Path(start or Path.home()).expanduser()
    while not current.is_dir() and current != current.parent:
        current = current.parent

    with (
        ui.dialog() as dialog,
        ui.card()
        .tight()
        .classes("bl-section")
        .style("width: 40rem; max-width: 100%; background: var(--bl-card)"),
    ):
        with ui.column().classes("bl-section-head gap-3 w-full"):
            ui.label(title).classes("bl-h2")
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                path_field = (
                    ui.input(on_change=None)
                    .props(f'aria-label="{tr("Path")}"')
                    .classes("grow bl-mono")
                )
                path_field.on("keydown.enter", lambda: go(path_field.value))
                theme.action(tr("Go"), lambda: go(path_field.value), kind="secondary")
            ui.label(tr("Type or paste a path, or choose below")).classes("bl-help")
        listing = (
            ui.column()
            .classes("w-full gap-0 q-px-sm q-py-sm")
            .style("height: 50vh; overflow-y: auto")
            .props('role="listbox"')
        )

        def go(text: str) -> None:
            target = Path(text or "").expanduser()
            if target.is_file() and not folders_only:
                dialog.submit(target)
            elif target.is_dir():
                show(target)
            else:
                ui.notify(tr("Not found"), type="warning")

        def matching(folder: Path) -> int:
            """Files in ``folder`` (not below) that match the patterns."""
            try:
                return sum(
                    1 for f in folder.iterdir() if f.is_file() and _matches(f.name, patterns)
                )
            except OSError:
                return 0

        def entry_row(icon: str, name: str, on_open: Callable[[], Any], count: int = 0) -> None:
            aria = name.replace('"', "'")
            row = (
                ui.row()
                .classes("bl-row items-center no-wrap gap-3")
                .props(f'tabindex=0 role="option" aria-label="{aria}"')
            )
            row.on("click", lambda _e: on_open())
            row.on("keydown.enter", lambda _e: on_open())
            with row:
                ui.icon(icon, size="sm").classes("bl-muted")
                ui.label(name).classes("bl-mono bl-ellipsis grow")
                if count:
                    ui.label(tr("{n} matching files", n=count)).classes("bl-chip")

        def show(folder: Path) -> None:
            nonlocal current
            current = folder
            path_field.value = str(folder)
            listing.clear()
            try:
                entries = sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                entries = []
            shown = 0
            with listing:
                if folder.parent != folder:
                    entry_row("arrow_upward", "..", lambda: show(folder.parent))
                for entry in entries:
                    if entry.name.startswith("."):
                        continue
                    if entry.is_dir():
                        count = matching(entry) if tuple(patterns) != ("*",) else 0
                        entry_row("folder", entry.name, lambda e=entry: show(e), count)
                        shown += 1
                    elif not folders_only and _matches(entry.name, patterns):
                        entry_row("description", entry.name, lambda e=entry: dialog.submit(e))
                        shown += 1
                if not shown:
                    ui.label(
                        tr("No subfolders here") if folders_only else tr("No matching files here")
                    ).classes("bl-help q-pa-md")

        with (
            ui.row()
            .classes("w-full items-center justify-between q-px-lg q-py-md gap-2")
            .style("border-top: 1px solid var(--bl-line)")
        ):
            theme.action(tr("Home"), lambda: show(Path.home()), kind="quiet", icon="home")
            with ui.row().classes("items-center gap-2"):
                theme.action(tr("Cancel"), lambda: dialog.submit(None), kind="quiet")
                if folders_only:
                    theme.action(
                        tr("Use this folder"), lambda: dialog.submit(current), kind="primary"
                    )
        show(current)
    result = await dialog
    dialog.delete()
    return result


def path_input(
    label: str,
    value: str,
    *,
    folders_only: bool = True,
    patterns: Sequence[str] = ("*",),
    on_change: Callable[[str], Any] | None = None,
) -> ui.input:
    """Path field: label above, mono input, browse button (40 x 40) at its end.

    The input carries the label words as markers, so tests can find it by its label.
    """
    with (
        theme.field(label, span=True) as uid,
        ui.row().classes("w-full items-center no-wrap gap-2"),
    ):
        field = (
            ui.input(value=value, on_change=(lambda e: on_change(e.value)) if on_change else None)
            .props(f"for={uid}")
            .classes("grow bl-mono")
            .mark(label)
        )

        async def browse() -> None:
            start = Path(field.value).expanduser() if field.value else None
            chosen = await pick_path(
                start,
                folders_only=folders_only,
                patterns=patterns,
                title=tr("Choose a folder") if folders_only else tr("Choose a file"),
            )
            if chosen is not None:
                field.value = str(chosen)

        browse_text = tr("Browse")
        ui.button(icon="folder_open", on_click=browse).props(
            f'outline color=primary aria-label="{browse_text}"'
        ).classes("w-10 h-10 q-pa-none").tooltip(browse_text)
    return field


def pairs_editor(
    pairs: list[tuple[str, str]],
    *,
    left_label: str,
    right_label: str,
    left_options: Sequence[str] | None = None,
    right_options: Sequence[str] | None = None,
    on_change: Callable[[list[tuple[str, str]]], Any],
    suggest: Callable[[str], str] | None = None,
) -> None:
    """Editable rows of (left, right), e.g. field -> table column.

    Shown as columns ``right | left``: the column headers appear once above the rows.
    """
    rows = [list(p) for p in pairs]
    box = ui.column().classes("w-full gap-2")

    def emit() -> None:
        on_change([(a, b) for a, b in rows if a and b])

    def render() -> None:
        box.clear()
        with box:
            if rows:
                with ui.grid(columns=_PAIR_COLUMNS).classes("w-full items-center gap-x-3 gap-y-2"):
                    ui.label(right_label).classes("bl-label")
                    ui.label(left_label).classes("bl-label")
                    ui.element("div")
                    for index, row in enumerate(rows):
                        _pair_row(index, row)
            theme.action(
                tr("Add row"), lambda: (rows.append(["", ""]), render()), kind="quiet", icon="add"
            )

    def _pair_row(index: int, row: list[str]) -> None:
        if right_options:

            def set_right(e: Any, i: int = index) -> None:
                rows[i][1] = e.value or ""
                if suggest and not rows[i][0] and e.value:
                    rows[i][0] = suggest(e.value)
                    render()
                emit()

            ui.select(
                list(right_options), value=row[1] or None, on_change=set_right, with_input=True
            ).props(f'aria-label="{right_label}"').classes("w-full")
        else:
            ui.input(
                value=row[1],
                on_change=lambda e, i=index: (rows[i].__setitem__(1, e.value), emit()),
            ).props(f'aria-label="{right_label}"').classes("w-full")
        if left_options:
            ui.select(
                list(left_options),
                value=row[0] or None,
                with_input=True,
                new_value_mode="add-unique",
                on_change=lambda e, i=index: (rows[i].__setitem__(0, e.value or ""), emit()),
            ).props(f'aria-label="{left_label}"').classes("w-full")
        else:
            ui.input(
                value=row[0],
                on_change=lambda e, i=index: (rows[i].__setitem__(0, e.value), emit()),
            ).props(f'aria-label="{left_label}"').classes("w-full")
        remove_button(tr("Remove row"), lambda i=index: (rows.pop(i), render(), emit()))

    render()


def snake(name: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return out if out and not out[0].isdigit() else f"f_{out}"
