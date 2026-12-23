"""The run itself on the Results page (dev log R14): name and note, archive, the run
folder, delete. The manifest stays the record of what ran; what the user says about a
run goes into ``label.json`` (``runs.read_label``)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import ui

from breathlab import paths
from breathlab.i18n import tr
from breathlab.runs import RunInUse, delete_run, extended_by, read_label, write_label
from breathlab.ui import theme


def active_run_dirs() -> set[str]:
    """Run folders of jobs that wait or run."""
    from breathlab.jobs import JobQueue, JobState

    try:
        jobs = JobQueue(paths.jobs_db()).list(states=[JobState.QUEUED, JobState.RUNNING])
    except Exception:  # no job database yet
        return set()
    return {str(j.run_dir) for j in jobs if j.run_dir}


def open_folder(folder: Path) -> None:
    """Open a folder in the file manager of this computer (the UI is local only)."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(folder)  # type: ignore[attr-defined]
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.Popen([opener, str(folder)])
    except OSError as exc:
        ui.notify(str(exc), type="warning")


def label_dialog(run_dir: Path, redraw: Callable[[], None]) -> None:
    label = read_label(run_dir)
    values = {"name": label.get("name", ""), "note": label.get("note", "")}
    with ui.dialog() as box, theme.dialog_card(tr("Name and note"), width="36rem"):
        ui.label(
            tr("Your own name and note for this run; the record of what ran stays unchanged.")
        ).classes("bl-help")
        theme.text_field(
            tr("Name"), values["name"], on_change=lambda e: values.update(name=e.value)
        ).mark("run-name")
        ui.textarea(
            tr("Note"), value=values["note"], on_change=lambda e: values.update(note=e.value)
        ).classes("w-full").mark("run-note")

        def save() -> None:
            write_label(run_dir, name=values["name"].strip(), note=values["note"].strip())
            box.close()
            redraw()

        with theme.footer():
            theme.action(tr("Cancel"), box.close, kind="quiet")
            theme.action(tr("Save"), save, kind="primary").mark("run-label-save")
    box.on("hide", lambda _e: box.delete())
    box.open()


def delete_dialog(run_dir: Path, after: Callable[[], None]) -> None:
    later = extended_by(run_dir)
    text = tr(
        "The run folder with its report, tables and private files is removed. Steps in "
        "the cache stay, so the same analysis computes quickly again."
    )
    if later:
        text += " " + tr(
            "Models were added to this run in {runs}; those runs stay.", runs=", ".join(later)
        )

    def confirm() -> None:
        try:
            delete_run(run_dir, active_run_dirs())
        except RunInUse:
            ui.notify(tr("Not deleted: the analysis of this run is still running."), type="warning")
            return
        ui.notify(tr("Run deleted."), type="positive")
        after()

    theme.confirm(tr("Delete run {run}?", run=run_dir.name), text, tr("Delete"), confirm)


def run_menu(ctx: Any, run_dir: Path, redraw: Callable[[], None]) -> None:
    """The menu "Run": name and note, archive, folder, delete."""
    archived = bool(read_label(run_dir).get("archived"))

    def toggle() -> None:
        write_label(run_dir, archived=not archived)
        ui.notify(tr("Run archived.") if not archived else tr("Run back in the list."))
        ui.navigate.reload()

    def copy_path() -> None:
        ui.clipboard.write(str(run_dir))
        ui.notify(tr("Path copied."))

    theme.action_menu(
        tr("Run"),
        [
            (tr("Name and note ..."), lambda: label_dialog(run_dir, redraw), "run-label", "edit"),
            (
                tr("Back into the list") if archived else tr("Archive"),
                toggle,
                "run-archive",
                "unarchive" if archived else "archive",
            ),
            (tr("Open folder"), lambda: open_folder(run_dir), "run-open", "folder_open"),
            (tr("Copy the folder path"), copy_path, "run-path", "content_copy"),
            (
                tr("Delete ..."),
                lambda: delete_dialog(run_dir, ui.navigate.reload),
                "run-delete",
                "delete",
            ),
        ],
        icon="more_horiz",
    )
