"""Graph view of the Pipeline tab (M8): step palette, Vue Flow canvas, edits through the
compiler (``breathlab.pipeline.editor``), live run state, saved pipeline templates.

Every edit goes: client event -> pure edit on the resolved step list -> accepted only when
the compiler accepts it -> written to the YAML -> graph redrawn from the YAML. The client
itself never changes the graph.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nicegui import ui

from breathlab import paths
from breathlab.config.loader import saved_templates_dir
from breathlab.i18n import tr
from breathlab.pipeline.editor import (
    EditRejected,
    Rewired,
    connect,
    disconnect,
    flow_graph,
    insert_step,
    list_templates,
    rewired,
    save_template,
)
from breathlab.planning.project import ProjectState
from breathlab.ui import theme

STEP_MIME = "application/x-breathlab-step"
_STATES = ("waiting", "running", "done", "cached", "skipped", "failed", "cancelled")


def flow_texts() -> dict[str, Any]:
    """Words the canvas shows (translated here; the client only fills in numbers)."""
    from breathlab.ui.views import _step_state

    return {
        "states": {state: _step_state(state) for state in _STATES},
        "problems": tr("{n} problem(s)"),
        "input": tr("Input"),
        "output": tr("Output"),
        "many": tr("takes several"),
        "optional": tr("optional"),
        "block": tr("Fitted on the training part of every fold"),
    }


def graph_of(state: ProjectState, status: dict[str, str] | None = None) -> dict[str, Any]:
    if state.pipeline is None:
        return {"nodes": [], "edges": []}
    return flow_graph(state.pipeline, state.problems, status)


def palette(groups: dict[str, dict[str, Any]], in_fold: dict[str, dict[str, Any]]) -> None:
    """Step types to drag onto the canvas, grouped by stage; CV-block steps last."""

    def item(name: str, cls: Any) -> None:
        box = ui.column().classes("bl-palette-item gap-0 w-full").props('draggable="true"')
        box.on(
            "dragstart",
            js_handler=f"(e) => e.dataTransfer.setData({json.dumps(STEP_MIME)}, {json.dumps(name)})",
        )
        with box:
            ui.label(name).classes("bl-mono")
            ui.label(cls.summary()).classes("bl-help bl-ellipsis w-full")
        box.tooltip(cls.summary())

    with ui.column().classes("bl-palette gap-1"):
        ui.label(tr("Drag a step onto the graph.")).classes("bl-help")
        for title, source in ((None, groups), (tr("Inside a CV block"), in_fold)):
            if title and any(source.values()):
                ui.label(title).classes("bl-h3 q-pt-md")
            for stage, steps in source.items():
                if not steps:
                    continue
                ui.label(stage).classes("bl-help font-medium q-pt-sm")
                for name, cls in steps.items():
                    item(name, cls)


def notify_rewired(changes: list[Rewired]) -> None:
    """Say which existing inputs changed source through an added or removed step."""
    if not changes:
        return
    lines = [
        tr(
            "'{step}' input '{input}' now takes {sources}",
            step=c.target,
            input=c.input,
            sources=", ".join(c.after) or tr("nothing"),
        )
        for c in changes[:3]
    ]
    if len(changes) > 3:
        lines.append(tr("… and {n} more", n=len(changes) - 3))
    ui.notify("\n".join(lines), type="info", multi_line=True, classes="bl-pre-line")


def apply_steps(state: ProjectState, steps: list[dict[str, Any]]) -> None:
    before = state.pipeline
    state.set_steps(steps)
    notify_rewired(rewired(before, state.pipeline))


def try_connect(state: ProjectState, args: dict[str, Any]) -> bool:
    try:
        steps = connect(
            state.resolved_steps(), args["source"], args["output"], args["target"], args["input"]
        )
    except (EditRejected, KeyError) as exc:
        ui.notify(tr("Not connected: {reason}", reason=str(exc)), type="warning", multi_line=True)
        return False
    state.set_steps(steps)
    return True


def edge_dialog(state: ProjectState, args: dict[str, Any], done: Callable[[], None]) -> None:
    """Click on a connection: remove it, or say why it cannot be removed."""
    text = f"{args['source']}.{args['output']} → {args['target']}.{args['input']}"
    if not args.get("removable"):
        ui.notify(
            tr(
                "{text}: '{step}' needs this input. To use another source, drag that "
                "step's output onto it.",
                text=text,
                step=args["target"],
            ),
            type="info",
            multi_line=True,
        )
        return

    def remove() -> None:
        try:
            steps = disconnect(
                state.resolved_steps(),
                args["source"],
                args["output"],
                args["target"],
                args["input"],
            )
        except (EditRejected, KeyError) as exc:
            ui.notify(tr("Not removed: {reason}", reason=str(exc)), type="warning")
            return
        state.set_steps(steps)
        done()

    theme.confirm(tr("Remove this connection?"), text, tr("Remove connection"), remove)


def drop_step(
    state: ProjectState, step_type: str, block: str | None, get_step: Callable[[str], Any]
) -> tuple[str, str | None] | None:
    """Add a dropped step; returns (new id, parent) or None when it cannot go there."""
    from breathlab.pipeline.types import Scope

    cls = get_step(step_type)
    if cls is None:
        return None
    nested = cls.scope == Scope.IN_FOLD
    if nested and block is None:
        ui.notify(
            tr("Drop this step into a CV block: it is fitted on the training part of every fold."),
            type="warning",
        )
        return None
    parent = block if nested else None
    step_id = state.new_step_id(step_type)
    try:
        steps = insert_step(state.resolved_steps(), step_type, step_id, parent)
    except EditRejected as exc:
        ui.notify(tr("Not added: {reason}", reason=str(exc)), type="warning")
        return None
    apply_steps(state, steps)
    return step_id, parent


def live_status(state: ProjectState) -> tuple[int | None, dict[str, str]]:
    """Node states of this project's queued or running job (none when idle)."""
    from breathlab.jobs import JobQueue
    from breathlab.runs import RunDir

    loaded = state.loaded
    if loaded is None:
        return None, {}
    try:
        jobs = JobQueue(paths.jobs_db()).list(limit=20)
    except Exception:  # no job database yet
        return None, {}
    for job in jobs:
        if job.name != loaded.config.name or job.state.finished:
            continue
        status = (RunDir(Path(job.run_dir)).read_status() or {}) if job.run_dir else {}
        return job.id, {k: v["state"] for k, v in status.get("nodes", {}).items()}
    return None, {}


def template_items(
    packaged: list[str], use: Callable[[str], None], use_file: Callable[[Path], None]
) -> dict[str, Callable[[], None]]:
    """Menu entries: shipped templates, then the saved ones (marked)."""
    items: dict[str, Callable[[], None]] = {name: (lambda n=name: use(n)) for name in packaged}
    for name, path in list_templates(saved_templates_dir()).items():
        items[tr("{name} (saved)", name=name)] = lambda p=path: use_file(p)
    return items


def save_template_dialog(state: ProjectState) -> None:
    """Ask for a name and save the current steps as a template of this installation."""
    with (
        ui.dialog() as dialog,
        theme.dialog_card(
            tr("Save as template"),
            tr("Saved templates can be used in every project of this installation."),
        ),
    ):
        name = ui.input(tr("Name")).classes("w-full")

        def write(text: str) -> None:
            path = save_template(state.resolved_steps(), saved_templates_dir(), text)
            dialog.close()
            ui.notify(tr("Saved as {path}", path=str(path)), type="positive")

        def save() -> None:
            text = (name.value or "").strip()
            if not text:
                ui.notify(tr("Enter a name."), type="warning")
                return
            if paths.safe_name(text, "pipeline") in list_templates(saved_templates_dir()):
                theme.confirm(
                    tr("Replace the saved template '{name}'?", name=text),
                    "",
                    tr("Replace"),
                    lambda: write(text),
                )
                return
            write(text)

        with theme.footer():
            theme.action(tr("Cancel"), dialog.close, kind="quiet")
            theme.action(tr("Save"), save, kind="primary", icon="save")
    dialog.on("hide", lambda _e: dialog.delete())
    dialog.open()
