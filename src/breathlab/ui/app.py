"""NiceGUI application (local mode): layout, navigation, worker thread, report route.

The UI only edits the config and submits jobs; computations run in job processes
(DESIGN §2). Local mode binds to 127.0.0.1 and needs no login.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nicegui import Client, app, background_tasks, ui

from breathlab import i18n, paths
from breathlab.i18n import tr
from breathlab.planning.project import ProjectState
from breathlab.ui import theme
from breathlab.ui.texts import T


@dataclass
class Ctx:
    """What every page gets: the project state and a hook to refresh the header."""

    state: ProjectState
    refreshers: list[Callable[[], None]] = field(default_factory=list)
    cache: dict[str, Any] = field(default_factory=dict)  # e.g. field values from the files

    def changed(self) -> None:
        for refresh in list(self.refreshers):
            try:
                refresh()
            except Exception:  # an element of a closed page
                self.refreshers.remove(refresh)

    def save(self) -> bool:
        """Save the project file and say so (False: it has no file name)."""
        try:
            path = self.state.save()
        except ValueError as exc:
            ui.notify(str(exc), type="negative")
            return False
        ui.notify(f"{T['saved']}: {path}", type="positive")
        self.changed()
        return True

    def runs_root(self) -> Path:
        config = self.state.config
        return (config.output.root if config and config.output.root else None) or paths.runs_dir()


def _project_jobs(ctx: Ctx) -> list[Any]:
    from breathlab.jobs import JobQueue

    loaded = ctx.state.loaded
    if loaded is None:
        return []
    try:
        # by project, not by run name: the runs per comparison and the variants are
        # named after their comparison (dev log R14)
        project = loaded.config.project.name
        return [j for j in JobQueue(paths.jobs_db()).list(limit=50) if j.project == project]
    except Exception:  # no job database yet
        return []


def bound_jobs() -> list[Any]:
    """Waiting or running jobs that stop when this breathlab instance is closed."""
    from breathlab.jobs import JobQueue, JobState, instance_id

    me = instance_id()
    try:
        active = JobQueue(paths.jobs_db()).list(states=[JobState.QUEUED, JobState.RUNNING])
    except Exception:  # no job database yet
        return []
    return [j for j in active if not j.detached and me in (j.owner, j.origin)]


_GOODBYE = (
    "window.onbeforeunload = null;"
    "document.body.innerHTML = '<div style=\"padding:3rem;font:1.1rem sans-serif\">' + {text} + '</div>';"
)


def quit_breathlab(*, keep_jobs: bool) -> None:
    """End this breathlab instance. Its jobs stop (the worker's shutdown does that) unless
    ``keep_jobs``: then they are set to keep running first."""
    import getpass
    import json

    from breathlab.jobs import JobQueue

    if keep_jobs:
        queue = JobQueue(paths.jobs_db())
        for job in bound_jobs():
            queue.set_detached(job.id, getpass.getuser(), True)
    text = json.dumps(tr("breathlab was closed. You can close this tab."))
    ui.run_javascript(_GOODBYE.format(text=text))
    ui.timer(0.5, app.shutdown, once=True)


def quit_dialog() -> None:
    """ "Quit breathlab": with jobs that would stop, ask what to do with them."""
    jobs = bound_jobs()
    title = tr("Quit breathlab?")
    with ui.dialog() as dialog, theme.dialog_card(title):
        if jobs:
            ui.label(tr("{n} analysis(es) are running or waiting.", n=len(jobs)))
            ui.label(
                tr(
                    "Stop them: they can be continued later, finished steps are kept. "
                    "Keep them running: running analyses finish in the background, waiting "
                    "ones start when breathlab is opened again."
                )
            ).classes("bl-help")
        else:
            ui.label(tr("No analysis is running."))
        with theme.footer():
            theme.action(tr("Stay"), dialog.close, kind="quiet")
            if jobs:
                theme.action(
                    tr("Keep them running and quit"),
                    lambda: (dialog.close(), quit_breathlab(keep_jobs=True)),
                ).mark("quit-keep")
                theme.action(
                    tr("Stop them and quit"),
                    lambda: (dialog.close(), quit_breathlab(keep_jobs=False)),
                    kind="danger",
                    icon="stop",
                ).mark("quit-stop")
            else:
                theme.action(
                    tr("Quit"),
                    lambda: (dialog.close(), quit_breathlab(keep_jobs=False)),
                    kind="primary",
                    icon="power_settings_new",
                ).mark("quit-now")
    dialog.on("hide", lambda _e: dialog.delete())
    dialog.open()


class IdleWatch:
    """Says when breathlab should end because no browser tab has been connected for
    ``limit`` seconds - only after a tab had been connected at all."""

    def __init__(self, limit: float):
        self.limit = limit
        self.seen = False
        self.since: float | None = None

    def check(self, connected: int, now: float) -> bool:
        if connected:
            self.seen, self.since = True, None
            return False
        if not self.seen:
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.limit


def _run_count(ctx: Ctx) -> int:
    loaded = ctx.state.loaded
    root = ctx.runs_root()
    if loaded is None or not root.is_dir():
        return 0
    return sum(1 for p in root.glob(f"*_{loaded.config.name}") if p.is_dir())


_STATE_ICON = {
    "done": ("check_circle", "positive", "done"),
    "attention": ("error", "negative", "needs attention"),
    "running": ("autorenew", "primary", "running"),
    "todo": ("radio_button_unchecked", "grey-6", "not started"),
}


def create_root(ctx: Ctx) -> Callable[[], None]:
    from breathlab.ui import cohorts_page, journey, pages, plan_page, start, views
    from breathlab.ui.help_page import help_page

    def root() -> None:
        theme.apply()

        # --- header: project status, language, checks, save ------------------------------
        @ui.refreshable
        def status() -> None:
            state = ctx.state
            if state.path:
                ui.label(state.path.parent.name or state.path.name).classes(
                    "bl-help bl-ellipsis"
                ).tooltip(str(state.path))
            else:
                ui.label(T["no_file"]).classes("bl-help")
            if state.config is not None and state.config.project.synthetic:  # M25 A
                ui.chip(tr("synthetic demo data - not a study"), icon="science").props(
                    "dense outline color=primary"
                ).mark("synthetic")
            if state.dirty:
                ui.chip(T["unsaved"], icon="edit", color="warning").props("dense text-color=white")
            elif state.ok:
                ui.chip(T["valid"], icon="check_circle", color="positive").props(
                    "dense text-color=white"
                )
            else:
                ui.chip(
                    f"{len(state.errors) or 1} {T['invalid']}", icon="error", color="negative"
                ).props("dense text-color=white")

        def switch_language(lang: str) -> None:
            if lang != i18n.language():
                i18n.set_language(lang)
                ui.run_javascript("window.onbeforeunload = null")  # our own reload
                ui.navigate.reload()

        with ui.header().classes("items-center gap-3"):
            ui.icon("air", size="sm").classes("text-primary")
            ui.label(T["app_title"]).classes("text-lg font-bold")
            with ui.row().classes("items-center gap-2 grow no-wrap"):
                status()
            ui.toggle(
                {k: k.upper() for k in i18n.LANGUAGES},
                value=i18n.language(),
                on_change=lambda e: switch_language(e.value),
            ).props("dense flat no-caps toggle-color=primary").tooltip(tr("Language"))
            ui.button(
                tr("Checks"), icon="fact_check", on_click=lambda: checks_drawer.toggle()
            ).props("flat color=primary no-caps")
            ui.button(tr("Help"), icon="help", on_click=lambda: ui.navigate.to("/help")).props(
                "flat color=primary no-caps"
            ).mark("help")
            ui.button(T["save"], icon="save", on_click=ctx.save).props("flat color=primary no-caps")
            quit_text = tr("Quit breathlab")
            ui.button(icon="power_settings_new", on_click=quit_dialog).props(
                f'flat round color=primary aria-label="{quit_text}"'
            ).tooltip(quit_text).mark("quit")
        ctx.refreshers.append(status.refresh)

        # --- left: the journey -----------------------------------------------------------
        current: dict[str, str] = {"path": "/"}
        shown: dict[str, Any] = {"states": None}

        def current_states() -> dict[str, str]:
            return journey.stage_states(
                ctx.state, _project_jobs(ctx), _run_count(ctx), ctx.cache.get("facts")
            )

        @ui.refreshable
        def rail() -> None:
            states = current_states()
            shown["states"] = states
            here = journey.stage_of_path(current["path"])
            for number, stage in enumerate(journey.STAGES, start=1):
                icon, color, word = _STATE_ICON[states[stage.key]]
                active = here is not None and here.key == stage.key
                button = (
                    ui.button(on_click=lambda p=stage.path: ui.navigate.to(p), color=None)
                    .props("flat no-caps align=left" + (' aria-current="page"' if active else ""))
                    .classes("w-full bl-rail-item" + (" bl-rail-active" if active else ""))
                )
                with button, ui.row().classes("items-center no-wrap gap-3 w-full"):
                    ui.label(str(number)).classes("bl-rail-number")
                    with ui.column().classes("gap-0 items-start"):
                        ui.label(tr(stage.label)).classes("font-medium")
                        with ui.row().classes(f"items-center gap-1 no-wrap text-{color}"):
                            ui.icon(icon, size="xs")
                            ui.label(tr(word)).classes("bl-help")

        def expert_entry() -> None:
            here = journey.stage_of_path(current["path"])
            active = here is not None and here.key == journey.EXPERT.key
            ui.separator().classes("q-my-sm")
            button = (
                ui.button(on_click=lambda: ui.navigate.to(journey.EXPERT.path), color=None)
                .props("flat no-caps align=left" + (' aria-current="page"' if active else ""))
                .classes("w-full bl-rail-item" + (" bl-rail-active" if active else ""))
                .mark("expert")
            )
            with button, ui.row().classes("items-center no-wrap gap-3 w-full"):
                ui.icon(journey.EXPERT.icon, size="sm").classes("text-primary")
                ui.label(tr(journey.EXPERT.label)).classes("font-medium")

        with (
            ui.left_drawer(value=True).props("width=230 bordered"),
            ui.column().classes("w-full gap-1 no-wrap q-pt-sm"),
        ):
            rail()
            expert_entry()
        ctx.refreshers.append(rail.refresh)

        def follow_jobs() -> None:
            """Jobs start, finish and fail in the background: redraw the rail on change.
            While jobs would stop with breathlab, the browser asks before the tab closes."""
            if current_states() != shown["states"]:
                rail.refresh()
            warn = bool(bound_jobs())
            if warn != shown.get("warn"):
                shown["warn"] = warn
                handler = "(e) => { e.preventDefault(); e.returnValue = ''; }" if warn else "null"
                ui.run_javascript(f"window.onbeforeunload = {handler}")

        ui.timer(3.0, follow_jobs)

        # --- right: checks ---------------------------------------------------------------
        @ui.refreshable
        def checks() -> None:
            problems = list(ctx.state.problems)
            errors = [p for p in problems if p.severity == "error"]
            warnings = [p for p in problems if p.severity != "error"]
            ui.label(tr("Checks")).classes("text-lg font-medium")
            if ctx.state.loaded is None and not problems:
                ui.label(tr("Open a project to see its checks.")).classes("bl-help")
                return
            if not problems:
                theme.status_line(tr("All checks passed."))
                return
            for title, items, kind, explanation in (
                (
                    tr("Blocked"),
                    errors,
                    "negative",
                    tr("The analysis cannot start until these are fixed."),
                ),
                (
                    tr("Warnings"),
                    warnings,
                    "warning",
                    tr("The analysis can run; these appear in the report."),
                ),
            ):
                if not items:
                    continue
                theme.status_line(f"{title} ({len(items)})", kind)
                ui.label(explanation).classes("bl-help")
                for problem in items[:30]:
                    area = journey.area_of_problem(problem)
                    target = journey.area_path(area)
                    with ui.column().classes("bl-check gap-1 w-full"):
                        ui.label(problem.message).classes("text-sm")
                        with ui.row().classes("items-center justify-between w-full no-wrap"):
                            ui.label(problem.path or "").classes("bl-help bl-mono bl-ellipsis")
                            ui.button(
                                tr(journey.area_label(area)),
                                icon="arrow_forward",
                                on_click=lambda p=target: ui.navigate.to(p),
                            ).props("flat dense no-caps size=sm color=primary")

        # open by itself only when something needs attention; the header button toggles it
        with ui.right_drawer(value=bool(ctx.state.problems)).props(
            "width=320 bordered"
        ) as checks_drawer:
            checks()
        ctx.refreshers.append(checks.refresh)

        # --- stage pages -----------------------------------------------------------------
        widths = {"guided": "bl-page", "form": "bl-page-form", "wide": "bl-page-wide"}

        def tab_row(tabs: tuple[journey.Tab, ...], path: str) -> None:
            with ui.row().classes("bl-tabs gap-0 no-wrap").props('role="tablist"'):
                for tab in tabs:
                    active = tab.path == path
                    ui.button(
                        tr(tab.label),
                        on_click=lambda p=tab.path: ui.navigate.to(p),
                        color=None,
                    ).props(f'flat role="tab" aria-selected="{str(active).lower()}"').classes(
                        "bl-tab" + (" bl-tab-active" if active else "")
                    )

        def staged(path: str, render: Callable[[], None], *, width: str) -> Callable[[], None]:
            def page() -> None:
                current["path"] = path
                rail.refresh()
                stage = journey.stage_of_path(path)
                with ui.column().classes(widths[width] + " gap-4 q-pa-md"):
                    if stage is None:  # outside the journey (help)
                        ui.label(tr("Help")).classes("bl-title")
                    else:
                        ui.label(tr(stage.label)).classes("bl-title")
                        ui.label(tr(stage.question)).classes("bl-lead")
                        if len(stage.tabs) > 1:
                            tab_row(stage.tabs, path)
                    render()

            return page

        routes: dict[str, tuple[Callable[[], None], str]] = {
            "/": (lambda: start.data_page(ctx), "guided"),
            journey.NEW_ANALYSIS: (lambda: start.new_analysis(ctx), "guided"),
            "/plan": (lambda: plan_page.plan_page(ctx), "guided"),
            "/run": (lambda: views.run_page(ctx), "wide"),
            "/results": (lambda: views.results_page(ctx), "wide"),
            "/expert": (lambda: pages.pipeline_page(ctx), "wide"),
            "/expert/sources": (lambda: pages.files_page(ctx), "form"),
            "/expert/comparisons": (lambda: cohorts_page.cohorts_page(ctx), "form"),
            "/expert/signals": (lambda: views.review_page(ctx), "wide"),
            "/expert/yaml": (lambda: pages.project_page(ctx), "form"),
            "/help": (lambda: help_page(ctx), "form"),
        }

        def redirect(target: str) -> Callable[[], None]:
            def page() -> None:
                ui.navigate.to(target)

            return page

        sub = {path: staged(path, render, width=w) for path, (render, w) in routes.items()}
        sub.update({old: redirect(new) for old, new in journey.REDIRECTS.items()})
        ui.sub_pages(sub).classes("w-full")

    return root


_RUN_NAME = re.compile(r"^[A-Za-z0-9_.\-]+$")


def shareable_file(root: Path, run_name: str, relative: str) -> Path | None:
    """The file ``relative`` under ``<root>/<run_name>/shareable/``; None when the name or
    the path (``..``, absolute, a symlink) leads outside that folder or the file is missing."""
    if not _RUN_NAME.match(run_name):
        return None
    root = root.resolve()
    base = (root / run_name / "shareable").resolve()
    path = (base / relative).resolve()
    if root not in base.parents or base not in path.parents or not path.is_file():
        return None
    return path


def styled_file(root: Path, run_name: str, style: str, relative: str) -> Path | None:
    """The file ``relative`` of the figure style ``style`` of a run
    (``<root>/<run_name>/figures/<style>/``); None outside that folder or when missing,
    under the same rules as :func:`shareable_file`."""
    from breathlab.report.restyle import STYLES
    from breathlab.report.style import check_style_name

    if not _RUN_NAME.match(run_name):
        return None
    try:
        check_style_name(style)
    except ValueError:
        return None
    root = root.resolve()
    base = (root / run_name / STYLES / style).resolve()
    path = (base / relative).resolve()
    if root not in base.parents or base not in path.parents or not path.is_file():
        return None
    return path


# the local UI answers only requests addressed to this computer (dev log M23 E): a web
# page could otherwise point its own domain at 127.0.0.1 (DNS rebinding) and use the UI
LOCAL_HOSTS = ("127.0.0.1", "localhost")


def guard_hosts(target: Any) -> None:
    """Refuse requests (HTTP and websocket) whose Host is not this computer."""
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    target.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL_HOSTS))


def register_routes(ctx: Ctx) -> None:
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    @app.get("/report/{run_name}")
    def report(run_name: str) -> FileResponse:
        if not _RUN_NAME.match(run_name):  # before the name is used in any path
            raise HTTPException(404)
        reports = sorted((ctx.runs_root() / run_name / "shareable").glob("*/report.html"))
        first = f"{reports[0].parent.name}/report.html" if reports else ""
        path = shareable_file(ctx.runs_root(), run_name, first)  # "" is the folder: None
        if path is None:
            raise HTTPException(404)
        return FileResponse(path, media_type="text/html")

    @app.get("/figure/{run_name}/{relative:path}")
    def figure(run_name: str, relative: str, style: str | None = None) -> FileResponse:
        """A PNG figure of a run (results page), in a saved figure style when it has the
        figure (dev log M29); nothing else is served."""
        path = None
        if style:
            path = styled_file(ctx.runs_root(), run_name, style, relative)
        if path is None:
            path = shareable_file(ctx.runs_root(), run_name, relative)
        if path is None or path.suffix.lower() != ".png":
            raise HTTPException(404)
        return FileResponse(path, media_type="image/png")


def run_ui(
    config: Path | None = None,
    *,
    port: int = 8080,
    show: bool = True,
    native: bool = False,
    worker: bool = True,
    stop_after_close: float = 60.0,
) -> None:
    """Run the local UI. Its worker owns the jobs it runs: when the UI ends, they stop
    unless they were set to keep running (dev log M12). In the browser, the UI ends
    itself after ``stop_after_close`` seconds without a connected tab (0: never)."""
    from breathlab import updates
    from breathlab.jobs import JobQueue, Worker

    ctx = Ctx(ProjectState(config))
    register_routes(ctx)
    guard_hosts(app)
    app.on_startup(updates.start)  # in the background; can be switched off
    stop = threading.Event()
    if worker:
        # jobs at the same time and their cores: the settings, read every round (R8)
        job_worker = Worker(JobQueue(paths.jobs_db()), poll_interval=1.0, kind="ui")
        thread = threading.Thread(target=job_worker.run, kwargs={"stop": stop}, daemon=True)

        def stop_worker() -> None:
            stop.set()  # the worker's shutdown stops the attached jobs and waits for them
            thread.join(timeout=2 * job_worker.grace_seconds + 5)

        app.on_startup(thread.start)
        app.on_shutdown(stop_worker)
    if stop_after_close > 0 and not native:

        async def watch_tabs() -> None:
            watch = IdleWatch(stop_after_close)
            while True:
                await asyncio.sleep(2.0)
                connected = sum(1 for c in Client.instances.values() if c.has_socket_connection)
                if watch.check(connected, time.monotonic()):
                    app.shutdown()
                    return

        app.on_startup(lambda: background_tasks.create(watch_tabs(), name="idle watch"))
    ui.run(
        create_root(ctx),
        host="127.0.0.1",  # local mode: never reachable from the network
        port=port,
        title="breathlab",
        reload=False,
        show=show,
        native=native,
        show_welcome_message=True,
    )
