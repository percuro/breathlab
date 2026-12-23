"""Guided stage pages: the first tab of every journey stage (docs/CONCEPT.md §3).

Each page asks the few questions a typical analysis needs and fills the configuration;
every option is also reachable on the stage's other tabs. Helpers above the pages are
pure logic (tested directly).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from nicegui import ui

from breathlab import paths
from breathlab.i18n import tr
from breathlab.planning.analysis import (
    replicate_options,
    representations,
)
from breathlab.ui import theme
from breathlab.ui.app import Ctx


def analysis_choices(kind: str | None) -> dict[str, tuple[str, list[str]]]:
    """The representations of a kind of data (``planning.analysis``), labels translated."""
    return {
        key: (tr(label), templates) for key, (label, templates) in representations(kind).items()
    }


def replicate_choices() -> dict[str, dict[str, str]]:
    """How repeats of an occasion are used (``planning.analysis``), texts translated."""
    return {
        key: {"label": tr(option["label"]), "text": tr(option["text"])}
        for key, option in replicate_options().items()
    }


def failure_summary(run_dir: Path, limit: int = 20) -> list[str]:
    """What went wrong, from the shareable run log (never names a sample): the failed
    step, the issue counts and the error class; private paths are cut off."""
    log = run_dir / "logs" / "run.log"
    if not log.is_file():
        return []
    keep = []
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line[20:] if len(line) > 20 and line[4] == "-" else line
        if "issues " in text or "ERROR" in text or ": failed" in text or "included from" in text:
            keep.append(text.split(" (message and traceback")[0].strip())
    return keep[-limit:]


# Known failures -> (plain explanation, where to fix it, button text). Matched on the
# shareable log lines (English, from the core package); never shows sample IDs.
_KNOWN_FAILURES: tuple[tuple[tuple[str, ...], str, str, str], ...] = (
    (
        ("do not all cover the chosen seconds", "recording lengths differ"),
        "The recordings have different lengths, and nothing is cut without your choice. "
        "Choose on the Plan screen which seconds are used.",
        "/plan",
        "Check the plan",
    ),
    (
        ("no layout matched", "no measurement", "no eNose measurement"),
        "No measurement file could be read with the current file-name settings. Check the "
        "file names in the card 'Files'.",
        "/",
        "Check the files",
    ),
    (
        ("duplicate_across_groups",),
        "The same measurement lies in both compared groups. A person can only be in one "
        "group - check the chosen folders in the card 'Comparison'.",
        "/",
        "Check the comparison",
    ),
    (
        ("duplicate_id",),
        "Several files have the same measurement ID (same person, repeat letter, timepoint "
        "and device) and are not identical copies. Choose in the card 'Files' whether the "
        "latest recording is kept.",
        "/",
        "Check the files",
    ),
    (
        ("contrast",),
        "The comparison could not be built. Check the groups in the card 'Comparison'.",
        "/",
        "Check the comparison",
    ),
)


def explain_failure(lines: list[str]) -> tuple[str, str, str] | None:
    """Plain explanation, target page and button text for a failed run (None: unknown)."""
    errors = [line for line in lines if "ERROR" in line] or lines
    text = "\n".join(errors).lower()
    for patterns, explanation, target, button in _KNOWN_FAILURES:
        if any(p.lower() in text for p in patterns):
            return tr(explanation), target, tr(button)
    return None


def failure_view(run_dir: Path | None, error_id: str | None) -> None:
    """A failed run: what happened in plain words, the fix as a button, the log folded."""
    lines = failure_summary(run_dir) if run_dir else []
    theme.status_line(tr("The analysis stopped."), "negative")
    known = explain_failure(lines)
    if known is not None:
        explanation, target, button = known
        theme.hint(explanation, icon="build")
        with theme.footer():
            theme.action(
                button, lambda: ui.navigate.to(target), kind="primary", icon="arrow_forward"
            )
    else:
        theme.hint(
            tr(
                "The log below names the step that failed. The error id identifies the full "
                "message in the private folder of the run."
            ),
            icon="info",
        )
    if lines or error_id:
        with ui.expansion(tr("Details (log)"), icon="article").classes("w-full"):
            if error_id:
                ui.label(tr("Error id: {id}", id=error_id)).classes("bl-help bl-mono")
            for line in lines:
                ui.label(line).classes("bl-mono bl-help")


def needs_project(ctx: Ctx, *, sources: bool = False) -> bool:
    """Show a pointer to the Start page when no project (``sources``: with at least one
    data source) is open; returns True then."""
    config = ctx.state.config
    if config is not None and ctx.state.path is not None and (config.sources or not sources):
        return False
    theme.empty_state(
        "folder_open",
        tr("No project open"),
        tr("Choose the folder with your measurements first."),
        tr("Go to Start"),
        lambda: ui.navigate.to("/"),
    )
    return True


# --- Data / Question: full-page versions of the check page's cards ----------------------
STAGE_BUTTONS = {
    "data": "Check the files",
    "question": "Check the comparison",
    "plan": "Check the analysis",
}


def comparison_choice(ctx: Ctx) -> dict[str, bool]:
    """Checkboxes when the project has several comparisons (each runs on its own);
    returns the live choice (name -> on). One comparison: empty dict."""
    from breathlab.jobs.variants import analysed_contrasts, default_choice

    state = ctx.state
    contrasts = list(state.raw.get("contrasts") or [])
    if len(contrasts) <= 1:
        return {}
    current = analysed_contrasts(state.loaded.resolved) if state.loaded else []
    chosen = {str(c.get("name")): False for c in contrasts}
    chosen.update({name: True for name in default_choice(contrasts, current)})
    with theme.section(
        tr("Which comparisons?"),
        tr("Each comparison runs on its own and gets its own report"),
    ):
        for contrast in contrasts:
            name = str(contrast.get("name"))
            ui.checkbox(
                tr("{name} (main comparison)", name=name)
                if contrast.get("role") == "headline"
                else name,
                value=chosen.get(name, False),
                on_change=lambda e, n=name: chosen.update({n: bool(e.value)}),
            )
        ui.label(
            tr(
                "Several comparisons are separate analyses: each report shows one main "
                "result and says which persons also appear in the other comparisons."
            )
        ).classes("bl-help")
    return chosen


async def start_analysis(ctx: Ctx, chosen: dict[str, bool], area: Any) -> list[int]:
    """Preflight, then one job per chosen comparison. Findings (if any) are shown in
    ``area`` with a button to the card that fixes them; returns the job ids."""
    from breathlab.preflight import preflight
    from breathlab.ui.journey import area_path
    from breathlab.ui.views import submit_job, submit_variants

    state = ctx.state
    if state.loaded is None or not state.ok:
        ui.notify(tr("The configuration has problems - see the Checks panel."), type="warning")
        return []
    selected = [n for n, on in chosen.items() if on]
    if chosen and not selected:
        ui.notify(tr("Choose at least one comparison."), type="warning")
        return []
    area.clear()
    with area, ui.row().classes("items-center gap-2"):
        ui.spinner()
        ui.label(tr("Checking the files of the comparison ...")).classes("bl-help")
    try:
        findings = await asyncio.to_thread(preflight, state.loaded.config)
    except Exception as exc:  # never show a traceback (may name files)
        if area.is_deleted:
            return []
        area.clear()
        with area:
            theme.status_line(
                tr("The check could not finish ({error}).", error=type(exc).__name__),
                "negative",
            )
        return []
    if area.is_deleted:  # the page was redrawn during the check: say it, run nothing
        if findings:
            ui.notify(tr("Not started: please fix first"), type="warning")
            return []
    else:
        area.clear()
    if findings:
        with (
            area,
            theme.section(
                tr("Not started: please fix first"),
                tr("Found before the analysis started; nothing was run"),
            ),
        ):
            for finding in findings:
                target = area_path(finding.stage)
                with ui.row().classes("w-full items-center justify-between no-wrap gap-3"):
                    theme.status_line(tr(finding.text, **finding.values), "negative")
                    theme.action(
                        tr(STAGE_BUTTONS.get(finding.stage, "Check the files")),
                        lambda t=target: ui.navigate.to(t),
                        kind="quiet",
                        icon="arrow_forward",
                    )
        return []
    ids: list[int] = []
    variants: list[int] = []
    try:
        for contrast in selected or [None]:
            ids.append(submit_job(ctx, contrast))
            # the variants are part of the plan: they start with it (dev log R11)
            variants += submit_variants(ctx, contrast)
    except ValueError as exc:
        ui.notify(str(exc), type="negative")
    if ids:
        ctx.cache["last_jobs"] = ids + variants
        ui.notify(tr("Analysis started (job {id}).", id=", ".join(map(str, ids))), type="positive")
        if variants:
            ui.notify(
                tr("{n} comparison(s) and variant(s) started with it.", n=len(variants)),
                type="info",
            )
        ctx.changed()
    return ids + variants


def job_progress(ctx: Ctx, job_ids: list[int]) -> None:
    """Progress cards of the given jobs: steps done of all steps, the running step,
    cancel, the report when done and a plain explanation when it failed. Redrawn only
    when a job changes, so an opened log stays open."""
    from breathlab.jobs import JobQueue
    from breathlab.runs import RunDir
    from breathlab.ui.views import cancel_job, job_life_cycle, run_progress

    seen: dict[str, Any] = {}

    def snapshot() -> tuple[Any, ...]:
        queue = JobQueue(paths.jobs_db())
        out = []
        for job_id in job_ids:
            record = queue.get(job_id)
            if record is None:
                continue
            status = RunDir(Path(record.run_dir)).read_status() if record.run_dir else None
            nodes = (status or {}).get("nodes", {})
            out.append(
                (
                    record.id,
                    record.name,
                    record.state.value,
                    record.run_dir,
                    record.error_id,
                    tuple(sorted((k, n["state"]) for k, n in nodes.items())),
                    record.detached,
                    record.end_reason,
                    # the units and the time move the progress line (dev log R13)
                    json.dumps(status or {}, sort_keys=True, default=str),
                    int(time.time() // 10),
                )
            )
        return tuple(out)

    def tick() -> None:
        current = snapshot()
        if current != seen.get("key"):
            seen["key"] = current
            progress.refresh()

    def cancel(job_id: int) -> None:
        if not cancel_job(job_id):
            return
        ui.notify(tr("Cancel requested (job {id}).", id=job_id), type="info")
        tick()

    def continued(job_id: int) -> None:
        job_ids.append(job_id)  # follow the continued job on this card list
        ctx.cache["last_jobs"] = list(job_ids)
        ctx.changed()
        tick()

    @ui.refreshable
    def progress() -> None:
        for (
            job_id,
            name,
            state_value,
            run_dir,
            error_id,
            _nodes,
            detached,
            end_reason,
            status_text,
            _tick,
        ) in seen.get("key") or ():
            title = tr("Job {id}: {state}", id=job_id, state=tr(state_value))
            with theme.card(title, name or ""):
                if not run_dir and state_value in ("queued", "running"):
                    ui.label(tr("Waiting for the worker to start this job.")).classes("bl-help")
                if run_dir:
                    run_progress(json.loads(status_text), running=state_value == "running")
                    if state_value == "done":
                        run_name = Path(run_dir).name
                        theme.status_line(tr("Finished."))
                        ui.link(tr("Open the report"), f"/report/{run_name}", new_tab=True)
                    if state_value == "failed":
                        failure_view(Path(run_dir), error_id)
                job_life_cycle(job_id, state_value, detached, end_reason, continued)
                if state_value in ("queued", "running"):
                    with theme.footer():
                        theme.action(
                            tr("Cancel"), lambda j=job_id: cancel(j), kind="danger", icon="stop"
                        )

    seen["key"] = snapshot()
    progress()
    ui.timer(2.0, tick)
