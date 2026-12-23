"""Expert tabs: signals (MS windows, eNose curves), queue and history, results.

Layout and controls follow docs/UI_GUIDELINES.md through ``ui/theme.py``.
"""

from __future__ import annotations

import asyncio
import getpass
import json
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from nicegui import ui

from breathlab import paths, timing
from breathlab.i18n import say, tr
from breathlab.report.explain import EXPLAIN
from breathlab.report.summary import (
    DATA_FIGURES_BLIND,
    read_agreement,
    read_results,
    read_section,
    report_tables,
)
from breathlab.runs import RunDir, read_label
from breathlab.ui import extend_view, theme
from breathlab.ui.app import Ctx, shareable_file
from breathlab.ui.figure_styles import figure_url, style_actions
from breathlab.ui.health import health_view
from breathlab.ui.run_admin import run_menu
from breathlab.ui.sections import further_section, quality_section
from breathlab.ui.texts import T


# --- small private building blocks (candidates for theme.py) ---------------------------
def _when(stamp: Any) -> str:
    """ISO time stamp as 'YYYY-MM-DD HH:MM' (empty for None)."""
    if not stamp:
        return ""
    return str(stamp).replace("T", " ")[:16]


def _definition_row(items: list[tuple[str, str]]) -> None:
    """Small key-value facts in one line (e.g. the run manifest)."""
    with ui.row().classes("items-baseline gap-x-6 gap-y-1"):
        for label, value in items:
            with ui.row().classes("items-baseline gap-2 no-wrap"):
                ui.label(label).classes("bl-help")
                ui.label(value).classes("bl-label")


def _empty_card(
    icon: str,
    title: str,
    text: str,
    action_label: str | None = None,
    on_action: Callable[[], Any] | None = None,
) -> ui.column:
    """An empty state on a card, so the tab does not look broken."""
    with ui.column().classes("bl-card gap-0") as card:
        theme.empty_state(icon, title, text, action_label, on_action)
    return card


async def _chart_tokens() -> dict[str, str]:
    """The current theme tokens from the browser (ECharts draws on a canvas and cannot
    read CSS variables); empty if the browser does not answer."""
    try:
        values = await ui.run_javascript(
            "const s = getComputedStyle(document.body);"
            "return ['--bl-text', '--bl-muted', '--bl-line', '--bl-line-strong', '--bl-accent',"
            " '--bl-card'].map(v => s.getPropertyValue(v).trim());",
            timeout=1.0,
        )
    except Exception:
        return {}
    if not isinstance(values, list) or not all(values):
        return {}
    return dict(zip(("text", "muted", "line", "strong", "accent", "card"), values, strict=False))


def _styled(options: dict[str, Any], tokens: dict[str, str]) -> dict[str, Any]:
    """Axis, legend and tooltip colours from the theme tokens (light and dark mode)."""
    if not tokens:
        return options
    axis = {
        "nameTextStyle": {"color": tokens["muted"]},
        "axisLabel": {"color": tokens["muted"]},
        "axisLine": {"lineStyle": {"color": tokens["strong"]}},
        "splitLine": {"lineStyle": {"color": tokens["line"]}},
    }
    options["xAxis"] = {**axis, **options["xAxis"]}
    options["yAxis"] = {**axis, **options["yAxis"]}
    options["textStyle"] = {"color": tokens["text"]}
    options["tooltip"] = {
        **options.get("tooltip", {}),
        "backgroundColor": tokens["card"],
        "borderColor": tokens["line"],
        "textStyle": {"color": tokens["text"]},
    }
    if "legend" in options:
        options["legend"] = {
            **options["legend"],
            "textStyle": {"color": tokens["text"]},
            "pageTextStyle": {"color": tokens["muted"]},
        }
    return options


# --- review ------------------------------------------------------------------------------
def _window_params(ctx: Ctx) -> dict[str, Any]:
    for step in ctx.state.resolved_steps():
        if step.get("step") == "ms.windows":
            return dict(step.get("params", {}))
    return {}


def write_manual_window(path: Path, measurement_id: str, **values: Any) -> None:
    """Update one row of ``measurement_id,start_scan,end_scan,exclude`` (None clears)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["measurement_id", "start_scan", "end_scan", "exclude"]
    frame = (
        pd.read_csv(path, dtype=str, keep_default_na=False)
        if path.is_file()
        else pd.DataFrame(columns=columns)
    )
    row = frame[frame["measurement_id"] == measurement_id]
    record = row.iloc[0].to_dict() if len(row) else {c: "" for c in columns}
    record["measurement_id"] = measurement_id
    for key, value in values.items():
        record[key] = "" if value is None else str(value)
    frame = frame[frame["measurement_id"] != measurement_id]
    if any(record[c] not in ("", "0") for c in ("start_scan", "end_scan", "exclude")):
        frame = pd.concat([frame, pd.DataFrame([record])[columns]])
    frame.to_csv(path, index=False)


def _data_kind(ctx: Ctx) -> str | None:
    """'ms' or 'enose' when all sources of the project hold one kind of signal."""
    from breathlab.io.readers import CHANNELS, SPECTRA, project_kinds

    kinds = project_kinds(ctx.state.config)
    return {SPECTRA: "ms", CHANNELS: "enose"}.get(kinds[0]) if len(kinds) == 1 else None


def review_page(ctx: Ctx) -> None:
    from breathlab.io.formats.library import resolve_reader
    from breathlab.io.readers import CHROMATOGRAM, IMS, SPECTRA
    from breathlab.metadata import build_measurements
    from breathlab.preprocess.ms.window import (
        WindowParams,
        detect_window,
        full_trace,
        window_from_detection,
    )
    from breathlab.preprocess.steps import load_window_overrides

    state = ctx.state
    kind = _data_kind(ctx)
    theme.intro(
        {
            "ms": tr(
                "Check the measurement window of each MS measurement: click the TIC trace to "
                "set its start or end, or exclude the measurement."
            ),
            "enose": tr(
                "Look at the raw sensor curves of each measurement to spot drift, noise or "
                "failed recordings."
            ),
        }.get(kind, tr("Look at the raw signal of each measurement."))
    )
    holder: dict[str, Any] = {"table": None}

    if state.loaded is None:
        _empty_card(
            "rule",
            tr("The project is not ready"),
            tr("Fix the problems listed in Checks; this view reads the measurement files."),
        )
        return
    top = ui.column().classes("w-full gap-4")
    chart_area = ui.column().classes("w-full gap-4")

    async def load() -> None:
        if state.loaded is None:
            ui.notify(tr("config not valid"), type="warning")
            return
        m = await asyncio.to_thread(build_measurements, state.loaded.config, hash_files=False)
        holder["table"] = m.table
        if top.is_deleted:  # left the page while the files were read
            return
        top.clear()
        with top, ui.row().classes("w-full items-end justify-between gap-4 no-wrap"):
            with ui.element("div").classes("bl-w-m"):
                options = {
                    r.measurement_id: f"{r.measurement_id} ({r.reader})"
                    for r in m.table.itertuples()
                }
                theme.select_field(
                    tr("Measurement"),
                    options,
                    help=tr("{n} measurements", n=len(m.table)),
                    with_input=True,
                    on_change=lambda e: show(e.value),
                )
            with ui.row().classes("items-center gap-2 q-pb-lg"):
                theme.local_view_chip()
        chart_area.clear()
        with chart_area:
            _empty_card(
                "show_chart",
                tr("No measurement selected"),
                tr("Pick a measurement above to see its signal."),
            )

    async def show(measurement_id: str | None) -> None:
        if not measurement_id:
            return
        row = holder["table"].set_index("measurement_id").loc[measurement_id]
        reader_cls = resolve_reader(str(row["reader"]), state.loaded.config)
        source = next(s for s in state.loaded.config.sources if s.id == row["source"])
        reader = reader_cls(**source.reader_params)
        result = await asyncio.to_thread(reader.read, Path(str(row["path"])))
        tokens = await _chart_tokens()
        if chart_area.is_deleted:
            return
        chart_area.clear()
        with chart_area:
            if reader.kind == SPECTRA:
                ms_review(measurement_id, result.signal, tokens)
            elif reader.kind == CHROMATOGRAM:
                chromatogram_view(result.signal, tokens)
            elif reader.kind == IMS:
                ims_view(result.signal, tokens)
            else:
                enose_view(result.signal, tokens)

    def ms_review(measurement_id: str, peaks: pd.DataFrame, tokens: dict[str, str]) -> None:
        params = {
            k: v for k, v in _window_params(ctx).items() if k in WindowParams.__dataclass_fields__
        }
        wp = WindowParams(**params)
        trace = full_trace(peaks)
        config = state.loaded.config
        overrides = load_window_overrides(config.manual.windows).get(measurement_id, {})
        detected = detect_window(trace, wp, start=overrides.get("start_scan"))
        if "end_scan" in overrides:
            detected["end_scan"] = overrides["end_scan"]
        window = window_from_detection(detected, wp, int(trace["spec_id"].max()))
        mode = {"value": "start"}
        if overrides.get("exclude"):
            status = (tr("Excluded by hand"), "warning")
        elif detected["start_found"]:
            status = (tr("Start found"), "positive")
        else:
            status = (tr("No start found"), "warning")
        summary = tr(
            "Window scans {start}-{end} · background {bg_start}-{bg_end}",
            start=window["start_scan"],
            end=window["end_scan"],
            bg_start=max(0, detected["start_scan"] - wp.baseline_scans),
            bg_end=detected["start_scan"] - 1,
        ) + (" · " + tr("set by hand") if overrides else "")
        options = {
            "animation": False,
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 64, "right": 32, "top": 40, "bottom": 72},
            "xAxis": {"type": "value", "name": tr("scan")},
            "yAxis": {"type": "value", "name": "TIC"},
            "dataZoom": [{"type": "inside"}, {"type": "slider"}],
            "series": [
                {
                    "type": "line",
                    "name": "TIC",
                    "showSymbol": False,
                    "data": trace[["spec_id", "tic"]].values.tolist(),
                    "markArea": {
                        "silent": True,
                        "data": [
                            [
                                {
                                    "xAxis": max(0, detected["start_scan"] - wp.baseline_scans),
                                    "itemStyle": {"color": "rgba(33,150,243,0.12)"},
                                },
                                {"xAxis": detected["start_scan"]},
                            ],
                            [
                                {
                                    "xAxis": window["start_scan"],
                                    "itemStyle": {"color": "rgba(76,175,80,0.2)"},
                                },
                                {"xAxis": window["end_scan"]},
                            ],
                        ],
                    },
                    "markLine": {
                        "symbol": "none",
                        "data": [
                            {
                                "yAxis": detected["baseline_threshold"],
                                "name": tr("start threshold"),
                            },
                            {"xAxis": detected["start_scan"], "name": tr("start")},
                            {"xAxis": detected["end_scan"], "name": tr("end")},
                        ],
                    },
                }
            ],
        }
        if tokens:
            options["series"][0]["lineStyle"] = {"color": tokens["accent"]}
            options["series"][0]["itemStyle"] = {"color": tokens["accent"]}

        def clicked(event: Any) -> None:
            value = event.value[0] if isinstance(event.value, list) else event.data_index
            key = "start_scan" if mode["value"] == "start" else "end_scan"
            write_manual_window(
                ctx.state.manual_file("windows"), measurement_id, **{key: int(value)}
            )
            ui.notify(tr("{key} = {value} saved", key=key, value=int(value)))
            redraw()

        def redraw() -> None:
            chart_area.clear()
            with chart_area:
                ms_review(measurement_id, peaks, tokens)
            ctx.changed()

        def exclude() -> None:
            write_manual_window(ctx.state.manual_file("windows"), measurement_id, exclude=1)
            redraw()

        def reset() -> None:
            write_manual_window(
                ctx.state.manual_file("windows"),
                measurement_id,
                start_scan=None,
                end_scan=None,
                exclude=None,
            )
            redraw()

        with theme.section(tr("Measurement window"), summary) as section:
            with section.status:
                theme.status_chip(*status)
            with section.actions:
                theme.action(tr("Exclude measurement"), exclude, kind="danger", icon="block")
                theme.action(tr("Reset to automatic"), reset, kind="quiet", icon="restart_alt")
            with ui.row().classes("items-center gap-3"):
                ui.label(tr("A click on the trace sets")).classes("bl-label")
                theme.segmented(
                    {"start": tr("Window start"), "end": tr("Window end")},
                    "start",
                    lambda e: mode.update(value=e.value),
                    label=tr("A click on the trace sets"),
                )
            ui.echart(_styled(options, tokens), on_point_click=clicked).classes("w-full").style(
                "height: 420px"
            )
            ui.label(
                tr(
                    "Blue: background; green: analysis window; the fixed window starts "
                    "rise_scans after the start."
                )
            ).classes("bl-help")

    def chromatogram_view(signal: pd.DataFrame, tokens: dict[str, str]) -> None:
        tic = signal.groupby("scan").agg(rt_s=("rt_s", "first"), tic=("intensity", "sum"))
        options = {
            "animation": False,
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 72, "right": 32, "top": 32, "bottom": 40},
            "xAxis": {"type": "value", "name": "s", "scale": True},
            "yAxis": {"type": "value", "name": "TIC", "scale": True},
            "series": [
                {
                    "type": "line",
                    "name": "TIC",
                    "showSymbol": False,
                    "data": tic[["rt_s", "tic"]].values.tolist(),
                }
            ],
        }
        with theme.section(
            tr("Total ion current"),
            tr("{n} scans · sum of all ions over the retention time in seconds", n=len(tic)),
        ):
            ui.echart(_styled(options, tokens)).classes("w-full").style("height: 420px")

    def ims_view(signal: pd.DataFrame, tokens: dict[str, str]) -> None:
        from breathlab.io.readers.mea import ims_matrix

        _rt, drift, values = ims_matrix(signal)
        mean = values.mean(axis=0)
        options = {
            "animation": False,
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 72, "right": 32, "top": 32, "bottom": 40},
            "xAxis": {"type": "value", "name": "ms", "scale": True},
            "yAxis": {"type": "value", "scale": True},
            "series": [
                {
                    "type": "line",
                    "name": tr("Mean spectrum"),
                    "showSymbol": False,
                    "data": [[float(d), float(v)] for d, v in zip(drift, mean, strict=True)],
                }
            ],
        }
        with theme.section(
            tr("Mean ion mobility spectrum"),
            tr(
                "{n} spectra · mean intensity over the drift time in ms; the highest peak "
                "is the reactant ion peak (RIP)",
                n=len(values),
            ),
        ):
            ui.echart(_styled(options, tokens)).classes("w-full").style("height: 420px")

    def enose_view(signal: pd.DataFrame, tokens: dict[str, str]) -> None:
        series = [
            {
                "type": "line",
                "name": sensor,
                "showSymbol": False,
                "data": g.sort_values("t_s")[["t_s", "value"]].values.tolist(),
            }
            for sensor, g in signal.groupby("sensor")
        ]
        options = {
            "animation": False,
            "tooltip": {"trigger": "axis"},
            "legend": {"type": "scroll", "top": 0},
            "grid": {"left": 64, "right": 32, "top": 48, "bottom": 40},
            "xAxis": {"type": "value", "name": "s"},
            "yAxis": {"type": "value", "name": "G/G0", "scale": True},
            "series": series,
        }
        with theme.section(
            tr("Sensor curves"),
            tr("{n} sensors · conductance ratio G/G0 over time in seconds", n=len(series)),
        ):
            ui.echart(_styled(options, tokens)).classes("w-full").style("height: 420px")

    with top:
        _empty_card(
            "show_chart",
            tr("No measurements loaded"),
            {
                "ms": tr("Load the list of measurements, then pick one to review its window."),
                "enose": tr(
                    "Load the list of measurements, then pick one to see its sensor curves."
                ),
            }.get(kind, tr("Load the list of measurements, then pick one to see its signal.")),
            tr("Load measurements"),
            load,
        )


# --- runs ----------------------------------------------------------------------------------
def submit_job(ctx: Ctx, contrast: str | None = None) -> int:
    """Save the config and queue it; raises ValueError if the config has errors.
    ``contrast``: run the model steps on this comparison (one run per comparison)."""
    from breathlab.jobs.variants import for_contrast

    state = ctx.state
    if not state.ok or state.loaded is None:
        raise ValueError(tr("the configuration has errors - fix them first"))
    if state.path is not None:
        state.save()
        ctx.changed()
    loaded = state.loaded
    resolved = for_contrast(loaded.resolved, contrast) if contrast else loaded.resolved
    return _enqueue(
        resolved,
        name=str(resolved.get("name") or loaded.config.name),
        project=loaded.config.project.name,
        base_dir=loaded.base_dir,
        source=loaded.source,
    )


def submit_variants(ctx: Ctx, contrast: str | None = None) -> list[int]:
    """Queue the sensitivity variants of the plan (dev log R11: the comparisons of the
    plan and the variants written by hand) for the run of ``contrast``; call after
    ``submit_job``, which saved the project."""
    from breathlab.jobs.variants import for_contrast
    from breathlab.sensitivity import variant_configs

    loaded = ctx.state.loaded
    if loaded is None:
        return []
    resolved = for_contrast(loaded.resolved, contrast) if contrast else loaded.resolved
    return [
        _enqueue(
            config,
            name=str(config.get("name") or loaded.config.name),
            project=loaded.config.project.name,
            base_dir=loaded.base_dir,
            source=loaded.source,
        )
        for config in variant_configs(resolved)
    ]


def submit_overview(ctx: Ctx) -> int:
    """Queue the data overview of the project (no model, dev log U9 part D)."""
    from breathlab.jobs.variants import for_overview

    state = ctx.state
    if not state.ok or state.loaded is None:
        raise ValueError(tr("the configuration has errors - fix them first"))
    if state.path is not None:
        state.save()
        ctx.changed()
    loaded = state.loaded
    resolved = for_overview(loaded.resolved)
    return _enqueue(
        resolved,
        name=str(resolved["name"]),
        project=loaded.config.project.name,
        base_dir=loaded.base_dir,
        source=loaded.source,
    )


def _enqueue(
    resolved: dict[str, Any], *, name: str, project: str, base_dir: Path, source: Path | None
) -> int:
    """Put a resolved config in the job queue (the worker runs it in its own process).
    The job belongs to this breathlab instance: it stops when breathlab is closed unless
    it is set to keep running."""
    from breathlab.jobs import JobQueue, instance_id

    return JobQueue(paths.jobs_db()).submit(
        name=name,
        project=project,
        user=getpass.getuser(),
        resolved_config=resolved,
        base_dir=base_dir,
        config_source=source,
        origin=instance_id(),
    )


def cancel_job(job_id: int) -> bool:
    """Ask the worker to cancel a job (a waiting one is dropped); False if refused."""
    from breathlab.jobs import JobQueue

    try:
        JobQueue(paths.jobs_db()).request_cancel(job_id, getpass.getuser())
    except Exception as exc:  # no permission, or the job has just finished
        ui.notify(str(exc), type="warning")
        return False
    return True


# why a job ended without finishing (jobs.queue REASON_*), in plain words
_END_REASONS = {
    "closed": "Stopped because breathlab was closed.",
    "owner_lost": "Stopped because breathlab ended unexpectedly.",
    "lost": "Stopped: the analysis was no longer running.",
}


def continue_job(job_id: int) -> int | None:
    """Queue a stopped job again with its exact settings; None if that is not possible."""
    from breathlab.jobs import JobQueue, instance_id

    return JobQueue(paths.jobs_db()).resubmit(job_id, getpass.getuser(), origin=instance_id())


def job_life_cycle(
    job_id: int,
    state: str,
    detached: bool,
    end_reason: str | None,
    on_continued: Callable[[int], Any],
) -> None:
    """What happens to a job when breathlab closes (switch while it waits or runs), and
    why it stopped plus "Continue" afterwards."""
    from breathlab.jobs import JobQueue

    def keep(value: bool) -> None:
        try:
            JobQueue(paths.jobs_db()).set_detached(job_id, getpass.getuser(), value)
        except Exception as exc:  # no permission
            ui.notify(str(exc), type="warning")

    def resume() -> None:
        new = continue_job(job_id)
        if new is None:
            ui.notify(tr("This analysis cannot be continued."), type="warning")
            return
        ui.notify(tr("Analysis continued (job {id}).", id=new), type="positive")
        on_continued(new)

    if state == "queued":
        waiting_place(job_id)
    if state in ("queued", "running"):
        ui.switch(
            tr("Keep running after closing"), value=detached, on_change=lambda e: keep(e.value)
        ).tooltip(
            tr(
                "Off: the analysis stops when breathlab is closed. On: it keeps running in "
                "the background and is shown again at the next start."
            )
        ).mark(f"keep-{job_id}")
    elif state in ("cancelled", "interrupted"):
        if end_reason in _END_REASONS:
            theme.status_line(tr(_END_REASONS[end_reason]), "warning")
        with ui.row().classes("items-center gap-3"):
            theme.action(tr("Continue"), resume, icon="play_arrow").mark(f"continue-{job_id}")
            ui.label(tr("Steps that were finished are not computed again.")).classes("bl-help")
    elif state == "failed":  # dev log R14: after the cause was fixed
        with ui.row().classes("items-center gap-3"):
            theme.action(tr("Try again"), resume, kind="quiet", icon="replay").mark(
                f"retry-{job_id}"
            )
            ui.label(tr("Same settings; steps that were finished come from the cache.")).classes(
                "bl-help"
            )


def waiting_place(job_id: int) -> None:
    """'Place 2 of 3 in the queue' (dev log R14)."""
    from breathlab.jobs import JobQueue

    place = JobQueue(paths.jobs_db()).waiting_place(job_id)
    if place is not None:
        ui.label(tr("Place {n} of {total} in the queue.", n=place[0], total=place[1])).classes(
            "bl-help"
        ).mark(f"place-{job_id}")


def _units(done: int, total: int, unit: str) -> str:
    """'37 of 100 folds' (literal ``tr`` calls for the catalog)."""
    words = {
        "fold": tr("{done} of {total} folds", done=done, total=total),
        "permutation": tr("{done} of {total} permutations", done=done, total=total),
        "resample": tr("{done} of {total} bootstrap resamples", done=done, total=total),
        "cluster": tr("{done} of {total} clusters", done=done, total=total),
        "epoch": tr("{done} of {total} training epochs", done=done, total=total),
        "model": tr("{done} of {total} models", done=done, total=total),
    }
    return words.get(unit, f"{done} / {total}")


def _elapsed(status: dict[str, Any], now: float) -> float | None:
    started = status.get("started")
    if not started:
        return None
    try:
        begin = datetime.fromisoformat(str(started)).timestamp()
        end = (
            datetime.fromisoformat(str(status["ended"])).timestamp() if status.get("ended") else now
        )
    except ValueError:
        return None
    return max(0.0, end - begin)


def run_progress(status: dict[str, Any], running: bool = True) -> None:
    """Progress of a run (dev log R13): the bar weighted by the expected time of the
    steps where it is known, the time spent and still to go, and the running step with
    the units it counts (folds, permutations, epochs ...)."""
    nodes = status.get("nodes") or {}
    states = [e.get("state") for e in nodes.values()]
    finished = sum(s in ("done", "cached", "skipped") for s in states)
    now = time.time()
    left, unknown, spent = timing.remaining(status, now)
    by_steps = (
        finished
        + sum(e.get("progress") or 0 for e in nodes.values() if e.get("state") == "running")
    ) / max(len(states), 1)
    known = left > 0 or unknown == 0
    value = spent / (spent + left) if running and known and spent + left > 0 else by_steps
    if not running:
        value = by_steps
    ui.linear_progress(value=value, show_value=False).props(
        f'rounded size="8px" aria-label="{tr("Progress")}"'
    )
    parts = [tr("{done} of {total} steps finished", done=finished, total=len(states))]
    elapsed = _elapsed(status, now)
    if elapsed is not None:
        parts.append(tr("time spent {duration}", duration=timing.duration_text(elapsed)))
    if running:
        if unknown and left == 0:
            parts.append(tr("time left not known yet"))
        elif unknown:
            parts.append(tr("at least {duration} left", duration=timing.duration_text(left)))
        else:
            parts.append(tr("about {duration} left", duration=timing.duration_text(left)))
    ui.label(" · ".join(parts)).classes("bl-help").mark("run-progress")
    if not running:
        return
    for node_id, entry in nodes.items():
        if entry.get("state") != "running":
            continue
        line = [tr("Running: {step}", step=node_id)]
        if entry.get("total"):
            line.append(
                _units(int(entry.get("done") or 0), int(entry["total"]), entry.get("unit") or "")
            )
        if entry.get("unit") == "epoch" and entry.get("message"):
            line.append(str(entry["message"]))  # "fold 3/100"
        single = timing.remaining({"nodes": {node_id: entry}}, now)
        if single[1] == 0 and single[0] > 0:
            line.append(
                tr("about {duration} left in this step", duration=timing.duration_text(single[0]))
            )
        ui.label(" · ".join(line)).classes("bl-help").mark("running-step")
    basis = status.get("estimate_basis") or []
    if basis:
        ui.label(
            tr(
                "Estimate from the earlier run(s): {runs}",
                runs=", ".join(_run_label(b) for b in basis),
            )
        ).classes("bl-help")


# job state -> status chip kind; step state -> (icon, colour class or "")
_JOB_KIND = {
    "queued": "info",
    "running": "info",
    "done": "positive",
    "failed": "negative",
    "cancelled": "warning",
    "interrupted": "warning",
}
_STEP_ICON = {
    "waiting": ("schedule", ""),
    "running": ("autorenew", "text-primary"),
    "done": ("check", ""),
    "cached": ("history", ""),
    "skipped": ("remove", ""),
    "failed": ("error", "text-negative"),
    "cancelled": ("block", "text-warning"),
}


def _step_state(state: str) -> str:
    """Words for the states of a pipeline step (literal ``tr`` calls for the catalog)."""
    words = {
        "waiting": tr("waiting"),
        "running": tr("running"),
        "done": tr("done"),
        "cached": tr("from cache"),
        "skipped": tr("skipped"),
        "failed": tr("failed"),
        "cancelled": tr("cancelled"),
    }
    return words.get(state, state)


def runs_page(ctx: Ctx) -> None:
    from breathlab.jobs import JobQueue
    from breathlab.pipeline import compile_pipeline
    from breathlab.runs import RunDir

    queue = JobQueue(paths.jobs_db())
    chosen: dict[str, Any] = {"job": None, "view": "list"}
    seen: dict[str, Any] = {"jobs": None, "detail": None}

    theme.intro(T["runs_help"])  # an analysis is started on the Plan screen only

    project = ctx.state.config.project.name if ctx.state.config is not None else None

    def job_rows() -> list[dict[str, Any]]:
        only = project if ctx.cache.get("jobs_of_project") else None
        return [
            {
                "id": j.id,
                "state": tr(j.state.value),
                "name": j.name,
                "project": j.project,
                "created": _when(j.created),
                "ended": _when(j.ended),
            }
            for j in queue.list(limit=200)
            if only is None or j.project == only
        ][:30]

    def only_project(value: bool) -> None:
        ctx.cache["jobs_of_project"] = value
        tick(force=True)

    def clear_finished() -> None:
        from breathlab.reproduce import recorded_jobs

        def confirm() -> None:
            removed = queue.remove_finished(keep=recorded_jobs())
            ui.notify(tr("{n} finished entries removed.", n=removed))
            chosen["job"] = None
            tick(force=True)

        theme.confirm(
            tr("Remove the finished entries?"),
            tr(
                "Finished, failed and stopped jobs leave this list; their results stay "
                "under Results, and the run folders are not touched."
            ),
            tr("Remove"),
            confirm,
            danger=False,
        )

    @ui.refreshable
    def jobs() -> None:
        rows = seen["jobs"] if seen["jobs"] is not None else job_rows()
        if not rows:
            _empty_card(
                "pending_actions",
                tr("No runs yet"),
                tr(
                    "Start an analysis to see it here. It runs in the background while "
                    "you keep working; closing breathlab stops it unless you choose "
                    "'Keep running after closing'."
                ),
            )  # the tab's primary button above starts it
            return
        with theme.section(
            tr("Analyses"), tr("The last 30 jobs, newest first. Select one to follow its steps.")
        ) as section:
            with section.actions:
                if project is not None:
                    ui.switch(
                        tr("Only this project"),
                        value=bool(ctx.cache.get("jobs_of_project")),
                        on_change=lambda e: only_project(bool(e.value)),
                    ).mark("jobs-of-project")
                theme.action(
                    tr("Remove finished entries"),
                    clear_finished,
                    kind="quiet",
                    icon="playlist_remove",
                ).mark("clear-finished")
            table = theme.data_table(
                rows,
                [
                    ("id", tr("No.")),
                    ("state", tr("State")),
                    ("name", tr("Name")),
                    ("project", tr("Project")),
                    ("created", tr("Created")),
                    ("ended", tr("Ended")),
                ],
                row_key="id",
                numeric=("id",),
                selection="single",
                on_select=lambda e: pick(e.selection),
                max_height="24rem",
            ).props("hide-bottom")
            table.on("rowClick", lambda e: pick([e.args[1]]) if len(e.args) > 1 else None)
            table.classes("cursor-pointer")
            if chosen["job"] is not None:
                table.selected = [r for r in rows if r["id"] == chosen["job"]]

    def pick(selection: list[dict[str, Any]]) -> None:
        chosen["job"] = selection[0]["id"] if selection else None
        tick(force=True)

    def cancel(job_id: int) -> None:
        def confirm() -> None:
            cancel_job(job_id)
            tick(force=True)

        theme.confirm(
            tr("Cancel job {id}?", id=job_id),
            tr("A waiting job is removed from the queue; a running one stops at its next step."),
            T["cancel"],
            confirm,
            keep=tr("Keep it"),
            icon="stop",
        )

    def continued(job_id: int) -> None:
        chosen["job"] = job_id
        tick(force=True)

    def detail_data() -> tuple[Any, dict[str, Any]]:
        job = queue.get(chosen["job"]) if chosen["job"] is not None else None
        status = (RunDir(Path(job.run_dir)).read_status() or {}) if job and job.run_dir else {}
        return job, status

    @ui.refreshable
    def detail() -> None:
        job, status = seen["detail"] if seen["detail"] is not None else detail_data()
        if job is None:
            return
        nodes = status.get("nodes", {})
        title = tr("Job {id} · {name}", id=job.id, name=job.name)
        purpose = tr("Created {created}", created=_when(job.created)) + (
            " · " + tr("ended {ended}", ended=_when(job.ended)) if job.ended else ""
        )
        with theme.section(title, purpose) as section:
            with section.status:
                theme.status_chip(tr(job.state.value), _JOB_KIND.get(job.state.value, "info"))
            if not job.state.finished:
                with section.actions:
                    theme.action(T["cancel"], lambda: cancel(job.id), kind="danger", icon="stop")
            if nodes:
                run_progress(status, running=job.state.value == "running")
            elif job.state.value == "queued":
                ui.label(tr("Waiting for the worker to start this job.")).classes("bl-help")
            job_life_cycle(job.id, job.state.value, job.detached, job.end_reason, continued)
            if job.state.value == "failed":
                from breathlab.ui.guide import failure_view

                failure_view(Path(job.run_dir) if job.run_dir else None, job.error_id)
        if not nodes:
            return
        with theme.section(tr("Steps"), tr("State of each pipeline step")) as section:
            with section.actions:
                theme.segmented(
                    {"list": tr("List"), "graph": tr("Graph")},
                    chosen["view"],
                    lambda e: (chosen.update(view=e.value), detail.refresh()),
                    label=tr("View"),
                )
            if chosen["view"] == "list":
                with ui.row().classes("gap-2"):
                    for node_id, entry in nodes.items():
                        icon, colour = _STEP_ICON.get(entry["state"], ("help_outline", ""))
                        progress = entry.get("progress")
                        text = f"{node_id} · {_step_state(entry['state'])}" + (
                            f" {progress:.0%}"
                            if progress is not None and entry["state"] == "running"
                            else ""
                        )
                        if entry.get("seconds") is not None and entry["state"] == "done":
                            text += " · " + timing.duration_text(entry["seconds"])
                        with ui.row().classes("items-center gap-1 no-wrap bl-chip"):
                            ui.icon(icon, size="xs").classes(colour)
                            ui.label(text)
                return
            from breathlab.config import config_from_resolved
            from breathlab.pipeline.editor import flow_graph
            from breathlab.ui.flow import PipelineFlow
            from breathlab.ui.pipeline_editor import flow_texts

            try:
                loaded = config_from_resolved(job.resolved_config, Path(job.base_dir))
                graph = flow_graph(
                    compile_pipeline(loaded.config.pipeline),
                    status={k: v["state"] for k, v in nodes.items()},
                )
            except Exception:
                ui.label(tr("The graph of this job cannot be drawn.")).classes("bl-help")
                return
            PipelineFlow(graph, texts=flow_texts(), editable=False)

    def detail_key(job: Any, status: dict[str, Any]) -> Any:
        if job is None:
            return None
        return (
            job.id,
            job.state.value,
            job.error_id,
            job.ended,
            json.dumps(status, sort_keys=True),
        )

    def tick(force: bool = False) -> None:
        """Poll the queue; redraw only what changed (no flicker every two seconds)."""
        rows = job_rows()
        if force or rows != seen["jobs"]:
            seen["jobs"] = rows
            jobs.refresh()
        job, status = detail_data()
        key = detail_key(job, status)
        if force or key != seen.get("detail_key"):
            seen["detail_key"] = key
            seen["detail"] = (job, status)
            detail.refresh()

    seen["jobs"] = job_rows()
    seen["detail"] = detail_data()
    seen["detail_key"] = detail_key(*seen["detail"])
    jobs()
    detail()
    ui.timer(2.0, tick)


# --- results ------------------------------------------------------------------------------
_RUN_NAME = re.compile(r"^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})\d{2}_(.+)$")


def _run_label(name: str) -> str:
    """'20261120-144811_ui' -> '2026-11-20 14:48 · ui' (other names unchanged)."""
    match = _RUN_NAME.match(name)
    if not match:
        return name
    y, mo, d, h, mi, rest = match.groups()
    return f"{y}-{mo}-{d} {h}:{mi} · {rest}"


def _result_table(frame: pd.DataFrame, rows: int = 200) -> None:
    """A result table: column names as given, numbers right-aligned (4 significant digits
    on screen; the CSV keeps full precision)."""
    numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    table = theme.data_table(
        theme.frame_rows(frame, rows, missing=None),
        [(str(c), str(c)) for c in frame.columns],
        row_key="_key",
        numeric=[str(c) for c in numeric],
    )
    for column in table.columns:
        if column["name"] in numeric:
            column[":format"] = (
                "v => (typeof v === 'number' && !Number.isInteger(v))"
                " ? String(Number(v.toPrecision(4))) : v"
            )
    table.update()


def _number(value: Any, digits: int = 2) -> str:
    """A number of the summary on screen ("?" when it is missing or NaN)."""
    if not isinstance(value, int | float) or value != value:
        return "?"
    return f"{value:.{digits}f}"


def _how_params(entry: dict[str, Any]) -> dict[str, str]:
    """This run's parameters for the ``{placeholders}`` of the explanations."""
    auc = entry.get("auc") or {}
    perm = entry.get("permutation") or {}
    return {
        "n_boot": str(auc.get("n_boot", "?")),
        "ci_method": str((entry.get("classification") or {}).get("ci_method") or "?"),
        "n": str(perm.get("n", "?")),
        "mode": str(perm.get("mode", "?")),
        "unit": str(perm.get("unit", "?")),
    }


def _names() -> dict[str, str]:
    """Measure and figure names (translated when drawn: the language can change)."""
    return {
        "sensitivity": tr("Sensitivity"),
        "specificity": tr("Specificity"),
        "roc": tr("ROC curve"),
        "calibration": tr("Calibration curve"),
        "permutation": tr("Permutation test"),
    }


def _group_sizes(entry: dict[str, Any]) -> str:
    """'{case}: 3 persons (6 measurements) · ...' ('' when the counts are missing)."""
    persons, rows = entry.get("persons") or {}, entry.get("measurements") or {}
    if persons.get("case") is None or persons.get("control") is None:
        return ""
    sizes = {"case": entry["case"], "control": entry["control"]}
    sizes |= {"a": persons["case"], "b": persons["control"]}
    if rows.get("case") is None or rows == persons:
        return tr("{case}: {a} persons · {control}: {b} persons", **sizes)
    return tr(
        "{case}: {a} persons ({ma} measurements) · {control}: {b} persons ({mb} measurements)",
        ma=rows["case"],
        mb=rows["control"],
        **sizes,
    )


def _key_numbers(entry: dict[str, Any], names: dict[str, str], how: dict[str, str]) -> None:
    """AUC with CI, sensitivity, specificity, calibration, Brier, permutation p - each
    with its "?" (missing measures are left out)."""
    auc = entry.get("auc")
    measures = (entry.get("classification") or {}).get("measures") or {}
    calibration = entry.get("calibration") or {}
    perm = entry.get("permutation")

    def ci(level: Any, lo: Any, hi: Any) -> str:
        return tr("{level} % CI {lo} to {hi}", level=level, lo=_number(lo), hi=_number(hi))

    with ui.element("div").classes("bl-stats"):
        if auc:
            theme.stat(
                _number(auc.get("value")),
                tr("AUC"),
                sub=ci(round(100 * auc.get("level", 0.95)), auc.get("ci_low"), auc.get("ci_high")),
                explanation=EXPLAIN["auc"],
                sub_explanation=EXPLAIN["auc_ci"],
                **how,
            )
        for key in ("sensitivity", "specificity"):
            if m := measures.get(key):
                theme.stat(
                    _number(m.get("estimate")),
                    names[key],
                    # 95 % intervals: ml.evaluate.classification_with_ci
                    sub=ci(95, m.get("ci_low"), m.get("ci_high")),
                    explanation=EXPLAIN[key],
                    **how,
                )
        if calibration.get("calibration_slope") is not None:
            theme.stat(
                _number(calibration["calibration_slope"]),
                tr("Calibration slope"),
                sub=tr(
                    "intercept {value}", value=_number(calibration.get("calibration_intercept"))
                ),
                explanation=EXPLAIN["calibration"],
            )
        if calibration.get("brier") is not None:
            theme.stat(
                _number(calibration["brier"], 3),
                tr("Brier score"),
                sub=tr("reference {value}", value=_number(calibration.get("brier_reference"), 3)),
                explanation=EXPLAIN["brier"],
            )
        if perm and perm.get("p") is not None:
            full, n = perm.get("mode") == "full", perm.get("n", "?")
            theme.stat(
                f"{perm['p']:.3g}",
                tr("Permutation p"),
                sub=tr("{n} label shuffles", n=n)
                if full
                else tr("{n} label shuffles; approximate", n=n),
                warn=not full,
                explanation=EXPLAIN["permutation"],
                **how,
            )


def _comparison(root: Path, run_name: str, entry: dict[str, Any]) -> None:
    """Floors 1 and 2 of one comparison (docs/CONCEPT.md §5.3) from its summary entry:
    headline, evidence status, key numbers, icon arrays, figures."""
    names, how = _names(), _how_params(entry)
    evidence = entry["evidence"]
    title = tr("{case} vs {control}", case=entry["case"], control=entry["control"])
    with theme.section(title, entry.get("model") or ""):
        with ui.column().classes("gap-2 w-full"):
            for number, sentence in enumerate(entry["headline"]):
                ui.label(say(sentence)).classes("bl-headline" if number == 0 else "")
            if sizes := _group_sizes(entry):
                ui.label(sizes).classes("bl-help")
        with ui.column().classes("gap-1 w-full"):
            with ui.row().classes("items-center gap-1 no-wrap"):
                kind = "warning" if evidence["status"] == "warnings" else "neutral"
                theme.status_chip(say(evidence["label"]), kind)
                theme.explain_button(EXPLAIN["evidence"])
            for warning in evidence["warnings"]:
                theme.status_line(say(warning), "warning")

        if entry.get("health"):
            with theme.group(tr("Data check")):
                health_view(entry["health"], entry["case"], entry["control"])

        with theme.group(tr("Key figures")):
            _key_numbers(entry, names, how)
            if entry["icons"]:
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.label(tr("Out of 100")).classes("bl-label")
                    theme.explain_button(EXPLAIN["icon_array"])
                with ui.element("div").classes("bl-tiles"):
                    for row in entry["icons"]:
                        sentence = say(row["sentence"])
                        with ui.column().classes("bl-tile gap-2"):
                            ui.label(names[row["measure"]]).classes("bl-label")
                            theme.icon_array(row["x"], sentence)
                            ui.label(sentence).classes("bl-help")
            figures = [f for f in entry["figures"] if shareable_file(root, run_name, f["path"])]
            if figures:
                with ui.element("div").classes("bl-tiles"):
                    for fig in figures:
                        about = EXPLAIN.get(f"{fig['kind']}_figure")
                        theme.figure(
                            figure_url(root, run_name, fig["path"]),
                            fig["title"],
                            names.get(fig["kind"], fig["title"]),
                            tr(about.what) if about else "",
                            about,
                            **how,
                        ).mark(f"figure-{fig['kind']}")
        _structure(root, run_name, entry)


def _p_value(value: Any) -> str:
    if not isinstance(value, int | float) or value != value:
        return "?"
    return "< 0.001" if value < 0.001 else f"{value:.3f}"


def _p_text(value: Any) -> str:
    """'p < 0.001' / 'p = 0.012' / 'p = ?'."""
    shown = _p_value(value)
    return f"p {shown}" if shown.startswith("<") else f"p = {shown}"


def _structure(root: Path, run_name: str, entry: dict[str, Any]) -> None:
    """Structure of the data (descriptive): PERMANOVA / PERMDISP and the PCA figures."""
    perm = entry.get("permanova")
    figures = [
        f for f in entry.get("structure_figures") or [] if shareable_file(root, run_name, f["path"])
    ]
    if not perm and not figures:
        return
    colour = {"group": tr("by group"), "device": tr("by device"), "month": tr("by month")}
    with theme.group(tr("Structure of the data")):
        if perm:
            with ui.element("div").classes("bl-stats"):
                theme.stat(
                    _number(perm.get("r2")),
                    tr("Share between the groups (R2)"),
                    sub=_p_text(perm.get("p")),
                    explanation=EXPLAIN["permanova"],
                )
                if perm.get("dispersion_p") is not None:
                    theme.stat(
                        _p_value(perm.get("dispersion_p")),
                        tr("p, difference in spread"),
                        explanation=EXPLAIN["permanova"],
                    )
        if figures:
            about = EXPLAIN["pca_figure"]
            with ui.element("div").classes("bl-tiles"):
                for fig in figures:
                    name = str(fig.get("colour", ""))
                    theme.figure(
                        figure_url(root, run_name, fig["path"]),
                        fig["title"],
                        tr("PCA {colour}", colour=colour.get(name, name)),
                        tr(about.what),
                        about,
                    ).mark(f"figure-pca-{name}")


def _data_overview(root: Path, run_name: str, data: dict[str, Any]) -> None:
    """What the data set holds and what the curves look like (descriptive, per cohort)."""
    texts = {
        "data_dates": (tr("Measurement dates"), tr("When each cohort was measured.")),
        "data_curves": (
            tr("Sensor curves"),
            tr("Median and middle half of the persons per cohort."),
        ),
        "data_baseline_time": (
            tr("Sensor baselines over time"),
            tr("Resting value of every sensor over the measurement dates."),
        ),
        "data_drift_all": (
            tr("Response over time"),
            tr("End value of every sensor and the total signal over the dates, per device."),
        ),
        "data_drift_groups": (
            tr("Response over time by group"),
            tr("The same values, one colour per group."),
        ),
        "data_structure_all": (
            tr("Structure of the curves"),
            tr("Principal components per device, coloured by month."),
        ),
        "data_structure_groups": (
            tr("Structure of the curves by group"),
            tr("The same components, one colour per group."),
        ),
    }

    def tiles(items: list[dict[str, Any]]) -> None:
        with ui.element("div").classes("bl-tiles"):
            for item in items:
                path = item.get("path")
                if not path or not shareable_file(root, run_name, path):
                    continue
                title, caption = texts.get(item["kind"], (item["title"], ""))
                theme.figure(
                    figure_url(root, run_name, path),
                    title,
                    title,
                    caption,
                    EXPLAIN.get(f"{item['kind']}_figure"),
                ).mark(item["kind"])

    figures = data.get("figures") or []
    blind = [f for f in figures if f.get("kind") in DATA_FIGURES_BLIND]
    grouped = [f for f in figures if f.get("kind") not in DATA_FIGURES_BLIND]
    with theme.section(tr("Data"), tr("What the data hold, per group - before any model")):
        with ui.element("div").classes("bl-stats"):
            for row in data.get("cohorts") or []:
                theme.stat(
                    str(row.get("persons", "?")),
                    tr("persons in {cohort}", cohort=row.get("cohort", "?")),
                    sub=tr(
                        "{n} measurements · {first} to {last}",
                        n=row.get("measurements", "?"),
                        first=row.get("first", "?"),
                        last=row.get("last", "?"),
                    ),
                )
        quality = data.get("quality") or []
        if quality:
            _data_quality(quality)
        curves = data.get("curves") or {}
        if curves:
            _curve_explorer(root, run_name, curves)
        if blind:
            with theme.group(tr("Without groups")):
                tiles(blind)
        if grouped:
            with theme.group(tr("By group")):
                holder = ui.column().classes("gap-3 w-full")

                def show_groups() -> None:  # only on request: the blind view comes first
                    button.delete()
                    with holder:
                        theme.status_line(_group_choice_note(), "warning")
                        tiles(grouped)

                with holder:
                    button = theme.action(
                        tr("Show the figures by group"), show_groups, icon="groups"
                    ).mark("data-by-group")


def _group_choice_note() -> str:
    """The note above every view of the data by group (dev log U9 D)."""
    return tr(
        "Choices made after looking at group differences (e.g. which seconds "
        "or sensors to use) depend on the outcome and belong inside the "
        "cross-validation - make them in the view without groups."
    )


def _data_quality(rows: list[dict[str, Any]]) -> None:
    """Data quality of the recordings per device (counts; dev log U11 A3)."""
    with theme.group(tr("Data quality of the recordings")), ui.element("div").classes("bl-stats"):
        for row in rows:
            findings = sum(
                int(row.get(k) or 0)
                for k in ("with a gap", "with a constant sensor", "non-finite values")
            )
            theme.stat(
                str(row.get("recordings", "?")),
                tr("recordings on {device}", device=row.get("device", "?")),
                sub=tr(
                    "length {length} · gaps {gaps} · constant sensor {constant} · "
                    "non-finite {nonfinite}",
                    length=row.get("length (s)", "?"),
                    gaps=row.get("with a gap", "?"),
                    constant=row.get("with a constant sensor", "?"),
                    nonfinite=row.get("non-finite values", "?"),
                ),
                warn=findings > 0,
            )


def curve_series(frame: pd.DataFrame, sensor: str, by: str) -> list[dict[str, Any]]:
    """ECharts series of one sensor: per level of ``by`` the median (solid) and the
    quartiles (thin, dashed) under one legend name, so the legend toggles all three."""
    from breathlab.report.figures import PALETTE

    series: list[dict[str, Any]] = []
    part = frame[frame["sensor"] == sensor]
    for i, (level, one) in enumerate(part.groupby(by, sort=True)):
        one = one.sort_values("t")
        colour = PALETTE[i % len(PALETTE)]
        name = f"{level} ({int(one['persons'].iloc[0])})"
        for column, width, kind in (
            ("median", 2.5, "solid"),
            ("q1", 1, "dashed"),
            ("q3", 1, "dashed"),
        ):
            series.append(
                {
                    "type": "line",
                    "name": name,
                    "showSymbol": False,
                    "lineStyle": {"width": width, "type": kind, "color": colour},
                    "itemStyle": {"color": colour},
                    "data": [
                        [int(t), float(v)] for t, v in zip(one["t"], one[column], strict=True)
                    ],
                }
            )
    return series


def _curve_explorer(root: Path, run_name: str, curves: dict[str, str]) -> None:
    """Sensor curves to explore: first without the groups (per device), for choices
    such as the seconds to use; then by group (dev log U9 D)."""
    files = {k: shareable_file(root, run_name, v) for k, v in curves.items()}
    frames = {k: pd.read_csv(p) for k, p in files.items() if p is not None}
    if not frames:
        return
    sensors = sorted(set(next(iter(frames.values()))["sensor"].astype(str)))
    state = {"sensor": sensors[0], "view": "all" if "all" in frames else "groups"}

    @ui.refreshable
    def chart() -> None:
        frame = frames.get(state["view"])
        if frame is None:
            return
        by = "device" if state["view"] == "all" else "cohort"
        options = {
            "animation": False,
            "tooltip": {"trigger": "axis"},
            "legend": {"type": "scroll", "top": 0},
            "grid": {"left": 64, "right": 32, "top": 48, "bottom": 40},
            "xAxis": {"type": "value", "name": "s"},
            "yAxis": {"type": "value", "name": "G/G0", "scale": True},
            "series": curve_series(frame, state["sensor"], by),
        }
        if state["view"] == "groups":
            theme.status_line(_group_choice_note(), "warning")
        ui.echart(options).classes("w-full").style("height: 380px").mark(
            f"curve-chart-{state['view']}"
        )

    def set_view(value: str) -> None:
        state["view"] = value
        chart.refresh()

    def set_sensor(value: str) -> None:
        state["sensor"] = value
        chart.refresh()

    with theme.group(tr("Explore the sensor curves")):
        ui.label(
            tr(
                "Median (solid) and middle half of the persons (dashed) per second; the "
                "number of persons in brackets. Without groups: one line per device."
            )
        ).classes("bl-help")
        with ui.row().classes("items-center gap-3"):
            views = {"all": tr("Without groups"), "groups": tr("By group")}
            ui.toggle(
                {k: v for k, v in views.items() if k in frames},
                value=state["view"],
                on_change=lambda e: set_view(e.value),
            ).mark("curve-view")
            ui.select(
                sensors,
                value=state["sensor"],
                label=tr("Sensor"),
                on_change=lambda e: set_sensor(e.value),
            ).classes("w-40").mark("curve-sensor")
        chart()


def _agreement(root: Path, run_name: str, agreement: dict[str, Any]) -> None:
    """Replicate agreement of the run (computed before any comparison)."""
    with theme.section(
        tr("Repeat measurements"), tr("How well repeats of the same occasion agree")
    ):
        with ui.element("div").classes("bl-stats"):
            theme.stat(
                _number(agreement.get("icc_median")),
                tr("ICC, median over the features"),
                sub=tr(
                    "quartiles {q1} to {q3} · {n} occasions",
                    q1=_number(agreement.get("icc_q1")),
                    q3=_number(agreement.get("icc_q3")),
                    n=agreement.get("occasions", "?"),
                ),
                explanation=EXPLAIN["replicates"],
            )
            bands = agreement.get("bands") or {}
            words = {
                "poor": tr("poor"),
                "moderate": tr("moderate"),
                "good": tr("good"),
                "excellent": tr("excellent"),
            }
            for band, share in bands.items():
                theme.stat(
                    f"{100 * share:.0f} %", tr("features {band}", band=words.get(band, band))
                )
            offset = agreement.get("features_with_offset")
            if offset is not None:
                theme.stat(
                    str(offset),
                    tr("features with a systematic difference between the repeats"),
                    warn=offset > 0,
                    explanation=EXPLAIN["replicates"],
                )
        path = agreement.get("figure")
        if path and shareable_file(root, run_name, path):
            with ui.element("div").classes("bl-tiles"):
                theme.figure(
                    figure_url(root, run_name, path),
                    tr("Bland-Altman plot of the total signal"),
                    tr("Bland-Altman plot"),
                    tr("Difference between the two repeats against their mean."),
                )


def compare_choices(root: Path, current: str, own: list[str]) -> dict[str, str]:
    """Runs to compare ``current`` with: the open project's runs (newest first), then the
    runs of other projects in the same results folder, named with their project (R9)."""
    from breathlab.runs import RunDir

    choices = {name: _run_label(name) for name in own if name != current}
    if root.is_dir():
        for folder in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
            if folder.name == current or folder.name in choices:
                continue
            project = RunDir(folder).read_manifest().get("project")
            if not project:
                continue  # not a run folder of breathlab
            choices[folder.name] = tr(
                "{run} · project {project}", run=_run_label(folder.name), project=project
            )
    return choices


def compare_dialog(root: Path, run_a: Path, others: dict[str, str]) -> None:
    """What differs between this run and another one: settings and key results."""
    from breathlab.compare import compare_runs

    with ui.dialog() as dialog, theme.dialog_card(tr("Compare runs"), width="56rem"):
        body = ui.column().classes("w-full gap-3")

        def show(other: str) -> None:
            body.clear()
            diff = compare_runs(run_a, root / other)
            with body:
                ui.label(tr("A: {run}", run=_run_label(run_a.name))).classes("bl-help")
                ui.label(tr("B: {run}", run=_run_label(other))).classes("bl-help")
                ui.label(tr("Settings that differ")).classes("bl-h3")
                if diff["settings"]:
                    _result_table(pd.DataFrame(diff["settings"]).astype(str))
                else:
                    ui.label(tr("No setting differs.")).classes("bl-help")
                ui.label(tr("Results")).classes("bl-h3")
                evidence = {"clean": tr("no warnings"), "warnings": tr("with warnings")}
                rows = [
                    {
                        "comparison": row["contrast"],
                        "run": side.upper(),
                        "AUC": _number((row[side] or {}).get("auc")),
                        "CI": " - ".join(_number(v) for v in (row[side] or {}).get("ci") or []),
                        "evidence": evidence.get((row[side] or {}).get("evidence"), "-"),
                    }
                    for row in diff["results"]
                    for side in ("a", "b")
                ]
                if rows:
                    _result_table(pd.DataFrame(rows))

        first = next(iter(others))
        theme.select_field(
            tr("Compare with"),
            others,
            first,
            with_input=len(others) > 15,
            on_change=lambda e: show(e.value),
        )
        show(first)
        with theme.footer():
            theme.action(tr("Close"), dialog.close, kind="quiet")
    dialog.on("hide", lambda _e: dialog.delete())
    dialog.open()


def active_jobs(ctx: Ctx) -> list[int]:
    """Jobs whose progress the Results stage shows first: the ones just started on this
    page, else the project's newest job while it is queued, running or failed."""
    from breathlab.ui.app import _project_jobs

    started = list(ctx.cache.get("last_jobs") or [])
    if started:
        return started
    latest = max(_project_jobs(ctx), key=lambda j: j.id, default=None)
    if latest is not None and (not latest.state.finished or latest.state.value == "failed"):
        return [latest.id]
    return []


def running_jobs(ctx: Ctx) -> list[int]:
    """Jobs of the project that are queued or running now."""
    from breathlab.ui.app import _project_jobs

    return [job.id for job in _project_jobs(ctx) if not job.state.finished]


def run_again(ctx: Ctx, run_dir: Path) -> int:
    """Queue the exact settings of an earlier run again (a new run folder; the old run
    is never overwritten)."""
    resolved = RunDir(run_dir).read_config()
    loaded = ctx.state.loaded
    job = _enqueue(
        resolved,
        name=str(resolved.get("name") or run_dir.name),
        project=str((resolved.get("project") or {}).get("name") or "default"),
        base_dir=loaded.base_dir if loaded is not None else run_dir,
        source=ctx.state.path,
    )
    ctx.cache["last_jobs"] = [job]
    return job


def check_reproducibility(ctx: Ctx, run_dir: Path) -> int | None:
    """Queue the run's settings once more without the cache and remember the job, so the
    run's page shows whether every result table is identical (dev log R9)."""
    from breathlab import reproduce
    from breathlab.config import ConfigError

    try:
        repeat = reproduce.repeat_config(run_dir)
    except (FileNotFoundError, ConfigError) as exc:
        ui.notify(
            tr("The settings of this run cannot be run again: {why}", why=str(exc)),
            type="warning",
            multi_line=True,
        )
        return None
    job = _enqueue(
        repeat.resolved,
        name=str(repeat.resolved.get("name") or run_dir.name),
        project=repeat.loaded.config.project.name,
        base_dir=repeat.base_dir,
        source=repeat.source,
    )
    reproduce.record(run_dir, job)
    ctx.cache["last_jobs"] = [job]
    return job


def reproducibility(run_dir: Path) -> None:
    """The answer of the last reproducibility check of this run, if there is one."""
    from breathlab import reproduce

    found = reproduce.status(run_dir)
    if found is None:
        return
    result = found["result"]
    with ui.column().classes("w-full gap-1").mark("reproducibility"):
        if found["original"] != run_dir.resolve():
            ui.label(
                tr(
                    "This run repeats {run} without the cache.",
                    run=_run_label(found["original"].name),
                )
            ).classes("bl-help")
        if result is None:
            words = {
                "queued": tr("Reproducibility check: waiting (job {id})."),
                "running": tr("Reproducibility check: running (job {id})."),
            }
            text = words.get(found["state"]) or tr(
                "Reproducibility check: the repeated run did not finish (job {id}, {state}).",
            )
            kind = "neutral" if found["state"] in words else "warning"
            theme.status_line(text.format(id=found["job"], state=tr(found["state"])), kind)
            return
        tables = result["tables"]
        if result["identical"]:
            theme.status_line(
                tr(
                    "Reproducible: all {n} result tables identical in a run without the cache.",
                    n=len(tables["identical"]),
                ),
                "positive",
            )
        else:
            differ = len(tables["different"]) + len(tables["only_original"])
            differ += len(tables["only_again"])
            theme.status_line(
                tr(
                    "Not identical: {n} of {total} result tables differ in a run without "
                    "the cache.",
                    n=differ,
                    total=differ + len(tables["identical"]),
                ),
                "warning",
            )
            for name in [*tables["different"], *tables["only_original"], *tables["only_again"]][
                :20
            ]:
                ui.label(name).classes("bl-help bl-mono")
        if not result["inputs_same"]:
            ui.label(tr("The input files differ from those of the original run.")).classes(
                "bl-help"
            )
        old, new = result["breathlab"]
        if old != new:
            ui.label(tr("breathlab {old} -> {new}", old=old, new=new)).classes("bl-help")
        for name, (old, new) in list(result["packages"].items())[:10]:
            ui.label(f"{name} {old} -> {new}").classes("bl-help bl-mono")


def submit_variant(ctx: Ctx, run_dir: Path, resolved: dict[str, Any]) -> int:
    """Queue one sensitivity variant of the run ``run_dir`` (dev log U14 A)."""
    loaded = ctx.state.loaded
    job = _enqueue(
        resolved,
        name=str(resolved.get("name") or run_dir.name),
        project=str((resolved.get("project") or {}).get("name") or "default"),
        base_dir=loaded.base_dir if loaded is not None else run_dir,
        source=ctx.state.path,
    )
    ctx.cache["last_jobs"] = [*(ctx.cache.get("last_jobs") or []), job]
    ctx.changed()
    return job


def run_settings_differ(ctx: Ctx, run_dir: Path) -> bool:
    """The run's settings are not the project's current ones."""
    import yaml

    loaded = ctx.state.loaded
    snapshot = RunDir(run_dir).read_config()
    if loaded is None or not snapshot:
        return True
    current = yaml.safe_load(yaml.safe_dump(loaded.resolved, default_flow_style=False)) or {}
    ignore = ("name",)  # one run per comparison renames the run
    return {k: v for k, v in snapshot.items() if k not in ignore} != {
        k: v for k, v in current.items() if k not in ignore
    }


def copy_and_change(ctx: Ctx, run_dir: Path) -> None:
    """Open Check & start with the settings of ``run_dir`` (asks before replacing the
    project's current settings)."""

    if not run_settings_differ(ctx, run_dir):
        ui.navigate.to("/plan")
        return

    def load() -> None:
        ctx.state.raw = RunDir(run_dir).read_config()
        ctx.state._changed()
        ctx.changed()
        dialog.close()
        ui.navigate.to("/plan")

    with (
        ui.dialog() as dialog,
        theme.dialog_card(tr("Use the settings of this run?"), width="34rem"),
    ):
        ui.label(
            tr(
                "The project's current settings differ from this run. They are replaced by "
                "the settings of this run (templates written out step by step); nothing is "
                "saved until you start or save."
            )
        )
        with theme.footer():
            theme.action(tr("Cancel"), dialog.close, kind="quiet")
            theme.action(tr("Use these settings"), load, kind="primary")
    dialog.open()


def run_page(ctx: Ctx) -> None:
    """Screen 3, Run (dev log R5): the progress of the analyses just started, then the
    queue and history, then the computing power (dev log R8)."""
    from breathlab.ui import resources_view
    from breathlab.ui.guide import job_progress

    active = active_jobs(ctx)
    if active:
        with theme.section(tr("Current analysis"), tr("Progress of the analysis you started")):
            job_progress(ctx, active)
    runs_page(ctx)
    resources_view.render()  # the cores of this computer (dev log R8)


def project_runs(ctx: Ctx, root: Path) -> list[Path]:
    """The run folders of the open project, newest first (all runs without a project)."""
    from breathlab.runs import RunDir

    if not root.is_dir():
        return []
    runs = sorted((p for p in root.glob("*") if p.is_dir()), reverse=True)
    config = ctx.state.config
    if config is None or ctx.state.path is None:  # no project open: every run
        return runs
    name = config.project.name
    return [run for run in runs if RunDir(run).read_manifest().get("project") == name]


def _tables(run_dir: Path) -> None:
    """Every result table with copy and CSV download, and a filter over the titles
    (as ``breathlab results --grep``; dev log R14)."""
    wanted: dict[str, str] = {"text": ""}

    @ui.refreshable
    def listing() -> None:
        found = report_tables(run_dir, wanted["text"] or None)
        if not found:
            ui.label(tr("No table title contains this.")).classes("bl-help")
        for path, entry in found:
            frame = pd.read_csv(path)
            with theme.group(entry["title"]):
                with ui.row().classes("items-center gap-2"):
                    rows, cols = len(frame), len(frame.columns)
                    ui.label(tr("Rows: {rows} · columns: {cols}", rows=rows, cols=cols)).classes(
                        "bl-help"
                    )
                    theme.icon_button(
                        "content_copy",
                        tr("Copy (tab-separated, for a spreadsheet)"),
                        lambda f=frame: (
                            ui.clipboard.write(f.to_csv(sep="\t", index=False)),
                            ui.notify(tr("Table copied.")),
                        ),
                    ).mark(f"copy-{path.stem}")
                    theme.icon_button(
                        "download",
                        tr("Download as CSV"),
                        lambda p=path: ui.download(p, filename=f"{run_dir.name}_{p.name}"),
                    ).mark(f"csv-{path.stem}")
                if entry.get("notes"):
                    ui.label(entry["notes"]).classes("bl-help")
                _result_table(frame)

    def changed(value: str) -> None:
        wanted["text"] = value or ""
        listing.refresh()

    ui.input(tr("Filter the tables by title"), on_change=lambda e: changed(e.value)).props(
        "dense outlined clearable debounce=300"
    ).classes("bl-w-m").mark("table-filter")
    listing()


def _run_title(run_dir: Path) -> str:
    """The run in the list: its time and name, and the user's own name (R14)."""
    label = read_label(run_dir)
    own = label.get("name")
    text = _run_label(run_dir.name) + (f" · {own}" if own else "")
    return text + (" · " + tr("archived") if label.get("archived") else "")


def _plan_text(plan: dict[str, Any] | None) -> str:
    """Which locked plan the run followed (dev log R14)."""
    if not plan:
        return tr("not locked")
    if plan.get("follows"):
        return tr("version {v}, followed", v=plan.get("version"))
    return tr("version {v}, deviates", v=plan.get("version"))


def _duration(manifest: dict[str, Any]) -> str:
    """How long a finished run took, with the cores it had (dev log R13)."""
    took = _elapsed({"started": manifest.get("created"), "ended": manifest.get("ended")}, 0.0)
    if took is None or not manifest.get("ended"):
        return ""
    cores = (manifest.get("resources") or {}).get("budget")
    text = timing.duration_text(took)
    return tr("{duration} on {n} cores", duration=text, n=cores) if cores else text


def _step_times(manifest: dict[str, Any]) -> None:
    """The steps that took longest (the basis of later estimates)."""
    nodes = manifest.get("nodes") or {}
    timed = sorted(
        ((n, e["seconds"]) for n, e in nodes.items() if e.get("seconds") is not None),
        key=lambda item: -item[1],
    )
    if not timed:
        return
    with theme.expansion_section(tr("Time per step"), tr("{n} steps computed", n=len(timed))):
        theme.data_table(
            [{"step": n, "time": timing.duration_text(sec)} for n, sec in timed],
            [("step", tr("Step")), ("time", tr("Time"))],
            row_key="step",
            max_height="16rem",
        ).props("hide-bottom").mark("step-times")


def _results_actions(
    ctx: Ctx,
    root: Path,
    runs: list[Path],
    run_dir: Path,
    reports: list[Path],
    redraw: Callable[[], None],
) -> None:
    """The actions of a run in groups (CONCEPT 13.1, dev log R14): the report, repeat,
    compare and validate, and the run itself."""
    from breathlab.ui.validate import can_freeze, freeze_run, package_meta, validate_dialog

    name = run_dir.name
    report: list[tuple[str, Callable[..., Any], str, str | None]] = []
    if reports:
        theme.action(
            tr("Open the report in a new tab"),
            lambda: ui.navigate.to(f"/report/{name}", new_tab=True),
            kind="secondary",
            icon="open_in_new",
        )

        async def pdf() -> None:  # M25 C: made on request
            from breathlab.report.pdf import PdfError, report_pdf

            ui.notify(tr("Making the PDF ..."), type="info")
            try:
                path = await asyncio.to_thread(report_pdf, run_dir)
            except PdfError as exc:
                ui.notify(str(exc), type="warning", multi_line=True)
                return
            ui.download(path, filename=f"{name}_report.pdf")

        report.append((tr("Download PDF"), pdf, "download-pdf", "picture_as_pdf"))
    theme.action_menu(tr("Report"), report, icon="description")

    repeat: list[tuple[str, Callable[..., Any], str, str | None]] = []
    if (run_dir / "config.yaml").is_file():

        def again() -> None:
            job = run_again(ctx, run_dir)
            ui.notify(tr("Analysis started (job {id}).", id=job), type="positive")
            ctx.changed()
            ui.navigate.reload()

        def check() -> None:
            job = check_reproducibility(ctx, run_dir)
            if job is not None:
                ui.notify(tr("Reproducibility check started (job {id}).", id=job), type="positive")
                ctx.changed()
                ui.navigate.reload()

        repeat += [
            (tr("Run again"), again, "run-again", "replay"),
            (tr("Check reproducibility"), check, "reproduce", "fact_check"),
            (
                tr("Copy and change"),
                lambda: copy_and_change(ctx, run_dir),
                "copy-change",
                "edit_note",
            ),
        ]
    theme.action_menu(tr("Repeat"), repeat, icon="replay")

    validate: list[tuple[str, Callable[..., Any], str, str | None]] = []
    own = [r.name for r in runs]
    if any(p.is_dir() and p.name != name for p in root.iterdir()):

        def compare() -> None:
            choices = compare_choices(root, name, own)
            if choices:
                compare_dialog(root, run_dir, choices)
            else:
                ui.notify(tr("No other run to compare with."), type="info")

        validate.append((tr("Compare with ..."), compare, "compare", "compare_arrows"))
    found = extend_view.options(run_dir)  # models added to a finished analysis (R12)
    if any(o.reason is None for o in found):
        validate.append(
            (
                tr("Add models ..."),
                lambda: extend_view.dialog(ctx, run_dir, found),
                "add-models",
                "add_chart",
            )
        )
    meta = package_meta(run_dir)  # frozen model (dev log M10 D): make one, or validate it
    if meta is not None:
        validate.append(
            (
                tr("Validate this model"),
                lambda: validate_dialog(ctx, run_dir, meta),
                "validate",
                "verified",
            )
        )
    elif can_freeze(run_dir):

        def freeze() -> None:
            job = freeze_run(ctx, run_dir)
            ui.notify(
                tr("Final model started (job {id}); the other steps come from the cache.", id=job),
                type="positive",
            )
            ctx.changed()
            ui.navigate.reload()

        validate.append((tr("Freeze this model"), freeze, "freeze", "ac_unit"))
    theme.action_menu(tr("Compare and validate"), validate, icon="compare_arrows")
    run_menu(ctx, run_dir, redraw)
    # figure styles (dev log M29): draw the figures again, show a saved style
    style_actions(run_dir, redraw)


def results_page(ctx: Ctx) -> None:
    from breathlab.ui.sensitivity_view import results_section

    root = ctx.runs_root()
    runs = project_runs(ctx, root)
    theme.intro(T["results_help"])
    if running_jobs(ctx):
        with ui.row().classes("items-center gap-2"):
            theme.status_line(tr("An analysis of this project is running."), "neutral")
            theme.action(
                tr("Show its progress"), lambda: ui.navigate.to("/run"), kind="quiet"
            ).mark("to-run")

    if not runs:
        _empty_card(
            "insights",
            tr("No results yet"),
            tr("Finished analyses appear here with their report and result tables."),
            tr("Go to the plan"),
            lambda: ui.navigate.to("/plan"),
        ).tooltip(tr("Results folder: {folder}", folder=root))
        return

    def show(name: str | None) -> None:
        area.clear()
        report_slot.clear()
        if not name:
            return
        run_dir = root / name
        reports = sorted(run_dir.glob("shareable/*/report.html"))
        with report_slot:
            _results_actions(ctx, root, runs, run_dir, reports, lambda n=name: show(n))
        with area:
            run = RunDir(run_dir)
            if run.manifest_file.is_file():
                data = run.read_manifest()
                with ui.row().classes("items-center gap-6"):
                    run_state = str(data.get("state") or "")
                    if run_state:
                        theme.status_chip(tr(run_state), _JOB_KIND.get(run_state, "info"))
                    _definition_row(
                        [
                            (tr("Created"), _when(data.get("created"))),
                            (tr("Ended"), _when(data.get("ended"))),
                            (tr("Duration"), _duration(data)),
                            (tr("Plan"), _plan_text(data.get("plan"))),
                            (tr("Seed"), str(data.get("seed", ""))),
                        ]
                    )
                label = read_label(run_dir)
                if label.get("name") or label.get("note"):
                    with ui.column().classes("gap-0").mark("run-own-label"):
                        if label.get("name"):
                            ui.label(label["name"]).classes("bl-label")
                        if label.get("note"):
                            ui.label(label["note"]).classes("bl-help").style(
                                "white-space: pre-wrap"
                            )
                _step_times(data)
                source, later = extend_view.related(root, run_dir)
                if source:
                    theme.status_line(
                        tr(
                            "Adds models to run {run}: {models}.",
                            run=_run_label(source),
                            models=", ".join((data.get("extends") or {}).get("added") or []),
                        ),
                        "neutral",
                    )
                for other in later:
                    theme.status_line(
                        tr("Models were added to this run in run {run}.", run=_run_label(other)),
                        "neutral",
                    )
            reproducibility(run_dir)
            comparisons = read_results(run_dir)
            if not reports:
                theme.hint(tr("No report in this run (add a report.html step)."), icon="info")
            elif comparisons is None:
                theme.hint(
                    tr("This run has no summary (older version): only its tables are shown."),
                    icon="info",
                )
            overview = read_section(run_dir, "data")
            if overview:
                _data_overview(root, name, overview)
            agreement = read_agreement(run_dir)
            if agreement:
                _agreement(root, name, agreement)
            quality = read_section(run_dir, "quality")
            if quality:
                quality_section(
                    quality,
                    lambda path, name=name: (
                        figure_url(root, name, path) if shareable_file(root, name, path) else None
                    ),
                )
            for entry in comparisons or []:
                _comparison(root, name, entry)
            results_section(
                ctx, root, run_dir, lambda resolved, d=run_dir: submit_variant(ctx, d, resolved)
            )
            further = read_section(run_dir, "further")
            if further:
                further_section(further)
            entries = report_tables(run_dir)
            if entries:
                with theme.expansion_section(
                    tr("Details: all tables"),
                    tr("{n} result tables", n=len(entries)),
                    opened=not comparisons,
                ):
                    _tables(run_dir)

    archived = [r for r in runs if read_label(r).get("archived")]
    listed = runs if ctx.cache.get("show_archived") else [r for r in runs if r not in archived]

    def show_archived(value: bool) -> None:
        ctx.cache["show_archived"] = value
        ui.navigate.reload()

    with ui.row().classes("w-full items-end justify-between gap-4 no-wrap"):
        with ui.column().classes("gap-1"):
            if listed:
                with ui.element("div").classes("bl-w-m"):
                    theme.select_field(
                        tr("Run"),
                        {r.name: _run_title(r) for r in listed},
                        listed[0].name,
                        help=tr("{n} runs, newest first", n=len(listed)),
                        on_change=lambda e: show(e.value),
                    ).mark("run-select")
            else:
                ui.label(tr("Every run of this project is archived.")).classes("bl-help")
            if archived:
                ui.switch(
                    tr("Show archived runs ({n})", n=len(archived)),
                    value=bool(ctx.cache.get("show_archived")),
                    on_change=lambda e: show_archived(bool(e.value)),
                ).mark("show-archived")
        report_slot = ui.row().classes("items-center gap-2 q-pb-lg")
    area = ui.column().classes("w-full gap-4")
    show(listed[0].name if listed else None)
