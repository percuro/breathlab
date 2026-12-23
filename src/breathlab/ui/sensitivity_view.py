"""Sensitivity analyses in the guided path (dev log U14 A): the variants in the card
Analysis and their state and summary on the results page of the primary run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import ui

from breathlab import sensitivity
from breathlab.i18n import tr
from breathlab.planning import variants
from breathlab.planning.compare import is_comparison
from breathlab.ui import theme


def description(text: str) -> str:
    """A variant's description in the UI language: a comparison of the plan (dev log
    R11) is written as English source texts, a variant written by hand as given."""
    from breathlab.planning.compare import described

    parts = described(text)
    if parts is None:
        return text
    question, option = parts
    return tr("Comparison: {question} -> {option}", question=tr(question), option=tr(option))


def _describe(change: variants.Change) -> str:
    if change.remove:
        return tr("leave out {step}", step=change.target)
    return tr(
        "{step}: {param} = {value}", step=change.target, param=change.param, value=change.value
    )


# --- card Analysis ----------------------------------------------------------------------
def variants_form(ctx: Any) -> None:
    """The section 'Sensitivity analyses (optional)' of the card Analysis."""
    state = ctx.state
    if state.loaded is None or not state.raw.get("pipeline"):
        return
    found = variants.variants(state)
    summary = tr("{n} variants", n=len(found)) if found else tr("none (optional)")
    with theme.expansion_section(tr("Sensitivity analyses (optional)"), summary):
        ui.label(
            tr(
                "Does the result depend on choices without a single right value (a bin "
                "width, a baseline, a threshold)? Each variant changes such choices and runs "
                "as an analysis of its own. The primary analysis stays the result; the "
                "variants show how much it depends on the choices (Steegen et al. 2016)."
            )
        ).classes("bl-help")
        ui.label(
            tr(
                "Write the variants before the first full analysis and before locking the "
                "plan: they are part of the plan and start with it. The comparisons chosen "
                "at the questions of the plan are listed here too."
            )
        ).classes("bl-help")
        listing = ui.column().classes("w-full gap-2")
        editor = ui.column().classes("w-full gap-2")

        def redraw() -> None:
            listing.clear()
            with listing:
                _listing(ctx, redraw)

        redraw()
        with editor:
            _editor(ctx, redraw)


def _listing(ctx: Any, redraw: Any) -> None:
    state = ctx.state
    problems = [p for p in state.errors if str(p.path).startswith("sensitivity")]
    for variant in variants.variants(state):
        name = str(variant.get("name"))
        with (
            ui.row()
            .classes("w-full items-start justify-between no-wrap gap-3")
            .mark(f"variant-{name}")
        ):
            from_plan = is_comparison(name)
            with ui.column().classes("gap-0 min-w-0"):
                ui.label(name).classes("text-weight-medium")
                if variant.get("description"):
                    ui.label(description(str(variant["description"]))).classes("bl-help")
                if from_plan:  # a whole pipeline: changed at its question of the plan
                    ui.label(tr("From the plan: changed at its question above.")).classes("bl-help")
                else:
                    ui.label("; ".join(_describe(c) for c in variants.changes_of(variant))).classes(
                        "bl-help bl-mono"
                    )
                for problem in problems:
                    if str(problem.path).startswith(f"sensitivity ({name})"):
                        theme.status_line(f"{problem.path}: {problem.message}", "negative")
            if from_plan:
                continue

            def remove(n: str = name) -> None:
                variants.remove_variant(state, n)
                ctx.changed()
                redraw()

            theme.action(tr("Remove"), remove, kind="quiet", icon="delete").mark(
                f"remove-variant-{name}"
            )


def _editor(ctx: Any, redraw: Any) -> None:
    state = ctx.state
    work: dict[str, Any] = {
        "name": "",
        "description": "",
        "target": None,
        "param": None,
        "value": None,
        "remove": False,
        "changes": [],
    }

    @ui.refreshable
    def body() -> None:
        with theme.group(tr("New variant")):
            with theme.form_grid():
                theme.text_field(
                    tr("Name"),
                    work["name"],
                    help=tr("Letters, digits, '_' and '-', e.g. grid_wide."),
                    on_change=lambda e: work.__setitem__("name", e.value or ""),
                ).mark("variant-name")
                theme.text_field(
                    tr("Why this variant"),
                    work["description"],
                    optional=True,
                    help=tr("Shown in the summary, e.g. 'twice the cell width'."),
                    on_change=lambda e: work.__setitem__("description", e.value or ""),
                ).mark("variant-description")
            for index, change in enumerate(work["changes"]):
                with ui.row().classes("items-center gap-2"):
                    ui.label(_describe(change)).classes("bl-mono")

                    def drop(i: int = index) -> None:
                        work["changes"].pop(i)
                        body.refresh()

                    theme.icon_button("close", tr("Remove this change"), drop)
            _change_row()
            with ui.row().classes("gap-2"):
                theme.action(tr("Add this change"), add_change, kind="secondary").mark(
                    "variant-add-change"
                )
                theme.action(tr("Save the variant"), save, kind="primary").mark("variant-save")

    def _change_row() -> None:
        with theme.form_grid():
            theme.select_field(
                tr("Step"),
                variants.targets(state),
                value=work["target"],
                with_input=True,
                on_change=lambda e: pick_target(e.value),
            ).mark("variant-step")
            ui.switch(
                tr("Leave this step out"),
                value=work["remove"],
                on_change=lambda e: set_remove(e.value),
            ).mark("variant-remove")
            if work["target"] and not work["remove"]:
                params = variants.parameters(state, work["target"])
                theme.select_field(
                    tr("Parameter"),
                    {name: name for name in params},
                    value=work["param"],
                    on_change=lambda e: pick_param(e.value),
                ).mark("variant-param")
                if work["param"] in params:
                    _value_field(params[work["param"]])

    def _value_field(field: Any) -> None:
        kind = variants.scalar_kind(field)
        now = variants.current_value(state, work["target"], work["param"])
        help_text = tr("In the primary analysis: {value}", value=now)
        if field.description:
            help_text = f"{field.description} · {help_text}"

        def set_value(value: Any) -> None:
            if kind == "int" and isinstance(value, float) and value.is_integer():
                value = int(value)
            work["value"] = value

        if kind == "choice":
            options = variants.choices(field) or []
            theme.select_field(
                tr("New value"),
                options,
                value=work["value"],
                help=help_text,
                on_change=lambda e: set_value(e.value),
            ).mark("variant-value")
        elif kind == "bool":
            theme.select_field(
                tr("New value"),
                {True: tr("yes"), False: tr("no")},
                value=work["value"],
                help=help_text,
                on_change=lambda e: set_value(e.value),
            ).mark("variant-value")
        elif kind in ("int", "float"):
            theme.number_field(
                tr("New value"),
                work["value"],
                help=help_text,
                on_change=lambda e: set_value(e.value),
            ).mark("variant-value")
        else:
            theme.text_field(
                tr("New value"),
                work["value"] or "",
                help=help_text,
                on_change=lambda e: set_value(e.value),
            ).mark("variant-value")

    def pick_target(value: Any) -> None:
        work.update(target=value, param=None, value=None)
        body.refresh()

    def pick_param(value: Any) -> None:
        work.update(param=value, value=None)
        body.refresh()

    def set_remove(value: bool) -> None:
        work["remove"] = bool(value)
        body.refresh()

    def pending_change() -> variants.Change | None:
        if not work["target"]:
            return None
        if work["remove"]:
            return variants.Change(work["target"], remove=True)
        if work["param"] is None:
            return None
        return variants.Change(work["target"], work["param"], work["value"])

    def add_change() -> bool:
        change = pending_change()
        if change is None:
            ui.notify(tr("Choose a step and a parameter first."), type="warning")
            return False
        problem = variants.check(state, change)
        if problem:
            ui.notify(f"{_describe(change)}: {problem}", type="warning")
            return False
        work["changes"].append(change)
        work.update(target=None, param=None, value=None, remove=False)
        body.refresh()
        return True

    def save() -> None:
        if pending_change() is not None and not add_change():
            return
        try:
            variants.write_variant(state, work["name"], work["description"], work["changes"])
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
            return
        ui.notify(tr("Variant {name} saved.", name=work["name"].strip()), type="positive")
        work.update(name="", description="", changes=[])
        ctx.changed()
        body.refresh()
        redraw()

    body()


# --- results page -----------------------------------------------------------------------
def _fmt(value: Any, digits: int = 3) -> str:
    try:
        return "-" if value is None else f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def results_section(ctx: Any, root: Path, run_dir: Path, submit: Any) -> None:
    """The section 'Sensitivity analyses' of a run: a variant run names its variant; a
    run with variants lists them, runs them and shows their summary (aggregates only).
    ``submit(resolved) -> job id`` puts one variant config in the queue."""
    config = sensitivity.run_config(run_dir) or {}
    variant = config.get("sensitivity_variant")
    if variant:
        theme.hint(
            tr(
                "Sensitivity variant {name} of an analysis: its summary is on the results "
                "of the primary analysis.",
                name=variant,
            ),
            icon="tune",
        )
        return
    names = sensitivity.variant_names(config)
    if not names:
        return
    candidates = [p for p in root.glob("*") if p.is_dir()]
    found = sensitivity.variant_runs(run_dir, candidates)
    states = {n: (sensitivity.run_state(r) if r is not None else None) for n, r in found.items()}
    for name in waiting(config):  # queued or running: not started twice
        states[name] = "running"
    reasons = {
        str(v.get("name")): description(str(v.get("description") or ""))
        for v in config.get("sensitivity") or []
        if isinstance(v, dict)
    }
    with theme.section(
        tr("Sensitivity analyses"),
        tr("Pre-specified variants of this analysis; the primary analysis stays the result"),
        anchor="sensitivity",
    ):
        for name in names:
            with ui.row().classes("items-center gap-3").mark(f"variant-state-{name}"):
                word = states[name]
                kind = {"done": "positive", "failed": "negative"}.get(word or "", "info")
                theme.status_chip(tr(word) if word else tr("not run yet"), kind)
                ui.label(name).classes("text-weight-medium")
                if reasons.get(name):
                    ui.label(reasons[name]).classes("bl-help")
        primary_done = sensitivity.run_state(run_dir) == "done"
        open_names = [n for n in names if states[n] not in ("done", "running", "queued")]
        if primary_done and open_names:

            def run_them() -> None:
                by_name = {c["sensitivity_variant"]: c for c in sensitivity.variant_configs(config)}
                ids = [submit(by_name[n]) for n in open_names]
                ui.notify(
                    tr("Variants started (job {id}).", id=", ".join(map(str, ids))),
                    type="positive",
                )

            theme.action(
                tr("Run the variants"), run_them, kind="secondary", icon="play_arrow"
            ).mark("run-variants")
        elif not primary_done:
            ui.label(tr("The variants can run once this analysis has finished.")).classes("bl-help")
        if any(r is None for r in found.values()) or any(s != "done" for s in states.values()):
            return
        summary = sensitivity.summarise(run_dir, [r for r in found.values() if r is not None])
        sensitivity.write_summary(run_dir, summary)
        summary_table(summary)


def waiting(config: dict[str, Any]) -> set[str]:
    """Variants of ``config`` that have a queued or running job."""
    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.jobs.queue import JobState

    try:
        jobs = JobQueue(paths.jobs_db()).list(states=[JobState.QUEUED, JobState.RUNNING])
    except Exception:  # no queue yet: nothing waits
        return set()
    out = set()
    for job in jobs:
        try:
            name = sensitivity.matching_variant(config, job.resolved_config)
        except Exception:  # an unreadable job config is not a variant
            name = None
        if name:
            out.add(name)
    return out


def summary_table(summary: dict[str, Any]) -> None:
    """The summary of M27: one row per run and comparison, the AUC range, the note."""
    rows = []
    for i, r in enumerate(summary["rows"]):
        changed = ", ".join(r.get("changed") or [])
        rows.append(
            {
                "_key": i,
                "variant": tr("primary") if r["variant"] == "primary" else r["variant"],
                "reason": r.get("description") or "",
                "contrast": r.get("contrast") or "",
                "auc": f"{_fmt(r.get('auc'))} ({_fmt(r.get('ci_low'))} - {_fmt(r.get('ci_high'))})",
                "p": _fmt(r.get("p")),
                "features": "-" if r.get("features") is None else str(r["features"]),
                "overlap": _fmt(r.get("top_overlap"), 2),
                "changed": changed or "-",
            }
        )
    theme.data_table(
        rows,
        [
            ("variant", tr("Variant")),
            ("reason", tr("Why")),
            ("contrast", tr("Comparison")),
            ("auc", tr("AUC (95 % CI)")),
            ("p", tr("Permutation p")),
            ("features", tr("Features")),
            ("overlap", tr("Top-10 overlap")),
            ("changed", tr("Changed settings")),
        ],
        row_key="_key",
    ).mark("sensitivity-summary")
    for contrast, spread in summary.get("auc_range", {}).items():
        ui.label(
            tr(
                "AUC of {contrast} over {runs} runs: {low} to {high}.",
                contrast=contrast,
                runs=spread["runs"],
                low=_fmt(spread["min"]),
                high=_fmt(spread["max"]),
            )
        )
    ui.label(
        tr(
            "The primary analysis is the result. The variants were specified before the "
            "analysis and show how much the result depends on choices without a single "
            "right value; the best-looking variant is not a better analysis, and the "
            "variants are not independent tests (no test or correction across them)."
        )
    ).classes("bl-help")
