"""Add models to a finished analysis from the Results page (dev log R12).

The dialog lists the models "Other models" and "CNN" offer for the run, with the reason
when one cannot be added, and queues a new run derived from the finished run's own
settings (``planning.extend``). The plan of the project stays as it is.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import ui

from breathlab.i18n import tr
from breathlab.planning import extend
from breathlab.runs import RunDir
from breathlab.ui import theme


def options(run_dir: Path) -> list[extend.Option]:
    """The models of the dialog; empty when the run cannot be extended."""
    resolved = RunDir(run_dir).read_config()
    if not resolved:
        return []
    try:
        return extend.options(resolved, extend.base_dir(run_dir))
    except Exception:  # an older or broken config: no action
        return []


def queue(ctx: Any, run_dir: Path, chosen: list[str], epochs: int | None = None) -> int:
    """Queue the run with the chosen models added; returns the job id."""
    from breathlab.runs import source_of
    from breathlab.ui.views import _enqueue

    resolved = extend.extend_run(run_dir, chosen, epochs=epochs)
    # the folder and the config of the run that is extended, not of the project that is
    # open: ``extend_run`` checked the new run against them, and two project files can
    # share a project name (a copied project)
    source, base = source_of(run_dir)
    job = _enqueue(
        resolved,
        name=str(resolved.get("name") or run_dir.name),
        project=str((resolved.get("project") or {}).get("name") or "default"),
        base_dir=base,
        source=source,
    )
    ctx.cache["last_jobs"] = [job]
    return job


def related(root: Path, run_dir: Path) -> tuple[str | None, list[str]]:
    """(the run this one adds models to, the runs that add models to this one)."""
    from breathlab.runs import extended_by

    own = (RunDir(run_dir).read_manifest().get("extends") or {}).get("run")
    return own, extended_by(run_dir)


def dialog(ctx: Any, run_dir: Path, found: list[extend.Option]) -> None:
    chosen: dict[str, bool] = {}
    epochs: dict[str, Any] = {"value": None}
    with ui.dialog() as box, theme.dialog_card(tr("Add models"), width="40rem"):
        ui.label(
            tr(
                "A new run with the settings of this run and the models chosen here. They "
                "are fitted on the same outer folds and compared with the primary model; "
                "every other step comes from the cache. The plan stays as it is."
            )
        ).classes("bl-help")
        theme.status_line(
            tr(
                "Chosen after the results were seen: the report names these models as "
                "added later and not pre-specified (exploratory)."
            ),
            "warning",
        )
        for option in found:
            with ui.column().classes("gap-0"):
                box_ = ui.checkbox(
                    tr(option.label),
                    on_change=lambda e, k=option.key: chosen.__setitem__(k, bool(e.value)),
                ).mark(f"add-{option.key}")
                if option.reason is not None:
                    box_.disable()
                    ui.label(tr(option.reason)).classes("bl-help q-ml-xl")
        if any(o.key == extend.CNN and o.reason is None for o in found):
            theme.number_field(
                tr("CNN: training epochs"),
                None,
                help=tr("Empty: the default (300; 30 in a quick check)."),
                optional=True,
                min=1,
                step=1,
                on_change=lambda e: epochs.__setitem__("value", e.value),
            )

        def start() -> None:
            keys = [k for k, v in chosen.items() if v]
            if not keys:
                ui.notify(tr(extend.NOT_GIVEN), type="warning")
                return
            value = epochs["value"]
            try:
                job = queue(ctx, run_dir, keys, int(value) if value else None)
            except Exception as exc:  # a model that cannot be added, a config problem
                ui.notify(str(exc), type="warning", multi_line=True)
                return
            box.close()
            ui.notify(tr("Run with the added models started (job {id}).", id=job), type="positive")
            ctx.changed()
            ui.navigate.to("/run")

        with theme.footer():
            theme.action(tr("Cancel"), box.close, kind="quiet")
            theme.action(tr("Start"), start, kind="primary", icon="play_arrow").mark("add-start")
    box.on("hide", lambda _e: box.delete())
    box.open()
