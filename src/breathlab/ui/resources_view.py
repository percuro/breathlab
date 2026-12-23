"""The section 'Computing power' of the Run screen (dev log R8): the cores breathlab
may use on this computer and the analyses running at the same time, which share them."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from breathlab import resources
from breathlab.i18n import tr
from breathlab.ui import theme


def _summary() -> str:
    total, _source = resources.budget_and_source()
    together = resources.parallel_jobs()
    if together == 1:
        return tr("{n} of {cores} cores", n=total, cores=resources.machine_cores())
    return tr(
        "{n} of {cores} cores, {jobs} analyses at the same time",
        n=total,
        cores=resources.machine_cores(),
        jobs=together,
    )


def render() -> None:
    cores = resources.machine_cores()

    @ui.refreshable
    def body() -> None:
        total, source = resources.budget_and_source()
        together = resources.parallel_jobs()
        if source == "environment":
            theme.hint(
                tr(
                    "{var} sets the cores for this breathlab ({n}); the values below apply "
                    "when it is started without it.",
                    var=resources.ENV_CPUS,
                    n=total,
                ),
                icon="info",
            )
        with ui.element("div").classes("bl-grid w-full"):
            theme.number_field(
                tr("Cores for analyses"),
                resources.stored_budget() or resources.default_budget(),
                help=tr(
                    "Default {n} of {cores}: every core but one, so the computer stays usable",
                    n=resources.default_budget(),
                    cores=cores,
                ),
                unit=tr("cores"),
                min=1,
                max=cores,
                step=1,
                precision=0,
                on_change=lambda e: change(resources.set_budget, e.value, cores),
            ).mark("resources-cpus")
            theme.number_field(
                tr("Analyses at the same time"),
                together,
                help=tr("Default 1; they share the cores"),
                min=1,
                max=max(1, total),
                step=1,
                precision=0,
                on_change=lambda e: change(resources.set_parallel_jobs, e.value, total),
            ).mark("resources-jobs")
        ui.label(
            tr(
                "Cores per analysis: {n}. A change applies to analyses that start later; "
                "the number of cores changes the run time, never the results.",
                n=resources.share(total, together),
            )
        ).classes("bl-help").mark("resources-share")
        theme.action(tr("Reset"), reset, kind="quiet", icon="restart_alt").mark("resources-reset")

    def change(store: Any, value: Any, upper: int) -> None:
        if value in (None, ""):
            return
        number = int(value)
        if not 1 <= number <= upper:
            ui.notify(tr("Enter a whole number from 1 to {n}", n=upper), type="warning")
            return
        if not store(number):
            ui.notify(tr("The setting could not be saved"), type="warning")
        body.refresh()

    def reset() -> None:
        resources.set_budget(None)
        resources.set_parallel_jobs(None)
        body.refresh()

    with theme.expansion_section(tr("Computing power"), _summary()):
        body()
