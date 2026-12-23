"""The version check on screen: the notice on the start page and the section 'Version'
of the help page (:mod:`breathlab.updates`)."""

from __future__ import annotations

import asyncio

from nicegui import ui

from breathlab import __version__, updates
from breathlab.i18n import tr
from breathlab.ui import theme


def _links(outcome: updates.Outcome) -> None:
    with ui.row().classes("gap-4"):
        ui.link(tr("What is new"), outcome.url, new_tab=True).mark("update-changes")
        ui.link(tr("How to update"), updates.INSTALL_URL, new_tab=True).mark("update-how")


def notice() -> None:
    """On the start page: only when a newer version exists, else nothing at all."""

    @ui.refreshable
    def body() -> None:
        outcome = updates.last()
        if outcome is None or outcome.state != "newer" or not updates.enabled():
            return
        with ui.column().classes("w-full gap-1").mark("update-notice"):
            theme.hint(
                tr(
                    "Version {latest} of breathlab is available (installed: {installed}).",
                    latest=outcome.latest,
                    installed=__version__,
                ),
                icon="new_releases",
            )
            _links(outcome)

    body()
    if updates.running():  # the check has not answered yet

        def look() -> None:
            if not updates.running():
                timer.deactivate()
                body.refresh()

        timer = ui.timer(1.0, look)


def section() -> None:
    """On the help page: the installed version, the switch and a check by hand."""

    @ui.refreshable
    def result() -> None:
        outcome = updates.last()
        if outcome is None or outcome.state == "off":
            return
        if outcome.state == "newer":
            theme.status_line(tr("Version {latest} is available.", latest=outcome.latest), "info")
            _links(outcome)
        elif outcome.state == "current":
            theme.status_line(tr("breathlab is up to date."))
        else:
            theme.status_line(tr("The latest version could not be found out."), "neutral")

    async def look() -> None:
        updates.remember(await asyncio.to_thread(updates.check))
        result.refresh()

    def switch(on: bool) -> None:
        if not updates.set_enabled(on):
            ui.notify(tr("The setting could not be saved"), type="warning")

    with theme.section(tr("Version"), tr("Installed: {version}", version=__version__)):
        result()
        box = ui.switch(
            tr("Look for a new version at every start"),
            value=updates.enabled(),
            on_change=lambda e: switch(bool(e.value)),
        ).mark("update-switch")
        if updates.disabled_by_environment():
            box.disable()
            theme.hint(
                tr("{var} switches the check off for this breathlab.", var=updates.ENV),
                icon="info",
            )
        ui.label(
            tr(
                "breathlab asks GitHub for the number of the latest version. Nothing about "
                "you, your projects or your data is sent, and nothing is installed."
            )
        ).classes("bl-help")
        theme.action(tr("Check now"), look, kind="secondary", icon="refresh").mark("update-check")
