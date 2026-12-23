"""The section 'Settings' of the card 'Analysis' (dev log U10): one control per
setting of the current plan, with what it does, the default and why, and a reset."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from breathlab.i18n import tr
from breathlab.planning import settings
from breathlab.ui import theme
from breathlab.ui.forms import _bounds, _choices


def render(ctx: Any) -> None:
    state = ctx.state
    if state.loaded is None or not state.raw.get("pipeline"):
        theme.hint(tr("Choose 'Use this plan' first; then its settings appear here."), icon="info")
        return
    shown = settings.available(state)
    if not shown:
        theme.hint(tr("This plan has none of the usual settings."), icon="info")
        return
    mine = settings.own(state)
    summary = tr("{n} changed", n=len(mine)) if mine else tr("all as in the plan")
    open_values = [s for s in shown if settings.required(s) and settings.value(state, s) is None]
    if open_values:
        summary = tr("{n} to set", n=len(open_values))
    with theme.expansion_section(
        tr("Settings: folds, repeats, permutations"), summary, opened=bool(open_values)
    ):
        ui.label(
            tr(
                "Every value has a reason; change it only with a reason of your own. Your "
                "values also apply to the quick check and to the comparison models."
            )
        ).classes("bl-help")
        body = ui.column().classes("w-full gap-4")

        def draw() -> None:
            body.clear()
            mine = settings.own(state)
            with body:
                for group in settings.GROUPS:
                    items = [s for s in shown if s.group == group]
                    if not items:
                        continue
                    with theme.group(tr(group)):
                        for setting in items:
                            _row(state, ctx, setting, setting.key in mine, draw)

        draw()


def _row(state: Any, ctx: Any, setting: settings.Setting, changed: bool, redraw: Any) -> None:
    field = settings.field_of(setting)
    current = settings.value(state, setting)

    def save(new: Any) -> None:
        if new is None or new == "" or new == settings.value(state, setting):
            return
        if isinstance(settings.default_of(setting), int) and isinstance(new, float):
            new = int(new) if new.is_integer() else new
        try:
            settings.write(state, {setting.key: new})
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
            return
        ctx.changed()
        redraw()

    def reset() -> None:
        settings.write(state, {setting.key: None})
        ctx.changed()
        redraw()

    with ui.column().classes("w-full gap-1").mark(f"setting-{setting.key}"):
        with ui.row().classes("items-center gap-3 no-wrap w-full"):
            choices = _choices(field)
            if choices:
                control = ui.select(
                    choices,
                    value=current,
                    label=tr(setting.label),
                    on_change=lambda e: save(e.value),
                )
            else:
                bounds = _bounds(field)
                control = ui.number(
                    label=tr(setting.label),
                    value=current,
                    min=bounds.get("min"),
                    max=bounds.get("max"),
                )
                # taken when the field is left or Enter is pressed, not per keystroke
                control.on("blur", lambda _e, c=control: save(c.value))
                control.on("keydown.enter", lambda _e, c=control: save(c.value))
            control.classes("w-64").mark(f"input-{setting.key}")
            if current is None and settings.required(setting):
                theme.status_chip(tr("to set"), "warning")
            if changed:
                theme.status_chip(tr("changed"), "info")
                theme.action(tr("Reset"), reset, kind="quiet", icon="undo").mark(
                    f"reset-{setting.key}"
                )
        ui.label(tr(setting.what)).classes("bl-help")
        ui.label(tr(setting.why)).classes("bl-help")
        basis = settings.basis_of(setting)
        if basis:  # as the reference register prints it (untranslated, like every source)
            ui.label(tr("Basis of the default: {basis}", basis=basis)).classes("bl-help").mark(
                f"basis-{setting.key}"
            )
