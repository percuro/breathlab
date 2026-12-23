"""Figure styles on the results page (dev log M29): "Adjust figures" draws a finished
run's figures again in another style (form, live preview of one figure, save), and a
style choice shows the page's figures in a saved style. Nothing is computed again and
the run stays as it is (``report/restyle.py``)."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from nicegui import ui
from pydantic import ValidationError

from breathlab.i18n import tr
from breathlab.report.restyle import (
    RestyleError,
    figures_of,
    preview,
    restyle,
    styles_of,
    zip_style,
)
from breathlab.report.style import PRESETS, FigureStyle, check_style_name
from breathlab.ui import theme

# the style shown per run folder; the local UI has one user (DESIGN §2: server mode
# would keep this per session)
_CHOSEN: dict[str, str] = {}


def chosen_style(run_dir: Path) -> str | None:
    name = _CHOSEN.get(str(run_dir))
    return name if name in styles_of(run_dir) else None


def choose(run_dir: Path, name: str | None) -> None:
    if name:
        _CHOSEN[str(run_dir)] = name
    else:
        _CHOSEN.pop(str(run_dir), None)


def figure_url(root: Path, run_name: str, path: str) -> str:
    """The address of a figure of the results page, in the chosen style if there is one
    (the route falls back to the original when the style has no such figure)."""
    url = f"/figure/{quote(run_name)}/{quote(path)}"
    style = _CHOSEN.get(str(root / run_name))
    return f"{url}?style={quote(style)}" if style else url


def preset_names() -> dict[str, str]:
    return {
        "report": tr("Report (as drawn)"),
        "paper": tr("Paper (journal column)"),
        "poster": tr("Poster"),
        "slide": tr("Slide"),
    }


def style_actions(run_dir: Path, refresh: Callable[[], None]) -> None:
    """The actions of the results page: adjust the figures, choose a saved style,
    download it. Nothing when the run has no figures that can be drawn again."""
    if not figures_of(run_dir):
        return
    theme.action(
        tr("Adjust figures"),
        lambda: style_dialog(run_dir, refresh),
        kind="quiet",
        icon="tune",
    ).mark("adjust-figures")
    styles = styles_of(run_dir)
    if not styles:
        return
    current = chosen_style(run_dir)

    def changed(event: Any) -> None:
        choose(run_dir, event.value or None)
        refresh()

    ui.select(
        {"": tr("Original"), **{s: s for s in styles}},
        value=current or "",
        label=tr("Figure style"),
        on_change=changed,
    ).props("dense outlined").classes("min-w-[10rem]").mark("figure-style")
    if current:
        theme.action(
            tr("Download figures (ZIP)"),
            lambda: ui.download(zip_style(run_dir, current), f"{run_dir.name}_{current}.zip"),
            kind="quiet",
            icon="download",
        ).mark("download-style")


def _number(value: Any) -> float | None:
    return None if value in (None, "") else float(value)


def style_dialog(run_dir: Path, refresh: Callable[[], None]) -> None:
    """Form, live preview, save. Saving closes the dialog and shows the new style."""
    figures = figures_of(run_dir)
    state = {"generation": 0}
    with (
        ui.dialog() as dialog,
        theme.dialog_card(
            tr("Adjust figures"),
            tr(
                "Draws the figures of this run again in another style. Nothing is computed "
                "again, and the run stays as it is: the style goes into its own folder."
            ),
            width="72rem",
        ),
    ):
        with ui.row().classes("w-full gap-6 items-start"):
            with ui.column().classes("gap-2").style("flex: 1 1 24rem; min-width: 18rem"):
                with theme.form_grid(2):
                    name = theme.text_field(
                        tr("Name of the style"),
                        "paper",
                        help=tr("Its folder in the run folder: figures/<name>"),
                    ).mark("style-name")
                    preset = theme.select_field(
                        tr("Preset"),
                        preset_names(),
                        "paper",
                        help=preset_summary(),
                        on_change=lambda _e: later(),
                    ).mark("style-preset")
                    font = theme.number_field(
                        tr("Type size"),
                        help=tr("Empty: the preset's"),
                        unit="pt",
                        min=4,
                        max=72,
                        on_change=lambda _e: later(),
                    ).mark("style-font")
                    lines = theme.number_field(
                        tr("Line width"),
                        help=tr("Factor; empty: the preset's"),
                        unit="x",
                        min=0.1,
                        max=10,
                        step=0.1,
                        on_change=lambda _e: later(),
                    ).mark("style-lines")
                    markers = theme.number_field(
                        tr("Marker size"),
                        help=tr("Factor; empty: the preset's"),
                        unit="x",
                        min=0.1,
                        max=10,
                        step=0.1,
                        on_change=lambda _e: later(),
                    )
                    scale = theme.number_field(
                        tr("Figure size"),
                        help=tr("Factor; larger type usually needs a larger figure"),
                        unit="x",
                        min=0.25,
                        max=5,
                        step=0.05,
                        on_change=lambda _e: later(),
                    )
                    width = theme.number_field(
                        tr("Width"),
                        help=tr("Instead of the factor; alone it keeps the aspect ratio"),
                        unit="mm",
                        min=20,
                        max=1000,
                        on_change=lambda _e: later(),
                    )
                    height = theme.number_field(
                        tr("Height"),
                        help=tr("Instead of the factor; alone it keeps the aspect ratio"),
                        unit="mm",
                        min=20,
                        max=1000,
                        on_change=lambda _e: later(),
                    )
                    grid = theme.select_field(
                        tr("Grid lines"),
                        {"": tr("As drawn"), "on": tr("In every panel"), "off": tr("None")},
                        "",
                        on_change=lambda _e: later(),
                    )
                    palette = theme.select_field(
                        tr("Colours"),
                        {
                            "okabe_ito": tr("Okabe-Ito (colour-blind safe)"),
                            "grey": tr("Grey (black and white)"),
                            "own": tr("Own colours"),
                        },
                        "okabe_ito",
                        on_change=lambda _e: later(),
                    )
                    colours = theme.text_field(
                        tr("Own colours"),
                        help=tr("Names or #rrggbb, separated by commas"),
                        span=True,
                        on_change=lambda _e: later(),
                    )
                    # the whole field (label and help), not only the input
                    colours.parent_slot.parent.bind_visibility_from(  # type: ignore[union-attr]
                        palette, "value", value="own"
                    )
                    dpi = theme.number_field(
                        tr("Resolution"),
                        help=tr("Of the PNG files; empty: the preset's"),
                        unit="dpi",
                        min=50,
                        max=2400,
                    )
                    formats = theme.select_field(
                        tr("File formats"),
                        {"png": "PNG", "svg": "SVG", "pdf": "PDF"},
                        [],
                        multiple=True,
                        help=tr("Empty: the preset's; a PNG is always made"),
                    )
                report = ui.checkbox(tr("Also the report with these figures")).mark("style-report")
                pdf = ui.checkbox(tr("Also the report as PDF"))
                problem = ui.label("").classes("bl-help text-negative")
            with ui.column().classes("gap-2").style("flex: 1 1 30rem; min-width: 18rem"):
                shown = theme.select_field(
                    tr("Preview of"),
                    {item.file: f"{item.title} ({item.file})" for item in figures},
                    figures[0].file,
                    on_change=lambda _e: later(0),
                ).mark("style-preview-of")
                image = ui.element("img").classes("bl-figure").mark("style-preview")
                image.props["alt"] = tr("Preview")
        with theme.footer():
            theme.action(tr("Close"), dialog.close, kind="quiet")
            save_button = theme.action(tr("Save style"), kind="primary", icon="save")
            save_button.mark("style-save")

    def style() -> FigureStyle | None:
        own = [c.strip() for c in (colours.value or "").split(",") if c.strip()]
        fields = {
            "preset": preset.value,
            "font_size": _number(font.value),
            "line_width": _number(lines.value),
            "marker_size": _number(markers.value),
            "scale": _number(scale.value),
            "width_mm": _number(width.value),
            "height_mm": _number(height.value),
            "dpi": int(dpi.value) if dpi.value not in (None, "") else None,
            "grid": {"on": True, "off": False}.get(grid.value),
            "palette": own if palette.value == "own" else palette.value,
            "formats": list(formats.value) or None,
        }
        if palette.value == "own" and not own:
            fields["palette"] = "okabe_ito"
        try:
            made = FigureStyle(**fields)
        except ValidationError as exc:
            problem.text = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()
            )
            return None
        problem.text = ""
        return made

    async def render() -> None:
        chosen = style()
        if chosen is None:
            return
        try:
            png = await asyncio.to_thread(preview, run_dir, shown.value, chosen)
        except RestyleError as exc:
            problem.text = str(exc)
            return
        image.props["src"] = "data:image/png;base64," + base64.b64encode(png).decode()
        image.update()

    async def later(delay: float = 0.4) -> None:
        """Draw the preview once the input has settled."""
        state["generation"] += 1
        mine = state["generation"]
        await asyncio.sleep(delay)
        if mine == state["generation"]:
            await render()

    async def save() -> None:
        chosen = style()
        if chosen is None:
            return
        try:
            folder_name = check_style_name((name.value or "").strip())
        except ValueError:
            problem.text = tr("Name: letters, digits, '_' and '-'; 'original' is reserved.")
            return
        save_button.disable()
        ui.notify(tr("Drawing the figures ..."), type="info")
        try:
            out = await asyncio.to_thread(
                restyle, run_dir, folder_name, chosen, report=report.value, pdf=pdf.value
            )
        except RestyleError as exc:
            problem.text = str(exc)
            save_button.enable()
            return
        message = tr("Style {name}: {n} figures drawn.", name=folder_name, n=len(out.drawn))
        if out.skipped:
            message += " " + tr("{n} without drawing data stay as they are.", n=len(out.skipped))
        if (report.value or pdf.value) and out.report is None:
            message += " " + tr("No report: it was made before figures could be exchanged.")
        ui.notify(message, type="positive", multi_line=True)
        choose(run_dir, folder_name)
        dialog.close()
        refresh()

    save_button.on_click(save)
    dialog.on("hide", lambda _e: dialog.delete())
    dialog.open()
    ui.timer(0.05, render, once=True)


def preset_summary() -> str:
    """The presets in one line (help text)."""
    return ", ".join(
        f"{preset_names()[name]}: {p.font_size:g} pt, {p.dpi} dpi" for name, p in PRESETS.items()
    )
