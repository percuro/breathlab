"""Design language of the UI: tokens, CSS, control defaults and building blocks.

Rules: docs/UI_GUIDELINES.md. Pages never write raw Quasar props, colour classes or
pixel sizes; they call the helpers below, and only this module holds props, tokens
and CSS. One accent colour (teal); status colours only for status, always as icon +
word; light and dark mode through the same tokens.
"""

from __future__ import annotations

import html
import itertools
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from nicegui import ui

from breathlab.i18n import tr

if TYPE_CHECKING:
    from breathlab.report.explain import Explanation

# NEW: palette chosen by the user (accent: teal). Warning darkened from #b26a00 (4.2:1)
# to #9a5b00 (5.4:1 on white) - WCAG 2.2 SC 1.4.3 contrast (docs/UI_GUIDELINES.md §5).
TOKENS = {
    "primary": "#00796b",  # teal 700, white text 5.3:1
    "secondary": "#455a64",
    "accent": "#00796b",
    "positive": "#2e7d32",
    "negative": "#c62828",
    "warning": "#9a5b00",
    "info": "#00695c",
}

CSS = """
:root {
  --bl-bg: #f4f7f7; --bl-card: #ffffff; --bl-line: #dbe3e3; --bl-line-strong: #788a8a;
  --bl-text: #1c2b2b; --bl-muted: #5a6b6b; --bl-accent: #00796b; --bl-accent-soft: #e0f2f1;
  --bl-field-bg: #ffffff; --bl-mark: #0072B2;
}
.body--dark {
  --bl-bg: #121a1a; --bl-card: #1b2626; --bl-line: #2e3d3d; --bl-line-strong: #5f7474;
  --bl-text: #e6efef; --bl-muted: #9fb2b2; --bl-accent: #4db6ac; --bl-accent-soft: #163330;
  --bl-field-bg: #162020; --bl-mark: #56B4E9;
}
body { background: var(--bl-bg); color: var(--bl-text); font-size: 16px;
  font-family: Inter, "Segoe UI", system-ui, -apple-system, Roboto, sans-serif; }

/* page frame */
.bl-page { width: 100%; max-width: 46rem; margin: 0 auto; }
.bl-page-form { width: 100%; max-width: 60rem; margin: 0 auto; }
.bl-page-wide { width: 100%; max-width: 80rem; margin: 0 auto; }
.bl-title { font-size: 1.6rem; font-weight: 600; line-height: 1.25; }
.bl-h2 { font-size: 1.125rem; font-weight: 600; line-height: 1.5rem; }
.bl-h3 { font-size: .9375rem; font-weight: 600; }
.bl-lead { color: var(--bl-muted); font-size: 1rem; line-height: 1.5; }
.bl-muted { color: var(--bl-muted); }
.bl-mono { font-family: ui-monospace, "JetBrains Mono", Menlo, monospace; font-size: .875rem; }
.bl-label { font-size: .875rem; font-weight: 500; line-height: 1.25rem; color: var(--bl-text); }
.bl-help { font-size: .8125rem; line-height: 1.125rem; color: var(--bl-muted); }

/* stage tabs: underline, never filled */
.bl-tabs { border-bottom: 1px solid var(--bl-line); width: 100%; }
.bl-tab.q-btn { border-radius: 0; color: var(--bl-muted); border-bottom: 2px solid transparent;
  margin-bottom: -1px; padding: 0 .75rem; min-height: 40px; }
.bl-tab.bl-tab-active.q-btn { color: var(--bl-accent); border-bottom-color: var(--bl-accent);
  font-weight: 600; }
.bl-section-nav { position: sticky; top: 0; z-index: 5; background: var(--bl-bg);
  padding: .5rem 0; width: 100%; }
.bl-section-nav a { color: var(--bl-muted); text-decoration: none; font-size: .875rem;
  padding: .25rem .6rem; border-radius: 999px; border: 1px solid var(--bl-line); }
.bl-section-nav a:hover { color: var(--bl-accent); border-color: var(--bl-accent); }

/* journey rail and checks */
.bl-rail-item { border-radius: 10px; padding: .35rem .5rem; color: var(--bl-text); }
.bl-rail-active { background: var(--bl-accent-soft); color: var(--bl-accent); }
.bl-rail-number { width: 1.6rem; height: 1.6rem; border-radius: 999px; display: flex;
  align-items: center; justify-content: center; font-weight: 600; font-size: .85rem;
  border: 1.5px solid var(--bl-line-strong); }
.bl-rail-active .bl-rail-number { border-color: var(--bl-accent); color: var(--bl-accent); }
.bl-check { border-left: 3px solid var(--bl-line); padding: .25rem 0 .25rem .6rem; }

/* cards and sections */
.bl-card { background: var(--bl-card); border: 1px solid var(--bl-line);
  border-radius: 12px; padding: 1.25rem 1.5rem; width: 100%; }
.bl-section { background: var(--bl-card); border: 1px solid var(--bl-line); border-radius: 12px;
  width: 100%; scroll-margin-top: 4rem; }
.bl-section > * { align-self: stretch; }
.bl-section-head { padding: 16px 24px; border-bottom: 1px solid var(--bl-line); }
.bl-section-body { padding: 20px 24px 24px; }
.bl-hint { background: var(--bl-accent-soft); border-radius: 8px; padding: .6rem .8rem;
  font-size: .9375rem; }
.bl-empty { padding: 2rem 1rem; text-align: center; width: 100%; }

/* option cards (guided choices) */
.bl-option { border: 2px solid var(--bl-line); border-radius: 10px; padding: .8rem 1rem;
  cursor: pointer; width: 100%; background: var(--bl-card); }
.bl-option:hover { border-color: var(--bl-accent); }
.bl-option.bl-selected { border-color: var(--bl-accent); background: var(--bl-accent-soft); }
.bl-option .bl-term { color: var(--bl-muted); font-size: .8125rem; }
.bl-badge-rec { background: var(--bl-accent); color: #fff; border-radius: 999px;
  padding: 0 .6rem; font-size: .8125rem; }
.bl-badge-primary { border: 1px solid var(--bl-accent); color: var(--bl-accent);
  border-radius: 999px; padding: 0 .6rem; font-size: .8125rem; }
.bl-compare { min-width: 8.5rem; flex: none; }

/* fields: outlined, 40 px, label above (docs/UI_GUIDELINES.md §3) */
.bl-field { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.bl-grid { display: grid; grid-template-columns: repeat(var(--cols, 2), minmax(0, 1fr));
  gap: 16px 24px; width: 100%; }
.bl-grid > .bl-span { grid-column: 1 / -1; }
@media (max-width: 640px) { .bl-grid { grid-template-columns: 1fr; } }
.q-field--outlined .q-field__control { border-radius: 8px; background: var(--bl-field-bg);
  padding: 0 12px; }
.q-field--outlined .q-field__control:before { border-color: var(--bl-line-strong); }
.q-field--outlined:hover:not(.q-field--disabled) .q-field__control:before {
  border-color: var(--bl-text); }
.q-field--outlined.q-field--focused .q-field__control:after { border-width: 2px;
  border-color: var(--bl-accent); }
.q-field--dense .q-field__control, .q-field--dense .q-field__marginal { min-height: 40px;
  height: auto; }
.q-field__native, .q-field__input { font-size: .9375rem; color: var(--bl-text); }
.q-field__suffix { color: var(--bl-muted); }
.q-field .q-chip { border-radius: 6px; background: var(--bl-accent-soft); color: var(--bl-text) !important; }
.bl-w-xs { width: 6rem; } .bl-w-s { width: 12rem; } .bl-w-m { width: 20rem; }
.bl-w-full { width: 100%; }
.bl-menu { border: 1px solid var(--bl-line); border-radius: 8px; padding: 4px;
  box-shadow: 0 8px 24px rgb(16 40 40 / .14); }
.bl-menu .q-item { min-height: 36px; border-radius: 6px; }
.bl-menu .q-item--active { background: var(--bl-accent-soft); color: var(--bl-accent);
  font-weight: 500; }

/* buttons, tables, lists, code */
.q-btn { text-transform: none; border-radius: 8px; min-height: 36px; font-weight: 500;
  letter-spacing: 0; }
.q-btn.bl-icon-btn { min-height: 32px; min-width: 32px; color: var(--bl-muted); }
.q-btn.bl-icon-btn:hover { color: var(--bl-text); }
.q-btn.bl-icon-btn.bl-danger:hover { color: var(--q-negative); }
.bl-table { width: 100%; }
.bl-table thead th { font-size: .8125rem; font-weight: 600; color: var(--bl-muted);
  background: var(--bl-bg); }
.bl-table td { font-variant-numeric: tabular-nums; }
.bl-row { min-height: 40px; border-radius: 8px; padding: 0 4px 0 8px; cursor: pointer;
  border: 1px solid transparent; width: 100%; }
.bl-row:hover { background: var(--bl-bg); }
.bl-row.bl-selected { background: var(--bl-accent-soft); border-left: 3px solid var(--bl-accent); }
.bl-row { position: relative; }
.bl-row .bl-row-actions { visibility: hidden; position: absolute; right: 4px; top: 50%;
  transform: translateY(-50%); background: inherit; border-radius: 8px; }
.bl-row:hover .bl-row-actions, .bl-row.bl-selected .bl-row-actions { background: var(--bl-card); }
.bl-row:hover .bl-row-actions, .bl-row:focus-within .bl-row-actions,
.bl-row.bl-selected .bl-row-actions { visibility: visible; }
.bl-row-indent { margin-left: 24px; border-left: 1px solid var(--bl-line-strong);
  border-radius: 0 8px 8px 0; }
.bl-chip { background: var(--bl-bg); color: var(--bl-muted); border-radius: 6px;
  font-size: .8125rem; font-weight: 500; padding: 1px 8px; white-space: nowrap; }
.bl-chip-fixed { width: 6rem; text-align: center; overflow: hidden; text-overflow: ellipsis; }
.bl-ellipsis { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; min-width: 0; }
.bl-code { border: 1px solid var(--bl-line-strong); border-radius: 8px; overflow: hidden;
  width: 100%; }

/* tables, expansions and toggles follow the tokens (also in dark mode) */
.q-table__card, .q-table__container, .q-table { background: var(--bl-card); color: var(--bl-text); }
.q-table tbody td { border-color: var(--bl-line); }
.bl-exp-head { padding: 12px 24px; min-height: 48px; }
.q-expansion-item__toggle-icon, .q-item__section--side > .q-icon { color: var(--bl-muted); }
.q-btn-toggle { border: 1px solid var(--bl-line-strong); border-radius: 8px; }
.q-dialog .q-card { background: var(--bl-card); color: var(--bl-text); border-radius: 12px; }
/* dark mode: lighter teal as primary with dark text on filled buttons (Material dark
   pattern); keeps teal text/links/outlines readable on the dark surface */
.body--dark { --q-primary: #4db6ac !important; }
.body--dark .q-btn.bg-primary, .body--dark .q-btn.bg-primary .q-icon { color: #06201d !important; }
.body--dark .q-field .q-chip { color: var(--bl-text) !important; }
.body--dark .bl-code .cm-editor { filter: invert(.9) hue-rotate(180deg); }

/* chrome */
.q-drawer { background: var(--bl-card) !important; }
.q-header { background: var(--bl-card) !important; color: var(--bl-text) !important;
  border-bottom: 1px solid var(--bl-line); }
:focus-visible { outline: 2px solid var(--bl-accent); outline-offset: 2px; }
.body--dark .text-primary { color: var(--bl-accent) !important; }
.body--dark .text-negative { color: #ef9a9a !important; }
.body--dark .text-positive { color: #81c784 !important; }
.body--dark .text-warning { color: #ffb74d !important; }
/* expert tabs: definition list, stat tiles, source expansions, side panel, graph */
.bl-dl { display: grid; grid-template-columns: minmax(9rem, max-content) minmax(0, 1fr);
  gap: 10px 32px; width: 100%; align-items: baseline; }
.bl-dl > .bl-dt { color: var(--bl-muted); font-size: .875rem; }
.bl-dl > .bl-dd { min-width: 0; font-size: .9375rem; }
.bl-dl > .bl-dd.bl-mono { font-size: .875rem; }
.bl-stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr));
  gap: 12px; width: 100%; }
.bl-stat { border: 1px solid var(--bl-line); border-radius: 8px; padding: 12px 16px;
  background: var(--bl-bg); }
.bl-stat-value { font-size: 1.5rem; font-weight: 600; line-height: 2rem;
  font-variant-numeric: tabular-nums; }
.bl-stat-warn .bl-stat-value { color: var(--q-warning); }
.body--dark .bl-stat-warn .bl-stat-value { color: #ffb74d; }
.bl-source { border: 1px solid var(--bl-line); border-radius: 10px; width: 100%; }
.bl-source > .q-expansion-item__container > .q-item { padding: 12px 16px; border-radius: 10px; }
.bl-source .q-expansion-item__content { padding: 4px 16px 16px;
  border-top: 1px solid var(--bl-line); }
.bl-group { padding-top: 16px; width: 100%; min-width: 0; }
.bl-source .q-expansion-item__content, .bl-source .q-item__section, .bl-source .q-item { min-width: 0; }
.bl-group + .bl-group { border-top: 1px dashed var(--bl-line); margin-top: 8px; }
.bl-sticky { position: sticky; top: 5rem; align-self: flex-start;
  max-height: calc(100vh - 6rem); overflow-y: auto; }
.bl-steps { width: 28rem; flex: none; }
.bl-steps .bl-chip-fixed, .bl-steps .bl-row .font-medium { flex: none; }
.bl-scroll-x { width: 100%; min-width: 0; overflow-x: auto; }

/* cohorts page: list items, row editors, folder groups, disclosures */
.bl-cp-item { border: 1px solid var(--bl-line); border-radius: 8px; width: 100%;
  background: var(--bl-card); }
.bl-cp-item > .q-expansion-item__container > .q-item { min-height: 52px; border-radius: 8px;
  padding: 6px 8px 6px 16px; }
.bl-cp-item > .q-expansion-item__container > .q-item .q-item__section--side { color: var(--bl-muted); }
.bl-cp-item .q-expansion-item__content { padding: 16px; border-top: 1px solid var(--bl-line); }
.bl-cp-rows { display: grid; grid-template-columns: var(--bl-cols); gap: 8px 12px;
  align-items: center; width: 100%; }
.bl-cp-rows > .bl-cp-head { font-size: .8125rem; font-weight: 600; color: var(--bl-muted);
  line-height: 1.125rem; }
.bl-cp-rows > .bl-cp-cell { min-width: 0; overflow-wrap: anywhere; }
.bl-cp-block { width: 100%; }
.bl-cp-block + .bl-cp-block { border-top: 1px solid var(--bl-line); padding-top: 20px; }
.bl-segment { border: 1px solid var(--bl-line-strong); border-radius: 8px; overflow: hidden; }
.bl-segment .q-btn { border-radius: 0; min-height: 32px; padding: 0 12px; color: var(--bl-muted); }
.bl-segment .q-btn.text-primary { background: var(--bl-accent-soft); color: var(--bl-accent) !important;
  font-weight: 600; }
.bl-cp-group { border: 1px solid var(--bl-line); border-radius: 8px; padding: 16px; min-width: 0; }
.bl-cp-group > *, .bl-dialog > * { align-self: stretch; }
.bl-cp-group > .q-btn { align-self: flex-start; }
.bl-cp-folder { background: var(--bl-bg); border-radius: 6px; padding: 0 4px 0 8px;
  min-height: 36px; width: 100%; }
.bl-cp-more > .q-expansion-item__container > .q-item { padding: 0; min-height: 36px;
  color: var(--bl-accent); font-weight: 500; }
.bl-cp-more > .q-expansion-item__container > .q-item .q-item__section--side { padding-right: 8px;
  min-width: 0; color: var(--bl-accent); }
.bl-cp-more .q-expansion-item__content { padding: 8px 0 0; }
.bl-cp-yaml > .q-expansion-item__container > .q-item { padding: 16px 24px; border-radius: 12px; }
.bl-cp-yaml > .q-expansion-item__container > .q-item .q-item__section--side { color: var(--bl-muted); }
.bl-cp-yaml .q-expansion-item__content { padding: 20px 24px 24px;
  border-top: 1px solid var(--bl-line); }

/* recognised parts of a file name (colour + bold; the table repeats the values) */
.bl-hl { border-radius: 4px; padding: 0 2px; font-weight: 600; }
.bl-hl-subject_id { background: #b2dfdb; color: #00332c; }
.bl-hl-replicate { background: #ffe0b2; color: #4a2800; }
.bl-hl-timepoint { background: #d1c4e9; color: #1f0f47; }
.body--dark .bl-hl-subject_id { background: #00594f; color: #e0f2f1; }
.body--dark .bl-hl-replicate { background: #6b4200; color: #fff3e0; }
.body--dark .bl-hl-timepoint { background: #3f2b7a; color: #ede7f6; }

/* results: headline, explain popups, icon arrays, figures. Marks: Okabe-Ito blue, sky blue
   in dark mode (#0072B2 is 3.0:1 on the dark card; WCAG 1.4.11 asks 3:1, sky blue 6.7:1) */
.bl-headline { font-size: 1.125rem; font-weight: 500; line-height: 1.6rem; }
.q-btn.bl-explain-btn { min-height: 24px; min-width: 24px; color: var(--bl-muted); }
.q-btn.bl-explain-btn:hover { color: var(--bl-accent); }
.bl-explain { max-width: 24rem; padding: 8px 12px; font-size: .9375rem; }
.bl-explain-term { font-size: .8125rem; font-weight: 600; color: var(--bl-muted); }
.bl-icons circle { fill: none; stroke: var(--bl-line-strong); stroke-width: 1.5; }
.bl-icons circle.bl-on { fill: var(--bl-mark); stroke: var(--bl-mark); }
.bl-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr));
  gap: 16px; width: 100%; }
.bl-tile { border: 1px solid var(--bl-line); border-radius: 8px; padding: 12px 16px; min-width: 0; }
/* the figures are drawn on white (report/figures.py): keep them on white in dark mode */
.bl-figure { width: 100%; height: auto; background: #fff; border-radius: 6px; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important;
  animation: none !important; } }
"""

FIELD_PROPS = "outlined dense hide-bottom-space no-error-icon color=primary"
_installed: list[bool] = []
_ids = itertools.count(1)


def install_defaults() -> None:
    """Class-wide control defaults (docs/UI_GUIDELINES.md §3), installed once.

    NiceGUI copies default props per class, so every class is set explicitly.
    """
    if _installed:
        return
    for element in (ui.input, ui.number):
        element.default_props(FIELD_PROPS)
    ui.textarea.default_props(FIELD_PROPS + " autogrow")
    ui.select.default_props(
        FIELD_PROPS + " options-dense behavior=menu popup-content-class=bl-menu"
    )
    ui.switch.default_props("color=primary dense")
    ui.button.default_props("no-caps unelevated")
    ui.table.default_props("flat bordered dense")
    ui.table.default_classes("bl-table")
    _installed.append(True)


def apply() -> None:
    """Colours, CSS and dark mode following the system setting (once per page)."""
    install_defaults()
    ui.colors(**TOKENS)
    ui.add_css(CSS)
    ui.dark_mode(None)  # None: follow the system


# --- page structure ---------------------------------------------------------------------
def intro(text: str) -> None:
    """The one-sentence purpose of an expert tab, right under the tab row."""
    ui.label(text).classes("bl-lead")


@contextmanager
def card(title: str = "", subtitle: str = "") -> Iterator[None]:
    """A card with an optional heading and one explanatory sentence (guided pages)."""
    with ui.column().classes("bl-card gap-3"):
        if title:
            ui.label(title).classes("bl-h2")
        if subtitle:
            ui.label(subtitle).classes("bl-muted").style("margin-top:-.5rem")
        yield


class Section:
    """Handle of a section: ``body`` (the content column) and ``actions`` (header right)."""

    def __init__(self, body: Any, actions: Any, status: Any) -> None:
        self.body, self.actions, self.status = body, actions, status


@contextmanager
def section(title: str, purpose: str = "", *, anchor: str | None = None) -> Iterator[Section]:
    """Section card: header (title, one-line purpose, status chip + actions on the
    right), divider, body. ``anchor`` makes it a target of :func:`section_nav`."""
    outer = ui.column().classes("bl-section gap-0")
    if anchor:
        outer.props(f'id="{anchor}"')
    with outer:
        with ui.row().classes("bl-section-head items-center justify-between no-wrap gap-4"):
            with ui.column().classes("gap-0 min-w-0"):
                ui.label(title).classes("bl-h2")
                if purpose:
                    ui.label(purpose).classes("bl-help")
            with ui.row().classes("items-center gap-2 no-wrap"):
                status = ui.row().classes("items-center gap-2 no-wrap")
                actions = ui.row().classes("items-center gap-2 no-wrap")
        body = ui.column().classes("bl-section-body gap-4 w-full")
        with body:
            yield Section(body, actions, status)


@contextmanager
def group(title: str) -> Iterator[None]:
    """A titled sub-group inside a section or expansion (no further disclosure)."""
    with ui.column().classes("bl-group gap-3"):
        ui.label(title).classes("bl-h3")
        yield


@contextmanager
def expansion_section(title: str, summary: str = "", *, opened: bool = False) -> Iterator[None]:
    """A collapsible section: title + one-line summary in the header, section padding."""
    expansion = (
        ui.expansion(value=opened)
        .classes("bl-section overflow-hidden")
        .props('header-class="q-px-lg q-py-sm"')
    )
    with expansion.add_slot("header"), ui.column().classes("gap-0 min-w-0 grow justify-center"):
        ui.label(title).classes("bl-h3")
        if summary:
            ui.label(summary).classes("bl-help bl-ellipsis")
    # the expansion content already has NiceGUI's 16 px padding: add 8 px to reach 24 px
    with expansion, ui.column().classes("gap-3 w-full q-px-sm q-pb-sm"):
        yield


def section_nav(items: Sequence[tuple[str, str]]) -> None:
    """Sticky row of anchor links (anchor, label) for tabs with three or more sections."""
    with ui.row().classes("bl-section-nav gap-2"):
        for anchor, label in items:
            ui.link(label, f"#{anchor}")


@contextmanager
def form_grid(cols: int = 2) -> Iterator[None]:
    """Grid for short related fields; ``field(..., span=True)`` spans all columns."""
    with ui.element("div").classes("bl-grid").style(f"--cols:{cols}"):
        yield


@contextmanager
def field(
    label: str, help: str = "", *, optional: bool = False, span: bool = False
) -> Iterator[str]:
    """Label above, control (created by the caller, gets no ``label=``), help below.

    Yields an id; pass it to the control with ``.props(f'for={id}')`` so the label is
    bound to it (screen readers, click on label focuses the control).
    """
    uid = f"blf{next(_ids)}"
    box = ui.element("div").classes("bl-field" + (" bl-span" if span else ""))
    with box:
        text = f"{label} ({tr('optional')})" if optional else label
        ui.html(f'<label class="bl-label" for="{uid}">{html.escape(text)}</label>')
        yield uid
        if help:
            ui.label(help).classes("bl-help")


def text_field(
    label: str,
    value: str = "",
    *,
    help: str = "",
    optional: bool = False,
    span: bool = False,
    mono: bool = False,
    on_change: Callable[[Any], Any] | None = None,
) -> ui.input:
    with field(label, help, optional=optional, span=span) as uid:
        control = ui.input(value=value, on_change=on_change).props(f"for={uid}").classes("w-full")
        if mono:
            control.classes("bl-mono")
    return control


def select_field(
    label: str,
    options: Any,
    value: Any = None,
    *,
    help: str = "",
    optional: bool = False,
    span: bool = False,
    multiple: bool = False,
    with_input: bool = False,
    on_change: Callable[[Any], Any] | None = None,
    **kwargs: Any,
) -> ui.select:
    with field(label, help, optional=optional, span=span) as uid:
        control = (
            ui.select(
                options,
                value=value,
                multiple=multiple,
                with_input=with_input,
                on_change=on_change,
                **kwargs,
            )
            .props(f"for={uid}")
            .classes("w-full")
        )
        if multiple:
            control.props("use-chips")
    return control


def number_field(
    label: str,
    value: float | None = None,
    *,
    help: str = "",
    unit: str = "",
    optional: bool = False,
    span: bool = False,
    on_change: Callable[[Any], Any] | None = None,
    **kwargs: Any,
) -> ui.number:
    with field(label, help, optional=optional, span=span) as uid:
        control = (
            ui.number(value=value, on_change=on_change, **kwargs)
            .props(f"for={uid}")
            .classes("w-full")
        )
        if unit:
            control.props(f'suffix="{unit}"')
    return control


# --- actions ----------------------------------------------------------------------------
_KIND_PROPS = {
    "primary": "",
    "secondary": "outline color=primary",
    "quiet": "flat color=primary",
    "danger": "flat color=negative",
}


def action(
    label: str,
    on_click: Callable[..., Any] | None = None,
    *,
    kind: str = "secondary",
    icon: str | None = None,
) -> ui.button:
    """Button of one hierarchy level: primary (one per tab) / secondary / quiet / danger."""
    button = ui.button(label, icon=icon, on_click=on_click)
    if _KIND_PROPS[kind]:
        button.props(_KIND_PROPS[kind])
    return button


def icon_button(
    icon: str, tooltip: str, on_click: Callable[..., Any] | None = None, *, danger: bool = False
) -> ui.button:
    """Neutral icon-only button (row actions); always with tooltip and aria-label."""
    button = (
        ui.button(icon=icon, on_click=on_click, color=None)
        .props(f'flat round dense aria-label="{tooltip}"')
        .classes("bl-icon-btn" + (" bl-danger" if danger else ""))
    )
    button.tooltip(tooltip)
    return button


def menu_button(
    label: str, items: dict[str, Callable[[], Any]], *, icon: str = "add", kind: str = "secondary"
) -> ui.button:
    """A button that opens a menu of actions (instead of 'select + Add' pairs)."""
    button = action(label, kind=kind, icon=icon)
    with button, ui.menu().props("content-class=bl-menu"):
        for text, callback in items.items():
            ui.menu_item(text, on_click=callback).mark(text)  # the words: findable in tests
    return button


def action_menu(
    label: str,
    items: Sequence[tuple[str, Callable[..., Any], str, str | None]],
    *,
    icon: str,
    kind: str = "quiet",
) -> ui.button | None:
    """A group of actions behind one button (dev log R14): items are (label, callback,
    marker, icon); nothing when the group is empty."""
    if not items:
        return None
    button = action(label, kind=kind, icon=icon).props("icon-right=expand_more")
    with button, ui.menu().props("content-class=bl-menu"):
        for text, callback, marker, item_icon in items:
            with (
                ui.menu_item(on_click=callback).mark(marker),
                ui.row().classes("items-center gap-2 no-wrap"),
            ):
                if item_icon:
                    ui.icon(item_icon, size="xs")
                ui.label(text)
    return button


def segmented(
    options: dict[str, str],
    value: str,
    on_change: Callable[[Any], Any],
    *,
    label: str = "",
) -> ui.toggle:
    """Segmented switch between 2-4 modes (expert tabs, UI_GUIDELINES §3); ``label`` is
    its accessible name."""
    toggle = (
        ui.toggle(options, value=value, on_change=on_change)
        .props("flat no-caps toggle-color=primary")
        .classes("bl-segment")
    )
    if label:
        toggle.props(f'aria-label="{label}"')
    return toggle


@contextmanager
def dialog_card(title: str, subtitle: str = "", width: str = "32rem") -> Iterator[None]:
    """Card body of a dialog: title, optional subtitle, content (Quasar caps dialogs at
    560 px; this sets the width). Use inside ``ui.dialog()``."""
    with (
        ui.column()
        .classes("bl-card bl-dialog gap-4")
        .style(f"width: min({width}, 90vw); max-width: none")
    ):
        with ui.column().classes("gap-1"):
            ui.label(title).classes("bl-h2")
            if subtitle:
                ui.label(subtitle).classes("bl-help")
        yield


def confirm(
    title: str,
    text: str,
    label: str,
    on_confirm: Callable[[], Any],
    *,
    keep: str | None = None,
    icon: str | None = None,
    danger: bool = True,
) -> None:
    """Confirmation: ``keep`` (default Cancel) closes, the filled ``label`` button (red
    when ``danger``) runs ``on_confirm``."""
    with ui.dialog() as dialog, dialog_card(title):
        if text:
            ui.label(text)
        with footer():
            action(keep or tr("Cancel"), dialog.close, kind="quiet")
            button = action(
                label, lambda: (dialog.close(), on_confirm()), kind="primary", icon=icon
            )
            if danger:
                button.props("color=negative")
    dialog.on("hide", lambda _e: dialog.delete())
    dialog.open()


@contextmanager
def toolbar() -> Iterator[Any]:
    """One row above a list: add actions left; yields the right-hand slot for switches."""
    with ui.row().classes("w-full items-center justify-between gap-2 no-wrap"):
        left = ui.row().classes("items-center gap-2")
        right = ui.row().classes("items-center gap-2")
        with left:
            yield right


@contextmanager
def footer() -> Iterator[Any]:
    """Bottom row of a tab/section: actions right-aligned (primary last); yields the row."""
    with ui.row().classes("w-full justify-end items-center gap-2") as row:
        yield row


# --- status and empty -------------------------------------------------------------------
def hint(text: str, icon: str = "lightbulb") -> None:
    """A short, friendly explanation ("what does this mean?")."""
    with ui.row().classes("bl-hint items-start no-wrap gap-2 w-full"):
        ui.icon(icon, size="sm").classes("text-primary")
        ui.label(text)


_STATUS_ICON = {"positive": "check_circle", "warning": "warning", "negative": "error"}


def _status_colour(kind: str) -> str:
    """``neutral``: muted text (a status that is neither good nor bad news)."""
    return "bl-muted" if kind == "neutral" else f"text-{kind}"


def status_line(text: str, kind: str = "positive") -> None:
    """Status as icon + word (never colour alone)."""
    with ui.row().classes(f"items-center gap-2 no-wrap {_status_colour(kind)}"):
        ui.icon(_STATUS_ICON.get(kind, "info"))
        ui.label(text).classes("min-w-0")


def status_chip(text: str, kind: str = "positive") -> None:
    """Small status in a section header (icon + word)."""
    with ui.row().classes(f"items-center gap-1 no-wrap {_status_colour(kind)} bl-help"):
        ui.icon(_STATUS_ICON.get(kind, "info"), size="xs")
        ui.label(text)


def problem_chip(problems: Sequence[Any]) -> None:
    """Header chip of a section: the blocking problems, else the warnings (nothing when
    clean)."""
    errors = sum(p.severity == "error" for p in problems)
    if errors:
        status_chip(tr("{n} problem(s)", n=errors), "negative")
    elif problems:
        status_chip(tr("{n} warning(s)", n=len(problems)), "warning")


class Pending:
    """Unsaved edits: an 'Unsaved' chip in ``status`` and the Apply action(s), both
    hidden until the first edit (``mark``) - UI_GUIDELINES §1."""

    def __init__(self, status: Any) -> None:
        with status:
            chip = ui.row().classes("items-center")
            with chip:
                status_chip(tr("Unsaved"), "warning")
        self._hidden: list[Any] = []
        self.watch(chip)

    def watch(self, element: Any) -> Any:
        """Hide ``element`` (e.g. an Apply button) until the first edit."""
        element.set_visibility(False)
        self._hidden.append(element)
        return element

    def footer(self, label: str, on_apply: Callable[[], Any], *, icon: str | None = None) -> None:
        """A footer row with the secondary Apply action."""
        with footer() as row:
            action(label, on_apply, kind="secondary", icon=icon)
        self.watch(row)

    def mark(self, *_args: Any) -> None:
        for element in self._hidden:
            element.set_visibility(True)


def status_strip(problems: Sequence[Any], prefix: str | None = None) -> None:
    """One line for a tab or section: the number of blocking problems / warnings in
    ``prefix`` (config path). Nothing when clean - the Checks panel says the rest."""
    shown = [p for p in problems if prefix is None or str(p.path).startswith(prefix)]
    errors = [p for p in shown if p.severity == "error"]
    warnings = [p for p in shown if p.severity != "error"]
    if not shown:
        return
    with ui.column().classes("w-full gap-1"):
        if errors:
            status_line(tr("{n} problem(s) block the analysis", n=len(errors)), "negative")
        if warnings:
            status_line(tr("{n} warning(s)", n=len(warnings)), "warning")
        for problem in shown[:6]:
            ui.label(
                f"{problem.path}: {problem.message}" if problem.path else problem.message
            ).classes("bl-help bl-mono")


def empty_state(
    icon: str,
    title: str,
    text: str = "",
    action_label: str | None = None,
    on_action: Callable[[], Any] | None = None,
) -> None:
    """Icon, title, why it is empty, the next action. No raw paths, no warning icons."""
    with ui.column().classes("bl-empty items-center gap-2"):
        ui.icon(icon, size="48px").classes("bl-muted")
        ui.label(title).classes("bl-h3")
        if text:
            ui.label(text).classes("bl-help").style("max-width: 32rem")
        if action_label:
            action(action_label, on_action, kind="secondary")


def local_view_chip() -> None:
    """Marks a view that may show measurement or subject IDs (stays on this machine)."""
    with ui.row().classes("items-center gap-1 no-wrap bl-chip"):
        ui.icon("lock", size="xs")
        ui.label(tr("Local view"))
    ui.tooltip(tr("May show IDs; never part of shareable outputs."))


# --- explain layer and results (docs/CONCEPT.md §5.2-5.3) --------------------------------
def explain_button(explanation: Explanation, **params: Any) -> ui.button:
    """The "?" of a number or figure: a menu with what it means, how it was computed
    (``{placeholders}`` filled from ``params``) and the source (citations untranslated)."""
    button = (
        ui.button(icon="help_outline", color=None)
        .props(f'flat round dense size=sm aria-label="{html.escape(tr("Explain"))}"')
        .classes("bl-explain-btn")
    )
    button.tooltip(tr("Explain"))
    lines = (
        (tr("What it means"), tr(explanation.what)),
        (tr("How it was computed"), tr(explanation.how, **params)),
        (tr("Source"), explanation.source),
    )
    with button, ui.menu().props("content-class=bl-menu"), ui.column().classes("bl-explain gap-3"):
        for term, text in lines:
            if text:
                with ui.column().classes("gap-0"):
                    ui.label(term).classes("bl-explain-term")
                    ui.label(text)
        for entry in _glossary_terms(explanation):  # "More in the help" (M25 B)
            ui.link(
                tr("More in the help: {term}", term=tr(entry.term)), f"/help#term-{entry.key}"
            ).classes("bl-help")
    return button


def _glossary_terms(explanation: Explanation) -> list[Any]:
    from breathlab.report.explain import EXPLAIN
    from breathlab.report.glossary import terms_for

    key = next((k for k, v in EXPLAIN.items() if v is explanation), None)
    return terms_for(key) if key else []


def stat(
    value: Any,
    label: str,
    *,
    sub: str = "",
    warn: bool = False,
    explanation: Explanation | None = None,
    sub_explanation: Explanation | None = None,
    **params: Any,
) -> None:
    """A key number: value, label and an optional second line, each with its "?"."""
    with ui.column().classes("bl-stat gap-0" + (" bl-stat-warn" if warn else "")):
        ui.label(str(value)).classes("bl-stat-value")
        for text, about in ((label, explanation), (sub, sub_explanation)):
            if text:
                with ui.row().classes("items-center gap-1 no-wrap"):
                    ui.label(text).classes("bl-help min-w-0")
                    if about is not None:
                        explain_button(about, **params)


def icon_array(filled: int, label: str, *, total: int = 100, columns: int = 10) -> None:
    """``filled`` of ``total`` as dots, filled ones first row by row (icon array: Galesic
    et al. 2009); ``label`` is its accessible name."""
    step, radius = 14, 5
    dots = "".join(
        '<circle cx="{}" cy="{}" r="{}"{}/>'.format(
            step * (i % columns) + step // 2,
            step * (i // columns) + step // 2,
            radius,
            ' class="bl-on"' if i < filled else "",
        )
        for i in range(total)
    )
    width, height = step * columns, step * -(-total // columns)
    name = html.escape(label)
    ui.html(
        f'<svg class="bl-icons" role="img" aria-label="{name}" width="{width}" height="{height}"'
        f' viewBox="0 0 {width} {height}"><title>{name}</title>{dots}</svg>',
        sanitize=False,  # generated here; the only text is escaped
    )


def figure(
    src: str,
    alt: str,
    title: str,
    caption: str,
    explanation: Explanation | None = None,
    **params: Any,
) -> ui.element:
    """A figure tile: title with its "?", one "what does this show" line, the image."""
    with ui.column().classes("bl-tile gap-2"):
        with ui.row().classes("items-center justify-between no-wrap w-full"):
            ui.label(title).classes("bl-h3")
            if explanation is not None:
                explain_button(explanation, **params)
        ui.label(caption).classes("bl-help")
        image = ui.element("img").classes("bl-figure")
        image.props["src"], image.props["alt"] = src, alt
    return image


# --- data display -----------------------------------------------------------------------
def data_table(
    rows: list[dict[str, Any]],
    columns: Sequence[tuple[str, str]],
    *,
    row_key: str | None = None,
    numeric: Sequence[str] = (),
    mono: Sequence[str] = (),
    max_height: str = "60vh",
    **kwargs: Any,
) -> ui.table:
    """Table with translated headers (columns = (field, label)), right-aligned numbers,
    sticky header, scrolling inside its box."""
    cols = [
        {
            "name": key,
            "label": label,
            "field": key,
            "align": "right" if key in numeric else "left",
            "sortable": True,
            "classes": "bl-mono" if key in mono else "",
        }
        for key, label in columns
    ]
    table = ui.table(
        rows=rows, columns=cols, row_key=row_key or (columns[0][0] if columns else "id"), **kwargs
    ).props(f'no-data-label="{tr("No entries")}" virtual-scroll')
    table.style(f"max-height: {max_height}")
    return table


def frame_rows(frame: Any, limit: int = 500, *, missing: Any = "") -> list[dict[str, Any]]:
    """The first ``limit`` rows of a DataFrame as table rows: numbers and booleans kept,
    everything else as text, missing values as ``missing``; ``_key`` is the row number."""
    head = frame.head(limit)
    records = []
    for index, record in enumerate(
        head.astype(object).where(head.notna(), None).to_dict("records")
    ):
        row = {
            str(k): missing if v is None else (v if isinstance(v, int | float | bool) else str(v))
            for k, v in record.items()
        }
        row["_key"] = index
        records.append(row)
    return records


def list_row(
    chip: str,
    title: str,
    sub: str = "",
    *,
    selected: bool = False,
    indent: bool = False,
    on_click: Callable[[], Any] | None = None,
    actions: Sequence[tuple[str, str, Callable[[], Any], bool]] = (),
) -> Any:
    """One-line list row: fixed-width chip, title + mono sub (ellipsis), actions on
    hover/focus/selection. ``actions`` = (icon, tooltip, callback, danger)."""
    row = ui.row().classes(
        "bl-row items-center no-wrap gap-2"
        + (" bl-selected" if selected else "")
        + (" bl-row-indent" if indent else "")
    )
    row.props('tabindex=0 role="option"' + (' aria-selected="true"' if selected else ""))
    if on_click is not None:
        row.on("click", lambda _e: on_click())
        row.on("keydown.enter", lambda _e: on_click())
    with row:
        ui.label(chip).classes("bl-chip bl-chip-fixed")
        with ui.row().classes("items-baseline gap-2 no-wrap grow bl-ellipsis"):
            ui.label(title).classes("font-medium bl-ellipsis")
            if sub:
                ui.label(sub).classes("bl-mono bl-muted bl-ellipsis")
        with ui.row().classes("bl-row-actions items-center gap-0 no-wrap"):
            for icon, tooltip, callback, danger in actions:
                icon_button(icon, tooltip, callback, danger=danger).on(
                    "click.stop", lambda _e: None
                )
    return row


def code_editor(value: str, *, language: str = "YAML", min_height: str = "12rem") -> Any:
    """Code / YAML / pattern editor in a bordered box."""
    with ui.element("div").classes("bl-code"):
        # NiceGUI gives the editor a fixed height; set it instead of a min-height
        editor = ui.codemirror(value, language=language).classes("w-full")
        editor.style(f"height: {min_height}")
    return editor


# --- guided choices ---------------------------------------------------------------------
class OptionCards:
    """Single choice as large cards: label, optional technical term, explanation.

    Use instead of radio buttons / dropdowns for up to about four options. Exposes
    ``value`` like an input element. Keyboard: Tab to a card, Enter / Space selects.

    ``compare`` (dev log R11): the options that may also be computed as comparisons,
    with the ones ticked in ``compared``; each gets a check box next to its card (not
    inside it: no control within a control), and the chosen card is marked as the
    primary analysis while something is compared. ``on_compare`` receives the ticked
    options.
    """

    def __init__(
        self,
        options: dict[str, dict[str, str]],
        value: str | None = None,
        on_change: Callable[[Any], Any] | None = None,
        *,
        compare: Sequence[str] = (),
        compared: Sequence[str] = (),
        on_compare: Callable[[list[str]], Any] | None = None,
    ) -> None:
        self.options = options
        self.value = value
        self._on_change = on_change
        self._cards: dict[str, Any] = {}
        self.compared = [k for k in compared if k in options]
        self._on_compare = on_compare
        with ui.column().classes("w-full gap-2").props('role="radiogroup"'):
            for key, info in options.items():
                if compare:
                    with ui.row().classes("w-full items-center no-wrap gap-3"):
                        self._card(key, info, primary=bool(self.compared) and key == value)
                        if key in compare:
                            ui.checkbox(
                                tr("Compare"),
                                value=key in self.compared,
                                on_change=lambda e, k=key: self._tick(k, e.value),
                            ).classes("bl-compare").props(
                                f'aria-label="{tr("Also compute as a comparison")}: '
                                f'{info["label"]}"'
                            ).mark(f"compare-{key}")
                        else:
                            ui.element("div").classes("bl-compare")
                else:
                    self._card(key, info)
        self._mark()

    def _card(self, key: str, info: dict[str, str], primary: bool = False) -> None:
        card_el = (
            ui.column()
            .classes("bl-option gap-0")
            .props('tabindex=0 role="radio"')
            .mark(f"option-{key}")  # for tests: the simulated click does not bubble
        )
        card_el.on("click", lambda _e, k=key: self.select(k))
        card_el.on("keydown.enter", lambda _e, k=key: self.select(k))
        card_el.on("keydown.space.prevent", lambda _e, k=key: self.select(k))
        with card_el:
            with ui.row().classes("items-center gap-2"):
                ui.label(info["label"]).classes("font-medium")
                if info.get("recommended"):
                    ui.label(tr("recommended")).classes("bl-badge-rec")
                if primary:
                    ui.label(tr("primary analysis")).classes("bl-badge-primary")
            if info.get("term"):
                ui.label(info["term"]).classes("bl-term")
            if info.get("text"):
                ui.label(info["text"]).classes("bl-help")
        self._cards[key] = card_el

    def _tick(self, key: str, on: bool) -> None:
        ticked = [k for k in self.compared if k != key]
        if on:
            ticked.append(key)
        self.compared = [k for k in self.options if k in ticked]  # in the cards' order
        if self._on_compare is not None:
            self._on_compare(list(self.compared))

    def _mark(self) -> None:
        for key, card_el in self._cards.items():
            chosen = key == self.value
            card_el.props(f'aria-checked="{"true" if chosen else "false"}"')
            if chosen:
                card_el.classes(add="bl-selected")
            else:
                card_el.classes(remove="bl-selected")

    def select(self, key: str) -> None:
        self.value = key
        self._mark()
        if self._on_change is not None:
            self._on_change(type("Change", (), {"value": key})())
