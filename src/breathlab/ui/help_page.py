"""The help page (dev log M25 B): glossary A-Z with a search, how an analysis runs and
where the data stay. Texts from ``report/glossary.py``, translated with the catalogs."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from breathlab.i18n import tr
from breathlab.report import glossary
from breathlab.ui import theme, updates_view

HOW = (
    "Files: breathlab reads the measurement files and what their names say (person, "
    "replicate, date, device).",
    "Comparison: which groups are compared - from folders or from a label table.",
    "Analysis: how the comparison is analysed - the preprocessing, the model and how "
    "thorough (a quick check in minutes, the full analysis for results you report).",
    "Additional analyses: further questions the same data can answer, each optional.",
    "Results: the headline in one sentence, the evidence behind it with its warnings, and "
    'every table and figure. Every number has its "?".',
)
DATA = (
    "Your data stay on your computer: breathlab sends nothing about you, your projects or "
    "your measurements. Its only network request asks GitHub for the latest version "
    "(section Version below).",
    "A run folder has two parts: 'shareable' holds aggregates only (report, tables, "
    "figures); 'private' holds everything that names a sample or a person (per-sample "
    "tables, logs with IDs). Share only 'shareable'.",
    "Your measurement files are only read, never changed.",
)


def help_page(ctx: Any) -> None:
    query = {"text": ""}

    with theme.section(
        tr("How an analysis runs"), tr("The cards of Check & start, then the results")
    ):
        for line in HOW:
            ui.label(tr(line))
    with theme.section(
        tr("Where your data stay"), tr("What is kept private and what can be shared")
    ):
        for line in DATA:
            ui.label(tr(line))

    updates_view.section()

    with theme.section(tr("Glossary"), tr("The words of breathlab in plain language")):
        theme.text_field(
            tr("Search"),
            "",
            optional=True,
            on_change=lambda e: (query.update(text=e.value or ""), terms.refresh()),
        ).mark("glossary-search")

        @ui.refreshable
        def terms() -> None:
            found = _matching(query["text"])
            if not found:
                ui.label(tr("No term matches.")).classes("bl-help")
            for term in found:
                with (
                    ui.column()
                    .classes("gap-1 w-full")
                    .props(f'id="term-{term.key}"')
                    .mark(f"term-{term.key}")
                ):
                    ui.label(tr(term.term)).classes("text-weight-medium")
                    ui.label(tr(term.text))
                    if term.related:
                        names = ", ".join(tr(glossary.BY_KEY[k].term) for k in term.related)
                        ui.label(tr("See also: {terms}", terms=names)).classes("bl-help")
                    if term.source:
                        ui.label(term.source).classes("bl-help text-italic")

        terms()


def _matching(text: str) -> list[glossary.Term]:
    """Search in the English and the shown (translated) words, A-Z by the shown term."""
    words = [w for w in text.lower().split() if w]
    found = [
        t
        for t in glossary.TERMS
        if all(w in f"{t.term} {t.text} {tr(t.term)} {tr(t.text)}".lower() for w in words)
    ]
    return sorted(found, key=lambda t: tr(t.term).lower())
