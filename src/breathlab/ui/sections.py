"""Run-wide sections of the results page (dev log U8 part D): quality control (QC
samples, drift correction, room air) and further analyses (model comparison, net
benefit, feature-wise screens, selection stability, internal-external validation,
balance). Built from ``results.json`` (aggregates only); every number has its "?"."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from nicegui import ui

from breathlab.i18n import tr
from breathlab.report.explain import EXPLAIN
from breathlab.ui import theme


def number_text(value: Any, digits: int = 2) -> str:
    """A number of the summary on screen ("?" when it is missing or NaN)."""
    if not isinstance(value, int | float) or value != value:
        return "?"
    return f"{value:.{digits}f}"


def interval_text(level: Any, low: Any, high: Any) -> str:
    """An interval on screen; ``level`` None (runs before 0.3.0): 0.95."""
    if number_text(low) == "?" and number_text(high) == "?":
        return tr("no interval")
    percent = round(100 * (level or 0.95))
    return tr("{level} % CI {lo} to {hi}", level=percent, lo=number_text(low), hi=number_text(high))


SCREEN_LABELS = {
    "adjusted": "adjusted model per feature",
    "mixed": "mixed model per feature",
    "mixed_time": "group x time per feature",
    "within": "within-person test per feature",
    "correlation": "correlation per feature",
    "kruskal": "Kruskal-Wallis test per feature",
}


def quality_section(
    quality: dict[str, Any], figure_src: Callable[[str], str | None] | None = None
) -> None:
    with theme.section(
        tr("Quality control"),
        tr("QC, blank and room-air samples measured with the study"),
    ):
        with ui.element("div").classes("bl-stats"):
            qc = quality.get("qc_samples")
            if qc:
                theme.stat(
                    number_text(qc.get("median_rsd"), 1) + " %",
                    tr("median RSD of the features in the QC samples"),
                    sub=tr("{n} QC samples", n=qc.get("qc", "?")),
                    warn=bool(qc.get("few_qc")),
                    explanation=EXPLAIN["qc_precision"],
                )
                theme.stat(
                    number_text(qc.get("median_d_ratio"), 1) + " %",
                    tr("median D-ratio (technical / total spread)"),
                    explanation=EXPLAIN["qc_precision"],
                )
            drift = quality.get("qc_drift")
            if drift:
                theme.stat(
                    str(drift.get("features_left_out", "?")),
                    tr("features left out by the drift correction"),
                    warn=bool(drift.get("few_qc")),
                    explanation=EXPLAIN["qc_drift"],
                )
            room = quality.get("room_air")
            if room:
                theme.stat(
                    str(room.get("on_breath", "?")),
                    tr("features that come from breath"),
                    sub=tr("{n} breath / room-air pairs", n=room.get("pairs", "?")),
                    explanation=EXPLAIN["room_air"],
                )
        if quality.get("qc_samples"):  # follow-up no. 19 (dev log M25 F)
            from breathlab.planning.addons import QC_LIMITS

            ui.label(tr(QC_LIMITS)).classes("bl-help").mark("qc-limits")
        if any((quality.get(k) or {}).get("few_qc") for k in ("qc_samples", "qc_drift")):
            theme.status_line(
                tr("Fewer QC samples than recommended: the QC numbers are uncertain."),
                "warning",
            )
        rows = (quality.get("room_air") or {}).get("rows") or []
        if rows:
            with theme.group(tr("Room air")):
                theme.data_table(
                    [
                        {"quantity": r["quantity"], "value": _value(r["value"]), "_key": i}
                        for i, r in enumerate(rows)
                    ],
                    [("quantity", tr("Quantity")), ("value", tr("Value"))],
                    row_key="_key",
                    numeric=("value",),
                ).mark("room-air-table")
        figures = [
            (item, src)
            for item in quality.get("figures") or []
            if figure_src is not None and (src := figure_src(item.get("path", "")))
        ]
        texts = {
            "qc_pca": (
                tr("QC samples among the study samples"),
                tr(
                    "Principal components of all samples; the QC samples should lie close together."
                ),
            ),
            "qc_rsd": (
                tr("Precision per feature"),
                tr("RSD of every feature in the QC samples, with the acceptance value."),
            ),
        }
        if figures:
            with ui.element("div").classes("bl-tiles"):
                for item, src in figures:
                    title, caption = texts.get(item["kind"], (item["title"], ""))
                    theme.figure(
                        src,
                        title,
                        title,
                        caption,
                        EXPLAIN.get(f"{item['kind']}_figure"),
                    ).mark(item["kind"])


def _value(value: Any) -> Any:
    """A whole number without decimals; other numbers with two."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return round(value, 2) if isinstance(value, float) else value


def further_section(further: dict[str, Any]) -> None:
    with theme.section(tr("Further analyses"), tr("The additional analyses chosen for this run")):
        comparisons = further.get("model_comparison") or []
        added = further.get("added_later") or {}
        later = set(added.get("added") or [])
        if comparisons:
            with theme.group(tr("Model comparison")):
                if later:  # dev log R12: said, not hidden
                    ui.label(
                        tr(
                            "Added after the results of run {run} were seen, not "
                            "pre-specified (exploratory): {models}. The primary model is "
                            "unchanged.",
                            run=added.get("run"),
                            models=", ".join(added.get("added") or []),
                        )
                    ).classes("bl-help").mark("added-later")
                for item in comparisons:
                    with ui.row().classes("items-center gap-2"):
                        if item.get("model") in later:
                            theme.status_chip(tr("added later"), kind="warning")
                        if item.get("comparable"):
                            text = tr(
                                "{model} vs {reference}: AUC difference {d} ({ci})",
                                model=item.get("model"),
                                reference=item.get("primary_model"),
                                d=number_text(item.get("auc_difference")),
                                ci=interval_text(
                                    item.get("level"), item.get("ci_low"), item.get("ci_high")
                                ),
                            )
                        else:
                            text = tr(
                                "{model} vs {reference}: not comparable (different rows)",
                                model=item.get("model"),
                                reference=item.get("primary_model"),
                            )
                        ui.label(text).mark("model-comparison")
                        theme.explain_button(EXPLAIN["model_comparison"])
        benefit = further.get("net_benefit") or []
        if benefit:
            with theme.group(tr("Net benefit")):
                for row in benefit:
                    with ui.row().classes("items-center gap-2"):
                        ui.label(
                            tr(
                                "{model} vs {reference} at risk {t}: {d} ({ci})",
                                model=row.get("model"),
                                reference=row.get("primary_model"),
                                t=number_text(row.get("threshold")),
                                d=number_text(row.get("difference"), 3),
                                ci=interval_text(
                                    row.get("level"), row.get("ci_low"), row.get("ci_high")
                                ),
                            )
                        ).mark("net-benefit")
                        theme.explain_button(EXPLAIN["net_benefit"])
        with ui.element("div").classes("bl-stats"):
            for kind, screen in (further.get("screens") or {}).items():
                theme.stat(
                    tr(
                        "{hits} of {n}",
                        hits=screen.get("significant", "?"),
                        n=screen.get("features", "?"),
                    ),
                    tr("features below the level: {what}", what=tr(SCREEN_LABELS[kind])),
                    explanation=EXPLAIN["screens"],
                )
            selection = further.get("selection")
            if selection:
                theme.stat(
                    number_text(selection.get("stability")),
                    tr("stability of the selected features"),
                    sub=interval_text(
                        None, selection.get("stability_low"), selection.get("stability_high")
                    ),
                    explanation=EXPLAIN["selection"],
                )
            iecv = further.get("internal_external")
            if iecv:
                theme.stat(
                    number_text(iecv.get("auc_median")),
                    tr("median AUC with one {field} left out in turn", field=iecv.get("field")),
                    sub=tr(
                        "range {lo} to {hi} over {n} clusters",
                        lo=number_text(iecv.get("auc_min")),
                        hi=number_text(iecv.get("auc_max")),
                        n=iecv.get("clusters_with_auc", "?"),
                    ),
                    explanation=EXPLAIN["internal_external"],
                )
        annotation = further.get("annotation")
        if annotation:
            _annotation(annotation)
        balance = further.get("balance")
        if balance:
            confounded = balance.get("fully_confounded") or []
            with ui.row().classes("items-center gap-2"):
                theme.status_line(
                    tr("Fully confounded with the groups: {fields}", fields=", ".join(confounded))
                    if confounded
                    else tr(
                        "No checked field is used by one group only ({fields}).",
                        fields=", ".join(balance.get("fields") or []),
                    ),
                    "warning" if confounded else "positive",
                )
                theme.explain_button(EXPLAIN["balance"])


def _annotation(found: dict[str, Any]) -> None:
    """GC-MS library candidates (dev log U14 B): the best candidate per feature."""
    with (
        ui.column().classes("w-full gap-0").mark("annotation"),
        theme.group(tr("Library candidates (GC-MS)")),
    ):
        ui.label(
            tr(
                "{hits} of {n} features have a library candidate ({library} library "
                "spectra); putatively annotated (MSI level 2), not identified.",
                hits=found.get("with_candidate", "?"),
                n=found.get("features", "?"),
                library=found.get("library", "?"),
            )
        )
        for row in found.get("best") or []:
            ui.label(
                tr(
                    "{feature}: {candidate} (similarity {score})",
                    feature=row.get("feature"),
                    candidate=row.get("candidate"),
                    score=number_text(row.get("score")),
                )
            ).classes("bl-mono")
        notes = [
            tr(
                "Without deconvolution co-eluting compounds share the spectrum; only a "
                "reference standard identifies a compound."
            )
        ]
        if found.get("by_importance"):
            notes.append(
                tr(
                    "The features were chosen by model importance (outcome-dependent; "
                    "descriptive only)."
                )
            )
        ui.label(" ".join(notes)).classes("bl-help")
