"""Screen 2, Plan (dev log R5): the proposal of an analysis for the project's data.

One row per decision (``planning.proposal``): the question, its status, the choices, the
reason and the sources. Answers go through ``planning.build.apply`` - the one writer of
the analysis. Below: further analyses, settings and variants, the checks before the
start (``planning.checks``) and the start. Nothing is decided here that the user does
not see.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

from nicegui import ui

from breathlab import paths
from breathlab.i18n import tr
from breathlab.planning import build, checks
from breathlab.planning import compare as comparisons
from breathlab.planning.proposal import ALL_TIMEPOINTS, VALUE, Decision, propose
from breathlab.references import cite
from breathlab.ui import theme
from breathlab.ui.app import Ctx

_STATUS = {
    "proposed": ("proposal", "info"),
    "asked": ("to answer", "warning"),
    "answered": ("set", "positive"),
    "optional": ("optional", "neutral"),
}
_LEVEL = {"block": "negative", "warning": "warning", "note": "neutral"}
_WHAT = ("device", "measurement date", "recording length")


def _text(text: str, params: dict[str, Any]) -> str:
    return tr(text, **params) if params else tr(text)


def _shown(decision: Decision) -> str:
    """The value of a decision in words."""
    value = decision.value
    if value is None:
        return "-"
    if isinstance(value, list):
        return ", ".join(tr(decision.choices.get(v, str(v))) for v in value)
    return tr(decision.choices.get(str(value), str(value))) if decision.choices else str(value)


def _word(decision: Decision, value: Any) -> str:
    """One value of a decision in words (the label of its choice)."""
    return tr(decision.choices.get(str(value), str(value)))


def _sources(decision: Decision) -> None:
    for key in decision.evidence:  # as the reference register prints them (untranslated)
        ui.label(cite(key)).classes("bl-help bl-cite")


def read_facts(config: Any) -> dict[str, Any]:
    """What the proposal needs from the files (in a thread): the profile, the recording
    lengths (eNose curves), and the facts of the further analyses."""
    from breathlab.ui.start import data_profile, facts_groups, needs_lengths

    facts: dict[str, Any] = {"profile": data_profile(config), "groups": facts_groups(config)}
    if needs_lengths(config):
        from breathlab.preprocess.steps import recording_lengths

        facts["lengths"] = recording_lengths(config)
    return facts


def plan_page(ctx: Ctx) -> None:
    from breathlab.ui.guide import comparison_choice, needs_project, start_analysis

    if needs_project(ctx):
        return
    state = ctx.state
    # open: the points still to settle, in page order, with the element to jump to;
    # tried: Start was clicked while points were open (only then they are listed on top)
    # reading: the files are read again after an answer the profile depends on
    work: dict[str, Any] = {
        "facts": None,
        "custom": {},
        "open": [],
        "tried": False,
        "reading": False,
    }

    def jump(element: Any) -> None:
        """Scroll to an element by the id NiceGUI gives it (never a custom one)."""
        ui.run_javascript(
            f'document.getElementById("{element.html_id}")'
            '?.scrollIntoView({behavior: "smooth", block: "center"})'
        )

    root = ui.column().classes("w-full gap-4")

    def decisions() -> list[Decision]:
        facts = work["facts"] or {}
        return propose(state, facts.get("profile"), facts.get("lengths"))

    def findings() -> list[checks.Finding]:
        facts = work["facts"] or {}
        if state.config is None or "profile" not in facts:
            return []
        return checks.check(state.config, facts["profile"])

    def stale() -> bool:
        """The project changed in what the profile depends on (the comparison, its design
        or its scope) since the files were read: design, persons on both sides and group
        sizes of the page would be those of the project before."""
        from breathlab import profile

        found = (work["facts"] or {}).get("profile")
        if found is None or state.config is None:
            return False
        return bool(found.key != profile.key_of(state.config))

    def shown_again() -> None:
        """After a change of the project: the page again, and the files read again when
        the change touched what the profile depends on."""
        ctx.changed()
        if stale() and not work["reading"]:
            work["reading"] = True
            with root:
                ui.timer(0.05, load, once=True)
        view.refresh()

    def answer(key: str, value: Any) -> None:
        try:
            build.apply(state, {key: value}, decisions())
        except (ValueError, KeyError) as exc:
            ui.notify(tr("Not taken: {problem}", problem=str(exc)), type="warning")
            return
        shown_again()

    def set_compare(key: str, values: list[Any]) -> None:
        """Further answers of ``key`` computed as comparisons (dev log R11)."""
        try:
            comparisons.set_compare(state, key, values)
        except (ValueError, KeyError) as exc:
            ui.notify(tr("Not taken: {problem}", problem=tr(str(exc))), type="warning")
        shown_again()

    def other_change() -> None:
        """Something else than an answer changed the analysis (further analyses, the
        comparison models): the comparisons are built again on it."""
        try:
            build.refresh(state)
        except ValueError as exc:
            ui.notify(tr("Not taken: {problem}", problem=str(exc)), type="warning")
        shown_again()

    def take_all() -> None:
        try:
            taken = build.accept_proposals(state, decisions())
        except (ValueError, KeyError) as exc:
            ui.notify(tr("Not taken: {problem}", problem=str(exc)), type="warning")
            return
        if taken:
            ui.notify(tr("{n} proposal(s) taken.", n=len(taken)), type="positive")
        shown_again()

    # --- one decision -------------------------------------------------------------------
    def choice_row(decision: Decision) -> None:
        selected = decision.value if decision.status in ("answered", "proposed") else None
        if decision.held is not None:  # a proposal the project does not follow: none chosen
            selected = None
        if not isinstance(selected, str) or selected not in decision.choices:
            selected = None  # a value the cards do not offer (never a crash of the page)
        options = {
            key: {"label": label if decision.key == "timepoints" and key != ALL_TIMEPOINTS
                  else tr(label)}
            for key, label in decision.choices.items()
        }  # fmt: skip
        offered = comparisons.offered(decision)
        compared = [c for c in decision.compare if isinstance(c, str)]
        if decision.key == "lengths":
            theme.OptionCards(
                options,
                value=selected,
                on_change=lambda e: lengths(e.value),
                compare=offered,
                compared=compared,
                on_compare=compare_lengths,
            )
            if work["custom"].get("open"):
                custom_lengths()
            return
        with ui.column().classes("w-full").mark(f"choices-{decision.key}"):
            theme.OptionCards(
                options,
                value=selected,
                on_change=lambda e, k=decision.key: answer(k, e.value),
                compare=offered,
                compared=compared,
                on_compare=lambda keys, k=decision.key: set_compare(k, keys),
            )
        if decision.key == "model":
            model_comparisons(decision)

    def compare_lengths(keys: list[str]) -> None:
        from breathlab.planning.analysis import curve_params

        counts = ((work["facts"] or {}).get("lengths") or {}).get("all") or {}
        set_compare("lengths", [curve_params(key, counts) for key in keys])

    def model_comparisons(decision: Decision) -> None:
        """The comparison models (the further analysis "Other models"): fitted on the same
        persons and compared paired with the primary model (dev log R11)."""
        from breathlab.planning import addons
        from breathlab.ui.extras import DRAFT_KEY, addon_facts

        facts = addon_facts(work["facts"] or {})
        if facts is None or addons.BY_KEY["models"].applies(facts) is not None:
            return
        # the model the project holds now (a proposal not taken yet is not in use)
        current = decision.held if decision.held is not None else decision.value
        primary = current if isinstance(current, str) else None
        offered = addons.comparison_models(facts.outcome, primary)
        chosen = addons.current(state)
        given = chosen.get("models")
        ticked = [] if given is None else (given.get("which") or list(offered))

        def toggle(key: str, on: bool) -> None:
            now = [k for k in offered if (k == key and on) or (k != key and k in ticked)]
            packages = dict(addons.current(state))
            if now:
                values = {k: v for k, v in (packages.get("models") or {}).items() if k != "which"}
                if len(now) < len(offered):
                    values["which"] = now
                packages["models"] = values
            else:
                packages.pop("models", None)
            try:
                addons.apply(state, packages, facts)
            except (ValueError, KeyError) as exc:
                ui.notify(tr("Not taken: {problem}", problem=str(exc)), type="warning")
            ctx.cache.pop(DRAFT_KEY, None)  # the form of the further analyses reads it anew
            other_change()

        with ui.column().classes("w-full gap-1").mark("compare-models"):
            ui.label(tr("Compare with other models")).classes("font-medium")
            ui.label(
                tr(
                    "Each model is fitted on the same persons and compared with the primary "
                    "model (difference of the AUC with a paired interval); the primary model "
                    "stays the result. +1 cross-validation per model."
                )
            ).classes("bl-help")
            with ui.row().classes("gap-4 flex-wrap"):
                for key, label in offered.items():
                    ui.checkbox(
                        tr(label),
                        value=key in ticked,
                        on_change=lambda e, k=key: toggle(k, e.value),
                    ).mark(f"compare-model-{key}")

    def lengths(choice: str) -> None:
        from breathlab.planning.analysis import curve_params

        counts = ((work["facts"] or {}).get("lengths") or {}).get("all") or {}
        if choice == "custom":
            work["custom"]["open"] = True
            view.refresh()
            return
        answer("lengths", curve_params(choice, counts))

    def custom_lengths() -> None:
        from breathlab.planning.analysis import curve_params

        counts = ((work["facts"] or {}).get("lengths") or {}).get("all") or {}
        with ui.row().classes("items-end gap-3"):
            first = theme.number_field(tr("First second"), 1, min=1, step=1)
            last = theme.number_field(tr("Last second"), None, min=1, step=1)

            def take() -> None:
                if not last.value:
                    ui.notify(tr("Enter the last second to use."), type="warning")
                    return
                work["custom"]["open"] = False
                answer(
                    "lengths",
                    curve_params("custom", counts, int(first.value or 1), int(last.value)),
                )

            theme.action(tr("Use these seconds"), take, kind="secondary")

    def number_row(decision: Decision, *, default: Any = None, own_default: bool = False) -> None:
        with ui.row().classes("items-end gap-3"):
            field = (
                theme.number_field(
                    tr("Your value"), decision.value if decision.status == "answered" else None
                )
                .classes("w-40")
                .mark(f"value-{decision.key}")
            )

            def take_own() -> None:
                if field.value is None or field.value == "":
                    ui.notify(tr("Enter a value."), type="warning")
                    return
                number = field.value
                answer(decision.key, int(number) if float(number).is_integer() else number)

            theme.action(tr("Use this value"), take_own, kind="secondary")
            if default is not None and decision.status != "answered":
                label = (
                    tr("Take {value} (default of breathlab)", value=default)
                    if own_default
                    else tr("Take {value} (proposal)", value=default)
                )
                theme.action(label, lambda: answer(decision.key, default), kind="quiet").mark(
                    f"take-{decision.key}"
                )

    def grid_row(decision: Decision) -> None:
        with ui.row().classes("items-center gap-3"):
            if decision.status != "answered":
                theme.action(
                    tr("Use the step's default grid"),
                    lambda: answer(decision.key, "step"),
                    kind="secondary",
                ).mark(f"take-{decision.key}")
            theme.action(
                tr("Edit in the expert area"),
                lambda: ui.navigate.to("/expert"),
                kind="quiet",
                icon="tune",
            )

    def decision_section(decision: Decision) -> None:
        word, kind = _STATUS["asked" if decision.open else decision.status]
        with theme.section(tr(decision.question), anchor=f"decision-{decision.key}") as section:
            with section.status:
                theme.status_chip(tr(word), kind)
            if decision.open:
                work["open"].append((decision.key, tr(decision.question), section.status))
            if decision.held is not None:
                # what a run would use now is not the proposal: said, never preselected
                ui.label(tr("Proposal: {value}", value=_word(decision, decision.proposal))).classes(
                    "font-medium"
                )
                ui.label(
                    tr(
                        "Not taken yet: the project still uses {value}. Take the proposal or "
                        "choose yourself.",
                        value=_word(decision, decision.held),
                    )
                ).classes("bl-help").mark(f"held-{decision.key}")
            if decision.status == "answered":
                ui.label(tr("Answer: {value}", value=_shown(decision))).classes("font-medium")
                if decision.proposal is not None and decision.proposal != decision.value:
                    ui.label(
                        tr("Proposal: {value}", value=tr(
                            decision.choices.get(str(decision.proposal), str(decision.proposal))
                        ))
                    ).classes("bl-help")  # fmt: skip
            if decision.compare:
                compared_note(decision)
            if decision.reason:
                ui.label(_text(decision.reason, decision.params)).classes("bl-help")
            _sources(decision)
            if decision.key == "outer_k":
                number_row(decision, default=decision.proposal)
            elif decision.choices:
                choice_row(decision)

    def compared_note(decision: Decision) -> None:
        """What is computed as a comparison next to the primary answer, and the
        comparisons that could not be built (each an open point)."""
        names = ", ".join(
            tr(decision.choices.get(str(c), str(c))) if decision.choices else str(c)
            for c in decision.compare
        )
        ui.label(tr("Also computed as comparisons: {names}", names=names)).classes(
            "font-medium"
        ).mark(f"compared-{decision.key}")
        ui.label(
            tr(
                "The primary analysis stays the result. Each comparison runs as an analysis "
                "of its own next to it and is shown beside it; none is picked afterwards "
                "(Steegen et al. 2016)."
            )
        ).classes("bl-help")
        for name, note in state.compare_notes.items():
            if note.key != decision.key:
                continue
            with ui.row().classes("w-full items-center gap-2") as row:
                theme.status_line(
                    tr(
                        "Comparison not built ({option}): {reason}",
                        option=tr(note.option),
                        reason=tr(note.reason),
                    ),
                    "negative",
                )
            label = tr("Comparison not built: {option}", option=tr(note.option))
            work["open"].append((f"compare:{name}", label, row))

    def compare_values_row(decision: Decision) -> None:
        """Further values of a value without a source, computed as comparisons."""
        if not comparisons.offered(decision):
            return
        with ui.row().classes("items-end gap-3"):
            field = (
                theme.number_field(tr("Also compute with"), None)
                .classes("w-40")
                .mark(f"compare-value-{decision.key}")
            )

            def add() -> None:
                if field.value is None or field.value == "":
                    ui.notify(tr("Enter a value."), type="warning")
                    return
                number = field.value
                number = int(number) if float(number).is_integer() else number
                set_compare(decision.key, [*decision.compare, number])

            theme.action(tr("Add as a comparison"), add, kind="quiet", icon="add").mark(
                f"add-compare-{decision.key}"
            )
        for value in decision.compare:
            with ui.row().classes("items-center gap-2"):
                ui.label(tr("Comparison: {value}", value=value)).classes("bl-mono")
                theme.action(
                    tr("Remove"),
                    lambda v=value: set_compare(
                        decision.key, [c for c in decision.compare if c != v]
                    ),
                    kind="quiet",
                    icon="close",
                ).mark(f"remove-compare-{decision.key}-{value}")
        for name, note in state.compare_notes.items():
            if note.key == decision.key:
                with ui.row().classes("items-center gap-2") as row:
                    theme.status_line(
                        tr(
                            "Comparison not built ({option}): {reason}",
                            option=note.option,
                            reason=tr(note.reason),
                        ),
                        "negative",
                    )
                label = tr("Comparison not built: {option}", option=note.option)
                work["open"].append((f"compare:{name}", label, row))

    def values_section(values: list[Decision]) -> None:
        open_values = [d for d in values if d.status == "asked"]
        with theme.section(
            tr("Values without a published source"),
            tr(
                "No published source gives these numbers. Give your own, or take the default "
                "of breathlab; the report names every one of them."
            ),
            anchor="decision-values",
        ) as section:
            with section.status:
                if open_values:
                    theme.status_chip(tr("{n} to answer", n=len(open_values)), "warning")
                else:
                    theme.status_chip(tr("set"), "positive")
            for decision in values:
                with ui.column().classes("gap-1 w-full bl-check") as row:
                    if decision.open:
                        label = tr("Value without a source: {name}", name=decision.question)
                        work["open"].append((decision.key, label, row))
                    with ui.row().classes("items-center gap-2"):
                        ui.label(decision.question).classes("bl-mono font-medium")
                        word, kind = _STATUS[decision.status]
                        theme.status_chip(tr(word), kind)
                        if decision.status == "answered":
                            ui.label(_shown(decision)).classes("bl-mono")
                    if decision.status == "asked":
                        ui.label(_text(decision.hint, decision.params)).classes("bl-help")
                        _sources(decision)
                    if decision.key.endswith(".grid"):
                        grid_row(decision)
                    else:
                        number_row(
                            decision, default=decision.params.get("default"), own_default=True
                        )
                        compare_values_row(decision)

    # --- checks -------------------------------------------------------------------------
    def pass_dialog(finding: checks.Finding) -> None:
        with (
            ui.dialog() as dialog,
            theme.dialog_card(
                tr("Pass this warning?"),
                tr("Say in a few words why the analysis may start anyway. The report prints it."),
            ),
        ):
            reason = theme.text_field(tr("Reason"), "")

            def take() -> None:
                try:
                    checks.accept(state, finding.key, reason.value or "")
                except ValueError:
                    ui.notify(tr("A reason is needed."), type="warning")
                    return
                dialog.close()
                ctx.changed()
                view.refresh()

            with theme.footer():
                theme.action(tr("Cancel"), dialog.close, kind="quiet")
                theme.action(tr("Pass with this reason"), take, kind="primary")
        dialog.open()

    def checks_section(found: list[checks.Finding]) -> None:
        with theme.section(
            tr("Checks before the start"), tr("Does the plan fit the data?"), anchor="checks"
        ):
            if not found:
                theme.status_line(tr("Nothing speaks against starting."))
                return
            for finding in found:
                params = {
                    k: tr(v) if k == "what" and v in _WHAT else v for k, v in finding.params.items()
                }
                with ui.row().classes("w-full items-center justify-between no-wrap gap-3") as row:
                    if finding.stops:
                        work["open"].append(
                            (
                                f"check:{finding.key}",
                                tr("Check: {text}", text=tr(finding.text, **params)),
                                row,
                            )
                        )
                    theme.status_line(
                        tr(finding.text, **params),
                        "positive" if finding.accepted else _LEVEL[finding.level],
                    )
                    if finding.accepted:
                        ui.label(tr("Passed: {reason}", reason=finding.accepted)).classes("bl-help")
                    elif finding.fix:
                        theme.action(
                            tr("Change"),
                            lambda k=finding.fix: ui.run_javascript(
                                f'document.getElementById("decision-{k}")'
                                '?.scrollIntoView({behavior: "smooth"})'
                            ),
                            kind="quiet",
                            icon="arrow_upward",
                        )
                    elif finding.level == "warning":
                        theme.action(
                            tr("Pass with a reason"),
                            lambda f=finding: pass_dialog(f),
                            kind="quiet",
                        ).mark(f"pass-{finding.key}")

    def more_settings() -> None:
        from breathlab.ui.sensitivity_view import variants_form
        from breathlab.ui.settings_view import render as settings_form

        with theme.expansion_section(
            tr("More settings"), tr("Settings of the cross-validation and the model; variants")
        ):
            settings_form(ctx)
            variants_form(ctx)

    def guarded(part: Any, *args: Any) -> None:
        """One part of the page: if it fails, it says so with an error number and the rest
        of the page is still shown (an open point after it stays reachable)."""
        try:
            part(*args)
        except Exception as exc:  # the traceback goes to a private file (may name files)
            from breathlab.privacy import report_exception

            error_id = report_exception(exc, paths.private_dir())
            theme.status_line(
                tr("This part could not be shown (error {id}).", id=error_id), "negative"
            )

    # --- the page -----------------------------------------------------------------------
    @ui.refreshable
    def view() -> None:
        if work["facts"] is None:
            with ui.row().classes("items-center gap-2"):
                ui.spinner()
                ui.label(tr("The files are being read ...")).classes("bl-help")
            return
        if "failed" in work["facts"]:
            theme.status_line(
                tr("Could not read the files ({error}).", error=work["facts"]["failed"]),
                "negative",
            )
            return
        if work["reading"]:  # what is shown below is the state before the last answer
            with ui.row().classes("items-center gap-2").mark("reading-again"):
                ui.spinner()
                ui.label(tr("The files are being read ...")).classes("bl-help")
        found_decisions = decisions()
        found_checks = findings()
        open_items = (
            sum(d.open for d in found_decisions)
            + sum(f.stops for f in found_checks)
            + len(state.compare_notes)
        )
        ctx.cache.setdefault("facts", {})["plan_open"] = open_items
        proposed = [d for d in found_decisions if d.status == "proposed"]
        work["open"] = []
        # the open points are listed on top only after Start was clicked once (dev
        # log R11); before that each section says its status
        listed = bool(open_items) and work["tried"]
        top = ui.column().classes("bl-card gap-2 w-full")
        top.set_visibility(bool(proposed) or not open_items or listed)
        with top:
            if not open_items:
                theme.status_line(tr("Ready to start."), "positive")
            elif listed:
                theme.status_line(
                    tr("{n} point(s) to settle before the start.", n=open_items), "warning"
                )
            listing = ui.column().classes("gap-0").mark("open-points")
            listing.set_visibility(listed)
            if proposed:
                theme.action(
                    tr("Take all proposals ({n})", n=len(proposed)),
                    take_all,
                    kind="secondary",
                    icon="done_all",
                ).mark("take-proposals")
        values = [d for d in found_decisions if d.key.startswith(VALUE)]
        for decision in found_decisions:
            if decision.key.startswith(VALUE) or decision.key == "extras":
                continue
            guarded(decision_section, decision)
        if values:
            guarded(values_section, values)
        guarded(extras_section)
        guarded(more_settings)
        guarded(checks_section, found_checks)
        with listing:  # filled last: the sections above registered their open points
            for _key, label, element in work["open"]:
                theme.action(
                    label, lambda e=element: jump(e), kind="quiet", icon="arrow_downward"
                ).classes("bl-open-point")
            shown = {key for key, _label, _element in work["open"]}
            for decision in found_decisions:  # counted, but no section shows it: name it
                if decision.open and decision.key not in shown:
                    ui.label(
                        tr("{name} (not shown on this page)", name=tr(decision.question))
                    ).classes("bl-help").mark(f"unshown-{decision.key}")

    def extras_section() -> None:
        from breathlab.ui.extras import extras_form

        with theme.section(
            tr("Further analyses"),
            tr("Each adds tables to the report; none replaces the primary analysis."),
            anchor="decision-extras",
        ):
            extras_form(ctx, work["facts"], other_change)

    async def load() -> None:
        config = state.config
        if config is None:
            return
        try:
            work["facts"] = await asyncio.to_thread(read_facts, config)
        except Exception as exc:  # never a traceback on screen (may name files)
            work["facts"] = {"failed": type(exc).__name__}
        work["reading"] = False
        # the comparisons on the analysis as it is now (changed elsewhere meanwhile); a
        # problem is shown by the checks of the page
        with contextlib.suppress(ValueError):
            build.refresh(state)
        if not root.is_deleted:
            view.refresh()

    with root:
        view()
        chosen = comparison_choice(ctx)
        area = ui.column().classes("w-full gap-3")

        async def start() -> None:
            # the decisions and the checks need the files as the project reads them now:
            # read (again) when they were not read, could not be read, or an answer
            # changed the comparison since
            facts = work["facts"]
            if facts is None or "profile" not in facts or stale():
                await load()
            facts = work["facts"] or {}
            if "profile" not in facts:  # without the profile nothing would be checked
                ui.notify(
                    tr("Could not read the files ({error}).", error=facts.get("failed", "-")),
                    type="warning",
                )
                return
            try:  # the comparisons on the analysis that starts
                build.refresh(state)
            except ValueError as exc:
                ui.notify(tr("Not taken: {problem}", problem=str(exc)), type="warning")
                return
            open_decisions = [d for d in decisions() if d.open]
            stopping = [f for f in findings() if f.stops]
            if open_decisions or stopping or state.compare_notes:
                work["tried"] = True
                view.refresh()  # lists the open points on top; their elements are new
                if work["open"]:
                    jump(work["open"][0][2])
                ui.notify(tr("Please settle the open points first."), type="warning")
                return
            ids = await start_analysis(ctx, chosen, area)
            if ids:
                ui.navigate.to("/run")

        from breathlab.ui.start import plan_lock

        @ui.refreshable
        def duration() -> None:
            found = work.get("estimate")
            if found is None:
                return
            with ui.row().classes("items-center gap-1"):
                ui.label(estimate_text(found)).classes("bl-help").mark("estimate")
                theme.icon_button("refresh", tr("Estimate again"), guess)

        async def guess() -> None:  # dev log R13: from the project's earlier runs
            from breathlab import timing

            if state.loaded is None:
                return
            try:
                work["estimate"] = await asyncio.to_thread(
                    timing.for_config, state.loaded, ctx.runs_root()
                )
            except Exception:  # an estimate never stops the page
                work["estimate"] = None
            if not root.is_deleted:
                duration.refresh()

        with theme.footer():
            duration()
            plan_lock(ctx)
            theme.action(tr("Start analysis"), start, kind="primary", icon="play_arrow").mark(
                "submit"
            )
        ui.timer(0.05, load, once=True)
        ui.timer(0.1, guess, once=True)


def estimate_text(found: Any) -> str:
    """One line about the expected duration of the analysis (dev log R13)."""
    from breathlab import timing
    from breathlab.ui.views import _run_label

    if not found.basis and found.total == 0.0:
        if found.unknown:
            return tr(
                "No time estimate yet: the first run of this project (the quick check) gives one."
            )
        return tr("Expected duration: seconds (every step comes from the cache).")
    basis = ", ".join(_run_label(b) for b in found.basis) or tr("the cache")
    duration = timing.duration_text(found.total)
    if found.unknown:
        return tr(
            "Expected duration: at least {duration}; {n} step(s) without an estimate (from {basis}).",
            duration=duration,
            n=len(found.unknown),
            basis=basis,
        )
    return tr("Expected duration: about {duration} (from {basis}).", duration=duration, basis=basis)
