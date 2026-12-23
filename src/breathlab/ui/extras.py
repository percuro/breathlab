"""The card "Additional analyses" of Check & start (dev log U8 part B).

Renders the packages of ``ui/addons.py``: each with what it answers and what it adds to
the run; packages that do not fit the project are shown greyed with the reason. Inputs a
step cannot default are asked here, never guessed.
"""

from __future__ import annotations

from typing import Any

from nicegui import ui

from breathlab.i18n import tr
from breathlab.planning import addons
from breathlab.ui import theme

DRAFT_KEY = "extras_draft"  # in Ctx.cache: the packages ticked but not yet used


def addon_facts(facts: dict[str, Any]) -> addons.Facts | None:
    """The package facts read with the groups (None while they are being read)."""
    groups = facts.get("groups") or {}
    found = groups.get("addon_facts")
    return found if isinstance(found, addons.Facts) else None


def pending(state: Any) -> list[str]:
    """Labels of chosen packages that still lack a required input."""
    out = []
    for key, values in addons.current(state).items():
        addon = addons.BY_KEY[key]
        if addons.missing_inputs(addon, values):
            out.append(addon.label)
    return out


def _parse_numbers(text: str) -> list[float]:
    out = []
    for part in str(text or "").replace(";", ",").split(","):
        part = part.strip()
        if part:
            try:
                out.append(float(part))
            except ValueError:
                continue
    return out


def extras_form(ctx: Any, facts: dict[str, Any], after_change: Any) -> None:
    """Checkboxes per package, their inputs, 'Switch on all that apply', 'Use'."""
    state = ctx.state
    f = addon_facts(facts)
    if f is None and "groups" in facts and state.config is not None:
        f = addons.facts_of(state.config)  # no comparison yet: nearly nothing applies
    if f is None:
        ui.label(tr("The files are being read ...")).classes("bl-help")
        return
    # the choice not yet used survives a redraw of the card (facts read later redraw every
    # card); it is dropped when the card closes or the choice is used
    chosen: dict[str, dict[str, Any]] = ctx.cache.setdefault(
        DRAFT_KEY, {k: dict(v) for k, v in addons.current(state).items()}
    )

    @ui.refreshable
    def body() -> None:
        for addon in addons.ADDONS:
            reason = addon.applies(f)
            with ui.column().classes("w-full gap-1 q-mb-sm"):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    box = ui.checkbox(
                        tr(addon.label),
                        value=addon.key in chosen,
                        on_change=lambda e, a=addon: toggle(a, e.value),
                    ).mark(f"addon-{addon.key}")
                    if reason is not None:
                        box.disable()
                    ui.label(f"({tr(addon.cost)})").classes("bl-help")
                ui.label(tr(addon.purpose)).classes("bl-help q-ml-lg")
                if reason is not None:
                    ui.label(tr(reason)).classes("bl-help q-ml-lg text-italic")
                elif addon.key in chosen:
                    with ui.column().classes("w-full q-ml-lg gap-2"):
                        for item in addon.inputs:
                            _input(addon, item, f)

    def toggle(addon: addons.Addon, on: bool) -> None:
        if on:
            chosen.setdefault(addon.key, addons.all_that_apply(f).get(addon.key, {}))
        else:
            chosen.pop(addon.key, None)
        body.refresh()

    def _input(addon: addons.Addon, item: addons.Input, facts_: addons.Facts) -> None:
        values = chosen[addon.key]

        def set_value(value: Any, key: str = item.key) -> None:
            values[key] = value

        label = tr(item.label)
        help_text = tr(item.help) if item.help else ""
        current = values.get(item.key)
        if item.kind in ("fields", "field"):
            found = item.choices(facts_) if item.choices else []
            # a mapping: value -> label (e.g. the comparison models), else plain names
            options = (
                {k: tr(v) for k, v in found.items()} if isinstance(found, dict) else list(found)
            )
            theme.select_field(
                label,
                options,
                value=current if current is not None else ([] if item.kind == "fields" else None),
                multiple=item.kind == "fields",
                help=help_text,
                optional=not item.required,
                on_change=lambda e: set_value(e.value),
            ).mark(f"input-{addon.key}-{item.key}")
        elif item.kind == "numbers":
            theme.text_field(
                label,
                ", ".join(f"{v:g}" for v in current or []),
                help=help_text,
                optional=True,
                on_change=lambda e: set_value(_parse_numbers(e.value)),
            ).mark(f"input-{addon.key}-{item.key}")
        elif item.kind in ("number", "count"):
            theme.number_field(
                label,
                current,
                help=help_text,
                optional=not item.required,
                min=0,
                on_change=lambda e, k=item.kind: set_value(
                    None if e.value in (None, "") else (int(e.value) if k == "count" else e.value)
                ),
            ).mark(f"input-{addon.key}-{item.key}")
        elif item.kind == "bool":
            ui.switch(label, value=bool(current), on_change=lambda e: set_value(e.value)).mark(
                f"input-{addon.key}-{item.key}"
            )
        elif item.kind == "file":
            _file_input(addon, item, values, label, help_text)

    def _file_input(
        addon: addons.Addon, item: addons.Input, values: dict[str, Any], label: str, help_text: str
    ) -> None:
        from breathlab.ui.widgets import path_input

        @ui.refreshable
        def status() -> None:
            given = values.get(item.key)
            if not given:
                return
            if addon.key == "annotate":
                found = addons.library_facts(given)
                if found in addons.LIBRARY_PROBLEMS:
                    theme.status_line(tr(found), "negative")
                else:
                    spectra, with_ri = found
                    theme.status_line(
                        tr(
                            "{n} library spectra, {ri} of them with a retention index.",
                            n=spectra,
                            ri=with_ri,
                        )
                    )
            elif item.check is not None and (problem := item.check(given)):
                theme.status_line(tr(problem), "negative")

        def changed(value: str) -> None:
            values[item.key] = (value or "").strip() or None
            status.refresh()

        with ui.column().classes("w-full gap-1").mark(f"input-{addon.key}-{item.key}"):
            path_input(
                label,
                values.get(item.key) or "",
                folders_only=False,
                patterns=item.patterns or ("*",),
                on_change=changed,
            )
            if help_text:
                ui.label(help_text).classes("bl-help")
            status()

    def switch_all() -> None:
        for key, values in addons.all_that_apply(f).items():
            chosen.setdefault(key, values)
        body.refresh()

    def use() -> None:
        skipped = addons.apply(state, chosen, f)
        ctx.cache.pop(DRAFT_KEY, None)
        missing = [
            tr(addons.BY_KEY[k].label) for k in skipped if addons.BY_KEY[k].applies(f) is None
        ]
        if missing:
            ui.notify(
                tr("Not used yet - an input is missing: {labels}", labels=", ".join(missing)),
                type="warning",
            )
        after_change()

    ui.label(
        tr(
            "Optional analyses beside the standard analysis. Each answers one more question "
            "and says what it adds to the run time."
        )
    ).classes("bl-help")
    with ui.column().classes("w-full gap-0"):
        body()
    with ui.row().classes("gap-2"):
        theme.action(tr("Switch on all that apply"), switch_all, kind="secondary").mark(
            "addons-all"
        )
        theme.action(tr("Use these analyses"), use, kind="primary").mark("addons-use")


# --- sample roles (dev log U8 part C) ---------------------------------------------------
ROLE_LABELS = {
    "study": "Study sample",
    "qc": "QC sample (pool or reference mixture)",
    "blank": "Blank",
    "room_air": "Room air",
}
MATERIAL_LABELS = {
    "": "Not stated",
    "pooled": "A pool of the study samples",
    "reference_mixture": "A reference gas mixture",
}


def roles_of_values(samples: Any, values: list[str]) -> dict[str, str]:
    """The role each found value has under the current ``samples`` settings."""
    lookup = {str(v).strip().lower(): role for role, vs in samples.roles.items() for v in vs}
    return {v: lookup.get(v.strip().lower(), "study") for v in values}


def samples_section(roles: dict[str, str], material: str | None) -> dict[str, Any] | None:
    """The ``samples:`` section for a choice of roles per value (None: the defaults)."""
    from breathlab.config.models import SamplesConfig

    grouped: dict[str, list[str]] = {}
    for value, role in roles.items():
        if role != "study":
            grouped.setdefault(role, []).append(value)
    default = SamplesConfig()
    defaults = {str(v).strip().lower(): role for role, vs in default.roles.items() for v in vs}
    matches_default = all(
        defaults.get(v.strip().lower(), "study") == role for v, role in roles.items()
    )
    if matches_default and not material:
        return None
    section: dict[str, Any] = {"roles": grouped}
    if material:
        section["qc_material"] = material
    return section


def samples_form(ctx: Any, facts: dict[str, Any], after_change: Any) -> None:
    """Which of the sample types found are QC, blank or room-air samples."""
    state = ctx.state
    config = state.config
    values = (facts.get("groups") or {}).get("sample_values") or []
    if config is None or not values:
        return
    chosen = roles_of_values(config.samples, values)
    material = {"value": config.samples.qc_material or ""}
    with theme.group(tr("Sample types")):
        ui.label(
            tr(
                "Reference samples are measured with the study but belong to no group; the "
                "quality checks use them."
            )
        ).classes("bl-help")
        with theme.form_grid():
            for value in values:
                theme.select_field(
                    value,
                    {k: tr(v) for k, v in ROLE_LABELS.items()},
                    value=chosen[value],
                    on_change=lambda e, v=value: chosen.__setitem__(v, e.value),
                ).mark(f"role-{value}")
            theme.select_field(
                tr("What are the QC samples?"),
                {k: tr(v) for k, v in MATERIAL_LABELS.items()},
                value=material["value"],
                on_change=lambda e: material.__setitem__("value", e.value),
            ).mark("qc-material")

        def save() -> None:
            state.set_value("samples", samples_section(chosen, material["value"] or None))
            after_change()

        theme.action(tr("Save sample types"), save, kind="secondary").mark("save-roles")
