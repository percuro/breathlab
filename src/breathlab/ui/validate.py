"""Freeze a model and validate it from the Results page (dev log M10 D / M15 part E).

Pure helpers (tested without a browser) and the two actions. Freezing queues the run's
own settings again with ``model.freeze`` after the CV block (the cache computes only the
final fit); validating writes a validation project next to the project config.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml
from nicegui import ui

from breathlab.i18n import tr
from breathlab.ml.frozen import (
    DATA_SECTIONS,
    PackageError,
    find_package,
    model_format,
    read_meta,
    trust_model,
)
from breathlab.runs import RunDir, run_key_date
from breathlab.ui import theme
from breathlab.ui.texts import T

CV_STEP = "model.nested_cv"
FREEZE_STEP = "model.freeze"


def _steps(resolved: dict[str, Any]) -> list[dict[str, Any]]:
    pipeline = resolved.get("pipeline") or {}
    return [s for s in pipeline.get("steps") or [] if isinstance(s, dict)]


def freezable_cv(resolved: dict[str, Any]) -> str | None:
    """Id of the CV block a frozen model can be made from: the first enabled
    ``model.nested_cv`` of a pipeline without ``model.freeze`` (None: nothing to do)."""
    steps = _steps(resolved)
    if any(s.get("step") == FREEZE_STEP for s in steps):
        return None
    return next(
        (str(s["id"]) for s in steps if s.get("step") == CV_STEP and s.get("enabled", True)),
        None,
    )


def with_freeze(resolved: dict[str, Any], cv_id: str) -> dict[str, Any]:
    """The settings with ``model.freeze`` right after the CV block ``cv_id``."""
    out = copy.deepcopy(resolved)
    steps = out["pipeline"]["steps"]
    taken = {str(s.get("id")) for s in steps}
    name, n = "freeze", 2
    while name in taken:
        name, n = f"freeze{n}", n + 1
    at = next(i for i, s in enumerate(steps) if s.get("id") == cv_id)
    steps.insert(at + 1, {"id": name, "step": FREEZE_STEP})
    return out


def package_meta(run_dir: Path) -> dict[str, Any] | None:
    """``package.json`` of the run's frozen model (None: no or several packages)."""
    try:
        return read_meta(find_package(run_dir))
    except (PackageError, OSError, ValueError):
        return None


def validation_target(config_path: Path) -> Path:
    """A free file name next to the project config: ``<name>_validation.yaml``."""
    folder, stem = config_path.parent, config_path.stem
    target, n = folder / f"{stem}_validation.yaml", 2
    while target.exists():
        target, n = folder / f"{stem}_validation_{n}.yaml", n + 1
    return target


def validation_config(
    project: dict[str, Any],
    run_dir: Path,
    meta: dict[str, Any],
    design: str,
    data_folder: Path | None = None,
    trust_pickle: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """A validation config for the frozen model of ``run_dir`` from the project's
    resolved config (``use:`` merged, so presets are part of it) and what the person
    still has to do (``folders``, ``groups``). ``external``: the project's data description with
    its source pointing at ``data_folder``; ``split``: the model and the design only (the
    data description comes from the package)."""
    contrast = str(meta["contrast"]["name"])
    name = f"{project.get('name') or 'study'}_validation"
    out: dict[str, Any] = {"name": name}
    for key in ("schema_version", "project", "seed", "output"):
        if key in project:
            out[key] = copy.deepcopy(project[key])
    out["validation"] = {"model": str(run_dir), "design": design, "contrast": contrast}
    if trust_pickle:  # the person stated it in the dialog (dev log M23 A)
        out["validation"]["trust_pickle"] = True
    notes: list[str] = []
    if design == "split":
        if not (meta.get("data_config") or {}).get("split"):
            raise ValueError(
                "the model was developed on all its data; validate it on another dataset"
            )
        return out, notes
    for key in (*DATA_SECTIONS, "formats"):
        if key in project and key != "split":
            out[key] = copy.deepcopy(project[key])
    sources = out.get("sources") or []
    if len(sources) == 1 and data_folder is not None and not out.get("feature_tables"):
        sources[0]["root"] = str(data_folder)
    else:
        notes.append("folders")
    notes.append("groups")
    return out, notes


def write_validation(target: Path, config: dict[str, Any]) -> Path:
    if target.exists():
        raise FileExistsError(f"{target} exists already")
    target.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), "utf-8")
    return target


# --- actions (Results page) ---------------------------------------------------------------
def can_freeze(run_dir: Path) -> bool:
    """The run has a CV block and no frozen model yet."""
    resolved = RunDir(run_dir).read_config()
    return freezable_cv(resolved) is not None and package_meta(run_dir) is None


def freeze_run(ctx: Any, run_dir: Path) -> int | None:
    """Queue the run's settings again with a final fit; returns the job id."""
    from breathlab.ui.views import _enqueue

    resolved = RunDir(run_dir).read_config()
    cv_id = freezable_cv(resolved)
    if cv_id is None:
        return None
    loaded = ctx.state.loaded
    frozen = with_freeze(resolved, cv_id)
    found = run_key_date(run_dir)  # the ingest key of the run: its steps come from the cache
    if found:
        frozen.setdefault("output", {})["key_date"] = found
    job = _enqueue(
        frozen,
        name=str(resolved.get("name") or run_dir.name),
        project=str((resolved.get("project") or {}).get("name") or "default"),
        base_dir=loaded.base_dir if loaded is not None else run_dir,
        source=ctx.state.path,
    )
    ctx.cache["last_jobs"] = [job]
    return job


def validate_dialog(ctx: Any, run_dir: Path, meta: dict[str, Any]) -> None:
    """Choose the design (and the new data), write the validation project, open it."""
    from breathlab.ui.widgets import path_input

    state = ctx.state
    has_split = bool((meta.get("data_config") or {}).get("split"))
    designs = {"external": tr("Another dataset (other site, device or period)")}
    if has_split:
        designs["split"] = tr("The held-out part of the development data")
    chosen: dict[str, Any] = {"design": "external", "folder": None, "trust": False}
    pickle = model_format(meta) == "pickle"
    with ui.dialog() as dialog, theme.dialog_card(tr("Validate this model"), width="40rem"):
        ui.label(
            tr(
                "The frozen model is applied unchanged; nothing is fitted again. A held-out "
                "part of the same data is not an external validation."
            )
        ).classes("bl-help")
        folder_box = ui.column().classes("w-full gap-1")

        def pick_design(value: str) -> None:
            chosen["design"] = value
            folder_box.set_visibility(value == "external")

        theme.select_field(
            tr("Validate on"), designs, "external", on_change=lambda e: pick_design(e.value)
        )
        with folder_box:
            path_input(
                tr("Folder with the new measurement files"),
                "",
                on_change=lambda v: chosen.update(folder=Path(v).expanduser() if v else None),
            )

        if pickle:
            ui.label(
                tr(
                    "This model is stored as a pickle (an older package, or one frozen "
                    "with format: pickle). Loading a pickle runs code: confirm only if you "
                    "trust where the package comes from."
                )
            ).classes("bl-help")
            ui.checkbox(
                tr("I trust the source of this package"),
                on_change=lambda e: chosen.update(trust=bool(e.value)),
            ).mark("trust-pickle")

        def create() -> None:
            if pickle and not chosen["trust"]:
                ui.notify(tr("Confirm that you trust the package first."), type="warning")
                return
            if state.path is None:
                ui.notify(tr("Save the project first."), type="warning")
                return
            if chosen["design"] == "external" and chosen["folder"] is None:
                ui.notify(tr("Choose the folder with the new measurement files."), type="warning")
                return
            if state.loaded is None:
                ui.notify(tr("Fix the problems of the project first."), type="warning")
                return
            try:
                config, notes = validation_config(
                    state.loaded.resolved,
                    run_dir,
                    meta,
                    chosen["design"],
                    chosen["folder"],
                    trust_pickle=pickle and chosen["trust"],
                )
                target = write_validation(validation_target(state.path), config)
                if pickle and chosen["trust"]:
                    trust_model(meta)  # the person's own decision, on this computer
            except (ValueError, OSError) as exc:
                ui.notify(str(exc), type="negative")
                return
            dialog.close()
            state.load(target)
            ctx.changed()
            texts = {
                "folders": tr(
                    "Set the folders of the new measurement files in 'Files' (the project "
                    "has several sources or feature tables)."
                ),
                "groups": tr(
                    "Check that groups and labels of the new data are described like in "
                    "the development project."
                ),
            }
            for note in notes:
                ui.notify(texts[note], type="info")
            ui.navigate.to("/plan")

        with theme.footer():
            theme.action(T["cancel"], dialog.close, kind="quiet")
            theme.action(tr("Create validation project"), create, kind="primary").mark(
                "create-validation"
            )
    dialog.on("hide", lambda _e: dialog.delete())
    dialog.open()
