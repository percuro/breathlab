"""Project state behind the UI: the raw YAML of one run config, validation, edits.

The YAML file stays the single source of truth; the UI edits its raw mapping:

* metadata sections (sources, tables, cohorts, contrasts, ...) are edited in place;
  list items with an ``id`` override the items of presets with the same id, so
  ``use: preset:...`` keeps working;
* the pipeline: parameter edits of an existing step are written as overrides; the
  first structural edit (add / remove / move a step) expands a ``use: template:...``
  into an explicit step list (the UI says so), because order edits on top of a
  template are hard to read in YAML.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

from breathlab import paths
from breathlab.config import (
    ConfigError,
    LoadedConfig,
    Problem,
    RunConfig,
    config_from_resolved,
    dump_yaml,
)
from breathlab.config.loader import (
    _parse_yaml,
    resolve_uses,
    saved_templates_dir,
    shipped_template,
)
from breathlab.pipeline.graph import CompiledPipeline


def override_entry(
    steps: list[dict[str, Any]], step: str, child: str | None, create: bool
) -> dict[str, Any] | None:
    """The override entry of ``pipeline.steps`` for a step (or a ``child`` step of the
    block ``step``), created when asked."""
    top = next(
        (s for s in steps if isinstance(s, dict) and s.get("id") == step and not s.get("remove")),
        None,
    )
    if top is None:
        if not create:
            return None
        top = {"id": step}
        steps.append(top)
    if child is None:
        return top
    children = top.setdefault("steps", []) if create else (top.get("steps") or [])
    found = next((c for c in children if c.get("id") == child), None)
    if found is None and create:
        found = {"id": child}
        children.append(found)
    return found


def _find(items: list[dict[str, Any]], item_id: str) -> dict[str, Any] | None:
    return next((i for i in items if isinstance(i, dict) and i.get("id") == item_id), None)


class ProjectState:
    def __init__(self, path: Path | None = None):
        self.path: Path | None = None
        self.raw: dict[str, Any] = {}
        self.loaded: LoadedConfig | None = None
        self.pipeline: CompiledPipeline | None = None
        self.problems: list[Problem] = []
        self.dirty = False
        self.notice: str | None = None
        # comparisons of the plan that could not be built: variant name -> note (R11)
        self.compare_notes: dict[str, Any] = {}
        self._reset_history()
        if path is not None:
            self.load(path)
        else:
            self.revalidate()

    # -- file ---------------------------------------------------------------------------
    @property
    def base_dir(self) -> Path:
        return self.path.parent if self.path else Path.cwd()

    def load(self, path: Path) -> None:
        path = Path(path).expanduser().resolve()
        self.path = path
        self.raw = (
            _parse_yaml(path.read_text(encoding="utf-8"), str(path)) if path.is_file() else {}
        )
        self.dirty = False
        self._reset_history()
        self.revalidate()

    def save(self, path: Path | None = None) -> Path:
        if path is not None:
            self.path = Path(path).expanduser().resolve()
        if self.path is None:
            raise ValueError("no file name for the config")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(self.yaml_text(), encoding="utf-8")
        self.dirty = False
        return self.path

    def yaml_text(self) -> str:
        return dump_yaml(self.raw) if self.raw else ""

    def set_yaml_text(self, text: str) -> None:
        """Replace the whole raw config from text (raises ConfigError on bad YAML)."""
        self.raw = _parse_yaml(text, "editor")
        self._changed()

    # -- validation ---------------------------------------------------------------------
    def revalidate(self) -> None:
        from breathlab.runner import check_all

        self.loaded, self.pipeline, self.problems = None, None, []
        try:
            stack = (str(self.path),) if self.path else ()
            resolved = resolve_uses(copy.deepcopy(self.raw), self.base_dir, stack)
            if self.path is not None:
                resolved.setdefault("name", paths.safe_name(self.path.stem))
            self.loaded = config_from_resolved(resolved, self.base_dir, self.path)
        except ConfigError as exc:
            self.problems = exc.problems
            return
        self.pipeline, self.problems = check_all(self.loaded)

    @property
    def config(self) -> RunConfig | None:
        """The validated config (None while the YAML does not validate)."""
        return self.loaded.config if self.loaded is not None else None

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == "error"]

    @property
    def ok(self) -> bool:
        return self.loaded is not None and not self.errors

    def _changed(self) -> None:
        self._record_pipeline()
        self.dirty = True
        self.revalidate()

    # -- undo / redo of the pipeline section (dev log M25 E) ------------------------------
    HISTORY = 50

    def _reset_history(self) -> None:
        self._undo: list[Any] = []
        self._redo: list[Any] = []
        self._last_pipeline = copy.deepcopy(self.raw.get("pipeline"))

    def _record_pipeline(self) -> None:
        """Remember the pipeline section before a change (every change passes here)."""
        now = self.raw.get("pipeline")
        if now != self._last_pipeline:
            self._undo = [*self._undo, self._last_pipeline][-self.HISTORY :]
            self._redo = []
            self._last_pipeline = copy.deepcopy(now)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _restore(self, pipeline: Any) -> None:
        if pipeline is None:
            self.raw.pop("pipeline", None)
        else:
            self.raw["pipeline"] = copy.deepcopy(pipeline)
        self._last_pipeline = copy.deepcopy(pipeline)
        self.notice = None
        self.dirty = True
        self.revalidate()

    def undo_pipeline(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(copy.deepcopy(self.raw.get("pipeline")))
        self._restore(self._undo.pop())
        return True

    def redo_pipeline(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(copy.deepcopy(self.raw.get("pipeline")))
        self._restore(self._redo.pop())
        return True

    # -- generic section edits -------------------------------------------------------------
    def set_value(self, key: str, value: Any) -> None:
        if value is None or value == {} or value == []:
            self.raw.pop(key, None)
        else:
            self.raw[key] = value
        self._changed()

    def upsert_item(
        self, section: str, item_id: str, patch: dict[str, Any], key: str = "id"
    ) -> None:
        """Set fields of the list item ``id`` in ``section`` (created if missing)."""
        items = self.raw.setdefault(section, [])
        item = next((i for i in items if isinstance(i, dict) and i.get(key) == item_id), None)
        if item is None:
            item = {key: item_id}
            items.append(item)
        for field, value in patch.items():
            if value is None:
                item.pop(field, None)
            else:
                item[field] = value
        self._changed()

    def remove_item(self, section: str, item_id: str, key: str = "id") -> None:
        items = self.raw.get(section, [])
        self.raw[section] = [
            i for i in items if not (isinstance(i, dict) and i.get(key) == item_id)
        ]
        if not self.raw[section]:
            self.raw.pop(section)
        self._changed()

    def manual_file(self, kind: str) -> Path:
        """CSV of the decisions made by hand (``windows`` | ``cohorts``); when the config
        names none, the private default ``<home>/private/<project>/manual_<kind>.csv``
        is entered."""
        config = self.config
        if config and getattr(config.manual, kind):
            return Path(getattr(config.manual, kind))
        project = config.project.name if config else "default"
        path = paths.data_home() / "private" / project / f"manual_{kind}.csv"
        manual = dict(self.raw.get("manual", {}))
        manual[kind] = str(path)
        self.set_value("manual", manual)
        return path

    # -- pipeline -------------------------------------------------------------------------
    def resolved_steps(self) -> list[dict[str, Any]]:
        if self.loaded is None:
            return []
        return [
            s.model_dump(mode="json", exclude_defaults=True)
            for s in self.loaded.config.pipeline.steps
        ]

    def uses_template(self) -> bool:
        pipeline = self.raw.get("pipeline", {})
        return isinstance(pipeline, dict) and "use" in pipeline

    def use_template(self, name: str) -> None:
        self.raw["pipeline"] = {"use": f"template:{name}"}
        self.notice = None
        self._changed()

    def set_steps(self, steps: list[dict[str, Any]]) -> None:
        """Replace the pipeline by an explicit step list (graph editor edits)."""
        if self.uses_template():
            self.notice = "The pipeline template was expanded into an explicit step list."
        self.raw["pipeline"] = {"steps": steps}
        self._changed()

    def use_template_file(self, path: Path) -> None:
        """Start from a saved template: by its name when it lies in the folder of saved
        templates (the project then works on another computer that has the template),
        else by the file's path. A shipped template of the same name would win, so such
        a file is named by its path."""
        saved = path.parent == saved_templates_dir() and not shipped_template(path.stem)
        self.raw["pipeline"] = {"use": f"template:{path.stem}" if saved else str(path)}
        self.notice = None
        self._changed()

    def _expand(self) -> list[dict[str, Any]]:
        """Explicit step list (expands a template on the first structural edit)."""
        if self.uses_template() or "pipeline" not in self.raw:
            steps = self.resolved_steps()
            if self.uses_template():
                self.notice = "The pipeline template was expanded into an explicit step list."
            self.raw["pipeline"] = {"steps": steps}
        return self.raw["pipeline"].setdefault("steps", [])

    def _container(self, parent: str | None) -> list[dict[str, Any]]:
        steps = self._expand()
        if parent is None:
            return steps
        item = _find(steps, parent)
        if item is None:
            raise KeyError(parent)
        return item.setdefault("steps", [])

    def step_ids(self) -> list[str]:
        out = []

        def walk(items: list[dict[str, Any]]) -> None:
            for item in items:
                out.append(item["id"])
                walk(item.get("steps", []))

        walk(self.resolved_steps())
        return out

    def new_step_id(self, step_type: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_]", "_", step_type.split(".")[-1])
        taken = set(self.step_ids())
        if base not in taken:
            return base
        n = 2
        while f"{base}_{n}" in taken:
            n += 1
        return f"{base}_{n}"

    def add_step(self, step_type: str, after: str | None = None, parent: str | None = None) -> str:
        items = self._container(parent)
        step_id = self.new_step_id(step_type)
        position = len(items)
        if after is not None:
            anchor = next((i for i, s in enumerate(items) if s["id"] == after), None)
            position = len(items) if anchor is None else anchor + 1
        items.insert(position, {"id": step_id, "step": step_type})
        self._changed()
        return step_id

    def remove_step(self, step_id: str, parent: str | None = None) -> None:
        items = self._container(parent)
        items[:] = [s for s in items if s["id"] != step_id]
        self._changed()

    def move_step(self, step_id: str, offset: int, parent: str | None = None) -> None:
        items = self._container(parent)
        index = next(i for i, s in enumerate(items) if s["id"] == step_id)
        target = min(max(index + offset, 0), len(items) - 1)
        items.insert(target, items.pop(index))
        self._changed()

    def set_step_params(
        self, step_id: str, params: dict[str, Any], parent: str | None = None
    ) -> None:
        """Parameters of a step; written as an override when a template is used."""
        if self.uses_template():
            steps = self.raw["pipeline"].setdefault("steps", [])
            if parent is None:
                item = _find(steps, step_id) or {"id": step_id}
                if item not in steps:
                    steps.append(item)
            else:
                outer = _find(steps, parent) or {"id": parent}
                if outer not in steps:
                    steps.append(outer)
                children = outer.setdefault("steps", [])
                item = _find(children, step_id) or {"id": step_id}
                if item not in children:
                    children.append(item)
        else:
            found = _find(self._container(parent), step_id)
            if found is None:
                raise KeyError(step_id)
            item = found
        if params:
            item["params"] = params
        else:
            item.pop("params", None)
        self._changed()

    def step_config(self, step_id: str) -> dict[str, Any] | None:
        for step in self.resolved_steps():
            if step["id"] == step_id:
                return step
            for child in step.get("steps", []):
                if child["id"] == step_id:
                    return {**child, "_parent": step["id"]}
        return None
