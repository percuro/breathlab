"""How long an analysis takes (dev log R13): the work of every step, which steps come
from the cache, and an estimate from the project's earlier runs.

The estimate is rough on purpose and always says what it rests on. Per step it takes the
best that is known:

- a step the cache holds: about no time;
- the same step (node id and step type) in an earlier run of the project: its seconds,
  scaled by the work - folds x model fits per fold x the size of a fit (trees of a
  forest, epochs of the network; ``# NEW:`` computing time grows about linearly in them,
  a property of the algorithms, not a statistical choice) - and by the cores the folds
  could use;
- else: unknown, and the total is "at least".

Nothing here changes a result; the numbers are shown, never used by a step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from breathlab.runs import RunDir

CV = "model.nested_cv"
PERMUTATION = "eval.permutation"
FREEZE = "model.freeze"
# NEW: technical limit without a source (to be confirmed): the earlier runs of the
# project that are read for an estimate, newest first, so that the Plan screen stays
# quick; used for a displayed estimate only
_HISTORY = 12
# NEW: computing time grows about linearly in the trees of a forest (each tree is grown
# on its own) and in the epochs of a network (one pass over the training rows each); a
# property of the algorithms, used for a displayed estimate only
_SIZE = {"model.rf": "n_estimators", "model.rf_regression": "n_estimators", "model.cnn": "epochs"}


@dataclass(frozen=True)
class Work:
    """What a step will do: ``cost`` in comparable units (None: no measure known),
    ``parallel`` the tasks that can share the cores (folds, permutations)."""

    step: str
    cost: float | None = None
    parallel: int = 1


@dataclass
class Estimate:
    seconds: dict[str, float | None] = field(default_factory=dict)  # per node
    cached: set[str] = field(default_factory=set)
    basis: list[str] = field(default_factory=list)  # the earlier runs used

    @property
    def unknown(self) -> list[str]:
        return [n for n, s in self.seconds.items() if s is None]

    @property
    def total(self) -> float:
        return float(sum(s for s in self.seconds.values() if s is not None))


def _children_size(node: Any) -> float:
    size = 1.0
    for child in getattr(node, "children", []) or []:
        param = _SIZE.get(child.step_name)
        if param and child.params is not None:
            size *= float(getattr(child.params, param, 1) or 1)
    return size


def _cv_settings(node: Any, outer_repeats: int | None = None) -> Any:
    from breathlab.ml.cv import CVSettings

    p = node.params
    return CVSettings(
        outer_k=p.outer_k,
        outer_repeats=outer_repeats or p.outer_repeats,
        inner_k=p.inner_k,
        max_candidates=p.max_candidates,
    )


def _fold_cost(node: Any, n_features: int) -> float | None:
    """Fits of one outer fold x the size of a fit, for a CV block node."""
    from breathlab.ml.cv import fits_per_fold

    try:
        children = [(c.id, c.instantiate()) for c in node.children]
        fits = fits_per_fold(children, _cv_settings(node), n_features)
    except Exception:  # a step that needs the data to build (the CNN's layout)
        fits = None
    if fits is None:
        p = node.params
        fits = 1 + p.inner_k  # at least the refit and the threshold folds
    return float(fits) * _children_size(node)


def work(pipeline: Any, n_features: int = 50) -> dict[str, Work]:
    """The work of every node of a compiled pipeline (``n_features`` only sizes grids
    that depend on it; the default is a typical small table)."""
    nodes = {n.id: n for n in pipeline.nodes}
    out: dict[str, Work] = {}
    for node in pipeline.nodes:
        step = node.step_name
        if node.params is None:
            out[node.id] = Work(step)
            continue
        if step == CV:
            folds = node.params.outer_k * node.params.outer_repeats
            cost = _fold_cost(node, n_features)
            out[node.id] = Work(step, None if cost is None else folds * cost, folds)
            continue
        source = next(
            (nodes.get(e.source) for e in node.inputs.get("cv", []) or [] if e.source in nodes),
            None,
        )
        if step == PERMUTATION and source is not None and source.step_name == CV:
            p = node.params
            per_fold = _fold_cost(source, n_features) or 1.0
            repeats = getattr(p, "cv_repeats", None) or source.params.outer_repeats
            folds = source.params.outer_k * repeats
            fits = folds * (per_fold if getattr(p, "mode", "full") == "full" else 1.0)
            out[node.id] = Work(step, float(p.n) * fits, int(p.n))
            continue
        if step == FREEZE and source is not None and source.step_name == CV:
            out[node.id] = Work(step, _fold_cost(source, n_features), 1)
            continue
        out[node.id] = Work(step, 1.0, 1)  # seconds as measured, not scaled
    return out


def _speed_up(parallel: int, cores: int) -> float:
    """Tasks run side by side on at most ``cores`` cores."""
    return float(max(1, min(parallel, max(cores, 1))))


def history(root: Path, project: str, *, exclude: str | None = None) -> list[Path]:
    """The project's finished runs with step times, newest first."""
    found = []
    try:
        folders = sorted((p for p in root.iterdir() if p.is_dir()), reverse=True)
    except OSError:
        return []
    for folder in folders:
        if folder.name == exclude:
            continue
        manifest = RunDir(folder).read_manifest()
        if manifest.get("project") != project or manifest.get("state") != "done":
            continue
        if any("seconds" in n for n in (manifest.get("nodes") or {}).values()):
            found.append(folder)
        if len(found) >= _HISTORY:
            break
    return found


def _past_work(run: Path, base_dir: Path) -> dict[str, Work] | None:
    from breathlab.config import config_from_resolved
    from breathlab.pipeline import compile_pipeline

    resolved = RunDir(run).read_config()
    if not resolved:
        return None
    try:
        loaded = config_from_resolved(resolved, base_dir)
        return work(compile_pipeline(loaded.config.pipeline))
    except Exception:  # an older config this breathlab no longer reads
        return None


def estimate(
    pipeline: Any,
    *,
    cached: set[str],
    runs: list[Path],
    base_dir: Path,
    cores: int,
) -> Estimate:
    """Seconds per node from the earlier ``runs`` (newest first), see the module."""
    now = work(pipeline)
    out = Estimate(cached=set(cached))
    pending = [n for n in now if n not in cached]
    for node in cached:
        out.seconds[node] = 0.0
    for run in runs:
        if not pending:
            break
        manifest = RunDir(run).read_manifest()
        nodes = manifest.get("nodes") or {}
        then_cores = int((manifest.get("resources") or {}).get("budget") or 1)
        past = None
        used = False
        for node in list(pending):
            entry = nodes.get(node) or {}
            if entry.get("step") not in (None, now[node].step) or "seconds" not in entry:
                continue
            if past is None:
                past = _past_work(run, base_dir) or {}
            before = past.get(node)
            if before is None or before.step != now[node].step:
                continue
            seconds = float(entry["seconds"])
            if now[node].cost is not None and before.cost:
                seconds *= now[node].cost / before.cost
            seconds *= _speed_up(before.parallel, then_cores) / _speed_up(now[node].parallel, cores)
            out.seconds[node] = seconds
            pending.remove(node)
            used = True
        if used:
            out.basis.append(run.name)
    for node in pending:
        out.seconds[node] = None
    return out


def for_config(
    loaded: Any, root: Path, *, exclude: str | None = None, cores: int | None = None
) -> Estimate:
    """The estimate of a validated config (the Plan screen, the start of a run).
    ``cores``: the cores the analysis computes with; None: the share a job gets from
    the worker (before the start). A run passes its own budget: inside a job that is the
    share already, and dividing it again would double the estimate."""
    from breathlab import paths, resources
    from breathlab.pipeline import Cache, Executor, compile_pipeline

    pipeline = compile_pipeline(loaded.config.pipeline)
    cached: set[str] = set()
    if loaded.config.output.cache and pipeline.ok:
        executor = Executor(
            pipeline, seed=loaded.config.seed, cache=Cache(paths.cache_dir()), config=loaded.config
        )
        try:
            cached = executor.cached_nodes()
        except Exception:  # a salt that cannot be computed now (missing files)
            cached = set()
    runs = history(root, loaded.config.project.name, exclude=exclude)
    cores = resources.share() if cores is None else cores
    return estimate(pipeline, cached=cached, runs=runs, base_dir=loaded.base_dir, cores=cores)


def duration_text(seconds: float) -> str:
    """Rounded, language-neutral: '45 s', '12 min', '2 h 10 min', '3 d 4 h'."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{max(1, round(seconds))} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    # rounded before the split, so the rounding carries into the larger unit (3 h 58 min
    # is "4 h", not "3 h"): from three hours on to five minutes, from a day on to hours
    if minutes >= 24 * 60:
        days, hours = divmod(round(minutes / 60), 24)
        return f"{days} d {hours} h" if hours else f"{days} d"
    if minutes >= 3 * 60:
        minutes = int(round(minutes / 5.0) * 5)
    hours, minutes = divmod(minutes, 60)
    if hours >= 24:
        return "1 d"
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def remaining(status: dict[str, Any], now: float) -> tuple[float, int, float]:
    """(seconds still to go, nodes without an estimate, seconds already spent) of a
    running analysis, from its ``status.json`` with the estimates written at the start
    (``estimate`` per node) and the units the running step reports."""
    from datetime import datetime

    left, unknown, spent = 0.0, 0, 0.0
    for entry in (status.get("nodes") or {}).values():
        state = entry.get("state")
        expected = entry.get("estimate")
        if state in ("done", "cached", "skipped", "failed", "cancelled"):
            spent += float(entry.get("seconds") or 0.0)
            continue
        if state == "running":
            started = entry.get("started")
            elapsed = 0.0
            if started:
                try:
                    elapsed = max(0.0, now - datetime.fromisoformat(started).timestamp())
                except ValueError:
                    elapsed = 0.0
            spent += elapsed
            done, total = entry.get("done"), entry.get("total")
            fraction = float(entry.get("progress") or 0.0)
            if done and total and elapsed > 0:
                left += elapsed * (total - done) / done
            elif fraction > 0.02 and elapsed > 0:
                left += elapsed * (1 - fraction) / fraction
            elif expected is not None:
                left += max(0.0, float(expected) - elapsed)
            else:
                unknown += 1
            continue
        if expected is None:
            unknown += 1
        else:
            left += float(expected)
    return left, unknown, spent
