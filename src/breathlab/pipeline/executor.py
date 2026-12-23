"""Execute a compiled pipeline: per-node cache, per-node status, cancellation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from breathlab.io.files import sha256_json
from breathlab.pipeline.graph import CompiledPipeline, Node
from breathlab.pipeline.step import BlockStep, BoundChild, Cancelled, StepContext
from breathlab.pipeline.types import Artefact, as_input
from breathlab.privacy import get_logger

NodeState = str  # waiting | running | done | cached | failed | cancelled | skipped


def derive_seed(seed: int, node_id: str) -> int:
    """Per-node seed: independent of step order, reproducible from the master seed."""
    digest = hashlib.sha256(f"{seed}:{node_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    Path(tmp).replace(path)


class StatusWriter:
    """Writes ``status.json`` (run state + state/progress per node) atomically."""

    def __init__(self, path: Path | None, node_ids: list[str], min_interval: float = 0.5):
        self.path = path
        self.min_interval = min_interval
        self._last_write = 0.0
        self._lock = threading.Lock()
        self.data: dict[str, Any] = {
            "state": "waiting",
            "updated": _now(),
            "nodes": {nid: {"state": "waiting"} for nid in node_ids},
        }

    def _write(self, force: bool) -> None:
        if self.path is None:
            return
        now = time.monotonic()
        if not force and now - self._last_write < self.min_interval:
            return
        self._last_write = now
        self.data["updated"] = _now()
        atomic_write_json(self.path, self.data)

    def set_run(self, state: str, **extra: Any) -> None:
        with self._lock:
            self.data["state"] = state
            self.data.update(extra)
            self._write(force=True)

    def set_node(self, node_id: str, state: NodeState, **extra: Any) -> None:
        with self._lock:
            entry = self.data["nodes"].setdefault(node_id, {})
            entry["state"] = state
            if state == "running":
                entry["started"] = _now()
            elif state in ("done", "cached", "failed", "cancelled"):
                entry["ended"] = _now()
            entry.update(extra)
            self._write(force=True)

    def progress(
        self,
        node_id: str,
        fraction: float,
        message: str | None,
        units: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            entry = self.data["nodes"].setdefault(node_id, {})
            entry["progress"] = round(fraction, 4)
            if message is not None:
                entry["message"] = message
            if units:  # done / total / unit (dev log R13)
                entry.update(units)
            self._write(force=False)

    def node_states(self) -> dict[str, NodeState]:
        return {nid: entry["state"] for nid, entry in self.data["nodes"].items()}


FILES = "files"  # in a cache entry: what the step wrote next to its outputs


def _not_kept(folder: str, names: list[str]) -> set[str]:
    """Figures are not kept as files: a run draws them itself, in its own style, from
    the drawing data of the cache entry (``report/figdata.py``)."""
    drawn = {n for n in names if Path(n).suffix.lower() in (".png", ".svg", ".pdf")}
    return drawn | ({"figures"} if "figures" in names else set())


class Cache:
    """Content-addressed store of step outputs: ``<root>/<key[:2]>/<key>/``."""

    def __init__(self, root: Path):
        self.root = root

    def _dir(self, key: str) -> Path:
        return self.root / key[:2] / key

    def folder(self, key: str) -> Path:
        """The folder of one cache entry."""
        return self._dir(key)

    def has(self, key: str) -> bool:
        return (self._dir(key) / "meta.json").is_file()

    def load(self, key: str, outputs: dict[str, type[Artefact]]) -> dict[str, Any]:
        folder = self._dir(key)
        return {name: type_.load(folder, name) for name, type_ in outputs.items()}

    def save(
        self,
        key: str,
        values: dict[str, Any],
        outputs: dict[str, type[Artefact]],
        meta: dict[str, Any],
        folders: dict[str, Path | None] | None = None,
    ) -> None:
        """Store the outputs and the files the step wrote into its ``folders`` of the
        run (tables for download, lists in the private folder), so a later run that takes
        the step from the cache gets them too."""
        target = self._dir(key)
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{key[:8]}."))
        try:
            for name, type_ in outputs.items():
                type_.save(values[name], tmp, name)
            for name, folder in (folders or {}).items():
                if folder is not None and folder.is_dir() and any(folder.iterdir()):
                    shutil.copytree(folder, tmp / FILES / name, ignore=_not_kept)
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2, default=str), "utf-8")
            try:
                tmp.rename(target)
            except OSError:  # another process stored the same key meanwhile
                shutil.rmtree(tmp, ignore_errors=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    def restore_files(self, key: str, folders: dict[str, Path | None]) -> None:
        """Copy the files a cached step wrote into the folders of this run."""
        for name, folder in folders.items():
            source = self._dir(key) / FILES / name
            if folder is not None and source.is_dir():
                shutil.copytree(source, folder, dirs_exist_ok=True)


@dataclass
class RunResult:
    outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    keys: dict[str, str] = field(default_factory=dict)
    states: dict[str, NodeState] = field(default_factory=dict)
    registered_inputs: list[dict[str, str]] = field(default_factory=list)


class Executor:
    """Runs the nodes of a valid :class:`CompiledPipeline` in order."""

    def __init__(
        self,
        pipeline: CompiledPipeline,
        *,
        seed: int,
        cache: Cache | None = None,
        status: StatusWriter | None = None,
        run_dir: Path | None = None,
        cancel_event: threading.Event | None = None,
        logger: logging.Logger | None = None,
        context_factory: Callable[[Node], StepContext] | None = None,
        config: Any = None,
    ):
        if not pipeline.ok:
            raise ValueError("cannot execute an invalid pipeline")
        self.pipeline = pipeline
        self.seed = seed
        self.cache = cache
        self.status = status or StatusWriter(None, [n.id for n in pipeline.nodes])
        self.run_dir = run_dir
        self.cancel_event = cancel_event
        self.log = logger or get_logger()
        self.context_factory = context_factory
        self.config = config
        self.result = RunResult()  # filled while running; readable after a failure

    # -- helpers -------------------------------------------------------------
    def _context(self, node: Node, result: RunResult) -> StepContext:
        if self.context_factory is not None:
            return self.context_factory(node)
        workdir = shareable = None
        if self.run_dir is not None:
            workdir = self.run_dir / "private" / "nodes" / node.id
            shareable = self.run_dir / "shareable" / node.id
        return StepContext(
            node_id=node.id,
            seed=derive_seed(self.seed, node.id),
            config=self.config,
            workdir=workdir,
            shareable_dir=shareable,
            log=self.log,
            cancel_event=self.cancel_event,
            on_progress=lambda f, m, u=None: self.status.progress(node.id, f, m, u),
            registered_inputs=result.registered_inputs,
            input_sources={
                name: [edge.source for edge in edges] for name, edges in node.inputs.items()
            },
        )

    @staticmethod
    def _signature(node: Node) -> dict[str, Any]:
        """What identifies a step's result. Technical parameters (``n_jobs``,
        ``threads``) are left out: they change the run time, not the result, so a new
        number of cores reuses the cache (dev log R8)."""
        assert node.cls is not None and node.params is not None
        params = node.params.model_dump(mode="json")
        for name in list(params):
            basis = node.params.basis_of(name)
            if basis is not None and basis.kind == "technical":
                del params[name]
        return {
            "step": node.step_name,
            "version": node.cls.version,
            "params": params,
            "children": [Executor._signature(c) for c in node.children],
        }

    def _key(self, node: Node, result: RunResult, salt: str) -> str:
        material = {
            "signature": self._signature(node),
            "seed": derive_seed(self.seed, node.id),
            "inputs": {
                name: [f"{result.keys[e.source]}:{e.output}" for e in edges]
                for name, edges in node.inputs.items()
            },
            "salt": salt,
        }
        return sha256_json(material)

    @staticmethod
    def _folders(ctx: StepContext) -> dict[str, Path | None]:
        """The folders of the run a step may write files into."""
        return {"shareable": ctx.shareable_dir, "private": ctx.workdir}

    def _own_figures(
        self, node: Node, outputs: dict[str, Any], key: str, ctx: StepContext
    ) -> dict[str, Any]:
        """The figures of a cached step drawn into this run's folder, in its style (a
        cached figure pointed to the earlier run's file before; dev log M29)."""
        from breathlab.pipeline.types import Figure
        from breathlab.report.figdata import restore_from_cache

        assert node.cls is not None and self.cache is not None
        folder = self.cache.folder(key)
        out = dict(outputs)
        for name, kind in node.cls.outputs.items():
            if issubclass(kind, Figure) and out.get(name) is not None:
                out[name] = restore_from_cache(out[name], folder, name, ctx)
        return out

    @staticmethod
    def _gather_inputs(node: Node, result: RunResult) -> dict[str, Any]:
        assert node.cls is not None
        values: dict[str, Any] = {}
        for name, raw_spec in node.cls.inputs.items():
            spec = as_input(raw_spec)
            edges = node.inputs.get(name, [])
            items = [result.outputs[e.source][e.output] for e in edges]
            values[name] = items if spec.many else (items[0] if items else None)
        return values

    def _complete_features(self, node: Node, inputs: dict[str, Any]) -> dict[str, Any]:
        """Data sets with missing feature values (model.dataset 'missing: keep') reach a
        step that does not impute as their complete features (dev log M19 C)."""
        out = dict(inputs)
        for name, value in inputs.items():
            without = getattr(value, "without_missing", None)
            if without is None:
                continue
            complete, dropped = without()
            if dropped:
                self.log.info(
                    "step %s: %d feature(s) with missing values left out (imputed in the CV only)",
                    node.id,
                    dropped,
                )
                out[name] = complete
        return out

    def planned_keys(self) -> dict[str, str]:
        """The cache key of every node, computed without running anything (the keys
        depend on parameters, seeds, upstream keys and the cheap salts only); with the
        cache it says which steps a run will take from it (dev log R13)."""
        planned = RunResult()
        for node in self.pipeline.nodes:
            step = node.instantiate()
            ctx = self._context(node, planned)
            planned.keys[node.id] = self._key(node, planned, step.cache_salt(ctx))
        return planned.keys

    def cached_nodes(self) -> set[str]:
        """The nodes a run would take from the cache (empty without a cache)."""
        if self.cache is None:
            return set()
        keys = self.planned_keys()
        return {
            n.id
            for n in self.pipeline.nodes
            if n.cls is not None and n.cls.cacheable and self.cache.has(keys[n.id])
        }

    # -- main loop -----------------------------------------------------------
    def run(self) -> RunResult:
        result = self.result
        self.status.set_run("running", started=_now())
        remaining = [n.id for n in self.pipeline.nodes]
        try:
            for node in self.pipeline.nodes:
                remaining.remove(node.id)
                self._run_node(node, result)
        except Cancelled:
            for nid in remaining:
                self.status.set_node(nid, "skipped")
            self.status.set_run("cancelled", ended=_now())
            raise
        except BaseException:
            for nid in remaining:
                self.status.set_node(nid, "skipped")
            self.status.set_run("failed", ended=_now())
            raise
        self.status.set_run("done", ended=_now())
        result.states = self.status.node_states()
        return result

    def _run_node(self, node: Node, result: RunResult) -> None:
        assert node.cls is not None
        if self.cancel_event is not None and self.cancel_event.is_set():
            self.status.set_node(node.id, "cancelled")
            raise Cancelled(node.id)
        step = node.instantiate()
        ctx = self._context(node, result)
        key = self._key(node, result, step.cache_salt(ctx))
        result.keys[node.id] = key
        use_cache = self.cache is not None and node.cls.cacheable
        if use_cache and self.cache.has(key):  # type: ignore[union-attr]
            outputs = self.cache.load(key, node.cls.outputs)  # type: ignore[union-attr]
            self.cache.restore_files(key, self._folders(ctx))  # type: ignore[union-attr]
            result.outputs[node.id] = self._own_figures(node, outputs, key, ctx)
            self.status.set_node(node.id, "cached", key=key)
            self.log.info("step %s (%s): cached", node.id, node.step_name)
            return

        self.status.set_node(node.id, "running", key=key)
        self.log.info("step %s (%s): running", node.id, node.step_name)
        for folder in (ctx.workdir, ctx.shareable_dir):
            if folder is not None:
                folder.mkdir(parents=True, exist_ok=True)
        inputs = self._gather_inputs(node, result)
        if not node.cls.missing_ok:
            inputs = self._complete_features(node, inputs)
        started = time.monotonic()
        skipped = skip_for_outcome(node, inputs)
        try:
            if skipped is not None:
                outputs = skipped
                self.log.info(
                    "step %s (%s): not computed for this outcome", node.id, node.step_name
                )
            elif isinstance(step, BlockStep):
                children = [BoundChild(c.id, c.instantiate()) for c in node.children]  # type: ignore[arg-type]
                outputs = step.run_block(inputs, ctx, children)
            else:
                outputs = step.run(inputs, ctx)
        except Cancelled:
            self.status.set_node(node.id, "cancelled")
            raise
        except BaseException:
            self.status.set_node(node.id, "failed")
            raise
        missing = set(node.cls.outputs) - set(outputs or {})
        extra = set(outputs or {}) - set(node.cls.outputs)
        if missing or extra:
            self.status.set_node(node.id, "failed")
            raise RuntimeError(
                f"step '{node.id}' returned outputs {sorted(outputs or {})}, "
                f"declared {sorted(node.cls.outputs)}"
            )
        result.outputs[node.id] = outputs
        seconds = round(time.monotonic() - started, 3)
        if use_cache:
            self.cache.save(  # type: ignore[union-attr]
                key,
                outputs,
                node.cls.outputs,
                {"step": node.step_name, "version": node.cls.version, "created": _now()},
                self._folders(ctx),
            )
        self.status.set_node(node.id, "done", seconds=seconds)
        self.log.info("step %s (%s): done in %.1f s", node.id, node.step_name, seconds)


OUTCOME_WORDS = {"multiclass": "several classes", "continuous": "a continuous value"}


def outcome_of(inputs: dict[str, Any]) -> str | None:
    """The outcome of the comparison a step's inputs carry (data set or CV result)."""
    for value in inputs.values():
        outcome = getattr(value, "outcome", None)
        if isinstance(outcome, str):
            return outcome
    return None


def skip_for_outcome(node: Node, inputs: dict[str, Any]) -> dict[str, Any] | None:
    """Outputs for a step that does not handle the comparison's outcome and only makes
    tables or figures: a table with a note and no figure (dev log M17 part D). None:
    run the step."""
    from breathlab.pipeline.types import Figure, StatTable
    from breathlab.results import Table

    assert node.cls is not None
    outcome = outcome_of(inputs)
    if outcome is None or outcome in node.cls.outcomes:
        return None
    if not all(t in (StatTable, Figure) for t in node.cls.outputs.values()):
        return None  # the step decides (it stops with its own message)
    note = (
        f"Not computed: {node.step_name} handles two groups; this comparison has "
        f"{OUTCOME_WORDS.get(outcome, outcome)}."
    )
    return {
        name: Table(node.id, node.label or node.step_name, pd_empty(), note)
        if kind is StatTable
        else None
        for name, kind in node.cls.outputs.items()
    }


def pd_empty() -> Any:
    import pandas as pd

    return pd.DataFrame()
