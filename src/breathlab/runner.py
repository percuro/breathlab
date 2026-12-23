"""Run a config end to end: validate, create the run folder, execute, record."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from breathlab import paths, resources
from breathlab.config import ConfigError, LoadedConfig, Problem, load_config
from breathlab.pipeline import (
    Cache,
    Cancelled,
    CompiledPipeline,
    Executor,
    StatusWriter,
    compile_pipeline,
)
from breathlab.privacy import get_logger, report_exception, run_logging
from breathlab.runs import (
    RunDir,
    build_manifest,
    new_run_dir,
    record_inputs,
    write_config_snapshot,
    write_manifest,
    write_ro_crate,
)


@dataclass(frozen=True)
class RunOutcome:
    run: RunDir
    state: str  # done | failed | cancelled
    error_id: str | None = None


def check_all(loaded: LoadedConfig) -> tuple[CompiledPipeline, list[Problem]]:
    """Pipeline problems plus static checks of the metadata sections."""
    from breathlab.metadata import check_config
    from breathlab.pipeline.comparisons import check_comparisons
    from breathlab.sensitivity import check_variants

    pipeline = compile_pipeline(loaded.config.pipeline)
    return pipeline, [
        *check_config(loaded.config),
        *pipeline.problems,
        *check_comparisons(loaded.config, pipeline),
        *check_variants(loaded),
    ]


def compile_or_raise(loaded: LoadedConfig) -> CompiledPipeline:
    pipeline, problems = check_all(loaded)
    if any(p.severity == "error" for p in problems):
        raise ConfigError(problems)
    return pipeline


def runs_root(loaded: LoadedConfig) -> Path:
    return loaded.config.output.root or paths.runs_dir()


def _estimate_into(status: StatusWriter, loaded: LoadedConfig, root: Path, run: str) -> None:
    """The expected seconds of every step, written at the start for the Run screen
    (dev log R13); an estimate that fails changes nothing."""
    from breathlab import resources, timing

    try:
        # the budget of this process is what the run computes with (in a job: its share)
        found = timing.for_config(loaded, root, exclude=run, cores=resources.budget())
    except Exception as exc:  # never a reason for a run to fail
        get_logger().debug("no time estimate: %s", exc)
        return
    for node, seconds in found.seconds.items():
        if node in status.data["nodes"]:
            status.data["nodes"][node]["estimate"] = seconds
    status.data["estimate_basis"] = found.basis


def execute_run(
    config: Path | LoadedConfig,
    *,
    job_id: int | None = None,
    cancel_event: threading.Event | None = None,
    on_run_created: Callable[[RunDir], None] | None = None,
) -> RunOutcome:
    """Validate and run a config. Config errors raise :class:`ConfigError` before any
    run folder exists; failures during the run are recorded and returned."""
    from breathlab.io.steps import fixed_key_date

    loaded = config if isinstance(config, LoadedConfig) else load_config(config)
    pipeline = compile_or_raise(loaded)
    with fixed_key_date(loaded.config):  # one date for the manifest and the ingest key
        return _execute(
            loaded,
            pipeline,
            job_id=job_id,
            cancel_event=cancel_event,
            on_run_created=on_run_created,
        )


def _execute(
    loaded: LoadedConfig,
    pipeline: CompiledPipeline,
    *,
    job_id: int | None,
    cancel_event: threading.Event | None,
    on_run_created: Callable[[RunDir], None] | None,
) -> RunOutcome:
    log = get_logger()

    root = runs_root(loaded)
    warnings = [
        w
        for w in (
            paths.sync_warning(root, "run folder"),
            paths.sync_warning(paths.cache_dir(), "cache"),
        )
        if w
    ]
    run = new_run_dir(root, loaded.config.name)
    write_config_snapshot(run, loaded)
    manifest = build_manifest(run, loaded, job_id=job_id)
    write_manifest(run, manifest)
    if on_run_created is not None:
        on_run_created(run)

    status = StatusWriter(run.status_file, [n.id for n in pipeline.nodes])
    steps = {n.id: n.step_name for n in pipeline.nodes}
    _estimate_into(status, loaded, root, run.name)
    cache = Cache(paths.cache_dir()) if loaded.config.output.cache else None
    state, error_id = "failed", None
    with run_logging(run.logs, run.private):
        for warning in warnings:
            log.warning(warning)
        log.info("run %s started (project %s)", run.name, loaded.config.project.name)
        executor = Executor(
            pipeline,
            seed=loaded.config.seed,
            cache=cache,
            status=status,
            run_dir=run.path,
            cancel_event=cancel_event,
            logger=log,
            config=loaded.config,
        )
        cores = manifest["resources"]
        log.info(
            "cores: %d of %d (%s)", cores["budget"], cores["machine_cores"], cores["budget_source"]
        )
        try:
            with resources.limit_main_threads():  # threads of the numeric libraries
                executor.run()
            state = "done"
        except (Cancelled, KeyboardInterrupt):
            state = "cancelled"
            status.set_run("cancelled")
            log.warning("run %s cancelled", run.name)
        except Exception as exc:
            error_id = report_exception(exc, run.private)
        finally:
            manifest["state"] = state
            manifest["ended"] = datetime.now().isoformat(timespec="seconds")
            manifest["error_id"] = error_id
            # with the time each step took and its units: the basis of the time
            # estimates of later runs (dev log R13)
            manifest["nodes"] = {
                nid: {"state": entry.get("state"), "key": entry.get("key"), "step": steps.get(nid)}
                | {
                    k: entry[k]
                    for k in ("seconds", "started", "ended", "total", "unit")
                    if k in entry
                }
                for nid, entry in status.data["nodes"].items()
            }
            record_inputs(run, manifest, executor.result.registered_inputs)
            write_manifest(run, manifest)
            log.info("run %s finished: %s", run.name, state)
    write_ro_crate(run, manifest)  # after the log is closed, so its hash is final
    return RunOutcome(run=run, state=state, error_id=error_id)
