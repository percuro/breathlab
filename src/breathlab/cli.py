"""Command-line interface (`breathlab ...`).

Console output is shareable: it never names a sample. Unexpected errors are
reported with an error ID only; the traceback goes to a private file.
"""

from __future__ import annotations

import getpass
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from breathlab import __version__, paths
from breathlab.config import ConfigError, LoadedConfig, load_config
from breathlab.privacy import configure_console, report_exception

app = typer.Typer(
    name="breathlab",
    help="Modular, config-driven analysis of exhaled-breath data (MS / eNose).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,  # rich tracebacks print local variables (IDs!)
)
jobs_app = typer.Typer(help="Inspect and cancel queued / running jobs.", no_args_is_help=True)
pipeline_app = typer.Typer(help="Inspect pipelines and available steps.", no_args_is_help=True)
formats_app = typer.Typer(
    help="File formats: the known ones, what a folder holds, learning a new format.",
    no_args_is_help=True,
)
app.add_typer(jobs_app, name="jobs")
app.add_typer(pipeline_app, name="pipeline")
app.add_typer(formats_app, name="formats")
size_app = typer.Typer(
    help="Sample size: how precise a planned data set is (assumptions in, no data read).",
    no_args_is_help=True,
)
app.add_typer(size_app, name="size")
config_app = typer.Typer(help="Project files: format versions.", no_args_is_help=True)
sensitivity_app = typer.Typer(
    help="Pre-specified sensitivity analyses: the primary analysis and its variants.",
    no_args_is_help=True,
)
app.add_typer(sensitivity_app, name="sensitivity")
app.add_typer(config_app, name="config")
figures_app = typer.Typer(
    help="Figure styles: draw a finished run's figures again (type size, lines, colours, "
    "size, formats) without computing anything again.",
    no_args_is_help=True,
)
app.add_typer(figures_app, name="figures")

ConfigArg = Annotated[Path, typer.Argument(help="Run config (YAML)", exists=True, dir_okay=False)]
RunArg = Annotated[Path, typer.Argument(help="Run folder", exists=True, file_okay=False)]


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"breathlab {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show the version."
        ),
    ] = False,
) -> None:
    """breathlab command-line interface."""
    configure_console()


def _print_problems(problems: Iterable[Any]) -> None:
    for problem in problems:
        typer.echo(f"  {problem}", err=True)


def _invalid_config(exc: ConfigError) -> NoReturn:
    typer.echo("invalid config:", err=True)
    _print_problems(exc.problems)
    raise typer.Exit(1) from None


def _load_or_exit(config: Path) -> LoadedConfig:
    try:
        return load_config(config)
    except ConfigError as exc:
        _invalid_config(exc)


@app.command()
def info() -> None:
    """Show version and environment information."""
    import platform

    typer.echo(f"breathlab {__version__}")
    typer.echo(f"python    {sys.version.split()[0]} ({platform.platform()})")
    typer.echo(f"data home {paths.data_home()}")
    warning = paths.sync_warning(paths.data_home(), "data home")
    if warning:
        typer.echo(f"warning: {warning}", err=True)


@app.command()
def demo(
    folder: Annotated[
        Path | None, typer.Option("--folder", help="Where to make it (default: <data home>/demo)")
    ] = None,
    fresh: Annotated[bool, typer.Option("--fresh", help="Make it again from scratch")] = False,
    run_it: Annotated[bool, typer.Option("--run", help="Run its quick check now")] = False,
) -> None:
    """Make the demo project: a synthetic eNose study made by breathlab (not a study)."""
    from breathlab.demo import make_demo

    project = make_demo(folder, fresh=fresh)
    typer.echo(f"demo project: {project} (synthetic data made by breathlab, not a study)")
    if run_it:
        from breathlab.runner import execute_run

        outcome = execute_run(project)
        typer.echo(f"quick check: {outcome.state} ({outcome.run.path})")
        if outcome.state != "done":
            raise typer.Exit(1)
    else:
        typer.echo(f"open it with: breathlab ui {project}")


@app.command("trust-model")
def trust_model_command(
    package: Annotated[Path, typer.Argument(help="Package folder or run folder with model.freeze")],
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask")] = False,
) -> None:
    """Trust a frozen model stored as a pickle on this computer (loading a pickle runs
    code: only for packages whose source you trust)."""
    from breathlab.ml.frozen import (
        PackageError,
        find_package,
        model_format,
        read_meta,
        trust_model,
    )

    try:
        folder = find_package(package)
        meta = read_meta(folder)
        fmt = model_format(meta)
    except PackageError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    contrast = (meta.get("contrast") or {}).get("name")
    typer.echo(
        f"model {meta.get('label')} ({contrast}), frozen {meta.get('created')}, "
        f"stored as {fmt}, hash {meta['hashes']['model'][:12]}"
    )
    if fmt != "pickle":
        typer.echo("stored with skops: loading builds only trusted types; nothing to trust")
        return
    if not yes and not typer.confirm(
        "A pickle runs code when it is loaded. Do you trust where this package comes from?"
    ):
        raise typer.Exit(1)
    trust_model(meta)
    typer.echo("trusted on this computer")


@app.command()
def plugins() -> None:
    """List installed plugins, what they registered and the ones that failed to load."""
    from breathlab.io.readers.base import all_readers
    from breathlab.pipeline.registry import all_steps
    from breathlab.plugins import PLUGIN_API_VERSION, installed, origin

    found = installed()
    typer.echo(f"plugin API {PLUGIN_API_VERSION}")
    if not found:
        typer.echo("no plugins installed (entry points breathlab.steps, breathlab.readers)")
        return
    registered: dict[str, list[str]] = {}
    for kind, items in (("step", all_steps()), ("reader", all_readers())):
        for name, cls in items.items():
            where = origin(cls)
            if where is not None:
                registered.setdefault(str(where["module"]).split(".")[0], []).append(
                    f"{kind} {name}"
                )
    for plugin in found:
        label = f"{plugin.distribution or '?'} {plugin.version or ''}".strip()
        state = "loaded" if plugin.loaded else f"NOT LOADED - {plugin.error}"
        typer.echo(f"{plugin.group}: {plugin.name} ({label}): {state}")
        for item in registered.get(plugin.value.split(".")[0].split(":")[0], []):
            typer.echo(f"  {item}")
    if any(not p.loaded for p in found):
        raise typer.Exit(1)


@app.command()
def validate(config: ConfigArg) -> None:
    """Check a run config and its pipeline without running anything."""
    from breathlab.runner import check_all

    loaded = _load_or_exit(config)
    pipeline, problems = check_all(loaded)
    _print_problems(problems)
    if any(p.severity == "error" for p in problems):
        typer.echo("invalid config", err=True)
        raise typer.Exit(1)
    n_steps = sum(1 for _ in pipeline.walk())
    typer.echo(
        f"ok: '{loaded.config.name}' ({n_steps} steps, {len(loaded.config.sources)} sources)"
    )
    unconfirmed = [v for v in pipeline.asked_values() if not v.confirmed]
    if unconfirmed:
        typer.echo(
            f"{len(unconfirmed)} value(s) without a published source are left at their default "
            "(state them in the config to confirm; the report names them):"
        )
        for value in unconfirmed:
            typer.echo(f"  {value.text()}")


@app.command("profile")
def data_profile(
    config: ConfigArg,
    as_json: Annotated[bool, typer.Option("--json", help="Print the stored profile")] = False,
) -> None:
    """What breathlab knows about the data of a project: kinds, files, persons, repeats,
    timepoints, the main comparison (counts only; stored next to the config)."""
    from breathlab import profile
    from breathlab.metadata import check_config

    loaded = _load_or_exit(config)
    problems = check_config(loaded.config)
    _print_problems(problems)
    if any(p.severity == "error" for p in problems):
        raise typer.Exit(1)
    found = profile.profile_of(loaded.config, Path(config).resolve().parent)
    if as_json:
        typer.echo(json.dumps(found.to_json(), indent=2, default=str))
        return
    typer.echo(f"kind of data: {', '.join(found.kinds) or 'none'}")
    for name, source in found.sources.items():
        line = f"source {name}: {source.files} files, reader {source.reader}"
        if source.matched is not None:
            line += f"; names give a person in {source.matched}, {source.persons} persons"
            if source.replicates:
                line += f"; repeats {', '.join(source.replicates)}"
            if source.timepoints:
                line += f"; timepoints {', '.join(source.timepoints)}"
        typer.echo(line)
    typer.echo(
        f"measurements: {found.measurements} ({found.persons} persons"
        + ("; occasions have repeats" if found.repeats else "")
        + ")"
    )
    if found.roles:
        typer.echo("reference samples: " + ", ".join(f"{k} {v}" for k, v in found.roles.items()))
    if found.technical:
        typer.echo("technical fields with values: " + ", ".join(found.technical))
    comparison = found.comparison
    if comparison is None:
        typer.echo("no comparison yet")
        return
    typer.echo(
        f"comparison {comparison.name} ({comparison.outcome}, {comparison.design}): "
        f"{comparison.case} {comparison.case_persons} persons / "
        f"{comparison.case_measurements} measurements vs {comparison.control} "
        f"{comparison.control_persons} / {comparison.control_measurements}"
    )
    if comparison.shared_persons:
        typer.echo(f"  persons on both sides: {comparison.shared_persons}")
    for value, (case, control) in comparison.timepoints.items():
        typer.echo(f"  timepoint {value}: {case} / {control} persons")
    if comparison.errors:
        typer.echo("  assignment errors: " + ", ".join(comparison.errors))


def _answer(text: str) -> tuple[str, Any]:
    """``key=value`` of ``breathlab plan --set``; the value read as YAML (numbers, lists)."""
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise typer.BadParameter(f"'{text}': write key=value")
    import yaml

    return key.strip(), yaml.safe_load(value)


@app.command("plan")
def plan_command(
    config: ConfigArg,
    accept_proposals: Annotated[
        bool, typer.Option("--accept", help="Take every proposal not answered yet")
    ] = False,
    answers: Annotated[
        list[str] | None,
        typer.Option("--set", help="Answer a decision: key=value (repeatable)"),
    ] = None,
    passed: Annotated[
        list[str] | None,
        typer.Option(
            "--pass", help="Pass a warning of the checks: key=reason (printed in the report)"
        ),
    ] = None,
) -> None:
    """The proposal of an analysis for the project's data: each decision with its status
    (proposed / asked / answered), the reason and its evidence; then the checks before
    the start. With --accept or --set the answers are written into the config."""
    from breathlab import profile
    from breathlab.planning import build, checks
    from breathlab.planning.project import ProjectState
    from breathlab.planning.proposal import propose
    from breathlab.references import cite

    state = ProjectState(Path(config))
    if state.config is None:
        _print_problems(state.problems)
        raise typer.Exit(1)

    def read() -> Any:
        """The profile of the project as it is now: read again when an answer changed
        what it depends on (the comparison, its design or its scope)."""
        return profile.profile_of(state.config, Path(config).resolve().parent)

    found = read()
    decisions = propose(state, found)
    if accept_proposals or answers or passed:
        try:
            if accept_proposals:
                build.accept_proposals(state, decisions)
                found = read()
            if answers:
                given = dict(_answer(a) for a in answers)
                build.apply(state, given, propose(state, found))
                found = read()
            for item in passed or []:
                key, _, reason = item.partition("=")
                # only a warning of the checks as they stand can be passed
                checks.accept(state, key.strip(), reason, checks.check(state.config, found))
        except (ValueError, KeyError) as exc:
            typer.echo(f"not written: {exc}", err=True)
            raise typer.Exit(1) from None
        state.save()
        decisions = propose(state, found)
    for decision in decisions:
        shown = decision.value if decision.value is not None else "-"
        typer.echo(f"[{decision.status}] {decision.key} = {shown}: {decision.question}")
        if decision.choices and decision.status in ("asked", "optional"):
            typer.echo("    choices: " + ", ".join(decision.choices))
        if decision.status == "answered" and decision.proposal not in (None, decision.value):
            typer.echo(f"    proposal: {decision.proposal}")
        if decision.held is not None:  # open: a run would not follow the proposal
            typer.echo(
                f"    not taken yet: the project still uses {decision.held} "
                f"(--accept, or --set {decision.key}=<choice>)"
            )
        if decision.reason:
            typer.echo(f"    why: {decision.reason.format(**decision.params)}")
        for key in decision.evidence:
            typer.echo(f"    source: {cite(key)}")
        if decision.hint and decision.status == "asked":
            typer.echo(f"    note: {decision.hint.format(**decision.params)}")
    findings = checks.check(state.config, found)
    for finding in findings:
        note = f" (passed: {finding.accepted})" if finding.accepted else ""
        if finding.fix and finding.stops:
            note += f" - change: {finding.fix}"
        elif finding.level == "warning" and finding.accepted is None:
            note += f" - to pass it: --pass {finding.key}=<reason>"
        typer.echo(f"check [{finding.level}] {finding.text.format(**finding.params)}{note}")
    still_open = [d.key for d in decisions if d.open]
    stopping = [f.key for f in findings if f.stops]
    if still_open or stopping:
        reasons = []
        if still_open:
            reasons.append(f"{len(still_open)} open decision(s)")
        if stopping:
            reasons.append(f"{len(stopping)} check(s) stop the start ({', '.join(stopping)})")
        typer.echo("not ready: " + "; ".join(reasons))
        raise typer.Exit(3)
    typer.echo("ready to start")


@app.command("import")
def import_preview(
    config: ConfigArg,
    details: Annotated[
        bool,
        typer.Option("--details", help="Also write the full tables (with IDs) to a private folder"),
    ] = False,
) -> None:
    """Preview the measurement table: files per layout, exclusions, issues (counts only)."""
    from datetime import datetime

    from breathlab.io.steps import write_measurement_outputs
    from breathlab.metadata import build_measurements, check_config

    loaded = _load_or_exit(config)
    problems = check_config(loaded.config)
    _print_problems(problems)
    if any(p.severity == "error" for p in problems):
        raise typer.Exit(1)
    if not loaded.config.sources and not loaded.config.feature_tables:
        typer.echo("no 'sources' configured", err=True)
        raise typer.Exit(1)
    m = build_measurements(loaded.config)
    summary = m.summary()
    typer.echo(f"measurements: {summary['measurements']} ({summary['subjects']} subjects)")
    for source, info in summary["sources"].items():
        typer.echo(
            f"source {source}: {info['files']} files, {info['included']} included, "
            f"{info['excluded']} excluded"
        )
        if info["by_layout"]:
            typer.echo(
                "  by layout: " + ", ".join(f"#{k}: {v}" for k, v in info["by_layout"].items())
            )
        for reason, count in info["excluded_by_reason"].items():
            typer.echo(f"  excluded ({reason}): {count}")
    if summary["issues"]:
        typer.echo("issues:")
        for key, count in summary["issues"].items():
            typer.echo(f"  {key}: {count}")
    if summary["unmatched_name_shapes"]:
        typer.echo("unrecognised file names look like (digits -> 9, letters -> a/A):")
        for shape, count in summary["unmatched_name_shapes"].items():
            typer.echo(f"  {shape}: {count}")
    if summary["field_sources"]:
        typer.echo("values taken from:")
        for key, count in summary["field_sources"].items():
            typer.echo(f"  {key}: {count}")
    for question, info in summary["questions"].items():
        typer.echo(
            f"question {question}: table rows {info['table_rows']} "
            f"(matched {info['matched_rows']}), members {info['member_measurements']} "
            f"measurements / {info['member_subjects']} subjects"
        )
    if loaded.config.tables:
        typer.echo(f"out of scope (in no label table): {summary['out_of_scope']}")
    from breathlab.metadata.samples import role_counts

    roles = role_counts(m.table)
    if set(roles) - {"study"}:
        typer.echo("sample roles: " + ", ".join(f"{k} {v}" for k, v in roles.items()))

    cohorts = None
    if loaded.config.cohorts or loaded.config.contrasts:
        from breathlab.cohort import assign_cohorts
        from breathlab.cohort.assign import contrast_text

        cohorts = assign_cohorts(m, loaded.config)
        csum = cohorts.summary()
        for question, info in csum["questions"].items():
            sizes = ", ".join(
                f"{c}: {v['measurements']} ({v['subjects']} subj.)"
                for c, v in info["cohorts"].items()
            )
            status = ", ".join(f"{k} {v}" for k, v in info["status"].items())
            typer.echo(f"cohorts {question}: {sizes or '-'}   [{status}]")
        for name, info in csum["contrasts"].items():
            typer.echo(f"contrast {name} ({info['role']}, {info['design']}): {contrast_text(info)}")
        if csum["issues"]:
            typer.echo("cohort issues:")
            for key, count in csum["issues"].items():
                typer.echo(f"  {key}: {count}")
    if details:
        from breathlab.io.steps import write_cohort_outputs

        folder = paths.private_dir() / f"import-{datetime.now():%Y%m%d-%H%M%S}"
        write_measurement_outputs(m, folder, None)
        if cohorts is not None:
            write_cohort_outputs(cohorts, folder, None)
        typer.echo(f"details (with IDs, private): {folder}")
    if len(m.errors) or (cohorts is not None and len(cohorts.errors)):
        raise typer.Exit(1)


@app.command()
def inspect(
    files: Annotated[
        list[Path], typer.Argument(help="Measurement files", exists=True, dir_okay=False)
    ],
    reader: Annotated[
        str | None, typer.Option(help="Reader name (default: recognised from the content)")
    ] = None,
) -> None:
    """Structure of measurement files: no values, no names (files are numbered; the
    mapping number -> path is written to the private folder)."""
    from datetime import datetime

    from breathlab.io.detect import detect
    from breathlab.io.formats.library import resolve_reader
    from breathlab.io.readers import ReaderError

    mapping = []
    status = 0
    for number, path in enumerate(files, 1):
        mapping.append(f"{number}\t{path}")
        found = detect(path)
        cls = resolve_reader(reader or found.reader or "")
        if cls is None:
            encoding = f", {found.encoding}" if found.encoding else ""
            typer.echo(f"file {number}: unknown format (container {found.container}{encoding})")
            status = 1
            continue
        try:
            info = cls().describe(path)
        except ReaderError as exc:
            typer.echo(f"file {number} ({cls.name}): unreadable: {exc}")
            status = 1
            continue
        typer.echo(f"file {number} ({cls.name}):")
        if not reader and found.confidence < 1:
            typer.echo("  note: recognised by the file extension only, not by its content")
        for key, value in info.items():
            if key == "warnings":
                for warning in value:
                    typer.echo(f"  warning: {warning}")
            else:
                typer.echo(f"  {key}: {value}")
    target = paths.private_dir() / f"inspect-{datetime.now():%Y%m%d-%H%M%S}.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(mapping) + "\n", encoding="utf-8")
    typer.echo(f"file numbers -> paths (private): {target}")
    raise typer.Exit(status)


@app.command()
def run(
    config: ConfigArg,
    queue: Annotated[
        bool, typer.Option("--queue", help="Submit to the job queue instead of running now.")
    ] = False,
    detach: Annotated[
        bool,
        typer.Option("--detach", help="With --queue: keep the job running when its worker ends."),
    ] = False,
    cpus: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Cores for this run (default: the core budget, see `breathlab resources`)",
        ),
    ] = None,
) -> None:
    """Run a config now (default) or submit it to the job queue."""
    from breathlab.runner import compile_or_raise, execute_run

    if cpus is not None and queue:
        typer.echo(
            "--cpus is for a run now; a queued job gets its share from the worker "
            "(`breathlab worker --cpus`, `breathlab resources`)",
            err=True,
        )
        raise typer.Exit(2)
    if cpus is not None:
        import os

        from breathlab.resources import ENV_CPUS

        os.environ[ENV_CPUS] = str(cpus)
    loaded = _load_or_exit(config)
    try:
        compile_or_raise(loaded)
    except ConfigError as exc:
        _invalid_config(exc)

    if queue:
        from breathlab.jobs import JobQueue

        job_id = JobQueue(paths.jobs_db()).submit(
            name=loaded.config.name,
            project=loaded.config.project.name,
            user=getpass.getuser(),
            resolved_config=loaded.resolved,
            base_dir=loaded.base_dir,
            config_source=loaded.source,
            detached=detach,
        )
        typer.echo(f"queued job {job_id}; start a worker with `breathlab worker`")
        return
    if detach:
        typer.echo("--detach needs --queue", err=True)
        raise typer.Exit(2)

    outcome = execute_run(loaded)
    typer.echo(f"run folder: {outcome.run.path}")
    typer.echo(f"state: {outcome.state}")
    if outcome.state != "done":
        raise typer.Exit(1)


@app.command()
def worker(
    max_parallel: Annotated[
        int | None,
        typer.Option(min=1, help="Jobs running at the same time (default: `breathlab resources`)"),
    ] = None,
    cpus: Annotated[
        int | None,
        typer.Option(min=1, help="Cores shared by its jobs (default: `breathlab resources`)"),
    ] = None,
    once: Annotated[bool, typer.Option("--once", help="Exit when the queue is empty")] = False,
    poll: Annotated[float, typer.Option(min=0.1, help="Polling interval (s)")] = 1.0,
) -> None:
    """Run queued jobs, each in its own process. The core budget is shared by the jobs
    running at the same time. Stopping the worker (Ctrl+C) stops its jobs, except the
    ones set to keep running (`breathlab jobs detach`)."""
    from breathlab.jobs import JobQueue, Worker

    job_worker = Worker(
        JobQueue(paths.jobs_db()), max_parallel=max_parallel, cpus=cpus, poll_interval=poll
    )
    jobs, share = job_worker.limits()
    typer.echo(f"worker started (queue {paths.jobs_db()}, max {jobs} parallel, {share} cores each)")
    try:
        job_worker.run(once=once)
    except KeyboardInterrupt:
        typer.echo("worker stopped; its jobs were stopped (detached jobs keep running)")


def _whole_or_auto(value: str | None, option: str) -> int | bool | None:
    """``auto`` -> None (back to the default), a whole number >= 1 -> it; False: not
    given. Anything else ends the command."""
    if value is None:
        return False
    if value.strip().lower() == "auto":
        return None
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        typer.echo(f"{option} takes a whole number >= 1 or 'auto'", err=True)
        raise typer.Exit(2)
    return number


@app.command("resources")
def resources_command(
    cpus: Annotated[
        str | None,
        typer.Option(help="Cores breathlab may use: a number, or 'auto' (every core but one)"),
    ] = None,
    jobs: Annotated[
        str | None,
        typer.Option(help="Analyses running at the same time: a number, or 'auto' (1)"),
    ] = None,
) -> None:
    """Show or set how many processor cores breathlab may use on this computer. The
    analyses running at the same time share them; a change applies to analyses that
    start later. The number of cores changes the run time, never the results."""
    from breathlab import resources

    for given, store, option in (
        (_whole_or_auto(cpus, "--cpus"), resources.set_budget, "--cpus"),
        (_whole_or_auto(jobs, "--jobs"), resources.set_parallel_jobs, "--jobs"),
    ):
        if given is not False and not store(given):  # type: ignore[arg-type]
            typer.echo(f"{option}: the setting could not be saved", err=True)
            raise typer.Exit(1)
    total, source = resources.budget_and_source()
    why = {
        "default": "default: every core but one",
        "setting": "set with `breathlab resources --cpus`",
        "environment": f"from {resources.ENV_CPUS} in this shell",
    }[source]
    together = resources.parallel_jobs()
    typer.echo(f"cores of this computer:    {resources.machine_cores()}")
    typer.echo(f"core budget:               {total} ({why})")
    typer.echo(f"analyses at the same time: {together}")
    typer.echo(f"cores per analysis:        {resources.share(total, together)}")


@app.command("version-check")
def version_check_command(
    at_start: Annotated[
        bool | None,
        typer.Option("--on/--off", help="Look for a new version at every start of the app"),
    ] = None,
) -> None:
    """Ask GitHub whether a newer breathlab exists. Nothing about you, your projects or
    your data is sent, and nothing is installed. With --on or --off: only set whether the
    app does this at every start."""
    from breathlab import updates

    if at_start is not None:
        if not updates.set_enabled(at_start):
            typer.echo("the setting could not be saved", err=True)
            raise typer.Exit(1)
        typer.echo(f"check at every start: {'on' if at_start else 'off'}")
        if at_start and updates.disabled_by_environment():
            typer.echo(f"{updates.ENV} still switches it off in this shell")
        return
    found = updates.check()
    typer.echo(f"installed: {__version__}")
    typer.echo(f"latest:    {found.latest or 'not found out (no connection or no release)'}")
    if found.state == "newer":
        typer.echo(f"changes:   {found.url}")
        typer.echo(f"update:    {updates.INSTALL_URL}")
    typer.echo(f"check at every start: {'on' if updates.enabled() else 'off'}")


@jobs_app.command("list")
def jobs_list(
    limit: Annotated[int, typer.Option(min=1)] = 20,
) -> None:
    """List recent jobs."""
    from breathlab.jobs import JobQueue

    jobs = JobQueue(paths.jobs_db()).list(limit=limit)
    if not jobs:
        typer.echo("no jobs")
        return
    typer.echo(f"{'id':>5}  {'state':<11} {'created':<19}  {'user':<12} {'project':<14} name")
    for job in jobs:
        flag = " (cancel requested)" if job.cancel_requested and not job.state.finished else ""
        if job.detached and not job.state.finished:
            flag += " (keeps running)"
        if job.state.value == "interrupted" and job.end_reason:
            flag += f" ({job.end_reason})"
        typer.echo(
            f"{job.id:>5}  {job.state.value:<11} {job.created:<19}  {job.user:<12} "
            f"{job.project:<14} {job.name}{flag}"
        )


@jobs_app.command("show")
def jobs_show(job_id: int) -> None:
    """Show one job and the state of its pipeline steps."""
    from breathlab.jobs import JobQueue
    from breathlab.runs import RunDir

    job = JobQueue(paths.jobs_db()).get(job_id)
    if job is None:
        typer.echo(f"no job {job_id}", err=True)
        raise typer.Exit(1)
    for key in ("id", "state", "user", "project", "name", "created", "started", "ended"):
        typer.echo(f"{key:<10} {getattr(job, key)}")
    if job.error_id:
        typer.echo(f"{'error id':<10} {job.error_id}")
    if job.run_dir:
        typer.echo(f"{'run':<10} {job.run_dir}")
        status = RunDir(Path(job.run_dir)).read_status()
        if status and job.state.value == "running":  # dev log R13
            import time

            from breathlab import timing

            left, unknown, spent = timing.remaining(status, time.time())
            typer.echo(f"{'spent':<10} {timing.duration_text(spent)}")
            if unknown and not left:
                typer.echo(f"{'left':<10} not known yet")
            else:
                prefix = "at least " if unknown else "about "
                typer.echo(f"{'left':<10} {prefix}{timing.duration_text(left)}")
        for node_id, entry in (status or {}).get("nodes", {}).items():
            progress = entry.get("progress")
            extra = (
                f" {progress:.0%}" if progress is not None and entry["state"] == "running" else ""
            )
            if entry.get("total") and entry["state"] == "running":
                extra += f" ({entry.get('done', 0)}/{entry['total']} {entry.get('unit', '')}s)"
            if entry.get("seconds") is not None:
                extra += f" {entry['seconds']:.1f} s"
            typer.echo(f"  {node_id:<20} {entry['state']}{extra}")


@jobs_app.command("cancel")
def jobs_cancel(job_id: int) -> None:
    """Cancel a queued job, or ask the worker to stop a running one."""
    from breathlab.jobs import JobQueue

    state = JobQueue(paths.jobs_db()).request_cancel(job_id, getpass.getuser())
    if state is None:
        typer.echo(f"no job {job_id}", err=True)
        raise typer.Exit(1)
    typer.echo(f"job {job_id}: {state.value}" + (" (stopping)" if state == "running" else ""))


def _set_detached(job_id: int, detached: bool) -> None:
    from breathlab.jobs import JobQueue

    if not JobQueue(paths.jobs_db()).set_detached(job_id, getpass.getuser(), detached):
        typer.echo(f"job {job_id} does not exist or has finished", err=True)
        raise typer.Exit(1)
    typer.echo(
        f"job {job_id}: " + ("keeps running when its worker ends" if detached else "stops with it")
    )


@jobs_app.command("detach")
def jobs_detach(job_id: int) -> None:
    """Let a job keep running when breathlab (its worker) is closed."""
    _set_detached(job_id, True)


@jobs_app.command("attach")
def jobs_attach(job_id: int) -> None:
    """Undo `detach`: the job stops again when breathlab (its worker) is closed."""
    _set_detached(job_id, False)


@jobs_app.command("resume")
def jobs_resume(job_id: int) -> None:
    """Queue a cancelled or interrupted job again; finished steps come from the cache."""
    from breathlab.jobs import JobQueue

    new = JobQueue(paths.jobs_db()).resubmit(job_id, getpass.getuser())
    if new is None:
        typer.echo(f"job {job_id} does not exist or cannot be continued", err=True)
        raise typer.Exit(1)
    typer.echo(f"queued job {new} (continues job {job_id}); start a worker with `breathlab worker`")


# --- formats -----------------------------------------------------------------------------
_DELIMITER_NAMES = {"\t": "tab", ";": "semicolon", ",": "comma", "|": "bar"}


def _files_of(paths_: list[Path], extension: str | None) -> list[Path]:
    """The given files; a folder stands for its files with ``extension`` (recursive)."""
    files: list[Path] = []
    for path in paths_:
        if path.is_dir():
            if not extension:
                typer.echo("a folder needs --extension (e.g. --extension .csv)", err=True)
                raise typer.Exit(2)
            suffix = extension.lower() if extension.startswith(".") else "." + extension.lower()
            files += sorted(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == suffix
            )
        else:
            files.append(path)
    if not files:
        typer.echo("no files", err=True)
        raise typer.Exit(1)
    return files


def _echo_reading(number: int, reading: Any) -> None:
    """One reading as structure and counts (no names or values from the files)."""
    table = reading.description.data
    time = next((c for c in table.columns if c.role == "time"), None)
    start = (
        table.start_line is not None
        or reading.description.start_key is not None
        or (time is not None and time.unit == "datetime")
    )
    typer.echo(
        f"reading {number}: {reading.fits} of {reading.files} files read; "
        f"{reading.channels} signal channels; rows {reading.rows[0]}-{reading.rows[1]}"
    )
    typer.echo(
        f"  table: {'section' if table.section else 'whole file'}, "
        f"{_DELIMITER_NAMES.get(table.delimiter, 'other')}-separated, decimal "
        f"{'comma' if table.decimal == ',' else 'point'}, "
        f"{'header row' if table.header_rows else 'no header row'}"
        + (", channel list" if reading.description.channels else "")
    )
    typer.echo(
        f"  time: {time.unit if time else 'none (row number)'}; start time: "
        f"{'found' if start else 'not found'}; values: {reading.description.value.quantity}"
    )
    for reason, n in sorted(reading.misfits.items()):
        typer.echo(f"  not read x{n}: {reason}")
    for warning, n in sorted(reading.warnings.items()):
        typer.echo(f"  warning x{n}: {warning}")
    for note in reading.notes:
        typer.echo(f"  check: {note}")


@formats_app.command("list")
def formats_list() -> None:
    """Formats breathlab reads: built-in readers, shipped and saved descriptions."""
    from breathlab.io.formats.library import shipped, user_library
    from breathlab.io.readers import all_readers

    coded = all_readers()
    for name, cls in coded.items():
        typer.echo(f"{name:<16} {cls.kind:<9} built-in     {' '.join(cls.extensions)}")
    for origin, descriptions in (("shipped", shipped()), ("saved", user_library())):
        for name, description in sorted(descriptions.items()):
            if name in coded:
                note = " (the built-in reader of this name is used)"
            elif origin == "saved" and name in shipped():
                note = " (the shipped description of this name is used)"
            else:
                note = ""
            typer.echo(
                f"{name:<16} {description.kind:<9} {origin + ' desc.':<12} "
                f"{' '.join(description.match.extensions)}{note}"
            )


@formats_app.command("show")
def formats_show(name: str) -> None:
    """Print a shipped or saved format description as YAML."""
    from breathlab.io.formats.library import dump_description, shipped, user_library

    description = {**user_library(), **shipped()}.get(name)
    if description is None:
        typer.echo(f"no format description '{name}'", err=True)
        raise typer.Exit(1)
    typer.echo(dump_description(description), nl=False)


@formats_app.command("detect")
def formats_detect(
    folder: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
) -> None:
    """What a folder holds: files per extension, their container and the reader that
    recognises them (by content, else by extension). Counts only."""
    from breathlab.io.detect import survey

    groups = survey(folder)
    if not groups:
        typer.echo("no files")
        return
    typer.echo(f"{'files':>7}  {'type':<10} {'container':<16} read by")
    for group in groups:
        reader = group.reader or ("unknown (can be learned)" if group.learnable else "unknown")
        typer.echo(
            f"{group.count:>7}  {group.extension or '(none)':<10} {group.container:<16} {reader}"
        )


@formats_app.command("infer")
def formats_infer(
    files: Annotated[list[Path], typer.Argument(help="Files, or a folder with --extension")],
    extension: Annotated[str | None, typer.Option(help="With a folder: e.g. .csv")] = None,
    format_id: Annotated[str, typer.Option("--id", help="Name of the new format")] = "new_format",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write the description here (YAML)")
    ] = None,
    reading: Annotated[int, typer.Option(min=1, help="Which reading to write")] = 1,
) -> None:
    """Propose how to read files of an unknown text format. Every proposal is tried on
    all files; the output is structure and counts only. Check the points listed, then
    use the description in a project (`formats:`) or save it with `formats add`."""
    from breathlab.io.formats.infer import infer_format
    from breathlab.io.formats.library import dump_description

    readings = infer_format(_files_of(files, extension), format_id)
    if not readings:
        typer.echo("no table of numbers found in these files (text files only)")
        raise typer.Exit(1)
    for number, item in enumerate(readings, 1):
        _echo_reading(number, item)
    if output is not None:
        if reading > len(readings):
            typer.echo(f"there are only {len(readings)} reading(s)", err=True)
            raise typer.Exit(2)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(dump_description(readings[reading - 1].description), encoding="utf-8")
        typer.echo(f"reading {reading} written to {output}")


@formats_app.command("test")
def formats_test(
    description: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    files: Annotated[list[Path], typer.Argument(help="Files, or a folder with --extension")],
    extension: Annotated[str | None, typer.Option(help="With a folder: e.g. .csv")] = None,
) -> None:
    """Try a format description on files: how many are read, why the others are not."""
    from breathlab.io.formats.infer import evaluate
    from breathlab.io.formats.library import FormatError, load_description

    try:
        loaded = load_description(description)
    except FormatError as exc:
        typer.echo(f"invalid description: {exc}", err=True)
        raise typer.Exit(2) from None
    result = evaluate(loaded, _files_of(files, extension))
    _echo_reading(1, result)
    raise typer.Exit(0 if result.fits == result.files else 1)


@formats_app.command("add")
def formats_add(
    description: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    replace: Annotated[bool, typer.Option("--replace", help="Replace a saved one")] = False,
) -> None:
    """Save a format description for reuse in other projects (user library)."""
    from breathlab.io.formats.library import (
        FormatError,
        load_description,
        save_description,
        user_dir,
    )

    try:
        target = save_description(load_description(description), user_dir(), replace=replace)
    except FormatError as exc:
        typer.echo(f"not saved: {exc}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"saved: {target}")


@pipeline_app.command("show")
def pipeline_show(
    config: ConfigArg,
    fmt: Annotated[str, typer.Option("--format", help="mermaid | text | json")] = "mermaid",
) -> None:
    """Print the pipeline graph (Mermaid by default); problems go to stderr."""
    from breathlab.pipeline import compile_pipeline, to_mermaid

    pipeline = compile_pipeline(_load_or_exit(config).config.pipeline)
    if fmt == "mermaid":
        typer.echo(to_mermaid(pipeline), nl=False)
    elif fmt in ("text", "json"):
        rows: list[dict[str, Any]] = []
        for node in pipeline.walk():
            rows.append(
                {
                    "id": node.id,
                    "step": node.step_name,
                    "stage": node.stage.value if node.stage else None,
                    "scope": node.scope.value if node.scope else None,
                    "inputs": {
                        name: [f"{e.source}.{e.output}" for e in edges]
                        for name, edges in node.inputs.items()
                    },
                    "nested_in_block": node not in pipeline.nodes,
                }
            )
        if fmt == "json":
            typer.echo(json.dumps(rows, indent=2))
        else:
            for row in rows:
                indent = "    " if row["nested_in_block"] else ""
                wired = ", ".join(f"{k} <- {'+'.join(v) or '-'}" for k, v in row["inputs"].items())
                typer.echo(
                    f"{indent}{row['id']:<16} {row['step']:<24} {row['stage'] or '?':<10} {wired}"
                )
    else:
        typer.echo("format must be mermaid, text or json", err=True)
        raise typer.Exit(2)
    _print_problems(pipeline.problems)
    if not pipeline.ok:
        raise typer.Exit(1)


@pipeline_app.command("steps")
def pipeline_steps(
    show_hidden: Annotated[
        bool, typer.Option("--all", help="Include hidden steps (test steps)")
    ] = False,
) -> None:
    """List the registered step types."""
    from breathlab.pipeline import all_steps
    from breathlab.pipeline.types import as_input

    steps = {n: c for n, c in all_steps().items() if show_hidden or not c.hidden}
    if not steps:
        typer.echo("no steps registered yet (demo steps: --all)")
        return
    for name, cls in steps.items():
        ins = ", ".join(f"{k}: {as_input(v).type.__name__}" for k, v in cls.inputs.items())
        outs = ", ".join(f"{k}: {v.__name__}" for k, v in cls.outputs.items())
        typer.echo(f"{name:<24} {cls.stage.value:<10} {cls.scope.value:<20} {cls.summary()}")
        typer.echo(f"{'':<24} in: {ins or '-'}   out: {outs or '-'}")
        if cls.designs is not None:
            designs = ", ".join(sorted(cls.designs))
            typer.echo(f"{'':<24} designs: {designs} (others: {cls.design_note})")


@app.command()
def ui(
    config: Annotated[Path | None, typer.Argument(help="Run config to open (optional)")] = None,
    port: Annotated[int, typer.Option(help="Local port")] = 8080,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not open a browser")] = False,
    native: Annotated[bool, typer.Option("--native", help="Own window (needs pywebview)")] = False,
    no_worker: Annotated[bool, typer.Option("--no-worker", help="Do not run queued jobs")] = False,
    stop_after_close: Annotated[
        float,
        typer.Option(
            min=0,
            help="Browser: end breathlab this many seconds after the last tab was closed "
            "(0 = never). Its jobs stop then, except the ones set to keep running.",
        ),
    ] = 60.0,
) -> None:
    """Start the local user interface (bound to 127.0.0.1, no login)."""
    from breathlab.ui.app import run_ui

    run_ui(
        config,
        port=port,
        show=not no_browser,
        native=native,
        worker=not no_worker,
        stop_after_close=stop_after_close,
    )


@app.command()
def results(
    run_dir: RunArg,
    grep: Annotated[str | None, typer.Option(help="Only tables whose title contains this")] = None,
    pdf: Annotated[bool, typer.Option("--pdf", help="Write the report as PDF")] = False,
) -> None:
    """Print the result tables of a finished run (aggregates only, from the report)."""
    import pandas as pd

    if pdf:
        from breathlab.report.pdf import PdfError, report_pdf

        try:
            typer.echo(f"PDF: {report_pdf(run_dir)}")
        except PdfError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from None
        return

    tables = sorted(run_dir.glob("shareable/*/tables/index.json"))
    if not tables:
        typer.echo("no report tables in this run (add a report.html step)", err=True)
        raise typer.Exit(1)
    from breathlab.report.summary import report_tables

    for path, entry in report_tables(run_dir, grep):
        frame = pd.read_csv(path)
        typer.echo(f"\n== {entry['title']}")
        typer.echo(frame.to_string(index=False, max_rows=40))


@app.command("extend")
def extend_command(
    run_dir: RunArg,
    models: Annotated[
        str | None,
        typer.Option("--models", help="Models to add, comma-separated (keys as listed without it)"),
    ] = None,
    epochs: Annotated[
        int | None, typer.Option(min=1, help="CNN: training epochs (default 300)")
    ] = None,
    queue: Annotated[bool, typer.Option("--queue", help="Submit as a job instead")] = False,
) -> None:
    """Add models to a finished analysis: a new run with the run's own settings and the
    models added, every other step from the cache (dev log R12). The report names them
    as added later, not pre-specified. Without --models: list what can be added."""
    from breathlab.config import config_from_resolved
    from breathlab.planning import extend
    from breathlab.runs import RunDir, source_of

    resolved = RunDir(run_dir).read_config()
    if not resolved:
        typer.echo("this folder has no config.yaml (not a run folder?)", err=True)
        raise typer.Exit(2)
    source, base = source_of(run_dir)
    if not models:
        for option in extend.options(resolved, base):
            typer.echo(
                f"{option.key:6} {option.label}" + (f"  ({option.reason})" if option.reason else "")
            )
        return
    try:
        out = extend.extend_run(
            run_dir, [m.strip() for m in models.split(",") if m.strip()], epochs=epochs
        )
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    except ConfigError as exc:
        _invalid_config(exc)
    loaded = config_from_resolved(out, base, source)
    if queue:
        from breathlab.jobs import JobQueue

        job = JobQueue(paths.jobs_db()).submit(
            name=loaded.config.name,
            project=loaded.config.project.name,
            user=getpass.getuser(),
            resolved_config=out,
            base_dir=base,
            config_source=source,
        )
        typer.echo(f"queued job {job}; start a worker with `breathlab worker`")
        return
    from breathlab.runner import execute_run

    outcome = execute_run(loaded)
    typer.echo(f"run folder: {outcome.run.path}")
    typer.echo(f"state: {outcome.state}")
    if outcome.state != "done":
        raise typer.Exit(1)


@app.command()
def rerun(
    run_dir: RunArg,
    against: Annotated[
        Path | None, typer.Option("--against", help="Compare with this run; run nothing")
    ] = None,
    queue: Annotated[bool, typer.Option("--queue", help="Submit as a job instead")] = False,
    cache: Annotated[
        bool, typer.Option("--cache", help="Allow cached steps (the check is then weaker)")
    ] = False,
) -> None:
    """Run a finished run's settings again and say whether the results are identical
    (exit 0 identical, 3 different, 1 the run failed)."""

    from breathlab import reproduce
    from breathlab.runs import reproduction

    if against is None:
        try:
            repeat = reproduce.repeat_config(run_dir, cache=cache)
        except FileNotFoundError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(2) from None
        except ConfigError as exc:
            _invalid_config(exc)
        loaded = repeat.loaded
        if queue:
            from breathlab.jobs import JobQueue

            job = JobQueue(paths.jobs_db()).submit(
                name=str(repeat.resolved.get("name") or run_dir.name),
                project=loaded.config.project.name,
                user=getpass.getuser(),
                resolved_config=repeat.resolved,
                base_dir=repeat.base_dir,
                config_source=repeat.source,
            )
            reproduce.record(run_dir, job)  # the Results page shows the answer (R9)
            typer.echo(
                f"queued job {job}; when done: breathlab rerun {run_dir} --against <new run> "
                "(or the run's page under Results)"
            )
            return
        from breathlab.runner import execute_run

        outcome = execute_run(loaded)
        if outcome.state != "done":
            typer.echo(f"the repeated run {outcome.state}: {outcome.run.path}", err=True)
            raise typer.Exit(1)
        against = outcome.run.path
        typer.echo(f"repeated run: {against}")
    result = reproduction(run_dir, against)
    tables = result["tables"]
    typer.echo(
        f"result tables: {len(tables['identical'])} identical, {len(tables['different'])} "
        f"different, {len(tables['only_original'])} only in the original, "
        f"{len(tables['only_again'])} only in the repetition"
    )
    for name in tables["different"][:20]:
        typer.echo(f"  different: {name}")
    typer.echo("input files: " + ("the same" if result["inputs_same"] else "DIFFERENT"))
    if result["breathlab"][0] != result["breathlab"][1]:
        typer.echo(f"breathlab: {result['breathlab'][0]} -> {result['breathlab'][1]}")
    for name, (old, new) in list(result["packages"].items())[:20]:
        typer.echo(f"package {name}: {old} -> {new}")
    if result["identical"]:
        typer.echo("identical")
        return
    typer.echo("NOT identical")
    raise typer.Exit(3)


@app.command()
def lock(
    config: ConfigArg,
    note: Annotated[str, typer.Option(help="Why / when the plan was locked")] = "",
) -> None:
    """Lock the analysis plan (optional pre-specification; a change adds a version)."""
    from breathlab.plan import lock_plan, plan_versions

    loaded = _load_or_exit(config)
    before = len(plan_versions(config))
    entry = lock_plan(config, loaded.resolved, note)
    state = "locked" if entry["version"] > before else "unchanged, still"
    typer.echo(f"plan {state} version {entry['version']} ({entry['locked_at']})")


@app.command()
def compare(run_a: RunArg, run_b: RunArg) -> None:
    """Show what differs between two runs: settings and key results (aggregates only)."""
    from breathlab.compare import compare_runs

    diff = compare_runs(run_a, run_b)
    typer.echo(f"A = {diff['runs'][0]}\nB = {diff['runs'][1]}\n\nsettings that differ:")
    for row in diff["settings"] or [{"key": "(none)", "a": "", "b": ""}]:
        typer.echo(f"  {row['key']}: {row['a']!r} -> {row['b']!r}")
    typer.echo("\nresults:")
    for row in diff["results"]:
        for side in ("a", "b"):
            r = row[side]
            if r is None or r["auc"] is None:
                text = "-"
            else:
                ci = "CI " + " to ".join("?" if v is None else f"{v:.3f}" for v in r["ci"])
                ci = "no interval" if r["ci"] == [None, None] else ci
                text = f"AUC {r['auc']:.3f} ({ci}), evidence: {r['evidence']}"
            typer.echo(f"  {row['contrast']} [{side.upper()}]: {text}")


def main() -> None:
    try:
        app()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        typer.echo("interrupted", err=True)
        sys.exit(130)
    except Exception as exc:
        report_exception(exc)
        sys.exit(1)


if __name__ == "__main__":
    main()


@size_app.command("auc")
def size_auc(
    auc: Annotated[float, typer.Option(help="Anticipated AUC (an assumption, 0.5-1)")],
    cases: Annotated[int | None, typer.Option(help="Persons with the condition")] = None,
    controls: Annotated[int | None, typer.Option(help="Persons without it")] = None,
    width: Annotated[
        float | None, typer.Option(help="Wanted half-width of the 95% interval, e.g. 0.1")
    ] = None,
    case_share: Annotated[float, typer.Option(help="Share of cases, with --width")] = 0.5,
) -> None:
    """Precision of the AUC (Hanley & McNeil 1982): the interval half-width for given
    numbers of persons, or the persons needed for a wanted half-width."""
    from breathlab.stats import samplesize as ss

    try:
        if width is not None:
            n1, n0 = ss.persons_for_width(auc, width, case_share)
            typer.echo(
                f"AUC {auc}: {n1} cases and {n0} controls give a 95% interval of at most "
                f"+-{width} (half-width {ss.auc_half_width(auc, n1, n0):.3f})"
            )
        elif cases is not None and controls is not None:
            typer.echo(
                f"AUC {auc} with {cases} cases and {controls} controls: standard error "
                f"{ss.auc_se(auc, cases, controls):.3f}, 95% interval +-"
                f"{ss.auc_half_width(auc, cases, controls):.3f}"
            )
        else:
            typer.echo("give --cases and --controls, or --width", err=True)
            raise typer.Exit(2)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None
    typer.echo(
        "Persons count, not measurements: repeated measurements of a person add little "
        "information. The AUC is your assumption (Hanley & McNeil 1982)."
    )


@config_app.command("migrate")
def config_migrate(
    config: Annotated[Path, typer.Argument(help="Project or run config (YAML) to rewrite")],
) -> None:
    """Rewrite a config of an older format version in the current one (a copy of the
    original is kept as <file>.bak; comments are not kept in the new file)."""
    import shutil

    from breathlab.config import dump_yaml
    from breathlab.config.loader import read_yaml
    from breathlab.config.migrate import SCHEMA_VERSION, migrate

    path = config.expanduser()
    try:
        raw = read_yaml(path)
        stated = raw.get("schema_version", 1)
        if stated == SCHEMA_VERSION:
            typer.echo(f"already current (format version {SCHEMA_VERSION}): nothing changed")
            return
        migrated = migrate(raw)  # refuses a newer or invalid version
    except ConfigError as exc:
        _invalid_config(exc)
    backup = path.with_name(path.name + ".bak")
    if backup.exists():
        typer.echo(f"{backup} exists already; move it away first", err=True)
        raise typer.Exit(2)
    shutil.copy2(path, backup)
    path.write_text(dump_yaml(migrated), encoding="utf-8")
    try:
        load_config(path)
    except ConfigError as exc:
        shutil.move(backup, path)  # leave the user's file as it was
        typer.echo("the migrated file does not load; the original is restored", err=True)
        _invalid_config(exc)
    typer.echo(
        f"format version {stated} -> {SCHEMA_VERSION}: {path} (original: {backup}; "
        "comments are only in the original)"
    )


@sensitivity_app.command("run")
def sensitivity_run(
    config: ConfigArg,
    queue: Annotated[
        bool, typer.Option("--queue", help="Submit the runs as jobs instead of running now.")
    ] = False,
) -> None:
    """Run the primary analysis and every variant of `sensitivity:`, then summarise."""
    from breathlab.config import config_from_resolved
    from breathlab.runner import compile_or_raise, execute_run
    from breathlab.sensitivity import (
        as_markdown,
        summarise,
        variant_configs,
        write_summary,
    )

    loaded = _load_or_exit(config)
    try:
        compile_or_raise(loaded)  # checks every variant too
    except ConfigError as exc:
        _invalid_config(exc)
    variants = variant_configs(loaded.resolved)
    if not variants:
        typer.echo("the config has no `sensitivity:` variants", err=True)
        raise typer.Exit(2)
    configs = [loaded.resolved, *variants]
    if queue:
        from breathlab.jobs import JobQueue

        jobs = JobQueue(paths.jobs_db())
        for resolved in configs:
            job_id = jobs.submit(
                name=str(resolved.get("name")),
                project=loaded.config.project.name,
                user=getpass.getuser(),
                resolved_config=resolved,
                base_dir=loaded.base_dir,
                config_source=loaded.source,
            )
            typer.echo(f"queued job {job_id}: {resolved.get('name')}")
        typer.echo("when they are done: breathlab sensitivity summary <primary run> <variant runs>")
        return
    runs = []
    for resolved in configs:
        outcome = execute_run(config_from_resolved(resolved, loaded.base_dir, loaded.source))
        typer.echo(
            f"{resolved.get('sensitivity_variant') or 'primary'}: {outcome.state} "
            f"({outcome.run.path})"
        )
        if outcome.state != "done":
            raise typer.Exit(1)
        runs.append(outcome.run.path)
    summary = summarise(runs[0], runs[1:])
    json_path, _ = write_summary(runs[0], summary)
    typer.echo(as_markdown(summary))
    typer.echo(f"summary: {json_path}")


@sensitivity_app.command("summary")
def sensitivity_summary(
    primary: RunArg,
    variants: Annotated[list[Path], typer.Argument(help="Run folders of the variants")],
) -> None:
    """Summarise finished runs: the primary run first, then its variants."""
    from breathlab.sensitivity import as_markdown, summarise, write_summary

    summary = summarise(primary, variants)
    json_path, _ = write_summary(primary, summary)
    typer.echo(as_markdown(summary))
    typer.echo(f"summary: {json_path}")


# --- figure styles (dev log M29) ---------------------------------------------------
@figures_app.command("list")
def figures_list(run_dir: RunArg) -> None:
    """The figures of a run, the styles made for it and the presets."""
    from breathlab.report.restyle import figures_of, not_redrawable, read_style, styles_of
    from breathlab.report.style import PRESETS

    figures = figures_of(run_dir)
    typer.echo(f"figures that can be drawn again: {len(figures)}")
    for item in figures:
        typer.echo(f"  {item.file}  ({item.draw}) {item.title}")
    missing = not_redrawable(run_dir, figures)
    if missing:
        typer.echo(f"figures without drawing data (cannot be drawn again): {len(missing)}")
        for file in missing:
            typer.echo(f"  {file}")
    styles = styles_of(run_dir)
    typer.echo(f"styles: {', '.join(styles) if styles else '-'}")
    for name in styles:
        meta = read_style(run_dir, name)
        chosen = {k: v for k, v in (meta.get("style") or {}).items() if v is not None}
        typer.echo(f"  {name}: {chosen} ({meta.get('created', '?')})")
    typer.echo("presets:")
    for name, preset in PRESETS.items():
        typer.echo(
            f"  {name}: {preset.font_size:g} pt, lines x{preset.line_width:g}, markers "
            f"x{preset.marker_size:g}, size x{preset.scale:g}, {preset.dpi} dpi, "
            f"{' + '.join(preset.formats)}"
        )


def _palette(value: str) -> str | list[str]:
    value = value.strip()
    if value in ("okabe_ito", "grey"):
        return value
    return [c.strip() for c in value.split(",") if c.strip()]


@figures_app.command("restyle")
def figures_restyle(
    run_dir: RunArg,
    name: Annotated[str, typer.Option("--name", help="Name of the style (its folder)")],
    from_file: Annotated[
        Path | None,
        typer.Option("--from", help="Style as YAML (the fields of 'figures:')", dir_okay=False),
    ] = None,
    preset: Annotated[str | None, typer.Option(help="report, paper, poster or slide")] = None,
    font_size: Annotated[float | None, typer.Option(help="Base type size in pt")] = None,
    line_width: Annotated[float | None, typer.Option(help="Factor on line widths")] = None,
    marker_size: Annotated[float | None, typer.Option(help="Factor on marker sizes")] = None,
    grid: Annotated[
        bool | None, typer.Option("--grid/--no-grid", help="Grid lines in every panel or none")
    ] = None,
    palette: Annotated[
        str | None, typer.Option(help="okabe_ito, grey or colours separated by commas")
    ] = None,
    scale: Annotated[float | None, typer.Option(help="Factor on the figure size")] = None,
    width_mm: Annotated[float | None, typer.Option(help="Width in mm")] = None,
    height_mm: Annotated[float | None, typer.Option(help="Height in mm")] = None,
    dpi: Annotated[int | None, typer.Option(help="Resolution of PNG files")] = None,
    formats: Annotated[
        list[str] | None,
        typer.Option("--format", help="png, svg or pdf (repeat for several)"),
    ] = None,
    report: Annotated[
        bool, typer.Option("--report", help="Also the report with these figures")
    ] = False,
    pdf: Annotated[bool, typer.Option("--pdf", help="Also the report as PDF")] = False,
) -> None:
    """Draw the figures of a finished run in a style, into <run>/figures/<name>/ (the run
    itself is not changed; a style of the same name is replaced)."""
    import yaml
    from pydantic import ValidationError

    from breathlab.report.restyle import RestyleError, restyle
    from breathlab.report.style import FigureStyle

    fields: dict[str, Any] = {}
    if from_file is not None:
        loaded = yaml.safe_load(from_file.read_text(encoding="utf-8")) or {}
        fields.update(loaded.get("figures", loaded) if isinstance(loaded, dict) else {})
    given = {
        "preset": preset,
        "font_size": font_size,
        "line_width": line_width,
        "marker_size": marker_size,
        "grid": grid,
        "palette": _palette(palette) if palette is not None else None,
        "scale": scale,
        "width_mm": width_mm,
        "height_mm": height_mm,
        "dpi": dpi,
        "formats": formats or None,
    }
    fields.update({k: v for k, v in given.items() if v is not None})
    try:
        style = FigureStyle(**fields)
    except ValidationError as exc:
        typer.echo("invalid style:", err=True)
        _print_problems(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise typer.Exit(2) from None
    try:
        out = restyle(run_dir, name, style, report=report, pdf=pdf)
    except RestyleError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"style {name}: {len(out.drawn)} figures in {out.folder}")
    if out.skipped:
        typer.echo(f"not drawn again (no drawing data): {', '.join(out.skipped)}")
    if report or pdf:
        typer.echo(f"report: {out.report}" if out.report else f"no report: {out.report_note}")
    if out.pdf is not None:
        typer.echo(f"PDF: {out.pdf}")
