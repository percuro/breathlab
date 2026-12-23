"""Ingest steps: measurement table (metadata) and signal reading."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.config.models import RunConfig, SamplesConfig
from breathlab.features import STUDY
from breathlab.io.files import discover, sha256_file, sha256_json
from breathlab.io.formats.library import resolve_reader
from breathlab.io.readers import ReaderError
from breathlab.io.signals import SignalSet, signal_cache_path, write_parquet_atomic
from breathlab.metadata.measurements import Measurements, build_measurements
from breathlab.metadata.samples import role_counts
from breathlab.metadata.split import SplitError, apply_split
from breathlab.pipeline.executor import atomic_write_json
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Step, StepContext
from breathlab.pipeline.types import Labels, MeasurementTable, Scope, SignalStore, Stage

# A continued job (jobs/execute.py) sets the date of the job it continues: the ingest key
# then stays the same after midnight and the finished steps come from the cache. Safe
# because 'plausible: [.., today]' is monotone (a date that was not in the future then is
# not now) and a changed file list changes the key anyway (dev log M12).
KEY_DATE_ENV = "BREATHLAB_KEY_DATE"


def key_date(config: RunConfig) -> str:
    """The date the ingest key uses: the run's own setting (a run derived from a
    finished one, dev log R12), the job's being continued, else today."""
    return config.output.key_date or os.environ.get(KEY_DATE_ENV) or date.today().isoformat()


@contextmanager
def fixed_key_date(config: RunConfig) -> Iterator[str]:
    """One date for a whole run: the manifest records it at the start and the ingest key
    reads it when the step runs, which can be after midnight. A run derived from this
    one takes the recorded date (dev log R12) and has to meet the key that was used."""
    found = key_date(config)
    before = os.environ.get(KEY_DATE_ENV)
    os.environ[KEY_DATE_ENV] = found
    try:
        yield found
    finally:
        if before is None:
            os.environ.pop(KEY_DATE_ENV, None)
        else:
            os.environ[KEY_DATE_ENV] = before


class MetadataError(Exception):
    """Metadata problems that stop a run (message holds counts only)."""


def _config(ctx: StepContext) -> RunConfig:
    if not isinstance(ctx.config, RunConfig):
        raise RuntimeError("ingest steps need the run config in the step context")
    return ctx.config


def write_measurement_outputs(
    m: Measurements, private: Path | None, shareable: Path | None
) -> None:
    if private is not None:
        private.mkdir(parents=True, exist_ok=True)
        m.table.to_csv(private / "measurements.csv", index=False)
        m.issues.to_csv(private / "issues.csv", index=False)
        m.files.to_csv(private / "files.csv", index=False)
        m.provenance.to_csv(private / "provenance.csv", index=False)
        m.membership.to_csv(private / "membership.csv", index=False)
    if shareable is not None:
        atomic_write_json(shareable / "summary.json", m.summary())


@register_step("ingest.measurements")
class IngestMeasurements(Step):
    """Find measurement files and build the measurement table from the metadata config."""

    data_handling = True
    stage = Stage.INGEST
    scope = Scope.PER_SAMPLE
    outputs = {"measurements": MeasurementTable}
    version = "1"

    def cache_salt(self, ctx: StepContext) -> str:
        config = _config(ctx)
        listing = []
        for source in config.sources:
            reader = resolve_reader(source.reader, config)
            files = discover(Path(source.root), source.include, source.exclude)  # type: ignore[arg-type]
            listing.append(
                {
                    "source": source.id,
                    "reader": f"{source.reader}:{reader.version if reader else '?'}",
                    "files": [(f.relative, f.size, f.mtime_ns) for f in files],
                }
            )
        from breathlab.metadata.measurements import compared_folders

        for table in config.feature_tables:
            path = Path(table.path)
            stat = path.stat() if path.is_file() else None
            listing.append(
                {"table": table.id, "file": [stat.st_size, stat.st_mtime_ns] if stat else None}
            )
        scope = compared_folders(config)
        material = {
            "listing": listing,
            "metadata": config.model_dump(
                mode="json",
                include={
                    "fields",
                    "sources",
                    "feature_tables",
                    "resolve",
                    "measurement_id",
                    "read",
                    "split",
                },
            ),
            # which files are read depends on the compared folders (read: compared)
            "scope": {k: sorted(map(str, v)) for k, v in scope.items()} if scope else None,
            # 'plausible: [.., today]' depends on the date
            "today": key_date(config),
        }
        # the roles only (qc_material is report text); the default keeps older cache keys
        roles = config.samples.model_dump(mode="json", exclude={"qc_material"})
        if roles != SamplesConfig().model_dump(mode="json", exclude={"qc_material"}):
            material["samples"] = roles
        return sha256_json(material)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        config = _config(ctx)
        if not config.sources and not config.feature_tables:
            raise MetadataError("no 'sources' or 'feature_tables' configured")
        m = build_measurements(config, progress=lambda f, msg: ctx.progress(f, msg))
        roles = role_counts(m.table)
        if any(role != STUDY for role in roles):
            ctx.log.info(
                "sample roles: %s",
                ", ".join(f"{role} {count}" for role, count in roles.items()),
            )
            if ctx.shareable_dir is not None:
                atomic_write_json(ctx.shareable_dir / "sample_roles.json", roles)
        if config.split is not None:  # before anything looks at several measurements
            try:
                m, counts = apply_split(m, config.split, config.fields)
            except SplitError as exc:
                raise MetadataError(str(exc)) from None
            ctx.log.info(
                "split (%s part used): development %d measurements / %d persons, validation "
                "%d / %d, undecided %d, persons in both parts %d (%s)",
                counts["part"],
                counts["develop_measurements"],
                counts["develop_persons"],
                counts["validate_measurements"],
                counts["validate_persons"],
                counts["undecided_measurements"],
                counts["persons_in_both"],
                counts["mixed"],
            )
            if ctx.shareable_dir is not None:
                atomic_write_json(ctx.shareable_dir / "split.json", counts)
        write_measurement_outputs(m, ctx.workdir, ctx.shareable_dir)
        tables = {t.id: Path(t.path) for t in config.feature_tables}
        for row in m.table.itertuples():
            if row.source not in tables:  # a table is one input, not one per sample
                ctx.register_input(Path(str(row.path)), str(row.sha256))
        for path in tables.values():
            if path.is_file():
                ctx.register_input(path, sha256_file(path))
        summary = m.summary()
        ctx.log.info(
            "measurements: %d included from %d files (%d subjects)",
            summary["measurements"],
            len(m.files),
            summary["subjects"],
        )
        for key, count in summary["issues"].items():
            ctx.log.info("  issues %s: %d", key, count)
        if len(m.errors):
            kinds = m.errors["kind"].value_counts().to_dict()
            raise MetadataError(
                "metadata errors: "
                + ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items()))
                + " (details in private/nodes/<step>/issues.csv)"
            )
        if m.table.empty:
            raise MetadataError("no measurement left after metadata extraction")
        return {"measurements": m}


@register_step("ingest.signals")
class IngestSignals(Step):
    """Read the signal of every measurement (cached per file content and reader settings)."""

    data_handling = True
    stage = Stage.INGEST
    scope = Scope.PER_SAMPLE
    inputs = {"measurements": MeasurementTable}
    outputs = {"signals": SignalStore}
    cacheable = False  # the per-file parquet cache does the work; see SignalSet.load
    version = "2"  # 2: SignalSet.kind holds the signal kind, not the reader name

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        config = _config(ctx)
        m: Measurements = inputs["measurements"]
        readers = {}
        for source in config.sources:
            reader_cls = resolve_reader(source.reader, config)
            if reader_cls is not None:
                readers[source.id] = reader_cls(**source.reader_params)
        files: dict[str, Path] = {}
        kinds: dict[str, str] = {}
        headers: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []
        n_cached = n_failed = 0
        total = len(m.table) or 1
        for i, row in enumerate(m.table.itertuples()):
            mid = str(row.measurement_id)
            if str(row.source) not in readers:  # a sample of a feature table: no signal
                continue
            reader = readers[str(row.source)]
            target = signal_cache_path(str(row.sha256), reader)
            header: dict[str, Any] = {}
            if target.is_file():
                n_cached += 1
                header_file = target.with_suffix(".header.json")
                if header_file.is_file():
                    header = json.loads(header_file.read_text(encoding="utf-8"))
            else:
                try:
                    result = reader.read(Path(str(row.path)))
                except ReaderError as exc:
                    n_failed += 1
                    ctx.private(f"cannot read {row.file}: {exc}")
                    warnings.append({"measurement_id": mid, "warning": f"unreadable: {exc}"})
                    continue
                write_parquet_atomic(result.signal, target)
                header = {k: v for k, v in result.header.items() if not isinstance(v, list)}
                atomic_write_json(target.with_suffix(".header.json"), header)
                warnings += [{"measurement_id": mid, "warning": w} for w in result.warnings]
            files[mid] = target
            kinds[mid] = reader.kind
            headers.append({"measurement_id": mid, **header})
            ctx.progress((i + 1) / total, None)
        ctx.log.info(
            "signals: %d read (%d from cache), %d unreadable", len(files), n_cached, n_failed
        )
        if warnings:
            ctx.log.info("  reader warnings: %d (details in the private log)", len(warnings))
            for item in warnings:
                ctx.private(f"{item['measurement_id']}: {item['warning']}")
        if n_failed:
            raise ReaderError(f"{n_failed} file(s) could not be read (details in the private log)")
        header_frame = (
            pd.DataFrame(headers).set_index("measurement_id") if headers else pd.DataFrame()
        )
        return {"signals": SignalSet(kinds, files, header_frame, warnings)}


def write_cohort_outputs(cohorts: Any, private: Path | None, shareable: Path | None) -> None:
    if private is not None:
        private.mkdir(parents=True, exist_ok=True)
        cohorts.assignments.to_csv(private / "cohort_assignments.csv", index=False)
        cohorts.issues.to_csv(private / "cohort_issues.csv", index=False)
        for name, frame in cohorts.contrasts.items():
            frame.to_csv(private / f"contrast_{name}.csv", index=False)
    if shareable is not None:
        atomic_write_json(shareable / "cohorts.json", cohorts.summary())


@register_step("cohort.assign")
class AssignCohorts(Step):
    """Assign cohorts per research question and build the contrasts (case = 1, control = 0)."""

    data_handling = True
    stage = Stage.INGEST
    scope = Scope.PER_SAMPLE  # creates the labels; uses no outcome model
    inputs = {"measurements": MeasurementTable}
    outputs = {"cohorts": Labels}
    version = "1"

    def cache_salt(self, ctx: StepContext) -> str:
        config = _config(ctx)
        material = config.model_dump(
            mode="json", include={"cohorts", "contrasts", "unassigned", "fields"}
        )
        manual = config.manual.cohorts
        if manual is not None and Path(manual).is_file():
            material["manual"] = sha256_file(Path(manual))
        return sha256_json(material)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        from breathlab.cohort import CohortError, assign_cohorts
        from breathlab.cohort.assign import contrast_text

        config = _config(ctx)
        cohorts = assign_cohorts(inputs["measurements"], config)
        write_cohort_outputs(cohorts, ctx.workdir, ctx.shareable_dir)
        summary = cohorts.summary()
        for question, info in summary["questions"].items():
            sizes = ", ".join(f"{c} {v['measurements']}" for c, v in info["cohorts"].items())
            ctx.log.info("question %s: %s", question, sizes or "no cohorts")
        for name, info in summary["contrasts"].items():
            ctx.log.info(
                "contrast %s (%s, %s, %s): %s",
                name,
                info["role"],
                info["outcome"],
                info["design"],
                contrast_text(info),
            )
        if len(cohorts.errors):
            # comparison-level problems name only the comparison (no IDs): shareable log
            errors = cohorts.errors
            for row in errors[
                errors["source"].astype(str).str.startswith("contrast:")
            ].itertuples():
                ctx.log.error("contrast %s: %s", str(row.source)[9:], row.message)
            kinds = cohorts.errors["kind"].value_counts().to_dict()
            raise CohortError(
                "cohort errors: "
                + ", ".join(f"{k} x{v}" for k, v in sorted(kinds.items()))
                + " (details in private/nodes/<step>/cohort_issues.csv)"
            )
        return {"cohorts": cohorts}
