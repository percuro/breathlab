"""Build the measurement table: discover files, extract and resolve metadata.

Output (:class:`Measurements`): one row per included measurement file plus
provenance per field, an issues table and the list of all discovered files with
their status. Everything that names files or IDs is private; :meth:`summary`
returns counts only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.config.errors import Problem
from breathlab.config.models import RunConfig, SourceConfig
from breathlab.features import study_mask
from breathlab.io.files import FoundFile, HashCache, discover, sha256_json
from breathlab.io.formats.library import resolve_reader
from breathlab.io.readers import ReaderError
from breathlab.metadata.fields import Field, FieldValue, build_registry, normalise
from breathlab.metadata.issues import ISSUE_COLUMNS, Issue, issue
from breathlab.metadata.naming import NameRule
from breathlab.metadata.resolve import (
    format_id,
    precedence_for,
    resolve_field,
    template_fields,
)
from breathlab.metadata.shapes import top_shapes
from breathlab.metadata.tables import LabelTable, load_manual_fields, load_table
from breathlab.metadata.template import CompiledTemplate, TemplateError, compile_template

MEMBERSHIP_BASE = ["measurement_id", "subject_id", "question"]
FILE_COLUMNS = ["source", "file", "status", "reason", "layout"]
BASE_COLUMNS = ["measurement_id", "source", "reader", "file", "path", "size", "sha256", "layout"]


@dataclass
class Measurements:
    table: pd.DataFrame
    provenance: pd.DataFrame
    issues: pd.DataFrame
    files: pd.DataFrame
    # one row per (measurement, research question) whose label table lists it;
    # columns: measurement_id, subject_id, question, <labels of that question...>
    membership: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=MEMBERSHIP_BASE))
    table_stats: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def errors(self) -> pd.DataFrame:
        return self.issues[self.issues["severity"] == "error"]

    def summary(self) -> dict[str, Any]:
        """Counts only (shareable)."""
        files = self.files
        by_source: dict[str, Any] = {}
        for source, group in files.groupby("source", sort=True):
            included = group[group["status"] == "included"]
            by_source[str(source)] = {
                "files": len(group),
                "included": len(included),
                "excluded": int((group["status"] != "included").sum()),
                "by_layout": {
                    str(k): int(v)
                    for k, v in included["layout"].dropna().value_counts().sort_index().items()
                },
                "excluded_by_reason": {
                    str(k): int(v)
                    for k, v in group.loc[group["status"] != "included", "reason"]
                    .value_counts()
                    .items()
                },
            }
        issues = Counter(zip(self.issues["severity"], self.issues["kind"], strict=True))
        provenance: dict[str, int] = {}
        if not self.provenance.empty:
            counts = self.provenance.groupby(["field", "source"]).size().reset_index(name="n")
            for item in counts.itertuples(index=False):
                provenance[f"{item.field}<-{item.source}"] = int(item.n)  # type: ignore[arg-type]
        questions = {}
        for question, stats in sorted(self.table_stats.items()):
            members = self.membership[self.membership["question"] == question]
            questions[question] = {
                **stats,
                "member_measurements": len(members),
                "member_subjects": int(members["subject_id"].nunique()),
            }
        in_scope = set(self.membership["measurement_id"])
        return {
            "measurements": len(self.table),
            "questions": questions,
            "out_of_scope": (
                int((~self.table["measurement_id"].isin(in_scope)).sum()) if self.table_stats else 0
            ),
            # persons: study samples only (a QC sample's subject_id is not a person)
            "subjects": int(self.table.loc[study_mask(self.table), "subject_id"].nunique())
            if "subject_id" in self.table
            else 0,
            "sources": by_source,
            "issues": {f"{s}:{k}": n for (s, k), n in sorted(issues.items())},
            "field_sources": dict(sorted(provenance.items())),
            # how unrecognised file names are built (IDs masked: digits 9, letters a/A)
            "unmatched_name_shapes": {
                shape: count
                for shape, count in top_shapes(
                    self.files.loc[self.files["reason"] == "no layout matched", "file"]
                )
            },
        }


OUTSIDE = "outside the compared folders"


def compared_folders(config: RunConfig) -> dict[str, list[Path]] | None:
    """Folders of every cohort used in a contrast (``'<question>.<cohort>'`` -> folders),
    or None when the files cannot be limited: ``read: all``, no contrasts, or a compared
    cohort that is not defined by folders (then every file may belong to it)."""
    if config.read != "compared" or not config.contrasts:
        return None
    out: dict[str, list[Path]] = {}
    for contrast in config.contrasts:
        for ref in contrast.refs():
            question, _, cohort = ref.partition(".")
            spec = config.cohorts.get(question)
            rule = spec.rules.get(cohort) if spec is not None else None
            if rule is None or not rule.folders:
                return None
            out[ref] = [Path(f).expanduser().resolve() for f in rule.folders]
    return out


def _groups_of(path: Path, scope: dict[str, list[Path]]) -> frozenset[str]:
    resolved = path.resolve()
    return frozenset(
        ref for ref, folders in scope.items() if any(resolved.is_relative_to(f) for f in folders)
    )


def compile_layouts(
    source: SourceConfig, registry: dict[str, Field]
) -> list[CompiledTemplate | NameRule]:
    """The source's matchers: its ``names`` rule, else its layout templates."""
    if source.names is not None:
        return [NameRule.from_config(source.names)]
    patterns = {name: fld.pattern for name, fld in registry.items()}
    return [compile_template(t, patterns, ignore_case=source.ignore_case) for t in source.layouts]


def check_config(config: RunConfig) -> list[Problem]:
    """Static checks of the metadata sections (readers, templates, field names)."""
    problems: list[Problem] = []
    registry = build_registry(config.fields)
    for index, source in enumerate(config.sources):
        base = f"sources[{index}] (id={source.id})"
        reader = resolve_reader(source.reader, config)
        if reader is None:
            problems.append(Problem(f"{base}.reader", f"unknown reader '{source.reader}'"))
        patterns = {name: fld.pattern for name, fld in registry.items()}
        if not source.layouts and source.names is None:
            problems.append(
                Problem(
                    f"{base}.layouts",
                    "file names not set up yet - confirm the recognised IDs in the card 'Files'",
                    severity="warning",
                )
            )
        for li, layout in enumerate(source.layouts):
            try:
                compile_template(layout, patterns, ignore_case=source.ignore_case)
            except TemplateError as exc:
                problems.append(Problem(f"{base}.layouts[{li}]", str(exc)))
        for name in [*source.constants, *source.from_header]:
            if name not in registry:
                problems.append(
                    Problem(base, f"unknown field '{name}' (declare it under 'fields:')")
                )
        if reader is not None:
            missing = [f for f in source.from_header if f not in reader.header_fields]
            if missing:
                problems.append(
                    Problem(
                        f"{base}.from_header",
                        f"reader '{reader.name}' cannot provide {', '.join(missing)} "
                        f"(available: {', '.join(reader.header_fields)})",
                    )
                )
        if not source.root or not Path(source.root).is_dir():
            problems.append(Problem(f"{base}.root", "folder does not exist", severity="warning"))
    for index, table in enumerate(config.feature_tables):
        base = f"feature_tables[{index}] (id={table.id})"
        for name in table.constants:
            if name not in registry:
                problems.append(
                    Problem(base, f"unknown field '{name}' (declare it under 'fields:')")
                )
        if not Path(table.path).is_file():
            problems.append(Problem(f"{base}.path", "file does not exist", severity="warning"))
    for name in template_fields(config.measurement_id):
        if name not in registry:
            problems.append(Problem("measurement_id", f"unknown field '{name}'"))
    for name in config.resolve.precedence:
        if name != "default" and name not in registry:
            problems.append(Problem(f"resolve.precedence.{name}", "unknown field"))
    if config.samples.field not in registry:
        problems.append(Problem("samples.field", f"unknown field '{config.samples.field}'"))
    problems.extend(_check_tables_and_cohorts(config, registry))
    return problems


def _check_tables_and_cohorts(config: RunConfig, registry: dict[str, Field]) -> list[Problem]:
    from breathlab import paths

    problems: list[Problem] = []
    covariates = {f for t in config.tables for f in t.covariates}
    labels_by_question = {t.question: set(t.labels) for t in config.tables}
    for index, table in enumerate(config.tables):
        base = f"tables[{index}] (question={table.question})"
        if not Path(table.path).is_file():
            problems.append(Problem(f"{base}.path", "file does not exist", severity="warning"))
        for name in table.key:
            if name not in registry:
                problems.append(Problem(f"{base}.key", f"unknown field '{name}'"))
        if "subject_id" not in table.key:
            problems.append(
                Problem(f"{base}.key", "key without subject_id: rows cannot be tied to subjects")
            )
        for name in table.labels:
            if name in registry or name in covariates:
                problems.append(
                    Problem(
                        f"{base}.labels.{name}",
                        "a label must not reuse a measurement field or covariate name",
                    )
                )
        warning = paths.sync_warning(Path(table.path), "label table")
        if warning:
            problems.append(Problem(f"{base}.path", warning, severity="warning"))
    for kind in ("fields", "cohorts"):
        manual_path = getattr(config.manual, kind)
        if manual_path is not None:
            warning = paths.sync_warning(Path(manual_path), f"manual {kind} file")
            if warning:
                problems.append(Problem(f"manual.{kind}", warning, severity="warning"))

    known_cohorts: dict[str, set[str] | None] = {}
    for question, spec in config.cohorts.items():
        base = f"cohorts.{question}"
        if spec.members == "table" and question not in labels_by_question:
            problems.append(
                Problem(
                    base,
                    f"no label table for question '{question}' "
                    "(use 'members: all' for cohorts over all measurements)",
                )
            )
        if spec.members == "all" and question in labels_by_question:
            problems.append(
                Problem(base, "'members: all' would ignore the label table of this question")
            )
        usable = labels_by_question.get(question, set()) | covariates | set(registry)
        if spec.auto_from:
            if spec.auto_from not in usable:
                problems.append(Problem(f"{base}.auto_from", f"unknown field '{spec.auto_from}'"))
            known_cohorts[question] = None  # known only at run time
        else:
            known_cohorts[question] = set(spec.rules)
            for name, rule in spec.rules.items():
                if not rule.where and not rule.folders:
                    problems.append(
                        Problem(f"{base}.{name}", "cohort without folders or conditions")
                    )
                for folder in rule.folders:
                    if not Path(folder).is_dir():
                        problems.append(
                            Problem(
                                f"{base}.{name}.folders",
                                f"folder not found: {folder}",
                                severity="warning",
                            )
                        )
                for fld in rule.where:
                    if fld not in usable:
                        problems.append(Problem(f"{base}.{name}.where", f"unknown field '{fld}'"))
    for index, contrast in enumerate(config.contrasts):
        base = f"contrasts[{index}] (name={contrast.name})"
        for ref in contrast.refs():
            question, cohort = ref.split(".")
            if question not in known_cohorts:
                problems.append(Problem(base, f"'{ref}': no cohorts defined for '{question}'"))
                continue
            names = known_cohorts[question]
            if names is not None and cohort not in names:
                problems.append(
                    Problem(base, f"'{ref}': unknown cohort (known: {', '.join(sorted(names))})")
                )
        for fld in contrast.scope:
            if fld not in registry and fld not in covariates:
                problems.append(Problem(f"{base}.scope", f"unknown field '{fld}'"))
        if contrast.value is not None:
            questions = {r.partition(".")[0] for r in contrast.refs()}
            labels = set().union(*(labels_by_question.get(q, set()) for q in questions))
            if contrast.value not in set(registry) | covariates | labels:
                problems.append(Problem(f"{base}.value", f"unknown field '{contrast.value}'"))
        order = contrast.design_field()
        if order is not None and order not in registry and order not in covariates:
            key = "time" if contrast.design == "repeated" else "period"
            problems.append(
                Problem(
                    f"{base}.{key}",
                    f"unknown field '{order}' (the {contrast.design} design orders the "
                    f"occasions by it; set '{key}')",
                )
            )
    return problems


class _Collector:
    def __init__(self) -> None:
        self.issues: list[Issue] = []
        self.files: list[dict[str, Any]] = []
        self.rows: list[dict[str, Any]] = []
        self.provenance: list[dict[str, Any]] = []

    def issue(
        self, severity: str, kind: str, source: str, file: str | None, fld: str | None, msg: str
    ) -> None:
        self.issues.append(issue(severity, kind, source, file, fld, msg))


def folder_levels(relative: str) -> dict[str, str]:
    """``folder1``, ``folder2``, ... = the folders of a file below its source root."""
    return {f"folder{i + 1}": part for i, part in enumerate(Path(relative).parts[:-1])}


def _constant_value(value: Any, normalised_path: dict[str, Any], relative: str = "") -> Any:
    """Constants may refer to path fields (``modality: "ms_{polarity}"``) and to the
    folder levels below the source root (``sample_type: "{folder1}"``, dev log U9 B);
    a path field of the same name wins."""
    if isinstance(value, str) and "{" in value:
        filled = format_id(value, {**folder_levels(relative), **normalised_path})
        return filled or None
    return value


def build_measurements(
    config: RunConfig,
    *,
    hash_files: bool = True,
    hash_cache: HashCache | None = None,
    today: date | None = None,
    progress: Callable[[float, str | None], None] | None = None,
) -> Measurements:
    registry = build_registry(config.fields)
    precedence = config.resolve.precedence
    hashes = hash_cache or (HashCache() if hash_files else None)
    out = _Collector()

    tables: list[LabelTable] = []
    for table_cfg in config.tables:
        loaded, table_issues = load_table(table_cfg, registry, today)
        out.issues.extend(table_issues)
        if loaded is not None:
            tables.append(loaded)
    lookups = [(t, t.lookup()) for t in tables]
    manual_fields, manual_issues = load_manual_fields(config.manual)
    out.issues.extend(manual_issues)

    scope = compared_folders(config)
    groups: dict[str, frozenset[str]] = {}  # absolute path -> compared groups (scope only)
    sources = [(s, discover(Path(s.root), s.include, s.exclude)) for s in config.sources]  # type: ignore[arg-type]
    total = sum(len(f) for _, f in sources) or 1
    done = 0
    for source, found in sources:
        reader_cls = resolve_reader(source.reader, config)
        if reader_cls is None:
            out.issue("error", "config", source.id, None, None, f"unknown reader {source.reader}")
            continue
        reader = reader_cls(**source.reader_params)
        layouts = compile_layouts(source, registry)
        if not found:
            out.issue("warning", "no_files", source.id, None, None, "no files found")
        for file in found:
            if scope is not None:
                member_of = _groups_of(file.path, scope)
                if not member_of:
                    # not opened, not hashed: only counted (flow table)
                    out.files.append(
                        {
                            "source": source.id,
                            "file": file.relative,
                            "status": "excluded",
                            "reason": OUTSIDE,
                            "layout": None,
                        }
                    )
                    done += 1
                    if progress is not None:
                        progress(done / total, None)
                    continue
                groups[str(file.path)] = member_of
            _process_file(
                config,
                source,
                file,
                reader,
                layouts,
                registry,
                precedence,
                hashes,
                out,
                today,
                lookups,
                manual_fields.get((source.id, file.relative), []),
            )
            done += 1
            if progress is not None:
                progress(done / total, None)

    for table_cfg in config.feature_tables:
        _process_feature_table(
            config,
            table_cfg,
            registry,
            precedence,
            hashes,
            out,
            today,
            lookups,
            manual_fields,
            scope,
            groups,
        )

    table = pd.DataFrame(out.rows)
    files = pd.DataFrame(out.files, columns=FILE_COLUMNS)
    files["layout"] = files["layout"].astype("Int64")
    if not table.empty:
        _handle_duplicates(config, table, files, out, groups)
        kept_rows = set(table.loc[table["_keep"], "_row"])
        table = table[table["_keep"]].drop(columns=["_keep", "_size_measure", "_row"])
        table = table.reset_index(drop=True)
        field_cols = [c for c in registry if c in table.columns]
        extra = [c for c in table.columns if c not in BASE_COLUMNS and c not in field_cols]
        table = table[BASE_COLUMNS + field_cols + extra]
        prov = pd.DataFrame(out.provenance)
        prov = prov[prov["_row"].isin(kept_rows)].drop(columns="_row").reset_index(drop=True)
    else:
        table = pd.DataFrame(columns=BASE_COLUMNS)
        prov = pd.DataFrame(columns=["measurement_id", "field", "source", "detail"])
    membership, table_stats = _membership(table, tables, out)
    issues = pd.DataFrame(out.issues, columns=ISSUE_COLUMNS)
    m = Measurements(
        table=table,
        provenance=prov,
        issues=issues,
        files=files,
        membership=membership,
        table_stats=table_stats,
    )
    # sample roles (dev log M19 A): every caller - run, import, preview - sees them
    from breathlab.metadata.samples import add_sample_roles

    return add_sample_roles(m, config.samples, config.fields)[0]


TABLE_READER = "table"  # 'reader' of measurements that are rows of a feature table
SAMPLE_COLUMN = "table_sample"  # their sample name inside the table


@dataclass(frozen=True)
class _TableSource:
    """What ``_process_file`` needs from a source, for the samples of a feature table."""

    id: str
    constants: dict[str, Any]
    from_header: tuple[str, ...] = ()
    subject_scope: str = "global"


class _NoHeader:
    name = TABLE_READER

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        return {}, []


@dataclass(frozen=True)
class _SampleName:
    """Reads the fields of one sample from its name: with the name rule, or the whole
    name as the person ID."""

    sample: str
    rule: NameRule | None

    def match(self, _relative: str) -> dict[str, str] | None:
        if self.rule is None:
            return {"subject_id": self.sample}
        return self.rule.match(f"{self.sample}.sample")  # the rule cuts a file extension


def _process_feature_table(
    config: RunConfig,
    table_cfg: Any,
    registry: dict[str, Field],
    precedence: Mapping[str, Sequence[str]],
    hashes: HashCache | None,
    out: _Collector,
    today: date | None,
    lookups: list[tuple[LabelTable, dict[tuple[Any, ...], dict[str, Any]]]],
    manual_fields: Mapping[tuple[str, str], list[tuple[str, str]]],
    scope: dict[str, list[Path]] | None,
    groups: dict[str, frozenset[str]],
) -> None:
    """Every sample of a feature table becomes a measurement row, resolved like a file
    (name rule, constants, label tables, manual fields, required fields)."""
    from breathlab.metadata.feature_tables import FeatureTableError, read_feature_table

    sid, path = table_cfg.id, Path(table_cfg.path)
    try:
        loaded = read_feature_table(table_cfg)
        stat = path.stat()
    except (FeatureTableError, OSError) as exc:
        out.issue("error", "unreadable", sid, path.name, None, str(exc))
        return
    if scope is not None:  # read: compared - the table counts for the folder it lies in
        member_of = _groups_of(path, scope)
        if not member_of:
            out.files.extend(
                {
                    "source": sid,
                    "file": f"{path.name}#{sample}",
                    "status": "excluded",
                    "reason": OUTSIDE,
                    "layout": None,
                }
                for sample in loaded.values.index
            )
            return
        groups[str(path)] = member_of
    found = FoundFile(path, path.name, stat.st_size, stat.st_mtime_ns)
    file_digest = hashes.sha256(found) if hashes is not None else None
    source = _TableSource(sid, dict(table_cfg.constants))
    rule = NameRule.from_config(table_cfg.names) if table_cfg.names is not None else None
    reader = _NoHeader()
    for sample, values in loaded.values.iterrows():
        name = f"{path.name}#{sample}"
        before = len(out.rows)
        _process_file(
            config,
            source,  # type: ignore[arg-type]
            FoundFile(path, name, stat.st_size, stat.st_mtime_ns),
            reader,
            [_SampleName(str(sample), rule)],  # type: ignore[list-item]
            registry,
            precedence,
            None,  # the digest of a row is set below
            out,
            today,
            lookups,
            manual_fields.get((sid, name), []),
        )
        if len(out.rows) > before:
            row = out.rows[-1]
            row[SAMPLE_COLUMN] = str(sample)
            row["_size_measure"] = int(values.notna().sum())
            if file_digest is not None:  # the file plus this row's values
                cells = [None if pd.isna(v) else float(v) for v in values]
                row["sha256"] = sha256_json([file_digest, cells])


def _membership(
    table: pd.DataFrame, tables: list[LabelTable], out: _Collector
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Inner join of the measurements with each question's table on its key fields."""
    frames = []
    stats: dict[str, dict[str, int]] = {}
    for label_table in tables:
        keys = label_table.key_fields
        labels = list(label_table.config.labels)
        rows = label_table.frame
        stats[label_table.question] = {"table_rows": len(rows), "matched_rows": 0}
        if table.empty or any(k not in table.columns for k in keys):
            matched = pd.DataFrame(columns=[*MEMBERSHIP_BASE, *labels])
            used: set[int] = set()
        else:
            left = table[["measurement_id", "subject_id", *[k for k in keys if k != "subject_id"]]]
            joined = left.merge(rows[[*keys, *labels, "_row"]], on=keys, how="inner")
            used = set(joined["_row"])
            joined.insert(2, "question", label_table.question)
            matched = joined[[*MEMBERSHIP_BASE, *labels]]
        stats[label_table.question]["matched_rows"] = len(used)
        name = label_table.config.path.name
        for row_number in rows.loc[~rows["_row"].isin(used), "_row"]:
            out.issue(
                "info",
                "table_row_unmatched",
                f"table:{label_table.question}",
                f"{name}:row {row_number}",
                None,
                "no measurement with this key",
            )
        frames.append(matched)
    if not frames:
        return pd.DataFrame(columns=MEMBERSHIP_BASE), stats
    membership = pd.concat(frames, ignore_index=True)
    if tables:
        outside = table.loc[~table["measurement_id"].isin(membership["measurement_id"])]
        for row in outside.itertuples():
            out.issue(
                "info",
                "out_of_scope",
                str(row.source),
                str(row.file),
                None,
                "subject is in no label table",
            )
    return membership, stats


def _process_file(
    config: RunConfig,
    source: SourceConfig,
    file: FoundFile,
    reader: Any,
    layouts: list[CompiledTemplate | NameRule],
    registry: dict[str, Field],
    precedence: Mapping[str, Sequence[str]],
    hashes: HashCache | None,
    out: _Collector,
    today: date | None,
    lookups: list[tuple[LabelTable, dict[tuple[Any, ...], dict[str, Any]]]],
    manual: list[tuple[str, str]],
) -> None:
    sid, rel = source.id, file.relative

    def exclude(reason: str, layout: int | None = None) -> None:
        out.files.append(
            {"source": sid, "file": rel, "status": "excluded", "reason": reason, "layout": layout}
        )

    matched: dict[str, str] | None = None
    layout_index = None
    for index, layout in enumerate(layouts):
        matched = layout.match(rel)
        if matched is not None:
            layout_index = index
            break
    if matched is None:
        out.issue("warning", "unmatched", sid, rel, None, "no layout matched the file path")
        exclude("no layout matched")
        return
    if layout_index:
        out.issue(
            "info", "fallback_layout", sid, rel, None, f"matched fallback layout {layout_index}"
        )

    candidates: dict[str, list[FieldValue]] = {}
    normalised_path: dict[str, Any] = {}
    for name, raw in matched.items():
        n = normalise(registry[name], raw, today)
        if n.issue:
            out.issue("warning", n.issue_kind or "invalid", sid, rel, name, f"from path: {n.issue}")
        if n.value is not None:
            normalised_path[name] = n.value
            candidates.setdefault(name, []).append(
                FieldValue(n.value, "path", raw, n.date_only, f"layout {layout_index}")
            )

    header: dict[str, Any] = {}
    if source.from_header or config.resolve.duplicates == "keep_latest":
        try:
            header, warnings = reader.read_header(file.path)
        except ReaderError as exc:
            severity = "error" if config.resolve.unreadable == "error" else "warning"
            out.issue(severity, "unreadable", sid, rel, None, str(exc))
            exclude("unreadable", layout_index)
            return
        for warning in warnings:
            out.issue("warning", "reader", sid, rel, None, warning)
    for name in source.from_header:
        n = normalise(registry[name], header.get(name), today)
        if n.issue:
            out.issue(
                "warning", n.issue_kind or "invalid", sid, rel, name, f"from header: {n.issue}"
            )
        if n.value is not None:
            candidates.setdefault(name, []).append(
                FieldValue(n.value, "header", header.get(name), n.date_only, reader.name)
            )

    for name, value in source.constants.items():
        n = normalise(registry[name], _constant_value(value, normalised_path, rel), today)
        if n.value is not None:
            candidates.setdefault(name, []).append(FieldValue(n.value, "constant", value))

    for name, fld in registry.items():
        if fld.default is not None:
            n = normalise(fld, fld.default, today)
            if n.value is not None:
                candidates.setdefault(name, []).append(FieldValue(n.value, "default", fld.default))

    for name, value in manual:
        fld = registry.get(name, Field(name))
        n = normalise(fld, value, today)
        if n.issue:
            out.issue("error", n.issue_kind or "invalid", sid, rel, name, f"manual: {n.issue}")
        elif n.value is not None:
            candidates.setdefault(name, []).append(
                FieldValue(n.value, "manual", value, n.date_only)
            )

    # covariates from the label tables: look rows up with the key resolved so far
    for label_table, lookup in lookups:
        key = []
        for key_field in label_table.key_fields:
            chosen, _ = resolve_field(
                candidates.get(key_field, []), precedence_for(key_field, precedence)
            )
            key.append(chosen.value if chosen else None)
        record = lookup.get(tuple(key))
        if record is None:
            continue
        for name in label_table.config.covariates:
            value = record.get(name)
            if value is not None and not (isinstance(value, float) and pd.isna(value)):
                candidates.setdefault(name, []).append(
                    FieldValue(value, "table", value, detail=label_table.question)
                )

    values: dict[str, Any] = {}
    provenance: list[dict[str, Any]] = []
    for name, cands in candidates.items():
        chosen, disagree = resolve_field(cands, precedence_for(name, precedence))
        if chosen is None:
            continue
        values[name] = chosen.value
        provenance.append({"field": name, "source": chosen.source, "detail": chosen.detail})
        for other in disagree:
            severity = "error" if config.resolve.on_conflict == "error" else "warning"
            out.issue(
                severity,
                "conflict",
                sid,
                rel,
                name,
                f"{other.source}{':' + other.detail if other.source == 'table' else ''} "
                f"disagrees with {chosen.source}"
                f"{':' + chosen.detail if chosen.source == 'table' else ''} (kept {chosen.source})",
            )

    if source.subject_scope == "folder" and values.get("subject_id") is not None:
        folder = rel.rsplit("/", 1)[0] if "/" in rel else ""
        if folder:
            values["subject_id"] = f"{folder}/{values['subject_id']}"
    missing = [n for n, f in registry.items() if f.required and values.get(n) is None]
    if missing:
        for name in missing:
            out.issue("error", "missing_required", sid, rel, name, "required field has no value")
        exclude("missing required field", layout_index)
        return

    sha = hashes.sha256(file) if hashes is not None else None
    measurement_id = format_id(config.measurement_id, values)
    out.files.append(
        {"source": sid, "file": rel, "status": "included", "reason": None, "layout": layout_index}
    )
    size_measure = header.get("n_spectra") or header.get("n_rows") or file.size
    row_number = len(out.rows)
    out.rows.append(
        {
            "measurement_id": measurement_id,
            "source": sid,
            "reader": reader.name,
            "file": rel,
            "path": str(file.path),
            "size": file.size,
            "sha256": sha,
            "layout": layout_index,
            **values,
            "_keep": True,
            "_size_measure": size_measure,
            "_row": row_number,
        }
    )
    out.provenance.extend(
        {"measurement_id": measurement_id, **p, "_row": row_number} for p in provenance
    )


def _handle_duplicates(
    config: RunConfig,
    table: pd.DataFrame,
    files: pd.DataFrame,
    out: _Collector,
    groups: Mapping[str, frozenset[str]] | None = None,
) -> None:
    """Files sharing a measurement_id. Several compared groups -> always an error (the
    same measurement on both sides). Byte-identical copies -> one is kept. Otherwise
    ``resolve.duplicates``: error, or keep the latest acquisition."""
    duplicated = table[table["measurement_id"].duplicated(keep=False)]
    if duplicated.empty:
        return
    action = config.resolve.duplicates
    groups = groups or {}
    for _mid, group in duplicated.groupby("measurement_id", sort=False):
        member_sets = {groups.get(str(p), frozenset()) for p in group["path"]}
        if len(member_sets) > 1:
            for row in group.itertuples():
                out.issue(
                    "error",
                    "duplicate_across_groups",
                    str(row.source),
                    str(row.file),
                    "measurement_id",
                    f"the same measurement lies in {len(member_sets)} compared groups",
                )
            continue
        digests = {d for d in group["sha256"] if isinstance(d, str) and d}
        # NEW: byte-identical copies carry no extra information; counting both would
        # duplicate one measurement (pseudo-replication), so one copy is kept whatever
        # `duplicates` says; every dropped copy is listed (identical_copy, STARD flow).
        all_identical = len(digests) == 1 and group["sha256"].notna().all()
        if action == "error" and not all_identical:
            for row in group.itertuples():
                out.issue(
                    "error",
                    "duplicate_id",
                    str(row.source),
                    str(row.file),
                    "measurement_id",
                    f"{len(group)} files share this measurement_id",
                )
            continue
        acquired = group.get("acquired_at")
        order_key = (
            acquired.map(lambda v: v if isinstance(v, datetime) else datetime.min)
            if acquired is not None
            else pd.Series(datetime.min, index=group.index)
        )
        ordered = group.assign(_order=order_key).sort_values(["_order", "file"])
        keep_index = ordered.index[-1]
        kept = ordered.loc[keep_index]
        for index, item in ordered.iterrows():
            if index == keep_index:
                continue
            table.loc[index, "_keep"] = False
            digest = item.get("sha256")
            identical = isinstance(digest, str) and bool(digest) and digest == kept.get("sha256")
            mask = (files["source"] == item["source"]) & (files["file"] == item["file"])
            files.loc[mask, ["status", "reason"]] = [
                "excluded",
                "identical copy of another file"
                if identical
                else "superseded by a later acquisition",
            ]
            out.issue(
                "info",
                "identical_copy" if identical else "superseded",
                str(item["source"]),
                str(item["file"]),
                "measurement_id",
                "byte-identical to the kept file"
                if identical
                else "a later acquisition with the same measurement_id was kept",
            )
            if (
                not identical
                and item["_size_measure"] >= config.resolve.review_ratio * kept["_size_measure"]
            ):
                out.issue(
                    "warning",
                    "review",
                    str(item["source"]),
                    str(item["file"]),
                    "measurement_id",
                    "dropped acquisition is about as long as the kept one (two full runs?)",
                )
