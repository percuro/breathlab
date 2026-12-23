"""Self-contained HTML report (no network, no sample IDs): pipeline, data flow,
every result table with its notes and citations, figures, TRIPOD+AI item map."""

from __future__ import annotations

import base64
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from jinja2 import Environment
from markupsafe import Markup, escape
from pydantic import Field

import breathlab
from breathlab.i18n import translate
from breathlab.pipeline.executor import atomic_write_json
from breathlab.pipeline.graph import compile_pipeline
from breathlab.pipeline.mermaid import to_mermaid
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Step, StepContext, StepParams
from breathlab.pipeline.types import (
    Figure,
    Input,
    Labels,
    MeasurementTable,
    Report,
    Scope,
    Stage,
    StatTable,
)
from breathlab.references import cite
from breathlab.report.explain import EXPLAIN
from breathlab.report.methods import bibtex, citations, methods_text, tripod_rows
from breathlab.report.pdf import PRINT_CSS
from breathlab.report.summary import build_summary, render
from breathlab.results import FigureRef, Table
from breathlab.runs import RunDir

PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "pymzml", "joblib")

TEMPLATE = (resources.files("breathlab.report") / "template.html").read_text(encoding="utf-8")


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def frame_html(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return ""
    return frame.to_html(
        index=False, escape=True, na_rep="-", float_format=lambda v: f"{v:.4g}", border=0
    )


def _stages(config: Any, pipeline: Any) -> tuple[list[tuple[str, list[dict[str, Any]]]], str]:
    by_stage: dict[str, list[dict[str, Any]]] = {}
    configs = {s.id: s for s in config.pipeline.steps}
    for node in pipeline.nodes:
        params = configs[node.id].params if node.id in configs else {}
        by_stage.setdefault(node.stage.value if node.stage else "?", []).append(
            {
                "id": node.id,
                "type": node.step_name,
                "params": ", ".join(f"{k}={_fmt(v)}" for k, v in params.items()),
                "descriptive": node.scope is not None and node.scope.value == "descriptive",
                "children": [f"{c.id}: {c.step_name}" for c in node.children],
            }
        )
    order = [s.value for s in Stage]
    stages = [(s, by_stage[s]) for s in order if s in by_stage]
    return stages, to_mermaid(pipeline)


def _stard(cohorts: Any) -> str:
    stard = getattr(cohorts, "stard", None)
    if not stard:
        return ""
    rows = [("files found", stard.get("files_found"))]
    rows += [(f"excluded: {k}", v) for k, v in stard.get("files_excluded", {}).items()]
    rows += [("measurements", stard.get("measurements")), ("subjects", stard.get("subjects"))]
    if "out_of_scope" in stard:
        rows.append(("out of scope (in no label table)", stard["out_of_scope"]))
    rows += [
        (f"reference samples: {role}", n) for role, n in stard.get("reference_samples", {}).items()
    ]
    for question, status in stard.get("questions", {}).items():
        rows += [(f"question {question}: {k}", v) for k, v in status.items()]
    for name, c in stard.get("contrasts", {}).items():
        if c.get("outcome", "binary") == "binary":
            rows.append(
                (
                    f"contrast {name}: case / control (subjects)",
                    f"{c['case']} / {c['control']} ({c['subjects']})",
                )
            )
        else:
            rows.append(
                (
                    f"contrast {name}: measurements (subjects)",
                    f"{c['measurements']} ({c['subjects']})",
                )
            )
    return frame_html(pd.DataFrame(rows, columns=["step", "count"]))


def _design(cohorts: Any) -> str:
    """Outcome and design of every comparison (dev log M15 part C); counts only."""
    from breathlab.report.design import design_rows

    if cohorts is None or not getattr(cohorts, "contrasts", None):
        return ""
    return frame_html(pd.DataFrame(design_rows(cohorts.summary())))


def _balance(cohorts: Any, measurements: Any) -> str:
    """Balance of every comparison over the technical fields (M16 part D)."""
    from breathlab.config.models import within_person
    from breathlab.stats.balance import TECHNICAL_FIELDS, balance_note, balance_rows

    table = getattr(measurements, "table", None)
    if cohorts is None or table is None or not getattr(cohorts, "contrasts", None):
        return ""
    rows, notes = [], set()
    for name, frame in cohorts.contrasts.items():
        definition = cohorts.definitions[name]
        if definition.outcome == "continuous":
            continue
        within = within_person(definition.design)
        found = balance_rows(frame, table, list(TECHNICAL_FIELDS), within)
        rows += [{"comparison": name, **r} for r in found]
        if found:
            notes.add(balance_note(found, within))
    if not rows:
        return ""
    return frame_html(pd.DataFrame(rows)) + "".join(
        f'<p class="notes">{escape(n)}</p>' for n in sorted(notes)
    )


def _sentence(sentence: Any, lang: str) -> str:
    """One ``(template, params)`` sentence of the summary in ``lang`` (M25 H)."""
    if lang == "en":
        return render(sentence)
    template, params = sentence
    return translate(template, lang, **params)


def _floors(summary: dict[str, Any], lang: str = "en") -> list[dict[str, Any]]:
    """Floors 1-2 of every comparison as text in ``lang`` for the template."""
    out = []
    for entry in summary["comparisons"]:
        evidence = entry["evidence"]
        out.append(
            {
                "title": f"{entry['case']} vs {entry['control']}",
                "model": entry["model"],
                "headline": [_sentence(s, lang) for s in entry["headline"]],
                "status": evidence["status"],
                "status_label": _sentence(evidence["label"], lang),
                "warnings": [_sentence(s, lang) for s in evidence["warnings"]],
                "icons": [
                    {**row, "sentence": _sentence(row["sentence"], lang)} for row in entry["icons"]
                ],
                "health": Markup(_health_html(entry)),
            }
        )
    return out


def _health_html(entry: dict[str, Any]) -> str:
    """Data check of one comparison (descriptive): separation per property, persons per
    device, measurements per month."""
    health = entry.get("health")
    if not health:
        return ""
    case, control = entry["case"], entry["control"]
    parts = []
    if health["separation"]:
        rows = [(k, f"{v:.2f}") for k, v in health["separation"].items()]
        parts.append(frame_html(pd.DataFrame(rows, columns=["property", "separation"])))
    for key, unit in (("devices", "persons"), ("months", "measurements")):
        if health[key]:
            frame = pd.DataFrame(health[key]).rename(
                columns={
                    "value": key[:-1],
                    "case": f"{case} ({unit})",
                    "control": f"{control} ({unit})",
                }
            )
            parts.append(frame_html(frame))
    return "".join(parts)


def render_report(
    ctx: StepContext,
    pipeline: Any,
    tables: list[Any],
    figures: list[Any],
    cohorts: Any,
    summary: dict[str, Any],
    manifest: dict[str, Any],
    methods: list[str],
    references: list[str],
    measurements: Any = None,
    lang: str = "en",
) -> str:
    def tr_(text: str, /, **values: Any) -> str:
        return translate(text, lang, **values)

    items: list[dict[str, Any]] = []
    for index, table in enumerate(tables):
        if isinstance(table, Table):
            items.append(
                {
                    "kind": "table",
                    "title": table.title,
                    "html": frame_html(table.frame),
                    "notes": table.notes,
                    "citations": list(table.citations),
                    "key": table.key,
                }
            )
        elif isinstance(table, pd.DataFrame):
            items.append(
                {
                    "kind": "table",
                    "title": f"Table {index + 1}",
                    "html": frame_html(table),
                    "notes": "",
                    "citations": [],
                    "key": "",
                }
            )
    for figure in figures:
        if isinstance(figure, FigureRef) and Path(figure.path).is_file():
            file = Path(figure.path)
            png = base64.b64encode(file.read_bytes()).decode()
            what = EXPLAIN.get(f"{figure.facts.get('kind')}_figure")
            items.append(
                {
                    "kind": "figure",
                    "title": figure.title,
                    "png": png,
                    # node/file: a figure style exchanges it (report/restyle.py, M29)
                    "file": f"{file.parent.name}/{file.name}",
                    "notes": f"{tr_(what.what)} {tr_(what.how)}" if what else "",
                    "citations": [what.source] if what else [],
                    "key": figure.key,
                }
            )
    node_order = [s.id for s in ctx.config.pipeline.steps] if ctx.config is not None else []
    rank = {k: i for i, k in enumerate(node_order)}
    items.sort(key=lambda i: (rank.get(i["key"], len(rank)), 0 if i["kind"] == "table" else 1))
    stages, mermaid = _stages(ctx.config, pipeline) if pipeline is not None else ([], "")
    packages = manifest.get("packages") or {}
    versions = [(name, packages.get(name, "-")) for name in PACKAGES]
    tripod = pd.DataFrame(tripod_rows(pipeline, summary, manifest)) if pipeline else None
    config = ctx.config
    env = Environment(autoescape=True)
    return env.from_string(TEMPLATE).render(
        title=tr_("breathlab report: {name}", name=config.name if config else "run"),
        lang=lang,
        t=tr_,
        project=config.project.name if config else "-",
        synthetic=bool(config and config.project.synthetic),
        print_css=Markup(PRINT_CSS),
        run=manifest.get("run", "-"),
        created=datetime.now().strftime("%Y-%m-%d %H:%M"),
        version=breathlab.__version__,
        seed=config.seed if config else "-",
        stages=stages,
        mermaid=mermaid,
        stard=Markup(_stard(cohorts)),
        design=Markup(_design(cohorts)),
        balance=Markup(_balance(cohorts, measurements)),
        comparisons=_floors(summary, lang),
        plan=summary.get("plan"),
        evidence_help=tr_(EXPLAIN["evidence"].what),
        separation_help=tr_(EXPLAIN["separation"].what),
        items=[{**i, "html": Markup(i.get("html", ""))} for i in items],
        tripod=Markup(frame_html(tripod)) if tripod is not None else "",
        methods=methods,
        references=references,
        software=Markup(frame_html(pd.DataFrame(versions, columns=["package", "version"]))),
    )


def export_tables(tables: list[Any], folder: Path) -> None:
    """Every result table as CSV plus an index (title, notes) for `breathlab results`."""
    import re

    folder.mkdir(parents=True, exist_ok=True)
    index = []
    for number, table in enumerate(t for t in tables if isinstance(t, Table)):
        if table.frame is None or table.frame.empty:
            continue
        slug = re.sub(r"[^a-z0-9]+", "_", table.title.lower()).strip("_")[:60]
        name = f"{number:02d}_{slug}.csv"
        table.frame.to_csv(folder / name, index=False)
        index.append({"file": name, "title": table.title, "notes": table.notes})
    atomic_write_json(folder / "index.json", index)


class ReportParams(StepParams):
    language: Literal["en", "de"] = Field(
        "en",
        description="Language of the report's sentences and headings; step tables, the "
        "methods draft and the references stay English (dev log M25 H)",
    )


@register_step("report.html")
class HtmlReport(Step):
    """Self-contained HTML report of all result tables and figures (aggregates only)."""

    data_handling = True
    stage = Stage.REPORT
    scope = Scope.POST_HOC
    inputs = {
        "tables": Input(StatTable, many=True),
        "figures": Input(Figure, many=True),
        "cohorts": Input(Labels, optional=True),
        "measurements": Input(MeasurementTable, optional=True),  # data health
    }
    outputs = {"report": Report}
    outcomes = frozenset({"binary", "multiclass", "continuous"})  # reads tables only
    cacheable = False
    Params = ReportParams

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        tables = [t for t in inputs["tables"] if t is not None]
        figures = [f for f in inputs["figures"] if f is not None]
        root = ctx.shareable_dir.parent if ctx.shareable_dir is not None else None
        run = RunDir(root.parent) if root is not None else None
        manifest = run.read_manifest() if run else {}
        plan = manifest.get("plan")
        summary = build_summary(
            tables,
            figures,
            ctx.config,
            inputs.get("cohorts"),
            root,
            inputs.get("measurements"),
            plan,
        )
        pipeline = compile_pipeline(ctx.config.pipeline) if ctx.config is not None else None
        methods, references = [], []
        if pipeline is not None:  # draft methods text and references for the authors
            methods = methods_text(pipeline, summary, manifest, ctx.config)
            # the tables' citations name what was chosen per step (e.g. Holm instead of BH)
            chosen = [c for t in tables if isinstance(t, Table) for c in t.citations]
            references = citations(pipeline, (*chosen, cite("collins2024")))
        document = render_report(
            ctx,
            pipeline,
            tables,
            figures,
            inputs.get("cohorts"),
            summary,
            manifest,
            methods,
            references,
            inputs.get("measurements"),
            self.params.language,  # type: ignore[attr-defined]
        )
        path = None
        if ctx.shareable_dir is not None:
            path = ctx.shareable_dir / "report.html"
            path.write_text(document, encoding="utf-8")
            if pipeline is not None:
                (ctx.shareable_dir / "methods.md").write_text(
                    "# Methods (draft)\n\n" + "\n\n".join(methods) + "\n", encoding="utf-8"
                )
                (ctx.shareable_dir / "references.bib").write_text(
                    bibtex(references), encoding="utf-8"
                )
            atomic_write_json(ctx.shareable_dir / "results.json", summary)
            export_tables(inputs["tables"], ctx.shareable_dir / "tables")
            ctx.log.info("report written: %s", path)
        return {"report": {"path": str(path) if path else None}}
