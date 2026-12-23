"""Feature tables in the guided path (dev log U11 B3): a table of ready features of
many samples (CSV / XLSX / mzTab-M) instead of one file per measurement.

The pure helpers (no NiceGUI) find the table files of a folder, propose a reading and
preview it as counts; ``table_form`` / ``table_summary`` render the Files card of a
table project (NiceGUI imported there only, so the helpers stay importable by the
pure journey logic). The preview names features and columns, never samples.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from breathlab.config.models import FeatureTableConfig
from breathlab.i18n import tr

TABLE_SUFFIXES = (".csv", ".tsv", ".xlsx", ".xlsm", ".mztab")
TABLE_ID = "features"
_LIMIT = 200


def table_files(folder: Path, limit: int = _LIMIT) -> list[Path]:
    """Table files in ``folder`` and below (hidden folders skipped), sorted."""
    found: list[Path] = []
    for path in sorted(Path(folder).rglob("*")):
        if any(part.startswith(".") for part in path.relative_to(folder).parts):
            continue
        if path.is_file() and path.suffix.lower() in TABLE_SUFFIXES:
            found.append(path)
            if len(found) >= limit:
                break
    return found


def is_plain(path: Path) -> bool:
    """CSV / XLSX (orientation and ID column are asked); mzTab-M has a fixed layout."""
    return Path(path).suffix.lower() != ".mztab"


def entry(
    path: Path,
    orientation: str = "rows",
    id_column: str | None = None,
    sheet: str | int | None = None,
) -> dict[str, Any]:
    """The ``feature_tables`` entry of one table (only what differs from the defaults,
    plus the ID column once the user has confirmed it)."""
    out: dict[str, Any] = {"id": TABLE_ID, "path": str(path)}
    if not is_plain(path):
        return out
    if orientation != "rows":
        out["orientation"] = orientation
    if id_column is not None:
        out["sample_id" if orientation == "rows" else "feature_id"] = id_column
    if sheet not in (None, 0, "0"):
        out["sheet"] = sheet
    return out


def confirmed(raw_entry: dict[str, Any] | None) -> bool:
    """The reading was saved once by the user (the ID column is written explicitly)."""
    if not raw_entry or not raw_entry.get("path"):
        return False
    if not is_plain(Path(raw_entry["path"])):
        return True
    return bool(raw_entry.get("sample_id") or raw_entry.get("feature_id"))


def sheets_of(path: Path) -> list[str]:
    """Sheet names of an XLSX file (empty for other files or when unreadable)."""
    if Path(path).suffix.lower() not in (".xlsx", ".xlsm"):
        return []
    try:
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True)
        try:
            return list(book.sheetnames)
        finally:
            book.close()
    except Exception:  # any unreadable workbook: no sheet choice
        return []


def columns_of(raw_entry: dict[str, Any]) -> list[str]:
    """Column names of a CSV / XLSX table (header row), empty when unreadable."""
    from breathlab.metadata.tables import read_raw

    if not is_plain(Path(raw_entry["path"])):
        return []
    try:
        cfg = FeatureTableConfig.model_validate({**raw_entry, "id": TABLE_ID})
        return [str(c).strip() for c in read_raw(cfg).columns]
    except Exception:  # shown as "cannot read" by the preview
        return []


def preview(raw_entry: dict[str, Any]) -> dict[str, Any]:
    """How the table is read, as counts: samples, features, the first feature names,
    missing cells; or the reason it cannot be read (counts and roles only)."""
    from breathlab.metadata.feature_tables import FeatureTableError, read_feature_table

    try:
        cfg = FeatureTableConfig.model_validate({**raw_entry, "id": TABLE_ID})
        table = read_feature_table(cfg)
    except FeatureTableError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # invalid settings or unreadable file
        return {"error": type(exc).__name__}
    values = table.values
    return {
        "samples": int(values.shape[0]),
        "features": int(values.shape[1]),
        "examples": [str(c) for c in values.columns[:5]],
        "missing": int(values.isna().sum().sum()),
    }


# --- views ------------------------------------------------------------------------------
def _current(state: Any) -> dict[str, Any] | None:
    tables = state.raw.get("feature_tables") or []
    return dict(tables[0]) if tables and isinstance(tables[0], dict) else None


def table_summary(ctx: Any) -> None:
    """One line on the Files card: how the table is read, or that it awaits a check."""
    from nicegui import ui

    from breathlab.ui import theme

    current = _current(ctx.state)
    if current is None:
        return
    name = Path(current["path"]).name
    if not confirmed(current):
        ui.label(
            tr(
                "Table {name}: not confirmed yet - please check once how it is read.",
                name=name,
            )
        ).classes("bl-help")
        return
    found = preview(current)
    if "error" in found:
        theme.status_line(
            tr("Table {name} cannot be read: {error}", name=name, error=found["error"]),
            "negative",
        )
        return
    ui.label(
        tr(
            "Table {name}: {samples} samples x {features} features",
            name=name,
            samples=found["samples"],
            features=found["features"],
        )
    )


def table_form(ctx: Any, after_change: Any) -> None:
    """Which table, how it is laid out, which column names the samples (or features)."""
    from nicegui import ui

    from breathlab.ui import theme

    state = ctx.state
    current = _current(state) or {}
    if not current.get("path"):
        return
    folder = Path(current["path"]).parent
    files = table_files(folder) or [Path(current["path"])]
    work: dict[str, Any] = {
        "path": str(current["path"]),
        "orientation": current.get("orientation", "rows"),
        "sheet": current.get("sheet", 0),
        "id": current.get("sample_id") or current.get("feature_id"),
    }

    def draft() -> dict[str, Any]:
        return entry(Path(work["path"]), work["orientation"], work["id"], work["sheet"])

    @ui.refreshable
    def body() -> None:
        path = Path(work["path"])
        ui.select(
            {str(p): str(p.relative_to(folder)) for p in files},
            value=work["path"],
            label=tr("Table file"),
            on_change=lambda e: choose(path=e.value, id=None, sheet=0),
        ).classes("w-full").mark("table-file")
        if not is_plain(path):
            ui.label(
                tr("mzTab-M: samples and features are read from the file's own layout.")
            ).classes("bl-help")
        else:
            sheets = sheets_of(path)
            if len(sheets) > 1:
                ui.select(
                    sheets,
                    value=work["sheet"] if work["sheet"] in sheets else sheets[0],
                    label=tr("Sheet"),
                    on_change=lambda e: choose(sheet=e.value, id=None),
                ).classes("w-60").mark("table-sheet")
            ui.label(tr("What is one row of the table?")).classes("bl-label")
            theme.segmented(
                {"rows": tr("One sample per row"), "columns": tr("One feature per row")},
                work["orientation"],
                lambda e: choose(orientation=e.value, id=None),
                label=tr("What is one row of the table?"),
            ).mark("table-orientation")
            columns = columns_of(draft())
            if columns:
                label = (
                    tr("Column with the sample name")
                    if work["orientation"] == "rows"
                    else tr("Column with the feature name")
                )
                ui.select(
                    columns,
                    value=work["id"] if work["id"] in columns else columns[0],
                    label=label,
                    on_change=lambda e: choose(id=e.value),
                ).classes("w-72").mark("table-id")
        found = preview(draft())
        if "error" in found:
            theme.status_line(
                tr("Cannot read the table: {error}", error=found["error"]), "negative"
            )
        else:
            ui.label(
                tr(
                    "{samples} samples x {features} features, e.g. {examples}",
                    samples=found["samples"],
                    features=found["features"],
                    examples=", ".join(found["examples"]),
                )
            ).mark("table-preview")
            if found["missing"]:
                ui.label(
                    tr(
                        "{n} empty cell(s): see 'Missing values' under Additional analyses",
                        n=found["missing"],
                    )
                ).classes("bl-help")
            ui.label(
                tr(
                    "Each sample name is taken as the person ID. Groups come from a label "
                    "table (card Comparison)."
                )
            ).classes("bl-help")
        with theme.footer():
            theme.action(
                tr("Use this reading"),
                save,
                kind="primary",
                icon="check",
            ).mark("table-save").set_enabled("error" not in found)

    def choose(**changes: Any) -> None:
        work.update(changes)
        body.refresh()

    def save() -> None:
        chosen = dict(work)
        if is_plain(Path(chosen["path"])) and chosen["id"] is None:
            columns = columns_of(draft())
            chosen["id"] = columns[0] if columns else None
            work["id"] = chosen["id"]
        new = entry(Path(chosen["path"]), chosen["orientation"], chosen["id"], chosen["sheet"])
        state.set_value("feature_tables", [new])
        state.save()
        ui.notify(tr("Saved."), type="positive")
        if after_change is not None:
            after_change()

    with theme.card(tr("Feature table")):
        body()
