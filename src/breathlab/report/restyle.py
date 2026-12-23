"""Draw a finished run's figures again in another style (dev log M29).

A style goes into its own folder, ``<run>/figures/<style>/<node>/<file>.<format>``,
with ``style.json``; ``shareable/``, the manifest and the RO-Crate stay as they are.
Optionally the report with the figures of this style (``figures/<style>/report.html``,
and a PDF of it). Nothing is computed again: the figures are drawn from the drawing
data their steps stored (``report/figdata.py``)."""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from breathlab.report import figdata
from breathlab.report.style import FigureStyle, check_style_name

STYLES = "figures"  # in the run folder
STYLE_FILE = "style.json"
# an embedded figure of the report (report/template.html), ``data-figure`` names its file
_IMG = re.compile(
    r'(<img\b[^>]*?\bdata-figure="(?P<file>[^"]+)"[^>]*?\bsrc=")'
    r"data:image/png;base64,[A-Za-z0-9+/=]*(\")"
)


class RestyleError(ValueError):
    """A style cannot be made (bad name, no figures that can be drawn again)."""


def figures_of(run: Path) -> list[figdata.Stored]:
    """The figures of a run that can be drawn again, in the order of their files."""
    found = []
    for meta in sorted(Path(run).glob(f"private/nodes/*/{figdata.FOLDER}/*/{figdata.META}")):
        item = figdata.stored(meta.parent)
        if item is not None:
            found.append(item)
    return sorted(found, key=lambda i: i.file)


def not_redrawable(run: Path, figures: list[figdata.Stored] | None = None) -> list[str]:
    """PNG figures in ``shareable/`` without drawing data (runs and cache entries from
    before M29, plugins that draw on their own)."""
    known = {i.file for i in (figures if figures is not None else figures_of(run))}
    shareable = Path(run) / "shareable"
    return sorted(
        f"{p.parent.name}/{p.name}"
        for p in shareable.glob("*/*.png")
        if f"{p.parent.name}/{p.name}" not in known
    )


def styles_of(run: Path) -> list[str]:
    """The names of the styles made for a run."""
    return sorted(p.parent.name for p in Path(run).glob(f"{STYLES}/*/{STYLE_FILE}"))


def style_dir(run: Path, name: str) -> Path:
    return Path(run) / STYLES / check_style_name(name)


def read_style(run: Path, name: str) -> dict[str, Any]:
    return json.loads((style_dir(run, name) / STYLE_FILE).read_text(encoding="utf-8"))


@dataclass
class Restyled:
    folder: Path
    drawn: list[str] = field(default_factory=list)  # files relative to shareable/
    skipped: list[str] = field(default_factory=list)  # figures without drawing data
    report: Path | None = None
    report_note: str = ""
    pdf: Path | None = None


def restyle(
    run: Path,
    name: str,
    style: FigureStyle,
    *,
    report: bool = False,
    pdf: bool = False,
) -> Restyled:
    """Draw every figure of ``run`` that has drawing data in ``style`` into the style
    folder ``name`` (made again if it exists)."""
    from breathlab import __version__

    run = Path(run)
    try:
        folder = style_dir(run, name)
    except ValueError as exc:
        raise RestyleError(str(exc)) from None
    figures = figures_of(run)
    skipped = not_redrawable(run, figures)
    if not figures:
        raise RestyleError(
            "this run has no figures that can be drawn again (made before breathlab "
            "stored drawing data, or no figures at all): run the analysis again"
        )
    look = style.look()
    work = Path(tempfile.mkdtemp(dir=_ensure(run / STYLES), prefix=f".{name}."))
    try:
        records = []
        for item in figures:
            target = work / item.file
            target.parent.mkdir(parents=True, exist_ok=True)
            item.draw_to(target, look)
            records.append({"file": item.file, "kind": item.draw, "sha256": item.sha256()})
        meta = {
            "style": style.model_dump(mode="json"),
            "breathlab": __version__,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "figures": records,
            "not_redrawn": skipped,
        }
        (work / STYLE_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")
        if folder.exists():
            if not (folder / STYLE_FILE).is_file():
                raise RestyleError(f"{folder} exists and is not a style folder")
            shutil.rmtree(folder)
        work.rename(folder)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    out = Restyled(folder, [r["file"] for r in records], skipped)
    if report or pdf:
        out.report, out.report_note = styled_report(run, folder)
        if pdf and out.report is not None:
            from breathlab.report.pdf import PdfError, report_pdf

            try:
                out.pdf = report_pdf(run, report=out.report)
            except PdfError as exc:
                out.report_note += f"; no PDF: {exc}"
    return out


def _ensure(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def styled_report(run: Path, folder: Path) -> tuple[Path | None, str]:
    """The run's report with the figures of the style folder (the PNGs exchanged);
    None and the reason when there is no report or it was made before M29."""
    reports = sorted(Path(run).glob("shareable/*/report.html"))
    if not reports:
        return None, "this run has no HTML report"
    html = reports[0].read_text(encoding="utf-8")
    exchanged = 0

    def swap(match: re.Match[str]) -> str:
        nonlocal exchanged
        png = folder / match.group("file")
        if not png.is_file() or png.suffix != ".png":
            return match.group(0)
        exchanged += 1
        data = base64.b64encode(png.read_bytes()).decode()
        return f"{match.group(1)}data:image/png;base64,{data}{match.group(3)}"

    html = _IMG.sub(swap, html)
    if not exchanged:
        return None, "the report was made before figures could be exchanged: run it again"
    target = folder / "report.html"
    target.write_text(html, encoding="utf-8")
    return target, f"{exchanged} figures exchanged"


def preview(run: Path, file: str, style: FigureStyle) -> bytes:
    """One figure drawn in ``style`` as PNG bytes (nothing is saved in the run)."""
    item = next((i for i in figures_of(run) if i.file == file), None)
    if item is None:
        raise RestyleError(f"no drawing data for {file}")
    look = style.look().for_preview()
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "preview.png"
        item.draw_to(target, look)
        return target.read_bytes()


def zip_style(run: Path, name: str) -> bytes:
    """The style folder as a ZIP archive (for a download)."""
    folder = style_dir(run, name)
    if not (folder / STYLE_FILE).is_file():
        raise RestyleError(f"no style {name!r} in this run")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, f"{name}/{path.relative_to(folder).as_posix()}")
    return buffer.getvalue()
