"""PDF of the HTML report (dev log M25 C): WeasyPrint sets the report with its print
styles; made on request. WeasyPrint is the optional extra ``breathlab[pdf]`` and needs the
Pango library of the system."""

from __future__ import annotations

from pathlib import Path

INSTALL = "install the extra for PDF reports: uv sync --extra pdf (or pip install 'breathlab[pdf]')"


# print styles (also embedded in the HTML report, so printing from a browser looks the same)
PRINT_CSS = """@page {
  size: A4; margin: 14mm 12mm;
  @bottom-right { content: counter(page) " / " counter(pages); font-size: 8pt; color: #666; }
}
@media print {
  body { font-size: 9.5pt; max-width: none; padding: 0; }
  table { display: table; font-size: 7.5pt; width: auto; max-width: 100%; }
  th, td { white-space: normal; overflow-wrap: anywhere; padding: 2px 4px; }
  .stages { flex-wrap: wrap; overflow: visible; }
  img, .stage, .icons { break-inside: avoid; }
  .headline { break-inside: auto !important; }  /* reports embedding an older rule */
  h2, h3 { break-after: avoid; }
}"""


class PdfError(Exception):
    """No PDF could be made (no report, WeasyPrint or Pango missing)."""


def available() -> str | None:
    """None when PDFs can be made, else the reason (plain words)."""
    try:
        import weasyprint  # noqa: F401
    except ImportError:
        return f"WeasyPrint is not installed; {INSTALL}"
    except OSError as exc:  # the system library (Pango) is missing
        return f"WeasyPrint cannot load a system library ({exc}); install Pango"
    return None


def printable(html: str) -> str:
    """The report with its collapsible parts as plain blocks: WeasyPrint does not break
    a ``<details>`` across pages, so a large one left the page before it empty."""
    import re

    html = re.sub(r"<details\b[^>]*>", '<div class="details">', html)
    html = html.replace("</details>", "</div>")
    html = re.sub(r"<summary\b[^>]*>", '<p class="summary"><b>', html)
    return html.replace("</summary>", "</b></p>")


def report_pdf(run_dir: Path, report: Path | None = None) -> Path:
    """Write ``report.pdf`` next to the run's (first) ``report.html`` - or next to
    ``report``, e.g. the report of a figure style - and return it."""
    reports = (
        [report] if report is not None else sorted(Path(run_dir).glob("shareable/*/report.html"))
    )
    if not reports:
        raise PdfError("this run has no HTML report (add a report.html step)")
    problem = available()
    if problem:
        raise PdfError(problem)
    from weasyprint import CSS, HTML

    target = reports[0].with_name("report.pdf")
    # the report embeds its figures; nothing is fetched (base_url: the report's folder);
    # the print styles are added for reports written before they were embedded
    HTML(
        string=printable(reports[0].read_text(encoding="utf-8")), base_url=str(reports[0].parent)
    ).write_pdf(str(target), stylesheets=[CSS(string=PRINT_CSS)])
    return target
