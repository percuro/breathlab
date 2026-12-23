"""PDF report (dev log M25 C): made from the HTML report on request; synthetic data."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.report import pdf


def test_collapsible_parts_become_plain_blocks() -> None:
    html = "<details open><summary>Data check</summary><table></table></details>"
    out = pdf.printable(html)
    assert "<details" not in out and "<summary" not in out
    assert '<div class="details"><p class="summary"><b>Data check</b></p>' in out


def test_no_report_and_no_weasyprint_say_why(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(pdf.PdfError, match="no HTML report"):
        pdf.report_pdf(tmp_path)
    report = tmp_path / "shareable" / "report"
    report.mkdir(parents=True)
    (report / "report.html").write_text("<html><body>x</body></html>", encoding="utf-8")
    monkeypatch.setattr(pdf, "available", lambda: "WeasyPrint is not installed; x")
    result = CliRunner().invoke(app, ["results", str(tmp_path), "--pdf"])
    assert result.exit_code == 1 and "WeasyPrint is not installed" in result.output


@pytest.mark.skipif(pdf.available() is not None, reason="WeasyPrint / Pango not available")
def test_the_demo_report_as_pdf(tmp_path: Path) -> None:
    from breathlab.demo import make_demo
    from breathlab.runner import execute_run

    outcome = execute_run(make_demo(tmp_path / "demo"))
    assert outcome.state == "done"
    result = CliRunner().invoke(app, ["results", str(outcome.run.path), "--pdf"])
    assert result.exit_code == 0, result.output
    target = outcome.run.shareable / "report" / "report.pdf"
    data = target.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 50_000
    from weasyprint import HTML

    html = pdf.printable((target.with_name("report.html")).read_text(encoding="utf-8"))
    pages = HTML(string=html).render(stylesheets=[]).pages
    assert len(pages) > 5
