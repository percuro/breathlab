"""Report language (dev log M25 H): sentences and headings in German, step tables in
English; the guided path writes the UI language. Synthetic data only."""

from __future__ import annotations

from pathlib import Path

from breathlab import i18n
from breathlab.demo import make_demo
from breathlab.planning.analysis import set_analysis
from breathlab.planning.project import ProjectState
from breathlab.runner import execute_run


def test_a_german_report(tmp_path: Path) -> None:
    project = make_demo(tmp_path / "demo")
    state = ProjectState(project)
    state.set_step_params("report", {"language": "de"})
    state.save()
    outcome = execute_run(project)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    html = (outcome.run.shareable / "report" / "report.html").read_text(encoding="utf-8")
    assert '<html lang="de">' in html
    assert "breathlab-Bericht: demo" in html
    assert "Synthetische Demodaten von breathlab" in html
    assert "<h2>Literatur</h2>" in html and "<h2>Software</h2>" in html
    from breathlab.report.summary import UNSEEN_CLEAR

    german = i18n.catalog("de")[UNSEEN_CLEAR]
    headline = german.split("{")[0]  # the German words before the first value
    assert headline.strip() and headline in html  # the headline sentence in German
    assert UNSEEN_CLEAR.split("{")[0] not in html
    assert "Methods (draft)" not in html and "Methoden (Entwurf)" in html


def test_the_guided_path_writes_the_ui_language(tmp_path: Path) -> None:
    from test_ui import config_file, study

    state = ProjectState(config_file(study(tmp_path)))
    try:
        i18n.set_language("de", persist=False)
        set_analysis(state, "curve", quick=True)
    finally:
        i18n.reset()
    report = next(s for s in state.resolved_steps() if s["id"] == "report")
    assert report["params"] == {"language": "de"}
    set_analysis(state, "curve", quick=True)  # English UI: the default, nothing written
    report = next(s for s in state.resolved_steps() if s["id"] == "report")
    assert "language" not in (report.get("params") or {})


def test_translate_does_not_change_the_ui_language() -> None:
    assert i18n.translate("Help", "de") == "Hilfe"
    assert i18n.translate("Help", "xx") == "Help"
    assert i18n.language() == "en"
