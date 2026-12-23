"""UI language: every wrapped English text has a German translation with the same
placeholders, and switching the language changes the rendered page."""

from __future__ import annotations

import ast
import re
import string
from pathlib import Path

import pytest

import breathlab.ui as ui_package
from breathlab import i18n

UI_DIR = Path(ui_package.__file__).parent


def wrapped_literals() -> dict[str, str]:
    """English source text -> module, for every ``tr("literal", ...)`` in ``breathlab.ui``."""
    found: dict[str, str] = {}
    for module in sorted(UI_DIR.glob("*.py")):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "tr"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                found.setdefault(node.args[0].value, module.name)
    return found


def data_texts() -> dict[str, str]:
    """Texts translated through ``tr(variable)``: keyed texts, stages, project templates,
    the result summary sentences and the explanations."""
    from breathlab.planning import projects
    from breathlab.ui import app, journey, texts

    found = {text: "texts.py" for text in texts.EN.values()}
    for stage in journey.STAGES:
        for text in (stage.label, stage.question, *(t.label for t in stage.tabs)):
            found[text] = "journey.py"
    for card in journey.CARDS:
        for text in (card.label, card.purpose, *(t.label for t in card.tabs)):
            found[text] = "journey.py"
    expert = journey.EXPERT
    for text in (expert.label, expert.question, *(t.label for t in expert.tabs)):
        found[text] = "journey.py"
    from breathlab.ui import plan_page

    for word, _kind in plan_page._STATUS.values():
        found[word] = "plan_page.py"
    for text in plan_page._WHAT:
        found[text] = "plan_page.py"
    for _icon, _color, word in app._STATE_ICON.values():
        found[word] = "app.py"
    from breathlab.ui import start

    for word, _kind in start._STATUS.values():
        found[word] = "start.py"
    found[start.NO_FILES] = "start.py"
    from breathlab.io.formats import infer
    from breathlab.ui import format_assistant

    for name, text in vars(infer).items():  # points to check when a format is learned
        if name.startswith("NOTE_"):
            found[text] = "infer.py"
    for text in (*format_assistant._DELIMITERS.values(), *format_assistant._UNITS.values()):
        found[text] = "format_assistant.py"
    found["other"] = "format_assistant.py"
    for text in format_assistant.NAME_PROBLEMS:
        found[text] = "format_assistant.py"
    for label, description in projects.TEMPLATES.values():
        found[label] = found[description] = "projects.py"
    from breathlab.ui import guide

    for _patterns, explanation, _target, button in guide._KNOWN_FAILURES:
        found[explanation] = found[button] = "guide.py"
    from breathlab import preflight

    for text in preflight.all_texts():
        found[text] = "preflight.py"
    for button in guide.STAGE_BUTTONS.values():
        found[button] = "guide.py"
    for state in ("queued", "running", "done", "failed", "cancelled", "interrupted"):
        found[state] = "jobs"
    from breathlab.planning import addons

    for addon in addons.ADDONS:  # additional analyses (dev log U8)
        for text in (addon.label, addon.purpose, addon.cost):
            found[text] = "addons.py"
        for item in addon.inputs:
            found[item.label] = "addons.py"
            if item.help:
                found[item.help] = "addons.py"
    for text in addons.REASONS:
        found[text] = "addons.py"
    from breathlab.planning import extend

    for text in (extend.PRESENT, extend.NOT_GIVEN, extend.NO_CV):  # dev log R12
        found[text] = "extend.py"
    for text in addons.LIBRARY_PROBLEMS:  # GC-MS library check (dev log U14 B)
        found[text] = "addons.py"
    found[addons.QC_LIMITS] = "addons.py"  # follow-up no. 19 (dev log M25 F)
    from breathlab.planning import settings

    for setting in settings.SETTINGS:  # analysis settings (dev log U10)
        for text in (setting.label, setting.what, setting.why):
            found[text] = "settings.py"
    for text in settings.GROUPS:
        found[text] = "settings.py"
    for text in addons.RAW_CHOICES.values():
        found[text] = "addons.py"
    from breathlab.ui import extras, sections

    for text in sections.SCREEN_LABELS.values():
        found[text] = "sections.py"

    for text in (*extras.ROLE_LABELS.values(), *extras.MATERIAL_LABELS.values()):
        found[text] = "extras.py"
    from breathlab.ui import views

    for text in views._END_REASONS.values():  # why a job stopped
        found[text] = "views.py"
    from breathlab.report import explain, summary

    for text in summary.TEMPLATES:  # results page: results.json sentences
        found[text] = "summary.py"
    for explanation in explain.EXPLAIN.values():  # the "?" (sources stay untranslated)
        found[explanation.what] = found[explanation.how] = "explain.py"
    from breathlab.report import glossary
    from breathlab.ui import help_page

    for term in glossary.TERMS:  # glossary (dev log M25 B); sources stay untranslated
        found[term.term] = found[term.text] = "glossary.py"
    for text in (*help_page.HOW, *help_page.DATA):
        found[text] = "help_page.py"
    from breathlab.report import html as report_html

    template = (Path(report_html.__file__).parent / "template.html").read_text(encoding="utf-8")
    for match in re.finditer(r't\("((?:[^"\\]|\\.)*)"', template):  # report (M25 H)
        found[match.group(1).replace('\\"', '"')] = "template.html"
    found["breathlab report: {name}"] = "html.py"
    from breathlab.io.readers import CHROMATOGRAM, IMS, SPECTRA
    from breathlab.planning import analysis, checks, comparison

    for kind in (None, analysis.TABLE, CHROMATOGRAM, IMS, SPECTRA):  # what an analysis uses
        for label, _templates in analysis.representations(kind).values():
            found[label] = "planning/analysis.py"
    for option in analysis.replicate_options().values():
        found[option["label"]] = found[option["text"]] = "planning/analysis.py"
    for text in comparison.PROBLEMS:  # why a folder comparison cannot be written
        found[text] = "planning/comparison.py"
    from breathlab.planning import proposal

    for name, text in vars(proposal).items():  # the proposal: questions, reasons, choices
        if name[:2] in ("Q_", "R_", "H_", "C_") or name == "GRID":
            for item in text.values() if isinstance(text, dict) else (text,):
                found[item] = "planning/proposal.py"
    from breathlab.planning import compare

    for text in (compare.R_EXPERT, compare.R_UNANSWERED):  # why a comparison is not built
        found[text] = "planning/compare.py"
    from breathlab.ui import start as start_ui

    for text in start_ui.KIND_LABELS.values():
        found[text] = "start.py"
    for name in ("WRONG_KIND", "FEW_PERSONS", "FEWER_THAN_FOLDS", "SHARED_INDEPENDENT"):
        found[getattr(checks, name)] = "planning/checks.py"  # the checks before the start
    found[checks.SEPARATES] = found[checks.UNCONFIRMED] = "planning/checks.py"
    from breathlab.qc import health
    from breathlab.ui import health as health_ui

    for text in health.TEMPLATES:  # data check sentences
        found[text] = "qc/health.py"
    for text in health_ui._PROPERTY.values():
        found[text] = "health.py"
    return found


def fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


@pytest.mark.parametrize("lang", [k for k in i18n.LANGUAGES if k != "en"])
def test_every_text_is_translated(lang: str) -> None:
    catalog = i18n.catalog(lang)
    texts = {**data_texts(), **wrapped_literals()}
    missing = sorted(f"{module}: {text!r}" for text, module in texts.items() if text not in catalog)
    assert not missing, f"{len(missing)} untranslated ({lang}):\n" + "\n".join(missing)
    wrong = [t for t in texts if fields(t) != fields(catalog[t])]
    assert not wrong, f"placeholders differ: {wrong}"


def test_catalog_has_no_unused_entries() -> None:
    texts = {**data_texts(), **wrapped_literals()}
    unused = sorted(set(i18n.catalog("de")) - set(texts))
    assert not unused, "unused translations:\n" + "\n".join(unused)


def test_no_fstring_inside_tr() -> None:
    """``tr(f"...")`` can never be translated: values go in as keyword arguments."""
    offenders = []
    for module in sorted(UI_DIR.glob("*.py")):
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "tr"
                and node.args
                and isinstance(node.args[0], ast.JoinedStr)
            ):
                offenders.append(f"{module.name}:{node.lineno}")
    assert not offenders


def test_language_is_stored_and_falls_back(breathlab_home: Path) -> None:
    assert i18n.language() == "en"
    assert i18n.tr("{n} files", n=2) == "2 files"  # untranslated text: English + values
    i18n.set_language("de")
    i18n.reset()
    assert i18n.language() == "de"  # read back from <home>/ui_settings.json
    assert i18n.tr("Expert area") == "Expertenbereich"
    assert re.search(r"language", (breathlab_home / "ui_settings.json").read_text(encoding="utf-8"))


@pytest.mark.anyio
async def test_switching_to_german_renders_the_journey_in_german() -> None:
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    i18n.set_language("de")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/")
        for text in (
            "Hat breathlab Ihre Daten richtig verstanden?",
            "Neue Auswertung",
            "Ergebnisse",
        ):
            await user.should_see(text)


def test_catalog_files_agree() -> None:
    """A text repeated in several catalog files has the same translation everywhere
    (otherwise the merge order would decide silently)."""
    import json

    for lang in (k for k in i18n.LANGUAGES if k != "en"):
        seen: dict[str, tuple[str, str]] = {}
        clashes = []
        for path in sorted((UI_DIR / "locale" / lang).glob("*.json")):
            for text, translated in json.loads(path.read_text(encoding="utf-8")).items():
                if text in seen and seen[text][1] != translated:
                    clashes.append(f"{text!r}: {seen[text][0]} vs {path.name}")
                seen.setdefault(text, (path.name, translated))
        assert not clashes, "\n".join(clashes)
