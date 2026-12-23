"""UI language: English source strings, translations from catalogs, switchable at runtime.

Code writes every user-facing text in English and wraps it: ``tr("Groups")`` or, with
values, ``tr("{n} files", n=3)``. The English text is the key; the catalogs in
``ui/locale/<lang>/*.json`` (one file per UI module, merged) map it to the translation.
A missing translation falls back to English, and ``tests/test_i18n.py`` lists every
wrapped literal without one. The chosen language is stored per installation in
``<BREATHLAB_HOME>/ui_settings.json`` (:mod:`breathlab.settings_store`).
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
from typing import Any

from breathlab import settings_store

LANGUAGES = {"en": "English", "de": "Deutsch"}
DEFAULT = "en"
_current: dict[str, str] = {}


def language() -> str:
    if "lang" not in _current:
        lang = settings_store.read().get("language", DEFAULT)
        _current["lang"] = lang if lang in LANGUAGES else DEFAULT
    return _current["lang"]


def set_language(lang: str, *, persist: bool = True) -> None:
    if lang not in LANGUAGES:
        raise ValueError(f"unknown language {lang!r}")
    _current["lang"] = lang
    if persist:
        settings_store.write("language", lang)  # if it fails, the choice holds this session


def first_start() -> bool:
    """breathlab has not been used on this installation yet (no language chosen; other
    settings, such as the core budget, may already be stored)."""
    return "language" not in settings_store.read()


def reset() -> None:
    """Forget the in-memory choice (tests)."""
    _current.clear()


@cache
def catalog(lang: str) -> dict[str, str]:
    """All translations of one language, merged from its catalog files."""
    if lang == "en":
        return {}
    folder = resources.files("breathlab.ui").joinpath("locale", lang)
    merged: dict[str, str] = {}
    if folder.is_dir():
        for entry in sorted(folder.iterdir(), key=lambda p: p.name):
            if entry.name.endswith(".json"):
                merged.update(json.loads(entry.read_text(encoding="utf-8")))
    return merged


def tr(text: str, /, **values: Any) -> str:
    """The text in the current language; ``{name}`` placeholders are filled from values."""
    translated = catalog(language()).get(text) or text
    return translated.format(**values) if values else translated


def translate(text: str, lang: str, /, **values: Any) -> str:
    """The text in ``lang`` (not the UI's language; the report, dev log M25 H)."""
    translated = catalog(lang).get(text) or text if lang in LANGUAGES else text
    return translated.format(**values) if values else translated


def say(sentence: Any) -> str:
    """A ``(template, params)`` sentence of the core (report/summary.py, qc/health.py)
    in the current language; after a JSON round trip it is a list."""
    template, params = sentence
    return tr(template, **params)
