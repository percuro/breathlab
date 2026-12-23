"""Glossary and help page (dev log M25 B)."""

from __future__ import annotations

import pytest

from breathlab.report import glossary
from breathlab.report.explain import EXPLAIN


def test_glossary_entries_point_to_what_exists() -> None:
    keys = [t.key for t in glossary.TERMS]
    assert len(keys) == len(set(keys))
    for term in glossary.TERMS:
        assert set(term.explains) <= set(EXPLAIN), term.key
        assert set(term.related) <= set(glossary.BY_KEY), term.key
        assert term.key not in term.related
    assert {t.key for t in glossary.terms_for("auc")} == {"auc", "nested_cv"}
    assert {t.key for t in glossary.search("persons model")} >= {"nested_cv"}
    assert glossary.search("no such word") == []


def test_qc_term_says_the_limits_are_metabolomics_conventions() -> None:
    assert "not validated for breath" in glossary.BY_KEY["qc_sample"].text


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_the_help_page_lists_and_searches_the_glossary() -> None:
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/")
        user.find(marker="help").click()
        await user.should_see("Glossary", retries=50)
        await user.should_see(marker="term-nested_cv")
        await user.should_see("Where your data stay")
        user.find(marker="glossary-search").elements.pop().set_value("retention")
        await user.should_see(marker="term-retention_index", retries=20)
        await user.should_not_see(marker="term-auc")
