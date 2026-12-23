"""The manual (dev log M26): generated pages up to date, every step documented, the
build has no warnings."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_docs  # noqa: E402


def test_generated_pages_are_up_to_date() -> None:
    wanted = build_docs.pages()
    stale = [
        name
        for name, text in wanted.items()
        if not (build_docs.OUT / name).is_file()
        or (build_docs.OUT / name).read_text(encoding="utf-8") != text
    ]
    assert not stale, f"run: uv run python scripts/build_docs.py ({stale})"


def test_every_step_has_its_section() -> None:
    from breathlab.pipeline.registry import all_steps

    text = "".join(p.read_text(encoding="utf-8") for p in build_docs.OUT.glob("steps-*.md"))
    missing = [n for n, c in all_steps().items() if not c.hidden and f"## `{n}`" not in text]
    assert not missing, missing


@pytest.mark.skipif(importlib.util.find_spec("sphinx") is None, reason="docs group missing")
@pytest.mark.filterwarnings("ignore:.*is deprecated. Check CHANGES for Sphinx API")  # MyST
def test_the_manual_builds_without_warnings(tmp_path: Path) -> None:
    from sphinx.cmd.build import build_main

    status = build_main(["-q", "-W", "-b", "html", str(ROOT / "docs" / "manual"), str(tmp_path)])
    assert status == 0
    assert (tmp_path / "generated" / "steps-model.html").is_file()
    assert "Try it with demo data" in (tmp_path / "tutorial.html").read_text(encoding="utf-8")
