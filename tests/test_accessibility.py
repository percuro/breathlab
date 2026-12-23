"""Accessibility rules of docs/UI_GUIDELINES.md §5 as tests (dev log M25 G): contrast
of the colour tokens, names of icon buttons, keyboard access of clickable elements."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import breathlab.ui as ui_package
from breathlab.ui import theme

UI = Path(ui_package.__file__).parent


def _luminance(colour: str) -> float:
    r, g, b = (int(colour.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))

    def f(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def _tokens(mode: str) -> dict[str, str]:
    css = theme.CSS
    part = (
        css[css.index(":root") : css.index(".body--dark")]
        if mode == "light"
        else css[css.index(".body--dark") : css.index("body {")]
    )
    return dict(re.findall(r"--bl-([a-z-]+):\s*(#[0-9a-fA-F]{6})", part))


PAIRS = (  # foreground, background, WCAG minimum (1.4.3 text, 1.4.11 non-text)
    ("text", "bg", 4.5),
    ("text", "card", 4.5),
    ("muted", "card", 4.5),
    ("muted", "bg", 4.5),
    ("accent", "card", 4.5),
    ("accent", "bg", 4.5),
    ("line-strong", "card", 3.0),
    ("line-strong", "field-bg", 3.0),
    ("mark", "card", 3.0),
)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_colour_tokens_meet_wcag_aa(mode: str) -> None:
    tokens = _tokens(mode)
    for fg, bg, minimum in PAIRS:
        assert contrast(tokens[fg], tokens[bg]) >= minimum, (mode, fg, bg)


def test_white_text_on_every_status_colour() -> None:
    for name, colour in theme.TOKENS.items():
        assert contrast(colour, "#ffffff") >= 4.5, name


def _modules() -> list[tuple[Path, str, ast.AST, dict[int, ast.AST]]]:
    out = []
    for path in sorted(UI.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        parents = {id(c): p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        out.append((path, source, tree, parents))
    return out


def _chain(source: str, node: ast.AST, parents: dict[int, ast.AST]) -> tuple[str, ast.AST]:
    current = node
    while isinstance(parents.get(id(current)), ast.Attribute | ast.Call):
        current = parents[id(current)]
    return ast.get_source_segment(source, current) or "", current


def test_buttons_without_text_have_a_name() -> None:
    """SC 4.1.2: an icon-only button needs an aria-label (a button holding visible
    content, used as a ``with`` context, has its name from that content)."""
    missing = []
    for path, source, tree, parents in _modules():
        with_names = {
            item.context_expr.id
            for node in ast.walk(tree)
            if isinstance(node, ast.With)
            for item in node.items
            if isinstance(item.context_expr, ast.Name)
        }
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "button"
                and getattr(node.func.value, "id", "") == "ui"
            ):
                continue
            labelled = bool(node.args) or any(k.arg == "text" for k in node.keywords)
            text, top = _chain(source, node, parents)
            holder = parents.get(id(top))
            content = isinstance(holder, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in with_names for t in holder.targets
            )
            if not labelled and "aria-label" not in text and not content:
                missing.append(f"{path.name}:{node.lineno}")
    assert not missing, missing


def test_clickable_elements_work_with_the_keyboard() -> None:
    """SC 2.1.1: ``.on("click")`` on an element needs ``tabindex`` and an Enter handler
    nearby (the same element)."""
    missing = []
    for path, source, tree, _parents in _modules():
        lines = source.splitlines()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "on"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value == "click"
            ):
                around = "\n".join(lines[max(0, node.lineno - 10) : node.lineno + 4])
                if "tabindex" not in around or "keydown" not in around:
                    missing.append(f"{path.name}:{node.lineno}")
    assert not missing, missing
