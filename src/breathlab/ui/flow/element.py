"""NiceGUI element around the Vue Flow canvas (``flow.js``, bundle in ``lib/``).

The bundle is rebuilt with ``scripts/build_flow.sh`` (versions pinned in
``frontend/flow/package-lock.json``); it ships with the package, so the editor works
offline. Events: ``connect``, ``edge``, ``select``, ``drop`` (see ``flow.js``).
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

from nicegui import ui

_HERE = Path(__file__).parent
_CSS = ("lib/core.css", "lib/theme.css", "lib/controls.css", "flow.css")
_ids = itertools.count(1)
_css_added: list[bool] = []


def _add_css() -> None:
    """Vue Flow's and our stylesheets, once for all pages."""
    if not _css_added:
        ui.add_css(
            "\n".join((_HERE / name).read_text(encoding="utf-8") for name in _CSS), shared=True
        )
        _css_added.append(True)


class PipelineFlow(ui.element, component="flow.js", esm={"breathlab-flow": "lib"}):  # type: ignore[call-arg]
    def __init__(
        self,
        graph: dict[str, Any],
        *,
        texts: dict[str, Any],
        editable: bool = True,
        selected: str | None = None,
    ) -> None:
        super().__init__()
        _add_css()
        self._props["graph"] = graph
        self._props["texts"] = texts
        self._props["editable"] = editable
        self._props["selected"] = selected or ""
        self._props["flow-id"] = f"bl-flow-{next(_ids)}"
        self.classes("bl-flow")

    def set_graph(self, graph: dict[str, Any], selected: str | None = None) -> None:
        self._props["graph"] = graph
        self._props["selected"] = selected or ""
        self.update()

    def fit(self) -> None:
        self.run_method("fit")

    def reset_layout(self) -> None:
        self.run_method("resetLayout")
