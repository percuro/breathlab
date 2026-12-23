"""Sphinx configuration of the breathlab manual (dev log M26).

Build: ``uv run sphinx-build -W -b html docs/manual <output folder>`` (never commit the
output). Pages under ``generated/`` come from ``scripts/build_docs.py``.
"""

from __future__ import annotations

import breathlab

project = "breathlab"
author = "The breathlab authors"
copyright = "the breathlab authors"
release = breathlab.__version__
version = release

extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = f"breathlab {release}"
html_show_sourcelink = False
language = "en"
