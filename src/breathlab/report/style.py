"""Figure styles (dev log M29): how a figure looks - type size, line width, marker
size, grid, colours, size, resolution, file formats - apart from what it shows.

A :class:`FigureStyle` is part of the run config (``figures:``) and of a style folder
of a finished run (``<run>/figures/<style>/``). :class:`Look` is a style resolved
against its preset, with the helpers the drawing functions use. matplotlib is imported
only when a figure is saved (the config imports this module)."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Okabe M, Ito K. Color Universal Design (2008) [unverified]; both >= 3:1 on white
BLUE, VERMILION, GREY = "#0072B2", "#D55E00", "0.45"
# the full Okabe-Ito palette for categories (blue and vermilion first), each also with
# its own marker shape so the categories stay apart in greyscale
PALETTE = (BLUE, VERMILION, "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#F0E442", "#000000")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
LINESTYLES = ("-", "--", "-.", ":")
# NEW: display only (M29) - greys for print in black and white; the categories are
# also told apart by marker and line style, as in every palette
GREYS = ("0.0", "0.45", "0.25", "0.65")
PALETTES = {"okabe_ito": PALETTE, "grey": GREYS}

FORMATS = ("png", "svg", "pdf")
PresetName = Literal["report", "paper", "poster", "slide"]
STYLE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")
RESERVED = frozenset({"original"})
MM_PER_INCH = 25.4

# the type sizes of the "report" look (pt) relative to its base size 12
_BASE = 12.0


@dataclass(frozen=True)
class Preset:
    font_size: float
    line_width: float
    marker_size: float
    dpi: int
    formats: tuple[str, ...]
    scale: float = 1.0  # factor on every figure's drawn size


PRESETS: dict[str, Preset] = {
    # the look of every figure before M29 (STYLE, dpi 150)
    "report": Preset(_BASE, 1.0, 1.0, 150, ("png",)),
    # NEW: display preset, to be confirmed - 8 pt type and 600 dpi with the single
    # figures about one journal column wide (ROC 5.5 in x 0.65 = 91 mm), after the
    # figure guidelines of Nature and Elsevier [unverified]; small multiples stay
    # wider (a fixed width_mm would squeeze their panels); PDF keeps text editable
    "paper": Preset(8.0, 0.5, 0.6, 600, ("png", "pdf"), scale=0.65),
    # NEW: display preset, to be confirmed - type and lines a little larger relative
    # to the figure than in the report, the figure larger so the layout still fits
    "poster": Preset(20.0, 2.0, 1.6, 300, ("png",), scale=1.5),
    # NEW: display preset, to be confirmed - as poster, for a projected slide
    "slide": Preset(16.0, 1.5, 1.3, 200, ("png",), scale=1.25),
}


class FigureStyle(BaseModel):
    """How the figures look. Fields left empty take the value of the preset."""

    model_config = ConfigDict(extra="forbid")

    preset: PresetName = Field(
        "report", description="Starting point: report (the default look), paper, poster, slide"
    )
    font_size: float | None = Field(
        None, ge=4, le=72, description="Base type size in pt; titles and labels scale with it"
    )
    line_width: float | None = Field(
        None, gt=0, le=10, description="Factor on every line width (1 = the preset's lines)"
    )
    marker_size: float | None = Field(
        None, gt=0, le=10, description="Factor on the size of every point marker"
    )
    grid: bool | None = Field(
        None, description="Grid lines in every panel (true), in none (false); empty: as drawn"
    )
    palette: Literal["okabe_ito", "grey"] | list[str] = Field(
        "okabe_ito",
        description="okabe_ito (colour-blind safe), grey (black and white) or a list of "
        "colours (names or #rrggbb), repeated when there are more categories",
    )
    scale: float | None = Field(
        None,
        ge=0.25,
        le=5,
        description="Factor on the size of every figure (type and lines keep their pt); "
        "larger type usually needs a larger figure",
    )
    width_mm: float | None = Field(
        None, ge=20, le=1000, description="Width in mm; alone it keeps the aspect ratio"
    )
    height_mm: float | None = Field(
        None, ge=20, le=1000, description="Height in mm; alone it keeps the aspect ratio"
    )
    dpi: int | None = Field(None, ge=50, le=2400, description="Resolution of PNG files")
    formats: list[Literal["png", "svg", "pdf"]] | None = Field(
        None, min_length=1, description="File formats; a PNG is always made as well"
    )

    @field_validator("palette")
    @classmethod
    def _colours(cls, value: Any) -> Any:
        if isinstance(value, list):
            if not value:
                raise ValueError("give at least one colour")
            from matplotlib.colors import is_color_like

            bad = [c for c in value if not is_color_like(c)]
            if bad:
                raise ValueError(f"not a colour: {', '.join(map(str, bad))}")
        return value

    @field_validator("formats")
    @classmethod
    def _unique(cls, value: list[str] | None) -> list[str] | None:
        return list(dict.fromkeys(value)) if value is not None else None

    def look(self) -> Look:
        return Look.of(self)


def check_style_name(name: str) -> str:
    """A style folder name: letters, digits, ``_`` and ``-``; ``original`` is reserved."""
    if not STYLE_NAME.match(name) or name.lower() in RESERVED:
        raise ValueError(
            f"style name {name!r}: letters, digits, '_' and '-' (up to 64, starting with a "
            "letter or digit); 'original' is reserved"
        )
    return name


@dataclass(frozen=True)
class Look:
    """A style resolved against its preset; the drawing functions ask it for sizes,
    colours and how to save."""

    font_size: float = _BASE
    line_width: float = 1.0
    marker_size: float = 1.0
    grid: bool | None = None
    colours: tuple[str, ...] = PALETTE
    scale: float = 1.0
    width_mm: float | None = None
    height_mm: float | None = None
    dpi: int = 150
    formats: tuple[str, ...] = ("png",)

    @classmethod
    def of(cls, style: FigureStyle | None) -> Look:
        style = style or FigureStyle()
        preset = PRESETS[style.preset]
        colours = (
            tuple(style.palette) if isinstance(style.palette, list) else PALETTES[style.palette]
        )
        return cls(
            font_size=style.font_size if style.font_size is not None else preset.font_size,
            line_width=(style.line_width if style.line_width is not None else 1.0)
            * preset.line_width,
            marker_size=(style.marker_size if style.marker_size is not None else 1.0)
            * preset.marker_size,
            grid=style.grid,
            colours=colours,
            scale=style.scale if style.scale is not None else preset.scale,
            width_mm=style.width_mm,
            height_mm=style.height_mm,
            dpi=style.dpi if style.dpi is not None else preset.dpi,
            formats=tuple(style.formats) if style.formats is not None else preset.formats,
        )

    # --- sizes ---------------------------------------------------------------------
    def fs(self, size: float) -> float:
        """A type size of the report look, scaled to this look's base size."""
        return size * self.font_size / _BASE if self.font_size != _BASE else size

    def lw(self, width: float) -> float:
        return width * self.line_width if self.line_width != 1.0 else width

    def s(self, area: float) -> float:
        """A scatter marker area (pt²): the factor applies to the marker's diameter."""
        return area * self.marker_size**2 if self.marker_size != 1.0 else area

    def figsize(self, width: float, height: float) -> tuple[float, float]:
        """The size in inches: the drawn default times the scale, or the style's mm
        (one of them keeps the aspect ratio)."""
        if self.width_mm is None and self.height_mm is None:
            if self.scale == 1.0:
                return width, height
            return width * self.scale, height * self.scale
        if self.width_mm is not None and self.height_mm is not None:
            return self.width_mm / MM_PER_INCH, self.height_mm / MM_PER_INCH
        if self.width_mm is not None:
            w = self.width_mm / MM_PER_INCH
            return w, height * w / width
        h = self.height_mm / MM_PER_INCH  # type: ignore[operator]
        return width * h / height, h

    def rc(self, small: bool = False) -> dict[str, Any]:
        """rcParams on top of matplotlib's defaults; ``small``: the small multiples."""
        params: dict[str, Any] = {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": self.fs(12),
            "axes.labelsize": self.fs(13),
            "axes.titlesize": self.fs(13),
            "legend.fontsize": self.fs(10),
            "lines.linewidth": self.lw(2.0),
            # NEW: display only (M29) - TrueType in PDF keeps the text editable (Type 3
            # fonts are refused by many journals); no effect on PNG
            "pdf.fonttype": 42,
        }
        if self.marker_size != 1.0:
            params["lines.markersize"] = 6.0 * self.marker_size
        if self.line_width != 1.0:
            for key, width in (
                ("axes.linewidth", 0.8),
                ("grid.linewidth", 0.8),
                ("patch.linewidth", 1.0),
                ("xtick.major.width", 0.8),
                ("ytick.major.width", 0.8),
            ):
                params[key] = width * self.line_width
        if small:
            params.update({"font.size": self.fs(10), "axes.titlesize": self.fs(11)})
        return params

    # --- colours, markers ---------------------------------------------------------
    def color(self, i: int) -> str:
        return self.colours[i % len(self.colours)]

    def marker(self, i: int) -> str:
        """A new marker sequence per round of colours: unique pairs up to 64."""
        return MARKERS[(i + i // len(self.colours)) % len(MARKERS)]

    def linestyle(self, i: int) -> str:
        return LINESTYLES[(i // len(self.colours) + i) % len(LINESTYLES)]

    def grid_on(self, ax: Any, drawn: bool, **kwargs: Any) -> None:
        """Grid lines as drawn (``drawn``) unless the style says otherwise."""
        on = drawn if self.grid is None else self.grid
        if on:
            ax.grid(**({"alpha": 0.3} | kwargs))

    # --- saving -------------------------------------------------------------------
    def for_preview(self) -> Look:
        """The same look as one PNG of at most 150 dpi (the layout does not depend on
        the resolution; a 600 dpi preview would only be slow)."""
        return replace(self, formats=("png",), dpi=min(self.dpi, 150))

    def save(self, fig: Any, path: Path, **kwargs: Any) -> list[Path]:
        """Write ``path`` (PNG) and the style's other formats next to it."""
        path = Path(path)
        written = [path]
        fig.savefig(path, dpi=self.dpi, **kwargs)
        for fmt in self.formats:
            if fmt != "png":
                target = path.with_suffix(f".{fmt}")
                fig.savefig(target, dpi=self.dpi, **kwargs)
                written.append(target)
        return written


DEFAULT_LOOK = Look()
