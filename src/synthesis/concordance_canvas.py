"""Bounded native drawing vocabulary, readable vector fonts and layout diagnostics."""

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol, overload

import matplotlib
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
from matplotlib.text import Text

from .concept_colors import INK, MUTED
from .concordance_content import Diagram
from .figure_style import new_figure

WIDTH: Final = 7.2
HEIGHT: Final = 9.6
type TextRole = Literal[
    "heading", "body", "diagram", "equation", "condition", "finding", "footer"
]


class _Fonts(Protocol):
    @overload
    def __getitem__(self, key: Literal["svg.fonttype"], /) -> str: ...
    @overload
    def __getitem__(self, key: Literal["pdf.fonttype"], /) -> int: ...
    @overload
    def __getitem__(self, key: Literal["font.family"], /) -> list[str]: ...

    def __setitem__(
        self,
        key: Literal["svg.fonttype", "pdf.fonttype", "font.family"],
        value: str | int | list[str],
        /,
    ) -> None: ...


def _fonts(parameters: _Fonts) -> _Fonts:
    return parameters


@contextmanager
def vector_style() -> Generator[None, None, None]:
    """Embed PDF text and preserve editable SVG text without changing caller style."""
    parameters = _fonts(matplotlib.rcParams)
    svg, pdf, family = (
        parameters["svg.fonttype"],
        parameters["pdf.fonttype"],
        parameters["font.family"].copy(),
    )
    try:
        parameters["svg.fonttype"] = "none"
        parameters["pdf.fonttype"] = 42
        parameters["font.family"] = "DejaVu Sans"
        yield
    finally:
        parameters["svg.fonttype"] = svg
        parameters["pdf.fonttype"] = pdf
        parameters["font.family"] = family


class _ManualFigure(Protocol):
    def set_layout_engine(self, layout: None) -> None: ...
    def set_size_inches(self, w: float, h: float, *, forward: bool = True) -> None: ...
    def add_axes(self, rect: tuple[float, float, float, float]) -> Axes: ...


def _axes(figure: _ManualFigure, width: float, height: float) -> Axes:
    figure.set_layout_engine(None)
    figure.set_size_inches(width, height)
    axis = figure.add_axes((0, 0, 1, 1))
    _ = axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    return axis


@dataclass(frozen=True, slots=True)
class TextRegion:
    artist: Text
    role: TextRole
    domain: Diagram | None
    horizontal_bounds: tuple[float, float] | None = None


@dataclass(slots=True)
class ScientificCanvas:
    figure: Figure
    axis: Axes
    regions: list[TextRegion] = field(default_factory=list)
    domain: Diagram | None = None

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: float = 9.2,
        color: str = INK,
        bold: bool = False,
        family: str | None = None,
        align: Literal["left", "center", "right"] = "left",
        role: TextRole = "body",
        horizontal_bounds: tuple[float, float] | None = None,
        baseline: bool = False,
    ) -> None:
        """Place text by its top edge, or by its first baseline when ``baseline`` is set."""
        artist = Text(
            x=x,
            y=y,
            text=value,
            fontsize=size,
            color=color,
            ha=align,
            va="baseline" if baseline else "top",
            fontweight="bold" if bold else "normal",
            fontfamily=family,
            linespacing=1.23,
            transform=self.axis.transData,
        )
        _ = self.axis.add_artist(artist)
        self.regions.append(TextRegion(artist, role, self.domain, horizontal_bounds))

    def box(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        color: str = INK,
        fill: str = "white",
        rounding: float = 0.006,
        linewidth: float = 0.9,
    ) -> None:
        _ = self.axis.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle=f"round,pad=0,rounding_size={rounding}",
                edgecolor=color,
                facecolor=fill,
                linewidth=linewidth,
            )
        )

    def node(
        self,
        x: float,
        y: float,
        *,
        color: str,
        fill: str = "white",
        radius: float = 0.013,
    ) -> None:
        _ = self.axis.add_patch(
            Ellipse(
                (x, y),
                2 * radius,
                2 * radius * self.figure.get_figwidth() / self.figure.get_figheight(),
                edgecolor=color,
                facecolor=fill,
                linewidth=1.0,
            )
        )

    def glyph(
        self, x: float, y: float, *, marker: str, color: str, size: float = 7.0
    ) -> None:
        """Draw one filled marker whose size is in points, independent of aspect."""
        _ = self.axis.add_line(
            Line2D(
                [x],
                [y],
                marker=marker,
                markersize=size,
                markerfacecolor=color,
                markeredgecolor=color,
                linestyle="none",
            )
        )

    def line(
        self,
        xs: list[float],
        ys: list[float],
        *,
        color: str = MUTED,
        width: float = 1.0,
        dotted: bool = False,
    ) -> None:
        _ = self.axis.add_line(
            Line2D(
                xs, ys, color=color, linewidth=width, linestyle=":" if dotted else "-"
            )
        )

    def arrow(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        color: str = INK,
        curve: float = 0.0,
    ) -> None:
        _ = self.axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=8.5,
                connectionstyle=f"arc3,rad={curve}",
                shrinkA=3,
                shrinkB=3,
                linewidth=1.05,
                color=color,
            )
        )


def new_canvas(*, width: float = WIDTH, height: float = HEIGHT) -> ScientificCanvas:
    figure = new_figure(height)
    return ScientificCanvas(figure, _axes(figure, width, height))


def layout_issues(canvas: ScientificCanvas) -> tuple[str, ...]:
    """Check actual rendered text extents, including math glyphs, without heuristics.

    Labels never intentionally overlap. Distinct colored patches may contain text,
    so text–text collisions, declared-region escape and page escape are errors.
    Body columns and condition rows declare their horizontal region explicitly.
    This diagnostic uses the real Agg renderer, not guessed character widths
    or copied coordinates.
    """
    surface = FigureCanvasAgg(canvas.figure)
    surface.draw()
    renderer = surface.get_renderer()
    page = canvas.figure.bbox
    issues: list[str] = []
    extents = [
        (region, region.artist.get_window_extent(renderer)) for region in canvas.regions
    ]
    for region, bounds in extents:
        if (
            bounds.x0 < page.x0
            or bounds.y0 < page.y0
            or bounds.x1 > page.x1
            or bounds.y1 > page.y1
        ):
            issues.append("Text outside page: " + region.artist.get_text())
        if region.horizontal_bounds is not None:
            lower, upper = region.horizontal_bounds
            tolerance = 1e-6 * page.width
            if (
                bounds.x0 < page.x0 + lower * page.width - tolerance
                or bounds.x1 > page.x0 + upper * page.width + tolerance
            ):
                issues.append(
                    "Text outside declared region: " + region.artist.get_text()
                )
    for index, (first, left) in enumerate(extents):
        for second, right in extents[index + 1 :]:
            if left.overlaps(right):
                issues.append(
                    "Text overlap: "
                    + first.artist.get_text()
                    + " / "
                    + second.artist.get_text()
                )
    return tuple(issues)
