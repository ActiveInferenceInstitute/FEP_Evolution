"""Shared typography, trait encodings, and figure export lifecycle."""

import re
from collections import Counter
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Final, Literal, NamedTuple, Protocol

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Normalize
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.text import Text

from .concept_colors import ANALYST, INK, MODEL, PROCESS, REFERENCE, RoleStyle

# Distinguish numerical series with luminance, markers and line styles.
COLORS: Final = ("#202020", "#626262", "#818181")
LINESTYLES: Final = ("-", "--", ":")
MARKERS: Final = ("o", "s", "^")
HATCHES: Final = ("", "///", "xx")
# Smallest legend text, in points, that survives reduction to a printed column.
MIN_LEGEND_POINTS: Final = 7.0
MUTED: Final = "#4B4B4B"
AXIS: Final = "#777777"


Role = Literal["reference", "process", "model", "analyst"]


ROLE_STYLES: Final[dict[Role, RoleStyle]] = {
    "reference": REFERENCE,
    "process": PROCESS,
    "model": MODEL,
    "analyst": ANALYST,
}


def role_style(role: Role) -> RoleStyle:
    """Return the one shared style for an evidential role."""
    return ROLE_STYLES[role]


HATCH_FACE: Final = 0.94
"""Gray level of the pale face behind a hatch, as a Matplotlib gray string."""


class BarStyle(NamedTuple):
    """Face, edge and hatch of one bar series; hatch keeps series apart in gray."""

    facecolor: str
    edgecolor: str
    hatch: str


def _bar_style(color: str, hatch: str) -> BarStyle:
    """Solid bars stay filled; hatched bars use a pale face so the hatch reads."""
    return BarStyle(str(HATCH_FACE) if hatch else color, color, hatch)


def bar_style(index: int) -> BarStyle:
    """Return the face, edge and hatch for the index-th bar series."""
    return _bar_style(COLORS[index % len(COLORS)], HATCHES[index % len(HATCHES)])


def apply_bar_style(bars: BarContainer, style: BarStyle) -> None:
    """Give every rectangle of an existing bar series its face, edge and hatch."""
    for patch in bars.patches:
        patch.set_facecolor(style.facecolor)
        patch.set_edgecolor(style.edgecolor)
        patch.set_hatch(style.hatch)
        patch.set_linewidth(0.7)


def role_bar_style(role: Role) -> BarStyle:
    """Return the bar style that carries an evidential role in grayscale."""
    style = ROLE_STYLES[role]
    return _bar_style(style.color, style.hatch)


class RoleLegendCanvas(Protocol):
    """The drawing surface of a concept diagram, as the role legend uses it."""

    @property
    def axis(self) -> Axes: ...

    def text(
        self,
        x: float,
        y: float,
        value: str,
        *,
        size: float = ...,
        color: str = ...,
        role: Literal["footer"] = ...,
        horizontal_bounds: tuple[float, float] | None = ...,
    ) -> None: ...


_LEGEND_COLUMNS: Final[tuple[tuple[float, float, Role], ...]] = (
    (0.035, 0.329, "process"),
    (0.352, 0.645, "reference"),
    (0.668, 0.966, "model"),
)


def draw_role_legend(
    canvas: RoleLegendCanvas,
    y: float,
    *,
    process: str,
    reference: str,
    model: str,
    size: float = 8.8,
) -> None:
    """Pair the scientific meaning with the matching marker and line pattern."""
    meanings: dict[Role, str] = {
        "process": process,
        "reference": reference,
        "model": model,
    }
    for left, right, role in _LEGEND_COLUMNS:
        style = ROLE_STYLES[role]
        _ = canvas.axis.add_line(
            Line2D(
                [left, left + 0.030],
                [y - 0.008, y - 0.008],
                color=style.color,
                linewidth=1.7,
                linestyle=style.linestyle,
                marker=style.marker,
                markevery=[1],
                markersize=4.8,
            )
        )
        canvas.text(
            left + 0.045,
            y,
            meanings[role],
            color=style.color,
            size=size,
            role="footer",
            horizontal_bounds=(left + 0.045, right),
        )


class _ColorbarFigure(Protocol):
    def colorbar(
        self,
        mappable: ScalarMappable,
        /,
        *,
        ax: Sequence[Axes],
        label: str,
        shrink: float,
        pad: float,
    ) -> Colorbar: ...


def probability_colorbar(fig: _ColorbarFigure, axes: Sequence[Axes], cmap: str) -> None:
    """Give comparable probability panels one scale and one legend."""
    _ = fig.colorbar(
        ScalarMappable(norm=Normalize(vmin=0, vmax=1), cmap=cmap),
        ax=axes,
        label="Probability",
        shrink=0.8,
        pad=0.04,
    )


def sentence_case(label: str) -> str:
    """Capitalise the first word of an axis label; symbols and math stay as given.

    Only a leading lowercase word of two or more letters changes, so a quantity
    symbol such as ``p`` or ``z`` and any ``$...$`` expression keep their case.
    """
    if len(label) > 1 and "a" <= label[0] <= "z" and "a" <= label[1] <= "z":
        return label[0].upper() + label[1:]
    return label


def panel_title(letter: str, title: str, part: int | None = None) -> str:
    """Panel heading: letter, optional sub-panel number, two spaces, then the title."""
    return f"{letter}{'' if part is None else part}  {title}"


def format_axis(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    xlabel, ylabel = sentence_case(xlabel), sentence_case(ylabel)
    _ = ax.set_title(
        title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8
    )
    _ = ax.set_xlabel(xlabel, fontsize=9.5, color=INK)
    _ = ax.set_ylabel(ylabel, fontsize=9.5, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(labelsize=8.5, color=AXIS, labelcolor=INK, length=3, width=0.7)
    ax.grid(axis="y", color="#DFDFDF", linewidth=0.65)
    ax.set_axisbelow(True)


def figure_title(fig: Figure, title: str, *, note: str = "") -> None:
    """Use a stable hierarchy for figures read in print and on screen."""
    _ = fig.suptitle(title, fontsize=12.5, color=INK, fontweight="bold")
    if note:
        _ = fig.supxlabel(note, fontsize=8.3, color=MUTED)


def new_figure(height: float, *, w_pad: float | None = None) -> Figure:
    """Create the shared constrained-layout page; w_pad widens the panel gutters."""
    if w_pad is None:
        return plt.figure(figsize=(7, height), layout="constrained")
    return plt.figure(figsize=(7, height), layout=ConstrainedLayoutEngine(w_pad=w_pad))


def check_legend_sizes(fig: Figure) -> None:
    """Refuse a figure whose legend text falls below the printable minimum."""
    legends = [*fig.legends]
    for axis in fig.axes:
        legend = axis.get_legend()
        if legend is not None:
            legends.append(legend)
    for legend in legends:
        for text in legend.get_texts():
            if text.get_fontsize() < MIN_LEGEND_POINTS:
                raise ValueError(
                    f"legend text {text.get_text()!r} is {text.get_fontsize():g} pt;"
                    + f" the minimum is {MIN_LEGEND_POINTS:g} pt"
                )


def clipped_text(fig: Figure, tolerance: float = 0.5) -> list[str]:
    """Text of every title, label and note whose drawn box leaves the canvas.

    Bounds come from the Agg renderer after a full draw, so layout and glyph
    widths are the ones the saved raster uses. ``tolerance`` is in pixels.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # pyright: ignore[reportAttributeAccessIssue]
    canvas = fig.bbox
    # Tick labels beyond the view limits are never drawn, so they are not text a
    # reader sees; the labels that are drawn sit inside the axes margins.
    ticks = {
        id(label)
        for axis in fig.axes
        for label in (
            *axis.get_xticklabels(which="both"),
            *axis.get_yticklabels(which="both"),
        )
    }
    artists = [
        item
        for item in fig.findobj(Text)
        if isinstance(item, Text) and id(item) not in ticks
    ]
    found: list[str] = []
    for artist in artists:
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if (
            box.x0 < canvas.x0 - tolerance
            or box.y0 < canvas.y0 - tolerance
            or box.x1 > canvas.x1 + tolerance
            or box.y1 > canvas.y1 + tolerance
        ):
            found.append(artist.get_text())
    return found


def check_text_inside_canvas(fig: Figure) -> None:
    """Refuse a figure whose title, label or note extends beyond the canvas."""
    outside = clipped_text(fig)
    if outside:
        raise ValueError(f"text extends beyond the figure canvas: {outside!r}")


def save_figure(fig: Figure, output: Path, stem: str) -> tuple[Path, ...]:
    try:
        check_legend_sizes(fig)
        check_text_inside_canvas(fig)
    except ValueError:
        plt.close(fig)
        raise
    return export_figure(fig, output, stem)


def _separate_image_placements(svg: bytes) -> bytes:
    """Disambiguate Matplotlib's repeated inline rasters without changing the pixels.

    A fixed salt gives identical color bars identical content IDs. Only unreferenced,
    backend-generated image IDs may be repeated. Keep the original SVG serialization
    and leave the atlas renderer's independent identifier validation in place.
    """
    placements: Counter[bytes] = Counter()

    def identify(match: re.Match[bytes]) -> bytes:
        key = match[1]
        placements[key] += 1
        if placements[key] == 1:
            return match[0]
        suffix = b"-" + str(placements[key]).encode("ascii")
        if b"#" + key in svg or b'id="' + key + suffix + b'"' in svg:
            raise ValueError("Ambiguous repeated SVG image identifier")
        return match[0][:-1] + suffix + b'"'

    return re.sub(rb'<image\b[^>]*?\sid="(image[0-9a-f]{10})"', identify, svg)


def export_figure(fig: Figure, output: Path, stem: str) -> tuple[Path, ...]:
    """Write the publication formats and close the owned figure on failure."""
    paths = tuple(output / f"{stem}.{suffix}" for suffix in ("png", "svg", "pdf"))
    try:
        output.mkdir(parents=True, exist_ok=True)
        # The stem is a logical figure identity, independent of the checkout
        # and output directory. Runtime provenance belongs in the receipt.
        with mpl.rc_context(
            {
                "pdf.fonttype": 42,
                "svg.fonttype": "none",
                "svg.hashsalt": f"fep-evolution:{stem}",
            }
        ):
            for path in paths:
                if path.suffix == ".svg":
                    with BytesIO() as stream:
                        fig.savefig(
                            stream,
                            format="svg",
                            dpi=300,
                            facecolor="white",
                            metadata={"Date": None},
                        )
                        path.write_bytes(_separate_image_placements(stream.getvalue()))
                else:
                    fig.savefig(path, dpi=300, facecolor="white")
    finally:
        plt.close(fig)
    return paths
