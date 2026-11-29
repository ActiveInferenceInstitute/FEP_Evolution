"""Bounded structural interfaces for the native Matplotlib calls used here."""

from collections.abc import Sequence
from typing import Literal, Protocol

from matplotlib.artist import Artist
from matplotlib.collections import FillBetweenPolyCollection
from matplotlib.colors import Normalize
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.image import AxesImage
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from .probability import FloatArray


class PlotAxis(Protocol):
    """Native Axes supports this finite plotting vocabulary without dynamic kwargs."""

    def plot(
        self,
        x: FloatArray | list[float],
        y: FloatArray,
        /,
        *,
        color: str,
        linewidth: float = 1.5,
        marker: str | None = None,
        markersize: float = 3,
        markerfacecolor: str | None = None,
        label: str | None = None,
        linestyle: str = "-",
        alpha: float = 1.0,
        zorder: float = 2,
    ) -> list[Line2D]: ...

    def axvline(
        self,
        x: float,
        /,
        *,
        color: str,
        linestyle: str,
        linewidth: float,
        label: str | None = None,
    ) -> Line2D: ...

    def axvspan(self, xmin: float, xmax: float, /, *, color: str) -> Rectangle: ...

    def fill_between(
        self,
        x: FloatArray,
        y1: FloatArray,
        y2: FloatArray,
        /,
        *,
        color: str,
        alpha: float,
        linewidth: float,
    ) -> FillBetweenPolyCollection: ...

    def legend(
        self,
        *,
        frameon: bool,
        fontsize: float,
        loc: Literal["best", "center right"] = "best",
    ) -> Legend: ...

    def set_xticks(
        self,
        ticks: FloatArray | list[float],
        labels: list[str] | None = None,
        *,
        fontsize: float = 8,
    ) -> Sequence[Artist]: ...

    def set_yticks(
        self, ticks: list[float], labels: list[str] | None = None
    ) -> Sequence[Artist]: ...

    def imshow(
        self,
        values: FloatArray,
        /,
        *,
        cmap: str,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Normalize | None = None,
    ) -> AxesImage: ...

    def text(
        self,
        x: float,
        y: float,
        label: str,
        /,
        *,
        ha: Literal["center"],
        va: Literal["center"],
        color: str,
        fontsize: float,
        fontweight: Literal["bold"],
    ) -> Text: ...

    def grid(self, visible: bool, /) -> None: ...

    def bar(
        self,
        x: list[float],
        height: list[float],
        /,
        *,
        color: list[str],
        width: float,
        label: str | None = None,
    ) -> BarContainer: ...

    def errorbar(
        self,
        x: list[float],
        y: list[float],
        /,
        *,
        yerr: FloatArray,
        fmt: str,
        color: str,
        markersize: float = 3,
        capsize: float,
        linewidth: float,
    ) -> ErrorbarContainer: ...

    def axhline(
        self,
        y: float,
        /,
        *,
        color: str,
        linewidth: float,
        linestyle: str = "-",
    ) -> Line2D: ...


class FigureText(Protocol):
    def suptitle(self, text: str, /, *, fontsize: float, fontweight: str) -> Text: ...

    def supxlabel(self, text: str, /, *, fontsize: float) -> Text: ...


def plot_axis(axis: PlotAxis) -> PlotAxis:
    """Keep the real native axis behind this finite typed plotting interface."""
    return axis


def figure_text(figure: FigureText) -> FigureText:
    """Keep native Figure text methods behind their finite typed interface."""
    return figure
