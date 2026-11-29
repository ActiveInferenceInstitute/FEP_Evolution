"""Draw the held-out comparison of leaving rules on the patch-foraging records.

Five rules need five series. The shared styles supply three color luminances
and three line styles, and this module adds five marker shapes, so every rule
owns its marker and a distinct line-style and marker pair, and the rules stay
apart in grayscale. One figure legend serves the calibration and median panels.
The reference line uses the shared reference role.
"""

import math
from pathlib import Path
from typing import NamedTuple, Protocol, cast

import numpy as np
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.typing import LineStyleType

from .ecosystem_plot_api import plot_axis
from .figure_style import (
    COLORS,
    LINESTYLES,
    figure_title,
    format_axis,
    new_figure,
    role_style,
    save_figure,
)
from .foraging_models import RULE_LABELS, RULES
from .foraging_report import (
    ACROSS,
    WITHIN,
    ForagingStudy,
    RuleScore,
    design_scores,
    simulated_medians,
)
from .probability import FloatArray

STEM = "foraging-leaving-rules"
RULE_MARKERS = ("o", "s", "^", "D", "P")
"""One marker shape per rule, none shared."""
DESIGN_MARKERS = ("o", "s")
DESIGN_LABELS = (
    "Within animal, folds of sessions",
    "Across animals, each held out in turn",
)
REFERENCE_LABEL = "Equal predicted and observed"


class RuleStyle(NamedTuple):
    """Colour, line style and marker of one leaving rule."""

    color: str
    linestyle: str
    marker: str


def rule_style(index: int) -> RuleStyle:
    """The style of the index-th rule; every rule owns its marker."""
    return RuleStyle(
        COLORS[index % len(COLORS)],
        LINESTYLES[index % len(LINESTYLES)],
        RULE_MARKERS[index % len(RULE_MARKERS)],
    )


class _FigureLegend(Protocol):
    """The one figure-level legend call used here."""

    def legend(
        self,
        *,
        handles: list[Line2D],
        loc: str,
        ncols: int,
        frameon: bool,
        fontsize: float,
    ) -> Legend: ...


def _wrapped(label: str) -> str:
    """Break a label over two lines at the word nearest its middle."""
    words = label.split(" ")
    middle = (len(words) + 1) // 2
    return " ".join(words[:middle]) + "\n" + " ".join(words[middle:])


def _marker_size(count: float, largest: float) -> float:
    """Marker size in points, growing with the log of the bin count."""
    return 3.0 + 6.0 * math.log10(1.0 + count) / math.log10(1.0 + largest)


def legend_handles() -> list[Line2D]:
    """One handle per rule and one for the reference line, shared by B and C."""
    reference = role_style("reference")
    handles = [
        Line2D(
            [],
            [],
            color=rule_style(index).color,
            linestyle=cast(LineStyleType, rule_style(index).linestyle),
            marker=rule_style(index).marker,
            markersize=5.5,
            label=RULE_LABELS[rule],
        )
        for index, rule in enumerate(RULES)
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=reference.color,
            linestyle=cast(LineStyleType, reference.linestyle),
            label=REFERENCE_LABEL,
        )
    )
    return handles


def _loss_panel(
    axis_scores: tuple[dict[str, RuleScore], dict[str, RuleScore]], figure: Figure
) -> None:
    axis = figure.add_subplot(2, 2, (1, 2))
    draw = plot_axis(axis)
    positions = [float(i) for i in range(len(RULES))]
    for design, scores in enumerate(axis_scores):
        shift = (design - 0.5) * 0.28
        x = [position + shift for position in positions]
        excess = [scores[rule].excess for rule in RULES]
        errors: FloatArray = np.array(
            [scores[rule].standard_error for rule in RULES], dtype=np.float64
        )
        _ = draw.plot(
            x,
            np.array(excess, dtype=np.float64),
            color=COLORS[design],
            linestyle="none",
            marker=DESIGN_MARKERS[design],
            markersize=6.5,
            markerfacecolor="white" if design else COLORS[design],
            label=DESIGN_LABELS[design],
        )
        _ = draw.errorbar(
            x,
            excess,
            yerr=errors,
            fmt="none",
            color=COLORS[design],
            capsize=3,
            linewidth=1.1,
        )
    _ = draw.axhline(0.0, color=role_style("reference").color, linewidth=0.8)
    _ = draw.set_xticks(
        positions, [_wrapped(RULE_LABELS[rule]) for rule in RULES], fontsize=8
    )
    _ = draw.legend(frameon=False, fontsize=8)
    format_axis(
        axis,
        "A  Held-out log loss relative to the best rule",
        "",
        "Excess (nats per decision)",
    )


def _calibration_panel(figure: Figure, scores: dict[str, RuleScore]) -> None:
    axis = figure.add_subplot(2, 2, 3)
    draw = plot_axis(axis)
    top = max(
        float(np.nanmax(np.concatenate([s.predicted, s.observed])))
        for s in scores.values()
    )
    largest = max(float(np.max(s.counts)) for s in scores.values())
    reference = role_style("reference")
    _ = draw.plot(
        [0.0, top],
        np.array([0.0, top], dtype=np.float64),
        color=reference.color,
        linestyle=reference.linestyle,
    )
    for index, rule in enumerate(RULES):
        style = rule_style(index)
        used = scores[rule].counts > 0
        _ = draw.plot(
            scores[rule].predicted[used],
            scores[rule].observed[used],
            color=style.color,
            linestyle=style.linestyle,
            linewidth=1.0,
        )
        for index_bin in np.flatnonzero(used).tolist():
            _ = draw.plot(
                [scores[rule].predicted.item(index_bin)],
                np.array([scores[rule].observed.item(index_bin)], dtype=np.float64),
                color=style.color,
                linestyle="none",
                marker=style.marker,
                markersize=_marker_size(scores[rule].counts.item(index_bin), largest),
            )
    format_axis(
        axis,
        "B  Calibration of the leave probability",
        "Predicted probability per bin\n(marker size grows with decisions in the bin)",
        "Observed frequency",
    )


def _median_panel(figure: Figure, study: ForagingStudy) -> None:
    axis = figure.add_subplot(2, 2, 4)
    draw = plot_axis(axis)
    observed, predicted = simulated_medians(study.results.summary)
    low = min(
        float(np.nanmin(observed)), *(float(np.nanmin(v)) for v in predicted.values())
    )
    high = max(
        float(np.nanmax(observed)), *(float(np.nanmax(v)) for v in predicted.values())
    )
    reference = role_style("reference")
    _ = draw.plot(
        [low, high],
        np.array([low, high], dtype=np.float64),
        color=reference.color,
        linestyle=reference.linestyle,
    )
    for index, rule in enumerate(RULES):
        style = rule_style(index)
        _ = draw.plot(
            observed,
            predicted[rule],
            color=style.color,
            linestyle="none",
            marker=style.marker,
            markersize=4.5,
        )
    format_axis(
        axis,
        "C  Median stay by environment",
        "Observed median stay (s)",
        "Simulated median stay (s)",
    )


def build_foraging_figure(study: ForagingStudy) -> Figure:
    """Held-out loss, calibration and median stay for the five leaving rules."""
    summary = study.results.summary
    within = design_scores(summary, WITHIN)
    across = design_scores(summary, ACROSS)
    figure = new_figure(6.9)
    _loss_panel((within, across), figure)
    _calibration_panel(figure, within)
    _median_panel(figure, study)
    _ = cast(_FigureLegend, cast(object, figure)).legend(
        handles=legend_handles(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
        fontsize=8,
    )
    figure_title(
        figure, "Behavioral comparison of leaving rules on public foraging records"
    )
    return figure


def write_foraging_figure(output: Path, study: ForagingStudy) -> tuple[Path, ...]:
    """Export the comparison as png, svg and pdf."""
    return save_figure(build_foraging_figure(study), output, STEM)
