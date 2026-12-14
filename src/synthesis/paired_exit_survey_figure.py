"""Draw the observed pair law and the compatible range of biological predictions."""

from itertools import product
from pathlib import Path
from typing import Final

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import MultipleLocator

from .concept_colors import INK
from .ecosystem_plot_api import plot_axis
from .figure_style import (
    COLORS,
    figure_title,
    format_axis,
    new_figure,
    save_figure,
)
from .paired_counts import MISSES
from .paired_exit_survey import CELL_DECIMALS, PairedSurveyWitness
from .probability import FloatArray

TICK_DECIMALS: Final = 0
"""Decimals of a percentage point on the axis ticks."""


def _identified_range(
    axis: Axes,
    title: str,
    xlabel: str,
    bounds: FloatArray,
    points: FloatArray,
) -> None:
    draw = plot_axis(axis)
    _ = draw.axvspan(bounds.item(0), bounds.item(1), color="#E5E5E5")
    _ = draw.plot(
        bounds,
        np.zeros(2),
        color="#565656",
        linewidth=5,
        marker="|",
        markersize=11,
    )
    for i, (label, marker, color) in enumerate(
        zip(
            ("Independent reads", "Dependent reads"),
            ("o", "s"),
            COLORS[:2],
            strict=True,
        )
    ):
        _ = draw.plot(
            [points.item(i)],
            np.zeros(1),
            color=color,
            label=label,
            marker=marker,
            markersize=7,
            linestyle="none",
        )
    _ = draw.set_yticks([])
    for index in range(2):
        end = bounds.item(index)
        _ = axis.add_artist(
            Text(
                x=end,
                y=0.07,
                text=f"{end:.{CELL_DECIMALS}%}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
                transform=axis.transData,
            )
        )
    _ = axis.set_ylim(-0.28, 0.29)
    width = bounds.item(1) - bounds.item(0)
    _ = axis.set_xlim(bounds.item(0) - 0.08 * width, bounds.item(1) + 0.08 * width)
    axis.xaxis.set_major_locator(MultipleLocator(0.05))
    axis.xaxis.set_major_formatter(f"{{x:.{TICK_DECIMALS}%}}")
    format_axis(axis, title, xlabel, "")


def build_paired_survey_figure(witness: PairedSurveyWitness) -> Figure:
    """Keep the common observable table and the changing latent targets separate."""
    fig = new_figure(5.0)
    table = fig.add_subplot(2, 2, (1, 3))
    prevalence = fig.add_subplot(2, 2, 2)
    prediction = fig.add_subplot(2, 2, 4)
    paired: FloatArray = witness.evidence[0, :9].reshape((3, 3))
    table_draw = plot_axis(table)
    # A square-root scale keeps the small cells distinguishable from the zeros.
    _ = table_draw.imshow(
        paired, cmap="Greys", norm=PowerNorm(0.5, vmin=0.0, vmax=0.62)
    )
    table.set_aspect("auto")
    labels = ["Miss", "Loss", "Fixation"]
    _ = table_draw.set_xticks([0, 1, 2], labels)
    _ = table_draw.set_yticks([0, 1, 2], labels)
    for first, second in product(range(paired.shape[0]), range(paired.shape[1])):
        probability = paired.item(first, second)
        label = (
            f"{probability:.{CELL_DECIMALS}%}"
            if probability > 0
            else f"{abs(probability):g}"
        )
        _ = table_draw.text(
            second,
            first,
            label,
            ha="center",
            va="center",
            color="white" if probability > 0.4 else INK,
            fontsize=10,
            fontweight="bold",
        )
    format_axis(table, "A  Same report-pair law", "Second observer", "First observer")
    table_draw.grid(False)

    _identified_range(
        prevalence,
        "B  True loss at the observed census",
        "Fraction of cohorts already lost",
        witness.loss_prevalence_bounds,
        np.asarray([witness.prior.item(0, 2), witness.prior.item(1, 2)]),
    )
    _ = plot_axis(prevalence).legend(frameon=False, fontsize=8)
    _identified_range(
        prediction,
        f"C  Forecast after {MISSES} missed reads",
        "Probability of loss at the next census",
        witness.next_loss_bounds,
        np.asarray([witness.forecast.item(0, 0, 1), witness.forecast.item(1, 0, 1)]),
    )
    _ = plot_axis(prediction).legend(frameon=False, fontsize=8)
    figure_title(
        fig,
        "A paired survey law can support different forecasts",
        note=(
            "Shaded ranges allow dependent reads at a known total exit mass; labels give the interval ends.\n"
            "The forecast range also fixes the mixed-phase masses and biological transition."
        ),
    )
    return fig


def write_paired_survey_figure(
    output: Path, witness: PairedSurveyWitness
) -> tuple[Path, ...]:
    """Export the calibrated and partially identified targets."""
    return save_figure(
        build_paired_survey_figure(witness), output, "paired-survey-calibration"
    )
