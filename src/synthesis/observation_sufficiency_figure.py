"""Plot the retained passive GNN census and detection controls."""

from pathlib import Path
from typing import Final

import numpy as np
from matplotlib.figure import Figure

from .ecosystem_plot_api import plot_axis
from .figure_style import (
    COLORS,
    apply_bar_style,
    bar_style,
    figure_title,
    format_axis,
    new_figure,
    save_figure,
)
from .observation_sufficiency import ObservationRecord
from .probability import FloatArray

FIRST_CENSUS: Final = 1
"""Census at which the report is made."""
SECOND_CENSUS: Final = FIRST_CENSUS + 1
"""Census whose loss probability the report forecasts."""


def build_observation_sufficiency_figure(
    evidence: FloatArray, posterior: FloatArray, forecast: FloatArray
) -> Figure:
    """Compare records using the same declared demographic clock and state law."""
    figure = new_figure(5.8)
    grades = figure.add_subplot(2, 2, 1)
    detection = figure.add_subplot(2, 2, 2)
    reports = figure.add_subplot(2, 2, (3, 4))

    for arm, label, color, marker, shift in (
        (0, "Proportional grades", COLORS[0], "o", -0.04),
        (1, "Phase-sensitive grades", COLORS[1], "s", 0.04),
    ):
        loss: FloatArray = forecast[
            arm,
            [
                ObservationRecord.GRADE_A,
                ObservationRecord.CONFIRMED_MIXED,
                ObservationRecord.GRADE_B,
            ],
            1,
        ]
        # Report classes are nominal, so markers stand alone with no interpolating line.
        _ = plot_axis(grades).plot(
            [shift, 1.0 + shift, 2.0 + shift],
            loss,
            color=color,
            linestyle="none",
            marker=marker,
            markersize=6,
            label=label,
        )
    _ = plot_axis(grades).set_xticks([0.0, 1.0, 2.0], ["Grade A", "Pooled", "Grade B"])
    _ = plot_axis(grades).legend(frameon=False, fontsize=8)
    format_axis(
        grades,
        "A  Pooling live grades",
        f"Report at census {FIRST_CENSUS}",
        f"P(loss at census {SECOND_CENSUS})",
    )

    metrics = ("Detected exit", "Loss | missed report")
    for arm, offset, label, style in (
        (1, -0.15, "Equal cause detection", bar_style(0)),
        (2, 0.15, "Differential detection", bar_style(1)),
    ):
        bars = plot_axis(detection).bar(
            [offset, 1.0 + offset],
            [
                evidence.item(arm, ObservationRecord.DETECTED_EXIT),
                posterior.item(arm, ObservationRecord.MISSING, 2),
            ],
            width=0.3,
            color=[style.facecolor] * 2,
            label=label,
        )
        apply_bar_style(bars, style)
    _ = plot_axis(detection).set_xticks([0.0, 1.0], list(metrics))
    _ = plot_axis(detection).legend(frameon=False, fontsize=8)
    _ = detection.set_ylim(0, 0.72)
    format_axis(
        detection,
        "B  Equal detection totals",
        "",
        f"Probability at census {FIRST_CENSUS}",
    )

    # With a skipped visit the forecast marginalizes every possible fine report.
    # The impossible-report row has zero mass and no posterior or forecast.
    supported_reports = slice(ObservationRecord.GRADE_A, ObservationRecord.IMPOSSIBLE)
    skipped: FloatArray = (
        evidence[2, supported_reports] @ forecast[2, supported_reports]
    )
    next_census: FloatArray = np.stack(
        (
            skipped,
            forecast[2, ObservationRecord.MISSING],
            forecast[2, ObservationRecord.CONFIRMED_MIXED],
        )
    )
    for state, offset, label, style in (
        (0, -0.23, "Mixed", bar_style(2)),
        (1, 0.0, "Loss", bar_style(0)),
        (2, 0.23, "Fixation", bar_style(1)),
    ):
        bars = plot_axis(reports).bar(
            [offset, 1.0 + offset, 2.0 + offset],
            [next_census.item(record, state) for record in range(3)],
            width=0.22,
            color=[style.facecolor] * 3,
            label=label,
        )
        apply_bar_style(bars, style)
    _ = plot_axis(reports).set_xticks(
        [0.0, 1.0, 2.0], ["Skipped visit", "Missing report", "Confirmed mixed"]
    )
    _ = reports.set_ylim(0, 0.8)
    _ = plot_axis(reports).legend(frameon=False, fontsize=8)
    format_axis(
        reports,
        "C  What was observed changes the forecast",
        f"Census {FIRST_CENSUS} visit or report",
        f"Probability at census {SECOND_CENSUS}",
    )
    figure_title(
        figure,
        "What a census report preserves about the next generation",
        note="Panel C uses differential detection. Rational path enumeration checks native posterior updates.",
    )
    return figure


def write_observation_sufficiency_figure(
    output: Path, evidence: FloatArray, posterior: FloatArray, forecast: FloatArray
) -> tuple[Path, ...]:
    """Export the benchmark as PNG, SVG and vector PDF."""
    return save_figure(
        build_observation_sufficiency_figure(evidence, posterior, forecast),
        output,
        "observation-sufficiency",
    )
