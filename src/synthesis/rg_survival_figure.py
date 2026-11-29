"""Compare survival evidence and survivor composition after aggregation."""

from collections.abc import Mapping

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator

from .ecosystem_plot_api import plot_axis
from .figure_style import COLORS, figure_title, format_axis, new_figure
from .probability import FloatArray


def build_survival_figure(arrays: Mapping[str, FloatArray]) -> Figure:
    """Expose inclusion, conditional readout and fixed-lag versus iterative reduction."""
    exact = arrays["survival_exact_law"]
    reduced = arrays["survival_reduced_law"]
    figure = new_figure(6.4)
    evidence = figure.add_subplot(2, 2, 1)
    conditional = figure.add_subplot(2, 2, 2)
    steps: FloatArray = np.arange(exact.shape[1], dtype=np.float64)
    for law, label, color, style, marker in (
        (
            np.take(exact, [1], axis=0).squeeze(axis=0),
            "Higher first-step survival",
            COLORS[0],
            "-",
            "o",
        ),
        (
            np.take(exact, [2], axis=0).squeeze(axis=0),
            "Lower first-step survival",
            COLORS[1],
            "-",
            "s",
        ),
        (
            np.take(reduced, [1], axis=0).squeeze(axis=0),
            "Iterated coarse step",
            COLORS[2],
            "--",
            "^",
        ),
        (
            np.take(exact, [3], axis=0).squeeze(axis=0),
            "Matched survivor readout",
            "#555555",
            ":",
            "D",
        ),
    ):
        alive: FloatArray = np.sum(np.take(law, [0, 1], axis=1), axis=1)
        for axis, clock, values in (
            (evidence, steps, alive),
            (conditional, steps[1:], (np.take(law, [1], axis=1).ravel() / alive)[1:]),
        ):
            _ = plot_axis(axis).plot(
                clock,
                values,
                label=label,
                color=color,
                linestyle=style,
                marker=marker,
                markersize=4,
            )
    format_axis(evidence, "A  Probability of survival", "Census step", "P(alive)")
    format_axis(
        conditional,
        "B  Composition among survivors",
        "Census step",
        "P(bin B | alive)",
    )
    _ = plot_axis(evidence).legend(frameon=False, fontsize=7.2)
    cycle_axis = figure.add_subplot(2, 2, 3)
    defect_axis = figure.add_subplot(2, 2, 4)
    cycle_clock = steps[:5]
    for name, label, color, style, marker in (
        ("survival_exact_law", "Fine initial atom", COLORS[0], "-", "o"),
        ("survival_lagged_law", "Lift at each lag", COLORS[2], "--", "s"),
        ("survival_reduced_law", "Iterated coarse step", COLORS[1], ":", "^"),
    ):
        law: FloatArray = arrays[name][4, :5]
        cycle_alive: FloatArray = np.sum(law[:, :2], axis=1)
        _ = plot_axis(cycle_axis).plot(
            cycle_clock,
            law[:, 1] / cycle_alive,
            label=label,
            color=color,
            linestyle=style,
            marker=marker,
            markersize=4,
        )
    for name, label, color, marker, style, face in (
        (
            "survival_preparation_defect",
            "Fixed-lag preparation loss",
            COLORS[2],
            "s",
            "--",
            "white",
        ),
        (
            "survival_iteration_defect",
            "Repeated-reduction loss",
            COLORS[0],
            "^",
            "-",
            COLORS[0],
        ),
    ):
        signed: FloatArray = arrays[name][4, :5]
        norms: FloatArray = np.max(np.abs(signed), axis=(1, 2))
        _ = plot_axis(defect_axis).plot(
            cycle_clock,
            norms,
            label=label,
            color=color,
            linestyle=style,
            marker=marker,
            markersize=5,
            markerfacecolor=face,
        )
    for axis in (cycle_axis, defect_axis):
        _ = plot_axis(axis).axvline(2, color="#A0A0A0", linestyle=":", linewidth=1)
        _ = plot_axis(axis).set_xticks(
            [cycle_clock.item(i) for i in range(cycle_clock.size)]
        )
    # Headroom above the data keeps the legend off every trace.
    _ = plot_axis(cycle_axis).legend(frameon=False, fontsize=7.2)
    _ = plot_axis(defect_axis).legend(frameon=False, fontsize=7.2)
    _ = cycle_axis.set_ylim(-0.04, 1.6)
    cycle_axis.yaxis.set_major_locator(FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    format_axis(
        cycle_axis, "C  A lag can recover the cycle", "Census lag", "P(bin B | alive)"
    )
    format_axis(
        defect_axis,
        "D  Iterating loses hidden phase",
        "Census lag",
        "Max absolute operator entry",
    )
    figure_title(
        figure,
        "Survival evidence and the clock of a reduced process",
        note="All starts lie in bin A. Dotted lag: equal cycle evidence, different iterated readout. Signed defects add before norms.",
    )
    return figure
