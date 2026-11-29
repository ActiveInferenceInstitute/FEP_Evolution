"""Display the two sources of reduction error and a hidden posterior error."""

from collections.abc import Mapping
from fractions import Fraction
from typing import Final

import numpy as np
from matplotlib.figure import Figure

from .ecosystem_plot_api import plot_axis
from .figure_style import (
    COLORS,
    figure_title,
    format_axis,
    new_figure,
    role_bar_style,
)
from .probability import FloatArray
from .rg_filtering import FilterTerm

FIRST_BIN: Final = 0
"""Index of the aggregate bin whose posterior the second panel reports."""
MASKED_PROTOCOL: Final = 4
"""Index of the masked-posterior control on the protocol axis of the joint laws."""
LAG_ZERO: Final = 0
"""Index of the zero-lag entry on the lag axis of the joint laws."""
DENOMINATOR_LIMIT: Final = 1000
"""Largest denominator accepted when an outcome probability is written as a fraction."""
OUTCOME_TOLERANCE: Final = 1e-12
"""Largest departure of an outcome probability from its rational form."""


def common_outcome_probability(arrays: Mapping[str, FloatArray]) -> str:
    """The one probability both models give every outcome in the masked control.

    The exact and reduced joint laws are summed over the retained bins. The text is
    refused unless all four outcome probabilities agree, so the note cannot state
    an equality the arrays do not show.
    """
    outcomes: list[float] = []
    for name in ("filter_exact_joint", "filter_reduced_joint"):
        joint = arrays[name]
        outcomes.extend(
            sum(
                joint.item((MASKED_PROTOCOL, LAG_ZERO, bin_, outcome))
                for bin_ in range(2)
            )
            for outcome in range(2)
        )
    fraction = Fraction(outcomes[0]).limit_denominator(DENOMINATOR_LIMIT)
    if any(abs(value - float(fraction)) > OUTCOME_TOLERANCE for value in outcomes):
        raise ValueError("masked control outcomes do not share one probability")
    return str(fraction)


def build_filtering_figure(arrays: Mapping[str, FloatArray]) -> Figure:
    """Plot the measured joint error budget and the exact masked control."""
    fig = new_figure(3.6)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15])
    first = fig.add_subplot(grid[0, 0])
    second = fig.add_subplot(grid[0, 1])
    errors = plot_axis(first)
    conditionals = plot_axis(second)
    times = arrays["filter_times"]
    budgets: FloatArray = np.take(arrays["filter_budget"], [3], axis=0).squeeze(axis=0)
    for term, label, color, line, marker in (
        (FilterTerm.JOINT, "Joint error", COLORS[0], "-", "o"),
        (FilterTerm.EMISSION, "Emission contribution", COLORS[1], "--", "s"),
        (FilterTerm.FORECAST, "Forecast contribution", COLORS[2], ":", "^"),
    ):
        curve: FloatArray = np.maximum(
            np.take(budgets, [term], axis=1).squeeze(axis=1), 0
        )
        _ = errors.plot(
            times,
            curve,
            color=color,
            linestyle=line,
            marker=marker,
            # The emission term equals the joint error here: an open, larger
            # marker keeps both series visible where they coincide.
            markersize=7 if term is FilterTerm.EMISSION else 4,
            markerfacecolor="white" if term is FilterTerm.EMISSION else color,
            label=label,
        )
    format_axis(first, "A  Forecast and emission errors", "Coarse lag τ", "KL (nats)")
    _ = errors.legend(frameon=False, fontsize=7.2)
    centers = (0.0, 1.0)
    for suffix, offset, role, label in (
        ("exact", -0.16, role_bar_style("reference"), "Exact (green, solid)"),
        ("reduced", 0.16, role_bar_style("model"), "Fixed lift (blue, hatched)"),
    ):
        data = arrays["filter_" + suffix + "_joint"]
        values = [
            data.item((MASKED_PROTOCOL, LAG_ZERO, FIRST_BIN, outcome))
            / sum(
                data.item((MASKED_PROTOCOL, LAG_ZERO, bin_, outcome))
                for bin_ in range(2)
            )
            for outcome in range(2)
        ]
        _ = conditionals.bar(
            [x + offset for x in centers],
            values,
            color=role.facecolor,
            edgecolor=role.edgecolor,
            hatch=role.hatch,
            linewidth=0.7,
            width=0.30,
            label=label,
        )
    _ = conditionals.set_xticks(
        list(centers), [f"Outcome {outcome}" for outcome in range(2)]
    )
    _ = second.set_ylim(0, 0.87)
    format_axis(
        second,
        "B  Same evidence, different beliefs",
        "Observed outcome",
        f"Posterior probability of bin {FIRST_BIN}",
    )
    _ = conditionals.legend(frameon=False, fontsize=7.2)
    figure_title(
        fig,
        "Aggregating the state changes what an observation can reveal",
        note=(
            "A uses the joint approximation case. In B the models assign "
            f"probability {common_outcome_probability(arrays)} to each outcome."
        ),
    )
    return fig
