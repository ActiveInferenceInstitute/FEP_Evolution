"""Population trajectories and conditional simulation uncertainty figures."""

from typing import Final

import numpy as np
from matplotlib.figure import Figure

from .experiment import Experiment
from .figure_style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    figure_title,
    format_axis,
    new_figure,
)
from .statistics import SamplingSummary
from .study import TYPE_LABELS

COSTED_ACTION: Final = 0
"""Index of the action that carries the added cost in the growth sensitivity."""
ADDED_COST_LABEL: Final = f"Added action-{COSTED_ACTION} cost"


def build_evolution_figure(result: Experiment) -> Figure:
    """Render deterministic evolution and empirical population outcome bands."""
    fig = new_figure(6.6)
    selection = fig.add_subplot(2, 2, 1)
    mutation = fig.add_subplot(2, 2, 2)
    drift = fig.add_subplot(2, 2, 3)
    cost = fig.add_subplot(2, 2, 4)
    tail = (1 - result.config.confidence) / 2
    for index, (label, color, style) in enumerate(
        zip(TYPE_LABELS, COLORS, LINESTYLES, strict=True)
    ):
        _ = selection.plot(
            result.generations,
            result.selected[:, index],
            color=color,
            linestyle=style,
            label=label,
        )
        _ = mutation.plot(
            result.generations, result.mutated[:, index], color=color, linestyle=style
        )
        quantiles = np.asarray(
            np.quantile(result.drift[:, :, index], [tail, 0.5, 1 - tail], axis=0),
            dtype=np.float64,
        )
        _ = drift.plot(
            result.generations,
            np.asarray(quantiles[1], dtype=np.float64),
            color=color,
            linestyle=style,
        )
        _ = drift.fill_between(
            result.generations,
            np.asarray(quantiles[0], dtype=np.float64),
            np.asarray(quantiles[2], dtype=np.float64),
            color=color,
            alpha=0.15,
            linewidth=0,
        )
        _ = cost.plot(
            result.cost_grid, result.cost_growth[:, index], color=color, linestyle=style
        )
    _ = selection.plot(
        result.generations,
        result.neutral[:, 0],
        color="0.45",
        linestyle="-.",
        linewidth=1,
        label="neutral: matched",
    )
    format_axis(
        selection, "A  Selection without mutation", "Generation", "Genotype frequency"
    )
    format_axis(
        mutation,
        f"B  Selection with mutation ({result.config.mutation_rate:g})",
        "Generation",
        "Genotype frequency",
    )
    format_axis(
        drift,
        f"C  Finite census (N = {result.config.population_size})",
        "Generation",
        "Genotype frequency",
    )
    format_axis(
        cost,
        "D  Action-cost sensitivity",
        f"{ADDED_COST_LABEL} (log units)",
        "Expected log offspring factor",
    )
    for ax in (selection, mutation, drift):
        _ = ax.set(
            ylim=(0, 1),
            xlim=(result.generations.item(0), result.generations.item(-1)),
        )
    _ = drift.text(
        0.02,
        0.98,
        f"Median and {result.config.confidence:.0%} outcome band",
        transform=drift.transAxes,
        va="top",
        fontsize=9,
    )
    _ = selection.legend(frameon=False, fontsize=9, loc="best")
    figure_title(
        fig,
        "Inherited sensory models under selection, mutation and drift",
        note=f"Panel C summarizes {result.config.replicates} independent simulated populations.",
    )
    return fig


def build_uncertainty_figure(
    result: Experiment,
    drift_summary: SamplingSummary,
    paired_summary: SamplingSummary,
) -> Figure:
    """Separate paired effects, predictive spread, and Monte Carlo mean error."""
    fig = new_figure(9)
    distribution = fig.add_subplot(3, 1, 1)
    intervals = fig.add_subplot(3, 1, 2)
    variance = fig.add_subplot(3, 1, 3)
    differences = result.drift[:, -1, :] - result.preference_drift[:, -1, :]
    extent = max(0.01, np.asarray(np.max(np.abs(differences)), dtype=np.float64).item())
    bins = [-extent + 2 * extent * index / 24 for index in range(25)]
    for index, (label, color, style, marker) in enumerate(
        zip(TYPE_LABELS, COLORS, LINESTYLES, MARKERS, strict=True)
    ):
        _ = distribution.hist(
            differences[:, index],
            bins=bins,
            weights=np.full(result.config.replicates, 1 / result.config.replicates),
            histtype="step",
            color=color,
            linestyle=style,
            linewidth=2.2,
            label=label,
        )
        _ = distribution.axvline(
            paired_summary.mean.item(index),
            color=color,
            linestyle=style,
            linewidth=0.8,
            alpha=0.7,
        )
        _ = intervals.hlines(
            index,
            drift_summary.predictive_interval.lower.item(index),
            drift_summary.predictive_interval.upper.item(index),
            color=color,
            linewidth=6,
            alpha=0.25,
        )
        _ = intervals.hlines(
            index,
            drift_summary.mean_interval.lower.item(index),
            drift_summary.mean_interval.upper.item(index),
            color=color,
            linewidth=2,
        )
        _ = intervals.plot(
            drift_summary.mean.item(index),
            index,
            marker=marker,
            color=color,
            markersize=6,
        )
        selected_variance = np.asarray(
            np.var(result.drift[:, :, index], axis=0, ddof=1), dtype=np.float64
        )
        neutral_variance = np.asarray(
            np.var(result.neutral_drift[:, :, index], axis=0, ddof=1), dtype=np.float64
        )
        _ = variance.plot(
            result.generations,
            selected_variance,
            color=color,
            linestyle="-",
            linewidth=2.2,
            marker=marker,
            markevery=max(1, result.config.generations // 5),
            markersize=5,
            label=f"{label}: selected",
        )
        _ = variance.plot(
            result.generations,
            neutral_variance,
            color=color,
            linestyle="--",
            linewidth=1.1,
            marker=marker,
            markerfacecolor="white",
            markevery=max(1, result.config.generations // 5),
            markersize=5,
            label=f"{label}: neutral",
        )
    format_axis(
        distribution,
        "A  Paired final-frequency differences",
        "Full EFE minus preference-only frequency",
        "Fraction of paired replicates per bin",
    )
    _ = distribution.axvline(0, color="0.4", linewidth=0.8)
    _ = distribution.plot(
        [], [], color="0.4", linewidth=0.8, label="Thin vertical lines: paired means"
    )
    _ = distribution.legend(
        frameon=False,
        fontsize=9,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
    )
    format_axis(
        intervals,
        "B  Final frequencies: outcomes versus mean uncertainty",
        "Genotype frequency",
        "",
    )
    _ = intervals.set(
        yticks=range(len(TYPE_LABELS)),
        yticklabels=TYPE_LABELS,
        ylim=(-0.6, 2.6),
        xlim=(0, 1),
    )
    _ = intervals.plot(
        [],
        [],
        color="0.4",
        linewidth=6,
        alpha=0.25,
        label=f"{drift_summary.predictive_interval.confidence:.0%} predictive interval",
    )
    _ = intervals.plot(
        [],
        [],
        color="0.2",
        linewidth=2,
        marker="o",
        label=f"Mean and {drift_summary.mean_interval.confidence:.0%} bootstrap CI",
    )
    _ = intervals.legend(
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
    )
    format_axis(
        variance,
        "C  Variation across independent populations",
        "Generation",
        "Frequency variance (sample)",
    )
    _ = variance.set_ylim(bottom=0)
    variance.margins(x=0.035)
    _ = variance.legend(
        frameon=False,
        fontsize=9,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
    )
    figure_title(
        fig,
        f"Outcome variation and precision across {result.config.replicates} populations",
        note=f"Simulated census size N = {result.config.population_size} per population.",
    )
    return fig
