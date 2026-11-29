"""Controlled sensitivity, planning, and supervised-learning figures."""

from math import log

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter

from .extensions import ExtensionStudy
from .figure_style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    figure_title,
    format_axis,
    new_figure,
)
from .study import TYPE_LABELS, StudyConfig


def build_robustness_figure(extension: ExtensionStudy, config: StudyConfig) -> Figure:
    """Plot one-factor sensitivity and observed finite-population dispersion."""
    fig = new_figure(8.6)
    mutation = fig.add_subplot(3, 1, 1)
    reliability = fig.add_subplot(3, 1, 2)
    population = fig.add_subplot(3, 1, 3)
    for index, (label, color, style, marker) in enumerate(
        zip(TYPE_LABELS, COLORS, LINESTYLES, MARKERS, strict=True)
    ):
        _ = mutation.plot(
            extension.mutation_grid,
            extension.mutation_endpoints[:, index],
            color=color,
            linestyle=style,
            marker=marker,
            markersize=4,
            label=label,
        )
        _ = reliability.plot(
            extension.reliability_grid,
            extension.reliability_growth[:, index],
            color=color,
            linestyle=style,
            label=label,
        )
        spread = np.asarray(
            np.std(extension.population_final[:, :, index], axis=1, ddof=1),
            dtype=np.float64,
        )
        _ = population.plot(
            extension.population_sizes,
            spread,
            color=color,
            linestyle=style,
            marker=marker,
            markersize=5,
            label=label,
        )
    format_axis(
        mutation,
        f"A  Mutation: endpoints at generation {config.generations}",
        "Total off-diagonal mutation probability",
        "Genotype frequency",
    )
    _ = mutation.set_ylim(-0.025, 1.025)
    _ = mutation.legend(frameon=False, ncol=3, fontsize=9)
    format_axis(
        reliability,
        "B  Sensory reliability: physical growth",
        f"Weight on configured likelihood ({extension.reliability_grid.item(0):g} = uninformative)",
        "Expected log offspring factor",
    )
    format_axis(
        population,
        f"C  Population size: {config.replicates} replicates per setting",
        "Population size, N (log scale)",
        "Final frequency SD (sample)",
    )
    population.set_xscale("log")
    population.xaxis.set_minor_formatter(NullFormatter())
    _ = population.set_xticks(
        extension.population_sizes,
        [
            f"{extension.population_sizes.item(index):g}"
            for index in range(extension.population_sizes.size)
        ],
    )
    _ = population.set_ylim(bottom=0)
    figure_title(
        fig,
        "Sensitivity to mutation, sensory reliability and census size",
        note="Each panel varies its own input under the stated synthetic world.",
    )
    return fig


def build_learning_figure(extension: ExtensionStudy, config: StudyConfig) -> Figure:
    """Display computed contingent plans and supervised Bayesian learning traces."""
    fig = new_figure(8.6)
    planning = fig.add_subplot(3, 1, 1)
    learning = fig.add_subplot(3, 1, 2)
    prediction = fig.add_subplot(3, 1, 3)
    for action in range(extension.planning_probabilities.shape[1]):
        _ = planning.plot(
            extension.planning_horizons,
            extension.planning_probabilities[:, action],
            color=COLORS[action],
            linestyle=LINESTYLES[action],
            marker=MARKERS[action],
            label=f"Action {action}",
        )
    _ = learning.plot(extension.learning_steps, extension.learning_kl, color=COLORS[0])
    _ = prediction.plot(
        extension.learning_steps,
        extension.learning_mean_loss,
        color=COLORS[0],
        label="Learned predictive distribution",
    )
    _ = prediction.axhline(
        log(extension.learning_likelihood.shape[0]),
        color="0.4",
        linestyle="--",
        label="Uniform predictive distribution",
    )
    format_axis(
        planning,
        f"A  Contingent plans after observation {config.planning_observation}",
        "Planning horizon (steps)",
        "Initial action probability",
    )
    _ = planning.set(ylim=(0, 1), xticks=extension.planning_horizons)
    _ = planning.legend(frameon=False, ncol=2, fontsize=9)
    format_axis(
        learning,
        "B  Supervised learning: likelihood accuracy",
        "Observed state–observation pairs",
        "World-weighted KL (nats)",
    )
    _ = learning.set_ylim(bottom=0)
    format_axis(
        prediction,
        "C  Sequential prediction: cumulative mean loss",
        "Observed state–observation pairs",
        "Mean negative log probability (nats)",
    )
    _ = prediction.legend(frameon=False, fontsize=9)
    _ = prediction.set_ylim(bottom=0)
    figure_title(fig, "Planning horizons and prediction from labeled observations")
    return fig
