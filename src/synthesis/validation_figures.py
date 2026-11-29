"""Data-bound reproductive sensitivity and exact-population validation figures."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .evolution_figures import ADDED_COST_LABEL
from .figure_style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    format_axis,
    new_figure,
    role_style,
    save_figure,
)
from .population_validation import PopulationValidation
from .reproduction import BridgeStudy
from .study import TYPE_LABELS, StudyConfig


def build_bridge_figure(bridge: BridgeStudy, config: StudyConfig) -> Figure:
    """Compare log weights and fixed-law payoff sensitivity without uncertainty claims."""
    fig = new_figure(8.5)
    moments, belief, geometric, arithmetic = [
        fig.add_subplot(2, 2, i) for i in range(1, 5)
    ]
    x = np.arange(len(TYPE_LABELS))
    _ = moments.bar(
        x - 0.18, bridge.mean_log, 0.36, color=COLORS[0], label="Log geometric"
    )
    _ = moments.bar(
        x + 0.18,
        bridge.log_mean,
        0.36,
        color="0.94",
        edgecolor=COLORS[1],
        hatch="///",
        label="Log arithmetic",
    )
    _ = moments.set_xticks(x, TYPE_LABELS, rotation=20)
    format_axis(
        moments,
        "A  Baseline EFE reproduction",
        "Inherited type",
        "Log offspring factor",
    )
    moments.margins(y=0.3)
    _ = moments.legend(frameon=False, fontsize=9)
    for i, (label, color, style, marker) in enumerate(
        zip(TYPE_LABELS, COLORS, LINESTYLES, MARKERS, strict=True)
    ):
        _ = belief.plot(
            bridge.belief_grid,
            bridge.belief_growth[:, i],
            color=color,
            linestyle=style,
            marker=marker,
            markevery=0.2,
            markersize=4,
            label=label,
        )
    format_axis(
        belief,
        "B  Belief interpolation; fixed world",
        "Weight on inherited likelihood",
        "Expected log offspring factor",
    )
    _ = belief.set_xticks([0, 0.5, 1])
    _ = belief.legend(frameon=False, fontsize=9)
    bound = max(
        float(np.max(np.abs(bridge.geometric_contrast))),
        float(np.max(np.abs(bridge.arithmetic_contrast))),
    )
    # A constant zero surface still needs a nondegenerate shared color scale.
    bound = bound if bound > 0 else np.finfo(float).eps
    for ax, values, title in (
        (geometric, bridge.geometric_contrast, "C  Log geometric contrast"),
        (arithmetic, bridge.arithmetic_contrast, "D  Log arithmetic contrast"),
    ):
        mesh = ax.pcolormesh(
            bridge.tilt_grid,
            bridge.added_cost_grid,
            values,
            shading="nearest",
            cmap="Greys",
            vmin=-bound,
            vmax=bound,
            rasterized=False,
        )
        if float(np.min(values)) < 0 < float(np.max(values)):
            _ = ax.contour(
                bridge.tilt_grid,
                bridge.added_cost_grid,
                values,
                levels=[0],
                colors="black",
                linewidths=1,
            )
        else:
            _ = ax.text(
                0.02,
                0.98,
                "No sign change",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            )
        format_axis(ax, title, "State-payoff tilt", ADDED_COST_LABEL)
        ax.grid(False)
        _ = ax.set(
            xlim=(bridge.tilt_grid[0], bridge.tilt_grid[-1]),
            ylim=(bridge.added_cost_grid[0], bridge.added_cost_grid[-1]),
        )
        if ax is arithmetic:
            bar = fig.colorbar(mesh, ax=[geometric, arithmetic], shrink=0.85)
            bar.set_label("EFE − preference-only", fontsize=9)
    _ = fig.suptitle(
        "Reproductive bridge and controlled sensitivity", fontsize=12, fontweight="bold"
    )
    _ = fig.supxlabel(
        "C–D: matched type; fixed episode laws, policies and world.\nOnly payoffs vary; positive contrast favors EFE. Black curve: null contrast (if crossed).",
        fontsize=9,
    )
    return fig


def build_population_validation_figure(
    validation: PopulationValidation, config: StudyConfig
) -> Figure:
    """Compare the exact finite law with the sampled ensemble, including absence."""
    fig = new_figure(8.5)
    pmf, trajectory, difference, absence = [
        fig.add_subplot(2, 2, i) for i in range(1, 5)
    ]
    exact = role_style("reference")
    sampled = role_style("process")
    counts = np.arange(config.exact_population_size + 1)
    _ = pmf.bar(
        counts,
        validation.sampled_focal_pmf,
        color="0.94",
        edgecolor=sampled.color,
        hatch=sampled.hatch,
        linewidth=0.7,
        label="Sampled (red, hatched)",
    )
    _ = pmf.plot(
        counts,
        validation.exact_focal_pmf,
        color=exact.color,
        linestyle="none",
        marker=exact.marker,
        markersize=4,
        label="Exact (green, circles)",
    )
    format_axis(pmf, "A  Matched-type endpoint law", "Matched count", "Probability")
    pmf.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    _ = pmf.legend(frameon=False, fontsize=9)
    times = np.arange(config.exact_generations + 1)
    sample_mean = np.mean(validation.sampled_history, axis=0)
    for i, (label, color, marker) in enumerate(
        zip(TYPE_LABELS, COLORS, MARKERS, strict=True)
    ):
        _ = trajectory.plot(
            times,
            validation.exact_mean_history[:, i],
            color=color,
            linestyle="-",
        )
        _ = trajectory.plot(
            times,
            sample_mean[:, i],
            color=color,
            linestyle="--",
            marker=marker,
            markerfacecolor="white",
            markersize=4,
            label=label,
        )
    format_axis(trajectory, "B  Mean frequencies", "Generation", "Frequency")
    lower, upper = trajectory.get_ylim()
    _ = trajectory.set_ylim(max(0.0, lower), min(1.0, upper))
    trajectory.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    _ = trajectory.legend(frameon=False, fontsize=9)
    x = np.arange(len(TYPE_LABELS))
    _ = difference.bar(x, validation.standardized_difference, color=COLORS)
    _ = difference.axhline(0, color="black", linewidth=0.8)
    bound = max(0.1, 1.15 * float(np.max(np.abs(validation.standardized_difference))))
    _ = difference.set_ylim(-bound, bound)
    format_axis(
        difference,
        "C  Endpoint mean difference",
        "Inherited type",
        "Sampled − exact (in MCSE units)",
    )
    _ = difference.set_xticks(x, TYPE_LABELS, rotation=20)
    _ = absence.bar(
        x - 0.18,
        validation.exact_absence,
        0.36,
        color=exact.color,
        label="Exact (green, solid)",
    )
    _ = absence.bar(
        x + 0.18,
        validation.sampled_absence,
        0.36,
        color="0.94",
        edgecolor=sampled.color,
        hatch=sampled.hatch,
        linewidth=0.7,
        label="Sampled (red, hatched)",
    )
    format_axis(
        absence, "D  Endpoint absence", "Inherited type", "Probability of absence"
    )
    _ = absence.set_xticks(x, TYPE_LABELS, rotation=20)
    _ = absence.set_ylim(0, 1)
    _ = absence.legend(frameon=False, fontsize=9)
    _ = fig.suptitle(
        f"Exact population validation: N={config.exact_population_size}, generations={config.exact_generations}, R={config.exact_replicates}",
        fontsize=12,
        fontweight="bold",
    )
    _ = fig.supxlabel(
        "B uses a zoomed frequency scale. Solid lines show exact means; open markers show sampled means.\n"
        "C scales endpoint differences by the exact Monte Carlo standard error (MCSE).",
        fontsize=9,
    )
    return fig


def write_validation_figures(
    bridge: BridgeStudy,
    validation: PopulationValidation,
    config: StudyConfig,
    output: Path,
) -> tuple[Path, ...]:
    """Export editable SVG text and 300 dpi PNG figures using shared typography."""
    with mpl.rc_context(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "svg.fonttype": "none",
        }
    ):
        bridge_paths = save_figure(
            build_bridge_figure(bridge, config), output, "bridge_sensitivity"
        )
        population_paths = save_figure(
            build_population_validation_figure(validation, config),
            output,
            "population_validation",
        )
    return bridge_paths + population_paths
