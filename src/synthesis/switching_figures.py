"""Native finite switching policies and growth from retained arrays only."""

from pathlib import Path

import numpy as np

from .ecosystem_plot_api import figure_text, plot_axis
from .figure_style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    format_axis,
    new_figure,
    save_figure,
)
from .interval_levels import NORMAL_INTERVAL_Z
from .probability import FloatArray
from .switching_types import SwitchingResult

_MARKERS = (*MARKERS, "D", "v", "P", "X", "<")


def _regime(
    result: SwitchingResult, persistence: float, reliability: float, cost: float
) -> int:
    regimes = dict(result.arrays)["regimes"]
    return next(
        index
        for index in range(regimes.shape[0])
        if tuple(regimes.item((index, column)) for column in range(3))
        == (persistence, reliability, cost)
    )


def write_switching_figures(
    result: SwitchingResult, directory: Path
) -> tuple[Path, ...]:
    config, arrays = result.config, dict(result.arrays)
    fig = new_figure(6.8)
    policy_panel, growth_panel, contrast_panel = (
        fig.add_subplot(2, 2, index) for index in range(1, 4)
    )
    cost_panel = fig.add_subplot(2, 2, 4, sharey=growth_panel)
    policy_axis = plot_axis(policy_panel)
    for index, precision in enumerate(config.precision):
        policy: FloatArray = np.take(
            arrays["native_policies"], [index], axis=0
        ).squeeze(axis=0)
        switch: FloatArray = np.take(policy, [1], axis=1).squeeze(axis=1)
        # The cue is nominal, so markers stand alone, offset to keep series apart.
        _ = policy_axis.plot(
            [0.04 * (index - 1), 1 + 0.04 * (index - 1)],
            switch,
            color=COLORS[index % 3],
            linestyle="none",
            marker=_MARKERS[index],
            markersize=6,
            label=f"Precision {precision:g}",
        )
    format_axis(
        policy_panel,
        "A  Native GNN switching policy",
        "Mismatch cue",
        "Switch probability",
    )
    _ = policy_axis.set_xticks([0, 1], ["Match", "Mismatch"])
    _ = policy_panel.set_ylim(-0.04, 1.04)
    _ = policy_axis.legend(frameon=False, fontsize=8)
    native_high = config.precision.index(max(config.precision))
    fair = len(config.precision) + 1 + config.blind_switch.index(0.5)
    greedy = len(result.summary.strategies) - 1
    strategies = (
        (native_high, "Native, highest precision"),
        (fair, "Blind, fair switching"),
        (greedy, "Cue-based greedy"),
    )
    reliability_grid = sorted(config.world_reliability)
    x: FloatArray = np.asarray(reliability_grid)
    p = min(config.persistence, key=lambda value: abs(value - 0.5))
    growth_axis = plot_axis(growth_panel)
    for index, (strategy, label) in enumerate(strategies):
        y: FloatArray = np.array(
            [
                arrays["exact_growth"].item(
                    (_regime(result, p, reliability, 0.0), strategy)
                )
                for reliability in reliability_grid
            ]
        )
        _ = growth_axis.plot(
            x,
            y,
            color=COLORS[index],
            linestyle=LINESTYLES[index],
            marker=MARKERS[index],
            markersize=7 if index == 0 else 4,
            markerfacecolor="none" if index == 0 else COLORS[index],
            label=label,
        )
    format_axis(
        growth_panel,
        f"B  Cue value at persistence {p:g}",
        "World cue reliability (model fixed)",
        "Expected log abundance per step",
    )
    _ = growth_axis.set_xticks(x)
    _ = growth_axis.legend(frameon=False, fontsize=8)
    contrast_axis = plot_axis(contrast_panel)
    for index, persistence in enumerate(config.persistence):
        rows = [
            _regime(result, persistence, reliability, 0.0)
            for reliability in reliability_grid
        ]
        contrast: FloatArray = np.take(arrays["native_minus_blind_grid"], rows, axis=0)
        paired: FloatArray = np.take(arrays["paired_advantage"], rows, axis=0)
        mean: FloatArray = np.mean(paired, axis=1)
        mcse: FloatArray = np.take(arrays["paired_advantage_mcse"], rows, axis=0)
        _ = contrast_axis.errorbar(
            reliability_grid,
            [mean.item(point) for point in range(mean.size)],
            yerr=NORMAL_INTERVAL_Z * mcse,
            fmt="none",
            color=COLORS[index % 3],
            capsize=2,
            linewidth=0.9,
        )
        _ = contrast_axis.plot(
            x,
            contrast,
            color=COLORS[index % 3],
            linestyle=LINESTYLES[index % 3],
            marker=_MARKERS[index],
            markersize=4,
            label=f"Persistence {persistence:g}",
        )
    _ = contrast_axis.axhline(0.0, color="0.35", linewidth=0.8)
    format_axis(
        contrast_panel,
        "C  Best native minus blind grid",
        "World cue reliability (no cost)",
        "Log growth difference per step",
    )
    _ = contrast_axis.set_xticks(x)
    _ = contrast_axis.legend(frameon=False, fontsize=8)
    cost_axis = plot_axis(cost_panel)
    p, reliability = max(config.persistence), max(config.world_reliability)
    cost_grid = sorted(config.switch_cost)
    costs: FloatArray = np.asarray(cost_grid)
    for index, (strategy, _) in enumerate(strategies):
        growth: FloatArray = np.array(
            [
                arrays["exact_growth"].item(
                    (_regime(result, p, reliability, cost), strategy)
                )
                for cost in cost_grid
            ]
        )
        _ = cost_axis.plot(
            costs,
            growth,
            color=COLORS[index],
            linestyle=LINESTYLES[index],
            marker=MARKERS[index],
            markersize=7 if index == 0 else 4,
            markerfacecolor="none" if index == 0 else COLORS[index],
        )
    format_axis(
        cost_panel,
        f"D  Cost at persistence {p:g}, cue {reliability:g}",
        "External switching cost",
        "Expected log abundance per step",
    )
    _ = cost_axis.set_xticks(costs)
    title = figure_text(fig)
    _ = title.suptitle(
        "Phenotype switching under shared environmental histories",
        fontsize=12,
        fontweight="bold",
    )
    _ = title.supxlabel(
        "B and D share the exact growth scale and strategy key. "
        + f"C shows exact lines and paired means ±{NORMAL_INTERVAL_Z:g} MCSE.\n"
        + "The cue-based greedy series nearly coincides with the top native series.\n"
        + f"T={config.horizon} steps, {config.replicates} sampled histories, "
        + f"{result.summary.exact_history_count} enumerated histories. "
        + "The offspring law is external to GNN utility.",
        fontsize=8,
    )
    return save_figure(fig, directory, "switching-growth")
