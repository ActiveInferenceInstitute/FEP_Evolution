"""Ecological population figure from retained events and independent exact laws."""

from math import sqrt
from pathlib import Path
from typing import Final

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .ecosystem_passage import PASSAGE_PROTOCOLS
from .ecosystem_plot_api import figure_text, plot_axis
from .ecosystem_types import EcosystemResult
from .figure_style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    figure_title,
    format_axis,
    new_figure,
    role_style,
    save_figure,
)
from .focal_type import focal_label, focal_type
from .interval_levels import NORMAL_INTERVAL_Z
from .probability import FloatArray

FOCAL_LABEL: Final = focal_label().capitalize()
"""Figure name of the focal inherited type, from the configuration field."""
RESOURCE_LEVELS: Final = ("scarce", "replete")
"""Names of the resource states, in the order of their state index."""
FIRST_GENERATION: Final = 1
"""Census index of the first reproductive generation, the first-passage landmark."""
FIRST_PASSAGE_GRID: Final = (2, 2)
"""Rows and columns of the first-passage figure."""
FIRST_PASSAGE_PANELS: Final = FIRST_PASSAGE_GRID[0] * FIRST_PASSAGE_GRID[1]
"""Panels of the first-passage figure, one per grid cell."""
MINUS: Final = "\u2212"


def _level(value: float) -> str:
    """A signed cue level with a typographic minus and a bare zero."""
    if value == 0:
        return f"{abs(value):g}"
    return f"{value:+g}".replace("-", MINUS)


def _index_legend(names: tuple[str, ...]) -> str:
    """Pair each state name with its index, as ``name (index) or name (index)``."""
    return " or ".join(f"{name} ({index})" for index, name in enumerate(names))


def _trajectories(ax: Axes, result: EcosystemResult, metric: str) -> None:
    arrays = dict(result.arrays)
    generations: FloatArray = np.arange(result.config.generations + 1, dtype=np.float64)
    draw = plot_axis(ax)
    observed: FloatArray
    exact: FloatArray
    if metric == "resource":
        observed = arrays["resource"]
        replete: FloatArray = arrays["exact_state_law"][:, :, 3:]
        exact = np.sum(replete, axis=2)
        title, ylabel = (
            "A  Resource persists across generations",
            "Replete resource probability",
        )
    else:
        observed = arrays["type_count"] / 2
        exact = arrays["exact_state_law"] @ np.array([0, 0.5, 1, 0, 0.5, 1])
        title, ylabel = (
            "B  Inherited controller type",
            f"{FOCAL_LABEL} frequency (precision {result.config.precision[focal_type()]:g})",
        )
    for index, arm in enumerate(result.summary.arms):
        sample: FloatArray = np.take(observed, [index], axis=0).squeeze(axis=0)
        mean: FloatArray = np.mean(sample, axis=0)
        error: FloatArray = np.std(sample, axis=0, ddof=1) / sqrt(
            result.config.replicates
        )
        lower: FloatArray = np.maximum(0, mean - NORMAL_INTERVAL_Z * error)
        upper: FloatArray = np.minimum(1, mean + NORMAL_INTERVAL_Z * error)
        exact_line: FloatArray = np.take(exact, [index], axis=0).squeeze(axis=0)
        label = arm.arm.replace("_", " ").capitalize()
        _ = draw.fill_between(
            generations,
            lower,
            upper,
            color=COLORS[index],
            alpha=0.13,
            linewidth=0,
        )
        _ = draw.plot(
            generations,
            mean,
            color=COLORS[index],
            linewidth=1.6,
            linestyle=role_style("process").linestyle,
            marker=MARKERS[index % len(MARKERS)],
            markersize=3,
            label=label,
        )
        _ = draw.plot(
            generations,
            exact_line,
            color=COLORS[index],
            linestyle=role_style("reference").linestyle,
            linewidth=1.2,
        )
    format_axis(ax, title, "Generation", ylabel)
    _ = ax.set_ylim(-0.04, 1.04)
    tick_count = min(5, result.config.generations + 1)
    positions: FloatArray = np.array(
        [
            index * result.config.generations // (tick_count - 1)
            for index in range(tick_count)
        ],
        dtype=np.float64,
    )
    _ = draw.set_xticks(positions)
    _ = draw.legend(frameon=False, fontsize=7, loc="best")


def write_ecosystem_figures(
    result: EcosystemResult, directory: Path
) -> tuple[Path, ...]:
    """Export the same retained study in PNG/SVG/PDF using shared house style."""
    fig = new_figure(6.2, w_pad=0.12)
    axes: tuple[Axes, ...] = tuple(
        fig.add_subplot(2, 2, index) for index in range(1, 5)
    )
    _trajectories(axes[0], result, "resource")
    _trajectories(axes[1], result, "type")
    summary = result.summary
    population = dict(result.arrays)["actions"].shape[-1]
    contrasts = [summary.paired_resource_effect, summary.paired_type1_effect]
    errors: FloatArray = NORMAL_INTERVAL_Z * np.array(
        [summary.paired_resource_mcse, summary.paired_type1_mcse]
    )
    contrast_axis = plot_axis(axes[2])
    policy_axis = plot_axis(axes[3])
    titles = figure_text(fig)
    # A dot plot with an explicit zero line: the second estimand is exactly zero, so
    # a bar would draw nothing.
    _ = contrast_axis.axhline(0, color="0.35", linewidth=0.8)
    _ = contrast_axis.errorbar(
        [0, 1],
        contrasts,
        yerr=errors,
        fmt="o",
        markersize=6,
        color="black",
        capsize=5,
        linewidth=1.4,
    )
    _ = axes[2].set_xlim(-0.6, 1.6)
    _ = contrast_axis.set_xticks(
        [0, 1],
        ["Mean replete\nresource", f"Final {FOCAL_LABEL.lower()}\nfrequency"],
        fontsize=8,
    )
    format_axis(
        axes[2],
        "C  Coupled minus decoupled",
        "Paired replicate estimand",
        f"Difference (points: mean ± {NORMAL_INTERVAL_Z:g} MCSE)",
    )
    arrays = dict(result.arrays)
    for kind in range(2):
        restore: FloatArray = arrays["controller_policies"][kind, :, 1]
        # The cue is nominal, so markers stand alone with no interpolating line.
        _ = policy_axis.plot(
            [0, 1],
            restore,
            color=COLORS[kind],
            linestyle="none",
            marker="o",
            label=f"Type {kind}: precision {result.config.precision[kind]:g}",
        )
        shuffled = arrays["cue_shuffled_policy"].item(kind, 1)
        _ = policy_axis.plot(
            [0, 1],
            np.full(2, shuffled, dtype=np.float64),
            color=COLORS[kind],
            linestyle=":",
            linewidth=1.7,
        )
    format_axis(
        axes[3],
        "D  Restore policy by cue",
        f"Resource cue: {_index_legend(RESOURCE_LEVELS)}",
        "Restore action probability",
    )
    _ = axes[3].set(xticks=[0, 1], ylim=(-0.04, 1.04))
    _ = policy_axis.legend(frameon=False, fontsize=7)
    _ = titles.suptitle(
        f"{population} interacting agents, ecological feedback,\nand finite reproductive inheritance",
        fontsize=12,
        fontweight="bold",
    )
    _ = titles.supxlabel(
        f"N={population}; {result.config.replicates} replicates; dashed with markers: simulation; solid: exact law; bands: ±{NORMAL_INTERVAL_Z:g} MCSE\nDotted lines in D: cue-shuffled policy. R is an external offspring law; negative EFE is a controller score.",
        fontsize=8,
    )
    return (
        *save_figure(fig, directory, "ecosystem-feedback"),
        *save_figure(
            build_cue_contrast(arrays, result.config.generations),
            directory,
            "ecosystem-cue-contrast",
        ),
        *save_figure(
            build_cue_sweep(arrays),
            directory,
            "ecosystem-cue-strength",
        ),
        *save_figure(
            build_first_passage(
                arrays, result.summary.first_passage.conditioning_horizon
            ),
            directory,
            "ecosystem-first-passage",
        ),
    )


def build_cue_contrast(arrays: dict[str, FloatArray], generations: int) -> Figure:
    """Compare the full census and two marginals at matched reference action rates."""
    reference: FloatArray = np.take(arrays["exact_state_law"], [0], axis=0).squeeze(
        axis=0
    )
    difference: FloatArray = reference - arrays["cue_shuffled_state_law"]
    steps: FloatArray = np.arange(generations + 1, dtype=np.float64)
    figure = new_figure(3.6)
    joint_axis = figure.add_subplot(1, 2, 1)
    marginal_axis = figure.add_subplot(1, 2, 2)
    joint = plot_axis(joint_axis)
    marginal = plot_axis(marginal_axis)
    joint_tv: FloatArray = 50 * np.sum(np.abs(difference), axis=1)
    _ = joint.plot(steps, joint_tv, color=COLORS[0], marker="o")
    for contrast, color, line, marker, label in (
        (np.sum(difference[:, 3:], axis=1), COLORS[1], "-", "o", "Resource repletion"),
        (
            difference @ np.array([0.0, 0.5, 1.0, 0.0, 0.5, 1.0]),
            COLORS[2],
            "--",
            "s",
            f"{FOCAL_LABEL} frequency",
        ),
    ):
        _ = marginal.plot(
            steps,
            100 * contrast,
            color=color,
            linestyle=line,
            marker=marker,
            label=label,
        )
    _ = marginal.axhline(0, color="#A0A0A0", linewidth=0.8)
    for axis in (joint_axis, marginal_axis):
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    format_axis(
        joint_axis, "A  Exact joint census law", "Generation", "Total variation (%)"
    )
    format_axis(
        marginal_axis,
        "B  Signed marginal effects",
        "Generation",
        "Difference (percentage points)",
    )
    _ = marginal.legend(frameon=False, fontsize=7.5)
    figure_title(
        figure,
        "Resource cues change the joint census under matched action rates",
        note="Exact finite laws. Signed effects subtract the cue-blind policy from the original policy.",
    )
    return figure


def build_cue_sweep(arrays: dict[str, FloatArray]) -> Figure:
    """Display equal information at opposite alignment and separate demographic effects."""
    figure = new_figure(5.1)
    strengths = arrays["sweep_strength"]
    axes = tuple(figure.add_subplot(2, 2, panel) for panel in range(1, 5))
    for axis in axes:
        draw = plot_axis(axis)
        _ = draw.axvline(0, color="#B0B0B0", linestyle=":", linewidth=0.9)
        _ = draw.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    _ = plot_axis(axes[0]).plot(
        strengths, arrays["sweep_reference_information"], color=COLORS[0], marker="o"
    )
    _ = plot_axis(axes[1]).plot(
        strengths, 100 * arrays["sweep_joint_tv"], color=COLORS[0], marker="o"
    )
    format_axis(
        axes[0], "A  Cue information", "Cue alignment", "Mutual information (nats)"
    )
    format_axis(
        axes[1], "B  Exact joint census change", "Cue alignment", "Total variation (%)"
    )
    for metric, axis, title, color in (
        (0, axes[2], "C  Resource repletion", COLORS[1]),
        (1, axes[3], f"D  Inherited {FOCAL_LABEL.lower()} frequency", COLORS[2]),
    ):
        draw = plot_axis(axis)
        exact: FloatArray = np.take(
            arrays["sweep_exact_marginal_change"], [metric], axis=1
        ).squeeze(axis=1)
        empirical: FloatArray = np.take(
            arrays["sweep_sample_marginal_change"], [metric], axis=1
        ).squeeze(axis=1)
        mcse: FloatArray = np.take(
            arrays["sweep_sample_marginal_mcse"], [metric], axis=1
        ).squeeze(axis=1)
        _ = draw.axhline(0, color="#B0B0B0", linewidth=0.8)
        _ = draw.plot(strengths, 100 * exact, color=color, linewidth=2.0)
        _ = draw.errorbar(
            [strengths.item(i) for i in range(strengths.size)],
            [100 * empirical.item(i) for i in range(empirical.size)],
            yerr=100 * NORMAL_INTERVAL_Z * mcse,
            fmt="o",
            color="#565656",
            linewidth=1.0,
            capsize=2.2,
        )
        format_axis(axis, title, "Cue alignment", "Change (percentage points)")
    figure_title(
        figure,
        "Equal cue information can yield different ecological outcomes",
        note=(
            f"{_level(strengths.item(0))} inverted, "
            f"{_level(strengths.item(int(np.argmin(np.abs(strengths)))))} uninformative, "
            f"{_level(strengths.item(-1))} authored. Lines are exact.\n"
            f"Gray points show paired event estimates ±{NORMAL_INTERVAL_Z:g} MCSE."
        ),
    )
    return figure


def build_first_passage(arrays: dict[str, FloatArray], horizon: int) -> Figure:
    """Contrast competing first exits and landmark resource evidence."""
    colors = (*COLORS, "#494949")
    styles = (*LINESTYLES, "-.")
    markers = (*MARKERS, "D")
    exact, empirical = arrays["passage_exact"], arrays["passage_empirical"]
    generations: FloatArray = np.arange(exact.shape[1], dtype=np.float64)
    fig = new_figure(5.3)
    axes = tuple(
        fig.add_subplot(*FIRST_PASSAGE_GRID, index)
        for index in range(1, FIRST_PASSAGE_PANELS + 1)
    )
    titles = (
        "A  Still mixed through each census",
        f"B  {FOCAL_LABEL} loss by census",
        f"C  {FOCAL_LABEL} fixation by census",
    )
    for category, title in enumerate(titles):
        axis = axes[category]
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        draw = plot_axis(axis)
        for arm, name in enumerate(PASSAGE_PROTOCOLS):
            _ = draw.plot(
                generations,
                100 * exact[arm, :, category],
                color=colors[arm],
                linestyle=styles[arm],
                label=name,
            )
            _ = draw.plot(
                generations + 0.075 * (arm - 1),
                100 * empirical[arm, :, category],
                color=colors[arm],
                marker=markers[arm],
                markersize=2.6,
                markerfacecolor="none",
                linestyle="None",
            )
        _ = draw.axvline(horizon, color="#646464", linewidth=0.8, linestyle=":")
        format_axis(axis, title, "Generation", "Probability (%)")
    _ = plot_axis(axes[0]).legend(frameon=False, fontsize=7.5)
    compare = plot_axis(axes[3])
    for arm, color in enumerate(colors):
        replete = arrays["passage_exact_replete"]
        numerator: FloatArray = np.array(
            [
                replete.item(arm, 0),
                replete.item(arm, 1),
                arrays["passage_exact_landmark"].item(arm, 1),
            ]
        )
        divisor: FloatArray = np.array(
            [1, exact.item(arm, FIRST_GENERATION, 0), exact.item(arm, horizon, 0)]
        )
        ratios: FloatArray = np.full(3, np.nan)
        _ = np.divide(numerator, divisor, out=ratios, where=divisor > 0)
        positions = [float(index) + 0.13 * (arm - 1) for index in range(3)]
        _ = compare.plot(
            positions,
            100 * ratios,
            color=color,
            marker=markers[arm],
            linestyle="None",
            markersize=4,
        )
    _ = compare.set_xticks(
        [0.0, 1.0, 2.0],
        [
            f"All cohorts at G{FIRST_GENERATION}",
            f"Mixed at G{FIRST_GENERATION}",
            f"Mixed through G{horizon}",
        ],
    )
    format_axis(
        axes[3],
        f"D  Resource at generation {FIRST_GENERATION}",
        "Condition",
        "Replete probability (%)",
    )
    figure_title(
        fig,
        "First loss, fixation and resource composition of surviving cohorts",
        note=(
            f"A–C show exact lines, open sampled markers, and observation limit H={horizon}.\n"
            "Protocol markers: circle authored, square inverted, triangle neutral, diamond uninformative."
        ),
    )
    return fig
