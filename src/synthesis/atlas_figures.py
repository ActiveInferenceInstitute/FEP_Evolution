"""Publication figures from retained information-atlas arrays."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator

from .figure_style import (
    COLORS,
    LINESTYLES,
    bar_style,
    figure_title,
    format_axis,
    probability_colorbar,
    save_figure,
)
from .information_atlas import (
    ControllerAtlas,
    InformationAtlas,
    variational_selected_probability,
)
from .probability import FloatArray


def _heat(
    ax: Axes,
    values: FloatArray,
    x: FloatArray,
    y: FloatArray,
    title: str,
    xlabel: str,
    ylabel: str,
    *,
    diverging: bool = False,
) -> AxesImage:
    limit = float(np.max(np.abs(values)))
    image = ax.imshow(
        values,
        origin="lower",
        aspect="auto",
        extent=(
            float(x[0] - (x[1] - x[0]) / 2),
            float(x[-1] + (x[-1] - x[-2]) / 2),
            float(y[0] - (y[1] - y[0]) / 2),
            float(y[-1] + (y[-1] - y[-2]) / 2),
        ),
        cmap="Greys",
        vmin=-limit if diverging else 0,
        vmax=limit,
    )
    format_axis(ax, title, xlabel, ylabel)
    ax.grid(False)
    return image


def information_figure(atlas: InformationAtlas, output: Path) -> tuple[Path, ...]:
    """Selection KL, entropy, variational gap and common-channel contraction."""
    a = dict(atlas.arrays)
    fig: Figure = plt.figure(figsize=(10, 7.5), layout="constrained")
    axes: tuple[Axes, ...] = tuple(
        fig.add_subplot(2, 2, index) for index in range(1, 5)
    )
    selection_image = _heat(
        axes[0],
        a["selection_kl"],
        a["log_weight_ratio"],
        a["prior"],
        "A  Selection information (nats)",
        "log weight ratio",
        "ancestral first-type frequency",
    )
    _ = fig.colorbar(
        selection_image, ax=axes[0], shrink=0.78, label="Selection information (nats)"
    )
    entropy_image = _heat(
        axes[1],
        a["entropy_change"],
        a["log_weight_ratio"],
        a["prior"],
        "B  Change in Shannon entropy (nats)",
        "log weight ratio",
        "ancestral first-type frequency",
        diverging=True,
    )
    _ = fig.colorbar(
        entropy_image, ax=axes[1], shrink=0.78, label="Entropy change (nats)"
    )
    _ = axes[1].contour(
        a["log_weight_ratio"],
        a["prior"],
        a["entropy_change"],
        levels=[0],
        colors="black",
        linewidths=0.7,
    )
    ax = axes[2]
    _ = ax.plot(a["candidate"], a["variational_gap"], color=COLORS[0], linewidth=2)
    selected = variational_selected_probability()
    _ = ax.axvline(
        selected, color="0.25", linestyle="--", label=f"selected law: r = {selected:g}"
    )
    _ = ax.axhline(0, color="0.75", linewidth=0.8)
    format_axis(
        ax,
        "C  Specified variational gap",
        "candidate first-type frequency",
        "KL(candidate || selected), nats",
    )
    _ = ax.legend(
        loc="upper left", frameon=True, facecolor="white", framealpha=1.0, fontsize=8
    )
    ax = axes[3]
    for index, prior in enumerate((0.2, 0.5, 0.8)):
        _ = ax.plot(
            a["channel_noise"],
            a["channel_kl"][index],
            color=COLORS[index],
            linestyle=LINESTYLES[index],
            label=f"ancestral p = {prior}",
        )
    format_axis(
        ax,
        "D  The same channel acts on each law",
        "symmetric type-flip probability",
        "KL(K selected || K prior), nats",
    )
    _ = ax.legend(frameon=False, fontsize=8)
    figure_title(
        fig,
        "Selection information and what survives transmission",
        note="The black contour marks no entropy change. The channel acts on each distribution.",
    )
    return save_figure(fig, output, "selection-information-atlas")


def transmission_figure(atlas: InformationAtlas, output: Path) -> tuple[Path, ...]:
    """A declared mutation map can reverse fixed-weight selection gain."""
    a = dict(atlas.arrays)
    fig: Figure = plt.figure(figsize=(10, 4.2), layout="constrained")
    axes: tuple[Axes, ...] = tuple(
        fig.add_subplot(1, 2, index) for index in range(1, 3)
    )
    image = _heat(
        axes[0],
        a["net_fixed_fitness_change"],
        a["swap_probability"],
        a["prior"],
        "A  Net mean fixed-fitness change",
        "type-flip probability",
        "ancestral first-type frequency",
        diverging=True,
    )
    _ = fig.colorbar(image, ax=axes[0], shrink=0.78)
    _ = axes[0].contour(
        a["swap_probability"],
        a["prior"],
        a["net_fixed_fitness_change"],
        levels=[0],
        colors="black",
        linewidths=0.8,
    )
    witness_x = float(a["transmission_witness_kernel"][1, 0])
    witness_y = float(a["transmission_witness_prior"][0])
    _ = axes[0].scatter(
        [witness_x],
        [witness_y],
        marker="*",
        s=140,
        facecolors="white",
        edgecolors="black",
        linewidths=0.8,
        clip_on=False,
    )
    _ = axes[0].annotate(
        f"bar witness: ({witness_x:g}, {witness_y:g})",
        (witness_x, witness_y),
        xytext=(-8, 12),
        textcoords="offset points",
        ha="right",
        fontsize=8,
    )
    _ = axes[1].bar(
        ["selection", "transmission", "net change"],
        a["transmission_witness_contributions"],
        color=[COLORS[0], COLORS[1], "0.3"],
    )
    _ = axes[1].axhline(0, color="0.3", linewidth=0.8)
    prior_text = ", ".join(f"{value:g}" for value in a["transmission_witness_prior"])
    weight_text = ", ".join(f"{value:g}" for value in a["transmission_witness_fitness"])
    trait_text = ", ".join(f"{value:g}" for value in a["transmission_witness_trait"])
    kernel_text = "; ".join(
        ", ".join(f"{value:g}" for value in row)
        for row in a["transmission_witness_kernel"]
    )
    format_axis(
        axes[1],
        f"B  Retained Price partition\np=({prior_text}); w=({weight_text}); z=({trait_text})",
        f"type swap K=[{kernel_text}]",
        "change in the same fixed-fitness mean",
    )
    _ = fig.suptitle(
        "Selection-only monotonicity does not extend to arbitrary transmission",
        fontsize=13,
        fontweight="bold",
    )
    return save_figure(fig, output, "selection-transmission-boundary")


def cycling_figure(atlas: InformationAtlas, output: Path) -> tuple[Path, ...]:
    """A synthetic antisymmetric replicator has nonstationary cycling orbits."""
    a = dict(atlas.arrays)
    fig: Figure = plt.figure(figsize=(10, 4.3), layout="constrained")
    axes: tuple[Axes, ...] = tuple(
        fig.add_subplot(1, 2, index) for index in range(1, 3)
    )
    vertices: FloatArray = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    triangle = np.vstack([vertices, vertices[0]])
    _ = axes[0].plot(triangle[:, 0], triangle[:, 1], color="0.5", linewidth=1)
    for index, path in enumerate(a["rps_trajectory"]):
        xy: FloatArray = path @ vertices
        _ = axes[0].plot(
            xy[:, 0],
            xy[:, 1],
            color=COLORS[index],
            linestyle=LINESTYLES[index],
            linewidth=1.6,
        )
        _ = axes[0].scatter(xy[0, 0], xy[0, 1], color=COLORS[index], s=25)
    for index, vertex in enumerate(vertices):
        _ = axes[0].annotate(
            f"type {index + 1}",
            vertex,
            xytext=(0, -13 if index < 2 else 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    _ = axes[0].set_title(
        "A  Initial laws; dots mark starts",
        loc="left",
        fontsize=10,
        fontweight="bold",
    )
    axes[0].set_aspect("equal")
    _ = axes[0].axis("off")
    for index in range(3):
        _ = axes[1].plot(
            a["rps_time"],
            a["rps_trajectory"][0, :, index],
            color=COLORS[index],
            linestyle=LINESTYLES[index],
            label=f"type {index + 1}",
        )
    format_axis(
        axes[1],
        "B  Frequency changes without strict global progress",
        "dimensionless time",
        "population frequency",
    )
    _, top = axes[1].get_ylim()
    _ = axes[1].set_ylim(top=top + 0.075)
    _ = axes[1].legend(loc="upper center", ncols=3, frameon=False, fontsize=8)
    figure_title(
        fig,
        "Frequency cycling in an antisymmetric population game",
        note="The paths and time series come from the same specified replicator system.",
    )
    return save_figure(fig, output, "replicator-cycling-witness")


def controller_figure(controller: ControllerAtlas, output: Path) -> tuple[Path, ...]:
    """Actual GNN tables and native execution, with preferences separate from fitness."""
    a = dict(controller.arrays)
    fig: Figure = plt.figure(figsize=(10, 7.1), layout="constrained")
    axes: tuple[Axes, ...] = tuple(
        fig.add_subplot(2, 3, index) for index in range(1, 7)
    )
    panels: tuple[tuple[FloatArray, str, str, str], ...] = (
        (a["model_A"], "A  Authored likelihood A", "hidden state", "observed cue"),
        (
            a["model_B"][:, :, 0],
            "B  Transition: exploit",
            "current state",
            "next state",
        ),
        (
            a["model_B"][:, :, 1],
            "C  Transition: restore",
            "current state",
            "next state",
        ),
        (
            a["controller_beliefs"],
            "D  Native GNN posteriors",
            "hidden state",
            "observed cue",
        ),
        (
            a["controller_policies"][:, :, 1],
            "E  Probability of restoring",
            "observed cue",
            "policy precision",
        ),
    )
    for ax, (values, title, xlabel, ylabel) in zip(axes[:5], panels, strict=True):
        width, height = values.shape[1], values.shape[0]
        image = AxesImage(
            ax,
            cmap="Greys",
            norm=Normalize(vmin=0, vmax=1),
            origin="upper",
            extent=(-0.5, width - 0.5, height - 0.5, -0.5),
        )
        image.set_data(values)
        _ = ax.add_image(image)
        _ = ax.set_xlim(-0.5, width - 0.5)
        _ = ax.set_ylim(height - 0.5, -0.5)
        ax.set_aspect("auto")
        format_axis(ax, title, xlabel, ylabel)
        ax.grid(False)
        _ = ax.set_xticks(range(values.shape[1]))
        _ = ax.set_yticks(range(values.shape[0]))
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                number = values.item((row, column))
                label = Text(
                    x=column,
                    y=row,
                    text=f"{number:.2f}",
                    ha="center",
                    va="center",
                    color="white" if number > 0.57 else "black",
                    fontsize=9,
                    transform=ax.transData,
                )
                _ = ax.add_artist(label)
    probability_colorbar(fig, axes[:5], "Greys")
    _ = axes[4].set_yticklabels([f"{g:g}" for g in a["controller_precision"]])
    index: FloatArray = np.arange(a["model_D"].size, dtype=np.float64)
    prior_style, preference_style = bar_style(0), bar_style(1)
    _ = axes[5].bar(
        index - 0.18,
        a["model_D"],
        width=0.35,
        label="D: state prior (solid)",
        color=prior_style.facecolor,
        edgecolor=prior_style.edgecolor,
        hatch=prior_style.hatch,
    )
    _ = axes[5].bar(
        index + 0.18,
        a["model_C"],
        width=0.35,
        label="C: outcome preference (hatched)",
        color=preference_style.facecolor,
        edgecolor=preference_style.edgecolor,
        hatch=preference_style.hatch,
        linewidth=0.7,
    )
    format_axis(
        axes[5],
        "F  Distinct probability roles",
        "state / outcome category index",
        "probability",
    )
    axes[5].xaxis.set_major_locator(FixedLocator(list(range(index.size))))
    # Headroom keeps the two-line key clear of the tallest bar.
    _ = axes[5].set_ylim(0.0, 1.45 * float(max(a["model_D"].max(), a["model_C"].max())))
    _ = axes[5].legend(frameon=False, fontsize=8, loc="upper left")
    figure_title(
        fig,
        "How the GNN resource model maps cues to actions",
        note="A–E share a probability scale. F separates the state prior from outcome preferences.",
    )
    return save_figure(fig, output, "native-gnn-resource-controller")


def write_atlas_figures(
    atlas: InformationAtlas, controller: ControllerAtlas, output: Path
) -> tuple[Path, ...]:
    """Write all four figures in PNG, SVG and PDF from one retained array set."""
    return tuple(
        path
        for paths in (
            information_figure(atlas, output),
            transmission_figure(atlas, output),
            cycling_figure(atlas, output),
            controller_figure(controller, output),
        )
        for path in paths
    )
