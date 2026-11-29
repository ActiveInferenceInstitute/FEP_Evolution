"""Scientific schematics and retained-data views of synthetic biological settings."""

import re
from itertools import count
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from .biological_settings import BiologicalSettingsResult
from .figure_style import panel_title, role_style
from .notation import symbols
from .probability import FloatArray

INK: Final = "#161616"
PALETTE: Final = ("#262626", "#585858", "#686868", "#333333")


class _PhenologyLabels(TypedDict):
    optimum: float


class _LifeHistoryLabels(TypedDict):
    traits: list[str]


class _FigureLabels(TypedDict):
    phenology: _PhenologyLabels
    life_history: _LifeHistoryLabels


def _symbol_tex(key: str) -> str:
    """Group catalog font commands explicitly for Matplotlib's mathtext parser."""
    tex = {symbol.key: symbol.tex for symbol in symbols()}[key]
    return re.sub(r"\\(mathbf|boldsymbol)\s*(\\[A-Za-z]+|[A-Za-z])", r"\\\1{\2}", tex)


def _axis(ax: Axes, title: str, ylabel: str, *, compact: bool) -> None:
    """Apply consistent typography without changing data or numerical limits."""
    size = 7 if compact else 9
    _ = ax.set_title(title, loc="left", fontsize=size + 1, fontweight="bold", color=INK)
    _ = ax.set_ylabel(ylabel, fontsize=size)
    ax.tick_params(labelsize=size, length=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#B6B6B6")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E4E4", linewidth=0.6)


def _stages(ax: Axes, values: FloatArray, color: str, labels: tuple[str, ...]) -> None:
    """Order the three retained stages; they are not generation trajectories.

    The stages are a real sequence, so a light dotted connector shows the order
    while the markers carry the values.
    """
    _ = ax.plot(
        np.arange(values.size),
        values,
        color=color,
        linestyle=":",
        linewidth=1.0,
        marker="o",
        markersize=6,
    )
    _ = ax.set_xticks(np.arange(values.size), labels)
    _ = ax.margins(x=0.13, y=0.22)


def _response(ax: Axes, result: BiologicalSettingsResult, *, compact: bool) -> None:
    """Display each retained multivariate response against its diagonal control."""
    response = result.arrays["lande_response"]
    diagonal = result.arrays["diagonal_G_response"]
    config = TypeAdapter(_FigureLabels).validate_python(
        result.summary["config"], strict=True
    )
    positions = np.arange(response.size)
    model = role_style("model")
    control = role_style("reference")
    for values, color, label, offset, marker, filled in (
        (
            response,
            PALETTE[2],
            f"${_symbol_tex('genetic_covariance')}{_symbol_tex('gradient')}$",
            -0.075,
            model.marker,
            True,
        ),
        (
            diagonal,
            "#818181",
            rf"$\operatorname{{diag}}({_symbol_tex('genetic_covariance')}){_symbol_tex('gradient')}$",
            0.075,
            control.marker,
            False,
        ),
    ):
        _ = ax.quiver(
            positions + offset,
            np.zeros_like(values),
            np.zeros_like(values),
            values,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=color,
            width=0.018 if compact else 0.011,
        )
        _ = ax.plot(
            positions + offset,
            values,
            marker,
            color=color,
            ms=4.5,
            linestyle="none",
            label=label,
            markerfacecolor=color if filled else "white",
        )
    _ = ax.axhline(0, color="#B6B6B6", lw=0.7, zorder=0)
    labels = tuple(
        name.replace("_", "\n") if compact else name.replace("_", "\n").capitalize()
        for name in config["life_history"]["traits"]
    )
    _ = ax.set_xticks(positions, labels)
    _ = ax.margins(x=0.18, y=0.25)
    _ = ax.legend(frameon=False, fontsize=6.5 if compact else 8, loc="upper right")


def _microbes(ax: Axes, result: BiologicalSettingsResult, *, compact: bool) -> None:
    """Plot retained generation histories and the two numerical controls."""
    for key, label, color, style in (
        ("microbial_trajectory", "Selection + mutation", PALETTE[0], "-"),
        ("microbial_selection_only_trajectory", "Selection only", "#686868", "--"),
        ("microbial_neutral_trajectory", "Neutral + mutation", "#818181", ":"),
    ):
        _ = ax.plot(
            result.arrays["microbial_generation"],
            result.arrays[key],
            label=label,
            color=color,
            ls=style,
            lw=1.5,
        )
    _ = ax.set_xlabel("Generation", fontsize=7 if compact else 9)
    _ = ax.set_ylim(0, 1.05)
    _ = ax.legend(
        frameon=False,
        fontsize=5.6 if compact else 8,
        loc="lower right",
        handlelength=1.4,
        labelspacing=0.1,
        borderaxespad=0.2,
        handleheight=0.8,
    )


def _frequencies(ax: Axes, result: BiologicalSettingsResult, *, compact: bool) -> None:
    """Bind carrier frequencies to the original and offspring arrays."""
    positions = np.arange(result.arrays["precision_traits"].size)
    _ = ax.bar(
        positions - 0.18,
        result.arrays["initial_frequencies"],
        0.36,
        color="#D6D6D6",
        label="Parents",
    )
    _ = ax.bar(
        positions + 0.18,
        result.arrays["offspring_frequencies"],
        0.36,
        color=PALETTE[3],
        label="Offspring" if compact else "Clonal",
    )
    counterfactual = (
        None if compact else result.arrays.get("counterfactual_offspring_frequencies")
    )
    if counterfactual is not None:
        _ = ax.plot(
            positions,
            counterfactual,
            linestyle="none",
            marker="D",
            color=INK,
            markerfacecolor="white",
            markeredgecolor=INK,
            label="Transmitted",
        )
    _ = ax.set_xticks(
        positions,
        [
            f"{result.arrays['precision_traits'].item(index):g}"
            for index in range(positions.size)
        ],
    )
    _ = ax.set_xlabel("Inherited policy precision", fontsize=7 if compact else 9)
    _ = ax.set_ylim(
        0,
        float(
            max(
                np.max(result.arrays["initial_frequencies"]),
                np.max(result.arrays["offspring_frequencies"]),
                np.max(counterfactual) if counterfactual is not None else 0.0,
            )
        )
        * (1.65 if compact else 1.82),
    )
    _ = ax.legend(
        frameon=False,
        fontsize=6.5 if compact else 8,
        loc="upper left",
        ncol=1 if compact else 3,
        columnspacing=0.85,
        handlelength=1.2,
    )


def build_graphical_abstract(result: BiologicalSettingsResult) -> Figure:
    """Build a compact causal schematic with four actual numerical examples."""
    fig = plt.figure(figsize=(7.1, 3.65), facecolor="white")
    _ = fig.text(
        0.035,
        0.955,
        "From individual inference to population change",
        fontsize=14,
        fontweight="bold",
        color=INK,
        va="top",
    )
    _ = fig.text(
        0.035,
        0.875,
        "Synthetic biological settings  •  explicit reproduction and inheritance",
        fontsize=8.5,
        color="#4A4A4A",
    )
    flow = fig.add_axes((0.025, 0.57, 0.95, 0.25))
    flow.set_axis_off()
    stages = (
        ("World cues", "Environment"),
        ("Policy & behavior", "Within a lifetime"),
        ("Offspring output", "External measurement"),
        ("Selection &\ntransmission", "Across generations"),
        ("Population\nresponse", "Changed trait means"),
    )
    for index, (title, subtitle) in enumerate(stages):
        x = index * 0.202
        _ = flow.add_patch(
            FancyBboxPatch(
                (x, 0.19),
                0.18,
                0.71,
                boxstyle="round,pad=0.007,rounding_size=0.025",
                linewidth=0.8,
                edgecolor="#B8B8B8",
                facecolor="#FFFFFF",
                transform=flow.transAxes,
                clip_on=False,
            )
        )
        _ = flow.text(
            x + 0.09,
            0.64,
            title,
            ha="center",
            va="center",
            fontsize=8.1,
            color=INK,
            fontweight="bold",
            transform=flow.transAxes,
        )
        _ = flow.text(
            x + 0.09,
            0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=6.4,
            color="#4A4A4A",
            transform=flow.transAxes,
        )
        if index < len(stages) - 1:
            _ = flow.add_patch(
                FancyArrowPatch(
                    (x + 0.181, 0.55),
                    (x + 0.201, 0.55),
                    arrowstyle="-|>",
                    mutation_scale=8,
                    linewidth=1,
                    color=INK,
                    transform=flow.transAxes,
                )
            )
    grid = fig.add_gridspec(
        1, 4, left=0.075, right=0.975, bottom=0.18, top=0.48, wspace=0.68
    )
    microbe, phenology, life, precision = (
        fig.add_subplot(grid[0, i]) for i in range(4)
    )
    _microbes(microbe, result, compact=True)
    _axis(microbe, "A  Microbes", "Allele frequency", compact=True)
    _stages(
        phenology,
        result.arrays["phenology_means"],
        PALETTE[1],
        ("Parents", "Select", "Young"),
    )
    _axis(phenology, "B  Flowering", "Mean date (days)", compact=True)
    _response(life, result, compact=True)
    _axis(life, "C  Life history", "Trait response", compact=True)
    _frequencies(precision, result, compact=True)
    _axis(precision, "D  Foragers", "Carrier frequency", compact=True)
    _ = fig.text(
        0.035,
        0.025,
        "Finite models connect behavior to evolution only through a declared offspring map.",
        fontsize=8.2,
        color=INK,
    )
    return fig


def build_biological_settings_figure(result: BiologicalSettingsResult) -> Figure:
    """Show one-generation selection, inheritance, and precision-carrier weights."""
    config = TypeAdapter(_FigureLabels).validate_python(
        result.summary["config"], strict=True
    )
    fig = plt.figure(figsize=(7.1, 6.4), layout="constrained", facecolor="white")
    grid = fig.add_gridspec(2, 2, hspace=0.08, wspace=0.05)
    microbe = fig.add_subplot(grid[0, 0])
    phenology = fig.add_subplot(grid[0, 1])
    life = fig.add_subplot(grid[1, 0])
    active_grid = grid[1, 1].subgridspec(2, 1, hspace=0.08)
    fitness = fig.add_subplot(active_grid[0, 0])
    precision = fig.add_subplot(active_grid[1, 0])
    _microbes(microbe, result, compact=False)
    _axis(microbe, "A  Microbial stress tolerance", "Allele frequency", compact=False)
    _stages(
        phenology,
        result.arrays["phenology_means"],
        PALETTE[1],
        ("Parents", "Selected", "Offspring"),
    )
    _ = phenology.axhline(
        config["phenology"]["optimum"],
        color="#818181",
        linestyle="--",
        linewidth=1,
        label="Environmental optimum",
    )
    _axis(phenology, "B  Plant flowering date", "Mean date (days)", compact=False)
    _ = phenology.legend(frameon=False, fontsize=8, loc="lower left")
    _ = phenology.set_xlabel(
        f"Stabilizing selection; ${_symbol_tex('breeder_response')}={_symbol_tex('heritability')}{_symbol_tex('selection_differential')}$",
        fontsize=8,
    )
    _response(life, result, compact=False)
    _axis(
        life,
        "C  Correlated life-history traits",
        "Response (standardized trait units)",
        compact=False,
    )
    _ = life.set_xlabel("Full genetic covariance versus diagonal control", fontsize=8)
    positions = np.arange(result.arrays["precision_traits"].size)
    _ = fitness.bar(
        positions, result.arrays["arithmetic_fitness"], color=PALETTE[3], width=0.6
    )
    _ = fitness.set_xticks(
        positions,
        [
            f"{result.arrays['precision_traits'].item(index):g}"
            for index in range(positions.size)
        ],
    )
    parts = count(1)
    _axis(
        fitness,
        panel_title("D", "Clonal foragers", next(parts)),
        "Mean offspring",
        compact=False,
    )
    _frequencies(precision, result, compact=False)
    _axis(
        precision,
        panel_title("D", "Selection and transmission", next(parts)),
        "Frequency",
        compact=False,
    )
    settings = result.summary["config"]
    if not isinstance(settings, dict):
        raise TypeError("Biological settings must carry one configuration each")
    _ = fig.suptitle(
        f"{len(settings)} biological settings for selection and inheritance\n"
        + "Synthetic settings and analytical predictions",
        fontsize=12,
        fontweight="bold",
        color=INK,
    )
    return fig


def write_biological_figures(
    result: BiologicalSettingsResult, output_dir: Path
) -> tuple[Path, ...]:
    """Export 300-dpi PNG and editable SVG/PDF, closing figures even on failure."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with plt.rc_context(
        {"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "DejaVu Sans"}
    ):
        for stem, builder in (
            ("graphical_abstract", build_graphical_abstract),
            ("biological_settings", build_biological_settings_figure),
        ):
            fig = builder(result)
            try:
                for suffix in ("png", "svg", "pdf"):
                    path = output_dir / f"{stem}.{suffix}"
                    fig.savefig(path, dpi=300, facecolor="white")
                    paths.append(path)
            finally:
                plt.close(fig)
    return tuple(paths)
