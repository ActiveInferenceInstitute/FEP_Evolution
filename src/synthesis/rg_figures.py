import math
from pathlib import Path
from sys import float_info

import matplotlib as mpl
import numpy as np
from matplotlib.colors import SymLogNorm
from matplotlib.figure import Figure

from .figure_style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    format_axis,
    new_figure,
    save_figure,
)
from .rg_study import SECOND_STEP_RATIO, RGStudyResult


def build_rg_flow(result: RGStudyResult) -> Figure:
    arrays = result.arrays
    fig = new_figure(6.6)
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.2])
    matrices = [arrays[f"{level}_generator"] for level in ("fine", "level1", "level2")]
    bound = max(float(np.max(np.abs(matrix))) for matrix in matrices)
    norm = SymLogNorm(max(bound / 50, float_info.min), vmin=-bound, vmax=bound)
    axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
    for i, (ax, matrix) in enumerate(zip(axes, matrices, strict=True)):
        ax.imshow(matrix, cmap="Greys", norm=norm, interpolation="nearest")
        ax.set_title(
            f"{'ABC'[i]}  {matrix.shape[0]} states",
            loc="left",
            fontsize=10,
            fontweight="bold",
        )
        ax.set(xlabel="Source state", ylabel="Target state")
        ax.set_xticks(range(matrix.shape[0]))
        ax.set_yticks(range(matrix.shape[0]))
        ax.tick_params(labelsize=8)
    decades = [
        math.pow(10.0, power) for power in range(math.floor(math.log10(bound)) + 1)
    ]
    colorbar = fig.colorbar(
        axes[0].images[0], ax=axes, shrink=0.75, label="Rate per level time unit"
    )
    # Ticks inside the linear zone near zero collide; keep 0 and whole decades.
    ticks_signed = [-value for value in reversed(decades)] + [0.0] + decades
    colorbar.set_ticks(ticks_signed)
    colorbar.set_ticklabels(
        [f"{value:g}".replace("-", "\u2212") for value in ticks_signed]
    )
    colorbar.minorticks_off()
    spectrum = fig.add_subplot(grid[1, :])
    scales = result.summary["time_scales"]
    if not isinstance(scales, list) or len(scales) != 3:
        raise ValueError("RG time_scales must contain three positive values")
    for i, level in enumerate(("fine", "level1", "level2")):
        factor = scales[i]
        if not isinstance(factor, (float, int)) or factor <= 0:
            raise ValueError("RG time_scales must contain three positive values")
        rates = -arrays[f"{level}_eigenvalues"] / factor
        spectrum.scatter(
            rates,
            i + 0.10 * (-1.0) ** np.arange(rates.size),
            color=COLORS[i],
            marker=MARKERS[i],
            s=36,
            zorder=3,
        )
    sizes = [
        arrays[f"{level}_eigenvalues"].size for level in ("fine", "level1", "level2")
    ]
    spectrum.set_yticks([0, 1, 2], [f"{size} states" for size in sizes])
    spectrum.set_ylim(-0.5, 2.5)
    spectrum.set_xscale("symlog", linthresh=0.5)
    fine_rates = np.sort(-arrays["fine_eigenvalues"])
    ticks = [0.0, float(fine_rates[1]), float(fine_rates[2]), float(fine_rates[4])]
    spectrum.set_xticks(ticks, [f"{value:g}" for value in ticks])
    spectrum.set_xlim(-float(fine_rates[1]) * 0.12, float(fine_rates[-1]) * 1.13)
    _ = spectrum.axvline(ticks[1], color="0.45", linestyle=":", linewidth=0.9)
    format_axis(
        spectrum,
        "D  Retained spectrum in common physical time",
        "Relaxation rate per fine-time unit (symlog)",
        "Reduction level",
    )
    fig.suptitle(
        f"Generator renormalization: {' → '.join(map(str, sizes))} states",
        fontsize=12,
        fontweight="bold",
    )
    fig.supxlabel(
        "A–C share a signed log color scale. D removes clock rescaling for comparison.\n"
        "The dotted guide marks the retained slow mode. Vertical offsets separate modes within each row.",
        fontsize=8,
    )
    return fig


def build_rg_validation(result: RGStudyResult) -> Figure:
    arrays = result.arrays
    fig = new_figure(8.4)
    axes = [fig.add_subplot(3, 2, i) for i in range(1, 7)]
    times = arrays["times"]
    for key, label, color, style, marker in zip(
        ("exact_error", "nonlumpable_error", "moran_error"),
        ("Exact hierarchy", "Unequal hidden rates", "Moran count bins"),
        COLORS,
        LINESTYLES,
        MARKERS,
        strict=True,
    ):
        axes[0].plot(
            times,
            arrays[key],
            color=color,
            linestyle=style,
            marker=marker,
            markersize=4,
            label=label,
        )
    format_axis(
        axes[0],
        "A  Held-out propagation",
        "Coarse time τ",
        "Worst initial-state TV error",
    )
    axes[0].legend(frameon=False, fontsize=7)
    for key, label, index in (
        ("nonlumpable_semigroup_defect", "Unequal hidden rates", 1),
        ("moran_semigroup_defect", "Moran count bins", 2),
    ):
        axes[1].plot(
            times,
            arrays[key],
            color=COLORS[index],
            linestyle=LINESTYLES[index],
            marker=MARKERS[index],
            markersize=4,
            label=label,
        )
    format_axis(
        axes[1],
        "B  Memory witness",
        f"First coarse step τ (second step {SECOND_STEP_RATIO:g}τ)",
        "Semigroup defect (TV)",
    )
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].plot(
        times, arrays["memory_norm"], color=COLORS[1], marker="o", markersize=3
    )
    format_axis(
        axes[2],
        "C  Discarded dynamics",
        "Coarse time τ",
        "Memory-kernel norm (per squared coarse time)",
    )
    axes[3].bar(
        arrays["moran_counts"], arrays["moran_stationary"], color=COLORS[2], width=0.8
    )
    format_axis(
        axes[3],
        "D  Exact Moran stationary law",
        "Type-A population count",
        "Probability",
    )
    axes[3].set_xticks(list(range(0, len(arrays["moran_counts"]), 2)))
    matrix = arrays["moran_generator"]
    bound = float(np.max(np.abs(matrix)))
    for ax, values, label in (
        (axes[4], matrix, "E  Moran count generator"),
        (axes[5], arrays["moran_coarse_generator"], "F  Approximate coarse generator"),
    ):
        mesh = ax.imshow(
            values, cmap="Greys", vmin=-bound, vmax=bound, interpolation="nearest"
        )
        ax.set_title(label, loc="left", fontsize=9, fontweight="bold")
        ax.set(xlabel="Source state / bin", ylabel="Target state / bin")
        if values.shape[0] == 2:
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
    fig.colorbar(mesh, ax=axes[4:], shrink=0.7, label="Rate per level time unit")
    fig.suptitle(
        "Propagation and memory after coarse graining", fontsize=12, fontweight="bold"
    )
    fig.supxlabel(
        "Moran binning is approximate: matching stationarity does not preserve transient dynamics.\nTV = total variation; values shown without a display floor or fitted correction.",
        fontsize=8,
    )
    return fig


def plot_rg_study(result: RGStudyResult, outdir: Path) -> list[Path]:
    paths: list[Path] = []
    with mpl.rc_context({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42}):
        for build, stem in (
            (build_rg_flow, "rg_scale_flow"),
            (build_rg_validation, "rg_closure_validation"),
        ):
            paths.extend(save_figure(build(result), outdir, stem))
    return paths
