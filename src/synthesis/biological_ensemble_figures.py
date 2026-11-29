import json
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from pydantic import TypeAdapter
from typing_extensions import TypedDict

from .biological_ensembles import EnsembleConfig
from .biological_figures import PALETTE
from .biological_settings import BiologicalSettingsResult
from .figure_style import (
    LINESTYLES,
    MARKERS,
    figure_title,
    format_axis,
    new_figure,
    role_style,
    save_figure,
)
from .probability import FloatArray

STANDARD_ERROR_WIDTH: Final = 1.0
"""Extent of the point error bars on each side, in Monte Carlo standard errors."""


def _axis(ax: Axes, title: str, ylabel: str, *, compact: bool) -> None:
    format_axis(ax, title, "", ylabel)
    ax.tick_params(labelsize=7 if compact else 9)


class _Life(TypedDict):
    traits: list[str]
    genetic_covariance: list[list[float]]
    beta: list[float]


class _Phenology(TypedDict):
    mean: float
    optimum: float
    phenotypic_variance: float
    heritability: float
    selection_width_squared: float


class _Agent(TypedDict):
    precisions: list[float]


class _Biology(TypedDict):
    life_history: _Life
    phenology: _Phenology
    active_inference: _Agent


def build_population_figure(result: BiologicalSettingsResult) -> Figure:
    cfg = EnsembleConfig.model_validate_json(json.dumps(result.summary["config"]))
    bio = TypeAdapter(_Biology).validate_python(result.summary["biological_config"])
    fig = new_figure(7.2)
    fig.set_size_inches(8.4, 7.2)
    grid = fig.add_gridspec(2, 2)
    axes = {(r, c): fig.add_subplot(grid[r, c]) for r in range(2) for c in range(2)}
    times = np.arange(cfg.generations + 1)
    simulated, analytic = role_style("process"), role_style("reference")
    tail = (1 - cfg.coverage) / 2
    microbial = result.arrays["microbial_samples"]
    for arm, label in enumerate(
        ("Selection + mutation", "Selection only", "Neutral + mutation")
    ):
        color = (PALETTE[0], PALETTE[2], "#818181")[arm]
        mean: FloatArray = microbial[arm].mean(axis=0)
        bounds: FloatArray = np.quantile(microbial[arm], [tail, 1 - tail], axis=0)
        axes[0, 0].plot(
            times,
            mean,
            color=color,
            ls=simulated.linestyle,
            marker=MARKERS[arm],
            markevery=max(1, cfg.generations // 5),
            markersize=3,
            label=label,
        )
        axes[0, 0].fill_between(times, *bounds, color=color, alpha=0.14)
        axes[0, 0].plot(
            times,
            result.arrays["microbial_reference"][arm],
            color=color,
            ls=analytic.linestyle,
            lw=0.8,
            label="Analytical reference (solid)" if arm == 0 else None,
        )
    _axis(
        axes[0, 0], "A  Microbial stress-tolerance allele", "Frequency", compact=False
    )
    axes[0, 0].set(xlabel="Generation", ylim=(-0.02, 1.02))
    axes[0, 0].legend(frameon=False, fontsize=7)
    for carrier, precision in enumerate(bio["active_inference"]["precisions"]):
        values = result.arrays["forager_samples"][:, :, carrier]
        color = plt.get_cmap("Greys")(
            0.43
            + 0.47 * carrier / max(1, len(bio["active_inference"]["precisions"]) - 1)
        )
        axes[0, 1].plot(
            times,
            values.mean(axis=0),
            color=color,
            ls=simulated.linestyle,
            marker=MARKERS[carrier % len(MARKERS)],
            markevery=max(1, cfg.generations // 5),
            markersize=3,
            label=f"Precision {precision:g}",
        )
        axes[0, 1].fill_between(
            times,
            *np.quantile(values, [tail, 1 - tail], axis=0),
            color=color,
            alpha=0.15,
        )
        axes[0, 1].plot(
            times,
            result.arrays["forager_reference"][:, carrier],
            color=color,
            ls=analytic.linestyle,
            lw=0.8,
            label="Analytical reference (solid)" if carrier == 0 else None,
        )
    _axis(
        axes[0, 1],
        "B  Inherited forager policy precision",
        "Carrier frequency",
        compact=False,
    )
    axes[0, 1].set(xlabel="Generation", ylim=(-0.02, 1.02))
    axes[0, 1].legend(frameon=False, fontsize=7)
    p = bio["phenology"]
    target = (
        p["heritability"]
        * p["phenotypic_variance"]
        * (p["optimum"] - p["mean"])
        / (p["phenotypic_variance"] + p["selection_width_squared"])
    )
    responses = result.arrays["phenology_responses"]
    axes[1, 0].hist(responses, bins=25, color=PALETTE[1], alpha=0.75)
    axes[1, 0].axvline(
        target, color="black", ls=analytic.linestyle, label="Analytical target (solid)"
    )
    axes[1, 0].axvline(
        responses.mean(),
        color=PALETTE[1],
        ls=simulated.linestyle,
        lw=2,
        label="Replicate mean (dashed)",
    )
    _axis(
        axes[1, 0],
        "C  Inherited flowering-date response",
        "Replicate populations",
        compact=False,
    )
    axes[1, 0].set_xlabel("Offspring minus parental mean (days)")
    axes[1, 0].legend(loc="upper left", frameon=False, fontsize=7)
    genetic: FloatArray = np.asarray(bio["life_history"]["genetic_covariance"])
    targets = (
        genetic @ bio["life_history"]["beta"],
        np.diag(genetic) * bio["life_history"]["beta"],
    )
    for arm, label in enumerate(("Full genetic covariance", "Diagonal control")):
        values = result.arrays["life_history_responses"][arm]
        positions = np.arange(values.shape[1]) + (arm - 0.5) * 0.22
        bounds = np.quantile(values, [tail, 1 - tail], axis=0)
        color = (PALETTE[2], "#818181")[arm]
        axes[1, 1].hlines(
            positions, bounds[0], bounds[1], color=color, lw=4, alpha=0.28
        )
        axes[1, 1].errorbar(
            values.mean(axis=0),
            positions,
            xerr=STANDARD_ERROR_WIDTH
            * values.std(axis=0, ddof=1)
            / np.sqrt(cfg.replicates),
            fmt=MARKERS[arm],
            color=color,
            capsize=3,
            label=label,
        )
        axes[1, 1].scatter(
            targets[arm],
            positions,
            marker="|",
            s=100,
            color="black",
            zorder=4,
            label="Analytical target" if arm == 0 else None,
        )
    axes[1, 1].axvline(0, color="#AAAAAA", lw=0.7)
    axes[1, 1].set_yticks(
        np.arange(genetic.shape[0]),
        [
            name.replace("_", "\n").capitalize()
            for name in bio["life_history"]["traits"]
        ],
    )
    axes[1, 1].set_ylim(-0.55, genetic.shape[0] - 0.45)
    _axis(axes[1, 1], "D  Correlated trait inheritance", "", compact=False)
    axes[1, 1].set_xlabel("Offspring minus parental mean (trait units)")
    axes[1, 1].legend(frameon=False, fontsize=7)
    figure_title(
        fig,
        f"Selection and inheritance across {cfg.replicates} simulated populations",
        note=(
            f"Microbes N={cfg.microbial_population}  ·  Foragers N={cfg.forager_population}  ·  Trait cohorts N={cfg.trait_population}\n"
            f"Bands and wide bars cover the central {100 * cfg.coverage:g}% of populations. Solid thin lines are deterministic references; dashed lines are simulated means.\n"
            f"In D, points show means ± {STANDARD_ERROR_WIDTH:g} Monte Carlo SE and black ticks mark analytical targets."
        ),
    )
    return fig


def build_mechanism_figure(result: BiologicalSettingsResult) -> Figure:
    cfg = EnsembleConfig.model_validate_json(json.dumps(result.summary["config"]))
    bio = TypeAdapter(_Biology).validate_python(result.summary["biological_config"])
    fig = new_figure(7.0, w_pad=0.3)
    fig.set_size_inches(8.4, 7.0)
    grid = fig.add_gridspec(2, 2)
    axes = {(r, c): fig.add_subplot(grid[r, c]) for r in range(2) for c in range(2)}
    individuals = result.arrays["phenology_individuals"]
    bins = [
        float(value)
        for value in np.linspace(float(individuals.min()), float(individuals.max()), 35)
    ]
    for values, color, style, label in zip(
        individuals,
        ("#818181", PALETTE[1], PALETTE[0]),
        LINESTYLES,
        ("Parents", "Selected parents", "Offspring"),
        strict=True,
    ):
        axes[0, 0].hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            color=color,
            linestyle=style,
            lw=1.5,
            label=label,
        )
    _axis(
        axes[0, 0],
        "A  Selection differs from inheritance",
        "Density per day",
        compact=False,
    )
    axes[0, 0].set_xlabel("Flowering date (days)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    breeding = result.arrays["life_history_breeding_values"]
    axes[0, 1].scatter(
        breeding[0, :, 0],
        breeding[0, :, 1],
        s=4,
        color=PALETTE[2],
        alpha=0.12,
        rasterized=True,
    )
    for population, color, marker, label in (
        (0, "black", "o", "Parent mean"),
        (1, PALETTE[0], "X", "Selected breeding mean"),
    ):
        center: FloatArray = breeding[population].mean(axis=0)
        axes[0, 1].scatter(
            center[0],
            center[1],
            s=75 if population == 0 else 55,
            facecolors="none" if population == 0 else color,
            edgecolors=color,
            marker=marker,
            label=label,
        )
    _axis(
        axes[0, 1],
        "B  Parental breeding values",
        bio["life_history"]["traits"][1].replace("_", " ").capitalize(),
        compact=False,
    )
    axes[0, 1].set_xlabel(
        bio["life_history"]["traits"][0].replace("_", " ").capitalize()
    )
    axes[0, 1].legend(frameon=False, fontsize=7)
    fitness = result.arrays["forager_fitness_surface"]
    advantage = fitness[:, :, -1] - fitness[:, :, 0]
    limit = max(float(np.max(np.abs(advantage))), np.finfo(float).eps)
    mesh = axes[1, 0].pcolormesh(
        cfg.cue_strengths,
        cfg.additional_costs,
        advantage,
        cmap="Greys",
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
        shading="nearest",
    )
    fig.colorbar(
        mesh,
        ax=axes[1, 0],
        label="Offspring gain, high minus low",
        shrink=0.8,
        pad=0.04,
    )
    _axis(
        axes[1, 0],
        "C  Native GNN cue–cost response surface",
        "Additional final-action cost (log units)",
        compact=False,
    )
    axes[1, 0].set_xlabel(
        f"Cue strength ({cfg.cue_strengths[-1]:g} = configured likelihood)"
    )
    for carrier, precision in enumerate(bio["active_inference"]["precisions"]):
        color = plt.get_cmap("Greys")(
            0.43
            + 0.47 * carrier / max(1, len(bio["active_inference"]["precisions"]) - 1)
        )
        axes[1, 1].plot(
            cfg.additional_costs,
            fitness[:, -1, carrier],
            ls=LINESTYLES[carrier % len(LINESTYLES)],
            marker=MARKERS[carrier % len(MARKERS)],
            ms=3,
            color=color,
            label=f"Precision {precision:g}",
        )
    _axis(
        axes[1, 1],
        "D  Carrier offspring trade-offs",
        "Arithmetic mean offspring",
        compact=False,
    )
    axes[1, 1].set_xlabel(f"Additional cost at cue strength {cfg.cue_strengths[-1]:g}")
    axes[1, 1].legend(frameon=False, fontsize=7)
    fig.suptitle(
        "Biological mechanisms and ecological sensitivity\nSynthetic observations; explicit inheritance; actual native GNN action scoring",
        fontsize=12,
        fontweight="bold",
    )
    fig.supxlabel(
        f"A–B: first predeclared replicate, {cfg.trait_population} individuals (not pooled replicates).\nC–D: exact episode enumeration; cost changes offspring output after behavior is chosen.",
        fontsize=8,
    )
    return fig


def write_ensemble_figures(
    result: BiologicalSettingsResult, output: Path
) -> tuple[Path, ...]:
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with plt.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        for name, builder in (
            ("biological_populations", build_population_figure),
            ("biological_mechanisms", build_mechanism_figure),
        ):
            paths.extend(save_figure(builder(result), output, name))
    return tuple(paths)
