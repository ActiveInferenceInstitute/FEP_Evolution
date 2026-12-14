from pathlib import Path
from typing import TYPE_CHECKING, Final

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .concept_colors import INK, MODEL, MUTED, PAPER, PROCESS, REFERENCE, RULE
from .concordance_canvas import layout_issues, new_canvas, vector_style
from .figure_style import (
    COLORS,
    LINESTYLES,
    MARKERS,
    draw_role_legend,
    figure_title,
    format_axis,
    new_figure,
    save_figure,
)
from .probability import FloatArray
from .rg_study import STATE_COUNTS

if TYPE_CHECKING:
    from .synaptic_study import SynapticStudyResult

SHOWN_ARM: Final = 0
SHOWN_REPLICATE: Final = 0
"""Arm and replicate of the adaptive run that the selection figure draws."""
RUN_ORDINAL: Final = SHOWN_REPLICATE + 1
"""One-based number of that run, as the figure text names it."""
CONTACT_TICKS: Final = [0, 4, 9, 14, 19]
"""Zero-based contact rows that carry a one-based tick label."""


def _history(ax: Axes, values: FloatArray, title: str, ylabel: str) -> None:
    cycles = np.arange(1, values.shape[2] + 1)
    for arm, label in enumerate(("Adaptive contacts", "Fixed contacts")):
        ax.plot(
            cycles,
            values[arm].mean(axis=0),
            color=COLORS[arm],
            linestyle=LINESTYLES[arm],
            marker=MARKERS[arm],
            markevery=max(1, cycles.size // 6),
            markersize=3,
            label=label,
        )
        ax.fill_between(
            cycles,
            values[arm].min(axis=0),
            values[arm].max(axis=0),
            color=COLORS[arm],
            alpha=0.12,
        )
    format_axis(ax, title, "Selection cycle", ylabel)


def _contacts(
    ax: Axes,
    contacts: FloatArray,
    weights: FloatArray,
    title: str,
    maximum: float,
    *,
    show_contacts: bool = True,
) -> None:
    if (
        contacts.shape != (20,)
        or weights.shape != (20,)
        or not np.isfinite(weights).all()
    ):
        raise ValueError("contact snapshots require 20 finite weights and assignments")
    if (
        not np.isfinite(contacts).all()
        or np.any(contacts != np.floor(contacts))
        or np.any((contacts < 0) | (contacts >= 5))
    ):
        raise ValueError("contact indices must be integers from zero through four")
    matrix = np.zeros((20, 5), dtype=np.float64)
    matrix[np.arange(20), contacts.astype(int)] = weights
    ax.imshow(
        matrix,
        cmap="Greys",
        vmin=0,
        vmax=maximum,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_title(title, fontsize=9, loc="left", fontweight="bold")
    ax.set(xlabel="Input pool", ylabel="Contact" if show_contacts else "")
    ax.set_xticks(range(5), [str(i) for i in range(1, 6)])
    if show_contacts:
        ax.set_yticks(CONTACT_TICKS, [str(tick + 1) for tick in CONTACT_TICKS])
    else:
        ax.set_yticks(CONTACT_TICKS, [])


def build_synaptic_selection(result: "SynapticStudyResult") -> Figure:
    arrays = result.arrays
    precision = arrays["log_precision"][SHOWN_ARM, SHOWN_REPLICATE]
    assignments = arrays["assignments"][SHOWN_ARM, SHOWN_REPLICATE]
    cycles = precision.shape[0]
    fig = new_figure(9.3, w_pad=0.1)
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.2])
    heat = fig.add_subplot(grid[0, :2])
    score = fig.add_subplot(grid[0, 2:])
    heldout = fig.add_subplot(grid[1, :2])
    alignment = fig.add_subplot(grid[1, 2:])
    mesh = heat.imshow(
        precision.T,
        aspect="auto",
        origin="lower",
        extent=(0.5, cycles + 0.5, 0.5, 20.5),
        cmap="Greys",
    )
    format_axis(heat, f"A  Adaptive run {RUN_ORDINAL}", "Selection cycle", "Contact")
    heat.set_yticks([1, 5, 10, 15, 20])
    heat.grid(False)
    fig.colorbar(mesh, ax=heat, label="Log precision", shrink=0.75, pad=0.05)
    _history(
        score, arrays["training_logscore"], "B  Training sequence", "Log score (nats)"
    )
    score.legend(frameon=False, fontsize=8)
    _history(
        heldout, arrays["heldout_logscore"], "C  Held-out sequence", "Log score (nats)"
    )
    for arm in range(2):
        heldout.scatter(
            [cycles],
            [arrays["shuffled_endpoint_logscore"][arm].mean()],
            marker="x",
            color=COLORS[arm],
            zorder=5,
            s=45,
        )
    heldout.text(
        0.03, 0.03, "× shuffled endpoint", transform=heldout.transAxes, fontsize=8
    )
    _history(
        alignment,
        arrays["cyclic_alignment"],
        "D  Best cyclic alignment",
        "Aligned-contact fraction",
    )
    alignment.set_ylim(-0.03, 1.03)
    for i, requested in enumerate((1, 2, 32, 48)):
        cycle = min(requested, cycles)
        ax = fig.add_subplot(grid[2, i])
        _contacts(
            ax,
            assignments[cycle - 1],
            np.ones(20),
            f"{'EFGH'[i]}  Cycle {cycle}",
            1,
            show_contacts=i == 0,
        )
    figure_title(
        fig,
        "Contact adaptation and native GNN phase inference",
        note=f"Lines show replicate means. Bands show the full replicate range.\nE–H show contact assignments in adaptive run {RUN_ORDINAL} (black: assigned input pool, white: not assigned).",
    )
    return fig


def build_synaptic_sequence(result: "SynapticStudyResult") -> Figure:
    arrays = result.arrays
    fig = new_figure(8.0)
    axes = [fig.add_subplot(3, 2, i) for i in range(1, 7)]
    pairs = (
        (
            "phase_activity",
            "phase_activity",
            "Presynaptic activity",
            "Phase",
            "Greys",
        ),
        (
            "first_observations",
            "final_observations",
            "Synaptic input",
            "Contact",
            "Greys",
        ),
        (
            "first_beliefs",
            "final_beliefs",
            "Posterior phase law",
            "Phase",
            "Greys",
        ),
    )
    for row, (first, last, label, ylabel, cmap) in enumerate(pairs):
        limits = (
            (0.0, 1.0)
            if row == 2
            else (
                min(float(arrays[first].min()), float(arrays[last].min())),
                max(float(arrays[first].max()), float(arrays[last].max())),
            )
        )
        for col, key in enumerate((first, last)):
            ax = axes[row * 2 + col]
            data = arrays[key].T
            ax.imshow(
                data,
                aspect="auto",
                origin="lower",
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
                extent=(0.5, data.shape[1] + 0.5, 0.5, data.shape[0] + 0.5),
            )
            cycle = ("first cycle", "final cycle")[col]
            format_axis(
                ax,
                f"{'ABCDEF'[row * 2 + col]}  {label}, {cycle}",
                "Lifetime time step" if row == 2 else "",
                ylabel,
            )
            ax.grid(False)
        _ = fig.colorbar(
            axes[2 * row].images[0],
            ax=axes[2 * row : 2 * row + 2],
            shrink=0.8,
            label=("Activity", "Observed signal", "Probability")[row],
        )
    figure_title(
        fig,
        "How contact changes alter sequence inference",
        note=f"Adaptive run {RUN_ORDINAL} shares input activity across cycles.\nThe posterior is computed before the corresponding precision update.",
    )
    return fig


def plot_synaptic_study(result: "SynapticStudyResult", outdir: Path) -> list[Path]:
    paths: list[Path] = []
    with mpl.rc_context({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42}):
        for build, stem in (
            (build_synaptic_selection, "synaptic_selection"),
            (build_synaptic_sequence, "synaptic_sequence"),
        ):
            paths.extend(save_figure(build(result), outdir, stem))
    return paths


def build_spm_reference(arrays: dict[str, FloatArray]) -> Figure:
    contacts, precision, score = arrays["G"], arrays["H"], arrays["F"].reshape(-1)
    if (
        contacts.shape != precision.shape
        or contacts.ndim != 2
        or contacts.shape[0] != 20
        or contacts.shape[1] != score.size
        or score.size == 0
    ):
        raise ValueError(
            "SPM reference requires G/H shaped (20, cycles) and F matching cycles"
        )
    if not np.isfinite(precision).all() or not np.isfinite(score).all():
        raise ValueError("SPM precision and evidence must be finite")
    weights = np.exp(precision)
    if not np.isfinite(weights).all():
        raise ValueError("SPM precision exponentiation overflowed")
    fig = new_figure(6.7)
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.2])
    heat = fig.add_subplot(grid[0, :2])
    evidence = fig.add_subplot(grid[0, 2:])
    mesh = heat.imshow(
        precision,
        aspect="auto",
        origin="lower",
        cmap="Greys",
        extent=(0.5, score.size + 0.5, 0.5, 20.5),
    )
    format_axis(heat, "A  Stored posterior log precision", "Cycle", "Contact")
    heat.grid(False)
    fig.colorbar(mesh, ax=heat, shrink=0.75)
    evidence.plot(np.arange(1, score.size + 1), score - score[0], color=COLORS[0])
    format_axis(
        evidence,
        "B  Stored evidence-bound gain",
        "Cycle",
        "ELBO − first-cycle ELBO (nats)",
    )
    for i, requested in enumerate((1, 2, 32, 48)):
        cycle = min(requested, score.size)
        ax = fig.add_subplot(grid[1, i])
        _contacts(
            ax,
            contacts[:, cycle - 1] - 1,
            weights[:, cycle - 1],
            f"{'CDEF'[i]}  Cycle {cycle}",
            float(weights.max()),
        )
    fig.suptitle(
        "Distributed SPM reference; not exact published trace",
        fontsize=11,
        fontweight="bold",
    )
    fig.supxlabel(
        "Saved DEM_Dendrites.mat: artifact replot, not a fresh SPM run.\nA: log precision; C–F: contact weights exp(log precision), shared grayscale.",
        fontsize=8,
    )
    return fig


def plot_spm_reference(arrays: dict[str, FloatArray], outdir: Path) -> list[Path]:
    with mpl.rc_context({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42}):
        return list(
            save_figure(
                build_spm_reference(arrays), outdir, "spm_distributed_reference"
            )
        )


def plot_multiscale_structure(outdir: Path) -> list[Path]:
    with vector_style():
        canvas = new_canvas(width=7.0, height=6.3)
        canvas.text(
            0.037,
            0.959,
            "Model–phenotype feedback and scale reduction",
            size=15.0,
            bold=True,
            role="heading",
            horizontal_bounds=(0.037, 0.963),
        )
        canvas.text(
            0.037,
            0.897,
            "Follow observation and behavior within a lifetime. Then compare the scale constructions.",
            size=9.2,
            color=MUTED,
            horizontal_bounds=(0.037, 0.963),
        )
        for y, h, lines in (
            (
                0.715,
                0.126,
                (
                    (0.811, "Slow generative-model parameters", MODEL.color, True),
                    (
                        0.768,
                        "Inherited structure and contact arrangement",
                        MUTED,
                        False,
                    ),
                ),
            ),
            (
                0.370,
                0.173,
                (
                    (0.517, "Fast phenotype and inference", INK, True),
                    (0.478, "Observations and behavior", PROCESS.color, False),
                    (
                        0.437,
                        "Posterior beliefs under the agent model",
                        MODEL.color,
                        False,
                    ),
                ),
            ),
        ):
            canvas.box(0.228, y, 0.544, h, color=RULE, fill=PAPER)
            for dy, label, color, bold in lines:
                canvas.text(
                    0.500,
                    dy,
                    label,
                    size=10.0 if bold else 9.5,
                    color=color,
                    bold=bold,
                    align="center",
                    role="heading" if bold else "body",
                    horizontal_bounds=(0.245, 0.755),
                )
        canvas.arrow((0.383, 0.544), (0.383, 0.714), color=PROCESS.color, curve=-0.22)
        canvas.arrow((0.617, 0.715), (0.617, 0.543), color=MODEL.color, curve=-0.22)
        canvas.text(
            0.332,
            0.659,
            "Accumulated\nevidence",
            color=PROCESS.color,
            size=9.2,
            align="right",
            horizontal_bounds=(0.037, 0.332),
        )
        canvas.text(
            0.668,
            0.659,
            "Top-down\nconstraints",
            color=MODEL.color,
            size=9.2,
            horizontal_bounds=(0.668, 0.963),
        )
        canvas.text(
            0.037,
            0.326,
            "Scale constructions with different claims",
            size=11.5,
            bold=True,
            role="heading",
        )
        for x, style, heading, body in (
            (
                0.037,
                MODEL,
                "Particular partition",
                "External, sensory, active and internal roles.\nDependencies constrain grouping. Slow variables\nretain parameters and initial states.",
            ),
            (
                0.509,
                REFERENCE,
                "Coordinate grouping in finite RG",
                f"{' → '.join(map(str, STATE_COUNTS))} states with explicit time rescaling.\nClosure is checked against fine dynamics.\nBlanket identification needs separate evidence.",
            ),
        ):
            bounds = (x + 0.014, x + 0.438)
            canvas.box(x, 0.113, 0.454, 0.165, color=RULE, fill=PAPER)
            canvas.glyph(
                x + 0.431, 0.244, marker=style.marker, color=style.color, size=5
            )
            canvas.text(
                bounds[0],
                0.255,
                heading,
                size=9.9,
                color=style.color,
                bold=True,
                role="heading",
                horizontal_bounds=bounds,
            )
            canvas.text(bounds[0], 0.218, body, size=8.85, horizontal_bounds=bounds)
        canvas.text(
            0.037,
            0.087,
            "The arrows describe the tested model. The fitness lemma requires a separate derivation.",
            size=8.65,
            color=MUTED,
            role="footer",
            horizontal_bounds=(0.037, 0.963),
        )
        draw_role_legend(
            canvas,
            0.045,
            process="Evidence and behavior",
            reference="Retained-state check",
            model="Model and inference",
        )
        if issues := layout_issues(canvas):
            raise ValueError("Invalid multiscale diagram: " + " | ".join(issues))
        return list(save_figure(canvas.figure, outdir, "multiscale_structure"))
