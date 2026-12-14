"""Explanatory diagrams for the introduction and the staged scientific methods."""

from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt

from .concept_colors import INK, MODEL, MUTED, PAPER, PROCESS, REFERENCE, RULE
from .concordance_canvas import (
    ScientificCanvas,
    layout_issues,
    new_canvas,
    vector_style,
)
from .figure_style import draw_role_legend, save_figure
from .manuscript_structure import NARRATIVE_FIGURES


def _header(canvas: ScientificCanvas, title: str, subtitle: str) -> None:
    canvas.text(0.034, 0.963, title, size=15.1, bold=True, role="heading")
    canvas.text(0.034, 0.869, subtitle, size=9.5, color=MUTED)


def _projection(canvas: ScientificCanvas) -> None:
    color = REFERENCE.color
    for index in range(3):
        y = 0.523 + 0.053 * index
        canvas.box(0.055, y - 0.01, 0.019, 0.027, color=color, fill="white")
        canvas.box(0.253, y - 0.01, 0.019, 0.027, color=color, fill=color)
    for row, column in ((0, 0), (0, 1), (1, 1), (2, 1), (2, 2)):
        canvas.box(
            0.126 + 0.024 * column,
            0.510 + 0.042 * row,
            0.023,
            0.041,
            color=color,
            fill=color if row == column else "white",
            rounding=0,
            linewidth=0.6,
        )
    canvas.arrow((0.079, 0.575), (0.120, 0.575), color=color)
    canvas.arrow((0.201, 0.575), (0.249, 0.575), color=color)


def _representation(canvas: ScientificCanvas) -> None:
    color = MODEL.color
    inputs = (0.518, 0.569, 0.620)
    for y in inputs:
        for z in (0.541, 0.597):
            canvas.line([0.405, 0.5], [y, z], color=color, width=0.65)
        canvas.node(0.405, y, color=color, radius=0.010)
    for y in (0.541, 0.597):
        canvas.line([0.5, 0.59], [y, 0.569], color=color, width=0.65)
        canvas.node(0.5, y, color=color, fill=color, radius=0.012)
    canvas.node(0.59, 0.569, color=color, radius=0.014)


def _causal_scale(canvas: ScientificCanvas) -> None:
    color = PROCESS.color
    for y in (0.523, 0.570, 0.618):
        canvas.node(0.728, y, color=color, radius=0.009)
    for start, end in ((0.523, 0.541), (0.570, 0.541), (0.570, 0.599), (0.618, 0.599)):
        canvas.line([0.741, 0.811], [start, end], color=color, width=0.65)
    for y in (0.541, 0.599):
        canvas.node(0.824, y, color=color, fill=color, radius=0.012)
        canvas.arrow((0.838, y), (0.925, y), color=color)
        canvas.node(0.939, y, color=color, radius=0.011)


PARADIGMS: Final = (
    (
        "Classical quantitative\nlaws",
        "Specify measured states and\ntransition or offspring laws\nunder biological assumptions.",
        "Recover count laws, moments\nand response to perturbation.",
        _projection,
    ),
    (
        "Learned systems\nrepresentations",
        "Learn nonlinear responses\nand latent states from\nbiological measurements.",
        "Predict held-out histories\nor perturbations.",
        _representation,
    ),
    (
        "Generative processes\nand scale",
        "Model cues, actions, and\nreproduction. Specify what\nthe coarse state retains.",
        "Test the mechanisms and which\npredictions survive reduction.",
        _causal_scale,
    ),
)
"""Representations the introduction compares, one panel each."""


def draw_introduction_paradigms() -> ScientificCanvas:
    """Show what additional information each representation makes explicit."""
    canvas = new_canvas(width=7.2, height=4.0)
    _header(
        canvas,
        f"{len(PARADIGMS)} ways to explain a biological transition",
        "How might a resource perturbation change the next census?",
    )
    for x, style, (title, body, check, draw) in zip(
        (0.032, 0.350, 0.668), (REFERENCE, MODEL, PROCESS), PARADIGMS, strict=True
    ):
        right = x + 0.300
        canvas.box(x, 0.128, 0.300, 0.648, color=RULE, fill=PAPER)
        bounds = (x + 0.018, right - 0.012)
        canvas.text(
            bounds[0],
            0.754,
            title,
            size=10.6,
            color=INK,
            bold=True,
            role="heading",
            horizontal_bounds=bounds,
        )
        canvas.glyph(
            right - 0.023, 0.712, marker=style.marker, color=style.color, size=5
        )
        draw(canvas)
        canvas.text(bounds[0], 0.492, body, size=8.85, horizontal_bounds=bounds)
        canvas.line(list(bounds), [0.340, 0.340], color=INK, width=0.65)
        canvas.text(
            bounds[0],
            0.309,
            "DISCRIMINATING TEST",
            size=7.7,
            color=INK,
            bold=True,
            role="heading",
            horizontal_bounds=bounds,
        )
        canvas.text(bounds[0], 0.250, check, size=8.65, horizontal_bounds=bounds)
    canvas.text(
        0.034,
        0.083,
        f"Compare all {len(PARADIGMS)} at the same observable, intervention and prediction horizon.",
        size=9.0,
        color=MUTED,
        role="footer",
    )
    draw_role_legend(
        canvas,
        0.043,
        process="Physical pathway",
        reference="Reference projection",
        model="Learned prediction",
        size=8.8,
    )
    return canvas


def _step(
    canvas: ScientificCanvas,
    x: float,
    bottom: float,
    width: float,
    height: float,
    label: str,
    *,
    color: str,
) -> None:
    canvas.box(x, bottom, width, height, color=RULE, fill=PAPER)
    canvas.text(
        x + width / 2,
        bottom + height - 0.024,
        label,
        size=9.35,
        align="center",
        bold=True,
        color=color,
        role="heading",
        horizontal_bounds=(x + 0.008, x + width - 0.008),
    )


def _process_lanes(canvas: ScientificCanvas) -> None:
    controller = (0.216, 0.412, 0.608)
    canvas.glyph(0.187, 0.761, marker=MODEL.marker, color=MODEL.color, size=5)
    canvas.glyph(0.246, 0.554, marker=PROCESS.marker, color=PROCESS.color, size=5)
    canvas.glyph(0.333, 0.335, marker=REFERENCE.marker, color=REFERENCE.color, size=5)
    steps = (0.036, 0.225, 0.414, 0.603, 0.792)
    canvas.text(
        0.036, 0.775, "CONTROLLER", bold=True, color=MODEL.color, role="heading"
    )
    for x, label in zip(
        controller,
        (
            "Private cue +\nagent model",
            "Posterior\nstate belief",
            "Policy scores\nand action",
        ),
        strict=True,
    ):
        _step(canvas, x, 0.647, 0.165, 0.100, label, color=MODEL.color)
    for x in controller[:-1]:
        canvas.arrow((x + 0.167, 0.699), (x + 0.194, 0.699), color=MODEL.color)
    canvas.text(
        0.036,
        0.568,
        "PHYSICAL PROCESS",
        bold=True,
        color=PROCESS.color,
        role="heading",
    )
    for x, label in zip(
        steps,
        (
            "Ancestral\ncensus",
            "Physical state\nand cue",
            "Action and\nnext state",
            "Offspring and\ntransmission",
            "Descendant\ncensus",
        ),
        strict=True,
    ):
        _step(canvas, x, 0.396, 0.170, 0.124, label, color=PROCESS.color)
    for x in steps[:-1]:
        canvas.arrow((x + 0.169, 0.458), (x + 0.190, 0.458), color=PROCESS.color)
    canvas.arrow((0.307, 0.519), (0.307, 0.646), color=PROCESS.color)
    canvas.line([0.691, 0.691, 0.499], [0.646, 0.605, 0.605], color=MODEL.color)
    canvas.arrow((0.499, 0.608), (0.499, 0.520), color=MODEL.color)


READOUTS: Final = (
    (0.032, "Whole cohort", "Count outcomes and the\nfull population at risk."),
    (
        0.350,
        "Event-conditioned paths",
        "Separate missed reports,\nskipped visits and deadlines.",
    ),
    (
        0.668,
        "Coarse readout",
        "Test aggregate dynamics and\nwhich likelihoods it retains.",
    ),
)
"""Predictions the sampling design records, one box each."""


def draw_methods_evidence_flow() -> ScientificCanvas:
    """Show causal stages and the distinct likelihoods used to score their outputs."""
    canvas = new_canvas(width=7.2, height=4.75)
    _header(
        canvas,
        "From a physical process to testable predictions",
        "Build a generation first. Then choose what the sampling design records.",
    )
    _process_lanes(canvas)
    canvas.line([0.877, 0.877, 0.180], [0.394, 0.282, 0.282], color=MUTED)
    canvas.text(
        0.036, 0.349, "WHAT THE STUDY RECORDS", bold=True, color=MUTED, role="heading"
    )
    for x, title, body in READOUTS:
        canvas.arrow((x + 0.148, 0.283), (x + 0.148, 0.238), color=MUTED)
        canvas.box(x, 0.063, 0.300, 0.173, color=RULE, fill=PAPER)
        bounds = (x + 0.018, x + 0.286)
        canvas.text(
            bounds[0],
            0.207,
            title,
            size=9.6,
            bold=True,
            color=REFERENCE.color,
            role="heading",
            horizontal_bounds=bounds,
        )
        canvas.text(bounds[0], 0.157, body, size=8.65, horizontal_bounds=bounds)
    draw_role_legend(
        canvas,
        0.047,
        process="Physical process",
        reference="Evidence check",
        model="Agent inference",
        size=8.8,
    )
    return canvas


def write_narrative_figures(output: Path) -> tuple[Path, ...]:
    """Export the main-text diagrams in three formats with rendered-text validation."""
    with vector_style():
        paths: list[Path] = []
        for stem, draw in zip(
            NARRATIVE_FIGURES,
            (draw_introduction_paradigms, draw_methods_evidence_flow),
            strict=True,
        ):
            canvas = draw()
            if issues := layout_issues(canvas):
                plt.close(canvas.figure)
                raise ValueError(stem + ": " + " | ".join(issues))
            paths.extend(save_figure(canvas.figure, output, stem))
    return tuple(paths)
