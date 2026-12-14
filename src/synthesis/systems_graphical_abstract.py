"""A portrait cover: the question, the model loop, nine settings and the evidence."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from .concept_colors import (
    INK,
    MODEL,
    MUTED,
    PAPER,
    PROCESS,
    REFERENCE,
    RULE,
    SHADE,
    RoleStyle,
)
from .concordance_canvas import (
    ScientificCanvas,
    layout_issues,
    new_canvas,
    vector_style,
)
from .concordance_content import AbstractPage, DomainCard, concordance_pages
from .domain_structure import DomainOutline
from .ecosystem_config import load_ecosystem_config
from .figure_style import draw_role_legend, save_figure
from .focal_type import resource_coordinates

COVER_HEIGHT: Final = 6.55
CARD_WIDTH: Final = 0.440
CARD_HEIGHT: Final = 0.060
LEFT: Final = 0.035
RIGHT: Final = 0.525
LINE: Final = 0.0235
"""Baseline pitch of cover body text, as a fraction of the cover height."""
SMALL: Final = 8.4
"""Smallest cover text in points, kept at the earlier cover's printable legibility."""
INDIVIDUALS: Final = len(load_ecosystem_config().precision)
"""Individuals of the shared-resource design, one per inherited controller type."""
SHARED_RESOURCES: Final = resource_coordinates()
"""Resource coordinates of the census state, from the configuration fields."""
REGISTRY: Final = (
    Path(__file__).resolve().parents[2] / "config/concordance_domains.json"
)


def _settings() -> int:
    """Number of classical settings declared in the domain registry."""
    try:
        return len(DomainOutline.model_validate_json(REGISTRY.read_bytes()).domains)
    except ValidationError as error:
        raise ValueError("Unreadable concordance domain registry") from error


SETTINGS: Final = _settings()
QUESTION: Final = "When do inference within a lifetime and population change across generations agree?"
EVIDENCE: Final = (
    "Analytical identity",
    "Lean proof of selected results",
    "Exact enumeration of finite laws",
    "Controlled simulation",
    "Measured: held-out mouse foraging records",
)
"""Kinds of evidence, in the order of the Abstract's Methods."""
SPECIFY: Final = (
    (REFERENCE, "Who enters each census"),
    (REFERENCE, "What is transmitted"),
    (PROCESS, "What each observer can miss"),
    (PROCESS, "The interval between censuses"),
)
"""What an empirical study must state, marked by the role of the model part it names."""
IMPLICATION: Final = "Without them, fits cannot test inheritance."
"""Closing implication for biology, as the Abstract states it."""
SECTIONS: Final = ("WITHIN A LIFETIME", "ACROSS GENERATIONS")
"""Section headings of the two process rows, in drawing order."""


@dataclass(frozen=True, slots=True)
class _Stage:
    x: float
    y: float
    title: str
    detail: str
    style: RoleStyle
    width: float = CARD_WIDTH


def _section_label(position: int) -> str:
    """Two-digit one-based section number followed by its heading."""
    return f"{position + 1:02d}  {SECTIONS[position]}"


def _stage(canvas: ScientificCanvas, stage: _Stage) -> None:
    x, y = stage.x, stage.y
    canvas.box(
        x,
        y,
        stage.width,
        CARD_HEIGHT,
        color=INK,
        fill=PAPER,
        rounding=0.008,
        linewidth=0.8,
    )
    canvas.glyph(
        x + 0.020,
        y + 0.0405,
        marker=stage.style.marker,
        color=stage.style.color,
        size=7.5,
    )
    bounds = (x + 0.038, x + stage.width - 0.012)
    canvas.text(
        bounds[0],
        y + 0.0385,
        stage.title,
        size=9.6,
        bold=True,
        color=INK,
        role="heading",
        horizontal_bounds=bounds,
        baseline=True,
    )
    canvas.text(
        bounds[0],
        y + 0.0125,
        stage.detail,
        size=SMALL,
        color=INK,
        horizontal_bounds=bounds,
        baseline=True,
    )


def _header(canvas: ScientificCanvas) -> None:
    canvas.box(0.0, 0.886, 1.0, 0.114, color=INK, fill=INK, rounding=0, linewidth=0)
    canvas.text(LEFT, 0.989, "GRAPHICAL ABSTRACT", size=SMALL, color=PAPER, bold=True)
    canvas.text(
        LEFT,
        0.966,
        "From cues to descendants",
        size=19.0,
        color=PAPER,
        bold=True,
        role="heading",
        horizontal_bounds=(LEFT, 0.965),
    )
    canvas.text(
        LEFT,
        0.911,
        QUESTION,
        size=9.4,
        color=PAPER,
        horizontal_bounds=(LEFT, 0.965),
    )


def _model(canvas: ScientificCanvas) -> None:
    """The loop: cues, belief and action within a lifetime, then reproduction."""
    first, second, third, fourth = 0.790, 0.702, 0.610, 0.526
    for stage in (
        _Stage(
            LEFT,
            first,
            "Private cues",
            "Each agent reads the shared resource.",
            PROCESS,
        ),
        _Stage(
            RIGHT,
            first,
            "GNN belief update",
            "The inherited type sets the model.",
            MODEL,
        ),
        _Stage(
            LEFT, second, "World update", "Joint actions change the resource.", PROCESS
        ),
        _Stage(
            RIGHT,
            second,
            "Policy and action",
            "Score policies, sample an action.",
            MODEL,
        ),
        _Stage(
            LEFT,
            third,
            "External offspring law",
            f"{INDIVIDUALS} individuals, {SHARED_RESOURCES} resource. Weight parents by action and resource, then sample a fixed census.",
            PROCESS,
            width=0.930,
        ),
        _Stage(
            LEFT,
            fourth,
            "Resource carried forward",
            "Stays shared at the next census.",
            REFERENCE,
        ),
        _Stage(
            RIGHT,
            fourth,
            "Inherited types",
            "Descendants inherit sampled types.",
            REFERENCE,
        ),
    ):
        _stage(canvas, stage)
    middle = CARD_HEIGHT / 2
    canvas.arrow(
        (LEFT + CARD_WIDTH + 0.003, first + middle), (RIGHT - 0.003, first + middle)
    )
    canvas.arrow(
        (RIGHT - 0.003, second + middle), (LEFT + CARD_WIDTH + 0.003, second + middle)
    )
    for x, upper, lower in (
        (0.76, first, second),
        (0.40, second, third),
        (0.76, second, third),
        (0.76, third, fourth),
    ):
        canvas.arrow((x, upper), (x, lower + CARD_HEIGHT))
    # The resource takes its own path and never passes through offspring sampling.
    canvas.line(
        [LEFT, 0.013, 0.013],
        [second + middle, second + middle, fourth + middle],
        width=0.85,
        color=INK,
    )
    canvas.arrow((0.013, fourth + middle), (LEFT - 0.002, fourth + middle))
    # Retained census state returns to the next lifetime on both edges.
    canvas.line(
        [0.985, 0.985], [fourth + middle, first + middle], color=INK, width=0.85
    )
    canvas.line(
        [RIGHT + CARD_WIDTH, 0.985], [fourth + middle] * 2, color=INK, width=0.85
    )
    canvas.arrow((0.985, first + middle), (RIGHT + CARD_WIDTH + 0.002, first + middle))
    canvas.text(LEFT, 0.873, _section_label(0), size=8.8, color=INK, bold=True)
    canvas.text(LEFT, 0.697, _section_label(1), size=8.8, color=INK, bold=True)


def _card_cell(
    canvas: ScientificCanvas, card: DomainCard, x: float, top: float
) -> None:
    width, height = 0.300, 0.082
    canvas.box(
        x,
        top - height,
        width,
        height,
        color=RULE,
        fill=SHADE,
        linewidth=0.65,
        rounding=0.006,
    )
    canvas.box(
        x + 0.010,
        top - 0.0285,
        0.046,
        0.0225,
        color=INK,
        fill=INK,
        linewidth=0,
        rounding=0.004,
    )
    canvas.text(
        x + 0.033,
        top - 0.0235,
        f".{card.section}",
        size=SMALL,
        color=PAPER,
        bold=True,
        align="center",
        baseline=True,
    )
    bounds = (x + 0.012, x + width - 0.008)
    canvas.text(
        x + 0.062,
        top - 0.0235,
        card.law,
        size=SMALL,
        bold=True,
        role="heading",
        baseline=True,
        horizontal_bounds=(x + 0.062, x + width - 0.008),
    )
    # One text per line: baselines then match in every cell whatever the glyphs.
    for row, line in enumerate(card.brief.split("\n")):
        canvas.text(
            bounds[0],
            top - 0.0495 - row * LINE,
            line,
            size=SMALL,
            baseline=True,
            horizontal_bounds=bounds,
        )


def _settings_grid(canvas: ScientificCanvas, pages: tuple[AbstractPage, ...]) -> None:
    canvas.text(
        LEFT,
        0.514,
        f"{SETTINGS} CLASSICAL SETTINGS AND WHAT THE MODELS SHOW",
        size=8.8,
        bold=True,
        role="heading",
        horizontal_bounds=(LEFT, 0.600),
    )
    canvas.text(
        0.965,
        0.514,
        "Badges mark each setting's subsection.",
        size=SMALL,
        color=MUTED,
        align="right",
        horizontal_bounds=(0.600, 0.965),
    )
    tops = (0.487, 0.399, 0.311)
    cards = sorted(
        (card for page in pages for card in page.cards), key=lambda card: card.section
    )
    for index, card in enumerate(cards):
        row, column = divmod(index, len(tops))
        _card_cell(canvas, card, LEFT + column * 0.315, tops[row])


def _evidence(canvas: ScientificCanvas) -> None:
    top, height = 0.217, 0.150
    for x, heading in (
        (LEFT, "KINDS OF EVIDENCE"),
        (RIGHT, "AN EMPIRICAL STUDY MUST SPECIFY"),
    ):
        canvas.box(
            x,
            top - height,
            CARD_WIDTH,
            height,
            color=RULE,
            fill=SHADE,
            linewidth=0.65,
            rounding=0.006,
        )
        canvas.text(
            x + 0.014,
            top - 0.006,
            heading,
            size=8.8,
            bold=True,
            role="heading",
            horizontal_bounds=(x + 0.014, x + CARD_WIDTH - 0.010),
        )
    for row, label in enumerate(EVIDENCE):
        y = top - 0.032 - row * 0.0225
        canvas.glyph(LEFT + 0.022, y - 0.0105, marker="D", color=INK, size=3.6)
        canvas.text(
            LEFT + 0.036,
            y,
            label,
            size=SMALL,
            horizontal_bounds=(LEFT + 0.036, LEFT + CARD_WIDTH - 0.010),
        )
    for row, (style, label) in enumerate(SPECIFY):
        y = top - 0.032 - row * 0.0225
        canvas.glyph(
            RIGHT + 0.022, y - 0.0105, marker=style.marker, color=style.color, size=5.0
        )
        canvas.text(
            RIGHT + 0.036,
            y,
            label,
            size=SMALL,
            horizontal_bounds=(RIGHT + 0.036, RIGHT + CARD_WIDTH - 0.010),
        )
    _implication(canvas, top)


def _implication(canvas: ScientificCanvas, top: float) -> None:
    canvas.text(
        RIGHT + 0.036,
        top - 0.035 - len(SPECIFY) * 0.0225,
        IMPLICATION,
        size=SMALL,
        color=MUTED,
        horizontal_bounds=(RIGHT + 0.036, RIGHT + CARD_WIDTH - 0.010),
    )


def _footer(canvas: ScientificCanvas) -> None:
    canvas.line([LEFT, 0.965], [0.059, 0.059], color=RULE, width=0.8)
    draw_role_legend(
        canvas,
        0.051,
        process="Process and outcome",
        reference="Retained census state",
        model="Inference and policy",
        size=SMALL,
    )


def draw_systems_graphical_abstract() -> ScientificCanvas:
    """Build the publication cover as a native vector figure."""
    canvas = new_canvas(width=7.0, height=COVER_HEIGHT)
    _header(canvas)
    _model(canvas)
    _settings_grid(canvas, concordance_pages())
    _evidence(canvas)
    _footer(canvas)
    return canvas


def write_systems_graphical_abstract(output: Path) -> tuple[Path, ...]:
    """Export the cover in PNG, editable SVG, and vector PDF."""
    with vector_style():
        canvas = draw_systems_graphical_abstract()
        issues = layout_issues(canvas)
        if issues:
            raise ValueError("Invalid cover graphical abstract: " + " | ".join(issues))
        return save_figure(canvas.figure, output, "graphical_abstract")
