"""Compose three vector pages of analytical recoveries and evidence."""

from pathlib import Path

import matplotlib.pyplot as plt

from .concept_colors import INK, MODEL, MUTED, PAPER, REFERENCE, RULE, SHADE
from .concordance_canvas import (
    ScientificCanvas,
    TextRole,
    layout_issues,
    new_canvas,
    vector_style,
)
from .concordance_content import AbstractPage, DomainCard, concordance_pages
from .concordance_diagrams import draw_domain
from .figure_style import draw_role_legend, save_figure
from .frontmatter import CONCORDANCE_PAGES

CARD_HEIGHT = 0.276
"""Card height as a fraction of the page, with room for the finding row."""
CARD_TOPS = (0.895, 0.613, 0.331)
"""Tops of the three cards under the compact header."""
BADGE_EXAMPLE = 3
"""Subsection ordinal used in the legend sentence that explains a badge."""


def _comparison(canvas: ScientificCanvas, card: DomainCard, top: float) -> None:
    columns = (
        (0.047, 0.319, "CLASSICAL BASELINE", card.classical, REFERENCE),
        (0.365, 0.637, "MODEL EXTENSION", card.extension, MODEL),
        (0.683, 0.954, "DISCRIMINATING TEST", card.witness, None),
    )
    for x, right, label, detail, style in columns:
        color = style.color if style else INK
        canvas.line([x, x + 0.044], [top - 0.118, top - 0.118], color=color, width=1.8)
        if style:
            canvas.glyph(
                x + 0.044, top - 0.118, marker=style.marker, color=color, size=4
            )
        canvas.text(
            x,
            top - 0.121,
            label,
            size=8.9,
            bold=True,
            color=color,
            role="heading",
            horizontal_bounds=(x, right),
        )
        canvas.text(
            x,
            top - 0.137,
            detail,
            size=9.3,
            role="body",
            horizontal_bounds=(x, right),
        )
    for separator in (0.342, 0.660):
        canvas.line(
            [separator, separator], [top - 0.186, top - 0.118], color=RULE, width=0.55
        )


def _conditions(canvas: ScientificCanvas, card: DomainCard, top: float) -> None:
    rows: tuple[tuple[float, str, str, TextRole], ...] = (
        (top - 0.220, "CONDITION", card.recovery, "condition"),
        (top - 0.237, "EVIDENCE", card.evidence, "condition"),
        (top - 0.254, "FINDING", card.finding, "finding"),
    )
    for y, label, detail, role in rows:
        canvas.text(
            0.047,
            y,
            label,
            size=8.8,
            bold=True,
            role="heading",
            horizontal_bounds=(0.047, 0.160),
        )
        canvas.text(
            0.165,
            y,
            detail,
            size=8.9,
            role=role,
            horizontal_bounds=(0.165, 0.955),
        )


def _card(canvas: ScientificCanvas, card: DomainCard, top: float) -> None:
    canvas.domain = card.key
    canvas.box(0.022, top - CARD_HEIGHT, 0.956, CARD_HEIGHT, color=RULE, linewidth=0.65)
    canvas.box(0.036, top - 0.034, 0.050, 0.028, color=INK, fill=INK, linewidth=0)
    canvas.text(
        0.061,
        top - 0.011,
        f".{card.section}",
        size=10.0,
        color=PAPER,
        align="center",
        bold=True,
        role="heading",
    )
    canvas.text(
        0.100,
        top - 0.009,
        card.title,
        size=12.3,
        bold=True,
        role="heading",
        horizontal_bounds=(0.100, 0.967),
    )
    canvas.box(
        0.036,
        top - 0.111,
        0.928,
        0.071,
        color=SHADE,
        fill=SHADE,
        linewidth=0,
    )
    draw_domain(canvas, card.key, top - 0.071)
    _comparison(canvas, card, top)
    canvas.box(
        0.036,
        top - 0.215,
        0.928,
        0.025,
        color=SHADE,
        fill=SHADE,
        linewidth=0,
    )
    canvas.text(
        0.500,
        top - 0.192,
        card.equation,
        size=10.9,
        align="center",
        role="equation",
        horizontal_bounds=(0.042, 0.958),
    )
    _conditions(canvas, card, top)
    canvas.domain = None


def _page_header(canvas: ScientificCanvas, page: AbstractPage, index: int) -> None:
    canvas.box(0, 0.921, 1, 0.079, color=INK, fill=INK, rounding=0, linewidth=0)
    canvas.text(
        0.029,
        0.992,
        "GRAPHICAL CONCORDANCE",
        size=9.2,
        bold=True,
        color=PAPER,
        role="heading",
        horizontal_bounds=(0.029, 0.845),
    )
    canvas.text(
        0.973,
        0.992,
        f"{index:02d} / {len(CONCORDANCE_PAGES):02d}",
        size=9.3,
        bold=True,
        color=PAPER,
        align="right",
        role="heading",
        horizontal_bounds=(0.855, 0.973),
    )
    canvas.text(
        0.028,
        0.968,
        page.title,
        size=22.0,
        bold=True,
        color=PAPER,
        family="DejaVu Serif",
        role="heading",
        horizontal_bounds=(0.028, 0.975),
    )
    canvas.text(
        0.030,
        0.914,
        page.subtitle,
        size=9.9,
        color=MUTED,
        horizontal_bounds=(0.030, 0.975),
    )


def _page_footer(canvas: ScientificCanvas) -> None:
    draw_role_legend(
        canvas,
        0.042,
        process="Process or observation",
        reference="Reference or check",
        model="Model or prediction",
    )
    canvas.text(
        0.035,
        0.019,
        f"A badge such as .{BADGE_EXAMPLE} marks subsection x.{BADGE_EXAMPLE} of the Introduction, Methods, Results and Discussion.",
        size=8.8,
        bold=True,
        role="footer",
        horizontal_bounds=(0.035, 0.966),
    )


def draw_concordance_page(page: AbstractPage, index: int) -> ScientificCanvas:
    """Return native artists for vector export and rendered-geometry validation."""
    canvas = new_canvas()
    _page_header(canvas, page, index)
    for card, top in zip(page.cards, CARD_TOPS, strict=True):
        _card(canvas, card, top)
    _page_footer(canvas)
    return canvas


def write_concordance_abstracts(output: Path) -> tuple[Path, ...]:
    """Export each page in PDF, PNG and SVG after checking rendered text."""
    paths: list[Path] = []
    with vector_style():
        for index, page in enumerate(concordance_pages(), start=1):
            canvas = draw_concordance_page(page, index)
            issues = layout_issues(canvas)
            if issues:
                plt.close(canvas.figure)
                raise ValueError(page.stem + ": " + "; ".join(issues[:5]))
            paths.extend(save_figure(canvas.figure, output, page.stem))
    return tuple(paths)
