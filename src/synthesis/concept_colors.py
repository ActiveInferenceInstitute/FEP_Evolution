"""Shared red, green and blue meanings for conceptual scientific figures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from .concordance_canvas import ScientificCanvas

RED: Final = "#9B2F38"
GREEN: Final = "#24603D"
BLUE: Final = "#234F86"
INK: Final = "#161616"
MUTED: Final = "#494949"
RULE: Final = "#D0D0D0"
PAPER: Final = "#FFFFFF"
SHADE: Final = "#F4F4F4"
# Colour is never the only carrier of a role: each also owns a marker shape.
RED_MARKER: Final = "o"
GREEN_MARKER: Final = "s"
BLUE_MARKER: Final = "^"
ROLE_MARKERS: Final = {RED: RED_MARKER, GREEN: GREEN_MARKER, BLUE: BLUE_MARKER}


def draw_rgb_legend(
    canvas: ScientificCanvas,
    y: float,
    *,
    red: str,
    green: str,
    blue: str,
    size: float = 8.8,
) -> None:
    """Name the roles in the image and pair them with the actual plot colors."""
    roles = (
        (0.035, 0.329, RED, "RED", red),
        (0.352, 0.645, GREEN, "GREEN", green),
        (0.668, 0.966, BLUE, "BLUE", blue),
    )
    for left, right, color, name, meaning in roles:
        canvas.line(
            [left, left + 0.022], [y - 0.008, y - 0.008], color=color, width=1.7
        )
        canvas.glyph(
            left + 0.011,
            y - 0.008,
            marker=ROLE_MARKERS[color],
            color=color,
            size=4.5,
        )
        canvas.text(
            left + 0.029,
            y,
            f"{name}  {meaning}",
            color=color,
            size=size,
            role="footer",
            horizontal_bounds=(left + 0.029, right),
        )
