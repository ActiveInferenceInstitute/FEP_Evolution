"""Number formats that give every table column one representation."""

from collections.abc import Sequence
from typing import Final

MINUS: Final = "−"
"""Typographic minus used in table cells."""
MAX_DECIMALS: Final = 6
"""Most fixed decimals a configured value may need to print exactly."""


def exact_decimals(values: Sequence[float]) -> int:
    """Fewest fixed decimals that print every value of a column exactly."""
    for decimals in range(MAX_DECIMALS + 1):
        if all(abs(round(value, decimals) - value) < 1e-12 for value in values):
            return decimals
    raise ValueError(
        "Column values need more than " + str(MAX_DECIMALS) + " decimals to print"
    )


def fixed(value: float, decimals: int) -> str:
    """Fixed-decimal cell with a minus sign and no signed zero."""
    text = f"{value:.{decimals}f}"
    if float(text) == 0.0:
        return text.removeprefix("-")
    return text.replace("-", MINUS)
