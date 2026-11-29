"""Single definition of the interval levels used by bounds, figures and prose."""

from math import log, sqrt
from typing import Final

FAMILY_ERROR_LEVEL: Final = 0.01
"""Total miss probability shared by one simultaneous Hoeffding bound."""

NORMAL_INTERVAL_Z: Final = 1.96
"""Standard-normal multiplier for the two-sided paired Monte Carlo intervals."""


def hoeffding_radius(coordinates: int, replicates: int) -> float:
    """Radius covering every coordinate at once, by a union bound over the panel."""
    if coordinates < 1 or replicates < 1:
        raise ValueError("A bound needs at least one coordinate and one replicate")
    return sqrt(log(2 * coordinates / FAMILY_ERROR_LEVEL) / (2 * replicates))
