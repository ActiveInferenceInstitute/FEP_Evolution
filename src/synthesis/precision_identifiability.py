"""Exact local identifiability of policy precision in a two-action softmax.

The log odds of the second action are precision times the sum of a scaled
utility contrast and a known information contrast. The per-trial Fisher
information for precision and the utility contrast shows which experimental
crossings separate the two parameters. No data are simulated or fitted.
"""

from dataclasses import dataclass
from math import exp, sqrt
from typing import Final

PRECISION: Final = 2.0
UTILITY_CONTRAST: Final = 0.5
PAYOFF_SCALES: Final = (1.0, 2.0)
INFORMATION_CONTRASTS: Final = (0.0, 0.4)
# The rival multiplies precision by this factor and divides the utility contrast
# by it, which leaves their product fixed.
RIVAL_SCALE: Final = 2.0


@dataclass(frozen=True, slots=True)
class DesignInformation:
    """Mean per-trial Fisher information over equally weighted conditions."""

    name: str
    conditions: int
    determinant: float
    smallest_eigenvalue: float
    ridge_probability_change: float


def choice_probability(
    precision: float, utility: float, scale: float, information: float
) -> float:
    """Probability of the second action under the stated softmax."""
    return 1 / (1 + exp(-precision * (scale * utility + information)))


def _design(
    name: str, conditions: tuple[tuple[float, float], ...]
) -> DesignInformation:
    aa = ab = bb = 0.0
    change = 0.0
    for scale, information in conditions:
        p = choice_probability(PRECISION, UTILITY_CONTRAST, scale, information)
        weight = p * (1 - p) / len(conditions)
        slope_precision = scale * UTILITY_CONTRAST + information
        slope_utility = PRECISION * scale
        aa += weight * slope_precision**2
        ab += weight * slope_precision * slope_utility
        bb += weight * slope_utility**2
        rival = choice_probability(
            RIVAL_SCALE * PRECISION, UTILITY_CONTRAST / RIVAL_SCALE, scale, information
        )
        change = max(change, abs(rival - p))
    determinant = aa * bb - ab**2
    trace = aa + bb
    smallest = (trace - sqrt(max(trace**2 - 4 * determinant, 0.0))) / 2
    return DesignInformation(name, len(conditions), determinant, smallest, change)


def precision_designs() -> tuple[DesignInformation, ...]:
    """Compare one condition, crossed payoffs, crossed information and both."""
    zero = INFORMATION_CONTRASTS[0]
    return (
        _design("Single condition", ((PAYOFF_SCALES[0], zero),)),
        _design("Payoff contrasts only", tuple((s, zero) for s in PAYOFF_SCALES)),
        _design(
            "Information structures only",
            tuple((PAYOFF_SCALES[0], i) for i in INFORMATION_CONTRASTS),
        ),
        _design(
            "Fully crossed",
            tuple((s, i) for s in PAYOFF_SCALES for i in INFORMATION_CONTRASTS),
        ),
    )


def precision_design_table() -> str:
    """Tabulate determinant, smallest eigenvalue and the product-ridge change."""
    rows = [
        "| Design | Conditions | Determinant | Smallest eigenvalue | Ridge change |",
        "|:----------------------------|-----------:|------------:|--------------------:|-------------:|",
    ]
    for design in precision_designs():
        cells = (
            design.name,
            str(design.conditions),
            _display(design.determinant),
            _display(design.smallest_eigenvalue),
            _display(design.ridge_probability_change),
        )
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _display(value: float) -> str:
    return "0" if abs(value) < 5e-15 else f"{value:.4g}"
