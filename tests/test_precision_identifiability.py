"""Independent checks that only information crossings separate precision from utility."""

import numpy as np
import pytest

from synthesis.precision_identifiability import (
    INFORMATION_CONTRASTS,
    PAYOFF_SCALES,
    PRECISION,
    UTILITY_CONTRAST,
    choice_probability,
    precision_design_table,
    precision_designs,
)


def _numerical_information(conditions: list[tuple[float, float]]) -> np.ndarray:
    """Fisher information from finite-difference score vectors."""
    step = 1e-6
    total = np.zeros((2, 2))
    for scale, information in conditions:
        p = choice_probability(PRECISION, UTILITY_CONTRAST, scale, information)
        gradient = np.array(
            [
                (
                    choice_probability(
                        PRECISION + step, UTILITY_CONTRAST, scale, information
                    )
                    - choice_probability(
                        PRECISION - step, UTILITY_CONTRAST, scale, information
                    )
                )
                / (2 * step),
                (
                    choice_probability(
                        PRECISION, UTILITY_CONTRAST + step, scale, information
                    )
                    - choice_probability(
                        PRECISION, UTILITY_CONTRAST - step, scale, information
                    )
                )
                / (2 * step),
            ]
        )
        total += np.outer(gradient, gradient) / (p * (1 - p)) / len(conditions)
    return total


def test_payoff_crossing_alone_leaves_precision_confounded_with_utility() -> None:
    single, payoff, information, crossed = precision_designs()
    # Without an information contrast only the product is identified.
    for design in (single, payoff):
        assert design.determinant == pytest.approx(0, abs=1e-15)
        assert design.smallest_eigenvalue == pytest.approx(0, abs=1e-12)
        assert design.ridge_probability_change == 0
    # A known information contrast breaks the ridge and gives full rank.
    for design in (information, crossed):
        assert design.determinant > 1e-4
        assert design.smallest_eigenvalue > 1e-4
        assert design.ridge_probability_change > 1e-3


def test_closed_form_information_matches_finite_difference_scores() -> None:
    conditions = [(s, i) for s in PAYOFF_SCALES for i in INFORMATION_CONTRASTS]
    numerical = _numerical_information(conditions)
    crossed = precision_designs()[-1]
    assert crossed.determinant == pytest.approx(np.linalg.det(numerical), rel=1e-5)
    assert crossed.smallest_eigenvalue == pytest.approx(
        np.linalg.eigvalsh(numerical)[0], rel=1e-5
    )
    assert precision_design_table().count("\n") == 5
