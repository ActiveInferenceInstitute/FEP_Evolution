import numpy as np
import pytest
from numpy.typing import ArrayLike
from scipy.stats import binom

from synthesis.probability import ProbabilityError
from synthesis.statistics import (
    binomial_interval,
    paired_mean_difference,
    summarize_replicates,
)


def test_summary_known_reference() -> None:
    samples = [[0, 2], [2, 4], [4, 6]]
    result = summarize_replicates(samples, rng=np.random.default_rng(4))
    np.testing.assert_allclose(result.mean, [2, 4])
    np.testing.assert_allclose(result.standard_deviation, [2, 2])
    np.testing.assert_allclose(result.standard_error, [2 / np.sqrt(3)] * 2)
    np.testing.assert_allclose(result.predictive_interval.lower, [0.1, 2.1])
    np.testing.assert_allclose(result.predictive_interval.upper, [3.9, 5.9])
    assert result.replicates == 3


def test_two_replicate_bootstrap_has_known_exact_endpoints() -> None:
    result = summarize_replicates([[0], [1]], rng=np.random.default_rng(33))
    np.testing.assert_array_equal(result.mean_interval.lower, [0])
    np.testing.assert_array_equal(result.mean_interval.upper, [1])


def test_deterministic_samples_have_zero_uncertainty() -> None:
    result = summarize_replicates(np.ones((10, 2)), rng=np.random.default_rng(7))
    np.testing.assert_array_equal(result.standard_error, [0, 0])
    np.testing.assert_array_equal(result.mean_interval.lower, [1, 1])
    np.testing.assert_array_equal(result.mean_interval.upper, [1, 1])


def test_paired_resampling_preserves_covariance() -> None:
    left = np.arange(50, dtype=float)[:, None]
    result = paired_mean_difference(left, left - 2, rng=np.random.default_rng(8))
    np.testing.assert_array_equal(result.mean, [2])
    np.testing.assert_array_equal(result.standard_error, [0])
    np.testing.assert_array_equal(result.mean_interval.lower, [2])
    np.testing.assert_array_equal(result.mean_interval.upper, [2])
    independent_standard_error = np.sqrt(2 * np.var(left, ddof=1) / len(left))
    assert independent_standard_error > 2


def test_paired_swap_reverses_effect_and_bounds() -> None:
    left, right = [[1], [3], [9]], [[0], [2], [5]]
    forward = paired_mean_difference(left, right, rng=np.random.default_rng(18))
    reverse = paired_mean_difference(right, left, rng=np.random.default_rng(18))
    np.testing.assert_allclose(reverse.mean, -forward.mean)
    np.testing.assert_allclose(reverse.standard_error, forward.standard_error)
    np.testing.assert_allclose(
        reverse.mean_interval.lower, -forward.mean_interval.upper
    )
    np.testing.assert_allclose(
        reverse.mean_interval.upper, -forward.mean_interval.lower
    )


def test_multinomial_calibration_against_analytic_variance() -> None:
    probabilities = np.array([0.2, 0.3, 0.5])
    draws = np.random.default_rng(42).multinomial(40, probabilities, size=5000) / 40
    result = summarize_replicates(
        draws, bootstrap_draws=200, rng=np.random.default_rng(51)
    )
    analytic_sd = np.sqrt(probabilities * (1 - probabilities) / 40)
    np.testing.assert_allclose(result.standard_deviation, analytic_sd, rtol=0.04)
    np.testing.assert_allclose(
        result.standard_error, analytic_sd / np.sqrt(5000), rtol=0.04
    )
    assert np.all(np.abs(result.mean - probabilities) < 4 * result.standard_error)
    assert np.all(
        result.predictive_interval.upper - result.predictive_interval.lower > 0.1
    )
    assert np.all(result.mean_interval.upper - result.mean_interval.lower < 0.01)


@pytest.mark.parametrize("successes", [0, 1, 5, 9, 10])
def test_binomial_interval_inverts_exact_tail_probabilities(successes: int) -> None:
    result = binomial_interval(successes, 10)
    if successes > 0:
        assert binom.sf(successes - 1, 10, float(result.lower)) == pytest.approx(0.025)
    else:
        assert float(result.lower) == 0
        assert float(result.upper) == pytest.approx(1 - 0.025 ** (1 / 10))
    if successes < 10:
        assert binom.cdf(successes, 10, float(result.upper)) == pytest.approx(0.025)
    else:
        assert float(result.upper) == 1
        assert float(result.lower) == pytest.approx(0.025 ** (1 / 10))


@pytest.mark.parametrize(
    "samples", [[], [1, 2], [[1]], [[], []], [[1], [np.nan]], [[np.inf], [1]]]
)
def test_invalid_samples_rejected(samples: ArrayLike) -> None:
    with pytest.raises(ProbabilityError):
        summarize_replicates(samples, rng=np.random.default_rng(1))


@pytest.mark.parametrize("confidence", [0, 1, -0.1, np.nan, np.inf])
def test_invalid_confidence_rejected(confidence: float) -> None:
    with pytest.raises(ProbabilityError):
        summarize_replicates(
            [[0], [1]], confidence=confidence, rng=np.random.default_rng(1)
        )


@pytest.mark.parametrize("draws", [0, 99, 1_000_001, True])
def test_invalid_bootstrap_draws_rejected(draws: int) -> None:
    with pytest.raises(ProbabilityError):
        summarize_replicates(
            [[0], [1]], bootstrap_draws=draws, rng=np.random.default_rng(1)
        )


@pytest.mark.parametrize(
    "successes,trials", [(-1, 5), (6, 5), (0, 0), (True, 2), (1, True)]
)
def test_invalid_binomial_counts_rejected(successes: int, trials: int) -> None:
    with pytest.raises(ProbabilityError):
        binomial_interval(successes, trials)


def test_paired_shape_mismatch_rejected() -> None:
    with pytest.raises(ProbabilityError):
        paired_mean_difference(
            [[0], [1]], [[0, 1], [1, 0]], rng=np.random.default_rng(1)
        )
