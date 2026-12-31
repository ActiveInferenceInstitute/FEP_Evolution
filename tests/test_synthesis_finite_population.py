import numpy as np
import pytest
from numpy.typing import ArrayLike

from synthesis.finite_population import (
    FinitePopulationChain,
    endpoint_moments,
    enumerate_counts,
    finite_population_chain,
    propagate_population,
)
from synthesis.probability import ProbabilityError
from synthesis.selection import replicator_mutator


def test_enumeration_is_complete_lexicographic_and_bounded() -> None:
    np.testing.assert_array_equal(
        enumerate_counts(2, 3),
        [[0, 0, 2], [0, 1, 1], [0, 2, 0], [1, 0, 1], [1, 1, 0], [2, 0, 0]],
    )
    np.testing.assert_array_equal(enumerate_counts(5, 1), [[5]])
    with pytest.raises(ProbabilityError, match="exceeds max_states"):
        _ = enumerate_counts(1000000, 100, max_states=1000)
    assert enumerate_counts(2, 3, max_states=6).shape == (6, 3)


def test_single_type_needs_only_one_exact_float64_count() -> None:
    # Given one type, even the largest supported N has just one composition.
    counts = enumerate_counts(2**53, 1, max_states=1)
    assert counts.shape == (1, 1)
    assert counts.dtype == np.float64
    assert counts.item() == 2**53
    with pytest.raises(ProbabilityError, match="exact float64"):
        _ = enumerate_counts(2**53 + 1, 1)


def test_large_state_spaces_fail_without_decimal_conversion_or_allocation() -> None:
    # Given a binomial coefficient with thousands of digits, the row budget
    # must stop the calculation before building the table or formatting it.
    with pytest.raises(ProbabilityError, match="exceeds max_states"):
        _ = enumerate_counts(10_000, 10_000)
    with pytest.raises(ProbabilityError, match="exceeds max_states"):
        _ = enumerate_counts(10_000, 10_000, max_states=20_000)
    with pytest.raises(ProbabilityError, match="addressable"):
        _ = enumerate_counts(1, 2**40, max_states=2**40)


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_invalid_integer_bounds(value: int) -> None:
    for arguments in [(value, 2, 10), (2, value, 10), (2, 2, value)]:
        with pytest.raises(ProbabilityError, match="positive integer"):
            _ = enumerate_counts(arguments[0], arguments[1], max_states=arguments[2])


def test_n2_binomial_coefficients_and_absorbing_support() -> None:
    chain = finite_population_chain([0, 0], 2)
    np.testing.assert_allclose(
        chain.transition,
        [[1, 0, 0], [0.25, 0.5, 0.25], [0, 0, 1]],
        rtol=0,
        atol=1e-15,
    )
    selected = finite_population_chain(np.log([3, 1]), 2)
    np.testing.assert_allclose(
        selected.transition[1, :], [1 / 16, 6 / 16, 9 / 16], atol=1e-15
    )
    np.testing.assert_array_equal(chain.transition[[0, 2]], [[1, 0, 0], [0, 0, 1]])


def test_n1_matches_reversed_type_order_mutation() -> None:
    mutation = np.array([[0.8, 0.3], [0.2, 0.7]])
    chain = finite_population_chain([10, -10], 1, mutation)
    np.testing.assert_allclose(
        chain.transition, [[0.7, 0.3], [0.2, 0.8]], rtol=0, atol=1e-15
    )
    assert np.all(chain.transition > 0)
    larger = finite_population_chain([0, 1], 4, mutation)
    assert np.all(larger.transition > 0)


def test_multinomial_conditional_mean_and_covariance() -> None:
    chain = finite_population_chain([0, 0, 0], 4)
    state = 6
    np.testing.assert_array_equal(chain.counts[state, :], [1, 1, 2])
    mean, covariance = endpoint_moments(chain, chain.transition[state, :])
    expected = np.array([0.25, 0.25, 0.5])
    np.testing.assert_allclose(mean, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        covariance,
        (np.diag(expected) - np.outer(expected, expected)) / 4,
        rtol=0,
        atol=1e-15,
    )


def test_selection_mutation_mean_matches_independent_calculation() -> None:
    mutation = np.array([[0.8, 0.1], [0.2, 0.9]])
    growth = np.log([3, 1])
    expected = np.array([0.52, 0.48])
    np.testing.assert_allclose(
        replicator_mutator([1 / 3, 2 / 3], growth, mutation), expected, atol=1e-15
    )
    chain = finite_population_chain(growth, 3, mutation)
    mean, covariance = endpoint_moments(chain, chain.transition[1, :])
    np.testing.assert_allclose(mean, expected, rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        covariance, (np.diag(expected) - np.outer(expected, expected)) / 3, atol=1e-15
    )


def test_neutral_finite_horizon_heterozygosity() -> None:
    chain = finite_population_chain([0, 0], 6)
    laws = propagate_population(chain, [2, 4], 12)
    frequency = chain.counts[:, 0] / 6
    expected = (4 / 9) * (5 / 6) ** np.arange(13)
    np.testing.assert_allclose(
        laws @ (2 * frequency * (1 - frequency)), expected, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        np.sum(laws, axis=1, dtype=np.float64), 1, rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(laws @ frequency, 1 / 3, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(propagate_population(chain, [2, 4], 0), laws[:1])


@pytest.mark.parametrize(
    "counts", [[1, 1], [-1, 4], [1.5, 1.5], [np.nan, 3], [3], [[1, 2]]]
)
def test_invalid_initial_counts(counts: ArrayLike) -> None:
    chain = finite_population_chain([0, 0], 3)
    with pytest.raises(ProbabilityError, match="initial_counts"):
        _ = propagate_population(chain, counts, 2)


@pytest.mark.parametrize("generations", [-1, True, 1.5])
def test_invalid_generations(generations: int) -> None:
    with pytest.raises(ProbabilityError, match="nonnegative integer"):
        _ = propagate_population(
            finite_population_chain([0, 0], 2), [1, 1], generations
        )


@pytest.mark.parametrize(
    "growth", [[], [[1, 2]], [np.nan, 1], [np.inf, 1], [-np.inf, 1]]
)
def test_invalid_growth(growth: ArrayLike) -> None:
    with pytest.raises(ProbabilityError, match="log_growth"):
        _ = finite_population_chain(growth, 2)


@pytest.mark.parametrize("mutation", [[[1]], [[1, 1], [0.2, 0]], [[-0.1, 0], [1.1, 1]]])
def test_invalid_mutation(mutation: ArrayLike) -> None:
    with pytest.raises(ProbabilityError):
        _ = finite_population_chain([0, 0], 2, mutation)


def test_law_validation_and_single_type() -> None:
    chain = finite_population_chain([1], 3)
    np.testing.assert_array_equal(propagate_population(chain, [3], 2), [[1], [1], [1]])
    mean, covariance = endpoint_moments(chain, [1])
    np.testing.assert_array_equal(mean, [1])
    np.testing.assert_array_equal(covariance, [[0]])
    for law in [[0.9], [-1], [np.nan], [0.5, 0.5]]:
        with pytest.raises(ProbabilityError):
            _ = endpoint_moments(chain, law)


def test_chain_owns_readonly_arrays_and_rejects_invalid_rows() -> None:
    counts = np.array([[0.0, 1.0], [1.0, 0.0]])
    transition = np.eye(2)
    chain = FinitePopulationChain(counts, transition, 1)
    counts[0, 0] = 99
    transition[0, 0] = 0
    assert chain.counts[0, 0] == 0
    assert chain.transition[0, 0] == 1
    with pytest.raises(ValueError, match="read-only"):
        chain.transition[0, 0] = 0
    with pytest.raises(ValueError, match="read-only"):
        chain.counts[0, 0] = 0
    for invalid in [np.zeros((2, 2)), np.eye(3), np.array([[np.nan, 0], [0, 1]])]:
        with pytest.raises(ProbabilityError):
            _ = FinitePopulationChain(chain.counts, invalid, 1)
    for invalid_counts in [
        np.array([]),
        np.array([[1.0, 0], [1, 0]]),
        np.array([[0.5, 0.5]]),
        np.array([[-1.0, 2]]),
        np.array([[0.0, 2]]),
    ]:
        with pytest.raises(ProbabilityError, match="counts"):
            _ = FinitePopulationChain(invalid_counts, np.eye(2), 1)
