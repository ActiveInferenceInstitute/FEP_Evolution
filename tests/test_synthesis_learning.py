import numpy as np
import pytest
from numpy.typing import ArrayLike

from synthesis.learning import DirichletLikelihood
from synthesis.probability import ProbabilityError


def test_observed_beta_posterior_and_ordered_evidence() -> None:
    prior = DirichletLikelihood([[1], [1]])
    posterior = prior.update_observed(0, 0).update_observed(0, 0).update_observed(1, 0)
    np.testing.assert_array_equal(posterior.concentrations, [[3], [2]])
    np.testing.assert_allclose(posterior.expected_likelihood(), [[0.6], [0.4]])
    assert prior.marginal_log_evidence([[2], [1]]) == pytest.approx(np.log(1 / 12))
    assert posterior.predictive_log_probability(1, 0) == pytest.approx(np.log(0.4))


def test_predictive_sequence_equals_integrated_evidence() -> None:
    prior = DirichletLikelihood([[1, 2], [3, 4]])
    current = prior
    log_probability = 0.0
    for outcome, state in [(0, 0), (1, 1), (1, 0), (1, 1)]:
        log_probability += current.predictive_log_probability(outcome, state)
        current = current.update_observed(outcome, state)
    assert log_probability == pytest.approx(
        prior.marginal_log_evidence([[1, 0], [1, 2]])
    )
    assert prior.marginal_log_evidence(np.zeros((2, 2))) == pytest.approx(0)


def test_soft_counts_add_without_mutating_source() -> None:
    source = np.ones((2, 2))
    prior = DirichletLikelihood(source)
    result = prior.update_soft(0, [0.2, 0.8]).update_soft(0, [0.3, 0.7])
    source[0, 0] = 9
    np.testing.assert_allclose(result.concentrations, [[1.5, 2.5], [1, 1]])
    np.testing.assert_array_equal(prior.concentrations, np.ones((2, 2)))
    assert not prior.concentrations.flags.writeable
    np.testing.assert_allclose(result.expected_likelihood().sum(axis=0), [1, 1])


@pytest.mark.parametrize(
    "values", [[], [1, 2], [[]], [[0]], [[-1]], [[np.inf]], [[np.nan]]]
)
def test_invalid_concentrations_rejected(values: ArrayLike) -> None:
    with pytest.raises(ProbabilityError):
        DirichletLikelihood(values)


@pytest.mark.parametrize(
    "outcome,state", [(-1, 0), (2, 0), (0, -1), (0, 2), (True, 0), (0, 0.5)]
)
def test_invalid_observed_indices_rejected(outcome: int, state: int) -> None:
    prior = DirichletLikelihood(np.ones((2, 2)))
    with pytest.raises(ProbabilityError):
        prior.update_observed(outcome, state)
    with pytest.raises(ProbabilityError):
        prior.predictive_log_probability(outcome, state)


@pytest.mark.parametrize("weights", [[1], [0.2, 0.2], [-1, 2], [np.nan, 0]])
def test_invalid_soft_posterior_rejected(weights: list[float]) -> None:
    with pytest.raises(ProbabilityError):
        DirichletLikelihood(np.ones((2, 2))).update_soft(0, weights)


@pytest.mark.parametrize(
    "counts", [[[1]], [[-1], [1]], [[0.5], [0]], [[np.inf], [0]], [[np.nan], [0]]]
)
def test_invalid_evidence_counts_rejected(counts: list[list[float]]) -> None:
    with pytest.raises(ProbabilityError):
        DirichletLikelihood([[1], [1]]).marginal_log_evidence(counts)
