from math import exp, log

import numpy as np
import pytest

from synthesis.probability import (
    ProbabilityError,
    bayes_update,
    entropy,
    kl_divergence,
    log_update,
    probability,
    stochastic,
    variational_free_energy,
)
from synthesis.selection import (
    additive_response,
    aggregate,
    price_partition,
    replicator_mutator,
    wright_fisher,
)


def test_bayes_matches_rational_enumeration():
    p, likelihood = [0.25, 0.75], [0.8, 0.2]
    posterior, log_evidence = bayes_update(p, likelihood)
    np.testing.assert_allclose(posterior, [4 / 7, 3 / 7])
    assert log_evidence == pytest.approx(np.log(0.35))


def test_vfe_matches_independent_joint_energy_and_entropy():
    p, likelihood, q = (
        np.array([0.25, 0.75]),
        np.array([0.8, 0.2]),
        np.array([0.6, 0.4]),
    )
    actual = variational_free_energy(q, p, likelihood)
    assert actual == pytest.approx(np.sum(q * (np.log(q) - np.log(p * likelihood))))
    posterior, log_evidence = bayes_update(p, likelihood)
    assert actual >= -log_evidence
    assert variational_free_energy(posterior, p, likelihood) == pytest.approx(
        -log_evidence
    )


def test_support_conventions_and_impossible_evidence():
    assert entropy([1, 0]) == 0
    assert kl_divergence([0, 1], [1, 0]) == np.inf
    with pytest.raises(ProbabilityError, match="zero evidence"):
        bayes_update([1, 0], [0, 1])
    assert variational_free_energy([0.5, 0.5], [1, 0], [1, 1]) == np.inf


def test_vfe_retains_tiny_positive_support_in_log_space():
    actual = variational_free_energy([0.5, 0.5], [1e-300, 1], [1e-300, 1])
    expected = -np.log(2) - np.log(1e-300)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "bad", [[], [0, 0], [0.2, 0.2], [-0.1, 1.1], [np.nan, 0], [[1.0]]]
)
def test_invalid_probability_is_rejected(bad):
    with pytest.raises(ProbabilityError):
        probability(bad)


@pytest.mark.parametrize("bad", [[], [1], [[0.1, 0.2]], [[np.inf], [0.0]]])
def test_invalid_kernel_is_rejected(bad):
    with pytest.raises(ProbabilityError):
        stochastic(bad)


@pytest.mark.parametrize("bad", [[np.nan, 0], [np.inf, 0], [1], [-np.inf, -np.inf]])
def test_bad_log_weight_is_rejected(bad):
    with pytest.raises(ProbabilityError):
        log_update([0.5, 0.5], bad)


@pytest.mark.parametrize("offset", [-1e308, 1e308])
def test_log_update_preserves_relative_prior_on_supported_equal_weights(
    offset: float,
) -> None:
    posterior, evidence = log_update(
        [0.125, 0.375, 0.5, 0.0], [offset, offset, -np.inf, 1e308]
    )
    np.testing.assert_allclose(posterior, [0.25, 0.75, 0.0, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(posterior[2:], [0.0, 0.0])
    assert evidence == offset


def test_log_update_retains_unequal_odds_and_restores_log_evidence() -> None:
    offset = 1e12
    mass = 0.2 * exp(-2)
    normalizer = mass + 0.8
    posterior, evidence = log_update([0.2, 0.8], [offset - 2, offset])
    np.testing.assert_allclose(
        posterior, [mass / normalizer, 0.8 / normalizer], rtol=0, atol=1e-15
    )
    assert evidence == offset + log(normalizer)


def test_log_update_handles_a_finite_spread_larger_than_float_range() -> None:
    with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
        posterior, evidence = log_update([0.2, 0.4, 0.4], [-1e308, 1e308, 0.0])
    np.testing.assert_array_equal(posterior, [0.0, 1.0, 0.0])
    assert evidence == 1e308


@pytest.mark.parametrize("bad", [[-1, 1], [np.inf, 0], [1.1, 0]])
def test_invalid_likelihood_is_rejected(bad):
    with pytest.raises(ProbabilityError):
        bayes_update([0.5, 0.5], bad)


def test_kl_shape_mismatch_is_rejected():
    with pytest.raises(ProbabilityError, match="shape"):
        kl_divergence([1], [0.5, 0.5])


def test_price_with_nonuniform_ancestors_and_transmission_closes():
    partition = price_partition([0.25, 0.75], [1, 3], [0, 2], [1, 1])
    assert partition.change == pytest.approx(-0.5)
    assert partition.selection == pytest.approx(0.3)
    assert partition.transmission == pytest.approx(-0.8)
    assert abs(partition.residual) < 1e-15


def test_price_known_two_member_counterexample():
    partition = price_partition([0.5, 0.5], [1, 3], [0, 1])
    assert partition.change == pytest.approx(0.25)
    assert partition.selection == pytest.approx(0.25)
    assert partition.transmission == 0


@pytest.mark.parametrize(
    "fitness,traits",
    [([0, 0], [0, 1]), ([-1, 3], [0, 1]), ([1], [0, 1]), ([1, 2], [np.nan, 1])],
)
def test_price_rejects_invalid_population(fitness, traits):
    with pytest.raises(ProbabilityError):
        price_partition([0.5, 0.5], fitness, traits)


def test_selection_bayes_equivalence_and_mutation_breaks_identification():
    p, w = [0.25, 0.75], np.array([0.8, 0.2])
    bayes, _ = bayes_update(p, w)
    np.testing.assert_allclose(replicator_mutator(p, np.log(w)), bayes)
    mutated = replicator_mutator(p, np.log(w), [[0.9, 0.2], [0.1, 0.8]])
    assert not np.allclose(mutated, bayes)
    np.testing.assert_allclose(replicator_mutator([0, 1], [1000, 0]), [0, 1])


def test_selection_stable_for_large_log_growth():
    np.testing.assert_allclose(
        replicator_mutator([0.5, 0.5], [10000, 9999]), [0.7310585786, 0.2689414214]
    )


def test_drift_seed_and_sampling_mean():
    rng = np.random.default_rng(98)
    draws = np.array([wright_fisher([0.3, 0.7], [0, 0], 100, rng) for _ in range(3000)])
    assert np.mean(draws[:, 0]) == pytest.approx(0.3, abs=0.003)
    assert np.var(draws[:, 0]) == pytest.approx(0.3 * 0.7 / 100, rel=0.08)


@pytest.mark.parametrize("n", [0, -1, True, 0.5])
def test_drift_rejects_nonpositive_population(n):
    with pytest.raises(ProbabilityError):
        wright_fisher([1], [0], n, np.random.default_rng(1))


def test_coarse_graining_contracts_kl_and_can_lose_selection_information():
    p, q = np.array([0.4, 0.1, 0.5]), np.array([0.1, 0.4, 0.5])
    kernel = [[1, 1, 0], [0, 0, 1]]
    assert kl_divergence(aggregate(p, kernel), aggregate(q, kernel)) < kl_divergence(
        p, q
    )
    fine_selection = aggregate(replicator_mutator(p, np.log([2, 1, 1])), kernel)
    coarse_selection = replicator_mutator(aggregate(p, kernel), np.log([1.5, 1]))
    assert not np.allclose(fine_selection, coarse_selection)


def test_genetic_response_preserves_trait_units():
    np.testing.assert_allclose(
        additive_response([[2, 0.5], [0.5, 1]], [0.2, -0.1]), [0.35, 0]
    )


@pytest.mark.parametrize(
    "g,beta",
    [([[1, 2], [0, 1]], [1, 1]), ([[-1]], [1]), ([[1]], [1, 2]), ([[np.nan]], [1])],
)
def test_bad_genetic_covariance_is_rejected(g, beta):
    with pytest.raises(ProbabilityError):
        additive_response(g, beta)


def test_kernel_dimensions_are_checked():
    with pytest.raises(ProbabilityError):
        aggregate([0.5, 0.5], [[1]])
    with pytest.raises(ProbabilityError):
        replicator_mutator([0.5, 0.5], [0, 0], [[1]])
