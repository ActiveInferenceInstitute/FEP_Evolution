import numpy as np
import pytest

from synthesis.population_validation import run_population_validation
from synthesis.study import load_study
from synthesis.validation_report import joint_endpoint_diagnostics


def test_small_population_validation_uses_declared_integer_initial_state():
    cfg = load_study().model_copy(
        update={
            "exact_population_size": 3,
            "exact_initial_counts": (1, 1, 1),
            "exact_generations": 2,
            "exact_replicates": 128,
        }
    )
    validation = run_population_validation(np.array([0.1, 0, -0.2]), np.zeros(3), cfg)
    assert validation.counts.shape == (10, 3)
    np.testing.assert_allclose(
        validation.sampled_history[:, 0, :], np.tile([1 / 3] * 3, (128, 1))
    )
    np.testing.assert_allclose(validation.exact_mean_history[0], [1 / 3] * 3)
    np.testing.assert_allclose(validation.law_history.sum(axis=1), 1)
    np.testing.assert_allclose(
        validation.exact_mcse, np.sqrt(np.diag(validation.exact_covariance) / 128)
    )
    np.testing.assert_allclose(
        validation.standardized_difference,
        (validation.sampled_mean - validation.exact_mean) / validation.exact_mcse,
    )
    assert validation.exact_focal_pmf.sum() == pytest.approx(1)
    assert validation.sampled_focal_pmf.sum() == pytest.approx(1)
    # The joint diagnostics compare all ten census states, not only one marginal.
    total_variation, expected_variation, distance = joint_endpoint_diagnostics(
        validation
    )
    # Independent Monte Carlo estimate of the sampling baseline for total variation.
    rng = np.random.default_rng(7)
    law = validation.law_history[-1]
    draws = rng.multinomial(128, law, size=4000) / 128
    assert expected_variation == pytest.approx(
        np.abs(draws - law).sum(axis=1).mean() / 2, rel=0.03
    )
    endpoint = np.rint(validation.sampled_history[:, -1, :] * 3)
    empirical = np.array(
        [np.mean(np.all(endpoint == row, axis=1)) for row in validation.counts]
    )
    assert total_variation == pytest.approx(
        np.abs(empirical - validation.law_history[-1]).sum() / 2
    )
    delta = (validation.sampled_mean - validation.exact_mean)[:2]
    covariance = validation.exact_covariance[:2, :2] / 128
    assert distance == pytest.approx(delta @ np.linalg.inv(covariance) @ delta)
    assert 0 <= total_variation <= 1 and distance >= 0
    np.testing.assert_allclose(
        validation.sampled_covariance,
        np.cov(validation.sampled_history[:, -1, :], rowvar=False, ddof=1),
    )
    assert validation.exact_absence[0] == pytest.approx(validation.exact_focal_pmf[0])


def test_seeded_deterministic_pure_population_has_zero_mcse_and_error():
    cfg = load_study().model_copy(
        update={
            "exact_initial_counts": (6, 0, 0),
            "mutation_rate": 0.0,
            "exact_generations": 1,
            "exact_replicates": 64,
        }
    )
    result = run_population_validation(np.zeros(3), np.zeros(3), cfg)
    np.testing.assert_array_equal(result.exact_mean, [1, 0, 0])
    np.testing.assert_array_equal(result.exact_mcse, np.zeros(3))
    np.testing.assert_array_equal(result.standardized_difference, np.zeros(3))
