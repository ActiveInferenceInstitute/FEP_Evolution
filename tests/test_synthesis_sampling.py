import numpy as np
import pytest
from numpy.typing import ArrayLike

from synthesis.probability import ProbabilityError
from synthesis.sampling import (
    categorical_indices,
    paired_ensembles,
    sample_from_uniforms,
)
from synthesis.study import StudyConfig, load_study


def small_config() -> StudyConfig:
    return load_study().model_copy(
        update={
            "seed": 43,
            "generations": 3,
            "replicates": 6,
            "population_size": 7,
            "initial_frequencies": (0.2, 0.3, 0.5),
            "mutation_rate": 0.1,
        }
    )


def test_inverse_cdf_assigns_boundary_and_skips_zero_support() -> None:
    weights, draws = [0, 0.25, 0, 0.75], [0, 0.249, 0.25, 0.999]
    np.testing.assert_array_equal(categorical_indices(weights, draws), [1, 1, 3, 3])
    actual = sample_from_uniforms(weights, draws)
    np.testing.assert_array_equal(actual, [0, 0.5, 0, 0.5])


def test_inverse_cdf_preserves_trailing_zero_support_with_rounding_residual() -> None:
    actual = sample_from_uniforms([0.25, 0.75 - 5e-13, 0], [np.nextafter(1.0, 0.0)])
    np.testing.assert_array_equal(actual, [0, 1, 0])


@pytest.mark.parametrize("uniforms", [[], [[0.5]], [-0.1], [1], [np.nan], [np.inf]])
def test_invalid_uniform_variates_rejected(uniforms: ArrayLike) -> None:
    with pytest.raises(ProbabilityError):
        sample_from_uniforms([0.5, 0.5], uniforms)


def test_identical_fitness_arms_are_identically_paired_and_seeded() -> None:
    config = small_config()
    actual = paired_ensembles(config, np.zeros(3), np.zeros(3))
    np.testing.assert_array_equal(actual[0], actual[1])
    np.testing.assert_array_equal(actual[0], actual[2])
    np.testing.assert_array_equal(
        actual, paired_ensembles(config, np.zeros(3), np.zeros(3))
    )
    changed = paired_ensembles(config, np.zeros(3), np.zeros(3), seed=config.seed + 1)
    assert not np.array_equal(actual, changed)


def test_population_override_changes_lattice_and_retains_config() -> None:
    config = small_config()
    actual = paired_ensembles(
        config, np.array([0.1, 0.2, -0.1]), np.zeros(3), population_size=11
    )
    assert actual.shape == (3, 6, 4, 3)
    np.testing.assert_allclose(actual.sum(axis=-1), 1, atol=1e-15)
    np.testing.assert_allclose(
        actual[:, :, 1:] * 11, np.rint(actual[:, :, 1:] * 11), atol=1e-14
    )
    np.testing.assert_array_equal(actual[0, 0, 0], config.initial_frequencies)
    assert config.population_size == 7


@pytest.mark.parametrize("population_size", [True, 2.0, 0, -1])
def test_invalid_population_override_rejected(population_size: int) -> None:
    with pytest.raises(ProbabilityError, match="positive integer"):
        paired_ensembles(
            small_config(), np.zeros(3), np.zeros(3), population_size=population_size
        )


@pytest.mark.parametrize("seed", [True, 2.0, -1])
def test_invalid_seed_override_rejected(seed: int) -> None:
    with pytest.raises(ProbabilityError, match="seed"):
        paired_ensembles(small_config(), np.zeros(3), np.zeros(3), seed=seed)


@pytest.mark.parametrize(
    "growth", [np.zeros(2), np.zeros((3, 1)), np.array([0, np.nan, 0])]
)
def test_invalid_growth_shape_and_values_rejected(growth: ArrayLike) -> None:
    with pytest.raises(ProbabilityError):
        paired_ensembles(small_config(), np.asarray(growth), np.zeros(3))
