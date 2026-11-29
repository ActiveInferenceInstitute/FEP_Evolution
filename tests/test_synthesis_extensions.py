from dataclasses import replace

import numpy as np
import pytest

from synthesis.active_inference import (
    CategoricalModel,
    action_posterior,
    expected_log_growth,
)
from synthesis.analysis import analyze_experiment
from synthesis.dirichlet_model import DirichletLayout
from synthesis.experiment import Experiment, run_experiment
from synthesis.extensions import ExtensionStudy, run_extensions
from synthesis.learning import DirichletLikelihood
from synthesis.sampling import paired_ensembles
from synthesis.selection import replicator_mutator
from synthesis.study import load_study

DOUBLED = (
    DirichletLayout.model_validate({"pA": ((2.0, 2.0), (2.0, 2.0))}),
    "0" * 64,
)
"""A scenario with doubled concentrations, authored as such for these tests."""


@pytest.fixture(scope="module")
def study() -> tuple[CategoricalModel, Experiment, ExtensionStudy]:
    config = load_study().model_copy(
        update={
            "seed": 71,
            "generations": 3,
            "replicates": 6,
            "population_size": 11,
            "initial_frequencies": (0.2, 0.3, 0.5),
            "mutation_rate": 0.08,
            "precision": 1.7,
            "world_prior": (0.7, 0.3),
            "reproduction": ((1.1, 0.7), (0.9, 1.5)),
            "action_cost": (0.02, 0.11),
            "cost_points": 3,
            "cost_max": 0.2,
            "mutation_grid": (0.0, 0.08, 0.2),
            "population_grid": (7, 11),
            "reliability_points": 3,
            "planning_horizons": (1, 2),
            "planning_observation": 1,
            "planning_discount": 0.4,
            "dirichlet_concentration": 2.0,
            "learning_observations": 15,
            "bootstrap_draws": 200,
            "confidence": 0.8,
        }
    )
    model = CategoricalModel(
        [[0.9, 0.2], [0.1, 0.8]],
        np.stack([np.eye(2), [[0.2, 0.1], [0.8, 0.9]]], axis=2),
        [0.3, 0.7],
        [0.4, 0.6],
    )
    experiment = run_experiment(model, config=config)
    return model, experiment, run_extensions(model, experiment, learning=DOUBLED)


def test_configured_physical_growth_and_cost_sweep(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    model, result, _ = study
    config = result.config
    expected = expected_log_growth(
        model,
        model.A,
        model.B,
        config.world_prior,
        config.reproduction,
        config.action_cost,
        config.precision,
    )
    assert result.growth[0] == pytest.approx(expected)
    np.testing.assert_allclose(result.cost_grid, [0, 0.1, 0.2])
    assert result.selected.shape == (4, 3)
    np.testing.assert_array_equal(result.selected[0], [0.2, 0.3, 0.5])


def test_mutation_sweep_contains_actual_endpoint_and_identity_limit(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    _, result, extension = study
    np.testing.assert_allclose(extension.mutation_endpoints[0], result.selected[-1])
    np.testing.assert_allclose(extension.mutation_endpoints[1], result.mutated[-1])
    expected = np.array(result.config.initial_frequencies)
    for _ in range(result.config.generations):
        expected = replicator_mutator(
            expected, result.growth, result.config.mutation_kernel(0.2)
        )
    np.testing.assert_allclose(extension.mutation_endpoints[2], expected)


def test_zero_reliability_equalizes_types_and_full_reliability_recovers_growth(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    _, result, extension = study
    np.testing.assert_allclose(
        extension.reliability_growth[0], extension.reliability_growth[0, 0]
    )
    np.testing.assert_allclose(extension.reliability_growth[-1], result.growth)
    assert not np.allclose(
        extension.reliability_growth[-1], extension.reliability_growth[-1, 0]
    )


def test_population_sweep_uses_declared_sizes_and_baseline_run(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    _, result, extension = study
    np.testing.assert_array_equal(extension.population_sizes, [7, 11])
    np.testing.assert_array_equal(extension.population_final[1], result.drift[:, -1])
    independently = paired_ensembles(
        result.config,
        result.growth,
        result.preference_only_growth,
        population_size=7,
        seed=result.config.seed + 7,
    )
    np.testing.assert_array_equal(
        extension.population_final[0], independently[0, :, -1]
    )
    for size, final in zip(
        extension.population_sizes, extension.population_final, strict=True
    ):
        np.testing.assert_allclose(final * size, np.rint(final * size), atol=1e-14)


def test_horizon_one_uses_configured_cue_and_precision(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    model, result, extension = study
    belief, _ = model.infer(result.config.planning_observation)
    np.testing.assert_allclose(
        extension.planning_probabilities[0],
        action_posterior(model, belief, result.config.precision),
    )
    assert extension.planning_values.shape == (2, 2)
    assert np.all(extension.planning_values[1] > extension.planning_values[0])


def test_learning_counts_posterior_and_prequential_evidence_agree(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    model, result, extension = study
    config = result.config
    prior = DirichletLikelihood(np.full(model.A.shape, config.dirichlet_concentration))
    expected = config.dirichlet_concentration + extension.learning_counts
    np.testing.assert_allclose(
        extension.learning_likelihood, expected / expected.sum(axis=0)
    )
    assert extension.learning_counts.sum() == config.learning_observations
    assert extension.learning_log_evidence == pytest.approx(
        prior.marginal_log_evidence(extension.learning_counts)
    )
    assert extension.learning_log_evidence == pytest.approx(
        extension.learning_prequential_log_evidence
    )
    assert extension.learning_mean_loss[
        -1
    ] * config.learning_observations == pytest.approx(-extension.learning_log_evidence)
    assert np.all(extension.learning_kl >= 0)


def test_analysis_uses_paired_endpoints_and_configured_confidence(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    _, result, _ = study
    actual = analyze_experiment(result)
    np.testing.assert_allclose(
        actual.paired.mean,
        (result.drift[:, -1] - result.preference_drift[:, -1]).mean(axis=0),
    )
    np.testing.assert_allclose(
        actual.drift.standard_error,
        result.drift[:, -1].std(axis=0, ddof=1) / np.sqrt(result.config.replicates),
    )
    assert actual.drift.mean_interval.confidence == result.config.confidence
    assert actual.absence_counts == tuple(
        np.count_nonzero(result.drift[:, -1, i] == 0) for i in range(3)
    )


def test_zero_discount_collapses_configured_horizons_and_seed_replays_learning(
    study: tuple[CategoricalModel, Experiment, ExtensionStudy],
) -> None:
    model, result, original = study
    changed = replace(
        result, config=result.config.model_copy(update={"planning_discount": 0.0})
    )
    actual = run_extensions(model, changed, learning=DOUBLED)
    np.testing.assert_allclose(actual.planning_values[0], actual.planning_values[1])
    np.testing.assert_array_equal(actual.learning_counts, original.learning_counts)
    np.testing.assert_array_equal(actual.learning_kl, original.learning_kl)
