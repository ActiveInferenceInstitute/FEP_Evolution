import json
from dataclasses import dataclass

import numpy as np

from .finite_population import (
    endpoint_moments,
    finite_population_chain,
    propagate_population,
)
from .probability import FloatArray, ProbabilityError
from .sampling import paired_ensembles
from .study import StudyConfig


@dataclass(frozen=True, slots=True)
class PopulationValidation:
    counts: FloatArray
    transition: FloatArray
    law_history: FloatArray
    exact_mean_history: FloatArray
    exact_covariance: FloatArray
    sampled_history: FloatArray
    exact_mean: FloatArray
    sampled_mean: FloatArray
    exact_mcse: FloatArray
    standardized_difference: FloatArray
    exact_absence: FloatArray
    sampled_absence: FloatArray
    exact_focal_pmf: FloatArray
    sampled_focal_pmf: FloatArray
    seed: int
    sampled_covariance: FloatArray


def run_population_validation(
    growth: FloatArray, preference_growth: FloatArray, config: StudyConfig
) -> PopulationValidation:
    n = config.exact_population_size
    chain = finite_population_chain(growth, n, config.mutation_kernel())
    laws = propagate_population(
        chain, config.exact_initial_counts, config.exact_generations
    )
    means: FloatArray = np.stack(
        [endpoint_moments(chain, laws[i, :])[0] for i in range(laws.shape[0])]
    )
    mean, covariance = endpoint_moments(chain, laws[-1, :])
    seed = int(
        np.random.SeedSequence(config.seed, spawn_key=(3,)).generate_state(1).item(0)
    )
    settings = config.model_dump(mode="json")
    settings.update(
        seed=seed,
        generations=config.exact_generations,
        replicates=config.exact_replicates,
        population_size=n,
        initial_frequencies=[count / n for count in config.exact_initial_counts],
    )
    sampling_config = StudyConfig.model_validate_json(json.dumps(settings))
    sampled: FloatArray = paired_ensembles(sampling_config, growth, preference_growth)[
        0, :, :, :
    ]
    sampled_mean: FloatArray = np.asarray(
        np.mean(sampled[:, -1, :], axis=0), dtype=np.float64
    )
    mcse: FloatArray = np.sqrt(np.diag(covariance) / config.exact_replicates)
    delta: FloatArray = sampled_mean - mean
    if np.any(np.logical_and(np.equal(mcse, 0), np.abs(delta) > 1e-12)):
        raise ProbabilityError("sampling differs from a deterministic exact endpoint")
    standardized: FloatArray = np.zeros_like(delta)
    _ = np.divide(delta, mcse, out=standardized, where=mcse > 0)
    absence: FloatArray = np.array(
        [
            sum(
                laws.item(laws.shape[0] - 1, j)
                for j in range(chain.counts.shape[0])
                if chain.counts.item(j, i) == 0
            )
            for i in range(growth.size)
        ]
    )
    sampled_absence: FloatArray = np.asarray(
        np.mean(np.equal(sampled[:, -1, :], 0), axis=0), dtype=np.float64
    )
    pmf: FloatArray = np.array(
        [
            sum(
                laws.item(laws.shape[0] - 1, j)
                for j in range(chain.counts.shape[0])
                if chain.counts.item(j, 0) == count
            )
            for count in range(n + 1)
        ]
    )
    final_counts: FloatArray = np.asarray(
        np.rint(sampled[:, -1, 0] * n), dtype=np.float64
    )
    empirical: FloatArray = np.array(
        [np.mean(np.equal(final_counts, count)) for count in range(n + 1)],
        dtype=np.float64,
    )
    return PopulationValidation(
        chain.counts,
        chain.transition,
        laws,
        means,
        covariance,
        sampled,
        mean,
        sampled_mean,
        mcse,
        standardized,
        absence,
        sampled_absence,
        pmf,
        empirical,
        seed,
        np.asarray(np.cov(sampled[:, -1, :], rowvar=False, ddof=1), dtype=np.float64),
    )
