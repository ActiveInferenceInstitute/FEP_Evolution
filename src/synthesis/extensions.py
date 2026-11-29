"""Controlled sensitivity, contingent planning, and supervised learning studies."""

from dataclasses import dataclass

import numpy as np
from pydantic import JsonValue

from .active_inference import CategoricalModel
from .dirichlet_model import DirichletLayout, load_dirichlet_layout
from .experiment import Experiment, growth_values
from .learning import DirichletLikelihood
from .planning import plan_actions
from .probability import FloatArray, kl_divergence
from .sampling import paired_ensembles
from .selection import replicator_mutator


@dataclass(frozen=True, slots=True)
class ExtensionStudy:
    mutation_grid: FloatArray
    mutation_endpoints: FloatArray
    reliability_grid: FloatArray
    reliability_growth: FloatArray
    population_sizes: FloatArray
    population_final: FloatArray
    planning_horizons: FloatArray
    planning_probabilities: FloatArray
    planning_unobserved_probabilities: FloatArray
    planning_unobserved_values: FloatArray
    planning_values: FloatArray
    learning_steps: FloatArray
    learning_kl: FloatArray
    learning_mean_loss: FloatArray
    learning_likelihood: FloatArray
    learning_counts: FloatArray
    learning_log_evidence: float
    learning_prequential_log_evidence: float
    learning_model_sha256: str
    learning_model: dict[str, JsonValue]
    """Ledger of the authored initial concentrations and their model digest."""


def run_extensions(
    model: CategoricalModel,
    result: Experiment,
    *,
    learning: tuple[DirichletLayout, str] | None = None,
) -> ExtensionStudy:
    """Vary one mechanism at a time; no empirical population is represented.

    The learner's initial concentrations come from the authored Dirichlet model; a
    configuration or carrier that disagrees with it is refused.
    """
    config = result.config
    endpoints: list[FloatArray] = []
    for rate in config.mutation_grid:
        frequencies: FloatArray = np.array(config.initial_frequencies)
        for _ in range(config.generations):
            frequencies = replicator_mutator(
                frequencies, result.growth, config.mutation_kernel(rate)
            )
        endpoints.append(frequencies)
    reliability: FloatArray = np.linspace(0, 1, config.reliability_points)
    reliability_growth: list[FloatArray] = []
    for index in range(reliability.size):
        fraction = reliability.item(index)
        world_a: FloatArray = fraction * model.A + (1 - fraction) / model.A.shape[0]
        world_model = CategoricalModel(world_a, model.B, model.C, model.D)
        reliability_growth.append(growth_values(world_model, config))
    population_final: list[FloatArray] = []
    for size in config.population_grid:
        if size == config.population_size:
            population_final.append(result.drift[:, -1, :])
        else:
            histories = paired_ensembles(
                config,
                result.growth,
                result.preference_only_growth,
                population_size=size,
                seed=config.seed + size,
            )
            population_final.append(histories[0, :, -1, :])
    belief, _ = model.infer(config.planning_observation)
    plans = [
        plan_actions(
            model,
            belief,
            horizon=h,
            precision=config.precision,
            discount=config.planning_discount,
        )
        for h in config.planning_horizons
    ]
    unobserved = [
        plan_actions(
            model,
            belief,
            horizon=h,
            precision=config.precision,
            discount=config.planning_discount,
            observation_contingent=False,
        )
        for h in config.planning_horizons
    ]
    authored, learning_sha = load_dirichlet_layout() if learning is None else learning
    authored.check_config(config)
    authored.check_carrier(model.A)
    learner = DirichletLikelihood(authored.concentrations)
    rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(1,)))
    divergences: list[float] = []
    losses: list[float] = []
    counts: FloatArray = np.zeros(model.A.shape)
    for _ in range(config.learning_observations):
        state = int(rng.choice(model.D.size, p=config.world_prior))
        observation = int(rng.choice(model.A.shape[0], p=model.A[:, state]))
        losses.append(-learner.predictive_log_probability(observation, state))
        learner = learner.update_observed(observation, state)
        counts[observation, state] += 1
        estimate = learner.expected_likelihood()
        divergences.append(
            sum(
                config.world_prior[s] * kl_divergence(model.A[:, s], estimate[:, s])
                for s in range(model.D.size)
            )
        )
    prior = DirichletLikelihood(authored.concentrations)
    return ExtensionStudy(
        mutation_grid=np.array(config.mutation_grid),
        mutation_endpoints=np.array(endpoints),
        reliability_grid=reliability,
        reliability_growth=np.array(reliability_growth),
        population_sizes=np.array(config.population_grid, dtype=float),
        population_final=np.array(population_final),
        planning_horizons=np.array(config.planning_horizons, dtype=float),
        planning_probabilities=np.array([p.probabilities for p in plans]),
        planning_unobserved_probabilities=np.array(
            [p.probabilities for p in unobserved]
        ),
        planning_unobserved_values=np.array([p.action_values for p in unobserved]),
        planning_values=np.array([p.action_values for p in plans]),
        learning_steps=np.arange(1, config.learning_observations + 1, dtype=float),
        learning_kl=np.array(divergences),
        learning_mean_loss=np.cumsum(losses) / np.arange(1, len(losses) + 1),
        learning_likelihood=learner.expected_likelihood(),
        learning_counts=counts,
        learning_log_evidence=prior.marginal_log_evidence(counts),
        learning_prequential_log_evidence=-sum(losses),
        learning_model_sha256=learning_sha,
        learning_model=authored.ledger(learning_sha),
    )
