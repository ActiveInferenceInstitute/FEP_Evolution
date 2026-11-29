from dataclasses import dataclass
from math import exp, log

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logsumexp

from .active_inference import CategoricalModel, EpisodeLaw, enumerate_episode
from .experiment import inherited_agents
from .probability import FloatArray, ProbabilityError, probability
from .selection import replicator_mutator
from .study import StudyConfig


@dataclass(frozen=True, slots=True)
class ReproductionMoments:
    mean_log: float
    log_mean: float
    log_variance: float
    jensen_gap: float
    offspring_variance: float


def reproduction_moments(
    probabilities: ArrayLike, log_offspring: ArrayLike
) -> ReproductionMoments:
    p = probability(probabilities)
    logs: FloatArray = np.asarray(log_offspring, dtype=np.float64)
    if logs.shape != p.shape or not np.all(np.isfinite(logs)):
        raise ProbabilityError("log offspring must be finite and match the event law")
    support = p > 0
    mean = float(p @ logs)
    log_mean = float(logsumexp(np.log(p[support]) + logs[support]))
    try:
        with np.errstate(over="raise", invalid="raise"):
            variance = float(p[support] @ np.square(logs[support] - mean))
    except FloatingPointError as error:
        raise ProbabilityError(
            "reproductive moments exceed finite precision"
        ) from error
    if not np.all(np.isfinite([mean, log_mean, variance])):
        raise ProbabilityError("reproductive moments exceed finite precision")
    scale = float(np.max(logs[support]))
    scaled: FloatArray = np.exp(logs[support] - scale)
    scaled_mean = float(p[support] @ scaled)
    scaled_variance = float(p[support] @ np.square(scaled - scaled_mean))
    if scaled_variance == 0:
        offspring_variance = 0.0
    else:
        log_variance = 2 * scale + log(scaled_variance)
        if log_variance > np.log(np.finfo(np.float64).max):
            raise ProbabilityError("offspring variance exceeds finite precision")
        offspring_variance = exp(log_variance)
    return ReproductionMoments(
        mean, log_mean, variance, log_mean - mean, offspring_variance
    )


def episode_moments(law: EpisodeLaw) -> ReproductionMoments:
    return reproduction_moments(law.probabilities, law.log_offspring)


def controller_law(
    agent: CategoricalModel,
    world: CategoricalModel,
    config: StudyConfig,
    *,
    epistemic: bool = True,
) -> EpisodeLaw:
    return enumerate_episode(
        agent,
        world.A,
        world.B,
        config.world_prior,
        config.reproduction,
        config.action_cost,
        config.precision,
        epistemic=epistemic,
    )


@dataclass(frozen=True, slots=True)
class BridgeStudy:
    mean_log: FloatArray
    log_mean: FloatArray
    log_variance: FloatArray
    jensen_gap: FloatArray
    preference_log_mean: FloatArray
    belief_grid: FloatArray
    belief_growth: FloatArray
    tilt_grid: FloatArray
    added_cost_grid: FloatArray
    geometric_contrast: FloatArray
    arithmetic_contrast: FloatArray
    counterexample_offspring: FloatArray
    counterexample_probabilities: FloatArray
    counterexample_log_weights: FloatArray
    offspring_variance: FloatArray
    geometric_endpoint: FloatArray
    arithmetic_endpoint: FloatArray


def run_bridge_study(model: CategoricalModel, config: StudyConfig) -> BridgeStudy:
    agents = inherited_agents(model)
    laws = tuple(controller_law(agent, model, config) for agent in agents)
    comparisons = tuple(
        controller_law(agent, model, config, epistemic=False) for agent in agents
    )
    moments = tuple(episode_moments(law) for law in laws)
    preference_moments = tuple(episode_moments(law) for law in comparisons)
    belief_grid: FloatArray = np.linspace(0, 1, config.belief_points)
    belief_rows: list[list[float]] = []
    for index in range(belief_grid.size):
        fraction = belief_grid.item(index)
        row: list[float] = []
        for agent in agents:
            assumed_a = fraction * agent.A + (1 - fraction) / model.A.shape[0]
            assumed = CategoricalModel(assumed_a, agent.B, agent.C, agent.D)
            row.append(episode_moments(controller_law(assumed, model, config)).mean_log)
        belief_rows.append(row)
    tilt: FloatArray = np.linspace(
        -config.bridge_tilt_max, config.bridge_tilt_max, config.bridge_tilt_points
    )
    cost: FloatArray = np.linspace(0, config.cost_max, config.cost_points)
    geometric: FloatArray = np.empty((cost.size, tilt.size))
    arithmetic: FloatArray = np.empty_like(geometric)
    left, right = laws[0], comparisons[0]
    for i in range(cost.size):
        for j in range(tilt.size):
            transformed = tuple(
                reproduction_moments(
                    law.probabilities,
                    law.log_offspring
                    + tilt.item(j) * (2 * law.next_states - 1)
                    - cost.item(i) * np.equal(law.actions, 0),
                )
                for law in (left, right)
            )
            geometric[i, j] = transformed[0].mean_log - transformed[1].mean_log
            arithmetic[i, j] = transformed[0].log_mean - transformed[1].log_mean
    offspring: FloatArray = np.array([[1.1, 1.1], [0.5, 2.0]])
    event_p: FloatArray = np.array([0.5, 0.5])
    controls = tuple(
        reproduction_moments(event_p, np.log(offspring[i, :])) for i in range(2)
    )
    geometric_endpoint: FloatArray = np.array(config.initial_frequencies)
    arithmetic_endpoint: FloatArray = np.array(config.initial_frequencies)
    geometric_growth: FloatArray = np.array([m.mean_log for m in moments])
    arithmetic_growth: FloatArray = np.array([m.log_mean for m in moments])
    for _ in range(config.generations):
        geometric_endpoint = replicator_mutator(
            geometric_endpoint, geometric_growth, config.mutation_kernel()
        )
        arithmetic_endpoint = replicator_mutator(
            arithmetic_endpoint, arithmetic_growth, config.mutation_kernel()
        )
    return BridgeStudy(
        np.array([m.mean_log for m in moments]),
        np.array([m.log_mean for m in moments]),
        np.array([m.log_variance for m in moments]),
        np.array([m.jensen_gap for m in moments]),
        np.array([m.log_mean for m in preference_moments]),
        belief_grid,
        np.array(belief_rows),
        tilt,
        cost,
        geometric,
        arithmetic,
        offspring,
        event_p,
        np.array([[m.mean_log, m.log_mean] for m in controls]),
        np.array([m.offspring_variance for m in moments]),
        geometric_endpoint,
        arithmetic_endpoint,
    )
