"""Independent exact six-state demographic kernel for a two-agent resource world."""

from dataclasses import dataclass
from itertools import product
from math import log

import numpy as np

from .ecosystem_config import EcosystemConfig
from .ecosystem_types import ArmSpec, ControllerTables
from .probability import FloatArray, ProbabilityError, stochastic


def ecosystem_arms() -> tuple[ArmSpec, ArmSpec, ArmSpec]:
    """Hold the reproductive law fixed for feedback comparison; neutralize it separately."""
    return (
        ArmSpec("coupled", 1.0, False),
        ArmSpec("decoupled", 0.0, False),
        ArmSpec("neutral_reproduction", 1.0, True),
    )


def resource_kernel(config: EcosystemConfig, feedback: float) -> FloatArray:
    """K[next,current,a0,a1]; feedback zero retains the one-restorer baseline."""
    if not np.isfinite(feedback) or not 0 <= feedback <= 1:
        raise ProbabilityError("resource feedback must lie in [0,1]")
    kernel: FloatArray = np.empty((2, 2, 2, 2))
    for state, first, second in product(range(2), repeat=3):
        abundant = (1 - feedback) * config.abundance_probability[state][
            1
        ] + feedback * config.abundance_probability[state][first + second]
        kernel[:, state, first, second] = [1 - abundant, abundant]
    return kernel


def canonical_types(count: int) -> FloatArray:
    """Exchangeable offspring slots are ordered by type, without pedigree claims."""
    if type(count) is not int or not 0 <= count <= 2:
        raise ProbabilityError("two-individual type count must lie in {0,1,2}")
    return np.concatenate((np.zeros(2 - count), np.ones(count)))


def offspring_log_factors(
    config: EcosystemConfig, resource: int, actions: FloatArray
) -> FloatArray:
    """External commensurable log offspring multipliers; neither C nor negative EFE."""
    return np.array(
        [
            log(config.reproduction[resource][int(actions.item(slot))])
            - config.action_cost[int(actions.item(slot))]
            for slot in range(actions.size)
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class CensusLaw:
    """Exact transition and conditional/marginal moments by current census state."""

    transition: FloatArray
    selected_mean: FloatArray
    shared_covariance: FloatArray
    within_history_variance: FloatArray
    census_variance: FloatArray
    matched_binomial_variance: FloatArray


def exact_demography(
    config: EcosystemConfig, controller: ControllerTables, arm: ArmSpec
) -> CensusLaw:
    """Enumerate shared histories and independently recover their census moments.

    State index is 3*resource + number of type-one individuals. Given the
    realized parent probability, offspring are sampled independently. The
    marginalized next-state kernel does not call the simulated event sampler.
    """
    policies, likelihood = controller.policies, controller.likelihood
    if policies.shape != (2, 2, 2) or likelihood.shape != (2, 2):
        raise ProbabilityError(
            "ecosystem exact kernel requires two types, cues, states and actions"
        )
    _ = stochastic(likelihood, name="world cue kernel")
    for index in range(2):
        policy: FloatArray = np.take(policies, [index], axis=0).squeeze(axis=0)
        _ = stochastic(policy.T, name="cue-conditioned action kernel")
    world = resource_kernel(config, arm.feedback)
    transition: FloatArray = np.zeros((6, 6))
    mean: FloatArray = np.empty(6)
    covariance: FloatArray = np.empty(6)
    within: FloatArray = np.empty(6)
    for resource, count in product(range(2), range(3)):
        origin = 3 * resource + count
        types = canonical_types(count)
        history_weights: list[float] = []
        parent_probabilities: list[float] = []
        for cue0, cue1, action0, action1, following in product(range(2), repeat=5):
            chance = (
                likelihood.item(cue0, resource)
                * likelihood.item(cue1, resource)
                * policies.item(int(types.item(0)), cue0, action0)
                * policies.item(int(types.item(1)), cue1, action1)
                * world.item(following, resource, action0, action1)
            )
            logs: FloatArray = (
                np.zeros(2)
                if arm.neutral_reproduction
                else offspring_log_factors(
                    config, following, np.array([action0, action1], dtype=np.float64)
                )
            )
            weights: FloatArray = np.exp(logs)
            frequency = (weights @ types).item() / np.sum(weights).item()
            descendants: FloatArray = np.array(
                [(1 - frequency) ** 2, 2 * frequency * (1 - frequency), frequency**2]
            )
            transition[3 * following : 3 * following + 3, origin] += (
                chance * descendants
            )
            history_weights.append(chance)
            parent_probabilities.append(frequency)
        probabilities: FloatArray = np.asarray(history_weights)
        selected: FloatArray = np.asarray(parent_probabilities)
        probabilities /= np.sum(probabilities)
        # Center about one represented probability to preserve an exact zero for constant q.
        differences: FloatArray = selected - selected.item(0)
        offset = (probabilities @ differences).item()
        mean[origin] = selected.item(0) + offset
        covariance[origin] = (probabilities @ (differences - offset) ** 2).item()
        within[origin] = (probabilities @ (selected * (1 - selected))).item() / 2
    transition = stochastic(transition, name="exact resource-type transition")
    fractions: FloatArray = np.tile([0.0, 0.5, 1.0], 2)
    from_counts: FloatArray = fractions @ transition
    variance: FloatArray = np.sum(
        transition * (fractions[:, None] - from_counts) ** 2, axis=0
    )
    binomial: FloatArray = mean * (1 - mean) / 2
    if not (
        np.allclose(from_counts, mean, atol=1e-12, rtol=0)
        and np.allclose(variance, within + covariance, atol=1e-12, rtol=0)
        and np.allclose(variance - binomial, covariance / 2, atol=1e-12, rtol=0)
    ):
        raise ProbabilityError(
            "Exact census law disagrees with conditional variance decomposition"
        )
    return CensusLaw(transition, mean, covariance, within, variance, binomial)


def exact_transition(
    config: EcosystemConfig, controller: ControllerTables, arm: ArmSpec
) -> FloatArray:
    """Return the independently enumerated six-state demographic kernel."""
    return exact_demography(config, controller, arm).transition
