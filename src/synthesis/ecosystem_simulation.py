"""Seeded event simulation; it never samples from the exact six-state oracle."""

from typing import Final

import numpy as np

from .ecosystem_config import EcosystemConfig
from .ecosystem_transition import (
    canonical_types,
    ecosystem_arms,
    offspring_log_factors,
    resource_kernel,
)
from .ecosystem_types import ControllerTables
from .probability import FloatArray

EVENT_UNIFORMS: Final = 7
"""Uniforms per replicate and generation: a cue, an action and a parent choice for each
of two individuals, and one resource transition."""


def simulate_ecosystem(
    config: EcosystemConfig, controller: ControllerTables
) -> tuple[tuple[str, FloatArray], ...]:
    """Simulate cues, joint actions, persistent resource, and two offspring parents.

    The same seven uniforms per replicate/generation couple counterfactual arms.
    Offspring are exchangeable and canonically reordered by inherited type.
    """
    r, t = config.replicates, config.generations
    uniforms: FloatArray = np.random.default_rng(
        np.random.SeedSequence([config.seed, 101])
    ).random((r, t, EVENT_UNIFORMS))
    arrays: dict[str, FloatArray] = {
        name: np.empty((3, r, t, 2))
        for name in (
            "observations",
            "actions",
            "agent_types",
            "log_offspring",
            "offspring_parent",
        )
    }
    arrays.update(
        {name: np.empty((3, r, t)) for name in ("world_abundance", "selection_type1")}
    )
    resource: FloatArray = np.empty((3, r, t + 1))
    counts: FloatArray = np.empty_like(resource)
    resource[:, :, 0], counts[:, :, 0] = (
        config.initial_resource,
        config.initial_type1_count,
    )
    for arm_index, arm in enumerate(ecosystem_arms()):
        world = resource_kernel(config, arm.feedback)
        for replicate in range(r):
            replicate_uniforms: FloatArray = np.take(
                uniforms, [replicate], axis=0
            ).squeeze(axis=0)
            for generation in range(t):
                state = int(resource.item(arm_index, replicate, generation))
                types = canonical_types(
                    int(counts.item(arm_index, replicate, generation))
                )
                u: FloatArray = np.take(
                    replicate_uniforms, [generation], axis=0
                ).squeeze(axis=0)
                cues: FloatArray = np.array(
                    [
                        int(u.item(slot) >= controller.likelihood.item(0, state))
                        for slot in range(2)
                    ],
                    dtype=np.float64,
                )
                actions: FloatArray = np.array(
                    [
                        int(
                            u.item(2 + slot)
                            >= controller.policies.item(
                                int(types.item(slot)), int(cues.item(slot)), 0
                            )
                        )
                        for slot in range(2)
                    ],
                    dtype=np.float64,
                )
                abundant = world.item(
                    1, state, int(actions.item(0)), int(actions.item(1))
                )
                following = int(u.item(4) < abundant)
                logs: FloatArray = (
                    np.zeros(2)
                    if arm.neutral_reproduction
                    else offspring_log_factors(config, following, actions)
                )
                weights: FloatArray = np.exp(logs)
                parent0 = weights.item(0) / np.sum(weights).item()
                parents: FloatArray = np.array(
                    [int(u.item(5 + slot) >= parent0) for slot in range(2)],
                    dtype=np.float64,
                )
                resource[arm_index, replicate, generation + 1] = following
                counts[arm_index, replicate, generation + 1] = sum(
                    types.item(int(parents.item(slot))) for slot in range(2)
                )
                arrays["world_abundance"][arm_index, replicate, generation] = abundant
                arrays["selection_type1"][arm_index, replicate, generation] = float(
                    (weights @ types).item() / np.sum(weights).item()
                )
                for name, values in (
                    ("observations", cues),
                    ("actions", actions),
                    ("agent_types", types),
                    ("log_offspring", logs),
                    ("offspring_parent", parents),
                ):
                    arrays[name][arm_index, replicate, generation] = values
    arrays.update(resource=resource, type_count=counts, shared_uniforms=uniforms)
    return tuple(arrays.items())


def sample_coupled_censuses(
    config: EcosystemConfig,
    controller: ControllerTables,
    physical_cue: FloatArray,
    uniforms: FloatArray,
    *,
    neutral_reproduction: bool = False,
) -> FloatArray:
    """Run the original two-agent event order across replicate vectors.

    Use the specified physical cue law and the fixed controller policies. The
    random uniforms are indexed by replicate, generation, and event. The result
    contains only the six-state census indices. Neutral reproduction assigns
    equal parental weights while retaining the same coupled resource process.
    """
    states: FloatArray = np.empty((uniforms.shape[0], config.generations + 1))
    states[:, 0] = 3 * config.initial_resource + config.initial_type1_count
    cue0: FloatArray = np.take(physical_cue, [0], axis=0).squeeze(axis=0)
    action0: FloatArray = np.take(controller.policies, [0], axis=2).reshape(4)
    world: FloatArray = np.take(resource_kernel(config, 1.0), [1], axis=0).reshape(8)
    offspring: FloatArray = (
        np.ones(4)
        if neutral_reproduction
        else np.exp(
            np.log(np.array(config.reproduction))
            - np.array(config.action_cost)[None, :]
        ).reshape(4)
    )
    events = tuple(
        np.take(uniforms, [event], axis=2).squeeze(axis=2)
        for event in range(EVENT_UNIFORMS)
    )
    for generation in range(config.generations):
        census: FloatArray = np.take(states, [generation], axis=1).squeeze(axis=1)
        resource = np.floor_divide(census, 3).astype(np.intp)
        type_count = np.remainder(census, 3)
        type0 = np.equal(type_count, 2)
        type1 = np.greater(type_count, 0)
        u = tuple(
            np.take(event, [generation], axis=1).squeeze(axis=1) for event in events
        )
        cue_probability: FloatArray = np.take(cue0, resource)
        observed0 = np.greater_equal(u[0], cue_probability)
        observed1 = np.greater_equal(u[1], cue_probability)
        action_with_first = np.greater_equal(
            u[2], np.take(action0, 2 * type0 + observed0)
        )
        action_with_second = np.greater_equal(
            u[3], np.take(action0, 2 * type1 + observed1)
        )
        following = np.less(
            u[4],
            np.take(world, 4 * resource + 2 * action_with_first + action_with_second),
        )
        first_weight: FloatArray = np.take(offspring, 2 * following + action_with_first)
        second_weight: FloatArray = np.take(
            offspring, 2 * following + action_with_second
        )
        first_parent: FloatArray = first_weight / (first_weight + second_weight)
        descendant0 = np.where(u[5] < first_parent, type0, type1)
        descendant1 = np.where(u[6] < first_parent, type0, type1)
        states[:, generation + 1] = 3 * following + 1 * descendant0 + descendant1
    return states
