"""Explicit native, preference-only and restricted classical policy information sets."""

from math import exp

import numpy as np

from .probability import FloatArray, ProbabilityError
from .switching_comparator import blind_kernel
from .switching_config import SwitchingConfig


def strategy_names(config: SwitchingConfig) -> tuple[str, ...]:
    return (
        *(f"native_precision_{value:g}" for value in config.precision),
        "preference_only",
        *(f"blind_switch_{value:g}" for value in config.blind_switch),
        "cue_arithmetic_greedy",
    )


def strategy_policies(
    config: SwitchingConfig,
    tables: dict[str, FloatArray],
    reliability: float,
    cost: float,
) -> FloatArray:
    """Greedy comparator knows world reliability and R, with an authored mismatch prior.

    It sees only the present private cue, resets its mismatch prior to the authored
    prior, and maximizes arithmetic expected offspring for that lifetime. Its
    posterior is the retained native conditioning of the authored comparator model,
    and an action matches the environment with that posterior's mass on the action.
    It has no knowledge of past environments or current population composition.
    Blind comparators read no cue: each is the authored habit mixture at its fixed
    switch probability, the same for both cues.
    """
    worlds: FloatArray = tables["comparator_reliability"]
    candidates = [w for w in range(worlds.size) if worlds.item(w) == reliability]
    if len(candidates) != 1:
        raise ProbabilityError("no authored comparator world has this reliability")
    posterior: FloatArray = np.take(
        tables["comparator_beliefs"], candidates, axis=0
    ).squeeze(axis=0)
    policies = [
        np.take(tables["native_policies"], [index], axis=0).squeeze(axis=0)
        for index in range(len(config.precision))
    ]
    policies.append(tables["preference_only_policy"].copy())
    for rate in config.blind_switch:
        policies.append(blind_kernel(tables["comparator_habit"], rate))
    greedy: FloatArray = np.zeros((2, 2))
    for cue in range(2):
        expected: list[float] = []
        for action in range(2):
            match_probability = posterior.item(cue, action)
            expected.append(
                (
                    match_probability * config.match_offspring
                    + (1 - match_probability) * config.mismatch_offspring
                )
                * exp(-cost * action)
            )
        # Exact ties diversify uniformly rather than introducing an arbitrary asymmetry.
        best = max(expected)
        winners = [action for action, value in enumerate(expected) if value == best]
        for action in winners:
            greedy[cue, action] = 1 / len(winners)
    policies.append(greedy)
    return np.stack(policies)
