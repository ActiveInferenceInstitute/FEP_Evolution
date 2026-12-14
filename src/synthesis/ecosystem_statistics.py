"""Conditional exact laws and Monte Carlo summaries with fixed named estimands."""

from collections.abc import Mapping
from dataclasses import replace
from math import sqrt

import numpy as np

from .ecosystem_config import EcosystemConfig
from .ecosystem_transition import ecosystem_arms, exact_transition
from .ecosystem_types import (
    ArmSummary,
    ControllerTables,
    CueSweepSummary,
    CueUseSummary,
    EcosystemSummary,
    FirstPassageSummary,
)
from .probability import FloatArray, probability, stochastic

SCOPE = "Two-individual synthetic population with ecological inheritance; no empirical validation or universal ecosystem theorem."


def maximum_absolute_error(values: FloatArray) -> float:
    return max(abs(values.item(index)) for index in range(values.size))


def census_law(config: EcosystemConfig, transition: FloatArray) -> FloatArray:
    """Propagate the joint law from the configured initial census."""
    law: FloatArray = np.zeros((config.generations + 1, 6))
    law[0, 3 * config.initial_resource + config.initial_type1_count] = 1
    for generation in range(config.generations):
        law[generation + 1] = transition @ law[generation]
    return law


def cue_use_analysis(
    config: EcosystemConfig,
    controller: ControllerTables,
    prior: FloatArray,
    coupled: FloatArray,
) -> tuple[dict[str, FloatArray], CueUseSummary]:
    """Intervene on the cue used by each native policy; keep the world fixed."""
    likelihood = stochastic(controller.likelihood, name="physical cue likelihood")
    cue_reference = probability(likelihood @ probability(prior), name="reference cues")
    cue_blind: FloatArray = controller.policies.transpose(0, 2, 1) @ cue_reference
    shuffled_policy: FloatArray = np.repeat(cue_blind[:, None, :], 2, axis=1)
    arm = ecosystem_arms()[0]
    shuffled = exact_transition(
        config, replace(controller, policies=shuffled_policy), arm
    )
    original_law, shuffled_law = (
        census_law(config, coupled),
        census_law(config, shuffled),
    )
    difference: FloatArray = original_law - shuffled_law
    null_likelihood: FloatArray = np.repeat(cue_reference[:, None], 2, axis=1)
    null_coupled = exact_transition(
        config, replace(controller, likelihood=null_likelihood), arm
    )
    null_shuffled = exact_transition(
        config,
        replace(controller, likelihood=null_likelihood, policies=shuffled_policy),
        arm,
    )

    return {
        "cue_reference": cue_reference,
        "cue_shuffled_policy": cue_blind,
        "cue_shuffled_transition": shuffled,
        "cue_shuffled_state_law": shuffled_law,
    }, CueUseSummary(
        reference_action_error=maximum_absolute_error(
            (shuffled_policy - controller.policies).transpose(0, 2, 1) @ cue_reference
        ),
        uninformative_cue_error=maximum_absolute_error(null_coupled - null_shuffled),
        initial_joint_tv=sum(abs(difference.item(1, state)) for state in range(6)) / 2,
        endpoint_joint_tv=sum(abs(difference.item(-1, state)) for state in range(6))
        / 2,
        endpoint_replete_change=sum(
            difference.item(-1, state) for state in range(3, 6)
        ),
        endpoint_type1_change=sum(
            difference.item(-1, state) * (state % 3) / 2 for state in range(6)
        ),
    )


def state_laws(
    config: EcosystemConfig, arrays: Mapping[str, FloatArray], transition: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Propagate the independent six-state oracle and count simulated states."""
    exact: FloatArray = np.zeros((3, config.generations + 1, 6))
    empirical: FloatArray = np.empty_like(exact)
    for arm in range(3):
        arm_transition: FloatArray = np.take(transition, [arm], axis=0).squeeze(axis=0)
        exact[arm] = census_law(config, arm_transition)
        for generation in range(config.generations + 1):
            observed = (
                3 * arrays["resource"][arm, :, generation]
                + arrays["type_count"][arm, :, generation]
            ).astype(int)
            empirical[arm, generation] = (
                np.bincount(observed, minlength=6) / config.replicates
            )
    return exact, empirical


def summarize_ecosystem(
    arrays: Mapping[str, FloatArray],
    marginal_error: float,
    cue_use: CueUseSummary,
    cue_sweep: CueSweepSummary,
    passage: FirstPassageSummary,
) -> EcosystemSummary:
    """Paired feedback effects are finite-model Monte Carlo estimands, not validation."""
    resource, counts = arrays["resource"], arrays["type_count"]
    coupled_resource: FloatArray = resource[0, :, 1:]
    decoupled_resource: FloatArray = resource[1, :, 1:]
    coupled_final: FloatArray = counts[0, :, -1]
    decoupled_final: FloatArray = counts[1, :, -1]
    resource_difference: FloatArray = np.mean(coupled_resource, axis=1) - np.mean(
        decoupled_resource, axis=1
    )
    type_difference: FloatArray = (coupled_final - decoupled_final) / 2
    arms: list[ArmSummary] = []
    for index, arm in enumerate(ecosystem_arms()):
        final_resource: FloatArray = resource[index, :, -1]
        final_counts: FloatArray = counts[index, :, -1]
        fixation: FloatArray = np.equal(final_counts, 2).astype(np.float64)
        offspring: FloatArray = np.take(
            arrays["log_offspring"], [index], axis=0
        ).squeeze(axis=0)
        exact: FloatArray = np.take(arrays["exact_state_law"], [index], axis=0).squeeze(
            axis=0
        )
        empirical: FloatArray = np.take(
            arrays["empirical_state_law"], [index], axis=0
        ).squeeze(axis=0)
        arms.append(
            ArmSummary(
                arm=arm.name,
                final_replete_fraction=np.mean(final_resource).item(),
                final_type1_frequency=np.mean(final_counts).item() / 2,
                final_type1_fixation_fraction=np.mean(fixation).item(),
                mean_log_offspring=np.mean(offspring).item(),
                maximum_empirical_state_error=maximum_absolute_error(exact - empirical),
            )
        )
    neutral_selection: FloatArray = np.take(
        arrays["selection_type1"], [2], axis=0
    ).squeeze(axis=0)
    neutral_counts: FloatArray = counts[2, :, :-1]
    transition: FloatArray = arrays["transition"]
    return EcosystemSummary(
        scope=SCOPE,
        arms=tuple(arms),
        paired_resource_effect=np.mean(resource_difference).item(),
        paired_resource_mcse=np.std(resource_difference, ddof=1).item()
        / sqrt(resource_difference.size),
        paired_type1_effect=np.mean(type_difference).item(),
        paired_type1_mcse=np.std(type_difference, ddof=1).item()
        / sqrt(type_difference.size),
        neutral_selection_error=maximum_absolute_error(
            neutral_selection - neutral_counts / 2
        ),
        controller_marginal_error=marginal_error,
        transition_normalization_error=max(
            abs(
                sum(
                    transition.item(arm, row, column)
                    for row in range(transition.shape[1])
                )
                - 1
            )
            for arm in range(transition.shape[0])
            for column in range(transition.shape[2])
        ),
        cue_use=cue_use,
        cue_sweep=cue_sweep,
        first_passage=passage,
        native_policy_cache="Two native GNN posterior calls and four action-score kernel calls construct a lifetime table reused at every event; local SciPy softmax supplies policy probabilities.",
    )
