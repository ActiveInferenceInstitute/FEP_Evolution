"""A controlled dose of cue information under a frozen native GNN policy."""

from dataclasses import replace
from math import sqrt
from typing import Final

import numpy as np
from scipy.special import rel_entr

from .ecosystem_config import EcosystemConfig
from .ecosystem_simulation import sample_coupled_censuses
from .ecosystem_statistics import census_law, maximum_absolute_error
from .ecosystem_transition import ecosystem_arms, exact_transition
from .ecosystem_types import ControllerTables, CueSweepSummary
from .interval_levels import hoeffding_radius
from .probability import FloatArray, probability, stochastic

STRENGTHS: Final = (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
SWEEP_REPLICATES: Final = 2048
INDEPENDENT: Final = STRENGTHS.index(0.0)
CENSUS_FREQUENCY: Final[FloatArray] = np.array([0.0, 0.5, 1.0] * 2)
CENSUS_REPLETION: Final[FloatArray] = np.array([0.0] * 3 + [1.0] * 3)


def cue_sweep_shapes(generations: int) -> dict[str, tuple[int, ...]]:
    """Declare retained sweep carriers independently of archive shape claims."""
    size = len(STRENGTHS)
    return {
        "sweep_strength": (size,),
        "sweep_physical_cue": (size, 2, 2),
        "sweep_reference_information": (size,),
        "sweep_transition": (size, 6, 6),
        "sweep_exact_law": (size, generations + 1, 6),
        "sweep_event_census": (size, SWEEP_REPLICATES, generations + 1),
        "sweep_empirical_law": (size, generations + 1, 6),
        "sweep_joint_tv": (size,),
        "sweep_exact_marginal_change": (size, 2),
        "sweep_sample_marginal_change": (size, 2),
        "sweep_sample_marginal_mcse": (size, 2),
    }


def cue_channel_bank(likelihood: FloatArray, prior: FloatArray) -> FloatArray:
    """Interpolate through the independent channel to a feasible reversed contrast.

    The reversed contrast has magnitude one for a uniform two-state prior.
    Otherwise reduce it if needed to keep every observation probability valid.
    The expected cue probabilities under the input prior are fixed throughout.
    """
    baseline: FloatArray = (likelihood @ prior)[:, None]
    contrast: FloatArray = likelihood - baseline
    reverse_scale = min(
        [
            1.0,
            *(
                baseline.item(row, 0) / contrast.item(row, column)
                for row in range(2)
                for column in range(2)
                if contrast.item(row, column) > 0
            ),
        ]
    )
    return np.stack(
        [
            likelihood.copy()
            if strength == 1
            else stochastic(
                np.maximum(
                    0,
                    baseline
                    + (strength if strength >= 0 else strength * reverse_scale)
                    * contrast,
                ),
                name="physical cue sweep",
            )
            for strength in STRENGTHS
        ]
    )


def run_cue_sweep(
    config: EcosystemConfig,
    controller: ControllerTables,
    prior: FloatArray,
    authored_transition: FloatArray,
    shuffled_transition: FloatArray,
) -> tuple[dict[str, FloatArray], CueSweepSummary]:
    """Enumerate each exact kernel and independently simulate its cue-to-census events."""
    likelihood = stochastic(controller.likelihood, name="authored cue likelihood")
    reference_prior = probability(prior, name="authored reference prior")
    channels = cue_channel_bank(likelihood, reference_prior)
    reference: FloatArray = likelihood @ reference_prior
    arm = ecosystem_arms()[0]
    uniforms: FloatArray = np.random.default_rng(
        np.random.SeedSequence([config.seed, 307])
    ).random((SWEEP_REPLICATES, config.generations, 7))
    arrays = {
        name: np.empty(shape, dtype=np.float64)
        for name, shape in cue_sweep_shapes(config.generations).items()
    }
    arrays["sweep_strength"] = np.asarray(STRENGTHS)
    arrays["sweep_physical_cue"] = channels
    source_action: FloatArray = controller.policies.transpose(0, 2, 1) @ reference
    reference_cue_error = 0.0
    reference_action_error = 0.0
    for level in range(len(STRENGTHS)):
        channel: FloatArray = np.take(channels, [level], axis=0).squeeze(axis=0)
        predictive_cue: FloatArray = channel @ reference_prior
        predictive_action: FloatArray = (
            controller.policies.transpose(0, 2, 1) @ predictive_cue
        )
        reference_cue_error = max(
            reference_cue_error, maximum_absolute_error(predictive_cue - reference)
        )
        reference_action_error = max(
            reference_action_error,
            maximum_absolute_error(predictive_action - source_action),
        )
        arrays["sweep_reference_information"][level] = max(
            0.0,
            np.sum(
                rel_entr(
                    channel * reference_prior,
                    reference[:, None] * reference_prior,
                )
            ).item(),
        )
        transition = exact_transition(
            config, replace(controller, likelihood=channel), arm
        )
        exact = census_law(config, transition)
        states = sample_coupled_censuses(config, controller, channel, uniforms)
        arrays["sweep_transition"][level] = transition
        arrays["sweep_exact_law"][level] = exact
        arrays["sweep_event_census"][level] = states
        for generation in range(config.generations + 1):
            observed = (
                np.take(states, [generation], axis=1).squeeze(axis=1).astype(np.intp)
            )
            arrays["sweep_empirical_law"][level, generation] = (
                np.bincount(observed, minlength=6) / SWEEP_REPLICATES
            )
    exact_laws = arrays["sweep_exact_law"]
    terminal: FloatArray = np.take(exact_laws, [-1], axis=1).squeeze(axis=1)
    reference_terminal: FloatArray = np.take(terminal, [INDEPENDENT], axis=0)
    differences: FloatArray = terminal - reference_terminal
    arrays["sweep_joint_tv"] = np.sum(np.abs(differences), axis=1) / 2.0
    arrays["sweep_exact_marginal_change"] = np.column_stack(
        (differences @ CENSUS_REPLETION, differences @ CENSUS_FREQUENCY)
    )
    samples: FloatArray = np.take(arrays["sweep_event_census"], [-1], axis=2).squeeze(
        axis=2
    )
    independent_samples: FloatArray = np.take(samples, [INDEPENDENT], axis=0)
    replete_difference: FloatArray = np.floor_divide(samples, 3) - np.floor_divide(
        independent_samples, 3
    )
    count_difference: FloatArray = (
        np.remainder(samples, 3) - np.remainder(independent_samples, 3)
    ) / 2.0
    paired: FloatArray = np.stack((replete_difference, count_difference), axis=2)
    arrays["sweep_sample_marginal_change"] = np.mean(paired, axis=1)
    arrays["sweep_sample_marginal_mcse"] = np.std(paired, axis=1, ddof=1) / sqrt(
        SWEEP_REPLICATES
    )
    kernels = arrays["sweep_transition"]
    independent_kernel: FloatArray = np.take(kernels, [INDEPENDENT], axis=0).squeeze(
        axis=0
    )
    aligned_kernel: FloatArray = np.take(kernels, [-1], axis=0).squeeze(axis=0)
    orientation_difference: FloatArray = np.take(terminal, [-1], axis=0) - np.take(
        terminal, [0], axis=0
    )
    information = arrays["sweep_reference_information"]
    # Exchanging the two cue labels reverses what a fixed decoder does with the
    # signal. Exchanging the decoder's cue axis as well is a pure relabeling.
    exchanged_cue: FloatArray = likelihood[::-1, :].copy()
    exchanged_decoder: FloatArray = controller.policies[:, ::-1, :].copy()
    cue_only = exact_transition(
        config, replace(controller, likelihood=exchanged_cue), arm
    )
    relabeled = exact_transition(
        config,
        replace(controller, likelihood=exchanged_cue, policies=exchanged_decoder),
        arm,
    )
    # Per mass-coordinate Hoeffding bounds plus a union bound over the panel.
    comparisons = len(STRENGTHS) * config.generations * 6
    return arrays, CueSweepSummary(
        reference_cue_error=reference_cue_error,
        reference_action_error=reference_action_error,
        independent_endpoint_error=maximum_absolute_error(
            independent_kernel - shuffled_transition
        ),
        authored_endpoint_error=maximum_absolute_error(
            aligned_kernel - authored_transition
        ),
        independent_information=information.item(INDEPENDENT),
        inverted_information=information.item(0),
        aligned_information=information.item(-1),
        inverted_replete_change=arrays["sweep_exact_marginal_change"].item(0, 0),
        inverted_type1_change=arrays["sweep_exact_marginal_change"].item(0, 1),
        alignment_joint_tv=sum(
            abs(orientation_difference.item(index)) for index in range(6)
        )
        / 2,
        maximum_sample_error=maximum_absolute_error(
            exact_laws - arrays["sweep_empirical_law"]
        ),
        simultaneous_sample_bound=hoeffding_radius(comparisons, SWEEP_REPLICATES),
        simultaneous_coordinates=float(comparisons),
        relabeling_restoration_error=maximum_absolute_error(
            relabeled - authored_transition
        ),
        relabeling_cue_only_change=maximum_absolute_error(
            cue_only - authored_transition
        ),
    )
