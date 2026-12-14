"""Finite-horizon growth contrasts and algebraic negative controls."""

from math import sqrt

import numpy as np

from .probability import FloatArray
from .switching_comparator import blind_kernel
from .switching_config import SwitchingConfig
from .switching_design import strategy_names
from .switching_growth import offspring_matrices, path_growth
from .switching_types import SwitchingSummary, maximum_error

SCOPE = "Synthetic finite-horizon expected log abundance per generation; shared Markov environment, private cue/action diversification, large-cohort expectation, no demographic noise or empirical fitting."


def summarize_switching(
    config: SwitchingConfig, arrays: dict[str, FloatArray]
) -> SwitchingSummary:
    exact, sampled = arrays["exact_growth"], arrays["sample_growth"]
    mean: FloatArray = np.mean(sampled, axis=2)
    mcse: FloatArray = np.std(sampled, axis=2, ddof=1) / sqrt(config.replicates)
    errors: FloatArray = np.abs(mean - exact)
    standardized: FloatArray = errors / np.maximum(mcse, 1e-15)
    native_count = len(config.precision)
    blind_start = native_count + 1
    native_best: FloatArray = np.max(exact[:, :native_count], axis=1)
    blind_best: FloatArray = np.max(exact[:, blind_start:-1], axis=1)
    advantage: FloatArray = native_best - blind_best
    paired: FloatArray = np.empty((exact.shape[0], config.replicates))
    neutral_error, cue_error = 0.0, 0.0
    for regime in range(exact.shape[0]):
        native_index = max(
            range(native_count), key=lambda strategy: exact.item((regime, strategy))
        )
        blind_index = max(
            range(blind_start, exact.shape[1] - 1),
            key=lambda strategy: exact.item((regime, strategy)),
        )
        regime_samples: FloatArray = np.take(sampled, [regime], axis=0).squeeze(axis=0)
        paired[regime] = np.take(regime_samples, [native_index], axis=0).squeeze(
            axis=0
        ) - np.take(regime_samples, [blind_index], axis=0).squeeze(axis=0)
        reliability, cost = (
            arrays["regimes"].item((regime, 1)),
            arrays["regimes"].item((regime, 2)),
        )
        for strategy in range(exact.shape[1]):
            policy: FloatArray = np.take(arrays["policies"], [regime], axis=0).squeeze(
                axis=0
            )
            selected: FloatArray = np.take(policy, [strategy], axis=0).squeeze(axis=0)
            neutral = offspring_matrices(selected, reliability, 0.0, 1.0, 1.0)
            neutral_error = max(
                neutral_error,
                maximum_error(path_growth(neutral, arrays["exact_histories"])),
            )
            if reliability == 0.5:
                rate = 0.5 * (selected.item((0, 1)) + selected.item((1, 1)))
                blind = blind_kernel(arrays["comparator_habit"], rate)
                actual = offspring_matrices(
                    selected,
                    reliability,
                    cost,
                    config.match_offspring,
                    config.mismatch_offspring,
                )
                reference = offspring_matrices(
                    blind,
                    reliability,
                    cost,
                    config.match_offspring,
                    config.mismatch_offspring,
                )
                cue_error = max(cue_error, maximum_error(actual - reference))
    arrays.update(
        sample_mean=mean,
        sample_mcse=mcse,
        native_minus_blind_grid=advantage,
        paired_advantage=paired,
        paired_advantage_mcse=np.std(paired, axis=1, ddof=1) / sqrt(config.replicates),
    )
    highest = config.precision.index(max(config.precision))
    native_policy: FloatArray = np.take(
        arrays["native_policies"], [highest], axis=0
    ).squeeze(axis=0)
    zero: FloatArray = np.take(
        arrays["native_policies"], [config.precision.index(0.0)], axis=0
    ).squeeze(axis=0)
    return SwitchingSummary(
        SCOPE,
        strategy_names(config),
        exact.shape[0],
        (1 << config.horizon),
        "Two actual native posteriors and four action-score kernels; unchanged authored A/B/C/D, reused across precision/world grids; no per-event native-call claim.",
        maximum_error(exact - arrays["reference_growth"]),
        neutral_error,
        maximum_error(native_policy - arrays["preference_only_policy"]),
        maximum_error(zero - 0.5),
        cue_error,
        maximum_error(arrays["controller_beliefs"] - arrays["selection_posterior"]),
        maximum_error(
            np.take(arrays["posterior_vfe_and_surprisal"], [0], axis=1)
            - np.take(arrays["posterior_vfe_and_surprisal"], [1], axis=1)
        ),
        maximum_error(arrays["native_policies"] - arrays["selection_policy"]),
        maximum_error(
            arrays["raw_score_reference"] - arrays["raw_score_shifted_native"]
        ),
        maximum_error(
            np.take(arrays["agent_expected_output"], [0], axis=2)
            - np.take(arrays["agent_expected_output"], [1], axis=2)
        ),
        maximum_error(errors),
        maximum_error(standardized),
        max(advantage.item(index) for index in range(advantage.size)),
        min(advantage.item(index) for index in range(advantage.size)),
    )
