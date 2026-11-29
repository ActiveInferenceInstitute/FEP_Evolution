"""Computed manuscript values for finite switching, without handwritten outcomes."""

import numpy as np

from .manuscript import ManuscriptValue
from .probability import FloatArray, gibbs_policy
from .switching_comparator import blind_kernel
from .switching_growth import offspring_matrices, path_growth
from .switching_types import SwitchingResult
from .table_format import exact_decimals

DISPLAY_TOLERANCE = 5e-13


def _display(value: float) -> str:
    """Print exact contrasts, showing rounding residue below tolerance as zero."""
    return "0" if abs(value) < DISPLAY_TOLERANCE else f"{value:.6g}"


def _fixed(value: float) -> str:
    """Fixed six-decimal cell for computed quantities, never signed zero."""
    text = f"{value:.6f}"
    return text.removeprefix("-") if float(text) == 0.0 else text


BLIND_REFINEMENT_POINTS = 201
NATIVE_REFINEMENT_POINTS = 201


def policy_growth(result: SwitchingResult, regime: int, policy: FloatArray) -> float:
    """Exact finite-horizon growth of one cue-to-action policy in a regime."""
    arrays = dict(result.arrays)
    config = result.config
    probabilities: FloatArray = np.take(
        arrays["history_probability"], [regime], axis=0
    ).squeeze(axis=0)
    values: FloatArray = path_growth(
        offspring_matrices(
            policy,
            arrays["regimes"].item((regime, 1)),
            arrays["regimes"].item((regime, 2)),
            config.match_offspring,
            config.mismatch_offspring,
        ),
        arrays["exact_histories"],
    )
    return float(probabilities @ values)


def blind_growth(result: SwitchingResult, regime: int, rate: float) -> float:
    """Exact finite-horizon growth of one constant blind switch rate in a regime."""
    habits: FloatArray = dict(result.arrays)["comparator_habit"]
    return policy_growth(result, regime, blind_kernel(habits, rate))


def native_policy_at(result: SwitchingResult, precision: float) -> FloatArray:
    """Native policy at any nonnegative precision from the retained scores.

    The construction is the controller's own softmax of the retained action
    scores, so it reproduces the retained native policies at every configured
    precision.
    """
    scores: FloatArray = dict(result.arrays)["controller_scores"]
    return gibbs_policy(-scores, precision, axis=1)


def native_reconstruction_error(result: SwitchingResult) -> float:
    """Largest gap between local and retained native policies on the grid."""
    retained: FloatArray = dict(result.arrays)["native_policies"]
    worst = 0.0
    for index, precision in enumerate(result.config.precision):
        expected: FloatArray = np.take(retained, [index], axis=0).squeeze(axis=0)
        gap: FloatArray = np.abs(native_policy_at(result, precision) - expected)
        worst = max(worst, max(gap.item(i) for i in range(gap.size)))
    return worst


def native_growth(result: SwitchingResult, regime: int, precision: float) -> float:
    """Exact finite-horizon growth of the native policy at one precision."""
    return policy_growth(result, regime, native_policy_at(result, precision))


def native_refinement(result: SwitchingResult) -> FloatArray:
    """Best native precision per regime on a fine grid from zero to the maximum.

    Columns give the maximizing precision and its exact finite-horizon growth.
    The declared coarse precisions are included, so the refined optimum never
    falls below the coarse-grid optimum. Precisions above the largest configured
    value are outside the declared range and are not searched.
    """
    config = result.config
    top = max(config.precision)
    step = NATIVE_REFINEMENT_POINTS - 1
    precisions = sorted(
        {*(top * point / step for point in range(NATIVE_REFINEMENT_POINTS))}
        | set(config.precision)
    )
    refined: FloatArray = np.empty((result.summary.regime_count, 2))
    for index in range(result.summary.regime_count):
        best_precision, best_growth = 0.0, -np.inf
        for precision in precisions:
            growth = native_growth(result, index, precision)
            if growth > best_growth:
                best_precision, best_growth = precision, growth
        refined[index] = (best_precision, best_growth)
    return refined


def blind_refinement(result: SwitchingResult) -> FloatArray:
    """Best constant blind switch rate per regime on a fine rate grid.

    Columns give the maximizing rate and its exact finite-horizon growth. The
    declared coarse rates are included, so the refined optimum never falls
    below the coarse-grid optimum.
    """
    config = result.config
    step = BLIND_REFINEMENT_POINTS - 1
    rates = sorted(
        {*(point / step for point in range(BLIND_REFINEMENT_POINTS))}
        | set(config.blind_switch)
    )
    refined: FloatArray = np.empty((result.summary.regime_count, 2))
    for index in range(result.summary.regime_count):
        best_rate, best_growth = 0.0, -np.inf
        for rate in rates:
            growth = blind_growth(result, index, rate)
            if growth > best_growth:
                best_rate, best_growth = rate, growth
        refined[index] = (best_rate, best_growth)
    return refined


def switching_values(result: SwitchingResult) -> tuple[ManuscriptValue, ...]:
    values: list[ManuscriptValue] = []
    for name, value in (
        ("seed", result.config.seed),
        ("horizon", result.config.horizon),
        ("replicates", result.config.replicates),
    ):
        values.append(
            ManuscriptValue(
                "switching." + name, str(value), "config/switching.json:" + name
            )
        )
    for name, value in (
        ("regimes", result.summary.regime_count),
        ("histories", result.summary.exact_history_count),
        ("enumeration_error", result.summary.enumeration_error),
        ("neutral_growth_error", result.summary.neutral_growth_error),
        ("preference_policy_error", result.summary.preference_policy_error),
        ("zero_precision_error", result.summary.zero_precision_error),
        ("uninformative_cue_error", result.summary.uninformative_cue_error),
        ("posterior_selection_error", result.summary.posterior_selection_error),
        ("vfe_attainment_error", result.summary.vfe_attainment_error),
        ("policy_selection_error", result.summary.policy_selection_error),
        ("raw_score_shift_error", result.summary.raw_score_shift_error),
        (
            "agent_output_factorization_error",
            result.summary.agent_output_factorization_error,
        ),
        ("maximum_mc_error", result.summary.maximum_mc_error),
        ("maximum_mc_standardized_error", result.summary.maximum_mc_standardized_error),
        ("best_native_minus_blind_grid", result.summary.best_native_minus_blind_grid),
        ("worst_native_minus_blind_grid", result.summary.worst_native_minus_blind_grid),
        ("native_posterior_calls", result.execution.posterior_calls),
        ("native_score_calls", result.execution.action_score_calls),
        ("comparator_posterior_calls", result.comparator_execution.posterior_calls),
    ):
        values.append(
            ManuscriptValue(
                "switching." + name, f"{value:.6g}", "switching/summary.json:" + name
            )
        )
    settings = ["| Setting | Configured value |", "|---|---|"]
    for label, value in (
        ("Seed", str(result.config.seed)),
        ("Horizon", str(result.config.horizon)),
        ("Independent environmental histories", str(result.config.replicates)),
        (
            "Environmental persistence",
            "; ".join(f"{value:g}" for value in result.config.persistence),
        ),
        (
            "World cue reliability",
            "; ".join(f"{value:g}" for value in result.config.world_reliability),
        ),
        ("Switch cost", "; ".join(f"{value:g}" for value in result.config.switch_cost)),
        (
            "Native policy precision",
            "; ".join(f"{value:g}" for value in result.config.precision),
        ),
        (
            "Blind switch rates",
            "; ".join(f"{value:g}" for value in result.config.blind_switch),
        ),
        ("Matched offspring factor", f"{result.config.match_offspring:g}"),
        ("Mismatched offspring factor", f"{result.config.mismatch_offspring:g}"),
    ):
        settings.append(f"| {label} | {value} |")
    values.append(
        ManuscriptValue(
            "switching.configuration", "\n".join(settings), "config/switching.json"
        )
    )
    arrays = dict(result.arrays)
    rows = [
        "| Persist. | Reliab. | Cost | Precision | Blind rate | Exact | Estimate | MCSE | Access |",
        "|" + "----------:|" * 9,
    ]
    exact = arrays["exact_growth"]
    decimals = tuple(
        exact_decimals(grid)
        for grid in (
            result.config.persistence,
            result.config.world_reliability,
            result.config.switch_cost,
        )
    )
    precision_decimals = exact_decimals(result.config.precision)
    blind_decimals = exact_decimals(result.config.blind_switch)
    native_count = len(result.config.precision)
    blind_start = native_count + 1
    paired_mean = np.mean(arrays["paired_advantage"], axis=1)
    for index in range(result.summary.regime_count):
        parameters = " | ".join(
            f"{arrays['regimes'].item((index, column)):.{decimals[column]}f}"
            for column in range(3)
        )
        native_index = max(
            range(native_count), key=lambda strategy: exact.item((index, strategy))
        )
        blind_index = max(
            range(blind_start, exact.shape[1] - 1),
            key=lambda strategy: exact.item((index, strategy)),
        )
        contrast = arrays["native_minus_blind_grid"].item(index)
        cells = (
            parameters,
            f"{result.config.precision[native_index]:.{precision_decimals}f}",
            f"{result.config.blind_switch[blind_index - blind_start]:.{blind_decimals}f}",
            _fixed(contrast),
            _fixed(paired_mean.item(index)),
            _fixed(arrays["paired_advantage_mcse"].item(index)),
            _fixed(max(contrast, 0.0)),
        )
        rows.append("| " + " | ".join(cells) + " |")
    refined = blind_refinement(result)
    blind_grid_best: FloatArray = np.max(exact[:, blind_start:-1], axis=1)
    native_best: FloatArray = np.max(exact[:, :native_count], axis=1)
    shortfall: FloatArray = refined[:, 1] - blind_grid_best
    refined_contrast: FloatArray = native_best - refined[:, 1]
    refinement_source = "switching/arrays.npz:exact_growth,exact_histories,history_probability via blind_refinement"
    native_refined = native_refinement(result)
    native_shortfall: FloatArray = native_refined[:, 1] - native_best
    both_refined: FloatArray = native_refined[:, 1] - refined[:, 1]
    native_source = (
        "switching/arrays.npz:controller_scores,native_policies,exact_histories,"
        "history_probability via native_refinement"
    )
    for name, value in (
        ("native_refinement_points", float(NATIVE_REFINEMENT_POINTS)),
        ("native_policy_reconstruction_error", native_reconstruction_error(result)),
        ("native_precision_ceiling", max(result.config.precision)),
        ("max_native_grid_shortfall", float(np.max(native_shortfall))),
        ("worst_native_minus_blind_both_refined", float(np.min(both_refined))),
        ("best_native_minus_blind_both_refined", float(np.max(both_refined))),
    ):
        values.append(
            ManuscriptValue("switching." + name, _display(value), native_source)
        )
    for name, value in (
        ("blind_refinement_points", float(BLIND_REFINEMENT_POINTS)),
        ("max_blind_grid_shortfall", float(np.max(shortfall))),
        ("worst_native_minus_blind_refined", float(np.min(refined_contrast))),
        ("best_native_minus_blind_refined", float(np.max(refined_contrast))),
    ):
        values.append(
            ManuscriptValue("switching." + name, _display(value), refinement_source)
        )
    values.append(
        ManuscriptValue(
            "switching.table",
            "\n".join(rows),
            "switching/arrays.npz:exact_growth,native_minus_blind_grid,paired_advantage,paired_advantage_mcse",
        )
    )
    return tuple(values)
