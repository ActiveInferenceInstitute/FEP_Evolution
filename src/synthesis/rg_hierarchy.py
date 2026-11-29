"""Two-stage generator composition is distinct from autonomous coarse dynamics."""

from collections.abc import Mapping
from math import isfinite

import numpy as np
from scipy.linalg import expm

from .probability import FloatArray, ProbabilityError
from .renormalization import (
    GeneratorRG,
    generator_from_rates,
    moran_generator,
    product_generator,
    renormalize,
)
from .rg_memory import freeze, maximum
from .rg_study import RGConfig


def hierarchy_diagnostics(config: RGConfig) -> dict[str, FloatArray]:
    """Compare nested operators and propagators on one physical clock, plus a wrong clock."""
    source = product_generator((config.slow_rate, *config.fast_rates))
    heterogeneous = source.copy()
    for state in range(8):
        heterogeneous[state ^ 4, state] *= 1 + config.heterogeneity * (
            1 if state & 2 == 0 else -1
        )
    times: FloatArray = np.asarray(config.times)
    composition: FloatArray = np.empty((2, 3))
    clock: FloatArray = np.empty((2, len(config.times)))
    wrong: FloatArray = np.empty(clock.shape)
    closure: FloatArray = np.empty(clock.shape)
    for index, q in enumerate((source, generator_from_rates(heterogeneous))):
        first = renormalize(
            q, tuple(i // 2 for i in range(8)), time_scale=config.time_scale
        )
        second = renormalize(first.coarse, (0, 0, 1, 1), time_scale=config.time_scale)
        direct = renormalize(
            q, (0, 0, 0, 0, 1, 1, 1, 1), time_scale=config.time_scale**2
        )
        composition[index] = (
            maximum(second.coarse - direct.coarse),
            maximum(first.lifting @ second.lifting - direct.lifting),
            maximum(second.aggregation @ first.aggregation - direct.aggregation),
        )
        for column, time in enumerate(config.times):
            actual: FloatArray = direct.projected_kernel(time)
            shared_clock: FloatArray = (
                second.aggregation
                @ expm(config.time_scale * time * first.coarse)
                @ second.lifting
            )
            missing_clock: FloatArray = (
                second.aggregation @ expm(time * first.coarse) @ second.lifting
            )
            autonomous: FloatArray = expm(time * second.coarse)
            clock[index, column] = maximum(actual - shared_clock)
            wrong[index, column] = maximum(actual - missing_clock)
            closure[index, column] = maximum(actual - autonomous)
    freeze(times, composition, clock, wrong, closure)
    return {
        "hierarchy_times": times,
        "hierarchy_composition_errors": composition,
        "hierarchy_common_clock_error": clock,
        "hierarchy_wrong_clock_error": wrong,
        "hierarchy_autonomous_error": closure,
    }


NESTED_CASES = ("exact", "both_scales", "intermediate_failure", "moran")
NESTED_TERMS = ("total", "fine_hidden", "intermediate_hidden")


def nested_semigroup_defect(
    first: GeneratorRG, second: GeneratorRG, after: float, before: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the direct two-lag defect and its two signed matrices.

    Both lags use the final clock. Projections are those of nested stationary
    conditional lifts, and the intermediate term retains the *exact*
    projected first propagators between the lifts.
    """
    if not np.array_equal(first.coarse, second.fine):
        raise ProbabilityError(
            "second reduction must act on the first coarse generator"
        )
    scale = first.time_scale * second.time_scale
    if not all(
        isfinite(time) and time >= 0 for time in (after, before)
    ) or not isfinite((after + before) * scale):
        raise ProbabilityError(
            "nested lags must be finite and nonnegative on the final clock"
        )
    c1, l1 = first.aggregation, first.lifting
    c2, l2 = second.aggregation, second.lifting
    c: FloatArray = c2 @ c1
    lift: FloatArray = l1 @ l2
    left: FloatArray = c @ expm((scale * after) * first.fine)
    right: FloatArray = expm((scale * before) * first.fine) @ lift
    exact_intermediate_left: FloatArray = left @ l1
    exact_intermediate_right: FloatArray = c1 @ right
    once: FloatArray = c @ expm((scale * (after + before)) * first.fine) @ lift
    total: FloatArray = once - (left @ lift) @ (c @ right)
    fine_hidden: FloatArray = left @ (right - l1 @ exact_intermediate_right)
    intermediate_hidden: FloatArray = exact_intermediate_left @ (
        exact_intermediate_right - l2 @ (c2 @ exact_intermediate_right)
    )
    return total, fine_hidden, intermediate_hidden


def _cube_controls(config: RGConfig) -> tuple[FloatArray, FloatArray, FloatArray]:
    exact = product_generator((config.slow_rate, *config.fast_rates))
    both = exact.copy()
    intermediate_failure = exact.copy()
    for state in range(8):
        fine_sign = 1 if state & 1 == 0 else -1
        middle_sign = 1 if state & 2 == 0 else -1
        both[state ^ 4, state] *= (
            1 + config.heterogeneity * (middle_sign + fine_sign) / 2
        )
        intermediate_failure[state ^ 2, state] *= 1 + config.heterogeneity * fine_sign
    return exact, generator_from_rates(both), generator_from_rates(intermediate_failure)


def nested_semigroup_diagnostics(config: RGConfig) -> dict[str, FloatArray]:
    """Retain both signed terms for each hierarchy and matched pair of lags."""
    census = config.population_size
    threshold = census // 2
    cuts = sorted({threshold // 2, threshold, (threshold + census) // 2})
    intermediate = tuple(sum(k > cut for cut in cuts) for k in range(census + 1))
    final = tuple(int(start > threshold) for start in (0, *(c + 1 for c in cuts)))
    population = moran_generator(census, config.selection, config.mutation_rate)
    cases = (
        *((q, (0, 0, 1, 1, 2, 2, 3, 3), (0, 0, 1, 1)) for q in _cube_controls(config)),
        (population, intermediate, final),
    )
    matrix_shape = len(cases), len(config.times), 2, 2
    arrays: dict[str, FloatArray] = {
        "nested_semigroup_" + term: np.empty(matrix_shape) for term in NESTED_TERMS
    }
    residuals: FloatArray = np.empty((len(cases), 2))
    for index, (q, groups, final_groups) in enumerate(cases):
        first = renormalize(q, groups, time_scale=config.time_scale)
        second = renormalize(first.coarse, final_groups, time_scale=config.time_scale)
        direct_labels = tuple(final_groups[group] for group in groups)
        direct = renormalize(q, direct_labels, time_scale=config.time_scale**2)
        residuals[index] = (
            second.time_scale * first.lumpability_residual,
            direct.lumpability_residual,
        )
        for sample, time in enumerate(config.times):
            for term, matrix in zip(
                NESTED_TERMS,
                nested_semigroup_defect(first, second, time, time),
                strict=True,
            ):
                arrays["nested_semigroup_" + term][index, sample] = matrix
    arrays["nested_lumpability"] = residuals
    freeze(*arrays.values())
    return arrays


def nested_semigroup_checks(arrays: Mapping[str, FloatArray]) -> dict[str, float]:
    """Bind the matrix identity and the exact/recovered controls to acceptance."""
    total, fine, intermediate = (
        arrays["nested_semigroup_" + term] for term in NESTED_TERMS
    )
    return {
        "nested_semigroup_identity_error": maximum(total - fine - intermediate),
        "nested_semigroup_exact_error": maximum(
            np.take(np.stack((total, fine, intermediate)), [0, 2], axis=1)
        ),
        "nested_final_closure_error": maximum(
            np.take(np.take(arrays["nested_lumpability"], [0, 2], axis=0), [1], axis=1)
        ),
    }


def nested_semigroup_curves(arrays: Mapping[str, FloatArray]) -> dict[str, FloatArray]:
    """Use the maximum column TV norm of each signed term across final starts."""
    return {
        term: 0.5
        * np.max(np.sum(np.abs(arrays["nested_semigroup_" + term]), axis=2), axis=2)
        for term in NESTED_TERMS
    }
