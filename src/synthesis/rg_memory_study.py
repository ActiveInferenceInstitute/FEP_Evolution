"""Source-configured finite RG memory, initial-slip, transfer and clock study."""

from math import exp

import numpy as np

from .probability import FloatArray, ProbabilityError
from .rg_filter_model import load_filter_model
from .rg_filtering import filtering_checks, filtering_diagnostics
from .rg_hierarchy import (
    hierarchy_diagnostics,
    nested_semigroup_checks,
    nested_semigroup_diagnostics,
)
from .rg_memory import freeze, maximum
from .rg_memory_case import evaluate_case
from .rg_memory_design import RGMemoryConfig, memory_cases
from .rg_memory_entropy import entropy_checks, entropy_diagnostics
from .rg_memory_types import RGCaseSummary, RGMemoryResult
from .rg_study import RGConfig
from .rg_survival import survival_checks, survival_diagnostics


def run_rg_memory_study(config: RGConfig, settings: RGMemoryConfig) -> RGMemoryResult:
    """Use all fine initial basis laws; no GNN epoch is touched and no data are fitted."""
    _ = settings.checked_parameters()
    if (
        config.population_size + 1 > settings.max_fine_states
        or max(config.times) > settings.max_time
    ):
        raise ProbabilityError(
            "configured fine dimension or stop exceeds the declared bounded memory study"
        )
    cases = memory_cases(config, settings)
    filter_model = load_filter_model()
    arrays: dict[str, FloatArray] = {
        "sample_times": np.asarray(config.times),
        "laplace_parameters": np.asarray(settings.laplace_parameters),
        **hierarchy_diagnostics(config),
        **nested_semigroup_diagnostics(config),
        **entropy_diagnostics(config, settings),
        **filtering_diagnostics(config, settings, filter_model),
        **survival_diagnostics(),
    }
    summaries: list[RGCaseSummary] = []
    for name, reduction in cases:
        if (
            maximum(reduction.time_scale * reduction.fine) * max(config.times)
            > settings.rate_time_bound
        ):
            raise ProbabilityError(
                "configured rates/time exceed the qualified memory quadrature domain"
            )
        retained, summary = evaluate_case(name, reduction, config, settings)
        arrays.update(retained)
        summaries.append(summary)
    # Closed-form rank-one counterexample, independent of the projection block algebra.
    a, epsilon = config.time_scale, settings.initial_slip_epsilon
    times = arrays["initial_slip_times"]
    reference_force: FloatArray = np.asarray(
        [
            2 * epsilon * a * exp(-4 * a * time)
            for time in (times.item(i) for i in range(times.size))
        ]
    )
    reference_slip: FloatArray = np.asarray(
        [
            2 * epsilon * a * time * exp(-4 * a * time)
            for time in (times.item(i) for i in range(times.size))
        ]
    )
    force_rows: FloatArray = np.take(
        arrays["initial_slip_forcing_curve"], [0], axis=1
    ).squeeze(axis=1)
    force: FloatArray = np.take(force_rows, [0], axis=1).squeeze(axis=1)
    slip_rows: FloatArray = np.take(
        arrays["initial_slip_exact_resolved"] - arrays["initial_slip_markov_resolved"],
        [0],
        axis=1,
    ).squeeze(axis=1)
    actual_slip: FloatArray = np.take(slip_rows, [0], axis=1).squeeze(axis=1)
    arrays.update(
        initial_slip_analytic_forcing=reference_force,
        initial_slip_analytic_difference=reference_slip,
    )
    by_name = {item.case: item for item in summaries}
    checks = {
        "projection_error": max(item.projection_error for item in summaries),
        "quadrature_identity_error": max(
            item.quadrature_identity_error for item in summaries
        ),
        "quadrature_refinement_error": max(
            item.quadrature_refinement_error for item in summaries
        ),
        "resolvent_error": max(item.resolvent_error for item in summaries),
        "initial_resolvent_error": max(
            item.initial_resolvent_error for item in summaries
        ),
        "lifted_initial_forcing_error": max(
            item.lifted_forcing_error for item in summaries
        ),
        "initial_slip_analytic_forcing_error": maximum(force - reference_force),
        "initial_slip_analytic_law_error": maximum(actual_slip - reference_slip),
        "exact_memory_error": by_name["exact"].memory_at_zero,
        "exact_initial_forcing_error": by_name["exact"].forcing_at_zero,
        "lift_invariant_memory_error": by_name["initial_slip"].memory_at_zero,
        **nested_semigroup_checks(arrays),
        **entropy_checks(arrays),
        **filtering_checks(arrays),
        **survival_checks(arrays),
        "hierarchy_composition_error": maximum(arrays["hierarchy_composition_errors"]),
        "hierarchy_common_clock_error": maximum(arrays["hierarchy_common_clock_error"]),
    }
    if max(checks.values()) > 1e-8:
        raise RuntimeError(
            "finite RG identity/control failed; inspect retained design and numerical tolerance"
        )
    for item in summaries:
        if item.volterra_refined_tv > item.volterra_coarse_tv + 1e-10:
            raise RuntimeError(
                "Volterra grid refinement did not reduce the observed error"
            )
    freeze(*arrays.values())
    return RGMemoryResult(
        config,
        settings,
        tuple(arrays.items()),
        tuple(summaries),
        tuple(checks.items()),
        filter_model.summary(),
    )
