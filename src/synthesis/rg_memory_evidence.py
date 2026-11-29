"""Closed finite-RG archive schema and bounded algebraic/analytic checks."""

from collections.abc import Mapping
from math import exp, isfinite

import numpy as np

from .probability import FloatArray
from .rg_filtering import (
    FILTER_CASES,
    FilterTerm,
    filtering_checks,
    filtering_diagnostics,
)
from .rg_hierarchy import (
    NESTED_CASES,
    NESTED_TERMS,
    hierarchy_diagnostics,
    nested_semigroup_checks,
    nested_semigroup_diagnostics,
)
from .rg_memory import maximum
from .rg_memory_design import RGMemoryConfig, memory_cases
from .rg_memory_entropy import entropy_checks, entropy_diagnostics
from .rg_memory_types import RGCaseSummary
from .rg_study import RGConfig
from .rg_survival import (
    SURVIVAL_CASES,
    SURVIVAL_MAX_STEP,
    SurvivalTerm,
    survival_checks,
    survival_diagnostics,
)


def rg_array_shapes(
    config: RGConfig, settings: RGMemoryConfig
) -> dict[str, tuple[int, ...]]:
    """The producer's complete schema, selected independently of archive metadata."""
    samples, parameters = len(config.times), len(settings.laplace_parameters)
    refined, coarse = 2 * settings.intervals + 1, settings.intervals + 1
    shapes: dict[str, tuple[int, ...]] = {
        "sample_times": (samples,),
        "laplace_parameters": (parameters,),
        "hierarchy_times": (samples,),
        "hierarchy_composition_errors": (2, 3),
        "hierarchy_common_clock_error": (2, samples),
        "hierarchy_wrong_clock_error": (2, samples),
        "hierarchy_autonomous_error": (2, samples),
        "nested_lumpability": (len(NESTED_CASES), 2),
        **{
            "nested_semigroup_" + term: (len(NESTED_CASES), samples, 2, 2)
            for term in NESTED_TERMS
        },
        "filter_times": (samples + 1,),
        "filter_exact_joint": (len(FILTER_CASES), samples + 1, 2, 2),
        "filter_reduced_joint": (len(FILTER_CASES), samples + 1, 2, 2),
        "filter_budget": (len(FILTER_CASES), samples + 1, len(FilterTerm)),
        "entropy_times": (samples + 1,),
        "entropy_fine_laws": (3, samples + 1, 4),
        "entropy_budget": (3, samples + 1, 3),
        "entropy_slip_reference": (samples + 1, 2),
        "initial_slip_analytic_forcing": (refined,),
        "initial_slip_analytic_difference": (refined,),
    }
    survival_grid = (len(SURVIVAL_CASES), SURVIVAL_MAX_STEP + 1)
    shapes.update(
        survival_exact_law=(*survival_grid, 3),
        survival_reduced_law=(*survival_grid, 3),
        survival_budget=(*survival_grid, len(SurvivalTerm)),
        survival_closure_defect=(len(SURVIVAL_CASES),),
        survival_lagged_law=(*survival_grid, 3),
        survival_lagged_kernel=(*survival_grid, 2, 2),
        survival_iterated_kernel=(*survival_grid, 2, 2),
        survival_preparation_defect=(*survival_grid, 2, 4),
        survival_iteration_defect=(*survival_grid, 2, 4),
        survival_total_defect=(*survival_grid, 2, 4),
        survival_cycle_path_oracle=(2, 3),
    )
    for case in ("exact", "heterogeneous", "initial_slip", "moran"):
        n = config.population_size + 1 if case == "moran" else 4
        local: dict[str, tuple[int, ...]] = {
            "G": (n, n),
            "C": (2, n),
            "L": (n, 2),
            "P": (n, n),
            "R": (n, n),
            "A": (2, 2),
            "B": (2, n),
            "D": (n, n),
            "E": (n, 2),
            "times": (refined,),
            "coarse_times": (coarse,),
            "kernel_curve": (refined, 2, 2),
            "coarse_volterra_tv": (coarse,),
            "coarse_volterra_resolved": (coarse, 2, n),
        }
        local.update(
            {
                name: (refined, 2, n)
                for name in (
                    "exact_resolved",
                    "volterra_resolved",
                    "no_forcing_resolved",
                    "markov_resolved",
                    "forcing_curve",
                )
            }
        )
        local.update(
            {
                name: (refined,)
                for name in ("refined_volterra_tv", "omitted_forcing_tv", "markov_tv")
            }
        )
        local.update(
            {
                name: (samples, 2, n)
                for name in (
                    "sample_resolved",
                    "derivative",
                    "markov_term",
                    "initial_forcing",
                    "memory_convolution",
                    "higher_memory_convolution",
                    "identity_residual",
                )
            }
        )
        local.update(
            {
                name: (parameters, 2, 2)
                for name in ("projected_resolvent", "schur_resolvent", "laplace_memory")
            }
        )
        local.update(
            {
                name: (parameters, 2, n)
                for name in (
                    "laplace_initial_forcing",
                    "initial_resolvent_direct",
                    "initial_resolvent_factored",
                )
            }
        )
        shapes.update({case + "_" + name: shape for name, shape in local.items()})
    return shapes


def _at(values: FloatArray, index: int) -> FloatArray:
    return np.take(values, [index], axis=0).squeeze(axis=0)


def _same(left: FloatArray, right: FloatArray, label: str) -> None:
    if (
        left.shape != right.shape
        or not np.all(np.isfinite(left))
        or not np.all(np.isfinite(right))
        or maximum(left - right) > 1e-8
    ):
        raise RuntimeError("RG memory algebraic/analytic evidence mismatch: " + label)


def _scalar(actual: float, declared: float, label: str) -> None:
    if (
        not isfinite(actual)
        or not isfinite(declared)
        or declared < 0
        or abs(actual - declared) > 1e-10 * max(1.0, actual)
    ):
        raise RuntimeError("RG memory summary is not derived from arrays: " + label)


def _tv(delta: FloatArray) -> FloatArray:
    totals: FloatArray = 0.5 * np.sum(np.abs(delta), axis=1)
    return np.asarray(
        [
            max(totals.item((time, column)) for column in range(totals.shape[1]))
            for time in range(totals.shape[0])
        ]
    )


def _case_metrics(
    arrays: Mapping[str, FloatArray], case: RGCaseSummary, settings: RGMemoryConfig
) -> dict[str, float]:
    prefix = case.case + "_"
    a = {
        name.removeprefix(prefix): value
        for name, value in arrays.items()
        if name.startswith(prefix)
    }
    g, c, lift, p, r = (a[name] for name in ("G", "C", "L", "P", "R"))
    block_a, b, d, e = (a[name] for name in ("A", "B", "D", "E"))
    n = g.shape[0]
    _same(p, lift @ c, prefix + "P")
    _same(r, np.eye(n) - p, prefix + "R")
    for name, actual, expected in (
        ("A", block_a, c @ g @ lift),
        ("B", b, c @ g @ r),
        ("D", d, r @ g @ r),
        ("E", e, r @ g @ lift),
    ):
        _same(actual, expected, prefix + name)
    _same(
        a["markov_term"],
        block_a @ a["sample_resolved"],
        prefix + "instantaneous velocity",
    )
    residual: FloatArray = (
        a["derivative"]
        - a["markov_term"]
        - a["initial_forcing"]
        - a["memory_convolution"]
    )
    _same(a["identity_residual"], residual, prefix + "resolved identity")
    _same(_at(a["forcing_curve"], 0), b @ r, prefix + "initial forcing")
    _same(_at(a["kernel_curve"], 0), b @ e, prefix + "initial kernel")
    exact = a["exact_resolved"]
    coarse_reference: FloatArray = np.take(
        exact, list(range(0, exact.shape[0], 2)), axis=0
    )
    coarse_error = _tv(a["coarse_volterra_resolved"] - coarse_reference)
    refined_error = _tv(a["volterra_resolved"] - exact)
    _same(a["coarse_volterra_tv"], coarse_error, prefix + "coarse TV")
    _same(a["refined_volterra_tv"], refined_error, prefix + "refined TV")
    omitted_error = _tv(a["no_forcing_resolved"] - exact)
    markov_error = _tv(a["markov_resolved"] - exact)
    _same(a["omitted_forcing_tv"], omitted_error, prefix + "omitted-forcing TV")
    _same(a["markov_tv"], markov_error, prefix + "Markov TV")
    resolvent_error = initial_error = markov_gap = 0.0
    for index, parameter in enumerate(settings.laplace_parameters):
        projected, schur, memory, force, direct, factored = (
            _at(a[name], index)
            for name in (
                "projected_resolvent",
                "schur_resolvent",
                "laplace_memory",
                "laplace_initial_forcing",
                "initial_resolvent_direct",
                "initial_resolvent_factored",
            )
        )
        coarse_matrix: FloatArray = parameter * np.eye(2) - block_a
        _same(direct @ (parameter * np.eye(n) - g), c, prefix + "fine resolvent")
        _same(
            force @ (parameter * np.eye(n) - d), b @ r, prefix + "unresolved transfer"
        )
        _same(memory, force @ e, prefix + "Laplace memory")
        _same(projected, direct @ lift, prefix + "projected resolvent")
        _same(schur @ (coarse_matrix - memory), np.eye(2), prefix + "Schur inverse")
        _same(factored, schur @ (c + force), prefix + "initial transfer factorization")
        resolvent_error = max(resolvent_error, maximum(projected - schur))
        initial_error = max(initial_error, maximum(direct - factored))
        markov: FloatArray = np.linalg.solve(coarse_matrix, np.eye(2))
        markov_gap = max(markov_gap, maximum(projected - markov))
    return {
        "projection_error": max(maximum(c @ lift - np.eye(2)), maximum(p @ p - p)),
        "strong_closure_defect": maximum(b),
        "lift_invariance_defect": maximum(e),
        "memory_at_zero": maximum(b @ e),
        "forcing_at_zero": maximum(b @ r),
        "lifted_forcing_error": maximum(a["forcing_curve"] @ lift),
        "quadrature_identity_error": maximum(residual),
        "quadrature_refinement_error": maximum(
            a["memory_convolution"] - a["higher_memory_convolution"]
        ),
        "volterra_coarse_tv": maximum(coarse_error),
        "volterra_refined_tv": maximum(refined_error),
        "omitted_forcing_tv": maximum(omitted_error),
        "markov_tv": maximum(markov_error),
        "resolvent_error": resolvent_error,
        "initial_resolvent_error": initial_error,
        "resolvent_markov_gap": markov_gap,
    }


def validate_rg_arrays(
    arrays: Mapping[str, FloatArray],
    config: RGConfig,
    settings: RGMemoryConfig,
    cases: tuple[RGCaseSummary, ...],
    checks: Mapping[str, float],
) -> None:
    """Recompute bounded algebra and the closed-form control; never rerun Volterra or GNN."""
    expected = rg_array_shapes(config, settings)
    if set(arrays) != set(expected):
        raise RuntimeError(
            "RG memory actual archive roster is incomplete or unexpected"
        )
    for name, shape in expected.items():
        values = arrays[name]
        if (
            values.shape != shape
            or values.dtype != np.dtype(np.float64)
            or not np.all(np.isfinite(values))
        ):
            raise RuntimeError(
                "RG memory actual array shape/dtype/finite contract failed"
            )
    _same(arrays["sample_times"], np.asarray(config.times), "sample clock")
    _same(
        arrays["laplace_parameters"],
        np.asarray(settings.laplace_parameters),
        "Laplace grid",
    )
    # Only bounded stationary maps, clock checks and two-lag kernels are regenerated.
    # No fine path grid, memory quadrature or Volterra solver is executed here.
    for name, rg in memory_cases(config, settings):
        for suffix, actual in (
            ("G", rg.time_scale * rg.fine),
            ("C", rg.aggregation),
            ("L", rg.lifting),
            ("A", rg.coarse),
        ):
            _same(arrays[name + "_" + suffix], actual, name + " selected " + suffix)
        _same(
            arrays[name + "_times"],
            np.linspace(0, max(config.times), 2 * settings.intervals + 1),
            name + " refined clock",
        )
        _same(
            arrays[name + "_coarse_times"],
            np.linspace(0, max(config.times), settings.intervals + 1),
            name + " coarse clock",
        )
    for name, actual in (
        hierarchy_diagnostics(config)
        | nested_semigroup_diagnostics(config)
        | entropy_diagnostics(config, settings)
        | filtering_diagnostics(config, settings)
        | survival_diagnostics()
    ).items():
        _same(arrays[name], actual, name)
    metrics = {case.case: _case_metrics(arrays, case, settings) for case in cases}
    for case in cases:
        reported = {
            "projection_error": case.projection_error,
            "strong_closure_defect": case.strong_closure_defect,
            "lift_invariance_defect": case.lift_invariance_defect,
            "memory_at_zero": case.memory_at_zero,
            "forcing_at_zero": case.forcing_at_zero,
            "lifted_forcing_error": case.lifted_forcing_error,
            "quadrature_identity_error": case.quadrature_identity_error,
            "quadrature_refinement_error": case.quadrature_refinement_error,
            "volterra_coarse_tv": case.volterra_coarse_tv,
            "volterra_refined_tv": case.volterra_refined_tv,
            "omitted_forcing_tv": case.omitted_forcing_tv,
            "markov_tv": case.markov_tv,
            "resolvent_error": case.resolvent_error,
            "initial_resolvent_error": case.initial_resolvent_error,
            "resolvent_markov_gap": case.resolvent_markov_gap,
        }
        for name, value in metrics[case.case].items():
            _scalar(value, reported[name], case.case + " " + name)
    times = arrays["initial_slip_times"]
    a, epsilon = config.time_scale, settings.initial_slip_epsilon
    force: FloatArray = np.asarray(
        [2 * epsilon * a * exp(-4 * a * times.item(i)) for i in range(times.size)]
    )
    slip: FloatArray = force * times
    _same(arrays["initial_slip_analytic_forcing"], force, "analytic forcing reference")
    _same(arrays["initial_slip_analytic_difference"], slip, "analytic law reference")
    pattern: FloatArray = np.array([[1.0, -1.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0]])
    _same(
        arrays["initial_slip_forcing_curve"],
        force.reshape(-1, 1, 1) * pattern,
        "closed-form forcing",
    )
    difference: FloatArray = (
        arrays["initial_slip_exact_resolved"] - arrays["initial_slip_markov_resolved"]
    )
    _same(difference, slip.reshape(-1, 1, 1) * pattern, "closed-form law")
    actual_force: FloatArray = np.take(
        np.take(arrays["initial_slip_forcing_curve"], [0], axis=1).squeeze(axis=1),
        [0],
        axis=1,
    ).squeeze(axis=1)
    actual_slip: FloatArray = np.take(
        np.take(difference, [0], axis=1).squeeze(axis=1), [0], axis=1
    ).squeeze(axis=1)
    expected_checks = {
        name: max(values[name] for values in metrics.values())
        for name in (
            "projection_error",
            "quadrature_identity_error",
            "quadrature_refinement_error",
            "resolvent_error",
            "initial_resolvent_error",
        )
    }
    expected_checks.update(
        **nested_semigroup_checks(arrays),
        **entropy_checks(arrays),
        **filtering_checks(arrays),
        **survival_checks(arrays),
        lifted_initial_forcing_error=max(
            values["lifted_forcing_error"] for values in metrics.values()
        ),
        initial_slip_analytic_forcing_error=maximum(actual_force - force),
        initial_slip_analytic_law_error=maximum(actual_slip - slip),
        exact_memory_error=metrics["exact"]["memory_at_zero"],
        exact_initial_forcing_error=metrics["exact"]["forcing_at_zero"],
        lift_invariant_memory_error=metrics["initial_slip"]["memory_at_zero"],
        hierarchy_composition_error=maximum(arrays["hierarchy_composition_errors"]),
        hierarchy_common_clock_error=maximum(arrays["hierarchy_common_clock_error"]),
    )
    for name, value in expected_checks.items():
        _scalar(value, checks[name], name)
