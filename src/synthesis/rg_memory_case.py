"""One case: all pure initial laws, lifted control, quadrature and Laplace checks."""

import numpy as np
from scipy.linalg import expm

from .probability import FloatArray
from .renormalization import GeneratorRG
from .rg_memory import maximum, projection_operators, resolved_operators
from .rg_memory_design import RGMemoryConfig
from .rg_memory_types import RGCaseSummary
from .rg_resolvent import schur_transfer
from .rg_study import RGConfig
from .rg_volterra import solve_volterra


def tv_curve(delta: FloatArray) -> FloatArray:
    totals: FloatArray = 0.5 * np.sum(np.abs(delta), axis=1)
    return np.asarray(
        [
            max(totals.item((time, column)) for column in range(totals.shape[1]))
            for time in range(totals.shape[0])
        ]
    )


def evaluate_case(
    name: str, rg: GeneratorRG, config: RGConfig, settings: RGMemoryConfig
) -> tuple[dict[str, FloatArray], RGCaseSummary]:
    ops = projection_operators(rg)
    stop = max(config.times)
    coarse = solve_volterra(ops, stop, settings.intervals)
    refined = solve_volterra(ops, stop, 2 * settings.intervals)
    omitted = solve_volterra(ops, stop, 2 * settings.intervals, include_forcing=False)
    exact: FloatArray = np.stack(
        [
            ops.C @ expm(time * ops.G)
            for time in (refined.times.item(i) for i in range(refined.times.size))
        ]
    )
    markov: FloatArray = np.stack(
        [
            expm(time * ops.A) @ ops.C
            for time in (refined.times.item(i) for i in range(refined.times.size))
        ]
    )
    exact_coarse: FloatArray = exact[::2]
    lifted_forcing: FloatArray = refined.forcing @ ops.L
    quadrature = [
        resolved_operators(ops, time, order=settings.quadrature_order)
        for time in config.times
    ]
    higher = [
        resolved_operators(ops, time, order=2 * settings.quadrature_order)
        for time in config.times
    ]
    transfers = [
        schur_transfer(ops, parameter) for parameter in settings.checked_parameters()
    ]
    coarse_tv = tv_curve(coarse.resolved - exact_coarse)
    refined_tv = tv_curve(refined.resolved - exact)
    omitted_tv = tv_curve(omitted.resolved - exact)
    markov_tv = tv_curve(markov - exact)
    arrays: dict[str, FloatArray] = {
        "G": ops.G,
        "C": ops.C,
        "L": ops.L,
        "P": ops.P,
        "R": ops.R,
        "A": ops.A,
        "B": ops.B,
        "D": ops.D,
        "E": ops.E,
        "times": refined.times,
        "exact_resolved": exact,
        "coarse_volterra_resolved": coarse.resolved,
        "volterra_resolved": refined.resolved,
        "no_forcing_resolved": omitted.resolved,
        "markov_resolved": markov,
        "forcing_curve": refined.forcing,
        "kernel_curve": refined.kernels,
        "coarse_times": coarse.times,
        "coarse_volterra_tv": coarse_tv,
        "refined_volterra_tv": refined_tv,
        "omitted_forcing_tv": omitted_tv,
        "markov_tv": markov_tv,
        "sample_resolved": np.stack([item.exact for item in quadrature]),
        "derivative": np.stack([item.derivative for item in quadrature]),
        "markov_term": np.stack([item.markov for item in quadrature]),
        "initial_forcing": np.stack([item.forcing for item in quadrature]),
        "memory_convolution": np.stack([item.convolution for item in quadrature]),
        "higher_memory_convolution": np.stack([item.convolution for item in higher]),
        "identity_residual": np.stack([item.residual for item in quadrature]),
        "projected_resolvent": np.stack([item.projected for item in transfers]),
        "schur_resolvent": np.stack([item.schur for item in transfers]),
        "laplace_memory": np.stack([item.memory for item in transfers]),
        "laplace_initial_forcing": np.stack(
            [item.initial_forcing for item in transfers]
        ),
        "initial_resolvent_direct": np.stack(
            [item.initial_direct for item in transfers]
        ),
        "initial_resolvent_factored": np.stack(
            [item.initial_factored for item in transfers]
        ),
    }
    summary = RGCaseSummary(
        case=name,
        fine_states=ops.G.shape[0],
        coarse_states=ops.A.shape[0],
        projection_error=max(
            maximum(ops.C @ ops.L - np.eye(ops.A.shape[0])),
            maximum(ops.P @ ops.P - ops.P),
        ),
        strong_closure_defect=maximum(ops.B),
        lift_invariance_defect=maximum(ops.E),
        memory_at_zero=maximum(ops.B @ ops.E),
        forcing_at_zero=maximum(ops.B @ ops.R),
        lifted_forcing_error=maximum(lifted_forcing),
        quadrature_identity_error=max(maximum(item.residual) for item in quadrature),
        quadrature_refinement_error=max(
            maximum(first.convolution - second.convolution)
            for first, second in zip(quadrature, higher, strict=True)
        ),
        volterra_coarse_tv=maximum(coarse_tv),
        volterra_refined_tv=maximum(refined_tv),
        omitted_forcing_tv=maximum(omitted_tv),
        markov_tv=maximum(markov_tv),
        resolvent_error=max(maximum(item.projected - item.schur) for item in transfers),
        initial_resolvent_error=max(
            maximum(item.initial_direct - item.initial_factored) for item in transfers
        ),
        resolvent_markov_gap=max(
            maximum(item.projected - item.markov) for item in transfers
        ),
    )
    return {name + "_" + key: value for key, value in arrays.items()}, summary
