"""Independent causal trapezoidal Volterra integration without fine-state propagation."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from .probability import FloatArray, ProbabilityError
from .rg_memory import ProjectionOperators, freeze, time_value


@dataclass(frozen=True, slots=True)
class VolterraSolution:
    times: FloatArray
    resolved: FloatArray
    forcing: FloatArray
    kernels: FloatArray


def solve_volterra(
    ops: ProjectionOperators,
    stop: float,
    intervals: int,
    *,
    include_forcing: bool = True,
) -> VolterraSolution:
    """Solve c'=Ac+f+K*c for all pure fine initial laws, without evaluating exp(tG).

    Both the causal convolution and the outer derivative use trapezoidal
    quadrature. The current K(0)c_n term is solved implicitly with A. Signed
    terms and any integration error remain visible; no clipping/renormalization.
    """
    time_value(stop)
    if stop == 0 or type(intervals) is not int or not 8 <= intervals <= 512:
        raise ProbabilityError(
            "Volterra integration needs positive stop and 8..512 intervals"
        )
    times: FloatArray = np.linspace(0, stop, intervals + 1)
    m, n = ops.C.shape
    solution: FloatArray = np.empty((intervals + 1, m, n))
    forcing: FloatArray = np.zeros(solution.shape)
    kernels: FloatArray = np.empty((intervals + 1, m, m))
    for index in range(intervals + 1):
        evolution: FloatArray = expm(times.item(index) * ops.D)
        kernels[index] = ops.B @ evolution @ ops.E
        if include_forcing:
            forcing[index] = ops.B @ evolution @ ops.R
    step = stop / intervals
    kernel_zero: FloatArray = np.take(kernels, [0], axis=0).squeeze(axis=0)
    implicit: FloatArray = np.eye(m) - 0.5 * step * ops.A - 0.25 * step**2 * kernel_zero
    solution[0] = ops.C
    previous_memory: FloatArray = np.zeros((m, n))
    for index in range(1, intervals + 1):
        kernel: FloatArray = np.take(kernels, [index], axis=0).squeeze(axis=0)
        known: FloatArray = 0.5 * step * (kernel @ ops.C)
        for past in range(1, index):
            kernel = np.take(kernels, [index - past], axis=0).squeeze(axis=0)
            history: FloatArray = np.take(solution, [past], axis=0).squeeze(axis=0)
            known += step * (kernel @ history)
        previous: FloatArray = np.take(solution, [index - 1], axis=0).squeeze(axis=0)
        force_previous: FloatArray = np.take(forcing, [index - 1], axis=0).squeeze(
            axis=0
        )
        force_current: FloatArray = np.take(forcing, [index], axis=0).squeeze(axis=0)
        previous_derivative: FloatArray = (
            ops.A @ previous + force_previous + previous_memory
        )
        rhs: FloatArray = previous + 0.5 * step * (
            previous_derivative + force_current + known
        )
        following: FloatArray = np.linalg.solve(implicit, rhs)
        solution[index] = following
        previous_memory = known + 0.5 * step * (kernel_zero @ following)
    freeze(times, solution, forcing, kernels)
    return VolterraSolution(times, solution, forcing, kernels)
