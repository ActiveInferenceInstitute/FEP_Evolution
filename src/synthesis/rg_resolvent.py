"""Positive-parameter resolvent/Schur transfer and arbitrary-initial-law identities."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .probability import FloatArray, ProbabilityError
from .rg_memory import ProjectionOperators, freeze


@dataclass(frozen=True, slots=True)
class SchurTransfer:
    parameter: float
    projected: FloatArray
    schur: FloatArray
    memory: FloatArray
    initial_forcing: FloatArray
    initial_direct: FloatArray
    initial_factored: FloatArray
    markov: FloatArray


def _solve(matrix: FloatArray, target: FloatArray) -> FloatArray:
    # The default 2-norm condition number is the extreme singular-value ratio.
    singular_values: FloatArray = np.linalg.svdvals(matrix)
    if singular_values.ndim != 1 or singular_values.size == 0:
        raise ProbabilityError("resolvent requires a nonempty two-dimensional matrix")
    smallest = singular_values.item(-1)
    condition = singular_values.item(0) / smallest if smallest > 0 else float("inf")
    if not isfinite(condition) or condition > 1e12:
        raise ProbabilityError(
            "resolvent matrix is singular or numerically ill-conditioned"
        )
    try:
        result: FloatArray = np.linalg.solve(matrix, target)
    except np.linalg.LinAlgError as error:
        raise ProbabilityError("resolvent matrix is singular") from error
    return result


def schur_transfer(ops: ProjectionOperators, parameter: float) -> SchurTransfer:
    """H(z)=C(zI−G)⁻¹L=[zI−A−B(zI−D)⁻¹E]⁻¹, with the initial slip retained.

    Stationary conditional projection is dissipative in its weighted inner
    product; positive real z is the intended Laplace domain. Explicit condition
    checks refuse unsupported near-singular numerical instances.
    """
    if isinstance(parameter, bool) or not isfinite(parameter) or parameter <= 0:
        raise ProbabilityError("Laplace parameter must be finite and positive")
    n, m = ops.G.shape[0], ops.A.shape[0]
    fine_matrix: FloatArray = parameter * np.eye(n) - ops.G
    unresolved_matrix: FloatArray = parameter * np.eye(n) - ops.D
    coarse_matrix: FloatArray = parameter * np.eye(m) - ops.A
    memory: FloatArray = ops.B @ _solve(unresolved_matrix, ops.E)
    forcing: FloatArray = ops.B @ _solve(unresolved_matrix, ops.R)
    schur: FloatArray = _solve(coarse_matrix - memory, np.eye(m))
    projected: FloatArray = ops.C @ _solve(fine_matrix, ops.L)
    direct: FloatArray = ops.C @ _solve(fine_matrix, np.eye(n))
    factored: FloatArray = schur @ (ops.C + forcing)
    markov: FloatArray = _solve(coarse_matrix, np.eye(m))
    freeze(projected, schur, memory, forcing, direct, factored, markov)
    return SchurTransfer(
        parameter, projected, schur, memory, forcing, direct, factored, markov
    )
