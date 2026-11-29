"""Exact resolved/unresolved finite-generator blocks, including initial forcing."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm
from scipy.special import roots_legendre

from .probability import FloatArray, ProbabilityError, probability, stochastic
from .renormalization import GeneratorRG, generator


def maximum(values: FloatArray) -> float:
    return max(abs(values.item(index)) for index in range(values.size))


def time_value(value: float) -> None:
    if isinstance(value, bool) or not isfinite(value) or value < 0:
        raise ProbabilityError("memory time must be finite and nonnegative")


def freeze(*arrays: FloatArray) -> None:
    for values in arrays:
        if not np.all(np.isfinite(values)):
            raise ProbabilityError("memory calculation produced nonfinite values")
        values.setflags(write=False)


@dataclass(frozen=True, slots=True)
class ProjectionOperators:
    G: FloatArray
    C: FloatArray
    L: FloatArray
    P: FloatArray
    R: FloatArray
    A: FloatArray
    B: FloatArray
    D: FloatArray
    E: FloatArray


def projection_operators(rg: GeneratorRG) -> ProjectionOperators:
    """Validate the existing stationary-conditional lift, with no new normalization.

    dp/dτ=Gp, G=aQ; CL=I, P=LC, R=I−P. R p is signed and D=RGR is
    not a stochastic generator. B/E and the memory kernel are not probabilities.
    """
    time_value(rg.time_scale)
    if rg.time_scale == 0:
        raise ProbabilityError("memory clock scale must be positive")
    q, c, lift = generator(rg.fine), stochastic(rg.aggregation), stochastic(rg.lifting)
    stationary = probability(rg.stationary)
    n, m = q.shape[0], c.shape[0]
    if c.shape[1] != n or lift.shape != (n, m) or stationary.shape != (n,):
        raise ProbabilityError("projection dimensions do not match the fine generator")
    if np.any(stationary <= 0) or maximum(q @ stationary) > 1e-10:
        raise ProbabilityError("projection requires a positive stationary law")
    masses: FloatArray = c @ stationary
    if np.any(masses <= 0) or maximum(c @ lift - np.eye(m)) > 1e-11:
        raise ProbabilityError("projection requires nonempty coarse groups and CL=I")
    conditional: FloatArray = stationary[:, None] * c.T / masses[None, :]
    if maximum(conditional - lift) > 1e-11:
        raise ProbabilityError("lifting must be the stated stationary conditional law")
    g: FloatArray = rg.time_scale * q
    p: FloatArray = lift @ c
    r: FloatArray = np.eye(n) - p
    a: FloatArray = c @ g @ lift
    if rg.coarse.shape != (m, m) or maximum(a - rg.coarse) > 1e-10:
        raise ProbabilityError("coarse generator disagrees with the declared clock")
    b: FloatArray = c @ g @ r
    d: FloatArray = r @ g @ r
    e: FloatArray = r @ g @ lift
    freeze(g, c, lift, p, r, a, b, d, e)
    return ProjectionOperators(g, c, lift, p, r, a, b, d, e)


def initial_forcing(
    ops: ProjectionOperators, initial: ArrayLike, time: float
) -> FloatArray:
    time_value(time)
    law = probability(initial)
    if law.shape != (ops.G.shape[0],):
        raise ProbabilityError("initial law must match the fine carrier")
    result: FloatArray = ops.B @ expm(time * ops.D) @ ops.R @ law
    freeze(result)
    return result


@dataclass(frozen=True, slots=True)
class ResolvedOperators:
    exact: FloatArray
    derivative: FloatArray
    markov: FloatArray
    forcing: FloatArray
    convolution: FloatArray
    residual: FloatArray


def resolved_operators(
    ops: ProjectionOperators, time: float, *, order: int = 64
) -> ResolvedOperators:
    """Full law for every pure fine initial state, checked by Gauss–Legendre quadrature.

    Integrate K(s) C exp((τ−s)G), separately from the direct derivative C G exp(τG).
    Multiplying any retained map by p0 gives the corresponding arbitrary-law term.
    This identity includes initial forcing even when memory happens to vanish.
    """
    time_value(time)
    if type(order) is not int or not 8 <= order <= 256:
        raise ProbabilityError("memory quadrature order must be an integer in [8,256]")
    propagator: FloatArray = expm(time * ops.G)
    exact: FloatArray = ops.C @ propagator
    derivative: FloatArray = ops.C @ ops.G @ propagator
    markov: FloatArray = ops.A @ exact
    forcing: FloatArray = ops.B @ expm(time * ops.D) @ ops.R
    convolution: FloatArray = np.zeros(exact.shape)
    nodes: FloatArray
    weights: FloatArray
    nodes, weights = roots_legendre(order)
    for index in range(order):
        lag = time * (nodes.item(index) + 1) / 2
        kernel: FloatArray = ops.B @ expm(lag * ops.D) @ ops.E
        history: FloatArray = ops.C @ expm((time - lag) * ops.G)
        convolution += (time / 2) * weights.item(index) * (kernel @ history)
    residual: FloatArray = derivative - markov - forcing - convolution
    freeze(exact, derivative, markov, forcing, convolution, residual)
    return ResolvedOperators(exact, derivative, markov, forcing, convolution, residual)
