"""Selection, transmission, drift, and quantitative genetics on finite carriers."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .probability import (
    FloatArray,
    ProbabilityError,
    log_update,
    probability,
    stochastic,
)


@dataclass(frozen=True, slots=True)
class PricePartition:
    """Weighted Price partition with observed descendant trait means."""

    change: float
    selection: float
    transmission: float
    mean_fitness: float

    @property
    def residual(self) -> float:
        return self.change - self.selection - self.transmission


def replicator_mutator(
    frequencies: ArrayLike,
    log_fitness: ArrayLike,
    mutation: ArrayLike | None = None,
) -> FloatArray:
    """Select by positive reproductive weights, then transmit by a kernel.

    With identity transmission this has the algebraic form of Bayes' rule.
    Exponential weights are growth factors, not automatically likelihoods.
    """
    selected, _ = log_update(frequencies, log_fitness)
    if mutation is None:
        return selected
    kernel = stochastic(mutation, name="mutation")
    if kernel.shape != (selected.size, selected.size):
        raise ProbabilityError("mutation must be square and match frequencies")
    return kernel @ selected


def price_partition(
    frequencies: ArrayLike,
    fitness: ArrayLike,
    traits: ArrayLike,
    descendant_traits: ArrayLike | None = None,
) -> PricePartition:
    """Exact selection/transmission identity with population-weighted covariance."""
    p = probability(frequencies)
    w, z = np.asarray(fitness, dtype=float), np.asarray(traits, dtype=float)
    zp = (
        z.copy()
        if descendant_traits is None
        else np.asarray(descendant_traits, dtype=float)
    )
    if any(a.shape != p.shape or not np.all(np.isfinite(a)) for a in (w, z, zp)):
        raise ProbabilityError(
            "fitness and trait vectors must be finite and match frequencies"
        )
    mean_w = float(p @ w)
    if np.any(w < 0) or mean_w <= 0:
        raise ProbabilityError(
            "fitness must be nonnegative with positive population mean"
        )
    mean_z = float(p @ z)
    return PricePartition(
        change=float((p * w) @ zp / mean_w - mean_z),
        selection=float(p @ ((w - mean_w) * (z - mean_z)) / mean_w),
        transmission=float((p * w) @ (zp - z) / mean_w),
        mean_fitness=mean_w,
    )


def wright_fisher(
    frequencies: ArrayLike,
    log_fitness: ArrayLike,
    population_size: float,
    rng: np.random.Generator,
    mutation: ArrayLike | None = None,
) -> FloatArray:
    """One haploid generation: selection, mutation, multinomial sampling."""
    if (
        isinstance(population_size, bool)
        or not isinstance(population_size, int)
        or population_size <= 0
    ):
        raise ProbabilityError("population_size must be a positive integer")
    p = replicator_mutator(frequencies, log_fitness, mutation)
    return rng.multinomial(population_size, p).astype(float) / population_size


def additive_response(genetic_covariance: ArrayLike, gradient: ArrayLike) -> FloatArray:
    """R = G beta with supplied additive genetic covariance, not phenotype covariance."""
    g = np.asarray(genetic_covariance, dtype=float)
    beta = np.asarray(gradient, dtype=float)
    if beta.ndim != 1 or beta.size == 0 or g.shape != (beta.size, beta.size):
        raise ProbabilityError(
            "G and beta must have compatible nonempty matrix/vector shapes"
        )
    if not np.all(np.isfinite(g)) or not np.all(np.isfinite(beta)):
        raise ProbabilityError("G and beta must be finite")
    if (
        not np.allclose(g, g.T, rtol=0, atol=1e-12)
        or np.min(np.linalg.eigvalsh(g)) < -1e-12
    ):
        raise ProbabilityError("G must be symmetric positive semidefinite")
    return g @ beta


def aggregate(frequencies: ArrayLike, coarse_graining: ArrayLike) -> FloatArray:
    """Push a law through an explicit stochastic coarse graining; no RG claim."""
    p, kernel = probability(frequencies), stochastic(coarse_graining)
    if kernel.shape[1] != p.size:
        raise ProbabilityError(
            "coarse graining source dimension must match frequencies"
        )
    return kernel @ p
