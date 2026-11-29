"""Coupled Wright--Fisher arms with exact marginal multinomial sampling."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .probability import FloatArray, ProbabilityError, probability
from .selection import replicator_mutator
from .study import StudyConfig


def categorical_indices(
    probabilities: ArrayLike, uniforms: ArrayLike
) -> NDArray[np.intp]:
    """Map each uniform to a categorical index, preserving zero support."""
    p = probability(probabilities)
    draws: FloatArray = np.asarray(uniforms, dtype=np.float64)
    if (
        draws.ndim != 1
        or draws.size == 0
        or np.any(~np.isfinite(draws))
        or np.any((draws < 0) | (draws >= 1))
    ):
        raise ProbabilityError("uniform variates must be a nonempty vector in [0,1)")
    cdf: FloatArray = np.cumsum(p)
    # Correct the accepted rounding residual across the whole CDF. Repeated
    # thresholds must stay equal, including at zero-mass trailing types.
    cdf /= cdf.item(-1)
    return np.searchsorted(cdf, draws, side="right")


def sample_from_uniforms(probabilities: ArrayLike, uniforms: ArrayLike) -> FloatArray:
    """Inverse-CDF categorical frequencies; shared uniforms define the pairing."""
    p: FloatArray = np.asarray(probabilities, dtype=np.float64)
    indices = categorical_indices(p, uniforms)
    counts = np.bincount(indices, minlength=p.size)
    return np.asarray(counts, dtype=np.float64) / indices.size


def paired_ensembles(
    config: StudyConfig,
    growth: FloatArray,
    preference_growth: FloatArray,
    *,
    population_size: int | None = None,
    seed: int | None = None,
) -> FloatArray:
    """EFE, preference-only, and neutral arms share each replicate's uniforms.

    Axes are (arm, replicate, generation, type). Replicates are independent;
    arms within a replicate are dependent by design and must be analyzed paired.
    """
    n = config.population_size if population_size is None else population_size
    if type(n) is not int or n <= 0:
        raise ProbabilityError("population size must be a positive integer")
    effective_seed = config.seed if seed is None else seed
    if type(effective_seed) is not int or effective_seed < 0:
        raise ProbabilityError("seed must be a nonnegative integer")
    for values in (growth, preference_growth):
        if values.shape != (len(config.initial_frequencies),) or not np.all(
            np.isfinite(values)
        ):
            raise ProbabilityError("growth must be finite and match inherited types")
    mutation = config.mutation_kernel()
    arms: FloatArray = np.stack([growth, preference_growth, np.zeros(growth.shape)])
    histories: FloatArray = np.empty(
        (3, config.replicates, config.generations + 1, growth.size)
    )
    histories[:, :, 0] = config.initial_frequencies
    streams = np.random.SeedSequence(effective_seed).spawn(config.replicates)
    for replicate, stream in enumerate(streams):
        rng = np.random.default_rng(stream)
        for generation in range(config.generations):
            draws = rng.random(n)
            for arm in range(3):
                selected = replicator_mutator(
                    histories[arm, replicate, generation, :], arms[arm, :], mutation
                )
                histories[arm, replicate, generation + 1] = sample_from_uniforms(
                    selected, draws
                )
    return histories
