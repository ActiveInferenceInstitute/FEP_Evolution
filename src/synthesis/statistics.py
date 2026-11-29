"""Monte Carlo uncertainty, conditional on the specified simulation model.

Replicate rows must be independent draws. Intervals are marginal per trait,
not simultaneous, biological, or parameter-uncertainty confidence intervals.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import beta

from .probability import FloatArray, ProbabilityError


@dataclass(frozen=True, slots=True)
class IntervalEstimate:
    """Marginal equal-tailed bounds at a stated confidence/coverage level."""

    lower: FloatArray
    upper: FloatArray
    confidence: float


@dataclass(frozen=True, slots=True)
class SamplingSummary:
    """Predictive variation and uncertainty in an estimated simulation mean."""

    mean: FloatArray
    standard_deviation: FloatArray
    standard_error: FloatArray
    predictive_interval: IntervalEstimate
    mean_interval: IntervalEstimate
    replicates: int


def _tail_probability(confidence: float) -> float:
    """Validate the requested level and return one tail's probability."""
    if not np.isfinite(confidence) or not 0 < confidence < 1:
        raise ProbabilityError("confidence must be finite and strictly between 0 and 1")
    return (1 - confidence) / 2


def _replicates(samples: ArrayLike) -> FloatArray:
    """Require at least two finite replicate rows and a nonempty trait axis."""
    values: FloatArray = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] == 0:
        raise ProbabilityError("samples must have shape (replicates >= 2, traits >= 1)")
    if not np.all(np.isfinite(values)):
        raise ProbabilityError("samples must be finite")
    return values


def summarize_replicates(
    samples: ArrayLike,
    *,
    confidence: float = 0.95,
    bootstrap_draws: int = 2000,
    rng: np.random.Generator,
) -> SamplingSummary:
    """Summarize iid replicate rows using a percentile bootstrap of row means.

    The empirical predictive interval describes replicate outcomes; the bootstrap
    interval describes Monte Carlo error in their mean, conditional on this model.
    Neither accounts for model misspecification. Bootstrap coverage is approximate
    and may be poor for small samples or rare events. The supplied RNG is advanced.
    """
    values = _replicates(samples)
    tail = _tail_probability(confidence)
    if type(bootstrap_draws) is not int or not 100 <= bootstrap_draws <= 1_000_000:
        raise ProbabilityError("bootstrap_draws must be an integer in [100, 1000000]")
    count, traits = values.shape
    means: FloatArray = np.empty((bootstrap_draws, traits), dtype=np.float64)
    # One resampled row-index vector is shared by all traits; allocation is bounded.
    for draw in range(bootstrap_draws):
        means[draw] = np.mean(values[rng.integers(count, size=count)], axis=0)
    predictive = np.asarray(
        np.quantile(values, [tail, 1 - tail], axis=0), dtype=np.float64
    )
    mean_bounds = np.asarray(
        np.quantile(means, [tail, 1 - tail], axis=0), dtype=np.float64
    )
    deviation = np.asarray(np.std(values, axis=0, ddof=1), dtype=np.float64)
    return SamplingSummary(
        mean=np.asarray(np.mean(values, axis=0), dtype=np.float64),
        standard_deviation=deviation,
        standard_error=np.asarray(deviation / np.sqrt(count), dtype=np.float64),
        predictive_interval=IntervalEstimate(
            np.asarray(predictive[0], dtype=np.float64),
            np.asarray(predictive[1], dtype=np.float64),
            confidence,
        ),
        mean_interval=IntervalEstimate(
            np.asarray(mean_bounds[0], dtype=np.float64),
            np.asarray(mean_bounds[1], dtype=np.float64),
            confidence,
        ),
        replicates=count,
    )


def paired_mean_difference(
    left: ArrayLike,
    right: ArrayLike,
    *,
    confidence: float = 0.95,
    bootstrap_draws: int = 2000,
    rng: np.random.Generator,
) -> SamplingSummary:
    """Summarize left minus right, preserving within-row pairing and covariance.

    Pairing must be justified by the simulation design; row order alone does not
    create a paired experiment. Independent simulations need a different design.
    """
    left_values, right_values = _replicates(left), _replicates(right)
    if left_values.shape != right_values.shape:
        raise ProbabilityError("paired samples must have identical shapes")
    return summarize_replicates(
        left_values - right_values,
        confidence=confidence,
        bootstrap_draws=bootstrap_draws,
        rng=rng,
    )


def binomial_interval(
    successes: int, trials: int, *, confidence: float = 0.95
) -> IntervalEstimate:
    """Exact Clopper-Pearson interval for an iid Bernoulli event probability.

    Bounds are zero-dimensional arrays. This conservative interval remains valid
    for zero observed events and for all-success samples, unlike a bootstrap.
    """
    tail = _tail_probability(confidence)
    if (
        type(successes) is not int
        or type(trials) is not int
        or trials < 1
        or not 0 <= successes <= trials
    ):
        raise ProbabilityError(
            "binomial counts require integers 0 <= successes <= trials"
        )
    lower = (
        0.0
        if successes == 0
        else float(beta.ppf(tail, successes, trials - successes + 1))
    )
    upper = (
        1.0
        if successes == trials
        else float(beta.ppf(1 - tail, successes + 1, trials - successes))
    )
    return IntervalEstimate(np.asarray(lower), np.asarray(upper), confidence)
