"""Bounded exact Wright–Fisher laws on haploid population count states.

Exact means enumeration of the finite Markov chain, with floating-point PMFs;
no Monte Carlo approximation, probability flooring, or row renormalization.
"""

from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from sys import maxsize

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln, xlogy

from .probability import FloatArray, ProbabilityError, probability
from .selection import replicator_mutator


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ProbabilityError(f"{name} must be a positive integer")


def enumerate_counts(
    population_size: int, types: int, *, max_states: int = 1000
) -> FloatArray:
    """List weak compositions in lexicographic order, with a row budget.

    Every count through N must be exactly representable in float64. The
    output has one column per type. For multiple types the row count also
    bounds the length of the pool that itertools.combinations materializes.
    """
    _positive_integer(population_size, "population_size")
    _positive_integer(types, "types")
    _positive_integer(max_states, "max_states")
    if population_size > 2**53:
        raise ProbabilityError("population_size exceeds exact float64 count range")
    if types == 1:
        # Even combinations(range(N), 0) would materialize N Python integers.
        return np.array([[population_size]], dtype=np.float64)

    slots = population_size + types - 1
    # Build binomial(slots, k) only to the smaller symmetric index.
    # The sequence starts at slots and increases up to that index.
    size = 1
    for k in range(1, min(population_size, types - 1) + 1):
        size = size * (slots - k + 1) // k
        if size > max_states:
            raise ProbabilityError("count state space exceeds max_states")
        if size > maxsize // np.dtype(np.float64).itemsize // types:
            raise ProbabilityError("count table exceeds addressable float64 storage")

    counts: FloatArray = np.empty((size, types), dtype=np.float64)
    for index, bars in enumerate(combinations(range(slots), types - 1)):
        boundaries = (-1, *bars, slots)
        counts[index] = np.diff(boundaries) - 1
    return counts


@dataclass(frozen=True, slots=True)
class FinitePopulationChain:
    """Count states and row-stochastic ancestor-to-descendant transitions.

    Arrays are copied and marked read-only. Row sums use absolute tolerance
    1e-12, matching the probability module's normalization contract.
    """

    counts: FloatArray
    transition: FloatArray
    population_size: int

    def __post_init__(self) -> None:
        _positive_integer(self.population_size, "population_size")
        counts: FloatArray = np.array(self.counts, dtype=np.float64, copy=True)
        transition: FloatArray = np.array(self.transition, dtype=np.float64, copy=True)
        if (
            counts.ndim != 2
            or min(counts.shape) == 0
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or np.any(np.not_equal(counts, np.floor(counts)))
            or np.any(
                np.not_equal(
                    np.sum(counts, axis=1, dtype=np.float64), self.population_size
                )
            )
            or np.unique(counts, axis=0).shape[0] != counts.shape[0]
        ):
            raise ProbabilityError(
                "counts must be distinct nonnegative integer states summing to N"
            )
        if transition.shape != (counts.shape[0], counts.shape[0]):
            raise ProbabilityError("transition dimensions must match count states")
        for index in range(transition.shape[0]):
            row: FloatArray = transition[index, :]
            _ = probability(row, name="transition row")
        counts.flags.writeable = False
        transition.flags.writeable = False
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "transition", transition)


def finite_population_chain(
    log_growth: ArrayLike,
    population_size: int,
    mutation: ArrayLike | None = None,
    *,
    max_states: int = 1000,
) -> FinitePopulationChain:
    """Select, mutate, then sample N offspring with the full multinomial PMF.

    Mutation follows replicator_mutator's destination-by-source convention.
    Growth must be finite so that every pure ancestral state has descendants.
    """
    growth: FloatArray = np.asarray(log_growth, dtype=np.float64)
    if growth.ndim != 1 or growth.size == 0 or not np.all(np.isfinite(growth)):
        raise ProbabilityError("log_growth must be a finite nonempty vector")
    counts = enumerate_counts(population_size, growth.size, max_states=max_states)
    factorials: FloatArray = gammaln(counts + 1)
    total_factorial: np.float64 = gammaln(float(population_size + 1))
    log_coefficient: FloatArray = np.asarray(
        total_factorial - np.sum(factorials, axis=1, dtype=np.float64),
        dtype=np.float64,
    )
    transition: FloatArray = np.empty((counts.shape[0], counts.shape[0]))
    for index in range(counts.shape[0]):
        ancestor: FloatArray = counts[index, :]
        offspring = replicator_mutator(ancestor / population_size, growth, mutation)
        log_powers: FloatArray = np.asarray(xlogy(counts, offspring), dtype=np.float64)
        transition[index] = np.exp(
            log_coefficient + np.sum(log_powers, axis=1, dtype=np.float64)
        )
    return FinitePopulationChain(counts, transition, population_size)


def propagate_population(
    chain: FinitePopulationChain, initial_counts: ArrayLike, generations: int
) -> FloatArray:
    """Return the full count-state law at t=0 through the requested generation."""
    if type(generations) is not int or generations < 0:
        raise ProbabilityError("generations must be a nonnegative integer")
    initial: FloatArray = np.asarray(initial_counts, dtype=np.float64)
    if initial.shape != (chain.counts.shape[1],):
        raise ProbabilityError("initial_counts must match the number of types")
    matches = np.flatnonzero(
        np.asarray(np.all(np.equal(chain.counts, initial), axis=1), dtype=np.bool_)
    )
    if matches.size != 1:
        raise ProbabilityError("initial_counts must be an enumerated population state")
    laws: FloatArray = np.zeros((generations + 1, chain.counts.shape[0]))
    laws[0, matches[0]] = 1.0
    for generation in range(generations):
        laws[generation + 1] = laws[generation] @ chain.transition
        next_law: FloatArray = laws[generation + 1, :]
        _ = probability(next_law, name="population law")
    return laws


def endpoint_moments(
    chain: FinitePopulationChain, law: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Compute frequency mean and population covariance under a count-state law."""
    weights = probability(law, name="population law")
    if weights.shape != (chain.counts.shape[0],):
        raise ProbabilityError("population law must match count states")
    frequencies = chain.counts / chain.population_size
    mean: FloatArray = weights @ frequencies
    centered: FloatArray = frequencies - mean
    covariance: FloatArray = (centered.T * weights) @ centered
    return mean, covariance


class ConditioningStatus(Enum):
    """A null row is unreachable; it is not a zero-evidence global law."""

    POSITIVE_EVIDENCE = "positive evidence"
    NULL_ROW = "null row"


@dataclass(frozen=True, slots=True)
class ConditionedRow:
    """Evidence and an optional row; null rows require an explicit fallback."""

    status: ConditioningStatus
    evidence: float
    probabilities: FloatArray | None

    def __post_init__(self) -> None:
        if self.probabilities is not None:
            row = probability(self.probabilities, name="conditioned row")
            row.setflags(write=False)
            object.__setattr__(self, "probabilities", row)


def _fixation_index(chain: FinitePopulationChain, focal_index: int) -> int:
    if type(focal_index) is not int or not 0 <= focal_index < chain.counts.shape[1]:
        raise ProbabilityError("focal_index must index a population type")
    focal_counts: FloatArray = np.take(chain.counts, [focal_index], axis=1).ravel()
    matches = np.flatnonzero(np.equal(focal_counts, chain.population_size))
    if matches.size != 1:
        raise ProbabilityError("chain must contain the focal fixation state")
    index = int(matches.item(0))
    expected: FloatArray = np.zeros(chain.counts.shape[0])
    expected[index] = 1
    row: FloatArray = np.take(chain.transition, [index], axis=0).ravel()
    if not np.array_equal(row, expected):
        raise ProbabilityError("fixation must be absorbing; mutation changes the event")
    return index


def deadline_fixation_probabilities(
    chain: FinitePopulationChain, focal_index: int = 0, *, horizon: int = 1
) -> FloatArray:
    """u[m,i] = P_i(focal fixation by m), including u[0], without flooring.

    The fixation state must be absorbing, so being fixed at the deadline and
    first fixing by it are the same event. This is not eventual fixation.
    """
    if type(horizon) is not int or horizon < 0:
        raise ProbabilityError("horizon must be a nonnegative integer")
    target = _fixation_index(chain, focal_index)
    messages: FloatArray = np.zeros((horizon + 1, chain.counts.shape[0]))
    messages[0, target] = 1
    for remaining in range(1, horizon + 1):
        messages[remaining] = chain.transition @ messages[remaining - 1]
    messages.setflags(write=False)
    return messages


def eventual_fixation_probabilities(
    chain: FinitePopulationChain, focal_index: int = 0
) -> FloatArray:
    """Solve (I-Q)h=R e_fix on a chain absorbed in pure population states.

    Recurrent mutation and other nonabsorbing pure states are refused. A
    singular transient system is also refused rather than choosing a solution.
    Enumeration is exact; the linear solve uses floating-point arithmetic.
    """
    target = _fixation_index(chain, focal_index)
    pure = np.any(np.equal(chain.counts, chain.population_size), axis=1)
    for index in np.flatnonzero(pure):
        row: FloatArray = np.take(chain.transition, [index], axis=0).ravel()
        boundary: FloatArray = np.zeros(pure.size)
        boundary[index] = 1
        if not np.array_equal(row, boundary):
            raise ProbabilityError("all pure states must be absorbing (no mutation)")
    transient = np.flatnonzero(~pure)
    result: FloatArray = np.zeros(chain.counts.shape[0])
    result[target] = 1
    if transient.size:
        q: FloatArray = chain.transition[np.ix_(transient, transient)]
        focal_column: FloatArray = np.take(chain.transition, [target], axis=1).ravel()
        try:
            result[transient] = np.linalg.solve(
                np.eye(transient.size) - q, np.take(focal_column, transient)
            )
        except np.linalg.LinAlgError as error:
            raise ProbabilityError(
                "chain is not transient before pure absorption"
            ) from error
    if not np.all(np.isfinite(result)) or np.any(result < 0) or np.any(result > 1):
        raise ProbabilityError(
            "invalid fixation solution; check absorption and conditioning"
        )
    result.setflags(write=False)
    return result


def conditioned_initial_law(
    initial: ArrayLike, terminal_message: ArrayLike
) -> tuple[FloatArray, float]:
    """Tilt p0 by u_H; refuse the undefined conditional when evidence is zero."""
    law = probability(initial, name="initial law")
    message: FloatArray = np.asarray(terminal_message, dtype=np.float64)
    if (
        message.shape != law.shape
        or not np.all(np.isfinite(message))
        or np.any(message < 0)
    ):
        raise ProbabilityError(
            "terminal message must be finite, nonnegative and match initial law"
        )
    evidence = float(law @ message)
    if evidence == 0:
        raise ProbabilityError("global conditional law has zero evidence")
    return probability(
        law * message / evidence, name="conditioned initial law"
    ), evidence


def conditioned_transition_row(
    chain: FinitePopulationChain,
    source: int,
    next_message: ArrayLike,
    *,
    fallback: ArrayLike | None = None,
) -> ConditionedRow:
    """Return P[i,j] u_next[j] / u_current[i], or an explicit null-row result.

    No epsilon threshold changes the support. An optional null-row fallback
    never changes supported paths from the correspondingly tilted initial law.
    """
    size = chain.counts.shape[0]
    if type(source) is not int or not 0 <= source < size:
        raise ProbabilityError("source must index a count state")
    message: FloatArray = np.asarray(next_message, dtype=np.float64)
    if (
        message.shape != (size,)
        or not np.all(np.isfinite(message))
        or np.any(message < 0)
    ):
        raise ProbabilityError(
            "next message must be finite, nonnegative and match count states"
        )
    alternate = (
        None if fallback is None else probability(fallback, name="null-row fallback")
    )
    if alternate is not None and alternate.shape != (size,):
        raise ProbabilityError("fallback must match count states")
    source_row: FloatArray = np.take(chain.transition, [source], axis=0).ravel()
    weighted: FloatArray = source_row * message
    evidence = float(np.sum(weighted))
    if evidence == 0:
        return ConditionedRow(ConditioningStatus.NULL_ROW, evidence, alternate)
    return ConditionedRow(
        ConditioningStatus.POSITIVE_EVIDENCE, evidence, weighted / evidence
    )


def conditioned_deadline_step(
    chain: FinitePopulationChain,
    source: int,
    *,
    remaining: int,
    focal_index: int = 0,
    fallback: ArrayLike | None = None,
) -> ConditionedRow:
    """One transition with remaining>=1 censuses before the fixation deadline."""
    if type(remaining) is not int or remaining < 1:
        raise ProbabilityError("remaining must be a positive integer")
    messages = deadline_fixation_probabilities(
        chain, focal_index, horizon=remaining - 1
    )
    next_message: FloatArray = np.take(messages, [-1], axis=0).ravel()
    return conditioned_transition_row(chain, source, next_message, fallback=fallback)
