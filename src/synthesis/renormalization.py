"""Finite CTMC dynamical renormalization with explicit discarded memory.

Column probabilities obey dp/dt=Qp. Coarse time tau=t/a gives Q'=a C Q L.
No arbitrary spectral projection is asserted to preserve Markov positivity.
"""

from dataclasses import dataclass
from math import exp, fsum

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import expm

from .probability import FloatArray, ProbabilityError, probability


def _outgoing_rates(off_diagonal: FloatArray) -> FloatArray:
    """Accumulate exit rates without losing small transitions beside fast ones."""
    rows, columns = off_diagonal.shape
    try:
        totals: FloatArray = np.array(
            [
                fsum(off_diagonal.item((row, column)) for row in range(rows))
                for column in range(columns)
            ],
            dtype=np.float64,
        )
    except (OverflowError, ValueError) as error:
        raise ProbabilityError("generator total exit rate must be finite") from error
    return totals


def generator_from_rates(rates: FloatArray) -> FloatArray:
    """Build a conservative generator from supplied off-diagonal rates."""
    q = rates.copy()
    np.fill_diagonal(q, 0)
    np.fill_diagonal(q, -_outgoing_rates(q))
    return generator(q)


def generator(value: ArrayLike) -> FloatArray:
    """Validate a finite column generator and reconstruct its diagonal."""
    q: FloatArray = np.array(value, dtype=np.float64, copy=True)
    if q.ndim != 2 or q.shape[0] != q.shape[1] or not 1 <= q.shape[0] <= 256:
        raise ProbabilityError("generator must be square with 1..256 states")
    off = q.copy()
    np.fill_diagonal(off, 0)
    diagonal: FloatArray = np.diag(q)
    if not np.isfinite(q).all() or np.any(off < 0) or np.any(diagonal > 0):
        raise ProbabilityError(
            "generator requires finite nonnegative off-diagonal rates and zero column sums"
        )
    outgoing = _outgoing_rates(off)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scale: FloatArray = np.maximum(outgoing, -diagonal)
        residual: FloatArray = np.abs(diagonal + outgoing)
        tolerance: FloatArray = np.minimum(1e-12, 1e-12 * scale)
    if np.any(residual > tolerance):
        raise ProbabilityError(
            "generator requires finite nonnegative off-diagonal rates and zero column sums"
        )
    # Keep admitted roundoff out of the rate law used by the propagator.
    np.fill_diagonal(q, -outgoing)
    q.flags.writeable = False
    return q


def stationary_distribution(q: ArrayLike) -> FloatArray:
    """Solve the normalized nullspace; reject nonunique or nonpositive measures."""
    matrix = generator(q)
    system = matrix.copy()
    system[-1] = 1
    target = np.zeros(matrix.shape[0])
    target[-1] = 1
    try:
        pi = np.linalg.solve(system, target)
    except np.linalg.LinAlgError as error:
        raise ProbabilityError("stationary distribution is not unique") from error
    pi = probability(pi)
    if np.any(pi <= 0) or not np.allclose(matrix @ pi, 0, atol=1e-11, rtol=0):
        raise ProbabilityError("stationary distribution must be strictly positive")
    return pi


@dataclass(frozen=True, slots=True)
class GeneratorRG:
    """A partition, stationary conditional lift, and renormalized generator."""

    fine: FloatArray
    coarse: FloatArray
    aggregation: FloatArray
    lifting: FloatArray
    stationary: FloatArray
    time_scale: float

    @property
    def lumpability_residual(self) -> float:
        """Maximum absolute strong-lumpability defect in coarse-time units."""
        return float(
            np.linalg.norm(
                (
                    self.time_scale * self.aggregation @ self.fine
                    - self.coarse @ self.aggregation
                ).ravel(),
                ord=np.inf,
            )
        )

    def projected_kernel(self, time: float) -> FloatArray:
        """Exact projected propagator for initially conditionally equilibrated states."""
        _time(time)
        return (
            self.aggregation @ expm(self.time_scale * time * self.fine) @ self.lifting
        )

    def propagation_error(self, time: float) -> float:
        """Worst total variation error over every pure fine-state initial law."""
        _time(time)
        delta = (
            self.aggregation @ expm(self.time_scale * time * self.fine)
            - expm(time * self.coarse) @ self.aggregation
        )
        return float(np.linalg.norm(delta, ord=1)) / 2

    def weighted_propagation_error(self, time: float, law: ArrayLike) -> float:
        """Total variation error averaged over pure fine starts drawn from ``law``.

        Each pure start j contributes the column total variation of
        C exp(tG) - exp(tA) C, weighted by law[j]. The worst case bounds it.
        """
        _time(time)
        weights = probability(law)
        if weights.shape != self.stationary.shape:
            raise ProbabilityError("law must be defined on the fine states")
        delta: FloatArray = (
            self.aggregation @ expm(self.time_scale * time * self.fine)
            - expm(time * self.coarse) @ self.aggregation
        )
        columns: FloatArray = np.abs(delta).sum(axis=0) / 2
        return float(weights @ columns)

    def field_law(self) -> FloatArray:
        """Stationary conditional lift of the uniform coarse law."""
        m = self.coarse.shape[0]
        return self.lifting @ np.full(m, 1.0 / m)

    def worst_start(self, time: float) -> int:
        """Pure fine start attaining the worst total variation error at this time."""
        _time(time)
        delta: FloatArray = (
            self.aggregation @ expm(self.time_scale * time * self.fine)
            - expm(time * self.coarse) @ self.aggregation
        )
        return int(np.argmax(np.abs(delta).sum(axis=0)))

    @property
    def generator_defect_norm(self) -> float:
        """Maximum absolute column sum of E = C G - A C on the coarse clock."""
        defect: FloatArray = (
            self.time_scale * self.aggregation @ self.fine
            - self.coarse @ self.aggregation
        )
        return float(np.linalg.norm(defect, ord=1))

    def propagation_error_bound(self, time: float) -> float:
        """Certified ceiling min(1, t ||E||_1 / 2) on every pure-start error.

        Duhamel's formula gives C exp(tG) - exp(tA) C as the integral of
        exp((t-s)A) E exp(sG). Both propagators are column stochastic, so the
        induced one-norm of the difference is at most t ||E||_1.
        """
        _time(time)
        return min(1.0, time * self.generator_defect_norm / 2)

    def semigroup_defect(self, first: float, second: float) -> float:
        """Max column TV discrepancy K(t+s)-K(t)K(s), a memory witness."""
        delta = self.projected_kernel(first + second) - self.projected_kernel(
            first
        ) @ self.projected_kernel(second)
        return float(np.linalg.norm(delta, ord=1)) / 2

    def memory_kernel(self, time: float) -> FloatArray:
        """Exact Mori-Zwanzig convolution kernel C G exp(t R G) R G L.

        G=aQ, P=LC, R=I-P. Initial unresolved mass additionally produces
        C G exp(t R G) R p(0); it vanishes for p(0)=L p_coarse(0).
        """
        _time(time)
        g: FloatArray = self.time_scale * self.fine
        residual = np.eye(g.shape[0]) - self.lifting @ self.aggregation
        return (
            self.aggregation
            @ g
            @ expm(time * residual @ g)
            @ residual
            @ g
            @ self.lifting
        )


def _time(value: float) -> None:
    if not np.isfinite(value) or value < 0:
        raise ProbabilityError("time must be finite and nonnegative")


def renormalize(
    q: ArrayLike, labels: tuple[int, ...], *, time_scale: float = 1.0
) -> GeneratorRG:
    """Integrate hidden states using stationary conditionals and rescale time.

    Labels must cover consecutive groups 0..m-1. This always produces a valid
    generator but only strong lumpability guarantees exact dynamics for all laws.
    """
    fine = generator(q)
    if not np.isfinite(time_scale) or time_scale <= 0:
        raise ProbabilityError("time_scale must be finite and positive")
    if (
        len(labels) != fine.shape[0]
        or any(type(x) is not int for x in labels)
        or any(x < 0 or x >= fine.shape[0] for x in labels)
        or set(labels) != set(range(max(labels, default=-1) + 1))
        or min(labels) < 0
    ):
        raise ProbabilityError("labels must cover consecutive groups and match states")
    pi = stationary_distribution(fine)
    c = np.zeros((max(labels) + 1, fine.shape[0]))
    c[labels, np.arange(fine.shape[0])] = 1
    lift = pi[:, None] * c.T / (c @ pi)[None, :]
    rates: FloatArray = time_scale * (c @ fine @ lift)
    # Recover the coarse diagonal from transitions to other groups. Summing
    # fine within-group flows can otherwise leave a cancellation residual.
    coarse = generator_from_rates(rates)
    for array in (c, lift, pi):
        array.flags.writeable = False
    return GeneratorRG(fine, coarse, c, lift, pi, float(time_scale))


def product_generator(rates: tuple[float, ...]) -> FloatArray:
    """Independent symmetric two-state coordinates, eigenvalues -2 sum(rates)."""
    if not 1 <= len(rates) <= 8 or any(not np.isfinite(r) or r <= 0 for r in rates):
        raise ProbabilityError("one to eight positive finite flip rates required")
    size: int = 1 << len(rates)
    q = np.zeros((size, size))
    for state in range(size):
        for bit, rate in enumerate(reversed(rates)):
            q[state ^ (1 << bit), state] = rate
    return generator_from_rates(q)


def heterogeneous_generator(
    slow: float, fast: float, heterogeneity: float
) -> FloatArray:
    """Two slow groups with unequal hidden-state exit rates; symmetric reversible Q."""
    if not np.isfinite(heterogeneity) or not 0 <= heterogeneity < 1:
        raise ProbabilityError("heterogeneity must be in [0,1)")
    q = product_generator((slow, fast)).copy()
    for i, j, factor in ((0, 2, 1 + heterogeneity), (1, 3, 1 - heterogeneity)):
        q[i, j] = q[j, i] = slow * factor
    return generator_from_rates(q)


def moran_generator(
    population_size: int, selection: float, mutation: float
) -> FloatArray:
    """Two-type Moran replacement chain: count k, event rate N, symmetric mutation.

    Type-A relative fecundity is exp(selection). Parent selection precedes
    mutation, then one uniformly chosen individual is replaced.
    """
    if type(population_size) is not int or not 2 <= population_size <= 128:
        raise ProbabilityError("population_size must be an integer in [2,128]")
    if not np.isfinite(selection) or abs(selection) > 20 or not 0 < mutation < 0.5:
        raise ProbabilityError(
            "selection must be finite in [-20,20], mutation in (0,0.5)"
        )
    n = population_size
    q = np.zeros((n + 1, n + 1))
    fitness = exp(selection)
    for k in range(n + 1):
        parent = k * fitness / (k * fitness + n - k)
        offspring = mutation + (1 - 2 * mutation) * parent
        if k < n:
            q[k + 1, k] = offspring * (n - k)
        if k > 0:
            q[k - 1, k] = (1 - offspring) * k
    return generator_from_rates(q)
