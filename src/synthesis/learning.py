"""Independent Dirichlet likelihood columns and explicit count updates."""

from dataclasses import dataclass
from math import log

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import gammaln

from .probability import FloatArray, ProbabilityError, probability


@dataclass(frozen=True, slots=True, init=False)
class DirichletLikelihood:
    """Positive concentrations with axes (outcome, observed state)."""

    concentrations: FloatArray

    def __init__(self, concentrations: ArrayLike) -> None:
        values: FloatArray = np.array(concentrations, dtype=np.float64, copy=True)
        if values.ndim != 2 or min(values.shape) == 0:
            raise ProbabilityError("concentrations must be a nonempty matrix")
        if np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ProbabilityError("concentrations must be positive and finite")
        totals: FloatArray = np.asarray(np.sum(values, axis=0), dtype=np.float64)
        if np.any(~np.isfinite(totals)):
            raise ProbabilityError("concentration column totals must be finite")
        values.setflags(write=False)
        object.__setattr__(self, "concentrations", values)

    def expected_likelihood(self) -> FloatArray:
        """Return the column-stochastic posterior mean likelihood."""
        totals: FloatArray = np.asarray(
            np.sum(self.concentrations, axis=0), dtype=np.float64
        )
        return self.concentrations / totals

    def _check_outcome(self, outcome: int) -> None:
        if type(outcome) is not int or not 0 <= outcome < self.concentrations.shape[0]:
            raise ProbabilityError("outcome must be an integer index in range")

    def _check_state(self, state: int) -> None:
        if type(state) is not int or not 0 <= state < self.concentrations.shape[1]:
            raise ProbabilityError("state must be an integer index in range")

    def update_observed(self, outcome: int, state: int) -> "DirichletLikelihood":
        """Return the exact conjugate posterior for a genuinely observed state."""
        self._check_outcome(outcome)
        self._check_state(state)
        counts = self.concentrations.copy()
        counts[outcome, state] += 1
        return DirichletLikelihood(counts)

    def update_soft(self, outcome: int, posterior: ArrayLike) -> "DirichletLikelihood":
        """Add fractional counts; this is not exact latent-state Bayes inference."""
        self._check_outcome(outcome)
        weights = probability(posterior, name="state posterior")
        if weights.size != self.concentrations.shape[1]:
            raise ProbabilityError("posterior dimension must match states")
        counts = self.concentrations.copy()
        counts[outcome, :] += weights
        return DirichletLikelihood(counts)

    def predictive_log_probability(self, outcome: int, state: int) -> float:
        """Log predictive probability conditional on the observed state."""
        self._check_outcome(outcome)
        self._check_state(state)
        return float(
            log(self.concentrations.item(outcome, state))
            - log(
                sum(
                    self.concentrations.item(o, state)
                    for o in range(self.concentrations.shape[0])
                )
            )
        )

    def marginal_log_evidence(self, counts: ArrayLike) -> float:
        """Log evidence of an ordered labeled sequence given its state labels.

        Counts must be nonnegative integers with the concentration matrix shape.
        No multinomial coefficient is included: permutations are distinct data.
        This integrates the likelihood columns, not the distribution of states.
        """
        observed: FloatArray = np.asarray(counts, dtype=np.float64)
        if observed.shape != self.concentrations.shape:
            raise ProbabilityError("counts must match concentration dimensions")
        if (
            np.any(~np.isfinite(observed))
            or np.any(observed < 0)
            or np.any(np.not_equal(observed, np.floor(observed)))
        ):
            raise ProbabilityError("counts must be finite nonnegative integers")
        updated = self.concentrations + observed
        totals: FloatArray = np.asarray(
            np.sum(self.concentrations, axis=0), dtype=np.float64
        )
        updated_totals: FloatArray = np.asarray(
            np.sum(updated, axis=0), dtype=np.float64
        )
        result = float(
            np.sum(gammaln(totals) - gammaln(updated_totals))
            + np.sum(gammaln(updated) - gammaln(self.concentrations))
        )
        if not np.isfinite(result):
            raise ProbabilityError("counts exceed finite evidence arithmetic")
        return result
