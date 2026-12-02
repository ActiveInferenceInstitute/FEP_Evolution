"""Finite selection information and transmission accounting.

These are probability identities with an explicitly supplied reproductive map.
They introduce neither a generative-model backend nor a physical free energy.
See docs/research/evolutionary-information.md for derivations and support conditions.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .probability import (
    FloatArray,
    ProbabilityError,
    entropy,
    kl_divergence,
    log_update,
    probability,
    stochastic,
)
from .selection import PricePartition, price_partition


@dataclass(frozen=True, slots=True)
class SelectionInformation:
    """One exponential reweighting; all information is measured in nats."""

    selected: FloatArray
    log_normalizer: float
    selected_mean_log_weight: float
    information_gain: float
    entropy_change: float
    log_weight_offset: float
    centered_log_normalizer: float
    selected_mean_centered_log_weight: float

    @property
    def residual(self) -> float:
        """KL(q||p) - E_q[log w] + log E_p[w], without common-offset loss."""
        return (
            self.information_gain
            - self.selected_mean_centered_log_weight
            + self.centered_log_normalizer
        )


def _center_log_weights(p: FloatArray, logs: FloatArray) -> tuple[FloatArray, float]:
    """Remove the maximum on ancestral support before adding log frequencies.

    Unsupported types have no effect on reweighting and receive centered zero.
    Refuse a representational overflow instead of introducing infinite logs.
    """
    support = p > 0
    offset = float(np.max(logs[support]))
    centered: FloatArray = np.zeros_like(logs)
    try:
        with np.errstate(over="raise", invalid="raise"):
            centered[support] = logs[support] - offset
    except FloatingPointError as error:
        raise ProbabilityError("log-weight spread exceeds finite precision") from error
    if not np.all(np.isfinite(centered)):
        raise ProbabilityError("log-weight spread exceeds finite precision")
    return centered, offset


def selection_information(
    frequencies: ArrayLike, log_weights: ArrayLike
) -> SelectionInformation:
    """Measure the finite selection/KL identity with finite log weights.

    Finite logs impose strictly positive weights; zero ancestral frequencies
    remain zero. Additive shifts of log weights leave the selected law and KL
    unchanged. The normalizer is not model evidence without a likelihood model.
    """
    p = probability(frequencies)
    logs: FloatArray = np.asarray(log_weights, dtype=np.float64)
    if logs.shape != p.shape or not np.all(np.isfinite(logs)):
        raise ProbabilityError("log weights must be finite and match frequencies")
    centered, offset = _center_log_weights(p, logs)
    q, centered_log_z = log_update(p, centered)
    centered_mean = float(q @ centered)
    return SelectionInformation(
        q,
        offset + centered_log_z,
        offset + centered_mean,
        kl_divergence(q, p),
        entropy(q) - entropy(p),
        offset,
        centered_log_z,
        centered_mean,
    )


def selection_variational_gap(
    candidate: ArrayLike, frequencies: ArrayLike, log_weights: ArrayLike
) -> float:
    """Return F(candidate)+log Z = KL(candidate||selected) in log space.

    F(r)=KL(r||p)-E_r[log w]. Unsupported candidates have infinite gap.
    Log-space evaluation preserves a gap even if the selected mass underflows.
    """
    p, r = probability(frequencies), probability(candidate, name="candidate")
    info = selection_information(p, log_weights)
    if r.shape != p.shape:
        raise ProbabilityError("candidate must match frequencies")
    support = r > 0
    if np.any(np.equal(p[support], 0)):
        return float(np.inf)
    logs: FloatArray = np.asarray(log_weights, dtype=np.float64)
    centered, _ = _center_log_weights(p, logs)
    log_q: FloatArray = (
        np.log(p[support]) + centered[support] - info.centered_log_normalizer
    )
    return float(r[support] @ (np.log(r[support]) - log_q))


@dataclass(frozen=True, slots=True)
class TransmissionInformation:
    """Information before and after the same stochastic transmission channel."""

    descendant_prior: FloatArray
    descendant_selected: FloatArray
    ancestral_kl: float
    descendant_kl: float

    @property
    def information_loss(self) -> float:
        """Data-processing loss; small negative roundoff is not clipped."""
        return self.ancestral_kl - self.descendant_kl


def transmission_information(
    frequencies: ArrayLike, log_weights: ArrayLike, transmission: ArrayLike
) -> TransmissionInformation:
    """Compare Kq with Kp, not Kq with p, for a column-stochastic K.

    A rectangular kernel may change the carrier. Contraction concerns the same
    channel applied to both laws and gives no general bound for KL(Kq||p).
    """
    p = probability(frequencies)
    info = selection_information(p, log_weights)
    kernel = stochastic(transmission, name="transmission")
    if kernel.shape[1] != p.size:
        raise ProbabilityError("transmission source dimension must match frequencies")
    kp: FloatArray = kernel @ p
    kq: FloatArray = kernel @ info.selected
    if np.any(np.logical_and(np.greater(kq, 0), np.equal(kp, 0))):
        raise ProbabilityError(
            "transmission probabilities underflowed reference support"
        )
    return TransmissionInformation(kp, kq, info.information_gain, kl_divergence(kq, kp))


def selection_transmission_price(
    frequencies: ArrayLike,
    fitness: ArrayLike,
    ancestral_trait: ArrayLike,
    descendant_trait: ArrayLike,
    transmission: ArrayLike,
) -> PricePartition:
    """Price accounting for stochastic transmission between distinct carriers.

    Conditional descendant means are K.T @ z_descendant; the covariance uses
    the ancestral trait. Drift, causal identification and empirical estimation
    are separate questions.
    """
    p = probability(frequencies)
    kernel = stochastic(transmission, name="transmission")
    z: FloatArray = np.asarray(descendant_trait, dtype=np.float64)
    if (
        kernel.shape[1] != p.size
        or z.shape != (kernel.shape[0],)
        or not np.all(np.isfinite(z))
    ):
        raise ProbabilityError(
            "transmission and descendant trait dimensions must match"
        )
    return price_partition(p, fitness, ancestral_trait, kernel.T @ z)
