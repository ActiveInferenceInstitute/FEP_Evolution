"""Finite probability operations with explicit support and normalization contracts."""

from dataclasses import dataclass
from typing import override

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logsumexp, rel_entr, softmax, xlogy

type FloatArray = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


@dataclass(slots=True)
class ProbabilityError(ValueError):
    """Invalid finite probability model; exception tracebacks require mutation."""

    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


def probability(value: ArrayLike, *, name: str = "probability") -> FloatArray:
    """Copy a finite nonempty simplex vector; reject silent normalization."""
    result: FloatArray = np.array(value, dtype=np.float64, copy=True)
    if result.ndim != 1 or result.size == 0:
        raise ProbabilityError(f"{name} must be a nonempty vector")
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ProbabilityError(f"{name} must be finite and nonnegative")
    if not np.isclose(np.sum(result), 1.0, rtol=0, atol=1e-12):
        raise ProbabilityError(f"{name} must sum to one")
    return result


def stochastic(value: ArrayLike, *, name: str = "kernel") -> FloatArray:
    """Copy a column-stochastic matrix (destination by source)."""
    result: FloatArray = np.array(value, dtype=np.float64, copy=True)
    if result.ndim != 2 or min(result.shape) == 0:
        raise ProbabilityError(f"{name} must be a nonempty matrix")
    for index in range(result.shape[1]):
        _ = probability(result[:, index], name=name)
    return result


def entropy(p: ArrayLike) -> float:
    """Shannon entropy in nats, including the convention 0 log 0 = 0."""
    values = probability(p)
    return float(-np.sum(xlogy(values, values)))


def kl_divergence(q: ArrayLike, p: ArrayLike) -> float:
    """Return KL(q || p), with infinity for a support mismatch."""
    qv, pv = probability(q), probability(p)
    if qv.shape != pv.shape:
        raise ProbabilityError("KL vectors must have equal shapes")
    return float(np.sum(rel_entr(qv, pv)))


def centered_log_joint(
    prior: ArrayLike, log_weights: ArrayLike
) -> tuple[FloatArray, float]:
    """Return log prior plus shifted weights on joint support, and the shift."""
    p = probability(prior, name="prior")
    weights: FloatArray = np.asarray(log_weights, dtype=np.float64)
    if (
        weights.shape != p.shape
        or np.any(np.isnan(weights))
        or np.any(np.equal(weights, np.inf))
    ):
        raise ProbabilityError("log weights must match prior and be finite or -inf")
    support = (p > 0) & np.isfinite(weights)
    if not np.any(support):
        raise ProbabilityError("update has zero evidence")
    supported_weights: FloatArray = weights[support]
    shift = float(np.max(supported_weights))
    joint: FloatArray = np.full_like(p, -np.inf)
    # Overflow in the nonpositive differences means the relative mass underflows.
    with np.errstate(over="ignore"):
        joint[support] = (supported_weights - shift) + np.log(p[support])
    return joint, shift


def log_update(prior: ArrayLike, log_weights: ArrayLike) -> tuple[FloatArray, float]:
    """Normalize prior times exp(log_weights), preserving zero prior support."""
    joint, shift = centered_log_joint(prior, log_weights)
    with np.errstate(under="ignore"):
        centered_evidence: np.float64 = logsumexp(joint)
        posterior: FloatArray = np.exp(joint - centered_evidence)
    return posterior, shift + float(centered_evidence)


def gibbs_logits(cost: FloatArray, precision: float, *, axis: int = -1) -> FloatArray:
    """Scale finite costs relative to their minimum for a uniform-prior policy."""
    with np.errstate(over="ignore", under="ignore"):
        if precision <= 1.0:
            scaled: FloatArray = precision * cost
            return np.min(scaled, axis=axis, keepdims=True) - scaled
        return precision * (np.min(cost, axis=axis, keepdims=True) - cost)


def gibbs_policy(cost: FloatArray, precision: float, *, axis: int = -1) -> FloatArray:
    """Normalize the shifted Gibbs weights along the action axis."""
    with np.errstate(under="ignore"):
        return softmax(gibbs_logits(cost, precision, axis=axis), axis=axis)


def bayes_update(prior: ArrayLike, likelihood: ArrayLike) -> tuple[FloatArray, float]:
    """Exact categorical posterior and log evidence for a given observation."""
    likelihoods: FloatArray = np.asarray(likelihood, dtype=np.float64)
    if (
        np.any(~np.isfinite(likelihoods))
        or np.any(likelihoods < 0)
        or np.any(likelihoods > 1)
    ):
        raise ProbabilityError("observation likelihoods must lie in [0,1]")
    logs: FloatArray = np.full(likelihoods.shape, -np.inf)
    _ = np.log(likelihoods, out=logs, where=likelihoods > 0)
    return log_update(prior, logs)


def variational_free_energy(
    q: ArrayLike, prior: ArrayLike, likelihood: ArrayLike
) -> float:
    """Evaluate joint-energy VFE in log space without rounding tiny support to zero."""
    qv, pv = probability(q), probability(prior)
    likelihoods: FloatArray = np.asarray(likelihood, dtype=np.float64)
    _ = bayes_update(pv, likelihoods)
    if qv.shape != pv.shape:
        raise ProbabilityError("recognition and prior must have equal shapes")
    support = qv > 0
    supported_prior: FloatArray = pv[support]
    supported_likelihood: FloatArray = likelihoods[support]
    if np.any(np.equal(supported_prior, 0)) or np.any(
        np.equal(supported_likelihood, 0)
    ):
        return float(np.inf)
    return float(
        np.sum(
            qv[support]
            * (np.log(qv[support]) - np.log(pv[support]) - np.log(likelihoods[support]))
        )
    )
