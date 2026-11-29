"""Finite-phase Gaussian observations conditioned through the native GNN runner."""

import math
from collections.abc import Callable
from hashlib import sha256

import numpy as np

from .gnn_runtime import condition_loglikelihood
from .probability import (
    FloatArray,
    ProbabilityError,
    centered_log_joint,
    probability,
    stochastic,
)
from .synaptic_config import (
    FilterResult,
    JSONValue,
    SynapticConfig,
    SynapticLayout,
    SynapticStudyResult,
    load_synaptic_layout,
)
from .synaptic_precision import PrecisionLayout, load_precision_layout, screen_identity

type Conditioner = Callable[[FloatArray, FloatArray, str], tuple[FloatArray, float]]

__all__ = [
    "Conditioner",
    "SynapticStudyResult",
    "cyclic_alignment",
    "exact_conditioner",
    "filter_sequence",
    "paired_summary",
    "run_synaptic_study",
]


def exact_conditioner(
    prior: FloatArray, log_likelihood: FloatArray, model_fingerprint: str
) -> tuple[FloatArray, float]:
    """Closed-form Bayes update with the contract of the native conditioner.

    Production studies condition through the GNN runner. This reference exists so
    retained-archive fixtures and runner parity checks can be built without launching
    the runner; it accepts the same inputs and returns the posterior and the log
    evidence of the same update.
    """
    if len(model_fingerprint) != 64:
        raise ProbabilityError("model fingerprint must be a SHA256 digest")
    weighted, shift = centered_log_joint(prior, log_likelihood)
    top = float(np.max(weighted))
    with np.errstate(under="ignore"):
        scaled: FloatArray = np.exp(weighted - top)
    total = float(np.sum(scaled))
    evidence = shift + top + math.log(total)
    return probability(scaled / total, name="exact posterior"), evidence


def filter_sequence(
    observations: FloatArray,
    means: FloatArray,
    precision: FloatArray,
    transition: FloatArray,
    prior: FloatArray,
    condition: Conditioner = condition_loglikelihood,
) -> FilterResult:
    """Sequential conditional predictive density and filtering residual statistic.

    Means have axes (phase, channel). At time zero condition the supplied prior;
    subsequent observations follow one transition. Residuals use filtering, not
    smoothing, so subsequent Gamma updates are explicitly approximate.
    """
    q = probability(prior, name="phase prior")
    kernel = stochastic(transition, name="phase transition")
    if (
        observations.ndim != 2
        or observations.shape[0] == 0
        or means.ndim != 2
        or means.shape != (q.size, observations.shape[1])
        or observations.shape[1] == 0
        or precision.shape != (observations.shape[1],)
        or kernel.shape != (q.size, q.size)
        or not np.all(np.isfinite(observations))
        or not np.all(np.isfinite(means))
        or not np.all(np.isfinite(precision))
        or np.any(precision <= 0)
    ):
        raise ProbabilityError("invalid finite Gaussian HMM dimensions or parameters")
    digest = sha256()
    for value in (means, precision, kernel, q):
        digest.update(str(value.shape).encode())
        digest.update(value.astype("<f8", copy=False).tobytes())
    identity = digest.hexdigest()
    beliefs: FloatArray = np.empty((observations.shape[0], q.size))
    residual: FloatArray = np.zeros(observations.shape[1])
    score = 0.0
    for t in range(observations.shape[0]):
        if t:
            q = kernel @ q
        squared: FloatArray = np.asarray(
            (observations[t] - means) ** 2, dtype=np.float64
        )
        likelihood: FloatArray = np.asarray(
            0.5 * np.sum(np.log(precision / (2 * np.pi)) - squared * precision, axis=1),
            dtype=np.float64,
        )
        q, evidence = condition(q, likelihood, identity)
        beliefs[t] = q
        residual += q @ squared
        score += evidence
    for value in (beliefs, residual):
        value.setflags(write=False)
    return FilterResult(beliefs, score, residual)


def cyclic_alignment(
    assignments: FloatArray, expected: FloatArray, pools: int = 5
) -> float:
    """Best fraction agreeing under one global pool rotation; diagnostic only."""
    if (
        type(pools) is not int
        or pools < 2
        or assignments.shape != expected.shape
        or assignments.ndim != 1
        or assignments.size == 0
    ):
        raise ProbabilityError("invalid cyclic alignment dimensions")
    for values in (assignments, expected):
        if (
            not np.all(np.isfinite(values))
            or np.any(values < 0)
            or np.any(values >= pools)
            or np.any(np.not_equal(values, np.floor(values)))
        ):
            raise ProbabilityError("contact labels must be integers in pool range")
    return max(
        float(np.mean(np.equal((assignments - shift) % pools, expected)))
        for shift in range(pools)
    )


def _screen(
    residual: FloatArray,
    samples: int,
    precision: tuple[PrecisionLayout, str],
    condition: Conditioner = condition_loglikelihood,
) -> FloatArray:
    """Condition the authored screen prior on residual scores of both hypotheses."""
    layout, digest = precision
    hypotheses: FloatArray = np.array(layout.precision_hypothesis)
    prior: FloatArray = np.array(layout.D)
    identity = screen_identity(digest, samples)
    high: FloatArray = np.empty(residual.size)
    for channel in range(residual.size):
        scores = 0.5 * (
            samples * np.log(hypotheses) - hypotheses * residual.item(channel)
        )
        posterior, _ = condition(prior, scores, identity)
        high[channel] = posterior.item(1)
    return high


def paired_summary(
    config: SynapticConfig,
    arrays: dict[str, FloatArray],
    model_sha256: str,
    precision: tuple[PrecisionLayout, str],
) -> dict[str, JSONValue]:
    """Retained summary of the paired study, a function of config, arrays and model.

    The same function writes the summary and, at acceptance, recomputes it from the
    retained archive, so the two cannot describe different statistics.
    """
    r = config.replicates
    effects: FloatArray = (
        arrays["heldout_logscore"][0, :, -1] - arrays["heldout_logscore"][1, :, -1]
    )
    sd = float(np.std(effects, ddof=1))
    return {
        "method": "finite-phase Gaussian HMM with actual GNN posterior; conditional Gamma learning and precision screening",
        "limitations": [
            "Finite-state filtering; precision screening conditions on expected residuals",
            "Finite phase grid approximates smooth physical waves",
            "Gamma residual updates and screening condition on filtering beliefs, not joint Bayesian learning",
            "Heldout is frozen within each cycle; arms have different physical contacts but paired latent activity and noise",
            "Cyclic alignment is diagnostic and never changes observations or inference",
        ],
        "config_sha256": sha256(config.model_dump_json().encode()).hexdigest(),
        "config": config.model_dump(mode="json"),
        "gnn_model_sha256": model_sha256,
        "precision_model": precision[0].ledger(precision[1]),
        "arms": ["adaptive", "fixed_contacts"],
        "snapshot_scope": "adaptive arm, replicate zero, training observations and pre-learning filtering beliefs",
        "paired_endpoint_effect": float(np.mean(effects)),
        "paired_endpoint_sd": sd,
        "paired_endpoint_mcse": sd / np.sqrt(r),
        "paired_endpoint_effects": [effects.item(i) for i in range(effects.size)],
        "cycles": config.cycles,
        "replicates": r,
    }


def run_synaptic_study(
    config: SynapticConfig,
    *,
    authored: tuple[SynapticLayout, str] | None = None,
    condition: Conditioner = condition_loglikelihood,
    learning: tuple[PrecisionLayout, str] | None = None,
) -> SynapticStudyResult:
    """Run paired adaptive/fixed contacts, retaining every pre-relocation cycle.

    The initial Gamma hyperparameters and the screen's hypotheses and prior come
    from the authored precision model; a configuration that disagrees is refused.
    """
    n, r, c, t = (
        config.pools * config.contacts_per_pool,
        config.replicates,
        config.cycles,
        config.time_samples,
    )
    layout, model_sha = load_synaptic_layout() if authored is None else authored
    gamma = load_precision_layout() if learning is None else learning
    gamma[0].check_config(config)
    expected: FloatArray = np.asarray(layout.expected_contacts, dtype=np.float64)
    angles: FloatArray = np.asarray(layout.phase_angles, dtype=np.float64)
    activity: FloatArray = np.exp(
        config.bump_concentration
        * (np.cos(2 * np.pi * config.waves * np.arange(t)[:, None] / t - angles) - 1)
    )
    phase_means: FloatArray = np.exp(
        config.bump_concentration * (np.cos(angles[:, None] - angles) - 1)
    )
    means: FloatArray = phase_means[:, expected.astype(int)]
    advance = config.waves * config.pools / t
    transition: FloatArray = (1 - advance) * np.eye(config.pools) + advance * np.roll(
        np.eye(config.pools), 1, axis=0
    )
    prior: FloatArray = np.asarray(layout.D, dtype=np.float64)
    arrays: dict[str, FloatArray] = {
        key: np.empty((2, r, c, n))
        for key in (
            "assignments",
            "log_precision",
            "screening_probability",
            "relocation_mask",
        )
    }
    arrays.update(
        {
            key: np.empty((2, r, c))
            for key in (
                "training_logscore",
                "heldout_logscore",
                "relocated_counts",
                "cyclic_alignment",
            )
        }
    )
    arrays.update(
        expected_contacts=expected,
        phase_activity=activity,
        shuffled_endpoint_logscore=np.empty((2, r)),
        relocation_proposals=np.empty((r, c, n)),
    )
    for replicate in range(r):
        rng = np.random.default_rng(np.random.SeedSequence([config.seed, replicate]))
        initial = rng.permutation(expected).astype(int)
        contacts = np.stack([initial.copy(), initial.copy()])
        shape: FloatArray = np.full((2, n), gamma[0].shape)
        rate: FloatArray = np.full((2, n), gamma[0].rate)
        for cycle in range(c):
            training_noise = rng.normal(0, config.observation_sd, (t, n))
            heldout_noise = rng.normal(0, config.observation_sd, (t, n))
            proposals = rng.integers(0, config.pools, n)
            arrays["relocation_proposals"][replicate, cycle] = proposals
            shuffle = rng.permutation(t)
            for arm in range(2):
                observed: FloatArray = activity[:, contacts[arm]] + training_noise
                heldout: FloatArray = activity[:, contacts[arm]] + heldout_noise
                training = filter_sequence(
                    observed,
                    means,
                    np.asarray(shape[arm] / rate[arm], dtype=np.float64),
                    transition,
                    prior,
                    condition,
                )
                shape[arm] += t / 2
                rate[arm] += 0.5 * training.expected_squared_residual
                precision: FloatArray = np.asarray(
                    shape[arm] / rate[arm], dtype=np.float64
                )
                screening = _screen(
                    training.expected_squared_residual, t, gamma, condition
                )
                evaluation = filter_sequence(
                    heldout, means, precision, transition, prior, condition
                )
                relocate = (
                    (screening < config.screening_threshold)
                    & (arm == 0)
                    & (cycle < c - 1)
                )
                arrays["relocation_mask"][arm, replicate, cycle] = relocate
                arrays["assignments"][arm, replicate, cycle] = contacts[arm]
                arrays["log_precision"][arm, replicate, cycle] = np.log(precision)
                arrays["screening_probability"][arm, replicate, cycle] = screening
                arrays["training_logscore"][arm, replicate, cycle] = training.logscore
                arrays["heldout_logscore"][arm, replicate, cycle] = evaluation.logscore
                arrays["relocated_counts"][arm, replicate, cycle] = np.count_nonzero(
                    relocate
                )
                arrays["cyclic_alignment"][arm, replicate, cycle] = cyclic_alignment(
                    np.asarray(contacts[arm], dtype=np.float64), expected
                )
                if arm == 0 and replicate == 0 and cycle in (0, c - 1):
                    label = "first" if cycle == 0 else "final"
                    arrays[f"{label}_observations"] = observed.copy()
                    arrays[f"{label}_beliefs"] = training.beliefs.copy()
                if cycle == c - 1:
                    arrays["shuffled_endpoint_logscore"][arm, replicate] = (
                        filter_sequence(
                            heldout[shuffle],
                            means,
                            precision,
                            transition,
                            prior,
                            condition,
                        ).logscore
                    )
                contacts[arm, relocate] = proposals[relocate]
                shape[arm, relocate], rate[arm, relocate] = (
                    gamma[0].shape,
                    gamma[0].rate,
                )
    summary = paired_summary(config, arrays, model_sha, gamma)
    for value in arrays.values():
        if not np.all(np.isfinite(value)):
            raise ProbabilityError("synaptic study produced nonfinite output")
        value.setflags(write=False)
    return SynapticStudyResult(arrays, summary)
