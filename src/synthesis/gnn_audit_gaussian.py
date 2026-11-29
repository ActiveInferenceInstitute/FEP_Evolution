"""Real finite-phase Gaussian filtering audit with an independent full-path oracle."""

from hashlib import sha256
from itertools import product
from math import log
from pathlib import Path

import numpy as np

from .gnn_audit_layout import read_gaussian_layout
from .gnn_audit_types import (
    ModelAudit,
    ModelAuditReport,
    audit_arrays,
    execution_count,
    execution_delta,
)
from .probability import FloatArray, ProbabilityError
from .synaptic_config import SynapticConfig
from .synaptic_study import filter_sequence
from .upstream import GNNModelMetadata


def _max_abs(values: FloatArray) -> float:
    """Reduce explicitly typed float64 elements without NumPy scalar ambiguity."""
    return max(abs(values.item(index)) for index in range(values.size))


def audit_gaussian(path: Path, root: Path, metadata: GNNModelMetadata) -> ModelAudit:
    """The model authors no actions; categorical extractor action defaults are inapplicable."""
    layout = read_gaussian_layout(path, root)
    digest = sha256(path.read_bytes()).hexdigest()
    config = SynapticConfig()
    angles: FloatArray = np.asarray(layout.phase_angles)
    prior: FloatArray = np.asarray(layout.D)
    contacts = np.asarray(layout.expected_contacts, dtype=int)
    means: FloatArray = np.exp(
        config.bump_concentration * (np.cos(angles[:, None] - angles[None, :]) - 1)
    )[:, contacts]
    precision: FloatArray = np.full(20, 4.0)
    advance = config.waves * config.pools / config.time_samples
    transition: FloatArray = (1 - advance) * np.eye(5) + advance * np.roll(
        np.eye(5), 1, axis=0
    )
    rng = np.random.default_rng(721)
    observations: FloatArray = np.take(means, [0, 1, 2], axis=0) + rng.normal(
        0, 0.1, (3, 20)
    )
    fingerprint = sha256()
    for values in (means, precision, transition, prior):
        fingerprint.update(str(values.shape).encode())
        fingerprint.update(values.astype("<f8", copy=False).tobytes())
    before = execution_count(fingerprint.hexdigest())
    result = filter_sequence(observations, means, precision, transition, prior)
    expected: FloatArray = np.empty((3, 5))
    final_evidence = 0.0
    # Full joint path probabilities, rather than a second recursive filter.
    for length in range(1, 4):
        terminal: FloatArray = np.zeros(5)
        for states in product(range(5), repeat=length):
            chance = prior.item(states[0])
            for time, state in enumerate(states):
                if time:
                    chance *= transition.item(state, states[time - 1])
                observed: FloatArray = np.take(observations, [time], axis=0).squeeze(
                    axis=0
                )
                phase_mean: FloatArray = np.take(means, [state], axis=0).squeeze(axis=0)
                density: FloatArray = np.sqrt(precision / (2 * np.pi)) * np.exp(
                    -0.5 * precision * (observed - phase_mean) ** 2
                )
                chance *= np.prod(density).item()
            terminal[states[-1]] += chance
        final_evidence = np.sum(terminal).item()
        expected[length - 1] = terminal / final_evidence
    posterior_error = _max_abs(result.beliefs - expected)
    evidence_error = abs(result.logscore - log(final_evidence))
    transition_sums: FloatArray = np.sum(transition, axis=0) - 1
    normalization = max(
        _max_abs(transition_sums),
        abs(np.sum(prior).item() - 1),
    )
    if (
        digest != metadata.model_sha256
        or max(posterior_error, evidence_error, normalization) > 1e-10
    ):
        raise ProbabilityError("native Gaussian path audit failed")
    terminal_belief: FloatArray = np.take(result.beliefs, [-1], axis=0).squeeze(axis=0)
    report = ModelAuditReport(
        path.name,
        metadata,
        "finite_phase_gaussian_hmm",
        5,
        20,
        0,
        3,
        0,
        normalization,
        posterior_error,
        evidence_error,
        None,
        np.sum(terminal_belief).item(),
        execution_delta(before),
        "GNN parses phase/contact/prior parameters and performs actual posterior conditioning. Local Gaussian densities/phase transition are the explicit adapter. No authored actions or EFE policy exists; extractor action defaults are inapplicable. This smoke audit does not certify approximate Gamma adaptation.",
    )
    return ModelAudit(
        report,
        audit_arrays(
            means=means,
            precision=precision,
            transition=transition,
            prior=prior,
            observations=observations,
            beliefs=result.beliefs.copy(),
            reference_beliefs=expected,
        ),
    )
