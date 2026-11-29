"""Native GNN conditioning of the synaptic precision screen against direct Bayes."""

from math import exp, fsum, log
from pathlib import Path
from typing import Final

import numpy as np

from .gnn_audit_types import (
    ModelAudit,
    ModelAuditReport,
    audit_arrays,
    execution_count,
    execution_delta,
)
from .gnn_runtime import condition_loglikelihood
from .probability import FloatArray
from .rg_memory import maximum
from .source_admission import UpstreamError
from .synaptic_precision import (
    SCREEN_OBSERVATIONS,
    SCREEN_STATES,
    load_precision_layout,
)
from .upstream import GNNModelMetadata

SEMANTICS: Final = "finite_precision_screen_hmm"
SAMPLE_COUNTS: Final = (30, 120)
MEAN_SQUARES: Final = (0.0, 0.0625, 0.125, 0.5, 2.0, 8.0)
"""Mean squared residual per sample, spanning both authored hypotheses' own scales."""
POSTERIOR_CASES: Final = len(SAMPLE_COUNTS) * len(MEAN_SQUARES)


def _reference(
    prior: tuple[float, ...],
    hypotheses: tuple[float, ...],
    samples: int,
    residual: float,
) -> tuple[list[float], float]:
    """Direct Bayes from the Gaussian log density of each hypothesis, in plain floats."""
    logs = [
        log(weight) + 0.5 * (samples * log(precision) - precision * residual)
        for weight, precision in zip(prior, hypotheses, strict=True)
    ]
    top = max(logs)
    total = fsum(exp(value - top) for value in logs)
    return [exp(value - top) / total for value in logs], top + log(total)


def audit_precision_screen(
    path: Path, root: Path, metadata: GNNModelMetadata
) -> ModelAudit:
    """Condition the authored screen prior on every audit residual natively.

    The audit grid crosses two sample counts with residuals from zero to well past
    the low hypothesis, so each posterior is exercised at both ends. The reference
    is direct Bayes on the same authored tables.
    """
    layout, digest = load_precision_layout(path.name, models_dir=path.parent, root=root)
    if digest != metadata.model_sha256:
        raise UpstreamError("Precision model changed between inspection and audit")
    prior: FloatArray = np.asarray(layout.D, dtype=np.float64)
    hypotheses: FloatArray = np.asarray(layout.precision_hypothesis, dtype=np.float64)
    shape = (POSTERIOR_CASES, SCREEN_STATES)
    posterior: FloatArray = np.zeros(shape)
    reference_posterior: FloatArray = np.zeros(shape)
    evidence: FloatArray = np.zeros(POSTERIOR_CASES)
    reference_evidence: FloatArray = np.zeros(POSTERIOR_CASES)
    cases: FloatArray = np.zeros((POSTERIOR_CASES, 2))
    before = execution_count(metadata.model_sha256)
    case = 0
    for samples in SAMPLE_COUNTS:
        for mean_square in MEAN_SQUARES:
            residual = samples * mean_square
            scores: FloatArray = 0.5 * (
                samples * np.log(hypotheses) - hypotheses * residual
            )
            updated, log_evidence = condition_loglikelihood(
                prior, scores, metadata.model_sha256
            )
            expected, expected_evidence = _reference(
                layout.D, layout.precision_hypothesis, samples, residual
            )
            cases[case] = (samples, residual)
            posterior[case], evidence[case] = updated, log_evidence
            reference_posterior[case] = expected
            reference_evidence[case] = expected_evidence
            case += 1
    execution = execution_delta(before)
    if (execution.posterior_calls, execution.action_score_calls) != (
        POSTERIOR_CASES,
        0,
    ):
        raise UpstreamError("Native precision screen lost or acquired calls")
    smoke = fsum(posterior.item(0, state) for state in range(SCREEN_STATES))
    return ModelAudit(
        ModelAuditReport(
            path.name,
            metadata,
            SEMANTICS,
            SCREEN_STATES,
            SCREEN_OBSERVATIONS,
            0,
            POSTERIOR_CASES,
            0,
            max(abs(smoke - 1.0), abs(float(np.sum(prior)) - 1.0)),
            maximum(posterior - reference_posterior),
            maximum(evidence - reference_evidence),
            None,
            smoke,
            execution,
            "Actual native GNN conditioning of the authored screen prior on the Gaussian residual evidence of each precision hypothesis, with direct Bayes on the same tables. The Gamma hyperparameters are authored values the study reads; the Gamma update is algebra outside native conditioning. Action scores are inapplicable.",
        ),
        audit_arrays(
            cases=cases,
            hypotheses=hypotheses,
            prior=prior,
            evidence=evidence,
            posterior=posterior,
            reference_posterior=reference_posterior,
        ),
    )
