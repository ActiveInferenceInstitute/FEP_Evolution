"""Native GNN conditioning of the experiment's Bayes reference against direct Bayes."""

from math import exp
from pathlib import Path
from typing import Final, cast

import numpy as np

from .experiment_reference import (
    REPORT_COUNT,
    SEMANTICS,
    STATE_COUNT,
    load_reference_tables,
)
from .gnn_audit_types import (
    ModelAudit,
    ModelAuditReport,
    audit_arrays,
    execution_count,
    execution_delta,
)
from .gnn_runtime import condition_loglikelihood
from .probability import FloatArray, ProbabilityError, variational_free_energy
from .rg_memory import maximum
from .source_admission import UpstreamError
from .upstream import GNNModelMetadata

POSTERIOR_CASES: Final = REPORT_COUNT


def audit_bayes_reference(
    path: Path, root: Path, metadata: GNNModelMetadata
) -> ModelAudit:
    """Condition the authored prior on each report natively, against direct Bayes."""
    tables = load_reference_tables(path.name, models_dir=path.parent, root=root)
    if tables.file_sha256 != metadata.model_sha256:
        raise UpstreamError("Reference model changed between inspection and audit")
    evidence: FloatArray = np.zeros(REPORT_COUNT)
    posterior: FloatArray = np.zeros((REPORT_COUNT, STATE_COUNT))
    reference_evidence: FloatArray = np.zeros(REPORT_COUNT)
    reference_posterior: FloatArray = np.zeros_like(posterior)
    vfe_slack: FloatArray = np.zeros(REPORT_COUNT)
    before = execution_count(metadata.model_sha256)
    for report in range(REPORT_COUNT):
        likelihood = cast(FloatArray, tables.likelihood[report])
        logs: FloatArray = np.full_like(likelihood, -np.inf)
        _ = np.log(likelihood, out=logs, where=likelihood > 0)
        updated, log_evidence = condition_loglikelihood(
            tables.prior, logs, metadata.model_sha256
        )
        joint: FloatArray = tables.prior * likelihood
        mass = float(np.sum(joint))
        if mass <= 0:
            raise ProbabilityError("Reference report has zero evidence")
        evidence[report] = exp(log_evidence)
        posterior[report] = updated
        reference_evidence[report] = mass
        reference_posterior[report] = joint / mass
        vfe_slack[report] = abs(
            variational_free_energy(updated, tables.prior, likelihood) + log_evidence
        )
    execution = execution_delta(before)
    if (execution.posterior_calls, execution.action_score_calls) != (
        POSTERIOR_CASES,
        0,
    ):
        raise UpstreamError("Native reference conditioning lost or acquired calls")
    smoke = float(np.sum(evidence))
    return ModelAudit(
        ModelAuditReport(
            path.name,
            metadata,
            SEMANTICS,
            STATE_COUNT,
            REPORT_COUNT,
            0,
            POSTERIOR_CASES,
            0,
            abs(smoke - 1.0),
            maximum(posterior - reference_posterior),
            maximum(evidence - reference_evidence),
            None,
            smoke,
            execution,
            "Actual native GNN posterior of the authored prior on each report, with direct Bayes on the same tables. The experiment's identity checks use the closed-form update on these tables, whose last-bit difference from the native posterior would move a retained residual. Action scores are inapplicable.",
        ),
        audit_arrays(
            likelihood=tables.likelihood,
            prior=tables.prior,
            evidence=evidence,
            posterior=posterior,
            vfe_slack=vfe_slack,
        ),
    )
