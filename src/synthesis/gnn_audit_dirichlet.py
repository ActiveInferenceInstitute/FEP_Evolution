"""Native GNN normalization of the Dirichlet learner's columns against direct sums."""

from math import fsum, log
from pathlib import Path
from typing import Final

import numpy as np

from .dirichlet_model import (
    DIRICHLET_OBSERVATIONS,
    DIRICHLET_STATES,
    load_dirichlet_layout,
)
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
from .upstream import GNNModelMetadata

SEMANTICS: Final = "finite_dirichlet_learning_hmm"
COUNT_CASES: Final = (
    (0, 0),
    (1, 0),
    (0, 5),
    (7, 3),
    (40, 2),
    (120, 0),
)
"""Observed outcome counts added to a column, from none to a lopsided hundred."""
POSTERIOR_CASES: Final = len(COUNT_CASES) * DIRICHLET_STATES


def audit_dirichlet_likelihood(
    path: Path, root: Path, metadata: GNNModelMetadata
) -> ModelAudit:
    """Normalize every updated concentration column natively, against its direct sum.

    A column of concentrations is the weight of each outcome for the next labeled
    draw of its state, so the runner's posterior of a uniform slot weighted by it
    is the learner's likelihood estimate, with log evidence the log mean weight. The
    reference divides by the column sum.
    """
    layout, digest = load_dirichlet_layout(path.name, models_dir=path.parent, root=root)
    if digest != metadata.model_sha256:
        raise UpstreamError("Dirichlet model changed between inspection and audit")
    initial = layout.concentrations
    uniform: FloatArray = np.full(DIRICHLET_OBSERVATIONS, 1.0 / DIRICHLET_OBSERVATIONS)
    estimate: FloatArray = np.zeros((POSTERIOR_CASES, DIRICHLET_OBSERVATIONS))
    reference: FloatArray = np.zeros_like(estimate)
    evidence: FloatArray = np.zeros(POSTERIOR_CASES)
    reference_evidence: FloatArray = np.zeros(POSTERIOR_CASES)
    cases: FloatArray = np.zeros((POSTERIOR_CASES, 1 + DIRICHLET_OBSERVATIONS))
    before = execution_count(metadata.model_sha256)
    case = 0
    for state in range(DIRICHLET_STATES):
        column: FloatArray = np.take(initial, [state], axis=1).ravel()
        for counts in COUNT_CASES:
            updated: FloatArray = column + np.array(counts, dtype=np.float64)
            estimate[case], evidence[case] = condition_loglikelihood(
                uniform, np.log(updated), metadata.model_sha256
            )
            total = fsum(updated.item(o) for o in range(updated.size))
            reference[case] = updated / total
            reference_evidence[case] = log(total / DIRICHLET_OBSERVATIONS)
            cases[case] = (state, *counts)
            case += 1
    execution = execution_delta(before)
    if (execution.posterior_calls, execution.action_score_calls) != (
        POSTERIOR_CASES,
        0,
    ):
        raise UpstreamError("Native Dirichlet normalization lost or acquired calls")
    smoke = fsum(estimate.item(0, o) for o in range(DIRICHLET_OBSERVATIONS))
    return ModelAudit(
        ModelAuditReport(
            path.name,
            metadata,
            SEMANTICS,
            DIRICHLET_STATES,
            DIRICHLET_OBSERVATIONS,
            0,
            POSTERIOR_CASES,
            0,
            abs(smoke - 1.0),
            maximum(estimate - reference),
            maximum(evidence - reference_evidence),
            None,
            smoke,
            execution,
            "Actual native GNN posterior of a uniform outcome slot weighted by each updated concentration column of the authored learner, with direct column sums on the same table. The study reads the authored initial concentrations; its exact conjugate count update is algebra outside native conditioning, since the pinned runner has no Dirichlet update. Action scores are inapplicable.",
        ),
        audit_arrays(
            cases=cases,
            initial=initial,
            estimate=estimate,
            reference=reference,
            evidence=evidence,
            reference_evidence=reference_evidence,
        ),
    )
