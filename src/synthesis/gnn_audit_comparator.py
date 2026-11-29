"""Native GNN conditioning of the switching comparator against direct Bayes."""

from math import exp
from pathlib import Path
from typing import Final, cast

import numpy as np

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
from .switching_comparator import (
    CUE_COUNT,
    SEMANTICS,
    STATE_COUNT,
    blind_kernel,
    load_comparator_model,
)
from .upstream import GNNModelMetadata

WORLD_COUNT: Final = 3
POSTERIOR_CASES: Final = WORLD_COUNT * CUE_COUNT
AUDIT_RATES: Final = (0.0, 0.1, 0.25, 0.5, 1.0)
"""Switch rates at which the habit mixtures are checked to be cue-blind policies."""


def audit_switching_comparator(
    path: Path, root: Path, metadata: GNNModelMetadata
) -> ModelAudit:
    """Condition the reset prior on every cue of every authored world natively.

    The reference is direct Bayes on the same tables. The authored file must hold
    exactly the worlds this audit's receipt contract counts.
    """
    model = load_comparator_model(path.name, models_dir=path.parent, root=root)
    if model.file_sha256 != metadata.model_sha256:
        raise UpstreamError("Comparator model changed between inspection and audit")
    if model.worlds != WORLD_COUNT:
        raise UpstreamError("Comparator model must author exactly its audited worlds")
    shape = (WORLD_COUNT, CUE_COUNT)
    evidence: FloatArray = np.zeros(shape)
    posterior: FloatArray = np.zeros((*shape, STATE_COUNT))
    reference_evidence: FloatArray = np.zeros(shape)
    reference_posterior: FloatArray = np.zeros_like(posterior)
    vfe_slack: FloatArray = np.zeros(shape)
    before = execution_count(metadata.model_sha256)
    for world in range(WORLD_COUNT):
        for cue in range(CUE_COUNT):
            likelihood = cast(FloatArray, model.likelihoods[world, cue])
            logs: FloatArray = np.full_like(likelihood, -np.inf)
            _ = np.log(likelihood, out=logs, where=likelihood > 0)
            updated, log_evidence = condition_loglikelihood(
                model.prior, logs, metadata.model_sha256
            )
            joint: FloatArray = model.prior * likelihood
            mass = float(np.sum(joint))
            if mass <= 0:
                raise ProbabilityError("Comparator cue has zero evidence")
            evidence[world, cue] = exp(log_evidence)
            posterior[world, cue] = updated
            reference_evidence[world, cue] = mass
            reference_posterior[world, cue] = joint / mass
            vfe_slack[world, cue] = abs(
                variational_free_energy(updated, model.prior, likelihood) + log_evidence
            )
    kernels: FloatArray = np.stack(
        [blind_kernel(model.habits, rate) for rate in AUDIT_RATES]
    )
    row_sums: FloatArray = np.sum(kernels, axis=2) - 1
    cue_gap: FloatArray = kernels[:, 0, :] - kernels[:, 1, :]
    blind_error = max(maximum(row_sums), maximum(cue_gap))
    execution = execution_delta(before)
    if (execution.posterior_calls, execution.action_score_calls) != (
        POSTERIOR_CASES,
        0,
    ):
        raise UpstreamError("Native comparator conditioning lost or acquired calls")
    smoke = float(np.sum(cast(FloatArray, evidence[0])))
    return ModelAudit(
        ModelAuditReport(
            path.name,
            metadata,
            SEMANTICS,
            STATE_COUNT,
            CUE_COUNT,
            0,
            POSTERIOR_CASES,
            0,
            max(abs(smoke - 1.0), blind_error),
            maximum(posterior - reference_posterior),
            maximum(evidence - reference_evidence),
            None,
            smoke,
            execution,
            "Actual native GNN posterior of the reset prior on each cue of every authored world, with direct Bayes on the same tables. The cue cannot reach a cue-blind policy, so the audit checks that each habit mixture is a policy with identical rows. The comparator's offspring-maximizing choice is arithmetic on the posterior and is not a native call. Action scores are inapplicable.",
        ),
        audit_arrays(
            likelihoods=model.likelihoods,
            prior=model.prior,
            evidence=evidence,
            posterior=posterior,
            vfe_slack=vfe_slack,
            habits=model.habits,
            blind_kernels=kernels,
        ),
    )
