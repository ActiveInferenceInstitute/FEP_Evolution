"""Native GNN conditioning of the renormalization filter's channels and laws."""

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
from .observation_sufficiency import STATE_COUNT
from .probability import FloatArray, ProbabilityError, variational_free_energy
from .rg_filter_model import RECORD_COUNT, SEMANTICS, load_filter_model
from .rg_memory import maximum
from .source_admission import UpstreamError
from .upstream import GNNModelMetadata

LAW_COUNT: Final = 3
CHANNEL_COUNT: Final = 2
POSTERIOR_CASES: Final = CHANNEL_COUNT * LAW_COUNT * RECORD_COUNT


def audit_filter_channel(
    path: Path, root: Path, metadata: GNNModelMetadata
) -> ModelAudit:
    """Condition every authored law on every report of both channels natively.

    The reference is direct Bayes on the same tables. The audit grid is wider than
    the five filtering protocols, which use a subset of its channel and law pairs.
    """
    model = load_filter_model(path.name, models_dir=path.parent, root=root)
    if model.file_sha256 != metadata.model_sha256:
        raise UpstreamError("Filter model changed between inspection and audit")
    channels: FloatArray = np.stack((model.block_channel, model.hidden_channel))
    laws: FloatArray = np.stack((model.stationary, model.block_law, model.opposing_law))
    shape = (CHANNEL_COUNT, LAW_COUNT, RECORD_COUNT)
    evidence: FloatArray = np.zeros(shape)
    posterior: FloatArray = np.zeros((*shape, STATE_COUNT))
    reference_evidence: FloatArray = np.zeros(shape)
    reference_posterior: FloatArray = np.zeros_like(posterior)
    vfe_slack: FloatArray = np.zeros(shape)
    before = execution_count(metadata.model_sha256)
    for c in range(CHANNEL_COUNT):
        for k in range(LAW_COUNT):
            prior = cast(FloatArray, laws[k])
            for record in range(RECORD_COUNT):
                likelihood = cast(FloatArray, channels[c, record])
                logs: FloatArray = np.full_like(likelihood, -np.inf)
                _ = np.log(likelihood, out=logs, where=likelihood > 0)
                updated, log_evidence = condition_loglikelihood(
                    prior, logs, metadata.model_sha256
                )
                joint: FloatArray = prior * likelihood
                mass = float(np.sum(joint))
                if mass <= 0:
                    raise ProbabilityError("Filter channel report has zero evidence")
                evidence[c, k, record] = exp(log_evidence)
                posterior[c, k, record] = updated
                reference_evidence[c, k, record] = mass
                reference_posterior[c, k, record] = joint / mass
                vfe_slack[c, k, record] = abs(
                    variational_free_energy(updated, prior, likelihood) + log_evidence
                )
    execution = execution_delta(before)
    if (execution.posterior_calls, execution.action_score_calls) != (
        POSTERIOR_CASES,
        0,
    ):
        raise UpstreamError("Native filter channel conditioning lost or acquired calls")
    smoke = float(np.sum(cast(FloatArray, evidence[0, 0])))
    return ModelAudit(
        ModelAuditReport(
            path.name,
            metadata,
            SEMANTICS,
            STATE_COUNT,
            RECORD_COUNT,
            0,
            POSTERIOR_CASES,
            0,
            abs(smoke - 1.0),
            maximum(posterior - reference_posterior),
            maximum(evidence - reference_evidence),
            None,
            smoke,
            execution,
            "Actual native GNN posterior of each report channel under each authored initial law, with direct Bayes on the same tables. The filtering errors are relative entropies of finite joint laws and are not native calls. Action scores are inapplicable.",
        ),
        audit_arrays(
            channels=channels,
            priors=laws,
            evidence=evidence,
            posterior=posterior,
            vfe_slack=vfe_slack,
        ),
    )
