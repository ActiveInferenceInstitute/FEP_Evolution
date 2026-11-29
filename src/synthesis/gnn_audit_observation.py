"""Strict passive GNN admission and rationally audited native conditioning."""

from math import exp
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

import numpy as np

from .gnn_audit_types import (
    ModelAudit,
    ModelAuditReport,
    audit_arrays,
    execution_count,
    execution_delta,
)
from .gnn_runtime import condition_loglikelihood
from .observation_sufficiency import (
    POSTERIOR_CASES,
    RECORD_COUNT,
    SEMANTICS,
    STATE_COUNT,
    TARGET_COUNT,
    ObservationDesign,
    ObservationWitness,
    aggregate_outcome,
    check_observation_arrays,
    exact_observation_witness,
    record_likelihoods,
)
from .paired_exit_survey import (
    POSTERIOR_CASES as PAIRED_POSTERIOR_CASES,
)
from .paired_exit_survey import (
    RECORD_COUNT as PAIRED_RECORD_COUNT,
)
from .paired_exit_survey import (
    SEMANTICS as PAIRED_SEMANTICS,
)
from .paired_exit_survey import (
    PairedSurveyDesign,
    check_paired_survey_arrays,
    exact_paired_survey_witness,
    paired_record_likelihoods,
    paired_survey_summary,
)
from .probability import FloatArray, ProbabilityError, variational_free_energy
from .rg_memory import maximum
from .source_admission import UpstreamError, verify_source
from .synaptic_config import Value
from .upstream import GNNModelMetadata, extractor_module


class ParsedPassive(Protocol):
    model_kind: str
    passive_model: bool
    num_control_factors: int
    num_states: int
    num_observations: int
    num_timesteps: int
    initial_parameterization: dict[str, Value]


@runtime_checkable
class PassiveExtractor(Protocol):
    def extract_pomdp_from_file(
        self,
        path: Path,
        *,
        strict_validation: bool,
        strict_probabilities: bool,
        on_error: str,
        insert_default_c: bool,
    ) -> ParsedPassive | None: ...


def passive_model_fields(
    path: Path,
    root: Path,
    record_count: int,
    *,
    states: int = STATE_COUNT,
    timesteps: int = 2,
) -> dict[str, Value]:
    """Use strict GNN stochastic extraction with no C insertion or control axis."""
    source = verify_source(root, "gnn")
    with extractor_module(source) as extractor:
        if not isinstance(extractor, PassiveExtractor):
            raise UpstreamError("GNN passive observation extractor is unavailable")
        parsed = extractor.extract_pomdp_from_file(
            path,
            strict_validation=True,
            strict_probabilities=True,
            on_error="raise",
            insert_default_c=False,
        )
        if (
            parsed is None
            or parsed.model_kind != "discrete"
            or not parsed.passive_model
            or parsed.num_control_factors != 0
            or (parsed.num_states, parsed.num_observations, parsed.num_timesteps)
            != (states, record_count, timesteps)
        ):
            raise UpstreamError(
                "Passive GNN observation model has inconsistent semantics"
            )
        return parsed.initial_parameterization


def load_observation_design(path: Path, root: Path) -> ObservationDesign:
    fields = passive_model_fields(path, root, RECORD_COUNT)
    if set(fields) != {"A", "A_phase", "A_detection", "B", "D"}:
        raise UpstreamError(
            "Passive GNN protocol requires exactly three emissions, B and D"
        )
    return ObservationDesign(
        np.asarray(fields["D"], dtype=np.float64),
        np.asarray(fields["B"], dtype=np.float64),
        np.asarray(
            [fields[name] for name in ("A", "A_phase", "A_detection")],
            dtype=np.float64,
        ),
    )


def load_paired_survey_design(path: Path, root: Path) -> PairedSurveyDesign:
    fields = passive_model_fields(path, root, PAIRED_RECORD_COUNT)
    if set(fields) != {"A", "A_dependent", "B", "D", "D_dependent"}:
        raise UpstreamError(
            "Paired GNN survey requires the two joint detectors, priors and common B"
        )
    return PairedSurveyDesign(
        np.asarray([fields["D"], fields["D_dependent"]], dtype=np.float64),
        np.asarray(fields["B"], dtype=np.float64),
        np.asarray([fields["A"], fields["A_dependent"]], dtype=np.float64),
    )


def _native_record_arrays(
    priors: FloatArray,
    transition: FloatArray,
    channels: FloatArray,
    fingerprint: str,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Condition each supported record and propagate once to the next census."""
    evidence: FloatArray = np.zeros(channels.shape[:-1])
    posterior: FloatArray = np.zeros(channels.shape)
    forecast: FloatArray = np.zeros((*evidence.shape, TARGET_COUNT))
    vfe_slack: FloatArray = np.zeros_like(evidence)
    for case in range(channels.shape[0]):
        prior = cast(FloatArray, priors[case])
        for record in range(channels.shape[1]):
            likelihood = cast(FloatArray, channels[case, record])
            logs: FloatArray = np.full_like(likelihood, -np.inf)
            _ = np.log(likelihood, out=logs, where=likelihood > 0)
            try:
                updated, log_evidence = condition_loglikelihood(
                    prior, logs, fingerprint
                )
            except ProbabilityError as error:
                if error.detail != "update has zero evidence" or np.any(
                    prior * likelihood
                ):
                    raise
                # Evidence zero denotes an undefined conditional. The archive keeps
                # zero placeholders and must never interpret them as a posterior.
                continue
            evidence[case, record] = exp(log_evidence)
            posterior[case, record] = updated
            forecast[case, record] = aggregate_outcome(transition @ updated)
            vfe_slack[case, record] = abs(
                variational_free_energy(updated, prior, likelihood) + log_evidence
            )
    return evidence, posterior, forecast, vfe_slack


def _native_witness(design: ObservationDesign, fingerprint: str) -> ObservationWitness:
    prior: FloatArray = design.transition @ design.initial
    channels: FloatArray = np.stack(
        [
            record_likelihoods(cast(FloatArray, design.likelihoods[index]))
            for index in range(design.likelihoods.shape[0])
        ]
    )
    priors: FloatArray = np.repeat(prior[np.newaxis], channels.shape[0], axis=0)
    evidence, posterior, forecast, vfe_slack = _native_record_arrays(
        priors, design.transition, channels, fingerprint
    )
    return ObservationWitness(
        design.initial,
        design.transition,
        design.likelihoods,
        prior,
        aggregate_outcome(design.transition @ prior),
        evidence,
        posterior,
        forecast,
        vfe_slack,
    )


def audit_observation(path: Path, root: Path, metadata: GNNModelMetadata) -> ModelAudit:
    """Execute the actual passive analysis and reject any unexpected native calls."""
    design = load_observation_design(path, root)
    before = execution_count(metadata.model_sha256)
    witness = _native_witness(design, metadata.model_sha256)
    _ = check_observation_arrays(witness)
    reference = exact_observation_witness()
    execution = execution_delta(before)
    if (execution.posterior_calls, execution.action_score_calls) != (
        POSTERIOR_CASES,
        0,
    ):
        raise UpstreamError(
            "Native passive observation unexpectedly lost or acquired calls"
        )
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
            abs(np.sum(witness.evidence[0, :RECORD_COUNT]).item() - 1.0),
            maximum(witness.posterior - reference.posterior),
            maximum(witness.evidence - reference.evidence),
            None,
            np.sum(witness.evidence[0, :RECORD_COUNT]).item(),
            execution,
            "Actual native GNN posterior on supported records with an independent rational census oracle. Action scores are inapplicable. The scheduled no-read uses the forecast prior without conditioning.",
        ),
        audit_arrays(**witness.arrays),
    )


def audit_paired_survey(
    path: Path, root: Path, metadata: GNNModelMetadata
) -> ModelAudit:
    """Run passive native posterior inference on fine and cause-blind paired reads."""
    design = load_paired_survey_design(path, root)
    channels: FloatArray = np.stack(
        [
            paired_record_likelihoods(cast(FloatArray, design.likelihoods[index]))
            for index in range(design.likelihoods.shape[0])
        ]
    )
    before = execution_count(metadata.model_sha256)
    evidence, posterior, forecast, vfe_slack = _native_record_arrays(
        design.prior, design.transition, channels, metadata.model_sha256
    )
    witness = paired_survey_summary(design, evidence, posterior, forecast, vfe_slack)
    _ = check_paired_survey_arrays(witness)
    reference = exact_paired_survey_witness()
    execution = execution_delta(before)
    if (execution.posterior_calls, execution.action_score_calls) != (
        PAIRED_POSTERIOR_CASES,
        0,
    ):
        raise UpstreamError("Native paired survey lost or acquired calls")
    mass = np.sum(evidence[0, :PAIRED_RECORD_COUNT]).item()
    return ModelAudit(
        ModelAuditReport(
            path.name,
            metadata,
            PAIRED_SEMANTICS,
            STATE_COUNT,
            PAIRED_RECORD_COUNT,
            0,
            PAIRED_POSTERIOR_CASES,
            0,
            abs(mass - 1.0),
            maximum(posterior - reference.posterior),
            maximum(evidence - reference.evidence),
            None,
            mass,
            execution,
            "Native GNN posterior on supported paired reports before biological propagation. Action scores are inapplicable.",
        ),
        audit_arrays(**witness.arrays),
    )
