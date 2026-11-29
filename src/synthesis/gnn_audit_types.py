"""Typed evidence from actual native GNN execution of every authored model."""

from dataclasses import dataclass
from typing import Literal

from .gnn_runtime import ModelExecution, RuntimeReceipt, runtime_receipt
from .probability import FloatArray
from .source_admission import SourceReceipt, UpstreamError
from .upstream import GNNModelMetadata


@dataclass(frozen=True, slots=True)
class ModelAuditReport:
    path: str
    metadata: GNNModelMetadata
    semantics: Literal[
        "categorical_pomdp",
        "finite_phase_gaussian_hmm",
        "finite_categorical_observation_hmm",
        "finite_paired_observation_hmm",
        "finite_precision_screen_hmm",
        "finite_dirichlet_learning_hmm",
    ]
    states: int
    observations: int
    authored_actions: int
    posterior_cases: int
    action_cases: int
    normalization_error: float
    posterior_error: float
    evidence_error: float
    score_error: float | None
    smoke_probability_mass: float
    execution: ModelExecution
    boundary: str


@dataclass(frozen=True, slots=True)
class ModelAudit:
    report: ModelAuditReport
    arrays: tuple[tuple[str, FloatArray], ...]


@dataclass(frozen=True, slots=True)
class AllModelsReport:
    source: SourceReceipt
    native: RuntimeReceipt
    models: tuple[ModelAuditReport, ...]
    artifacts: tuple[tuple[str, str], ...] = ()
    local_sources: tuple[tuple[str, str], ...] = ()
    epoch: Literal["dedicated_all_models"] = "dedicated_all_models"


@dataclass(frozen=True, slots=True)
class AllModelsAudit:
    report: AllModelsReport
    models: tuple[ModelAudit, ...]


def execution_count(identity: str) -> ModelExecution:
    """Read completed calls without causing an inference or suppressing admission errors."""
    try:
        receipt = runtime_receipt()
    except UpstreamError as error:
        if error.reason != "No GNN production execution has been admitted":
            raise
        return ModelExecution(identity, 0, 0)
    return next(
        (item for item in receipt.models if item.model_sha256 == identity),
        ModelExecution(identity, 0, 0),
    )


def execution_delta(before: ModelExecution) -> ModelExecution:
    after = execution_count(before.model_sha256)
    return ModelExecution(
        before.model_sha256,
        after.posterior_calls - before.posterior_calls,
        after.action_score_calls - before.action_score_calls,
    )


def audit_arrays(**arrays: FloatArray) -> tuple[tuple[str, FloatArray], ...]:
    for array in arrays.values():
        array.setflags(write=False)
    return tuple(arrays.items())
