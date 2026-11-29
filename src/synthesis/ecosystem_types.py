"""Retained arrays, scientific summaries, and native execution identities."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from .ecosystem_config import EcosystemConfig
from .gnn_runtime import ModelExecution, RuntimeReceipt
from .probability import FloatArray
from .source_admission import SourceReceipt

type ArmName = Literal["coupled", "decoupled", "neutral_reproduction"]


@dataclass(frozen=True, slots=True)
class ArmSpec:
    name: ArmName
    feedback: float
    neutral_reproduction: bool


@dataclass(frozen=True, slots=True)
class ControllerTables:
    likelihood: FloatArray
    beliefs: FloatArray
    scores: FloatArray
    policies: FloatArray


class ArmSummary(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    arm: ArmName
    final_replete_fraction: float
    final_type1_frequency: float
    final_type1_fixation_fraction: float
    mean_log_offspring: float
    maximum_empirical_state_error: float


class CueUseSummary(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    reference_action_error: float = Field(ge=0)
    uninformative_cue_error: float = Field(ge=0)
    initial_joint_tv: float = Field(ge=0)
    endpoint_joint_tv: float = Field(ge=0)
    endpoint_replete_change: float
    endpoint_type1_change: float

    def estimands(self) -> tuple[tuple[str, float], ...]:
        """Expose names and numeric values shared by receipt replay and rendering."""
        return (
            ("reference_action_error", self.reference_action_error),
            ("uninformative_cue_error", self.uninformative_cue_error),
            ("initial_joint_tv", self.initial_joint_tv),
            ("endpoint_joint_tv", self.endpoint_joint_tv),
            ("endpoint_replete_change", self.endpoint_replete_change),
            ("endpoint_type1_change", self.endpoint_type1_change),
        )


class CueSweepSummary(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    reference_cue_error: float = Field(ge=0)
    reference_action_error: float = Field(ge=0)
    independent_endpoint_error: float = Field(ge=0)
    authored_endpoint_error: float = Field(ge=0)
    independent_information: float = Field(ge=0)
    inverted_information: float = Field(ge=0)
    aligned_information: float = Field(ge=0)
    inverted_replete_change: float
    inverted_type1_change: float
    alignment_joint_tv: float = Field(ge=0)
    maximum_sample_error: float = Field(ge=0)
    simultaneous_sample_bound: float = Field(ge=0)
    simultaneous_coordinates: float = Field(ge=1)
    relabeling_restoration_error: float = Field(ge=0)
    relabeling_cue_only_change: float = Field(ge=0)

    def estimands(self) -> tuple[tuple[str, float], ...]:
        """Stable report and receipt field names."""
        return (
            ("reference_cue_error", self.reference_cue_error),
            ("reference_action_error", self.reference_action_error),
            ("independent_endpoint_error", self.independent_endpoint_error),
            ("authored_endpoint_error", self.authored_endpoint_error),
            ("independent_information", self.independent_information),
            ("inverted_information", self.inverted_information),
            ("aligned_information", self.aligned_information),
            ("inverted_replete_change", self.inverted_replete_change),
            ("inverted_type1_change", self.inverted_type1_change),
            ("alignment_joint_tv", self.alignment_joint_tv),
            ("maximum_sample_error", self.maximum_sample_error),
            ("simultaneous_sample_bound", self.simultaneous_sample_bound),
            ("simultaneous_coordinates", self.simultaneous_coordinates),
            ("relabeling_restoration_error", self.relabeling_restoration_error),
            ("relabeling_cue_only_change", self.relabeling_cue_only_change),
        )


class FirstPassageSummary(BaseModel):
    """Diagnostics for competing first exits and survival conditioning."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    conditioning_horizon: int = Field(ge=1)
    law_consistency_error: float = Field(ge=0)
    horizon_record_error: float = Field(ge=0, le=1)
    neutral_identity_error: float = Field(ge=0)
    maximum_event_error: float = Field(ge=0, le=1)
    simultaneous_event_bound: float = Field(gt=0, le=1)
    simultaneous_coordinates: float = Field(ge=1)

    def estimands(self) -> tuple[tuple[str, float], ...]:
        """Expose replayable errors and the declared event acceptance bound."""
        return (
            ("law_consistency_error", self.law_consistency_error),
            ("horizon_record_error", self.horizon_record_error),
            ("neutral_identity_error", self.neutral_identity_error),
            ("maximum_event_error", self.maximum_event_error),
            ("simultaneous_event_bound", self.simultaneous_event_bound),
            ("simultaneous_coordinates", self.simultaneous_coordinates),
        )


class EcosystemSummary(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    scope: str
    arms: tuple[ArmSummary, ...]
    paired_resource_effect: float
    paired_resource_mcse: float
    paired_type1_effect: float
    paired_type1_mcse: float
    neutral_selection_error: float
    controller_marginal_error: float
    transition_normalization_error: float
    cue_use: CueUseSummary
    cue_sweep: CueSweepSummary
    first_passage: FirstPassageSummary
    native_policy_cache: str


@dataclass(frozen=True, slots=True)
class EcosystemResult:
    config: EcosystemConfig
    arrays: tuple[tuple[str, FloatArray], ...]
    summary: EcosystemSummary
    source: SourceReceipt
    native: RuntimeReceipt
    execution: ModelExecution
    model_sha256: str


def retain_arrays(
    arrays: Mapping[str, FloatArray],
) -> tuple[tuple[str, FloatArray], ...]:
    """Finalize mutable construction arrays as read-only retained evidence."""
    for array in arrays.values():
        array.setflags(write=False)
    return tuple(arrays.items())
