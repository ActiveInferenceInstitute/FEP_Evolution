"""Typed native execution, retained arrays and finite growth summaries."""

from dataclasses import dataclass

from .gnn_runtime import ModelExecution, RuntimeReceipt
from .probability import FloatArray
from .source_admission import SourceReceipt
from .switching_config import SwitchingConfig


@dataclass(frozen=True, slots=True)
class SwitchingSummary:
    scope: str
    strategies: tuple[str, ...]
    regime_count: int
    exact_history_count: int
    native_policy_cache: str
    enumeration_error: float
    neutral_growth_error: float
    preference_policy_error: float
    zero_precision_error: float
    uninformative_cue_error: float
    posterior_selection_error: float
    vfe_attainment_error: float
    policy_selection_error: float
    raw_score_shift_error: float
    agent_output_factorization_error: float
    maximum_mc_error: float
    maximum_mc_standardized_error: float
    best_native_minus_blind_grid: float
    worst_native_minus_blind_grid: float


@dataclass(frozen=True, slots=True)
class SwitchingResult:
    config: SwitchingConfig
    arrays: tuple[tuple[str, FloatArray], ...]
    summary: SwitchingSummary
    source: SourceReceipt
    native: RuntimeReceipt
    execution: ModelExecution
    model_sha256: str
    comparator_execution: ModelExecution
    comparator_sha256: str
    comparator_identity: str


def maximum_error(values: FloatArray) -> float:
    return max(abs(values.item(index)) for index in range(values.size))
