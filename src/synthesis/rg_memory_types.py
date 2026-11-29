"""Typed retained finite-RG numerical diagnostics and configuration identity."""

from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, JsonValue

from .probability import FloatArray
from .rg_memory_design import RGMemoryConfig
from .rg_study import RGConfig


class RGCaseSummary(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    case: str
    fine_states: int
    coarse_states: int
    projection_error: float
    strong_closure_defect: float
    lift_invariance_defect: float
    memory_at_zero: float
    forcing_at_zero: float
    lifted_forcing_error: float
    quadrature_identity_error: float
    quadrature_refinement_error: float
    volterra_coarse_tv: float
    volterra_refined_tv: float
    omitted_forcing_tv: float
    markov_tv: float
    resolvent_error: float
    initial_resolvent_error: float
    resolvent_markov_gap: float


@dataclass(frozen=True, slots=True)
class RGMemoryResult:
    rg_config: RGConfig
    memory_config: RGMemoryConfig
    arrays: tuple[tuple[str, FloatArray], ...]
    cases: tuple[RGCaseSummary, ...]
    checks: tuple[tuple[str, float], ...]
    filter_model: dict[str, JsonValue]
