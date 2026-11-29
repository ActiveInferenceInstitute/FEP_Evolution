"""Bounded synthetic two-individual demographic and shared-resource design."""

from pathlib import Path
from typing import ClassVar, Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .probability import ProbabilityError

DEFAULT_ECOSYSTEM: Final = Path(__file__).resolve().parents[2] / "config/ecosystem.json"


class EcosystemConfig(BaseModel):
    """Fixed positive offspring law, two inherited controller types, and a bounded run."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    seed: int = Field(default=62011, ge=0)
    generations: int = Field(default=12, ge=1, le=32)
    replicates: int = Field(default=64, ge=2, le=4096)
    initial_resource: int = Field(default=1, ge=0, le=1)
    initial_type1_count: int = Field(default=1, ge=0, le=2)
    precision: tuple[float, float] = (0.0, 6.0)
    abundance_probability: tuple[
        tuple[float, float, float], tuple[float, float, float]
    ] = ((0.10, 0.45, 0.80), (0.25, 0.60, 0.95))
    reproduction: tuple[tuple[float, float], tuple[float, float]] = (
        (0.90, 0.75),
        (1.60, 1.15),
    )
    action_cost: tuple[float, float] = (0.0, 0.04)

    @model_validator(mode="after")
    def _finite_design(self) -> Self:
        values = np.array(self.abundance_probability)
        if np.any(values < 0) or np.any(values > 1):
            raise ProbabilityError("ecosystem resource probabilities must lie in [0,1]")
        if min(self.precision) < 0 or max(self.precision) > 64:
            raise ProbabilityError("ecosystem precision must lie in [0,64]")
        reproduction = np.asarray(self.reproduction)
        if (
            np.any(reproduction < 1e-6)
            or np.any(reproduction > 1e6)
            or max(self.action_cost) > 16
            or min(self.action_cost) < 0
        ):
            raise ProbabilityError(
                "ecosystem offspring must lie in [1e-6,1e6] and costs in [0,16]"
            )
        return self


def load_ecosystem_config(path: Path = DEFAULT_ECOSYSTEM) -> EcosystemConfig:
    """Load the declared design; malformed or unavailable inputs have no fallback."""
    return EcosystemConfig.model_validate_json(path.read_bytes())
