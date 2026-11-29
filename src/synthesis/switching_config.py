"""Finite shared-environment phenotype growth design, separate from GNN utility."""

from pathlib import Path
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SwitchingConfig(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    seed: int = Field(default=62019, ge=0)
    horizon: int = Field(default=8, ge=2, le=10)
    replicates: int = Field(default=512, ge=2, le=4096)
    persistence: tuple[float, ...] = (0.2, 0.5, 0.9)
    world_reliability: tuple[float, ...] = (0.5, 0.7, 0.9)
    switch_cost: tuple[float, ...] = (0.0, 0.25)
    precision: tuple[float, ...] = (0.0, 2.0, 8.0)
    blind_switch: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0)
    match_offspring: float = Field(default=1.8, gt=0, le=8)
    mismatch_offspring: float = Field(default=0.4, gt=0, le=8)

    @model_validator(mode="after")
    def _bounded_grid(self) -> Self:
        for values, low, high in (
            (self.persistence, 0.0, 1.0),
            (self.world_reliability, 0.5, 1.0),
            (self.switch_cost, 0.0, 2.0),
            (self.precision, 0.0, 32.0),
            (self.blind_switch, 0.0, 1.0),
        ):
            if not values or len(values) > 8 or len(set(values)) != len(values):
                raise ValueError("switching grids must be nonempty, unique and bounded")
            if any(not low <= value <= high for value in values):
                raise ValueError("switching grid value outside declared domain")
        if 0.0 not in self.precision or 0.0 not in self.switch_cost:
            raise ValueError("zero precision and zero cost are required controls")
        if 0.5 not in self.world_reliability or 0.5 not in self.blind_switch:
            raise ValueError(
                "uninformative cues and fair switching are required controls"
            )
        if self.match_offspring <= self.mismatch_offspring:
            raise ValueError(
                "the declared matched phenotype must have greater offspring"
            )
        if (
            len(self.persistence) * len(self.world_reliability) * len(self.switch_cost)
            > 96
        ):
            raise ValueError("switching regime grid exceeds the bounded study")
        return self


def load_switching_config(path: Path) -> SwitchingConfig:
    return SwitchingConfig.model_validate_json(path.read_bytes())
