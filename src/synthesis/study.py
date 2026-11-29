"""One validated source for every experimental setting used in the manuscript."""

from pathlib import Path
from typing import ClassVar, Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .probability import FloatArray, ProbabilityError, probability

DEFAULT_CONFIG: Final = Path(__file__).resolve().parents[2] / "config/experiment.json"
TYPE_LABELS: Final = ("matched", "uninformative", "reversed")


class StudyConfig(BaseModel):
    """Strict finite-study contract; unknown keys and invalid dimensions fail."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        frozen=True, extra="forbid", strict=True
    )
    seed: int = Field(ge=0)
    generations: int = Field(ge=1, le=1000)
    replicates: int = Field(ge=2, le=10000)
    population_size: int = Field(ge=1)
    precision: float = Field(ge=0, allow_inf_nan=False)
    mutation_rate: float = Field(ge=0, le=1, allow_inf_nan=False)
    initial_frequencies: tuple[float, float, float]
    world_prior: tuple[float, float]
    reproduction: tuple[tuple[float, float], tuple[float, float]]
    action_cost: tuple[float, float]
    cost_max: float = Field(ge=0, allow_inf_nan=False)
    cost_points: int = Field(ge=2, le=1000)
    confidence: float = Field(gt=0, lt=1, allow_inf_nan=False)
    bootstrap_draws: int = Field(ge=200, le=100000)
    mutation_grid: tuple[float, ...] = Field(min_length=2)
    population_grid: tuple[int, ...] = Field(min_length=2)
    reliability_points: int = Field(ge=2, le=1000)
    planning_horizons: tuple[int, ...] = Field(min_length=1)
    planning_discount: float = Field(ge=0, le=1, allow_inf_nan=False)
    planning_observation: int = Field(ge=0, le=1)
    learning_observations: int = Field(ge=1, le=10000)
    dirichlet_concentration: float = Field(gt=0, allow_inf_nan=False)
    belief_points: int = Field(default=11, ge=2, le=1000)
    bridge_tilt_max: float = Field(default=2.0, gt=0, le=20, allow_inf_nan=False)
    bridge_tilt_points: int = Field(default=21, ge=3, le=1000)
    exact_population_size: int = Field(default=6, ge=1, le=30)
    exact_initial_counts: tuple[int, int, int] = (2, 2, 2)
    exact_generations: int = Field(default=8, ge=1, le=50)
    exact_replicates: int = Field(default=4096, ge=64, le=10000)

    @model_validator(mode="after")
    def validate_scientific_contract(self) -> Self:
        _ = probability(self.initial_frequencies)
        _ = probability(self.world_prior)
        reproduction = np.asarray(self.reproduction)
        if not np.all(np.isfinite(reproduction)) or np.any(reproduction <= 0):
            raise ProbabilityError("offspring factors must be finite and positive")
        if not np.all(np.isfinite(self.action_cost)):
            raise ProbabilityError("costs must be finite")
        if any(not np.isfinite(x) or not 0 <= x <= 1 for x in self.mutation_grid):
            raise ProbabilityError("mutation grid must lie in [0,1]")
        if any(n < 1 for n in self.population_grid):
            raise ProbabilityError("population grid must contain positive sizes")
        if any(not 1 <= h <= 4 for h in self.planning_horizons):
            raise ProbabilityError("planning horizons must lie in [1,4]")
        if (
            any(n < 0 for n in self.exact_initial_counts)
            or sum(self.exact_initial_counts) != self.exact_population_size
        ):
            raise ProbabilityError(
                "exact initial counts must be nonnegative and sum to exact population size"
            )
        return self

    def mutation_kernel(self, rate: float | None = None) -> FloatArray:
        """Symmetric transmission: configured total off-diagonal mutation mass."""
        value = self.mutation_rate if rate is None else rate
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ProbabilityError("mutation rate must lie in [0,1]")
        size = len(self.initial_frequencies)
        kernel: FloatArray = np.full((size, size), value / (size - 1))
        np.fill_diagonal(kernel, 1 - value)
        return kernel


def load_study(path: Path = DEFAULT_CONFIG) -> StudyConfig:
    return StudyConfig.model_validate_json(path.read_text())
