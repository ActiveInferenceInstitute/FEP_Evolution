"""Strict scientific configuration contracts for synthetic biological settings."""

from pathlib import Path
from typing import Annotated, ClassVar, Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .probability import FloatArray, ProbabilityError, probability, stochastic

Finite = Annotated[float, Field(allow_inf_nan=False)]
Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
DEFAULT_CONFIG: Final = (
    Path(__file__).resolve().parents[2] / "config/biological_settings.json"
)


class StrictConfig(BaseModel):
    """Immutable admission boundary for synthetic settings."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    context: str
    units: str


class MicrobialConfig(StrictConfig):
    """Haploid allele carriers, selection followed by bidirectional mutation."""

    generations: int = Field(default=30, ge=1, le=10000)
    frequency: Fraction
    fitness: tuple[Positive, Positive]
    forward_mutation: Fraction
    backward_mutation: Fraction


class PhenologyConfig(StrictConfig):
    """Normal additive breeding value plus independent normal environment."""

    mean: Finite
    optimum: Finite
    phenotypic_variance: Positive
    heritability: Fraction
    selection_width_squared: Positive


class LifeHistoryConfig(StrictConfig):
    """Multivariate additive traits under exponential directional selection."""

    traits: tuple[str, ...] = Field(min_length=2)
    mean: tuple[Finite, ...]
    genetic_covariance: tuple[tuple[Finite, ...], ...]
    environmental_covariance: tuple[tuple[Finite, ...], ...]
    beta: tuple[Finite, ...]

    @model_validator(mode="after")
    def covariance_contract(self) -> Self:
        n = len(self.traits)
        if len(self.mean) != n or len(self.beta) != n:
            raise ProbabilityError("trait, mean and beta dimensions must agree")
        for matrix in (self.genetic_covariance, self.environmental_covariance):
            a = np.asarray(matrix)
            if a.shape != (n, n) or not np.allclose(a, a.T, atol=1e-12, rtol=0):
                raise ProbabilityError("covariance must be square and symmetric")
            if np.linalg.eigvalsh(a).min() < -1e-12:
                raise ProbabilityError("covariance must be positive semidefinite")
        return self


class ActiveInferenceConfig(StrictConfig):
    """Clonal precision alleles with externally specified lifetime reproduction.

    The agent's A, B, C and D live only in the authored GNN file named by
    ``model``; this section declares the world, bridge and carrier values.
    """

    model: Annotated[str, Field(pattern=r"^[A-Za-z0-9_]+\.md$")]
    precisions: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...]
    frequencies: tuple[Fraction, ...]
    world_A: tuple[tuple[Finite, ...], ...]
    world_B: tuple[tuple[tuple[Finite, ...], ...], ...]
    world_prior: tuple[Fraction, ...]
    reproduction: tuple[tuple[Positive, ...], ...]
    action_cost: tuple[Annotated[float, Field(ge=0, le=100, allow_inf_nan=False)], ...]
    counterfactual_transmission: tuple[tuple[Fraction, ...], ...] | None = None

    @model_validator(mode="after")
    def carrier_contract(self) -> Self:
        _ = probability(self.frequencies)
        if len(self.precisions) != len(self.frequencies) or len(self.precisions) < 2:
            raise ProbabilityError(
                "at least two precision carriers with matching frequencies required"
            )
        if self.counterfactual_transmission is not None:
            kernel = stochastic(
                self.counterfactual_transmission, name="precision transmission"
            )
            if kernel.shape != (len(self.precisions), len(self.precisions)):
                raise ProbabilityError("precision transmission must match the carrier")
        a_world = stochastic(self.world_A, name="world A")
        p_world = probability(self.world_prior, name="world prior")
        b_world: FloatArray = np.asarray(self.world_B, dtype=np.float64)
        r: FloatArray = np.asarray(self.reproduction, dtype=np.float64)
        costs: FloatArray = np.asarray(self.action_cost, dtype=np.float64)
        if (
            b_world.ndim != 3
            or b_world.shape[:2] != (p_world.size, p_world.size)
            or a_world.shape[1] != p_world.size
            or r.shape != (p_world.size, b_world.shape[2])
            or costs.shape != (b_world.shape[2],)
        ):
            raise ProbabilityError("world, reproduction and cost dimensions disagree")
        for action in range(b_world.shape[2]):
            _ = stochastic(b_world[:, :, action], name="world B")
        return self


class BiologicalSettingsConfig(BaseModel):
    """All configuration values are synthetic, not estimated biological parameters."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    microbial: MicrobialConfig
    phenology: PhenologyConfig
    life_history: LifeHistoryConfig
    active_inference: ActiveInferenceConfig
