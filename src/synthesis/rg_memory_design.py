"""Bounded quadrature controls and four distinct closure classes."""

from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .probability import FloatArray, ProbabilityError
from .renormalization import (
    GeneratorRG,
    generator,
    heterogeneous_generator,
    moran_generator,
    product_generator,
    renormalize,
)
from .rg_study import RGConfig


class RGMemoryConfig(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid", allow_inf_nan=False
    )
    intervals: int = Field(default=96, ge=16, le=256)
    quadrature_order: int = Field(default=64, ge=8, le=128)
    laplace_parameters: tuple[float, ...] = (0.2, 1.0, 5.0)
    max_fine_states: int = Field(default=32, ge=4, le=64)
    max_time: float = Field(default=8.0, gt=0, le=16)
    rate_time_bound: float = Field(default=256.0, ge=16, le=512)
    initial_slip_epsilon: float = Field(default=0.25, gt=0, lt=1)

    def checked_parameters(self) -> tuple[float, ...]:
        values = self.laplace_parameters
        if (
            not 1 <= len(values) <= 8
            or any(not 1e-4 <= value <= 1e4 for value in values)
            or len(set(values)) != len(values)
        ):
            raise ProbabilityError(
                "Laplace grid needs unique bounded positive parameters"
            )
        return values


def load_rg_memory_config(path: Path) -> RGMemoryConfig:
    config = RGMemoryConfig.model_validate_json(path.read_bytes())
    _ = config.checked_parameters()
    return config


SLIP_RESOLVED: Final = (1, 1, -1, -1)
"""Resolved perturbation direction of the initial-slip generator."""
SLIP_UNRESOLVED: Final = (1, -1, 0, 0)
"""Unresolved perturbation direction of the initial-slip generator."""


def initial_slip_generator(epsilon: float) -> FloatArray:
    """Lift invariant but not strongly lumpable: memory zero, initial forcing nonzero."""
    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ProbabilityError("initial-slip perturbation must lie in (0,1)")
    u: FloatArray = np.array(SLIP_RESOLVED, dtype=np.float64)
    v: FloatArray = np.array(SLIP_UNRESOLVED, dtype=np.float64)
    return generator(np.ones((4, 4)) - 4 * np.eye(4) + epsilon * np.outer(u, v))


def memory_cases(
    config: RGConfig, settings: RGMemoryConfig
) -> tuple[tuple[str, GeneratorRG], ...]:
    labels = (0, 0, 1, 1)
    moran = moran_generator(
        config.population_size, config.selection, config.mutation_rate
    )
    return (
        (
            "exact",
            renormalize(
                product_generator((config.slow_rate, config.fast_rates[0])),
                labels,
                time_scale=config.time_scale,
            ),
        ),
        (
            "heterogeneous",
            renormalize(
                heterogeneous_generator(
                    config.slow_rate, config.fast_rates[0], config.heterogeneity
                ),
                labels,
                time_scale=config.time_scale,
            ),
        ),
        (
            "initial_slip",
            renormalize(
                initial_slip_generator(settings.initial_slip_epsilon),
                labels,
                time_scale=config.time_scale,
            ),
        ),
        (
            "moran",
            renormalize(
                moran,
                tuple(
                    int(k > config.population_size // 2)
                    for k in range(config.population_size + 1)
                ),
                time_scale=config.time_scale,
            ),
        ),
    )


def configuration_sha256(config: RGConfig, settings: RGMemoryConfig) -> str:
    return sha256(
        (config.model_dump_json() + "\n" + settings.model_dump_json()).encode()
    ).hexdigest()
