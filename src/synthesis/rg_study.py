"""Deterministic generator-RG benchmarks and a finite evolutionary application."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import ClassVar, Final

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .probability import FloatArray, ProbabilityError
from .renormalization import (
    heterogeneous_generator,
    moran_generator,
    product_generator,
    renormalize,
)

type JSONValue = (
    str | float | int | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


STATE_COUNTS: Final = (8, 4, 2)
"""Fine, first and second coarse state counts of the finite hierarchy."""

SECOND_STEP_RATIO: Final = 0.37
"""Second coarse step as a fraction of the first in the semigroup-defect probe."""


class RGConfig(BaseModel):
    """Bounded reproducible experiment inputs; time is in coarse units."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )
    fast_rates: tuple[float, float] = (3.0, 12.0)
    slow_rate: float = Field(default=0.2, gt=0, le=10)
    heterogeneity: float = Field(default=0.8, gt=0, lt=1)
    time_scale: float = Field(default=2.0, gt=0, le=100)
    times: tuple[float, ...] = (0.05, 0.2, 0.7, 1.5, 3.0)
    population_size: int = Field(default=12, ge=2, le=128)
    selection: float = Field(default=0.3, ge=-20, le=20)
    mutation_rate: float = Field(default=0.03, gt=0, lt=0.5)

    @model_validator(mode="after")
    def check_design(self) -> "RGConfig":
        """Require a genuine hierarchy and distinct held-out positive times."""
        if not self.slow_rate < self.fast_rates[0] < self.fast_rates[1] <= 100:
            raise ValueError("require slow_rate < fast_rates[0] < fast_rates[1] <= 100")
        if (
            not 2 <= len(self.times) <= 100
            or any(t <= 0 or t > 100 for t in self.times)
            or tuple(sorted(set(self.times))) != self.times
        ):
            raise ValueError(
                "times must be 2..100 increasing distinct values in (0,100]"
            )
        return self


@dataclass(frozen=True, slots=True)
class RGStudyResult:
    """Numeric plot inputs and directly serializable scientific diagnostics."""

    arrays: dict[str, FloatArray]
    summary: dict[str, JSONValue]


def load_rg_config(path: Path) -> RGConfig:
    """Read strict JSON config, with no fallback to defaults on failure."""
    return RGConfig.model_validate_json(path.read_text(encoding="utf-8"))


def run_rg_study(config: RGConfig) -> RGStudyResult:
    """Run independent-coordinate oracle, broken closure, and Moran reductions.

    Nothing is fitted at the prediction times. Generator slopes at zero determine
    reduced couplings; matrix exponentials at nonzero times test the closure.
    """
    times: FloatArray = np.array(config.times, dtype=np.float64)
    rates = (config.slow_rate, *config.fast_rates)
    fine = product_generator(rates)
    first = renormalize(
        fine, tuple(i // 2 for i in range(8)), time_scale=config.time_scale
    )
    second = renormalize(first.coarse, (0, 0, 1, 1), time_scale=config.time_scale)
    if (fine.shape[0], first.coarse.shape[0], second.coarse.shape[0]) != STATE_COUNTS:
        raise ValueError("The hierarchy does not match its declared state counts")
    direct = renormalize(
        fine, (0, 0, 0, 0, 1, 1, 1, 1), time_scale=config.time_scale**2
    )
    broken = renormalize(
        heterogeneous_generator(
            config.slow_rate, config.fast_rates[0], config.heterogeneity
        ),
        (0, 0, 1, 1),
        time_scale=config.time_scale,
    )
    population = moran_generator(
        config.population_size, config.selection, config.mutation_rate
    )
    labels = tuple(
        int(k > config.population_size // 2) for k in range(config.population_size + 1)
    )
    moran = renormalize(population, labels, time_scale=config.time_scale)
    arrays: dict[str, FloatArray] = {
        "times": times,
        "exact_error": np.array([direct.propagation_error(t) for t in config.times]),
        "nonlumpable_error": np.array(
            [broken.propagation_error(t) for t in config.times]
        ),
        "moran_error": np.array([moran.propagation_error(t) for t in config.times]),
        "moran_stationary_weighted_error": np.array(
            [
                moran.weighted_propagation_error(t, moran.stationary)
                for t in config.times
            ]
        ),
        "moran_field_weighted_error": np.array(
            [
                moran.weighted_propagation_error(t, moran.field_law())
                for t in config.times
            ]
        ),
        "nonlumpable_stationary_weighted_error": np.array(
            [
                broken.weighted_propagation_error(t, broken.stationary)
                for t in config.times
            ]
        ),
        "nonlumpable_field_weighted_error": np.array(
            [
                broken.weighted_propagation_error(t, broken.field_law())
                for t in config.times
            ]
        ),
        "nonlumpable_semigroup_defect": np.array(
            [broken.semigroup_defect(t, SECOND_STEP_RATIO * t) for t in config.times]
        ),
        "moran_error_bound": np.array(
            [moran.propagation_error_bound(t) for t in config.times]
        ),
        "nonlumpable_error_bound": np.array(
            [broken.propagation_error_bound(t) for t in config.times]
        ),
        "moran_semigroup_defect": np.array(
            [moran.semigroup_defect(t, SECOND_STEP_RATIO * t) for t in config.times]
        ),
        "memory_norm": np.array(
            [np.linalg.norm(broken.memory_kernel(t)) for t in config.times],
            dtype=np.float64,
        ),
        "fine_generator": fine,
        "level1_generator": first.coarse,
        "level2_generator": second.coarse,
        "nonlumpable_generator": broken.fine,
        "moran_generator": population,
        "moran_coarse_generator": moran.coarse,
        "moran_stationary": moran.stationary,
        "moran_counts": np.arange(config.population_size + 1, dtype=np.float64),
        "fine_eigenvalues": np.asarray(
            np.sort(np.linalg.eigvalsh(fine)), dtype=np.float64
        ),
        "level1_eigenvalues": np.asarray(
            np.sort(np.linalg.eigvalsh(first.coarse)), dtype=np.float64
        ),
        "level2_eigenvalues": np.asarray(
            np.sort(np.linalg.eigvalsh(second.coarse)), dtype=np.float64
        ),
    }
    worst_time = config.times[int(np.argmax(arrays["moran_error"]))]
    bound_slack = min(
        float(np.min(arrays[name + "_error_bound"] - arrays[name + "_error"]))
        for name in ("moran", "nonlumpable")
    )
    if bound_slack < -1e-12:
        raise ProbabilityError("Generator-defect bound fails on the evaluated grid")
    source_hashes: dict[str, JSONValue] = {
        name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("renormalization.py", "rg_study.py")
    }
    summary: dict[str, JSONValue] = {
        "config": config.model_dump(mode="json"),
        "method": "stationary-conditional CTMC generator RG; coarse time tau=t/a",
        "config_sha256": sha256(config.model_dump_json().encode()).hexdigest(),
        "source_sha256": source_hashes,
        "state_counts": list(STATE_COUNTS),
        "time_scales": [1.0, config.time_scale, config.time_scale**2],
        "exact_lumpability_residual": direct.lumpability_residual,
        "nonlumpable_lumpability_residual": broken.lumpability_residual,
        "moran_lumpability_residual": moran.lumpability_residual,
        "composition_generator_error": float(
            np.linalg.norm((second.coarse - direct.coarse).ravel(), ord=np.inf)
        ),
        "composition_lifting_error": float(
            np.linalg.norm(
                (first.lifting @ second.lifting - direct.lifting).ravel(), ord=np.inf
            )
        ),
        "composition_aggregation_error": float(
            np.linalg.norm(
                (second.aggregation @ first.aggregation - direct.aggregation).ravel(),
                ord=np.inf,
            )
        ),
        "exact_max_prediction_tv": float(np.max(arrays["exact_error"])),
        "nonlumpable_max_prediction_tv": float(np.max(arrays["nonlumpable_error"])),
        "moran_max_prediction_tv": float(np.max(arrays["moran_error"])),
        "moran_max_stationary_weighted_tv": float(
            np.max(arrays["moran_stationary_weighted_error"])
        ),
        "moran_max_field_weighted_tv": float(
            np.max(arrays["moran_field_weighted_error"])
        ),
        "nonlumpable_max_stationary_weighted_tv": float(
            np.max(arrays["nonlumpable_stationary_weighted_error"])
        ),
        "nonlumpable_max_field_weighted_tv": float(
            np.max(arrays["nonlumpable_field_weighted_error"])
        ),
        "moran_max_prediction_time": float(worst_time),
        "moran_max_prediction_start": moran.worst_start(worst_time),
        "moran_generator_defect_column_sum_norm": moran.generator_defect_norm,
        "moran_shortest_time_bound": arrays["moran_error_bound"].item(0),
        "moran_shortest_time_tv": arrays["moran_error"].item(0),
        "generator_defect_bound_minimum_slack": bound_slack,
        "nonlumpable_max_semigroup_defect": float(
            np.max(arrays["nonlumpable_semigroup_defect"])
        ),
        "moran_max_semigroup_defect": float(np.max(arrays["moran_semigroup_defect"])),
        "discarded_memory_at_zero_norm": float(np.linalg.norm(broken.memory_kernel(0))),
        "analytic_final_slow_eigenvalue": -2 * config.slow_rate * config.time_scale**2,
        "spectral_gap_fast_over_slow": config.fast_rates[0] / config.slow_rate,
        "interpretation": "Finite solvable dynamical RG analogue; not a reproduction of the paper's particular-partition construction. Moran binning is approximate, not exact evolutionary scale closure.",
    }
    for array in arrays.values():
        array.flags.writeable = False
    return RGStudyResult(arrays, summary)
