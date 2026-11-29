"""Synthetic biological interpretations with explicit quantitative-genetic bridges."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import JsonValue

from .active_inference import enumerate_episode
from .biological_config import (
    DEFAULT_CONFIG,
    ActiveInferenceConfig,
    BiologicalSettingsConfig,
    Finite,
    Fraction,
    LifeHistoryConfig,
    MicrobialConfig,
    PhenologyConfig,
    Positive,
    StrictConfig,
)
from .biological_forager import load_forager_model
from .evolutionary_information import selection_transmission_price
from .probability import FloatArray, ProbabilityError

__all__ = [
    "DEFAULT_CONFIG",
    "ActiveInferenceConfig",
    "BiologicalSettingsConfig",
    "BiologicalSettingsResult",
    "Finite",
    "Fraction",
    "LifeHistoryConfig",
    "MicrobialConfig",
    "PhenologyConfig",
    "Positive",
    "StrictConfig",
    "load_biological_settings",
    "run_biological_settings",
    "save_biological_settings",
]


@dataclass(frozen=True, slots=True)
class BiologicalSettingsResult:
    """Serializable numerical ledger and machine-readable arrays."""

    summary: dict[str, JsonValue]
    arrays: dict[str, FloatArray]


def load_biological_settings(path: Path = DEFAULT_CONFIG) -> BiologicalSettingsConfig:
    """Parse strict JSON, rejecting unsupported scientific inputs."""
    return BiologicalSettingsConfig.model_validate_json(path.read_text())


def _compute_biological_settings(
    config: BiologicalSettingsConfig,
) -> BiologicalSettingsResult:
    """Compute exact one-generation identities under the declared assumptions."""
    m, p, l, a = (
        config.microbial,
        config.phenology,
        config.life_history,
        config.active_inference,
    )
    f, (w1, w0) = m.frequency, m.fitness
    mean_w = f * w1 + (1 - f) * w0
    selected = f * w1 / mean_w
    mutated = selected * (1 - m.forward_mutation) + (1 - selected) * m.backward_mutation
    selection_delta = f * (1 - f) * (w1 - w0) / mean_w
    transmission = -m.forward_mutation * selected + m.backward_mutation * (1 - selected)
    g = p.heritability * p.phenotypic_variance
    denominator = p.phenotypic_variance + p.selection_width_squared
    displacement = p.optimum - p.mean
    if not np.isfinite(denominator) or not np.isfinite(displacement):
        raise ProbabilityError(
            "Gaussian selection intermediates exceed finite arithmetic"
        )
    beta = displacement / denominator
    differential = p.phenotypic_variance * beta
    response = g * beta
    genetic, environmental = (
        np.asarray(l.genetic_covariance),
        np.asarray(l.environmental_covariance),
    )
    phenotypic = genetic + environmental
    gradient = np.asarray(l.beta)
    lande = genetic @ gradient
    forager = load_forager_model(a.model)
    model = forager.model
    laws = [
        enumerate_episode(
            model,
            a.world_A,
            a.world_B,
            a.world_prior,
            a.reproduction,
            a.action_cost,
            precision,
        )
        for precision in a.precisions
    ]
    fitness = np.array([law.probabilities @ np.exp(law.log_offspring) for law in laws])
    log_growth = np.array([law.probabilities @ law.log_offspring for law in laws])
    frequencies, traits = np.asarray(a.frequencies), np.asarray(a.precisions)
    mean_fitness = float(frequencies @ fitness)
    offspring_frequencies = frequencies * fitness / mean_fitness
    trait_mean = float(frequencies @ traits)
    price = float(frequencies @ ((traits - trait_mean) * fitness) / mean_fitness)
    kernel: FloatArray = (
        np.eye(traits.size)
        if a.counterfactual_transmission is None
        else np.asarray(a.counterfactual_transmission)
    )
    transmitted = kernel @ offspring_frequencies
    partition = selection_transmission_price(
        frequencies, fitness, traits, traits, kernel
    )
    total_response = float(transmitted @ traits) - trait_mean
    trajectory: FloatArray = np.empty(m.generations + 1)
    selection_only: FloatArray = np.empty_like(trajectory)
    neutral: FloatArray = np.empty_like(trajectory)
    trajectory[0] = selection_only[0] = neutral[0] = f
    for generation in range(m.generations):
        current = trajectory.item(generation)
        selected_current = current * w1 / (current * w1 + (1 - current) * w0)
        trajectory[generation + 1] = (
            1 - m.forward_mutation
        ) * selected_current + m.backward_mutation * (1 - selected_current)
        current_selection = selection_only.item(generation)
        selection_only[generation + 1] = (
            current_selection
            * w1
            / (current_selection * w1 + (1 - current_selection) * w0)
        )
        neutral[generation + 1] = (1 - m.forward_mutation) * neutral[
            generation
        ] + m.backward_mutation * (1 - neutral[generation])
    arrays = {
        "microbial_generation": np.arange(m.generations + 1, dtype=np.float64),
        "microbial_trajectory": trajectory,
        "microbial_selection_only_trajectory": selection_only,
        "microbial_neutral_trajectory": neutral,
        "microbial_frequencies": np.array([f, selected, mutated]),
        "phenology_means": np.array([p.mean, p.mean + differential, p.mean + response]),
        "genetic_covariance": genetic,
        "environmental_covariance": environmental,
        "phenotypic_covariance": phenotypic,
        "lande_response": lande,
        "diagonal_G_response": np.diag(genetic) * gradient,
        "phenotypic_selection_differential": phenotypic @ gradient,
        "precision_traits": traits,
        "initial_frequencies": frequencies,
        "offspring_frequencies": offspring_frequencies,
        "counterfactual_offspring_frequencies": transmitted,
        "arithmetic_fitness": fitness,
        "expected_log_growth": log_growth,
    }
    summary: dict[str, JsonValue] = {
        "synthetic": True,
        "config": config.model_dump(mode="json"),
        "forager_model": forager.summary(),
        "microbial": {
            "generations": m.generations,
            "terminal_frequency": trajectory.item(-1),
            "selection_only_terminal_frequency": selection_only.item(-1),
            "neutral_terminal_frequency": neutral.item(-1),
            "mean_fitness": mean_w,
            "selection_delta": selection_delta,
            "transmission_delta": transmission,
            "total_delta": mutated - f,
            "price_residual": mutated - f - selection_delta - transmission,
        },
        "phenology": {
            "additive_variance": g,
            "beta": beta,
            "selection_differential": differential,
            "breeder_response": p.heritability * differential,
            "robertson_price_response": response,
            "offspring_mean": p.mean + response,
            "naive_local_gradient_response": g
            * (p.optimum - p.mean)
            / p.selection_width_squared,
        },
        "life_history": {
            "response": lande.tolist(),
            "offspring_mean": (np.asarray(l.mean) + lande).tolist(),
            "diagonal_control_response": (np.diag(genetic) * gradient).tolist(),
        },
        "active_inference": {
            "mean_fitness": mean_fitness,
            "initial_trait_mean": trait_mean,
            "offspring_trait_mean": float(offspring_frequencies @ traits),
            "price_selection_response": price,
            "transmission_response": 0.0,
            "price_residual": float(offspring_frequencies @ traits)
            - trait_mean
            - price,
            "counterfactual_transmission_response": partition.transmission,
            "counterfactual_total_response": total_response,
            "counterfactual_price_residual": total_response
            - price
            - partition.transmission,
        },
        "assumptions": [
            "Haploid microbial alleles transmit after selection; fitness and mutation rates stay fixed across generations.",
            "Phenology: independent normal additive and environmental values, unbiased inheritance.",
            "Life history: multivariate normal additive/environmental values; exponential fitness exp(beta dot z).",
            "The forager's A, B, C and D are extracted from the authored GNN file named in the configuration; the world cue process, reproduction table and action cost are separate bridge declarations.",
            "The baseline copies precision clonally. The counterfactual applies a separate descendant-by-ancestor transmission kernel to the same reproductive weights.",
            "Finite Price selection uses arithmetic mean offspring, not expected log growth.",
            "No empirical validation or identity between free energy and fitness is asserted.",
        ],
    }
    for array in arrays.values():
        array.setflags(write=False)
    return BiologicalSettingsResult(summary, arrays)


def _require_finite_summary(value: JsonValue) -> None:
    """Reject nonfinite computed scalars before returning a scientific result."""
    if isinstance(value, float) and not np.isfinite(value):
        raise ProbabilityError("computed biological summary contains nonfinite values")
    if isinstance(value, dict):
        for item in value.values():
            _require_finite_summary(item)
    if isinstance(value, list):
        for item in value:
            _require_finite_summary(item)


def run_biological_settings(
    config: BiologicalSettingsConfig,
) -> BiologicalSettingsResult:
    """Compute finite results or explicitly reject arithmetic overflow and invalid operations."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _compute_biological_settings(config)
    except (FloatingPointError, OverflowError, ZeroDivisionError) as error:
        raise ProbabilityError(
            f"biological computation exceeds finite arithmetic: {error}"
        ) from error
    for name, array in result.arrays.items():
        if not np.isfinite(array).all():
            raise ProbabilityError(
                f"computed biological array {name} contains nonfinite values"
            )
    _require_finite_summary(result.summary)
    return result


def save_biological_settings(
    result: BiologicalSettingsResult, output_dir: Path
) -> tuple[Path, Path]:
    """Write the numerical ledger and arrays; refuse nonfinite JSON values."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ledger, arrays = (
        output_dir / "biological_settings.json",
        output_dir / "biological_settings.npz",
    )
    _ = ledger.write_text(json.dumps(result.summary, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(arrays, allow_pickle=False, **result.arrays)
    return ledger, arrays
