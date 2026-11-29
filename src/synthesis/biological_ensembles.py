"""Replicated finite populations and native GNN ecological sensitivity studies."""

import json
from itertools import pairwise
from math import sqrt
from pathlib import Path
from typing import Annotated, ClassVar, Final, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from scipy.special import softmax

from .active_inference import enumerate_episode
from .biological_config import BiologicalSettingsConfig, Fraction
from .biological_forager import ForagerModel, load_forager_model
from .biological_settings import BiologicalSettingsResult
from .probability import FloatArray, ProbabilityError
from .sampling import categorical_indices

DEFAULT_ENSEMBLES: Final = (
    Path(__file__).resolve().parents[2] / "config/biological_ensembles.json"
)


class EnsembleConfig(BaseModel):
    """Explicit sampling units, independent replicate count and ecological grid."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, frozen=True, extra="forbid"
    )
    seed: int = Field(default=20261016, ge=0)
    replicates: int = Field(default=512, ge=2, le=20000)
    trait_population: int = Field(default=4096, ge=2, le=100000)
    microbial_population: int = Field(default=1000, ge=2, le=100000)
    forager_population: int = Field(default=1000, ge=2, le=100000)
    generations: int = Field(default=60, ge=1, le=1000)
    coverage: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)] = 0.95
    cue_strengths: tuple[Fraction, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    additional_costs: tuple[
        Annotated[float, Field(ge=0, le=10, allow_inf_nan=False)], ...
    ] = (0.0, 0.1, 0.2)

    @model_validator(mode="after")
    def bounded_design(self) -> Self:
        for grid in (self.cue_strengths, self.additional_costs):
            if (
                not grid
                or len(grid) > 25
                or any(right <= left for left, right in pairwise(grid))
            ):
                raise ProbabilityError(
                    "ecological grids must be nonempty, strictly increasing and bounded at 25"
                )
        if (
            self.replicates * self.trait_population > 50_000_000
            or self.replicates * (self.generations + 1) > 2_000_000
        ):
            raise ProbabilityError(
                "biological ensemble allocation exceeds declared bounds"
            )
        return self


def load_ensemble_config(path: Path = DEFAULT_ENSEMBLES) -> EnsembleConfig:
    return EnsembleConfig.model_validate_json(path.read_text())


def _microbial_samples(
    biology: BiologicalSettingsConfig, cfg: EnsembleConfig, seed: np.random.SeedSequence
) -> dict[str, FloatArray]:
    m = biology.microbial
    initial = round(cfg.microbial_population * m.frequency) / cfg.microbial_population
    samples: FloatArray = np.empty((3, cfg.replicates, cfg.generations + 1))
    reference: FloatArray = np.empty((3, cfg.generations + 1))
    samples[:, :, 0] = initial
    reference[:, 0] = initial
    for arm, stream in enumerate(seed.spawn(3)):
        rng = np.random.default_rng(stream)
        for generation in range(cfg.generations):
            current = samples[arm, :, generation]
            target = float(reference.item(arm, generation))
            if arm != 2:
                current = (
                    current
                    * m.fitness[0]
                    / (current * m.fitness[0] + (1 - current) * m.fitness[1])
                )
                target = (
                    target
                    * m.fitness[0]
                    / (target * m.fitness[0] + (1 - target) * m.fitness[1])
                )
            if arm != 1:
                current = (
                    current * (1 - m.forward_mutation)
                    + (1 - current) * m.backward_mutation
                )
                target = (
                    target * (1 - m.forward_mutation)
                    + (1 - target) * m.backward_mutation
                )
            samples[arm, :, generation + 1] = (
                rng.binomial(cfg.microbial_population, current)
                / cfg.microbial_population
            )
            reference[arm, generation + 1] = target
    return {"microbial_samples": samples, "microbial_reference": reference}


def _quantitative_samples(
    biology: BiologicalSettingsConfig, cfg: EnsembleConfig, seed: np.random.SeedSequence
) -> dict[str, FloatArray]:
    p, life = biology.phenology, biology.life_history
    dimension = len(life.traits)
    if dimension > 8:
        raise ProbabilityError("quantitative ensembles support at most eight traits")
    phenology: FloatArray = np.empty(cfg.replicates)
    flower_effective: FloatArray = np.empty(cfg.replicates)
    trait_effective: FloatArray = np.empty((2, cfg.replicates))
    stages: FloatArray = np.empty((3, cfg.trait_population))
    responses: FloatArray = np.empty((2, cfg.replicates, dimension))
    populations: FloatArray = np.empty((2, cfg.trait_population, dimension))
    g: FloatArray = np.asarray(life.genetic_covariance)
    e: FloatArray = np.asarray(life.environmental_covariance)
    roots: list[FloatArray] = []
    for covariance in (g, np.diag(np.diag(g)), e):
        eigenvalues, vectors = np.linalg.eigh(covariance)
        roots.append(vectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0))))
    flower_stream, trait_stream = seed.spawn(2)
    flower_rng, trait_rng = (
        np.random.default_rng(flower_stream),
        np.random.default_rng(trait_stream),
    )
    for replicate in range(cfg.replicates):
        breeding: FloatArray = flower_rng.normal(
            p.mean,
            sqrt(p.heritability * p.phenotypic_variance),
            cfg.trait_population,
        )
        parent: FloatArray = breeding + flower_rng.normal(
            0,
            sqrt((1 - p.heritability) * p.phenotypic_variance),
            cfg.trait_population,
        )
        scores = np.asarray(
            -0.5 * ((parent - p.optimum) / p.selection_width_squared**0.5) ** 2,
            dtype=np.float64,
        )
        weights = np.asarray(softmax(scores), dtype=np.float64)
        flower_effective[replicate] = 1 / np.sum(weights**2)
        chosen = flower_rng.choice(
            cfg.trait_population, size=cfg.trait_population, p=weights
        )
        offspring: FloatArray = breeding[chosen] + flower_rng.normal(
            0,
            sqrt((1 - p.heritability) * p.phenotypic_variance),
            cfg.trait_population,
        )
        phenology[replicate] = offspring.mean() - parent.mean()
        if replicate == 0:
            stages[:] = np.stack((parent, parent[chosen], offspring))
        z: FloatArray = trait_rng.normal(size=(cfg.trait_population, dimension))
        environmental: FloatArray = trait_rng.normal(size=z.shape) @ roots[2].T
        new_environment: FloatArray = trait_rng.normal(size=z.shape) @ roots[2].T
        uniforms = trait_rng.random(cfg.trait_population)
        for arm in range(2):
            a: FloatArray = np.asarray(life.mean) + z @ roots[arm].T
            phenotype: FloatArray = a + environmental
            probabilities: FloatArray = softmax(phenotype @ np.asarray(life.beta))
            trait_effective[arm, replicate] = 1 / np.sum(probabilities**2)
            selected = categorical_indices(probabilities, uniforms)
            offspring_traits: FloatArray = a[selected] + new_environment
            responses[arm, replicate] = offspring_traits.mean(axis=0) - phenotype.mean(
                axis=0
            )
            if replicate == 0 and arm == 0:
                populations[:] = np.stack((a, a[selected]))
    return {
        "phenology_responses": phenology,
        "phenology_individuals": stages,
        "life_history_responses": responses,
        "life_history_breeding_values": populations,
        "life_history_paired_difference": responses[0] - responses[1],
        "phenology_effective_parents": flower_effective,
        "life_history_effective_parents": trait_effective,
    }


def _forager_study(
    biology: BiologicalSettingsConfig,
    cfg: EnsembleConfig,
    seed: np.random.SeedSequence,
    forager: ForagerModel,
) -> dict[str, FloatArray]:
    a = biology.active_inference
    if len(a.precisions) > 16:
        raise ProbabilityError("at most sixteen inherited precision carriers supported")
    if any(right <= left for left, right in pairwise(a.precisions)):
        raise ProbabilityError(
            "precision carriers must be strictly increasing for ecological contrasts"
        )
    fitness: FloatArray = np.empty(
        (len(cfg.additional_costs), len(cfg.cue_strengths), len(a.precisions))
    )
    for cue_index, strength in enumerate(cfg.cue_strengths):
        world = strength * np.asarray(a.world_A) + (1 - strength) / len(a.world_A)
        model = forager.with_cue_strength(strength)
        for carrier, precision in enumerate(a.precisions):
            law = enumerate_episode(
                model,
                world,
                a.world_B,
                a.world_prior,
                a.reproduction,
                a.action_cost,
                precision,
            )
            # Changing a realized reproductive cost holds cue-conditioned behavior fixed.
            actions = law.actions
            for cost_index, cost in enumerate(cfg.additional_costs):
                adjusted = np.asarray(
                    law.log_offspring - cost * (actions == model.B.shape[2] - 1),
                    dtype=np.float64,
                )
                fitness[cost_index, cue_index, carrier] = law.probabilities @ np.exp(
                    adjusted
                )
    baseline_model = forager.model
    baseline_fitness: FloatArray = np.empty(len(a.precisions))
    for carrier, precision in enumerate(a.precisions):
        law = enumerate_episode(
            baseline_model,
            a.world_A,
            a.world_B,
            a.world_prior,
            a.reproduction,
            a.action_cost,
            precision,
        )
        baseline_fitness[carrier] = law.probabilities @ np.exp(law.log_offspring)
    rng = np.random.default_rng(seed)
    samples: FloatArray = np.empty(
        (cfg.replicates, cfg.generations + 1, len(a.precisions))
    )
    samples[:, 0] = (
        rng.multinomial(cfg.forager_population, a.frequencies, size=cfg.replicates)
        / cfg.forager_population
    )
    reference: FloatArray = np.empty((cfg.generations + 1, len(a.precisions)))
    reference[0] = a.frequencies
    for generation in range(cfg.generations):
        weights: FloatArray = samples[:, generation] * baseline_fitness
        probabilities = np.asarray(
            weights / weights.sum(axis=1, keepdims=True), dtype=np.float64
        )
        samples[:, generation + 1] = (
            rng.multinomial(cfg.forager_population, probabilities)
            / cfg.forager_population
        )
        target = np.asarray(reference[generation] * baseline_fitness, dtype=np.float64)
        reference[generation + 1] = target / target.sum()
    return {
        "forager_fitness_surface": fitness,
        "forager_samples": samples,
        "forager_reference": reference,
        "forager_baseline_fitness": baseline_fitness,
    }


def run_biological_ensembles(
    biology: BiologicalSettingsConfig, cfg: EnsembleConfig
) -> BiologicalSettingsResult:
    """Simulate independent populations, retaining sampling units and exact comparators."""
    streams = np.random.SeedSequence(cfg.seed).spawn(3)
    forager = load_forager_model(biology.active_inference.model)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            arrays = {
                **_microbial_samples(biology, cfg, streams[0]),
                **_quantitative_samples(biology, cfg, streams[1]),
                **_forager_study(biology, cfg, streams[2], forager),
            }
    except (FloatingPointError, OverflowError) as error:
        raise ProbabilityError(
            f"nonfinite biological ensemble computation: {error}"
        ) from error
    summaries: dict[str, JsonValue] = {}
    for key, axis in (
        ("phenology_responses", 0),
        ("life_history_responses", 1),
        ("life_history_paired_difference", 0),
    ):
        values = arrays[key]
        summaries[key] = {
            "mean": np.asarray(np.mean(values, axis=axis), dtype=np.float64).tolist(),
            "mcse": np.asarray(
                np.std(values, axis=axis, ddof=1) / cfg.replicates**0.5,
                dtype=np.float64,
            ).tolist(),
        }
    for key, values in (
        ("microbial_endpoint", arrays["microbial_samples"][:, :, -1]),
        ("forager_endpoint", arrays["forager_samples"][:, -1].T),
    ):
        summaries[key] = {
            "mean": np.asarray(values.mean(axis=1), dtype=np.float64).tolist(),
            "mcse": np.asarray(
                values.std(axis=1, ddof=1) / cfg.replicates**0.5, dtype=np.float64
            ).tolist(),
        }
    summaries["effective_parent_counts"] = {
        "phenology_minimum": np.min(arrays["phenology_effective_parents"]).item(),
        "phenology_median": np.median(arrays["phenology_effective_parents"]).item(),
        "life_history_minimum": np.min(arrays["life_history_effective_parents"]).item(),
        "life_history_median": np.median(
            arrays["life_history_effective_parents"]
        ).item(),
    }
    summary: dict[str, JsonValue] = {
        "synthetic": True,
        "config": cfg.model_dump(mode="json"),
        "biological_config": biology.model_dump(mode="json"),
        "forager_model": forager.summary(),
        "responses": summaries,
        "sampling_unit": "Independent finite populations; trait offspring copy a selected parental breeding value and receive a new independent environmental deviation.",
        "comparison": "Gaussian analytic predictions are infinite-population references; finite self-normalized reproductive sampling can differ.",
        "paired_traits": "Full and diagonal covariance arms share standard-normal draws, offspring uniforms and fresh environmental deviations within replicate.",
    }
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise ProbabilityError("nonfinite biological ensemble array: " + name)
        array.setflags(write=False)
    return BiologicalSettingsResult(summary, arrays)


def save_biological_ensembles(result: BiologicalSettingsResult, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    _ = (output / "biological_ensembles.json").write_text(
        json.dumps(result.summary, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(
        output / "biological_ensembles.npz", allow_pickle=False, **result.arrays
    )
