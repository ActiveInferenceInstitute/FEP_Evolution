"""Exactly enumerated lifetimes coupled to configured evolutionary experiments."""

import json
from dataclasses import dataclass

import numpy as np
from pydantic import JsonValue

from .active_inference import CategoricalModel, expected_log_growth
from .experiment_reference import ReferenceTables, load_reference_tables
from .probability import (
    FloatArray,
    bayes_update,
    kl_divergence,
    variational_free_energy,
)
from .sampling import paired_ensembles
from .selection import aggregate, price_partition, replicator_mutator
from .study import StudyConfig, load_study


@dataclass(frozen=True, slots=True)
class Experiment:
    """Arrays and the validated configuration defining the finite study."""

    config: StudyConfig
    generations: FloatArray
    selected: FloatArray
    mutated: FloatArray
    neutral: FloatArray
    drift: FloatArray
    preference_drift: FloatArray
    neutral_drift: FloatArray
    selected_preference: FloatArray
    growth: FloatArray
    preference_only_growth: FloatArray
    cost_grid: FloatArray
    cost_growth: FloatArray
    checks: tuple[tuple[str, float], ...]
    reference: dict[str, JsonValue]
    """Ledger of the authored Bayes tables the identity checks evaluated."""


def inherited_agents(model: CategoricalModel) -> tuple[CategoricalModel, ...]:
    return (
        model,
        CategoricalModel(np.full_like(model.A, 0.5), model.B, model.C, model.D),
        CategoricalModel(model.A[:, ::-1], model.B, model.C, model.D),
    )


def growth_values(
    model: CategoricalModel,
    config: StudyConfig,
    *,
    extra_cost: float = 0,
    epistemic: bool = True,
) -> FloatArray:
    """Enumerate physical reproduction; preferences remain agent-model quantities."""
    return np.array(
        [
            expected_log_growth(
                agent,
                model.A,
                model.B,
                config.world_prior,
                config.reproduction,
                np.asarray(config.action_cost) + extra_cost * np.array([1.0, 0.0]),
                precision=config.precision,
                epistemic=epistemic,
            )
            for agent in inherited_agents(model)
        ]
    )


def run_experiment(
    model: CategoricalModel,
    *,
    seed: int | None = None,
    config: StudyConfig | None = None,
    reference: ReferenceTables | None = None,
) -> Experiment:
    """Execute selection, mutation, and three paired stochastic control arms.

    The identity checks use the authored Bayes reference tables, extracted from
    ``models/bayes_reference.md`` unless supplied.
    """
    study = load_study() if config is None else config
    if seed is not None:
        settings = study.model_dump(mode="json")
        settings["seed"] = seed
        study = StudyConfig.model_validate_json(json.dumps(settings))
    growth = growth_values(model, study)
    reference = load_reference_tables() if reference is None else reference
    preference_only = growth_values(model, study, epistemic=False)
    mutation = study.mutation_kernel()
    selected: FloatArray = np.empty((study.generations + 1, 3))
    mutated: FloatArray = np.empty_like(selected)
    neutral: FloatArray = np.empty_like(selected)
    selected_preference: FloatArray = np.empty_like(selected)
    selected[0] = mutated[0] = neutral[0] = selected_preference[0] = (
        study.initial_frequencies
    )
    max_price_residual = 0.0
    for generation in range(study.generations):
        selected[generation + 1] = replicator_mutator(selected[generation, :], growth)
        mutated[generation + 1] = replicator_mutator(
            mutated[generation, :], growth, mutation
        )
        selected_preference[generation + 1] = replicator_mutator(
            selected_preference[generation, :], preference_only, mutation
        )
        neutral[generation + 1] = replicator_mutator(
            neutral[generation, :], np.zeros(3)
        )
        partition = price_partition(selected[generation, :], np.exp(growth), [0, 1, 2])
        max_price_residual = max(max_price_residual, abs(partition.residual))
    ensembles = paired_ensembles(study, growth, preference_only)
    cost_grid: FloatArray = np.linspace(0, study.cost_max, study.cost_points)
    return Experiment(
        config=study,
        generations=np.arange(study.generations + 1, dtype=float),
        selected=selected,
        mutated=mutated,
        neutral=neutral,
        selected_preference=selected_preference,
        drift=ensembles[0, :, :, :],
        preference_drift=ensembles[1, :, :, :],
        neutral_drift=ensembles[2, :, :, :],
        growth=growth,
        preference_only_growth=preference_only,
        cost_grid=cost_grid,
        cost_growth=np.array(
            [
                growth_values(model, study, extra_cost=cost_grid.item(i))
                for i in range(cost_grid.size)
            ]
        ),
        checks=reference_checks(
            max_price_residual, mutated[-1, :], selected[-1, :], reference
        ),
        reference=reference.summary(),
    )


def reference_checks(
    max_price_residual: float,
    mutated: FloatArray,
    selected: FloatArray,
    reference: ReferenceTables | None = None,
) -> tuple[tuple[str, float], ...]:
    """Independent finite-law controls retained alongside experimental outputs.

    The prior and the report likelihood are the authored Bayes reference tables.
    The checks evaluate the closed-form update on them; the native posterior of the
    same tables differs from it in the last bit, so the all-model audit conditions
    the tables natively instead.
    """
    tables = load_reference_tables() if reference is None else reference
    p: FloatArray = tables.prior
    likelihood: FloatArray = tables.report_likelihood
    posterior, log_evidence = bayes_update(p, likelihood)
    q: FloatArray = np.array([0.6, 0.4])
    joint_form = float(np.sum(q * np.log(q / (p * likelihood))))
    coarse = np.array([[1, 1, 0], [0, 0, 1]])
    p_fine, q_fine = np.array([0.4, 0.1, 0.5]), np.array([0.1, 0.4, 0.5])
    error: FloatArray = np.abs(replicator_mutator(p, np.log(likelihood)) - posterior)
    difference: FloatArray = np.abs(mutated - selected)
    return (
        ("selection_bayes_max_error", max(error.item(i) for i in range(error.size))),
        (
            "vfe_joint_form_error",
            abs(variational_free_energy(q, p, likelihood) - joint_form),
        ),
        (
            "posterior_vfe_bound_error",
            abs(variational_free_energy(posterior, p, likelihood) + log_evidence),
        ),
        ("max_price_closure_error", max_price_residual),
        ("fine_KL_nats", kl_divergence(p_fine, q_fine)),
        (
            "coarse_KL_nats",
            kl_divergence(aggregate(p_fine, coarse), aggregate(q_fine, coarse)),
        ),
        (
            "mutation_bayes_difference",
            max(difference.item(i) for i in range(difference.size)),
        ),
    )
