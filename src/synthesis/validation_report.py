from math import exp, lgamma, log
from typing import Final

import numpy as np

from .manuscript import ManuscriptValue
from .population_validation import PopulationValidation
from .probability import FloatArray
from .reproduction import BridgeStudy
from .selection import replicator_mutator
from .study import TYPE_LABELS


def bridge_log_table(study: BridgeStudy) -> str:
    """Mean log offspring, log mean offspring, Jensen gap and log variance."""
    rows = [
        "| Type | Mean U | Log mean exp(U) | Jensen gap | Var(U) |",
        "|------|---:|---:|---:|---:|",
    ]
    for i, label in enumerate(TYPE_LABELS):
        rows.append(
            f"| {label} | {study.mean_log.item(i):.6f} | {study.log_mean.item(i):.6f} | {study.jensen_gap.item(i):.6f} | {study.log_variance.item(i):.6f} |"
        )
    return "\n".join(rows)


def bridge_weight_table(study: BridgeStudy) -> str:
    """Geometric and arithmetic weights with their endpoint frequencies."""
    rows = [
        "| Type | Geom. weight | Arith. weight | Var(exp(U)) | Geom. end | Arith. end |",
        "|------|---:|---:|---:|---:|---:|",
    ]
    for i, label in enumerate(TYPE_LABELS):
        rows.append(
            f"| {label} | {exp(study.mean_log.item(i)):.6f} | {exp(study.log_mean.item(i)):.6f} | {study.offspring_variance.item(i):.6f} | {study.geometric_endpoint.item(i):.6f} | {study.arithmetic_endpoint.item(i):.6f} |"
        )
    return "\n".join(rows)


def bridge_counterexample(study: BridgeStudy) -> str:
    rows = [
        "| Type | Episode multipliers | Event probabilities | Geometric weight | Arithmetic weight |",
        "|---|-----|-----|---:|---:|",
    ]
    for i, label in enumerate(("Constant", "Variable")):
        multipliers = ", ".join(
            f"{study.counterexample_offspring.item(i, j):.4g}"
            for j in range(study.counterexample_offspring.shape[1])
        )
        probabilities = ", ".join(
            f"{study.counterexample_probabilities.item(j):.4g}"
            for j in range(study.counterexample_probabilities.size)
        )
        rows.append(
            f"| {label} | {multipliers} | {probabilities} | {exp(study.counterexample_log_weights.item(i, 0)):.6f} | {exp(study.counterexample_log_weights.item(i, 1)):.6f} |"
        )
    return "\n".join(rows)


def population_mean_table(study: PopulationValidation) -> str:
    """Exact and sampled endpoint means with their standardized difference."""
    rows = [
        "| Type | Exact mean | Sampled mean | Exact MCSE | Std. difference |",
        "|------|---:|---:|---:|---:|",
    ]
    for i, label in enumerate(TYPE_LABELS):
        diagnostic = (
            f"{study.standardized_difference.item(i):+.4f}"
            if study.exact_mcse.item(i) > 0
            else "Deterministic match"
        )
        rows.append(
            f"| {label} | {study.exact_mean.item(i):.6f} | {study.sampled_mean.item(i):.6f} | {study.exact_mcse.item(i):.6f} | {diagnostic} |"
        )
    return "\n".join(rows)


def population_absence_table(study: PopulationValidation) -> str:
    """Exact absence probabilities against sampled absence frequencies."""
    rows = [
        "| Type absent at endpoint | Exact probability | Sampled frequency |",
        "|------|---:|---:|",
    ]
    for i, label in enumerate(TYPE_LABELS):
        rows.append(
            f"| {label} | {study.exact_absence.item(i):.6f} | {study.sampled_absence.item(i):.6f} |"
        )
    return "\n".join(rows)


CLOSED_FORM_DOF: Final = 2
"""Degrees of freedom for which the chi-square tail is exactly exp(-distance / 2)."""


def _mean_dof(study: PopulationValidation) -> int:
    """Degrees of freedom of the mean-distance statistic, which must admit the tail."""
    dof = study.counts.shape[1] - 1
    if dof != CLOSED_FORM_DOF:
        raise ValueError(
            f"The closed-form chi-square tail needs {CLOSED_FORM_DOF} degrees of freedom"
        )
    return dof


def joint_endpoint_diagnostics(
    study: PopulationValidation,
) -> tuple[float, float, float]:
    """Compare the whole endpoint census law, allowing for dependent coordinates.

    Returns the total variation between the enumerated joint law and sampled
    census frequencies, the exact expectation of that total variation for
    independent samples from the enumerated law, and the squared Mahalanobis
    distance of the sampled mean from the exact mean. One type frequency is
    redundant because frequencies sum to one, so the distance uses the rest.
    """
    replicates = study.sampled_history.shape[0]
    states, types = study.counts.shape
    census = round(sum(study.counts.item(0, i) for i in range(types)))
    final = study.sampled_history.shape[1] - 1
    index = {
        tuple(round(study.counts.item(j, i)) for i in range(types)): j
        for j in range(states)
    }
    tallies = [0] * states
    for replicate in range(replicates):
        key = tuple(
            round(study.sampled_history.item(replicate, final, i) * census)
            for i in range(types)
        )
        if key not in index:
            raise ValueError(
                "Sampled endpoint census lies outside the enumerated carrier"
            )
        tallies[index[key]] += 1
    last = study.law_history.shape[0] - 1
    total_variation = (
        sum(
            abs(tallies[j] / replicates - study.law_history.item(last, j))
            for j in range(states)
        )
        / 2
    )
    expected_variation = 0.0
    for j in range(states):
        mass = study.law_history.item(last, j)
        if not 0 < mass < 1:
            continue
        expected_variation += (
            sum(
                exp(
                    lgamma(replicates + 1)
                    - lgamma(k + 1)
                    - lgamma(replicates - k + 1)
                    + k * log(mass)
                    + (replicates - k) * log(1 - mass)
                )
                * abs(k / replicates - mass)
                for k in range(replicates + 1)
            )
            / 2
        )
    free = types - 1
    delta: FloatArray = np.array(
        [study.sampled_mean.item(i) - study.exact_mean.item(i) for i in range(free)]
    )
    covariance: FloatArray = np.array(
        [
            [study.exact_covariance.item(i, j) / replicates for j in range(free)]
            for i in range(free)
        ]
    )
    solved: FloatArray = np.linalg.solve(covariance, delta)
    distance = sum(delta.item(i) * solved.item(i) for i in range(free))
    return total_variation, expected_variation, distance


def selection_boundary_table() -> str:
    p = np.array([0.5, 0.5])
    weights = np.array([1.0, 3.0])
    selected = replicator_mutator(p, np.log(weights))
    transmitted = replicator_mutator(p, np.log(weights), [[0, 1], [1, 0]])
    rows = [
        "| Fixed weight | Ancestor frequency | After selection | After swap |",
        "|---:|---:|---:|---:|",
    ]
    for i in range(weights.size):
        rows.append(
            f"| {weights.item(i):.1f} | {p.item(i):.2f} | {selected.item(i):.2f} | {transmitted.item(i):.2f} |"
        )
    rows.append(
        f"| Mean | {float(p @ weights):.2f} | {float(selected @ weights):.2f} | {float(transmitted @ weights):.2f} |"
    )
    return "\n".join(rows)


def validation_values(
    bridge: BridgeStudy, population: PopulationValidation
) -> tuple[ManuscriptValue, ...]:
    return (
        ManuscriptValue(
            "tables.bridge_log_summary",
            bridge_log_table(bridge),
            "bridges.npz:mean_log,log_mean,jensen_gap,log_variance",
        ),
        ManuscriptValue(
            "tables.bridge_weights",
            bridge_weight_table(bridge),
            "bridges.npz:mean_log,log_mean,offspring_variance,geometric_endpoint,arithmetic_endpoint",
        ),
        ManuscriptValue(
            "tables.bridge_counterexample",
            bridge_counterexample(bridge),
            "bridges.npz:counterexample_offspring,probabilities,log_weights",
        ),
        ManuscriptValue(
            "tables.exact_population_means",
            population_mean_table(population),
            "population-validation.npz:exact_mean,sampled_mean,exact_mcse,standardized_difference",
        ),
        ManuscriptValue(
            "tables.exact_absence",
            population_absence_table(population),
            "population-validation.npz:exact_absence,sampled_absence",
        ),
        ManuscriptValue(
            "tables.selection_boundary",
            selection_boundary_table(),
            "src/synthesis/validation_report.py:selection_boundary_table via replicator_mutator",
        ),
        ManuscriptValue(
            "exact.states",
            str(population.counts.shape[0]),
            "population-validation.npz:counts.shape[0]",
        ),
        ManuscriptValue(
            "exact.joint_tv",
            f"{joint_endpoint_diagnostics(population)[0]:.6f}",
            "population-validation.npz:law_history,sampled_history,counts",
        ),
        ManuscriptValue(
            "exact.joint_tv_expected",
            f"{joint_endpoint_diagnostics(population)[1]:.6f}",
            "population-validation.npz:law_history; binomial expectation per state",
        ),
        ManuscriptValue(
            "exact.joint_mean_distance",
            f"{joint_endpoint_diagnostics(population)[2]:.4f}",
            "population-validation.npz:exact_mean,sampled_mean,exact_covariance",
        ),
        ManuscriptValue(
            "exact.joint_mean_dof",
            str(_mean_dof(population)),
            "population-validation.npz:counts.shape[1] - 1",
        ),
        ManuscriptValue(
            "exact.joint_mean_tail",
            f"{exp(-joint_endpoint_diagnostics(population)[2] / 2):.4f}",
            "population-validation.npz:exact_mean,sampled_mean,exact_covariance",
        ),
        ManuscriptValue(
            "exact.seed",
            str(population.seed),
            "population-validation.npz:seed (SeedSequence spawn_key=(3,))",
        ),
        ManuscriptValue(
            "exact.max_standardized",
            f"{max(abs(population.standardized_difference.item(i)) for i in range(population.standardized_difference.size)):.4f}",
            "population-validation.npz:standardized_difference",
        ),
    )
