"""Phenotypic fitness models for FEP evolution.

This module implements phenotypic fitness as variational principles,
providing the foundation for adaptive fitness path integrals.
"""

from collections.abc import Callable

import numpy as np
from scipy import stats


def environmental_fitness(
    phenotype: np.ndarray,
    environmental_params: np.ndarray,
    optimal_phenotype: np.ndarray = None,
) -> float:
    """Compute environmental fitness based on phenotype-environment matching.

    Args:
        phenotype: Phenotype state vector
        environmental_params: Environmental parameters
        optimal_phenotype: Optimal phenotype for this environment

    Returns:
        Environmental fitness value
    """
    if optimal_phenotype is None:
        optimal_phenotype = environmental_params

    # Gaussian fitness landscape
    distance = np.linalg.norm(phenotype - optimal_phenotype)
    fitness = np.exp(-(distance**2) / (2 * np.var(environmental_params)))

    return fitness


def resource_competition_fitness(
    phenotype: np.ndarray,
    resource_landscape: np.ndarray,
    competition_coefficient: float = 0.1,
) -> float:
    """Compute fitness based on resource competition dynamics.

    Args:
        phenotype: Phenotype state vector
        resource_landscape: Available resources in the environment
        competition_coefficient: Competition strength parameter

    Returns:
        Competition-adjusted fitness value
    """
    # Resource acquisition efficiency
    acquisition_efficiency = np.dot(phenotype, resource_landscape)

    # Competition cost
    competition_cost = competition_coefficient * np.sum(phenotype**2)

    fitness = acquisition_efficiency - competition_cost

    return max(0, fitness)  # Non-negative fitness


def social_fitness(
    phenotype: np.ndarray,
    social_group_phenotypes: list[np.ndarray],
    social_optimal: np.ndarray = None,
) -> float:
    """Compute fitness based on social interactions and group dynamics.

    Args:
        phenotype: Individual phenotype
        social_group_phenotypes: Phenotypes of social group members
        social_optimal: Socially optimal phenotype

    Returns:
        Social fitness value
    """
    if social_optimal is None:
        # Compute social optimum as group centroid
        social_optimal = np.mean(social_group_phenotypes, axis=0)

    # Distance from social optimum
    social_distance = np.linalg.norm(phenotype - social_optimal)

    # Social cohesion benefit
    group_size = len(social_group_phenotypes)
    cohesion_benefit = np.exp(-social_distance / group_size)

    return cohesion_benefit


def developmental_fitness(
    phenotype_trajectory: np.ndarray,
    developmental_constraints: np.ndarray,
    time_steps: np.ndarray,
) -> float:
    """Compute fitness based on developmental trajectory constraints.

    Args:
        phenotype_trajectory: Time series of phenotype development
        developmental_constraints: Constraints on developmental path
        time_steps: Time points

    Returns:
        Developmental fitness value
    """
    # Smoothness constraint
    smoothness_penalty = 0.0
    for i in range(1, len(phenotype_trajectory) - 1):
        acceleration = (
            phenotype_trajectory[i + 1]
            - 2 * phenotype_trajectory[i]
            + phenotype_trajectory[i - 1]
        )
        smoothness_penalty += np.linalg.norm(acceleration) ** 2

    # Constraint violation penalty
    constraint_penalty = 0.0
    for i, phenotype in enumerate(phenotype_trajectory):
        violation = np.maximum(0, np.dot(developmental_constraints, phenotype) - 1.0)
        constraint_penalty += np.sum(violation)

    # Base fitness from developmental stability
    stability = np.exp(-smoothness_penalty / len(phenotype_trajectory))

    return stability * np.exp(-constraint_penalty)


def multi_objective_fitness(
    phenotype: np.ndarray,
    fitness_functions: list[Callable[[np.ndarray], float]],
    weights: np.ndarray | None = None,
) -> float:
    """Compute multi-objective fitness with weighted combination.

    Args:
        phenotype: Phenotype state vector
        fitness_functions: List of fitness functions to combine
        weights: Optional weights for combining fitness functions

    Returns:
        Combined multi-objective fitness
    """
    if weights is None:
        weights = np.ones(len(fitness_functions)) / len(fitness_functions)

    fitness_values = [f(phenotype) for f in fitness_functions]

    # Weighted geometric mean to handle different scales
    weighted_fitness = np.exp(
        np.sum(weights * np.log(np.maximum(fitness_values, 1e-10)))
    )

    return weighted_fitness


def variational_fitness(
    phenotype: np.ndarray,
    generative_model_params: np.ndarray,
    prior_params: np.ndarray = None,
) -> float:
    """Compute variational fitness using surprise minimization.

    Args:
        phenotype: Phenotype state vector
        generative_model_params: Parameters of generative model
        prior_params: Prior distribution parameters

    Returns:
        Variational fitness (negative surprise)
    """
    if prior_params is None:
        prior_params = np.ones_like(generative_model_params) * 0.5

    # Simple generative model (Gaussian with mean = generative_model_params)
    mean = generative_model_params
    covariance = np.eye(len(mean)) * 0.1  # Small covariance

    # Log likelihood
    log_likelihood = stats.multivariate_normal.logpdf(
        phenotype, mean=mean, cov=covariance
    )

    # Log prior
    log_prior = stats.multivariate_normal.logpdf(
        generative_model_params, mean=prior_params, cov=covariance
    )

    # Variational free energy (surprise)
    surprise = -(log_likelihood + log_prior)

    # Fitness as negative surprise
    fitness = np.exp(-surprise)

    return fitness


def adaptive_landscape_fitness(
    phenotype: np.ndarray, fitness_landscape: np.ndarray, adaptation_rate: float = 0.1
) -> float:
    """Compute fitness on an adaptive fitness landscape.

    Args:
        phenotype: Phenotype state vector
        fitness_landscape: Multi-dimensional fitness landscape
        adaptation_rate: Rate of landscape adaptation

    Returns:
        Fitness value on the adaptive landscape
    """
    # Project phenotype onto fitness landscape dimensions
    landscape_coords = phenotype[: len(fitness_landscape)]

    # Compute fitness using interpolation
    if len(landscape_coords) == 1:
        # 1D landscape
        x = landscape_coords[0]
        fitness = np.interp(
            x, np.linspace(0, 1, len(fitness_landscape)), fitness_landscape
        )
    else:
        # Multi-dimensional (simplified)
        # Ensure dimensions match for broadcasting
        min_len = min(len(fitness_landscape), len(landscape_coords))
        fitness = (
            np.sum(fitness_landscape[:min_len] * landscape_coords[:min_len]) / min_len
        )

    # Adaptive component
    adaptation = adaptation_rate * np.sin(2 * np.pi * np.sum(landscape_coords))

    return fitness + adaptation
