"""Path integral formulations for adaptive fitness in FEP evolution.

This module implements the variational formulation of natural selection using
Bayesian mechanics and path integrals, based on the paper "A Variational
Synthesis of Evolutionary and Developmental Dynamics".
"""

from collections.abc import Callable

import numpy as np


def adaptive_fitness_path_integral(
    phenotypic_fitness: Callable[[np.ndarray, np.ndarray], float],
    phenotype_trajectory: np.ndarray,
    generative_model_params: np.ndarray,
    time_steps: np.ndarray,
    temperature: float = 1.0,
) -> float:
    """Calculate adaptive fitness as a path integral of phenotypic fitness.

    Args:
        phenotypic_fitness: Function computing phenotypic fitness
        phenotype_trajectory: Time series of phenotype states
        generative_model_params: Parameters of the generative model
        time_steps: Time points for integration
        temperature: Temperature parameter for the path integral

    Returns:
        Adaptive fitness value as path integral
    """
    fitness_values = []

    for i, (phenotype, t) in enumerate(zip(phenotype_trajectory, time_steps)):
        fitness = phenotypic_fitness(phenotype, generative_model_params)
        fitness_values.append(fitness)

    # Simple trapezoidal integration for path integral
    # Use numpy.trapezoid for numerical integration (preferred in recent numpy)
    if len(fitness_values) > 1:
        integral = np.trapezoid(fitness_values, time_steps)
    else:
        integral = (
            fitness_values[0] * (time_steps[1] - time_steps[0])
            if len(time_steps) > 1
            else fitness_values[0]
        )

    return integral / temperature


def variational_action(
    phenotype_path: np.ndarray,
    generative_model: Callable[[np.ndarray, np.ndarray], float],
    prior_params: np.ndarray,
    time_steps: np.ndarray,
) -> float:
    """Compute the variational action for a phenotype path.

    Args:
        phenotype_path: Path of phenotype states over time
        generative_model: Generative model function
        prior_params: Prior distribution parameters
        time_steps: Time points

    Returns:
        Variational action value
    """
    # Energy term (negative log evidence)
    energy = -np.sum(
        [generative_model(phenotype, prior_params) for phenotype in phenotype_path]
    )

    # Entropy term (path complexity)
    path_complexity = np.sum(
        [
            np.linalg.norm(phenotype_path[i + 1] - phenotype_path[i])
            for i in range(len(phenotype_path) - 1)
        ]
    )

    return energy + path_complexity


def bayesian_mechanics_partition(
    natural_kinds: list[np.ndarray],
    interaction_matrix: np.ndarray,
    time_steps: np.ndarray,
) -> np.ndarray:
    """Compute partitions for Bayesian mechanics of natural kinds.

    Args:
        natural_kinds: List of natural kind state trajectories
        interaction_matrix: Matrix defining interactions between kinds
        time_steps: Time points

    Returns:
        Partition function values over time
    """
    num_kinds = len(natural_kinds)
    num_steps = len(time_steps)

    partitions = np.zeros(num_steps)

    for t_idx, t in enumerate(time_steps):
        # Compute interactions at this time step
        interaction_energy = 0.0

        for i in range(num_kinds):
            for j in range(num_kinds):
                if i != j:
                    state_i = (
                        natural_kinds[i][t_idx]
                        if t_idx < len(natural_kinds[i])
                        else natural_kinds[i][-1]
                    )
                    state_j = (
                        natural_kinds[j][t_idx]
                        if t_idx < len(natural_kinds[j])
                        else natural_kinds[j][-1]
                    )

                    interaction_energy += interaction_matrix[i, j] * np.dot(
                        state_i, state_j
                    )

        # Partition function for this time step
        partitions[t_idx] = np.exp(-interaction_energy)

    return partitions


def path_probability(
    phenotype_path: np.ndarray,
    generative_model: Callable[[np.ndarray, np.ndarray], float],
    prior_params: np.ndarray,
    time_steps: np.ndarray,
) -> float:
    """Compute probability of a phenotype path under the generative model.

    Args:
        phenotype_path: Path of phenotype states
        generative_model: Generative model function
        prior_params: Prior parameters
        time_steps: Time points

    Returns:
        Path probability
    """
    action = variational_action(
        phenotype_path, generative_model, prior_params, time_steps
    )
    return np.exp(-action)


def free_energy_gradient(
    phenotype_state: np.ndarray,
    generative_model: Callable[[np.ndarray, np.ndarray], float],
    generative_params: np.ndarray,
    learning_rate: float = 0.01,
) -> np.ndarray:
    """Compute free energy gradient for phenotype adaptation.

    Args:
        phenotype_state: Current phenotype state
        generative_model: Generative model function
        generative_params: Current generative model parameters
        learning_rate: Learning rate for gradient descent

    Returns:
        Gradient for phenotype update
    """
    # Numerical gradient computation
    eps = 1e-6
    gradient = np.zeros_like(phenotype_state)

    for i in range(len(phenotype_state)):
        # Forward difference
        phenotype_plus = phenotype_state.copy()
        phenotype_plus[i] += eps
        f_plus = generative_model(phenotype_plus, generative_params)

        # Backward difference
        phenotype_minus = phenotype_state.copy()
        phenotype_minus[i] -= eps
        f_minus = generative_model(phenotype_minus, generative_params)

        # Central difference
        gradient[i] = (f_plus - f_minus) / (2 * eps)

    return -learning_rate * gradient
