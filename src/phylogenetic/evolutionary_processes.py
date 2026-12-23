"""Exploratory evolution helpers retaining the historical public import paths.

Model-comparison scope is qualified in ``docs/development/legacy-model-selection.md``.
"""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats
from scipy.special import logsumexp

# Both historically documented layouts resolve their own synthesis package.
if __package__ and __package__.startswith("src."):
    from ..synthesis.probability import (
        FloatArray,
        ProbabilityError,
        log_update,
        probability,
    )
else:
    from synthesis.probability import (
        FloatArray,
        ProbabilityError,
        log_update,
        probability,
    )


def bayesian_model_selection(
    phenotype_data: ArrayLike,
    model_space: Sequence[Callable[[FloatArray, FloatArray], float]],
    prior_model_probs: ArrayLike | None = None,
) -> tuple[int, FloatArray, FloatArray]:
    """Update model probabilities from sampled log evidence on their exact support.

    This exploratory compatibility API keeps the standard-normal parameter prior,
    legacy global NumPy RNG, callback law, model order and three-element return.
    Priors must be a matching simplex. Zero prior excludes a model; if every
    supported model has zero evidence, the posterior is undefined and rejected.
    This Monte Carlo model comparison is separate from native GNN execution.
    """
    num_models = len(model_space)
    if num_models == 0:
        raise ProbabilityError("model_space must contain at least one model")
    priors = probability(
        np.full(num_models, 1.0 / num_models)
        if prior_model_probs is None
        else prior_model_probs,
        name="model prior",
    )
    if priors.shape != (num_models,):
        raise ProbabilityError("model prior must match the model count")
    data: FloatArray = np.asarray(phenotype_data, dtype=np.float64)
    evidence_values: FloatArray = np.empty(num_models, dtype=np.float64)
    for index, model in enumerate(model_space):
        evidence_values[index] = compute_model_evidence(data, model)
    posterior_probs, _ = log_update(priors, evidence_values)
    return int(np.argmax(posterior_probs)), posterior_probs, evidence_values


def compute_model_evidence(
    data: np.ndarray,
    model: Callable[[np.ndarray, np.ndarray], float],
    num_samples: int = 1000,
    *,
    rng: np.random.Generator | None = None,
) -> float:
    """Compute evidence (marginal likelihood) for a model.

    Args:
        data: Observed data
        model: Finite nonnegative per-observation likelihood under standard normal parameter prior
        num_samples: Number of samples for Monte Carlo integration
        rng: Optional generator for reproducible prior samples

    Returns:
        Log evidence value
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] == 0 or not np.isfinite(data).all():
        raise ValueError("Data must be a finite observation-by-parameter matrix")
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    sampler = np.random.normal if rng is None else rng.normal
    param_samples = sampler(0, 1, (num_samples, data.shape[1]))
    log_likelihoods = np.zeros(num_samples)
    for i, params in enumerate(param_samples):
        for datum in data:
            likelihood = model(datum, params)
            if not np.isfinite(likelihood) or likelihood < 0:
                raise ValueError("Model likelihoods must be finite and nonnegative")
            log_likelihoods[i] += np.log(likelihood) if likelihood > 0 else -np.inf
    return float(logsumexp(log_likelihoods) - np.log(num_samples))


def phylogenetic_inference(
    phenotype_trajectories: list[np.ndarray],
    time_points: np.ndarray,
    tree_topology: np.ndarray | None = None,
) -> np.ndarray:
    """Perform phylogenetic inference on phenotype trajectories.

    Args:
        phenotype_trajectories: List of phenotype trajectories for different lineages
        time_points: Time points for all trajectories
        tree_topology: Optional phylogenetic tree topology

    Returns:
        Inferred phylogenetic relationships
    """
    num_lineages = len(phenotype_trajectories)

    # Compute pairwise distances between trajectories
    distances = np.zeros((num_lineages, num_lineages))

    for i in range(num_lineages):
        for j in range(i + 1, num_lineages):
            dist = trajectory_distance(
                phenotype_trajectories[i], phenotype_trajectories[j]
            )
            distances[i, j] = dist
            distances[j, i] = dist

    # Simple neighbor-joining like algorithm for tree inference
    if tree_topology is None:
        tree_topology = infer_phylogenetic_tree(distances)

    return tree_topology


def trajectory_distance(traj1: np.ndarray, traj2: np.ndarray) -> float:
    """Compute distance between two phenotype trajectories.

    Args:
        traj1: First trajectory
        traj2: Second trajectory

    Returns:
        Trajectory distance
    """
    # Dynamic Time Warping distance or simple Euclidean distance
    min_len = min(len(traj1), len(traj2))

    # Align trajectories and compute distance
    distance = 0.0
    for i in range(min_len):
        distance += np.linalg.norm(traj1[i] - traj2[i])

    return distance / min_len


def infer_phylogenetic_tree(distances: np.ndarray) -> np.ndarray:
    """Return a greedy average-distance adjacency heuristic, not a phylogenetic estimator.

    Args:
        distances: Pairwise distance matrix

    Returns:
        Tree topology matrix
    """
    distances = np.array(distances, dtype=float, copy=True)
    num_taxa = distances.shape[0]
    tree = np.zeros((num_taxa, num_taxa))

    # Connect closest pairs
    for i in range(num_taxa - 1):
        # Find minimum distance
        min_dist = np.inf
        min_pair = (0, 0)

        for j in range(num_taxa):
            for k in range(j + 1, num_taxa):
                if distances[j, k] < min_dist:
                    min_dist = distances[j, k]
                    min_pair = (j, k)

        # Add connection
        tree[min_pair[0], min_pair[1]] = min_dist
        tree[min_pair[1], min_pair[0]] = min_dist

        # Update distances (simplified)
        distances[min_pair[0], :] = (
            distances[min_pair[0], :] + distances[min_pair[1], :]
        ) / 2
        distances[:, min_pair[0]] = distances[min_pair[0], :]
        distances[min_pair[1], :] = np.inf
        distances[:, min_pair[1]] = np.inf

    return tree


def evolutionary_learning(
    generative_params: np.ndarray,
    phenotype_data: np.ndarray,
    learning_rate: float = 0.01,
    num_iterations: int = 100,
) -> np.ndarray:
    """Evolutionary learning through Bayesian model selection.

    Args:
        generative_params: Initial generative model parameters
        phenotype_data: Observed phenotype data
        learning_rate: Learning rate for parameter updates
        num_iterations: Number of learning iterations

    Returns:
        Learned parameters
    """
    params = generative_params.copy()

    for iteration in range(num_iterations):
        # Compute gradients using variational inference
        gradients = compute_parameter_gradients(params, phenotype_data)

        # Update parameters
        params += learning_rate * gradients

        # Add noise to prevent getting stuck in local minima
        params += np.random.normal(0, 0.01, params.shape)

    return params


def compute_parameter_gradients(params: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Compute gradients for parameter learning.

    Args:
        params: Current parameters
        data: Observed data

    Returns:
        Parameter gradients
    """
    # Simplified gradient computation
    # In practice, this would use automatic differentiation or variational methods
    eps = 1e-6
    gradients = np.zeros_like(params)

    # Evaluate the base input even when there are no coordinates to perturb.
    _ = compute_total_log_likelihood(params, data)

    for i in range(len(params)):
        # Forward difference
        params_plus = params.copy()
        params_plus[i] += eps

        log_likelihood_plus = compute_total_log_likelihood(params_plus, data)

        # Backward difference
        params_minus = params.copy()
        params_minus[i] -= eps

        log_likelihood_minus = compute_total_log_likelihood(params_minus, data)

        # Central difference
        gradients[i] = (log_likelihood_plus - log_likelihood_minus) / (2 * eps)

    return gradients


def compute_total_log_likelihood(params: np.ndarray, data: np.ndarray) -> float:
    """Compute total log likelihood for parameter evaluation.

    Args:
        params: Model parameters
        data: Observed data

    Returns:
        Total log likelihood
    """
    # Simple Gaussian likelihood
    total_ll = 0.0
    for datum in data:
        mean = params  # Assume params represent mean
        cov = np.eye(len(mean)) * 0.1
        ll = stats.multivariate_normal.logpdf(datum, mean=mean, cov=cov)
        total_ll += ll

    return total_ll


def simulate_phylogenetic_radiation(
    initial_phenotype: np.ndarray,
    num_lineages: int = 5,
    simulation_time: float = 10.0,
    time_steps: int = 100,
    speciation_rate: float = 0.1,
    extinction_rate: float = 0.05,
) -> dict[str, np.ndarray]:
    """Simulate phylogenetic radiation with evolutionary processes.

    Args:
        initial_phenotype: Starting phenotype
        num_lineages: Number of initial lineages; birth and death events may change this count
        simulation_time: Total simulation time
        time_steps: Number of time steps
        speciation_rate: Rate of lineage splitting
        extinction_rate: Rate of lineage extinction

    Returns:
        Dictionary with simulation results
    """
    if num_lineages < 0 or time_steps < 1 or simulation_time < 0:
        raise ValueError(
            "Lineage count and duration must be nonnegative and time_steps positive"
        )
    initial_phenotype = np.asarray(initial_phenotype, dtype=float)
    if (
        initial_phenotype.ndim != 1
        or not initial_phenotype.size
        or not np.isfinite(initial_phenotype).all()
    ):
        raise ValueError("Initial phenotype must be a nonempty finite vector")
    lineages = [initial_phenotype.copy() for _ in range(num_lineages)]
    lineage_phenotypes = [np.array(lineages).reshape(-1, initial_phenotype.size)]

    t = np.linspace(0, simulation_time, time_steps)

    for step in range(1, time_steps):
        dt = t[step] - t[step - 1]

        # Update existing lineages
        updated_lineages = []
        for i, phenotype in enumerate(lineages):
            # Evolutionary drift
            drift = np.random.normal(0, 0.01, phenotype.shape)
            new_phenotype = phenotype + drift * np.sqrt(dt)

            # Selection towards adaptive peak
            selection_strength = 0.1
            adaptive_peak = np.ones_like(phenotype) * 0.5
            new_phenotype += selection_strength * (adaptive_peak - new_phenotype) * dt

            updated_lineages.append(new_phenotype)

        lineages = updated_lineages

        # Speciation events
        if np.random.random() < speciation_rate * dt * len(lineages):
            # Choose random lineage to speciate
            parent_idx = np.random.randint(len(lineages))
            parent_phenotype = lineages[parent_idx]

            # Create daughter lineage with mutation
            mutation = np.random.normal(0, 0.1, parent_phenotype.shape)
            daughter_phenotype = parent_phenotype + mutation

            lineages.append(daughter_phenotype)

        # Extinction events
        surviving_lineages = []
        for phenotype in lineages:
            if np.random.random() > extinction_rate * dt:
                surviving_lineages.append(phenotype)

        lineages = surviving_lineages

        # Store phenotypes
        lineage_phenotypes.append(
            np.array(lineages).reshape(-1, initial_phenotype.size)
        )

    return {
        "time": t,
        "lineage_phenotypes": lineage_phenotypes,
        "final_diversity": len(lineages),
    }
