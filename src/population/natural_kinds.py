"""Natural kinds population dynamics for FEP evolution.

This module implements population dynamics for distinct natural kinds
that interact with each other, rather than focusing on conspecific populations.
"""

import warnings
from collections.abc import Callable
from typing import Literal, overload

import numpy as np


class NaturalKind:
    """Represents a distinct natural kind with its own dynamics."""

    def __init__(
        self,
        name: str,
        initial_size: float,
        phenotype_distribution: np.ndarray,
        growth_rate: float = 0.1,
        carrying_capacity: float = 1000.0,
    ):
        self.name = name
        self.size = initial_size
        self.phenotype_distribution = phenotype_distribution
        self.growth_rate = growth_rate
        self.carrying_capacity = carrying_capacity

        # History tracking
        self.size_history = [initial_size]
        self.phenotype_history = [phenotype_distribution.copy()]

    def update_size(
        self, dt: float, interactions: dict[str, float], environmental_fitness: float
    ) -> None:
        """Update population size based on growth, competition, and fitness.

        Args:
            dt: Time step
            interactions: Dictionary of interaction strengths with other kinds
            environmental_fitness: Environmental fitness factor
        """
        # Logistic growth with interactions
        interaction_effect = sum(interactions.values())

        # Modified logistic growth equation
        growth = self.growth_rate * self.size * (1 - self.size / self.carrying_capacity)
        interaction_term = -0.1 * self.size * interaction_effect  # Competition effect
        fitness_term = environmental_fitness * self.size

        dN_dt = growth + interaction_term + fitness_term
        self.size = max(0, self.size + dN_dt * dt)

        self.size_history.append(self.size)

    def update_phenotype(
        self, dt: float, selection_pressure: np.ndarray, mutation_rate: float = 0.01
    ) -> None:
        """Update phenotype distribution based on selection and mutation.

        Args:
            dt: Time step
            selection_pressure: Selection pressure vector
            mutation_rate: Rate of phenotypic mutation
        """
        # Selection towards optimal phenotype
        selection_effect = selection_pressure - self.phenotype_distribution
        selection_strength = 0.1

        # Mutation as random drift
        mutation = np.random.normal(0, mutation_rate, self.phenotype_distribution.shape)

        # Update phenotype distribution
        self.phenotype_distribution += (
            selection_strength * selection_effect * dt + mutation * np.sqrt(dt)
        )

        # Normalize to prevent drift
        self.phenotype_distribution = np.clip(self.phenotype_distribution, 0, 1)

        self.phenotype_history.append(self.phenotype_distribution.copy())


class NaturalKindsEcosystem:
    """Manages interactions between multiple natural kinds."""

    def __init__(self):
        self.kinds: dict[str, NaturalKind] = {}
        self.interaction_matrix: dict[tuple[str, str], float] = {}

    def add_kind(self, kind: NaturalKind) -> None:
        """Add a natural kind to the ecosystem."""
        self.kinds[kind.name] = kind

    def set_interaction(self, kind1: str, kind2: str, strength: float) -> None:
        """Set interaction strength between two natural kinds."""
        self.interaction_matrix[(kind1, kind2)] = strength
        self.interaction_matrix[(kind2, kind1)] = strength  # Symmetric

    def get_interactions(self, kind_name: str) -> dict[str, float]:
        """Get all interactions for a given natural kind."""
        return {
            other_kind: self.interaction_matrix.get((kind_name, other_kind), 0.0)
            for other_kind in self.kinds
            if other_kind != kind_name
        }

    def evolve_system(
        self,
        time_steps: np.ndarray,
        environmental_fitness_func: Callable[[str, float], float],
    ) -> None:
        """Evolve the entire ecosystem over time.

        Args:
            time_steps: Array of time points
            environmental_fitness_func: Function computing environmental fitness
        """
        for t_idx in range(1, len(time_steps)):
            dt = time_steps[t_idx] - time_steps[t_idx - 1]

            # Update each natural kind
            for kind_name, kind in self.kinds.items():
                # Get interactions with other kinds
                interactions = self.get_interactions(kind_name)

                # Compute environmental fitness
                env_fitness = environmental_fitness_func(kind_name, time_steps[t_idx])

                # Update population size
                kind.update_size(dt, interactions, env_fitness)

                # Compute selection pressure (simplified)
                selection_pressure = np.ones_like(kind.phenotype_distribution) * 0.5

                # Update phenotype distribution
                kind.update_phenotype(dt, selection_pressure)

    def get_system_state(self) -> dict[str, dict[str, np.ndarray]]:
        """Get current state of all natural kinds."""
        return {
            kind_name: {
                "size": np.array(kind.size_history),
                "phenotype": np.array(kind.phenotype_history),
            }
            for kind_name, kind in self.kinds.items()
        }


def inter_kind_competition(
    kind1_phenotype: np.ndarray,
    kind2_phenotype: np.ndarray,
    resource_overlap: float = 0.5,
) -> float:
    """Compute competition strength between two natural kinds.

    Args:
        kind1_phenotype: Phenotype distribution of first kind
        kind2_phenotype: Phenotype distribution of second kind
        resource_overlap: Degree of resource competition

    Returns:
        Competition coefficient
    """
    # Competition based on phenotypic similarity
    phenotypic_distance = np.linalg.norm(kind1_phenotype - kind2_phenotype)

    # Higher competition when phenotypes are similar
    competition = resource_overlap * np.exp(-phenotypic_distance)

    return competition


def _unit_mass(values: np.ndarray, name: str) -> np.ndarray:
    """Normalize finite nonnegative weights, including unnormalized legacy inputs."""
    weights = np.asarray(values, dtype=float)
    if weights.ndim != 1 or not weights.size:
        raise ValueError(f"{name} must be a nonempty vector")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    scale = weights.max()
    if scale == 0:
        raise ValueError(f"{name} must have positive mass")
    # Rescaling avoids overflow in the sum of large finite weights.
    scaled = weights / scale
    return scaled / scaled.sum()


def mutualistic_interaction(
    kind1_phenotype: np.ndarray,
    kind2_phenotype: np.ndarray,
    mutualism_strength: float = 0.3,
) -> float:
    """Scale a synthetic complementarity score by mutualism_strength.

    The input weights must use the same ordered categories. Normalize each
    vector separately and measure total variation (half the L1 distance).
    Identical distributions score zero and disjoint distributions score the
    full strength. This is a modeling convention, not an empirical effect.
    """
    first = _unit_mass(kind1_phenotype, "kind1_phenotype")
    second = _unit_mass(kind2_phenotype, "kind2_phenotype")
    if first.shape != second.shape:
        raise ValueError("phenotype vectors must have the same shape")
    if not np.isfinite(mutualism_strength) or mutualism_strength < 0:
        raise ValueError("mutualism_strength must be finite and nonnegative")
    # Rounding can push the half-sum above one even for disjoint supports.
    distance = np.clip(0.5 * np.abs(first - second).sum(), 0.0, 1.0)
    return float(mutualism_strength * distance)


def compute_biodiversity_index(ecosystem: NaturalKindsEcosystem) -> float:
    """Compute biodiversity index for the ecosystem.

    Args:
        ecosystem: NaturalKindsEcosystem instance

    Returns:
        Biodiversity index
    """
    # Shannon diversity index based on population sizes
    sizes = np.array([kind.size for kind in ecosystem.kinds.values()])
    total_size = np.sum(sizes)

    if total_size == 0:
        return 0.0

    proportions = sizes / total_size
    proportions = proportions[proportions > 0]  # Avoid log(0)

    diversity = -np.sum(proportions * np.log(proportions))

    return diversity


def simulate_natural_kinds_dynamics(
    num_kinds: int = 3, simulation_time: float = 10.0, time_steps: int = 100
) -> dict[str, np.ndarray]:
    """Simulate dynamics of multiple natural kinds.

    Args:
        num_kinds: Number of natural kinds to simulate
        simulation_time: Total simulation time
        time_steps: Number of time steps

    Returns:
        Dictionary with simulation results
    """
    # Create ecosystem
    ecosystem = NaturalKindsEcosystem()

    # Add natural kinds with different characteristics
    for i in range(num_kinds):
        phenotype = np.random.random(5)  # 5-dimensional phenotype space
        kind = NaturalKind(
            name=f"Kind_{i}",
            initial_size=np.random.uniform(100, 500),
            phenotype_distribution=phenotype,
            growth_rate=np.random.uniform(0.05, 0.2),
            carrying_capacity=np.random.uniform(800, 1500),
        )
        ecosystem.add_kind(kind)

    # Set random interactions between kinds
    kind_names = list(ecosystem.kinds.keys())
    for i in range(num_kinds):
        for j in range(i + 1, num_kinds):
            interaction_strength = np.random.normal(0, 0.1)  # Mostly neutral
            ecosystem.set_interaction(
                kind_names[i], kind_names[j], interaction_strength
            )

    # Time points
    t = np.linspace(0, simulation_time, time_steps)

    # Environmental fitness function
    def env_fitness(kind_name: str, time: float) -> float:
        # Sinusoidal environmental variation
        return 0.8 + 0.2 * np.sin(2 * np.pi * time / simulation_time)

    # Evolve system
    ecosystem.evolve_system(t, env_fitness)

    # Return results
    return ecosystem.get_system_state()


# ====================
# CLASSICAL EVOLUTIONARY GENETICS METHODS
# ====================


def hamilton_rule(
    direct_fitness_cost: float, indirect_fitness_benefit: float, relatedness: float
) -> bool:
    """Hamilton's rule for kin selection.

    Args:
        direct_fitness_cost: Cost to actor's direct fitness
        indirect_fitness_benefit: Benefit to recipient's fitness
        relatedness: Coefficient of relatedness between actor and recipient

    Returns:
        True if altruistic behavior is favored (Br >= C)
    """
    return bool(indirect_fitness_benefit * relatedness >= direct_fitness_cost)


def compute_inclusive_fitness(
    individual_fitness: float, social_effects: list[tuple[float, float]]
) -> float:
    """Compute inclusive fitness incorporating social effects.

    Args:
        individual_fitness: Direct fitness component
        social_effects: List of (effect_size, relatedness) tuples

    Returns:
        Inclusive fitness value
    """
    inclusive_fitness = individual_fitness

    for effect_size, relatedness in social_effects:
        inclusive_fitness += effect_size * relatedness

    return inclusive_fitness


def compute_kin_selection_gradient(
    phenotype: np.ndarray,
    fitness_function: Callable[[np.ndarray], float],
    social_phenotype: np.ndarray,
    relatedness_matrix: np.ndarray,
    epsilon: float = 1e-6,
    *,
    social_fitness: Callable[[np.ndarray, np.ndarray], float] | None = None,
) -> np.ndarray:
    """Compute kin selection gradient using finite differences.

    Args:
        phenotype: Individual phenotype
        fitness_function: Function computing fitness
        social_phenotype: Social environment phenotype
        relatedness_matrix: Social-trait by focal-trait response matrix
        epsilon: Small perturbation for gradient computation
        social_fitness: Joint focal/social fitness; replaces fitness_function when supplied

    Returns:
        Kin selection gradient vector
    """
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive")
    if social_fitness is None:
        warnings.warn(
            "Without social_fitness this computes only a direct fitness gradient; social inputs are ignored; pass social_fitness for the kin-selection gradient",
            DeprecationWarning,
            stacklevel=2,
        )
    elif (
        relatedness_matrix.shape != (len(social_phenotype), len(phenotype))
        or not np.isfinite(relatedness_matrix).all()
    ):
        raise ValueError("Relatedness must be a finite social-by-focal response matrix")
    n_traits = len(phenotype)
    gradient = np.zeros(n_traits)

    for i in range(n_traits):
        # Forward difference
        phenotype_plus = phenotype.copy()
        phenotype_plus[i] += epsilon

        fitness_plus = (
            fitness_function(phenotype_plus)
            if social_fitness is None
            else social_fitness(
                phenotype_plus, social_phenotype + epsilon * relatedness_matrix[:, i]
            )
        )

        # Backward difference
        phenotype_minus = phenotype.copy()
        phenotype_minus[i] -= epsilon

        fitness_minus = (
            fitness_function(phenotype_minus)
            if social_fitness is None
            else social_fitness(
                phenotype_minus, social_phenotype - epsilon * relatedness_matrix[:, i]
            )
        )

        # Central difference
        gradient[i] = (fitness_plus - fitness_minus) / (2 * epsilon)

    return gradient


def group_selection_fitness(
    group_phenotypes: list[np.ndarray],
    within_group_fitness: Callable[[np.ndarray], float],
    between_group_fitness: Callable[[list[np.ndarray]], float],
    group_size: int,
) -> float:
    """Compute multilevel selection fitness.

    Args:
        group_phenotypes: Phenotypes of individuals in the group
        within_group_fitness: Function for within-group fitness
        between_group_fitness: Function for between-group fitness
        group_size: Size of the group

    Returns:
        Total fitness under multilevel selection
    """
    # Within-group component
    within_fitness = np.mean(
        [within_group_fitness(phenotype) for phenotype in group_phenotypes]
    )

    # Between-group component
    between_fitness = between_group_fitness(group_phenotypes)

    return within_fitness + between_fitness


def price_equation_decomposition(
    trait_values: np.ndarray,
    fitness_values: np.ndarray,
    group_assignments: np.ndarray | None = None,
    *,
    descendant_traits: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Decompose evolutionary change using Price equation.

    Args:
        trait_values: Array of trait values for all individuals
        fitness_values: Array of fitness values for all individuals
        group_assignments: Optional group assignments for multilevel analysis
        descendant_traits: Mean descendant trait per ancestor; defaults to no transmission change
        weights: Nonnegative ancestor frequencies; normalized to sum to one

    Returns:
        Dictionary with Price equation components
    """
    trait_values = np.asarray(trait_values, dtype=float)
    fitness_values = np.asarray(fitness_values, dtype=float)
    if (
        trait_values.ndim != 1
        or not trait_values.size
        or fitness_values.shape != trait_values.shape
    ):
        raise ValueError("Traits and fitness must be matching nonempty vectors")
    if (
        not np.isfinite(trait_values).all()
        or not np.isfinite(fitness_values).all()
        or np.any(fitness_values < 0)
    ):
        raise ValueError(
            "Traits must be finite and fitness must be finite and nonnegative"
        )
    frequencies = (
        np.ones_like(trait_values)
        if weights is None
        else np.asarray(weights, dtype=float)
    )
    if (
        frequencies.shape != trait_values.shape
        or not np.isfinite(frequencies).all()
        or np.any(frequencies < 0)
        or frequencies.sum() <= 0
    ):
        raise ValueError(
            "Weights must be matching finite nonnegative frequencies with positive mass"
        )
    frequencies = frequencies / frequencies.sum()
    descendants = (
        trait_values
        if descendant_traits is None
        else np.asarray(descendant_traits, dtype=float)
    )
    if descendants.shape != trait_values.shape or not np.isfinite(descendants).all():
        raise ValueError("Descendant traits must be a matching finite vector")
    mean_fitness = np.dot(frequencies, fitness_values)
    if mean_fitness == 0:
        raise ValueError(
            "Price change is undefined when mean reproductive fitness is zero"
        )
    relative_fitness = fitness_values / mean_fitness

    mean_trait = np.dot(frequencies, trait_values)
    cov_wz = np.dot(frequencies, (relative_fitness - 1) * (trait_values - mean_trait))
    transmission = np.dot(frequencies, relative_fitness * (descendants - trait_values))
    delta_z = cov_wz + transmission

    result = {
        "total_change": delta_z,
        "selection_component": cov_wz,
        "transmission_component": transmission,
    }

    # Multilevel extension if groups are provided
    if group_assignments is not None:
        group_assignments = np.asarray(group_assignments)
        if group_assignments.shape != trait_values.shape:
            raise ValueError("Group assignments must match traits")
        group_selection = 0.0
        within_selection = 0.0
        for group in np.unique(group_assignments):
            mask = group_assignments == group
            mass = frequencies[mask].sum()
            if mass == 0:
                continue
            conditional = frequencies[mask] / mass
            group_traits = trait_values[mask]
            group_fitness = relative_fitness[mask]
            group_mean_fitness = np.dot(conditional, group_fitness)
            group_mean_trait = np.dot(conditional, group_traits)
            group_selection += (
                mass * (group_mean_fitness - 1) * (group_mean_trait - mean_trait)
            )
            within_selection += mass * np.dot(
                conditional,
                (group_fitness - group_mean_fitness)
                * (group_traits - group_mean_trait),
            )
        result["group_selection_component"] = group_selection
        result["within_group_selection_component"] = within_selection

    return result


@overload
def lande_arnold_selection_gradient(
    phenotypes: np.ndarray,
    fitness_values: np.ndarray,
    regression_type: str = "linear",
    *,
    return_gamma: Literal[False] = False,
) -> np.ndarray: ...


@overload
def lande_arnold_selection_gradient(
    phenotypes: np.ndarray,
    fitness_values: np.ndarray,
    regression_type: str,
    *,
    return_gamma: Literal[True],
) -> tuple[np.ndarray, np.ndarray]: ...


def lande_arnold_selection_gradient(
    phenotypes: np.ndarray,
    fitness_values: np.ndarray,
    regression_type: str = "linear",
    *,
    return_gamma: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Regress relative fitness on the supplied trait coordinates with an intercept.

    Rows are observations with equal weight. Fitness must be nonnegative,
    with positive mean. Traits are neither centered nor standardized here.
    The design must have full column rank for the gradients to be identified.

    Both modes return the slope vector beta by default. In quadratic mode,
    set ``return_gamma=True`` to get (beta, gamma) from the joint fit of
    W / mean(W) = intercept + z @ beta + z @ gamma @ z / 2 plus residual.
    Thus beta is the slope at the supplied origin, and the symmetric gamma
    has twice the fitted square coefficients on its diagonal and the fitted
    cross-product coefficients off the diagonal.
    """
    if regression_type not in ("linear", "quadratic"):
        raise ValueError("regression_type must be 'linear' or 'quadratic'")
    quadratic = regression_type == "quadratic"
    if return_gamma and not quadratic:
        raise ValueError("return_gamma requires quadratic regression")
    traits = np.asarray(phenotypes, dtype=float)
    if traits.ndim == 1:
        traits = traits[:, None]
    if traits.ndim != 2 or not traits.size or not np.isfinite(traits).all():
        raise ValueError("phenotypes must be a nonempty finite trait matrix")
    n, p = traits.shape
    mass = _unit_mass(fitness_values, "fitness_values")
    if mass.size != n:
        raise ValueError("fitness_values must match the number of observations")
    relative_fitness = n * mass

    columns = 1 + p + (p * (p + 1) // 2 if quadratic else 0)
    if n < columns:
        raise ValueError("too few observations for a full rank design")
    design = np.ones((n, columns))
    design[:, 1 : p + 1] = traits
    pairs = np.triu_indices(p) if quadratic else None
    if pairs is not None:
        i, j = pairs
        with np.errstate(over="ignore"):
            design[:, p + 1 :] = traits[:, i] * traits[:, j]
        if not np.isfinite(design[:, p + 1 :]).all():
            raise ValueError("quadratic trait products must be finite")
    coefficients, _, rank, _ = np.linalg.lstsq(design, relative_fitness, rcond=None)
    if rank != columns:
        raise ValueError("trait design must have full rank")
    beta = coefficients[1 : p + 1]
    if pairs is None or not return_gamma:
        return beta

    upper = np.zeros((p, p))
    upper[pairs] = coefficients[p + 1 :]
    return beta, upper + upper.T


def compute_g_matrix(phenotypes: np.ndarray, standardize: bool = True) -> np.ndarray:
    """Compute sample trait covariance; additive G only for supplied breeding values.

    Args:
        phenotypes: Individual-by-trait matrix; phenotypes alone do not identify additive variance
        standardize: Whether to standardize traits

    Returns:
        Sample covariance matrix, retaining both axes for a single trait
    """
    if standardize:
        # Standardize phenotypes to unit variance, guarding against zero std
        means = np.mean(phenotypes, axis=0)
        stds = np.std(phenotypes, axis=0)
        stds_safe = np.where(stds == 0, 1.0, stds)
        phenotypes = (phenotypes - means) / stds_safe

    G = np.atleast_2d(np.cov(phenotypes.T))

    return G


def nucleotide_substitution_rate(
    sequence1: str, sequence2: str, model: str = "jc69"
) -> float:
    """Compute nucleotide substitution rate using various models.

    Args:
        sequence1: First DNA sequence
        sequence2: Second DNA sequence
        model: Substitution model ('jc69' or 'k2p'); HKY85 is not implemented

    Returns:
        Estimated substitution rate
    """
    if len(sequence1) != len(sequence2):
        raise ValueError("Sequences must be of equal length")
    if not sequence1 or not set(sequence1 + sequence2) <= set("ACGT"):
        raise ValueError("Sequences must be nonempty uppercase ACGT strings")

    n_sites = len(sequence1)
    differences = sum(a != b for a, b in zip(sequence1, sequence2))
    p = differences / n_sites  # Proportion of differences

    if model == "jc69":
        # Jukes-Cantor 1969 model
        if p >= 0.75:
            return np.inf  # Infinite distance
        d = -0.75 * np.log(1 - 4 * p / 3)

    elif model == "k2p":
        # Kimura 2-parameter model
        # Count transitions and transversions
        transitions = 0
        transversions = 0

        purines = set("AG")
        pyrimidines = set("CT")

        for a, b in zip(sequence1, sequence2):
            if a != b:
                if (a in purines and b in purines) or (
                    a in pyrimidines and b in pyrimidines
                ):
                    transitions += 1
                else:
                    transversions += 1

        P = transitions / n_sites
        Q = transversions / n_sites

        # Kimura 2-parameter formula
        if 1 - 2 * P - Q <= 0 or 1 - 2 * Q <= 0:
            return np.inf

        d = 0.5 * np.log(1 / (1 - 2 * P - Q)) + 0.25 * np.log(1 / (1 - 2 * Q))

    elif model == "hky85":
        raise ValueError(
            "HKY85 is not implemented; use k2p for the equal-frequency model"
        )

    else:
        raise ValueError("Unknown model. Choose 'jc69' or 'k2p'")

    return d


def simulate_assortative_kin_selection(
    initial_frequency: float = 0.5,
    generations: int = 50,
    altruism_cost: float = 0.1,
    altruism_benefit: float = 0.2,
    relatedness: float = 0.5,
    mutation_rate: float = 0.0,
    baseline_fitness: float = 1.0,
) -> dict[str, np.ndarray]:
    """Simulate pairwise donation with explicit kin assortment.

    Deterministic infinite-population haploid dynamics. Each individual meets one
    partner; with probability ``relatedness`` the partner carries the focal allele by
    descent, otherwise it is drawn from the population. With altruist frequency ``p``,
    cost ``c``, benefit ``b`` and relatedness ``r``::

        w_altruist = w0 - c + b * (r + (1 - r) * p)
        w_other    = w0 + b * (1 - r) * p

    The fitness difference is ``r * b - c``, the inclusive-fitness effect returned by
    ``compute_inclusive_fitness(-c, [(b, r)])``, so altruists increase exactly when
    ``r * b > c`` (Hamilton's rule for additive pairwise effects). Symmetric mutation
    is applied after selection.

    Args:
        initial_frequency: Initial altruist allele frequency in [0, 1]
        generations: Number of generations to iterate
        altruism_cost: Fitness cost to the donor
        altruism_benefit: Nonnegative fitness benefit to the partner
        relatedness: Probability in [0, 1] that the partner shares the focal allele by descent
        mutation_rate: Symmetric per-generation mutation probability in [0, 0.5]
        baseline_fitness: Fitness without social effects; must exceed the cost

    Returns:
        Dictionary with generation indices, post-generation altruist frequencies,
        mean fitness per generation and the constant inclusive-fitness effect
    """
    values = (
        initial_frequency,
        altruism_cost,
        altruism_benefit,
        relatedness,
        mutation_rate,
        baseline_fitness,
    )
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Kin-selection parameters must be finite")
    if (
        isinstance(generations, bool)
        or not isinstance(generations, (int, np.integer))
        or generations < 0
    ):
        raise ValueError("generations must be a nonnegative integer")
    if not 0.0 <= initial_frequency <= 1.0 or not 0.0 <= relatedness <= 1.0:
        raise ValueError("initial_frequency and relatedness must lie in [0, 1]")
    if not 0.0 <= mutation_rate <= 0.5:
        raise ValueError("mutation_rate must lie in [0, 0.5]")
    if (
        altruism_benefit < 0
        or baseline_fitness <= 0
        or baseline_fitness - altruism_cost <= 0
    ):
        raise ValueError("Benefit must be nonnegative and fitness must remain positive")

    inclusive_effect = compute_inclusive_fitness(
        -altruism_cost, [(altruism_benefit, relatedness)]
    )
    frequency = float(initial_frequency)
    frequencies = np.empty(generations)
    mean_fitness = np.empty(generations)
    for generation in range(generations):
        fitness_other = (
            baseline_fitness + altruism_benefit * (1.0 - relatedness) * frequency
        )
        fitness_altruist = fitness_other + inclusive_effect
        mean = frequency * fitness_altruist + (1.0 - frequency) * fitness_other
        selected = frequency * fitness_altruist / mean
        frequency = selected * (1.0 - mutation_rate) + (1.0 - selected) * mutation_rate
        frequencies[generation] = frequency
        mean_fitness[generation] = mean

    return {
        "generations": np.arange(generations),
        "altruist_frequencies": frequencies,
        "mean_fitness": mean_fitness,
        "inclusive_fitness_effect": np.asarray(inclusive_effect, dtype=float),
    }


def simulate_kin_selection_evolution(
    population_size: int = 100,
    generations: int = 50,
    altruism_cost: float = 0.1,
    altruism_benefit: float = 0.2,
    relatedness: float = 0.5,
    mutation_rate: float = 0.01,
) -> dict[str, np.ndarray]:
    """Simulate a legacy random-recipient donation model without kin assortment.

    Args:
        population_size: Number of individuals
        generations: Number of generations to simulate
        altruism_cost: Cost of altruistic behavior
        altruism_benefit: Benefit to recipient
        relatedness: Legacy recipient-count scale; does not specify genetic assortment
        mutation_rate: Rate of mutation

    Returns:
        Dictionary with simulation results
    """
    warnings.warn(
        "This legacy simulation uses random recipients, not kin assortment; relatedness only scales recipient count; use simulate_assortative_kin_selection for explicit kin assortment",
        DeprecationWarning,
        stacklevel=2,
    )
    # Initialize population with altruism alleles (0 = non-altruist, 1 = altruist)
    population = np.random.choice([0, 1], size=population_size, p=[0.5, 0.5])

    # Track allele frequencies
    altruist_frequencies = []

    for generation in range(generations):
        # Compute fitness for each individual
        fitness_values = np.ones(population_size)

        for i in range(population_size):
            if population[i] == 1:  # Altruist
                # Cost of altruism
                fitness_values[i] -= altruism_cost

                n_relatives = int(population_size * relatedness * 0.1)
                if n_relatives > 0:
                    relatives = np.random.choice(
                        population_size, size=n_relatives, replace=False
                    )
                    for relative_idx in relatives:
                        fitness_values[relative_idx] += altruism_benefit / n_relatives

        # Selection
        mean_fitness = np.mean(fitness_values)
        if mean_fitness > 0:
            relative_fitness = fitness_values / mean_fitness
        else:
            relative_fitness = np.ones_like(fitness_values)

        # Reproduction with selection
        new_population = np.random.choice(
            population,
            size=population_size,
            p=relative_fitness / np.sum(relative_fitness),
        )

        # Mutation
        mutation_mask = np.random.random(population_size) < mutation_rate
        new_population[mutation_mask] = 1 - new_population[mutation_mask]

        population = new_population
        altruist_frequencies.append(np.mean(population))

    return {
        "generations": np.arange(generations),
        "altruist_frequencies": np.array(altruist_frequencies),
    }


# ====================
# ADVANCED EVOLUTIONARY COMPUTATION METHODS
# ====================


def tournament_selection(
    population: np.ndarray, fitness_values: np.ndarray, tournament_size: int = 3
) -> np.ndarray:
    """Advanced selection using tournament method.

    Args:
        population: Population array
        fitness_values: Fitness values for each individual
        tournament_size: Number of individuals in each tournament

    Returns:
        Selected individuals
    """
    population_size = len(population)
    selected = []

    for _ in range(population_size):
        # Select tournament participants
        tournament_indices = np.random.choice(
            population_size, size=tournament_size, replace=False
        )
        tournament_fitness = fitness_values[tournament_indices]

        # Select winner (highest fitness)
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        selected.append(population[winner_idx])

    return np.array(selected)


def roulette_wheel_selection(
    population: np.ndarray, fitness_values: np.ndarray
) -> np.ndarray:
    """Roulette wheel selection based on fitness proportions.

    Args:
        population: Population array
        fitness_values: Fitness values for each individual

    Returns:
        Selected individuals
    """
    # Ensure non-negative fitness values
    min_fitness = np.min(fitness_values)
    if min_fitness < 0:
        fitness_values = fitness_values - min_fitness + 1e-6

    # Calculate selection probabilities
    total_fitness = np.sum(fitness_values)
    probabilities = fitness_values / total_fitness

    # Select individuals
    selected_indices = np.random.choice(
        len(population), size=len(population), p=probabilities
    )

    return population[selected_indices]


def memetic_algorithm_optimization(
    initial_population: np.ndarray,
    fitness_function: Callable[[np.ndarray], float],
    generations: int = 100,
    mutation_rate: float = 0.1,
    local_search_freq: int = 5,
    tournament_size: int = 3,
) -> dict[str, np.ndarray]:
    """Memetic Algorithm combining EA with local search.

    Args:
        initial_population: Starting population
        fitness_function: Function to evaluate fitness
        generations: Number of generations
        mutation_rate: Mutation probability
        local_search_freq: How often to apply local search
        tournament_size: Tournament size for selection

    Returns:
        Dictionary with optimization results
    """
    population = initial_population.copy()
    population_size = len(population)
    best_fitness_history = []
    mean_fitness_history = []

    for generation in range(generations):
        # Evaluate fitness
        fitness_values = np.array([fitness_function(ind) for ind in population])

        # Track best and mean fitness
        best_fitness_history.append(np.max(fitness_values))
        mean_fitness_history.append(np.mean(fitness_values))

        # Tournament selection
        selected = tournament_selection(population, fitness_values, tournament_size)

        # Crossover (simple arithmetic crossover)
        offspring = []
        for i in range(0, population_size, 2):
            if i + 1 < population_size:
                alpha = np.random.random()
                child1 = alpha * selected[i] + (1 - alpha) * selected[i + 1]
                child2 = alpha * selected[i + 1] + (1 - alpha) * selected[i]
                offspring.extend([child1, child2])
            else:
                offspring.append(selected[i])

        # Mutation
        for i in range(len(offspring)):
            if np.random.random() < mutation_rate:
                # Add Gaussian noise
                offspring[i] += np.random.normal(0, 0.1, offspring[i].shape)

        population = np.array(offspring)

        # Apply local search periodically
        if generation % local_search_freq == 0:
            for i in range(population_size):
                # Simple hill climbing local search
                current_fitness = fitness_function(population[i])

                # Try small perturbations
                for _ in range(5):
                    perturbation = np.random.normal(0, 0.01, population[i].shape)
                    candidate = population[i] + perturbation
                    candidate_fitness = fitness_function(candidate)

                    if candidate_fitness > current_fitness:
                        population[i] = candidate
                        current_fitness = candidate_fitness

    return {
        "final_population": population,
        "best_fitness_history": np.array(best_fitness_history),
        "mean_fitness_history": np.array(mean_fitness_history),
        "generations": np.arange(generations),
    }


def differential_evolution_optimization(
    initial_population: np.ndarray,
    fitness_function: Callable[[np.ndarray], float],
    generations: int = 100,
    mutation_factor: float = 0.8,
    crossover_rate: float = 0.9,
) -> dict[str, np.ndarray]:
    """Differential Evolution optimization algorithm.

    Args:
        initial_population: Starting population
        fitness_function: Function to evaluate fitness
        generations: Number of generations
        mutation_factor: DE mutation factor (F)
        crossover_rate: Crossover probability (CR)

    Returns:
        Dictionary with optimization results
    """
    population = initial_population.copy()
    population_size, dimensions = population.shape
    best_fitness_history = []
    mean_fitness_history = []

    for generation in range(generations):
        # Evaluate fitness
        fitness_values = np.array([fitness_function(ind) for ind in population])

        # Track best and mean fitness
        best_fitness_history.append(np.max(fitness_values))
        mean_fitness_history.append(np.mean(fitness_values))

        new_population = []

        for i in range(population_size):
            # Select three random distinct individuals (a, b, c)
            indices = list(range(population_size))
            indices.remove(i)
            a, b, c = population[np.random.choice(indices, 3, replace=False)]

            # Mutation: v = a + F * (b - c)
            mutant = a + mutation_factor * (b - c)

            # Crossover
            trial = np.copy(population[i])
            for j in range(dimensions):
                if np.random.random() < crossover_rate or j == np.random.randint(
                    dimensions
                ):
                    trial[j] = mutant[j]

            # Selection: choose better individual
            trial_fitness = fitness_function(trial)
            if trial_fitness > fitness_values[i]:
                new_population.append(trial)
            else:
                new_population.append(population[i])

        population = np.array(new_population)

    return {
        "final_population": population,
        "best_fitness_history": np.array(best_fitness_history),
        "mean_fitness_history": np.array(mean_fitness_history),
        "generations": np.arange(generations),
    }


def cma_es_optimization(
    initial_solution: np.ndarray,
    fitness_function: Callable[[np.ndarray], float],
    generations: int = 100,
    population_size: int = 20,
    sigma: float = 0.5,
) -> dict[str, np.ndarray]:
    """Covariance Matrix Adaptation Evolution Strategy (CMA-ES).

    Args:
        initial_solution: Starting solution
        fitness_function: Function to evaluate fitness
        generations: Number of generations
        population_size: Population size (lambda)
        sigma: Initial step size

    Returns:
        Dictionary with optimization results
    """
    n = len(initial_solution)
    mu = population_size // 2

    # Initialize
    m = initial_solution.copy()
    C = np.eye(n)  # Covariance matrix
    p_sigma = np.zeros(n)  # Evolution path for sigma
    p_c = np.zeros(n)  # Evolution path for C

    # Learning rates
    c_sigma = (mu + 2) / (n + mu + 5)
    c_c = (4 + mu / n) / (n + 4 + 2 * mu / n)
    c_1 = 2 / ((n + 1.3) ** 2 + mu)
    c_mu = min(1 - c_1, 2 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + 2 * mu / 2))

    best_fitness_history = []
    mean_fitness_history = []

    for generation in range(generations):
        # Sample population
        population = []
        for _ in range(population_size):
            # Sample from multivariate normal
            z = np.random.multivariate_normal(np.zeros(n), C)
            x = m + sigma * z
            population.append(x)
        population = np.array(population)

        # Evaluate fitness
        fitness_values = np.array([fitness_function(ind) for ind in population])
        best_fitness_history.append(np.max(fitness_values))
        mean_fitness_history.append(np.mean(fitness_values))

        # Sort by fitness (minimize, so negate)
        sorted_indices = np.argsort(-fitness_values)
        population = population[sorted_indices]
        fitness_values = fitness_values[sorted_indices]

        # Update mean
        old_m = m.copy()
        m = np.sum(population[:mu] * (1 / mu), axis=0)

        # Update evolution paths
        p_sigma = (1 - c_sigma) * p_sigma + np.sqrt(c_sigma * (2 - c_sigma) * mu) * (
            m - old_m
        ) / sigma
        h_sigma = np.linalg.norm(p_sigma) / np.sqrt(
            1 - (1 - c_sigma) ** (2 * (generation + 1))
        ) < 1.4 + 2 / (n + 1)

        p_c = (1 - c_c) * p_c + h_sigma * np.sqrt(c_c * (2 - c_c) * mu) * (
            m - old_m
        ) / sigma

        # Update covariance matrix
        C = (1 - c_1 - c_mu) * C + c_1 * np.outer(p_c, p_c)

        for i in range(mu):
            C += (
                c_mu * (1 / mu) * np.outer(population[i] - old_m, population[i] - old_m)
            )

        # Update step size
        sigma *= np.exp((c_sigma / 2) * (np.linalg.norm(p_sigma) ** 2 / n - 1))

    return {
        "final_solution": m,
        "best_fitness_history": np.array(best_fitness_history),
        "mean_fitness_history": np.array(mean_fitness_history),
        "generations": np.arange(generations),
    }


def reinforcement_learning_evolutionary_algorithm(
    initial_population: np.ndarray,
    fitness_function: Callable[[np.ndarray], float],
    generations: int = 100,
    learning_rate: float = 0.1,
    discount_factor: float = 0.9,
    epsilon: float = 0.1,
) -> dict[str, np.ndarray]:
    """Reinforcement Learning-assisted Evolutionary Algorithm (RL-EA).

    Args:
        initial_population: Starting population
        fitness_function: Function to evaluate fitness
        generations: Number of generations
        learning_rate: RL learning rate
        discount_factor: RL discount factor
        epsilon: Epsilon for epsilon-greedy exploration

    Returns:
        Dictionary with optimization results
    """
    population = initial_population.copy()
    population_size = len(population)

    # Initialize Q-values for actions (mutation strategies)
    n_actions = 5  # Different mutation strategies
    q_table = np.zeros((population_size, n_actions))

    best_fitness_history = []
    mean_fitness_history = []

    for generation in range(generations):
        # Evaluate fitness
        fitness_values = np.array([fitness_function(ind) for ind in population])

        # Track best and mean fitness
        best_fitness_history.append(np.max(fitness_values))
        mean_fitness_history.append(np.mean(fitness_values))

        new_population = []

        for i in range(population_size):
            # Epsilon-greedy action selection
            if np.random.random() < epsilon:
                action = np.random.randint(n_actions)  # Explore
            else:
                action = np.argmax(q_table[i])  # Exploit

            # Apply action (different mutation strategies)
            if action == 0:
                # Gaussian mutation
                offspring = population[i] + np.random.normal(
                    0, 0.1, population[i].shape
                )
            elif action == 1:
                # Uniform mutation
                offspring = population[i] + np.random.uniform(
                    -0.1, 0.1, population[i].shape
                )
            elif action == 2:
                # Cauchy mutation
                offspring = (
                    population[i]
                    + np.random.standard_cauchy(population[i].shape) * 0.01
                )
            elif action == 3:
                # Boundary mutation
                offspring = population[i].copy()
                for j in range(len(offspring)):
                    if np.random.random() < 0.1:
                        offspring[j] = np.random.choice([-1, 1])
            else:
                # No mutation
                offspring = population[i].copy()

            offspring_fitness = fitness_function(offspring)

            # Q-learning update
            reward = offspring_fitness - fitness_values[i]
            best_action = np.argmax(q_table[i])
            q_table[i, action] += learning_rate * (
                reward + discount_factor * q_table[i, best_action] - q_table[i, action]
            )

            new_population.append(offspring)

        population = np.array(new_population)

    return {
        "final_population": population,
        "best_fitness_history": np.array(best_fitness_history),
        "mean_fitness_history": np.array(mean_fitness_history),
        "q_table": q_table,
        "generations": np.arange(generations),
    }


# Visualization helpers have been moved to `src/visualizations.py` to enforce
# separation of concerns: `src/` contains business logic and `scripts/` and
# `visualizations.py` handle figure generation and plotting. The functions that
# used to exist here (convergence plots, comparative analysis, heatmaps, and
# validation helpers) are now implemented in `src/visualizations.py`.
