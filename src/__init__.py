"""FEP Evolution - A variational synthesis of evolutionary and developmental dynamics.

This package implements the Free Energy Principle approach to evolutionary dynamics
as described in the paper "A Variational Synthesis of Evolutionary and Developmental Dynamics".
"""

from .fitness.phenotypic import (
    adaptive_landscape_fitness,
    developmental_fitness,
    environmental_fitness,
    multi_objective_fitness,
    resource_competition_fitness,
    social_fitness,
    variational_fitness,
)
from .phylogenetic.evolutionary_processes import (
    bayesian_model_selection,
    evolutionary_learning,
    phylogenetic_inference,
    simulate_phylogenetic_radiation,
)
from .population.natural_kinds import (
    NaturalKind,
    NaturalKindsEcosystem,
    compute_biodiversity_index,
    compute_g_matrix,
    compute_inclusive_fitness,
    compute_kin_selection_gradient,
    group_selection_fitness,
    hamilton_rule,
    inter_kind_competition,
    lande_arnold_selection_gradient,
    mutualistic_interaction,
    nucleotide_substitution_rate,
    price_equation_decomposition,
    simulate_assortative_kin_selection,
    simulate_kin_selection_evolution,
    simulate_natural_kinds_dynamics,
)
from .variational.path_integrals import (
    adaptive_fitness_path_integral,
    bayesian_mechanics_partition,
    free_energy_gradient,
    path_probability,
    variational_action,
)

__all__ = [
    "NaturalKind",
    "NaturalKindsEcosystem",
    "adaptive_fitness_path_integral",
    "adaptive_landscape_fitness",
    "bayesian_mechanics_partition",
    "bayesian_model_selection",
    "compute_biodiversity_index",
    "compute_g_matrix",
    "compute_inclusive_fitness",
    "compute_kin_selection_gradient",
    "developmental_fitness",
    "environmental_fitness",
    "evolutionary_learning",
    "free_energy_gradient",
    "group_selection_fitness",
    "hamilton_rule",
    "inter_kind_competition",
    "lande_arnold_selection_gradient",
    "multi_objective_fitness",
    "mutualistic_interaction",
    "nucleotide_substitution_rate",
    "path_probability",
    "phylogenetic_inference",
    "price_equation_decomposition",
    "resource_competition_fitness",
    "simulate_assortative_kin_selection",
    "simulate_kin_selection_evolution",
    "simulate_natural_kinds_dynamics",
    "simulate_phylogenetic_radiation",
    "social_fitness",
    "variational_action",
    "variational_fitness",
]

__version__ = "0.1.0"
__author__ = "Research Team"
__description__ = "Free Energy Principle Evolution"
