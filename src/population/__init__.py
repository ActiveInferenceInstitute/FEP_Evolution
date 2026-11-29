"""Natural kinds population dynamics for FEP evolution.

This module implements population dynamics for distinct natural kinds
that interact with each other, focusing on inter-kind relationships
rather than conspecific populations.
"""

from .natural_kinds import (
    NaturalKind,
    NaturalKindsEcosystem,
    cma_es_optimization,
    compute_biodiversity_index,
    compute_g_matrix,
    compute_inclusive_fitness,
    compute_kin_selection_gradient,
    differential_evolution_optimization,
    group_selection_fitness,
    hamilton_rule,
    inter_kind_competition,
    lande_arnold_selection_gradient,
    memetic_algorithm_optimization,
    mutualistic_interaction,
    nucleotide_substitution_rate,
    price_equation_decomposition,
    reinforcement_learning_evolutionary_algorithm,
    roulette_wheel_selection,
    simulate_assortative_kin_selection,
    simulate_kin_selection_evolution,
    simulate_natural_kinds_dynamics,
    tournament_selection,
)

__all__ = [
    "NaturalKind",
    "NaturalKindsEcosystem",
    "cma_es_optimization",
    "compute_biodiversity_index",
    "compute_g_matrix",
    "compute_inclusive_fitness",
    "compute_kin_selection_gradient",
    "differential_evolution_optimization",
    "group_selection_fitness",
    "hamilton_rule",
    "inter_kind_competition",
    "lande_arnold_selection_gradient",
    "memetic_algorithm_optimization",
    "mutualistic_interaction",
    "nucleotide_substitution_rate",
    "price_equation_decomposition",
    "reinforcement_learning_evolutionary_algorithm",
    "roulette_wheel_selection",
    "simulate_assortative_kin_selection",
    "simulate_kin_selection_evolution",
    "simulate_natural_kinds_dynamics",
    "tournament_selection",
]
