"""Variational methods for FEP evolution.

This module contains path integral formulations and Bayesian mechanics
for computing adaptive fitness and variational actions.
"""

from .path_integrals import (
    adaptive_fitness_path_integral,
    bayesian_mechanics_partition,
    free_energy_gradient,
    path_probability,
    variational_action,
)
from .renormalization import (
    BlockAveragingRG,
    information_preserving_coarse_grain,
    project_to_relevant_observables,
)

__all__ = [
    "BlockAveragingRG",
    "adaptive_fitness_path_integral",
    "bayesian_mechanics_partition",
    "free_energy_gradient",
    "information_preserving_coarse_grain",
    "path_probability",
    "project_to_relevant_observables",
    "variational_action",
]
