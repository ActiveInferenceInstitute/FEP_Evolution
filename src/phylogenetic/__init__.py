"""Phylogenetic processes and Bayesian model selection for FEP evolution.

This module implements evolutionary processes as learning and inference,
with phylogenetic dynamics coupled to phenotypic processes through
Bayesian model selection.
"""

from .evolutionary_processes import (
    bayesian_model_selection,
    evolutionary_learning,
    phylogenetic_inference,
    simulate_phylogenetic_radiation,
)

__all__ = [
    "bayesian_model_selection",
    "evolutionary_learning",
    "phylogenetic_inference",
    "simulate_phylogenetic_radiation",
]
