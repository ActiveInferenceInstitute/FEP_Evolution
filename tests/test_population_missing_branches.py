"""Targeted tests to cover specific edge branches in natural_kinds."""

import numpy as np
import pytest

from population.natural_kinds import (
    NaturalKind,
    NaturalKindsEcosystem,
    compute_biodiversity_index,
    lande_arnold_selection_gradient,
    nucleotide_substitution_rate,
    price_equation_decomposition,
    reinforcement_learning_evolutionary_algorithm,
    roulette_wheel_selection,
    simulate_kin_selection_evolution,
)


def test_compute_biodiversity_index_positive():
    eco = NaturalKindsEcosystem()
    eco.add_kind(NaturalKind("A", 10.0, np.array([0.1, 0.2])))
    eco.add_kind(NaturalKind("B", 20.0, np.array([0.3, 0.4])))
    div = compute_biodiversity_index(eco)
    assert div > 0


def test_price_equation_zero_mean_fitness():
    trait = np.array([0.1, 0.2, 0.3])
    fitness = np.array([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        price_equation_decomposition(trait, fitness)


def test_lande_arnold_invalid_regression():
    with pytest.raises(ValueError):
        lande_arnold_selection_gradient(
            np.random.random((10, 2)), np.random.random(10), "invalid"
        )


def test_nucleotide_substitution_unequal_length():
    with pytest.raises(ValueError):
        nucleotide_substitution_rate("ATCG", "ATCGA", "jc69")


def test_simulate_kin_selection_forced_all_altruists(monkeypatch):
    # Force initial population to all altruists so mean fitness can be negative with large cost
    def fake_choice(a, size, p=None):
        return np.ones(size, dtype=int)

    monkeypatch.setattr(__import__("numpy").random, "choice", fake_choice)
    with pytest.warns(DeprecationWarning, match="random recipients"):
        res = simulate_kin_selection_evolution(
            population_size=5, generations=2, altruism_cost=5.0, altruism_benefit=0.0
        )
    assert "generations" in res and "altruist_frequencies" in res


def test_roulette_wheel_negative_fitness_handling():
    pop = np.array([[0.1, 0.2], [0.2, 0.3]])
    fitness = np.array([-1.0, -0.5])
    sel = roulette_wheel_selection(pop, fitness)
    assert sel.shape == pop.shape


def test_reinforcement_learning_small_run():
    pop = np.random.uniform(0, 1, (4, 2))

    def f(x):
        return -np.sum((x - 0.5) ** 2)

    res = reinforcement_learning_evolutionary_algorithm(
        pop, f, generations=2, learning_rate=0.01, epsilon=0.5
    )
    assert "best_fitness_history" in res
