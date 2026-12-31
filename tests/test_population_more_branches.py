"""Additional tests to exercise edge branches in natural_kinds."""

import warnings

import numpy as np
import pytest

from population.natural_kinds import (
    cma_es_optimization,
    compute_kin_selection_gradient,
    group_selection_fitness,
    lande_arnold_selection_gradient,
    memetic_algorithm_optimization,
    price_equation_decomposition,
)


def test_compute_kin_selection_gradient_variation():
    def fitness(x):
        return -np.sum((x - 0.5) ** 2)

    def joint_fitness(focal, social):
        return fitness(focal) + 0.5 * float(np.sum(social))

    phenotype = np.array([0.4, 0.6, 0.5])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grad = compute_kin_selection_gradient(
            phenotype, fitness, phenotype, np.eye(3), social_fitness=joint_fitness
        )
    # Direct gradient -2(x - 0.5) plus the related social response 0.5 per trait.
    assert grad == pytest.approx(-2.0 * (phenotype - 0.5) + 0.5)


def test_group_selection_with_between():
    group_pheno = [np.array([0.5, 0.6]), np.array([0.4, 0.7])]

    def within(p):
        return float(np.sum(p))

    def between(groups):
        return float(np.mean([np.sum(g) for g in groups]))

    val = group_selection_fitness(group_pheno, within, between, group_size=2)
    assert isinstance(val, float)


def test_lande_arnold_and_price_edge_cases():
    np.random.seed(3)
    phen = np.random.normal(0.5, 0.1, (20, 2))
    fit = 1.0 + 0.2 * phen[:, 0] + np.random.normal(0, 0.01, 20)

    beta_lin = lande_arnold_selection_gradient(phen, fit, "linear")
    beta_quad, gamma = lande_arnold_selection_gradient(
        phen, fit, "quadratic", return_gamma=True
    )
    assert len(beta_lin) == 2
    assert beta_quad.shape == (2,)
    assert gamma.shape == (2, 2)
    with pytest.raises(ValueError, match="requires quadratic"):
        lande_arnold_selection_gradient(phen, fit, "linear", return_gamma=True)

    # Price equation with tiny sample
    trait = np.array([0.1, 0.2, 0.3])
    fitness = np.array([1.0, 1.1, 0.9])
    res = price_equation_decomposition(trait, fitness)
    assert "selection_component" in res


def test_memetic_and_cma_branches():
    # small population
    pop = np.random.uniform(0, 1, (6, 2))

    def f(x):
        return -np.sum((x - 0.5) ** 2)

    # Force local search to run by setting local_search_freq=1
    ma = memetic_algorithm_optimization(pop, f, generations=3, local_search_freq=1)
    assert "best_fitness_history" in ma

    # CMA-ES may emit runtime warnings for generation 0; ignore them in test
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cma = cma_es_optimization(
            np.array([0.0, 0.0]), f, generations=3, population_size=6
        )
    assert "best_fitness_history" in cma
