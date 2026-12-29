"""Exhaustive smoke tests for population.natural_kinds to hit edge branches."""

import numpy as np
import pytest

from population.natural_kinds import (
    compute_g_matrix,
    lande_arnold_selection_gradient,
    nucleotide_substitution_rate,
    price_equation_decomposition,
    simulate_kin_selection_evolution,
)


def test_price_equation_with_groups_and_quadratic():
    np.random.seed(0)
    n = 30
    trait_values = np.random.normal(0.5, 0.1, n)
    fitness_values = 1.0 + 0.4 * trait_values + np.random.normal(0, 0.01, n)
    groups = np.repeat([0, 1], n // 2)

    res = price_equation_decomposition(trait_values, fitness_values, groups)
    assert "group_selection_component" in res


def test_lande_arnold_quadratic_and_gmatrix():
    np.random.seed(1)
    phen = np.random.normal(0.5, 0.1, (40, 3))
    fit_vals = 1.0 + 0.2 * phen[:, 0] + 0.1 * phen[:, 1] + np.random.normal(0, 0.01, 40)

    grads_lin = lande_arnold_selection_gradient(phen, fit_vals, "linear")
    grads_quad = lande_arnold_selection_gradient(phen, fit_vals, "quadratic")
    beta, gamma = lande_arnold_selection_gradient(
        phen, fit_vals, "quadratic", return_gamma=True
    )
    assert len(grads_lin) == phen.shape[1]
    assert isinstance(grads_quad, np.ndarray)
    np.testing.assert_array_equal(grads_quad, beta)
    assert beta.shape == (3,)
    assert gamma.shape == (3, 3)
    np.testing.assert_array_equal(gamma, gamma.T)

    G = compute_g_matrix(phen, standardize=False)
    assert G.shape == (3, 3)


def test_nucleotide_models_saturation_and_models():
    # identical sequences
    seq1 = "ATCG" * 10
    seq2 = "ATCG" * 10
    assert nucleotide_substitution_rate(seq1, seq2, "jc69") == 0.0

    # saturated sequences (all different)
    seq1 = "A" * 100
    seq2 = "T" * 100
    assert nucleotide_substitution_rate(seq1, seq2, "jc69") == float("inf")

    # k2p/hky should return finite or inf but not crash
    val_k2p = nucleotide_substitution_rate("ATCGATCG", "TAGCTAGC", "k2p")
    assert val_k2p >= 0 or val_k2p == float("inf")


def test_simulate_kin_selection_edge_cases():
    # small population, one generation; legacy shim must announce its scientific limit
    with pytest.warns(DeprecationWarning, match="random recipients"):
        res = simulate_kin_selection_evolution(population_size=10, generations=1)
    assert "generations" in res and "altruist_frequencies" in res
