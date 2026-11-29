"""Tests for population.natural_kinds module."""

import numpy as np

from population.natural_kinds import (
    NaturalKind,
    NaturalKindsEcosystem,
    compute_biodiversity_index,
    compute_g_matrix,
    compute_inclusive_fitness,
    hamilton_rule,
    inter_kind_competition,
    lande_arnold_selection_gradient,
    mutualistic_interaction,
    nucleotide_substitution_rate,
    price_equation_decomposition,
    simulate_natural_kinds_dynamics,
)


def test_natural_kind_and_ecosystem():
    phenotype = np.array([0.5, 0.3])
    kind = NaturalKind("K", 50.0, phenotype)
    eco = NaturalKindsEcosystem()
    eco.add_kind(kind)

    assert kind.name == "K"
    assert kind.size_history[0] == 50.0


def test_interactions_and_biodiversity():
    p1 = np.array([0.5, 0.2])
    p2 = np.array([0.4, 0.3])

    comp = inter_kind_competition(p1, p2)
    mutual = mutualistic_interaction(p1, p2)

    assert isinstance(comp, float)
    assert isinstance(mutual, float)


def test_compute_biodiversity_index_zero_total():
    """When ecosystem is empty, diversity should be zero."""
    ecosystem = NaturalKindsEcosystem()
    ecosystem.kinds = {}
    div = compute_biodiversity_index(ecosystem)
    assert div == 0.0


def test_classical_methods_and_simulations():
    # Hamilton rule
    assert hamilton_rule(0.1, 0.3, 0.5) in (True, False)

    inc = compute_inclusive_fitness(1.0, [(0.1, 0.5)])
    assert isinstance(inc, float)

    # Price equation
    trait = np.random.normal(0.5, 0.1, 50)
    fitness = 1.0 + 0.3 * trait + np.random.normal(0, 0.01, 50)
    res = price_equation_decomposition(trait, fitness)
    assert "total_change" in res

    # Lande-Arnold
    phen = np.random.normal(0.5, 0.1, (30, 2))
    fit_vals = np.random.normal(1.0, 0.1, 30)
    grads = lande_arnold_selection_gradient(phen, fit_vals, "linear")
    assert len(grads) == 2

    # G-matrix
    G = compute_g_matrix(phen)
    assert G.shape[0] == G.shape[1]

    # Nucleotide model
    d = nucleotide_substitution_rate("ATCG", "ATCG", "jc69")
    assert d == 0.0


def test_nucleotide_substitution_errors():
    """Test error branches for nucleotide substitution rate."""
    seq1 = "ATCG"
    seq2 = "ATCGA"
    raised = False
    try:
        nucleotide_substitution_rate(seq1, seq2, "jc69")
    except ValueError:
        raised = True
    assert raised

    import pytest

    with pytest.raises(ValueError):
        nucleotide_substitution_rate("ATCG", "ATCG", "invalid")


def test_simulate_natural_kinds_dynamics_empty():
    """Simulate with zero kinds should return empty dict."""
    res = simulate_natural_kinds_dynamics(num_kinds=0, time_steps=5)
    assert isinstance(res, dict)
    assert len(res) == 0
