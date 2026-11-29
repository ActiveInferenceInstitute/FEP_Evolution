import warnings

import numpy as np
import pytest

from phylogenetic.evolutionary_processes import (
    compute_model_evidence,
    infer_phylogenetic_tree,
    simulate_phylogenetic_radiation,
)
from population.natural_kinds import (
    cma_es_optimization,
    compute_g_matrix,
    compute_inclusive_fitness,
    compute_kin_selection_gradient,
    nucleotide_substitution_rate,
    price_equation_decomposition,
    simulate_assortative_kin_selection,
    simulate_kin_selection_evolution,
)


def test_price_population_identity():
    result = price_equation_decomposition(np.array([0.0, 2.0]), np.array([1.0, 3.0]))
    assert result["selection_component"] == pytest.approx(0.5)
    assert result["total_change"] == pytest.approx(0.5)


def test_price_weighted_descendants_and_groups():
    traits = np.array([0.0, 2.0, 4.0])
    fitness = np.array([1.0, 3.0, 2.0])
    weights = np.array([0.2, 0.3, 0.5])
    result = price_equation_decomposition(
        traits,
        fitness,
        np.array([0, 0, 1]),
        descendant_traits=traits + 1,
        weights=weights,
    )
    expected = np.dot(weights * fitness, traits + 1) / np.dot(
        weights, fitness
    ) - np.dot(weights, traits)
    assert result["total_change"] == pytest.approx(expected)
    assert result["transmission_component"] == pytest.approx(1.0)
    assert result["selection_component"] == pytest.approx(
        result["group_selection_component"] + result["within_group_selection_component"]
    )


@pytest.mark.parametrize("likelihood,rows", [(0.5, 4), (1e-100, 10), (0.0, 2)])
def test_evidence_constant_likelihood(likelihood, rows):
    result = compute_model_evidence(np.zeros((rows, 1)), lambda x, p: likelihood, 10)
    expected = rows * np.log(likelihood) if likelihood else -np.inf
    assert result == pytest.approx(expected)


def test_g_matrix_retains_single_trait_axis():
    result = compute_g_matrix(np.array([[1.0], [2.0], [3.0]]), standardize=False)
    assert result.shape == (1, 1)
    assert result[0, 0] == pytest.approx(1.0)


@pytest.mark.parametrize("sequence", ["GGGAA", "CCCAA"])
def test_k2p_saturated_log_support(sequence):
    assert nucleotide_substitution_rate("AAAAA", sequence, "k2p") == np.inf


def test_hky_is_not_silently_k2p():
    with pytest.raises(ValueError):
        nucleotide_substitution_rate("AAAAA", "GAAAA", "hky85")


def test_radiation_initial_count_and_axes():
    result = simulate_phylogenetic_radiation(
        np.array([0.0, 1.0]), num_lineages=3, time_steps=1
    )
    assert result["lineage_phenotypes"][0].shape == (3, 2)
    assert result["final_diversity"] == 3


def test_tree_preserves_input():
    distances = np.array([[0.0, 1.0, 3.0], [1.0, 0.0, 2.0], [3.0, 2.0, 0.0]])
    original = distances.copy()
    infer_phylogenetic_tree(distances)
    np.testing.assert_array_equal(distances, original)


def test_cma_first_generation_has_finite_normalization():
    np.random.seed(12)
    with np.errstate(divide="raise", invalid="raise"):
        result = cma_es_optimization(
            np.array([0.0, 0.0]),
            lambda x: -np.sum(x * x),
            generations=1,
            population_size=6,
        )
    assert np.isfinite(result["final_solution"]).all()


def test_evidence_gaussian_integral_and_seed():
    data = np.zeros((1, 1))

    def likelihood(x, p):
        return np.exp(-0.5 * np.sum((x - p) ** 2)) / np.sqrt(2 * np.pi)

    result = compute_model_evidence(
        data, likelihood, 10000, rng=np.random.default_rng(7)
    )
    assert result == pytest.approx(-0.5 * np.log(4 * np.pi), abs=0.02)
    repeated = compute_model_evidence(
        data, likelihood, 10000, rng=np.random.default_rng(7)
    )
    assert repeated == result


@pytest.mark.parametrize("likelihood", [-1.0, np.nan, np.inf])
def test_evidence_rejects_invalid_likelihood(likelihood):
    with pytest.raises(ValueError):
        compute_model_evidence(np.zeros((1, 1)), lambda x, p: likelihood, 1)


@pytest.mark.parametrize(
    "data,samples",
    [
        (np.zeros(2), 1),
        (np.zeros((1, 0)), 1),
        (np.array([[np.nan]]), 1),
        (np.zeros((1, 1)), 0),
    ],
)
def test_evidence_rejects_invalid_integration_inputs(data, samples):
    with pytest.raises(ValueError):
        compute_model_evidence(data, lambda x, p: 1.0, samples)


def test_price_between_groups_uses_population_mass():
    result = price_equation_decomposition(
        np.array([0.0, 2.0, 2.0]), np.array([1.0, 3.0, 3.0]), np.array([0, 1, 1])
    )
    assert result["group_selection_component"] == pytest.approx(8 / 21)
    assert result["within_group_selection_component"] == pytest.approx(0.0)


def test_price_singleton_and_zero_weight_group():
    result = price_equation_decomposition(
        np.array([4.0, 9.0]),
        np.array([2.0, 8.0]),
        np.array([0, 1]),
        weights=np.array([1.0, 0.0]),
    )
    assert result["total_change"] == pytest.approx(0.0)
    assert result["group_selection_component"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weights": np.array([-1.0, 2.0])},
        {"weights": np.zeros(2)},
        {"weights": np.ones(3)},
        {"descendant_traits": np.ones(3)},
        {"group_assignments": np.ones(3)},
    ],
)
def test_price_rejects_invalid_ancestor_data(kwargs):
    with pytest.raises(ValueError):
        price_equation_decomposition(
            np.array([0.0, 1.0]), np.array([1.0, 2.0]), **kwargs
        )


@pytest.mark.parametrize("sequence", ["", "N", "a"])
def test_nucleotide_rejects_undefined_sites(sequence):
    with pytest.raises(ValueError):
        nucleotide_substitution_rate(sequence, sequence, "k2p")


def test_k2p_finite_analytic_distance():
    result = nucleotide_substitution_rate("AAAAAAAAAA", "GCAAAAAAAA", "k2p")
    assert result == pytest.approx(-0.5 * np.log(0.7) - 0.25 * np.log(0.8))


def test_radiation_empty_population_retains_trait_axis():
    result = simulate_phylogenetic_radiation(
        np.array([0.0, 1.0]), num_lineages=0, time_steps=3
    )
    assert all(snapshot.shape == (0, 2) for snapshot in result["lineage_phenotypes"])


def test_price_zero_reproduction_is_undefined():
    with pytest.raises(ValueError):
        price_equation_decomposition(np.array([0.0, 1.0]), np.zeros(2))


def test_kin_gradient_includes_related_social_response():
    result = compute_kin_selection_gradient(
        np.array([0.2]),
        lambda x: -0.1 * x[0],
        np.array([0.4]),
        np.array([[0.5]]),
        social_fitness=lambda focal, social: -0.1 * focal[0] + 0.4 * social[0],
    )
    assert result == pytest.approx(np.array([0.1]))


def test_kin_direct_only_compatibility_warns():
    with pytest.warns(DeprecationWarning):
        result = compute_kin_selection_gradient(
            np.array([1.0]), lambda x: x[0] ** 2, np.array([1.0]), np.eye(1)
        )
    assert result == pytest.approx(np.array([2.0]))


def test_legacy_donation_warns_about_absent_assortment():
    with pytest.warns(DeprecationWarning, match="simulate_assortative_kin_selection"):
        result = simulate_kin_selection_evolution(population_size=10, generations=0)
    assert result["altruist_frequencies"].size == 0


@pytest.mark.parametrize(
    ("relatedness", "direction"), [(0.5, 1.0), (0.2, -1.0), (1.0 / 3.0, 0.0)]
)
def test_assortative_kin_selection_follows_hamiltons_rule(relatedness, direction):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = simulate_assortative_kin_selection(
            initial_frequency=0.4,
            generations=25,
            altruism_cost=0.1,
            altruism_benefit=0.3,
            relatedness=relatedness,
        )
    change = np.diff(np.concatenate(([0.4], result["altruist_frequencies"])))
    effect = float(result["inclusive_fitness_effect"])
    assert effect == pytest.approx(relatedness * 0.3 - 0.1)
    assert effect == pytest.approx(
        compute_inclusive_fitness(-0.1, [(0.3, relatedness)])
    )
    if direction == 0.0:
        assert change == pytest.approx(np.zeros(25), abs=1e-15)
    else:
        assert np.all(np.sign(change) == direction)


def test_assortative_kin_selection_matches_closed_form_step():
    p, c, b, r, mu = 0.3, 0.05, 0.4, 0.25, 0.01
    result = simulate_assortative_kin_selection(
        initial_frequency=p,
        generations=1,
        altruism_cost=c,
        altruism_benefit=b,
        relatedness=r,
        mutation_rate=mu,
    )
    w_other = 1.0 + b * (1 - r) * p
    w_altruist = 1.0 - c + b * (r + (1 - r) * p)
    mean = p * w_altruist + (1 - p) * w_other
    selected = p * w_altruist / mean
    assert result["mean_fitness"] == pytest.approx([mean])
    assert result["altruist_frequencies"] == pytest.approx(
        [selected * (1 - mu) + (1 - selected) * mu]
    )
    assert result["generations"].tolist() == [0]


def test_assortative_kin_selection_mutation_and_empty_horizon():
    neutral = simulate_assortative_kin_selection(
        initial_frequency=0.0,
        generations=200,
        altruism_cost=0.0,
        altruism_benefit=0.0,
        mutation_rate=0.1,
    )
    assert neutral["altruist_frequencies"][-1] == pytest.approx(0.5)
    empty = simulate_assortative_kin_selection(generations=0)
    assert empty["altruist_frequencies"].size == 0 and empty["mean_fitness"].size == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"generations": -1},
        {"generations": True},
        {"generations": 2.0},
        {"initial_frequency": 1.5},
        {"relatedness": -0.1},
        {"mutation_rate": 0.6},
        {"altruism_benefit": -0.1},
        {"altruism_cost": 1.0},
        {"baseline_fitness": 0.0, "altruism_cost": -1.0},
        {"relatedness": float("nan")},
    ],
)
def test_assortative_kin_selection_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        simulate_assortative_kin_selection(**kwargs)
