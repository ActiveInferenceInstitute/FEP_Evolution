"""Tests for population.natural_kinds module."""

import json

import numpy as np
import pytest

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


def test_mutualistic_interaction_uses_normalized_category_overlap():
    # Given equal totals, the sum of category minima is the overlap.
    first = np.array([0.75, 0.25, 0.0])
    second = np.array([0.25, 0.5, 0.25])
    assert mutualistic_interaction(first, first) == 0.0
    assert mutualistic_interaction(first, np.array([0, 0, 1]), 0.8) == 0.8
    # The shared mass is 0.25 + 0.25 + 0 = 0.5, in either order.
    assert mutualistic_interaction(first, second, 0.8) == pytest.approx(0.4)
    assert mutualistic_interaction(second * 7, first * 2, 0.8) == pytest.approx(0.4)


def test_mutualistic_interaction_is_bounded_at_maximum_strength():
    # Disjoint weights whose normalized half-L1 sum can round above one.
    first = np.array([1, 0, 0, 0])
    second = np.array([0, 1, 7, 2])
    strength = np.finfo(float).max
    with np.errstate(over="raise"):
        score = mutualistic_interaction(first, second, strength)
        assert np.isfinite(score) and score <= strength
        assert score == pytest.approx(strength)
        # The original weights have a total larger than the largest finite float.
        huge = np.array([strength, strength, 0, 0])
        assert mutualistic_interaction(first, huge, strength) == strength / 2


@pytest.mark.parametrize("invalid", [[], [0, 0], [1, -1], [1, np.nan], [1], [[1, 0]]])
def test_mutualistic_interaction_requires_compatible_weights(invalid):
    with pytest.raises(ValueError):
        mutualistic_interaction(np.array([1.0, 0.0]), np.asarray(invalid))


@pytest.mark.parametrize("strength", [-1, np.inf, np.nan])
def test_mutualistic_interaction_requires_finite_nonnegative_strength(strength):
    weights = np.array([0.5, 0.5])
    with pytest.raises(ValueError, match="mutualism_strength"):
        mutualistic_interaction(weights, weights, strength)


def test_linear_gradient_matches_independent_centered_normal_equations():
    # Given correlated, noncentered traits and an imperfect linear fit,
    # eliminate the intercept by centering and solve the normal equations.
    traits = np.array([[1, 2], [2, 2], [2, 6], [4, 5], [3, 3]], dtype=float)
    fitness = np.array([1, 4, 1, 5, 6], dtype=float)
    centered = traits - traits.mean(axis=0)
    expected = np.linalg.solve(
        centered.T @ centered, centered.T @ (fitness / fitness.mean() - 1)
    )
    for scale in (1.0, 37.0, 2e307):
        beta = lande_arnold_selection_gradient(traits, scale * fitness)
        np.testing.assert_allclose(beta, expected, rtol=1e-12)


def test_quadratic_gradient_recovers_known_curvatures_and_cross_term():
    # On the symmetric grid E[x] = E[y] = E[xy] = 0 and E[x²] = E[y²] = 2/3.
    grid = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])
    x, y = grid.T
    fitness = 12 + 2 * x - 3 * y + 2 * x**2 - y**2 + 4 * x * y
    mean = 12 + 2 / 3
    for scale in (1, 5):
        beta, gamma = lande_arnold_selection_gradient(
            grid, scale * fitness, "quadratic", return_gamma=True
        )
        np.testing.assert_allclose(beta, np.array([2, -3]) / mean, atol=1e-12)
        np.testing.assert_allclose(
            gamma, np.array([[4, 4], [4, -2]]) / mean, atol=1e-12
        )


def test_quadratic_gradient_preserves_three_trait_api_in_both_import_layouts():
    from src import lande_arnold_selection_gradient as root_gradient

    # A balanced grid has mean square 2/3 per trait and zero cross means.
    grid = np.array(list(np.ndindex(3, 3, 3)), dtype=float) - 1
    x, y, z = grid.T
    squares = 2 * x**2 - y**2 + 2 * z**2
    interactions = 4 * x * y - x * z + 3 * y * z
    fitness = 30 + 3 * x - 2 * y + z + squares + interactions
    expected_beta = np.array([3, -2, 1]) / 32
    expected_gamma = np.array([[4, 4, -1], [4, -2, 3], [-1, 3, 4]]) / 32
    for gradient in (lande_arnold_selection_gradient, root_gradient):
        slopes = gradient(grid, fitness, "quadratic")
        assert isinstance(slopes, np.ndarray) and slopes.shape == (3,)
        beta, gamma = gradient(grid, fitness, "quadratic", return_gamma=True)
        np.testing.assert_allclose(slopes, expected_beta, atol=1e-12)
        np.testing.assert_array_equal(slopes, beta)
        np.testing.assert_allclose(gamma, expected_gamma, atol=1e-12)


def test_selection_differential_is_not_the_regression_slope():
    # The Price differential equals the population variance times beta.
    traits = np.array([-2.0, 0.0, 2.0])
    fitness = np.array([2.0, 4.0, 6.0])
    differential = price_equation_decomposition(traits, fitness)["selection_component"]
    beta = lande_arnold_selection_gradient(traits, fitness)
    assert beta.item() == pytest.approx(0.25)
    assert differential == pytest.approx(2 / 3)
    assert differential == pytest.approx(traits.var() * beta.item())


@pytest.mark.parametrize(
    ("traits", "fitness", "mode"),
    [
        ([[0], [1]], [0, 0], "linear"),
        ([[0], [1]], [1, -1], "linear"),
        ([[0], [1]], [1, np.inf], "linear"),
        ([[0], [1]], [1], "linear"),
        ([[0], [np.nan]], [1, 2], "linear"),
        ([[1], [1]], [1, 2], "linear"),
        ([[1], [2]], [1, 2], "quadratic"),
        ([[1], [2], [1e200]], [1, 2, 3], "quadratic"),
    ],
)
def test_gradients_reject_invalid_fitness_or_unidentified_fits(traits, fitness, mode):
    with pytest.raises(ValueError):
        lande_arnold_selection_gradient(np.asarray(traits), np.asarray(fitness), mode)


def test_demonstrators_report_differentials_and_full_quadratic_fits(capsys):
    from scripts.classical_evolutionary_algorithms import demonstrate_lande_arnold
    from scripts.lande_arnold_demonstrator import demonstrate_selection_gradients
    from scripts.price_equation_demonstrator import demonstrate_selection_differentials

    # These legacy examples set NumPy's global seed. Preserve the caller's stream.
    state = np.random.get_state()
    try:
        records = demonstrate_selection_differentials()
        message = capsys.readouterr().out
        fits = (demonstrate_selection_gradients(), demonstrate_lande_arnold())
    finally:
        np.random.set_state(state)
    assert "Selection differential" in message
    assert "Selection gradient" not in message
    for record in records.values():
        assert "selection_gradient" not in record
        assert record["response_to_selection"] == pytest.approx(
            0.7 * record["selection_differential"]
        )
    for fit in fits:
        assert fit["quadratic_beta"].shape == (3,)
        gamma = fit["quadratic_gradients"]
        assert gamma.shape == (3, 3)
        np.testing.assert_array_equal(gamma, gamma.T)


def test_demonstrator_saves_an_illustrative_covariance_projection(tmp_path, capsys):
    from scripts.lande_arnold_demonstrator import _save_demonstration

    path = tmp_path / "lande_arnold_demonstration.json"
    state = np.random.get_state()
    try:
        _save_demonstration(path)
    finally:
        np.random.set_state(state)
    message = capsys.readouterr().out
    assert "Illustrative covariance projection" in message
    assert "predicted response" not in message.lower()
    summary = json.loads(path.read_text(encoding="utf-8"))
    assert "response_prediction" not in summary
    assert "g_matrix_analysis" not in summary
    record = summary["illustrative_covariance_projection"]
    assert "G_matrix" not in record and "predicted_response" not in record

    # Recreate the legacy sample independently. With an intercept, P @ beta
    # equals the sample covariance of each trait with relative fitness.
    rng = np.random.RandomState(42)
    traits = rng.normal(0.5, 0.1, (100, 3))
    fitness = 1 + traits @ [0.3, -0.1, 0.4] + rng.normal(0, 0.05, 100)
    centered = traits - traits.mean(axis=0)
    covariance = centered.T @ centered / (len(traits) - 1)
    expected = centered.T @ (fitness / fitness.mean() - 1) / (len(traits) - 1)
    np.testing.assert_allclose(record["sample_trait_covariance"], covariance)
    np.testing.assert_allclose(record["covariance_projection"], expected)
    np.testing.assert_allclose(covariance @ record["selection_gradients"], expected)
    trajectory = np.asarray(record["projected_means"])
    np.testing.assert_allclose(trajectory[0], traits.mean(axis=0))
    np.testing.assert_allclose(
        np.diff(trajectory, axis=0), np.tile(expected, (len(trajectory) - 1, 1))
    )


def test_lande_arnold_figure_labels_the_covariance_projection():
    import matplotlib.pyplot as plt

    from visualizations import create_lande_arnold_visualization

    state = np.random.get_state()
    try:
        figure = create_lande_arnold_visualization()
        try:
            panels = {axis.get_title(): axis for axis in figure.axes}
            assert "Sample trait covariance" in panels
            projection = panels["Illustrative covariance projection"]
            assert projection.get_xlabel() == "Projection step"
            assert "Predicted Response to Selection" not in panels
            text = " ".join(t.get_text() for axis in figure.axes for t in axis.texts)
            assert "No inheritance model is assumed" in text
            assert "breeder's equation" not in text
        finally:
            plt.close(figure)
    finally:
        np.random.set_state(state)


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
